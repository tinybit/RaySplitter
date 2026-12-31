#include "render/engines/whitted_cpu/whitted_cpu_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <numbers>
#include <type_traits>
#include <utility>

namespace rs::render::whitted {

namespace {

constexpr float kBaseRayBias = 1e-4f;
constexpr float kAabbParallelEps = 1e-12f;
constexpr float kZeroNormalSqEps = 1e-12f;
constexpr uint32_t kMinTileSize = 8;
constexpr uint32_t kMaxTileSize = 128;
constexpr size_t kMinObjectsForBvh = 16;
constexpr uint32_t kMaxSamplesPerPixel = 1024;
constexpr uint32_t kHardMaxDepth = 32;
constexpr int kMaxGlassShadowInterfaces = 4;
constexpr float kMinFilterRadius = 0.5f;
constexpr float kMinMitchellRadius = 1.0f;
constexpr float kMaxFilterRadius = 3.0f;
constexpr float kMaxSampleRadiance = 1e6f;
constexpr double kRgbFixedScale = static_cast<double>(1LL << 28);
constexpr double kInvRgbFixedScale = 1.0 / kRgbFixedScale;
constexpr double kWeightFixedScale = static_cast<double>(1LL << 40);
constexpr double kInvWeightFixedScale = 1.0 / kWeightFixedScale;
constexpr float kMinFocusDistance = 0.05f;
constexpr float kMaxAperture = 5.0f;
constexpr uint32_t kLensSeedOffset = 9973u;

struct SceneHit {
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    bool frontFace = true;
    const CompiledObject* object = nullptr;
};

/// Fast deterministic 32-bit PCG output permutation (bit-exact across runs and thread counts).
[[nodiscard]] uint32_t pcgHash(uint32_t input) noexcept {
    const uint32_t state = input * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

[[nodiscard]] uint32_t pixelHash(uint32_t px, uint32_t py) noexcept {
    return pcgHash(px ^ pcgHash(py + 0x9e3779b9u));
}

/// Maps a 32-bit hash uniformly into [0, 1) using the top 24 bits to match float mantissa width.
[[nodiscard]] float hashToUnitFloat(uint32_t hash) noexcept {
    return static_cast<float>(hash >> 8u) * (1.0f / 16777216.0f);
}

/// Wraps a double to its fractional part strictly inside [0, 1) as float.
[[nodiscard]] float fractDoubleToUnitFloat(double value) noexcept {
    const double frac = value - std::floor(value);
    const float result = static_cast<float>(frac);
    return (result >= 1.0f) ? 0.0f : std::max(result, 0.0f);
}

[[nodiscard]] glm::vec2 samplePcg2D(uint32_t px, uint32_t py, uint32_t sampleIndex) noexcept {
    const uint32_t seed =
        pcgHash(px ^ pcgHash(py + 0x9e3779b9u) ^ pcgHash(sampleIndex + 0x85ebca6bu));
    return glm::vec2{
        hashToUnitFloat(pcgHash(seed)),
        hashToUnitFloat(pcgHash(seed + 1u)),
    };
}

struct SamplerGrid {
    uint32_t gridX = 1;
    uint32_t gridY = 1;
    float invGridX = 1.0f;
    float invGridY = 1.0f;
    std::vector<uint32_t> progressiveCells;
};

/// Builds a 2D van der Corput / Morton bit-reversed ordering over [0, gridX) x [0, gridY) so
/// early-stopped adaptive Stratified/UniformGrid samples cover all quadrants instead of one corner.
[[nodiscard]] std::vector<uint32_t> buildProgressiveGridOrder(uint32_t gridX, uint32_t gridY) {
    const uint32_t maxDim = std::max(gridX, gridY);
    uint32_t pow2 = 1u;
    uint32_t bits = 0u;
    while (pow2 < maxDim) {
        pow2 <<= 1u;
        ++bits;
    }

    const uint32_t totalCells = gridX * gridY;
    std::vector<uint32_t> order;
    order.reserve(totalCells);

    const uint32_t totalPow2 = 1u << (2u * bits);
    for (uint32_t k = 0; k < totalPow2; ++k) {
        uint32_t sx = 0u;
        uint32_t sy = 0u;
        for (uint32_t b = 0; b < bits; ++b) {
            const uint32_t destBit = 1u << (bits - 1u - b);
            if (((k >> (2u * b)) & 1u) != 0u) {
                sx |= destBit;
            }
            if (((k >> (2u * b + 1u)) & 1u) != 0u) {
                sy |= destBit;
            }
        }
        if (sx < gridX && sy < gridY) {
            order.push_back(sy * gridX + sx);
        }
    }
    return order;
}

[[nodiscard]] SamplerGrid buildSamplerGrid(uint32_t maxSpp) {
    SamplerGrid grid{};
    grid.gridX = (maxSpp > 1u)
                     ? static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(maxSpp))))
                     : 1u;
    grid.gridY = (maxSpp > 1u) ? ((maxSpp + grid.gridX - 1u) / grid.gridX) : 1u;
    grid.invGridX = 1.0f / static_cast<float>(grid.gridX);
    grid.invGridY = 1.0f / static_cast<float>(grid.gridY);
    grid.progressiveCells = buildProgressiveGridOrder(grid.gridX, grid.gridY);
    return grid;
}

/// Deterministic 2D sub-pixel sample in [0, 1)^2 for all 4 supported SamplePattern modes.
[[nodiscard]] glm::vec2 generatePixelSample(scene::SamplePattern pattern, uint32_t px, uint32_t py,
                                            uint32_t sampleIdx, const SamplerGrid& grid) noexcept {
    switch (pattern) {
    case scene::SamplePattern::R2QuasiRandom: {
        // Martin Roberts' 2D R2 plastic-constant sequence with per-pixel Cranley-Patterson
        // shift.
        constexpr double kR2Plastic = 1.32471795724474602596;
        constexpr double kR2Alpha1 = 1.0 / kR2Plastic;
        constexpr double kR2Alpha2 = 1.0 / (kR2Plastic * kR2Plastic);
        const uint32_t h0 = pixelHash(px, py);
        const uint32_t h1 = pcgHash(h0 + 0x85ebca6bu);
        const double shiftX = static_cast<double>(hashToUnitFloat(h0));
        const double shiftY = static_cast<double>(hashToUnitFloat(h1));
        const double n = static_cast<double>(sampleIdx + 1u);
        return glm::vec2{
            fractDoubleToUnitFloat(shiftX + n * kR2Alpha1),
            fractDoubleToUnitFloat(shiftY + n * kR2Alpha2),
        };
    }
    case scene::SamplePattern::Stratified: {
        const uint32_t totalCells = static_cast<uint32_t>(grid.progressiveCells.size());
        if (totalCells == 0u) {
            return glm::vec2{0.5f, 0.5f};
        }
        const uint32_t baseCell = grid.progressiveCells[sampleIdx % totalCells];
        const uint32_t h = pixelHash(px, py);
        const uint32_t sx = (baseCell % grid.gridX + h % grid.gridX) % grid.gridX;
        const uint32_t sy =
            (baseCell / grid.gridX + pcgHash(h + 0x517cc1b7u) % grid.gridY) % grid.gridY;
        const glm::vec2 jitter = samplePcg2D(px, py, sampleIdx);
        return glm::vec2{
            (static_cast<float>(sx) + jitter.x) * grid.invGridX,
            (static_cast<float>(sy) + jitter.y) * grid.invGridY,
        };
    }
    case scene::SamplePattern::UniformGrid: {
        const uint32_t totalCells = static_cast<uint32_t>(grid.progressiveCells.size());
        if (totalCells == 0u) {
            return glm::vec2{0.5f, 0.5f};
        }
        const uint32_t baseCell = grid.progressiveCells[sampleIdx % totalCells];
        const uint32_t h = pixelHash(px, py);
        const uint32_t sx = (baseCell % grid.gridX + h % grid.gridX) % grid.gridX;
        const uint32_t sy =
            (baseCell / grid.gridX + pcgHash(h + 0x517cc1b7u) % grid.gridY) % grid.gridY;
        return glm::vec2{
            (static_cast<float>(sx) + 0.5f) * grid.invGridX,
            (static_cast<float>(sy) + 0.5f) * grid.invGridY,
        };
    }
    case scene::SamplePattern::Random:
        return samplePcg2D(px, py, sampleIdx);
    }
    return samplePcg2D(px, py, sampleIdx);
}

/// Independent low-discrepancy 2D lens sample in [0, 1)^2, algebraically decorrelated from R2's
/// cubic plastic constant and base-2 stratified grids, with a per-pixel Cranley-Patterson shift.
[[nodiscard]] glm::vec2 sampleLens2D(uint32_t px, uint32_t py, uint32_t sampleIdx) noexcept {
    constexpr double kInvPhi = 0.61803398874989484820;
    constexpr double kSqrt2Frac = 0.41421356237309504880;
    const uint32_t seed = pcgHash(px ^ pcgHash(py + 0x27d4eb2du) ^ pcgHash(kLensSeedOffset));
    const double shiftU = static_cast<double>(hashToUnitFloat(seed));
    const double shiftV = static_cast<double>(hashToUnitFloat(pcgHash(seed + 0x85ebca6bu)));
    const double n = static_cast<double>(sampleIdx + kLensSeedOffset);
    return glm::vec2{
        fractDoubleToUnitFloat(shiftU + n * kInvPhi),
        fractDoubleToUnitFloat(shiftV + n * kSqrt2Frac),
    };
}

/// Shirley-Chiu area-preserving concentric mapping from [0, 1)^2 to the unit disk.
[[nodiscard]] glm::vec2 sampleConcentricDisk(glm::vec2 u01) noexcept {
    const float sx = 2.0f * u01.x - 1.0f;
    const float sy = 2.0f * u01.y - 1.0f;
    if (sx == 0.0f && sy == 0.0f) {
        return glm::vec2{0.0f, 0.0f};
    }

    constexpr float kPiOver4 = std::numbers::pi_v<float> * 0.25f;
    constexpr float kPiOver2 = std::numbers::pi_v<float> * 0.5f;

    float r = 0.0f;
    float theta = 0.0f;
    if (std::abs(sx) > std::abs(sy)) {
        r = sx;
        theta = kPiOver4 * (sy / sx);
    } else {
        r = sy;
        theta = kPiOver2 - kPiOver4 * (sx / sy);
    }
    return glm::vec2{r * std::cos(theta), r * std::sin(theta)};
}

/// Perturbs a perspective pinhole ray through a thin circular aperture focused on a flat focal
/// plane at distance `focusDist` along `camForward`.
[[nodiscard]] core::Ray applyThinLensDof(const core::Ray& primary, glm::vec2 disk, float aperture,
                                         float focusDist, const glm::vec3& camForward,
                                         const glm::vec3& camRight,
                                         const glm::vec3& camUp) noexcept {
    const float cosAngle = std::max(glm::dot(primary.dir, camForward), 1e-4f);
    const glm::vec3 focalPoint = primary.origin + primary.dir * (focusDist / cosAngle);
    const glm::vec3 lensOffset = (disk.x * camRight + disk.y * camUp) * aperture;
    const glm::vec3 dofOrigin = primary.origin + lensOffset;
    return core::Ray{dofOrigin, glm::normalize(focalPoint - dofOrigin)};
}

[[nodiscard]] float effectiveFilterRadius(scene::ReconstructionFilter filter,
                                          float requestedRadius) noexcept {
    if (filter == scene::ReconstructionFilter::Box) {
        return 0.5f;
    }
    const float safeRadius = std::isfinite(requestedRadius) ? requestedRadius : 1.5f;
    const float minRadius =
        (filter == scene::ReconstructionFilter::Mitchell) ? kMinMitchellRadius : kMinFilterRadius;
    return std::clamp(safeRadius, minRadius, kMaxFilterRadius);
}

/// Evaluates the 1D separable pixel reconstruction kernel at signed offset `d` within `radius`.
[[nodiscard]] float evalFilter1D(scene::ReconstructionFilter filter, float d,
                                 float radius) noexcept {
    const float ad = std::abs(d);
    if (filter == scene::ReconstructionFilter::Box) {
        return (ad <= 0.5f) ? 1.0f : 0.0f;
    }

    const float r = std::clamp(radius, kMinFilterRadius, kMaxFilterRadius);
    if (ad > r) {
        return 0.0f;
    }

    const float t = ad / r;
    switch (filter) {
    case scene::ReconstructionFilter::Box:
        return (ad <= 0.5f) ? 1.0f : 0.0f;
    case scene::ReconstructionFilter::Tent:
        return std::max(0.0f, 1.0f - t);
    case scene::ReconstructionFilter::Gaussian: {
        const float falloff = std::exp(-2.0f * t * t * 2.0f) - std::exp(-4.0f);
        return std::max(0.0f, falloff);
    }
    case scene::ReconstructionFilter::BlackmanHarris: {
        constexpr float kPi = std::numbers::pi_v<float>;
        const float w = 0.35875f + 0.48829f * std::cos(kPi * t) +
                        0.14128f * std::cos(2.0f * kPi * t) + 0.01168f * std::cos(3.0f * kPi * t);
        return std::max(0.0f, w);
    }
    case scene::ReconstructionFilter::Mitchell: {
        // Mitchell-Netravali cubic (B = 1/3, C = 1/3) mapped onto x in [0, 2].
        constexpr float kB = 1.0f / 3.0f;
        constexpr float kC = 1.0f / 3.0f;
        const float x = 2.0f * t;
        const float x2 = x * x;
        const float x3 = x2 * x;
        if (x < 1.0f) {
            return ((12.0f - 9.0f * kB - 6.0f * kC) * x3 + (-18.0f + 12.0f * kB + 6.0f * kC) * x2 +
                    (6.0f - 2.0f * kB)) *
                   (1.0f / 6.0f);
        }
        if (x < 2.0f) {
            return ((-kB - 6.0f * kC) * x3 + (6.0f * kB + 30.0f * kC) * x2 +
                    (-12.0f * kB - 48.0f * kC) * x + (8.0f * kB + 24.0f * kC)) *
                   (1.0f / 6.0f);
        }
        return 0.0f;
    }
    }
    return 0.0f;
}

[[nodiscard]] float rec709Luminance(const glm::vec3& rgb) noexcept {
    return glm::dot(rgb, glm::vec3{0.2126f, 0.7152f, 0.0722f});
}

/// Maps adaptive sample ratio in [0, 1] to a linear-RGB false-color Viridis/Turbo-style ramp.
[[nodiscard]] glm::vec3 evaluateSampleHeatmap(float ratio) noexcept {
    const float t = std::clamp(ratio, 0.0f, 1.0f);
    constexpr glm::vec3 kNavy{0.04f, 0.08f, 0.25f};
    constexpr glm::vec3 kCyan{0.05f, 0.55f, 0.75f};
    constexpr glm::vec3 kGold{0.95f, 0.75f, 0.10f};
    constexpr glm::vec3 kCrimson{0.95f, 0.15f, 0.12f};

    if (t <= 0.35f) {
        return glm::mix(kNavy, kCyan, t / 0.35f);
    }
    if (t <= 0.70f) {
        return glm::mix(kCyan, kGold, (t - 0.35f) / 0.35f);
    }
    return glm::mix(kGold, kCrimson, (t - 0.70f) / 0.30f);
}

/// Slab ray-AABB early-out test over [tMin, tMax]; guards axis-parallel rays against 0*Inf NaNs.
[[nodiscard]] bool intersectAabb(const core::Ray& ray, const core::Aabb& box, float tMin,
                                 float tMax) noexcept {
    if (!box.valid()) {
        return false;
    }

    float tEnter = tMin;
    float tExit = tMax;
    for (int axis = 0; axis < 3; ++axis) {
        const float dirComp = ray.dir[axis];
        const float origComp = ray.origin[axis];
        if (std::abs(dirComp) < kAabbParallelEps) {
            if (origComp < box.min[axis] || origComp > box.max[axis]) {
                return false;
            }
            continue;
        }
        const float invDir = 1.0f / dirComp;
        float t0 = (box.min[axis] - origComp) * invDir;
        float t1 = (box.max[axis] - origComp) * invDir;
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        tEnter = std::max(tEnter, t0);
        tExit = std::min(tExit, t1);
        if (tEnter > tExit) {
            return false;
        }
    }
    return tExit >= tEnter;
}

/// Intersects a single compiled object in local canonical unit space without computing world
/// normals (deferred to the winning hit only).
[[nodiscard]] bool intersectCompiledObject(const CompiledObject& obj, const core::Ray& worldRay,
                                           float tMin, float tMax, float& outWorldT,
                                           glm::vec3& outLocalNormal, bool& outFrontFace) noexcept {
    const glm::vec3 localOrigin = glm::vec3{obj.invModelMatrix * glm::vec4{worldRay.origin, 1.0f}};
    const glm::vec3 localDirUnnorm = glm::vec3{obj.invModelMatrix * glm::vec4{worldRay.dir, 0.0f}};
    const float localDirLen = glm::length(localDirUnnorm);
    if (!std::isfinite(localDirLen) || localDirLen <= 0.0f) {
        return false;
    }

    const core::Ray localRay{localOrigin, localDirUnnorm / localDirLen};
    // Pad localTMin/localTMax by 1 ULP margin so float multiplication rounding cannot reject a
    // hit whose rescaled worldT = localHit.t / localDirLen lies inside [tMin, tMax].
    const float localTMin = std::isfinite(tMin) ? (tMin * localDirLen * 0.999999f) : tMin;
    const float localTMax = std::isfinite(tMax) ? (tMax * localDirLen * 1.000001f) : tMax;

    const scene::LocalHit localHit =
        scene::intersectUnitPrimitive(obj.primitive, localRay, localTMin, localTMax);
    if (!localHit.hit) {
        return false;
    }

    const float worldT = localHit.t / localDirLen;
    if (worldT < tMin || worldT > tMax) {
        return false;
    }

    outWorldT = worldT;
    outLocalNormal = localHit.normal;
    outFrontFace = localHit.frontFace;
    return true;
}

/// Finds the closest hit using front-to-back Binned-SAH BVH traversal (or linear AABB scan when
/// `useBvh == false` for A/B benchmarking and equivalence verification).
[[nodiscard]] SceneHit traceClosest(const SceneSnapshot& snapshot, const core::Ray& worldRay,
                                    float tMin, float tMax, bool useBvh,
                                    uint64_t& rayCount) noexcept {
    ++rayCount;

    float bestT = tMax;
    uint32_t bestObjIndex = std::numeric_limits<uint32_t>::max();
    const CompiledObject* bestObject = nullptr;
    glm::vec3 bestLocalNormal{0.0f, 1.0f, 0.0f};
    bool bestFrontFace = true;

    auto testObject = [&](uint32_t objIndex, float& currentBestT) noexcept {
        const CompiledObject& obj = snapshot.objects[objIndex];
        float worldT = 0.0f;
        glm::vec3 localNormal{0.0f, 1.0f, 0.0f};
        bool frontFace = true;
        if (intersectCompiledObject(obj, worldRay, tMin, currentBestT, worldT, localNormal,
                                    frontFace)) {
            if (worldT < currentBestT || (worldT == currentBestT && objIndex < bestObjIndex)) {
                currentBestT = worldT;
                bestObjIndex = objIndex;
                bestObject = &obj;
                bestLocalNormal = localNormal;
                bestFrontFace = frontFace;
            }
        }
    };

    const bool effectiveUseBvh =
        useBvh && !snapshot.bvh.empty() && snapshot.objects.size() >= kMinObjectsForBvh;
    if (effectiveUseBvh) {
        snapshot.bvh.traverseClosest(worldRay, tMin, bestT, testObject);
    } else {
        for (uint32_t i = 0; i < static_cast<uint32_t>(snapshot.objects.size()); ++i) {
            if (!intersectAabb(worldRay, snapshot.objects[i].worldAabb, tMin, bestT)) {
                continue;
            }
            testObject(i, bestT);
        }
    }

    SceneHit best{};
    if (bestObject == nullptr) {
        return best;
    }

    glm::vec3 worldNormal = bestObject->normalMatrix * bestLocalNormal;
    const float normalLenSq = glm::dot(worldNormal, worldNormal);
    if (normalLenSq > kZeroNormalSqEps) {
        worldNormal /= std::sqrt(normalLenSq);
    } else {
        worldNormal = -worldRay.dir;
    }
    // Guarantee the shading normal opposes the incoming ray even at extreme grazing angles.
    if (glm::dot(worldNormal, worldRay.dir) > 0.0f) {
        worldNormal = -worldNormal;
    }

    best.hit = true;
    best.t = bestT;
    best.position = worldRay.at(bestT);
    best.normal = worldNormal;
    best.frontFace = bestFrontFace;
    best.object = bestObject;
    return best;
}

/// Computes RGB shadow transmittance along `shadowRay` up to `maxT` in a SINGLE BVH traversal:
/// - Pure opaque scenes exit on the very first blocker (`traverseAnyHit`).
/// - Scenes with transmissive solids still abort immediately on ANY opaque blocker, and otherwise
///   accumulate front-face glass transmittance up to `kMaxGlassShadowInterfaces` solids.
[[nodiscard]] glm::vec3 traceShadow(const SceneSnapshot& snapshot, const core::Ray& shadowRay,
                                    float maxT, bool useBvh, uint64_t& rayCount) noexcept {
    ++rayCount;

    const bool effectiveUseBvh =
        useBvh && !snapshot.bvh.empty() && snapshot.objects.size() >= kMinObjectsForBvh;

    if (!snapshot.hasTransmissiveObjects) {
        auto isOpaqueBlocker = [&](uint32_t objIndex) noexcept -> bool {
            const CompiledObject& obj = snapshot.objects[objIndex];
            float worldT = 0.0f;
            glm::vec3 localNormal{0.0f};
            bool frontFace = true;
            return intersectCompiledObject(obj, shadowRay, kBaseRayBias, maxT, worldT, localNormal,
                                           frontFace);
        };

        bool occluded = false;
        if (effectiveUseBvh) {
            occluded = snapshot.bvh.traverseAnyHit(shadowRay, kBaseRayBias, maxT, isOpaqueBlocker);
        } else {
            for (uint32_t i = 0; i < static_cast<uint32_t>(snapshot.objects.size()); ++i) {
                if (!intersectAabb(shadowRay, snapshot.objects[i].worldAabb, kBaseRayBias, maxT)) {
                    continue;
                }
                if (isOpaqueBlocker(i)) {
                    occluded = true;
                    break;
                }
            }
        }
        return occluded ? glm::vec3{0.0f} : glm::vec3{1.0f};
    }

    glm::vec3 transmittance{1.0f};
    int glassHits = 0;

    auto testShadowObject = [&](uint32_t objIndex) noexcept -> bool {
        const CompiledObject& obj = snapshot.objects[objIndex];
        float worldT = 0.0f;
        glm::vec3 localNormal{0.0f};
        bool frontFace = true;
        if (!intersectCompiledObject(obj, shadowRay, kBaseRayBias, maxT, worldT, localNormal,
                                     frontFace)) {
            return false;
        }

        const float transmission = std::clamp(obj.material.transmission, 0.0f, 1.0f);
        if (transmission <= 1e-4f) {
            return true; // Opaque blocker: abort traversal immediately.
        }

        if (frontFace) {
            ++glassHits;
            if (glassHits > kMaxGlassShadowInterfaces) {
                return true;
            }
            const glm::vec3 tint =
                glm::clamp(obj.material.albedo, glm::vec3{0.08f}, glm::vec3{1.0f});
            transmittance *= transmission * tint;
            if (std::max({transmittance.r, transmittance.g, transmittance.b}) < 1e-3f) {
                return true;
            }
        }
        return false;
    };

    bool blocked = false;
    if (effectiveUseBvh) {
        blocked = snapshot.bvh.traverseAnyHit(shadowRay, kBaseRayBias, maxT, testShadowObject);
    } else {
        for (uint32_t i = 0; i < static_cast<uint32_t>(snapshot.objects.size()); ++i) {
            if (!intersectAabb(shadowRay, snapshot.objects[i].worldAabb, kBaseRayBias, maxT)) {
                continue;
            }
            if (testShadowObject(i)) {
                blocked = true;
                break;
            }
        }
    }

    return blocked ? glm::vec3{0.0f} : transmittance;
}

/// Evaluates miss environment color: C^1-continuous horizon-to-zenith sky gradient (zero step seam
/// at y = 0) or solid background, blended cleanly into fogColor when distance fog is enabled.
[[nodiscard]] glm::vec3 evaluateBackground(const core::Ray& ray,
                                           const RenderConfig& config) noexcept {
    glm::vec3 bg = config.backgroundColor;
    if (config.useSkyGradient) {
        const float y = std::clamp(ray.dir.y, -1.0f, 1.0f);
        const glm::vec3 groundColor = config.backgroundColor;
        const glm::vec3 horizonColor =
            glm::mix(config.backgroundColor, glm::vec3{0.32f, 0.38f, 0.48f}, 0.65f);
        const glm::vec3 zenithColor{0.06f, 0.13f, 0.28f};

        if (y < 0.0f) {
            const float t = std::clamp(-y * 3.0f, 0.0f, 1.0f);
            const float smooth = t * t * (3.0f - 2.0f * t);
            bg = glm::mix(horizonColor, groundColor, smooth);
        } else {
            const float zenithT = std::pow(y, 0.55f);
            bg = glm::mix(horizonColor, zenithColor, zenithT);
        }

        // Symmetric warm horizon glow across y = 0 so reflections and horizon never show a seam.
        const float horizonBand = std::exp(-std::abs(y) * 9.0f);
        bg += glm::vec3{0.06f, 0.045f, 0.03f} * horizonBand;
    }

    if (config.enableFog && std::isfinite(config.fogDensity) && config.fogDensity > 0.0f) {
        // Homogeneous atmospheric fog at infinite distance converges smoothly to fogColor.
        bg = config.fogColor;
    }
    return bg;
}

/// Recursive Whitted shader: Blinn-Phong direct lighting + hard/transmissive shadows + dielectric
/// Snell/Schlick Fresnel refraction + mirror reflection + optional exponential distance fog.
[[nodiscard]] glm::vec3 shadeRay(const SceneSnapshot& snapshot, const core::Ray& ray,
                                 const RenderConfig& config, uint32_t depth,
                                 uint32_t effectiveMaxDepth, float throughput,
                                 const std::atomic<bool>& cancelFlag, uint64_t& rayCount) noexcept {
    constexpr float kMinThroughput = 1e-3f;
    if (throughput < kMinThroughput || cancelFlag.load(std::memory_order_relaxed)) {
        return glm::vec3{0.0f};
    }

    const SceneHit hit =
        traceClosest(snapshot, ray, kBaseRayBias, std::numeric_limits<float>::infinity(),
                     config.useBvh, rayCount);
    if (!hit.hit) {
        return evaluateBackground(ray, config);
    }

    const scene::Material& mat = hit.object->material;
    const glm::vec3 albedo = glm::max(mat.albedo, glm::vec3{0.0f});
    const glm::vec3 specularColor = glm::max(mat.specular, glm::vec3{0.0f});
    const glm::vec3 emission = glm::max(mat.emission, glm::vec3{0.0f});
    const float shininess = std::clamp(mat.shininess, 2.0f, 512.0f);
    const float reflectivity = std::clamp(mat.reflectivity, 0.0f, 1.0f);
    const float transmission = std::clamp(mat.transmission, 0.0f, 1.0f);
    const float metallic = std::clamp(mat.metallic, 0.0f, 1.0f);
    const float ambientStrength = std::max(config.ambientStrength, 0.0f);

    const glm::vec3 N = hit.normal;
    const glm::vec3 V = -ray.dir;
    const float rayBias = kBaseRayBias * (1.0f + hit.t * 1e-3f);
    const glm::vec3 offsetPosAbove = hit.position + N * rayBias;
    const glm::vec3 offsetPosBelow = hit.position - N * rayBias;

    const bool isDielectric = config.enableRefractions && transmission > 1e-4f;
    const bool isInternalDielectricExit = isDielectric && !hit.frontFace;
    const float effectiveTransmission = isDielectric ? transmission : 0.0f;

    glm::vec3 direct{0.0f};
    // Skip opaque surface lighting when exiting the inside wall of a dielectric solid.
    if (!isInternalDielectricExit) {
        direct = albedo * ambientStrength * (1.0f - effectiveTransmission);

        for (const scene::Light& light : snapshot.lights) {
            if (!std::isfinite(light.intensity) || light.intensity <= 0.0f) {
                continue;
            }

            glm::vec3 L{0.0f, 1.0f, 0.0f};
            float atten = 1.0f;
            float shadowMaxT = std::numeric_limits<float>::infinity();

            if (light.type == scene::LightType::Point) {
                const glm::vec3 toLight = light.transform.position - hit.position;
                const float distSq = glm::dot(toLight, toLight);
                if (distSq < 1e-10f) {
                    continue;
                }
                const float dist = std::sqrt(distSq);
                L = toLight / dist;
                atten = 1.0f / (1.0f + 0.09f * dist + 0.032f * distSq);
                shadowMaxT = dist - rayBias;
            } else {
                L = -light.worldDirection();
            }

            const float ndotl = glm::dot(N, L);
            if (ndotl <= 0.0f) {
                continue;
            }

            glm::vec3 shadow{1.0f};
            if (config.enableShadows && shadowMaxT > kBaseRayBias) {
                shadow = traceShadow(snapshot, core::Ray{offsetPosAbove, L}, shadowMaxT,
                                     config.useBvh, rayCount);
                if (std::max({shadow.r, shadow.g, shadow.b}) <= 0.0f) {
                    continue;
                }
            }

            const glm::vec3 radiance =
                glm::max(light.color, glm::vec3{0.0f}) * light.intensity * atten * shadow;
            const glm::vec3 diffuse =
                albedo * ndotl * (1.0f - effectiveTransmission) * (1.0f - 0.5f * metallic);

            glm::vec3 specular{0.0f};
            const glm::vec3 halfVec = L + V;
            const float halfLenSq = glm::dot(halfVec, halfVec);
            if (halfLenSq > 1e-10f) {
                const glm::vec3 H = halfVec / std::sqrt(halfLenSq);
                const float ndoth = std::max(glm::dot(N, H), 0.0f);
                if (ndoth > 0.0f) {
                    specular = specularColor * std::pow(ndoth, shininess);
                }
            }

            direct += (diffuse + specular) * radiance;
        }
    }

    glm::vec3 color = direct;

    if (depth < effectiveMaxDepth) {
        bool reflectionTraced = false;
        glm::vec3 cachedReflection{0.0f};
        auto evaluateReflection = [&](float branchWeight) noexcept -> glm::vec3 {
            if (!reflectionTraced) {
                const glm::vec3 reflectDir = glm::normalize(glm::reflect(ray.dir, N));
                cachedReflection =
                    shadeRay(snapshot, core::Ray{offsetPosAbove, reflectDir}, config, depth + 1,
                             effectiveMaxDepth, throughput * branchWeight, cancelFlag, rayCount);
                reflectionTraced = true;
            }
            return cachedReflection;
        };

        if (isDielectric) {
            const float ior = std::max(mat.ior, 1.0001f);
            const float eta = hit.frontFace ? (1.0f / ior) : ior;
            const float cosI = std::clamp(glm::dot(V, N), 0.0f, 1.0f);
            const float sin2T = eta * eta * std::max(0.0f, 1.0f - cosI * cosI);

            glm::vec3 glassColor{0.0f};
            if (sin2T > 1.0f) {
                // Total Internal Reflection (TIR).
                glassColor = config.enableReflections ? evaluateReflection(1.0f) : glm::vec3{0.0f};
            } else {
                const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
                // Schlick Fresnel uses the cosine in the rarer medium so F -> 1 smoothly at TIR.
                const float cosFresnel = hit.frontFace ? cosI : cosT;
                const float f0Root = (1.0f - ior) / (1.0f + ior);
                const float f0 = f0Root * f0Root;
                const float oneMinusCos = 1.0f - cosFresnel;
                const float oneMinusCos2 = oneMinusCos * oneMinusCos;
                const float fresnel =
                    f0 + (1.0f - f0) * (oneMinusCos2 * oneMinusCos2 * oneMinusCos);

                const glm::vec3 refractDir =
                    glm::normalize(eta * ray.dir + (eta * cosI - cosT) * N);
                const glm::vec3 refracted = shadeRay(
                    snapshot, core::Ray{offsetPosBelow, refractDir}, config, depth + 1,
                    effectiveMaxDepth, throughput * (1.0f - fresnel), cancelFlag, rayCount);
                // Apply subtle body tint once on entry so exiting backfaces do not double-tint.
                const glm::vec3 glassTint =
                    hit.frontFace ? glm::mix(glm::vec3{1.0f}, albedo, 0.25f) : glm::vec3{1.0f};

                if (config.enableReflections) {
                    const glm::vec3 reflected = evaluateReflection(fresnel);
                    glassColor = fresnel * reflected + (1.0f - fresnel) * (refracted * glassTint);
                } else {
                    glassColor = refracted * glassTint;
                }
            }

            color = isInternalDielectricExit ? glassColor
                                             : glm::mix(color, glassColor, effectiveTransmission);
        }

        // Only blend explicit mirror reflectivity on non-internal surfaces, weighted by the
        // remaining opaque fraction (1 - effectiveTransmission) so glass is not double-reflected.
        const float mirrorWeight = reflectivity * (1.0f - effectiveTransmission);
        if (config.enableReflections && !isInternalDielectricExit && mirrorWeight > 1e-4f) {
            const glm::vec3 reflected = evaluateReflection(mirrorWeight);
            color = glm::mix(color, reflected, mirrorWeight);
        }
    }

    // Add self-emission after reflection/transmission blends so emissive objects stay luminous.
    if (!isInternalDielectricExit) {
        color += emission;
    }

    // Apply atmospheric distance fog only to exterior air segments (never inside solid glass).
    if (!isInternalDielectricExit && config.enableFog && std::isfinite(config.fogDensity) &&
        config.fogDensity > 0.0f) {
        float fogDist = hit.t;
        // Primary orthographic rays start on `position + forward * orthoNear` (default -500);
        // measure fog distance from the camera plane so ortho scenes do not wash out to 100% fog.
        if (depth == 0 && snapshot.camera.projection == scene::ProjectionType::Orthographic) {
            fogDist = std::max(0.0f, hit.t + snapshot.camera.orthoNear);
        }
        const float fogFactor =
            std::clamp(1.0f - std::exp(-config.fogDensity * fogDist), 0.0f, 1.0f);
        color = glm::mix(color, config.fogColor, fogFactor);
    }

    return color;
}

struct PixelRenderContext {
    const SceneSnapshot* snapshot = nullptr;
    const RenderConfig* config = nullptr;
    const std::atomic<bool>* cancelFlag = nullptr;
    SamplerGrid samplerGrid{};
    uint32_t spp = 1;
    uint32_t effectiveMaxDepth = 1;
    float invWidth = 1.0f;
    float invHeight = 1.0f;
    float aspect = 1.0f;
    float filterRadius = 0.5f;
    bool adaptiveActive = false;
    uint32_t minSamples = 1;
    float adaptiveThreshold = 0.015f;
    bool dofActive = false;
    float focusDist = 7.5f;
    float clampedAperture = 0.0f;

    // Precomputed primary-ray camera basis (avoids recomputing 9x sqrt + tan per primary ray).
    bool isPerspective = true;
    glm::vec3 camOrigin{0.0f};
    glm::vec3 camForward{0.0f, 0.0f, -1.0f};
    glm::vec3 camRight{1.0f, 0.0f, 0.0f};
    glm::vec3 camUp{0.0f, 1.0f, 0.0f};
    glm::vec3 camTopLeft{0.0f};
    glm::vec3 camStepU{0.0f};
    glm::vec3 camStepV{0.0f};

    [[nodiscard]] core::Ray makePrimaryRay(float sx, float sy) const noexcept {
        if (isPerspective) {
            return core::Ray{camOrigin, glm::normalize(camTopLeft + sx * camStepU + sy * camStepV)};
        }
        return core::Ray{camTopLeft + sx * camStepU + sy * camStepV, camForward};
    }
};

struct FilmSample {
    float sx = 0.0f;
    float sy = 0.0f;
    glm::vec3 color{0.0f};
};

struct LocalSplatPixel {
    double r = 0.0;
    double g = 0.0;
    double b = 0.0;
    double w = 0.0;
};

struct PixelResult {
    glm::vec3 color{0.0f};
    uint32_t samplesTaken = 0;
    bool aborted = false;
};

/// Traces all sub-pixel samples strictly inside [px, px + 1) x [py, py + 1).
/// When `outSamples != nullptr` (Film-Tile Splatting mode), appends each valid sample with its
/// exact continuous film coordinates so it can be splatted into neighboring pixels normalized by
/// `1 / outSamples->size()` (unbiased under Adaptive AA).
[[nodiscard]] PixelResult renderPixel(const PixelRenderContext& ctx, uint32_t px, uint32_t py,
                                      uint64_t& rayCount,
                                      std::vector<FilmSample>* outSamples) noexcept {
    PixelResult out{};
    if (outSamples != nullptr) {
        outSamples->clear();
    }

    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;

    if (ctx.spp == 1u && !ctx.dofActive) {
        const float sx = static_cast<float>(px) + 0.5f;
        const float sy = static_cast<float>(py) + 0.5f;
        const core::Ray primary = ctx.makePrimaryRay(sx, sy);
        const glm::vec3 sampleColor = shadeRay(snapshot, primary, config, 0, ctx.effectiveMaxDepth,
                                               1.0f, *ctx.cancelFlag, rayCount);
        if (std::isfinite(sampleColor.r) && std::isfinite(sampleColor.g) &&
            std::isfinite(sampleColor.b)) {
            out.color = glm::clamp(sampleColor, glm::vec3{0.0f}, glm::vec3{kMaxSampleRadiance});
        }
        out.samplesTaken = 1u;
    } else {
        glm::dvec3 colorSum{0.0};
        uint32_t validSamples = 0u;

        uint32_t lumCount = 0u;
        double lumMean = 0.0;
        double lumM2 = 0.0;

        for (uint32_t s = 0; s < ctx.spp; ++s) {
            if (ctx.cancelFlag->load(std::memory_order_relaxed)) {
                out.aborted = true;
                return out;
            }

            const glm::vec2 sub =
                generatePixelSample(config.samplePattern, px, py, s, ctx.samplerGrid);
            const float sx = static_cast<float>(px) + sub.x;
            const float sy = static_cast<float>(py) + sub.y;

            core::Ray primary = ctx.makePrimaryRay(sx, sy);
            if (ctx.dofActive) {
                const glm::vec2 disk = sampleConcentricDisk(sampleLens2D(px, py, s));
                primary = applyThinLensDof(primary, disk, ctx.clampedAperture, ctx.focusDist,
                                           ctx.camForward, ctx.camRight, ctx.camUp);
            }

            const glm::vec3 sampleColor =
                shadeRay(snapshot, primary, config, 0, ctx.effectiveMaxDepth, 1.0f, *ctx.cancelFlag,
                         rayCount);
            ++out.samplesTaken;

            if (std::isfinite(sampleColor.r) && std::isfinite(sampleColor.g) &&
                std::isfinite(sampleColor.b)) {
                const glm::vec3 clampedColor =
                    glm::clamp(sampleColor, glm::vec3{0.0f}, glm::vec3{kMaxSampleRadiance});
                if (outSamples != nullptr) {
                    outSamples->push_back(FilmSample{sx, sy, clampedColor});
                } else {
                    colorSum += glm::dvec3{clampedColor};
                }
                ++validSamples;

                if (ctx.adaptiveActive) {
                    const double lum = static_cast<double>(rec709Luminance(clampedColor));
                    ++lumCount;
                    const double delta = lum - lumMean;
                    lumMean += delta / static_cast<double>(lumCount);
                    const double delta2 = lum - lumMean;
                    lumM2 += delta * delta2;
                }
            }

            if (ctx.adaptiveActive && out.samplesTaken >= ctx.minSamples &&
                out.samplesTaken < ctx.spp && ((out.samplesTaken - ctx.minSamples) % 4u) == 0u &&
                lumCount >= 2u) {
                const float variance =
                    static_cast<float>(lumM2 / static_cast<double>(lumCount - 1u));
                const float meanLum = static_cast<float>(lumMean);
                const float sem =
                    std::sqrt(std::max(variance, 0.0f) / static_cast<float>(lumCount)) /
                    std::max(meanLum, 0.05f);
                if (sem < ctx.adaptiveThreshold) {
                    break;
                }
            }
        }

        if (outSamples == nullptr && validSamples > 0u) {
            const double invValid = 1.0 / static_cast<double>(validSamples);
            out.color = glm::vec3{colorSum * invValid};
        }
    }

    if (config.showSampleHeatmap) {
        const float ratio = static_cast<float>(out.samplesTaken) / static_cast<float>(ctx.spp);
        out.color = evaluateSampleHeatmap(ratio);
    }

    return out;
}

/// Splats all valid samples from one source pixel into the padded local tile accumulator,
/// normalizing each sample by `1 / samples.size()` so variable Adaptive AA sample counts never
/// over-weight high-SPP edge pixels relative to smooth neighbors.
void splatPixelSamples(const std::vector<FilmSample>& samples, scene::ReconstructionFilter filter,
                       float filterRadius, uint32_t rx0, uint32_t ry0, uint32_t rx1, uint32_t ry1,
                       uint32_t regW, std::vector<LocalSplatPixel>& localSplat) noexcept {
    if (samples.empty() || rx0 >= rx1 || ry0 >= ry1) {
        return;
    }

    constexpr size_t kMaxFilterTaps = 8;
    const double invSampleCount = 1.0 / static_cast<double>(samples.size());
    const int minXBound = static_cast<int>(rx0);
    const int maxXBound = static_cast<int>(rx1) - 1;
    const int minYBound = static_cast<int>(ry0);
    const int maxYBound = static_cast<int>(ry1) - 1;

    std::array<float, kMaxFilterTaps> wxBuf{};
    std::array<float, kMaxFilterTaps> wyBuf{};

    for (const FilmSample& sample : samples) {
        const int qxMin = std::clamp(static_cast<int>(std::ceil(sample.sx - 0.5f - filterRadius)),
                                     minXBound, maxXBound);
        const int qxMax = std::clamp(static_cast<int>(std::floor(sample.sx - 0.5f + filterRadius)),
                                     minXBound, maxXBound);
        const int qyMin = std::clamp(static_cast<int>(std::ceil(sample.sy - 0.5f - filterRadius)),
                                     minYBound, maxYBound);
        const int qyMax = std::clamp(static_cast<int>(std::floor(sample.sy - 0.5f + filterRadius)),
                                     minYBound, maxYBound);
        if (qxMin > qxMax || qyMin > qyMax) {
            continue;
        }

        const size_t countX = std::min(kMaxFilterTaps, static_cast<size_t>(qxMax - qxMin + 1));
        const size_t countY = std::min(kMaxFilterTaps, static_cast<size_t>(qyMax - qyMin + 1));

        for (size_t ix = 0; ix < countX; ++ix) {
            const float dx = sample.sx - (static_cast<float>(qxMin + static_cast<int>(ix)) + 0.5f);
            wxBuf[ix] = evalFilter1D(filter, dx, filterRadius);
        }
        for (size_t iy = 0; iy < countY; ++iy) {
            const float dy = sample.sy - (static_cast<float>(qyMin + static_cast<int>(iy)) + 0.5f);
            wyBuf[iy] = evalFilter1D(filter, dy, filterRadius);
        }

        const double sr = static_cast<double>(sample.color.r);
        const double sg = static_cast<double>(sample.color.g);
        const double sb = static_cast<double>(sample.color.b);

        for (size_t iy = 0; iy < countY; ++iy) {
            const double wyScaled = static_cast<double>(wyBuf[iy]) * invSampleCount;
            if (wyScaled == 0.0) {
                continue;
            }
            const size_t rowBase = static_cast<size_t>(qyMin + static_cast<int>(iy) - minYBound) *
                                   static_cast<size_t>(regW);
            const size_t colStart = static_cast<size_t>(qxMin - minXBound);

            for (size_t ix = 0; ix < countX; ++ix) {
                const double w = wyScaled * static_cast<double>(wxBuf[ix]);
                if (w == 0.0) {
                    continue;
                }
                LocalSplatPixel& acc = localSplat[rowBase + colStart + ix];
                acc.r += w * sr;
                acc.g += w * sg;
                acc.b += w * sb;
                acc.w += w;
            }
        }
    }
}

} // namespace

/// Shared lock-free film accumulation buffer using associative atomic int64 fixed-point totals so
/// all worker threads splat concurrently with zero global mutex contention while remaining
/// bit-for-bit identical across any thread count and schedule.
/// Uses raw RAII storage so worker threads fault & zero pages in parallel during Phase 0 instead
/// of stalling the main thread on single-threaded OS VM faults.
struct WhittedCpuEngine::FilmSplatBuffer {
    struct AtomicFixedPixel {
        std::atomic<int64_t> r;
        std::atomic<int64_t> g;
        std::atomic<int64_t> b;
        std::atomic<int64_t> w;
    };
    static_assert(std::is_trivially_destructible_v<AtomicFixedPixel>,
                  "AtomicFixedPixel must be trivially destructible for raw RAII storage");

    uint32_t width = 0;
    uint32_t height = 0;
    size_t pixelCount = 0;
    AtomicFixedPixel* pixels = nullptr;

    FilmSplatBuffer(uint32_t w, uint32_t h)
        : width(w), height(h), pixelCount(static_cast<size_t>(w) * static_cast<size_t>(h)) {
        if (pixelCount > 0u) {
            pixels = static_cast<AtomicFixedPixel*>(
                ::operator new[](pixelCount * sizeof(AtomicFixedPixel),
                                 std::align_val_t{alignof(AtomicFixedPixel)}));
        }
    }

    ~FilmSplatBuffer() {
        if (pixels != nullptr) {
            ::operator delete[](pixels, std::align_val_t{alignof(AtomicFixedPixel)});
            pixels = nullptr;
        }
    }

    FilmSplatBuffer(const FilmSplatBuffer&) = delete;
    FilmSplatBuffer& operator=(const FilmSplatBuffer&) = delete;

    void zeroRange(size_t begin, size_t end) noexcept {
        for (size_t i = begin; i < end; ++i) {
            ::new (static_cast<void*>(&pixels[i])) AtomicFixedPixel{};
            pixels[i].r.store(0, std::memory_order_relaxed);
            pixels[i].g.store(0, std::memory_order_relaxed);
            pixels[i].b.store(0, std::memory_order_relaxed);
            pixels[i].w.store(0, std::memory_order_relaxed);
        }
    }

    [[nodiscard]] glm::vec3 resolvePixel(size_t idx) const noexcept {
        const double totalW = static_cast<double>(pixels[idx].w.load(std::memory_order_relaxed)) *
                              kInvWeightFixedScale;
        if (totalW <= 1e-9) {
            return glm::vec3{0.0f};
        }
        const double invW = kInvRgbFixedScale / totalW;
        return glm::max(
            glm::vec3{
                static_cast<float>(
                    static_cast<double>(pixels[idx].r.load(std::memory_order_relaxed)) * invW),
                static_cast<float>(
                    static_cast<double>(pixels[idx].g.load(std::memory_order_relaxed)) * invW),
                static_cast<float>(
                    static_cast<double>(pixels[idx].b.load(std::memory_order_relaxed)) * invW),
            },
            glm::vec3{0.0f});
    }
};

WhittedCpuEngine::~WhittedCpuEngine() {
    cancel();
    wait();
}

core::Result<void> WhittedCpuEngine::startRender(std::shared_ptr<const SceneSnapshot> snapshot,
                                                 const RenderConfig& config,
                                                 scene::Framebuffer& targetFramebuffer) {
    constexpr uint32_t kMaxRenderDimension = 16384u;
    if (!snapshot) {
        return core::Result<void>::err("Cannot start render: scene snapshot is null.");
    }
    if (config.width == 0 || config.height == 0) {
        return core::Result<void>::err("Cannot start render: image width and height must be > 0.");
    }
    if (config.width > kMaxRenderDimension || config.height > kMaxRenderDimension) {
        return core::Result<void>::err("Cannot start render: resolution exceeds maximum (" +
                                       std::to_string(kMaxRenderDimension) + "px).");
    }

    std::scoped_lock lifecycleLock(m_lifecycleMutex);
    if (m_running.load(std::memory_order_acquire)) {
        return core::Result<void>::err("Cannot start render: a render is already in progress.");
    }

    // Join any completed worker threads from a previous run before mutating m_tiles / m_workers.
    joinWorkersLocked();

    try {
        targetFramebuffer.resize(config.width, config.height);
        targetFramebuffer.clear(config.backgroundColor, config.exposure, config.acesToneMap);

        const uint32_t clampedTileSize = std::clamp(config.tileSize, kMinTileSize, kMaxTileSize);
        m_tiles.clear();
        const uint32_t tilesX = 1u + (config.width - 1u) / clampedTileSize;
        const uint32_t tilesY = 1u + (config.height - 1u) / clampedTileSize;
        m_tiles.reserve(static_cast<size_t>(tilesX) * static_cast<size_t>(tilesY));

        for (uint32_t ty = 0; ty < tilesY; ++ty) {
            const uint32_t y0 = ty * clampedTileSize;
            const uint32_t tileH = std::min(clampedTileSize, config.height - y0);
            for (uint32_t tx = 0; tx < tilesX; ++tx) {
                const uint32_t x0 = tx * clampedTileSize;
                const uint32_t tileW = std::min(clampedTileSize, config.width - x0);
                m_tiles.push_back(TileRect{x0, y0, tileW, tileH});
            }
        }

        // Order tiles center-outward so hero objects near the center of the frame resolve first.
        const double imgCenterX = 0.5 * static_cast<double>(config.width);
        const double imgCenterY = 0.5 * static_cast<double>(config.height);
        std::sort(m_tiles.begin(), m_tiles.end(),
                  [imgCenterX, imgCenterY](const TileRect& a, const TileRect& b) noexcept {
                      const double ax = static_cast<double>(a.x0) +
                                        0.5 * static_cast<double>(a.width) - imgCenterX;
                      const double ay = static_cast<double>(a.y0) +
                                        0.5 * static_cast<double>(a.height) - imgCenterY;
                      const double bx = static_cast<double>(b.x0) +
                                        0.5 * static_cast<double>(b.width) - imgCenterX;
                      const double by = static_cast<double>(b.y0) +
                                        0.5 * static_cast<double>(b.height) - imgCenterY;
                      const double distA = ax * ax + ay * ay;
                      const double distB = bx * bx + by * by;
                      if (distA != distB) {
                          return distA < distB;
                      }
                      if (a.y0 != b.y0) {
                          return a.y0 < b.y0;
                      }
                      return a.x0 < b.x0;
                  });

        const uint32_t hwThreads = std::max(1u, std::thread::hardware_concurrency());
        const uint32_t requestedThreads = (config.threadCount > 0) ? config.threadCount : hwThreads;
        const uint32_t numThreads = std::max(
            1u, std::min<uint32_t>(requestedThreads, static_cast<uint32_t>(m_tiles.size())));

        // Reset cancellation & atomic progress counters under m_stateMutex before publishing
        // m_running = true so concurrent cancel() and progress() never race or see torn state.
        // Hold +1 sentinel in m_activeWorkers until all threads spawn so partial-launch rollback
        // cannot race with a worker clearing m_running early.
        m_cancelRequested.store(false, std::memory_order_release);
        m_nextClearChunk.store(0, std::memory_order_relaxed);
        m_phase0Remaining.store(numThreads + 1u, std::memory_order_release);
        m_nextTile.store(0, std::memory_order_relaxed);
        m_nextSeamTile.store(0, std::memory_order_relaxed);
        m_phase1Remaining.store(numThreads + 1u, std::memory_order_release);
        m_activeWorkers.store(numThreads + 1u, std::memory_order_release);
        {
            std::scoped_lock lock(m_stateMutex);
            m_tilesCompleted.store(0, std::memory_order_relaxed);
            m_tilesTotal.store(static_cast<uint32_t>(m_tiles.size()), std::memory_order_release);
            m_raysCast.store(0, std::memory_order_relaxed);
            m_samplesEvaluated.store(0, std::memory_order_relaxed);
            m_pixelsCompleted.store(0, std::memory_order_relaxed);
            m_state = RenderState::Running;
            m_startTime = std::chrono::steady_clock::now();
            m_finalElapsedMs = 0.0;
            m_errorMessage.clear();
        }
        m_running.store(true, std::memory_order_release);

        const uint32_t clampedSpp = std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
        const bool dofActive = config.enableDof && std::isfinite(config.aperture) &&
                               config.aperture > 1e-5f &&
                               snapshot->camera.projection == scene::ProjectionType::Perspective;
        const bool useFilmSplatting =
            !config.showSampleHeatmap && (clampedSpp > 1u || dofActive) &&
            config.reconstructionFilter != scene::ReconstructionFilter::Box;
        std::shared_ptr<FilmSplatBuffer> splatBuffer;
        if (useFilmSplatting) {
            if (!m_cachedSplatBuffer || m_cachedSplatBuffer->width != config.width ||
                m_cachedSplatBuffer->height != config.height) {
                m_cachedSplatBuffer =
                    std::make_shared<FilmSplatBuffer>(config.width, config.height);
            }
            splatBuffer = m_cachedSplatBuffer;
        }

        m_workers.reserve(numThreads);
        for (uint32_t i = 0; i < numThreads; ++i) {
            m_workers.emplace_back(&WhittedCpuEngine::workerLoop, this, snapshot, config,
                                   &targetFramebuffer, splatBuffer);
        }

        // Release Phase 0 and Phase 1 barrier sentinels.
        if (m_phase0Remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            m_phase0Remaining.notify_all();
        }
        if (m_phase1Remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            m_phase1Remaining.notify_all();
        }

        // Release launch sentinel; if every worker already finished, finalize cleanly here.
        if (m_activeWorkers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const auto now = std::chrono::steady_clock::now();
            const bool wasCancelled = m_cancelRequested.load(std::memory_order_acquire);
            {
                std::scoped_lock lock(m_stateMutex);
                m_finalElapsedMs =
                    std::chrono::duration<double, std::milli>(now - m_startTime).count();
                m_state = wasCancelled ? RenderState::Cancelled : RenderState::Completed;
            }
            m_running.store(false, std::memory_order_release);
        }
    } catch (const std::exception& ex) {
        m_cancelRequested.store(true, std::memory_order_release);
        m_phase0Remaining.store(0, std::memory_order_release);
        m_phase0Remaining.notify_all();
        m_phase1Remaining.store(0, std::memory_order_release);
        m_phase1Remaining.notify_all();
        joinWorkersLocked();
        m_activeWorkers.store(0, std::memory_order_release);
        std::string errMsg = std::string{"Failed to start render: "} + ex.what();
        {
            std::scoped_lock lock(m_stateMutex);
            m_state = RenderState::Failed;
            m_errorMessage = errMsg;
        }
        m_running.store(false, std::memory_order_release);
        return core::Result<void>::err(std::move(errMsg));
    }

    return core::Result<void>::ok();
}

void WhittedCpuEngine::cancel() noexcept {
    m_cancelRequested.store(true, std::memory_order_release);
    m_phase0Remaining.notify_all();
    m_phase1Remaining.notify_all();
}

void WhittedCpuEngine::wait() {
    std::scoped_lock lifecycleLock(m_lifecycleMutex);
    joinWorkersLocked();
}

RenderProgress WhittedCpuEngine::progress() const {
    RenderProgress out;
    {
        std::scoped_lock lock(m_stateMutex);
        out.state = m_state;
        out.errorMessage = m_errorMessage;
        if (m_state == RenderState::Running) {
            const auto now = std::chrono::steady_clock::now();
            out.elapsedMs = std::chrono::duration<double, std::milli>(now - m_startTime).count();
        } else {
            out.elapsedMs = m_finalElapsedMs;
        }
        // Reading atomic progress counters after acquiring m_stateMutex guarantees that once
        // state == Completed, all final tile, ray, and sample counts from every worker are visible.
        out.tilesCompleted = m_tilesCompleted.load(std::memory_order_acquire);
        out.tilesTotal = m_tilesTotal.load(std::memory_order_acquire);
        out.raysCast = m_raysCast.load(std::memory_order_acquire);
        out.samplesEvaluated = m_samplesEvaluated.load(std::memory_order_acquire);
        out.pixelsCompleted = m_pixelsCompleted.load(std::memory_order_acquire);
    }
    return out;
}

void WhittedCpuEngine::workerLoop(std::shared_ptr<const SceneSnapshot> snapshot,
                                  RenderConfig config, scene::Framebuffer* framebuffer,
                                  std::shared_ptr<FilmSplatBuffer> splatBuffer) {
    PixelRenderContext pixelCtx{};
    pixelCtx.snapshot = snapshot.get();
    pixelCtx.config = &config;
    pixelCtx.cancelFlag = &m_cancelRequested;
    pixelCtx.spp = std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
    pixelCtx.effectiveMaxDepth = std::min(config.maxDepth, kHardMaxDepth);
    pixelCtx.invWidth = 1.0f / static_cast<float>(config.width);
    pixelCtx.invHeight = 1.0f / static_cast<float>(config.height);
    pixelCtx.aspect = static_cast<float>(config.width) / static_cast<float>(config.height);
    pixelCtx.filterRadius = effectiveFilterRadius(config.reconstructionFilter, config.filterRadius);
    pixelCtx.adaptiveActive = config.adaptiveSampling && pixelCtx.spp > 1u;
    pixelCtx.minSamples = pixelCtx.adaptiveActive
                              ? std::clamp(config.minAdaptiveSamples, 2u, pixelCtx.spp)
                              : pixelCtx.spp;
    pixelCtx.adaptiveThreshold = std::isfinite(config.adaptiveThreshold)
                                     ? std::max(config.adaptiveThreshold, 1e-5f)
                                     : 0.015f;
    pixelCtx.dofActive = config.enableDof && std::isfinite(config.aperture) &&
                         config.aperture > 1e-5f &&
                         snapshot->camera.projection == scene::ProjectionType::Perspective;
    pixelCtx.focusDist = std::isfinite(config.focusDistance)
                             ? std::max(config.focusDistance, kMinFocusDistance)
                             : 7.5f;
    pixelCtx.clampedAperture =
        std::isfinite(config.aperture) ? std::clamp(config.aperture, 0.0f, kMaxAperture) : 0.0f;
    pixelCtx.camOrigin = snapshot->camera.position;
    pixelCtx.camForward = snapshot->camera.forward();
    pixelCtx.camRight = snapshot->camera.right();
    pixelCtx.camUp = snapshot->camera.orthoUp();
    pixelCtx.isPerspective = (snapshot->camera.projection == scene::ProjectionType::Perspective);
    if (pixelCtx.isPerspective) {
        const float fovDeg = std::isfinite(snapshot->camera.fovYDeg)
                                 ? std::clamp(snapshot->camera.fovYDeg, 1.0f, 179.0f)
                                 : 45.0f;
        const float halfH = std::tan(0.5f * fovDeg * core::kDegToRad);
        const float halfW = halfH * pixelCtx.aspect;
        pixelCtx.camTopLeft =
            pixelCtx.camForward - halfW * pixelCtx.camRight + halfH * pixelCtx.camUp;
        pixelCtx.camStepU = (2.0f * halfW * pixelCtx.invWidth) * pixelCtx.camRight;
        pixelCtx.camStepV = (-2.0f * halfH * pixelCtx.invHeight) * pixelCtx.camUp;
    } else {
        const float halfH = std::isfinite(snapshot->camera.orthoHalfHeight)
                                ? std::max(snapshot->camera.orthoHalfHeight, core::kMinScale)
                                : core::kMinScale;
        const float halfW = halfH * pixelCtx.aspect;
        const float orthoNear =
            std::isfinite(snapshot->camera.orthoNear) ? snapshot->camera.orthoNear : -500.0f;
        pixelCtx.camTopLeft = pixelCtx.camOrigin + pixelCtx.camForward * orthoNear -
                              halfW * pixelCtx.camRight + halfH * pixelCtx.camUp;
        pixelCtx.camStepU = (2.0f * halfW * pixelCtx.invWidth) * pixelCtx.camRight;
        pixelCtx.camStepV = (-2.0f * halfH * pixelCtx.invHeight) * pixelCtx.camUp;
    }

    if (config.samplePattern == scene::SamplePattern::Stratified ||
        config.samplePattern == scene::SamplePattern::UniformGrid) {
        pixelCtx.samplerGrid = buildSamplerGrid(pixelCtx.spp);
    }

    const uint32_t clampedTileSize = std::clamp(config.tileSize, kMinTileSize, kMaxTileSize);
    const bool useSplatting = (splatBuffer != nullptr);
    const int filterPad =
        useSplatting ? static_cast<int>(std::floor(pixelCtx.filterRadius + 0.5f)) : 0;

    std::vector<glm::vec3> tileLinear;
    std::vector<FilmSample> pixelSamples;
    std::vector<LocalSplatPixel> localSplat;
    std::vector<uint8_t> seamMask;

    tileLinear.reserve(static_cast<size_t>(clampedTileSize) * static_cast<size_t>(clampedTileSize));
    if (useSplatting) {
        const size_t maxRegSide =
            static_cast<size_t>(clampedTileSize) + 2u * static_cast<size_t>(filterPad);
        pixelSamples.reserve(pixelCtx.spp);
        localSplat.reserve(maxRegSide * maxRegSide);
        seamMask.reserve(static_cast<size_t>(clampedTileSize) *
                         static_cast<size_t>(clampedTileSize));
    }

    const uint32_t totalTiles = static_cast<uint32_t>(m_tiles.size());

    // Phase 0 (splatting only): zero & fault FilmSplatBuffer pages in parallel across all workers.
    if (useSplatting) {
        constexpr size_t kClearChunkPixels = 32768u;
        const size_t totalPixels = splatBuffer->pixelCount;
        const uint32_t totalChunks =
            (totalPixels > 0u)
                ? static_cast<uint32_t>((totalPixels + kClearChunkPixels - 1u) / kClearChunkPixels)
                : 0u;
        while (!m_cancelRequested.load(std::memory_order_acquire)) {
            const uint32_t chunkIdx = m_nextClearChunk.fetch_add(1, std::memory_order_relaxed);
            if (chunkIdx >= totalChunks) {
                break;
            }
            const size_t begin = static_cast<size_t>(chunkIdx) * kClearChunkPixels;
            const size_t end = std::min(totalPixels, begin + kClearChunkPixels);
            splatBuffer->zeroRange(begin, end);
        }
        if (m_phase0Remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            m_phase0Remaining.notify_all();
        }
        uint32_t rem0 = m_phase0Remaining.load(std::memory_order_acquire);
        while (rem0 != 0u && !m_cancelRequested.load(std::memory_order_acquire)) {
            m_phase0Remaining.wait(rem0, std::memory_order_acquire);
            rem0 = m_phase0Remaining.load(std::memory_order_acquire);
        }
    }

    while (!m_cancelRequested.load(std::memory_order_acquire)) {
        const uint32_t tileIdx = m_nextTile.fetch_add(1, std::memory_order_relaxed);
        if (tileIdx >= totalTiles) {
            break;
        }

        const TileRect tile = m_tiles[tileIdx];

        uint32_t rx0 = tile.x0;
        uint32_t ry0 = tile.y0;
        uint32_t rx1 = tile.x0 + tile.width;
        uint32_t ry1 = tile.y0 + tile.height;
        uint32_t regW = tile.width;
        uint32_t regH = tile.height;

        if (useSplatting) {
            rx0 = static_cast<uint32_t>(std::max(0, static_cast<int>(tile.x0) - filterPad));
            ry0 = static_cast<uint32_t>(std::max(0, static_cast<int>(tile.y0) - filterPad));
            rx1 = std::min(config.width, tile.x0 + tile.width + static_cast<uint32_t>(filterPad));
            ry1 = std::min(config.height, tile.y0 + tile.height + static_cast<uint32_t>(filterPad));
            regW = rx1 - rx0;
            regH = ry1 - ry0;
            localSplat.assign(static_cast<size_t>(regW) * static_cast<size_t>(regH),
                              LocalSplatPixel{});
        } else {
            tileLinear.resize(static_cast<size_t>(tile.width) * static_cast<size_t>(tile.height));
        }

        uint64_t tileRays = 0;
        uint64_t tileSamples = 0;
        uint64_t tilePixels = 0;
        bool aborted = false;

        for (uint32_t ty = 0; ty < tile.height; ++ty) {
            if (m_cancelRequested.load(std::memory_order_acquire)) {
                aborted = true;
                break;
            }

            const uint32_t py = tile.y0 + ty;
            const size_t rowOffset = static_cast<size_t>(ty) * static_cast<size_t>(tile.width);

            for (uint32_t tx = 0; tx < tile.width; ++tx) {
                const uint32_t px = tile.x0 + tx;
                const PixelResult pxResult =
                    renderPixel(pixelCtx, px, py, tileRays, useSplatting ? &pixelSamples : nullptr);
                if (pxResult.aborted) {
                    aborted = true;
                    break;
                }
                if (useSplatting) {
                    splatPixelSamples(pixelSamples, config.reconstructionFilter,
                                      pixelCtx.filterRadius, rx0, ry0, rx1, ry1, regW, localSplat);
                } else {
                    tileLinear[rowOffset + tx] = pxResult.color;
                }
                tileSamples += static_cast<uint64_t>(pxResult.samplesTaken);
                ++tilePixels;
            }
            if (aborted) {
                break;
            }
        }

        m_raysCast.fetch_add(tileRays, std::memory_order_release);
        m_samplesEvaluated.fetch_add(tileSamples, std::memory_order_release);
        m_pixelsCompleted.fetch_add(tilePixels, std::memory_order_release);
        if (aborted) {
            break;
        }

        if (useSplatting) {
            const size_t imgWidth = static_cast<size_t>(splatBuffer->width);
            const uint32_t padU = static_cast<uint32_t>(std::max(filterPad, 0));

            // Bounds of pixels strictly interior to this tile (unreachable by any neighbor tile).
            const uint32_t intX0 = (tile.x0 > 0u) ? (tile.x0 + padU) : tile.x0;
            const uint32_t intY0 = (tile.y0 > 0u) ? (tile.y0 + padU) : tile.y0;
            const uint32_t intX1 = (tile.x0 + tile.width < config.width && tile.width > padU)
                                       ? (tile.x0 + tile.width - padU)
                                       : (tile.x0 + tile.width);
            const uint32_t intY1 = (tile.y0 + tile.height < config.height && tile.height > padU)
                                       ? (tile.y0 + tile.height - padU)
                                       : (tile.y0 + tile.height);

            // 1. Atomic-splat ONLY seam/halo pixels (~23%) into FilmSplatBuffer; the 77% interior
            // is strictly owned by this tile and resolves straight out of L1 cache without atomics.
            for (uint32_t ly = 0; ly < regH; ++ly) {
                const uint32_t py = ry0 + ly;
                const bool yInterior = (py >= intY0 && py < intY1);
                const size_t localRow = static_cast<size_t>(ly) * static_cast<size_t>(regW);
                const size_t imgRow = static_cast<size_t>(py) * imgWidth + static_cast<size_t>(rx0);
                for (uint32_t lx = 0; lx < regW; ++lx) {
                    const uint32_t px = rx0 + lx;
                    if (yInterior && px >= intX0 && px < intX1) {
                        continue;
                    }
                    const LocalSplatPixel& src = localSplat[localRow + lx];
                    if (src.w == 0.0 && src.r == 0.0 && src.g == 0.0 && src.b == 0.0) {
                        continue;
                    }
                    FilmSplatBuffer::AtomicFixedPixel& dst = splatBuffer->pixels[imgRow + lx];
                    dst.r.fetch_add(static_cast<int64_t>(std::llround(src.r * kRgbFixedScale)),
                                    std::memory_order_relaxed);
                    dst.g.fetch_add(static_cast<int64_t>(std::llround(src.g * kRgbFixedScale)),
                                    std::memory_order_relaxed);
                    dst.b.fetch_add(static_cast<int64_t>(std::llround(src.b * kRgbFixedScale)),
                                    std::memory_order_relaxed);
                    dst.w.fetch_add(static_cast<int64_t>(std::llround(src.w * kWeightFixedScale)),
                                    std::memory_order_relaxed);
                }
            }

            // 2. Resolve this tile's 32x32 core immediately (interior straight from L1 localSplat,
            // seam pixels previewed from atomic splatBuffer and finalized in Phase 2).
            tileLinear.resize(static_cast<size_t>(tile.width) * static_cast<size_t>(tile.height));
            for (uint32_t ty = 0; ty < tile.height; ++ty) {
                const uint32_t py = tile.y0 + ty;
                const bool yInterior = (py >= intY0 && py < intY1);
                const size_t tileRow = static_cast<size_t>(ty) * static_cast<size_t>(tile.width);
                const size_t localRow = static_cast<size_t>(py - ry0) * static_cast<size_t>(regW);
                const size_t imgRow =
                    static_cast<size_t>(py) * imgWidth + static_cast<size_t>(tile.x0);
                for (uint32_t tx = 0; tx < tile.width; ++tx) {
                    const uint32_t px = tile.x0 + tx;
                    if (yInterior && px >= intX0 && px < intX1) {
                        const LocalSplatPixel& src = localSplat[localRow + (px - rx0)];
                        glm::vec3 color{0.0f};
                        if (src.w > 1e-9) {
                            const double invW = 1.0 / src.w;
                            color = glm::max(glm::vec3{static_cast<float>(src.r * invW),
                                                       static_cast<float>(src.g * invW),
                                                       static_cast<float>(src.b * invW)},
                                             glm::vec3{0.0f});
                        }
                        tileLinear[tileRow + tx] = color;
                    } else {
                        tileLinear[tileRow + tx] = splatBuffer->resolvePixel(imgRow + tx);
                    }
                }
            }
            framebuffer->writeTile(tile.x0, tile.y0, tile.width, tile.height, tileLinear,
                                   config.exposure, config.acesToneMap);
        } else {
            framebuffer->writeTile(tile.x0, tile.y0, tile.width, tile.height, tileLinear,
                                   config.exposure, config.acesToneMap);
        }
        m_tilesCompleted.fetch_add(1, std::memory_order_release);
    }

    // Release Phase 1 barrier.
    if (m_phase1Remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        m_phase1Remaining.notify_all();
    }

    // Phase 2 (splatting only): wait until all tiles have merged their atomic splats, then refresh
    // only the thin 2-3px tile border bands in parallel so every cross-tile seam is bit-exact.
    if (useSplatting && !m_cancelRequested.load(std::memory_order_acquire)) {
        uint32_t rem = m_phase1Remaining.load(std::memory_order_acquire);
        while (rem != 0u && !m_cancelRequested.load(std::memory_order_acquire)) {
            m_phase1Remaining.wait(rem, std::memory_order_acquire);
            rem = m_phase1Remaining.load(std::memory_order_acquire);
        }

        if (!m_cancelRequested.load(std::memory_order_acquire)) {
            const size_t imgWidth = static_cast<size_t>(splatBuffer->width);
            const uint32_t padU = static_cast<uint32_t>(std::max(filterPad, 0));

            while (!m_cancelRequested.load(std::memory_order_acquire)) {
                const uint32_t tileIdx = m_nextSeamTile.fetch_add(1, std::memory_order_relaxed);
                if (tileIdx >= totalTiles) {
                    break;
                }

                const TileRect tile = m_tiles[tileIdx];
                const size_t tileCount =
                    static_cast<size_t>(tile.width) * static_cast<size_t>(tile.height);
                tileLinear.resize(tileCount);
                seamMask.assign(tileCount, 0u);

                const bool hasLeftSeam = tile.x0 > 0u;
                const bool hasRightSeam = (tile.x0 + tile.width) < config.width;
                const bool hasTopSeam = tile.y0 > 0u;
                const bool hasBottomSeam = (tile.y0 + tile.height) < config.height;

                bool anySeamPixel = false;
                for (uint32_t ty = 0; ty < tile.height; ++ty) {
                    const bool onVertSeam =
                        (hasTopSeam && ty < padU) || (hasBottomSeam && (ty + padU >= tile.height));
                    const size_t tileRow =
                        static_cast<size_t>(ty) * static_cast<size_t>(tile.width);
                    const size_t imgRow =
                        static_cast<size_t>(tile.y0 + ty) * imgWidth + static_cast<size_t>(tile.x0);
                    for (uint32_t tx = 0; tx < tile.width; ++tx) {
                        const bool onHorizSeam = (hasLeftSeam && tx < padU) ||
                                                 (hasRightSeam && (tx + padU >= tile.width));
                        if (onVertSeam || onHorizSeam) {
                            tileLinear[tileRow + tx] = splatBuffer->resolvePixel(imgRow + tx);
                            seamMask[tileRow + tx] = 1u;
                            anySeamPixel = true;
                        }
                    }
                }

                if (anySeamPixel) {
                    framebuffer->writeMaskedTile(tile.x0, tile.y0, tile.width, tile.height,
                                                 tileLinear, seamMask, config.exposure,
                                                 config.acesToneMap);
                }
            }
        }
    }

    // Last worker to finish records final timing/state before clearing m_running so any caller
    // observing isRunning() == false sees finalized RenderProgress.
    if (m_activeWorkers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        const auto now = std::chrono::steady_clock::now();
        const bool wasCancelled = m_cancelRequested.load(std::memory_order_acquire);
        {
            std::scoped_lock lock(m_stateMutex);
            m_finalElapsedMs = std::chrono::duration<double, std::milli>(now - m_startTime).count();
            m_state = wasCancelled ? RenderState::Cancelled : RenderState::Completed;
        }
        m_running.store(false, std::memory_order_release);
    }
}

void WhittedCpuEngine::joinWorkersLocked() {
    for (std::thread& worker : m_workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    m_workers.clear();
}

} // namespace rs::render::whitted
