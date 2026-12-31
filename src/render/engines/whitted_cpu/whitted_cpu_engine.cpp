#include "render/engines/whitted_cpu/whitted_cpu_engine.hpp"

#include "core/simd.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <numbers>
#include <utility>

namespace rs::render::whitted {

namespace {

constexpr float kBaseRayBias = 1e-4f;
constexpr float kZeroNormalSqEps = 1e-12f;
constexpr uint32_t kMinTileSize = 8;
constexpr uint32_t kMaxTileSize = 128;
constexpr size_t kMinObjectsForBvh = 8;
constexpr uint32_t kMaxSamplesPerPixel = 1024;
constexpr uint32_t kHardMaxDepth = 32;
constexpr int kMaxGlassShadowInterfaces = 4;
constexpr float kMinFilterRadius = 0.5f;
constexpr float kMinMitchellRadius = 1.0f;
constexpr float kMaxFilterRadius = 3.0f;
constexpr float kMaxSampleRadiance = 1e6f;
constexpr float kMinFocusDistance = 0.05f;
constexpr float kMaxAperture = 5.0f;
constexpr uint32_t kLensSeedOffset = 9973u;
constexpr size_t kFilterLutSize = 512;
constexpr size_t kSkyLutSize = 512;
constexpr size_t kInvalidRingIndex = std::numeric_limits<size_t>::max();

struct SceneHit {
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec3 geometricNormal{0.0f, 1.0f, 0.0f};
    glm::vec2 texCoord{0.0f, 0.0f};
    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f};
    bool frontFace = true;
    bool hasTexCoord = false;
    bool hasTangent = false;
    const CompiledObject* object = nullptr;
};

struct LocalObjectHit {
    float t = 0.0f;
    glm::vec3 localShadingNormal{0.0f, 1.0f, 0.0f};
    glm::vec3 localGeometricNormal{0.0f, 1.0f, 0.0f};
    glm::vec2 texCoord{0.0f, 0.0f};
    glm::vec4 localTangent{1.0f, 0.0f, 0.0f, 1.0f};
    bool frontFace = true;
    bool isMesh = false;
    bool hasTexCoord = false;
    bool hasTangent = false;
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

/// Precomputed per-pixel Cranley-Patterson / grid hash values hoisted out of the sample loop.
struct PerPixelSampleState {
    double shiftX = 0.0;
    double shiftY = 0.0;
    uint32_t gridShiftX = 0;
    uint32_t gridShiftY = 0;
    double lensShiftU = 0.0;
    double lensShiftV = 0.0;
};

[[nodiscard]] PerPixelSampleState makePerPixelSampleState(uint32_t px, uint32_t py,
                                                          const SamplerGrid& grid,
                                                          bool dofActive) noexcept {
    PerPixelSampleState st{};
    const uint32_t h0 = pixelHash(px, py);
    const uint32_t h1 = pcgHash(h0 + 0x85ebca6bu);
    st.shiftX = static_cast<double>(hashToUnitFloat(h0));
    st.shiftY = static_cast<double>(hashToUnitFloat(h1));
    if (grid.gridX > 1u || grid.gridY > 1u) {
        st.gridShiftX = h0 % grid.gridX;
        st.gridShiftY = pcgHash(h0 + 0x517cc1b7u) % grid.gridY;
    }
    if (dofActive) {
        const uint32_t seed = pcgHash(px ^ pcgHash(py + 0x27d4eb2du) ^ pcgHash(kLensSeedOffset));
        st.lensShiftU = static_cast<double>(hashToUnitFloat(seed));
        st.lensShiftV = static_cast<double>(hashToUnitFloat(pcgHash(seed + 0x85ebca6bu)));
    }
    return st;
}

/// Deterministic 2D sub-pixel sample in [0, 1)^2 for all 4 supported SamplePattern modes.
[[nodiscard]] glm::vec2 generatePixelSample(scene::SamplePattern pattern, uint32_t px, uint32_t py,
                                            uint32_t sampleIdx, const SamplerGrid& grid,
                                            const PerPixelSampleState& st) noexcept {
    switch (pattern) {
    case scene::SamplePattern::R2QuasiRandom: {
        constexpr double kR2Plastic = 1.32471795724474602596;
        constexpr double kR2Alpha1 = 1.0 / kR2Plastic;
        constexpr double kR2Alpha2 = 1.0 / (kR2Plastic * kR2Plastic);
        const double n = static_cast<double>(sampleIdx + 1u);
        return glm::vec2{
            fractDoubleToUnitFloat(st.shiftX + n * kR2Alpha1),
            fractDoubleToUnitFloat(st.shiftY + n * kR2Alpha2),
        };
    }
    case scene::SamplePattern::Stratified: {
        const uint32_t totalCells = static_cast<uint32_t>(grid.progressiveCells.size());
        if (totalCells == 0u) {
            return glm::vec2{0.5f, 0.5f};
        }
        const uint32_t baseCell = grid.progressiveCells[sampleIdx % totalCells];
        const uint32_t sx = (baseCell % grid.gridX + st.gridShiftX) % grid.gridX;
        const uint32_t sy = (baseCell / grid.gridX + st.gridShiftY) % grid.gridY;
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
        const uint32_t sx = (baseCell % grid.gridX + st.gridShiftX) % grid.gridX;
        const uint32_t sy = (baseCell / grid.gridX + st.gridShiftY) % grid.gridY;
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

[[nodiscard]] glm::vec2 sampleLens2D(const PerPixelSampleState& st, uint32_t sampleIdx) noexcept {
    constexpr double kInvPhi = 0.61803398874989484820;
    constexpr double kSqrt2Frac = 0.41421356237309504880;
    const double n = static_cast<double>(sampleIdx + kLensSeedOffset);
    return glm::vec2{
        fractDoubleToUnitFloat(st.lensShiftU + n * kInvPhi),
        fractDoubleToUnitFloat(st.lensShiftV + n * kSqrt2Frac),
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

/// Evaluates the exact 1D separable pixel reconstruction kernel at signed offset `d` within
/// `radius`. Called only during startup LUT construction (zero per-sample transcendental cost).
[[nodiscard]] float evalFilter1DExact(scene::ReconstructionFilter filter, float d,
                                      float radius) noexcept {
    const float ad = std::abs(d);
    if (filter == scene::ReconstructionFilter::Box) {
        return (ad <= 0.5f) ? 1.0f : 0.0f;
    }

    const float r = std::clamp(radius, kMinFilterRadius, kMaxFilterRadius);
    if (ad >= r) {
        return 0.0f;
    }

    const float t = ad / r;
    switch (filter) {
    case scene::ReconstructionFilter::Box:
        return (ad <= 0.5f) ? 1.0f : 0.0f;
    case scene::ReconstructionFilter::Tent:
        return std::max(0.0f, 1.0f - t);
    case scene::ReconstructionFilter::Gaussian: {
        const float falloff = std::exp(-4.0f * t * t) - std::exp(-4.0f);
        return std::max(0.0f, falloff);
    }
    case scene::ReconstructionFilter::BlackmanHarris: {
        constexpr float kPi = std::numbers::pi_v<float>;
        const float w = 0.35875f + 0.48829f * std::cos(kPi * t) +
                        0.14128f * std::cos(2.0f * kPi * t) + 0.01168f * std::cos(3.0f * kPi * t);
        return std::max(0.0f, w);
    }
    case scene::ReconstructionFilter::Mitchell: {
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

/// Precomputed 1D reconstruction kernel LUT over [0, radius] (2 KB, L1-cache resident).
/// Eliminates per-sample divisions, switches, exp() (Gaussian), and 3x cos() (Blackman-Harris).
struct FilterLut {
    float radius = 1.5f;
    float invStep = 1.0f;
    std::array<float, kFilterLutSize + 1> values{};

    void build(scene::ReconstructionFilter filter, float effectiveRadius) noexcept {
        radius = effectiveRadius;
        invStep = static_cast<float>(kFilterLutSize) / std::max(radius, 1e-4f);
        for (size_t i = 0; i < kFilterLutSize; ++i) {
            const float d =
                (static_cast<float>(i) / static_cast<float>(kFilterLutSize)) * effectiveRadius;
            values[i] = evalFilter1DExact(filter, d, effectiveRadius);
        }
        values[kFilterLutSize] = 0.0f;
    }

    [[nodiscard]] inline float eval(float d) const noexcept {
        const float ad = std::abs(d);
        if (ad >= radius) {
            return 0.0f;
        }
        const float pos = ad * invStep;
        const size_t idx = std::min(static_cast<size_t>(pos), kFilterLutSize - 1u);
        const float frac = pos - static_cast<float>(idx);
        return values[idx] + frac * (values[idx + 1u] - values[idx]);
    }
};

/// Precomputed 1D LUT for the C^1-continuous sky gradient over ray.dir.y in [-1, +1], avoiding
/// std::pow(y, 0.55) + std::exp(-|y| * 9) on tens of millions of sky miss rays.
struct SkyLut {
    bool useGradient = false;
    bool fogOverridesSky = false;
    glm::vec3 flatColor{0.0f};
    std::array<glm::vec3, kSkyLutSize + 1> table{};

    void build(const RenderConfig& config) noexcept {
        fogOverridesSky =
            config.enableFog && std::isfinite(config.fogDensity) && config.fogDensity > 0.0f;
        if (fogOverridesSky) {
            useGradient = false;
            flatColor = config.fogColor;
            return;
        }
        useGradient = config.useSkyGradient;
        flatColor = config.backgroundColor;
        if (!useGradient) {
            return;
        }

        const glm::vec3 groundColor = config.backgroundColor;
        const glm::vec3 horizonColor =
            glm::mix(config.backgroundColor, glm::vec3{0.32f, 0.38f, 0.48f}, 0.65f);
        const glm::vec3 zenithColor{0.06f, 0.13f, 0.28f};

        for (size_t i = 0; i <= kSkyLutSize; ++i) {
            const float y =
                -1.0f + 2.0f * (static_cast<float>(i) / static_cast<float>(kSkyLutSize));
            glm::vec3 bg{0.0f};
            if (y < 0.0f) {
                const float t = std::clamp(-y * 3.0f, 0.0f, 1.0f);
                const float smooth = t * t * (3.0f - 2.0f * t);
                bg = glm::mix(horizonColor, groundColor, smooth);
            } else {
                const float zenithT = std::pow(y, 0.55f);
                bg = glm::mix(horizonColor, zenithColor, zenithT);
            }
            const float horizonBand = std::exp(-std::abs(y) * 9.0f);
            bg += glm::vec3{0.06f, 0.045f, 0.03f} * horizonBand;
            table[i] = bg;
        }
    }

    [[nodiscard]] inline glm::vec3 evaluate(float dirY) const noexcept {
        if (!useGradient) {
            return flatColor;
        }
        const float u =
            std::clamp(0.5f * (dirY + 1.0f), 0.0f, 1.0f) * static_cast<float>(kSkyLutSize);
        const size_t idx = std::min(static_cast<size_t>(u), kSkyLutSize - 1u);
        const float frac = u - static_cast<float>(idx);
        return table[idx] + frac * (table[idx + 1u] - table[idx]);
    }
};

[[nodiscard]] float rec709Luminance(const glm::vec3& rgb) noexcept {
    return glm::dot(rgb, glm::vec3{0.2126f, 0.7152f, 0.0722f});
}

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

[[nodiscard]] inline glm::vec3 sampleEnvironmentRadiance(const SceneSnapshot& snapshot,
                                                         const RenderConfig& config,
                                                         const glm::vec3& rayDir) noexcept {
    const float intensity = std::isfinite(config.environmentIntensity)
                                ? std::max(0.0f, config.environmentIntensity)
                                : 1.0f;
    const auto& envTex = *snapshot.textures[static_cast<size_t>(snapshot.environmentTexIndex)];
    return glm::max(envTex.sampleEnvironment(rayDir, config.environmentRotationDeg) * intensity,
                    glm::vec3{0.0f});
}

[[nodiscard]] inline glm::vec3 sampleBackground(const SceneSnapshot& snapshot,
                                                const RenderConfig& config, const SkyLut& skyLut,
                                                const glm::vec3& rayDir) noexcept {
    if (snapshot.environmentTexIndex >= 0 && !skyLut.fogOverridesSky &&
        static_cast<size_t>(snapshot.environmentTexIndex) < snapshot.textures.size()) {
        return sampleEnvironmentRadiance(snapshot, config, rayDir);
    }
    return skyLut.evaluate(rayDir.y);
}

/// Intersects a single compiled object in local space using a compact 3x4 affine transform and
/// unnormalized local ray direction (preserving exact world-space t with zero per-candidate sqrt
/// or divide). For triangle meshes, traverses the per-mesh 4-wide SIMD BLAS4 + Tri4Block packets.
/// World normals and tangents are deferred strictly to the winning hit.
[[nodiscard]] inline bool intersectCompiledObject(const SceneSnapshot& snapshot,
                                                  const CompiledObject& obj,
                                                  const core::Ray& worldRay, float tMin, float tMax,
                                                  LocalObjectHit& outHit) noexcept {
    const core::Ray localRay{obj.invLinear * worldRay.origin + obj.invTranslation,
                             obj.invLinear * worldRay.dir};

    if (obj.primitive == scene::PrimitiveType::Mesh) {
        if (obj.meshIndex < 0 || static_cast<size_t>(obj.meshIndex) >= snapshot.meshes.size()) {
            return false;
        }
        const scene::TriangleMesh& mesh = *snapshot.meshes[static_cast<size_t>(obj.meshIndex)];
        const scene::MeshHit mhit = mesh.intersectLocalClosest(localRay, tMin, tMax);
        if (!mhit.hit || mhit.t < tMin || mhit.t > tMax) {
            return false;
        }
        outHit.t = mhit.t;
        outHit.localShadingNormal = mhit.shadingNormal;
        outHit.localGeometricNormal = mhit.geometricNormal;
        outHit.texCoord = mhit.texCoord;
        outHit.localTangent = mhit.tangent;
        outHit.frontFace = mhit.frontFace;
        outHit.isMesh = true;
        outHit.hasTexCoord = mesh.hasTexCoords;
        outHit.hasTangent = mesh.hasTangents;
        return true;
    }

    const scene::LocalHit localHit =
        scene::intersectUnitPrimitive(obj.primitive, localRay, tMin, tMax);
    if (!localHit.hit || localHit.t < tMin || localHit.t > tMax) {
        return false;
    }

    outHit.t = localHit.t;
    outHit.localShadingNormal = localHit.normal;
    outHit.frontFace = localHit.frontFace;
    outHit.isMesh = false;
    return true;
}

/// Fast shadow-only intersection using compact 3x4 affine + unnormalized local ray direction,
/// skipping local surface normal calculation and using early-exit BLAS4 any-hit for opaque meshes.
[[nodiscard]] inline bool intersectCompiledObjectShadow(const SceneSnapshot& snapshot,
                                                        const CompiledObject& obj,
                                                        const core::Ray& worldRay, float tMin,
                                                        float tMax, bool& outFrontFace) noexcept {
    const core::Ray localRay{obj.invLinear * worldRay.origin + obj.invTranslation,
                             obj.invLinear * worldRay.dir};

    if (obj.primitive == scene::PrimitiveType::Mesh) {
        if (obj.meshIndex < 0 || static_cast<size_t>(obj.meshIndex) >= snapshot.meshes.size()) {
            return false;
        }
        const scene::TriangleMesh& mesh = *snapshot.meshes[static_cast<size_t>(obj.meshIndex)];
        if (obj.material.transmission <= 1e-4f) {
            outFrontFace = true;
            return mesh.intersectLocalAnyHit(localRay, tMin, tMax);
        }
        float hitT = 0.0f;
        return mesh.intersectLocalShadow(localRay, tMin, tMax, hitT, outFrontFace) &&
               hitT >= tMin && hitT <= tMax;
    }

    float hitT = 0.0f;
    return scene::intersectUnitPrimitiveShadow(obj.primitive, localRay, tMin, tMax, hitT,
                                               outFrontFace) &&
           hitT >= tMin && hitT <= tMax;
}

/// Finds the closest hit using front-to-back Binned-SAH BVH traversal (or precomputed-slab linear
/// scan over compact contiguous worldAabbs for tiny scenes / `--no-bvh`).
[[nodiscard]] SceneHit traceClosest(const SceneSnapshot& snapshot, const core::Ray& worldRay,
                                    float tMin, float tMax, bool useBvh,
                                    uint64_t& rayCount) noexcept {
    ++rayCount;

    float bestT = tMax;
    uint32_t bestObjIndex = std::numeric_limits<uint32_t>::max();
    const CompiledObject* bestObject = nullptr;
    LocalObjectHit bestLocalHit{};

    auto testObject = [&](uint32_t objIndex, float& currentBestT) noexcept {
        const CompiledObject& obj = snapshot.objects[objIndex];
        LocalObjectHit candidate{};
        if (intersectCompiledObject(snapshot, obj, worldRay, tMin, currentBestT, candidate)) {
            if (candidate.t < currentBestT ||
                (candidate.t == currentBestT && objIndex < bestObjIndex)) {
                currentBestT = candidate.t;
                bestObjIndex = objIndex;
                bestObject = &obj;
                bestLocalHit = candidate;
            }
        }
    };

    const bool effectiveUseBvh =
        useBvh && !snapshot.bvh4.empty() && snapshot.objects.size() >= kMinObjectsForBvh;
    if (effectiveUseBvh) {
        snapshot.bvh4.traverseClosest(worldRay, tMin, bestT, testObject);
    } else {
        // Test 4 SoA world AABBs per NEON/SSE SIMD pass (e.g., 2 SIMD calls for the 6-object
        // default scene instead of 6 scalar box tests).
        const scene::Bvh::RaySlabData slab = scene::Bvh::makeRaySlabData(worldRay);
        const auto& blocks = snapshot.aabb4s;
        const size_t blockCount = blocks.size();
        for (size_t b = 0; b < blockCount; ++b) {
            const core::simd::Aabb4Block& blk = blocks[b];
            alignas(16) float tNear[4]{};
            uint32_t hitMask = core::simd::intersect4Aabbs(
                slab.origin, slab.invDir, slab.zeroAxisMask, blk.minX, blk.maxX, blk.minY, blk.maxY,
                blk.minZ, blk.maxZ, blk.validMask, tMin, bestT, tNear);
            const uint32_t baseObj = static_cast<uint32_t>(b * 4u);
            while (hitMask != 0u) {
                const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitMask));
                hitMask &= (hitMask - 1u);
                if (tNear[lane] <= bestT) {
                    testObject(baseObj + lane, bestT);
                }
            }
        }
    }

    SceneHit best{};
    if (bestObject == nullptr) {
        return best;
    }

    glm::vec3 worldNormal = bestObject->normalMatrix * bestLocalHit.localShadingNormal;
    const float normalLenSq = glm::dot(worldNormal, worldNormal);
    if (normalLenSq > kZeroNormalSqEps) {
        worldNormal *= core::simd::fastInvSqrt(normalLenSq);
    } else {
        worldNormal = -worldRay.dir;
    }
    if (glm::dot(worldNormal, worldRay.dir) > 0.0f) {
        worldNormal = -worldNormal;
    }

    best.hit = true;
    best.t = bestT;
    best.position = worldRay.at(bestT);
    best.normal = worldNormal;
    best.frontFace = bestLocalHit.frontFace;
    best.object = bestObject;

    if (bestLocalHit.isMesh) {
        glm::vec3 worldGeomNormal = bestObject->normalMatrix * bestLocalHit.localGeometricNormal;
        const float geomLenSq = glm::dot(worldGeomNormal, worldGeomNormal);
        if (geomLenSq > kZeroNormalSqEps) {
            worldGeomNormal *= core::simd::fastInvSqrt(geomLenSq);
        } else {
            worldGeomNormal = worldNormal;
        }
        if (glm::dot(worldGeomNormal, worldRay.dir) > 0.0f) {
            worldGeomNormal = -worldGeomNormal;
        }
        best.geometricNormal = worldGeomNormal;
        best.texCoord = bestLocalHit.texCoord;
        best.hasTexCoord = bestLocalHit.hasTexCoord;

        if (bestLocalHit.hasTangent) {
            const glm::mat3 modelLinear{bestObject->modelMatrix};
            glm::vec3 worldT = modelLinear * glm::vec3{bestLocalHit.localTangent};
            worldT -= worldNormal * glm::dot(worldNormal, worldT);
            const float tanLenSq = glm::dot(worldT, worldT);
            if (tanLenSq > kZeroNormalSqEps && std::isfinite(tanLenSq)) {
                worldT *= core::simd::fastInvSqrt(tanLenSq);
                float handedness = (bestLocalHit.localTangent.w < 0.0f) ? -1.0f : 1.0f;
                if (glm::determinant(modelLinear) < 0.0f) {
                    handedness = -handedness;
                }
                best.tangent = glm::vec4{worldT, handedness};
                best.hasTangent = true;
            }
        }
    } else {
        best.geometricNormal = worldNormal;
    }

    return best;
}

/// Computes RGB shadow transmittance along `shadowRay` up to `maxT` in a SINGLE pass using fast
/// shadow-only intersection (no normal computation) and immediate early-exit on opaque blockers.
[[nodiscard]] glm::vec3 traceShadow(const SceneSnapshot& snapshot, const core::Ray& shadowRay,
                                    float maxT, bool useBvh, uint64_t& rayCount) noexcept {
    ++rayCount;

    const bool effectiveUseBvh =
        useBvh && !snapshot.bvh4.empty() && snapshot.objects.size() >= kMinObjectsForBvh;

    if (!snapshot.hasTransmissiveObjects) {
        auto isOpaqueBlocker = [&](uint32_t objIndex) noexcept -> bool {
            bool frontFace = true;
            return intersectCompiledObjectShadow(snapshot, snapshot.objects[objIndex], shadowRay,
                                                 kBaseRayBias, maxT, frontFace);
        };

        bool occluded = false;
        if (effectiveUseBvh) {
            occluded = snapshot.bvh4.traverseAnyHit(shadowRay, kBaseRayBias, maxT, isOpaqueBlocker);
        } else {
            const scene::Bvh::RaySlabData slab = scene::Bvh::makeRaySlabData(shadowRay);
            const auto& blocks = snapshot.aabb4s;
            const size_t blockCount = blocks.size();
            for (size_t b = 0; b < blockCount && !occluded; ++b) {
                const core::simd::Aabb4Block& blk = blocks[b];
                alignas(16) float tNear[4]{};
                uint32_t hitMask = core::simd::intersect4Aabbs(
                    slab.origin, slab.invDir, slab.zeroAxisMask, blk.minX, blk.maxX, blk.minY,
                    blk.maxY, blk.minZ, blk.maxZ, blk.validMask, kBaseRayBias, maxT, tNear);
                const uint32_t baseObj = static_cast<uint32_t>(b * 4u);
                while (hitMask != 0u) {
                    const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitMask));
                    hitMask &= (hitMask - 1u);
                    if (isOpaqueBlocker(baseObj + lane)) {
                        occluded = true;
                        break;
                    }
                }
            }
        }
        return occluded ? glm::vec3{0.0f} : glm::vec3{1.0f};
    }

    glm::vec3 transmittance{1.0f};
    int glassHits = 0;

    auto testShadowObject = [&](uint32_t objIndex) noexcept -> bool {
        const CompiledObject& obj = snapshot.objects[objIndex];
        bool frontFace = true;
        if (!intersectCompiledObjectShadow(snapshot, obj, shadowRay, kBaseRayBias, maxT,
                                           frontFace)) {
            return false;
        }

        const float transmission = obj.material.transmission;
        if (transmission <= 1e-4f) {
            return true;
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
        blocked = snapshot.bvh4.traverseAnyHit(shadowRay, kBaseRayBias, maxT, testShadowObject);
    } else {
        const scene::Bvh::RaySlabData slab = scene::Bvh::makeRaySlabData(shadowRay);
        const auto& blocks = snapshot.aabb4s;
        const size_t blockCount = blocks.size();
        for (size_t b = 0; b < blockCount && !blocked; ++b) {
            const core::simd::Aabb4Block& blk = blocks[b];
            alignas(16) float tNear[4]{};
            uint32_t hitMask = core::simd::intersect4Aabbs(
                slab.origin, slab.invDir, slab.zeroAxisMask, blk.minX, blk.maxX, blk.minY, blk.maxY,
                blk.minZ, blk.maxZ, blk.validMask, kBaseRayBias, maxT, tNear);
            const uint32_t baseObj = static_cast<uint32_t>(b * 4u);
            while (hitMask != 0u) {
                const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitMask));
                hitMask &= (hitMask - 1u);
                if (testShadowObject(baseObj + lane)) {
                    blocked = true;
                    break;
                }
            }
        }
    }

    return blocked ? glm::vec3{0.0f} : transmittance;
}

/// Recursive Whitted shader using precompiled lights/materials, surface textures, normal maps,
/// and equirectangular HDRI / sky LUT environment sampling.
[[nodiscard]] glm::vec3 shadeRay(const SceneSnapshot& snapshot, const core::Ray& ray,
                                 const RenderConfig& config, const SkyLut& skyLut, uint32_t depth,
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
        return sampleBackground(snapshot, config, skyLut, ray.dir);
    }

    const CompiledObject& obj = *hit.object;
    const scene::Material& mat = obj.material;
    glm::vec3 albedo = mat.albedo;
    const glm::vec3& specularColor = mat.specular;
    const float emissiveStrength =
        std::isfinite(mat.emissiveStrength) ? std::max(mat.emissiveStrength, 0.0f) : 1.0f;
    glm::vec3 emission = mat.emission * emissiveStrength;
    float shininess = mat.shininess;
    uint16_t intShininess = obj.intShininess;
    float reflectivity = mat.reflectivity;
    const float transmission = mat.transmission;
    float metallic = mat.metallic;
    const float ambientStrength = std::max(config.ambientStrength, 0.0f);

    glm::vec3 N = hit.normal;
    if (hit.hasTexCoord) {
        const size_t texCount = snapshot.textures.size();
        if (obj.albedoTexIndex >= 0 && static_cast<size_t>(obj.albedoTexIndex) < texCount) {
            const glm::vec4 sampled =
                snapshot.textures[static_cast<size_t>(obj.albedoTexIndex)]->sampleBilinear(
                    hit.texCoord);
            albedo *= glm::max(glm::vec3{sampled}, glm::vec3{0.0f});
        }
        if (obj.emissiveTexIndex >= 0 && static_cast<size_t>(obj.emissiveTexIndex) < texCount) {
            const glm::vec4 sampled =
                snapshot.textures[static_cast<size_t>(obj.emissiveTexIndex)]->sampleBilinear(
                    hit.texCoord);
            emission *= glm::max(glm::vec3{sampled}, glm::vec3{0.0f});
        }
        if (obj.metallicRoughnessTexIndex >= 0 &&
            static_cast<size_t>(obj.metallicRoughnessTexIndex) < texCount) {
            const glm::vec4 mr =
                snapshot.textures[static_cast<size_t>(obj.metallicRoughnessTexIndex)]
                    ->sampleBilinear(hit.texCoord);
            const float effRoughness = std::clamp(mat.roughness * mr.g, 0.04f, 1.0f);
            const float effMetallic = std::clamp(mat.metallic * mr.b, 0.0f, 1.0f);
            const float r2 = effRoughness * effRoughness;
            const float r4 = r2 * r2;
            shininess = std::clamp(2.0f / std::max(r4, 0.004f) - 2.0f, 4.0f, 512.0f);
            intShininess = 0u;
            metallic = effMetallic;
            reflectivity = std::max(mat.reflectivity, effMetallic * (1.0f - effRoughness) * 0.85f);
        }
        if (obj.normalTexIndex >= 0 && hit.hasTangent &&
            static_cast<size_t>(obj.normalTexIndex) < texCount) {
            const glm::vec3 nTex = glm::vec3{
                snapshot.textures[static_cast<size_t>(obj.normalTexIndex)]->sampleBilinear(
                    hit.texCoord)};
            glm::vec3 tsN = nTex * 2.0f - glm::vec3{1.0f};
            tsN.x *= mat.normalStrength;
            tsN.y *= mat.normalStrength;
            const float tsLenSq = glm::dot(tsN, tsN);
            if (tsLenSq > kZeroNormalSqEps && std::isfinite(tsLenSq)) {
                tsN *= core::simd::fastInvSqrt(tsLenSq);
                const glm::vec3 T = glm::vec3{hit.tangent};
                const glm::vec3 B = glm::cross(N, T) * hit.tangent.w;
                glm::vec3 perturbed = T * tsN.x + B * tsN.y + N * tsN.z;
                const float pLenSq = glm::dot(perturbed, perturbed);
                if (pLenSq > kZeroNormalSqEps && std::isfinite(pLenSq)) {
                    perturbed *= core::simd::fastInvSqrt(pLenSq);
                    const float dotGeom = glm::dot(perturbed, hit.geometricNormal);
                    if (dotGeom < 0.05f) {
                        const glm::vec3 safeRef =
                            (glm::dot(hit.normal, hit.geometricNormal) >= 0.05f)
                                ? hit.normal
                                : hit.geometricNormal;
                        const float refDot = glm::dot(safeRef, hit.geometricNormal);
                        const float denom = refDot - dotGeom;
                        const float alpha = (denom > 1e-5f)
                                                ? std::clamp((0.05f - dotGeom) / denom, 0.0f, 1.0f)
                                                : 1.0f;
                        perturbed = glm::mix(perturbed, safeRef, alpha);
                        const float blendLenSq = glm::dot(perturbed, perturbed);
                        perturbed = (blendLenSq > kZeroNormalSqEps)
                                        ? (perturbed * core::simd::fastInvSqrt(blendLenSq))
                                        : safeRef;
                    }
                    const float dotRay = glm::dot(perturbed, ray.dir);
                    if (dotRay > 0.0f) {
                        const float refDotRay = glm::dot(hit.normal, ray.dir);
                        const float denom = dotRay - refDotRay;
                        const float alpha =
                            (denom > 1e-5f) ? std::clamp(dotRay / denom, 0.0f, 1.0f) : 1.0f;
                        perturbed = glm::mix(perturbed, hit.normal, alpha);
                        const float blendLenSq = glm::dot(perturbed, perturbed);
                        perturbed = (blendLenSq > kZeroNormalSqEps)
                                        ? (perturbed * core::simd::fastInvSqrt(blendLenSq))
                                        : hit.normal;
                    }
                    N = perturbed;
                }
            }
        }
    }

    const glm::vec3 V = -ray.dir;
    const float rayBias = kBaseRayBias * (1.0f + hit.t * 1e-3f);
    auto offsetOriginForDir = [&](const glm::vec3& dir, bool preferPositive) noexcept -> glm::vec3 {
        const float d = glm::dot(dir, hit.geometricNormal);
        const bool positive = preferPositive ? (d >= 0.0f) : (d > 0.0f);
        return positive ? (hit.position + hit.geometricNormal * rayBias)
                        : (hit.position - hit.geometricNormal * rayBias);
    };

    const bool isDielectric = config.enableRefractions && transmission > 1e-4f;
    const bool isInternalDielectricExit = isDielectric && !hit.frontFace;
    const float effectiveTransmission = isDielectric ? transmission : 0.0f;

    glm::vec3 direct{0.0f};
    if (!isInternalDielectricExit) {
        if (snapshot.environmentTexIndex >= 0 &&
            static_cast<size_t>(snapshot.environmentTexIndex) < snapshot.textures.size()) {
            const glm::vec3 envAmbient = sampleEnvironmentRadiance(snapshot, config, N);
            direct = albedo * envAmbient * ambientStrength * (1.0f - effectiveTransmission);
        } else {
            direct = albedo * ambientStrength * (1.0f - effectiveTransmission);
        }

        for (const CompiledLight& light : snapshot.compiledLights) {
            glm::vec3 L{0.0f, 1.0f, 0.0f};
            float atten = 1.0f;
            float shadowMaxT = std::numeric_limits<float>::infinity();

            bool validLight = true;
            switch (light.type) {
            case scene::LightType::Point:
            case scene::LightType::Area: {
                const glm::vec3 toLight = light.position - hit.position;
                const float distSq = glm::dot(toLight, toLight);
                if (distSq < 1e-10f) {
                    validLight = false;
                    break;
                }
                const float dist = std::sqrt(distSq);
                L = toLight / dist;
                atten = 1.0f / (1.0f + 0.09f * dist + 0.032f * distSq);
                shadowMaxT = dist - rayBias;
                break;
            }
            case scene::LightType::Directional:
                L = light.dirToLight;
                break;
            }
            if (!validLight) {
                continue;
            }

            const float ndotl = glm::dot(N, L);
            if (ndotl <= 0.0f) {
                continue;
            }

            glm::vec3 shadow{1.0f};
            if (config.enableShadows && shadowMaxT > kBaseRayBias) {
                shadow = traceShadow(snapshot, core::Ray{offsetOriginForDir(L, true), L},
                                     shadowMaxT, config.useBvh, rayCount);
                if (std::max({shadow.r, shadow.g, shadow.b}) <= 0.0f) {
                    continue;
                }
            }

            const glm::vec3 radiance = light.radiance * (atten * shadow);
            const glm::vec3 diffuse =
                albedo * ndotl * (1.0f - effectiveTransmission) * (1.0f - 0.5f * metallic);

            glm::vec3 specular{0.0f};
            const glm::vec3 halfVec = L + V;
            const float halfLenSq = glm::dot(halfVec, halfVec);
            if (halfLenSq > 1e-10f) {
                const glm::vec3 H = halfVec * core::simd::fastInvSqrt(halfLenSq);
                const float ndoth = std::max(glm::dot(N, H), 0.0f);
                if (ndoth > 0.0f) {
                    const float specPow = (intShininess != 0u)
                                              ? core::simd::powInt(ndoth, intShininess)
                                              : core::simd::fastPowUnit(ndoth, shininess);
                    specular = specularColor * specPow;
                }
            }

            direct += (diffuse + specular) * radiance;
        }
    }

    glm::vec3 color = direct;

    if (depth < effectiveMaxDepth) {
        const float mirrorWeight =
            (!isInternalDielectricExit) ? (reflectivity * (1.0f - effectiveTransmission)) : 0.0f;

        bool reflectionTraced = false;
        glm::vec3 cachedReflection{0.0f};
        auto evaluateReflection = [&](float branchWeight) noexcept -> glm::vec3 {
            if (!reflectionTraced) {
                // Unit ray.dir reflected across unit N is algebraically unit length.
                const glm::vec3 reflectDir = glm::reflect(ray.dir, N);
                cachedReflection =
                    shadeRay(snapshot, core::Ray{offsetOriginForDir(reflectDir, true), reflectDir},
                             config, skyLut, depth + 1, effectiveMaxDepth,
                             throughput * branchWeight, cancelFlag, rayCount);
                reflectionTraced = true;
            }
            return cachedReflection;
        };

        if (isDielectric) {
            const float ior = mat.ior;
            const float eta = hit.frontFace ? (1.0f / ior) : ior;
            const float cosI = std::clamp(glm::dot(V, N), 0.0f, 1.0f);
            const float sin2T = eta * eta * std::max(0.0f, 1.0f - cosI * cosI);

            glm::vec3 glassColor{0.0f};
            if (sin2T > 1.0f) {
                glassColor = config.enableReflections ? evaluateReflection(1.0f) : glm::vec3{0.0f};
            } else {
                const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
                const float cosFresnel = hit.frontFace ? cosI : cosT;
                const float f0Root = (1.0f - ior) / (1.0f + ior);
                const float f0 = f0Root * f0Root;
                const float oneMinusCos = 1.0f - cosFresnel;
                const float oneMinusCos2 = oneMinusCos * oneMinusCos;
                const float fresnel =
                    f0 + (1.0f - f0) * (oneMinusCos2 * oneMinusCos2 * oneMinusCos);

                // Snell vector from unit ray.dir and unit N is algebraically unit length.
                const glm::vec3 refractDir = eta * ray.dir + (eta * cosI - cosT) * N;
                const glm::vec3 refracted =
                    shadeRay(snapshot, core::Ray{offsetOriginForDir(refractDir, false), refractDir},
                             config, skyLut, depth + 1, effectiveMaxDepth,
                             throughput * (1.0f - fresnel), cancelFlag, rayCount);
                const glm::vec3 glassTint =
                    hit.frontFace ? glm::mix(glm::vec3{1.0f}, albedo, 0.25f) : glm::vec3{1.0f};

                if (config.enableReflections) {
                    // Use combined reflection weight so a tiny Fresnel factor on a hybrid
                    // glass+mirror surface never throughput-prunes a stronger explicit mirror.
                    const float combinedReflectWeight =
                        std::max(fresnel * effectiveTransmission, mirrorWeight);
                    const glm::vec3 reflected = evaluateReflection(combinedReflectWeight);
                    glassColor = fresnel * reflected + (1.0f - fresnel) * (refracted * glassTint);
                } else {
                    glassColor = refracted * glassTint;
                }
            }

            color = isInternalDielectricExit ? glassColor
                                             : glm::mix(color, glassColor, effectiveTransmission);
        }

        if (config.enableReflections && !isInternalDielectricExit && mirrorWeight > 1e-4f) {
            const glm::vec3 reflected = evaluateReflection(mirrorWeight);
            color = glm::mix(color, reflected, mirrorWeight);
        }
    }

    if (!isInternalDielectricExit) {
        color += emission;
    }

    if (!isInternalDielectricExit && config.enableFog && std::isfinite(config.fogDensity) &&
        config.fogDensity > 0.0f) {
        float fogDist = hit.t;
        if (depth == 0 && snapshot.camera.projection == scene::ProjectionType::Orthographic) {
            fogDist = std::max(0.0f, hit.t + snapshot.camera.orthoNear);
        }
        const float fogFactor =
            std::clamp(1.0f - core::simd::fastExpNeg(config.fogDensity * fogDist), 0.0f, 1.0f);
        color = glm::mix(color, config.fogColor, fogFactor);
    }

    return color;
}

struct PixelRenderContext {
    const SceneSnapshot* snapshot = nullptr;
    const RenderConfig* config = nullptr;
    const SkyLut* skyLut = nullptr;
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

    bool isPerspective = true;
    glm::vec3 camOrigin{0.0f};
    glm::vec3 camForward{0.0f, 0.0f, -1.0f};
    glm::vec3 camRight{1.0f, 0.0f, 0.0f};
    glm::vec3 camUp{0.0f, 1.0f, 0.0f};
    glm::vec3 camTopLeft{0.0f};
    glm::vec3 camStepU{0.0f};
    glm::vec3 camStepV{0.0f};

    [[nodiscard]] inline core::Ray makePrimaryRay(float sx, float sy) const noexcept {
        if (isPerspective) {
            return core::Ray{camOrigin,
                             core::simd::fastNormalize(camTopLeft + sx * camStepU + sy * camStepV)};
        }
        return core::Ray{camTopLeft + sx * camStepU + sy * camStepV, camForward};
    }
};

struct FilmSample {
    float sx = 0.0f;
    float sy = 0.0f;
    glm::vec3 color{0.0f};
};

struct alignas(16) LocalSplatPixel {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float w = 0.0f;
};
static_assert(sizeof(LocalSplatPixel) == 16, "LocalSplatPixel packs neatly into one SIMD register");

struct PixelResult {
    glm::vec3 color{0.0f};
    uint32_t samplesTaken = 0;
    bool aborted = false;
};

struct StreamSplatTarget {
    const FilterLut* filterLut = nullptr;
    int minXBound = 0;
    int maxXBound = 0;
    int minYBound = 0;
    int maxYBound = 0;
    uint32_t regW = 0;
    float sampleScale = 1.0f;
    std::vector<LocalSplatPixel>* localSplat = nullptr;
};

inline void splatSingleSample(float sx, float sy, const glm::vec3& color, float sampleScale,
                              const FilterLut& filterLut, int minXBound, int maxXBound,
                              int minYBound, int maxYBound, uint32_t regW,
                              std::vector<LocalSplatPixel>& localSplat) noexcept {
    constexpr size_t kMaxFilterTaps = 8;
    const float filterRadius = filterLut.radius;
    const int qxMin =
        std::clamp(static_cast<int>(std::ceil(sx - 0.5f - filterRadius)), minXBound, maxXBound);
    const int qxMax =
        std::clamp(static_cast<int>(std::floor(sx - 0.5f + filterRadius)), minXBound, maxXBound);
    const int qyMin =
        std::clamp(static_cast<int>(std::ceil(sy - 0.5f - filterRadius)), minYBound, maxYBound);
    const int qyMax =
        std::clamp(static_cast<int>(std::floor(sy - 0.5f + filterRadius)), minYBound, maxYBound);
    if (qxMin > qxMax || qyMin > qyMax) {
        return;
    }

    const size_t countX = std::min(kMaxFilterTaps, static_cast<size_t>(qxMax - qxMin + 1));
    const size_t countY = std::min(kMaxFilterTaps, static_cast<size_t>(qyMax - qyMin + 1));

    std::array<float, kMaxFilterTaps> wxBuf{};
    std::array<float, kMaxFilterTaps> wyBuf{};
    for (size_t ix = 0; ix < countX; ++ix) {
        const float dx = sx - (static_cast<float>(qxMin + static_cast<int>(ix)) + 0.5f);
        wxBuf[ix] = filterLut.eval(dx);
    }
    for (size_t iy = 0; iy < countY; ++iy) {
        const float dy = sy - (static_cast<float>(qyMin + static_cast<int>(iy)) + 0.5f);
        wyBuf[iy] = filterLut.eval(dy);
    }

    const core::simd::Float4 sampleRgba = core::simd::Float4::set(color.r, color.g, color.b, 1.0f);

    for (size_t iy = 0; iy < countY; ++iy) {
        const float wyScaled = wyBuf[iy] * sampleScale;
        if (wyScaled == 0.0f) {
            continue;
        }
        const size_t rowBase = static_cast<size_t>(qyMin + static_cast<int>(iy) - minYBound) *
                               static_cast<size_t>(regW);
        const size_t colStart = static_cast<size_t>(qxMin - minXBound);

        for (size_t ix = 0; ix < countX; ++ix) {
            const float w = wyScaled * wxBuf[ix];
            if (w == 0.0f) {
                continue;
            }
            float* accPtr = &localSplat[rowBase + colStart + ix].r;
            const core::simd::Float4 acc = core::simd::Float4::load(accPtr);
            const core::simd::Float4 updated =
                core::simd::Float4::fma(sampleRgba, core::simd::Float4::splat(w), acc);
            updated.store(accPtr);
        }
    }
}

/// Per-pixel state retained across the two-pass tile adaptive refinement loop (Pass 1A: initial
/// per-pixel Welford convergence; Pass 1B: neighbor-contrast refinement for thin sub-pixel edges).
struct AdaptivePixelState {
    PerPixelSampleState sampleState{};
    glm::dvec3 colorSum{0.0};
    uint32_t validSamples = 0;
    uint32_t samplesTaken = 0;
    uint32_t lumCount = 0;
    double lumMean = 0.0;
    double lumM2 = 0.0;
};

/// Advances an adaptive pixel from `state.samplesTaken` up to `ctx.spp`, stopping early when
/// Welford luminance SEM drops below `ctx.adaptiveThreshold` after at least `minStopSamples`.
[[nodiscard]] bool advanceAdaptivePixel(const PixelRenderContext& ctx, uint32_t px, uint32_t py,
                                        uint32_t minStopSamples, AdaptivePixelState& state,
                                        uint64_t& rayCount,
                                        std::vector<FilmSample>* outSamples) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const SkyLut& skyLut = *ctx.skyLut;

    for (uint32_t s = state.samplesTaken; s < ctx.spp; ++s) {
        if (ctx.cancelFlag->load(std::memory_order_relaxed)) {
            return false;
        }

        const glm::vec2 sub = generatePixelSample(config.samplePattern, px, py, s, ctx.samplerGrid,
                                                  state.sampleState);
        const float sx = static_cast<float>(px) + sub.x;
        const float sy = static_cast<float>(py) + sub.y;

        core::Ray primary = ctx.makePrimaryRay(sx, sy);
        if (ctx.dofActive) {
            const glm::vec2 disk = sampleConcentricDisk(sampleLens2D(state.sampleState, s));
            primary = applyThinLensDof(primary, disk, ctx.clampedAperture, ctx.focusDist,
                                       ctx.camForward, ctx.camRight, ctx.camUp);
        }

        const glm::vec3 sampleColor =
            shadeRay(snapshot, primary, config, skyLut, 0, ctx.effectiveMaxDepth, 1.0f,
                     *ctx.cancelFlag, rayCount);
        ++state.samplesTaken;

        if (std::isfinite(sampleColor.r) && std::isfinite(sampleColor.g) &&
            std::isfinite(sampleColor.b)) {
            const glm::vec3 clampedColor =
                glm::clamp(sampleColor, glm::vec3{0.0f}, glm::vec3{kMaxSampleRadiance});
            if (outSamples != nullptr) {
                outSamples->push_back(FilmSample{sx, sy, clampedColor});
            } else {
                state.colorSum += glm::dvec3{clampedColor};
            }
            ++state.validSamples;

            const double lum = static_cast<double>(rec709Luminance(clampedColor));
            ++state.lumCount;
            const double delta = lum - state.lumMean;
            state.lumMean += delta / static_cast<double>(state.lumCount);
            const double delta2 = lum - state.lumMean;
            state.lumM2 += delta * delta2;
        }

        if (state.samplesTaken >= minStopSamples && state.samplesTaken < ctx.spp &&
            ((state.samplesTaken - minStopSamples) % 4u) == 0u && state.lumCount >= 2u) {
            const float variance = std::max(
                static_cast<float>(state.lumM2 / static_cast<double>(state.lumCount - 1u)), 0.0f);
            const float scaledThresh =
                ctx.adaptiveThreshold * std::max(static_cast<float>(state.lumMean), 0.05f);
            if (variance < scaledThresh * scaledThresh * static_cast<float>(state.lumCount)) {
                break;
            }
        }
    }
    return true;
}

[[nodiscard]] PixelResult renderPixel(const PixelRenderContext& ctx, uint32_t px, uint32_t py,
                                      uint64_t& rayCount, std::vector<FilmSample>* outSamples,
                                      const StreamSplatTarget* streamSplat) noexcept {
    PixelResult out{};
    if (outSamples != nullptr) {
        outSamples->clear();
    }

    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const SkyLut& skyLut = *ctx.skyLut;

    if (ctx.spp == 1u && !ctx.dofActive) {
        const float sx = static_cast<float>(px) + 0.5f;
        const float sy = static_cast<float>(py) + 0.5f;
        const core::Ray primary = ctx.makePrimaryRay(sx, sy);
        const glm::vec3 sampleColor =
            shadeRay(snapshot, primary, config, skyLut, 0, ctx.effectiveMaxDepth, 1.0f,
                     *ctx.cancelFlag, rayCount);
        if (std::isfinite(sampleColor.r) && std::isfinite(sampleColor.g) &&
            std::isfinite(sampleColor.b)) {
            out.color = glm::clamp(sampleColor, glm::vec3{0.0f}, glm::vec3{kMaxSampleRadiance});
        }
        out.samplesTaken = 1u;
    } else {
        const PerPixelSampleState pixelState =
            makePerPixelSampleState(px, py, ctx.samplerGrid, ctx.dofActive);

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
                generatePixelSample(config.samplePattern, px, py, s, ctx.samplerGrid, pixelState);
            const float sx = static_cast<float>(px) + sub.x;
            const float sy = static_cast<float>(py) + sub.y;

            core::Ray primary = ctx.makePrimaryRay(sx, sy);
            if (ctx.dofActive) {
                const glm::vec2 disk = sampleConcentricDisk(sampleLens2D(pixelState, s));
                primary = applyThinLensDof(primary, disk, ctx.clampedAperture, ctx.focusDist,
                                           ctx.camForward, ctx.camRight, ctx.camUp);
            }

            const glm::vec3 sampleColor =
                shadeRay(snapshot, primary, config, skyLut, 0, ctx.effectiveMaxDepth, 1.0f,
                         *ctx.cancelFlag, rayCount);
            ++out.samplesTaken;

            if (std::isfinite(sampleColor.r) && std::isfinite(sampleColor.g) &&
                std::isfinite(sampleColor.b)) {
                const glm::vec3 clampedColor =
                    glm::clamp(sampleColor, glm::vec3{0.0f}, glm::vec3{kMaxSampleRadiance});
                if (streamSplat != nullptr) {
                    splatSingleSample(
                        sx, sy, clampedColor, streamSplat->sampleScale, *streamSplat->filterLut,
                        streamSplat->minXBound, streamSplat->maxXBound, streamSplat->minYBound,
                        streamSplat->maxYBound, streamSplat->regW, *streamSplat->localSplat);
                } else if (outSamples != nullptr) {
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
                    std::max(static_cast<float>(lumM2 / static_cast<double>(lumCount - 1u)), 0.0f);
                const float scaledThresh =
                    ctx.adaptiveThreshold * std::max(static_cast<float>(lumMean), 0.05f);
                if (variance < scaledThresh * scaledThresh * static_cast<float>(lumCount)) {
                    break;
                }
            }
        }

        if (streamSplat == nullptr && outSamples == nullptr && validSamples > 0u) {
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

/// Splats all valid samples from one adaptive source pixel into the padded local tile accumulator,
/// normalizing each sample by `1 / samples.size()` so variable Adaptive AA sample counts stay
/// unbiased.
void splatPixelSamples(const std::vector<FilmSample>& samples, const FilterLut& filterLut,
                       uint32_t rx0, uint32_t ry0, uint32_t rx1, uint32_t ry1, uint32_t regW,
                       std::vector<LocalSplatPixel>& localSplat) noexcept {
    if (samples.empty() || rx0 >= rx1 || ry0 >= ry1) {
        return;
    }
    const float invSampleCount = 1.0f / static_cast<float>(samples.size());
    const int minXBound = static_cast<int>(rx0);
    const int maxXBound = static_cast<int>(rx1) - 1;
    const int minYBound = static_cast<int>(ry0);
    const int maxYBound = static_cast<int>(ry1) - 1;
    for (const FilmSample& sample : samples) {
        splatSingleSample(sample.sx, sample.sy, sample.color, invSampleCount, filterLut, minXBound,
                          maxXBound, minYBound, maxYBound, regW, localSplat);
    }
}

[[nodiscard]] inline glm::vec3 resolveLocalSplat(const LocalSplatPixel& px) noexcept {
    if (px.w <= 1e-9f) {
        return glm::vec3{0.0f};
    }
    const float invW = 1.0f / px.w;
    return glm::max(glm::vec3{px.r * invW, px.g * invW, px.b * invW}, glm::vec3{0.0f});
}

} // namespace

/// Compact, zero-atomic per-tile border+halo ring storage (~8x smaller than a full-frame buffer).
/// Each tile writes strictly to its own disjoint ring slice in Phase 1 (zero atomics, zero Phase-0
/// full-frame clear, zero torn previews). Phase 2 gathers the 3x3 neighbor tiles in fixed
/// deterministic order for bit-for-bit identical cross-tile seams across any thread count.
struct WhittedCpuEngine::TileSeamStorage {
    struct RingMeta {
        uint32_t rx0 = 0;
        uint32_t ry0 = 0;
        uint32_t rx1 = 0;
        uint32_t ry1 = 0;
        uint32_t regW = 0;
        uint32_t regH = 0;
        uint32_t topBand = 0;
        uint32_t botBand = 0;
        uint32_t leftBand = 0;
        uint32_t rightBand = 0;
        bool dense = false;
        size_t dataOffset = 0;

        [[nodiscard]] inline size_t localRingIndex(uint32_t lx, uint32_t ly) const noexcept {
            if (dense) {
                return static_cast<size_t>(ly) * static_cast<size_t>(regW) +
                       static_cast<size_t>(lx);
            }
            if (ly < topBand) {
                return static_cast<size_t>(ly) * static_cast<size_t>(regW) +
                       static_cast<size_t>(lx);
            }
            const size_t topCount = static_cast<size_t>(topBand) * static_cast<size_t>(regW);
            if (ly >= regH - botBand) {
                return topCount +
                       static_cast<size_t>(ly - (regH - botBand)) * static_cast<size_t>(regW) +
                       static_cast<size_t>(lx);
            }
            const size_t botCount = static_cast<size_t>(botBand) * static_cast<size_t>(regW);
            const size_t midStride = static_cast<size_t>(leftBand) + static_cast<size_t>(rightBand);
            const size_t midRow =
                topCount + botCount + static_cast<size_t>(ly - topBand) * midStride;
            if (lx < leftBand) {
                return midRow + static_cast<size_t>(lx);
            }
            if (lx >= regW - rightBand) {
                return midRow + static_cast<size_t>(leftBand) +
                       static_cast<size_t>(lx - (regW - rightBand));
            }
            return kInvalidRingIndex;
        }
    };

    uint32_t tilesX = 0;
    uint32_t tilesY = 0;
    uint32_t pad = 1;
    std::vector<RingMeta> rings;
    std::vector<LocalSplatPixel> data;

    TileSeamStorage(uint32_t imgW, uint32_t imgH, uint32_t tileSize, uint32_t tilesXIn,
                    uint32_t tilesYIn, uint32_t padIn)
        : tilesX(tilesXIn), tilesY(tilesYIn), pad(padIn) {
        const size_t totalTiles = static_cast<size_t>(tilesX) * static_cast<size_t>(tilesY);
        rings.resize(totalTiles);

        size_t totalRingPixels = 0;
        for (uint32_t gy = 0; gy < tilesY; ++gy) {
            const uint32_t y0 = gy * tileSize;
            const uint32_t tileH = std::min(tileSize, imgH - y0);
            const uint32_t ry0 = (y0 > pad) ? (y0 - pad) : 0u;
            const uint32_t ry1 = std::min(imgH, y0 + tileH + pad);
            const uint32_t regH = ry1 - ry0;
            const uint32_t intY0 = (y0 > 0u) ? (y0 + pad) : y0;
            const uint32_t intY1 =
                (y0 + tileH < imgH && tileH > pad) ? (y0 + tileH - pad) : (y0 + tileH);
            const uint32_t topBand = (intY0 > ry0) ? (intY0 - ry0) : 0u;
            const uint32_t botBand = (ry1 > intY1) ? (ry1 - intY1) : 0u;

            for (uint32_t gx = 0; gx < tilesX; ++gx) {
                const uint32_t x0 = gx * tileSize;
                const uint32_t tileW = std::min(tileSize, imgW - x0);
                const uint32_t rx0 = (x0 > pad) ? (x0 - pad) : 0u;
                const uint32_t rx1 = std::min(imgW, x0 + tileW + pad);
                const uint32_t regW = rx1 - rx0;
                const uint32_t intX0 = (x0 > 0u) ? (x0 + pad) : x0;
                const uint32_t intX1 =
                    (x0 + tileW < imgW && tileW > pad) ? (x0 + tileW - pad) : (x0 + tileW);
                const uint32_t leftBand = (intX0 > rx0) ? (intX0 - rx0) : 0u;
                const uint32_t rightBand = (rx1 > intX1) ? (rx1 - intX1) : 0u;

                RingMeta meta{};
                meta.rx0 = rx0;
                meta.ry0 = ry0;
                meta.rx1 = rx1;
                meta.ry1 = ry1;
                meta.regW = regW;
                meta.regH = regH;
                meta.topBand = topBand;
                meta.botBand = botBand;
                meta.leftBand = leftBand;
                meta.rightBand = rightBand;
                meta.dense = (topBand + botBand >= regH || leftBand + rightBand >= regW);
                meta.dataOffset = totalRingPixels;

                size_t ringSize = 0;
                if (meta.dense) {
                    ringSize = static_cast<size_t>(regW) * static_cast<size_t>(regH);
                } else {
                    const size_t midH = static_cast<size_t>(regH - topBand - botBand);
                    ringSize =
                        (static_cast<size_t>(topBand) + static_cast<size_t>(botBand)) *
                            static_cast<size_t>(regW) +
                        midH * (static_cast<size_t>(leftBand) + static_cast<size_t>(rightBand));
                }
                totalRingPixels += ringSize;
                rings[static_cast<size_t>(gy) * static_cast<size_t>(tilesX) +
                      static_cast<size_t>(gx)] = meta;
            }
        }

        data.resize(totalRingPixels);
    }

    void storeTileRing(uint32_t gx, uint32_t gy,
                       const std::vector<LocalSplatPixel>& localSplat) noexcept {
        const RingMeta& m =
            rings[static_cast<size_t>(gy) * static_cast<size_t>(tilesX) + static_cast<size_t>(gx)];
        LocalSplatPixel* dst = data.data() + m.dataOffset;

        if (m.dense) {
            std::copy_n(localSplat.data(),
                        static_cast<size_t>(m.regW) * static_cast<size_t>(m.regH), dst);
            return;
        }

        size_t out = 0;
        if (m.topBand > 0u) {
            const size_t n = static_cast<size_t>(m.topBand) * static_cast<size_t>(m.regW);
            std::copy_n(localSplat.data(), n, dst + out);
            out += n;
        }
        if (m.botBand > 0u) {
            const size_t srcStart =
                static_cast<size_t>(m.regH - m.botBand) * static_cast<size_t>(m.regW);
            const size_t n = static_cast<size_t>(m.botBand) * static_cast<size_t>(m.regW);
            std::copy_n(localSplat.data() + srcStart, n, dst + out);
            out += n;
        }
        for (uint32_t ly = m.topBand; ly < m.regH - m.botBand; ++ly) {
            const size_t rowBase = static_cast<size_t>(ly) * static_cast<size_t>(m.regW);
            if (m.leftBand > 0u) {
                std::copy_n(localSplat.data() + rowBase, m.leftBand, dst + out);
                out += m.leftBand;
            }
            if (m.rightBand > 0u) {
                std::copy_n(localSplat.data() + rowBase + (m.regW - m.rightBand), m.rightBand,
                            dst + out);
                out += m.rightBand;
            }
        }
    }

    [[nodiscard]] inline bool fetchContribution(uint32_t gx, uint32_t gy, uint32_t px, uint32_t py,
                                                LocalSplatPixel& outPixel) const noexcept {
        const RingMeta& m =
            rings[static_cast<size_t>(gy) * static_cast<size_t>(tilesX) + static_cast<size_t>(gx)];
        if (px < m.rx0 || px >= m.rx1 || py < m.ry0 || py >= m.ry1) {
            return false;
        }
        const size_t idx = m.localRingIndex(px - m.rx0, py - m.ry0);
        if (idx == kInvalidRingIndex) {
            return false;
        }
        outPixel = data[m.dataOffset + idx];
        return true;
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
    constexpr uint64_t kMaxRenderMemoryBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL; // 8 GiB guard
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

    const uint64_t pixelCount64 =
        static_cast<uint64_t>(config.width) * static_cast<uint64_t>(config.height);
    // Estimate Framebuffer (16 B/px) + UI staging (4 B/px) + seam rings (~4 B/px).
    const uint64_t estimatedBytes = pixelCount64 * 24ULL;
    if (estimatedBytes > kMaxRenderMemoryBytes) {
        return core::Result<void>::err(
            "Cannot start render: resolution exceeds 8 GiB memory budget.");
    }

    std::scoped_lock lifecycleLock(m_lifecycleMutex);
    if (m_running.load(std::memory_order_acquire)) {
        return core::Result<void>::err("Cannot start render: a render is already in progress.");
    }

    joinWorkersLocked();

    try {
        const auto renderBeginTime = std::chrono::steady_clock::now();

        targetFramebuffer.resizeAndClear(config.width, config.height, config.backgroundColor,
                                         config.exposure, config.acesToneMap);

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
                m_tiles.push_back(TileRect{x0, y0, tileW, tileH, tx, ty});
            }
        }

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

        const uint32_t clampedSpp = std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
        const bool dofActive = config.enableDof && std::isfinite(config.aperture) &&
                               config.aperture > 1e-5f &&
                               snapshot->camera.projection == scene::ProjectionType::Perspective;
        const bool useFilmSplatting =
            !config.showSampleHeatmap && (clampedSpp > 1u || dofActive) &&
            config.reconstructionFilter != scene::ReconstructionFilter::Box;
        std::shared_ptr<TileSeamStorage> seamStorage;
        if (useFilmSplatting) {
            const float effRadius =
                effectiveFilterRadius(config.reconstructionFilter, config.filterRadius);
            const uint32_t filterPad =
                static_cast<uint32_t>(std::max(1, static_cast<int>(std::ceil(effRadius - 0.5f))));
            seamStorage = std::make_shared<TileSeamStorage>(
                config.width, config.height, clampedTileSize, tilesX, tilesY, filterPad);
        }

        const auto setupEndTime = std::chrono::steady_clock::now();
        const double setupMs =
            std::chrono::duration<double, std::milli>(setupEndTime - renderBeginTime).count();

        m_cancelRequested.store(false, std::memory_order_release);
        m_finalizing.store(false, std::memory_order_release);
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
            m_startTime = renderBeginTime;
            m_setupTimeMs = setupMs;
            m_finalElapsedMs = 0.0;
            m_errorMessage.clear();
        }
        m_running.store(true, std::memory_order_release);

        m_workers.reserve(numThreads);
        for (uint32_t i = 0; i < numThreads; ++i) {
            m_workers.emplace_back(&WhittedCpuEngine::workerLoop, this, snapshot, config,
                                   &targetFramebuffer, seamStorage);
        }

        if (m_phase1Remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            m_phase1Remaining.notify_all();
        }

        if (m_activeWorkers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const auto now = std::chrono::steady_clock::now();
            const bool wasCancelled = m_cancelRequested.load(std::memory_order_acquire);
            {
                std::scoped_lock lock(m_stateMutex);
                m_finalElapsedMs =
                    std::chrono::duration<double, std::milli>(now - m_startTime).count();
                if (m_state != RenderState::Failed) {
                    m_state = wasCancelled ? RenderState::Cancelled : RenderState::Completed;
                }
            }
            m_running.store(false, std::memory_order_release);
        }
    } catch (const std::exception& ex) {
        m_cancelRequested.store(true, std::memory_order_release);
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
        out.setupTimeMs = m_setupTimeMs;
        out.finalizing =
            (m_state == RenderState::Running) && m_finalizing.load(std::memory_order_acquire);
        if (m_state == RenderState::Running) {
            const auto now = std::chrono::steady_clock::now();
            out.elapsedMs = std::chrono::duration<double, std::milli>(now - m_startTime).count();
        } else {
            out.elapsedMs = m_finalElapsedMs;
        }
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
                                  std::shared_ptr<TileSeamStorage> seamStorage) {
    bool phase1Released = false;
    auto releasePhase1 = [&]() noexcept {
        if (!phase1Released) {
            phase1Released = true;
            if (m_phase1Remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                m_phase1Remaining.notify_all();
            }
        }
    };

    // RAII finalizer guarantees every worker exits cleanly, never strands barriers, and never
    // allows an exception (e.g. std::bad_alloc) to call std::terminate.
    struct WorkerExitGuard {
        WhittedCpuEngine* self;
        decltype(releasePhase1)& releaseP1;
        ~WorkerExitGuard() noexcept {
            releaseP1();
            if (self->m_activeWorkers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                const auto now = std::chrono::steady_clock::now();
                const bool wasCancelled = self->m_cancelRequested.load(std::memory_order_acquire);
                self->m_finalizing.store(false, std::memory_order_release);
                {
                    std::scoped_lock lock(self->m_stateMutex);
                    self->m_finalElapsedMs =
                        std::chrono::duration<double, std::milli>(now - self->m_startTime).count();
                    if (self->m_state != RenderState::Failed) {
                        self->m_state =
                            wasCancelled ? RenderState::Cancelled : RenderState::Completed;
                    }
                }
                self->m_running.store(false, std::memory_order_release);
            }
        }
    } exitGuard{this, releasePhase1};

    try {
        SkyLut skyLut{};
        skyLut.build(config);

        PixelRenderContext pixelCtx{};
        pixelCtx.snapshot = snapshot.get();
        pixelCtx.config = &config;
        pixelCtx.skyLut = &skyLut;
        pixelCtx.cancelFlag = &m_cancelRequested;
        pixelCtx.spp = std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
        pixelCtx.effectiveMaxDepth = std::min(config.maxDepth, kHardMaxDepth);
        pixelCtx.invWidth = 1.0f / static_cast<float>(config.width);
        pixelCtx.invHeight = 1.0f / static_cast<float>(config.height);
        pixelCtx.aspect = static_cast<float>(config.width) / static_cast<float>(config.height);
        pixelCtx.filterRadius =
            effectiveFilterRadius(config.reconstructionFilter, config.filterRadius);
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
        pixelCtx.isPerspective =
            (snapshot->camera.projection == scene::ProjectionType::Perspective);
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
        const bool useSplatting = (seamStorage != nullptr);
        const uint32_t padU = useSplatting ? seamStorage->pad : 0u;

        FilterLut filterLut{};
        if (useSplatting) {
            filterLut.build(config.reconstructionFilter, pixelCtx.filterRadius);
        }

        std::vector<glm::vec3> tileLinear;
        std::vector<FilmSample> pixelSamples;
        std::vector<LocalSplatPixel> localSplat;
        std::vector<uint8_t> seamMask;
        std::vector<AdaptivePixelState> tileAdapt;
        std::vector<std::vector<FilmSample>> tileAdaptSamples;

        const size_t maxTilePixels =
            static_cast<size_t>(clampedTileSize) * static_cast<size_t>(clampedTileSize);
        tileLinear.reserve(maxTilePixels);
        if (useSplatting) {
            const size_t maxRegSide =
                static_cast<size_t>(clampedTileSize) + 2u * static_cast<size_t>(padU);
            pixelSamples.reserve(pixelCtx.spp);
            localSplat.reserve(maxRegSide * maxRegSide);
            seamMask.reserve(maxTilePixels);
        }
        if (pixelCtx.adaptiveActive) {
            tileAdapt.resize(maxTilePixels);
            if (useSplatting) {
                tileAdaptSamples.resize(maxTilePixels);
            }
        }

        const uint32_t totalTiles = static_cast<uint32_t>(m_tiles.size());

        // --- Phase 1: Trace all tiles, splat locally, store compact ring, preview coherently ---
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
                rx0 = (tile.x0 > padU) ? (tile.x0 - padU) : 0u;
                ry0 = (tile.y0 > padU) ? (tile.y0 - padU) : 0u;
                rx1 = std::min(config.width, tile.x0 + tile.width + padU);
                ry1 = std::min(config.height, tile.y0 + tile.height + padU);
                regW = rx1 - rx0;
                regH = ry1 - ry0;
                localSplat.assign(static_cast<size_t>(regW) * static_cast<size_t>(regH),
                                  LocalSplatPixel{});
            } else {
                tileLinear.resize(static_cast<size_t>(tile.width) *
                                  static_cast<size_t>(tile.height));
            }

            uint64_t tileRays = 0;
            uint64_t tileSamples = 0;
            uint64_t tilePixels = 0;
            bool aborted = false;

            if (pixelCtx.adaptiveActive) {
                const size_t tileCount =
                    static_cast<size_t>(tile.width) * static_cast<size_t>(tile.height);
                // Pass 1A: initial per-pixel adaptive sampling.
                for (uint32_t ty = 0; ty < tile.height; ++ty) {
                    if (m_cancelRequested.load(std::memory_order_acquire)) {
                        aborted = true;
                        break;
                    }
                    const uint32_t py = tile.y0 + ty;
                    const size_t rowOffset =
                        static_cast<size_t>(ty) * static_cast<size_t>(tile.width);
                    for (uint32_t tx = 0; tx < tile.width; ++tx) {
                        const uint32_t px = tile.x0 + tx;
                        const size_t idx = rowOffset + tx;
                        AdaptivePixelState& st = tileAdapt[idx];
                        st = AdaptivePixelState{};
                        st.sampleState = makePerPixelSampleState(px, py, pixelCtx.samplerGrid,
                                                                 pixelCtx.dofActive);
                        std::vector<FilmSample>* sampleBuf = nullptr;
                        if (useSplatting) {
                            tileAdaptSamples[idx].clear();
                            sampleBuf = &tileAdaptSamples[idx];
                        }
                        if (!advanceAdaptivePixel(pixelCtx, px, py, pixelCtx.minSamples, st,
                                                  tileRays, sampleBuf)) {
                            aborted = true;
                            break;
                        }
                    }
                    if (aborted) {
                        break;
                    }
                }

                // Pass 1B: neighbor-contrast refinement so thin sub-pixel edges missed by all 4
                // initial samples are automatically refined up to max spp.
                if (!aborted) {
                    for (uint32_t ty = 0; ty < tile.height; ++ty) {
                        if (m_cancelRequested.load(std::memory_order_acquire)) {
                            aborted = true;
                            break;
                        }
                        const uint32_t py = tile.y0 + ty;
                        const size_t rowOffset =
                            static_cast<size_t>(ty) * static_cast<size_t>(tile.width);
                        for (uint32_t tx = 0; tx < tile.width; ++tx) {
                            const size_t idx = rowOffset + tx;
                            AdaptivePixelState& st = tileAdapt[idx];
                            if (st.samplesTaken >= pixelCtx.spp || st.lumCount == 0u) {
                                continue;
                            }
                            double maxContrast = 0.0;
                            auto checkNb = [&](size_t nbIdx) noexcept {
                                if (tileAdapt[nbIdx].lumCount > 0u) {
                                    maxContrast =
                                        std::max(maxContrast,
                                                 std::abs(st.lumMean - tileAdapt[nbIdx].lumMean));
                                }
                            };
                            if (tx > 0u) {
                                checkNb(idx - 1u);
                            }
                            if (tx + 1u < tile.width) {
                                checkNb(idx + 1u);
                            }
                            if (ty > 0u) {
                                checkNb(idx - static_cast<size_t>(tile.width));
                            }
                            if (ty + 1u < tile.height) {
                                checkNb(idx + static_cast<size_t>(tile.width));
                            }

                            const double contrastLimit =
                                4.0 * static_cast<double>(pixelCtx.adaptiveThreshold) *
                                std::max(st.lumMean, 0.05);
                            if (maxContrast > contrastLimit) {
                                const uint32_t nextMinStop =
                                    std::min(pixelCtx.spp, st.samplesTaken + 4u);
                                std::vector<FilmSample>* sampleBuf =
                                    useSplatting ? &tileAdaptSamples[idx] : nullptr;
                                if (!advanceAdaptivePixel(pixelCtx, tile.x0 + tx, py, nextMinStop,
                                                          st, tileRays, sampleBuf)) {
                                    aborted = true;
                                    break;
                                }
                            }
                        }
                        if (aborted) {
                            break;
                        }
                    }
                }

                // Commit adaptive tile samples to localSplat / tileLinear.
                if (!aborted) {
                    for (size_t idx = 0; idx < tileCount; ++idx) {
                        const AdaptivePixelState& st = tileAdapt[idx];
                        if (config.showSampleHeatmap) {
                            const float ratio = static_cast<float>(st.samplesTaken) /
                                                static_cast<float>(pixelCtx.spp);
                            tileLinear[idx] = evaluateSampleHeatmap(ratio);
                        } else if (useSplatting) {
                            splatPixelSamples(tileAdaptSamples[idx], filterLut, rx0, ry0, rx1, ry1,
                                              regW, localSplat);
                        } else if (st.validSamples > 0u) {
                            const double invValid = 1.0 / static_cast<double>(st.validSamples);
                            tileLinear[idx] = glm::vec3{st.colorSum * invValid};
                        } else {
                            tileLinear[idx] = glm::vec3{0.0f};
                        }
                        tileSamples += static_cast<uint64_t>(st.samplesTaken);
                        ++tilePixels;
                    }
                }
            } else {
                const bool streamFixedSplat = useSplatting;
                StreamSplatTarget streamTarget{};
                if (streamFixedSplat) {
                    streamTarget.filterLut = &filterLut;
                    streamTarget.minXBound = static_cast<int>(rx0);
                    streamTarget.maxXBound = static_cast<int>(rx1) - 1;
                    streamTarget.minYBound = static_cast<int>(ry0);
                    streamTarget.maxYBound = static_cast<int>(ry1) - 1;
                    streamTarget.regW = regW;
                    streamTarget.sampleScale = 1.0f / static_cast<float>(pixelCtx.spp);
                    streamTarget.localSplat = &localSplat;
                }

                for (uint32_t ty = 0; ty < tile.height; ++ty) {
                    if (m_cancelRequested.load(std::memory_order_acquire)) {
                        aborted = true;
                        break;
                    }

                    const uint32_t py = tile.y0 + ty;
                    const size_t rowOffset =
                        static_cast<size_t>(ty) * static_cast<size_t>(tile.width);

                    for (uint32_t tx = 0; tx < tile.width; ++tx) {
                        const uint32_t px = tile.x0 + tx;
                        const PixelResult pxResult =
                            renderPixel(pixelCtx, px, py, tileRays, nullptr,
                                        streamFixedSplat ? &streamTarget : nullptr);
                        if (pxResult.aborted) {
                            aborted = true;
                            break;
                        }
                        if (!useSplatting) {
                            tileLinear[rowOffset + tx] = pxResult.color;
                        }
                        tileSamples += static_cast<uint64_t>(pxResult.samplesTaken);
                        ++tilePixels;
                    }
                    if (aborted) {
                        break;
                    }
                }
            }

            m_raysCast.fetch_add(tileRays, std::memory_order_release);
            m_samplesEvaluated.fetch_add(tileSamples, std::memory_order_release);
            m_pixelsCompleted.fetch_add(tilePixels, std::memory_order_release);
            if (aborted) {
                break;
            }

            if (useSplatting) {
                // Save compact border+halo ring into this tile's disjoint slot (zero atomics).
                seamStorage->storeTileRing(tile.gridX, tile.gridY, localSplat);

                // Resolve all pixels coherently from this tile's own localSplat for live preview
                // (eliminating torn cross-channel previews mid-render or on cancellation).
                tileLinear.resize(static_cast<size_t>(tile.width) *
                                  static_cast<size_t>(tile.height));
                const uint32_t offX = tile.x0 - rx0;
                const uint32_t offY = tile.y0 - ry0;
                for (uint32_t ty = 0; ty < tile.height; ++ty) {
                    const size_t tileRow =
                        static_cast<size_t>(ty) * static_cast<size_t>(tile.width);
                    const size_t localRow =
                        static_cast<size_t>(offY + ty) * static_cast<size_t>(regW) +
                        static_cast<size_t>(offX);
                    for (uint32_t tx = 0; tx < tile.width; ++tx) {
                        tileLinear[tileRow + tx] = resolveLocalSplat(localSplat[localRow + tx]);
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

        releasePhase1();

        // --- Phase 2: Deterministic 3x3 neighbor gather for thin pad-wide tile borders ---
        if (useSplatting && !m_cancelRequested.load(std::memory_order_acquire)) {
            uint32_t rem = m_phase1Remaining.load(std::memory_order_acquire);
            while (rem != 0u && !m_cancelRequested.load(std::memory_order_acquire)) {
                m_phase1Remaining.wait(rem, std::memory_order_acquire);
                rem = m_phase1Remaining.load(std::memory_order_acquire);
            }

            if (!m_cancelRequested.load(std::memory_order_acquire)) {
                m_finalizing.store(true, std::memory_order_release);
                const uint32_t tilesX = seamStorage->tilesX;
                const uint32_t tilesY = seamStorage->tilesY;

                while (!m_cancelRequested.load(std::memory_order_acquire)) {
                    const uint32_t tileIdx = m_nextSeamTile.fetch_add(1, std::memory_order_relaxed);
                    if (tileIdx >= totalTiles) {
                        break;
                    }

                    const TileRect tile = m_tiles[tileIdx];
                    const bool hasLeft = tile.gridX > 0u;
                    const bool hasRight = (tile.gridX + 1u) < tilesX;
                    const bool hasTop = tile.gridY > 0u;
                    const bool hasBottom = (tile.gridY + 1u) < tilesY;
                    if (!hasLeft && !hasRight && !hasTop && !hasBottom) {
                        continue;
                    }

                    const size_t tileCount =
                        static_cast<size_t>(tile.width) * static_cast<size_t>(tile.height);
                    tileLinear.resize(tileCount);
                    seamMask.assign(tileCount, 0u);

                    const int gxMin =
                        hasLeft ? static_cast<int>(tile.gridX) - 1 : static_cast<int>(tile.gridX);
                    const int gxMax =
                        hasRight ? static_cast<int>(tile.gridX) + 1 : static_cast<int>(tile.gridX);
                    const int gyMin =
                        hasTop ? static_cast<int>(tile.gridY) - 1 : static_cast<int>(tile.gridY);
                    const int gyMax =
                        hasBottom ? static_cast<int>(tile.gridY) + 1 : static_cast<int>(tile.gridY);

                    bool anySeamPixel = false;
                    for (uint32_t ty = 0; ty < tile.height; ++ty) {
                        const bool onVertSeam =
                            (hasTop && ty < padU) || (hasBottom && (ty + padU >= tile.height));
                        const uint32_t py = tile.y0 + ty;
                        const size_t tileRow =
                            static_cast<size_t>(ty) * static_cast<size_t>(tile.width);

                        for (uint32_t tx = 0; tx < tile.width; ++tx) {
                            const bool onHorizSeam =
                                (hasLeft && tx < padU) || (hasRight && (tx + padU >= tile.width));
                            if (!onVertSeam && !onHorizSeam) {
                                continue;
                            }

                            const uint32_t px = tile.x0 + tx;
                            double sumR = 0.0;
                            double sumG = 0.0;
                            double sumB = 0.0;
                            double sumW = 0.0;

                            for (int ngy = gyMin; ngy <= gyMax; ++ngy) {
                                for (int ngx = gxMin; ngx <= gxMax; ++ngx) {
                                    LocalSplatPixel contrib{};
                                    if (seamStorage->fetchContribution(static_cast<uint32_t>(ngx),
                                                                       static_cast<uint32_t>(ngy),
                                                                       px, py, contrib)) {
                                        sumR += static_cast<double>(contrib.r);
                                        sumG += static_cast<double>(contrib.g);
                                        sumB += static_cast<double>(contrib.b);
                                        sumW += static_cast<double>(contrib.w);
                                    }
                                }
                            }

                            glm::vec3 color{0.0f};
                            if (sumW > 1e-9) {
                                const double invW = 1.0 / sumW;
                                color = glm::max(glm::vec3{static_cast<float>(sumR * invW),
                                                           static_cast<float>(sumG * invW),
                                                           static_cast<float>(sumB * invW)},
                                                 glm::vec3{0.0f});
                            }
                            tileLinear[tileRow + tx] = color;
                            seamMask[tileRow + tx] = 1u;
                            anySeamPixel = true;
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
    } catch (const std::exception& ex) {
        m_cancelRequested.store(true, std::memory_order_release);
        {
            std::scoped_lock lock(m_stateMutex);
            m_state = RenderState::Failed;
            if (m_errorMessage.empty()) {
                m_errorMessage = std::string{"Render worker failed: "} + ex.what();
            }
        }
    } catch (...) {
        m_cancelRequested.store(true, std::memory_order_release);
        {
            std::scoped_lock lock(m_stateMutex);
            m_state = RenderState::Failed;
            if (m_errorMessage.empty()) {
                m_errorMessage = "Render worker failed with an unknown exception";
            }
        }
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
