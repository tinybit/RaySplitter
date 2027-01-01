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
#include <new>
#include <numbers>
#include <utility>

namespace rs::render::whitted {

namespace {

constexpr float kBaseRayBias = 1e-4f;
constexpr float kBiasedRayTMin = 1e-7f;
constexpr float kZeroNormalSqEps = 1e-30f;
constexpr uint32_t kMinTileSize = 8;
constexpr uint32_t kMaxTileSize = 128;
constexpr uint32_t kMaxRenderThreads = 256u;
constexpr size_t kMinObjectsForBvh = 8;
constexpr uint32_t kMaxSamplesPerPixel = 1024;
constexpr uint32_t kHardMaxDepth = 32;
constexpr float kMinFilterRadius = 0.5f;
constexpr float kMinMitchellRadius = 1.0f;
constexpr float kMaxFilterRadius = 3.0f;
constexpr float kMinFilterWeightSum = 1e-4f;
constexpr float kMaxSampleRadiance = 1e6f;
constexpr float kMinFocusDistance = 0.05f;
constexpr float kMaxFocusDistance = 1e6f;
constexpr float kMaxAperture = 5.0f;
constexpr uint32_t kLensSeedOffset = 9973u;
constexpr size_t kFilterLutSize = 512;
constexpr size_t kSkyLutSize = 512;
constexpr size_t kInvalidRingIndex = std::numeric_limits<size_t>::max();

[[nodiscard]] inline bool isFiniteVec3(const glm::vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline float maxAbsComponent(const glm::vec3& v) noexcept {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

[[nodiscard]] inline glm::vec3
sanitizeNonNegVec3(const glm::vec3& v, const glm::vec3& fallback = glm::vec3{0.0f}) noexcept {
    return glm::vec3{
        (std::isfinite(v.x) && v.x >= 0.0f) ? v.x : fallback.x,
        (std::isfinite(v.y) && v.y >= 0.0f) ? v.y : fallback.y,
        (std::isfinite(v.z) && v.z >= 0.0f) ? v.z : fallback.z,
    };
}

/// Scale-safe unit vector normalization handling extreme-scale normal matrices (e.g. 2e6-scaled
/// objects where `dot(v, v)` underflows below 1e-12 or tiny objects where it overflows).
[[nodiscard]] inline glm::vec3 safeNormalize(const glm::vec3& v,
                                             const glm::vec3& fallback) noexcept {
    if (!isFiniteVec3(v)) {
        return fallback;
    }
    const float lenSq = glm::dot(v, v);
    if (lenSq > kZeroNormalSqEps && std::isfinite(lenSq)) {
        return v / std::sqrt(lenSq);
    }
    const float maxC = maxAbsComponent(v);
    if (maxC > 0.0f && std::isfinite(maxC)) {
        const glm::vec3 scaled = v / maxC;
        const float sLenSq = glm::dot(scaled, scaled);
        if (sLenSq > 0.0f && std::isfinite(sLenSq)) {
            return scaled / std::sqrt(sLenSq);
        }
    }
    return fallback;
}

[[nodiscard]] inline uint64_t addSatU64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (a > kMax - b) ? kMax : (a + b);
}

[[nodiscard]] inline uint64_t mulSatU64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    return (a > kMax / b) ? kMax : (a * b);
}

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

/// Deterministic per-sample PCG PRNG shared with the Metal Whitted engine for bit-near parity.
struct DistRng {
    uint32_t state = 1u;

    [[nodiscard]] static constexpr uint32_t hash(uint32_t v) noexcept {
        v = v * 747796405u + 2891336453u;
        const uint32_t word = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
        return (word >> 22u) ^ word;
    }

    void seed(uint32_t px, uint32_t py, uint32_t sampleIdx) noexcept {
        state = hash(px ^ hash(py + 0x9E3779B9u) ^ hash(sampleIdx * 0x27D4EB2Du + 0x85EBCA6Bu));
        if (state == 0u) {
            state = 1u;
        }
    }

    [[nodiscard]] uint32_t nextU32() noexcept {
        state = state * 747796405u + 2891336453u;
        const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }

    [[nodiscard]] float nextFloat() noexcept {
        return static_cast<float>(nextU32() >> 8u) * (1.0f / 16777216.0f);
    }
};

inline void makeOrthonormalBasis(const glm::vec3& n, glm::vec3& u, glm::vec3& v) noexcept {
    const glm::vec3 up =
        (std::abs(n.y) < 0.99f) ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{1.0f, 0.0f, 0.0f};
    u = safeNormalize(glm::cross(up, n), glm::vec3{1.0f, 0.0f, 0.0f});
    v = glm::cross(n, u);
}

/// Perturbs a reflection or refraction direction within a Phong-lobe glossy cone driven by
/// `roughness` while keeping the ray strictly on the valid side of `geomN`.
[[nodiscard]] inline glm::vec3 perturbDirectionGlossy(const glm::vec3& baseDir,
                                                      const glm::vec3& geomN, float roughness,
                                                      bool preferPositiveSide,
                                                      DistRng& rng) noexcept {
    if (!std::isfinite(roughness) || roughness <= 0.01f) {
        return baseDir;
    }
    const float alpha = std::clamp(roughness * roughness, 0.0f, 1.0f);
    const float nExp = std::clamp(2.0f / std::max(alpha * alpha, 1e-4f) - 2.0f, 2.0f, 4096.0f);
    const float u1 = std::max(rng.nextFloat(), 1e-6f);
    const float u2 = rng.nextFloat();
    const float cosTheta = std::pow(u1, 1.0f / (nExp + 1.0f));
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
    const float phi = core::kTwoPi * u2;

    glm::vec3 bu{1.0f, 0.0f, 0.0f};
    glm::vec3 bv{0.0f, 0.0f, 1.0f};
    makeOrthonormalBasis(baseDir, bu, bv);
    const glm::vec3 tang = bu * (sinTheta * std::cos(phi)) + bv * (sinTheta * std::sin(phi));
    glm::vec3 dir = safeNormalize(baseDir * cosTheta + tang, baseDir);

    if (preferPositiveSide) {
        if (glm::dot(dir, geomN) <= 1e-4f) {
            dir = safeNormalize(baseDir * cosTheta - tang, baseDir);
            if (glm::dot(dir, geomN) <= 1e-4f) {
                return baseDir;
            }
        }
    } else {
        const float baseSide = glm::dot(baseDir, geomN);
        if (glm::dot(dir, geomN) * baseSide <= 0.0f) {
            dir = safeNormalize(baseDir * cosTheta - tang, baseDir);
            if (glm::dot(dir, geomN) * baseSide <= 0.0f) {
                return baseDir;
            }
        }
    }
    return dir;
}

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
    const float safeFocus = std::isfinite(focusDist)
                                ? std::clamp(focusDist, kMinFocusDistance, kMaxFocusDistance)
                                : 7.5f;
    const float safeAperture =
        std::isfinite(aperture) ? std::clamp(aperture, 0.0f, kMaxAperture) : 0.0f;
    const float rawCos = glm::dot(primary.dir, camForward);
    const float cosAngle = std::isfinite(rawCos) ? std::max(rawCos, 1e-4f) : 1.0f;
    const glm::vec3 focalPoint = primary.origin + primary.dir * (safeFocus / cosAngle);
    const glm::vec3 lensOffset = (disk.x * camRight + disk.y * camUp) * safeAperture;
    const glm::vec3 dofOrigin = primary.origin + lensOffset;
    if (!isFiniteVec3(focalPoint) || !isFiniteVec3(dofOrigin)) {
        return primary;
    }
    return core::Ray{dofOrigin, safeNormalize(focalPoint - dofOrigin, primary.dir)};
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
        if (!std::isfinite(d)) {
            return 0.0f;
        }
        const float ad = std::abs(d);
        if (ad >= radius) {
            return 0.0f;
        }
        const float pos = ad * invStep;
        const size_t idx = std::min(static_cast<size_t>(pos), kFilterLutSize - 1u);
        const float frac = std::clamp(pos - static_cast<float>(idx), 0.0f, 1.0f);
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
            flatColor = sanitizeNonNegVec3(config.fogColor, glm::vec3{0.10f, 0.12f, 0.16f});
            return;
        }
        const glm::vec3 safeBg =
            sanitizeNonNegVec3(config.backgroundColor, glm::vec3{0.08f, 0.09f, 0.11f});
        useGradient = config.useSkyGradient;
        flatColor = safeBg;
        if (!useGradient) {
            return;
        }

        const glm::vec3 groundColor = safeBg;
        const glm::vec3 horizonColor = glm::mix(safeBg, glm::vec3{0.32f, 0.38f, 0.48f}, 0.65f);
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
        const float safeDirY = std::isfinite(dirY) ? std::clamp(dirY, -1.0f, 1.0f) : 0.0f;
        const float u =
            std::clamp(0.5f * (safeDirY + 1.0f), 0.0f, 1.0f) * static_cast<float>(kSkyLutSize);
        const size_t idx = std::min(static_cast<size_t>(u), kSkyLutSize - 1u);
        const float frac = std::clamp(u - static_cast<float>(idx), 0.0f, 1.0f);
        return table[idx] + frac * (table[idx + 1u] - table[idx]);
    }
};

[[nodiscard]] float rec709Luminance(const glm::vec3& rgb) noexcept {
    return glm::dot(rgb, glm::vec3{0.2126f, 0.7152f, 0.0722f});
}

[[nodiscard]] glm::vec3 evaluateSampleHeatmap(float ratio) noexcept {
    const float t = std::isfinite(ratio) ? std::clamp(ratio, 0.0f, 1.0f) : 0.0f;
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
                                ? std::clamp(config.environmentIntensity, 0.0f, kMaxSampleRadiance)
                                : 1.0f;
    const float rotDeg =
        std::isfinite(config.environmentRotationDeg) ? config.environmentRotationDeg : 0.0f;
    const auto& envTex = *snapshot.textures[static_cast<size_t>(snapshot.environmentTexIndex)];
    return sanitizeNonNegVec3(envTex.sampleEnvironment(rayDir, rotDeg) * intensity);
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
        if (!mhit.hit || !std::isfinite(mhit.t) || mhit.t < tMin || mhit.t > tMax) {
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
    if (!localHit.hit || !std::isfinite(localHit.t) || localHit.t < tMin || localHit.t > tMax) {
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
/// For textured transmissive meshes with UVs, samples the albedo texture at the entry hit UV.
[[nodiscard]] inline bool intersectCompiledObjectShadow(
    const SceneSnapshot& snapshot, const CompiledObject& obj, const core::Ray& worldRay, float tMin,
    float tMax, bool allowTransmissive, bool& outFrontFace, glm::vec3& outTint) noexcept {
    const core::Ray localRay{obj.invLinear * worldRay.origin + obj.invTranslation,
                             obj.invLinear * worldRay.dir};

    const float transmission = std::isfinite(obj.material.transmission)
                                   ? std::clamp(obj.material.transmission, 0.0f, 1.0f)
                                   : 0.0f;
    const bool isTransmissive = allowTransmissive && transmission > 1e-4f;

    if (obj.primitive == scene::PrimitiveType::Mesh) {
        if (obj.meshIndex < 0 || static_cast<size_t>(obj.meshIndex) >= snapshot.meshes.size()) {
            return false;
        }
        const scene::TriangleMesh& mesh = *snapshot.meshes[static_cast<size_t>(obj.meshIndex)];
        if (!isTransmissive) {
            outFrontFace = true;
            return mesh.intersectLocalAnyHit(localRay, tMin, tMax);
        }

        const bool sampleAlbedoTex =
            mesh.hasTexCoords && obj.albedoTexIndex >= 0 &&
            static_cast<size_t>(obj.albedoTexIndex) < snapshot.textures.size();
        if (sampleAlbedoTex) {
            const scene::MeshHit mhit = mesh.intersectLocalClosest(localRay, tMin, tMax);
            if (!mhit.hit || !std::isfinite(mhit.t) || mhit.t < tMin || mhit.t > tMax) {
                return false;
            }
            outFrontFace = mhit.frontFace;
            if (outFrontFace) {
                glm::vec3 shadowAlbedo = sanitizeNonNegVec3(obj.material.albedo);
                const glm::vec4 sampled =
                    snapshot.textures[static_cast<size_t>(obj.albedoTexIndex)]->sampleBilinear(
                        mhit.texCoord);
                shadowAlbedo *= sanitizeNonNegVec3(glm::vec3{sampled});
                outTint = glm::clamp(shadowAlbedo, glm::vec3{0.08f}, glm::vec3{1.0f});
            }
            return true;
        }

        float hitT = 0.0f;
        if (!mesh.intersectLocalShadow(localRay, tMin, tMax, hitT, outFrontFace) ||
            !std::isfinite(hitT) || hitT < tMin || hitT > tMax) {
            return false;
        }
        if (outFrontFace) {
            outTint = glm::clamp(sanitizeNonNegVec3(obj.material.albedo), glm::vec3{0.08f},
                                 glm::vec3{1.0f});
        }
        return true;
    }

    float hitT = 0.0f;
    if (!scene::intersectUnitPrimitiveShadow(obj.primitive, localRay, tMin, tMax, hitT,
                                             outFrontFace) ||
        !std::isfinite(hitT) || hitT < tMin || hitT > tMax) {
        return false;
    }
    if (isTransmissive && outFrontFace) {
        outTint =
            glm::clamp(sanitizeNonNegVec3(obj.material.albedo), glm::vec3{0.08f}, glm::vec3{1.0f});
    }
    return true;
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
        const float queryTMax =
            (bestObject == nullptr || std::isinf(currentBestT))
                ? currentBestT
                : std::min(tMax,
                           currentBestT + std::abs(currentBestT) * core::simd::kSlabExitPadEps);
        LocalObjectHit candidate{};
        if (intersectCompiledObject(snapshot, obj, worldRay, tMin, queryTMax, candidate)) {
            if (candidate.t <= tMax && (bestObject == nullptr || candidate.t < currentBestT ||
                                        (candidate.t == currentBestT && objIndex < bestObjIndex))) {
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
                const float paddedBest =
                    std::isinf(bestT) ? bestT
                                      : (bestT + std::abs(bestT) * core::simd::kSlabExitPadEps);
                if (tNear[lane] <= paddedBest) {
                    testObject(baseObj + lane, bestT);
                }
            }
        }
    }

    SceneHit best{};
    if (bestObject == nullptr) {
        return best;
    }

    glm::vec3 worldNormal =
        safeNormalize(bestObject->normalMatrix * bestLocalHit.localShadingNormal, -worldRay.dir);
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
        glm::vec3 worldGeomNormal = safeNormalize(
            bestObject->normalMatrix * bestLocalHit.localGeometricNormal, worldNormal);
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
            const glm::vec3 unitT = safeNormalize(worldT, glm::vec3{0.0f});
            if (glm::dot(unitT, unitT) > 0.5f) {
                float handedness = (bestLocalHit.localTangent.w < 0.0f) ? -1.0f : 1.0f;
                if (glm::determinant(modelLinear) < 0.0f) {
                    handedness = -handedness;
                }
                best.tangent = glm::vec4{unitT, handedness};
                best.hasTangent = true;
            }
        }
    } else {
        best.geometricNormal = worldNormal;
    }

    return best;
}

/// Computes RGB shadow transmittance along `shadowRay` over `[tMin, maxT]` in a SINGLE pass using
/// fast shadow-only intersection (no normal computation) and immediate early-exit on opaque
/// blockers. Treats transmissive objects as opaque when `!enableRefractions`.
[[nodiscard]] glm::vec3 traceShadow(const SceneSnapshot& snapshot, const core::Ray& shadowRay,
                                    float tMin, float maxT, bool useBvh, bool enableRefractions,
                                    uint64_t& rayCount) noexcept {
    ++rayCount;

    const bool effectiveUseBvh =
        useBvh && !snapshot.bvh4.empty() && snapshot.objects.size() >= kMinObjectsForBvh;

    if (!enableRefractions || !snapshot.hasTransmissiveObjects) {
        auto isOpaqueBlocker = [&](uint32_t objIndex) noexcept -> bool {
            bool frontFace = true;
            glm::vec3 unusedTint{1.0f};
            return intersectCompiledObjectShadow(snapshot, snapshot.objects[objIndex], shadowRay,
                                                 tMin, maxT, false, frontFace, unusedTint);
        };

        bool occluded = false;
        if (effectiveUseBvh) {
            occluded = snapshot.bvh4.traverseAnyHit(shadowRay, tMin, maxT, isOpaqueBlocker);
        } else {
            const scene::Bvh::RaySlabData slab = scene::Bvh::makeRaySlabData(shadowRay);
            const auto& blocks = snapshot.aabb4s;
            const size_t blockCount = blocks.size();
            for (size_t b = 0; b < blockCount && !occluded; ++b) {
                const core::simd::Aabb4Block& blk = blocks[b];
                alignas(16) float tNear[4]{};
                uint32_t hitMask = core::simd::intersect4Aabbs(
                    slab.origin, slab.invDir, slab.zeroAxisMask, blk.minX, blk.maxX, blk.minY,
                    blk.maxY, blk.minZ, blk.maxZ, blk.validMask, tMin, maxT, tNear);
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

    // Accumulate in double precision so multi-glass transmittance is invariant to BVH vs linear
    // object visit order and never hard-blacks out on an arbitrary fixed interface count.
    glm::dvec3 transmittance{1.0};

    auto testShadowObject = [&](uint32_t objIndex) noexcept -> bool {
        const CompiledObject& obj = snapshot.objects[objIndex];
        bool frontFace = true;
        glm::vec3 tint{1.0f};
        if (!intersectCompiledObjectShadow(snapshot, obj, shadowRay, tMin, maxT, true, frontFace,
                                           tint)) {
            return false;
        }

        const float transmission = std::isfinite(obj.material.transmission)
                                       ? std::clamp(obj.material.transmission, 0.0f, 1.0f)
                                       : 0.0f;
        if (transmission <= 1e-4f) {
            return true;
        }

        if (frontFace) {
            transmittance *= static_cast<double>(transmission) * glm::dvec3{tint};
            if (std::max({transmittance.r, transmittance.g, transmittance.b}) < 1e-3) {
                return true;
            }
        }
        return false;
    };

    bool blocked = false;
    if (effectiveUseBvh) {
        blocked = snapshot.bvh4.traverseAnyHit(shadowRay, tMin, maxT, testShadowObject);
    } else {
        const scene::Bvh::RaySlabData slab = scene::Bvh::makeRaySlabData(shadowRay);
        const auto& blocks = snapshot.aabb4s;
        const size_t blockCount = blocks.size();
        for (size_t b = 0; b < blockCount && !blocked; ++b) {
            const core::simd::Aabb4Block& blk = blocks[b];
            alignas(16) float tNear[4]{};
            uint32_t hitMask = core::simd::intersect4Aabbs(
                slab.origin, slab.invDir, slab.zeroAxisMask, blk.minX, blk.maxX, blk.minY, blk.maxY,
                blk.minZ, blk.maxZ, blk.validMask, tMin, maxT, tNear);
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

    return blocked ? glm::vec3{0.0f} : glm::vec3{transmittance};
}

/// Fast early-exit opaque occlusion query over `(tMin, tMax)` for short-range RTAO contact rays.
[[nodiscard]] bool traceAnyHitOpaque(const SceneSnapshot& snapshot, const core::Ray& worldRay,
                                     float tMin, float tMax, bool useBvh,
                                     uint64_t& rayCount) noexcept {
    ++rayCount;

    if (!std::isfinite(tMin) || std::isnan(tMax) || tMin > tMax) {
        return false;
    }

    auto isHit = [&](uint32_t objIndex) noexcept -> bool {
        bool frontFace = true;
        glm::vec3 unusedTint{1.0f};
        return intersectCompiledObjectShadow(snapshot, snapshot.objects[objIndex], worldRay, tMin,
                                             tMax, false, frontFace, unusedTint);
    };

    const bool effectiveUseBvh =
        useBvh && !snapshot.bvh4.empty() && snapshot.objects.size() >= kMinObjectsForBvh;
    if (effectiveUseBvh) {
        return snapshot.bvh4.traverseAnyHit(worldRay, tMin, tMax, isHit);
    }
    if (useBvh && !snapshot.bvh.empty() && snapshot.objects.size() >= kMinObjectsForBvh) {
        return snapshot.bvh.traverseAnyHit(worldRay, tMin, tMax, isHit);
    }

    const scene::Bvh::RaySlabData slab = scene::Bvh::makeRaySlabData(worldRay);
    const auto& blocks = snapshot.aabb4s;
    const size_t blockCount = blocks.size();
    for (size_t b = 0; b < blockCount; ++b) {
        const core::simd::Aabb4Block& blk = blocks[b];
        alignas(16) float tNear[4]{};
        uint32_t hitMask = core::simd::intersect4Aabbs(
            slab.origin, slab.invDir, slab.zeroAxisMask, blk.minX, blk.maxX, blk.minY, blk.maxY,
            blk.minZ, blk.maxZ, blk.validMask, tMin, tMax, tNear);
        const uint32_t baseObj = static_cast<uint32_t>(b * 4u);
        while (hitMask != 0u) {
            const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitMask));
            hitMask &= (hitMask - 1u);
            if (isHit(baseObj + lane)) {
                return true;
            }
        }
    }
    return false;
}

[[nodiscard]] inline float hgPhase(float cosTheta, float g) noexcept {
    const float g2 = g * g;
    const float denom = std::max(1.0f + g2 - 2.0f * g * cosTheta, 1e-4f);
    return (1.0f - g2) / (4.0f * core::kPi * denom * std::sqrt(denom));
}

[[nodiscard]] inline float primaryFogTStart(const SceneSnapshot& snapshot) noexcept {
    if (snapshot.camera.projection == scene::ProjectionType::Orthographic) {
        const float safeOrthoNear =
            std::isfinite(snapshot.camera.orthoNear) ? snapshot.camera.orthoNear : -500.0f;
        if (safeOrthoNear < 0.0f) {
            return -safeOrthoNear;
        }
    }
    return 0.0f;
}

/// Evaluates single-scattering volumetric god-rays along primary ray segment `[tStart, tEnd]`
/// using stratified jittered ray marching, Henyey-Greenstein phase function, and Beer-Lambert
/// transmittance along both camera-to-sample and sample-to-light segments.
[[nodiscard]] glm::vec3 evaluateVolumetricFog(const SceneSnapshot& snapshot,
                                              const core::Ray& primaryRay, float tStart, float tEnd,
                                              const RenderConfig& config, DistRng& rng,
                                              uint64_t& rayCount) noexcept {
    const float safeFogDensity =
        (std::isfinite(config.fogDensity) && config.fogDensity > 0.0f) ? config.fogDensity : 0.0f;
    const float scatterScale = std::isfinite(config.fogScatterStrength)
                                   ? std::clamp(config.fogScatterStrength, 0.0f, 10.0f)
                                   : 0.0f;
    if (!(safeFogDensity > 0.0f) || !(scatterScale > 0.0f) || snapshot.compiledLights.empty() ||
        !std::isfinite(tStart) || std::isnan(tEnd)) {
        return glm::vec3{0.0f};
    }

    const float marchEnd = std::min(tEnd, tStart + 80.0f);
    if (!std::isfinite(marchEnd) || marchEnd <= tStart + 1e-4f) {
        return glm::vec3{0.0f};
    }

    const uint32_t steps = std::clamp(config.fogSteps, 4u, 128u);
    const float dt = (marchEnd - tStart) / static_cast<float>(steps);
    const float g =
        std::isfinite(config.fogAnisotropy) ? std::clamp(config.fogAnisotropy, -0.9f, 0.9f) : 0.55f;

    glm::vec3 inScatter{0.0f};
    for (uint32_t i = 0u; i < steps; ++i) {
        const float t = tStart + (static_cast<float>(i) + rng.nextFloat()) * dt;
        const glm::vec3 P = primaryRay.at(t);
        const float tCam = core::simd::fastExpNeg(safeFogDensity * (t - tStart));

        for (const CompiledLight& light : snapshot.compiledLights) {
            glm::vec3 L{0.0f, 1.0f, 0.0f};
            float dist = 0.0f;
            float atten = 1.0f;
            float shadowMaxT = std::numeric_limits<float>::infinity();
            bool validLight = true;

            switch (light.type) {
            case scene::LightType::Point: {
                const glm::vec3 toLight = light.position - P;
                const float distSq = glm::dot(toLight, toLight);
                if (!std::isfinite(distSq) || distSq < 1e-10f) {
                    validLight = false;
                    break;
                }
                dist = std::sqrt(distSq);
                L = toLight / dist;
                atten = 1.0f / std::max(distSq, 0.25f);
                shadowMaxT = dist - 1e-3f;
                break;
            }
            case scene::LightType::Area: {
                const glm::vec3 toLight = light.position - P;
                const float distSq = glm::dot(toLight, toLight);
                if (!std::isfinite(distSq) || distSq < 1e-10f) {
                    validLight = false;
                    break;
                }
                dist = std::sqrt(distSq);
                L = toLight / dist;
                const float cosLightRaw = glm::dot(light.emitNormal, -L);
                if (!light.doubleSided && !(cosLightRaw > 1e-6f)) {
                    validLight = false;
                    break;
                }
                const float cosLight = light.doubleSided ? std::abs(cosLightRaw) : cosLightRaw;
                if (!(cosLight > 1e-6f)) {
                    validLight = false;
                    break;
                }
                const float safeArea = std::max(light.area, light.width * light.height);
                atten = (safeArea * cosLight) / std::max(distSq, 0.25f);
                shadowMaxT = dist - 1e-3f;
                break;
            }
            case scene::LightType::Directional:
                L = safeNormalize(light.dirToLight, glm::vec3{0.0f});
                if (glm::dot(L, L) < 0.5f) {
                    validLight = false;
                }
                break;
            }
            if (!validLight) {
                continue;
            }

            glm::vec3 shadow{1.0f};
            if (config.enableShadows && shadowMaxT > 1e-3f) {
                shadow = traceShadow(snapshot, core::Ray{P, L}, 1e-3f, shadowMaxT, config.useBvh,
                                     config.enableRefractions, rayCount);
                if (std::max({shadow.r, shadow.g, shadow.b}) <= 0.0f) {
                    continue;
                }
            }

            const float tLight = (light.type == scene::LightType::Directional)
                                     ? 1.0f
                                     : core::simd::fastExpNeg(safeFogDensity * dist);
            const float cosTheta = std::clamp(glm::dot(primaryRay.dir, L), -1.0f, 1.0f);
            const glm::vec3 lightRadiance = sanitizeNonNegVec3(light.radiance);
            const float weight =
                atten * tCam * tLight * hgPhase(cosTheta, g) * safeFogDensity * scatterScale * dt;
            if (std::isfinite(weight) && weight > 0.0f) {
                inScatter += lightRadiance * shadow * weight;
            }
        }
    }
    return inScatter;
}

/// Recursive Whitted / Distributed Ray Tracing (Cook-Porter-Carpenter 1984) shader using
/// precompiled lights/materials, surface textures, normal maps, soft shadows, glossy reflection &
/// refraction cones, bounded primary RTAO, single-scattering volumetric god-rays, and HDRI / sky
/// LUT environment sampling (zero diffuse multi-bounce GI recursion).
[[nodiscard]] glm::vec3 shadeRay(const SceneSnapshot& snapshot, const core::Ray& ray,
                                 const RenderConfig& config, const SkyLut& skyLut, uint32_t depth,
                                 uint32_t effectiveMaxDepth, float throughput,
                                 const std::atomic<bool>& cancelFlag, DistRng& rng,
                                 uint64_t& rayCount) noexcept {
    constexpr float kMinThroughput = 1e-3f;
    if (!std::isfinite(throughput) || throughput < kMinThroughput ||
        cancelFlag.load(std::memory_order_relaxed)) {
        return glm::vec3{0.0f};
    }

    const float rayTMin = (depth == 0u) ? kBaseRayBias : kBiasedRayTMin;
    const SceneHit hit = traceClosest(
        snapshot, ray, rayTMin, std::numeric_limits<float>::infinity(), config.useBvh, rayCount);
    if (!hit.hit) {
        glm::vec3 bg = sampleBackground(snapshot, config, skyLut, ray.dir);
        const float safeFogDensity = (std::isfinite(config.fogDensity) && config.fogDensity > 0.0f)
                                         ? config.fogDensity
                                         : 0.0f;
        const float safeScatter =
            (std::isfinite(config.fogScatterStrength) && config.fogScatterStrength > 0.0f)
                ? config.fogScatterStrength
                : 0.0f;
        if (depth == 0u && config.enableFog && config.enableVolumetricFog &&
            safeFogDensity > 0.0f && safeScatter > 0.0f && !snapshot.compiledLights.empty()) {
            const float tStart = primaryFogTStart(snapshot);
            bg +=
                evaluateVolumetricFog(snapshot, ray, tStart, tStart + 80.0f, config, rng, rayCount);
        }
        return bg;
    }

    const CompiledObject& obj = *hit.object;
    const scene::Material& mat = obj.material;
    glm::vec3 albedo = sanitizeNonNegVec3(mat.albedo);
    const glm::vec3 specularColor = sanitizeNonNegVec3(mat.specular);
    const float emissiveStrength =
        std::isfinite(mat.emissiveStrength) ? std::max(mat.emissiveStrength, 0.0f) : 1.0f;
    glm::vec3 emission = sanitizeNonNegVec3(mat.emission) * emissiveStrength;
    float shininess =
        std::isfinite(mat.shininess) ? std::clamp(mat.shininess, 2.0f, 512.0f) : 32.0f;
    uint16_t intShininess =
        (std::isfinite(mat.shininess) && obj.intShininess >= 2u && obj.intShininess <= 512u)
            ? obj.intShininess
            : 0u;
    float reflectivity =
        std::isfinite(mat.reflectivity) ? std::clamp(mat.reflectivity, 0.0f, 1.0f) : 0.0f;
    const float transmission =
        std::isfinite(mat.transmission) ? std::clamp(mat.transmission, 0.0f, 1.0f) : 0.0f;
    float metallic = std::isfinite(mat.metallic) ? std::clamp(mat.metallic, 0.0f, 1.0f) : 0.0f;
    float roughness = std::isfinite(mat.roughness) ? std::clamp(mat.roughness, 0.0f, 1.0f) : 0.5f;
    const float normalStrength =
        std::isfinite(mat.normalStrength) ? std::clamp(mat.normalStrength, 0.0f, 4.0f) : 1.0f;
    const float ambientStrength = std::isfinite(config.ambientStrength)
                                      ? std::clamp(config.ambientStrength, 0.0f, kMaxSampleRadiance)
                                      : 0.0f;

    glm::vec3 N = hit.normal;
    if (hit.hasTexCoord) {
        const size_t texCount = snapshot.textures.size();
        if (obj.albedoTexIndex >= 0 && static_cast<size_t>(obj.albedoTexIndex) < texCount) {
            const glm::vec4 sampled =
                snapshot.textures[static_cast<size_t>(obj.albedoTexIndex)]->sampleBilinear(
                    hit.texCoord);
            albedo *= sanitizeNonNegVec3(glm::vec3{sampled});
        }
        if (obj.emissiveTexIndex >= 0 && static_cast<size_t>(obj.emissiveTexIndex) < texCount) {
            const glm::vec4 sampled =
                snapshot.textures[static_cast<size_t>(obj.emissiveTexIndex)]->sampleBilinear(
                    hit.texCoord);
            emission *= sanitizeNonNegVec3(glm::vec3{sampled});
        }
        if (obj.metallicRoughnessTexIndex >= 0 &&
            static_cast<size_t>(obj.metallicRoughnessTexIndex) < texCount) {
            const glm::vec4 mr =
                snapshot.textures[static_cast<size_t>(obj.metallicRoughnessTexIndex)]
                    ->sampleBilinear(hit.texCoord);
            const float mrG = std::isfinite(mr.g) ? mr.g : 1.0f;
            const float mrB = std::isfinite(mr.b) ? mr.b : 1.0f;
            const float effRoughness = std::clamp(roughness * mrG, 0.04f, 1.0f);
            const float effMetallic = std::clamp(metallic * mrB, 0.0f, 1.0f);
            const float r2 = effRoughness * effRoughness;
            const float r4 = r2 * r2;
            shininess = std::clamp(2.0f / std::max(r4, 0.004f) - 2.0f, 4.0f, 512.0f);
            intShininess = 0u;
            roughness = effRoughness;
            metallic = effMetallic;
            reflectivity = std::max(reflectivity, effMetallic * (1.0f - effRoughness) * 0.85f);
        }
        if (obj.normalTexIndex >= 0 && hit.hasTangent &&
            static_cast<size_t>(obj.normalTexIndex) < texCount) {
            const glm::vec3 nTex = glm::vec3{
                snapshot.textures[static_cast<size_t>(obj.normalTexIndex)]->sampleBilinear(
                    hit.texCoord)};
            glm::vec3 tsN = nTex * 2.0f - glm::vec3{1.0f};
            tsN.x *= normalStrength;
            tsN.y *= normalStrength;
            const glm::vec3 unitTsN = safeNormalize(tsN, glm::vec3{0.0f});
            if (glm::dot(unitTsN, unitTsN) > 0.5f) {
                const glm::vec3 T = glm::vec3{hit.tangent};
                const glm::vec3 B = glm::cross(N, T) * hit.tangent.w;
                glm::vec3 perturbed =
                    safeNormalize(T * unitTsN.x + B * unitTsN.y + N * unitTsN.z, glm::vec3{0.0f});
                if (glm::dot(perturbed, perturbed) > 0.5f) {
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
                        perturbed = safeNormalize(glm::mix(perturbed, safeRef, alpha), safeRef);
                    }
                    const float dotRay = glm::dot(perturbed, ray.dir);
                    if (dotRay > 0.0f) {
                        const float refDotRay = glm::dot(hit.normal, ray.dir);
                        const float denom = dotRay - refDotRay;
                        const float alpha =
                            (denom > 1e-5f) ? std::clamp(dotRay / denom, 0.0f, 1.0f) : 1.0f;
                        perturbed =
                            safeNormalize(glm::mix(perturbed, hit.normal, alpha), hit.normal);
                    }
                    N = perturbed;
                }
            }
        }
    }

    const glm::vec3 V = -ray.dir;
    const float hitMaxCoord = maxAbsComponent(hit.position);
    const float posScale = std::isfinite(hitMaxCoord) ? std::max(1.0f, hitMaxCoord) : 1.0f;
    const float rayBias = kBaseRayBias * posScale;
    auto offsetOriginForDir = [&](const glm::vec3& dir, bool preferPositive) noexcept -> glm::vec3 {
        const float d = glm::dot(dir, hit.geometricNormal);
        const bool positive = preferPositive ? (d >= 0.0f) : (d > 0.0f);
        return positive ? (hit.position + hit.geometricNormal * rayBias)
                        : (hit.position - hit.geometricNormal * rayBias);
    };

    const bool isDielectric = config.enableRefractions && transmission > 1e-4f;
    const bool isInternalDielectricExit = isDielectric && !hit.frontFace;
    const float effectiveTransmission = isDielectric ? transmission : 0.0f;
    const float diffuseScale = (1.0f - metallic) * (1.0f - effectiveTransmission);

    glm::vec3 direct{0.0f};
    if (!isInternalDielectricExit) {
        if (snapshot.environmentTexIndex >= 0 &&
            static_cast<size_t>(snapshot.environmentTexIndex) < snapshot.textures.size()) {
            const glm::vec3 envAmbient = sampleEnvironmentRadiance(snapshot, config, N);
            direct = albedo * envAmbient * (ambientStrength * diffuseScale);
        } else if (skyLut.useGradient) {
            // Approximate cosine-weighted hemisphere sky irradiance so Whitted's ambient tint &
            // exposure match the Path Tracer's indirect sky bounce while scaling linearly with
            // `ambientStrength` (zero when ambientStrength == 0).
            const glm::vec3 skyHemisphere = skyLut.evaluate(N.y * 0.5f);
            constexpr float kDefaultAmbientScale = 1.0f / 0.12f;
            direct =
                albedo * skyHemisphere * (ambientStrength * kDefaultAmbientScale * diffuseScale);
        } else {
            direct = albedo * (ambientStrength * diffuseScale);
        }

        if (depth == 0u && !isInternalDielectricExit && config.enableAmbientOcclusion &&
            ambientStrength > 0.0f) {
            const uint32_t aoSamples = std::clamp(config.aoSamples, 1u, 16u);
            const float aoRadius =
                std::isfinite(config.aoRadius) ? std::clamp(config.aoRadius, 0.05f, 50.0f) : 1.5f;
            const float aoStrength = std::isfinite(config.aoStrength)
                                         ? std::clamp(config.aoStrength, 0.0f, 1.0f)
                                         : 0.65f;
            glm::vec3 au{1.0f, 0.0f, 0.0f};
            glm::vec3 av{0.0f, 0.0f, 1.0f};
            makeOrthonormalBasis(N, au, av);
            const glm::vec3 aoOrigin = hit.position + hit.geometricNormal * rayBias;
            uint32_t occluded = 0u;
            for (uint32_t aoIdx = 0u; aoIdx < aoSamples; ++aoIdx) {
                const float u1 = rng.nextFloat();
                const float u2 = rng.nextFloat();
                const float r = std::sqrt(u1);
                const float phi = core::kTwoPi * u2;
                const float z = std::sqrt(std::max(0.0f, 1.0f - u1));
                glm::vec3 aoDir =
                    safeNormalize(au * (r * std::cos(phi)) + av * (r * std::sin(phi)) + N * z, N);
                const float aoGeomDot = glm::dot(aoDir, hit.geometricNormal);
                if (aoGeomDot <= 1e-3f) {
                    aoDir = safeNormalize(aoDir + hit.geometricNormal * (0.05f - aoGeomDot),
                                          hit.geometricNormal);
                }
                if (traceAnyHitOpaque(snapshot, core::Ray{aoOrigin, aoDir}, kBiasedRayTMin,
                                      aoRadius, config.useBvh, rayCount)) {
                    ++occluded;
                }
            }
            const float aoFactor =
                1.0f - aoStrength * (static_cast<float>(occluded) / static_cast<float>(aoSamples));
            direct *= aoFactor;
        }

        for (const CompiledLight& light : snapshot.compiledLights) {
            glm::vec3 L{0.0f, 1.0f, 0.0f};
            float atten = 1.0f;
            float shadowMaxT = std::numeric_limits<float>::infinity();

            bool validLight = true;
            switch (light.type) {
            case scene::LightType::Point: {
                glm::vec3 toLight = light.position - hit.position;
                float distSq = glm::dot(toLight, toLight);
                if (!std::isfinite(distSq) || distSq < 1e-10f) {
                    validLight = false;
                    break;
                }
                float dist = std::sqrt(distSq);
                if (config.enableSoftShadows && std::isfinite(light.radius) &&
                    light.radius > 1e-4f) {
                    const float u1 = rng.nextFloat();
                    const float u2 = rng.nextFloat();
                    const glm::vec2 d = sampleConcentricDisk(glm::vec2{u1, u2}) * light.radius;
                    const glm::vec3 centerDir = toLight / dist;
                    glm::vec3 lu{1.0f, 0.0f, 0.0f};
                    glm::vec3 lv{0.0f, 0.0f, 1.0f};
                    makeOrthonormalBasis(centerDir, lu, lv);
                    const glm::vec3 samplePos = light.position + lu * d.x + lv * d.y;
                    toLight = samplePos - hit.position;
                    distSq = glm::dot(toLight, toLight);
                    if (!std::isfinite(distSq) || distSq < 1e-10f) {
                        validLight = false;
                        break;
                    }
                    dist = std::sqrt(distSq);
                }
                L = toLight / dist;
                // Physical inverse-square attenuation matching Path Tracer CPU/Metal.
                atten = 1.0f / std::max(distSq, 1e-4f);
                shadowMaxT = dist - rayBias;
                break;
            }
            case scene::LightType::Area: {
                glm::vec3 samplePos = light.position;
                if (config.enableSoftShadows) {
                    const float su = rng.nextFloat() - 0.5f;
                    const float sv = rng.nextFloat() - 0.5f;
                    samplePos = light.position + light.axisU * (su * light.width) +
                                light.axisV * (sv * light.height);
                }
                const glm::vec3 toLight = samplePos - hit.position;
                const float distSq = glm::dot(toLight, toLight);
                if (!std::isfinite(distSq) || distSq < 1e-10f) {
                    validLight = false;
                    break;
                }
                const float dist = std::sqrt(distSq);
                L = toLight / dist;
                const float cosLightRaw = glm::dot(light.emitNormal, -L);
                if (!light.doubleSided && !(cosLightRaw > 1e-6f)) {
                    validLight = false;
                    break;
                }
                const float cosLight = light.doubleSided ? std::abs(cosLightRaw) : cosLightRaw;
                if (!(cosLight > 1e-6f)) {
                    validLight = false;
                    break;
                }
                const float safeArea = std::max(light.area, light.width * light.height);
                atten = (safeArea * cosLight) / std::max(distSq, 1e-4f);
                shadowMaxT = dist - rayBias;
                break;
            }
            case scene::LightType::Directional: {
                const glm::vec3 baseDir = safeNormalize(light.dirToLight, glm::vec3{0.0f});
                if (glm::dot(baseDir, baseDir) < 0.5f) {
                    validLight = false;
                    break;
                }
                L = baseDir;
                if (config.enableSoftShadows && std::isfinite(light.angularRadiusRad) &&
                    light.angularRadiusRad > 1e-5f) {
                    const float u1 = rng.nextFloat();
                    const float u2 = rng.nextFloat();
                    const float cosMax =
                        std::cos(std::clamp(light.angularRadiusRad, 0.0f, 0.49f * core::kPi));
                    const float cosAlpha = 1.0f - u1 * (1.0f - cosMax);
                    const float sinAlpha = std::sqrt(std::max(0.0f, 1.0f - cosAlpha * cosAlpha));
                    const float phi = core::kTwoPi * u2;
                    glm::vec3 lu{1.0f, 0.0f, 0.0f};
                    glm::vec3 lv{0.0f, 0.0f, 1.0f};
                    makeOrthonormalBasis(baseDir, lu, lv);
                    L = safeNormalize(lu * (sinAlpha * std::cos(phi)) +
                                          lv * (sinAlpha * std::sin(phi)) + baseDir * cosAlpha,
                                      baseDir);
                }
                break;
            }
            }
            if (!validLight) {
                continue;
            }

            // Guard both shading normal and geometric normal so normal-mapped opaque surfaces
            // never accept direct light from behind their geometric plane.
            const float ndotl = glm::dot(N, L);
            const float geomNdotL = glm::dot(hit.geometricNormal, L);
            if (!(ndotl > 0.0f) || !(geomNdotL > 0.0f)) {
                continue;
            }

            glm::vec3 shadow{1.0f};
            if (config.enableShadows && shadowMaxT > kBiasedRayTMin) {
                shadow =
                    traceShadow(snapshot, core::Ray{offsetOriginForDir(L, true), L}, kBiasedRayTMin,
                                shadowMaxT, config.useBvh, config.enableRefractions, rayCount);
                if (std::max({shadow.r, shadow.g, shadow.b}) <= 0.0f) {
                    continue;
                }
            }

            const glm::vec3 lightRadiance = sanitizeNonNegVec3(light.radiance);
            const glm::vec3 irradiance = lightRadiance * (atten * ndotl) * shadow;
            constexpr float kInvPi = 1.0f / core::kPi;
            // Physically normalized Lambertian diffuse: (albedo / pi) * (1 - metallic) * (1 - T).
            const glm::vec3 diffuse = albedo * (kInvPi * diffuseScale);

            // Energy-conserving Blinn-Phong specular with Schlick Fresnel & metallic albedo tint.
            glm::vec3 specular{0.0f};
            const glm::vec3 H = safeNormalize(L + V, glm::vec3{0.0f});
            if (glm::dot(H, H) > 0.5f) {
                const float rawNdoth = glm::dot(N, H);
                const float ndoth =
                    std::isfinite(rawNdoth) ? std::clamp(rawNdoth, 0.0f, 1.0f) : 0.0f;
                if (ndoth > 0.0f) {
                    const float rawSpecPow = (intShininess != 0u)
                                                 ? core::simd::powInt(ndoth, intShininess)
                                                 : core::simd::fastPowUnit(ndoth, shininess);
                    const float specPow =
                        std::isfinite(rawSpecPow) ? std::clamp(rawSpecPow, 0.0f, 1.0f) : 0.0f;
                    const float vDotH = std::clamp(glm::dot(V, H), 0.0f, 1.0f);
                    const float omv = 1.0f - vDotH;
                    const float omv2 = omv * omv;
                    const float omv5 = omv2 * omv2 * omv;
                    const glm::vec3 f0 = glm::mix(0.04f * specularColor, albedo, metallic);
                    const glm::vec3 fresnel = f0 + (glm::vec3{1.0f} - f0) * omv5;
                    const float specNorm = (shininess + 8.0f) * (kInvPi * 0.125f);
                    specular = fresnel * (specNorm * specPow);
                }
            }

            direct += (diffuse + specular) * irradiance;
        }
    }

    glm::vec3 color = direct;

    if (depth < effectiveMaxDepth) {
        const float cosV = std::clamp(glm::dot(V, N), 0.0f, 1.0f);
        const float omv = 1.0f - cosV;
        const float omv2 = omv * omv;
        const float omv5 = omv2 * omv2 * omv;
        const float dielectricBase =
            reflectivity * std::clamp(0.14f + 0.86f * reflectivity * reflectivity, 0.0f, 1.0f);
        const float dielectricReflectivity =
            dielectricBase + (reflectivity - dielectricBase) * omv5;
        const float metalReflectivity =
            std::max(reflectivity, metallic * (1.0f - 0.5f * roughness));
        const float effectiveReflectivity =
            glm::mix(dielectricReflectivity, metalReflectivity, metallic);
        const float mirrorWeight = (!isInternalDielectricExit)
                                       ? (effectiveReflectivity * (1.0f - effectiveTransmission))
                                       : 0.0f;
        const bool hasMirror =
            config.enableReflections && !isInternalDielectricExit && mirrorWeight > 1e-4f;
        const float mirrorScale = hasMirror ? (1.0f - mirrorWeight) : 1.0f;
        const glm::vec3 mirrorTint = glm::mix(glm::vec3{1.0f}, albedo, metallic);
        const float glassMixWeight =
            isInternalDielectricExit ? 1.0f : (effectiveTransmission * mirrorScale);

        bool reflectionTraced = false;
        glm::vec3 cachedReflection{0.0f};
        auto evaluateReflection = [&](float branchWeight) noexcept -> glm::vec3 {
            if (!reflectionTraced) {
                glm::vec3 reflectDir = glm::reflect(ray.dir, N);
                const float reflGeomDot = glm::dot(reflectDir, hit.geometricNormal);
                if (!std::isfinite(reflGeomDot) || reflGeomDot <= 0.0f) {
                    // Project reflection strictly into the geometric hemisphere above geomN so
                    // normal-mapped surfaces cannot reflect geometry behind the geometric plane.
                    constexpr float kMinGeomHemisphereDot = 1e-3f;
                    if (std::isfinite(reflGeomDot)) {
                        reflectDir += hit.geometricNormal * (kMinGeomHemisphereDot - reflGeomDot);
                    } else {
                        reflectDir = hit.geometricNormal;
                    }
                }
                reflectDir = safeNormalize(reflectDir, hit.geometricNormal);
                if (config.enableGlossyReflRefr && roughness > 0.01f) {
                    reflectDir = perturbDirectionGlossy(reflectDir, hit.geometricNormal, roughness,
                                                        true, rng);
                }
                cachedReflection =
                    shadeRay(snapshot, core::Ray{offsetOriginForDir(reflectDir, true), reflectDir},
                             config, skyLut, depth + 1, effectiveMaxDepth,
                             throughput * branchWeight, cancelFlag, rng, rayCount);
                reflectionTraced = true;
            }
            return cachedReflection;
        };

        if (isDielectric) {
            const float ior = std::isfinite(mat.ior) ? std::clamp(mat.ior, 1.0001f, 5.0f) : 1.5f;
            const float eta = hit.frontFace ? (1.0f / ior) : ior;
            const float rawCosI = glm::dot(V, N);
            const float cosI = std::isfinite(rawCosI) ? std::clamp(rawCosI, 0.0f, 1.0f) : 0.0f;
            const float sin2T = eta * eta * std::max(0.0f, 1.0f - cosI * cosI);

            glm::vec3 glassColor{0.0f};
            if (sin2T > 1.0f) {
                const float tirReflectWeight = glassMixWeight + (hasMirror ? mirrorWeight : 0.0f);
                glassColor = config.enableReflections ? evaluateReflection(tirReflectWeight)
                                                      : glm::vec3{0.0f};
            } else {
                const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
                const float cosFresnel = hit.frontFace ? cosI : cosT;
                const float f0Root = (1.0f - ior) / (1.0f + ior);
                const float f0 = f0Root * f0Root;
                const float oneMinusCos = 1.0f - cosFresnel;
                const float oneMinusCos2 = oneMinusCos * oneMinusCos;
                const float fresnel =
                    f0 + (1.0f - f0) * (oneMinusCos2 * oneMinusCos2 * oneMinusCos);

                glm::vec3 refractDir =
                    safeNormalize(eta * ray.dir + (eta * cosI - cosT) * N, ray.dir);
                if (config.enableGlossyReflRefr && roughness > 0.01f) {
                    refractDir = perturbDirectionGlossy(refractDir, hit.geometricNormal, roughness,
                                                        false, rng);
                }
                const float refrFactor = config.enableReflections ? (1.0f - fresnel) : 1.0f;
                const float refrBranchWeight = glassMixWeight * refrFactor;
                const glm::vec3 refracted =
                    shadeRay(snapshot, core::Ray{offsetOriginForDir(refractDir, false), refractDir},
                             config, skyLut, depth + 1, effectiveMaxDepth,
                             throughput * refrBranchWeight, cancelFlag, rng, rayCount);
                const glm::vec3 glassTint =
                    hit.frontFace ? glm::mix(glm::vec3{1.0f}, albedo, 0.25f) : glm::vec3{1.0f};

                if (config.enableReflections) {
                    // Use exact combined composition weight across dielectric Fresnel + explicit
                    // mirror so neither internal exit reflections nor hybrid mirrors are dropped.
                    const float combinedReflectWeight =
                        glassMixWeight * fresnel + (hasMirror ? mirrorWeight : 0.0f);
                    const glm::vec3 reflected = evaluateReflection(combinedReflectWeight);
                    glassColor = fresnel * reflected + (1.0f - fresnel) * (refracted * glassTint);
                } else {
                    glassColor = refracted * glassTint;
                }
            }

            // Ambient and diffuse in `direct` are already attenuated once by (1 - T) at all depths.
            color = isInternalDielectricExit ? glassColor
                                             : (color + glassColor * effectiveTransmission);
        }

        if (hasMirror) {
            const glm::vec3 reflected = evaluateReflection(mirrorWeight);
            color = color * mirrorScale + (reflected * mirrorTint) * mirrorWeight;
        }
    }

    if (!isInternalDielectricExit) {
        color += emission;
    }

    const float safeFogDensity =
        (std::isfinite(config.fogDensity) && config.fogDensity > 0.0f) ? config.fogDensity : 0.0f;
    if (!isInternalDielectricExit && config.enableFog && safeFogDensity > 0.0f) {
        float fogDist = std::isfinite(hit.t) ? std::max(0.0f, hit.t) : 0.0f;
        const float tStart = (depth == 0u) ? primaryFogTStart(snapshot) : 0.0f;
        if (depth == 0u && tStart > 0.0f) {
            const float adjusted = fogDist - tStart;
            fogDist = std::isfinite(adjusted) ? std::max(0.0f, adjusted) : 0.0f;
        }
        const float fogArg = safeFogDensity * fogDist;
        const float expVal =
            std::isfinite(fogArg) ? core::simd::fastExpNeg(std::max(fogArg, 0.0f)) : 0.0f;
        const float fogFactor =
            std::isfinite(expVal) ? std::clamp(1.0f - expVal, 0.0f, 1.0f) : 1.0f;
        const glm::vec3 safeFogColor =
            sanitizeNonNegVec3(config.fogColor, glm::vec3{0.10f, 0.12f, 0.16f});
        color = glm::mix(color, safeFogColor, fogFactor);

        const float safeScatter =
            (std::isfinite(config.fogScatterStrength) && config.fogScatterStrength > 0.0f)
                ? config.fogScatterStrength
                : 0.0f;
        if (depth == 0u && config.enableVolumetricFog && safeScatter > 0.0f &&
            !snapshot.compiledLights.empty() && std::isfinite(hit.t)) {
            color += evaluateVolumetricFog(snapshot, ray, tStart, hit.t, config, rng, rayCount);
        }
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
    alignas(16) std::array<float, 4> rgba{0.0f, 0.0f, 0.0f, 0.0f};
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
            float* accPtr = localSplat[rowBase + colStart + ix].rgba.data();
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
/// Intentionally non-`noexcept` so `outSamples` growth can unwind `std::bad_alloc` cleanly.
[[nodiscard]] bool advanceAdaptivePixel(const PixelRenderContext& ctx, uint32_t px, uint32_t py,
                                        uint32_t minStopSamples, AdaptivePixelState& state,
                                        uint64_t& rayCount, std::vector<FilmSample>* outSamples) {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const SkyLut& skyLut = *ctx.skyLut;

    if (outSamples != nullptr) {
        const size_t targetReserve = static_cast<size_t>(std::min(ctx.spp, minStopSamples));
        if (outSamples->capacity() < targetReserve) {
            outSamples->reserve(targetReserve);
        }
    }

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

        DistRng rng{};
        rng.seed(px, py, s);
        const glm::vec3 sampleColor =
            shadeRay(snapshot, primary, config, skyLut, 0, ctx.effectiveMaxDepth, 1.0f,
                     *ctx.cancelFlag, rng, rayCount);
        if (ctx.cancelFlag->load(std::memory_order_relaxed)) {
            return false;
        }
        ++state.samplesTaken;

        if (std::isfinite(sampleColor.r) && std::isfinite(sampleColor.g) &&
            std::isfinite(sampleColor.b)) {
            const glm::vec3 clampedColor =
                glm::clamp(sampleColor, glm::vec3{0.0f}, glm::vec3{kMaxSampleRadiance});
            state.colorSum += glm::dvec3{clampedColor};
            if (outSamples != nullptr) {
                outSamples->push_back(FilmSample{sx, sy, clampedColor});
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

/// Intentionally non-`noexcept` so `outSamples` allocations can unwind `std::bad_alloc` cleanly.
[[nodiscard]] PixelResult renderPixel(const PixelRenderContext& ctx, uint32_t px, uint32_t py,
                                      uint64_t& rayCount, std::vector<FilmSample>* outSamples,
                                      const StreamSplatTarget* streamSplat) {
    PixelResult out{};
    if (outSamples != nullptr) {
        outSamples->clear();
        if (outSamples->capacity() < static_cast<size_t>(ctx.spp)) {
            outSamples->reserve(static_cast<size_t>(ctx.spp));
        }
    }

    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const SkyLut& skyLut = *ctx.skyLut;

    if (ctx.spp == 1u && !ctx.dofActive) {
        if (ctx.cancelFlag->load(std::memory_order_relaxed)) {
            out.aborted = true;
            return out;
        }
        const float sx = static_cast<float>(px) + 0.5f;
        const float sy = static_cast<float>(py) + 0.5f;
        const core::Ray primary = ctx.makePrimaryRay(sx, sy);
        DistRng rng{};
        rng.seed(px, py, 0u);
        const glm::vec3 sampleColor =
            shadeRay(snapshot, primary, config, skyLut, 0, ctx.effectiveMaxDepth, 1.0f,
                     *ctx.cancelFlag, rng, rayCount);
        if (ctx.cancelFlag->load(std::memory_order_relaxed)) {
            out.aborted = true;
            return out;
        }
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

            DistRng rng{};
            rng.seed(px, py, s);
            const glm::vec3 sampleColor =
                shadeRay(snapshot, primary, config, skyLut, 0, ctx.effectiveMaxDepth, 1.0f,
                         *ctx.cancelFlag, rng, rayCount);
            if (ctx.cancelFlag->load(std::memory_order_relaxed)) {
                out.aborted = true;
                return out;
            }
            ++out.samplesTaken;

            if (std::isfinite(sampleColor.r) && std::isfinite(sampleColor.g) &&
                std::isfinite(sampleColor.b)) {
                const glm::vec3 clampedColor =
                    glm::clamp(sampleColor, glm::vec3{0.0f}, glm::vec3{kMaxSampleRadiance});
                colorSum += glm::dvec3{clampedColor};
                if (streamSplat != nullptr) {
                    splatSingleSample(
                        sx, sy, clampedColor, streamSplat->sampleScale, *streamSplat->filterLut,
                        streamSplat->minXBound, streamSplat->maxXBound, streamSplat->minYBound,
                        streamSplat->maxYBound, streamSplat->regW, *streamSplat->localSplat);
                } else if (outSamples != nullptr) {
                    outSamples->push_back(FilmSample{sx, sy, clampedColor});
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

        if (validSamples > 0u) {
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

[[nodiscard]] inline glm::vec3 resolveLocalSplat(const LocalSplatPixel& px,
                                                 const glm::vec3& boxFallback) noexcept {
    const float w = px.rgba[3];
    if (!std::isfinite(w) || w <= kMinFilterWeightSum) {
        return glm::max(boxFallback, glm::vec3{0.0f});
    }
    const float invW = 1.0f / w;
    return glm::max(glm::vec3{px.rgba[0] * invW, px.rgba[1] * invW, px.rgba[2] * invW},
                    glm::vec3{0.0f});
}

} // namespace

/// Compact, zero-atomic per-tile border+halo ring storage (~8x smaller than a full-frame buffer).
/// Each tile writes strictly to its own disjoint ring slice in Phase 1 (zero atomics, zero Phase-0
/// full-frame clear, zero torn previews). Phase 2 gathers the 3x3 neighbor tiles in fixed
/// deterministic order for bit-for-bit identical cross-tile seams across any thread count.
struct WhittedCpuEngine::TileSeamStorage {
    struct AxisTileGeom {
        uint32_t tileLen = 0;
        uint32_t r0 = 0;
        uint32_t r1 = 0;
        uint32_t regLen = 0;
        uint32_t headBand = 0;
        uint32_t tailBand = 0;
        uint32_t fbHead = 0;
        uint32_t fbTail = 0;
    };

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

        uint32_t tileW = 0;
        uint32_t tileH = 0;
        uint32_t fbTop = 0;
        uint32_t fbBot = 0;
        uint32_t fbLeft = 0;
        uint32_t fbRight = 0;
        bool fbDense = false;
        size_t fbOffset = 0;
        size_t fbSize = 0;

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

        [[nodiscard]] inline size_t localFallbackIndex(uint32_t tx, uint32_t ty) const noexcept {
            if (fbSize == 0u) {
                return kInvalidRingIndex;
            }
            if (fbDense) {
                return static_cast<size_t>(ty) * static_cast<size_t>(tileW) +
                       static_cast<size_t>(tx);
            }
            if (ty < fbTop) {
                return static_cast<size_t>(ty) * static_cast<size_t>(tileW) +
                       static_cast<size_t>(tx);
            }
            const size_t topCount = static_cast<size_t>(fbTop) * static_cast<size_t>(tileW);
            if (ty >= tileH - fbBot) {
                return topCount +
                       static_cast<size_t>(ty - (tileH - fbBot)) * static_cast<size_t>(tileW) +
                       static_cast<size_t>(tx);
            }
            const size_t botCount = static_cast<size_t>(fbBot) * static_cast<size_t>(tileW);
            const size_t midStride = static_cast<size_t>(fbLeft) + static_cast<size_t>(fbRight);
            const size_t midRow = topCount + botCount + static_cast<size_t>(ty - fbTop) * midStride;
            if (tx < fbLeft) {
                return midRow + static_cast<size_t>(tx);
            }
            if (tx >= tileW - fbRight) {
                return midRow + static_cast<size_t>(fbLeft) +
                       static_cast<size_t>(tx - (tileW - fbRight));
            }
            return kInvalidRingIndex;
        }
    };

    [[nodiscard]] static AxisTileGeom computeAxisGeom(uint32_t g, uint32_t tilesN, uint32_t imgDim,
                                                      uint32_t tileSize, uint32_t padIn) noexcept {
        AxisTileGeom out{};
        const uint32_t p0 = g * tileSize;
        out.tileLen = std::min(tileSize, imgDim - p0);
        out.r0 = (p0 > padIn) ? (p0 - padIn) : 0u;
        out.r1 = std::min(imgDim, p0 + out.tileLen + padIn);
        out.regLen = out.r1 - out.r0;
        const uint32_t int0 = (p0 > 0u) ? (p0 + padIn) : p0;
        const uint32_t int1 = (p0 + out.tileLen < imgDim && out.tileLen > padIn)
                                  ? (p0 + out.tileLen - padIn)
                                  : (p0 + out.tileLen);
        out.headBand = (int0 > out.r0) ? (int0 - out.r0) : 0u;
        out.tailBand = (out.r1 > int1) ? (out.r1 - int1) : 0u;

        const bool hasPrev = (g > 0u);
        const bool hasNext = (g + 1u < tilesN);
        out.fbHead = hasPrev ? std::min(padIn, out.tileLen) : 0u;
        out.fbTail = hasNext ? std::min(padIn, out.tileLen - out.fbHead) : 0u;
        return out;
    }

    /// Computes exact total memory footprint (RingMeta + splat rings + seam box fallback) in O(1).
    [[nodiscard]] static uint64_t estimateMemoryBytes(uint32_t imgW, uint32_t imgH,
                                                      uint32_t tileSize, uint32_t tilesXIn,
                                                      uint32_t tilesYIn, uint32_t padIn) noexcept {
        struct AxisBucket {
            uint32_t g = 0;
            uint64_t count = 0;
        };
        auto buildBuckets = [](uint32_t tilesN,
                               std::array<AxisBucket, 4>& buckets) noexcept -> size_t {
            if (tilesN <= 4u) {
                for (uint32_t i = 0u; i < tilesN; ++i) {
                    buckets[i] = AxisBucket{i, 1ULL};
                }
                return static_cast<size_t>(tilesN);
            }
            buckets[0] = AxisBucket{0u, 1ULL};
            buckets[1] = AxisBucket{1u, static_cast<uint64_t>(tilesN - 3u)};
            buckets[2] = AxisBucket{tilesN - 2u, 1ULL};
            buckets[3] = AxisBucket{tilesN - 1u, 1ULL};
            return 4u;
        };

        std::array<AxisBucket, 4> xBuckets{};
        std::array<AxisBucket, 4> yBuckets{};
        const size_t nx = buildBuckets(tilesXIn, xBuckets);
        const size_t ny = buildBuckets(tilesYIn, yBuckets);

        uint64_t totalRingPixels = 0ULL;
        uint64_t totalFallbackPixels = 0ULL;
        for (size_t iy = 0u; iy < ny; ++iy) {
            const AxisTileGeom yg =
                computeAxisGeom(yBuckets[iy].g, tilesYIn, imgH, tileSize, padIn);
            for (size_t ix = 0u; ix < nx; ++ix) {
                const AxisTileGeom xg =
                    computeAxisGeom(xBuckets[ix].g, tilesXIn, imgW, tileSize, padIn);
                const uint64_t mult = mulSatU64(xBuckets[ix].count, yBuckets[iy].count);

                const bool dense = (yg.headBand + yg.tailBand >= yg.regLen ||
                                    xg.headBand + xg.tailBand >= xg.regLen);
                uint64_t ringSize = 0ULL;
                if (dense) {
                    ringSize = static_cast<uint64_t>(xg.regLen) * static_cast<uint64_t>(yg.regLen);
                } else {
                    const uint64_t midH =
                        static_cast<uint64_t>(yg.regLen - yg.headBand - yg.tailBand);
                    ringSize = static_cast<uint64_t>(yg.headBand + yg.tailBand) *
                                   static_cast<uint64_t>(xg.regLen) +
                               midH * static_cast<uint64_t>(xg.headBand + xg.tailBand);
                }
                totalRingPixels = addSatU64(totalRingPixels, mulSatU64(ringSize, mult));

                const bool hasAnySeam =
                    (yg.fbHead > 0u || yg.fbTail > 0u || xg.fbHead > 0u || xg.fbTail > 0u);
                if (hasAnySeam) {
                    const bool fbDense = (yg.fbHead + yg.fbTail >= yg.tileLen ||
                                          xg.fbHead + xg.fbTail >= xg.tileLen);
                    uint64_t fbSize = 0ULL;
                    if (fbDense) {
                        fbSize =
                            static_cast<uint64_t>(xg.tileLen) * static_cast<uint64_t>(yg.tileLen);
                    } else {
                        const uint64_t fbMidH =
                            static_cast<uint64_t>(yg.tileLen - yg.fbHead - yg.fbTail);
                        fbSize = static_cast<uint64_t>(yg.fbHead + yg.fbTail) *
                                     static_cast<uint64_t>(xg.tileLen) +
                                 fbMidH * static_cast<uint64_t>(xg.fbHead + xg.fbTail);
                    }
                    totalFallbackPixels = addSatU64(totalFallbackPixels, mulSatU64(fbSize, mult));
                }
            }
        }

        const uint64_t totalTiles = mulSatU64(tilesXIn, tilesYIn);
        const uint64_t metaBytes = mulSatU64(totalTiles, sizeof(RingMeta));
        const uint64_t splatBytes = mulSatU64(totalRingPixels, sizeof(LocalSplatPixel));
        const uint64_t fbBytes = mulSatU64(totalFallbackPixels, sizeof(glm::vec3));
        return addSatU64(metaBytes, addSatU64(splatBytes, fbBytes));
    }

    uint32_t tilesX = 0;
    uint32_t tilesY = 0;
    uint32_t pad = 1;
    std::vector<RingMeta> rings;
    std::vector<LocalSplatPixel> data;
    std::vector<glm::vec3> fallbackData;

    TileSeamStorage(uint32_t imgW, uint32_t imgH, uint32_t tileSize, uint32_t tilesXIn,
                    uint32_t tilesYIn, uint32_t padIn)
        : tilesX(tilesXIn), tilesY(tilesYIn), pad(padIn) {
        const size_t totalTiles = static_cast<size_t>(tilesX) * static_cast<size_t>(tilesY);
        rings.resize(totalTiles);

        size_t totalRingPixels = 0;
        size_t totalFallbackPixels = 0;
        for (uint32_t gy = 0; gy < tilesY; ++gy) {
            const AxisTileGeom yg = computeAxisGeom(gy, tilesY, imgH, tileSize, pad);

            for (uint32_t gx = 0; gx < tilesX; ++gx) {
                const AxisTileGeom xg = computeAxisGeom(gx, tilesX, imgW, tileSize, pad);

                RingMeta meta{};
                meta.rx0 = xg.r0;
                meta.ry0 = yg.r0;
                meta.rx1 = xg.r1;
                meta.ry1 = yg.r1;
                meta.regW = xg.regLen;
                meta.regH = yg.regLen;
                meta.topBand = yg.headBand;
                meta.botBand = yg.tailBand;
                meta.leftBand = xg.headBand;
                meta.rightBand = xg.tailBand;
                meta.dense = (meta.topBand + meta.botBand >= meta.regH ||
                              meta.leftBand + meta.rightBand >= meta.regW);
                meta.dataOffset = totalRingPixels;

                size_t ringSize = 0;
                if (meta.dense) {
                    ringSize = static_cast<size_t>(meta.regW) * static_cast<size_t>(meta.regH);
                } else {
                    const size_t midH =
                        static_cast<size_t>(meta.regH - meta.topBand - meta.botBand);
                    ringSize =
                        (static_cast<size_t>(meta.topBand) + static_cast<size_t>(meta.botBand)) *
                            static_cast<size_t>(meta.regW) +
                        midH * (static_cast<size_t>(meta.leftBand) +
                                static_cast<size_t>(meta.rightBand));
                }
                totalRingPixels += ringSize;

                meta.tileW = xg.tileLen;
                meta.tileH = yg.tileLen;
                meta.fbTop = yg.fbHead;
                meta.fbBot = yg.fbTail;
                meta.fbLeft = xg.fbHead;
                meta.fbRight = xg.fbTail;
                meta.fbOffset = totalFallbackPixels;
                const bool hasAnySeam =
                    (meta.fbTop > 0u || meta.fbBot > 0u || meta.fbLeft > 0u || meta.fbRight > 0u);
                if (hasAnySeam) {
                    meta.fbDense = (meta.fbTop + meta.fbBot >= meta.tileH ||
                                    meta.fbLeft + meta.fbRight >= meta.tileW);
                    if (meta.fbDense) {
                        meta.fbSize =
                            static_cast<size_t>(meta.tileW) * static_cast<size_t>(meta.tileH);
                    } else {
                        const size_t fbMidH =
                            static_cast<size_t>(meta.tileH - meta.fbTop - meta.fbBot);
                        meta.fbSize =
                            (static_cast<size_t>(meta.fbTop) + static_cast<size_t>(meta.fbBot)) *
                                static_cast<size_t>(meta.tileW) +
                            fbMidH * (static_cast<size_t>(meta.fbLeft) +
                                      static_cast<size_t>(meta.fbRight));
                    }
                    totalFallbackPixels += meta.fbSize;
                }

                rings[static_cast<size_t>(gy) * static_cast<size_t>(tilesX) +
                      static_cast<size_t>(gx)] = meta;
            }
        }

        data.resize(totalRingPixels);
        fallbackData.resize(totalFallbackPixels);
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

    void storeTileBoxFallback(uint32_t gx, uint32_t gy,
                              const std::vector<glm::vec3>& tileBoxFallback) noexcept {
        const RingMeta& m =
            rings[static_cast<size_t>(gy) * static_cast<size_t>(tilesX) + static_cast<size_t>(gx)];
        if (m.fbSize == 0u) {
            return;
        }
        glm::vec3* dst = fallbackData.data() + m.fbOffset;

        if (m.fbDense) {
            std::copy_n(tileBoxFallback.data(),
                        static_cast<size_t>(m.tileW) * static_cast<size_t>(m.tileH), dst);
            return;
        }

        size_t out = 0;
        if (m.fbTop > 0u) {
            const size_t n = static_cast<size_t>(m.fbTop) * static_cast<size_t>(m.tileW);
            std::copy_n(tileBoxFallback.data(), n, dst + out);
            out += n;
        }
        if (m.fbBot > 0u) {
            const size_t srcStart =
                static_cast<size_t>(m.tileH - m.fbBot) * static_cast<size_t>(m.tileW);
            const size_t n = static_cast<size_t>(m.fbBot) * static_cast<size_t>(m.tileW);
            std::copy_n(tileBoxFallback.data() + srcStart, n, dst + out);
            out += n;
        }
        for (uint32_t ty = m.fbTop; ty < m.tileH - m.fbBot; ++ty) {
            const size_t rowBase = static_cast<size_t>(ty) * static_cast<size_t>(m.tileW);
            if (m.fbLeft > 0u) {
                std::copy_n(tileBoxFallback.data() + rowBase, m.fbLeft, dst + out);
                out += m.fbLeft;
            }
            if (m.fbRight > 0u) {
                std::copy_n(tileBoxFallback.data() + rowBase + (m.tileW - m.fbRight), m.fbRight,
                            dst + out);
                out += m.fbRight;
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

    [[nodiscard]] inline glm::vec3 fetchBoxFallback(uint32_t gx, uint32_t gy, uint32_t tx,
                                                    uint32_t ty) const noexcept {
        const RingMeta& m =
            rings[static_cast<size_t>(gy) * static_cast<size_t>(tilesX) + static_cast<size_t>(gx)];
        const size_t idx = m.localFallbackIndex(tx, ty);
        if (idx == kInvalidRingIndex) {
            return glm::vec3{0.0f};
        }
        return fallbackData[m.fbOffset + idx];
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

    const uint32_t clampedTileSize = std::clamp(config.tileSize, kMinTileSize, kMaxTileSize);
    const uint32_t tilesX = 1u + (config.width - 1u) / clampedTileSize;
    const uint32_t tilesY = 1u + (config.height - 1u) / clampedTileSize;
    const uint64_t totalTiles64 = static_cast<uint64_t>(tilesX) * static_cast<uint64_t>(tilesY);

    const uint32_t hwThreads = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t requestedThreads = (config.threadCount > 0u)
                                          ? std::min(config.threadCount, kMaxRenderThreads)
                                          : std::min(hwThreads, kMaxRenderThreads);
    const uint32_t numThreads = static_cast<uint32_t>(
        std::max<uint64_t>(1ULL, std::min<uint64_t>(requestedThreads, totalTiles64)));

    const uint32_t clampedSpp = std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
    const bool adaptiveActive = config.adaptiveSampling && clampedSpp > 1u;
    const bool dofActive = config.enableDof && std::isfinite(config.aperture) &&
                           config.aperture > 1e-5f &&
                           snapshot->camera.projection == scene::ProjectionType::Perspective;
    const bool useFilmSplatting = !config.showSampleHeatmap && (clampedSpp > 1u || dofActive) &&
                                  config.reconstructionFilter != scene::ReconstructionFilter::Box;
    const uint32_t filterPad =
        useFilmSplatting
            ? static_cast<uint32_t>(std::max(
                  1, static_cast<int>(std::ceil(
                         effectiveFilterRadius(config.reconstructionFilter, config.filterRadius) -
                         0.5f))))
            : 0u;

    // Accurately budget Framebuffer (linear + RGBA8 + UI staging ~24 B/px), tile list,
    // TileSeamStorage (splat + seam fallback rings), and per-worker scratch + adaptive buffers.
    const uint64_t pixelCount64 =
        static_cast<uint64_t>(config.width) * static_cast<uint64_t>(config.height);
    const uint64_t fbBytes = mulSatU64(pixelCount64, 24ULL);
    const uint64_t tileListBytes = mulSatU64(totalTiles64, sizeof(TileRect));
    const uint64_t seamBytes =
        useFilmSplatting
            ? TileSeamStorage::estimateMemoryBytes(config.width, config.height, clampedTileSize,
                                                   tilesX, tilesY, filterPad)
            : 0ULL;

    const uint64_t maxTilePixels =
        static_cast<uint64_t>(clampedTileSize) * static_cast<uint64_t>(clampedTileSize);
    uint64_t perWorkerBytes = mulSatU64(maxTilePixels, sizeof(glm::vec3)); // tileLinear
    if (useFilmSplatting) {
        const uint64_t maxRegSide =
            static_cast<uint64_t>(clampedTileSize) + 2ULL * static_cast<uint64_t>(filterPad);
        const uint64_t localSplatBytes =
            mulSatU64(mulSatU64(maxRegSide, maxRegSide), sizeof(LocalSplatPixel));
        const uint64_t seamMaskBytes = mulSatU64(maxTilePixels, sizeof(uint8_t));
        const uint64_t boxFallbackBytes = mulSatU64(maxTilePixels, sizeof(glm::vec3));
        perWorkerBytes = addSatU64(
            perWorkerBytes, addSatU64(localSplatBytes, addSatU64(seamMaskBytes, boxFallbackBytes)));
    }
    if (adaptiveActive) {
        const uint64_t adaptStateBytes = mulSatU64(maxTilePixels, sizeof(AdaptivePixelState));
        const uint64_t pass1ALumBytes = mulSatU64(maxTilePixels, sizeof(double));
        perWorkerBytes = addSatU64(perWorkerBytes, addSatU64(adaptStateBytes, pass1ALumBytes));
        if (useFilmSplatting) {
            const uint64_t sampleVecBytes = addSatU64(sizeof(std::vector<FilmSample>),
                                                      mulSatU64(clampedSpp, sizeof(FilmSample)));
            perWorkerBytes = addSatU64(perWorkerBytes, mulSatU64(maxTilePixels, sampleVecBytes));
        }
    }
    const uint64_t workerBytes = mulSatU64(numThreads, perWorkerBytes);
    const uint64_t estimatedBytes =
        addSatU64(addSatU64(fbBytes, tileListBytes), addSatU64(seamBytes, workerBytes));
    if (estimatedBytes > kMaxRenderMemoryBytes) {
        return core::Result<void>::err(
            "Cannot start render: estimated memory footprint exceeds 8 GiB budget.");
    }

    std::scoped_lock lifecycleLock(m_lifecycleMutex);
    if (m_running.load(std::memory_order_acquire)) {
        return core::Result<void>::err("Cannot start render: a render is already in progress.");
    }

    joinWorkersLocked();

    auto abortSetup = [&](const char* staticMsg, std::string* dynamicMsg) noexcept {
        m_startGate.store(2u, std::memory_order_release);
        m_startGate.notify_all();
        m_cancelRequested.store(true, std::memory_order_release);
        m_phase1Remaining.store(0u, std::memory_order_release);
        m_phase1Remaining.notify_all();
        joinWorkersLocked();
        m_activeWorkers.store(0u, std::memory_order_release);
        {
            std::scoped_lock lock(m_stateMutex);
            m_state = RenderState::Failed;
            m_staticErrorMessage = staticMsg;
            if (dynamicMsg != nullptr) {
                try {
                    m_errorMessage = *dynamicMsg;
                } catch (...) {
                    m_staticErrorMessage = "Failed to start render: out of memory";
                }
            } else {
                m_errorMessage.clear();
            }
        }
        m_running.store(false, std::memory_order_release);
    };

    try {
        const auto renderBeginTime = std::chrono::steady_clock::now();

        // Perform all fallible allocations (tile list, seam storage, worker threads) BEFORE
        // resizing/clearing `targetFramebuffer` so a failed start never destroys a prior image.
        std::vector<TileRect> newTiles;
        newTiles.reserve(static_cast<size_t>(totalTiles64));
        for (uint32_t ty = 0; ty < tilesY; ++ty) {
            const uint32_t y0 = ty * clampedTileSize;
            const uint32_t tileH = std::min(clampedTileSize, config.height - y0);
            for (uint32_t tx = 0; tx < tilesX; ++tx) {
                const uint32_t x0 = tx * clampedTileSize;
                const uint32_t tileW = std::min(clampedTileSize, config.width - x0);
                newTiles.push_back(TileRect{x0, y0, tileW, tileH, tx, ty});
            }
        }

        const double imgCenterX = 0.5 * static_cast<double>(config.width);
        const double imgCenterY = 0.5 * static_cast<double>(config.height);
        std::sort(newTiles.begin(), newTiles.end(),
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

        std::shared_ptr<TileSeamStorage> seamStorage;
        if (useFilmSplatting) {
            seamStorage = std::make_shared<TileSeamStorage>(
                config.width, config.height, clampedTileSize, tilesX, tilesY, filterPad);
        }

        std::vector<std::thread> newWorkers;
        newWorkers.reserve(numThreads);

        m_tiles = std::move(newTiles);
        m_workers = std::move(newWorkers);

        m_startGate.store(0u, std::memory_order_release);
        m_cancelRequested.store(false, std::memory_order_release);
        m_finalizing.store(false, std::memory_order_release);
        m_nextTile.store(0, std::memory_order_relaxed);
        m_nextSeamTile.store(0, std::memory_order_relaxed);
        m_phase1Remaining.store(numThreads + 1u, std::memory_order_release);
        m_activeWorkers.store(numThreads + 1u, std::memory_order_release);

        for (uint32_t i = 0; i < numThreads; ++i) {
            m_workers.emplace_back(&WhittedCpuEngine::workerLoop, this, snapshot, config,
                                   &targetFramebuffer, seamStorage);
        }

        const glm::vec3 safeBackground =
            sanitizeNonNegVec3(config.backgroundColor, glm::vec3{0.08f, 0.09f, 0.11f});
        const float safeExposure =
            (std::isfinite(config.exposure) && config.exposure > 0.0f) ? config.exposure : 1.0f;
        targetFramebuffer.resizeAndClear(config.width, config.height, safeBackground, safeExposure,
                                         config.acesToneMap);

        const auto setupEndTime = std::chrono::steady_clock::now();
        const double setupMs =
            std::chrono::duration<double, std::milli>(setupEndTime - renderBeginTime).count();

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
            m_staticErrorMessage = nullptr;
        }
        m_running.store(true, std::memory_order_release);

        m_startGate.store(1u, std::memory_order_release);
        m_startGate.notify_all();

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
    } catch (const std::bad_alloc&) {
        abortSetup("Failed to start render: out of memory.", nullptr);
        return core::Result<void>::err("Failed to start render: out of memory.");
    } catch (const std::exception& ex) {
        std::string errMsg;
        try {
            errMsg = std::string{"Failed to start render: "} + ex.what();
        } catch (...) {
            abortSetup("Failed to start render: out of memory.", nullptr);
            return core::Result<void>::err("Failed to start render: out of memory.");
        }
        abortSetup(nullptr, &errMsg);
        return core::Result<void>::err(std::move(errMsg));
    } catch (...) {
        abortSetup("Failed to start render: unknown error.", nullptr);
        return core::Result<void>::err("Failed to start render: unknown error.");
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
        out.errorMessage =
            (m_staticErrorMessage != nullptr) ? std::string{m_staticErrorMessage} : m_errorMessage;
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
    // Wait until startRender() finishes fallible setup (including Framebuffer resize).
    // If setup aborted (gate == 2), exit immediately without touching framebuffer or state.
    {
        uint32_t gate = m_startGate.load(std::memory_order_acquire);
        while (gate == 0u) {
            m_startGate.wait(0u, std::memory_order_acquire);
            gate = m_startGate.load(std::memory_order_acquire);
        }
        if (gate != 1u) {
            return;
        }
    }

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
                                         ? std::clamp(config.adaptiveThreshold, 1e-5f, 1.0f)
                                         : 0.015f;
        pixelCtx.dofActive = config.enableDof && std::isfinite(config.aperture) &&
                             config.aperture > 1e-5f &&
                             snapshot->camera.projection == scene::ProjectionType::Perspective;
        pixelCtx.focusDist =
            std::isfinite(config.focusDistance)
                ? std::clamp(config.focusDistance, kMinFocusDistance, kMaxFocusDistance)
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
        std::vector<glm::vec3> tileBoxFallback;
        std::vector<LocalSplatPixel> localSplat;
        std::vector<uint8_t> seamMask;
        std::vector<AdaptivePixelState> tileAdapt;
        std::vector<double> pass1ALum;
        std::vector<std::vector<FilmSample>> tileAdaptSamples;

        const size_t maxTilePixels =
            static_cast<size_t>(clampedTileSize) * static_cast<size_t>(clampedTileSize);
        tileLinear.reserve(maxTilePixels);
        if (useSplatting) {
            const size_t maxRegSide =
                static_cast<size_t>(clampedTileSize) + 2u * static_cast<size_t>(padU);
            tileBoxFallback.reserve(maxTilePixels);
            localSplat.reserve(maxRegSide * maxRegSide);
            seamMask.reserve(maxTilePixels);
        }
        if (pixelCtx.adaptiveActive) {
            tileAdapt.resize(maxTilePixels);
            pass1ALum.resize(maxTilePixels);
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
            const size_t tileCount =
                static_cast<size_t>(tile.width) * static_cast<size_t>(tile.height);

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
                tileBoxFallback.assign(tileCount, glm::vec3{0.0f});
            } else {
                tileLinear.resize(tileCount);
            }

            uint64_t tileRays = 0;
            uint64_t tileSamples = 0;
            uint64_t tilePixels = 0;
            bool aborted = false;

            if (pixelCtx.adaptiveActive) {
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

                // Pass 1B: neighbor-contrast refinement using immutable Pass 1A luminances so
                // refinement is 100% scan-direction independent and deterministic.
                if (!aborted) {
                    for (size_t idx = 0; idx < tileCount; ++idx) {
                        pass1ALum[idx] =
                            (tileAdapt[idx].lumCount > 0u) ? tileAdapt[idx].lumMean : -1.0;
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
                            const size_t idx = rowOffset + tx;
                            AdaptivePixelState& st = tileAdapt[idx];
                            const double centerLum = pass1ALum[idx];
                            if (st.samplesTaken >= pixelCtx.spp || centerLum < 0.0) {
                                continue;
                            }
                            double maxContrast = 0.0;
                            auto checkNb = [&](size_t nbIdx) noexcept {
                                const double nbLum = pass1ALum[nbIdx];
                                if (nbLum >= 0.0) {
                                    maxContrast =
                                        std::max(maxContrast, std::abs(centerLum - nbLum));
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
                                std::max(centerLum, 0.05);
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
                            tileBoxFallback[idx] =
                                (st.validSamples > 0u)
                                    ? glm::vec3{st.colorSum *
                                                (1.0 / static_cast<double>(st.validSamples))}
                                    : glm::vec3{0.0f};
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
                        } else {
                            tileBoxFallback[rowOffset + tx] = pxResult.color;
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
            // Check cancellation BEFORE committing pixels or incrementing completion counters so
            // mid-tile cancels never write partial/black rows or inflate completed pixel counts.
            if (aborted || m_cancelRequested.load(std::memory_order_acquire)) {
                break;
            }

            if (useSplatting) {
                // Save compact border+halo ring & seam fallback into disjoint tile slots.
                seamStorage->storeTileRing(tile.gridX, tile.gridY, localSplat);
                seamStorage->storeTileBoxFallback(tile.gridX, tile.gridY, tileBoxFallback);

                // Resolve all pixels coherently from this tile's own localSplat for live preview
                // (eliminating torn cross-channel previews mid-render or on cancellation).
                tileLinear.resize(tileCount);
                const uint32_t offX = tile.x0 - rx0;
                const uint32_t offY = tile.y0 - ry0;
                for (uint32_t ty = 0; ty < tile.height; ++ty) {
                    const size_t tileRow =
                        static_cast<size_t>(ty) * static_cast<size_t>(tile.width);
                    const size_t localRow =
                        static_cast<size_t>(offY + ty) * static_cast<size_t>(regW) +
                        static_cast<size_t>(offX);
                    for (uint32_t tx = 0; tx < tile.width; ++tx) {
                        tileLinear[tileRow + tx] = resolveLocalSplat(localSplat[localRow + tx],
                                                                     tileBoxFallback[tileRow + tx]);
                    }
                }
                if (m_cancelRequested.load(std::memory_order_acquire)) {
                    break;
                }
                framebuffer->writeTile(tile.x0, tile.y0, tile.width, tile.height, tileLinear,
                                       config.exposure, config.acesToneMap);
            } else {
                framebuffer->writeTile(tile.x0, tile.y0, tile.width, tile.height, tileLinear,
                                       config.exposure, config.acesToneMap);
            }
            m_samplesEvaluated.fetch_add(tileSamples, std::memory_order_release);
            m_pixelsCompleted.fetch_add(tilePixels, std::memory_order_release);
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
                                        sumR += static_cast<double>(contrib.rgba[0]);
                                        sumG += static_cast<double>(contrib.rgba[1]);
                                        sumB += static_cast<double>(contrib.rgba[2]);
                                        sumW += static_cast<double>(contrib.rgba[3]);
                                    }
                                }
                            }

                            glm::vec3 color{0.0f};
                            if (std::isfinite(sumW) &&
                                sumW > static_cast<double>(kMinFilterWeightSum)) {
                                const double invW = 1.0 / sumW;
                                color = glm::max(glm::vec3{static_cast<float>(sumR * invW),
                                                           static_cast<float>(sumG * invW),
                                                           static_cast<float>(sumB * invW)},
                                                 glm::vec3{0.0f});
                            } else {
                                color = glm::max(
                                    seamStorage->fetchBoxFallback(tile.gridX, tile.gridY, tx, ty),
                                    glm::vec3{0.0f});
                            }
                            tileLinear[tileRow + tx] = color;
                            seamMask[tileRow + tx] = 1u;
                            anySeamPixel = true;
                        }
                    }

                    if (anySeamPixel && !m_cancelRequested.load(std::memory_order_acquire)) {
                        framebuffer->writeMaskedTile(tile.x0, tile.y0, tile.width, tile.height,
                                                     tileLinear, seamMask, config.exposure,
                                                     config.acesToneMap);
                    }
                }
            }
        }
    } catch (const std::bad_alloc&) {
        // Allocation-free OOM error reporting: never allocate std::string inside bad_alloc catch.
        m_cancelRequested.store(true, std::memory_order_release);
        m_phase1Remaining.notify_all();
        std::scoped_lock lock(m_stateMutex);
        m_state = RenderState::Failed;
        if (m_staticErrorMessage == nullptr && m_errorMessage.empty()) {
            m_staticErrorMessage = "Render worker failed: out of memory";
        }
    } catch (const std::exception& ex) {
        m_cancelRequested.store(true, std::memory_order_release);
        m_phase1Remaining.notify_all();
        std::scoped_lock lock(m_stateMutex);
        m_state = RenderState::Failed;
        if (m_staticErrorMessage == nullptr && m_errorMessage.empty()) {
            try {
                m_errorMessage = std::string{"Render worker failed: "} + ex.what();
            } catch (...) {
                m_staticErrorMessage = "Render worker failed";
            }
        }
    } catch (...) {
        m_cancelRequested.store(true, std::memory_order_release);
        m_phase1Remaining.notify_all();
        std::scoped_lock lock(m_stateMutex);
        m_state = RenderState::Failed;
        if (m_staticErrorMessage == nullptr && m_errorMessage.empty()) {
            m_staticErrorMessage = "Render worker failed with an unknown exception";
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
