#include "render/engines/pathtracer_cpu/pathtracer_cpu_engine.hpp"

#include "core/math.hpp"
#include "core/simd.hpp"
#include "render/caustic_photon_map.hpp"
#include "render/denoiser.hpp"
#include "render/path_guiding.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <numbers>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace rs::render::pathtracer {

namespace {

constexpr float kBaseRayBias = 1e-4f;
constexpr float kBiasedRayTMin = 1e-7f;
constexpr float kZeroNormalSqEps = 1e-30f;
constexpr uint32_t kMinTileSize = 8u;
constexpr uint32_t kMaxTileSize = 128u;
constexpr uint32_t kMaxRenderThreads = 256u;
constexpr size_t kMinObjectsForBvh = 8u;
constexpr uint32_t kMaxSamplesPerPixel = 16384u;
constexpr uint32_t kHardMaxBounces = 32u;
constexpr float kMaxSampleRadiance = 1e6f;
constexpr float kMinFocusDistance = 0.05f;
constexpr float kMaxAperture = 5.0f;
constexpr uint32_t kLensSeedOffset = 9973u;
constexpr size_t kSkyLutSize = 512u;
constexpr float kMinAlpha = 0.002f;
constexpr float kSmoothGlassRoughnessCutoff = 0.03f;
constexpr size_t kDirectLightLoopCutoff = 4u;
constexpr size_t kInvalidLightIndex = std::numeric_limits<size_t>::max();
constexpr uint32_t kMaxAlphaPassThroughs = 32u;
constexpr uint32_t kMaxFalseBoundaryPassThroughs = 16u;
constexpr int kMaxMediumStack = 6;
constexpr uint32_t kMaxSssWalkSteps = 48u;
constexpr float kMaxVolumeDist = 250.0f;
constexpr uint32_t kMaxDeltaTrackingSteps = 128u;
constexpr uint32_t kRestirMinCandidates = 4u;
constexpr uint32_t kRestirMaxCandidates = 64u;
constexpr uint32_t kRestirMaxSpatialPasses = 3u;
constexpr uint32_t kRestirSpatialNeighbors = 5u;
constexpr float kRestirSpatialRadiusPx = 12.0f;
constexpr float kRestirDepthThreshold = 0.10f;
constexpr float kRestirNormalDotMin = 0.85f;
constexpr uint32_t kRestirSampleCountCapFactor = 20u;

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

/// Scale-safe unit vector normalization handling extreme-scale normal matrices (e.g. >1e6-scaled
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

/// Ensures an interpolated or normal-mapped shading normal `N` produces a valid reflection above
/// the geometric triangle plane `Ng` for viewer direction `V = -ray.dir` (Blender Cycles /
/// Keller-Estevez `ensure_valid_reflection`). Eliminates pitch-black grazing rim bands on
/// smooth-shaded beveled glass & glossy meshes without altering valid surface normals.
[[nodiscard]] inline glm::vec3 ensureValidShadingNormal(const glm::vec3& Ng, const glm::vec3& V,
                                                        const glm::vec3& N) noexcept {
    const float iDotNg = glm::dot(V, Ng);
    if (!(iDotNg > 1e-6f) || !std::isfinite(iDotNg)) {
        return Ng;
    }
    const float threshold = std::min(0.9f * iDotNg, 0.01f);
    const float iDotN = glm::dot(V, N);
    const glm::vec3 R = 2.0f * iDotN * N - V;
    if (iDotN > 1e-4f && glm::dot(R, Ng) >= threshold) {
        return N;
    }

    float lo = 0.0f;
    float hi = 1.0f;
    glm::vec3 bestN = Ng;
    for (int iter = 0; iter < 8; ++iter) {
        const float mid = 0.5f * (lo + hi);
        const glm::vec3 cand = safeNormalize(glm::mix(N, Ng, mid), Ng);
        const float cDotI = glm::dot(V, cand);
        const glm::vec3 cR = 2.0f * cDotI * cand - V;
        if (cDotI > 1e-4f && glm::dot(cR, Ng) >= threshold) {
            bestN = cand;
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return bestN;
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

struct TileRect {
    uint32_t x0 = 0;
    uint32_t y0 = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct PassBatch {
    uint32_t sampleStart = 0;
    uint32_t sampleEnd = 0;
    uint32_t progressWeight = 1;
    bool isFirstPass = false;
};

struct SceneHit {
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec3 geometricNormal{0.0f, 1.0f, 0.0f};
    glm::vec2 texCoord{0.0f, 0.0f};
    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f};
    bool frontFace = true;
    bool isMesh = false;
    bool hasTexCoord = false;
    bool hasTangent = false;
    uint32_t objectIndex = 0u;
    uint32_t triangleIndex = 0u;
    const CompiledObject* object = nullptr;
};

struct LocalObjectHit {
    float t = 0.0f;
    glm::vec3 localShadingNormal{0.0f, 1.0f, 0.0f};
    glm::vec3 localGeometricNormal{0.0f, 1.0f, 0.0f};
    glm::vec2 texCoord{0.0f, 0.0f};
    glm::vec4 localTangent{1.0f, 0.0f, 0.0f, 1.0f};
    uint32_t triangleIndex = 0u;
    bool frontFace = true;
    bool isMesh = false;
    bool hasTexCoord = false;
    bool hasTangent = false;
};

struct AreaLightHit {
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    float cosLight = 0.0f;
    const CompiledLight* light = nullptr;
};

struct PrimaryAov {
    glm::vec3 albedo{0.0f};
    glm::vec3 normal{0.0f}; // Unit world-space shading normal, or {0,0,0} on sky miss
};

/// Fast deterministic 32-bit PCG hash (bit-exact across runs and thread counts).
[[nodiscard]] inline uint32_t pcgHash(uint32_t input) noexcept {
    const uint32_t state = input * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

[[nodiscard]] inline uint32_t pixelHash(uint32_t px, uint32_t py) noexcept {
    return pcgHash(px ^ pcgHash(py + 0x9e3779b9u));
}

[[nodiscard]] inline float hashToUnitFloat(uint32_t hash) noexcept {
    return static_cast<float>(hash >> 8u) * (1.0f / 16777216.0f);
}

[[nodiscard]] inline float fractDoubleToUnitFloat(double value) noexcept {
    const double frac = value - std::floor(value);
    const float result = static_cast<float>(frac);
    return (result >= 1.0f) ? 0.0f : std::max(result, 0.0f);
}

[[nodiscard]] inline glm::vec2 samplePcg2D(uint32_t px, uint32_t py,
                                           uint32_t sampleIndex) noexcept {
    const uint32_t seed =
        pcgHash(px ^ pcgHash(py + 0x9e3779b9u) ^ pcgHash(sampleIndex + 0x85ebca6bu));
    return glm::vec2{
        hashToUnitFloat(pcgHash(seed)),
        hashToUnitFloat(pcgHash(seed + 1u)),
    };
}

/// Deterministic per-pixel, per-sample PCG-32 PRNG so 1 thread and N threads produce bit-for-bit
/// identical Monte Carlo paths.
class Pcg32Rng {
public:
    Pcg32Rng(uint32_t px, uint32_t py, uint32_t sampleIdx) noexcept {
        const uint32_t h0 = pcgHash(px ^ pcgHash(py + 0x9e3779b9u));
        const uint32_t h1 = pcgHash(sampleIdx + 0x85ebca6bu);
        const uint64_t initState = (static_cast<uint64_t>(pcgHash(h0 ^ h1)) << 32u) |
                                   static_cast<uint64_t>(pcgHash(h0 + h1 * 0x27d4eb2du + 1u));
        const uint64_t initSeq =
            (static_cast<uint64_t>(pcgHash(px * 0x27d4eb2du ^ sampleIdx)) << 32u) |
            static_cast<uint64_t>(pcgHash(py * 0x165667b1u ^ (sampleIdx + 17u)));
        m_state = 0u;
        m_inc = (initSeq << 1u) | 1u;
        (void)nextU32();
        m_state += initState;
        (void)nextU32();
    }

    [[nodiscard]] inline uint32_t nextU32() noexcept {
        const uint64_t oldState = m_state;
        m_state = oldState * 6364136223846793005ULL + m_inc;
        const uint32_t xorshifted = static_cast<uint32_t>(((oldState >> 18u) ^ oldState) >> 27u);
        const uint32_t rot = static_cast<uint32_t>(oldState >> 59u);
        return std::rotr(xorshifted, static_cast<int>(rot));
    }

    [[nodiscard]] inline float nextFloat() noexcept {
        return static_cast<float>(nextU32() >> 8u) * (1.0f / 16777216.0f);
    }

    [[nodiscard]] inline glm::vec2 next2D() noexcept {
        const float u0 = nextFloat();
        const float u1 = nextFloat();
        return glm::vec2{u0, u1};
    }

private:
    uint64_t m_state = 0u;
    uint64_t m_inc = 1u;
};

struct SamplerGrid {
    uint32_t gridX = 1;
    uint32_t gridY = 1;
    float invGridX = 1.0f;
    float invGridY = 1.0f;
    std::vector<uint32_t> progressiveCells;
};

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
[[nodiscard]] inline glm::vec2 sampleConcentricDisk(glm::vec2 u01) noexcept {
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

[[nodiscard]] inline core::Ray applyThinLensDof(const core::Ray& primary, glm::vec2 disk,
                                                float aperture, float focusDist,
                                                const glm::vec3& camForward,
                                                const glm::vec3& camRight,
                                                const glm::vec3& camUp) noexcept {
    const float cosAngle = std::max(glm::dot(primary.dir, camForward), 1e-4f);
    const glm::vec3 focalOffset = primary.dir * (focusDist / cosAngle);
    const glm::vec3 lensOffset = (disk.x * camRight + disk.y * camUp) * aperture;
    const glm::vec3 dofOrigin = primary.origin + lensOffset;
    return core::Ray{dofOrigin, safeNormalize(focalOffset - lensOffset, primary.dir)};
}

/// Seamless fallback tangent eliminating Pixar ONB's `N.z == 0` hemisphere seam while preserving
/// horizontal `+X` tangents on flat XZ ground planes (`N = (0, ±1, 0)`).
[[nodiscard]] inline glm::vec3 makeFallbackTangent(const glm::vec3& n) noexcept {
    const glm::vec3 ref =
        (std::abs(n.y) < 0.999f) ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{0.0f, 0.0f, -1.0f};
    return safeNormalize(glm::cross(ref, n), glm::vec3{1.0f, 0.0f, 0.0f});
}

[[nodiscard]] inline float rec709Luminance(const glm::vec3& rgb) noexcept {
    return glm::dot(rgb, glm::vec3{0.2126f, 0.7152f, 0.0722f});
}

[[nodiscard]] inline glm::vec3 clampLuminance(const glm::vec3& rgb, float maxLum) noexcept {
    if (!isFiniteVec3(rgb)) {
        return glm::vec3{0.0f};
    }
    const glm::vec3 nonNeg = glm::max(rgb, glm::vec3{0.0f});
    if (!std::isfinite(maxLum) || maxLum <= 0.0f) {
        return nonNeg;
    }
    const float lum = rec709Luminance(nonNeg);
    if (!std::isfinite(lum)) {
        const float maxC = maxAbsComponent(nonNeg);
        if (maxC > 0.0f && std::isfinite(maxC)) {
            const glm::vec3 unit = nonNeg / maxC;
            const float unitLum = rec709Luminance(unit);
            return (unitLum > 1e-8f && std::isfinite(unitLum)) ? (unit * (maxLum / unitLum))
                                                               : glm::vec3{0.0f};
        }
        return glm::vec3{0.0f};
    }
    if (lum > maxLum && lum > 1e-8f) {
        return nonNeg * (maxLum / lum);
    }
    return nonNeg;
}

[[nodiscard]] inline glm::vec3 sanitizeRgb(const glm::vec3& rgb) noexcept {
    if (!isFiniteVec3(rgb)) {
        return glm::vec3{0.0f};
    }
    return glm::clamp(rgb, glm::vec3{0.0f}, glm::vec3{kMaxSampleRadiance});
}

[[nodiscard]] inline glm::vec3 sanitizeClamp01(const glm::vec3& rgb) noexcept {
    if (!isFiniteVec3(rgb)) {
        return glm::vec3{0.0f};
    }
    return glm::clamp(rgb, glm::vec3{0.0f}, glm::vec3{1.0f});
}

/// Power heuristic (beta = 2) for Veach Multiple Importance Sampling.
[[nodiscard]] inline float misPowerHeuristic(float pdfA, float pdfB) noexcept {
    if (pdfA <= 0.0f || !std::isfinite(pdfA)) {
        return 0.0f;
    }
    if (pdfB <= 0.0f || !std::isfinite(pdfB)) {
        return 1.0f;
    }
    const double a2 = static_cast<double>(pdfA) * static_cast<double>(pdfA);
    const double b2 = static_cast<double>(pdfB) * static_cast<double>(pdfB);
    const double denom = a2 + b2;
    return (denom > 0.0) ? static_cast<float>(a2 / denom) : 0.0f;
}

/// Precomputed 1D LUT for the C^1-continuous sky gradient over ray.dir.y in [-1, +1].
struct SkyLut {
    bool useGradient = false;
    bool fogOverridesSky = false;
    glm::vec3 flatColor{0.0f};
    std::array<glm::vec3, kSkyLutSize + 1> table{};

    void build(const RenderConfig& config) noexcept {
        fogOverridesSky = config.enableFog && !config.ptEnableVolumetricFog &&
                          std::isfinite(config.fogDensity) && config.fogDensity > 0.0f;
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
            table[i] = glm::max(bg, glm::vec3{0.0f});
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

[[nodiscard]] inline glm::vec3 sampleEnvironmentRadiance(const SceneSnapshot& snapshot,
                                                         const RenderConfig& config,
                                                         const glm::vec3& rayDir) noexcept {
    const float intensity = std::isfinite(config.environmentIntensity)
                                ? std::max(0.0f, config.environmentIntensity)
                                : 1.0f;
    const auto& envTex = *snapshot.textures[static_cast<size_t>(snapshot.environmentTexIndex)];
    const glm::vec3 sampled =
        envTex.sampleEnvironment(rayDir, config.environmentRotationDeg) * intensity;
    return sanitizeNonNegVec3(sampled);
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

/// Binary searches a monotonic CDF `cdf[0..count]` (`cdf[0]=0, cdf[count]=1`) for index `idx`
/// such that `cdf[idx] <= u < cdf[idx + 1]`, also returning normalized sub-texel residual in [0,1).
[[nodiscard]] inline uint32_t sampleCdfIndex(const float* cdf, uint32_t count, float u,
                                             float& outSub) noexcept {
    uint32_t lo = 0u;
    uint32_t hi = count;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (cdf[mid] <= u) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const float c0 = cdf[lo];
    const float c1 = cdf[lo + 1u];
    const float dc = c1 - c0;
    outSub = (dc > 1e-12f) ? std::clamp((u - c0) / dc, 0.0f, 0.999999f) : 0.5f;
    return lo;
}

/// Importance-samples a direction from the precomputed 2D HDRI CDF table (accounting for yaw
/// rotation) and outputs the exact solid-angle PDF `outPdf`.
[[nodiscard]] inline glm::vec3 sampleHdriImportance(const SceneSnapshot& snapshot,
                                                    const RenderConfig& config, float u1, float u2,
                                                    float& outPdf) noexcept {
    const HdriImportanceTable& table = snapshot.hdriImportance;
    if (!table.valid()) {
        outPdf = 0.0f;
        return glm::vec3{0.0f, 1.0f, 0.0f};
    }

    float subY = 0.5f;
    const uint32_t y = sampleCdfIndex(table.marginalCdf.data(), table.height, u1, subY);

    const float* rowCdf = table.conditionalCdf.data() +
                          static_cast<size_t>(y) * (static_cast<size_t>(table.width) + 1u);
    float subX = 0.5f;
    const uint32_t x = sampleCdfIndex(rowCdf, table.width, u2, subX);

    const float u = (static_cast<float>(x) + subX) / static_cast<float>(table.width);
    const float v = (static_cast<float>(y) + subY) / static_cast<float>(table.height);

    const float theta = v * core::kPi;
    const float sinTheta = std::sin(theta);
    const float cosTheta = std::cos(theta);
    const float rotOffset = std::isfinite(config.environmentRotationDeg)
                                ? (config.environmentRotationDeg / 360.0f)
                                : 0.0f;
    const float phi = (u - rotOffset - 0.5f) * core::kTwoPi;

    const glm::vec3 dir{sinTheta * std::cos(phi), cosTheta, sinTheta * std::sin(phi)};

    const float pDiscrete =
        table.pixelPdf[static_cast<size_t>(y) * static_cast<size_t>(table.width) + x];
    const float pdf = pDiscrete * static_cast<float>(table.width) *
                      static_cast<float>(table.height) /
                      (2.0f * core::kPi * core::kPi * std::max(sinTheta, 1e-4f));
    outPdf = (std::isfinite(pdf) && pdf > 0.0f) ? pdf : 0.0f;
    return dir;
}

/// Evaluates the exact solid-angle PDF of sampling `worldDir` via `sampleHdriImportance`.
[[nodiscard]] inline float evalHdriImportancePdf(const SceneSnapshot& snapshot,
                                                 const RenderConfig& config,
                                                 const glm::vec3& worldDir) noexcept {
    const HdriImportanceTable& table = snapshot.hdriImportance;
    if (!table.valid()) {
        return 0.0f;
    }

    const glm::vec3 d = safeNormalize(worldDir, glm::vec3{0.0f, 1.0f, 0.0f});
    const float rotOffset = std::isfinite(config.environmentRotationDeg)
                                ? (config.environmentRotationDeg / 360.0f)
                                : 0.0f;
    const float azimuth = (d.x == 0.0f && d.z == 0.0f) ? 0.0f : std::atan2(d.z, d.x);
    float u = azimuth * (1.0f / core::kTwoPi) + 0.5f + rotOffset;
    u = u - std::floor(u);
    if (u >= 1.0f || u < 0.0f || !std::isfinite(u)) {
        u = 0.0f;
    }

    const float theta = std::acos(std::clamp(d.y, -1.0f, 1.0f));
    const float v = std::clamp(theta * (1.0f / core::kPi), 0.0f, 0.999999f);

    const uint32_t x =
        std::min(static_cast<uint32_t>(u * static_cast<float>(table.width)), table.width - 1u);
    const uint32_t y =
        std::min(static_cast<uint32_t>(v * static_cast<float>(table.height)), table.height - 1u);
    const float sinTheta = std::max(std::sin(theta), 1e-4f);
    const float pDiscrete =
        table.pixelPdf[static_cast<size_t>(y) * static_cast<size_t>(table.width) + x];
    const float pdf = pDiscrete * static_cast<float>(table.width) *
                      static_cast<float>(table.height) / (2.0f * core::kPi * core::kPi * sinTheta);
    return (std::isfinite(pdf) && pdf > 0.0f) ? pdf : 0.0f;
}

/// Looks up the spatial-hash directional guiding cell (Issue #82) at `worldPos`, returning
/// `nullptr` when out of finite range or when the hashed bucket collected no guiding radiance.
[[nodiscard]] inline const GuidingCell* lookupGuidingCell(const PathGuidingField& field,
                                                          const glm::vec3& worldPos) noexcept {
    constexpr float kMaxGridCoord = 2.0e9f;
    if (field.cells.size() != kGuidingCellCount || !isFiniteVec3(worldPos)) {
        return nullptr;
    }
    const glm::vec3 rel = (worldPos - field.origin) * field.invCellSize;
    if (!isFiniteVec3(rel) || maxAbsComponent(rel) > kMaxGridCoord) {
        return nullptr;
    }
    const int32_t ix = static_cast<int32_t>(std::floor(rel.x));
    const int32_t iy = static_cast<int32_t>(std::floor(rel.y));
    const int32_t iz = static_cast<int32_t>(std::floor(rel.z));
    const GuidingCell& c = field.cells[PathGuidingField::hashCell(ix, iy, iz)];
    return (c.valid != 0u) ? &c : nullptr;
}

/// Evaluates the exact solid-angle PDF of sampling `worldDir` from `cell` over the 64 equal-area
/// spherical bins (exact constant solid angle per bin = `4*pi / 64 = pi / 16`).
[[nodiscard]] inline float evalGuidingPdf(const GuidingCell& cell,
                                          const glm::vec3& worldDir) noexcept {
    const uint32_t bin = PathGuidingField::dirToBin(worldDir);
    const float pmf = std::max(0.0f, cell.cdf[bin + 1u] - cell.cdf[bin]);
    const float pdf = pmf * (16.0f / core::kPi);
    return (std::isfinite(pdf) && pdf > 0.0f) ? pdf : 0.0f;
}

/// Importance-samples a unit world direction from `cell`'s 64-bin equal-area spherical CDF and
/// writes its exact solid-angle PDF (`pmf * 16 / pi`) to `outPdf`.
[[nodiscard]] inline glm::vec3 sampleGuidingDirection(const GuidingCell& cell, float uPick,
                                                      float u1, float u2, float& outPdf) noexcept {
    const float uClamped = std::clamp(uPick, 0.0f, 0.99999994f);
    float unusedSub = 0.5f;
    const uint32_t bin = sampleCdfIndex(cell.cdf, kGuidingBinCount, uClamped, unusedSub);
    const float pmf = std::max(0.0f, cell.cdf[bin + 1u] - cell.cdf[bin]);
    const uint32_t bx = bin % kGuidingGridDim;
    const uint32_t by = bin / kGuidingGridDim;
    const glm::vec2 uv{
        (static_cast<float>(bx) + u1) / static_cast<float>(kGuidingGridDim),
        (static_cast<float>(by) + u2) / static_cast<float>(kGuidingGridDim),
    };
    const float pdf = pmf * (16.0f / core::kPi);
    outPdf = (std::isfinite(pdf) && pdf > 0.0f) ? pdf : 0.0f;
    return PathGuidingField::equalAreaUvToDir(uv);
}

// ============================================================================
// Two-Level SIMD Ray Traversal & Direct Area Light Intersection
// ============================================================================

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
        outHit.triangleIndex = mhit.triangleIndex;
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
    outHit.triangleIndex = 0u;
    outHit.frontFace = localHit.frontFace;
    outHit.isMesh = false;
    return true;
}

[[nodiscard]] inline bool intersectCompiledObjectAnyHit(const SceneSnapshot& snapshot,
                                                        const CompiledObject& obj,
                                                        const core::Ray& worldRay, float tMin,
                                                        float tMax) noexcept {
    const core::Ray localRay{obj.invLinear * worldRay.origin + obj.invTranslation,
                             obj.invLinear * worldRay.dir};

    if (obj.primitive == scene::PrimitiveType::Mesh) {
        if (obj.meshIndex < 0 || static_cast<size_t>(obj.meshIndex) >= snapshot.meshes.size()) {
            return false;
        }
        const scene::TriangleMesh& mesh = *snapshot.meshes[static_cast<size_t>(obj.meshIndex)];
        return mesh.intersectLocalAnyHit(localRay, tMin, tMax);
    }

    float hitT = 0.0f;
    bool frontFace = true;
    return scene::intersectUnitPrimitiveShadow(obj.primitive, localRay, tMin, tMax, hitT,
                                               frontFace) &&
           hitT >= tMin && hitT <= tMax;
}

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

    best.hit = true;
    best.t = bestT;
    best.position = worldRay.at(bestT);
    best.frontFace = bestLocalHit.frontFace;
    best.isMesh = bestLocalHit.isMesh;
    best.objectIndex = bestObjIndex;
    best.triangleIndex = bestLocalHit.triangleIndex;
    best.object = bestObject;

    if (bestLocalHit.isMesh) {
        glm::vec3 worldGeomNormal = safeNormalize(
            bestObject->normalMatrix * bestLocalHit.localGeometricNormal, -worldRay.dir);
        if (glm::dot(worldGeomNormal, worldRay.dir) > 0.0f) {
            worldGeomNormal = -worldGeomNormal;
        }

        glm::vec3 worldNormal = safeNormalize(
            bestObject->normalMatrix * bestLocalHit.localShadingNormal, worldGeomNormal);
        if (glm::dot(worldNormal, worldGeomNormal) < 0.0f) {
            worldNormal = worldGeomNormal;
        }

        // Bend back-facing interpolated shading normals at grazing silhouettes toward the incoming
        // view vector / geometric normal instead of negating them into the surface (C4-027).
        const glm::vec3 viewDir = safeNormalize(-worldRay.dir, worldGeomNormal);
        const float nDotV = glm::dot(worldNormal, viewDir);
        if (nDotV < 1e-4f) {
            const glm::vec3 bent =
                safeNormalize(worldNormal + (1e-3f - nDotV) * viewDir, worldGeomNormal);
            worldNormal = (glm::dot(bent, worldGeomNormal) > 0.0f) ? bent : worldGeomNormal;
        }

        best.normal = worldNormal;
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
        glm::vec3 worldNormal = safeNormalize(
            bestObject->normalMatrix * bestLocalHit.localShadingNormal, -worldRay.dir);
        if (glm::dot(worldNormal, worldRay.dir) > 0.0f) {
            worldNormal = -worldNormal;
        }
        best.normal = worldNormal;
        best.geometricNormal = worldNormal;
    }

    return best;
}

/// Fast opaque early-exit shadow occlusion query using 4-wide SIMD TLAS BVH4 / Aabb4 scan and
/// per-mesh BLAS4 any-hit traversal.
[[nodiscard]] bool traceShadowOccluded(const SceneSnapshot& snapshot, const core::Ray& shadowRay,
                                       float tMin, float tMax, bool useBvh,
                                       uint64_t& rayCount) noexcept {
    ++rayCount;
    if (tMin >= tMax) {
        return false;
    }

    const bool effectiveUseBvh =
        useBvh && !snapshot.bvh4.empty() && snapshot.objects.size() >= kMinObjectsForBvh;

    auto isBlocker = [&](uint32_t objIndex) noexcept -> bool {
        return intersectCompiledObjectAnyHit(snapshot, snapshot.objects[objIndex], shadowRay, tMin,
                                             tMax);
    };

    if (effectiveUseBvh) {
        return snapshot.bvh4.traverseAnyHit(shadowRay, tMin, tMax, isBlocker);
    }

    const scene::Bvh::RaySlabData slab = scene::Bvh::makeRaySlabData(shadowRay);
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
            if (isBlocker(baseObj + lane)) {
                return true;
            }
        }
    }
    return false;
}

/// Intersects a ray against all rectangular `LightType::Area` emitters closer than `maxT`,
/// optionally excluding `excludeLightIndex` (used for NEE self-exclusion when testing intervening
/// softbox occlusion).
[[nodiscard]] AreaLightHit
intersectAreaLights(const SceneSnapshot& snapshot, const std::vector<size_t>& areaLightIndices,
                    const core::Ray& ray, float tMin, float maxT,
                    size_t excludeLightIndex = kInvalidLightIndex) noexcept {
    AreaLightHit best{};
    best.t = maxT;

    for (const size_t idx : areaLightIndices) {
        if (idx == excludeLightIndex) {
            continue;
        }
        const CompiledLight& light = snapshot.compiledLights[idx];
        const float denom = glm::dot(ray.dir, light.emitNormal);
        if (std::abs(denom) < 1e-7f) {
            continue;
        }
        const float cosLightRaw = -denom; // dot(emitNormal, -ray.dir)
        if (!light.doubleSided && cosLightRaw <= 1e-6f) {
            continue;
        }
        const float cosLight = light.doubleSided ? std::abs(cosLightRaw) : cosLightRaw;
        if (cosLight <= 1e-6f) {
            continue;
        }

        const float t = glm::dot(light.position - ray.origin, light.emitNormal) / denom;
        if (t < tMin || t >= best.t) {
            continue;
        }

        const glm::vec3 p = ray.at(t) - light.position;
        const float u = glm::dot(p, light.axisU);
        const float v = glm::dot(p, light.axisV);
        if (std::abs(u) <= 0.5f * light.width && std::abs(v) <= 0.5f * light.height) {
            best.hit = true;
            best.t = t;
            best.cosLight = cosLight;
            best.light = &light;
        }
    }
    return best;
}

/// Evaluates effective surface alpha in [0, 1] combining scalar `Material::opacity` with the
/// albedo texture's alpha channel (when UV coordinates and a valid albedo texture are present).
[[nodiscard]] inline float evalSurfaceAlpha(const SceneSnapshot& snapshot,
                                            const CompiledObject& obj, const glm::vec2& texCoord,
                                            bool hasTexCoord) noexcept {
    const float baseOpacity =
        std::isfinite(obj.material.opacity) ? std::clamp(obj.material.opacity, 0.0f, 1.0f) : 1.0f;
    float texAlpha = 1.0f;
    if (hasTexCoord && obj.albedoTexIndex >= 0 &&
        static_cast<size_t>(obj.albedoTexIndex) < snapshot.textures.size()) {
        const auto& albedoTex = snapshot.textures[static_cast<size_t>(obj.albedoTexIndex)];
        if (albedoTex) {
            const float sampledA = albedoTex->sampleBilinear(texCoord).a;
            texAlpha = std::isfinite(sampledA) ? std::clamp(sampledA, 0.0f, 1.0f) : 1.0f;
        }
    }
    const float effAlpha = baseOpacity * texAlpha;
    return std::isfinite(effAlpha) ? std::clamp(effAlpha, 0.0f, 1.0f) : 1.0f;
}

/// Evaluates deterministic shadow ray transmittance in [0, 1] along `shadowRay` over
/// `[tMin, tMax]`, honoring intervening opaque Area lights, `AlphaMode::Mask` cutouts, and
/// multiplicative `AlphaMode::Blend` attenuation up to `kMaxAlphaPassThroughs` transparent layers.
[[nodiscard]] float traceShadowTransmittance(const SceneSnapshot& snapshot,
                                             const std::vector<size_t>& areaLightIndices,
                                             const core::Ray& shadowRay, float tMin, float tMax,
                                             bool useBvh, size_t excludeAreaLightIndex,
                                             uint64_t& rayCount) noexcept {
    if (tMin >= tMax) {
        return 1.0f;
    }

    if (!areaLightIndices.empty()) {
        const AreaLightHit blocker = intersectAreaLights(snapshot, areaLightIndices, shadowRay,
                                                         tMin, tMax, excludeAreaLightIndex);
        if (blocker.hit) {
            return 0.0f;
        }
    }

    if (!snapshot.hasAlphaObjects) {
        return traceShadowOccluded(snapshot, shadowRay, tMin, tMax, useBvh, rayCount) ? 0.0f : 1.0f;
    }

    float transmittance = 1.0f;
    core::Ray curRay = shadowRay;
    float curTMin = tMin;
    float remainingT = tMax;

    for (uint32_t step = 0u; step <= kMaxAlphaPassThroughs; ++step) {
        const SceneHit sh = traceClosest(snapshot, curRay, curTMin, remainingT, useBvh, rayCount);
        if (!sh.hit || sh.object == nullptr) {
            return transmittance;
        }

        const scene::Material& mat = sh.object->material;
        if (mat.alphaMode == scene::AlphaMode::Opaque) {
            return 0.0f;
        }

        const float effAlpha = evalSurfaceAlpha(snapshot, *sh.object, sh.texCoord, sh.hasTexCoord);
        if (mat.alphaMode == scene::AlphaMode::Mask) {
            const float cutoff =
                std::isfinite(mat.alphaCutoff) ? std::clamp(mat.alphaCutoff, 0.0f, 1.0f) : 0.5f;
            if (effAlpha >= cutoff) {
                return 0.0f;
            }
        } else if (mat.alphaMode == scene::AlphaMode::Blend) {
            transmittance *= (1.0f - effAlpha);
            if (transmittance <= 1e-4f) {
                return 0.0f;
            }
        } else {
            return 0.0f;
        }

        if (step >= kMaxAlphaPassThroughs) {
            break;
        }

        const float hitMaxCoord = maxAbsComponent(sh.position);
        const float passBias =
            kBaseRayBias * (std::isfinite(hitMaxCoord) ? std::max(1.0f, hitMaxCoord) : 1.0f);
        const float forwardAdvance =
            std::max(0.0f, -glm::dot(sh.geometricNormal, curRay.dir)) * passBias;
        if (std::isfinite(remainingT)) {
            remainingT -= (sh.t + forwardAdvance);
            if (remainingT <= kBiasedRayTMin) {
                break;
            }
        }
        curRay.origin = sh.position - sh.geometricNormal * passBias;
        curTMin = kBiasedRayTMin;
    }

    return transmittance;
}

// ============================================================================
// Chromatic Dispersion (KHR_materials_dispersion) & Nested Dielectric Stack
// ============================================================================

/// Evaluates three overlapping raised-cosine spectral bands on [0, 1] whose integrals over [0, 1)
/// are each identically 1.0: Blue [0, 0.5], Green [0.25, 0.75], Red [0.5, 1.0].
[[nodiscard]] inline glm::vec3 evalSpectralRgbWeight(float u) noexcept {
    auto band = [](float x, float lo, float hi) noexcept -> float {
        if (x <= lo || x >= hi) {
            return 0.0f;
        }
        const float t = (x - lo) / (hi - lo); // in (0, 1)
        return 2.0f * (1.0f - std::cos(core::kTwoPi * t));
    };
    return glm::vec3{band(u, 0.5f, 1.0f), band(u, 0.25f, 0.75f), band(u, 0.0f, 0.5f)};
}

/// Evaluates wavelength-dependent IOR using the Cauchy / Fraunhofer relation matching glTF 2.0
/// `KHR_materials_dispersion` (`dispersion = 20 / V_d`, `lambda_d = 587.6 nm`).
[[nodiscard]] inline float evalDispersiveIor(float baseIor, float dispersion,
                                             float lambdaNm) noexcept {
    const float safeIor = std::isfinite(baseIor) ? std::max(baseIor, 1.0001f) : 1.5f;
    if (!std::isfinite(lambdaNm) || lambdaNm <= 0.0f || !std::isfinite(dispersion) ||
        dispersion <= 1e-5f) {
        return safeIor;
    }
    const float invLamSq = 1.0f / (lambdaNm * lambdaNm);
    constexpr float kInvLambdaDSq = 1.0f / (587.6f * 587.6f);
    constexpr float kCauchyScale = 26172.5f;
    const float n =
        safeIor + (safeIor - 1.0f) * dispersion * kCauchyScale * (invLamSq - kInvLambdaDSq);
    return std::isfinite(n) ? std::max(n, 1.0001f) : safeIor;
}

struct DielectricMedium {
    uint32_t objectIndex = std::numeric_limits<uint32_t>::max();
    float ior = 1.0f;
    float dispersion = 0.0f;
    glm::vec3 sigmaA{0.0f, 0.0f, 0.0f};
    int32_t priority = -1000;
};

constexpr DielectricMedium kAirMedium{std::numeric_limits<uint32_t>::max(), 1.0f, 0.0f,
                                      glm::vec3{0.0f, 0.0f, 0.0f}, -1000};

[[nodiscard]] inline glm::vec3 computeMediumSigmaA(const scene::Material& mat) noexcept {
    const float dist = mat.volumeAttenuationDistance;
    if (!(dist > 1e-6f) || !std::isfinite(dist)) {
        return glm::vec3{0.0f};
    }
    const glm::vec3 safeTint =
        glm::clamp(sanitizeNonNegVec3(mat.volumeAttenuationColor, glm::vec3{1.0f}),
                   glm::vec3{1e-4f}, glm::vec3{1.0f});
    const glm::vec3 sigmaA = -glm::log(safeTint) / dist;
    return isFiniteVec3(sigmaA) ? glm::max(sigmaA, glm::vec3{0.0f}) : glm::vec3{0.0f};
}

[[nodiscard]] inline DielectricMedium
getActiveMedium(const std::array<DielectricMedium, kMaxMediumStack>& stack, int depth) noexcept {
    if (depth <= 0) {
        return kAirMedium;
    }
    int bestIdx = 0;
    for (int i = 1; i < depth; ++i) {
        if (stack[static_cast<size_t>(i)].priority >=
            stack[static_cast<size_t>(bestIdx)].priority) {
            bestIdx = i;
        }
    }
    return stack[static_cast<size_t>(bestIdx)];
}

[[nodiscard]] inline DielectricMedium
getActiveMediumExcluding(const std::array<DielectricMedium, kMaxMediumStack>& stack, int depth,
                         uint32_t objIdx) noexcept {
    int bestIdx = -1;
    for (int i = 0; i < depth; ++i) {
        if (stack[static_cast<size_t>(i)].objectIndex == objIdx) {
            continue;
        }
        if (bestIdx < 0 || stack[static_cast<size_t>(i)].priority >=
                               stack[static_cast<size_t>(bestIdx)].priority) {
            bestIdx = i;
        }
    }
    return (bestIdx >= 0) ? stack[static_cast<size_t>(bestIdx)] : kAirMedium;
}

inline void pushMedium(std::array<DielectricMedium, kMaxMediumStack>& stack, int& depth,
                       const DielectricMedium& m) noexcept {
    if (depth < kMaxMediumStack) {
        stack[static_cast<size_t>(depth++)] = m;
        return;
    }
    int minIdx = 0;
    for (int i = 1; i < kMaxMediumStack; ++i) {
        if (stack[static_cast<size_t>(i)].priority < stack[static_cast<size_t>(minIdx)].priority) {
            minIdx = i;
        }
    }
    for (int i = minIdx; i + 1 < kMaxMediumStack; ++i) {
        stack[static_cast<size_t>(i)] = stack[static_cast<size_t>(i + 1)];
    }
    stack[static_cast<size_t>(kMaxMediumStack - 1)] = m;
}

inline bool popMediumByObject(std::array<DielectricMedium, kMaxMediumStack>& stack, int& depth,
                              uint32_t objIdx) noexcept {
    for (int i = depth - 1; i >= 0; --i) {
        if (stack[static_cast<size_t>(i)].objectIndex == objIdx) {
            for (int j = i; j + 1 < depth; ++j) {
                stack[static_cast<size_t>(j)] = stack[static_cast<size_t>(j + 1)];
            }
            --depth;
            return true;
        }
    }
    return false;
}

// ============================================================================
// Physically-Based Principled BSDF (Heitz 2018 VNDF Anisotropic GGX, Clearcoat,
// Estevez & Kulla 2017 Charlie Cloth Sheen, Belcour & Barla 2017 Airy Thin-Film
// Iridescence, Smooth & Rough Dielectric Glass, Lambertian Diffuse)
// ============================================================================

[[nodiscard]] inline glm::vec3 fresnelSchlick(float cosTheta, const glm::vec3& f0) noexcept {
    const float m = std::clamp(1.0f - cosTheta, 0.0f, 1.0f);
    const float m2 = m * m;
    const float m5 = m2 * m2 * m;
    return f0 + (glm::vec3{1.0f} - f0) * m5;
}

[[nodiscard]] inline float fresnelSchlickScalar(float cosTheta, float f0) noexcept {
    const float m = std::clamp(1.0f - cosTheta, 0.0f, 1.0f);
    const float m2 = m * m;
    const float m5 = m2 * m2 * m;
    return f0 + (1.0f - f0) * m5;
}

[[nodiscard]] inline float fresnelDielectric(float cosThetaI, float etaI, float etaT) noexcept {
    const float cosI = std::clamp(cosThetaI, 0.0f, 1.0f);
    const float sinI2 = std::max(0.0f, 1.0f - cosI * cosI);
    const float eta = etaI / etaT;
    const float sinT2 = eta * eta * sinI2;
    if (sinT2 >= 1.0f) {
        return 1.0f; // Total internal reflection
    }
    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sinT2));
    const float rParl = (etaT * cosI - etaI * cosT) / std::max(etaT * cosI + etaI * cosT, 1e-8f);
    const float rPerp = (etaI * cosI - etaT * cosT) / std::max(etaI * cosI + etaT * cosT, 1e-8f);
    return std::clamp(0.5f * (rParl * rParl + rPerp * rPerp), 0.0f, 1.0f);
}

// Pre-integrated 8x8 directional albedo LUT for Estevez & Kulla (2017) Charlie sheen
// over alphaG in [0.07, 1.0] (row index ia) and cosT in [0.01, 1.0] (col index ic).
constexpr float kSheenAlbedoLut[64] = {
    0.96894f, 0.43438f, 0.21229f, 0.10136f, 0.04424f, 0.01651f, 0.00430f, 0.00026f,
    0.80476f, 0.47764f, 0.31014f, 0.20398f, 0.13070f, 0.08024f, 0.04350f, 0.01654f,
    0.81991f, 0.52803f, 0.37170f, 0.26707f, 0.18971f, 0.13260f, 0.08664f, 0.04799f,
    0.86391f, 0.57624f, 0.42089f, 0.31500f, 0.23477f, 0.17425f, 0.12406f, 0.07764f,
    0.90807f, 0.61591f, 0.45898f, 0.35142f, 0.26921f, 0.20678f, 0.15457f, 0.10702f,
    0.93989f, 0.64334f, 0.48553f, 0.37730f, 0.29432f, 0.23125f, 0.17843f, 0.13116f,
    0.95224f, 0.65639f, 0.50018f, 0.39308f, 0.31084f, 0.24842f, 0.19616f, 0.15034f,
    0.94130f, 0.65396f, 0.50277f, 0.39907f, 0.31929f, 0.25884f, 0.20822f, 0.16384f,
};

[[nodiscard]] inline float charlieD(float hz, float alphaG) noexcept {
    if (hz <= 0.0f) {
        return 0.0f;
    }
    const float invAlpha = 1.0f / std::max(alphaG, 0.07f);
    const float sin2H = std::max(0.0f, 1.0f - hz * hz);
    if (sin2H <= 0.0f) {
        return 0.0f;
    }
    const float sinH = std::sqrt(sin2H);
    return ((2.0f + invAlpha) * std::pow(sinH, invAlpha)) / core::kTwoPi;
}

[[nodiscard]] inline float charlieL(float x, float alphaG) noexcept {
    const float om = 1.0f - alphaG;
    const float omr = om * om;
    const float a = glm::mix(21.5473f, 25.3245f, omr);
    const float b = glm::mix(3.82987f, 3.32435f, omr);
    const float c = glm::mix(0.19823f, 0.16801f, omr);
    const float d = glm::mix(-1.97760f, -1.27393f, omr);
    const float e = glm::mix(-4.32054f, -4.85967f, omr);
    const float px = (x > 0.0f) ? std::pow(x, c) : 0.0f;
    return a / (1.0f + b * px) + d * x + e;
}

[[nodiscard]] inline float charlieLambda(float cosT, float alphaG) noexcept {
    const float c = std::clamp(cosT, 1e-4f, 1.0f);
    if (c < 0.5f) {
        return std::exp(charlieL(c, alphaG));
    }
    return std::exp(2.0f * charlieL(0.5f, alphaG) - charlieL(1.0f - c, alphaG));
}

[[nodiscard]] inline float evalSheenAlbedo(float cosT, float alphaG) noexcept {
    const float fa = std::clamp((alphaG - 0.07f) / (1.0f - 0.07f), 0.0f, 1.0f) * 7.0f;
    const float fc = std::clamp((cosT - 0.01f) / (1.0f - 0.01f), 0.0f, 1.0f) * 7.0f;
    const int ia0 = std::min(static_cast<int>(fa), 6);
    const int ic0 = std::min(static_cast<int>(fc), 6);
    const float ta = std::clamp(fa - static_cast<float>(ia0), 0.0f, 1.0f);
    const float tc = std::clamp(fc - static_cast<float>(ic0), 0.0f, 1.0f);
    const float v00 = kSheenAlbedoLut[ia0 * 8 + ic0];
    const float v01 = kSheenAlbedoLut[ia0 * 8 + ic0 + 1];
    const float v10 = kSheenAlbedoLut[(ia0 + 1) * 8 + ic0];
    const float v11 = kSheenAlbedoLut[(ia0 + 1) * 8 + ic0 + 1];
    const float v0 = v00 + (v01 - v00) * tc;
    const float v1 = v10 + (v11 - v10) * tc;
    return std::clamp(v0 + (v1 - v0) * ta, 0.0f, 1.0f);
}

[[nodiscard]] inline glm::vec3 fresnel0ToIor(const glm::vec3& f0) noexcept {
    const glm::vec3 sqrtF0 = glm::sqrt(glm::clamp(f0, glm::vec3{0.0f}, glm::vec3{0.9999f}));
    return (glm::vec3{1.0f} + sqrtF0) / glm::max(glm::vec3{1.0f} - sqrtF0, glm::vec3{1e-5f});
}

/// Khronos glTF 2.0 / Belcour & Barla (2017) spectral XYZ sensitivity integral converted to
/// linear Rec.709 (sRGB).
[[nodiscard]] inline glm::vec3 evalSensitivity(float opd, const glm::vec3& shift) noexcept {
    const float phase = core::kTwoPi * opd * 1e-9f;
    const glm::vec3 val{5.4856e-13f, 4.4201e-13f, 5.2481e-13f};
    const glm::vec3 pos{1.6810e+06f, 1.7953e+06f, 2.2084e+06f};
    const glm::vec3 var{4.3278e+09f, 9.3046e+09f, 6.6121e+09f};

    const float phaseSq = phase * phase;
    glm::vec3 xyz = val * glm::sqrt(core::kTwoPi * var) * glm::cos(pos * phase + shift) *
                    glm::exp(-phaseSq * var);
    xyz.x += 9.7470e-14f * std::sqrt(core::kTwoPi * 4.5282e+09f) *
             std::cos(2.2399e+06f * phase + shift.x) * std::exp(-4.5282e+09f * phaseSq);
    xyz /= 1.0685e-7f;

    // Exact XYZ -> linear Rec.709 (sRGB) matrix rows
    return glm::vec3{
        3.2404542f * xyz.x - 1.5371385f * xyz.y - 0.4985314f * xyz.z,
        -0.9692660f * xyz.x + 1.8760108f * xyz.y + 0.0415560f * xyz.z,
        0.0556434f * xyz.x - 0.2040259f * xyz.y + 1.0572252f * xyz.z,
    };
}

/// Khronos glTF 2.0 `KHR_materials_iridescence` / Belcour & Barla (2017) Airy thin-film
/// interference Fresnel reflectance in linear sRGB, clamped to `[0, 1]` for energy conservation.
[[nodiscard]] inline glm::vec3 evalIridescence(float outsideIor, float eta2, float cosTheta1,
                                               float thinFilmThickness,
                                               const glm::vec3& baseF0) noexcept {
    const float cos1 = std::clamp(cosTheta1, 0.0f, 1.0f);
    const float tSmooth = std::clamp(thinFilmThickness / 0.03f, 0.0f, 1.0f);
    const float smooth03 = tSmooth * tSmooth * (3.0f - 2.0f * tSmooth);
    const float iridescenceIor = glm::mix(outsideIor, eta2, smooth03);

    // Snell's law into the thin film + total internal reflection guard
    const float iorRatio = outsideIor / std::max(iridescenceIor, 1e-4f);
    const float sinTheta2Sq = (iorRatio * iorRatio) * std::max(0.0f, 1.0f - cos1 * cos1);
    const float cosTheta2Sq = 1.0f - sinTheta2Sq;
    if (cosTheta2Sq < 0.0f) {
        return glm::vec3{1.0f};
    }
    const float cosTheta2 = std::sqrt(cosTheta2Sq);

    // First interface (outside medium -> thin film)
    const float r0Num = iridescenceIor - outsideIor;
    const float r0Den = std::max(iridescenceIor + outsideIor, 1e-5f);
    const float f0_12 = (r0Num / r0Den) * (r0Num / r0Den);
    const float r12 = fresnelSchlickScalar(cos1, f0_12);
    const float t121 = 1.0f - r12;
    const float phi12 = (iridescenceIor < outsideIor) ? core::kPi : 0.0f;
    const float phi21 = core::kPi - phi12;

    // Second interface (thin film -> base layer)
    const glm::vec3 baseIor =
        fresnel0ToIor(glm::clamp(baseF0, glm::vec3{0.0f}, glm::vec3{0.9999f}));
    const glm::vec3 r1Ratio = (baseIor - glm::vec3{iridescenceIor}) /
                              glm::max(baseIor + glm::vec3{iridescenceIor}, glm::vec3{1e-5f});
    const glm::vec3 baseF0Eff = r1Ratio * r1Ratio;
    const glm::vec3 r23 = fresnelSchlick(cosTheta2, baseF0Eff);
    const glm::vec3 phi23{
        (baseIor.x < iridescenceIor) ? core::kPi : 0.0f,
        (baseIor.y < iridescenceIor) ? core::kPi : 0.0f,
        (baseIor.z < iridescenceIor) ? core::kPi : 0.0f,
    };

    // Phase shift & Airy summation (m = 0..2)
    const float opd = 2.0f * iridescenceIor * thinFilmThickness * cosTheta2;
    const glm::vec3 phi = glm::vec3{phi21} + phi23;

    const glm::vec3 r123 = glm::clamp(r12 * r23, glm::vec3{1e-5f}, glm::vec3{0.9999f});
    const glm::vec3 sqrtR123 = glm::sqrt(r123);
    const glm::vec3 rs = ((t121 * t121) * r23) / (glm::vec3{1.0f} - r123);

    glm::vec3 I = glm::vec3{r12} + rs;
    glm::vec3 cm = rs - glm::vec3{t121};
    for (int m = 1; m <= 2; ++m) {
        cm *= sqrtR123;
        const float fm = static_cast<float>(m);
        const glm::vec3 sm = 2.0f * evalSensitivity(fm * opd, fm * phi);
        I += cm * sm;
    }
    return sanitizeClamp01(I);
}

[[nodiscard]] inline float ggxDAniso(const glm::vec3& h, float ax, float ay) noexcept {
    if (h.z <= 0.0f) {
        return 0.0f;
    }
    const float hx = h.x / ax;
    const float hy = h.y / ay;
    const float denom = hx * hx + hy * hy + h.z * h.z;
    return 1.0f / std::max(core::kPi * ax * ay * denom * denom, 1e-12f);
}

[[nodiscard]] inline float ggxLambdaAniso(const glm::vec3& w, float ax, float ay) noexcept {
    const float wz = std::abs(w.z);
    if (wz <= 1e-7f) {
        return 1e6f;
    }
    const float tx = ax * w.x;
    const float ty = ay * w.y;
    const float a2 = (tx * tx + ty * ty) / (wz * wz);
    return 0.5f * (-1.0f + std::sqrt(1.0f + a2));
}

[[nodiscard]] inline float ggxG1Aniso(const glm::vec3& w, float ax, float ay) noexcept {
    return 1.0f / (1.0f + ggxLambdaAniso(w, ax, ay));
}

[[nodiscard]] inline float ggxG2Aniso(const glm::vec3& wo, const glm::vec3& wi, float ax,
                                      float ay) noexcept {
    return 1.0f / (1.0f + ggxLambdaAniso(wo, ax, ay) + ggxLambdaAniso(wi, ax, ay));
}

/// Heitz (2018) "Sampling the GGX Distribution of Visible Normals" — anisotropic VNDF sampler.
[[nodiscard]] inline glm::vec3 sampleGgxVndfAniso(const glm::vec3& wo, float ax, float ay, float u1,
                                                  float u2) noexcept {
    const glm::vec3 stretched{ax * wo.x, ay * wo.y, wo.z};
    const float stretchLenSq = glm::dot(stretched, stretched);
    const glm::vec3 vh = (stretchLenSq > 1e-16f)
                             ? (stretched * core::simd::fastInvSqrt(stretchLenSq))
                             : glm::vec3{0.0f, 0.0f, 1.0f};

    const float lensq = vh.x * vh.x + vh.y * vh.y;
    const glm::vec3 t1 = (lensq > 1e-12f)
                             ? (glm::vec3{-vh.y, vh.x, 0.0f} * core::simd::fastInvSqrt(lensq))
                             : glm::vec3{1.0f, 0.0f, 0.0f};
    const glm::vec3 t2 = glm::cross(vh, t1);

    const float r = std::sqrt(std::clamp(u1, 0.0f, 0.999999f));
    const float phi = core::kTwoPi * u2;
    const float p1 = r * std::cos(phi);
    float p2 = r * std::sin(phi);
    const float s = 0.5f * (1.0f + vh.z);
    p2 = (1.0f - s) * std::sqrt(std::max(0.0f, 1.0f - p1 * p1)) + s * p2;

    const float p3 = std::sqrt(std::max(0.0f, 1.0f - p1 * p1 - p2 * p2));
    const glm::vec3 nh = p1 * t1 + p2 * t2 + p3 * vh;
    const glm::vec3 h{ax * nh.x, ay * nh.y, std::max(0.0f, nh.z)};
    const float hLenSq = glm::dot(h, h);
    if (hLenSq <= 1e-16f || !std::isfinite(hLenSq)) {
        return glm::vec3{0.0f, 0.0f, 1.0f};
    }
    return h * core::simd::fastInvSqrt(hLenSq);
}

[[nodiscard]] inline glm::vec3 sampleCosineHemisphere(float u1, float u2) noexcept {
    const glm::vec2 disk = sampleConcentricDisk(glm::vec2{u1, u2});
    const float z = std::sqrt(std::max(0.0f, 1.0f - disk.x * disk.x - disk.y * disk.y));
    return glm::vec3{disk.x, disk.y, z};
}

/// Converts perceptual diffuse surface albedo to volumetric single-scattering albedo for
/// random-walk subsurface scattering (Chiang et al. 2016 / Cycles + van de Hulst anisotropy
/// scaling).
[[nodiscard]] inline glm::vec3 sssAlbedoToSingleScatter(const glm::vec3& albedo, float g) noexcept {
    const glm::vec3 a = glm::clamp(albedo, glm::vec3{0.0f}, glm::vec3{0.9999f});
    const glm::vec3 s =
        glm::vec3{4.09712f} + 4.20863f * a -
        glm::sqrt(glm::max(glm::vec3{0.0f}, glm::vec3{9.59217f} + 41.6808f * a + 17.7126f * a * a));
    const glm::vec3 s2 = s * s;
    const glm::vec3 num = glm::max(glm::vec3{1.0f} - s2, glm::vec3{0.0f});
    const glm::vec3 den = glm::max(glm::vec3{1.0f} - g * s2, glm::vec3{1e-4f});
    return glm::clamp(num / den, glm::vec3{0.0f}, glm::vec3{0.9999f});
}

/// Importance-samples the Henyey-Greenstein phase function around unit direction `dir` with
/// asymmetry parameter `g` in [-0.9, 0.9].
[[nodiscard]] inline glm::vec3 sampleHenyeyGreenstein(const glm::vec3& dir, float g, float u1,
                                                      float u2) noexcept {
    float cosTheta = 1.0f - 2.0f * u1;
    if (std::abs(g) > 1e-3f) {
        const float sqrTerm = (1.0f - g * g) / (1.0f - g + 2.0f * g * u1);
        cosTheta = std::clamp((1.0f + g * g - sqrTerm * sqrTerm) / (2.0f * g), -1.0f, 1.0f);
    }
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
    const float phi = core::kTwoPi * u2;
    const glm::vec3 t = makeFallbackTangent(dir);
    const glm::vec3 b = glm::cross(dir, t);
    return safeNormalize(sinTheta * (std::cos(phi) * t + std::sin(phi) * b) + cosTheta * dir, dir);
}

/// Evaluates the exact Henyey-Greenstein phase function PDF matching `sampleHenyeyGreenstein`.
[[nodiscard]] inline float evalHenyeyGreenstein(float cosTheta, float g) noexcept {
    const float c = std::clamp(cosTheta, -1.0f, 1.0f);
    const float gg = std::clamp(g, -0.99f, 0.99f);
    const float denom = std::max(1.0f + gg * gg - 2.0f * gg * c, 1e-6f);
    return (1.0f - gg * gg) / (4.0f * core::kPi * denom * std::sqrt(denom));
}

// ============================================================================
// Unbiased Volumetric Path Tracing (Delta / Ratio Tracking — Issue #79)
// ============================================================================

[[nodiscard]] inline float hashGrid3(int32_t ix, int32_t iy, int32_t iz) noexcept {
    uint32_t h = static_cast<uint32_t>(ix) * 374761393u + static_cast<uint32_t>(iy) * 668265263u +
                 static_cast<uint32_t>(iz) * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= (h >> 16u);
    return static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

[[nodiscard]] inline float valueNoise3D(const glm::vec3& p) noexcept {
    if (!isFiniteVec3(p)) {
        return 0.5f;
    }
    const glm::vec3 safeP = glm::clamp(p, glm::vec3{-1e7f}, glm::vec3{1e7f});
    const glm::vec3 fl = glm::floor(safeP);
    const glm::vec3 f = safeP - fl;
    const glm::vec3 u = f * f * (glm::vec3{3.0f} - 2.0f * f);
    const int32_t ix = static_cast<int32_t>(fl.x);
    const int32_t iy = static_cast<int32_t>(fl.y);
    const int32_t iz = static_cast<int32_t>(fl.z);
    const float c000 = hashGrid3(ix, iy, iz);
    const float c100 = hashGrid3(ix + 1, iy, iz);
    const float c010 = hashGrid3(ix, iy + 1, iz);
    const float c110 = hashGrid3(ix + 1, iy + 1, iz);
    const float c001 = hashGrid3(ix, iy, iz + 1);
    const float c101 = hashGrid3(ix + 1, iy, iz + 1);
    const float c011 = hashGrid3(ix, iy + 1, iz + 1);
    const float c111 = hashGrid3(ix + 1, iy + 1, iz + 1);
    const float x00 = glm::mix(c000, c100, u.x);
    const float x10 = glm::mix(c010, c110, u.x);
    const float x01 = glm::mix(c001, c101, u.x);
    const float x11 = glm::mix(c011, c111, u.x);
    return glm::mix(glm::mix(x00, x10, u.y), glm::mix(x01, x11, u.y), u.z);
}

[[nodiscard]] inline float fbmNoise3D(const glm::vec3& p) noexcept {
    // 3 octaves normalized strictly to [0, 1]
    const float n0 = valueNoise3D(p);
    const float n1 = valueNoise3D(p * 2.03f + glm::vec3{13.7f, -7.3f, 5.1f});
    const float n2 = valueNoise3D(p * 4.07f + glm::vec3{-9.2f, 17.4f, -11.8f});
    return std::clamp((n0 * 0.5714286f) + (n1 * 0.2857143f) + (n2 * 0.1428571f), 0.0f, 1.0f);
}

[[nodiscard]] inline bool isVolumeHomogeneous(const RenderConfig& cfg) noexcept {
    const float heightFalloff =
        (std::isfinite(cfg.ptVolumeHeightFalloff) && cfg.ptVolumeHeightFalloff > 0.0f)
            ? cfg.ptVolumeHeightFalloff
            : 0.0f;
    const float noiseStrength = std::isfinite(cfg.ptVolumeNoiseStrength)
                                    ? std::clamp(cfg.ptVolumeNoiseStrength, 0.0f, 1.0f)
                                    : 0.0f;
    return heightFalloff <= 1e-5f && noiseStrength <= 1e-5f;
}

[[nodiscard]] inline float evalVolumeSigmaT(const RenderConfig& cfg, const glm::vec3& p) noexcept {
    float sigma = cfg.fogDensity;
    const float heightFalloff =
        (std::isfinite(cfg.ptVolumeHeightFalloff) && cfg.ptVolumeHeightFalloff > 0.0f)
            ? cfg.ptVolumeHeightFalloff
            : 0.0f;
    if (heightFalloff > 1e-5f) {
        const float baseHeight =
            std::isfinite(cfg.ptVolumeBaseHeight) ? cfg.ptVolumeBaseHeight : 0.0f;
        sigma *= std::exp(-heightFalloff * std::max(0.0f, p.y - baseHeight));
    }
    const float noiseStrength = std::isfinite(cfg.ptVolumeNoiseStrength)
                                    ? std::clamp(cfg.ptVolumeNoiseStrength, 0.0f, 1.0f)
                                    : 0.0f;
    if (noiseStrength > 1e-5f) {
        const float noiseScale =
            (std::isfinite(cfg.ptVolumeNoiseScale) && cfg.ptVolumeNoiseScale > 0.0f)
                ? cfg.ptVolumeNoiseScale
                : 0.5f;
        const float n = fbmNoise3D(p * noiseScale);
        sigma *= glm::mix(1.0f, n, noiseStrength);
    }
    return std::isfinite(sigma) ? std::clamp(sigma, 0.0f, cfg.fogDensity) : 0.0f;
}

/// Evaluates unbiased volumetric transmittance along `ray` over `[0, min(dist, kMaxVolumeDist)]`:
/// analytical Beer-Lambert for homogeneous media and Ratio Tracking for heterogeneous media.
[[nodiscard]] inline float evalVolumeTransmittance(const RenderConfig& cfg, const core::Ray& ray,
                                                   float dist, Pcg32Rng& rng) noexcept {
    const float d = std::isnan(dist) ? 0.0f : std::min(std::max(dist, 0.0f), kMaxVolumeDist);
    if (d <= 1e-6f) {
        return 1.0f;
    }
    if (isVolumeHomogeneous(cfg)) {
        return std::exp(-cfg.fogDensity * d);
    }
    float tr = 1.0f;
    float t = 0.0f;
    const float invMaj = 1.0f / cfg.fogDensity;
    for (uint32_t step = 0u; step < kMaxDeltaTrackingSteps; ++step) {
        t += -std::log(std::max(1.0f - rng.nextFloat(), 1e-7f)) * invMaj;
        if (!std::isfinite(t) || t >= d) {
            break;
        }
        tr *= std::clamp(1.0f - evalVolumeSigmaT(cfg, ray.at(t)) * invMaj, 0.0f, 1.0f);
        if (tr <= 1e-4f) {
            return 0.0f;
        }
    }
    return tr;
}

struct BsdfState {
    glm::vec3 baseColor{0.8f};
    float metallic = 0.0f;
    float ax = 0.25f;
    float ay = 0.25f;
    float clearcoat = 0.0f;
    float alphaCoat = 0.0025f;
    float coatAttenView = 1.0f;
    glm::vec3 sheenColor{0.0f};
    float alphaSheen = 0.25f;
    float sheenAttenView = 1.0f;
    float iridescence = 0.0f;
    float iridescenceIor = 1.3f;
    float iridescenceThickness = 400.0f;
    float outsideIor = 1.0f;
    float f0Diel = 0.04f;
    float metalWeight = 0.0f;
    float opaqueDielWeight = 1.0f;
    float diffWeight = 1.0f;
    float sssWeight = 0.0f;
    float glassWeight = 0.0f;
    float etaI = 1.0f;
    float etaT = 1.5f;
    bool frontFace = true;
    bool isSmoothGlass = false;
    bool isInternalGlass = false;
    bool enableReflections = true;
    bool hasSheen = false;
    bool hasIridescence = false;

    // Normalized lobe selection probabilities (sum to 1.0 when valid == true)
    float pCoat = 0.0f;
    float pSheen = 0.0f;
    float pSpec = 0.0f;
    float pDiff = 0.0f;
    float pSss = 0.0f;
    float pGlass = 0.0f;
    bool valid = false;
    bool hasNonDeltaLobe = false;
};

struct BsdfSample {
    glm::vec3 wiLocal{0.0f, 0.0f, 1.0f};
    glm::vec3 weight{0.0f}; // f * |cosThetaI| / pdf
    float pdf = 0.0f;
    float sampledAlpha = 0.0f; // Effective roughness^2 of sampled lobe (for C4-006 regularization)
    bool isDelta = false;      // Delta reflection/refraction OR transmitted ray (skip MIS)
    bool isTransmission = false;
    bool isSubsurface = false;
    bool valid = false;
};

[[nodiscard]] BsdfState
buildBsdfState(const glm::vec3& baseColor, float metallic, float rawRoughness, float anisotropy,
               float clearcoat, float clearcoatRoughness, float transmission, float etaI,
               float etaT, const glm::vec3& sheenColor, float sheenRoughness, float iridescence,
               float iridescenceIor, float iridescenceThickness, float subsurfaceWeight,
               bool frontFace, bool enableReflections, const glm::vec3& woLocal) noexcept {
    BsdfState bsdf{};
    bsdf.baseColor = sanitizeClamp01(baseColor);
    bsdf.metallic = std::isfinite(metallic) ? std::clamp(metallic, 0.0f, 1.0f) : 0.0f;
    bsdf.frontFace = frontFace;
    bsdf.enableReflections = enableReflections;

    const float clampedRawRough =
        std::isfinite(rawRoughness) ? std::clamp(rawRoughness, 0.0f, 1.0f) : 0.5f;
    const float alpha = std::max(clampedRawRough * clampedRawRough, kMinAlpha);
    const float clampedAniso =
        std::isfinite(anisotropy) ? std::clamp(anisotropy, 0.0f, 1.0f) : 0.0f;
    bsdf.ax = std::max(alpha * (1.0f + clampedAniso), kMinAlpha);
    bsdf.ay = std::max(alpha * (1.0f - clampedAniso), kMinAlpha);

    const float safeEtaI = std::isfinite(etaI) ? std::max(etaI, 1.0001f) : 1.0001f;
    const float safeEtaT = std::isfinite(etaT) ? std::max(etaT, 1.0001f) : 1.5f;
    bsdf.etaI = safeEtaI;
    bsdf.etaT = safeEtaT;
    bsdf.isSmoothGlass = (clampedRawRough < kSmoothGlassRoughnessCutoff);

    const float clampedTrans =
        std::isfinite(transmission) ? std::clamp(transmission, 0.0f, 1.0f) : 0.0f;
    const float gWeight = (1.0f - bsdf.metallic) * clampedTrans;

    // Exiting the interior of a transmissive volume: pure dielectric interface only.
    if (!frontFace && gWeight > 1e-4f) {
        bsdf.metalWeight = 0.0f;
        bsdf.opaqueDielWeight = 0.0f;
        bsdf.diffWeight = 0.0f;
        bsdf.sssWeight = 0.0f;
        bsdf.glassWeight = 1.0f;
        bsdf.coatAttenView = 1.0f;
        bsdf.sheenAttenView = 1.0f;
        bsdf.pGlass = 1.0f;
        bsdf.isInternalGlass = true;
        bsdf.valid = true;
        bsdf.hasNonDeltaLobe = false;
        return bsdf;
    }

    const float cosO = std::clamp(woLocal.z, 1e-4f, 1.0f);
    const float safeCoat = std::isfinite(clearcoat) ? std::clamp(clearcoat, 0.0f, 1.0f) : 0.0f;
    bsdf.clearcoat = enableReflections ? safeCoat : 0.0f;
    const float ccRough =
        std::isfinite(clearcoatRoughness) ? std::clamp(clearcoatRoughness, 0.01f, 1.0f) : 0.05f;
    bsdf.alphaCoat = std::max(ccRough * ccRough, kMinAlpha);

    const float coatFresnelView = bsdf.clearcoat * fresnelSchlickScalar(cosO, 0.04f);
    bsdf.coatAttenView = std::clamp(1.0f - coatFresnelView, 0.0f, 1.0f);

    // Cloth sheen layer (KHR_materials_sheen): sits beneath Clearcoat and above Base layers.
    bsdf.sheenColor = glm::clamp(sanitizeNonNegVec3(sheenColor), glm::vec3{0.0f}, glm::vec3{1.0f});
    const float sheenMax = std::max({bsdf.sheenColor.r, bsdf.sheenColor.g, bsdf.sheenColor.b});
    bsdf.hasSheen = (sheenMax > 1e-5f);
    const float safeSheenRough =
        std::isfinite(sheenRoughness) ? std::clamp(sheenRoughness, 0.01f, 1.0f) : 0.5f;
    bsdf.alphaSheen = std::clamp(safeSheenRough * safeSheenRough, 0.07f, 1.0f);

    float wSheen = 0.0f;
    if (bsdf.hasSheen) {
        const float sheenAlbedoView = evalSheenAlbedo(cosO, bsdf.alphaSheen);
        bsdf.sheenAttenView = std::clamp(1.0f - sheenMax * sheenAlbedoView, 0.0f, 1.0f);
        const float sheenLum = std::max(rec709Luminance(bsdf.sheenColor), 0.02f * sheenMax);
        wSheen = bsdf.coatAttenView * std::max(sheenLum * sheenAlbedoView, 0.05f * sheenLum);
    } else {
        bsdf.sheenAttenView = 1.0f;
    }
    const float baseAttenView = bsdf.coatAttenView * bsdf.sheenAttenView;

    // Thin-film iridescence parameters (KHR_materials_iridescence).
    bsdf.iridescence = std::isfinite(iridescence) ? std::clamp(iridescence, 0.0f, 1.0f) : 0.0f;
    bsdf.iridescenceIor =
        std::isfinite(iridescenceIor) ? std::clamp(iridescenceIor, 1.0f, 3.0f) : 1.3f;
    bsdf.iridescenceThickness = std::isfinite(iridescenceThickness)
                                    ? std::clamp(iridescenceThickness, 0.0f, 2000.0f)
                                    : 0.0f;
    bsdf.outsideIor = glm::mix(safeEtaI, 1.5f, bsdf.clearcoat);
    const float iorRatio = (safeEtaT - safeEtaI) / (safeEtaT + safeEtaI);
    bsdf.f0Diel = iorRatio * iorRatio;
    bsdf.hasIridescence = (bsdf.iridescence > 1e-4f && bsdf.iridescenceThickness > 1e-3f);

    const float clampedSss =
        std::isfinite(subsurfaceWeight) ? std::clamp(subsurfaceWeight, 0.0f, 1.0f) : 0.0f;
    const float safeSss = (clampedSss > 1e-4f) ? clampedSss : 0.0f;

    // Exact convex partition: metal + opaque dielectric (diffuse + SSS) + transmissive dielectric
    // = 1.0 (never double-applying `metallic` on partially metallic transmissive materials,
    // C4-021).
    bsdf.metalWeight = bsdf.metallic;
    bsdf.opaqueDielWeight = (1.0f - bsdf.metallic) * (1.0f - clampedTrans);
    bsdf.diffWeight = bsdf.opaqueDielWeight * (1.0f - safeSss);
    bsdf.sssWeight = bsdf.opaqueDielWeight * safeSss;
    bsdf.glassWeight = gWeight;

    const float fDielView = fresnelDielectric(cosO, bsdf.etaI, bsdf.etaT);
    glm::vec3 fDielViewVec{fDielView};
    if (bsdf.hasIridescence && fDielView < 1.0f &&
        (bsdf.opaqueDielWeight > 1e-4f || bsdf.glassWeight > 1e-4f)) {
        const glm::vec3 irrDielView =
            evalIridescence(bsdf.outsideIor, bsdf.iridescenceIor, cosO, bsdf.iridescenceThickness,
                            glm::vec3{bsdf.f0Diel});
        fDielViewVec = glm::mix(fDielViewVec, irrDielView, bsdf.iridescence);
    }

    float wCoat = 0.0f;
    if (bsdf.clearcoat > 1e-4f) {
        wCoat = std::max(coatFresnelView, 0.02f * bsdf.clearcoat);
    }

    float wGlass = 0.0f;
    if (bsdf.glassWeight > 1e-4f) {
        const float fDielViewMin = std::min({fDielViewVec.r, fDielViewVec.g, fDielViewVec.b});
        const float glassFactor = enableReflections ? 1.0f : std::max(1.0f - fDielViewMin, 0.05f);
        wGlass = baseAttenView * bsdf.glassWeight * glassFactor;
    }

    float wSpec = 0.0f;
    if (enableReflections && (bsdf.metalWeight > 1e-4f || bsdf.opaqueDielWeight > 1e-4f)) {
        glm::vec3 fMetalView = fresnelSchlick(cosO, bsdf.baseColor);
        if (bsdf.hasIridescence && bsdf.metalWeight > 1e-4f) {
            const glm::vec3 irrMetalView =
                evalIridescence(bsdf.outsideIor, bsdf.iridescenceIor, cosO,
                                bsdf.iridescenceThickness, bsdf.baseColor);
            fMetalView = glm::mix(fMetalView, irrMetalView, bsdf.iridescence);
        }
        const glm::vec3 fSpecView =
            bsdf.metalWeight * fMetalView + bsdf.opaqueDielWeight * fDielViewVec;
        const float specMax = std::max({fSpecView.r, fSpecView.g, fSpecView.b});
        wSpec = baseAttenView * std::max({rec709Luminance(fSpecView), 0.02f * specMax,
                                          0.01f * (bsdf.metalWeight + bsdf.opaqueDielWeight)});
    }

    const float fDielViewMax = std::max({fDielViewVec.r, fDielViewVec.g, fDielViewVec.b});

    float wDiff = 0.0f;
    if (bsdf.diffWeight > 1e-4f) {
        const float diffMax = std::max({bsdf.baseColor.r, bsdf.baseColor.g, bsdf.baseColor.b});
        if (diffMax > 1e-5f) {
            // Keep a minimum diffuse sampling share at grazing angles so sampling PDF matches
            // half-vector Fresnel diffuse `(1 - F(H.wo))` without grazing fireflies.
            wDiff = baseAttenView * bsdf.diffWeight * std::max(1.0f - fDielViewMax, 0.15f) *
                    std::max(rec709Luminance(bsdf.baseColor), 0.02f * diffMax);
        }
    }

    float wSss = 0.0f;
    if (bsdf.sssWeight > 1e-4f) {
        wSss = baseAttenView * bsdf.sssWeight * std::max(1.0f - fDielViewMax, 0.15f) *
               std::max(rec709Luminance(bsdf.baseColor), 0.05f);
    }

    const float wSum = wCoat + wSheen + wSpec + wDiff + wSss + wGlass;
    if (wSum <= 1e-8f) {
        return bsdf;
    }

    const float invSum = 1.0f / wSum;
    bsdf.pCoat = wCoat * invSum;
    bsdf.pSheen = wSheen * invSum;
    bsdf.pSpec = wSpec * invSum;
    bsdf.pDiff = wDiff * invSum;
    bsdf.pSss = wSss * invSum;
    bsdf.pGlass = wGlass * invSum;
    bsdf.valid = true;
    bsdf.hasNonDeltaLobe = (bsdf.pCoat > 0.0f) || (bsdf.pSheen > 0.0f) || (bsdf.pSpec > 0.0f) ||
                           (bsdf.pDiff > 0.0f) ||
                           (bsdf.pGlass > 0.0f && !bsdf.isSmoothGlass && enableReflections);
    return bsdf;
}

/// Evaluates the non-delta reflection lobes of the Principled BSDF for `wo.z > 0, wi.z > 0`.
/// Strictly reciprocal (`evalBsdf(wo, wi) == evalBsdf(wi, wo)`) and energy-conserving (C4-012).
[[nodiscard]] glm::vec3 evalBsdf(const BsdfState& bsdf, const glm::vec3& wo,
                                 const glm::vec3& wi) noexcept {
    if (!bsdf.valid || !bsdf.hasNonDeltaLobe || wo.z <= 1e-6f || wi.z <= 1e-6f) {
        return glm::vec3{0.0f};
    }

    const glm::vec3 hSum = wo + wi;
    const float hLenSq = glm::dot(hSum, hSum);
    if (hLenSq <= 1e-12f || !std::isfinite(hLenSq)) {
        return glm::vec3{0.0f};
    }
    const glm::vec3 h = hSum / std::sqrt(hLenSq);
    const float vDotH = std::clamp(glm::dot(wo, h), 0.0f, 1.0f);
    const float invDenom = 1.0f / std::max(4.0f * wo.z * wi.z, 1e-8f);

    // Symmetric clearcoat attenuation: `1 - coat * max(F_coat(wo.z), F_coat(wi.z))` (C4-012).
    float coatAtten = 1.0f;
    if (bsdf.clearcoat > 1e-4f) {
        const float fCoatO = fresnelSchlickScalar(wo.z, 0.04f);
        const float fCoatI = fresnelSchlickScalar(wi.z, 0.04f);
        coatAtten = std::clamp(1.0f - bsdf.clearcoat * std::max(fCoatO, fCoatI), 0.0f, 1.0f);
    }

    glm::vec3 f{0.0f};

    if (bsdf.pCoat > 0.0f) {
        const float fCoat = bsdf.clearcoat * fresnelSchlickScalar(vDotH, 0.04f);
        const float dCoat = ggxDAniso(h, bsdf.alphaCoat, bsdf.alphaCoat);
        const float gCoat = ggxG2Aniso(wo, wi, bsdf.alphaCoat, bsdf.alphaCoat);
        f += glm::vec3{fCoat * dCoat * gCoat * invDenom};
    }

    // Symmetric Charlie cloth sheen layer (beneath Clearcoat, above Base Specular/Diffuse).
    float sheenAtten = 1.0f;
    if (bsdf.hasSheen) {
        const float sheenMax = std::max({bsdf.sheenColor.r, bsdf.sheenColor.g, bsdf.sheenColor.b});
        const float eSheenO = evalSheenAlbedo(wo.z, bsdf.alphaSheen);
        const float eSheenI = evalSheenAlbedo(wi.z, bsdf.alphaSheen);
        sheenAtten = std::clamp(1.0f - sheenMax * std::max(eSheenO, eSheenI), 0.0f, 1.0f);
        if (bsdf.pSheen > 0.0f) {
            const float dSheen = charlieD(h.z, bsdf.alphaSheen);
            const float vSheen = 1.0f / std::max((1.0f + charlieLambda(wo.z, bsdf.alphaSheen) +
                                                  charlieLambda(wi.z, bsdf.alphaSheen)) *
                                                     4.0f * wo.z * wi.z,
                                                 1e-6f);
            f += coatAtten * bsdf.sheenColor * (dSheen * vSheen);
        }
    }

    const float baseAtten = coatAtten * sheenAtten;
    const float fDielH = fresnelDielectric(vDotH, bsdf.etaI, bsdf.etaT);
    glm::vec3 fDielIrr{fDielH};
    if (bsdf.hasIridescence && fDielH < 1.0f &&
        (bsdf.opaqueDielWeight > 1e-4f || bsdf.glassWeight > 1e-4f)) {
        const glm::vec3 irrDiel =
            evalIridescence(bsdf.outsideIor, bsdf.iridescenceIor, vDotH, bsdf.iridescenceThickness,
                            glm::vec3{bsdf.f0Diel});
        fDielIrr = glm::mix(fDielIrr, irrDiel, bsdf.iridescence);
    }

    const bool evalRoughGlassRefl =
        (bsdf.pGlass > 0.0f && !bsdf.isSmoothGlass && bsdf.enableReflections);

    if (bsdf.pSpec > 0.0f || evalRoughGlassRefl) {
        const float dSpec = ggxDAniso(h, bsdf.ax, bsdf.ay);
        const float gSpec = ggxG2Aniso(wo, wi, bsdf.ax, bsdf.ay);
        const float dgInv = dSpec * gSpec * invDenom;
        if (bsdf.pSpec > 0.0f) {
            glm::vec3 fMetal = fresnelSchlick(vDotH, bsdf.baseColor);
            if (bsdf.hasIridescence && bsdf.metalWeight > 1e-4f) {
                const glm::vec3 irrMetal =
                    evalIridescence(bsdf.outsideIor, bsdf.iridescenceIor, vDotH,
                                    bsdf.iridescenceThickness, bsdf.baseColor);
                fMetal = glm::mix(fMetal, irrMetal, bsdf.iridescence);
            }
            const glm::vec3 fSpecWeighted =
                bsdf.metalWeight * fMetal + bsdf.opaqueDielWeight * fDielIrr;
            f += baseAtten * fSpecWeighted * dgInv;
        }
        if (evalRoughGlassRefl) {
            f += (baseAtten * bsdf.glassWeight) * fDielIrr * dgInv;
        }
    }

    if (bsdf.pDiff > 0.0f) {
        // Roughness-aware symmetric dielectric Fresnel coupling (C4-012):
        // - Strictly reciprocal (`evalBsdf(wo, wi) == evalBsdf(wi, wo)`)
        // - Energy-conserving (`<= 1.0`) even at smooth grazing (`roughness = 0, wo.z = 0.05`)
        // - Eliminates >75% grazing dark-rim loss on rough dielectrics (`roughness -> 1`).
        const float avgAlpha = std::clamp(0.5f * (bsdf.ax + bsdf.ay), 0.0f, 1.0f);
        const float fEffO = fresnelDielectric(glm::mix(wo.z, 0.5f, avgAlpha), bsdf.etaI, bsdf.etaT);
        const float fEffI = fresnelDielectric(glm::mix(wi.z, 0.5f, avgAlpha), bsdf.etaI, bsdf.etaT);
        const float fDielMax = std::max({fDielIrr.r, fDielIrr.g, fDielIrr.b});
        const float fDiffAtten = std::max({fDielMax, fEffO, fEffI});
        f +=
            (baseAtten * bsdf.diffWeight * std::max(1.0f - fDiffAtten, 0.0f) * (1.0f / core::kPi)) *
            bsdf.baseColor;
    }

    return f;
}

/// Evaluates the exact combined solid-angle PDF matching `sampleBsdf` for all reflection lobes.
[[nodiscard]] float pdfBsdf(const BsdfState& bsdf, const glm::vec3& wo,
                            const glm::vec3& wi) noexcept {
    if (!bsdf.valid || !bsdf.hasNonDeltaLobe || wo.z <= 1e-6f || wi.z <= 1e-6f) {
        return 0.0f;
    }

    const glm::vec3 hSum = wo + wi;
    const float hLenSq = glm::dot(hSum, hSum);
    if (hLenSq <= 1e-12f || !std::isfinite(hLenSq)) {
        return 0.0f;
    }
    const glm::vec3 h = hSum / std::sqrt(hLenSq);
    const float invFourCosO = 1.0f / std::max(4.0f * wo.z, 1e-8f);

    float pdf = 0.0f;

    if (bsdf.pCoat > 0.0f) {
        pdf += bsdf.pCoat * ggxG1Aniso(wo, bsdf.alphaCoat, bsdf.alphaCoat) *
               ggxDAniso(h, bsdf.alphaCoat, bsdf.alphaCoat) * invFourCosO;
    }

    if (bsdf.pSheen > 0.0f) {
        pdf += bsdf.pSheen * (1.0f / core::kTwoPi);
    }

    const bool evalRoughGlassRefl =
        (bsdf.pGlass > 0.0f && !bsdf.isSmoothGlass && bsdf.enableReflections);
    if (bsdf.pSpec > 0.0f || evalRoughGlassRefl) {
        const float vndfPdf =
            ggxG1Aniso(wo, bsdf.ax, bsdf.ay) * ggxDAniso(h, bsdf.ax, bsdf.ay) * invFourCosO;
        if (bsdf.pSpec > 0.0f) {
            pdf += bsdf.pSpec * vndfPdf;
        }
        if (evalRoughGlassRefl) {
            const float vDotH = std::clamp(glm::dot(wo, h), 0.0f, 1.0f);
            float fGlassProb = fresnelDielectric(vDotH, bsdf.etaI, bsdf.etaT);
            if (bsdf.frontFace && bsdf.hasIridescence && fGlassProb < 1.0f) {
                const glm::vec3 irrDiel =
                    evalIridescence(bsdf.outsideIor, bsdf.iridescenceIor, vDotH,
                                    bsdf.iridescenceThickness, glm::vec3{bsdf.f0Diel});
                const glm::vec3 fRefl = glm::mix(glm::vec3{fGlassProb}, irrDiel, bsdf.iridescence);
                fGlassProb = std::clamp(std::max({fRefl.r, fRefl.g, fRefl.b}), 0.05f, 0.95f);
            }
            pdf += bsdf.pGlass * fGlassProb * vndfPdf;
        }
    }

    if (bsdf.pDiff > 0.0f) {
        pdf += bsdf.pDiff * wi.z * (1.0f / core::kPi);
    }

    return pdf;
}

/// Importance-samples the Principled BSDF with exact mixture consistency against `evalBsdf` &
/// `pdfBsdf`.
[[nodiscard]] BsdfSample sampleBsdf(const BsdfState& bsdf, const glm::vec3& wo,
                                    Pcg32Rng& rng) noexcept {
    BsdfSample out{};
    if (!bsdf.valid || wo.z <= 1e-6f) {
        return out;
    }

    const float uLobe = rng.nextFloat();
    const float u1 = rng.nextFloat();
    const float u2 = rng.nextFloat();

    // 1. Clearcoat lobe
    if (uLobe < bsdf.pCoat) {
        const glm::vec3 h = sampleGgxVndfAniso(wo, bsdf.alphaCoat, bsdf.alphaCoat, u1, u2);
        const glm::vec3 wi = 2.0f * glm::dot(wo, h) * h - wo;
        if (wi.z <= 1e-6f) {
            return out;
        }
        const float pdf = pdfBsdf(bsdf, wo, wi);
        if (pdf <= 1e-8f || !std::isfinite(pdf)) {
            return out;
        }
        const glm::vec3 f = evalBsdf(bsdf, wo, wi);
        out.wiLocal = wi;
        out.pdf = pdf;
        out.sampledAlpha = bsdf.alphaCoat;
        out.weight = f * (wi.z / pdf);
        out.isDelta = false;
        out.isTransmission = false;
        out.valid = isFiniteVec3(out.weight);
        return out;
    }

    // 2. Charlie Cloth Sheen lobe (uniform hemisphere sampling avoids 1/wi.z grazing spike)
    if (bsdf.pSheen > 0.0f && uLobe < bsdf.pCoat + bsdf.pSheen) {
        const float z = u1;
        if (z <= 1e-6f) {
            return out;
        }
        const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        const float phi = core::kTwoPi * u2;
        const glm::vec3 wi{r * std::cos(phi), r * std::sin(phi), z};
        const float pdf = pdfBsdf(bsdf, wo, wi);
        if (pdf <= 1e-8f || !std::isfinite(pdf)) {
            return out;
        }
        const glm::vec3 f = evalBsdf(bsdf, wo, wi);
        out.wiLocal = wi;
        out.pdf = pdf;
        out.sampledAlpha = std::max(bsdf.alphaSheen, 0.25f);
        out.weight = f * (wi.z / pdf);
        out.isDelta = false;
        out.isTransmission = false;
        out.valid = isFiniteVec3(out.weight);
        return out;
    }

    // 3. Anisotropic GGX metallic/dielectric specular lobe
    if (uLobe < bsdf.pCoat + bsdf.pSheen + bsdf.pSpec) {
        const glm::vec3 h = sampleGgxVndfAniso(wo, bsdf.ax, bsdf.ay, u1, u2);
        const glm::vec3 wi = 2.0f * glm::dot(wo, h) * h - wo;
        if (wi.z <= 1e-6f) {
            return out;
        }
        const float pdf = pdfBsdf(bsdf, wo, wi);
        if (pdf <= 1e-8f || !std::isfinite(pdf)) {
            return out;
        }
        const glm::vec3 f = evalBsdf(bsdf, wo, wi);
        out.wiLocal = wi;
        out.pdf = pdf;
        out.sampledAlpha = 0.5f * (bsdf.ax + bsdf.ay);
        out.weight = f * (wi.z / pdf);
        out.isDelta = false;
        out.isTransmission = false;
        out.valid = isFiniteVec3(out.weight);
        return out;
    }

    // 4. Lambertian diffuse lobe
    if (uLobe < bsdf.pCoat + bsdf.pSheen + bsdf.pSpec + bsdf.pDiff) {
        const glm::vec3 wi = sampleCosineHemisphere(u1, u2);
        if (wi.z <= 1e-6f) {
            return out;
        }
        const float pdf = pdfBsdf(bsdf, wo, wi);
        if (pdf <= 1e-8f || !std::isfinite(pdf)) {
            return out;
        }
        const glm::vec3 f = evalBsdf(bsdf, wo, wi);
        out.wiLocal = wi;
        out.pdf = pdf;
        out.sampledAlpha = 1.0f;
        out.weight = f * (wi.z / pdf);
        out.isDelta = false;
        out.isTransmission = false;
        out.valid = isFiniteVec3(out.weight);
        return out;
    }

    // 5. Random-walk Subsurface Scattering (SSS) entry lobe
    if (bsdf.pSss > 0.0f &&
        (uLobe < bsdf.pCoat + bsdf.pSheen + bsdf.pSpec + bsdf.pDiff + bsdf.pSss ||
         bsdf.pGlass <= 0.0f)) {
        const glm::vec3 wi = sampleCosineHemisphere(u1, u2);
        const float cosO = std::clamp(wo.z, 1e-4f, 1.0f);
        const float fDielEntry = fresnelDielectric(cosO, bsdf.etaI, bsdf.etaT);
        float fDielEntryMax = fDielEntry;
        if (bsdf.hasIridescence && fDielEntry < 1.0f) {
            const glm::vec3 irrDiel =
                evalIridescence(bsdf.outsideIor, bsdf.iridescenceIor, cosO,
                                bsdf.iridescenceThickness, glm::vec3{bsdf.f0Diel});
            const glm::vec3 fEntryVec = glm::mix(glm::vec3{fDielEntry}, irrDiel, bsdf.iridescence);
            fDielEntryMax = std::max({fEntryVec.r, fEntryVec.g, fEntryVec.b});
        }
        const float fTrans = std::max(1.0f - fDielEntryMax, 0.0f);
        const float sssScale =
            (bsdf.coatAttenView * bsdf.sheenAttenView * bsdf.sssWeight * fTrans) / bsdf.pSss;
        out.wiLocal = wi;
        out.weight = glm::vec3{sssScale};
        out.pdf = 0.0f;
        out.sampledAlpha = 1.0f;
        out.isDelta = false;
        out.isTransmission = false;
        out.isSubsurface = true;
        out.valid = isFiniteVec3(out.weight) && (sssScale > 0.0f);
        return out;
    }

    // 6. Dielectric Transmission / Glass lobe (delta smooth or rough GGX microfacet)
    if (bsdf.pGlass <= 0.0f) {
        return out;
    }

    const float eta = bsdf.etaI / bsdf.etaT;
    const float eta2 = eta * eta; // Radiance transport Jacobian (etaI / etaT)^2 (C4-025)
    const float lobeScale =
        (bsdf.coatAttenView * bsdf.sheenAttenView * bsdf.glassWeight) / bsdf.pGlass;
    const glm::vec3 transTint = bsdf.frontFace ? bsdf.baseColor : glm::vec3{1.0f};
    const float uFresnel = rng.nextFloat();
    const bool irrGlass = bsdf.frontFace && bsdf.hasIridescence;

    if (bsdf.isSmoothGlass) {
        const float cosI = std::clamp(wo.z, 0.0f, 1.0f);
        const float f = fresnelDielectric(cosI, bsdf.etaI, bsdf.etaT);
        const float sin2T = eta2 * std::max(0.0f, 1.0f - cosI * cosI);
        const bool useIrr = irrGlass && (sin2T < 1.0f) && (f < 1.0f);

        glm::vec3 fRefl{f};
        float pRefl = f;
        if (useIrr) {
            const glm::vec3 irrDiel =
                evalIridescence(bsdf.outsideIor, bsdf.iridescenceIor, cosI,
                                bsdf.iridescenceThickness, glm::vec3{bsdf.f0Diel});
            fRefl = glm::mix(glm::vec3{f}, irrDiel, bsdf.iridescence);
            pRefl = std::clamp(std::max({fRefl.r, fRefl.g, fRefl.b}), 0.05f, 0.95f);
        }
        const glm::vec3 fTrans = glm::max(glm::vec3{1.0f} - fRefl, glm::vec3{0.0f});

        if (!bsdf.enableReflections) {
            if (sin2T >= 1.0f || std::max({fTrans.r, fTrans.g, fTrans.b}) <= 0.0f) {
                return out;
            }
            const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
            out.wiLocal = glm::vec3{-eta * wo.x, -eta * wo.y, -cosT};
            out.weight = transTint * fTrans * (lobeScale * eta2);
            out.pdf = 0.0f;
            out.sampledAlpha = 0.0f;
            out.isDelta = true;
            out.isTransmission = true;
            out.valid = isFiniteVec3(out.weight);
            return out;
        }

        if (sin2T >= 1.0f) {
            out.wiLocal = glm::vec3{-wo.x, -wo.y, wo.z};
            out.weight = glm::vec3{lobeScale};
            out.pdf = 0.0f;
            out.sampledAlpha = 0.0f;
            out.isDelta = true;
            out.isTransmission = false;
            out.valid = isFiniteVec3(out.weight);
            return out;
        }
        if (uFresnel < pRefl) {
            out.wiLocal = glm::vec3{-wo.x, -wo.y, wo.z};
            out.weight = useIrr ? (fRefl * (lobeScale / pRefl)) : glm::vec3{lobeScale};
            out.pdf = 0.0f;
            out.sampledAlpha = 0.0f;
            out.isDelta = true;
            out.isTransmission = false;
            out.valid = isFiniteVec3(out.weight);
            return out;
        }
        const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
        out.wiLocal = glm::vec3{-eta * wo.x, -eta * wo.y, -cosT};
        out.weight = useIrr ? (transTint * fTrans * ((lobeScale * eta2) / (1.0f - pRefl)))
                            : (transTint * (lobeScale * eta2));
        out.pdf = 0.0f;
        out.sampledAlpha = 0.0f;
        out.isDelta = true;
        out.isTransmission = true;
        out.valid = isFiniteVec3(out.weight);
        return out;
    }

    // Rough / frosted dielectric GGX microfacet reflection & refraction
    const glm::vec3 h = sampleGgxVndfAniso(wo, bsdf.ax, bsdf.ay, u1, u2);
    const float vDotH = std::clamp(glm::dot(wo, h), 0.0f, 1.0f);
    const float f = fresnelDielectric(vDotH, bsdf.etaI, bsdf.etaT);
    const float sin2T = eta2 * std::max(0.0f, 1.0f - vDotH * vDotH);
    const float glassAlpha = 0.5f * (bsdf.ax + bsdf.ay);
    const bool useIrr = irrGlass && (sin2T < 1.0f) && (f < 1.0f);

    glm::vec3 fRefl{f};
    float pRefl = f;
    if (useIrr) {
        const glm::vec3 irrDiel =
            evalIridescence(bsdf.outsideIor, bsdf.iridescenceIor, vDotH, bsdf.iridescenceThickness,
                            glm::vec3{bsdf.f0Diel});
        fRefl = glm::mix(glm::vec3{f}, irrDiel, bsdf.iridescence);
        pRefl = std::clamp(std::max({fRefl.r, fRefl.g, fRefl.b}), 0.05f, 0.95f);
    }
    const glm::vec3 fTrans = glm::max(glm::vec3{1.0f} - fRefl, glm::vec3{0.0f});

    if (!bsdf.enableReflections) {
        if (sin2T >= 1.0f || std::max({fTrans.r, fTrans.g, fTrans.b}) <= 0.0f) {
            return out;
        }
        const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
        const glm::vec3 wi = safeNormalize((eta * vDotH - cosT) * h - eta * wo, glm::vec3{0.0f});
        if (wi.z >= -1e-6f || glm::dot(wi, wi) < 0.5f) {
            return out;
        }
        const float g1 = std::max(ggxG1Aniso(wo, bsdf.ax, bsdf.ay), 1e-6f);
        const float g2 = ggxG2Aniso(wo, wi, bsdf.ax, bsdf.ay);
        out.wiLocal = wi;
        out.weight = transTint * fTrans * (lobeScale * (g2 / g1) * eta2);
        out.pdf = 0.0f;
        out.sampledAlpha = glassAlpha;
        out.isDelta = true;
        out.isTransmission = true;
        out.valid = isFiniteVec3(out.weight);
        return out;
    }

    if (uFresnel < pRefl) {
        const glm::vec3 wi = 2.0f * vDotH * h - wo;
        if (wi.z <= 1e-6f) {
            return out;
        }
        if (bsdf.isInternalGlass) {
            const float g1 = std::max(ggxG1Aniso(wo, bsdf.ax, bsdf.ay), 1e-6f);
            const float g2 = ggxG2Aniso(wo, wi, bsdf.ax, bsdf.ay);
            out.wiLocal = wi;
            out.weight = glm::vec3{lobeScale * (g2 / g1)};
            out.pdf = 0.0f;
            out.sampledAlpha = glassAlpha;
            out.isDelta = true; // NEE does not evaluate on internal faces
            out.isTransmission = false;
            out.valid = isFiniteVec3(out.weight);
            return out;
        }
        const float pdf = pdfBsdf(bsdf, wo, wi);
        if (pdf <= 1e-8f || !std::isfinite(pdf)) {
            return out;
        }
        const glm::vec3 fVal = evalBsdf(bsdf, wo, wi);
        out.wiLocal = wi;
        out.pdf = pdf;
        out.sampledAlpha = glassAlpha;
        out.weight = fVal * (wi.z / pdf);
        out.isDelta = false;
        out.isTransmission = false;
        out.valid = isFiniteVec3(out.weight);
        return out;
    }

    if (sin2T >= 1.0f) {
        const glm::vec3 wi = 2.0f * vDotH * h - wo;
        if (wi.z <= 1e-6f) {
            return out;
        }
        const float g1 = std::max(ggxG1Aniso(wo, bsdf.ax, bsdf.ay), 1e-6f);
        const float g2 = ggxG2Aniso(wo, wi, bsdf.ax, bsdf.ay);
        out.wiLocal = wi;
        out.weight = glm::vec3{lobeScale * (g2 / g1)};
        out.pdf = 0.0f;
        out.sampledAlpha = glassAlpha;
        out.isDelta = true;
        out.isTransmission = false;
        out.valid = isFiniteVec3(out.weight);
        return out;
    }

    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
    const glm::vec3 wi = safeNormalize((eta * vDotH - cosT) * h - eta * wo, glm::vec3{0.0f});
    if (wi.z >= -1e-6f || glm::dot(wi, wi) < 0.5f) {
        return out;
    }

    const float g1 = std::max(ggxG1Aniso(wo, bsdf.ax, bsdf.ay), 1e-6f);
    const float g2 = ggxG2Aniso(wo, wi, bsdf.ax, bsdf.ay);
    out.wiLocal = wi;
    out.weight = useIrr ? (transTint * fTrans * ((lobeScale * (g2 / g1) * eta2) / (1.0f - pRefl)))
                        : (transTint * (lobeScale * (g2 / g1) * eta2));
    out.pdf = 0.0f;
    out.sampledAlpha = glassAlpha;
    out.isDelta = true; // Transmitted ray: NEE only samples upper hemisphere -> w_mis = 1.0
    out.isTransmission = true;
    out.valid = isFiniteVec3(out.weight);
    return out;
}

// ============================================================================
// Render Context & Core Monte Carlo Path Integration
// ============================================================================

struct PathRenderContext {
    const SceneSnapshot* snapshot = nullptr;
    const RenderConfig* config = nullptr;
    const SkyLut* skyLut = nullptr;
    const std::vector<size_t>* areaLightIndices = nullptr;
    const CausticPhotonMap* causticMap = nullptr;
    const PathGuidingField* guidingField = nullptr;
    SamplerGrid samplerGrid{};

    uint32_t spp = 1;
    uint32_t maxBounces = 8;
    uint32_t rrDepth = 3;
    float fireflyClamp = 10.0f;
    bool neeLightsActive = false;
    bool neeHdriActive = false;
    bool neeEmissiveActive = false;
    float lightSelectPdf = 1.0f;

    bool volumetricActive = false;
    bool volumeHomogeneous = true;
    glm::vec3 volumeScatterAlbedo{0.85f, 0.88f, 0.92f};
    float volumeAnisotropy = 0.55f;
    uint32_t maxVolumeBounces = 4u;

    bool causticsActive = false;
    bool guidingActive = false;

    bool restirDiActive = false;
    uint32_t restirCandidates = 16u;
    uint32_t restirSpatialPasses = 1u;

    float invWidth = 1.0f;
    float invHeight = 1.0f;
    float aspect = 1.0f;
    bool dofActive = false;
    float focusDist = 7.5f;
    float clampedAperture = 0.0f;

    glm::vec3 camOrigin{0.0f};
    glm::vec3 camForward{0.0f, 0.0f, -1.0f};
    glm::vec3 camRight{1.0f, 0.0f, 0.0f};
    glm::vec3 camUp{0.0f, 1.0f, 0.0f};
    glm::vec3 camTopLeft{0.0f};
    glm::vec3 camStepU{0.0f};
    glm::vec3 camStepV{0.0f};
    bool isPerspective = true;

    [[nodiscard]] inline core::Ray makePrimaryRay(float sx, float sy) const noexcept {
        if (isPerspective) {
            return core::Ray{camOrigin,
                             safeNormalize(camTopLeft + sx * camStepU + sy * camStepV, camForward)};
        }
        return core::Ray{camTopLeft + sx * camStepU + sy * camStepV, camForward};
    }
};

/// Evaluates Next-Event Estimation (direct lighting with Power-Heuristic MIS) for one explicit
/// `CompiledLight`.
[[nodiscard]] glm::vec3
evalDirectLightSample(const PathRenderContext& ctx, const SceneHit& hit, const BsdfState& bsdf,
                      const glm::vec3& T, const glm::vec3& B, const glm::vec3& N,
                      const glm::vec3& woLocal, size_t lightIndex, float pSelect, float rayBias,
                      bool isTerminalBounce, Pcg32Rng& rng, uint64_t& rayCount,
                      const GuidingCell* guidingCell = nullptr, float alphaGuide = 0.0f) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const CompiledLight& light = snapshot.compiledLights[lightIndex];

    const glm::vec3 lightRadiance = sanitizeNonNegVec3(light.radiance);
    if (std::max({lightRadiance.r, lightRadiance.g, lightRadiance.b}) <= 1e-9f) {
        return glm::vec3{0.0f};
    }

    glm::vec3 wiWorld{0.0f};
    float shadowMaxT = std::numeric_limits<float>::infinity();
    float volDist = kMaxVolumeDist;
    float geomWeight = 1.0f;
    float areaLightSolidAnglePdf = 0.0f;
    bool isAreaLight = false;

    if (light.type == scene::LightType::Point) {
        glm::vec3 targetPos = light.position;
        if (light.radius > 1e-5f && std::isfinite(light.radius)) {
            const glm::vec3 toCenter = light.position - hit.position;
            const float centerDistSq = glm::dot(toCenter, toCenter);
            if (std::isfinite(centerDistSq) && centerDistSq > light.radius * light.radius) {
                const glm::vec3 diskN = -toCenter / std::sqrt(centerDistSq);
                const glm::vec3 dT = makeFallbackTangent(diskN);
                const glm::vec3 dB = glm::cross(diskN, dT);
                const glm::vec2 disk =
                    sampleConcentricDisk(glm::vec2{rng.nextFloat(), rng.nextFloat()}) *
                    light.radius;
                targetPos = light.position + dT * disk.x + dB * disk.y;
            }
        }
        const glm::vec3 toLight = targetPos - hit.position;
        const float distSq = glm::dot(toLight, toLight);
        if (distSq < 1e-10f || !std::isfinite(distSq)) {
            return glm::vec3{0.0f};
        }
        const float dist = std::sqrt(distSq);
        wiWorld = toLight / dist;
        shadowMaxT = std::max(dist - 2.0f * rayBias, 0.0f);
        volDist = dist;
        const float atten = 1.0f / std::max(distSq, 1e-4f);
        geomWeight = atten / pSelect;
    } else if (light.type == scene::LightType::Directional) {
        const glm::vec3 baseDir = safeNormalize(light.dirToLight, glm::vec3{0.0f, 1.0f, 0.0f});
        wiWorld = baseDir;
        if (light.angularRadiusRad > 1e-5f && std::isfinite(light.angularRadiusRad)) {
            const float clampedHalfAngle =
                std::clamp(light.angularRadiusRad, 0.0f, 0.49f * core::kPi);
            const float cosMax = std::cos(clampedHalfAngle);
            const float cosAlpha = 1.0f - rng.nextFloat() * (1.0f - cosMax);
            const float sinAlpha = std::sqrt(std::max(0.0f, 1.0f - cosAlpha * cosAlpha));
            const float phi = core::kTwoPi * rng.nextFloat();
            const glm::vec3 uAxis = makeFallbackTangent(baseDir);
            const glm::vec3 vAxis = glm::cross(baseDir, uAxis);
            wiWorld = safeNormalize(uAxis * (sinAlpha * std::cos(phi)) +
                                        vAxis * (sinAlpha * std::sin(phi)) + baseDir * cosAlpha,
                                    baseDir);
        }
        geomWeight = 1.0f / pSelect;
    } else {
        // Rectangular Area softbox light
        const float u = rng.nextFloat() - 0.5f;
        const float v = rng.nextFloat() - 0.5f;
        const glm::vec3 samplePos =
            light.position + light.axisU * (u * light.width) + light.axisV * (v * light.height);
        const glm::vec3 toLight = samplePos - hit.position;
        const float distSq = glm::dot(toLight, toLight);
        if (distSq < 1e-10f || !std::isfinite(distSq)) {
            return glm::vec3{0.0f};
        }
        const float dist = std::sqrt(distSq);
        wiWorld = toLight / dist;

        const float cosLightRaw = glm::dot(light.emitNormal, -wiWorld);
        if (!light.doubleSided && cosLightRaw <= 1e-6f) {
            return glm::vec3{0.0f};
        }
        const float cosLight = light.doubleSided ? std::abs(cosLightRaw) : cosLightRaw;
        if (cosLight <= 1e-6f) {
            return glm::vec3{0.0f};
        }

        const float safeArea = std::max(light.area, light.width * light.height);
        if (safeArea <= 1e-8f || !std::isfinite(safeArea)) {
            return glm::vec3{0.0f};
        }

        shadowMaxT = std::max(dist - 2.0f * rayBias, 0.0f);
        volDist = dist;
        areaLightSolidAnglePdf = (distSq / (safeArea * cosLight)) * pSelect;
        if (areaLightSolidAnglePdf <= 1e-12f || !std::isfinite(areaLightSolidAnglePdf)) {
            return glm::vec3{0.0f};
        }
        geomWeight = 1.0f / areaLightSolidAnglePdf;
        isAreaLight = true;
    }

    if (glm::dot(wiWorld, hit.geometricNormal) <= 1e-6f) {
        return glm::vec3{0.0f};
    }

    const glm::vec3 wiLocal{glm::dot(wiWorld, T), glm::dot(wiWorld, B), glm::dot(wiWorld, N)};
    if (wiLocal.z <= 1e-6f) {
        return glm::vec3{0.0f};
    }

    const glm::vec3 f = evalBsdf(bsdf, woLocal, wiLocal);
    if (std::max({f.r, f.g, f.b}) <= 1e-8f) {
        return glm::vec3{0.0f};
    }

    float shadowTrans = 1.0f;
    if (config.enableShadows && shadowMaxT > kBiasedRayTMin) {
        const core::Ray shadowRay{hit.position + hit.geometricNormal * rayBias, wiWorld};
        const size_t excludeIdx = isAreaLight ? lightIndex : kInvalidLightIndex;
        shadowTrans =
            traceShadowTransmittance(snapshot, *ctx.areaLightIndices, shadowRay, kBiasedRayTMin,
                                     shadowMaxT, config.useBvh, excludeIdx, rayCount);
        if (shadowTrans <= 0.0f) {
            return glm::vec3{0.0f};
        }
    }

    if (ctx.volumetricActive &&
        (light.type != scene::LightType::Directional || config.ptVolumeHeightFalloff > 1e-5f)) {
        const core::Ray volRay{hit.position + hit.geometricNormal * rayBias, wiWorld};
        shadowTrans *= evalVolumeTransmittance(config, volRay, volDist, rng);
        if (shadowTrans <= 0.0f) {
            return glm::vec3{0.0f};
        }
    }

    float misW = 1.0f;
    if (isAreaLight && !isTerminalBounce && config.enableShadows) {
        const float pBsdf = pdfBsdf(bsdf, woLocal, wiLocal);
        const float pMix =
            (guidingCell != nullptr && alphaGuide > 0.0f)
                ? ((1.0f - alphaGuide) * pBsdf + alphaGuide * evalGuidingPdf(*guidingCell, wiWorld))
                : pBsdf;
        misW = misPowerHeuristic(areaLightSolidAnglePdf, pMix);
    }

    const glm::vec3 contrib = f * lightRadiance * (wiLocal.z * geomWeight * misW * shadowTrans);
    return isFiniteVec3(contrib) ? glm::max(contrib, glm::vec3{0.0f}) : glm::vec3{0.0f};
}

/// Evaluates the exact world-space surface-area PDF `p_A` at a point with unit world geometric
/// normal `worldGeomN` on `emitter`.
/// - Mesh triangles, Planes, and Boxes are sampled uniformly in world area -> constant `1 / A`.
/// - Spheres, Cylinders, and Cones are sampled uniformly in local area -> exact Jacobian
///   `p_A = ||L^T * n_world|| / (A_local * |det(L)|)` for arbitrary non-uniform scale & shear.
[[nodiscard]] inline float evalEmissiveAreaPdf(const CompiledObject& obj,
                                               const EmissiveEmitter& emitter,
                                               const glm::vec3& worldGeomN) noexcept {
    if (emitter.invAreaOrScale <= 0.0f || !std::isfinite(emitter.invAreaOrScale)) {
        return 0.0f;
    }
    if (obj.primitive == scene::PrimitiveType::Mesh ||
        obj.primitive == scene::PrimitiveType::Plane ||
        obj.primitive == scene::PrimitiveType::Box) {
        return emitter.invAreaOrScale;
    }
    const glm::vec3 c0{obj.modelMatrix[0]};
    const glm::vec3 c1{obj.modelMatrix[1]};
    const glm::vec3 c2{obj.modelMatrix[2]};
    const glm::vec3 ltN{glm::dot(c0, worldGeomN), glm::dot(c1, worldGeomN),
                        glm::dot(c2, worldGeomN)};
    const float pA = emitter.invAreaOrScale * glm::length(ltN);
    return (std::isfinite(pA) && pA > 0.0f) ? pA : 0.0f;
}

/// Evaluates the exact solid-angle NEE PDF for a BSDF ray that struck an emissive scene object
/// at `hit` (`cosLight = |dot(geomN, -ray.dir)|`) for Veach Power-Heuristic MIS.
[[nodiscard]] inline float evalEmissiveHitNeePdf(const SceneSnapshot& snapshot, const SceneHit& hit,
                                                 float cosLight) noexcept {
    constexpr float kMinEmissiveCosLight = 1e-4f;
    constexpr float kMinEmissiveDistSq = 1e-8f;
    const EmissiveTable& table = snapshot.emissiveTable;
    if (!table.valid() || hit.object == nullptr || cosLight <= kMinEmissiveCosLight) {
        return 0.0f;
    }
    const float distSq = hit.t * hit.t;
    if (!(distSq > kMinEmissiveDistSq) || !std::isfinite(distSq)) {
        return 0.0f;
    }
    if (hit.objectIndex >= table.objectOffsets.size()) {
        return 0.0f;
    }
    const int32_t baseOffset = table.objectOffsets[hit.objectIndex];
    if (baseOffset < 0) {
        return 0.0f;
    }
    const size_t emitterIdx = static_cast<size_t>(baseOffset) +
                              (hit.isMesh ? static_cast<size_t>(hit.triangleIndex) : 0u);
    if (emitterIdx >= table.emitters.size()) {
        return 0.0f;
    }
    const EmissiveEmitter& emitter = table.emitters[emitterIdx];
    if (!(emitter.pmf > 0.0f)) {
        return 0.0f;
    }
    const float pA = evalEmissiveAreaPdf(*hit.object, emitter, hit.geometricNormal);
    if (!(pA > 0.0f)) {
        return 0.0f;
    }
    const float pNee = (emitter.pmf * pA * distSq) / cosLight;
    return (std::isfinite(pNee) && pNee > 1e-12f) ? pNee : 0.0f;
}

struct EmissivePointSample {
    const EmissiveEmitter* emitter = nullptr;
    const CompiledObject* obj = nullptr;
    glm::vec3 pos{0.0f};
    glm::vec3 outwardWorldN{0.0f, 1.0f, 0.0f};
    glm::vec2 uv{0.0f};
    bool hasUv = false;
};

/// Evaluates a deterministic surface point on `snapshot.emissiveTable.emitters[emitterIdx]`
/// parameterized by `(uPart, uSurf0, uSurf1)` in `[0, 1)^3`. Shared identically by standard
/// Emissive Geometry NEE and ReSTIR DI candidate evaluation / spatial reuse.
[[nodiscard]] bool evalEmissiveEmitterPoint(const SceneSnapshot& snapshot, uint32_t emitterIdx,
                                            float uPart, float uSurf0, float uSurf1,
                                            EmissivePointSample& out) noexcept {
    const EmissiveTable& table = snapshot.emissiveTable;
    if (!table.valid() || emitterIdx >= table.emitters.size()) {
        return false;
    }
    const EmissiveEmitter& emitter = table.emitters[emitterIdx];
    if (!(emitter.pmf > 0.0f) || !(emitter.invAreaOrScale > 0.0f) ||
        emitter.objectIndex >= snapshot.objects.size()) {
        return false;
    }

    const CompiledObject& emObj = snapshot.objects[emitter.objectIndex];
    const glm::vec2 uSurf{uSurf0, uSurf1};

    glm::vec3 samplePos{0.0f};
    glm::vec3 outwardWorldN{0.0f, 1.0f, 0.0f};
    glm::vec2 sampleUv{0.0f};
    bool hasSampleUv = false;

    if (emObj.primitive == scene::PrimitiveType::Mesh) {
        if (emObj.meshIndex < 0 || static_cast<size_t>(emObj.meshIndex) >= snapshot.meshes.size()) {
            return false;
        }
        const auto& meshPtr = snapshot.meshes[static_cast<size_t>(emObj.meshIndex)];
        if (!meshPtr || emitter.triangleIndex >= meshPtr->triangleCount()) {
            return false;
        }
        const scene::TriangleMesh& mesh = *meshPtr;
        const size_t base = static_cast<size_t>(emitter.triangleIndex) * 3u;
        const uint32_t i0 = mesh.indices[base + 0u];
        const uint32_t i1 = mesh.indices[base + 1u];
        const uint32_t i2 = mesh.indices[base + 2u];
        if (i0 >= mesh.positions.size() || i1 >= mesh.positions.size() ||
            i2 >= mesh.positions.size()) {
            return false;
        }

        const float su0 = std::sqrt(std::max(0.0f, uSurf.x));
        const float b0 = 1.0f - su0;
        const float b1 = uSurf.y * su0;
        const float b2 = 1.0f - b0 - b1;

        const glm::vec3& p0 = mesh.positions[i0];
        const glm::vec3& p1 = mesh.positions[i1];
        const glm::vec3& p2 = mesh.positions[i2];
        const glm::vec3 pLocal = p0 * b0 + p1 * b1 + p2 * b2;
        const glm::vec3 localGeomN =
            safeNormalize(glm::cross(p1 - p0, p2 - p0), glm::vec3{0.0f, 1.0f, 0.0f});
        samplePos = glm::vec3{emObj.modelMatrix * glm::vec4{pLocal, 1.0f}};
        outwardWorldN = safeNormalize(emObj.normalMatrix * localGeomN, glm::vec3{0.0f, 1.0f, 0.0f});

        if (mesh.hasTexCoords && i0 < mesh.texCoords.size() && i1 < mesh.texCoords.size() &&
            i2 < mesh.texCoords.size()) {
            sampleUv = mesh.texCoords[i0] * b0 + mesh.texCoords[i1] * b1 + mesh.texCoords[i2] * b2;
            hasSampleUv = true;
        }
    } else {
        glm::vec3 pLocal{0.0f};
        glm::vec3 nLocal{0.0f, 1.0f, 0.0f};
        switch (emObj.primitive) {
        case scene::PrimitiveType::Plane: {
            pLocal = glm::vec3{uSurf.x - 0.5f, 0.0f, uSurf.y - 0.5f};
            nLocal = glm::vec3{0.0f, 1.0f, 0.0f};
            break;
        }
        case scene::PrimitiveType::Box: {
            const glm::vec3 c0{emObj.modelMatrix[0]};
            const glm::vec3 c1{emObj.modelMatrix[1]};
            const glm::vec3 c2{emObj.modelMatrix[2]};
            const float aX = glm::length(glm::cross(c1, c2));
            const float aY = glm::length(glm::cross(c2, c0));
            const float aZ = glm::length(glm::cross(c0, c1));
            const float halfSum = aX + aY + aZ;
            if (!(halfSum > 1e-12f) || !std::isfinite(halfSum)) {
                return false;
            }
            const float pick = uPart * halfSum;
            if (pick < aX) {
                const float sign = (pick < 0.5f * aX) ? -1.0f : 1.0f;
                pLocal = glm::vec3{0.5f * sign, uSurf.x - 0.5f, uSurf.y - 0.5f};
                nLocal = glm::vec3{sign, 0.0f, 0.0f};
            } else if (pick < aX + aY) {
                const float sign = ((pick - aX) < 0.5f * aY) ? -1.0f : 1.0f;
                pLocal = glm::vec3{uSurf.x - 0.5f, 0.5f * sign, uSurf.y - 0.5f};
                nLocal = glm::vec3{0.0f, sign, 0.0f};
            } else {
                const float sign = ((pick - aX - aY) < 0.5f * aZ) ? -1.0f : 1.0f;
                pLocal = glm::vec3{uSurf.x - 0.5f, uSurf.y - 0.5f, 0.5f * sign};
                nLocal = glm::vec3{0.0f, 0.0f, sign};
            }
            break;
        }
        case scene::PrimitiveType::Sphere: {
            const float z = 1.0f - 2.0f * uSurf.x;
            const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            const float phi = core::kTwoPi * uSurf.y;
            nLocal = glm::vec3{r * std::cos(phi), z, r * std::sin(phi)};
            pLocal = 0.5f * nLocal;
            break;
        }
        case scene::PrimitiveType::Cylinder: {
            // Local area ratios: side = pi (2/3), top = pi/4 (1/6), bottom = pi/4 (1/6).
            if (uPart < (2.0f / 3.0f)) {
                const float phi = core::kTwoPi * uSurf.x;
                const float cp = std::cos(phi);
                const float sp = std::sin(phi);
                pLocal = glm::vec3{0.5f * cp, uSurf.y - 0.5f, 0.5f * sp};
                nLocal = glm::vec3{cp, 0.0f, sp};
            } else {
                const float sign = (uPart < (5.0f / 6.0f)) ? 1.0f : -1.0f;
                const float r = 0.5f * std::sqrt(std::max(0.0f, uSurf.x));
                const float phi = core::kTwoPi * uSurf.y;
                pLocal = glm::vec3{r * std::cos(phi), 0.5f * sign, r * std::sin(phi)};
                nLocal = glm::vec3{0.0f, sign, 0.0f};
            }
            break;
        }
        case scene::PrimitiveType::Cone: {
            // Local area ratios: side = sqrt(5)/(1 + sqrt(5)), base = 1/(1 + sqrt(5)).
            constexpr float kConeSideFrac = 0.6909830056f;
            constexpr float kConeNormalY = 0.4472135955f;     // 1 / sqrt(5)
            constexpr float kConeRadialScale = 0.8944271910f; // 2 / sqrt(5)
            if (uPart < kConeSideFrac) {
                const float s = std::sqrt(std::max(0.0f, uSurf.x));
                const float phi = core::kTwoPi * uSurf.y;
                const float cp = std::cos(phi);
                const float sp = std::sin(phi);
                const float r = 0.5f * s;
                pLocal = glm::vec3{r * cp, 0.5f - s, r * sp};
                nLocal = glm::vec3{kConeRadialScale * cp, kConeNormalY, kConeRadialScale * sp};
            } else {
                const float r = 0.5f * std::sqrt(std::max(0.0f, uSurf.x));
                const float phi = core::kTwoPi * uSurf.y;
                pLocal = glm::vec3{r * std::cos(phi), -0.5f, r * std::sin(phi)};
                nLocal = glm::vec3{0.0f, -1.0f, 0.0f};
            }
            break;
        }
        case scene::PrimitiveType::Mesh:
            return false;
        }
        samplePos = glm::vec3{emObj.modelMatrix * glm::vec4{pLocal, 1.0f}};
        outwardWorldN = safeNormalize(emObj.normalMatrix * nLocal, glm::vec3{0.0f, 1.0f, 0.0f});
    }

    out.emitter = &emitter;
    out.obj = &emObj;
    out.pos = samplePos;
    out.outwardWorldN = outwardWorldN;
    out.uv = sampleUv;
    out.hasUv = hasSampleUv;
    return true;
}

/// Samples a point on an emissive scene primitive or mesh triangle from `snapshot.emissiveTable`.
[[nodiscard]] bool sampleEmissiveEmitterPoint(const SceneSnapshot& snapshot, Pcg32Rng& rng,
                                              EmissivePointSample& out) noexcept {
    const EmissiveTable& table = snapshot.emissiveTable;
    if (!table.valid()) {
        return false;
    }

    const uint32_t emitterCount = static_cast<uint32_t>(table.emitters.size());
    const float uPick = std::clamp(rng.nextFloat(), 0.0f, 0.99999994f);
    float unusedSub = 0.5f;
    const uint32_t emitterIdx = sampleCdfIndex(table.cdf.data(), emitterCount, uPick, unusedSub);
    if (emitterIdx >= emitterCount) {
        return false;
    }
    const EmissiveEmitter& emitter = table.emitters[emitterIdx];
    if (!(emitter.pmf > 0.0f) || !(emitter.invAreaOrScale > 0.0f) ||
        emitter.objectIndex >= snapshot.objects.size()) {
        return false;
    }

    const float uPart = rng.nextFloat();
    const glm::vec2 uSurf = rng.next2D();
    return evalEmissiveEmitterPoint(snapshot, emitterIdx, uPart, uSurf.x, uSurf.y, out);
}

/// Evaluates surface emission radiance and dielectric-emitter flag at a sampled emissive point.
[[nodiscard]] bool
evalEmissiveSampleRadiance(const SceneSnapshot& snapshot, const RenderConfig& config,
                           const CompiledObject& emObj, const glm::vec2& sampleUv, bool hasSampleUv,
                           glm::vec3& outRadiance, bool& outIsDielectric) noexcept {
    const scene::Material& emMat = emObj.material;
    const float safeStrength =
        (std::isfinite(emMat.emissiveStrength) && emMat.emissiveStrength >= 0.0f)
            ? emMat.emissiveStrength
            : 0.0f;
    glm::vec3 lightRadiance = sanitizeNonNegVec3(emMat.emission) * safeStrength;
    if (hasSampleUv && emObj.emissiveTexIndex >= 0 &&
        static_cast<size_t>(emObj.emissiveTexIndex) < snapshot.textures.size()) {
        const glm::vec4 s =
            snapshot.textures[static_cast<size_t>(emObj.emissiveTexIndex)]->sampleBilinear(
                sampleUv);
        lightRadiance *= sanitizeNonNegVec3(glm::vec3{s});
    }
    if (emMat.alphaMode != scene::AlphaMode::Opaque) {
        const float emAlpha = evalSurfaceAlpha(snapshot, emObj, sampleUv, hasSampleUv);
        if (emMat.alphaMode == scene::AlphaMode::Mask) {
            const float cutoff =
                std::isfinite(emMat.alphaCutoff) ? std::clamp(emMat.alphaCutoff, 0.0f, 1.0f) : 0.5f;
            if (emAlpha < cutoff) {
                return false;
            }
        } else if (emMat.alphaMode == scene::AlphaMode::Blend) {
            if (emAlpha <= 1e-6f) {
                return false;
            }
            lightRadiance *= emAlpha;
        }
    }
    if (std::max({lightRadiance.r, lightRadiance.g, lightRadiance.b}) <= 1e-9f) {
        return false;
    }

    // Match front-face / double-sided emission condition strictly with `!isInternalExit` on hits.
    float lightMetallic =
        std::isfinite(emMat.metallic) ? std::clamp(emMat.metallic, 0.0f, 1.0f) : 0.0f;
    if (hasSampleUv && emObj.metallicRoughnessTexIndex >= 0 &&
        static_cast<size_t>(emObj.metallicRoughnessTexIndex) < snapshot.textures.size()) {
        const glm::vec4 mr =
            snapshot.textures[static_cast<size_t>(emObj.metallicRoughnessTexIndex)]->sampleBilinear(
                sampleUv);
        if (std::isfinite(mr.b)) {
            lightMetallic = std::clamp(lightMetallic * mr.b, 0.0f, 1.0f);
        }
    }
    const float lightEffTrans =
        config.enableRefractions
            ? (std::isfinite(emMat.transmission) ? std::clamp(emMat.transmission, 0.0f, 1.0f)
                                                 : 0.0f)
            : 0.0f;
    outRadiance = lightRadiance;
    outIsDielectric = ((1.0f - lightMetallic) * lightEffTrans) > 1e-4f;
    return true;
}

/// Evaluates Next-Event Estimation (power-weighted CDF + Veach Power-Heuristic MIS) for all
/// visible emissive scene geometry (mesh triangles and analytic primitives).
[[nodiscard]] glm::vec3
evalEmissiveGeometryNee(const PathRenderContext& ctx, const SceneHit& hit, const BsdfState& bsdf,
                        const glm::vec3& T, const glm::vec3& B, const glm::vec3& N,
                        const glm::vec3& woLocal, float rayBias, bool isTerminalBounce,
                        Pcg32Rng& rng, uint64_t& rayCount, const GuidingCell* guidingCell = nullptr,
                        float alphaGuide = 0.0f) noexcept {
    constexpr float kMinEmissiveCosLight = 1e-4f;
    constexpr float kMinEmissiveDistSq = 1e-8f;
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;

    EmissivePointSample sample{};
    if (!sampleEmissiveEmitterPoint(snapshot, rng, sample)) {
        return glm::vec3{0.0f};
    }
    const EmissiveEmitter& emitter = *sample.emitter;
    const CompiledObject& emObj = *sample.obj;

    const glm::vec3 toLight = sample.pos - hit.position;
    const float distSq = glm::dot(toLight, toLight);
    if (!(distSq > kMinEmissiveDistSq) || !std::isfinite(distSq)) {
        return glm::vec3{0.0f};
    }
    const float dist = std::sqrt(distSq);
    const glm::vec3 wiWorld = toLight / dist;

    if (glm::dot(wiWorld, hit.geometricNormal) <= 1e-6f) {
        return glm::vec3{0.0f};
    }
    const glm::vec3 wiLocal{glm::dot(wiWorld, T), glm::dot(wiWorld, B), glm::dot(wiWorld, N)};
    if (wiLocal.z <= 1e-6f) {
        return glm::vec3{0.0f};
    }

    glm::vec3 lightRadiance{0.0f};
    bool lightIsDielectric = false;
    if (!evalEmissiveSampleRadiance(snapshot, config, emObj, sample.uv, sample.hasUv, lightRadiance,
                                    lightIsDielectric)) {
        return glm::vec3{0.0f};
    }

    const float cosLightRaw = glm::dot(sample.outwardWorldN, -wiWorld);
    if (lightIsDielectric && cosLightRaw <= kMinEmissiveCosLight) {
        return glm::vec3{0.0f};
    }
    const float cosLight = lightIsDielectric ? cosLightRaw : std::abs(cosLightRaw);
    if (cosLight <= kMinEmissiveCosLight) {
        return glm::vec3{0.0f};
    }

    const float pA = evalEmissiveAreaPdf(emObj, emitter, sample.outwardWorldN);
    if (!(pA > 0.0f)) {
        return glm::vec3{0.0f};
    }
    const float pNee = (emitter.pmf * pA * distSq) / cosLight;
    if (!(pNee > 1e-12f) || !std::isfinite(pNee)) {
        return glm::vec3{0.0f};
    }

    const glm::vec3 f = evalBsdf(bsdf, woLocal, wiLocal);
    if (std::max({f.r, f.g, f.b}) <= 1e-8f) {
        return glm::vec3{0.0f};
    }

    // PBRT-style endpoint-biased visibility segment (SpawnRayTo) avoids grazing self-intersection
    // on both curved analytic primitives and triangle meshes without per-object exclusion flags.
    float shadowTrans = 1.0f;
    if (config.enableShadows) {
        const glm::vec3 facingLightN =
            (cosLightRaw >= 0.0f) ? sample.outwardWorldN : -sample.outwardWorldN;
        const float sampleMaxCoord = maxAbsComponent(sample.pos);
        const float sampleBias =
            kBaseRayBias * (std::isfinite(sampleMaxCoord) ? std::max(1.0f, sampleMaxCoord) : 1.0f);
        const glm::vec3 shadowOrigin = hit.position + hit.geometricNormal * rayBias;
        const glm::vec3 shadowTarget = sample.pos + facingLightN * sampleBias;
        const glm::vec3 shadowDelta = shadowTarget - shadowOrigin;
        const float shadowDistSq = glm::dot(shadowDelta, shadowDelta);
        if (shadowDistSq > kBiasedRayTMin * kBiasedRayTMin && std::isfinite(shadowDistSq)) {
            const float shadowDist = std::sqrt(shadowDistSq);
            const core::Ray shadowRay{shadowOrigin, shadowDelta / shadowDist};
            const float shadowMaxT = shadowDist * (1.0f - 1e-5f);
            if (shadowMaxT > kBiasedRayTMin) {
                shadowTrans = traceShadowTransmittance(snapshot, *ctx.areaLightIndices, shadowRay,
                                                       kBiasedRayTMin, shadowMaxT, config.useBvh,
                                                       kInvalidLightIndex, rayCount);
                if (shadowTrans <= 0.0f) {
                    return glm::vec3{0.0f};
                }
            }
        }
    }

    if (ctx.volumetricActive) {
        const core::Ray volRay{hit.position + hit.geometricNormal * rayBias, wiWorld};
        shadowTrans *= evalVolumeTransmittance(config, volRay, dist, rng);
        if (shadowTrans <= 0.0f) {
            return glm::vec3{0.0f};
        }
    }

    float misW = 1.0f;
    if (!isTerminalBounce && config.enableShadows) {
        const float pBsdf = pdfBsdf(bsdf, woLocal, wiLocal);
        const float pMix =
            (guidingCell != nullptr && alphaGuide > 0.0f)
                ? ((1.0f - alphaGuide) * pBsdf + alphaGuide * evalGuidingPdf(*guidingCell, wiWorld))
                : pBsdf;
        misW = misPowerHeuristic(pNee, pMix);
    }

    const glm::vec3 contrib = f * lightRadiance * ((wiLocal.z / pNee) * misW * shadowTrans);
    return isFiniteVec3(contrib) ? glm::max(contrib, glm::vec3{0.0f}) : glm::vec3{0.0f};
}

/// Evaluates 2D-CDF importance-sampled HDRI environment Next-Event Estimation with Veach
/// Power-Heuristic MIS at a non-delta exterior surface vertex.
[[nodiscard]] glm::vec3 evalHdriNee(const PathRenderContext& ctx, const SceneHit& hit,
                                    const BsdfState& bsdf, const glm::vec3& T, const glm::vec3& B,
                                    const glm::vec3& N, const glm::vec3& woLocal, float rayBias,
                                    bool isTerminalBounce, Pcg32Rng& rng, uint64_t& rayCount,
                                    const GuidingCell* guidingCell = nullptr,
                                    float alphaGuide = 0.0f) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const auto& areaLights = *ctx.areaLightIndices;

    const glm::vec2 uEnv = rng.next2D();
    float envPdf = 0.0f;
    const glm::vec3 wiWorld = sampleHdriImportance(snapshot, config, uEnv.x, uEnv.y, envPdf);
    if (envPdf > 1e-8f && glm::dot(wiWorld, hit.geometricNormal) > 1e-6f) {
        const glm::vec3 wiLocal{glm::dot(wiWorld, T), glm::dot(wiWorld, B), glm::dot(wiWorld, N)};
        if (wiLocal.z > 1e-6f) {
            const glm::vec3 f = evalBsdf(bsdf, woLocal, wiLocal);
            if (std::max({f.r, f.g, f.b}) > 1e-8f) {
                float shadowTrans = 1.0f;
                const core::Ray shadowRay{hit.position + hit.geometricNormal * rayBias, wiWorld};
                if (config.enableShadows) {
                    shadowTrans =
                        traceShadowTransmittance(snapshot, areaLights, shadowRay, kBiasedRayTMin,
                                                 std::numeric_limits<float>::infinity(),
                                                 config.useBvh, kInvalidLightIndex, rayCount);
                }
                if (shadowTrans > 0.0f && ctx.volumetricActive) {
                    shadowTrans *= evalVolumeTransmittance(config, shadowRay, kMaxVolumeDist, rng);
                }
                if (shadowTrans > 0.0f) {
                    const glm::vec3 envRad = sampleEnvironmentRadiance(snapshot, config, wiWorld);
                    float wMis = 1.0f;
                    if (!isTerminalBounce && config.enableShadows) {
                        const float pBsdf = pdfBsdf(bsdf, woLocal, wiLocal);
                        const float pMix =
                            (guidingCell != nullptr && alphaGuide > 0.0f)
                                ? ((1.0f - alphaGuide) * pBsdf +
                                   alphaGuide * evalGuidingPdf(*guidingCell, wiWorld))
                                : pBsdf;
                        wMis = misPowerHeuristic(envPdf, pMix);
                    }
                    const glm::vec3 envContrib =
                        f * envRad * ((wiLocal.z / envPdf) * wMis * shadowTrans);
                    if (isFiniteVec3(envContrib)) {
                        return glm::max(envContrib, glm::vec3{0.0f});
                    }
                }
            }
        }
    }
    return glm::vec3{0.0f};
}

/// Evaluates full Next-Event Estimation (explicit lights, emissive geometry, and importance-sampled
/// HDRI environment) with Veach Power-Heuristic MIS at a non-delta exterior surface vertex.
[[nodiscard]] glm::vec3
evalNextEventEstimation(const PathRenderContext& ctx, const SceneHit& hit, const BsdfState& bsdf,
                        const glm::vec3& T, const glm::vec3& B, const glm::vec3& N,
                        const glm::vec3& woLocal, float rayBias, bool isTerminalBounce,
                        Pcg32Rng& rng, uint64_t& rayCount, const GuidingCell* guidingCell = nullptr,
                        float alphaGuide = 0.0f) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    glm::vec3 direct{0.0f};

    if (ctx.neeLightsActive) {
        const size_t lightCount = snapshot.compiledLights.size();
        if (lightCount <= kDirectLightLoopCutoff) {
            for (size_t i = 0; i < lightCount; ++i) {
                const glm::vec3 c =
                    evalDirectLightSample(ctx, hit, bsdf, T, B, N, woLocal, i, 1.0f, rayBias,
                                          isTerminalBounce, rng, rayCount, guidingCell, alphaGuide);
                if (isFiniteVec3(c)) {
                    direct += glm::max(c, glm::vec3{0.0f});
                }
            }
        } else {
            const size_t picked =
                std::min(static_cast<size_t>(rng.nextFloat() * static_cast<float>(lightCount)),
                         lightCount - 1u);
            const glm::vec3 c = evalDirectLightSample(ctx, hit, bsdf, T, B, N, woLocal, picked,
                                                      ctx.lightSelectPdf, rayBias, isTerminalBounce,
                                                      rng, rayCount, guidingCell, alphaGuide);
            if (isFiniteVec3(c)) {
                direct += glm::max(c, glm::vec3{0.0f});
            }
        }
    }

    if (ctx.neeEmissiveActive) {
        const glm::vec3 c =
            evalEmissiveGeometryNee(ctx, hit, bsdf, T, B, N, woLocal, rayBias, isTerminalBounce,
                                    rng, rayCount, guidingCell, alphaGuide);
        if (isFiniteVec3(c)) {
            direct += glm::max(c, glm::vec3{0.0f});
        }
    }

    if (ctx.neeHdriActive) {
        direct += evalHdriNee(ctx, hit, bsdf, T, B, N, woLocal, rayBias, isTerminalBounce, rng,
                              rayCount, guidingCell, alphaGuide);
    }

    return direct;
}

/// Evaluates Volumetric Next-Event Estimation with Henyey-Greenstein phase + Veach MIS for one
/// explicit `CompiledLight` at volume scatter vertex `scatterPos`.
[[nodiscard]] glm::vec3 evalVolumeDirectLightSample(const PathRenderContext& ctx,
                                                    const glm::vec3& scatterPos,
                                                    const glm::vec3& inDir, size_t lightIndex,
                                                    float pSelect, bool isVolTerminal,
                                                    Pcg32Rng& rng, uint64_t& rayCount) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const CompiledLight& light = snapshot.compiledLights[lightIndex];

    const glm::vec3 lightRadiance = sanitizeNonNegVec3(light.radiance);
    if (std::max({lightRadiance.r, lightRadiance.g, lightRadiance.b}) <= 1e-9f) {
        return glm::vec3{0.0f};
    }

    glm::vec3 wiWorld{0.0f};
    float shadowMaxT = std::numeric_limits<float>::infinity();
    float volDist = kMaxVolumeDist;
    float geomWeight = 1.0f;
    float areaLightSolidAnglePdf = 0.0f;
    bool isAreaLight = false;

    if (light.type == scene::LightType::Point) {
        glm::vec3 targetPos = light.position;
        if (light.radius > 1e-5f && std::isfinite(light.radius)) {
            const glm::vec3 toCenter = light.position - scatterPos;
            const float centerDistSq = glm::dot(toCenter, toCenter);
            if (std::isfinite(centerDistSq) && centerDistSq > light.radius * light.radius) {
                const glm::vec3 diskN = -toCenter / std::sqrt(centerDistSq);
                const glm::vec3 dT = makeFallbackTangent(diskN);
                const glm::vec3 dB = glm::cross(diskN, dT);
                const glm::vec2 disk =
                    sampleConcentricDisk(glm::vec2{rng.nextFloat(), rng.nextFloat()}) *
                    light.radius;
                targetPos = light.position + dT * disk.x + dB * disk.y;
            }
        }
        const glm::vec3 toLight = targetPos - scatterPos;
        const float distSq = glm::dot(toLight, toLight);
        if (distSq < 1e-10f || !std::isfinite(distSq)) {
            return glm::vec3{0.0f};
        }
        const float dist = std::sqrt(distSq);
        wiWorld = toLight / dist;
        const float targetMaxCoord = maxAbsComponent(targetPos);
        const float endBias =
            kBaseRayBias * (std::isfinite(targetMaxCoord) ? std::max(1.0f, targetMaxCoord) : 1.0f);
        shadowMaxT = std::max(dist - endBias, 0.0f);
        volDist = dist;
        const float atten = 1.0f / std::max(distSq, 1e-4f);
        geomWeight = atten / pSelect;
    } else if (light.type == scene::LightType::Directional) {
        const glm::vec3 baseDir = safeNormalize(light.dirToLight, glm::vec3{0.0f, 1.0f, 0.0f});
        wiWorld = baseDir;
        if (light.angularRadiusRad > 1e-5f && std::isfinite(light.angularRadiusRad)) {
            const float clampedHalfAngle =
                std::clamp(light.angularRadiusRad, 0.0f, 0.49f * core::kPi);
            const float cosMax = std::cos(clampedHalfAngle);
            const float cosAlpha = 1.0f - rng.nextFloat() * (1.0f - cosMax);
            const float sinAlpha = std::sqrt(std::max(0.0f, 1.0f - cosAlpha * cosAlpha));
            const float phi = core::kTwoPi * rng.nextFloat();
            const glm::vec3 uAxis = makeFallbackTangent(baseDir);
            const glm::vec3 vAxis = glm::cross(baseDir, uAxis);
            wiWorld = safeNormalize(uAxis * (sinAlpha * std::cos(phi)) +
                                        vAxis * (sinAlpha * std::sin(phi)) + baseDir * cosAlpha,
                                    baseDir);
        }
        geomWeight = 1.0f / pSelect;
    } else {
        // Rectangular Area softbox light
        const float u = rng.nextFloat() - 0.5f;
        const float v = rng.nextFloat() - 0.5f;
        const glm::vec3 samplePos =
            light.position + light.axisU * (u * light.width) + light.axisV * (v * light.height);
        const glm::vec3 toLight = samplePos - scatterPos;
        const float distSq = glm::dot(toLight, toLight);
        if (distSq < 1e-10f || !std::isfinite(distSq)) {
            return glm::vec3{0.0f};
        }
        const float dist = std::sqrt(distSq);
        wiWorld = toLight / dist;

        const float cosLightRaw = glm::dot(light.emitNormal, -wiWorld);
        if (!light.doubleSided && cosLightRaw <= 1e-6f) {
            return glm::vec3{0.0f};
        }
        const float cosLight = light.doubleSided ? std::abs(cosLightRaw) : cosLightRaw;
        if (cosLight <= 1e-6f) {
            return glm::vec3{0.0f};
        }

        const float safeArea = std::max(light.area, light.width * light.height);
        if (safeArea <= 1e-8f || !std::isfinite(safeArea)) {
            return glm::vec3{0.0f};
        }

        const float sampleMaxCoord = maxAbsComponent(samplePos);
        const float endBias =
            kBaseRayBias * (std::isfinite(sampleMaxCoord) ? std::max(1.0f, sampleMaxCoord) : 1.0f);
        shadowMaxT = std::max(dist - 2.0f * endBias, 0.0f);
        volDist = dist;
        areaLightSolidAnglePdf = (distSq / (safeArea * cosLight)) * pSelect;
        if (areaLightSolidAnglePdf <= 1e-12f || !std::isfinite(areaLightSolidAnglePdf)) {
            return glm::vec3{0.0f};
        }
        geomWeight = 1.0f / areaLightSolidAnglePdf;
        isAreaLight = true;
    }

    const float phase = evalHenyeyGreenstein(glm::dot(inDir, wiWorld), ctx.volumeAnisotropy);
    if (phase <= 1e-9f || !std::isfinite(phase)) {
        return glm::vec3{0.0f};
    }

    const core::Ray shadowRay{scatterPos, wiWorld};
    float shadowTrans = 1.0f;
    if (config.enableShadows && shadowMaxT > kBiasedRayTMin) {
        const size_t excludeIdx = isAreaLight ? lightIndex : kInvalidLightIndex;
        shadowTrans =
            traceShadowTransmittance(snapshot, *ctx.areaLightIndices, shadowRay, kBiasedRayTMin,
                                     shadowMaxT, config.useBvh, excludeIdx, rayCount);
        if (shadowTrans <= 0.0f) {
            return glm::vec3{0.0f};
        }
    }

    if (light.type != scene::LightType::Directional || config.ptVolumeHeightFalloff > 1e-5f) {
        shadowTrans *= evalVolumeTransmittance(config, shadowRay, volDist, rng);
        if (shadowTrans <= 0.0f) {
            return glm::vec3{0.0f};
        }
    }

    float misW = 1.0f;
    if (isAreaLight && !isVolTerminal && config.enableShadows) {
        misW = misPowerHeuristic(areaLightSolidAnglePdf, phase);
    }

    const glm::vec3 contrib = lightRadiance * (phase * geomWeight * misW * shadowTrans);
    return isFiniteVec3(contrib) ? glm::max(contrib, glm::vec3{0.0f}) : glm::vec3{0.0f};
}

/// Evaluates Volumetric Next-Event Estimation with Henyey-Greenstein phase + Veach MIS for
/// emissive scene geometry at volume scatter vertex `scatterPos`.
[[nodiscard]] glm::vec3 evalVolumeEmissiveGeometryNee(const PathRenderContext& ctx,
                                                      const glm::vec3& scatterPos,
                                                      const glm::vec3& inDir, bool isVolTerminal,
                                                      Pcg32Rng& rng, uint64_t& rayCount) noexcept {
    constexpr float kMinEmissiveCosLight = 1e-4f;
    constexpr float kMinEmissiveDistSq = 1e-8f;
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;

    EmissivePointSample sample{};
    if (!sampleEmissiveEmitterPoint(snapshot, rng, sample)) {
        return glm::vec3{0.0f};
    }
    const EmissiveEmitter& emitter = *sample.emitter;
    const CompiledObject& emObj = *sample.obj;

    const glm::vec3 toLight = sample.pos - scatterPos;
    const float distSq = glm::dot(toLight, toLight);
    if (!(distSq > kMinEmissiveDistSq) || !std::isfinite(distSq)) {
        return glm::vec3{0.0f};
    }
    const float dist = std::sqrt(distSq);
    const glm::vec3 wiWorld = toLight / dist;

    glm::vec3 lightRadiance{0.0f};
    bool lightIsDielectric = false;
    if (!evalEmissiveSampleRadiance(snapshot, config, emObj, sample.uv, sample.hasUv, lightRadiance,
                                    lightIsDielectric)) {
        return glm::vec3{0.0f};
    }

    const float cosLightRaw = glm::dot(sample.outwardWorldN, -wiWorld);
    if (lightIsDielectric && cosLightRaw <= kMinEmissiveCosLight) {
        return glm::vec3{0.0f};
    }
    const float cosLight = lightIsDielectric ? cosLightRaw : std::abs(cosLightRaw);
    if (cosLight <= kMinEmissiveCosLight) {
        return glm::vec3{0.0f};
    }

    const float pA = evalEmissiveAreaPdf(emObj, emitter, sample.outwardWorldN);
    if (!(pA > 0.0f)) {
        return glm::vec3{0.0f};
    }
    const float pNee = (emitter.pmf * pA * distSq) / cosLight;
    if (!(pNee > 1e-12f) || !std::isfinite(pNee)) {
        return glm::vec3{0.0f};
    }

    const float phase = evalHenyeyGreenstein(glm::dot(inDir, wiWorld), ctx.volumeAnisotropy);
    if (phase <= 1e-9f || !std::isfinite(phase)) {
        return glm::vec3{0.0f};
    }

    float shadowTrans = 1.0f;
    if (config.enableShadows) {
        const glm::vec3 facingLightN =
            (cosLightRaw >= 0.0f) ? sample.outwardWorldN : -sample.outwardWorldN;
        const float sampleMaxCoord = maxAbsComponent(sample.pos);
        const float sampleBias =
            kBaseRayBias * (std::isfinite(sampleMaxCoord) ? std::max(1.0f, sampleMaxCoord) : 1.0f);
        const glm::vec3 shadowTarget = sample.pos + facingLightN * sampleBias;
        const glm::vec3 shadowDelta = shadowTarget - scatterPos;
        const float shadowDistSq = glm::dot(shadowDelta, shadowDelta);
        if (glm::dot(shadowDelta, wiWorld) > 0.0f &&
            shadowDistSq > kBiasedRayTMin * kBiasedRayTMin && std::isfinite(shadowDistSq)) {
            const float shadowDist = std::sqrt(shadowDistSq);
            const core::Ray shadowRay{scatterPos, shadowDelta / shadowDist};
            const float shadowMaxT = shadowDist * (1.0f - 1e-5f);
            if (shadowMaxT > kBiasedRayTMin) {
                shadowTrans = traceShadowTransmittance(snapshot, *ctx.areaLightIndices, shadowRay,
                                                       kBiasedRayTMin, shadowMaxT, config.useBvh,
                                                       kInvalidLightIndex, rayCount);
                if (shadowTrans <= 0.0f) {
                    return glm::vec3{0.0f};
                }
            }
        }
    }

    const core::Ray volRay{scatterPos, wiWorld};
    shadowTrans *= evalVolumeTransmittance(config, volRay, dist, rng);
    if (shadowTrans <= 0.0f) {
        return glm::vec3{0.0f};
    }

    float misW = 1.0f;
    if (!isVolTerminal && config.enableShadows) {
        misW = misPowerHeuristic(pNee, phase);
    }

    const glm::vec3 contrib = lightRadiance * ((phase / pNee) * misW * shadowTrans);
    return isFiniteVec3(contrib) ? glm::max(contrib, glm::vec3{0.0f}) : glm::vec3{0.0f};
}

/// Evaluates full Volumetric Next-Event Estimation (explicit lights, emissive geometry, and
/// importance-sampled HDRI environment) with Henyey-Greenstein phase + Veach MIS at `scatterPos`.
[[nodiscard]] glm::vec3 evalVolumeNextEventEstimation(const PathRenderContext& ctx,
                                                      const glm::vec3& scatterPos,
                                                      const glm::vec3& inDir, bool isVolTerminal,
                                                      Pcg32Rng& rng, uint64_t& rayCount) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const auto& areaLights = *ctx.areaLightIndices;
    glm::vec3 direct{0.0f};

    if (ctx.neeLightsActive) {
        const size_t lightCount = snapshot.compiledLights.size();
        if (lightCount <= kDirectLightLoopCutoff) {
            for (size_t i = 0; i < lightCount; ++i) {
                const glm::vec3 c = evalVolumeDirectLightSample(ctx, scatterPos, inDir, i, 1.0f,
                                                                isVolTerminal, rng, rayCount);
                if (isFiniteVec3(c)) {
                    direct += glm::max(c, glm::vec3{0.0f});
                }
            }
        } else {
            const size_t picked =
                std::min(static_cast<size_t>(rng.nextFloat() * static_cast<float>(lightCount)),
                         lightCount - 1u);
            const glm::vec3 c = evalVolumeDirectLightSample(
                ctx, scatterPos, inDir, picked, ctx.lightSelectPdf, isVolTerminal, rng, rayCount);
            if (isFiniteVec3(c)) {
                direct += glm::max(c, glm::vec3{0.0f});
            }
        }
    }

    if (ctx.neeEmissiveActive) {
        const glm::vec3 c =
            evalVolumeEmissiveGeometryNee(ctx, scatterPos, inDir, isVolTerminal, rng, rayCount);
        if (isFiniteVec3(c)) {
            direct += glm::max(c, glm::vec3{0.0f});
        }
    }

    if (ctx.neeHdriActive) {
        const glm::vec2 uEnv = rng.next2D();
        float envPdf = 0.0f;
        const glm::vec3 wiWorld = sampleHdriImportance(snapshot, config, uEnv.x, uEnv.y, envPdf);
        if (envPdf > 1e-8f) {
            const float phase =
                evalHenyeyGreenstein(glm::dot(inDir, wiWorld), ctx.volumeAnisotropy);
            if (phase > 1e-9f && std::isfinite(phase)) {
                const core::Ray shadowRay{scatterPos, wiWorld};
                float shadowTrans = 1.0f;
                if (config.enableShadows) {
                    shadowTrans =
                        traceShadowTransmittance(snapshot, areaLights, shadowRay, kBiasedRayTMin,
                                                 std::numeric_limits<float>::infinity(),
                                                 config.useBvh, kInvalidLightIndex, rayCount);
                }
                if (shadowTrans > 0.0f) {
                    shadowTrans *= evalVolumeTransmittance(config, shadowRay, kMaxVolumeDist, rng);
                }
                if (shadowTrans > 0.0f) {
                    const glm::vec3 envRad = sampleEnvironmentRadiance(snapshot, config, wiWorld);
                    const float wMis = (isVolTerminal || !config.enableShadows)
                                           ? 1.0f
                                           : misPowerHeuristic(envPdf, phase);
                    const glm::vec3 envContrib = envRad * ((phase / envPdf) * wMis * shadowTrans);
                    if (isFiniteVec3(envContrib)) {
                        direct += glm::max(envContrib, glm::vec3{0.0f});
                    }
                }
            }
        }
    }

    return direct;
}

/// Evaluates Jensen cone-filter caustic irradiance (Issue #80) via O(1) 3x3x3 spatial-hash
/// neighborhood gather around `hitPos`, rejecting mismatched receiver normals to prevent corner
/// light leaks and unbiasedly scaling capped buckets at sharp focal points.
[[nodiscard]] glm::vec3 evalCausticIrradiance(const CausticPhotonMap& map, const glm::vec3& hitPos,
                                              const glm::vec3& geomN) noexcept {
    if (!isFiniteVec3(hitPos) || !isFiniteVec3(geomN)) {
        return glm::vec3{0.0f};
    }

    const float R = map.gatherRadius;
    const float invR = 1.0f / R;
    const float rSq = R * R;
    constexpr float kConeFilter = 1.1f;
    constexpr float kInvConeNorm = 1.0f / ((1.0f - 2.0f / (3.0f * kConeFilter)) * core::kPi);
    constexpr uint32_t kMaxPhotonsPerCell = 128u;
    constexpr float kMaxGridCoord = 2.0e9f;

    const glm::vec3 gridPos = hitPos * invR;
    if (!isFiniteVec3(gridPos) || maxAbsComponent(gridPos) > kMaxGridCoord) {
        return glm::vec3{0.0f};
    }

    const int32_t cx = static_cast<int32_t>(std::floor(gridPos.x));
    const int32_t cy = static_cast<int32_t>(std::floor(gridPos.y));
    const int32_t cz = static_cast<int32_t>(std::floor(gridPos.z));
    const float invConeR = invR / kConeFilter;

    glm::vec3 irradiance{0.0f};
    for (int32_t dz = -1; dz <= 1; ++dz) {
        for (int32_t dy = -1; dy <= 1; ++dy) {
            for (int32_t dx = -1; dx <= 1; ++dx) {
                const uint32_t h =
                    CausticPhotonMap::hashCell(cx + dx, cy + dy, cz + dz, map.hashMask);
                const uint32_t start = map.cellOffsets[h];
                const uint32_t end = map.cellOffsets[h + 1u];
                if (end <= start) {
                    continue;
                }

                const uint32_t cellCount = end - start;
                const uint32_t scanCount = std::min(cellCount, kMaxPhotonsPerCell);
                const float bucketScale =
                    (cellCount > kMaxPhotonsPerCell)
                        ? (static_cast<float>(cellCount) / static_cast<float>(kMaxPhotonsPerCell))
                        : 1.0f;

                glm::vec3 cellIrr{0.0f};
                for (uint32_t i = 0u; i < scanCount; ++i) {
                    const CausticPhoton& ph = map.photons[start + i];
                    const glm::vec3 d =
                        hitPos - glm::vec3{ph.posAndPad[0], ph.posAndPad[1], ph.posAndPad[2]};
                    const float dSq = glm::dot(d, d);
                    if (!(dSq < rSq)) {
                        continue;
                    }
                    const glm::vec3 pN{ph.normalAndPad[0], ph.normalAndPad[1], ph.normalAndPad[2]};
                    if (!(glm::dot(pN, geomN) >= 0.7f)) {
                        continue;
                    }
                    const float w = 1.0f - std::sqrt(dSq) * invConeR;
                    cellIrr += glm::vec3{ph.fluxAndPad[0], ph.fluxAndPad[1], ph.fluxAndPad[2]} *
                               std::max(w, 0.0f);
                }
                irradiance += cellIrr * bucketScale;
            }
        }
    }

    return irradiance * (kInvConeNorm / rSq) * map.intensity;
}

// ============================================================================
// ReSTIR DI Direct-Lighting Reservoir Resampling (Issue #81)
// Unbiased RIS + Bitterli et al. (2021) Pairwise MIS Spatial Reuse
// ============================================================================

struct RestirSample {
    uint32_t lightIndex = 0u;
    uint32_t isEmissive = 0u;
    float uPart = 0.0f;
    float uSurf0 = 0.0f;
    float uSurf1 = 0.0f;
};

struct RestirReservoir {
    RestirSample sample{};
    float weightSum = 0.0f;
    float pHat = 0.0f;
    float W = 0.0f;
    uint32_t sampleCount = 0u;
};

struct RestirSurface {
    glm::vec3 position{0.0f};
    glm::vec3 geomN{0.0f, 1.0f, 0.0f};
    glm::vec3 shadingN{0.0f, 1.0f, 0.0f};
    glm::vec3 T{1.0f, 0.0f, 0.0f};
    glm::vec3 B{0.0f, 0.0f, 1.0f};
    glm::vec3 woLocal{0.0f, 0.0f, 1.0f};
    glm::vec3 directScale{1.0f};
    float hitT = 0.0f;
    float rayBias = kBaseRayBias;
    BsdfState bsdf{};
    bool valid = false;
};

struct RestirPrimaryCapture {
    RestirSurface* surface = nullptr;
    RestirReservoir* reservoir = nullptr;
};

/// Draws one unified many-light ReSTIR DI candidate from explicit `compiledLights` and/or
/// power-weighted `emissiveTable` with exact proposal probability `outProposalPdf`.
[[nodiscard]] bool sampleRestirCandidate(const SceneSnapshot& snapshot, Pcg32Rng& rng,
                                         RestirSample& outSample, float& outProposalPdf) noexcept {
    const bool hasExp = !snapshot.compiledLights.empty();
    const bool hasEm = snapshot.emissiveTable.valid();
    if (!hasExp && !hasEm) {
        outProposalPdf = 0.0f;
        return false;
    }

    const float pExpGroup = (hasExp && hasEm) ? 0.5f : (hasExp ? 1.0f : 0.0f);
    const float pEmGroup = (hasExp && hasEm) ? 0.5f : (hasEm ? 1.0f : 0.0f);

    if (hasExp && (!hasEm || rng.nextFloat() < pExpGroup)) {
        const uint32_t lightCount = static_cast<uint32_t>(snapshot.compiledLights.size());
        const uint32_t idx =
            std::min(static_cast<uint32_t>(rng.nextFloat() * static_cast<float>(lightCount)),
                     lightCount - 1u);
        outSample.lightIndex = idx;
        outSample.isEmissive = 0u;
        outSample.uPart = rng.nextFloat();
        outSample.uSurf0 = rng.nextFloat();
        outSample.uSurf1 = rng.nextFloat();
        outProposalPdf = pExpGroup / static_cast<float>(lightCount);
        return std::isfinite(outProposalPdf) && outProposalPdf > 0.0f;
    }

    const EmissiveTable& table = snapshot.emissiveTable;
    const uint32_t emitterCount = static_cast<uint32_t>(table.emitters.size());
    const float uPick = std::clamp(rng.nextFloat(), 0.0f, 0.99999994f);
    float unusedSub = 0.5f;
    const uint32_t emitterIdx = sampleCdfIndex(table.cdf.data(), emitterCount, uPick, unusedSub);
    if (emitterIdx >= emitterCount) {
        outProposalPdf = 0.0f;
        return false;
    }
    const EmissiveEmitter& emitter = table.emitters[emitterIdx];
    if (!(emitter.pmf > 0.0f) || !(emitter.invAreaOrScale > 0.0f) ||
        emitter.objectIndex >= snapshot.objects.size()) {
        outProposalPdf = 0.0f;
        return false;
    }

    outSample.lightIndex = emitterIdx;
    outSample.isEmissive = 1u;
    outSample.uPart = rng.nextFloat();
    outSample.uSurf0 = rng.nextFloat();
    outSample.uSurf1 = rng.nextFloat();
    outProposalPdf = pEmGroup * emitter.pmf;
    return std::isfinite(outProposalPdf) && outProposalPdf > 0.0f;
}

/// Evaluates the exact unshadowed direct-lighting integrand `f(wo, wi) * L_e * wiLocal.z *
/// geomFactor` for a unified ReSTIR DI candidate at surface `surf` and outputs its shadow ray.
[[nodiscard]] glm::vec3 evalRestirCandidateUnshadowed(
    const SceneSnapshot& snapshot, const RenderConfig& config, const RestirSurface& surf,
    const RestirSample& sample, glm::vec3& outShadowOrigin, glm::vec3& outShadowDir,
    float& outShadowMaxT, float& outVolDist, size_t& outExcludeAreaLightIdx) noexcept {
    outShadowOrigin = surf.position + surf.geomN * surf.rayBias;
    outShadowDir = glm::vec3{0.0f, 1.0f, 0.0f};
    outShadowMaxT = 0.0f;
    outVolDist = 0.0f;
    outExcludeAreaLightIdx = kInvalidLightIndex;

    if (!surf.valid || !surf.bsdf.valid || !surf.bsdf.hasNonDeltaLobe) {
        return glm::vec3{0.0f};
    }

    if (sample.isEmissive == 0u) {
        if (sample.lightIndex >= snapshot.compiledLights.size()) {
            return glm::vec3{0.0f};
        }
        const CompiledLight& light = snapshot.compiledLights[sample.lightIndex];
        const glm::vec3 lightRadiance = sanitizeNonNegVec3(light.radiance);
        if (std::max({lightRadiance.r, lightRadiance.g, lightRadiance.b}) <= 1e-9f) {
            return glm::vec3{0.0f};
        }

        glm::vec3 wiWorld{0.0f};
        float geomFactor = 0.0f;

        if (light.type == scene::LightType::Point) {
            glm::vec3 targetPos = light.position;
            if (light.radius > 1e-5f && std::isfinite(light.radius)) {
                const glm::vec3 toCenter = light.position - surf.position;
                const float centerDistSq = glm::dot(toCenter, toCenter);
                if (std::isfinite(centerDistSq) && centerDistSq > light.radius * light.radius) {
                    const glm::vec3 diskN = -toCenter / std::sqrt(centerDistSq);
                    const glm::vec3 dT = makeFallbackTangent(diskN);
                    const glm::vec3 dB = glm::cross(diskN, dT);
                    const glm::vec2 disk =
                        sampleConcentricDisk(glm::vec2{sample.uSurf0, sample.uSurf1}) *
                        light.radius;
                    targetPos = light.position + dT * disk.x + dB * disk.y;
                }
            }
            const glm::vec3 toLight = targetPos - surf.position;
            const float distSq = glm::dot(toLight, toLight);
            if (distSq < 1e-10f || !std::isfinite(distSq)) {
                return glm::vec3{0.0f};
            }
            const float dist = std::sqrt(distSq);
            wiWorld = toLight / dist;
            outShadowDir = wiWorld;
            outShadowMaxT = std::max(dist - 2.0f * surf.rayBias, 0.0f);
            outVolDist = dist;
            geomFactor = 1.0f / std::max(distSq, 1e-4f);
        } else if (light.type == scene::LightType::Directional) {
            const glm::vec3 baseDir = safeNormalize(light.dirToLight, glm::vec3{0.0f, 1.0f, 0.0f});
            wiWorld = baseDir;
            if (light.angularRadiusRad > 1e-5f && std::isfinite(light.angularRadiusRad)) {
                const float clampedHalfAngle =
                    std::clamp(light.angularRadiusRad, 0.0f, 0.49f * core::kPi);
                const float cosMax = std::cos(clampedHalfAngle);
                const float cosAlpha = 1.0f - sample.uSurf0 * (1.0f - cosMax);
                const float sinAlpha = std::sqrt(std::max(0.0f, 1.0f - cosAlpha * cosAlpha));
                const float phi = core::kTwoPi * sample.uSurf1;
                const glm::vec3 uAxis = makeFallbackTangent(baseDir);
                const glm::vec3 vAxis = glm::cross(baseDir, uAxis);
                wiWorld = safeNormalize(uAxis * (sinAlpha * std::cos(phi)) +
                                            vAxis * (sinAlpha * std::sin(phi)) + baseDir * cosAlpha,
                                        baseDir);
            }
            outShadowDir = wiWorld;
            outShadowMaxT = std::numeric_limits<float>::infinity();
            outVolDist = (config.ptVolumeHeightFalloff > 1e-5f) ? kMaxVolumeDist : 0.0f;
            geomFactor = 1.0f;
        } else {
            // Rectangular Area softbox light
            const float u = sample.uSurf0 - 0.5f;
            const float v = sample.uSurf1 - 0.5f;
            const glm::vec3 samplePos =
                light.position + light.axisU * (u * light.width) + light.axisV * (v * light.height);
            const glm::vec3 toLight = samplePos - surf.position;
            const float distSq = glm::dot(toLight, toLight);
            if (distSq < 1e-10f || !std::isfinite(distSq)) {
                return glm::vec3{0.0f};
            }
            const float dist = std::sqrt(distSq);
            wiWorld = toLight / dist;

            const float cosLightRaw = glm::dot(light.emitNormal, -wiWorld);
            if (!light.doubleSided && cosLightRaw <= 1e-6f) {
                return glm::vec3{0.0f};
            }
            const float cosLight = light.doubleSided ? std::abs(cosLightRaw) : cosLightRaw;
            if (cosLight <= 1e-6f) {
                return glm::vec3{0.0f};
            }

            const float safeArea = std::max(light.area, light.width * light.height);
            if (safeArea <= 1e-8f || !std::isfinite(safeArea)) {
                return glm::vec3{0.0f};
            }

            outShadowDir = wiWorld;
            outShadowMaxT = std::max(dist - 2.0f * surf.rayBias, 0.0f);
            outVolDist = dist;
            outExcludeAreaLightIdx = static_cast<size_t>(sample.lightIndex);
            geomFactor = (safeArea * cosLight) / distSq;
            if (!(geomFactor > 0.0f) || !std::isfinite(geomFactor)) {
                return glm::vec3{0.0f};
            }
        }

        if (glm::dot(wiWorld, surf.geomN) <= 1e-6f) {
            return glm::vec3{0.0f};
        }
        const glm::vec3 wiLocal{glm::dot(wiWorld, surf.T), glm::dot(wiWorld, surf.B),
                                glm::dot(wiWorld, surf.shadingN)};
        if (wiLocal.z <= 1e-6f) {
            return glm::vec3{0.0f};
        }

        const glm::vec3 f = evalBsdf(surf.bsdf, surf.woLocal, wiLocal);
        if (std::max({f.r, f.g, f.b}) <= 1e-8f) {
            return glm::vec3{0.0f};
        }

        const glm::vec3 contrib = f * lightRadiance * (wiLocal.z * geomFactor);
        return isFiniteVec3(contrib) ? glm::max(contrib, glm::vec3{0.0f}) : glm::vec3{0.0f};
    }

    // Emissive geometry emitter from `snapshot.emissiveTable`
    constexpr float kMinEmissiveCosLight = 1e-4f;
    constexpr float kMinEmissiveDistSq = 1e-8f;

    EmissivePointSample emSample{};
    if (!evalEmissiveEmitterPoint(snapshot, sample.lightIndex, sample.uPart, sample.uSurf0,
                                  sample.uSurf1, emSample)) {
        return glm::vec3{0.0f};
    }
    const EmissiveEmitter& emitter = *emSample.emitter;
    const CompiledObject& emObj = *emSample.obj;

    const glm::vec3 toLight = emSample.pos - surf.position;
    const float distSq = glm::dot(toLight, toLight);
    if (!(distSq > kMinEmissiveDistSq) || !std::isfinite(distSq)) {
        return glm::vec3{0.0f};
    }
    const float dist = std::sqrt(distSq);
    const glm::vec3 wiWorld = toLight / dist;

    if (glm::dot(wiWorld, surf.geomN) <= 1e-6f) {
        return glm::vec3{0.0f};
    }
    const glm::vec3 wiLocal{glm::dot(wiWorld, surf.T), glm::dot(wiWorld, surf.B),
                            glm::dot(wiWorld, surf.shadingN)};
    if (wiLocal.z <= 1e-6f) {
        return glm::vec3{0.0f};
    }

    glm::vec3 lightRadiance{0.0f};
    bool lightIsDielectric = false;
    if (!evalEmissiveSampleRadiance(snapshot, config, emObj, emSample.uv, emSample.hasUv,
                                    lightRadiance, lightIsDielectric)) {
        return glm::vec3{0.0f};
    }

    const float cosLightRaw = glm::dot(emSample.outwardWorldN, -wiWorld);
    if (lightIsDielectric && cosLightRaw <= kMinEmissiveCosLight) {
        return glm::vec3{0.0f};
    }
    const float cosLight = lightIsDielectric ? cosLightRaw : std::abs(cosLightRaw);
    if (cosLight <= kMinEmissiveCosLight) {
        return glm::vec3{0.0f};
    }

    const float pA = evalEmissiveAreaPdf(emObj, emitter, emSample.outwardWorldN);
    if (!(pA > 0.0f)) {
        return glm::vec3{0.0f};
    }
    const float geomFactor = cosLight / (pA * distSq);
    if (!(geomFactor > 0.0f) || !std::isfinite(geomFactor)) {
        return glm::vec3{0.0f};
    }

    const glm::vec3 f = evalBsdf(surf.bsdf, surf.woLocal, wiLocal);
    if (std::max({f.r, f.g, f.b}) <= 1e-8f) {
        return glm::vec3{0.0f};
    }

    // Exact PBRT-style SpawnRayTo endpoint-biased shadow segment for emissive geometry.
    const glm::vec3 facingLightN =
        (cosLightRaw >= 0.0f) ? emSample.outwardWorldN : -emSample.outwardWorldN;
    const float sampleMaxCoord = maxAbsComponent(emSample.pos);
    const float sampleBias =
        kBaseRayBias * (std::isfinite(sampleMaxCoord) ? std::max(1.0f, sampleMaxCoord) : 1.0f);
    const glm::vec3 shadowOrigin = surf.position + surf.geomN * surf.rayBias;
    const glm::vec3 shadowTarget = emSample.pos + facingLightN * sampleBias;
    const glm::vec3 shadowDelta = shadowTarget - shadowOrigin;
    const float shadowDistSq = glm::dot(shadowDelta, shadowDelta);
    outShadowOrigin = shadowOrigin;
    if (glm::dot(shadowDelta, wiWorld) > 0.0f && shadowDistSq > kBiasedRayTMin * kBiasedRayTMin &&
        std::isfinite(shadowDistSq)) {
        const float shadowDist = std::sqrt(shadowDistSq);
        outShadowDir = shadowDelta / shadowDist;
        outShadowMaxT = shadowDist * (1.0f - 1e-5f);
    } else {
        outShadowDir = wiWorld;
        outShadowMaxT = 0.0f;
    }
    outVolDist = dist;
    outExcludeAreaLightIdx = kInvalidLightIndex;

    const glm::vec3 contrib = f * lightRadiance * (wiLocal.z * geomFactor);
    return isFiniteVec3(contrib) ? glm::max(contrib, glm::vec3{0.0f}) : glm::vec3{0.0f};
}

/// Runs `M = ctx.restirCandidates` initial RIS candidates using Weighted Reservoir Sampling and
/// validates the winning sample with 1 visibility ray.
[[nodiscard]] RestirReservoir runRestirInitialRis(const PathRenderContext& ctx,
                                                  const RestirSurface& surf,
                                                  bool applyVolumetricTrans, Pcg32Rng& rng,
                                                  uint64_t& rayCount, glm::vec3& outChosenContrib,
                                                  float& outShadowTrans) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;

    RestirReservoir res{};
    glm::vec3 chosenContrib{0.0f};
    glm::vec3 chosenShadowOrigin{0.0f};
    glm::vec3 chosenShadowDir{0.0f, 1.0f, 0.0f};
    float chosenShadowMaxT = 0.0f;
    float chosenVolDist = 0.0f;
    size_t chosenExcludeAreaLightIdx = kInvalidLightIndex;

    for (uint32_t m = 0u; m < ctx.restirCandidates; ++m) {
        RestirSample cand{};
        float proposalPdf = 0.0f;
        res.sampleCount += 1u;
        if (!sampleRestirCandidate(snapshot, rng, cand, proposalPdf) || !(proposalPdf > 1e-12f) ||
            !std::isfinite(proposalPdf)) {
            continue;
        }

        glm::vec3 shOrigin{0.0f};
        glm::vec3 shDir{0.0f, 1.0f, 0.0f};
        float shMaxT = 0.0f;
        float volDist = 0.0f;
        size_t excludeIdx = kInvalidLightIndex;
        const glm::vec3 contrib = evalRestirCandidateUnshadowed(
            snapshot, config, surf, cand, shOrigin, shDir, shMaxT, volDist, excludeIdx);
        const float pHat = std::max(0.0f, rec709Luminance(contrib));
        const float w = (pHat > 0.0f && std::isfinite(pHat)) ? (pHat / proposalPdf) : 0.0f;

        if (w > 0.0f && std::isfinite(w)) {
            res.weightSum += w;
            if (res.pHat <= 0.0f || rng.nextFloat() * res.weightSum < w) {
                res.sample = cand;
                res.pHat = pHat;
                chosenContrib = contrib;
                chosenShadowOrigin = shOrigin;
                chosenShadowDir = shDir;
                chosenShadowMaxT = shMaxT;
                chosenVolDist = volDist;
                chosenExcludeAreaLightIdx = excludeIdx;
            }
        }
    }

    outChosenContrib = glm::vec3{0.0f};
    outShadowTrans = 0.0f;

    if (res.sampleCount > 0u && res.pHat > 0.0f && res.weightSum > 0.0f &&
        std::isfinite(res.weightSum)) {
        float shadowTrans = 1.0f;
        if (config.enableShadows && chosenShadowMaxT > kBiasedRayTMin) {
            const core::Ray shadowRay{chosenShadowOrigin, chosenShadowDir};
            shadowTrans = traceShadowTransmittance(snapshot, *ctx.areaLightIndices, shadowRay,
                                                   kBiasedRayTMin, chosenShadowMaxT, config.useBvh,
                                                   chosenExcludeAreaLightIdx, rayCount);
        }
        if (applyVolumetricTrans && shadowTrans > 0.0f && ctx.volumetricActive &&
            chosenVolDist > 1e-6f) {
            const core::Ray volRay{chosenShadowOrigin, chosenShadowDir};
            shadowTrans *= evalVolumeTransmittance(config, volRay, chosenVolDist, rng);
        }

        if (shadowTrans <= 0.0f || !std::isfinite(shadowTrans)) {
            res.W = 0.0f;
            res.pHat = 0.0f;
            res.weightSum = 0.0f;
        } else {
            const float W = res.weightSum / (static_cast<float>(res.sampleCount) * res.pHat);
            if (std::isfinite(W) && W > 0.0f) {
                res.W = W;
                outChosenContrib = chosenContrib;
                outShadowTrans = shadowTrans;
            } else {
                res.W = 0.0f;
                res.pHat = 0.0f;
                res.weightSum = 0.0f;
            }
        }
    } else {
        res.W = 0.0f;
        res.pHat = 0.0f;
        res.weightSum = 0.0f;
    }

    return res;
}

/// Executes one unbiased Bitterli et al. (2021) Pairwise MIS spatial reservoir reuse step at pixel
/// `(px, py)` sampling `k = 5` neighbors in a 12 px disk with depth (<= 10%) & normal (>= 0.85)
/// rejection and visibility-consistent pairwise MIS weights.
[[nodiscard]] RestirReservoir
runRestirSpatialReusePixel(const PathRenderContext& ctx, const std::vector<RestirSurface>& surfaces,
                           const std::vector<RestirReservoir>& srcReservoirs, uint32_t px,
                           uint32_t py, uint32_t width, uint32_t height, Pcg32Rng& spatialRng,
                           uint64_t& rayCount) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const size_t fbIdx = static_cast<size_t>(py) * static_cast<size_t>(width) + px;
    const RestirSurface& cSurf = surfaces[fbIdx];
    const RestirReservoir& cRes = srcReservoirs[fbIdx];

    if (!cSurf.valid) {
        return RestirReservoir{};
    }

    const uint32_t maxSampleCount = kRestirSampleCountCapFactor * ctx.restirCandidates;
    const uint32_t M_c = std::min(cRes.sampleCount, maxSampleCount);
    if (M_c == 0u) {
        return RestirReservoir{};
    }

    std::array<size_t, kRestirSpatialNeighbors> validNeighbors{};
    uint32_t validCount = 0u;

    for (uint32_t i = 0u; i < kRestirSpatialNeighbors; ++i) {
        const glm::vec2 disk = sampleConcentricDisk(spatialRng.next2D()) * kRestirSpatialRadiusPx;
        const int32_t nx = static_cast<int32_t>(px) + static_cast<int32_t>(std::lround(disk.x));
        const int32_t ny = static_cast<int32_t>(py) + static_cast<int32_t>(std::lround(disk.y));
        if (nx < 0 || ny < 0 || nx >= static_cast<int32_t>(width) ||
            ny >= static_cast<int32_t>(height)) {
            continue;
        }
        const uint32_t ux = static_cast<uint32_t>(nx);
        const uint32_t uy = static_cast<uint32_t>(ny);
        if (ux == px && uy == py) {
            continue;
        }

        const size_t nIdx = static_cast<size_t>(uy) * static_cast<size_t>(width) + ux;
        bool duplicate = false;
        for (uint32_t j = 0u; j < validCount; ++j) {
            if (validNeighbors[j] == nIdx) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            continue;
        }

        const RestirSurface& nSurf = surfaces[nIdx];
        if (!nSurf.valid || srcReservoirs[nIdx].sampleCount == 0u) {
            continue;
        }
        if (std::abs(nSurf.hitT - cSurf.hitT) > kRestirDepthThreshold * cSurf.hitT) {
            continue;
        }
        if (glm::dot(nSurf.shadingN, cSurf.shadingN) < kRestirNormalDotMin) {
            continue;
        }

        validNeighbors[validCount++] = nIdx;
    }

    if (validCount == 0u) {
        RestirReservoir passthrough = cRes;
        passthrough.sampleCount = M_c;
        return passthrough;
    }

    const double invK = 1.0 / static_cast<double>(validCount);
    const double mCd = static_cast<double>(M_c);

    RestirReservoir outRes{};
    uint64_t totalM = M_c;

    // 1. Stream valid neighbor reservoirs `Y_i` with Pairwise MIS weights `m_i`.
    for (uint32_t j = 0u; j < validCount; ++j) {
        const size_t nIdx = validNeighbors[j];
        const RestirReservoir& nRes = srcReservoirs[nIdx];
        const uint32_t M_i = std::min(nRes.sampleCount, maxSampleCount);
        totalM += M_i;

        if (!(nRes.W > 0.0f) || !(nRes.pHat > 0.0f) || M_i == 0u) {
            continue;
        }

        glm::vec3 shOrigin{0.0f};
        glm::vec3 shDir{0.0f, 1.0f, 0.0f};
        float shMaxT = 0.0f;
        float volDist = 0.0f;
        size_t excludeIdx = kInvalidLightIndex;
        const glm::vec3 contribC = evalRestirCandidateUnshadowed(
            snapshot, config, cSurf, nRes.sample, shOrigin, shDir, shMaxT, volDist, excludeIdx);
        const float pHatC_Yi = std::max(0.0f, rec709Luminance(contribC));
        if (!(pHatC_Yi > 0.0f) || !std::isfinite(pHatC_Yi)) {
            continue;
        }

        float visC = 1.0f;
        if (config.enableShadows && shMaxT > kBiasedRayTMin) {
            const core::Ray shadowRay{shOrigin, shDir};
            visC =
                traceShadowTransmittance(snapshot, *ctx.areaLightIndices, shadowRay, kBiasedRayTMin,
                                         shMaxT, config.useBvh, excludeIdx, rayCount);
        }
        if (!(visC > 0.0f)) {
            continue;
        }

        const double num = static_cast<double>(M_i) * static_cast<double>(nRes.pHat);
        const double denom = mCd * static_cast<double>(pHatC_Yi) + num;
        if (!(denom > 0.0) || !std::isfinite(denom)) {
            continue;
        }
        const float m_i = static_cast<float>(invK * (num / denom));
        const float w_i = m_i * pHatC_Yi * nRes.W;
        if (w_i > 0.0f && std::isfinite(w_i)) {
            outRes.weightSum += w_i;
            if (outRes.pHat <= 0.0f || spatialRng.nextFloat() * outRes.weightSum < w_i) {
                outRes.sample = nRes.sample;
                outRes.pHat = pHatC_Yi;
            }
        }
    }

    // 2. Stream center pixel's canonical reservoir `Y_c` with exact visibility-consistent `m_c`.
    if (cRes.W > 0.0f && cRes.pHat > 0.0f) {
        double m_c = 0.0;
        const double cNum = mCd * static_cast<double>(cRes.pHat);
        for (uint32_t j = 0u; j < validCount; ++j) {
            const size_t nIdx = validNeighbors[j];
            const RestirSurface& nSurf = surfaces[nIdx];
            const uint32_t M_i = std::min(srcReservoirs[nIdx].sampleCount, maxSampleCount);

            glm::vec3 nShOrigin{0.0f};
            glm::vec3 nShDir{0.0f, 1.0f, 0.0f};
            float nShMaxT = 0.0f;
            float nVolDist = 0.0f;
            size_t nExcludeIdx = kInvalidLightIndex;
            const glm::vec3 contribN =
                evalRestirCandidateUnshadowed(snapshot, config, nSurf, cRes.sample, nShOrigin,
                                              nShDir, nShMaxT, nVolDist, nExcludeIdx);
            float pHatN_Yc = std::max(0.0f, rec709Luminance(contribN));
            if (pHatN_Yc > 0.0f && std::isfinite(pHatN_Yc)) {
                if (config.enableShadows && nShMaxT > kBiasedRayTMin) {
                    const core::Ray nShadowRay{nShOrigin, nShDir};
                    const float visN = traceShadowTransmittance(
                        snapshot, *ctx.areaLightIndices, nShadowRay, kBiasedRayTMin, nShMaxT,
                        config.useBvh, nExcludeIdx, rayCount);
                    if (!(visN > 0.0f)) {
                        pHatN_Yc = 0.0f;
                    }
                }
            } else {
                pHatN_Yc = 0.0f;
            }

            const double denom = cNum + static_cast<double>(M_i) * static_cast<double>(pHatN_Yc);
            m_c += (denom > 0.0 && std::isfinite(denom)) ? (invK * (cNum / denom)) : invK;
        }

        const float w_c = static_cast<float>(m_c) * cRes.pHat * cRes.W;
        if (w_c > 0.0f && std::isfinite(w_c)) {
            outRes.weightSum += w_c;
            if (outRes.pHat <= 0.0f || spatialRng.nextFloat() * outRes.weightSum < w_c) {
                outRes.sample = cRes.sample;
                outRes.pHat = cRes.pHat;
            }
        }
    }

    outRes.sampleCount =
        static_cast<uint32_t>(std::min<uint64_t>(totalM, static_cast<uint64_t>(maxSampleCount)));

    if (outRes.pHat > 0.0f && outRes.weightSum > 0.0f && std::isfinite(outRes.weightSum)) {
        const float W = outRes.weightSum / outRes.pHat;
        if (std::isfinite(W) && W > 0.0f) {
            outRes.W = W;
        } else {
            outRes.W = 0.0f;
            outRes.pHat = 0.0f;
            outRes.weightSum = 0.0f;
        }
    } else {
        outRes.W = 0.0f;
        outRes.pHat = 0.0f;
        outRes.weightSum = 0.0f;
    }

    return outRes;
}

/// Traces a single Monte Carlo path starting from `primaryRay` and returns linear HDR radiance.
[[nodiscard]] glm::vec3 tracePath(const PathRenderContext& ctx, const core::Ray& primaryRay,
                                  Pcg32Rng& rng, uint64_t& rayCount,
                                  PrimaryAov* outPrimaryAov = nullptr,
                                  RestirPrimaryCapture* outRestir = nullptr) noexcept {
    if (outPrimaryAov != nullptr) {
        *outPrimaryAov = PrimaryAov{};
    }
    if (outRestir != nullptr) {
        if (outRestir->surface != nullptr) {
            *outRestir->surface = RestirSurface{};
        }
        if (outRestir->reservoir != nullptr) {
            *outRestir->reservoir = RestirReservoir{};
        }
    }
    bool aovCaptured = (outPrimaryAov == nullptr);

    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const SkyLut& skyLut = *ctx.skyLut;
    const auto& areaLights = *ctx.areaLightIndices;

    core::Ray ray = primaryRay;
    glm::vec3 radiance{0.0f};
    glm::vec3 throughput{1.0f};
    bool prevWasDelta = true;
    bool prevWasRestir = false;
    bool seenDiffuse = false;
    float prevBsdfPdf = 0.0f;
    // Path-space roughness regularization (Filter Glossy, Kaplanyan & Dachsbacher 2013):
    // floors indirect GGX roughness strictly after diffuse/rough bounces (`alpha > 0.15f`) to
    // eliminate SDS fireflies while keeping mirrors, clearcoat, and glass reflections sharp.
    float pathMinRoughness = 0.0f;
    bool hitPrimaryFog = false;
    float primaryHitT = 0.0f;

    // Unified nested dielectric medium priority stack & chromatic dispersion state (Issue #77).
    std::array<DielectricMedium, kMaxMediumStack> mediumStack{};
    int mediumDepth = 0;
    float heroLambdaNm = 0.0f;
    uint32_t volumeBounces = 0u;

    auto applySigmaAAbsorption = [&](const glm::vec3& sigmaA, float travelT) noexcept {
        if (std::max({sigmaA.r, sigmaA.g, sigmaA.b}) > 0.0f && std::isfinite(travelT) &&
            travelT > 0.0f) {
            throughput *= glm::exp(-sigmaA * travelT);
        }
    };

    auto addRadiance = [&](const glm::vec3& contrib, uint32_t bounceIdx) noexcept {
        if (!isFiniteVec3(contrib)) {
            return;
        }
        const glm::vec3 nonNeg = glm::max(contrib, glm::vec3{0.0f});
        if (bounceIdx > 0u && ctx.fireflyClamp > 0.0f) {
            radiance += clampLuminance(nonNeg, ctx.fireflyClamp);
        } else {
            radiance += nonNeg;
        }
    };

    for (uint32_t bounce = 0u; bounce <= ctx.maxBounces; ++bounce) {
        const glm::vec3 bounceStartOrigin = ray.origin;
        SceneHit hit{};
        AreaLightHit lightHit{};
        float accumT = 0.0f;
        bool hitAreaLight = false;
        bool pathTerminated = false;
        uint32_t alphaPassThroughs = 0u;
        uint32_t falseBoundaryPassThroughs = 0u;

        for (;;) {
            const float stepTMin =
                (bounce == 0u && alphaPassThroughs == 0u && falseBoundaryPassThroughs == 0u)
                    ? kBaseRayBias
                    : kBiasedRayTMin;
            hit = traceClosest(snapshot, ray, stepTMin, std::numeric_limits<float>::infinity(),
                               config.useBvh, rayCount);

            // Test direct intersection against rectangular Area lights closer than scene geometry.
            if (!areaLights.empty()) {
                const float maxLightT = hit.hit ? hit.t : std::numeric_limits<float>::infinity();
                lightHit = intersectAreaLights(snapshot, areaLights, ray, stepTMin, maxLightT);
                if (lightHit.hit && lightHit.light != nullptr) {
                    hitAreaLight = true;
                    break;
                }
            }

            if (!hit.hit || hit.object == nullptr) {
                break;
            }

            const scene::Material& hitMat = hit.object->material;
            if (snapshot.hasAlphaObjects && hitMat.alphaMode != scene::AlphaMode::Opaque) {
                const float effAlpha =
                    evalSurfaceAlpha(snapshot, *hit.object, hit.texCoord, hit.hasTexCoord);
                bool passThrough = false;
                if (hitMat.alphaMode == scene::AlphaMode::Mask) {
                    const float cutoff = std::isfinite(hitMat.alphaCutoff)
                                             ? std::clamp(hitMat.alphaCutoff, 0.0f, 1.0f)
                                             : 0.5f;
                    passThrough = (effAlpha < cutoff);
                } else if (hitMat.alphaMode == scene::AlphaMode::Blend) {
                    passThrough =
                        (effAlpha <= 0.0f) || (effAlpha < 1.0f && rng.nextFloat() >= effAlpha);
                }

                if (passThrough) {
                    if (alphaPassThroughs >= kMaxAlphaPassThroughs) {
                        hit = SceneHit{};
                        break;
                    }

                    const float passHitMaxCoord = maxAbsComponent(hit.position);
                    const float passBias =
                        kBaseRayBias *
                        (std::isfinite(passHitMaxCoord) ? std::max(1.0f, passHitMaxCoord) : 1.0f);
                    const float forwardAdvance =
                        std::max(0.0f, -glm::dot(hit.geometricNormal, ray.dir)) * passBias;
                    accumT += hit.t + forwardAdvance;
                    ray.origin = hit.position - hit.geometricNormal * passBias;
                    ++alphaPassThroughs;
                    continue;
                }
            }

            // Nested dielectric false-boundary overlap check (Issue #77):
            // lower-priority boundaries inside a higher-priority medium update the stack and
            // pass straight through without consuming a scatter bounce.
            if (mediumDepth > 0 && config.enableRefractions) {
                const float hitEffTrans = std::isfinite(hitMat.transmission)
                                              ? std::clamp(hitMat.transmission, 0.0f, 1.0f)
                                              : 0.0f;
                if (hitEffTrans > 1e-4f) {
                    float hitMetallic = std::isfinite(hitMat.metallic)
                                            ? std::clamp(hitMat.metallic, 0.0f, 1.0f)
                                            : 0.0f;
                    if (hit.hasTexCoord && hit.object->metallicRoughnessTexIndex >= 0 &&
                        static_cast<size_t>(hit.object->metallicRoughnessTexIndex) <
                            snapshot.textures.size()) {
                        const glm::vec4 mr = snapshot
                                                 .textures[static_cast<size_t>(
                                                     hit.object->metallicRoughnessTexIndex)]
                                                 ->sampleBilinear(hit.texCoord);
                        if (std::isfinite(mr.b)) {
                            hitMetallic = std::clamp(hitMetallic * mr.b, 0.0f, 1.0f);
                        }
                    }

                    if (((1.0f - hitMetallic) * hitEffTrans) > 1e-4f) {
                        const int32_t hitPriority = std::clamp(hitMat.mediumPriority, -100, 100);
                        bool isFalseBoundary = false;
                        if (hit.frontFace) {
                            const DielectricMedium activeMed =
                                getActiveMedium(mediumStack, mediumDepth);
                            if (hitPriority < activeMed.priority) {
                                const DielectricMedium hitMed{
                                    hit.objectIndex,
                                    std::isfinite(hitMat.ior) ? std::max(hitMat.ior, 1.0001f)
                                                              : 1.5f,
                                    std::isfinite(hitMat.dispersion)
                                        ? std::clamp(hitMat.dispersion, 0.0f, 5.0f)
                                        : 0.0f,
                                    computeMediumSigmaA(hitMat),
                                    hitPriority,
                                };
                                pushMedium(mediumStack, mediumDepth, hitMed);
                                isFalseBoundary = true;
                            }
                        } else {
                            const DielectricMedium nextMed =
                                getActiveMediumExcluding(mediumStack, mediumDepth, hit.objectIndex);
                            if (hitPriority < nextMed.priority) {
                                popMediumByObject(mediumStack, mediumDepth, hit.objectIndex);
                                isFalseBoundary = true;
                            }
                        }

                        if (isFalseBoundary) {
                            if (falseBoundaryPassThroughs >= kMaxFalseBoundaryPassThroughs) {
                                pathTerminated = true;
                                break;
                            }

                            const float passHitMaxCoord = maxAbsComponent(hit.position);
                            const float passBias =
                                kBaseRayBias * (std::isfinite(passHitMaxCoord)
                                                    ? std::max(1.0f, passHitMaxCoord)
                                                    : 1.0f);
                            const float forwardAdvance =
                                std::max(0.0f, -glm::dot(hit.geometricNormal, ray.dir)) * passBias;
                            accumT += hit.t + forwardAdvance;
                            ray.origin = hit.position - hit.geometricNormal * passBias;
                            ++falseBoundaryPassThroughs;
                            continue;
                        }
                    }
                }
            }

            break;
        }

        if (pathTerminated) {
            break;
        }

        // Unbiased Participating Media: Woodcock Delta Tracking + Multi-Scattering Volumetric NEE
        // (Issue #79). Active only while traveling through the world medium outside glass.
        if (ctx.volumetricActive && mediumDepth == 0) {
            const float segT = hitAreaLight ? (accumT + lightHit.t)
                                            : (hit.hit ? (accumT + hit.t) : kMaxVolumeDist);
            const float maxTrackT = std::min(std::max(segT, 0.0f), kMaxVolumeDist);
            const float sigmaMaj = config.fogDensity;

            bool scattered = false;
            float tScatter = 0.0f;
            if (maxTrackT > kBiasedRayTMin) {
                if (ctx.volumeHomogeneous) {
                    const float tSample =
                        -std::log(std::max(1.0f - rng.nextFloat(), 1e-7f)) / sigmaMaj;
                    if (std::isfinite(tSample) && tSample < maxTrackT) {
                        scattered = true;
                        tScatter = tSample;
                    }
                } else {
                    const float invMaj = 1.0f / sigmaMaj;
                    float t = 0.0f;
                    for (uint32_t step = 0u; step < kMaxDeltaTrackingSteps; ++step) {
                        t += -std::log(std::max(1.0f - rng.nextFloat(), 1e-7f)) * invMaj;
                        if (!std::isfinite(t) || t >= maxTrackT) {
                            break;
                        }
                        if (rng.nextFloat() * sigmaMaj <
                            evalVolumeSigmaT(config, bounceStartOrigin + ray.dir * t)) {
                            scattered = true;
                            tScatter = t;
                            break;
                        }
                    }
                }
            }

            if (scattered) {
                const glm::vec3 scatterPos = bounceStartOrigin + ray.dir * tScatter;
                if (!aovCaptured) {
                    outPrimaryAov->albedo = sanitizeClamp01(ctx.volumeScatterAlbedo);
                    outPrimaryAov->normal = -ray.dir;
                    aovCaptured = true;
                }

                throughput *= ctx.volumeScatterAlbedo;
                if (!isFiniteVec3(throughput) ||
                    std::max({throughput.r, throughput.g, throughput.b}) <= 1e-9f) {
                    break;
                }

                const bool isVolTerminal =
                    (bounce >= ctx.maxBounces) || (volumeBounces + 1u >= ctx.maxVolumeBounces);

                if (config.enableNextEventEstimation) {
                    const glm::vec3 volDirect = evalVolumeNextEventEstimation(
                        ctx, scatterPos, ray.dir, isVolTerminal, rng, rayCount);
                    addRadiance(throughput * volDirect, bounce);
                }

                if (isVolTerminal) {
                    break;
                }

                const glm::vec3 nextDir = sampleHenyeyGreenstein(ray.dir, ctx.volumeAnisotropy,
                                                                 rng.nextFloat(), rng.nextFloat());
                prevBsdfPdf =
                    evalHenyeyGreenstein(glm::dot(ray.dir, nextDir), ctx.volumeAnisotropy);
                prevWasDelta = false;
                prevWasRestir = false;
                ray = core::Ray{scatterPos, nextDir};
                ++volumeBounces;

                if (bounce >= ctx.rrDepth) {
                    const float maxComp = std::max({throughput.r, throughput.g, throughput.b});
                    if (maxComp <= 1e-6f) {
                        break;
                    }
                    const float pSurvive = std::clamp(maxComp, 0.05f, 0.95f);
                    if (rng.nextFloat() >= pSurvive) {
                        break;
                    }
                    throughput /= pSurvive;
                }

                continue;
            }
        }

        if (hitAreaLight) {
            const float totalT = accumT + lightHit.t;
            if (mediumDepth > 0) {
                const DielectricMedium activeMed = getActiveMedium(mediumStack, mediumDepth);
                applySigmaAAbsorption(activeMed.sigmaA, totalT);
            }
            if (bounce == 0u) {
                hitPrimaryFog = true;
                primaryHitT = totalT;
            }
            if (!aovCaptured) {
                const glm::vec3 facingEmitNormal =
                    (glm::dot(lightHit.light->emitNormal, ray.dir) < 0.0f)
                        ? lightHit.light->emitNormal
                        : -lightHit.light->emitNormal;
                outPrimaryAov->albedo = sanitizeClamp01(lightHit.light->radiance);
                outPrimaryAov->normal = facingEmitNormal;
                aovCaptured = true;
            }
            if (!(ctx.causticsActive && seenDiffuse && prevWasDelta)) {
                float misW = 1.0f;
                if (bounce == 1u && prevWasRestir && !prevWasDelta && ctx.neeLightsActive) {
                    misW = 0.0f;
                } else if (bounce > 0u && !prevWasDelta && ctx.neeLightsActive) {
                    if (!config.enableShadows) {
                        misW = 0.0f;
                    } else {
                        const float safeArea = std::max(
                            lightHit.light->area, lightHit.light->width * lightHit.light->height);
                        const float pLight =
                            (totalT * totalT) / std::max(safeArea * lightHit.cosLight, 1e-8f);
                        const float pNee = pLight * ctx.lightSelectPdf;
                        misW = misPowerHeuristic(prevBsdfPdf, pNee);
                    }
                }
                const glm::vec3 safeLightRad = sanitizeNonNegVec3(lightHit.light->radiance);
                addRadiance(throughput * safeLightRad * misW, bounce);
            }
            break;
        }

        if (!hit.hit) {
            const glm::vec3 envRad = sampleBackground(snapshot, config, skyLut, ray.dir);
            if (!aovCaptured) {
                if (bounce == 0u) {
                    outPrimaryAov->albedo = glm::vec3{0.0f};
                    outPrimaryAov->normal = glm::vec3{0.0f};
                } else {
                    outPrimaryAov->albedo = sanitizeClamp01(envRad);
                    outPrimaryAov->normal = -ray.dir;
                }
                aovCaptured = true;
            }
            float misW = 1.0f;
            if (bounce > 0u && !prevWasDelta && ctx.neeHdriActive) {
                if (!config.enableShadows) {
                    misW = 0.0f;
                } else {
                    const float pEnv = evalHdriImportancePdf(snapshot, config, ray.dir);
                    misW = misPowerHeuristic(prevBsdfPdf, pEnv);
                }
            }
            addRadiance(throughput * envRad * misW, bounce);
            break;
        }

        hit.t = accumT + hit.t;

        const CompiledObject& obj = *hit.object;
        const scene::Material& mat = obj.material;
        const float effTransmission =
            config.enableRefractions
                ? (std::isfinite(mat.transmission) ? std::clamp(mat.transmission, 0.0f, 1.0f)
                                                   : 0.0f)
                : 0.0f;

        // Evaluate surface textures & shading frame.
        glm::vec3 baseColor = sanitizeNonNegVec3(mat.albedo);
        const float safeEmissiveStrength =
            (std::isfinite(mat.emissiveStrength) && mat.emissiveStrength >= 0.0f)
                ? mat.emissiveStrength
                : 0.0f;
        glm::vec3 emission = sanitizeNonNegVec3(mat.emission) * safeEmissiveStrength;
        float rawRoughness =
            std::isfinite(mat.roughness) ? std::clamp(mat.roughness, 0.0f, 1.0f) : 0.5f;
        float metallic = std::isfinite(mat.metallic) ? std::clamp(mat.metallic, 0.0f, 1.0f) : 0.0f;
        glm::vec3 sheenColor =
            glm::clamp(sanitizeNonNegVec3(mat.sheenColor), glm::vec3{0.0f}, glm::vec3{1.0f});
        float sheenRoughness =
            std::isfinite(mat.sheenRoughness) ? std::clamp(mat.sheenRoughness, 0.01f, 1.0f) : 0.5f;
        float iridescence =
            std::isfinite(mat.iridescence) ? std::clamp(mat.iridescence, 0.0f, 1.0f) : 0.0f;
        const float iridescenceIor =
            std::isfinite(mat.iridescenceIor) ? std::clamp(mat.iridescenceIor, 1.0f, 3.0f) : 1.3f;
        const float thicknessMin = std::isfinite(mat.iridescenceThicknessMin)
                                       ? std::clamp(mat.iridescenceThicknessMin, 0.0f, 2000.0f)
                                       : 100.0f;
        const float thicknessMax = std::isfinite(mat.iridescenceThicknessMax)
                                       ? std::clamp(mat.iridescenceThicknessMax, 0.0f, 2000.0f)
                                       : 400.0f;
        float iridescenceThickness = thicknessMax;
        const float normalStrength =
            std::isfinite(mat.normalStrength) ? std::clamp(mat.normalStrength, 0.0f, 4.0f) : 1.0f;
        glm::vec3 N = hit.normal;

        if (hit.hasTexCoord) {
            const size_t texCount = snapshot.textures.size();
            if (obj.albedoTexIndex >= 0 && static_cast<size_t>(obj.albedoTexIndex) < texCount) {
                const glm::vec4 sampled =
                    snapshot.textures[static_cast<size_t>(obj.albedoTexIndex)]->sampleBilinear(
                        hit.texCoord);
                baseColor *= sanitizeNonNegVec3(glm::vec3{sampled});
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
                rawRoughness = std::clamp(rawRoughness * mrG, 0.0f, 1.0f);
                metallic = std::clamp(metallic * mrB, 0.0f, 1.0f);
            }
            if (obj.sheenColorTexIndex >= 0 &&
                static_cast<size_t>(obj.sheenColorTexIndex) < texCount) {
                const glm::vec4 sampled =
                    snapshot.textures[static_cast<size_t>(obj.sheenColorTexIndex)]->sampleBilinear(
                        hit.texCoord);
                sheenColor = glm::clamp(sheenColor * sanitizeNonNegVec3(glm::vec3{sampled}),
                                        glm::vec3{0.0f}, glm::vec3{1.0f});
            }
            if (obj.sheenRoughnessTexIndex >= 0 &&
                static_cast<size_t>(obj.sheenRoughnessTexIndex) < texCount) {
                const glm::vec4 sampled =
                    snapshot.textures[static_cast<size_t>(obj.sheenRoughnessTexIndex)]
                        ->sampleBilinear(hit.texCoord);
                const float srA =
                    std::isfinite(sampled.a) ? std::clamp(sampled.a, 0.0f, 1.0f) : 1.0f;
                sheenRoughness = std::clamp(sheenRoughness * srA, 0.01f, 1.0f);
            }
            if (obj.iridescenceTexIndex >= 0 &&
                static_cast<size_t>(obj.iridescenceTexIndex) < texCount) {
                const glm::vec4 sampled =
                    snapshot.textures[static_cast<size_t>(obj.iridescenceTexIndex)]->sampleBilinear(
                        hit.texCoord);
                const float irR =
                    std::isfinite(sampled.r) ? std::clamp(sampled.r, 0.0f, 1.0f) : 1.0f;
                iridescence = std::clamp(iridescence * irR, 0.0f, 1.0f);
            }
            if (obj.iridescenceThicknessTexIndex >= 0 &&
                static_cast<size_t>(obj.iridescenceThicknessTexIndex) < texCount) {
                const glm::vec4 sampled =
                    snapshot.textures[static_cast<size_t>(obj.iridescenceThicknessTexIndex)]
                        ->sampleBilinear(hit.texCoord);
                const float thG =
                    std::isfinite(sampled.g) ? std::clamp(sampled.g, 0.0f, 1.0f) : 1.0f;
                iridescenceThickness = glm::mix(thicknessMin, thicknessMax, thG);
            }
            if (obj.normalTexIndex >= 0 && hit.hasTangent &&
                static_cast<size_t>(obj.normalTexIndex) < texCount) {
                const glm::vec3 nTex = glm::vec3{
                    snapshot.textures[static_cast<size_t>(obj.normalTexIndex)]->sampleBilinear(
                        hit.texCoord)};
                if (isFiniteVec3(nTex)) {
                    glm::vec3 tsN = nTex * 2.0f - glm::vec3{1.0f};
                    tsN.x *= normalStrength;
                    tsN.y *= normalStrength;
                    // On back faces, N is negated so `meshB = cross(N, meshT) * w` flips
                    // automatically while `meshT` keeps its front-face sign; invert tangent X so
                    // back-face perturbed normals match `-N_front` consistently (C4-036).
                    if (!hit.frontFace) {
                        tsN.x = -tsN.x;
                    }
                    const glm::vec3 unitTsN = safeNormalize(tsN, glm::vec3{0.0f});
                    if (glm::dot(unitTsN, unitTsN) > 0.5f) {
                        const glm::vec3 meshT = glm::vec3{hit.tangent};
                        const glm::vec3 meshB = glm::cross(N, meshT) * hit.tangent.w;
                        glm::vec3 perturbed = safeNormalize(
                            meshT * unitTsN.x + meshB * unitTsN.y + N * unitTsN.z, glm::vec3{0.0f});
                        if (glm::dot(perturbed, perturbed) > 0.5f) {
                            const float dotGeom = glm::dot(perturbed, hit.geometricNormal);
                            if (dotGeom < 0.05f) {
                                const glm::vec3 safeRef =
                                    (glm::dot(hit.normal, hit.geometricNormal) >= 0.05f)
                                        ? hit.normal
                                        : hit.geometricNormal;
                                const float refDot = glm::dot(safeRef, hit.geometricNormal);
                                const float denom = refDot - dotGeom;
                                const float blendA =
                                    (denom > 1e-5f)
                                        ? std::clamp((0.05f - dotGeom) / denom, 0.0f, 1.0f)
                                        : 1.0f;
                                perturbed =
                                    safeNormalize(glm::mix(perturbed, safeRef, blendA), safeRef);
                            }
                            const float dotRay = glm::dot(perturbed, ray.dir);
                            if (dotRay > -1e-4f) {
                                const glm::vec3 viewRef = (glm::dot(hit.normal, ray.dir) < -1e-4f)
                                                              ? hit.normal
                                                              : hit.geometricNormal;
                                const float refDotRay = glm::dot(viewRef, ray.dir);
                                const float denom = dotRay - refDotRay;
                                const float blendA =
                                    (denom > 1e-5f)
                                        ? std::clamp((dotRay + 1e-4f) / denom, 0.0f, 1.0f)
                                        : 1.0f;
                                perturbed =
                                    safeNormalize(glm::mix(perturbed, viewRef, blendA), viewRef);
                            }
                            N = perturbed;
                        }
                    }
                }
            }
        }

        const bool isDielectricHit = ((1.0f - metallic) * effTransmission) > 1e-4f;
        const bool isInternalExit = !hit.frontFace && isDielectricHit;

        // Apply primary-ray fog only on exterior/non-internal hits (C4-003).
        if (bounce == 0u && !isInternalExit) {
            hitPrimaryFog = true;
            primaryHitT = hit.t;
        }

        // Beer-Lambert volume absorption along segments traveling inside a transmissive medium,
        // including rays that strike an embedded opaque object inside glass (C4-024 / Issue #77).
        const DielectricMedium activeMed = getActiveMedium(mediumStack, mediumDepth);
        const glm::vec3 hitSigmaA = isDielectricHit ? computeMediumSigmaA(mat) : glm::vec3{0.0f};
        if (mediumDepth > 0) {
            applySigmaAAbsorption(activeMed.sigmaA, hit.t);
        } else if (isInternalExit) {
            // Fallback when camera starts inside glass: apply hit medium absorption along segment.
            applySigmaAAbsorption(hitSigmaA, hit.t);
        }

        // Ensure shading normal produces valid grazing reflections above the geometric triangle
        // plane (eliminates pitch-black rim bands on smooth-shaded beveled glass/glossy meshes).
        N = ensureValidShadingNormal(hit.geometricNormal, -ray.dir, N);

        auto captureHitAov = [&]() noexcept {
            if (!aovCaptured) {
                glm::vec3 aovAlbedo = sanitizeClamp01(baseColor);
                const glm::vec3 safeEmission = sanitizeClamp01(emission);
                if (std::max({safeEmission.r, safeEmission.g, safeEmission.b}) > 0.0f) {
                    aovAlbedo = glm::max(aovAlbedo, safeEmission);
                }
                outPrimaryAov->albedo = aovAlbedo;
                outPrimaryAov->normal = N;
                aovCaptured = true;
            }
        };

        if (!aovCaptured) {
            // Capture noise-free deterministic first-hit AOVs (avoiding stochastic Fresnel
            // reflection/refraction guide noise on glass/mirrors at low SPP; SVGF per-pixel
            // variance guidance protects converged internal lens details at high SPP).
            captureHitAov();
        }

        // Build orthonormal shading tangent frame (T, B, N) honoring `hit.tangent.w` handedness
        // and seamless `makeFallbackTangent(N)` (C4-014), then rotate by `anisotropyRotationDeg`.
        glm::vec3 T{};
        glm::vec3 B{};
        if (hit.hasTangent) {
            const glm::vec3 projT =
                glm::vec3{hit.tangent} - N * glm::dot(N, glm::vec3{hit.tangent});
            const glm::vec3 unitT = safeNormalize(projT, glm::vec3{0.0f});
            if (glm::dot(unitT, unitT) > 0.5f) {
                T = unitT;
                const float handedness = (hit.tangent.w < 0.0f) ? -1.0f : 1.0f;
                B = glm::cross(N, T) * handedness;
            } else {
                T = makeFallbackTangent(N);
                B = glm::cross(N, T);
            }
        } else {
            T = makeFallbackTangent(N);
            B = glm::cross(N, T);
        }

        if (std::isfinite(mat.anisotropyRotationDeg) &&
            std::abs(mat.anisotropyRotationDeg) > 1e-5f) {
            const float rotRad = mat.anisotropyRotationDeg * core::kDegToRad;
            const float c = std::cos(rotRad);
            const float s = std::sin(rotRad);
            const glm::vec3 rotT = T * c + B * s;
            const glm::vec3 rotB = -T * s + B * c;
            T = rotT;
            B = rotB;
        }

        const glm::vec3 woWorld = -ray.dir;
        glm::vec3 woLocal{glm::dot(woWorld, T), glm::dot(woWorld, B), glm::dot(woWorld, N)};
        if (woLocal.z < 1e-4f) {
            constexpr float kMinWoZ = 1e-4f;
            const float xyLenSq = woLocal.x * woLocal.x + woLocal.y * woLocal.y;
            if (xyLenSq > 1e-12f && std::isfinite(xyLenSq)) {
                const float scale = std::sqrt(1.0f - kMinWoZ * kMinWoZ) / std::sqrt(xyLenSq);
                woLocal = glm::vec3{woLocal.x * scale, woLocal.y * scale, kMinWoZ};
            } else {
                woLocal = glm::vec3{0.0f, 0.0f, 1.0f};
            }
        }

        const DielectricMedium hitMed{
            hit.objectIndex,
            std::isfinite(mat.ior) ? std::max(mat.ior, 1.0001f) : 1.5f,
            (isDielectricHit && std::isfinite(mat.dispersion))
                ? std::clamp(mat.dispersion, 0.0f, 5.0f)
                : 0.0f,
            hitSigmaA,
            std::clamp(mat.mediumPriority, -100, 100),
        };

        DielectricMedium medI = activeMed;
        DielectricMedium medT = hitMed;
        if (isDielectricHit && !hit.frontFace) {
            medI = hitMed;
            medT = getActiveMediumExcluding(mediumStack, mediumDepth, hit.objectIndex);
        }

        // Lock a continuous hero wavelength on the first dispersive dielectric interface.
        if (isDielectricHit && heroLambdaNm <= 0.0f &&
            (medI.dispersion > 1e-5f || medT.dispersion > 1e-5f)) {
            const float uSpec = rng.nextFloat();
            heroLambdaNm = 420.0f + 260.0f * uSpec;
            throughput *= evalSpectralRgbWeight(uSpec);
            if (!isFiniteVec3(throughput) ||
                std::max({throughput.r, throughput.g, throughput.b}) <= 0.0f) {
                captureHitAov();
                break;
            }
        }

        const float etaI = evalDispersiveIor(medI.ior, medI.dispersion, heroLambdaNm);
        const float etaT = evalDispersiveIor(medT.ior, medT.dispersion, heroLambdaNm);

        const float regRoughness =
            (bounce > 0u) ? std::max(rawRoughness, pathMinRoughness) : rawRoughness;
        const float regCoatRoughness = (bounce > 0u)
                                           ? std::max(mat.clearcoatRoughness, pathMinRoughness)
                                           : mat.clearcoatRoughness;
        const BsdfState bsdf =
            buildBsdfState(baseColor, metallic, regRoughness, mat.anisotropy, mat.clearcoat,
                           regCoatRoughness, effTransmission, etaI, etaT, sheenColor,
                           sheenRoughness, iridescence, iridescenceIor, iridescenceThickness,
                           mat.subsurfaceWeight, hit.frontFace, config.enableReflections, woLocal);

        // Self-emission on exterior/non-internal surfaces (evaluated even if albedo is black),
        // weighted by Veach Power-Heuristic MIS when emissive geometry NEE is active (and
        // suppressed at bounce 1 when bounce 0 used ReSTIR DI on a non-delta BSDF bounce).
        if (!bsdf.isInternalGlass && std::max({emission.r, emission.g, emission.b}) > 0.0f) {
            if (!(ctx.causticsActive && seenDiffuse && prevWasDelta)) {
                float misW = 1.0f;
                if (bounce == 1u && prevWasRestir && !prevWasDelta && ctx.neeEmissiveActive) {
                    if (!config.enableShadows) {
                        misW = 0.0f;
                    } else {
                        const float cosLight = std::abs(glm::dot(hit.geometricNormal, -ray.dir));
                        const float pNee = evalEmissiveHitNeePdf(snapshot, hit, cosLight);
                        if (pNee > 0.0f) {
                            misW = 0.0f;
                        }
                    }
                } else if (bounce > 0u && !prevWasDelta && ctx.neeEmissiveActive) {
                    if (!config.enableShadows) {
                        misW = 0.0f;
                    } else {
                        const float cosLight = std::abs(glm::dot(hit.geometricNormal, -ray.dir));
                        const float pNee = evalEmissiveHitNeePdf(snapshot, hit, cosLight);
                        if (pNee > 0.0f) {
                            misW = misPowerHeuristic(prevBsdfPdf, pNee);
                        }
                    }
                }
                addRadiance(throughput * emission * misW, bounce);
            }
        }

        if (!bsdf.valid) {
            captureHitAov();
            break;
        }

        const float hitMaxCoord = maxAbsComponent(hit.position);
        const float posScale = std::isfinite(hitMaxCoord) ? std::max(1.0f, hitMaxCoord) : 1.0f;
        const float rayBias = kBaseRayBias * posScale;
        const bool isTerminalBounce = (bounce >= ctx.maxBounces);

        // Lookup spatial-hash Path Guiding cell once per eligible diffuse/rough exterior vertex
        // (Issue #82) so NEE Veach MIS and bounce One-Sample MIS share the exact same mixture.
        const GuidingCell* guidingCell = nullptr;
        float alphaGuide = 0.0f;
        if (!isTerminalBounce && ctx.guidingActive && ctx.guidingField != nullptr &&
            !bsdf.isInternalGlass && bsdf.diffWeight > 0.05f && regRoughness > 0.15f) {
            guidingCell = lookupGuidingCell(*ctx.guidingField, hit.position);
            if (guidingCell != nullptr) {
                alphaGuide = std::isfinite(ctx.guidingField->guidingProbability)
                                 ? std::clamp(ctx.guidingField->guidingProbability, 0.1f, 0.85f)
                                 : 0.5f;
            }
        }

        // Next-Event Estimation (NEE) + Power-Heuristic MIS for non-delta exterior hits, or
        // ReSTIR DI reservoir resampling at bounce 0 when enabled (Issue #81).
        // (At terminal vertex `bounce == maxBounces`, MIS weight is 1.0 because no BSDF
        // continuation ray will be traced, C4-004 / C4-005).
        bool usedRestirThisBounce = false;
        if (!bsdf.isInternalGlass && config.enableNextEventEstimation && bsdf.hasNonDeltaLobe) {
            if (bounce == 0u && ctx.restirDiActive) {
                RestirSurface surf{};
                surf.position = hit.position;
                surf.geomN = hit.geometricNormal;
                surf.shadingN = N;
                surf.T = T;
                surf.B = B;
                surf.woLocal = woLocal;
                surf.directScale = throughput;
                surf.hitT = hit.t;
                surf.rayBias = rayBias;
                surf.bsdf = bsdf;
                surf.valid = true;

                glm::vec3 chosenContrib{0.0f};
                float shadowTrans = 0.0f;
                const bool deferSpatial = (outRestir != nullptr && outRestir->surface != nullptr &&
                                           outRestir->reservoir != nullptr);
                const RestirReservoir initRes = runRestirInitialRis(
                    ctx, surf, !deferSpatial, rng, rayCount, chosenContrib, shadowTrans);
                if (deferSpatial) {
                    *outRestir->surface = surf;
                    *outRestir->reservoir = initRes;
                } else if (initRes.W > 0.0f && shadowTrans > 0.0f) {
                    addRadiance(throughput * chosenContrib * (initRes.W * shadowTrans), bounce);
                }

                // Evaluate 2D-CDF HDRI NEE independently (ReSTIR DI handles explicit + emissive
                // lights; HDRI already has exact 2D-CDF MIS).
                if (ctx.neeHdriActive) {
                    const glm::vec3 hdriDirect =
                        evalHdriNee(ctx, hit, bsdf, T, B, N, woLocal, rayBias, isTerminalBounce,
                                    rng, rayCount, guidingCell, alphaGuide);
                    addRadiance(throughput * hdriDirect, bounce);
                }
                usedRestirThisBounce = true;
            } else {
                const glm::vec3 direct = evalNextEventEstimation(ctx, hit, bsdf, T, B, N, woLocal,
                                                                 rayBias, isTerminalBounce, rng,
                                                                 rayCount, guidingCell, alphaGuide);
                addRadiance(throughput * direct, bounce);
            }
        }

        // Caustic Photon Map gather on exterior diffuse/rough receivers (Issue #80).
        if (ctx.causticsActive && ctx.causticMap != nullptr && !bsdf.isInternalGlass &&
            bsdf.diffWeight > 0.05f && regRoughness > 0.15f) {
            const glm::vec3 causticIrr =
                evalCausticIrradiance(*ctx.causticMap, hit.position, hit.geometricNormal);
            if (std::max({causticIrr.r, causticIrr.g, causticIrr.b}) > 1e-9f) {
                const glm::vec3 causticRad = (bsdf.coatAttenView * bsdf.sheenAttenView *
                                              bsdf.diffWeight * (1.0f / core::kPi)) *
                                             bsdf.baseColor * causticIrr;
                addRadiance(throughput * causticRad, bounce);
            }
        }

        if (isTerminalBounce) {
            captureHitAov();
            break;
        }

        // Sample BSDF (or One-Sample MIS mixture with learned Path Guiding field, Issue #82)
        // for the next path segment.
        BsdfSample sample{};
        if (guidingCell != nullptr) {
            const float uGuide = rng.nextFloat();
            if (uGuide < alphaGuide) {
                const float uPick = rng.nextFloat();
                const float u1 = rng.nextFloat();
                const float u2 = rng.nextFloat();
                float pGuide = 0.0f;
                const glm::vec3 guidedDir =
                    sampleGuidingDirection(*guidingCell, uPick, u1, u2, pGuide);
                const glm::vec3 wiLocal{glm::dot(guidedDir, T), glm::dot(guidedDir, B),
                                        glm::dot(guidedDir, N)};
                if (glm::dot(guidedDir, hit.geometricNormal) > 1e-5f && wiLocal.z > 1e-5f &&
                    pGuide > 1e-12f) {
                    const glm::vec3 f = evalBsdf(bsdf, woLocal, wiLocal);
                    const float pBsdf = pdfBsdf(bsdf, woLocal, wiLocal);
                    const float pMix = (1.0f - alphaGuide) * pBsdf + alphaGuide * pGuide;
                    if (pMix > 0.0f && std::isfinite(pMix)) {
                        sample.wiLocal = wiLocal;
                        sample.weight = f * (wiLocal.z / pMix);
                        sample.pdf = pMix;
                        sample.isDelta = false;
                        sample.isTransmission = false;
                        sample.sampledAlpha = 0.5f;
                        sample.valid = isFiniteVec3(sample.weight);
                    }
                }
            } else {
                sample = sampleBsdf(bsdf, woLocal, rng);
                if (!sample.isDelta && !sample.isTransmission && !sample.isSubsurface &&
                    sample.valid && sample.pdf > 1e-12f) {
                    const glm::vec3 sampledWorld = safeNormalize(
                        T * sample.wiLocal.x + B * sample.wiLocal.y + N * sample.wiLocal.z, N);
                    const float pGuide = evalGuidingPdf(*guidingCell, sampledWorld);
                    const float pMix = (1.0f - alphaGuide) * sample.pdf + alphaGuide * pGuide;
                    if (pMix > 0.0f && std::isfinite(pMix)) {
                        sample.weight *= (sample.pdf / pMix);
                        sample.pdf = pMix;
                        sample.valid = isFiniteVec3(sample.weight);
                    } else {
                        sample.valid = false;
                    }
                } else if (sample.valid) {
                    sample.weight /= (1.0f - alphaGuide);
                    sample.valid = isFiniteVec3(sample.weight);
                }
            }
        } else {
            sample = sampleBsdf(bsdf, woLocal, rng);
        }
        if (!sample.valid) {
            captureHitAov();
            break;
        }

        // Internal Random-Walk Subsurface Scattering transport + Exit-Point NEE (Issue #78).
        if (sample.isSubsurface) {
            throughput *= sample.weight;
            if (!isFiniteVec3(throughput) ||
                std::max({throughput.r, throughput.g, throughput.b}) <= 1e-12f) {
                captureHitAov();
                break;
            }

            const glm::vec3 sssRadius{
                std::isfinite(mat.subsurfaceRadius.r)
                    ? std::clamp(mat.subsurfaceRadius.r, 0.001f, 100.0f)
                    : 1.0f,
                std::isfinite(mat.subsurfaceRadius.g)
                    ? std::clamp(mat.subsurfaceRadius.g, 0.001f, 100.0f)
                    : 0.2f,
                std::isfinite(mat.subsurfaceRadius.b)
                    ? std::clamp(mat.subsurfaceRadius.b, 0.001f, 100.0f)
                    : 0.1f,
            };
            const float sssAniso = std::isfinite(mat.subsurfaceAnisotropy)
                                       ? std::clamp(mat.subsurfaceAnisotropy, -0.9f, 0.9f)
                                       : 0.0f;
            const glm::vec3 sigmaT = glm::vec3{1.0f} / sssRadius;
            const glm::vec3 alphaS = sssAlbedoToSingleScatter(bsdf.baseColor, sssAniso);
            const glm::vec3 sigmaS = alphaS * sigmaT;

            glm::vec3 walkDir =
                safeNormalize(T * sample.wiLocal.x + B * sample.wiLocal.y - N * sample.wiLocal.z,
                              -hit.geometricNormal);
            const float walkDotGeom = glm::dot(walkDir, hit.geometricNormal);
            if (walkDotGeom >= -1e-4f) {
                walkDir = safeNormalize(walkDir - (walkDotGeom + 1e-3f) * hit.geometricNormal,
                                        -hit.geometricNormal);
            }
            glm::vec3 walkOrigin = hit.position - hit.geometricNormal * rayBias;
            glm::vec3 walkTp{1.0f};
            bool exited = false;

            for (uint32_t step = 0u; step < kMaxSssWalkSteps; ++step) {
                const float tpSum = walkTp.r + walkTp.g + walkTp.b;
                if (!std::isfinite(tpSum) || tpSum <= 1e-12f) {
                    break;
                }
                const glm::vec3 pCh = walkTp / tpSum;

                const float uCh = rng.nextFloat();
                int ch = 0;
                if (uCh < pCh.r) {
                    ch = 0;
                } else if (uCh < pCh.r + pCh.g || pCh.b <= 0.0f) {
                    ch = (pCh.g > 0.0f) ? 1 : 0;
                } else {
                    ch = 2;
                }

                const float tSample =
                    -std::log(std::max(1.0f - rng.nextFloat(), 1e-7f)) / sigmaT[ch];
                if (!std::isfinite(tSample) || tSample < 0.0f) {
                    break;
                }

                const core::Ray walkRay{walkOrigin, walkDir};
                LocalObjectHit localHit{};
                ++rayCount;
                const bool hitBoundary = (tSample > kBiasedRayTMin) &&
                                         intersectCompiledObject(snapshot, obj, walkRay,
                                                                 kBiasedRayTMin, tSample, localHit);

                if (hitBoundary) {
                    const glm::vec3 exitPos = walkRay.at(localHit.t);
                    const glm::vec3 localGeomN = localHit.isMesh ? localHit.localGeometricNormal
                                                                 : localHit.localShadingNormal;
                    glm::vec3 exitN = safeNormalize(-(obj.normalMatrix * localGeomN), walkDir);
                    if (glm::dot(exitN, walkDir) < 0.0f) {
                        exitN = -exitN;
                    }

                    const glm::vec3 trans = glm::exp(-sigmaT * localHit.t);
                    const float pdfSurf = glm::dot(pCh, trans);
                    walkTp *= trans / std::max(pdfSurf, 1e-12f);

                    throughput *= walkTp;
                    if (!isFiniteVec3(throughput) ||
                        std::max({throughput.r, throughput.g, throughput.b}) <= 1e-12f) {
                        break;
                    }

                    const float exitMaxCoord = maxAbsComponent(exitPos);
                    const float exitPosScale =
                        std::isfinite(exitMaxCoord) ? std::max(1.0f, exitMaxCoord) : 1.0f;
                    const float exitBias = kBaseRayBias * exitPosScale;

                    const glm::vec3 eT = makeFallbackTangent(exitN);
                    const glm::vec3 eB = glm::cross(exitN, eT);

                    if (config.enableNextEventEstimation) {
                        SceneHit exitHit{};
                        exitHit.hit = true;
                        exitHit.position = exitPos;
                        exitHit.normal = exitN;
                        exitHit.geometricNormal = exitN;
                        exitHit.frontFace = true;
                        exitHit.objectIndex = hit.objectIndex;
                        exitHit.object = hit.object;

                        BsdfState exitBsdf{};
                        exitBsdf.baseColor = glm::vec3{1.0f};
                        exitBsdf.metallic = 0.0f;
                        exitBsdf.ax = 1.0f;
                        exitBsdf.ay = 1.0f;
                        exitBsdf.clearcoat = 0.0f;
                        exitBsdf.coatAttenView = 1.0f;
                        exitBsdf.sheenAttenView = 1.0f;
                        exitBsdf.hasSheen = false;
                        exitBsdf.hasIridescence = false;
                        exitBsdf.metalWeight = 0.0f;
                        exitBsdf.opaqueDielWeight = 1.0f;
                        exitBsdf.diffWeight = 1.0f;
                        exitBsdf.sssWeight = 0.0f;
                        exitBsdf.glassWeight = 0.0f;
                        exitBsdf.etaI = 1.0f;
                        exitBsdf.etaT = 1.0f;
                        exitBsdf.enableReflections = false;
                        exitBsdf.pDiff = 1.0f;
                        exitBsdf.valid = true;
                        exitBsdf.hasNonDeltaLobe = true;

                        const glm::vec3 exitWoLocal{0.0f, 0.0f, 1.0f};
                        const glm::vec3 exitDirect = evalNextEventEstimation(
                            ctx, exitHit, exitBsdf, eT, eB, exitN, exitWoLocal, exitBias,
                            isTerminalBounce, rng, rayCount);
                        addRadiance(throughput * exitDirect, bounce);
                    }

                    // Russian Roulette for the continuation ray leaving the SSS surface.
                    if (bounce >= ctx.rrDepth) {
                        const float maxComp = std::max({throughput.r, throughput.g, throughput.b});
                        if (maxComp <= 1e-6f) {
                            break;
                        }
                        const float pSurvive = std::clamp(maxComp, 0.05f, 0.95f);
                        if (rng.nextFloat() >= pSurvive) {
                            break;
                        }
                        throughput /= pSurvive;
                    }

                    const glm::vec3 exitLocal =
                        sampleCosineHemisphere(rng.nextFloat(), rng.nextFloat());
                    if (exitLocal.z > 1e-6f) {
                        const glm::vec3 exitWorldDir = safeNormalize(
                            eT * exitLocal.x + eB * exitLocal.y + exitN * exitLocal.z, exitN);
                        ray = core::Ray{exitPos + exitN * exitBias, exitWorldDir};
                        prevWasDelta = false;
                        prevWasRestir = false;
                        prevBsdfPdf = exitLocal.z * (1.0f / core::kPi);
                        pathMinRoughness = std::max(pathMinRoughness, 0.5f);
                        exited = true;
                    }
                    break;
                }

                // Volume scatter inside the object
                walkOrigin = walkRay.at(tSample);
                const glm::vec3 trans = glm::exp(-sigmaT * tSample);
                const float pdfVol = glm::dot(pCh, sigmaT * trans);
                walkTp *= (sigmaS * trans) / std::max(pdfVol, 1e-12f);
                if (!isFiniteVec3(walkTp)) {
                    break;
                }

                walkDir =
                    sampleHenyeyGreenstein(walkDir, sssAniso, rng.nextFloat(), rng.nextFloat());

                // Internal walk Russian Roulette after step >= 8
                if (step >= 8u) {
                    const float maxWalkTp = std::max({walkTp.r, walkTp.g, walkTp.b});
                    if (!std::isfinite(maxWalkTp) || maxWalkTp <= 1e-12f) {
                        break;
                    }
                    const float pSurv = std::clamp(maxWalkTp, 0.1f, 0.95f);
                    if (rng.nextFloat() >= pSurv) {
                        break;
                    }
                    walkTp /= pSurv;
                }
            }

            if (!exited) {
                captureHitAov();
                break;
            }
            continue;
        }

        glm::vec3 wiWorld =
            safeNormalize(T * sample.wiLocal.x + B * sample.wiLocal.y + N * sample.wiLocal.z, N);
        const float dotGeom = glm::dot(wiWorld, hit.geometricNormal);
        if (sample.isTransmission) {
            if (dotGeom >= -1e-5f) {
                wiWorld = safeNormalize(wiWorld - (dotGeom + 1e-3f) * hit.geometricNormal,
                                        -hit.geometricNormal);
            }
        } else {
            if (dotGeom <= 1e-6f) {
                wiWorld = safeNormalize(wiWorld + (1e-3f - dotGeom) * hit.geometricNormal,
                                        hit.geometricNormal);
            }
        }

        throughput *= sample.weight;
        if (!isFiniteVec3(throughput)) {
            captureHitAov();
            break;
        }

        // Russian Roulette path termination after `russianRouletteDepth`.
        if (bounce >= ctx.rrDepth) {
            const float maxComp = std::max({throughput.r, throughput.g, throughput.b});
            if (maxComp <= 1e-6f) {
                captureHitAov();
                break;
            }
            const float pSurvive = std::clamp(maxComp, 0.05f, 0.95f);
            if (rng.nextFloat() >= pSurvive) {
                captureHitAov();
                break;
            }
            throughput /= pSurvive;
        }

        // Track nested dielectric medium entry/exit across refractions and internal TIR (Issue
        // #77).
        if (sample.isTransmission) {
            if (hit.frontFace) {
                pushMedium(mediumStack, mediumDepth, hitMed);
            } else {
                popMediumByObject(mediumStack, mediumDepth, hit.objectIndex);
            }
        } else if (!hit.frontFace && mediumDepth == 0 && isDielectricHit) {
            // Camera started inside glass and hit internal reflection/TIR: continue tracking
            // medium.
            pushMedium(mediumStack, mediumDepth, hitMed);
        }

        const glm::vec3 nextOrigin = sample.isTransmission
                                         ? (hit.position - hit.geometricNormal * rayBias)
                                         : (hit.position + hit.geometricNormal * rayBias);
        ray = core::Ray{nextOrigin, wiWorld};
        prevWasDelta = sample.isDelta;
        prevWasRestir = usedRestirThisBounce && !sample.isDelta;
        prevBsdfPdf = sample.pdf;

        // Only apply roughness regularization after a rough bounce (`alpha > 0.15f`), never after
        // smooth mirrors, clearcoat, or glass bounces (`alpha <= 0.15f`) (C4-006).
        if (sample.sampledAlpha > 0.15f) {
            const float bounceRough = std::sqrt(std::clamp(sample.sampledAlpha, 0.0f, 1.0f));
            pathMinRoughness =
                std::max(pathMinRoughness, std::clamp(bounceRough * 0.70f, 0.30f, 0.65f));
        }

        if (!sample.isDelta && !sample.isTransmission && sample.sampledAlpha > 0.15f) {
            seenDiffuse = true;
        }
    }

    const float safeFogDensity =
        (std::isfinite(config.fogDensity) && config.fogDensity > 0.0f) ? config.fogDensity : 0.0f;
    if (hitPrimaryFog && config.enableFog && !config.ptEnableVolumetricFog &&
        safeFogDensity > 0.0f) {
        float fogDist = std::isfinite(primaryHitT) ? std::max(0.0f, primaryHitT) : 0.0f;
        if (snapshot.camera.projection == scene::ProjectionType::Orthographic) {
            const float safeOrthoNear =
                std::isfinite(snapshot.camera.orthoNear) ? snapshot.camera.orthoNear : -500.0f;
            if (safeOrthoNear < 0.0f) {
                const float adjusted = fogDist + safeOrthoNear;
                fogDist = std::isfinite(adjusted) ? std::max(0.0f, adjusted) : 0.0f;
            }
        }
        const float fogArg = safeFogDensity * fogDist;
        const float expVal =
            std::isfinite(fogArg) ? core::simd::fastExpNeg(std::max(fogArg, 0.0f)) : 0.0f;
        const float fogFactor =
            std::isfinite(expVal) ? std::clamp(1.0f - expVal, 0.0f, 1.0f) : 1.0f;
        const glm::vec3 safeFogColor =
            sanitizeNonNegVec3(config.fogColor, glm::vec3{0.10f, 0.12f, 0.16f});
        radiance = glm::mix(radiance, safeFogColor, fogFactor);
        if (outRestir != nullptr && outRestir->surface != nullptr && outRestir->surface->valid) {
            outRestir->surface->directScale *= (1.0f - fogFactor);
        }
    }

    if (outRestir != nullptr) {
        return isFiniteVec3(radiance) ? glm::max(radiance, glm::vec3{0.0f}) : glm::vec3{0.0f};
    }
    return sanitizeRgb(radiance);
}

/// Builds progressive sample batch schedule (`1, 1, 2, 4, 4, 8, 8, 16, 16, 32, ...`) summing to
/// `totalSpp` so the full frame appears immediately on pass 0 and progressively de-noises live.
[[nodiscard]] std::vector<PassBatch> buildProgressiveBatches(uint32_t totalSpp,
                                                             bool weightBySamples) {
    static constexpr std::array<uint32_t, 12> kSchedule = {
        1u, 1u, 2u, 4u, 4u, 8u, 8u, 16u, 16u, 32u, 32u, 64u,
    };

    std::vector<PassBatch> batches;
    uint32_t cursor = 0u;
    size_t stepIdx = 0u;
    while (cursor < totalSpp) {
        const uint32_t planned =
            (stepIdx < kSchedule.size()) ? kSchedule[stepIdx] : kSchedule.back();
        const uint32_t count = std::min(planned, totalSpp - cursor);
        PassBatch batch{};
        batch.sampleStart = cursor;
        batch.sampleEnd = cursor + count;
        batch.progressWeight = weightBySamples ? count : 1u;
        batch.isFirstPass = (cursor == 0u);
        batches.push_back(batch);
        cursor += count;
        ++stepIdx;
    }
    return batches;
}

} // namespace

PathTracerCpuEngine::~PathTracerCpuEngine() {
    cancel();
    wait();
}

void PathTracerCpuEngine::joinCoordinatorLocked() {
    if (m_coordinatorThread.joinable()) {
        m_coordinatorThread.join();
    }
}

core::Result<void> PathTracerCpuEngine::startRender(std::shared_ptr<const SceneSnapshot> snapshot,
                                                    const RenderConfig& config,
                                                    scene::Framebuffer& targetFramebuffer) {
    constexpr uint32_t kMaxRenderDimension = 16384u;
    constexpr uint64_t kMaxRenderMemoryBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL; // 8 GiB guard

    if (!snapshot) {
        return core::Result<void>::err("Cannot start render: scene snapshot is null.");
    }
    if (config.width == 0u || config.height == 0u) {
        return core::Result<void>::err("Cannot start render: image width and height must be > 0.");
    }
    if (config.width > kMaxRenderDimension || config.height > kMaxRenderDimension) {
        return core::Result<void>::err("Cannot start render: resolution exceeds maximum (" +
                                       std::to_string(kMaxRenderDimension) + "px).");
    }

    const uint64_t pixelCount64 =
        static_cast<uint64_t>(config.width) * static_cast<uint64_t>(config.height);
    // Estimate peak memory (C4-010):
    // - Without denoise: Framebuffer (16 B/px) + float3 accumulation (12 B/px) = 28 B/px.
    // - With denoise: engine accumulators are freed via `.swap` before denoising, so peak RAM
    //   occurs inside `applyEdgePreservingDenoise`: Framebuffer linear/RGBA8/AOV/variance
    //   (44 B/px) + denoiser snapshot/guide/ping-pong/variance buffers (113 B/px) = 157 B/px.
    // - With ReSTIR DI spatial reuse: per-pixel primary surface + ping-pong reservoirs + base rad
    //   are allocated during rendering and freed via `.swap` before denoising.
    const bool restirSpatialActive =
        config.ptEnableRestirDi && config.enableNextEventEstimation &&
        (config.ptRestirSpatialPasses > 0u) &&
        (!snapshot->compiledLights.empty() || snapshot->emissiveTable.valid());
    const uint64_t restirBytesPerPixel =
        restirSpatialActive
            ? static_cast<uint64_t>(sizeof(RestirSurface) + 2u * sizeof(RestirReservoir) +
                                    sizeof(glm::vec3))
            : 0ULL;
    const uint64_t renderPhaseBytesPerPixel =
        (config.enableDenoise ? 60ULL : 28ULL) + restirBytesPerPixel;
    const uint64_t denoisePhaseBytesPerPixel = config.enableDenoise ? 157ULL : 28ULL;
    const uint64_t estimatedBytesPerPixel =
        std::max(renderPhaseBytesPerPixel, denoisePhaseBytesPerPixel);
    const uint32_t clampedTileSize = std::clamp(config.tileSize, kMinTileSize, kMaxTileSize);
    const uint32_t tilesX = 1u + (config.width - 1u) / clampedTileSize;
    const uint32_t tilesY = 1u + (config.height - 1u) / clampedTileSize;
    const uint64_t totalTiles64 = static_cast<uint64_t>(tilesX) * static_cast<uint64_t>(tilesY);
    const uint64_t tileListBytes = mulSatU64(totalTiles64, sizeof(TileRect));
    const uint64_t estimatedBytes =
        addSatU64(mulSatU64(pixelCount64, estimatedBytesPerPixel), tileListBytes);
    if (estimatedBytes > kMaxRenderMemoryBytes) {
        return core::Result<void>::err(
            "Cannot start render: resolution exceeds 8 GiB memory budget.");
    }

    std::scoped_lock lifecycleLock(m_lifecycleMutex);
    if (m_running.load(std::memory_order_acquire)) {
        return core::Result<void>::err("Cannot start render: a render is already in progress.");
    }

    // Join any previously finished coordinator thread safely under `m_lifecycleMutex` (C4-042).
    joinCoordinatorLocked();

    // Clear cancellation flag under lock BEFORE marking running / spawning coordinator so a
    // concurrent `cancel()` arriving after startup begins can never be clobbered (C4-029).
    m_cancelRequested.store(false, std::memory_order_release);
    m_running.store(true, std::memory_order_release);

    // Release `m_running` if setup fails before the coordinator thread assumes ownership.
    bool threadLaunched = false;
    struct StartRollbackGuard {
        std::atomic<bool>& running;
        bool& launched;
        ~StartRollbackGuard() noexcept {
            if (!launched) {
                running.store(false, std::memory_order_release);
            }
        }
    } rollback{m_running, threadLaunched};

    try {
        const auto renderBeginTime = std::chrono::steady_clock::now();

        const uint32_t tilesPerPass = tilesX * tilesY;
        std::vector<TileRect> tiles;
        tiles.reserve(static_cast<size_t>(tilesPerPass));
        for (uint32_t ty = 0u; ty < tilesY; ++ty) {
            const uint32_t y0 = ty * clampedTileSize;
            const uint32_t tileH = std::min(clampedTileSize, config.height - y0);
            for (uint32_t tx = 0u; tx < tilesX; ++tx) {
                const uint32_t x0 = tx * clampedTileSize;
                const uint32_t tileW = std::min(clampedTileSize, config.width - x0);
                tiles.push_back(TileRect{x0, y0, tileW, tileH});
            }
        }

        // Center-out tile ordering so focal subject appears first on pass 0.
        const double imgCenterX = 0.5 * static_cast<double>(config.width);
        const double imgCenterY = 0.5 * static_cast<double>(config.height);
        std::sort(tiles.begin(), tiles.end(),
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

        const uint32_t clampedSpp = std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
        const uint64_t weightedUnits64 =
            static_cast<uint64_t>(tilesPerPass) * static_cast<uint64_t>(clampedSpp);
        const bool weightBySamples =
            weightedUnits64 <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
        std::vector<PassBatch> batches = buildProgressiveBatches(clampedSpp, weightBySamples);
        const uint32_t totalProgressUnits =
            weightBySamples ? static_cast<uint32_t>(weightedUnits64)
                            : static_cast<uint32_t>(batches.size()) * tilesPerPass;

        const glm::vec3 safeBackground =
            sanitizeNonNegVec3(config.backgroundColor, glm::vec3{0.08f, 0.09f, 0.11f});
        const float safeExposure =
            (std::isfinite(config.exposure) && config.exposure > 0.0f) ? config.exposure : 1.0f;
        targetFramebuffer.resizeAndClear(config.width, config.height, safeBackground, safeExposure,
                                         config.acesToneMap);
        targetFramebuffer.clearAuxBuffers();

        const auto setupEndTime = std::chrono::steady_clock::now();
        const double setupMs =
            std::chrono::duration<double, std::milli>(setupEndTime - renderBeginTime).count();

        m_tilesCompleted.store(0u, std::memory_order_relaxed);
        m_raysCast.store(0u, std::memory_order_relaxed);
        m_samplesEvaluated.store(0u, std::memory_order_relaxed);
        m_pixelsCompleted.store(0u, std::memory_order_relaxed);
        {
            std::scoped_lock lock(m_stateMutex);
            m_progress = RenderProgress{};
            m_progress.state = RenderState::Running;
            m_progress.tilesTotal = totalProgressUnits;
            m_progress.setupTimeMs = setupMs;
            m_startTime = renderBeginTime;
            m_staticErrorMessage = nullptr;
        }

        scene::Framebuffer* framebufferPtr = &targetFramebuffer;
        m_coordinatorThread = std::thread([this, snap = std::move(snapshot), cfg = config,
                                           framebufferPtr, tileList = std::move(tiles),
                                           batchList = std::move(batches), clampedSpp,
                                           weightBySamples, safeExposure,
                                           renderBeginTime]() mutable {
            struct CoordinatorExitGuard {
                PathTracerCpuEngine* self;
                std::chrono::steady_clock::time_point beginTime;
                ~CoordinatorExitGuard() noexcept {
                    const auto endTime = std::chrono::steady_clock::now();
                    const double elapsed =
                        std::chrono::duration<double, std::milli>(endTime - beginTime).count();
                    const bool cancelled = self->m_cancelRequested.load(std::memory_order_acquire);
                    {
                        std::scoped_lock lock(self->m_stateMutex);
                        self->m_progress.tilesCompleted =
                            self->m_tilesCompleted.load(std::memory_order_acquire);
                        self->m_progress.raysCast =
                            self->m_raysCast.load(std::memory_order_acquire);
                        self->m_progress.samplesEvaluated =
                            self->m_samplesEvaluated.load(std::memory_order_acquire);
                        self->m_progress.pixelsCompleted =
                            self->m_pixelsCompleted.load(std::memory_order_acquire);
                        self->m_progress.elapsedMs = elapsed;
                        self->m_progress.finalizing = false;
                        if (self->m_progress.state != RenderState::Failed) {
                            self->m_progress.state =
                                cancelled ? RenderState::Cancelled : RenderState::Completed;
                        }
                    }
                    self->m_running.store(false, std::memory_order_release);
                }
            } exitGuard{this, renderBeginTime};

            try {
                SkyLut skyLut{};
                skyLut.build(cfg);

                CausticPhotonMap causticMap{};
                if (cfg.ptEnableCaustics) {
                    causticMap = buildCausticPhotonMap(*snap, cfg);
                }

                PathGuidingField guidingField{};
                if (cfg.ptEnablePathGuiding && !m_cancelRequested.load(std::memory_order_acquire)) {
                    guidingField = buildPathGuidingField(*snap, cfg);
                }

                std::vector<size_t> areaLightIndices;
                for (size_t i = 0; i < snap->compiledLights.size(); ++i) {
                    const CompiledLight& cl = snap->compiledLights[i];
                    if (cl.type == scene::LightType::Area &&
                        std::max(cl.area, cl.width * cl.height) > 1e-8f) {
                        areaLightIndices.push_back(i);
                    }
                }

                PathRenderContext ctx{};
                ctx.snapshot = snap.get();
                ctx.config = &cfg;
                ctx.skyLut = &skyLut;
                ctx.areaLightIndices = &areaLightIndices;
                ctx.causticMap = &causticMap;
                ctx.guidingField = &guidingField;
                ctx.spp = clampedSpp;
                ctx.maxBounces = std::min(cfg.pathTracerBounces, kHardMaxBounces);
                ctx.rrDepth = std::clamp(cfg.russianRouletteDepth, 1u, kHardMaxBounces);
                ctx.fireflyClamp = (std::isfinite(cfg.fireflyClamp) && cfg.fireflyClamp > 0.0f)
                                       ? cfg.fireflyClamp
                                       : 0.0f;
                ctx.neeLightsActive =
                    cfg.enableNextEventEstimation && !snap->compiledLights.empty();
                ctx.neeEmissiveActive =
                    cfg.enableNextEventEstimation && snap->emissiveTable.valid();
                ctx.lightSelectPdf = (snap->compiledLights.size() <= kDirectLightLoopCutoff)
                                         ? 1.0f
                                         : (1.0f / static_cast<float>(snap->compiledLights.size()));
                ctx.neeHdriActive =
                    cfg.enableNextEventEstimation && cfg.enableHdriImportanceSampling &&
                    !skyLut.fogOverridesSky && snap->environmentTexIndex >= 0 &&
                    static_cast<size_t>(snap->environmentTexIndex) < snap->textures.size() &&
                    snap->hdriImportance.valid();

                ctx.volumetricActive = cfg.enableFog && cfg.ptEnableVolumetricFog &&
                                       std::isfinite(cfg.fogDensity) && cfg.fogDensity > 1e-6f;
                ctx.volumeHomogeneous = isVolumeHomogeneous(cfg);
                ctx.volumeScatterAlbedo = glm::clamp(
                    sanitizeNonNegVec3(cfg.ptVolumeScatterAlbedo, glm::vec3{0.85f, 0.88f, 0.92f}),
                    glm::vec3{0.0f}, glm::vec3{1.0f});
                ctx.volumeAnisotropy = std::isfinite(cfg.ptVolumeAnisotropy)
                                           ? std::clamp(cfg.ptVolumeAnisotropy, -0.99f, 0.99f)
                                           : 0.0f;
                ctx.maxVolumeBounces = std::clamp(cfg.ptMaxVolumeBounces, 1u, kHardMaxBounces);
                ctx.causticsActive = causticMap.valid();
                ctx.guidingActive = guidingField.valid();
                ctx.restirDiActive = cfg.ptEnableRestirDi && cfg.enableNextEventEstimation &&
                                     (!snap->compiledLights.empty() || snap->emissiveTable.valid());
                ctx.restirCandidates =
                    std::clamp(cfg.ptRestirCandidates, kRestirMinCandidates, kRestirMaxCandidates);
                ctx.restirSpatialPasses =
                    std::min(cfg.ptRestirSpatialPasses, kRestirMaxSpatialPasses);

                ctx.invWidth = 1.0f / static_cast<float>(cfg.width);
                ctx.invHeight = 1.0f / static_cast<float>(cfg.height);
                ctx.aspect = static_cast<float>(cfg.width) / static_cast<float>(cfg.height);
                ctx.dofActive = cfg.enableDof && std::isfinite(cfg.aperture) &&
                                cfg.aperture > 1e-5f &&
                                snap->camera.projection == scene::ProjectionType::Perspective;
                ctx.focusDist = std::isfinite(cfg.focusDistance)
                                    ? std::max(cfg.focusDistance, kMinFocusDistance)
                                    : 7.5f;
                ctx.clampedAperture = std::isfinite(cfg.aperture)
                                          ? std::clamp(cfg.aperture, 0.0f, kMaxAperture)
                                          : 0.0f;

                ctx.camOrigin = snap->camera.position;
                ctx.camForward = snap->camera.forward();
                ctx.camRight = snap->camera.right();
                ctx.camUp = snap->camera.orthoUp();
                ctx.isPerspective = (snap->camera.projection == scene::ProjectionType::Perspective);

                if (ctx.isPerspective) {
                    const float fovDeg = std::isfinite(snap->camera.fovYDeg)
                                             ? std::clamp(snap->camera.fovYDeg, 1.0f, 179.0f)
                                             : 45.0f;
                    const float halfH = std::tan(0.5f * fovDeg * core::kDegToRad);
                    const float halfW = halfH * ctx.aspect;
                    ctx.camTopLeft = ctx.camForward - halfW * ctx.camRight + halfH * ctx.camUp;
                    ctx.camStepU = (2.0f * halfW * ctx.invWidth) * ctx.camRight;
                    ctx.camStepV = (-2.0f * halfH * ctx.invHeight) * ctx.camUp;
                } else {
                    const float halfH =
                        std::isfinite(snap->camera.orthoHalfHeight)
                            ? std::max(snap->camera.orthoHalfHeight, core::kMinScale)
                            : core::kMinScale;
                    const float halfW = halfH * ctx.aspect;
                    const float orthoNear =
                        std::isfinite(snap->camera.orthoNear) ? snap->camera.orthoNear : -500.0f;
                    ctx.camTopLeft = ctx.camOrigin + ctx.camForward * orthoNear -
                                     halfW * ctx.camRight + halfH * ctx.camUp;
                    ctx.camStepU = (2.0f * halfW * ctx.invWidth) * ctx.camRight;
                    ctx.camStepV = (-2.0f * halfH * ctx.invHeight) * ctx.camUp;
                }

                if (cfg.samplePattern == scene::SamplePattern::Stratified ||
                    cfg.samplePattern == scene::SamplePattern::UniformGrid) {
                    ctx.samplerGrid = buildSamplerGrid(ctx.spp);
                }

                const size_t totalPixels =
                    static_cast<size_t>(cfg.width) * static_cast<size_t>(cfg.height);
                std::vector<glm::vec3> accum(totalPixels, glm::vec3{0.0f});
                std::vector<glm::vec3> accAlbedo;
                std::vector<glm::vec3> accNormal;
                std::vector<glm::vec2> accMoments; // Online Welford (meanY, m2Y) (C4-022)
                if (cfg.enableDenoise) {
                    accAlbedo.assign(totalPixels, glm::vec3{0.0f});
                    accNormal.assign(totalPixels, glm::vec3{0.0f});
                    accMoments.assign(totalPixels, glm::vec2{0.0f});
                }

                const bool restirSpatialPassesActive =
                    ctx.restirDiActive && (ctx.restirSpatialPasses > 0u);
                std::vector<RestirSurface> restirSurfaces;
                std::vector<RestirReservoir> restirReservoirsA;
                std::vector<RestirReservoir> restirReservoirsB;
                std::vector<glm::vec3> restirBaseRad;
                if (restirSpatialPassesActive) {
                    restirSurfaces.resize(totalPixels);
                    restirReservoirsA.resize(totalPixels);
                    restirReservoirsB.resize(totalPixels);
                    restirBaseRad.assign(totalPixels, glm::vec3{0.0f});
                }

                const uint32_t tileCount = static_cast<uint32_t>(tileList.size());
                const uint32_t hwThreads =
                    std::clamp(std::thread::hardware_concurrency(), 1u, kMaxRenderThreads);
                const uint32_t requestedThreads = (cfg.threadCount > 0u)
                                                      ? std::min(cfg.threadCount, kMaxRenderThreads)
                                                      : hwThreads;
                const uint32_t numThreads =
                    std::max(1u, std::min<uint32_t>(requestedThreads, tileCount));

                std::atomic<uint32_t> nextTile{0u};

                auto runPassTilesImpl = [&](const PassBatch& batch, auto captureAovTag,
                                            auto writeAuxTag) {
                    constexpr bool kCaptureAov = decltype(captureAovTag)::value;
                    constexpr bool kWriteAux = decltype(writeAuxTag)::value;
                    (void)captureAovTag;
                    (void)writeAuxTag;

                    std::vector<glm::vec3> tileLinear;
                    [[maybe_unused]] std::vector<glm::vec3> tileAlbedo;
                    [[maybe_unused]] std::vector<glm::vec3> tileNormal;
                    [[maybe_unused]] std::vector<float> tileVariance;
                    const uint32_t samplesSoFar = batch.sampleEnd;
                    const float invSamplesSoFar = 1.0f / static_cast<float>(samplesSoFar);
                    // Align 1-SPP pixel center sampling with Metal even when DoF is active
                    // (C4-041), while still computing lens shift state when `ctx.dofActive`.
                    const bool centerSubpixel = (ctx.spp == 1u);
                    const bool needPixelState = (!centerSubpixel || ctx.dofActive);

                    while (!m_cancelRequested.load(std::memory_order_acquire)) {
                        const uint32_t tileIdx = nextTile.fetch_add(1u, std::memory_order_relaxed);
                        if (tileIdx >= tileCount) {
                            break;
                        }

                        const TileRect& tile = tileList[tileIdx];
                        const size_t tilePixelCount =
                            static_cast<size_t>(tile.width) * static_cast<size_t>(tile.height);
                        tileLinear.resize(tilePixelCount);
                        if constexpr (kWriteAux) {
                            tileAlbedo.resize(tilePixelCount);
                            tileNormal.resize(tilePixelCount);
                            tileVariance.resize(tilePixelCount);
                        }

                        uint64_t tileRays = 0u;
                        uint64_t tileSamples = 0u;
                        uint64_t tilePixels = 0u;
                        bool aborted = false;

                        for (uint32_t ty = 0u; ty < tile.height; ++ty) {
                            if (m_cancelRequested.load(std::memory_order_acquire)) {
                                aborted = true;
                                break;
                            }
                            const uint32_t py = tile.y0 + ty;
                            const size_t accumRow =
                                static_cast<size_t>(py) * static_cast<size_t>(cfg.width);
                            const size_t tileRow =
                                static_cast<size_t>(ty) * static_cast<size_t>(tile.width);

                            for (uint32_t tx = 0u; tx < tile.width; ++tx) {
                                if (m_cancelRequested.load(std::memory_order_relaxed)) {
                                    aborted = true;
                                    break;
                                }
                                const uint32_t px = tile.x0 + tx;
                                const PerPixelSampleState pixelState =
                                    needPixelState ? makePerPixelSampleState(
                                                         px, py, ctx.samplerGrid, ctx.dofActive)
                                                   : PerPixelSampleState{};

                                const size_t fbIdx = accumRow + px;
                                glm::vec3& accPixel = accum[fbIdx];
                                for (uint32_t s = batch.sampleStart; s < batch.sampleEnd; ++s) {
                                    const glm::vec2 sub =
                                        centerSubpixel
                                            ? glm::vec2{0.5f, 0.5f}
                                            : generatePixelSample(cfg.samplePattern, px, py, s,
                                                                  ctx.samplerGrid, pixelState);
                                    const float sx = static_cast<float>(px) + sub.x;
                                    const float sy = static_cast<float>(py) + sub.y;

                                    core::Ray primary = ctx.makePrimaryRay(sx, sy);
                                    if (ctx.dofActive) {
                                        const glm::vec2 disk =
                                            sampleConcentricDisk(sampleLens2D(pixelState, s));
                                        primary = applyThinLensDof(
                                            primary, disk, ctx.clampedAperture, ctx.focusDist,
                                            ctx.camForward, ctx.camRight, ctx.camUp);
                                    }

                                    Pcg32Rng rng{px, py, s};
                                    if constexpr (kCaptureAov) {
                                        PrimaryAov sampleAov{};
                                        const glm::vec3 sampleRad =
                                            tracePath(ctx, primary, rng, tileRays, &sampleAov);
                                        const glm::vec3 finiteRad =
                                            isFiniteVec3(sampleRad) ? sampleRad : glm::vec3{0.0f};
                                        accPixel += finiteRad;
                                        if (isFiniteVec3(sampleAov.albedo)) {
                                            accAlbedo[fbIdx] += sampleAov.albedo;
                                        }
                                        if (isFiniteVec3(sampleAov.normal)) {
                                            accNormal[fbIdx] += sampleAov.normal;
                                        }
                                        // Online Welford update for perceptual luminance variance
                                        // `(meanY, m2Y)` (C4-022).
                                        const float lum =
                                            std::max(0.0f, rec709Luminance(finiteRad));
                                        const float yPerceptual = std::sqrt(lum / (1.0f + lum));
                                        const float n = static_cast<float>(s + 1u);
                                        glm::vec2& mom = accMoments[fbIdx];
                                        const float delta = yPerceptual - mom.x;
                                        mom.x += delta / n;
                                        const float delta2 = yPerceptual - mom.x;
                                        mom.y += delta * delta2;
                                    } else {
                                        const glm::vec3 sampleRad =
                                            tracePath(ctx, primary, rng, tileRays, nullptr);
                                        if (isFiniteVec3(sampleRad)) {
                                            accPixel += sampleRad;
                                        }
                                    }
                                    ++tileSamples;
                                }

                                tileLinear[tileRow + tx] = accPixel * invSamplesSoFar;
                                if constexpr (kWriteAux) {
                                    tileAlbedo[tileRow + tx] = accAlbedo[fbIdx] * invSamplesSoFar;
                                    const glm::vec3 avgN = accNormal[fbIdx] * invSamplesSoFar;
                                    const float nLenSq = glm::dot(avgN, avgN);
                                    tileNormal[tileRow + tx] =
                                        (nLenSq > 1e-6f && std::isfinite(nLenSq))
                                            ? (avgN / std::sqrt(nLenSq))
                                            : glm::vec3{0.0f};
                                    if (samplesSoFar >= 2u) {
                                        const double nD = static_cast<double>(samplesSoFar);
                                        const double meanVar = static_cast<double>(std::max(
                                                                   0.0f, accMoments[fbIdx].y)) /
                                                               (nD * (nD - 1.0));
                                        tileVariance[tileRow + tx] =
                                            std::isfinite(meanVar) ? static_cast<float>(meanVar)
                                                                   : 0.0f;
                                    } else {
                                        tileVariance[tileRow + tx] = -1.0f;
                                    }
                                }
                                if (batch.isFirstPass) {
                                    ++tilePixels;
                                }
                            }
                            if (aborted) {
                                break;
                            }
                        }

                        // Do not commit partial counters for cancelled/aborted tiles (C4-041).
                        if (aborted) {
                            break;
                        }

                        framebufferPtr->writeTile(tile.x0, tile.y0, tile.width, tile.height,
                                                  tileLinear, safeExposure, cfg.acesToneMap);
                        if constexpr (kWriteAux) {
                            framebufferPtr->writeAuxTile(tile.x0, tile.y0, tile.width, tile.height,
                                                         tileAlbedo, tileNormal, tileVariance);
                        }
                        m_raysCast.fetch_add(tileRays, std::memory_order_release);
                        m_samplesEvaluated.fetch_add(tileSamples, std::memory_order_release);
                        if (tilePixels > 0u) {
                            m_pixelsCompleted.fetch_add(tilePixels, std::memory_order_release);
                        }
                        m_tilesCompleted.fetch_add(batch.progressWeight, std::memory_order_release);
                    }
                };

                auto runPassTiles = [&](const PassBatch& batch) {
                    const bool writeAuxThisPass =
                        cfg.enableDenoise && (batch.sampleEnd == clampedSpp);
                    if (!cfg.enableDenoise) {
                        runPassTilesImpl(batch, std::false_type{}, std::false_type{});
                    } else if (writeAuxThisPass) {
                        runPassTilesImpl(batch, std::true_type{}, std::true_type{});
                    } else {
                        runPassTilesImpl(batch, std::true_type{}, std::false_type{});
                    }
                };

                auto runRestirPrimaryTiles = [&](uint32_t sampleIdx) {
                    const bool centerSubpixel = (ctx.spp == 1u);
                    const bool needPixelState = (!centerSubpixel || ctx.dofActive);

                    while (!m_cancelRequested.load(std::memory_order_acquire)) {
                        const uint32_t tileIdx = nextTile.fetch_add(1u, std::memory_order_relaxed);
                        if (tileIdx >= tileCount) {
                            break;
                        }

                        const TileRect& tile = tileList[tileIdx];
                        uint64_t tileRays = 0u;
                        bool aborted = false;

                        for (uint32_t ty = 0u; ty < tile.height; ++ty) {
                            if (m_cancelRequested.load(std::memory_order_acquire)) {
                                aborted = true;
                                break;
                            }
                            const uint32_t py = tile.y0 + ty;
                            const size_t accumRow =
                                static_cast<size_t>(py) * static_cast<size_t>(cfg.width);

                            for (uint32_t tx = 0u; tx < tile.width; ++tx) {
                                if (m_cancelRequested.load(std::memory_order_relaxed)) {
                                    aborted = true;
                                    break;
                                }
                                const uint32_t px = tile.x0 + tx;
                                const PerPixelSampleState pixelState =
                                    needPixelState ? makePerPixelSampleState(
                                                         px, py, ctx.samplerGrid, ctx.dofActive)
                                                   : PerPixelSampleState{};

                                const glm::vec2 sub =
                                    centerSubpixel
                                        ? glm::vec2{0.5f, 0.5f}
                                        : generatePixelSample(cfg.samplePattern, px, py, sampleIdx,
                                                              ctx.samplerGrid, pixelState);
                                const float sx = static_cast<float>(px) + sub.x;
                                const float sy = static_cast<float>(py) + sub.y;

                                core::Ray primary = ctx.makePrimaryRay(sx, sy);
                                if (ctx.dofActive) {
                                    const glm::vec2 disk =
                                        sampleConcentricDisk(sampleLens2D(pixelState, sampleIdx));
                                    primary = applyThinLensDof(primary, disk, ctx.clampedAperture,
                                                               ctx.focusDist, ctx.camForward,
                                                               ctx.camRight, ctx.camUp);
                                }

                                const size_t fbIdx = accumRow + px;
                                Pcg32Rng rng{px, py, sampleIdx};
                                RestirPrimaryCapture capture{&restirSurfaces[fbIdx],
                                                             &restirReservoirsA[fbIdx]};
                                if (cfg.enableDenoise) {
                                    PrimaryAov sampleAov{};
                                    const glm::vec3 baseRad = tracePath(ctx, primary, rng, tileRays,
                                                                        &sampleAov, &capture);
                                    restirBaseRad[fbIdx] =
                                        isFiniteVec3(baseRad) ? baseRad : glm::vec3{0.0f};
                                    if (isFiniteVec3(sampleAov.albedo)) {
                                        accAlbedo[fbIdx] += sampleAov.albedo;
                                    }
                                    if (isFiniteVec3(sampleAov.normal)) {
                                        accNormal[fbIdx] += sampleAov.normal;
                                    }
                                } else {
                                    const glm::vec3 baseRad =
                                        tracePath(ctx, primary, rng, tileRays, nullptr, &capture);
                                    restirBaseRad[fbIdx] =
                                        isFiniteVec3(baseRad) ? baseRad : glm::vec3{0.0f};
                                }
                            }
                            if (aborted) {
                                break;
                            }
                        }

                        if (aborted) {
                            break;
                        }
                        m_raysCast.fetch_add(tileRays, std::memory_order_release);
                    }
                };

                auto runRestirSpatialTiles = [&](uint32_t sampleIdx, uint32_t spatialPassIdx) {
                    const auto& srcRes =
                        ((spatialPassIdx & 1u) == 0u) ? restirReservoirsA : restirReservoirsB;
                    auto& dstRes =
                        ((spatialPassIdx & 1u) == 0u) ? restirReservoirsB : restirReservoirsA;
                    const uint32_t passSeed =
                        pcgHash(sampleIdx * 0x9e3779b9u + (spatialPassIdx + 1u) * 0x85ebca6bu +
                                0x517cc1b7u);

                    while (!m_cancelRequested.load(std::memory_order_acquire)) {
                        const uint32_t tileIdx = nextTile.fetch_add(1u, std::memory_order_relaxed);
                        if (tileIdx >= tileCount) {
                            break;
                        }

                        const TileRect& tile = tileList[tileIdx];
                        uint64_t tileRays = 0u;
                        bool aborted = false;

                        for (uint32_t ty = 0u; ty < tile.height; ++ty) {
                            if (m_cancelRequested.load(std::memory_order_acquire)) {
                                aborted = true;
                                break;
                            }
                            const uint32_t py = tile.y0 + ty;
                            const size_t accumRow =
                                static_cast<size_t>(py) * static_cast<size_t>(cfg.width);

                            for (uint32_t tx = 0u; tx < tile.width; ++tx) {
                                if (m_cancelRequested.load(std::memory_order_relaxed)) {
                                    aborted = true;
                                    break;
                                }
                                const uint32_t px = tile.x0 + tx;
                                const size_t fbIdx = accumRow + px;
                                if (!restirSurfaces[fbIdx].valid) {
                                    dstRes[fbIdx] = RestirReservoir{};
                                    continue;
                                }
                                Pcg32Rng spatialRng{px, py, passSeed};
                                dstRes[fbIdx] = runRestirSpatialReusePixel(
                                    ctx, restirSurfaces, srcRes, px, py, cfg.width, cfg.height,
                                    spatialRng, tileRays);
                            }
                            if (aborted) {
                                break;
                            }
                        }

                        if (aborted) {
                            break;
                        }
                        m_raysCast.fetch_add(tileRays, std::memory_order_release);
                    }
                };

                auto runRestirShadeTiles = [&](uint32_t sampleIdx, bool flushTile, bool writeAux,
                                               uint32_t progressWeight) {
                    const auto& finalRes = ((ctx.restirSpatialPasses & 1u) == 0u)
                                               ? restirReservoirsA
                                               : restirReservoirsB;
                    const uint32_t samplesSoFar = sampleIdx + 1u;
                    const float invSamplesSoFar = 1.0f / static_cast<float>(samplesSoFar);
                    const uint32_t shadeSeed = pcgHash(sampleIdx * 0x27d4eb2du + 0x7f4a7c15u);

                    std::vector<glm::vec3> tileLinear;
                    std::vector<glm::vec3> tileAlbedo;
                    std::vector<glm::vec3> tileNormal;
                    std::vector<float> tileVariance;

                    while (!m_cancelRequested.load(std::memory_order_acquire)) {
                        const uint32_t tileIdx = nextTile.fetch_add(1u, std::memory_order_relaxed);
                        if (tileIdx >= tileCount) {
                            break;
                        }

                        const TileRect& tile = tileList[tileIdx];
                        const size_t tilePixelCount =
                            static_cast<size_t>(tile.width) * static_cast<size_t>(tile.height);
                        if (flushTile) {
                            tileLinear.resize(tilePixelCount);
                        }
                        if (writeAux) {
                            tileAlbedo.resize(tilePixelCount);
                            tileNormal.resize(tilePixelCount);
                            tileVariance.resize(tilePixelCount);
                        }

                        uint64_t tileRays = 0u;
                        uint64_t tileSamples = 0u;
                        uint64_t tilePixels = 0u;
                        bool aborted = false;

                        for (uint32_t ty = 0u; ty < tile.height; ++ty) {
                            if (m_cancelRequested.load(std::memory_order_acquire)) {
                                aborted = true;
                                break;
                            }
                            const uint32_t py = tile.y0 + ty;
                            const size_t accumRow =
                                static_cast<size_t>(py) * static_cast<size_t>(cfg.width);
                            const size_t tileRow =
                                static_cast<size_t>(ty) * static_cast<size_t>(tile.width);

                            for (uint32_t tx = 0u; tx < tile.width; ++tx) {
                                if (m_cancelRequested.load(std::memory_order_relaxed)) {
                                    aborted = true;
                                    break;
                                }
                                const uint32_t px = tile.x0 + tx;
                                const size_t fbIdx = accumRow + px;
                                const RestirSurface& cSurf = restirSurfaces[fbIdx];
                                glm::vec3 directRad{0.0f};

                                if (cSurf.valid) {
                                    const RestirReservoir& r = finalRes[fbIdx];
                                    if (r.W > 0.0f && r.pHat > 0.0f && std::isfinite(r.W)) {
                                        glm::vec3 shOrigin{0.0f};
                                        glm::vec3 shDir{0.0f, 1.0f, 0.0f};
                                        float shMaxT = 0.0f;
                                        float volDist = 0.0f;
                                        size_t excludeIdx = kInvalidLightIndex;
                                        const glm::vec3 contrib = evalRestirCandidateUnshadowed(
                                            *snap, cfg, cSurf, r.sample, shOrigin, shDir, shMaxT,
                                            volDist, excludeIdx);
                                        if (std::max({contrib.r, contrib.g, contrib.b}) > 0.0f) {
                                            float shadowTrans = 1.0f;
                                            if (snap->hasAlphaObjects && cfg.enableShadows &&
                                                shMaxT > kBiasedRayTMin) {
                                                const core::Ray shadowRay{shOrigin, shDir};
                                                shadowTrans = traceShadowTransmittance(
                                                    *snap, areaLightIndices, shadowRay,
                                                    kBiasedRayTMin, shMaxT, cfg.useBvh, excludeIdx,
                                                    tileRays);
                                            }
                                            if (shadowTrans > 0.0f && ctx.volumetricActive &&
                                                volDist > 1e-6f) {
                                                Pcg32Rng shadeRng{px, py, shadeSeed};
                                                const core::Ray volRay{shOrigin, shDir};
                                                shadowTrans *= evalVolumeTransmittance(
                                                    cfg, volRay, volDist, shadeRng);
                                            }
                                            if (shadowTrans > 0.0f && std::isfinite(shadowTrans)) {
                                                const glm::vec3 scaled = cSurf.directScale *
                                                                         contrib *
                                                                         (r.W * shadowTrans);
                                                if (isFiniteVec3(scaled)) {
                                                    directRad = glm::max(scaled, glm::vec3{0.0f});
                                                }
                                            }
                                        }
                                    }
                                }

                                const glm::vec3 sampleRad =
                                    sanitizeRgb(restirBaseRad[fbIdx] + directRad);
                                glm::vec3& accPixel = accum[fbIdx];
                                accPixel += sampleRad;

                                if (cfg.enableDenoise) {
                                    const float lum = std::max(0.0f, rec709Luminance(sampleRad));
                                    const float yPerceptual = std::sqrt(lum / (1.0f + lum));
                                    const float n = static_cast<float>(samplesSoFar);
                                    glm::vec2& mom = accMoments[fbIdx];
                                    const float delta = yPerceptual - mom.x;
                                    mom.x += delta / n;
                                    const float delta2 = yPerceptual - mom.x;
                                    mom.y += delta * delta2;
                                }

                                if (flushTile) {
                                    tileLinear[tileRow + tx] = accPixel * invSamplesSoFar;
                                }
                                if (writeAux) {
                                    tileAlbedo[tileRow + tx] = accAlbedo[fbIdx] * invSamplesSoFar;
                                    const glm::vec3 avgN = accNormal[fbIdx] * invSamplesSoFar;
                                    const float nLenSq = glm::dot(avgN, avgN);
                                    tileNormal[tileRow + tx] =
                                        (nLenSq > 1e-6f && std::isfinite(nLenSq))
                                            ? (avgN / std::sqrt(nLenSq))
                                            : glm::vec3{0.0f};
                                    if (samplesSoFar >= 2u) {
                                        const double nD = static_cast<double>(samplesSoFar);
                                        const double meanVar = static_cast<double>(std::max(
                                                                   0.0f, accMoments[fbIdx].y)) /
                                                               (nD * (nD - 1.0));
                                        tileVariance[tileRow + tx] =
                                            std::isfinite(meanVar) ? static_cast<float>(meanVar)
                                                                   : 0.0f;
                                    } else {
                                        tileVariance[tileRow + tx] = -1.0f;
                                    }
                                }
                                ++tileSamples;
                                if (sampleIdx == 0u) {
                                    ++tilePixels;
                                }
                            }
                            if (aborted) {
                                break;
                            }
                        }

                        if (aborted) {
                            break;
                        }

                        if (flushTile) {
                            framebufferPtr->writeTile(tile.x0, tile.y0, tile.width, tile.height,
                                                      tileLinear, safeExposure, cfg.acesToneMap);
                        }
                        if (writeAux) {
                            framebufferPtr->writeAuxTile(tile.x0, tile.y0, tile.width, tile.height,
                                                         tileAlbedo, tileNormal, tileVariance);
                        }
                        m_raysCast.fetch_add(tileRays, std::memory_order_release);
                        m_samplesEvaluated.fetch_add(tileSamples, std::memory_order_release);
                        if (tilePixels > 0u) {
                            m_pixelsCompleted.fetch_add(tilePixels, std::memory_order_release);
                        }
                        if (progressWeight > 0u) {
                            m_tilesCompleted.fetch_add(progressWeight, std::memory_order_release);
                        }
                    }
                };

                enum class WorkerTaskKind : uint8_t {
                    StandardBatch,
                    RestirPrimary,
                    RestirSpatial,
                    RestirShade,
                };

                struct WorkerTask {
                    WorkerTaskKind kind = WorkerTaskKind::StandardBatch;
                    PassBatch batch{};
                    uint32_t sampleIdx = 0u;
                    uint32_t spatialPassIdx = 0u;
                    bool flushTile = false;
                    bool writeAux = false;
                    uint32_t progressWeight = 0u;
                };

                auto runWorkerTask = [&](const WorkerTask& task) {
                    switch (task.kind) {
                    case WorkerTaskKind::StandardBatch:
                        runPassTiles(task.batch);
                        break;
                    case WorkerTaskKind::RestirPrimary:
                        runRestirPrimaryTiles(task.sampleIdx);
                        break;
                    case WorkerTaskKind::RestirSpatial:
                        runRestirSpatialTiles(task.sampleIdx, task.spatialPassIdx);
                        break;
                    case WorkerTaskKind::RestirShade:
                        runRestirShadeTiles(task.sampleIdx, task.flushTile, task.writeAux,
                                            task.progressWeight);
                        break;
                    }
                };

                auto executeAllBatches = [&](auto&& dispatchTask) {
                    if (!restirSpatialPassesActive) {
                        for (const PassBatch& batch : batchList) {
                            if (m_cancelRequested.load(std::memory_order_acquire)) {
                                break;
                            }
                            WorkerTask task{};
                            task.kind = WorkerTaskKind::StandardBatch;
                            task.batch = batch;
                            if (!dispatchTask(task)) {
                                break;
                            }

                            const auto now = std::chrono::steady_clock::now();
                            const double elapsed =
                                std::chrono::duration<double, std::milli>(now - renderBeginTime)
                                    .count();
                            std::scoped_lock lock(m_stateMutex);
                            m_progress.elapsedMs = elapsed;
                        }
                        return;
                    }

                    for (const PassBatch& batch : batchList) {
                        if (m_cancelRequested.load(std::memory_order_acquire)) {
                            break;
                        }
                        bool failed = false;
                        for (uint32_t s = batch.sampleStart; s < batch.sampleEnd; ++s) {
                            if (m_cancelRequested.load(std::memory_order_acquire)) {
                                break;
                            }

                            WorkerTask primaryTask{};
                            primaryTask.kind = WorkerTaskKind::RestirPrimary;
                            primaryTask.sampleIdx = s;
                            if (!dispatchTask(primaryTask)) {
                                failed = true;
                                break;
                            }

                            for (uint32_t p = 0u; p < ctx.restirSpatialPasses; ++p) {
                                if (m_cancelRequested.load(std::memory_order_acquire)) {
                                    break;
                                }
                                WorkerTask spatialTask{};
                                spatialTask.kind = WorkerTaskKind::RestirSpatial;
                                spatialTask.sampleIdx = s;
                                spatialTask.spatialPassIdx = p;
                                if (!dispatchTask(spatialTask)) {
                                    failed = true;
                                    break;
                                }
                            }
                            if (failed || m_cancelRequested.load(std::memory_order_acquire)) {
                                break;
                            }

                            const bool isBatchLast = (s + 1u == batch.sampleEnd);
                            const bool isFinalSample = (s + 1u == clampedSpp);
                            WorkerTask shadeTask{};
                            shadeTask.kind = WorkerTaskKind::RestirShade;
                            shadeTask.sampleIdx = s;
                            shadeTask.flushTile = isBatchLast;
                            shadeTask.writeAux = cfg.enableDenoise && isFinalSample;
                            shadeTask.progressWeight =
                                weightBySamples ? 1u : (isBatchLast ? 1u : 0u);
                            if (!dispatchTask(shadeTask)) {
                                failed = true;
                                break;
                            }

                            const auto now = std::chrono::steady_clock::now();
                            const double elapsed =
                                std::chrono::duration<double, std::milli>(now - renderBeginTime)
                                    .count();
                            std::scoped_lock lock(m_stateMutex);
                            m_progress.elapsedMs = elapsed;
                        }
                        if (failed) {
                            break;
                        }
                    }
                };

                if (numThreads == 1u) {
                    executeAllBatches([&](const WorkerTask& task) {
                        nextTile.store(0u, std::memory_order_relaxed);
                        runWorkerTask(task);
                        return true;
                    });
                } else {
                    std::mutex passMutex;
                    std::condition_variable cvStart;
                    std::condition_variable cvDone;
                    uint32_t generation = 0u;
                    uint32_t activeWorkers = 0u;
                    bool stopWorkers = false;
                    WorkerTask currentTask{};
                    std::string workerError;
                    const char* workerStaticError = nullptr;

                    const uint32_t helperCount = numThreads - 1u;
                    std::vector<std::thread> helpers;
                    helpers.reserve(helperCount);

                    struct WorkerJoinGuard {
                        std::atomic<bool>& cancelFlag;
                        std::mutex& mtx;
                        std::condition_variable& startCv;
                        uint32_t& gen;
                        bool& stop;
                        std::vector<std::thread>& threads;
                        bool completedNormally = false;
                        ~WorkerJoinGuard() noexcept {
                            // If unwinding due to a coordinator exception, cancel running workers
                            // BEFORE joining so shutdown never blocks waiting on active tiles
                            // (C4-032).
                            if (!completedNormally) {
                                cancelFlag.store(true, std::memory_order_release);
                            }
                            {
                                std::scoped_lock lock(mtx);
                                stop = true;
                                ++gen;
                            }
                            startCv.notify_all();
                            for (std::thread& t : threads) {
                                if (t.joinable()) {
                                    t.join();
                                }
                            }
                        }
                    } joinGuard{m_cancelRequested, passMutex, cvStart, generation,
                                stopWorkers,       helpers,   false};

                    for (uint32_t w = 0u; w < helperCount; ++w) {
                        helpers.emplace_back([&]() {
                            uint32_t seenGen = 0u;
                            for (;;) {
                                WorkerTask task{};
                                {
                                    std::unique_lock<std::mutex> lock(passMutex);
                                    cvStart.wait(lock, [&]() {
                                        return generation != seenGen || stopWorkers;
                                    });
                                    if (stopWorkers) {
                                        break;
                                    }
                                    seenGen = generation;
                                    task = currentTask;
                                }
                                try {
                                    runWorkerTask(task);
                                } catch (const std::bad_alloc&) {
                                    // Allocation-free OOM reporting (C4-042).
                                    m_cancelRequested.store(true, std::memory_order_release);
                                    std::scoped_lock lock(passMutex);
                                    if (workerStaticError == nullptr && workerError.empty()) {
                                        workerStaticError =
                                            "Path tracer worker failed: out of memory.";
                                    }
                                } catch (const std::exception& ex) {
                                    m_cancelRequested.store(true, std::memory_order_release);
                                    std::scoped_lock lock(passMutex);
                                    if (workerStaticError == nullptr && workerError.empty()) {
                                        try {
                                            workerError = ex.what();
                                        } catch (...) {
                                            workerStaticError =
                                                "Path tracer worker failed: out of memory.";
                                        }
                                    }
                                } catch (...) {
                                    m_cancelRequested.store(true, std::memory_order_release);
                                    std::scoped_lock lock(passMutex);
                                    if (workerStaticError == nullptr && workerError.empty()) {
                                        workerStaticError =
                                            "Path tracer worker failed with unknown exception.";
                                    }
                                }
                                {
                                    std::scoped_lock lock(passMutex);
                                    if (--activeWorkers == 0u) {
                                        cvDone.notify_one();
                                    }
                                }
                            }
                        });
                    }

                    executeAllBatches([&](const WorkerTask& task) {
                        nextTile.store(0u, std::memory_order_relaxed);
                        {
                            std::scoped_lock lock(passMutex);
                            currentTask = task;
                            activeWorkers = helperCount;
                            ++generation;
                        }
                        cvStart.notify_all();

                        // Coordinator participates as worker #0 for full core utilization.
                        runWorkerTask(task);

                        {
                            std::unique_lock<std::mutex> lock(passMutex);
                            cvDone.wait(lock, [&]() { return activeWorkers == 0u; });
                        }

                        if (workerStaticError != nullptr || !workerError.empty()) {
                            std::scoped_lock lock(m_stateMutex);
                            m_progress.state = RenderState::Failed;
                            if (workerStaticError != nullptr) {
                                m_progress.errorMessage.clear();
                                m_staticErrorMessage = workerStaticError;
                            } else {
                                try {
                                    m_progress.errorMessage =
                                        std::string{"Path tracer worker failed: "} + workerError;
                                    m_staticErrorMessage = nullptr;
                                } catch (...) {
                                    m_progress.errorMessage.clear();
                                    m_staticErrorMessage =
                                        "Path tracer worker failed: out of memory.";
                                }
                            }
                            return false;
                        }
                        return true;
                    });

                    joinGuard.completedNormally = true;
                }

                // Release path accumulation & auxiliary buffers back to the OS BEFORE denoising
                // using `.swap(...)` (note: `vec = {}` retains capacity on libc++) (C4-010).
                std::vector<glm::vec3>{}.swap(accum);
                std::vector<glm::vec3>{}.swap(accAlbedo);
                std::vector<glm::vec3>{}.swap(accNormal);
                std::vector<glm::vec2>{}.swap(accMoments);
                std::vector<RestirSurface>{}.swap(restirSurfaces);
                std::vector<RestirReservoir>{}.swap(restirReservoirsA);
                std::vector<RestirReservoir>{}.swap(restirReservoirsB);
                std::vector<glm::vec3>{}.swap(restirBaseRad);
                std::vector<TileRect>{}.swap(tileList);
                std::vector<uint32_t>{}.swap(ctx.samplerGrid.progressiveCells);

                // Optional edge-preserving À-Trous / bilateral denoise pass on completion
                // (immediately cancellable via `&m_cancelRequested`, C4-029).
                if (!m_cancelRequested.load(std::memory_order_acquire) && cfg.enableDenoise) {
                    bool failed = false;
                    {
                        std::scoped_lock lock(m_stateMutex);
                        failed = (m_progress.state == RenderState::Failed);
                        if (!failed) {
                            m_progress.finalizing = true;
                        }
                    }
                    if (!failed) {
                        const float denoiseAspect =
                            (cfg.height > 0u)
                                ? (static_cast<float>(cfg.width) / static_cast<float>(cfg.height))
                                : 1.0f;
                        DenoiserParams denoiseParams{};
                        denoiseParams.backend = cfg.denoiserBackend;
                        denoiseParams.exposure = safeExposure;
                        denoiseParams.acesToneMap = cfg.acesToneMap;
                        denoiseParams.iterations = cfg.denoisePasses;
                        denoiseParams.strength = cfg.denoiseStrength;
                        denoiseParams.worldToView = ctx.snapshot->camera.viewMatrix();
                        denoiseParams.viewToClip =
                            ctx.snapshot->camera.projectionMatrixZO(denoiseAspect);
                        denoiseParams.cancelFlag = &m_cancelRequested;
                        (void)applyDenoiser(*framebufferPtr, denoiseParams);
                        std::scoped_lock lock(m_stateMutex);
                        m_progress.finalizing = false;
                    }
                }
            } catch (const std::bad_alloc&) {
                // Allocation-free OOM error reporting (C4-042).
                m_cancelRequested.store(true, std::memory_order_release);
                std::scoped_lock lock(m_stateMutex);
                m_progress.state = RenderState::Failed;
                m_progress.errorMessage.clear();
                m_staticErrorMessage = "Path tracer failed: out of memory.";
            } catch (const std::exception& ex) {
                m_cancelRequested.store(true, std::memory_order_release);
                std::scoped_lock lock(m_stateMutex);
                m_progress.state = RenderState::Failed;
                try {
                    m_progress.errorMessage = std::string{"Path tracer failed: "} + ex.what();
                    m_staticErrorMessage = nullptr;
                } catch (...) {
                    m_progress.errorMessage.clear();
                    m_staticErrorMessage = "Path tracer failed: out of memory.";
                }
            } catch (...) {
                m_cancelRequested.store(true, std::memory_order_release);
                std::scoped_lock lock(m_stateMutex);
                m_progress.state = RenderState::Failed;
                m_progress.errorMessage.clear();
                m_staticErrorMessage = "Path tracer failed with unknown exception.";
            }
        });

        threadLaunched = true;
    } catch (const std::bad_alloc&) {
        {
            std::scoped_lock lock(m_stateMutex);
            m_progress.state = RenderState::Failed;
            m_progress.errorMessage.clear();
            m_staticErrorMessage = "Failed to start path tracer render: out of memory.";
        }
        return core::Result<void>::err("Failed to start path tracer render: out of memory.");
    } catch (const std::exception& ex) {
        std::string errMsg;
        try {
            errMsg = std::string{"Failed to start path tracer render: "} + ex.what();
        } catch (...) {
            {
                std::scoped_lock lock(m_stateMutex);
                m_progress.state = RenderState::Failed;
                m_progress.errorMessage.clear();
                m_staticErrorMessage = "Failed to start path tracer render: out of memory.";
            }
            return core::Result<void>::err("Failed to start path tracer render: out of memory.");
        }
        {
            std::scoped_lock lock(m_stateMutex);
            m_progress.state = RenderState::Failed;
            m_staticErrorMessage = nullptr;
            try {
                m_progress.errorMessage = errMsg;
            } catch (...) {
                m_progress.errorMessage.clear();
                m_staticErrorMessage = "Failed to start path tracer render: out of memory.";
            }
        }
        return core::Result<void>::err(std::move(errMsg));
    } catch (...) {
        {
            std::scoped_lock lock(m_stateMutex);
            m_progress.state = RenderState::Failed;
            m_progress.errorMessage.clear();
            m_staticErrorMessage = "Failed to start path tracer render: unknown error.";
        }
        return core::Result<void>::err("Failed to start path tracer render: unknown error.");
    }

    return core::Result<void>::ok();
}

void PathTracerCpuEngine::cancel() noexcept {
    m_cancelRequested.store(true, std::memory_order_release);
}

void PathTracerCpuEngine::wait() {
    std::scoped_lock lifecycleLock(m_lifecycleMutex);
    joinCoordinatorLocked();
}

RenderProgress PathTracerCpuEngine::progress() const {
    RenderProgress out;
    {
        std::scoped_lock lock(m_stateMutex);
        out = m_progress;
        if (m_staticErrorMessage != nullptr && out.errorMessage.empty()) {
            out.errorMessage = m_staticErrorMessage;
        }
        if (out.state == RenderState::Running) {
            const auto now = std::chrono::steady_clock::now();
            out.elapsedMs = std::chrono::duration<double, std::milli>(now - m_startTime).count();
        }
    }
    out.tilesCompleted = m_tilesCompleted.load(std::memory_order_acquire);
    out.raysCast = m_raysCast.load(std::memory_order_acquire);
    out.samplesEvaluated = m_samplesEvaluated.load(std::memory_order_acquire);
    out.pixelsCompleted = m_pixelsCompleted.load(std::memory_order_acquire);
    return out;
}

} // namespace rs::render::pathtracer
