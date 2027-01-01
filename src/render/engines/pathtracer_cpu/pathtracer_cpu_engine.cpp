#include "render/engines/pathtracer_cpu/pathtracer_cpu_engine.hpp"

#include "core/math.hpp"
#include "core/simd.hpp"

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
#include <numbers>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace rs::render::pathtracer {

namespace {

constexpr float kBaseRayBias = 1e-4f;
constexpr float kZeroNormalSqEps = 1e-12f;
constexpr uint32_t kMinTileSize = 8u;
constexpr uint32_t kMaxTileSize = 128u;
constexpr size_t kMinObjectsForBvh = 8u;
constexpr uint32_t kMaxSamplesPerPixel = 16384u;
constexpr uint32_t kHardMaxBounces = 64u;
constexpr float kMaxSampleRadiance = 1e6f;
constexpr float kMinFocusDistance = 0.05f;
constexpr float kMaxAperture = 5.0f;
constexpr uint32_t kLensSeedOffset = 9973u;
constexpr size_t kSkyLutSize = 512u;
constexpr float kMinRoughness = 0.02f;
constexpr float kMinAlpha = 0.002f;
constexpr float kSmoothGlassRoughnessCutoff = 0.03f;
constexpr size_t kDirectLightLoopCutoff = 4u;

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
    const glm::vec3 focalPoint = primary.origin + primary.dir * (focusDist / cosAngle);
    const glm::vec3 lensOffset = (disk.x * camRight + disk.y * camUp) * aperture;
    const glm::vec3 dofOrigin = primary.origin + lensOffset;
    return core::Ray{dofOrigin, glm::normalize(focalPoint - dofOrigin)};
}

/// Duff-Burgess-Christensen (2017) Pixar branchless orthonormal basis from a unit normal.
inline void buildPixarOnb(const glm::vec3& n, glm::vec3& outT, glm::vec3& outB) noexcept {
    const float sign = std::copysign(1.0f, n.z);
    const float a = -1.0f / (sign + n.z);
    const float b = n.x * n.y * a;
    outT = glm::vec3{1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x};
    outB = glm::vec3{b, sign + n.y * n.y * a, -n.y};
}

[[nodiscard]] inline float rec709Luminance(const glm::vec3& rgb) noexcept {
    return glm::dot(rgb, glm::vec3{0.2126f, 0.7152f, 0.0722f});
}

[[nodiscard]] inline glm::vec3 clampLuminance(const glm::vec3& rgb, float maxLum) noexcept {
    if (maxLum <= 0.0f) {
        return rgb;
    }
    const float lum = rec709Luminance(rgb);
    if (lum > maxLum && lum > 1e-8f) {
        return rgb * (maxLum / lum);
    }
    return rgb;
}

[[nodiscard]] inline bool isFiniteRgb(const glm::vec3& rgb) noexcept {
    return std::isfinite(rgb.r) && std::isfinite(rgb.g) && std::isfinite(rgb.b);
}

[[nodiscard]] inline glm::vec3 sanitizeRgb(const glm::vec3& rgb) noexcept {
    if (!isFiniteRgb(rgb)) {
        return glm::vec3{0.0f};
    }
    return glm::clamp(rgb, glm::vec3{0.0f}, glm::vec3{kMaxSampleRadiance});
}

[[nodiscard]] inline glm::vec3 sanitizeClamp01(const glm::vec3& rgb) noexcept {
    if (!isFiniteRgb(rgb)) {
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
        fogOverridesSky =
            config.enableFog && std::isfinite(config.fogDensity) && config.fogDensity > 0.0f;
        if (fogOverridesSky) {
            useGradient = false;
            flatColor = glm::max(config.fogColor, glm::vec3{0.0f});
            return;
        }
        useGradient = config.useSkyGradient;
        flatColor = glm::max(config.backgroundColor, glm::vec3{0.0f});
        if (!useGradient) {
            return;
        }

        const glm::vec3 groundColor = flatColor;
        const glm::vec3 horizonColor = glm::mix(flatColor, glm::vec3{0.32f, 0.38f, 0.48f}, 0.65f);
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
        const float u =
            std::clamp(0.5f * (dirY + 1.0f), 0.0f, 1.0f) * static_cast<float>(kSkyLutSize);
        const size_t idx = std::min(static_cast<size_t>(u), kSkyLutSize - 1u);
        const float frac = u - static_cast<float>(idx);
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
    outPdf = pDiscrete * static_cast<float>(table.width) * static_cast<float>(table.height) /
             (2.0f * core::kPi * core::kPi * std::max(sinTheta, 1e-4f));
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

    const float rotOffset = std::isfinite(config.environmentRotationDeg)
                                ? (config.environmentRotationDeg / 360.0f)
                                : 0.0f;
    float u = std::atan2(worldDir.z, worldDir.x) * (1.0f / core::kTwoPi) + 0.5f + rotOffset;
    u = u - std::floor(u);
    if (u >= 1.0f || u < 0.0f || !std::isfinite(u)) {
        u = 0.0f;
    }

    const float theta = std::acos(std::clamp(worldDir.y, -1.0f, 1.0f));
    const float v = std::clamp(theta * (1.0f / core::kPi), 0.0f, 0.999999f);

    const uint32_t x =
        std::min(static_cast<uint32_t>(u * static_cast<float>(table.width)), table.width - 1u);
    const uint32_t y =
        std::min(static_cast<uint32_t>(v * static_cast<float>(table.height)), table.height - 1u);
    const float sinTheta = std::max(std::sin(theta), 1e-4f);
    const float pDiscrete =
        table.pixelPdf[static_cast<size_t>(y) * static_cast<size_t>(table.width) + x];
    return pDiscrete * static_cast<float>(table.width) * static_cast<float>(table.height) /
           (2.0f * core::kPi * core::kPi * sinTheta);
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

/// Intersects a ray against all rectangular `LightType::Area` emitters closer than `maxT`.
[[nodiscard]] AreaLightHit intersectAreaLights(const SceneSnapshot& snapshot,
                                               const std::vector<size_t>& areaLightIndices,
                                               const core::Ray& ray, float tMin,
                                               float maxT) noexcept {
    AreaLightHit best{};
    best.t = maxT;

    for (const size_t idx : areaLightIndices) {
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

// ============================================================================
// Physically-Based Principled BSDF (Heitz 2018 VNDF Anisotropic GGX, Clearcoat,
// Smooth & Rough Dielectric Glass, Lambertian Diffuse)
// ============================================================================

[[nodiscard]] inline float f0Dielectric(float ior) noexcept {
    const float r = (ior - 1.0f) / (ior + 1.0f);
    return r * r;
}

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

struct BsdfState {
    glm::vec3 baseColor{0.8f};
    glm::vec3 f0{0.04f};
    glm::vec3 diffuseColor{0.0f};
    float metallic = 0.0f;
    float ax = 0.25f;
    float ay = 0.25f;
    float clearcoat = 0.0f;
    float alphaCoat = 0.0025f;
    float coatAtten = 1.0f;
    float glassWeight = 0.0f;
    float opaqueWeight = 1.0f;
    float etaI = 1.0f;
    float etaT = 1.5f;
    bool frontFace = true;
    bool isSmoothGlass = false;
    bool isInternalGlass = false;

    // Normalized lobe selection probabilities (sum to 1.0 when valid == true)
    float pCoat = 0.0f;
    float pSpec = 0.0f;
    float pDiff = 0.0f;
    float pGlass = 0.0f;
    bool valid = false;
    bool hasNonDeltaLobe = false;
};

struct BsdfSample {
    glm::vec3 wiLocal{0.0f, 0.0f, 1.0f};
    glm::vec3 weight{0.0f}; // f * |cosThetaI| / pdf
    float pdf = 0.0f;
    bool isDelta = false; // Delta reflection/refraction OR transmitted ray (skip MIS)
    bool isTransmission = false;
    bool valid = false;
};

[[nodiscard]] BsdfState buildBsdfState(const glm::vec3& baseColor, float metallic,
                                       float rawRoughness, float anisotropy, float clearcoat,
                                       float clearcoatRoughness, float transmission, float ior,
                                       bool frontFace, const glm::vec3& woLocal) noexcept {
    BsdfState bsdf{};
    bsdf.baseColor = glm::clamp(baseColor, glm::vec3{0.0f}, glm::vec3{1.0f});
    bsdf.metallic = std::clamp(metallic, 0.0f, 1.0f);
    bsdf.frontFace = frontFace;

    const float clampedRawRough = std::clamp(rawRoughness, 0.0f, 1.0f);
    const float roughness = std::clamp(clampedRawRough, kMinRoughness, 1.0f);
    const float alpha = roughness * roughness;
    const float clampedAniso = std::clamp(anisotropy, -1.0f, 1.0f);
    bsdf.ax = std::max(alpha * (1.0f + clampedAniso), kMinAlpha);
    bsdf.ay = std::max(alpha * (1.0f - clampedAniso), kMinAlpha);

    const float safeIor = std::max(ior, 1.0001f);
    bsdf.etaI = frontFace ? 1.0f : safeIor;
    bsdf.etaT = frontFace ? safeIor : 1.0f;
    bsdf.isSmoothGlass = (clampedRawRough < kSmoothGlassRoughnessCutoff);

    const float clampedTrans = std::clamp(transmission, 0.0f, 1.0f);
    const float gWeight = (1.0f - bsdf.metallic) * clampedTrans;

    // Exiting the interior of a transmissive volume: pure dielectric interface only.
    if (!frontFace && gWeight > 1e-4f) {
        bsdf.glassWeight = 1.0f;
        bsdf.opaqueWeight = 0.0f;
        bsdf.coatAtten = 1.0f;
        bsdf.pGlass = 1.0f;
        bsdf.isInternalGlass = true;
        bsdf.valid = true;
        bsdf.hasNonDeltaLobe = false;
        return bsdf;
    }

    const float cosO = std::clamp(woLocal.z, 1e-4f, 1.0f);
    bsdf.clearcoat = std::clamp(clearcoat, 0.0f, 1.0f);
    const float ccRough = std::clamp(clearcoatRoughness, kMinRoughness, 1.0f);
    bsdf.alphaCoat = std::max(ccRough * ccRough, kMinAlpha);

    const float coatFresnelView = bsdf.clearcoat * fresnelSchlickScalar(cosO, 0.04f);
    bsdf.coatAtten = std::clamp(1.0f - coatFresnelView, 0.0f, 1.0f);

    bsdf.glassWeight = gWeight;
    bsdf.opaqueWeight = std::clamp(1.0f - gWeight, 0.0f, 1.0f);

    const float f0Diel = f0Dielectric(safeIor);
    bsdf.f0 = glm::mix(glm::vec3{f0Diel}, bsdf.baseColor, bsdf.metallic);

    const glm::vec3 fSpecView = fresnelSchlick(cosO, bsdf.f0);
    const float fDielView = fresnelSchlickScalar(cosO, f0Diel);
    bsdf.diffuseColor = bsdf.baseColor * ((1.0f - bsdf.metallic) * (1.0f - fDielView));

    float wCoat = 0.0f;
    if (bsdf.clearcoat > 1e-4f) {
        wCoat = std::max(coatFresnelView, 0.02f * bsdf.clearcoat);
    }

    float wGlass = 0.0f;
    if (bsdf.glassWeight > 1e-4f) {
        wGlass = bsdf.coatAtten * bsdf.glassWeight;
    }

    float wSpec = 0.0f;
    float wDiff = 0.0f;
    if (bsdf.opaqueWeight > 1e-4f) {
        const float specMax = std::max({fSpecView.r, fSpecView.g, fSpecView.b});
        if (specMax > 1e-5f) {
            wSpec = bsdf.coatAtten * bsdf.opaqueWeight *
                    std::max(rec709Luminance(fSpecView), 0.02f * specMax);
        }
        const float diffMax =
            std::max({bsdf.diffuseColor.r, bsdf.diffuseColor.g, bsdf.diffuseColor.b});
        if (bsdf.metallic < 0.999f && diffMax > 1e-5f) {
            wDiff = bsdf.coatAtten * bsdf.opaqueWeight *
                    std::max(rec709Luminance(bsdf.diffuseColor), 0.02f * diffMax);
        }
    }

    const float wSum = wCoat + wSpec + wDiff + wGlass;
    if (wSum <= 1e-8f) {
        return bsdf;
    }

    const float invSum = 1.0f / wSum;
    bsdf.pCoat = wCoat * invSum;
    bsdf.pSpec = wSpec * invSum;
    bsdf.pDiff = wDiff * invSum;
    bsdf.pGlass = wGlass * invSum;
    bsdf.valid = true;
    bsdf.hasNonDeltaLobe = (bsdf.pCoat > 0.0f) || (bsdf.pSpec > 0.0f) || (bsdf.pDiff > 0.0f) ||
                           (bsdf.pGlass > 0.0f && !bsdf.isSmoothGlass);
    return bsdf;
}

/// Evaluates the non-delta reflection lobes of the Principled BSDF for `wo.z > 0, wi.z > 0`.
[[nodiscard]] glm::vec3 evalBsdf(const BsdfState& bsdf, const glm::vec3& wo,
                                 const glm::vec3& wi) noexcept {
    if (!bsdf.valid || !bsdf.hasNonDeltaLobe || wo.z <= 1e-6f || wi.z <= 1e-6f) {
        return glm::vec3{0.0f};
    }

    const glm::vec3 hSum = wo + wi;
    const float hLenSq = glm::dot(hSum, hSum);
    if (hLenSq <= 1e-12f) {
        return glm::vec3{0.0f};
    }
    const glm::vec3 h = hSum * core::simd::fastInvSqrt(hLenSq);
    const float vDotH = std::clamp(glm::dot(wo, h), 0.0f, 1.0f);
    const float invDenom = 1.0f / std::max(4.0f * wo.z * wi.z, 1e-8f);

    glm::vec3 f{0.0f};

    if (bsdf.pCoat > 0.0f) {
        const float fCoat = bsdf.clearcoat * fresnelSchlickScalar(vDotH, 0.04f);
        const float dCoat = ggxDAniso(h, bsdf.alphaCoat, bsdf.alphaCoat);
        const float gCoat = ggxG2Aniso(wo, wi, bsdf.alphaCoat, bsdf.alphaCoat);
        f += glm::vec3{fCoat * dCoat * gCoat * invDenom};
    }

    if (bsdf.pSpec > 0.0f) {
        const glm::vec3 fSpec = fresnelSchlick(vDotH, bsdf.f0);
        const float dSpec = ggxDAniso(h, bsdf.ax, bsdf.ay);
        const float gSpec = ggxG2Aniso(wo, wi, bsdf.ax, bsdf.ay);
        f += (bsdf.coatAtten * bsdf.opaqueWeight) * fSpec * (dSpec * gSpec * invDenom);
    }

    if (bsdf.pDiff > 0.0f) {
        f += (bsdf.coatAtten * bsdf.opaqueWeight * (1.0f / core::kPi)) * bsdf.diffuseColor;
    }

    if (bsdf.pGlass > 0.0f && !bsdf.isSmoothGlass) {
        const float fGlass = fresnelDielectric(vDotH, bsdf.etaI, bsdf.etaT);
        const float dGlass = ggxDAniso(h, bsdf.ax, bsdf.ay);
        const float gGlass = ggxG2Aniso(wo, wi, bsdf.ax, bsdf.ay);
        f += glm::vec3{(bsdf.coatAtten * bsdf.glassWeight) * fGlass * dGlass * gGlass * invDenom};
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
    if (hLenSq <= 1e-12f) {
        return 0.0f;
    }
    const glm::vec3 h = hSum * core::simd::fastInvSqrt(hLenSq);
    const float invFourCosO = 1.0f / std::max(4.0f * wo.z, 1e-8f);

    float pdf = 0.0f;

    if (bsdf.pCoat > 0.0f) {
        pdf += bsdf.pCoat * ggxG1Aniso(wo, bsdf.alphaCoat, bsdf.alphaCoat) *
               ggxDAniso(h, bsdf.alphaCoat, bsdf.alphaCoat) * invFourCosO;
    }

    if (bsdf.pSpec > 0.0f) {
        pdf += bsdf.pSpec * ggxG1Aniso(wo, bsdf.ax, bsdf.ay) * ggxDAniso(h, bsdf.ax, bsdf.ay) *
               invFourCosO;
    }

    if (bsdf.pDiff > 0.0f) {
        pdf += bsdf.pDiff * wi.z * (1.0f / core::kPi);
    }

    if (bsdf.pGlass > 0.0f && !bsdf.isSmoothGlass) {
        const float vDotH = std::clamp(glm::dot(wo, h), 0.0f, 1.0f);
        const float fGlass = fresnelDielectric(vDotH, bsdf.etaI, bsdf.etaT);
        pdf += bsdf.pGlass * fGlass * ggxG1Aniso(wo, bsdf.ax, bsdf.ay) *
               ggxDAniso(h, bsdf.ax, bsdf.ay) * invFourCosO;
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
        out.weight = f * (wi.z / pdf);
        out.isDelta = false;
        out.isTransmission = false;
        out.valid = isFiniteRgb(out.weight);
        return out;
    }

    // 2. Anisotropic GGX metallic/dielectric specular lobe
    if (uLobe < bsdf.pCoat + bsdf.pSpec) {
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
        out.weight = f * (wi.z / pdf);
        out.isDelta = false;
        out.isTransmission = false;
        out.valid = isFiniteRgb(out.weight);
        return out;
    }

    // 3. Lambertian diffuse lobe
    if (uLobe < bsdf.pCoat + bsdf.pSpec + bsdf.pDiff) {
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
        out.weight = f * (wi.z / pdf);
        out.isDelta = false;
        out.isTransmission = false;
        out.valid = isFiniteRgb(out.weight);
        return out;
    }

    // 4. Dielectric Transmission / Glass lobe (delta smooth or rough GGX microfacet)
    if (bsdf.pGlass <= 0.0f) {
        return out;
    }

    const float eta = bsdf.etaI / bsdf.etaT;
    const float lobeScale = (bsdf.coatAtten * bsdf.glassWeight) / bsdf.pGlass;
    const glm::vec3 transTint = bsdf.frontFace ? bsdf.baseColor : glm::vec3{1.0f};
    const float uFresnel = rng.nextFloat();

    if (bsdf.isSmoothGlass) {
        const float cosI = std::clamp(wo.z, 0.0f, 1.0f);
        const float f = fresnelDielectric(cosI, bsdf.etaI, bsdf.etaT);
        if (uFresnel < f) {
            out.wiLocal = glm::vec3{-wo.x, -wo.y, wo.z};
            out.weight = glm::vec3{lobeScale};
            out.pdf = 0.0f;
            out.isDelta = true;
            out.isTransmission = false;
            out.valid = true;
            return out;
        }
        const float sin2T = eta * eta * std::max(0.0f, 1.0f - cosI * cosI);
        if (sin2T >= 1.0f) {
            out.wiLocal = glm::vec3{-wo.x, -wo.y, wo.z};
            out.weight = glm::vec3{lobeScale};
            out.pdf = 0.0f;
            out.isDelta = true;
            out.isTransmission = false;
            out.valid = true;
            return out;
        }
        const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
        out.wiLocal = glm::vec3{-eta * wo.x, -eta * wo.y, -cosT};
        out.weight = transTint * lobeScale;
        out.pdf = 0.0f;
        out.isDelta = true;
        out.isTransmission = true;
        out.valid = true;
        return out;
    }

    // Rough / frosted dielectric GGX microfacet reflection & refraction
    const glm::vec3 h = sampleGgxVndfAniso(wo, bsdf.ax, bsdf.ay, u1, u2);
    const float vDotH = std::clamp(glm::dot(wo, h), 0.0f, 1.0f);
    const float f = fresnelDielectric(vDotH, bsdf.etaI, bsdf.etaT);

    if (uFresnel < f) {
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
            out.isDelta = true; // NEE does not evaluate on internal faces
            out.isTransmission = false;
            out.valid = isFiniteRgb(out.weight);
            return out;
        }
        const float pdf = pdfBsdf(bsdf, wo, wi);
        if (pdf <= 1e-8f || !std::isfinite(pdf)) {
            return out;
        }
        const glm::vec3 fVal = evalBsdf(bsdf, wo, wi);
        out.wiLocal = wi;
        out.pdf = pdf;
        out.weight = fVal * (wi.z / pdf);
        out.isDelta = false;
        out.isTransmission = false;
        out.valid = isFiniteRgb(out.weight);
        return out;
    }

    const float sin2T = eta * eta * std::max(0.0f, 1.0f - vDotH * vDotH);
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
        out.isDelta = true;
        out.isTransmission = false;
        out.valid = isFiniteRgb(out.weight);
        return out;
    }

    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
    glm::vec3 wi = (eta * vDotH - cosT) * h - eta * wo;
    const float wiLenSq = glm::dot(wi, wi);
    if (wiLenSq <= 1e-12f) {
        return out;
    }
    wi *= core::simd::fastInvSqrt(wiLenSq);
    if (wi.z >= -1e-6f) {
        return out;
    }

    const float g1 = std::max(ggxG1Aniso(wo, bsdf.ax, bsdf.ay), 1e-6f);
    const float g2 = ggxG2Aniso(wo, wi, bsdf.ax, bsdf.ay);
    out.wiLocal = wi;
    out.weight = transTint * (lobeScale * (g2 / g1));
    out.pdf = 0.0f;
    out.isDelta = true; // Transmitted ray: NEE only samples upper hemisphere -> w_mis = 1.0
    out.isTransmission = true;
    out.valid = isFiniteRgb(out.weight);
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
    SamplerGrid samplerGrid{};

    uint32_t spp = 1;
    uint32_t maxBounces = 8;
    uint32_t rrDepth = 3;
    float fireflyClamp = 10.0f;
    bool neeLightsActive = false;
    bool neeHdriActive = false;
    float lightSelectPdf = 1.0f;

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
                             core::simd::fastNormalize(camTopLeft + sx * camStepU + sy * camStepV)};
        }
        return core::Ray{camTopLeft + sx * camStepU + sy * camStepV, camForward};
    }
};

/// Evaluates Next-Event Estimation (direct lighting with Power-Heuristic MIS) for one explicit
/// `CompiledLight`.
[[nodiscard]] glm::vec3 evalDirectLightSample(const PathRenderContext& ctx, const SceneHit& hit,
                                              const BsdfState& bsdf, const glm::vec3& T,
                                              const glm::vec3& B, const glm::vec3& N,
                                              const glm::vec3& woLocal, const CompiledLight& light,
                                              float pSelect, float rayBias, Pcg32Rng& rng,
                                              uint64_t& rayCount) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;

    glm::vec3 wiWorld{0.0f};
    float shadowMaxT = std::numeric_limits<float>::infinity();
    glm::vec3 lightRadiance = light.radiance;
    float geomWeight = 1.0f;
    float areaLightSolidAnglePdf = 0.0f;
    bool isAreaLight = false;

    if (light.type == scene::LightType::Point) {
        glm::vec3 targetPos = light.position;
        if (light.radius > 1e-5f) {
            const glm::vec3 toCenter = light.position - hit.position;
            const float centerDistSq = glm::dot(toCenter, toCenter);
            if (centerDistSq <= light.radius * light.radius + 1e-6f) {
                return glm::vec3{0.0f};
            }
            const glm::vec3 wAxis = -toCenter * core::simd::fastInvSqrt(centerDistSq);
            glm::vec3 uAxis{};
            glm::vec3 vAxis{};
            buildPixarOnb(wAxis, uAxis, vAxis);
            const float z = rng.nextFloat();
            const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            const float phi = core::kTwoPi * rng.nextFloat();
            const glm::vec3 hemiDir =
                uAxis * (r * std::cos(phi)) + vAxis * (r * std::sin(phi)) + wAxis * z;
            targetPos = light.position + hemiDir * light.radius;
        }
        const glm::vec3 toLight = targetPos - hit.position;
        const float distSq = glm::dot(toLight, toLight);
        if (distSq < 1e-8f) {
            return glm::vec3{0.0f};
        }
        const float invDist = core::simd::fastInvSqrt(distSq);
        const float dist = distSq * invDist;
        wiWorld = toLight * invDist;
        shadowMaxT = dist - 2.0f * rayBias;
        geomWeight = 1.0f / (distSq * pSelect);
    } else if (light.type == scene::LightType::Directional) {
        wiWorld = light.dirToLight;
        if (light.angularRadiusRad > 1e-5f) {
            const float clampedHalfAngle =
                std::clamp(light.angularRadiusRad, 0.0f, 0.49f * core::kPi);
            const float cosMax = std::cos(clampedHalfAngle);
            const float cosAlpha = 1.0f - rng.nextFloat() * (1.0f - cosMax);
            const float sinAlpha = std::sqrt(std::max(0.0f, 1.0f - cosAlpha * cosAlpha));
            const float phi = core::kTwoPi * rng.nextFloat();
            glm::vec3 uAxis{};
            glm::vec3 vAxis{};
            buildPixarOnb(light.dirToLight, uAxis, vAxis);
            wiWorld = core::simd::fastNormalize(uAxis * (sinAlpha * std::cos(phi)) +
                                                vAxis * (sinAlpha * std::sin(phi)) +
                                                light.dirToLight * cosAlpha);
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
        if (distSq < 1e-8f) {
            return glm::vec3{0.0f};
        }
        const float invDist = core::simd::fastInvSqrt(distSq);
        const float dist = distSq * invDist;
        wiWorld = toLight * invDist;

        const float cosLightRaw = glm::dot(light.emitNormal, -wiWorld);
        if (!light.doubleSided && cosLightRaw <= 1e-6f) {
            return glm::vec3{0.0f};
        }
        const float cosLight = light.doubleSided ? std::abs(cosLightRaw) : cosLightRaw;
        if (cosLight <= 1e-6f) {
            return glm::vec3{0.0f};
        }

        const float safeArea = std::max(light.area, light.width * light.height);
        if (safeArea <= 1e-8f) {
            return glm::vec3{0.0f};
        }

        shadowMaxT = dist - 2.0f * rayBias;
        areaLightSolidAnglePdf = (distSq / (safeArea * cosLight)) * pSelect;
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

    if (config.enableShadows && shadowMaxT > rayBias) {
        const core::Ray shadowRay{hit.position + hit.geometricNormal * rayBias, wiWorld};
        if (traceShadowOccluded(snapshot, shadowRay, rayBias, shadowMaxT, config.useBvh,
                                rayCount)) {
            return glm::vec3{0.0f};
        }
    }

    float misW = 1.0f;
    if (isAreaLight) {
        const float pBsdf = pdfBsdf(bsdf, woLocal, wiLocal);
        misW = misPowerHeuristic(areaLightSolidAnglePdf, pBsdf);
    }

    return f * lightRadiance * (wiLocal.z * geomWeight * misW);
}

/// Traces a single Monte Carlo path starting from `primaryRay` and returns linear HDR radiance.
[[nodiscard]] glm::vec3 tracePath(const PathRenderContext& ctx, const core::Ray& primaryRay,
                                  Pcg32Rng& rng, uint64_t& rayCount,
                                  PrimaryAov* outPrimaryAov = nullptr) noexcept {
    if (outPrimaryAov != nullptr) {
        *outPrimaryAov = PrimaryAov{};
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
    float prevBsdfPdf = 0.0f;
    // Path-space roughness regularization (Filter Glossy, Kaplanyan & Dachsbacher 2013):
    // floors indirect GGX roughness after diffuse/rough bounces to eliminate SDS fireflies while
    // keeping primary camera reflections and crystal-clear glass refractions 100% sharp.
    float pathMinRoughness = 0.0f;
    bool hitPrimaryGeometry = false;
    float primaryHitT = 0.0f;

    auto addRadiance = [&](const glm::vec3& contrib, uint32_t bounceIdx) noexcept {
        if (!isFiniteRgb(contrib)) {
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
        const SceneHit hit =
            traceClosest(snapshot, ray, kBaseRayBias, std::numeric_limits<float>::infinity(),
                         config.useBvh, rayCount);

        // Test direct intersection against rectangular Area lights closer than scene geometry.
        if (!areaLights.empty()) {
            const float maxLightT = hit.hit ? hit.t : std::numeric_limits<float>::infinity();
            const AreaLightHit lightHit =
                intersectAreaLights(snapshot, areaLights, ray, kBaseRayBias, maxLightT);
            if (lightHit.hit && lightHit.light != nullptr) {
                if (!aovCaptured) {
                    const glm::vec3 facingEmitNormal =
                        (glm::dot(lightHit.light->emitNormal, ray.dir) < 0.0f)
                            ? lightHit.light->emitNormal
                            : -lightHit.light->emitNormal;
                    outPrimaryAov->albedo = sanitizeClamp01(lightHit.light->radiance);
                    outPrimaryAov->normal = facingEmitNormal;
                    aovCaptured = true;
                }
                float misW = 1.0f;
                if (bounce > 0u && !prevWasDelta && ctx.neeLightsActive) {
                    const float safeArea = std::max(lightHit.light->area,
                                                    lightHit.light->width * lightHit.light->height);
                    const float pLight =
                        (lightHit.t * lightHit.t) / std::max(safeArea * lightHit.cosLight, 1e-8f);
                    const float pNee = pLight * ctx.lightSelectPdf;
                    misW = misPowerHeuristic(prevBsdfPdf, pNee);
                }
                addRadiance(throughput * lightHit.light->radiance * misW, bounce);
                break;
            }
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
                const float pEnv = evalHdriImportancePdf(snapshot, config, ray.dir);
                misW = misPowerHeuristic(prevBsdfPdf, pEnv);
            }
            addRadiance(throughput * envRad * misW, bounce);
            break;
        }

        if (bounce == 0u) {
            hitPrimaryGeometry = true;
            primaryHitT = hit.t;
        }

        const CompiledObject& obj = *hit.object;
        const scene::Material& mat = obj.material;

        // Beer-Lambert volume absorption when traveling INSIDE a transmissive object.
        if (!hit.frontFace && config.enableRefractions && mat.transmission > 1e-4f &&
            mat.volumeAttenuationDistance > 0.0f && std::isfinite(mat.volumeAttenuationDistance)) {
            const glm::vec3 safeTint =
                glm::clamp(mat.volumeAttenuationColor, glm::vec3{1e-4f}, glm::vec3{1.0f});
            const glm::vec3 sigmaA = -glm::log(safeTint) / mat.volumeAttenuationDistance;
            throughput *= glm::exp(-sigmaA * hit.t);
        }

        // Evaluate surface textures & shading frame.
        glm::vec3 baseColor = mat.albedo;
        glm::vec3 emission =
            glm::max(mat.emission, glm::vec3{0.0f}) * std::max(mat.emissiveStrength, 0.0f);
        float rawRoughness = mat.roughness;
        float metallic = mat.metallic;
        glm::vec3 N = hit.normal;

        if (hit.hasTexCoord) {
            const size_t texCount = snapshot.textures.size();
            if (obj.albedoTexIndex >= 0 && static_cast<size_t>(obj.albedoTexIndex) < texCount) {
                const glm::vec4 sampled =
                    snapshot.textures[static_cast<size_t>(obj.albedoTexIndex)]->sampleBilinear(
                        hit.texCoord);
                baseColor *= glm::max(glm::vec3{sampled}, glm::vec3{0.0f});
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
                rawRoughness *= mr.g;
                metallic *= mr.b;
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
                    const glm::vec3 meshT = glm::vec3{hit.tangent};
                    const glm::vec3 meshB = glm::cross(N, meshT) * hit.tangent.w;
                    glm::vec3 perturbed = meshT * tsN.x + meshB * tsN.y + N * tsN.z;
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
                            const float blendA =
                                (denom > 1e-5f) ? std::clamp((0.05f - dotGeom) / denom, 0.0f, 1.0f)
                                                : 1.0f;
                            perturbed = glm::mix(perturbed, safeRef, blendA);
                            const float bLenSq = glm::dot(perturbed, perturbed);
                            perturbed = (bLenSq > kZeroNormalSqEps)
                                            ? (perturbed * core::simd::fastInvSqrt(bLenSq))
                                            : safeRef;
                        }
                        const float dotRay = glm::dot(perturbed, ray.dir);
                        if (dotRay > 0.0f) {
                            const float refDotRay = glm::dot(hit.normal, ray.dir);
                            const float denom = dotRay - refDotRay;
                            const float blendA =
                                (denom > 1e-5f) ? std::clamp(dotRay / denom, 0.0f, 1.0f) : 1.0f;
                            perturbed = glm::mix(perturbed, hit.normal, blendA);
                            const float bLenSq = glm::dot(perturbed, perturbed);
                            perturbed = (bLenSq > kZeroNormalSqEps)
                                            ? (perturbed * core::simd::fastInvSqrt(bLenSq))
                                            : hit.normal;
                        }
                        N = perturbed;
                    }
                }
            }
        }

        const float effTransmission = config.enableRefractions ? mat.transmission : 0.0f;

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

        // Build orthonormal shading tangent frame (T, B, N) and rotate by anisotropyRotationDeg.
        glm::vec3 T{};
        glm::vec3 B{};
        if (hit.hasTangent) {
            T = glm::vec3{hit.tangent} - N * glm::dot(N, glm::vec3{hit.tangent});
            const float tLenSq = glm::dot(T, T);
            if (tLenSq > kZeroNormalSqEps && std::isfinite(tLenSq)) {
                T *= core::simd::fastInvSqrt(tLenSq);
                B = glm::cross(N, T) * hit.tangent.w;
            } else {
                buildPixarOnb(N, T, B);
            }
        } else {
            buildPixarOnb(N, T, B);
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
        if (woLocal.z <= 1e-5f) {
            woLocal.z = 1e-4f;
            woLocal = core::simd::fastNormalize(woLocal);
        }

        const float regRoughness =
            (bounce > 0u) ? std::max(rawRoughness, pathMinRoughness) : rawRoughness;
        const float regCoatRoughness = (bounce > 0u)
                                           ? std::max(mat.clearcoatRoughness, pathMinRoughness)
                                           : mat.clearcoatRoughness;
        const BsdfState bsdf =
            buildBsdfState(baseColor, metallic, regRoughness, mat.anisotropy, mat.clearcoat,
                           regCoatRoughness, effTransmission, mat.ior, hit.frontFace, woLocal);

        // Self-emission on exterior/non-internal surfaces (evaluated even if albedo is black).
        if (!bsdf.isInternalGlass && std::max({emission.r, emission.g, emission.b}) > 0.0f) {
            addRadiance(throughput * emission, bounce);
        }

        if (!bsdf.valid) {
            captureHitAov();
            break;
        }

        const float rayBias = kBaseRayBias * (1.0f + hit.t * 1e-3f);

        // Next-Event Estimation (NEE) + Power-Heuristic MIS for non-delta exterior hits.
        if (!bsdf.isInternalGlass && config.enableNextEventEstimation && bsdf.hasNonDeltaLobe) {
            glm::vec3 direct{0.0f};

            if (ctx.neeLightsActive) {
                const size_t lightCount = snapshot.compiledLights.size();
                if (lightCount <= kDirectLightLoopCutoff) {
                    for (size_t i = 0; i < lightCount; ++i) {
                        direct += evalDirectLightSample(ctx, hit, bsdf, T, B, N, woLocal,
                                                        snapshot.compiledLights[i], 1.0f, rayBias,
                                                        rng, rayCount);
                    }
                } else {
                    const size_t picked = std::min(
                        static_cast<size_t>(rng.nextFloat() * static_cast<float>(lightCount)),
                        lightCount - 1u);
                    direct += evalDirectLightSample(ctx, hit, bsdf, T, B, N, woLocal,
                                                    snapshot.compiledLights[picked],
                                                    ctx.lightSelectPdf, rayBias, rng, rayCount);
                }
            }

            if (ctx.neeHdriActive) {
                const glm::vec2 uEnv = rng.next2D();
                float envPdf = 0.0f;
                const glm::vec3 wiWorld =
                    sampleHdriImportance(snapshot, config, uEnv.x, uEnv.y, envPdf);
                if (envPdf > 1e-8f && glm::dot(wiWorld, hit.geometricNormal) > 1e-6f) {
                    const glm::vec3 wiLocal{glm::dot(wiWorld, T), glm::dot(wiWorld, B),
                                            glm::dot(wiWorld, N)};
                    if (wiLocal.z > 1e-6f) {
                        const glm::vec3 f = evalBsdf(bsdf, woLocal, wiLocal);
                        if (std::max({f.r, f.g, f.b}) > 1e-8f) {
                            const bool occluded =
                                config.enableShadows &&
                                traceShadowOccluded(
                                    snapshot,
                                    core::Ray{hit.position + hit.geometricNormal * rayBias,
                                              wiWorld},
                                    rayBias, std::numeric_limits<float>::infinity(), config.useBvh,
                                    rayCount);
                            if (!occluded) {
                                const glm::vec3 envRad =
                                    sampleEnvironmentRadiance(snapshot, config, wiWorld);
                                const float pBsdf = pdfBsdf(bsdf, woLocal, wiLocal);
                                const float wMis = misPowerHeuristic(envPdf, pBsdf);
                                direct += f * envRad * ((wiLocal.z / envPdf) * wMis);
                            }
                        }
                    }
                }
            }

            addRadiance(throughput * direct, bounce);
        }

        if (bounce >= ctx.maxBounces) {
            captureHitAov();
            break;
        }

        // Sample BSDF for next path segment.
        const BsdfSample sample = sampleBsdf(bsdf, woLocal, rng);
        if (!sample.valid) {
            captureHitAov();
            break;
        }

        const glm::vec3 wiWorld = core::simd::fastNormalize(
            T * sample.wiLocal.x + B * sample.wiLocal.y + N * sample.wiLocal.z);
        const float dotGeom = glm::dot(wiWorld, hit.geometricNormal);
        if (sample.isTransmission) {
            if (dotGeom >= 0.0f) {
                captureHitAov();
                break;
            }
        } else {
            if (dotGeom <= 0.0f) {
                captureHitAov();
                break;
            }
        }

        throughput *= sample.weight;
        if (!isFiniteRgb(throughput)) {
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

        const glm::vec3 nextOrigin = sample.isTransmission
                                         ? (hit.position - hit.geometricNormal * rayBias)
                                         : (hit.position + hit.geometricNormal * rayBias);
        ray = core::Ray{nextOrigin, wiWorld};
        prevWasDelta = sample.isDelta;
        prevBsdfPdf = sample.pdf;
        if (!sample.isDelta) {
            pathMinRoughness =
                std::max(pathMinRoughness, std::clamp(regRoughness * 0.70f, 0.30f, 0.65f));
        }
    }

    if (hitPrimaryGeometry && config.enableFog && std::isfinite(config.fogDensity) &&
        config.fogDensity > 0.0f) {
        float fogDist = primaryHitT;
        if (snapshot.camera.projection == scene::ProjectionType::Orthographic) {
            fogDist = std::max(0.0f, primaryHitT + snapshot.camera.orthoNear);
        }
        const float fogFactor =
            std::clamp(1.0f - core::simd::fastExpNeg(config.fogDensity * fogDist), 0.0f, 1.0f);
        radiance = glm::mix(radiance, glm::max(config.fogColor, glm::vec3{0.0f}), fogFactor);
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
    // Estimate Framebuffer (16 B/px) + float3 accumulation buffer (12 B/px) = 28 B/px.
    // When denoising is enabled, add engine AOV + variance moment accumulators (32 B/px) +
    // Framebuffer AOV + variance storage (28 B/px) = +60 B/px (88 B/px total).
    const uint64_t estimatedBytesPerPixel = config.enableDenoise ? 88ULL : 28ULL;
    if (pixelCount64 * estimatedBytesPerPixel > kMaxRenderMemoryBytes) {
        return core::Result<void>::err(
            "Cannot start render: resolution exceeds 8 GiB memory budget.");
    }

    bool expected = false;
    if (!m_running.compare_exchange_strong(expected, true, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
        return core::Result<void>::err("Cannot start render: a render is already in progress.");
    }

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

    // Join any previously finished coordinator thread before starting a new render.
    wait();

    try {
        const auto renderBeginTime = std::chrono::steady_clock::now();

        targetFramebuffer.resizeAndClear(config.width, config.height, config.backgroundColor,
                                         config.exposure, config.acesToneMap);
        targetFramebuffer.clearAuxBuffers();

        const uint32_t clampedTileSize = std::clamp(config.tileSize, kMinTileSize, kMaxTileSize);
        const uint32_t tilesX = 1u + (config.width - 1u) / clampedTileSize;
        const uint32_t tilesY = 1u + (config.height - 1u) / clampedTileSize;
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

        const auto setupEndTime = std::chrono::steady_clock::now();
        const double setupMs =
            std::chrono::duration<double, std::milli>(setupEndTime - renderBeginTime).count();

        m_cancelRequested.store(false, std::memory_order_release);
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
        }

        scene::Framebuffer* framebufferPtr = &targetFramebuffer;
        m_coordinatorThread = std::thread([this, snap = std::move(snapshot), cfg = config,
                                           framebufferPtr, tileList = std::move(tiles),
                                           batchList = std::move(batches), clampedSpp,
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
                ctx.spp = clampedSpp;
                ctx.maxBounces = std::min(cfg.pathTracerBounces, kHardMaxBounces);
                ctx.rrDepth = cfg.russianRouletteDepth;
                ctx.fireflyClamp = (std::isfinite(cfg.fireflyClamp) && cfg.fireflyClamp > 0.0f)
                                       ? cfg.fireflyClamp
                                       : 0.0f;
                ctx.neeLightsActive =
                    cfg.enableNextEventEstimation && !snap->compiledLights.empty();
                ctx.lightSelectPdf = (snap->compiledLights.size() <= kDirectLightLoopCutoff)
                                         ? 1.0f
                                         : (1.0f / static_cast<float>(snap->compiledLights.size()));
                ctx.neeHdriActive =
                    cfg.enableNextEventEstimation && cfg.enableHdriImportanceSampling &&
                    !skyLut.fogOverridesSky && snap->environmentTexIndex >= 0 &&
                    static_cast<size_t>(snap->environmentTexIndex) < snap->textures.size() &&
                    snap->hdriImportance.valid();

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
                std::vector<glm::vec2> accMoments;
                if (cfg.enableDenoise) {
                    accAlbedo.assign(totalPixels, glm::vec3{0.0f});
                    accNormal.assign(totalPixels, glm::vec3{0.0f});
                    accMoments.assign(totalPixels, glm::vec2{0.0f});
                }

                const uint32_t tileCount = static_cast<uint32_t>(tileList.size());
                const uint32_t hwThreads = std::max(1u, std::thread::hardware_concurrency());
                const uint32_t requestedThreads =
                    (cfg.threadCount > 0u) ? cfg.threadCount : hwThreads;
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
                    const bool singleCenterRay = (ctx.spp == 1u && !ctx.dofActive);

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
                                    singleCenterRay ? PerPixelSampleState{}
                                                    : makePerPixelSampleState(
                                                          px, py, ctx.samplerGrid, ctx.dofActive);

                                const size_t fbIdx = accumRow + px;
                                glm::vec3& accPixel = accum[fbIdx];
                                for (uint32_t s = batch.sampleStart; s < batch.sampleEnd; ++s) {
                                    const glm::vec2 sub =
                                        singleCenterRay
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
                                        accPixel += sampleRad;
                                        accAlbedo[fbIdx] += sampleAov.albedo;
                                        accNormal[fbIdx] += sampleAov.normal;
                                        const float lum = 0.2126f * sampleRad.r +
                                                          0.7152f * sampleRad.g +
                                                          0.0722f * sampleRad.b;
                                        const float yPerceptual = std::sqrt(lum / (1.0f + lum));
                                        accMoments[fbIdx].x += yPerceptual;
                                        accMoments[fbIdx].y += yPerceptual * yPerceptual;
                                    } else {
                                        accPixel += tracePath(ctx, primary, rng, tileRays, nullptr);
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
                                            ? (avgN * core::simd::fastInvSqrt(nLenSq))
                                            : glm::vec3{0.0f};
                                    if (samplesSoFar >= 2u) {
                                        const float meanY = accMoments[fbIdx].x * invSamplesSoFar;
                                        const float meanY2 = accMoments[fbIdx].y * invSamplesSoFar;
                                        const float sampleVar =
                                            std::max(0.0f, meanY2 - meanY * meanY);
                                        tileVariance[tileRow + tx] = sampleVar * invSamplesSoFar;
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

                        m_raysCast.fetch_add(tileRays, std::memory_order_release);
                        m_samplesEvaluated.fetch_add(tileSamples, std::memory_order_release);
                        if (tilePixels > 0u) {
                            m_pixelsCompleted.fetch_add(tilePixels, std::memory_order_release);
                        }
                        if (aborted) {
                            break;
                        }

                        framebufferPtr->writeTile(tile.x0, tile.y0, tile.width, tile.height,
                                                  tileLinear, cfg.exposure, cfg.acesToneMap);
                        if constexpr (kWriteAux) {
                            framebufferPtr->writeAuxTile(tile.x0, tile.y0, tile.width, tile.height,
                                                         tileAlbedo, tileNormal, tileVariance);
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

                if (numThreads == 1u) {
                    for (const PassBatch& batch : batchList) {
                        if (m_cancelRequested.load(std::memory_order_acquire)) {
                            break;
                        }
                        nextTile.store(0u, std::memory_order_relaxed);
                        runPassTiles(batch);

                        const auto now = std::chrono::steady_clock::now();
                        const double elapsed =
                            std::chrono::duration<double, std::milli>(now - renderBeginTime)
                                .count();
                        std::scoped_lock lock(m_stateMutex);
                        m_progress.elapsedMs = elapsed;
                    }
                } else {
                    std::mutex passMutex;
                    std::condition_variable cvStart;
                    std::condition_variable cvDone;
                    uint32_t generation = 0u;
                    uint32_t activeWorkers = 0u;
                    bool stopWorkers = false;
                    PassBatch currentBatch{};
                    std::string workerError;

                    const uint32_t helperCount = numThreads - 1u;
                    std::vector<std::thread> helpers;
                    helpers.reserve(helperCount);

                    struct WorkerJoinGuard {
                        std::mutex& mtx;
                        std::condition_variable& startCv;
                        uint32_t& gen;
                        bool& stop;
                        std::vector<std::thread>& threads;
                        ~WorkerJoinGuard() noexcept {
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
                    } joinGuard{passMutex, cvStart, generation, stopWorkers, helpers};

                    for (uint32_t w = 0u; w < helperCount; ++w) {
                        helpers.emplace_back([&]() {
                            uint32_t seenGen = 0u;
                            for (;;) {
                                PassBatch batch{};
                                {
                                    std::unique_lock<std::mutex> lock(passMutex);
                                    cvStart.wait(lock, [&]() {
                                        return generation != seenGen || stopWorkers;
                                    });
                                    if (stopWorkers) {
                                        break;
                                    }
                                    seenGen = generation;
                                    batch = currentBatch;
                                }
                                try {
                                    runPassTiles(batch);
                                } catch (const std::exception& ex) {
                                    {
                                        std::scoped_lock lock(passMutex);
                                        if (workerError.empty()) {
                                            workerError = ex.what();
                                        }
                                    }
                                    m_cancelRequested.store(true, std::memory_order_release);
                                } catch (...) {
                                    {
                                        std::scoped_lock lock(passMutex);
                                        if (workerError.empty()) {
                                            workerError = "Unknown worker error";
                                        }
                                    }
                                    m_cancelRequested.store(true, std::memory_order_release);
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

                    for (const PassBatch& batch : batchList) {
                        if (m_cancelRequested.load(std::memory_order_acquire)) {
                            break;
                        }
                        nextTile.store(0u, std::memory_order_relaxed);
                        {
                            std::scoped_lock lock(passMutex);
                            currentBatch = batch;
                            activeWorkers = helperCount;
                            ++generation;
                        }
                        cvStart.notify_all();

                        // Coordinator participates as worker #0 for full core utilization.
                        runPassTiles(batch);

                        {
                            std::unique_lock<std::mutex> lock(passMutex);
                            cvDone.wait(lock, [&]() { return activeWorkers == 0u; });
                        }

                        if (!workerError.empty()) {
                            std::scoped_lock lock(m_stateMutex);
                            m_progress.state = RenderState::Failed;
                            m_progress.errorMessage =
                                std::string{"Path tracer worker failed: "} + workerError;
                            break;
                        }

                        const auto now = std::chrono::steady_clock::now();
                        const double elapsed =
                            std::chrono::duration<double, std::milli>(now - renderBeginTime)
                                .count();
                        std::scoped_lock lock(m_stateMutex);
                        m_progress.elapsedMs = elapsed;
                    }
                }

                // Release path accumulation buffers before denoising so peak RAM stays minimal.
                accum = {};
                accAlbedo = {};
                accNormal = {};
                accMoments = {};

                // Optional edge-preserving À-Trous / bilateral denoise pass on completion.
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
                        framebufferPtr->applyEdgePreservingDenoise(
                            cfg.exposure, cfg.acesToneMap, cfg.denoisePasses, cfg.denoiseStrength);
                        std::scoped_lock lock(m_stateMutex);
                        m_progress.finalizing = false;
                    }
                }
            } catch (const std::exception& ex) {
                std::scoped_lock lock(m_stateMutex);
                m_progress.state = RenderState::Failed;
                m_progress.errorMessage = std::string{"Path tracer failed: "} + ex.what();
            } catch (...) {
                std::scoped_lock lock(m_stateMutex);
                m_progress.state = RenderState::Failed;
                m_progress.errorMessage = "Path tracer failed with unknown exception.";
            }
        });

        threadLaunched = true;
    } catch (const std::exception& ex) {
        std::string errMsg = std::string{"Failed to start path tracer render: "} + ex.what();
        {
            std::scoped_lock lock(m_stateMutex);
            m_progress.state = RenderState::Failed;
            m_progress.errorMessage = errMsg;
        }
        return core::Result<void>::err(std::move(errMsg));
    }

    return core::Result<void>::ok();
}

void PathTracerCpuEngine::cancel() noexcept {
    m_cancelRequested.store(true, std::memory_order_release);
}

void PathTracerCpuEngine::wait() {
    if (m_coordinatorThread.joinable()) {
        m_coordinatorThread.join();
    }
}

RenderProgress PathTracerCpuEngine::progress() const {
    RenderProgress out;
    std::scoped_lock lock(m_stateMutex);
    out = m_progress;
    out.tilesCompleted = m_tilesCompleted.load(std::memory_order_acquire);
    out.raysCast = m_raysCast.load(std::memory_order_acquire);
    out.samplesEvaluated = m_samplesEvaluated.load(std::memory_order_acquire);
    out.pixelsCompleted = m_pixelsCompleted.load(std::memory_order_acquire);
    return out;
}

} // namespace rs::render::pathtracer
