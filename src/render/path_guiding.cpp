#include "render/path_guiding.hpp"

#include "core/math.hpp"
#include "core/simd.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace rs::render {

namespace {

constexpr float kBaseRayBias = 1e-4f;
constexpr float kBiasedRayTMin = 1e-7f;
constexpr float kZeroNormalSqEps = 1e-30f;
constexpr size_t kMinObjectsForBvh = 8u;
constexpr uint32_t kMaxWorkerThreads = 256u;
constexpr size_t kSkyLutSize = 512u;
constexpr size_t kDirectLightLoopCutoff = 4u;
constexpr size_t kInvalidLightIndex = std::numeric_limits<size_t>::max();
constexpr uint32_t kMaxAlphaPassThroughs = 32u;
constexpr uint32_t kMaxTrainBounces = 6u;
constexpr float kMaxGuidingSampleLum = 1e5f;
constexpr double kMinValidCellRadiance = 1e-6;
constexpr double kNeighborSmoothWeight = 0.05;
constexpr double kUniformFloorFraction = 0.02;
constexpr float kWave2GuidingMix = 0.5f;
constexpr float kMaxGridCoord = 2.0e9f;

[[nodiscard]] inline bool isFiniteVec3(const glm::vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline float maxAbsComponent(const glm::vec3& v) noexcept {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

[[nodiscard]] inline float maxComponent(const glm::vec3& v) noexcept {
    return std::max({v.x, v.y, v.z});
}

[[nodiscard]] inline glm::vec3
sanitizeNonNegVec3(const glm::vec3& v, const glm::vec3& fallback = glm::vec3{0.0f}) noexcept {
    return glm::vec3{
        (std::isfinite(v.x) && v.x >= 0.0f) ? v.x : fallback.x,
        (std::isfinite(v.y) && v.y >= 0.0f) ? v.y : fallback.y,
        (std::isfinite(v.z) && v.z >= 0.0f) ? v.z : fallback.z,
    };
}

[[nodiscard]] inline glm::vec3 sanitizeClamp01(const glm::vec3& rgb) noexcept {
    if (!isFiniteVec3(rgb)) {
        return glm::vec3{0.0f};
    }
    return glm::clamp(rgb, glm::vec3{0.0f}, glm::vec3{1.0f});
}

[[nodiscard]] inline float rec709Luminance(const glm::vec3& rgb) noexcept {
    return glm::dot(rgb, glm::vec3{0.2126f, 0.7152f, 0.0722f});
}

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

[[nodiscard]] inline glm::vec3 makeFallbackTangent(const glm::vec3& n) noexcept {
    const glm::vec3 ref =
        (std::abs(n.y) < 0.999f) ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{0.0f, 0.0f, -1.0f};
    return safeNormalize(glm::cross(ref, n), glm::vec3{1.0f, 0.0f, 0.0f});
}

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

[[nodiscard]] inline glm::vec3 fresnelSchlick(float cosTheta, const glm::vec3& f0) noexcept {
    const float m = std::clamp(1.0f - cosTheta, 0.0f, 1.0f);
    const float m2 = m * m;
    const float m5 = m2 * m2 * m;
    return f0 + (glm::vec3{1.0f} - f0) * m5;
}

[[nodiscard]] inline float fresnelDielectric(float cosThetaI, float etaI, float etaT) noexcept {
    const float cosI = std::clamp(cosThetaI, 0.0f, 1.0f);
    const float sinI2 = std::max(0.0f, 1.0f - cosI * cosI);
    const float eta = etaI / etaT;
    const float sinT2 = eta * eta * sinI2;
    if (sinT2 >= 1.0f) {
        return 1.0f;
    }
    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sinT2));
    const float rParl = (etaT * cosI - etaI * cosT) / std::max(etaT * cosI + etaI * cosT, 1e-8f);
    const float rPerp = (etaI * cosI - etaT * cosT) / std::max(etaI * cosI + etaT * cosT, 1e-8f);
    return std::clamp(0.5f * (rParl * rParl + rPerp * rPerp), 0.0f, 1.0f);
}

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

// ============================================================================
// Deterministic PCG-32 PRNG & Sampling Primitives
// ============================================================================

[[nodiscard]] inline uint32_t pcgHash(uint32_t input) noexcept {
    const uint32_t state = input * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

class Pcg32Rng {
public:
    Pcg32Rng(uint32_t px, uint32_t py, uint32_t sampleIdx, uint32_t wave) noexcept {
        const uint32_t h0 = pcgHash(px ^ pcgHash(py + 0x9e3779b9u));
        const uint32_t h1 = pcgHash(sampleIdx ^ pcgHash(wave * 0x517cc1b7u + 0x85ebca6bu));
        const uint64_t initState =
            (static_cast<uint64_t>(pcgHash(h0 ^ h1 ^ 0x601d1e5au)) << 32u) |
            static_cast<uint64_t>(pcgHash(h0 + h1 * 0x27d4eb2du + wave + 1u));
        const uint64_t initSeq =
            (static_cast<uint64_t>(pcgHash(px * 0x27d4eb2du ^ sampleIdx ^ (wave * 0x9e3779b1u)))
             << 32u) |
            static_cast<uint64_t>(pcgHash(py * 0x165667b1u ^ (sampleIdx + 17u) ^ (wave + 31u)));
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

[[nodiscard]] inline uint32_t sampleCdfIndex(const float* cdf, uint32_t count, float u) noexcept {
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
    return lo;
}

[[nodiscard]] inline uint32_t sampleCdfIndexWithSub(const float* cdf, uint32_t count, float u,
                                                    float& outSub) noexcept {
    const uint32_t lo = sampleCdfIndex(cdf, count, u);
    const float c0 = cdf[lo];
    const float c1 = cdf[lo + 1u];
    const float dc = c1 - c0;
    outSub = (dc > 1e-12f) ? std::clamp((u - c0) / dc, 0.0f, 0.999999f) : 0.5f;
    return lo;
}

[[nodiscard]] inline glm::vec2 sampleConcentricDisk(glm::vec2 u01) noexcept {
    const float sx = 2.0f * u01.x - 1.0f;
    const float sy = 2.0f * u01.y - 1.0f;
    if (sx == 0.0f && sy == 0.0f) {
        return glm::vec2{0.0f, 0.0f};
    }

    constexpr float kPiOver4 = core::kPi * 0.25f;
    constexpr float kPiOver2 = core::kPi * 0.5f;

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

[[nodiscard]] inline glm::vec3 sampleCosineHemisphere(float u1, float u2) noexcept {
    const glm::vec2 disk = sampleConcentricDisk(glm::vec2{u1, u2});
    const float z = std::sqrt(std::max(0.0f, 1.0f - disk.x * disk.x - disk.y * disk.y));
    return glm::vec3{disk.x, disk.y, z};
}

// ============================================================================
// Guiding Spatial Hash Lookup, Sampling & PDF Evaluation
// ============================================================================

[[nodiscard]] inline bool computeCellIndex(const PathGuidingField& field, const glm::vec3& worldPos,
                                           uint32_t& outCellIdx) noexcept {
    if (!isFiniteVec3(worldPos)) {
        return false;
    }
    const glm::vec3 rel = (worldPos - field.origin) * field.invCellSize;
    if (!isFiniteVec3(rel) || maxAbsComponent(rel) > kMaxGridCoord) {
        return false;
    }
    const int32_t ix = static_cast<int32_t>(std::floor(rel.x));
    const int32_t iy = static_cast<int32_t>(std::floor(rel.y));
    const int32_t iz = static_cast<int32_t>(std::floor(rel.z));
    outCellIdx = PathGuidingField::hashCell(ix, iy, iz);
    return true;
}

[[nodiscard]] inline float evalGuidingPdf(const GuidingCell& cell,
                                          const glm::vec3& worldDir) noexcept {
    if (cell.valid == 0u) {
        return 0.0f;
    }
    const uint32_t bin = PathGuidingField::dirToBin(worldDir);
    const float pmf = std::max(0.0f, cell.cdf[bin + 1u] - cell.cdf[bin]);
    const float pdf = pmf * (16.0f / core::kPi);
    return (std::isfinite(pdf) && pdf > 0.0f) ? pdf : 0.0f;
}

[[nodiscard]] inline glm::vec3 sampleGuidingDirection(const GuidingCell& cell, float uPick,
                                                      float u1, float u2, uint32_t& outBin,
                                                      float& outPdf) noexcept {
    const float uClamped = std::clamp(uPick, 0.0f, 0.99999994f);
    const uint32_t bin = sampleCdfIndex(cell.cdf, kGuidingBinCount, uClamped);
    const float pmf = std::max(0.0f, cell.cdf[bin + 1u] - cell.cdf[bin]);
    const uint32_t bx = bin % kGuidingGridDim;
    const uint32_t by = bin / kGuidingGridDim;
    const float safeU1 = std::clamp(u1, 0.0f, 0.999999f);
    const float safeU2 = std::clamp(u2, 0.0f, 0.999999f);
    const glm::vec2 uv{
        (static_cast<float>(bx) + safeU1) / static_cast<float>(kGuidingGridDim),
        (static_cast<float>(by) + safeU2) / static_cast<float>(kGuidingGridDim),
    };
    const float pdf = pmf * (16.0f / core::kPi);
    outBin = bin;
    outPdf = (std::isfinite(pdf) && pdf > 0.0f) ? pdf : 0.0f;
    return PathGuidingField::equalAreaUvToDir(uv);
}

[[nodiscard]] inline float evalScatterPdf(const GuidingCell* guidingCell, const glm::vec3& N,
                                          const glm::vec3& wiWorld) noexcept {
    const float cosTheta = glm::dot(wiWorld, N);
    if (cosTheta <= 1e-6f || !std::isfinite(cosTheta)) {
        return 0.0f;
    }
    const float pCos = cosTheta * (1.0f / core::kPi);
    if (guidingCell != nullptr && guidingCell->valid != 0u) {
        const float pGuide = evalGuidingPdf(*guidingCell, wiWorld);
        return (1.0f - kWave2GuidingMix) * pCos + kWave2GuidingMix * pGuide;
    }
    return pCos;
}

// ============================================================================
// Environment & HDRI Sampling (matching PathTracerCpuEngine)
// ============================================================================

struct SkyLut {
    bool useGradient = false;
    bool fogOverridesSky = false;
    glm::vec3 flatColor{0.0f};
    std::array<glm::vec3, kSkyLutSize + 1u> table{};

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

        for (size_t i = 0u; i <= kSkyLutSize; ++i) {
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
    if (snapshot.environmentTexIndex < 0 ||
        static_cast<size_t>(snapshot.environmentTexIndex) >= snapshot.textures.size()) {
        return glm::vec3{0.0f};
    }
    const auto& envTexPtr = snapshot.textures[static_cast<size_t>(snapshot.environmentTexIndex)];
    if (!envTexPtr || !envTexPtr->valid()) {
        return glm::vec3{0.0f};
    }
    const float intensity = std::isfinite(config.environmentIntensity)
                                ? std::max(0.0f, config.environmentIntensity)
                                : 1.0f;
    const glm::vec3 sampled =
        envTexPtr->sampleEnvironment(rayDir, config.environmentRotationDeg) * intensity;
    return sanitizeNonNegVec3(sampled);
}

[[nodiscard]] inline glm::vec3 sampleBackground(const SceneSnapshot& snapshot,
                                                const RenderConfig& config, const SkyLut& skyLut,
                                                const glm::vec3& rayDir) noexcept {
    if (snapshot.environmentTexIndex >= 0 && !skyLut.fogOverridesSky &&
        static_cast<size_t>(snapshot.environmentTexIndex) < snapshot.textures.size()) {
        const auto& envTexPtr =
            snapshot.textures[static_cast<size_t>(snapshot.environmentTexIndex)];
        if (envTexPtr && envTexPtr->valid()) {
            return sampleEnvironmentRadiance(snapshot, config, rayDir);
        }
    }
    return skyLut.evaluate(rayDir.y);
}

[[nodiscard]] inline glm::vec3 sampleHdriImportance(const SceneSnapshot& snapshot,
                                                    const RenderConfig& config, float u1, float u2,
                                                    float& outPdf) noexcept {
    const HdriImportanceTable& table = snapshot.hdriImportance;
    if (!table.valid()) {
        outPdf = 0.0f;
        return glm::vec3{0.0f, 1.0f, 0.0f};
    }

    float subY = 0.5f;
    const uint32_t y = sampleCdfIndexWithSub(table.marginalCdf.data(), table.height, u1, subY);

    const float* rowCdf = table.conditionalCdf.data() +
                          static_cast<size_t>(y) * (static_cast<size_t>(table.width) + 1u);
    float subX = 0.5f;
    const uint32_t x = sampleCdfIndexWithSub(rowCdf, table.width, u2, subX);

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

// ============================================================================
// Ray Traversal, Area Light Hits & Alpha-Aware Shadow Transmittance
// ============================================================================

struct SceneHit {
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec3 geometricNormal{0.0f, 1.0f, 0.0f};
    glm::vec2 texCoord{0.0f, 0.0f};
    bool frontFace = true;
    bool isMesh = false;
    bool hasTexCoord = false;
    uint32_t objectIndex = 0u;
    uint32_t triangleIndex = 0u;
    const CompiledObject* object = nullptr;
};

struct LocalObjectHit {
    float t = 0.0f;
    glm::vec3 localShadingNormal{0.0f, 1.0f, 0.0f};
    glm::vec3 localGeometricNormal{0.0f, 1.0f, 0.0f};
    glm::vec2 texCoord{0.0f, 0.0f};
    uint32_t triangleIndex = 0u;
    bool frontFace = true;
    bool isMesh = false;
    bool hasTexCoord = false;
};

struct AreaLightHit {
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    float cosLight = 0.0f;
    const CompiledLight* light = nullptr;
};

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
        const auto& meshPtr = snapshot.meshes[static_cast<size_t>(obj.meshIndex)];
        if (!meshPtr) {
            return false;
        }
        const scene::TriangleMesh& mesh = *meshPtr;
        const scene::MeshHit mhit = mesh.intersectLocalClosest(localRay, tMin, tMax);
        if (!mhit.hit || mhit.t < tMin || mhit.t > tMax) {
            return false;
        }
        outHit.t = mhit.t;
        outHit.localShadingNormal = mhit.shadingNormal;
        outHit.localGeometricNormal = mhit.geometricNormal;
        outHit.texCoord = mhit.texCoord;
        outHit.triangleIndex = mhit.triangleIndex;
        outHit.frontFace = mhit.frontFace;
        outHit.isMesh = true;
        outHit.hasTexCoord = mesh.hasTexCoords;
        return true;
    }

    const scene::LocalHit localHit =
        scene::intersectUnitPrimitive(obj.primitive, localRay, tMin, tMax);
    if (!localHit.hit || localHit.t < tMin || localHit.t > tMax) {
        return false;
    }

    outHit.t = localHit.t;
    outHit.localShadingNormal = localHit.normal;
    outHit.localGeometricNormal = localHit.normal;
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
        const auto& meshPtr = snapshot.meshes[static_cast<size_t>(obj.meshIndex)];
        return meshPtr ? meshPtr->intersectLocalAnyHit(localRay, tMin, tMax) : false;
    }

    float hitT = 0.0f;
    bool frontFace = true;
    return scene::intersectUnitPrimitiveShadow(obj.primitive, localRay, tMin, tMax, hitT,
                                               frontFace) &&
           hitT >= tMin && hitT <= tMax;
}

[[nodiscard]] SceneHit traceClosest(const SceneSnapshot& snapshot, const core::Ray& worldRay,
                                    float tMin, float tMax, bool useBvh) noexcept {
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
        for (size_t b = 0u; b < blockCount; ++b) {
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

[[nodiscard]] bool traceShadowOccluded(const SceneSnapshot& snapshot, const core::Ray& shadowRay,
                                       float tMin, float tMax, bool useBvh) noexcept {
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
    for (size_t b = 0u; b < blockCount; ++b) {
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
        const float cosLightRaw = -denom;
        if (!light.doubleSided && cosLightRaw <= 1e-6f) {
            continue;
        }
        const float cosLight = light.doubleSided ? std::abs(cosLightRaw) : cosLightRaw;
        if (cosLight <= 1e-6f) {
            continue;
        }

        const float hitT = glm::dot(light.position - ray.origin, light.emitNormal) / denom;
        if (hitT < tMin || hitT >= best.t) {
            continue;
        }

        const glm::vec3 p = ray.at(hitT) - light.position;
        const float u = glm::dot(p, light.axisU);
        const float v = glm::dot(p, light.axisV);
        if (std::abs(u) <= 0.5f * light.width && std::abs(v) <= 0.5f * light.height) {
            best.hit = true;
            best.t = hitT;
            best.cosLight = cosLight;
            best.light = &light;
        }
    }
    return best;
}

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

[[nodiscard]] float traceShadowTransmittance(const SceneSnapshot& snapshot,
                                             const std::vector<size_t>& areaLightIndices,
                                             const core::Ray& shadowRay, float tMin, float tMax,
                                             bool useBvh, size_t excludeAreaLightIndex) noexcept {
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
        return traceShadowOccluded(snapshot, shadowRay, tMin, tMax, useBvh) ? 0.0f : 1.0f;
    }

    float transmittance = 1.0f;
    core::Ray curRay = shadowRay;
    float curTMin = tMin;
    float remainingT = tMax;

    for (uint32_t step = 0u; step <= kMaxAlphaPassThroughs; ++step) {
        const SceneHit sh = traceClosest(snapshot, curRay, curTMin, remainingT, useBvh);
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
// Emissive Geometry Sampling & Next-Event Estimation
// ============================================================================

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

[[nodiscard]] bool sampleEmissiveEmitterPoint(const SceneSnapshot& snapshot, Pcg32Rng& rng,
                                              EmissivePointSample& out) noexcept {
    const EmissiveTable& table = snapshot.emissiveTable;
    if (!table.valid()) {
        return false;
    }

    const uint32_t emitterCount = static_cast<uint32_t>(table.emitters.size());
    const float uPick = std::clamp(rng.nextFloat(), 0.0f, 0.99999994f);
    const uint32_t emitterIdx = sampleCdfIndex(table.cdf.data(), emitterCount, uPick);
    if (emitterIdx >= emitterCount) {
        return false;
    }
    const EmissiveEmitter& emitter = table.emitters[emitterIdx];
    if (!(emitter.pmf > 0.0f) || !(emitter.invAreaOrScale > 0.0f) ||
        emitter.objectIndex >= snapshot.objects.size()) {
        return false;
    }

    const CompiledObject& emObj = snapshot.objects[emitter.objectIndex];
    const float uPart = rng.nextFloat();
    const glm::vec2 uSurf = rng.next2D();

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
            constexpr float kConeSideFrac = 0.6909830056f;
            constexpr float kConeNormalY = 0.4472135955f;
            constexpr float kConeRadialScale = 0.8944271910f;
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
        const auto& emTex = snapshot.textures[static_cast<size_t>(emObj.emissiveTexIndex)];
        if (emTex) {
            const glm::vec4 s = emTex->sampleBilinear(sampleUv);
            lightRadiance *= sanitizeNonNegVec3(glm::vec3{s});
        }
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
    if (maxComponent(lightRadiance) <= 1e-9f) {
        return false;
    }

    float lightMetallic =
        std::isfinite(emMat.metallic) ? std::clamp(emMat.metallic, 0.0f, 1.0f) : 0.0f;
    if (hasSampleUv && emObj.metallicRoughnessTexIndex >= 0 &&
        static_cast<size_t>(emObj.metallicRoughnessTexIndex) < snapshot.textures.size()) {
        const auto& mrTex = snapshot.textures[static_cast<size_t>(emObj.metallicRoughnessTexIndex)];
        if (mrTex) {
            const glm::vec4 mr = mrTex->sampleBilinear(sampleUv);
            if (std::isfinite(mr.b)) {
                lightMetallic = std::clamp(lightMetallic * mr.b, 0.0f, 1.0f);
            }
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

struct TrainingContext {
    const SceneSnapshot* snapshot = nullptr;
    const RenderConfig* config = nullptr;
    const SkyLut* skyLut = nullptr;
    const std::vector<size_t>* areaLightIndices = nullptr;
    const PathGuidingField* wave1Field = nullptr;
    uint32_t maxBounces = 0u;
    bool neeLightsActive = false;
    bool neeEmissiveActive = false;
    bool neeHdriActive = false;
    float lightSelectPdf = 1.0f;
};

[[nodiscard]] glm::vec3
evalTrainingDirectLightSample(const TrainingContext& ctx, const SceneHit& hit, const glm::vec3& N,
                              const glm::vec3& diffuseAlbedo, size_t lightIndex, float pSelect,
                              float rayBias, bool isTerminalBounce, const GuidingCell* guidingCell,
                              Pcg32Rng& rng) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const CompiledLight& light = snapshot.compiledLights[lightIndex];

    const glm::vec3 lightRadiance = sanitizeNonNegVec3(light.radiance);
    if (maxComponent(lightRadiance) <= 1e-9f) {
        return glm::vec3{0.0f};
    }

    glm::vec3 wiWorld{0.0f};
    float shadowMaxT = std::numeric_limits<float>::infinity();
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
                const glm::vec2 disk = sampleConcentricDisk(rng.next2D()) * light.radius;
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
    const float cosTheta = glm::dot(wiWorld, N);
    if (cosTheta <= 1e-6f) {
        return glm::vec3{0.0f};
    }

    float shadowTrans = 1.0f;
    if (config.enableShadows && shadowMaxT > kBiasedRayTMin) {
        const core::Ray shadowRay{hit.position + hit.geometricNormal * rayBias, wiWorld};
        const size_t excludeIdx = isAreaLight ? lightIndex : kInvalidLightIndex;
        shadowTrans =
            traceShadowTransmittance(snapshot, *ctx.areaLightIndices, shadowRay, kBiasedRayTMin,
                                     shadowMaxT, config.useBvh, excludeIdx);
        if (shadowTrans <= 0.0f) {
            return glm::vec3{0.0f};
        }
    }

    float misW = 1.0f;
    if (isAreaLight && !isTerminalBounce && config.enableShadows) {
        const float pScatter = evalScatterPdf(guidingCell, N, wiWorld);
        misW = misPowerHeuristic(areaLightSolidAnglePdf, pScatter);
    }

    const glm::vec3 f = diffuseAlbedo * (1.0f / core::kPi);
    const glm::vec3 contrib = f * lightRadiance * (cosTheta * geomWeight * misW * shadowTrans);
    return isFiniteVec3(contrib) ? glm::max(contrib, glm::vec3{0.0f}) : glm::vec3{0.0f};
}

[[nodiscard]] glm::vec3 evalTrainingEmissiveNee(const TrainingContext& ctx, const SceneHit& hit,
                                                const glm::vec3& N, const glm::vec3& diffuseAlbedo,
                                                float rayBias, bool isTerminalBounce,
                                                const GuidingCell* guidingCell,
                                                Pcg32Rng& rng) noexcept {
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
    const float cosTheta = glm::dot(wiWorld, N);
    if (cosTheta <= 1e-6f) {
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
                                                       kInvalidLightIndex);
                if (shadowTrans <= 0.0f) {
                    return glm::vec3{0.0f};
                }
            }
        }
    }

    float misW = 1.0f;
    if (!isTerminalBounce && config.enableShadows) {
        const float pScatter = evalScatterPdf(guidingCell, N, wiWorld);
        misW = misPowerHeuristic(pNee, pScatter);
    }

    const glm::vec3 f = diffuseAlbedo * (1.0f / core::kPi);
    const glm::vec3 contrib = f * lightRadiance * ((cosTheta / pNee) * misW * shadowTrans);
    return isFiniteVec3(contrib) ? glm::max(contrib, glm::vec3{0.0f}) : glm::vec3{0.0f};
}

[[nodiscard]] glm::vec3 evalTrainingHdriNee(const TrainingContext& ctx, const SceneHit& hit,
                                            const glm::vec3& N, const glm::vec3& diffuseAlbedo,
                                            float rayBias, bool isTerminalBounce,
                                            const GuidingCell* guidingCell,
                                            Pcg32Rng& rng) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;

    const glm::vec2 uEnv = rng.next2D();
    float envPdf = 0.0f;
    const glm::vec3 wiWorld = sampleHdriImportance(snapshot, config, uEnv.x, uEnv.y, envPdf);
    if (envPdf <= 1e-8f || glm::dot(wiWorld, hit.geometricNormal) <= 1e-6f) {
        return glm::vec3{0.0f};
    }
    const float cosTheta = glm::dot(wiWorld, N);
    if (cosTheta <= 1e-6f) {
        return glm::vec3{0.0f};
    }

    float shadowTrans = 1.0f;
    if (config.enableShadows) {
        const core::Ray shadowRay{hit.position + hit.geometricNormal * rayBias, wiWorld};
        shadowTrans = traceShadowTransmittance(
            snapshot, *ctx.areaLightIndices, shadowRay, kBiasedRayTMin,
            std::numeric_limits<float>::infinity(), config.useBvh, kInvalidLightIndex);
        if (shadowTrans <= 0.0f) {
            return glm::vec3{0.0f};
        }
    }

    const glm::vec3 envRad = sampleEnvironmentRadiance(snapshot, config, wiWorld);
    float misW = 1.0f;
    if (!isTerminalBounce && config.enableShadows) {
        const float pScatter = evalScatterPdf(guidingCell, N, wiWorld);
        misW = misPowerHeuristic(envPdf, pScatter);
    }

    const glm::vec3 f = diffuseAlbedo * (1.0f / core::kPi);
    const glm::vec3 contrib = f * envRad * ((cosTheta / envPdf) * misW * shadowTrans);
    return isFiniteVec3(contrib) ? glm::max(contrib, glm::vec3{0.0f}) : glm::vec3{0.0f};
}

[[nodiscard]] glm::vec3 evalTrainingNee(const TrainingContext& ctx, const SceneHit& hit,
                                        const glm::vec3& N, const glm::vec3& diffuseAlbedo,
                                        float rayBias, bool isTerminalBounce,
                                        const GuidingCell* guidingCell, Pcg32Rng& rng) noexcept {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    glm::vec3 direct{0.0f};

    if (ctx.neeLightsActive) {
        const size_t lightCount = snapshot.compiledLights.size();
        if (lightCount <= kDirectLightLoopCutoff) {
            for (size_t lightIdx = 0u; lightIdx < lightCount; ++lightIdx) {
                const glm::vec3 c =
                    evalTrainingDirectLightSample(ctx, hit, N, diffuseAlbedo, lightIdx, 1.0f,
                                                  rayBias, isTerminalBounce, guidingCell, rng);
                if (isFiniteVec3(c)) {
                    direct += glm::max(c, glm::vec3{0.0f});
                }
            }
        } else {
            const size_t picked =
                std::min(static_cast<size_t>(rng.nextFloat() * static_cast<float>(lightCount)),
                         lightCount - 1u);
            const glm::vec3 c = evalTrainingDirectLightSample(ctx, hit, N, diffuseAlbedo, picked,
                                                              ctx.lightSelectPdf, rayBias,
                                                              isTerminalBounce, guidingCell, rng);
            if (isFiniteVec3(c)) {
                direct += glm::max(c, glm::vec3{0.0f});
            }
        }
    }

    if (ctx.neeEmissiveActive) {
        const glm::vec3 c = evalTrainingEmissiveNee(ctx, hit, N, diffuseAlbedo, rayBias,
                                                    isTerminalBounce, guidingCell, rng);
        if (isFiniteVec3(c)) {
            direct += glm::max(c, glm::vec3{0.0f});
        }
    }

    if (ctx.neeHdriActive) {
        const glm::vec3 c = evalTrainingHdriNee(ctx, hit, N, diffuseAlbedo, rayBias,
                                                isTerminalBounce, guidingCell, rng);
        if (isFiniteVec3(c)) {
            direct += glm::max(c, glm::vec3{0.0f});
        }
    }

    return direct;
}

// ============================================================================
// Online Training Path Tracing & Backward Radiance Propagation
// ============================================================================

struct PathVertex {
    glm::vec3 emission{0.0f};
    glm::vec3 directNee{0.0f};
    glm::vec3 bounceWeight{0.0f};
    float emissionMisW = 1.0f;
    float splatWeight = 0.0f;
    uint16_t cellIdx = 0u;
    uint8_t binIdx = 0u;
    bool recordGuiding = false;
};

struct Splat {
    uint16_t cellIdx = 0u;
    uint8_t binIdx = 0u;
    uint8_t pad = 0u;
    float radiance = 0.0f;
};

void traceTrainingPath(const TrainingContext& ctx, const core::Ray& primaryRay,
                       const PathGuidingField& spatialGrid, Pcg32Rng& rng,
                       std::vector<Splat>& outSplats) {
    const SceneSnapshot& snapshot = *ctx.snapshot;
    const RenderConfig& config = *ctx.config;
    const SkyLut& skyLut = *ctx.skyLut;
    const auto& areaLights = *ctx.areaLightIndices;

    std::array<PathVertex, kMaxTrainBounces + 1u> vertices{};
    uint32_t vertexCount = 0u;

    core::Ray ray = primaryRay;
    bool prevWasDelta = true;
    float prevScatterPdf = 0.0f;
    glm::vec3 terminalRad{0.0f};
    float terminalMisW = 1.0f;

    for (uint32_t bounce = 0u; bounce <= ctx.maxBounces; ++bounce) {
        SceneHit hit{};
        AreaLightHit lightHit{};
        float accumT = 0.0f;
        bool hitAreaLight = false;
        uint32_t alphaPassThroughs = 0u;

        for (;;) {
            const float stepTMin =
                (bounce == 0u && alphaPassThroughs == 0u) ? kBaseRayBias : kBiasedRayTMin;
            hit = traceClosest(snapshot, ray, stepTMin, std::numeric_limits<float>::infinity(),
                               config.useBvh);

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

            break;
        }

        if (hitAreaLight) {
            const float totalT = accumT + lightHit.t;
            float misW = 1.0f;
            if (bounce > 0u && !prevWasDelta && ctx.neeLightsActive) {
                if (!config.enableShadows) {
                    misW = 0.0f;
                } else {
                    const float safeArea = std::max(lightHit.light->area,
                                                    lightHit.light->width * lightHit.light->height);
                    const float pLight =
                        (totalT * totalT) / std::max(safeArea * lightHit.cosLight, 1e-8f);
                    const float pNee = pLight * ctx.lightSelectPdf;
                    misW = misPowerHeuristic(prevScatterPdf, pNee);
                }
            }
            terminalRad = sanitizeNonNegVec3(lightHit.light->radiance);
            terminalMisW = misW;
            break;
        }

        if (!hit.hit || hit.object == nullptr) {
            const glm::vec3 envRad = sampleBackground(snapshot, config, skyLut, ray.dir);
            float misW = 1.0f;
            if (bounce > 0u && !prevWasDelta && ctx.neeHdriActive) {
                if (!config.enableShadows) {
                    misW = 0.0f;
                } else {
                    const float pEnv = evalHdriImportancePdf(snapshot, config, ray.dir);
                    misW = misPowerHeuristic(prevScatterPdf, pEnv);
                }
            }
            terminalRad = sanitizeNonNegVec3(envRad);
            terminalMisW = misW;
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

        glm::vec3 baseColor = sanitizeNonNegVec3(mat.albedo);
        const float safeEmissiveStrength =
            (std::isfinite(mat.emissiveStrength) && mat.emissiveStrength >= 0.0f)
                ? mat.emissiveStrength
                : 0.0f;
        glm::vec3 emission = sanitizeNonNegVec3(mat.emission) * safeEmissiveStrength;
        float rawRoughness =
            std::isfinite(mat.roughness) ? std::clamp(mat.roughness, 0.0f, 1.0f) : 0.5f;
        float metallic = std::isfinite(mat.metallic) ? std::clamp(mat.metallic, 0.0f, 1.0f) : 0.0f;

        if (hit.hasTexCoord) {
            const size_t texCount = snapshot.textures.size();
            if (obj.albedoTexIndex >= 0 && static_cast<size_t>(obj.albedoTexIndex) < texCount) {
                const auto& albedoTex = snapshot.textures[static_cast<size_t>(obj.albedoTexIndex)];
                if (albedoTex) {
                    const glm::vec4 sampled = albedoTex->sampleBilinear(hit.texCoord);
                    baseColor *= sanitizeNonNegVec3(glm::vec3{sampled});
                }
            }
            if (obj.emissiveTexIndex >= 0 && static_cast<size_t>(obj.emissiveTexIndex) < texCount) {
                const auto& emissiveTex =
                    snapshot.textures[static_cast<size_t>(obj.emissiveTexIndex)];
                if (emissiveTex) {
                    const glm::vec4 sampled = emissiveTex->sampleBilinear(hit.texCoord);
                    emission *= sanitizeNonNegVec3(glm::vec3{sampled});
                }
            }
            if (obj.metallicRoughnessTexIndex >= 0 &&
                static_cast<size_t>(obj.metallicRoughnessTexIndex) < texCount) {
                const auto& mrTex =
                    snapshot.textures[static_cast<size_t>(obj.metallicRoughnessTexIndex)];
                if (mrTex) {
                    const glm::vec4 mr = mrTex->sampleBilinear(hit.texCoord);
                    const float mrG = std::isfinite(mr.g) ? mr.g : 1.0f;
                    const float mrB = std::isfinite(mr.b) ? mr.b : 1.0f;
                    rawRoughness = std::clamp(rawRoughness * mrG, 0.0f, 1.0f);
                    metallic = std::clamp(metallic * mrB, 0.0f, 1.0f);
                }
            }
        }
        baseColor = sanitizeClamp01(baseColor);

        const float glassWeight = (1.0f - metallic) * effTransmission;
        const bool isDielectricHit = (glassWeight > 1e-4f);
        const bool isInternalExit = !hit.frontFace && isDielectricHit;

        glm::vec3 hitEmission{0.0f};
        float emissionMisW = 1.0f;
        if (!isInternalExit && maxComponent(emission) > 1e-9f) {
            hitEmission = emission;
            if (bounce > 0u && !prevWasDelta && ctx.neeEmissiveActive) {
                const float cosLight = std::abs(glm::dot(hit.geometricNormal, -ray.dir));
                const float pNee = evalEmissiveHitNeePdf(snapshot, hit, cosLight);
                if (pNee > 0.0f) {
                    emissionMisW =
                        config.enableShadows ? misPowerHeuristic(prevScatterPdf, pNee) : 0.0f;
                }
            }
        }

        const glm::vec3 N = ensureValidShadingNormal(hit.geometricNormal, -ray.dir, hit.normal);
        const float hitMaxCoord = maxAbsComponent(hit.position);
        const float posScale = std::isfinite(hitMaxCoord) ? std::max(1.0f, hitMaxCoord) : 1.0f;
        const float rayBias = kBaseRayBias * posScale;
        const bool isTerminalBounce = (bounce >= ctx.maxBounces);

        PathVertex& vtx = vertices[vertexCount++];
        vtx = PathVertex{};
        vtx.emission = hitEmission;
        vtx.emissionMisW = emissionMisW;

        // Smooth dielectric glass pass-through/reflection so windows and glass panels transmit
        // light cleanly into occluded interiors during path guiding training.
        if (isInternalExit || (isDielectricHit && glassWeight > 0.5f && rawRoughness < 0.25f)) {
            if (isTerminalBounce) {
                break;
            }
            const float safeIor = std::isfinite(mat.ior) ? std::max(mat.ior, 1.0001f) : 1.5f;
            const float etaI = hit.frontFace ? 1.0f : safeIor;
            const float etaT = hit.frontFace ? safeIor : 1.0f;
            const float eta = etaI / etaT;
            const glm::vec3 woWorld = -ray.dir;
            const float cosI = std::clamp(glm::dot(woWorld, N), 0.0f, 1.0f);
            const float sin2T = eta * eta * std::max(0.0f, 1.0f - cosI * cosI);
            const float fresnel = fresnelDielectric(cosI, etaI, etaT);

            glm::vec3 atten{1.0f};
            if (isInternalExit) {
                const glm::vec3 sigmaA = computeMediumSigmaA(mat);
                if (maxComponent(sigmaA) > 0.0f && std::isfinite(hit.t) && hit.t > 0.0f) {
                    atten *= glm::exp(-sigmaA * hit.t);
                }
            } else {
                atten *= glassWeight;
            }

            bool isTransmission = false;
            glm::vec3 wiWorld{0.0f};
            if (!config.enableReflections) {
                if (sin2T >= 1.0f || fresnel >= 1.0f) {
                    break;
                }
                const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
                wiWorld = safeNormalize(eta * (-woWorld) + (eta * cosI - cosT) * N, -N);
                atten *= (1.0f - fresnel);
                if (hit.frontFace) {
                    atten *= baseColor;
                }
                isTransmission = true;
            } else if (sin2T >= 1.0f || rng.nextFloat() < fresnel) {
                wiWorld = safeNormalize(2.0f * cosI * N - woWorld, N);
                isTransmission = false;
            } else {
                const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
                wiWorld = safeNormalize(eta * (-woWorld) + (eta * cosI - cosT) * N, -N);
                if (hit.frontFace) {
                    atten *= baseColor;
                }
                isTransmission = true;
            }

            const float dotGeom = glm::dot(wiWorld, hit.geometricNormal);
            if (isTransmission) {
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

            vtx.bounceWeight = sanitizeNonNegVec3(atten);
            const glm::vec3 nextOrigin = isTransmission
                                             ? (hit.position - hit.geometricNormal * rayBias)
                                             : (hit.position + hit.geometricNormal * rayBias);
            ray = core::Ray{nextOrigin, wiWorld};
            prevWasDelta = true;
            prevScatterPdf = 0.0f;
            continue;
        }

        // Smooth mirror conductor bounce so mirror-bounced indirect light guides diffuse surfaces.
        if (config.enableReflections && metallic > 0.5f && rawRoughness < 0.10f) {
            if (isTerminalBounce) {
                break;
            }
            const glm::vec3 woWorld = -ray.dir;
            const float cosI = std::clamp(glm::dot(woWorld, N), 0.0f, 1.0f);
            glm::vec3 wiWorld = safeNormalize(2.0f * cosI * N - woWorld, N);
            const float dotGeom = glm::dot(wiWorld, hit.geometricNormal);
            if (dotGeom <= 1e-6f) {
                wiWorld = safeNormalize(wiWorld + (1e-3f - dotGeom) * hit.geometricNormal,
                                        hit.geometricNormal);
            }
            vtx.bounceWeight = sanitizeNonNegVec3(fresnelSchlick(cosI, baseColor));
            ray = core::Ray{hit.position + hit.geometricNormal * rayBias, wiWorld};
            prevWasDelta = true;
            prevScatterPdf = 0.0f;
            continue;
        }

        // Diffuse / rough exterior surface vertex: evaluate NEE + sample bounce direction.
        uint32_t cellIdx = 0u;
        const bool hasCell = computeCellIndex(spatialGrid, hit.position, cellIdx);
        const GuidingCell* guidingCell = nullptr;
        if (!isTerminalBounce && ctx.wave1Field != nullptr && hasCell) {
            const GuidingCell& cand = ctx.wave1Field->cells[cellIdx];
            if (cand.valid != 0u) {
                guidingCell = &cand;
            }
        }

        if (maxComponent(baseColor) > 1e-4f && config.enableNextEventEstimation) {
            vtx.directNee = evalTrainingNee(ctx, hit, N, baseColor, rayBias, isTerminalBounce,
                                            guidingCell, rng);
        }

        if (isTerminalBounce || maxComponent(baseColor) <= 1e-4f) {
            break;
        }

        const glm::vec3 T = makeFallbackTangent(N);
        const glm::vec3 B = glm::cross(N, T);

        if (guidingCell != nullptr) {
            glm::vec3 wiWorld{0.0f};
            float pGuide = 0.0f;
            uint32_t sampledBin = 0u;
            bool hasGuidedBin = false;

            if (rng.nextFloat() < kWave2GuidingMix) {
                const float uPick = rng.nextFloat();
                const glm::vec2 uSub = rng.next2D();
                wiWorld =
                    sampleGuidingDirection(*guidingCell, uPick, uSub.x, uSub.y, sampledBin, pGuide);
                hasGuidedBin = true;
            } else {
                const glm::vec2 uCos = rng.next2D();
                const glm::vec3 wiLocal = sampleCosineHemisphere(uCos.x, uCos.y);
                wiWorld = safeNormalize(T * wiLocal.x + B * wiLocal.y + N * wiLocal.z, N);
                pGuide = evalGuidingPdf(*guidingCell, wiWorld);
            }

            const float cosTheta = glm::dot(wiWorld, N);
            if (cosTheta <= 1e-6f || glm::dot(wiWorld, hit.geometricNormal) <= 1e-6f) {
                break;
            }

            const float pCos = cosTheta * (1.0f / core::kPi);
            const float pMix = (1.0f - kWave2GuidingMix) * pCos + kWave2GuidingMix * pGuide;
            if (!(pMix > 1e-12f) || !std::isfinite(pMix)) {
                break;
            }

            const float splatWeight = cosTheta / (core::kPi * pMix);
            if (!std::isfinite(splatWeight) || !(splatWeight > 0.0f)) {
                break;
            }

            vtx.splatWeight = splatWeight;
            vtx.bounceWeight = baseColor * splatWeight;
            if (hasCell) {
                vtx.cellIdx = static_cast<uint16_t>(cellIdx);
                vtx.binIdx = static_cast<uint8_t>(
                    hasGuidedBin ? sampledBin : PathGuidingField::dirToBin(wiWorld));
                vtx.recordGuiding = true;
            }

            prevScatterPdf = pMix;
            prevWasDelta = false;
            ray = core::Ray{hit.position + hit.geometricNormal * rayBias, wiWorld};
        } else {
            const glm::vec2 uCos = rng.next2D();
            const glm::vec3 wiLocal = sampleCosineHemisphere(uCos.x, uCos.y);
            const glm::vec3 wiWorld =
                safeNormalize(T * wiLocal.x + B * wiLocal.y + N * wiLocal.z, N);
            const float cosTheta = glm::dot(wiWorld, N);
            if (cosTheta <= 1e-6f || glm::dot(wiWorld, hit.geometricNormal) <= 1e-6f) {
                break;
            }

            vtx.splatWeight = 1.0f;
            vtx.bounceWeight = baseColor;
            if (hasCell) {
                vtx.cellIdx = static_cast<uint16_t>(cellIdx);
                vtx.binIdx = static_cast<uint8_t>(PathGuidingField::dirToBin(wiWorld));
                vtx.recordGuiding = true;
            }

            prevScatterPdf = cosTheta * (1.0f / core::kPi);
            prevWasDelta = false;
            ray = core::Ray{hit.position + hit.geometricNormal * rayBias, wiWorld};
        }
    }

    // Propagate received incident radiance backward along the path and splat into directional bins.
    glm::vec3 incomingTrue = sanitizeNonNegVec3(terminalRad);
    glm::vec3 incomingMis = sanitizeNonNegVec3(terminalRad * terminalMisW);

    for (uint32_t rev = vertexCount; rev > 0u; --rev) {
        const PathVertex& vtx = vertices[rev - 1u];

        if (vtx.recordGuiding) {
            const float lum = rec709Luminance(incomingTrue);
            if (std::isfinite(lum) && lum > 0.0f) {
                const float weightedLum = std::min(lum, kMaxGuidingSampleLum) * vtx.splatWeight;
                if (std::isfinite(weightedLum) && weightedLum > 0.0f) {
                    outSplats.push_back(Splat{vtx.cellIdx, vtx.binIdx, 0u, weightedLum});
                }
            }
        }

        const glm::vec3 reflected = vtx.bounceWeight * incomingMis;
        incomingTrue = sanitizeNonNegVec3(vtx.emission + vtx.directNee + reflected);
        incomingMis =
            sanitizeNonNegVec3(vtx.emission * vtx.emissionMisW + vtx.directNee + reflected);
    }
}

void normalizeHistogramIntoField(const std::vector<double>& hist,
                                 PathGuidingField& field) noexcept {
    field.validCellCount = 0u;

    constexpr double kSelfShare = 1.0 - kNeighborSmoothWeight;
    constexpr double kNeighborShare = 0.25 * kNeighborSmoothWeight;

    for (uint32_t cellIdx = 0u; cellIdx < kGuidingCellCount; ++cellIdx) {
        GuidingCell& cell = field.cells[cellIdx];
        const size_t base = static_cast<size_t>(cellIdx) * static_cast<size_t>(kGuidingBinCount);

        double rawSum = 0.0;
        for (uint32_t binIdx = 0u; binIdx < kGuidingBinCount; ++binIdx) {
            const double val = hist[base + static_cast<size_t>(binIdx)];
            if (std::isfinite(val) && val > 0.0) {
                rawSum += val;
            }
        }

        if (!(rawSum > kMinValidCellRadiance) || !std::isfinite(rawSum)) {
            cell = GuidingCell{};
            continue;
        }

        std::array<double, kGuidingBinCount> smoothed{};
        const double uniformFloor =
            kUniformFloorFraction * (rawSum / static_cast<double>(kGuidingBinCount));
        smoothed.fill(uniformFloor);

        for (uint32_t by = 0u; by < kGuidingGridDim; ++by) {
            for (uint32_t bx = 0u; bx < kGuidingGridDim; ++bx) {
                const uint32_t bin = by * kGuidingGridDim + bx;
                const double w = hist[base + static_cast<size_t>(bin)];
                if (!std::isfinite(w) || !(w > 0.0)) {
                    continue;
                }

                const uint32_t leftBx = (bx + kGuidingGridDim - 1u) % kGuidingGridDim;
                const uint32_t rightBx = (bx + 1u) % kGuidingGridDim;
                const uint32_t oppBx = (bx + (kGuidingGridDim / 2u)) % kGuidingGridDim;

                const uint32_t northBin = (by > 0u) ? ((by - 1u) * kGuidingGridDim + bx) : oppBx;
                const uint32_t southBin = (by + 1u < kGuidingGridDim)
                                              ? ((by + 1u) * kGuidingGridDim + bx)
                                              : ((kGuidingGridDim - 1u) * kGuidingGridDim + oppBx);
                const uint32_t westBin = by * kGuidingGridDim + leftBx;
                const uint32_t eastBin = by * kGuidingGridDim + rightBx;

                smoothed[bin] += kSelfShare * w;
                smoothed[northBin] += kNeighborShare * w;
                smoothed[southBin] += kNeighborShare * w;
                smoothed[westBin] += kNeighborShare * w;
                smoothed[eastBin] += kNeighborShare * w;
            }
        }

        double smoothedSum = 0.0;
        for (uint32_t binIdx = 0u; binIdx < kGuidingBinCount; ++binIdx) {
            smoothedSum += smoothed[binIdx];
        }
        if (!(smoothedSum > 0.0) || !std::isfinite(smoothedSum)) {
            cell = GuidingCell{};
            continue;
        }

        cell.cdf[0] = 0.0f;
        const double invTotal = 1.0 / smoothedSum;
        double running = 0.0;
        for (uint32_t binIdx = 0u; binIdx < kGuidingBinCount; ++binIdx) {
            running += smoothed[binIdx];
            const float prev = cell.cdf[binIdx];
            const float c = static_cast<float>(running * invTotal);
            cell.cdf[binIdx + 1u] = std::isfinite(c) ? std::clamp(c, prev, 1.0f) : prev;
        }
        cell.cdf[kGuidingBinCount] = 1.0f;
        cell.valid = 1u;
        cell.pad0 = 0u;
        cell.pad1 = 0u;
        ++field.validCellCount;
    }
}

} // namespace

PathGuidingField buildPathGuidingField(const SceneSnapshot& snapshot, const RenderConfig& config) {
    if (!config.ptEnablePathGuiding || snapshot.objects.empty()) {
        return PathGuidingField{};
    }

    const uint32_t maxTrainBounces = std::min(config.pathTracerBounces, kMaxTrainBounces);
    if (maxTrainBounces == 0u) {
        return PathGuidingField{};
    }

    // 1. Compute tight scene AABB over snapshot.worldAabbs and size the spatial hash grid.
    core::Aabb sceneAabb{};
    for (const core::Aabb& box : snapshot.worldAabbs) {
        sceneAabb.expand(box);
    }
    if (!sceneAabb.valid()) {
        for (const CompiledObject& obj : snapshot.objects) {
            sceneAabb.expand(obj.worldAabb);
        }
    }
    if (!sceneAabb.valid()) {
        return PathGuidingField{};
    }

    const glm::vec3 extents = sceneAabb.extents();
    float maxExtent = std::max({extents.x, extents.y, extents.z});
    if (!std::isfinite(maxExtent) || maxExtent < 1.0f) {
        maxExtent = 1.0f;
    }
    const float cellSize = maxExtent / 10.0f;

    PathGuidingField field{};
    field.cells.resize(kGuidingCellCount);
    field.origin = sceneAabb.min;
    field.invCellSize = 1.0f / cellSize;
    field.guidingProbability = std::isfinite(config.ptGuidingProbability)
                                   ? std::clamp(config.ptGuidingProbability, 0.1f, 0.85f)
                                   : 0.5f;

    // 2. Prepare environment LUT, area lights, and NEE flags matching PathTracerCpuEngine.
    SkyLut skyLut{};
    skyLut.build(config);

    std::vector<size_t> areaLightIndices;
    for (size_t i = 0u; i < snapshot.compiledLights.size(); ++i) {
        const CompiledLight& cl = snapshot.compiledLights[i];
        if (cl.type == scene::LightType::Area && std::max(cl.area, cl.width * cl.height) > 1e-8f) {
            areaLightIndices.push_back(i);
        }
    }

    const bool neeLightsActive =
        config.enableNextEventEstimation && !snapshot.compiledLights.empty();
    const bool neeEmissiveActive =
        config.enableNextEventEstimation && snapshot.emissiveTable.valid();
    const float lightSelectPdf = (snapshot.compiledLights.size() <= kDirectLightLoopCutoff)
                                     ? 1.0f
                                     : (1.0f / static_cast<float>(snapshot.compiledLights.size()));
    const bool neeHdriActive =
        config.enableNextEventEstimation && config.enableHdriImportanceSampling &&
        !skyLut.fogOverridesSky && snapshot.environmentTexIndex >= 0 &&
        static_cast<size_t>(snapshot.environmentTexIndex) < snapshot.textures.size() &&
        snapshot.textures[static_cast<size_t>(snapshot.environmentTexIndex)] != nullptr &&
        snapshot.textures[static_cast<size_t>(snapshot.environmentTexIndex)]->valid() &&
        snapshot.hdriImportance.valid();

    // 3. Configure coarse training grid, 2-wave SPP split, and deterministic worker pool.
    const uint32_t trainW = std::clamp(config.width / 2u, 96u, 160u);
    const uint32_t trainH = std::clamp(config.height / 2u, 72u, 120u);
    const float aspect =
        (config.width > 0u && config.height > 0u)
            ? (static_cast<float>(config.width) / static_cast<float>(config.height))
            : (static_cast<float>(trainW) / static_cast<float>(trainH));

    const uint32_t totalTrainingSpp = std::clamp(config.ptGuidingTrainingSpp, 1u, 16u);
    const uint32_t wave1Spp = std::max(1u, totalTrainingSpp / 2u);
    const uint32_t wave2Spp = totalTrainingSpp - wave1Spp;

    const uint32_t hwThreads =
        std::clamp(std::thread::hardware_concurrency(), 1u, kMaxWorkerThreads);
    const uint32_t requestedThreads =
        (config.threadCount > 0u) ? std::min(config.threadCount, kMaxWorkerThreads) : hwThreads;
    const uint32_t numThreads = std::max(1u, std::min(requestedThreads, trainH));

    std::vector<std::vector<Splat>> rowSplats(trainH);
    std::vector<double> hist(
        static_cast<size_t>(kGuidingCellCount) * static_cast<size_t>(kGuidingBinCount), 0.0);

    auto runTrainingWave = [&](uint32_t waveIndex, uint32_t waveSpp,
                               const PathGuidingField* wave1FieldPtr) {
        TrainingContext ctx{};
        ctx.snapshot = &snapshot;
        ctx.config = &config;
        ctx.skyLut = &skyLut;
        ctx.areaLightIndices = &areaLightIndices;
        ctx.wave1Field = wave1FieldPtr;
        ctx.maxBounces = maxTrainBounces;
        ctx.neeLightsActive = neeLightsActive;
        ctx.neeEmissiveActive = neeEmissiveActive;
        ctx.neeHdriActive = neeHdriActive;
        ctx.lightSelectPdf = lightSelectPdf;

        for (std::vector<Splat>& row : rowSplats) {
            row.clear();
        }

        auto processRow = [&](uint32_t py) {
            std::vector<Splat>& localRow = rowSplats[py];
            localRow.reserve(static_cast<size_t>(trainW) * static_cast<size_t>(waveSpp) * 2u);
            const float invW = 1.0f / static_cast<float>(trainW);
            const float invH = 1.0f / static_cast<float>(trainH);

            for (uint32_t px = 0u; px < trainW; ++px) {
                for (uint32_t sampleIdx = 0u; sampleIdx < waveSpp; ++sampleIdx) {
                    Pcg32Rng rng{px, py, sampleIdx, waveIndex};
                    const glm::vec2 jitter = rng.next2D();
                    const glm::vec2 uv01{
                        (static_cast<float>(px) + jitter.x) * invW,
                        (static_cast<float>(py) + jitter.y) * invH,
                    };
                    const core::Ray primaryRay = snapshot.camera.screenPointToRay(uv01, aspect);
                    traceTrainingPath(ctx, primaryRay, field, rng, localRow);
                }
            }
        };

        if (numThreads == 1u) {
            for (uint32_t py = 0u; py < trainH; ++py) {
                processRow(py);
            }
            return;
        }

        std::atomic<uint32_t> nextRow{0u};
        std::vector<std::thread> helpers;
        helpers.reserve(numThreads - 1u);
        std::mutex errMutex;
        std::exception_ptr firstError = nullptr;

        struct ThreadJoinGuard {
            std::vector<std::thread>& threads;
            ~ThreadJoinGuard() noexcept {
                for (std::thread& th : threads) {
                    if (th.joinable()) {
                        th.join();
                    }
                }
            }
        } joinGuard{helpers};

        auto workerLoop = [&]() {
            try {
                for (;;) {
                    const uint32_t py = nextRow.fetch_add(1u, std::memory_order_relaxed);
                    if (py >= trainH) {
                        break;
                    }
                    processRow(py);
                }
            } catch (...) {
                std::scoped_lock lock(errMutex);
                if (!firstError) {
                    firstError = std::current_exception();
                }
            }
        };

        for (uint32_t threadIdx = 1u; threadIdx < numThreads; ++threadIdx) {
            helpers.emplace_back(workerLoop);
        }
        workerLoop();

        for (std::thread& th : helpers) {
            if (th.joinable()) {
                th.join();
            }
        }
        if (firstError) {
            std::rethrow_exception(firstError);
        }
    };

    auto mergeRowSplatsIntoHist = [&](double waveWeight) noexcept {
        for (uint32_t py = 0u; py < trainH; ++py) {
            for (const Splat& sp : rowSplats[py]) {
                const size_t idx =
                    static_cast<size_t>(sp.cellIdx) * static_cast<size_t>(kGuidingBinCount) +
                    static_cast<size_t>(sp.binIdx);
                hist[idx] += waveWeight * static_cast<double>(sp.radiance);
            }
        }
    };

    // Wave 1: unguided unbiased path tracing (cosine hemisphere + NEE).
    runTrainingWave(0u, wave1Spp, nullptr);
    mergeRowSplatsIntoHist(1.0);
    normalizeHistogramIntoField(hist, field);

    // Wave 2: guided path tracing using Wave 1's field (50% guided / 50% cosine hemisphere),
    // weighted 2x in the merged histogram because guided samples have substantially lower variance.
    if (wave2Spp > 0u) {
        runTrainingWave(1u, wave2Spp, &field);
        mergeRowSplatsIntoHist(2.0);
        normalizeHistogramIntoField(hist, field);
    }

    if (field.validCellCount == 0u) {
        return PathGuidingField{};
    }

    return field;
}

} // namespace rs::render
