#include "render/diagnostics.hpp"

#include "core/math.hpp"
#include "scene/primitive.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace rs::render {

namespace {

constexpr float kBaseRayBias = 1e-4f;
constexpr float kBiasedRayTMin = 1e-7f;
constexpr float kZeroNormalSqEps = 1e-30f;
constexpr float kTiltedNormalCosThreshold = 0.81915204f; // cos(35 deg)
constexpr size_t kMaxSceneWarnings = 64u;
constexpr double kExactMatchPsnrDb = 999.0; // Strictly exceeds any possible non-zero 8-bit PSNR
constexpr uint32_t kMaxAlphaPassThroughs = 32u;

[[nodiscard]] inline bool isFiniteVec3(const glm::vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline float maxAbsComponent(const glm::vec3& v) noexcept {
    return std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
}

[[nodiscard]] inline float computeScaleAwareBias(const glm::vec3& pos) noexcept {
    return kBaseRayBias * (1.0f + maxAbsComponent(pos));
}

[[nodiscard]] inline bool checkedRgba8Size(uint32_t width, uint32_t height, size_t& outPixels,
                                           size_t& outBytes) noexcept {
    if (width == 0u || height == 0u) {
        return false;
    }
    const uint64_t pixels64 = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    constexpr uint64_t kMaxPixels = static_cast<uint64_t>(std::numeric_limits<size_t>::max() / 4u);
    if (pixels64 == 0u || pixels64 > kMaxPixels) {
        return false;
    }
    outPixels = static_cast<size_t>(pixels64);
    outBytes = outPixels * 4u;
    return true;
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

[[nodiscard]] inline double rec709Luminance(double r, double g, double b) noexcept {
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

[[nodiscard]] inline double srgbByteToLinear01(uint8_t byte) noexcept {
    static const std::array<double, 256> kLut = []() {
        std::array<double, 256> lut{};
        for (size_t i = 0; i < 256u; ++i) {
            const double s = static_cast<double>(i) / 255.0;
            lut[i] = (s <= 0.04045) ? (s / 12.92) : std::pow((s + 0.055) / 1.055, 2.4);
        }
        return lut;
    }();
    return kLut[byte];
}

[[nodiscard]] inline uint8_t float01ToByte(float v) noexcept {
    const float clamped = std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
    return static_cast<uint8_t>(std::lround(clamped * 255.0f));
}

[[nodiscard]] double medianOf8(std::array<double, 8>& vals) noexcept {
    std::sort(vals.begin(), vals.end());
    return 0.5 * (vals[3] + vals[4]);
}

void computeSpatialMetrics(std::span<const double> lumGrid, uint32_t width, uint32_t height,
                           uint64_t& outFireflies, double& outLaplacian) noexcept {
    outFireflies = 0;
    outLaplacian = 0.0;
    if (width < 3u || height < 3u || lumGrid.size() < static_cast<size_t>(width) * height) {
        return;
    }

    double lapSqSum = 0.0;
    uint64_t interiorCount = 0;

    for (uint32_t y = 1u; y + 1u < height; ++y) {
        const size_t row = static_cast<size_t>(y) * width;
        const size_t rowUp = static_cast<size_t>(y - 1u) * width;
        const size_t rowDn = static_cast<size_t>(y + 1u) * width;
        for (uint32_t x = 1u; x + 1u < width; ++x) {
            const double center = lumGrid[row + x];
            if (!std::isfinite(center)) {
                continue;
            }
            std::array<double, 8> nb = {
                lumGrid[rowUp + x - 1u], lumGrid[rowUp + x],      lumGrid[rowUp + x + 1u],
                lumGrid[row + x - 1u],   lumGrid[row + x + 1u],   lumGrid[rowDn + x - 1u],
                lumGrid[rowDn + x],      lumGrid[rowDn + x + 1u],
            };
            bool allFinite = true;
            for (const double v : nb) {
                if (!std::isfinite(v)) {
                    allFinite = false;
                    break;
                }
            }
            if (!allFinite) {
                continue;
            }

            const double med = medianOf8(nb);
            if (center > std::max(0.25, 8.0 * med)) {
                ++outFireflies;
            }

            const double lap = 4.0 * center - lumGrid[rowUp + x] - lumGrid[rowDn + x] -
                               lumGrid[row + x - 1u] - lumGrid[row + x + 1u];
            lapSqSum += lap * lap;
            ++interiorCount;
        }
    }

    if (interiorCount > 0u) {
        outLaplacian = lapSqSum / static_cast<double>(interiorCount);
    }
}

[[nodiscard]] inline uint32_t pcgHash(uint32_t input) noexcept {
    const uint32_t state = input * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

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

struct DiagHit {
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    uint32_t objectIndex = 0;
    glm::vec3 position{0.0f};
    glm::vec3 geomN{0.0f, 1.0f, 0.0f};
    glm::vec3 rawShadingN{0.0f, 1.0f, 0.0f};
    glm::vec3 shadingN{0.0f, 1.0f, 0.0f};
    glm::vec2 texCoord{0.0f};
    glm::vec4 worldTangent{1.0f, 0.0f, 0.0f, 1.0f};
    bool frontFace = true;
    bool hasTexCoord = false;
    bool hasTangent = false;
};

struct DiagAreaLightHit {
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    const CompiledLight* light = nullptr;
};

[[nodiscard]] DiagAreaLightHit intersectAreaLights(const SceneSnapshot& snap,
                                                   const core::Ray& worldRay, float tMin,
                                                   float tMax) noexcept {
    DiagAreaLightHit best{};
    best.t = tMax;
    if (!snap.hasAreaLights) {
        return best;
    }
    for (const CompiledLight& light : snap.compiledLights) {
        if (light.type != scene::LightType::Area) {
            continue;
        }
        const float denom = glm::dot(worldRay.dir, light.emitNormal);
        if (std::abs(denom) < 1e-6f) {
            continue;
        }
        if (!light.doubleSided && denom > 0.0f) {
            continue;
        }
        const float t = glm::dot(light.position - worldRay.origin, light.emitNormal) / denom;
        if (t <= tMin || t >= best.t) {
            continue;
        }
        const glm::vec3 p = worldRay.at(t) - light.position;
        const float u = glm::dot(p, light.axisU);
        const float v = glm::dot(p, light.axisV);
        if (std::abs(u) <= 0.5f * light.width && std::abs(v) <= 0.5f * light.height) {
            best.hit = true;
            best.t = t;
            best.light = &light;
        }
    }
    return best;
}

[[nodiscard]] inline float evalSurfaceAlpha(const SceneSnapshot& snap, const CompiledObject& obj,
                                            const glm::vec2& texCoord, bool hasTexCoord) noexcept {
    const float baseOpacity =
        std::isfinite(obj.material.opacity) ? std::clamp(obj.material.opacity, 0.0f, 1.0f) : 1.0f;
    float texAlpha = 1.0f;
    if (hasTexCoord && obj.albedoTexIndex >= 0 &&
        static_cast<size_t>(obj.albedoTexIndex) < snap.textures.size()) {
        const auto& albedoTex = snap.textures[static_cast<size_t>(obj.albedoTexIndex)];
        if (albedoTex) {
            const float sampledA = albedoTex->sampleBilinear(texCoord).a;
            texAlpha = std::isfinite(sampledA) ? std::clamp(sampledA, 0.0f, 1.0f) : 1.0f;
        }
    }
    const float effAlpha = baseOpacity * texAlpha;
    return std::isfinite(effAlpha) ? std::clamp(effAlpha, 0.0f, 1.0f) : 1.0f;
}

[[nodiscard]] inline bool isAlphaMaskDiscarded(const SceneSnapshot& snap, const CompiledObject& obj,
                                               const glm::vec2& texCoord,
                                               bool hasTexCoord) noexcept {
    if (obj.material.alphaMode != scene::AlphaMode::Mask) {
        return false;
    }
    const float cutoff = std::isfinite(obj.material.alphaCutoff)
                             ? std::clamp(obj.material.alphaCutoff, 0.0f, 1.0f)
                             : 0.5f;
    return evalSurfaceAlpha(snap, obj, texCoord, hasTexCoord) < cutoff;
}

[[nodiscard]] DiagHit intersectSnapshot(const SceneSnapshot& snap, const core::Ray& worldRay,
                                        float tMin, float tMax) noexcept {
    core::Ray curRay = worldRay;
    float curTMin = tMin;
    float remainingT = tMax;
    float accumT = 0.0f;
    uint32_t passThroughs = 0u;

    for (;;) {
        if (curTMin >= remainingT) {
            return DiagHit{};
        }

        bool found = false;
        uint32_t bestIdx = 0;
        float bestT = remainingT;
        glm::vec3 bestLocalGeomN{0.0f, 1.0f, 0.0f};
        glm::vec3 bestLocalShadingN{0.0f, 1.0f, 0.0f};
        glm::vec2 bestUv{0.0f};
        glm::vec4 bestLocalTangent{1.0f, 0.0f, 0.0f, 1.0f};
        bool bestFrontFace = true;
        bool bestHasUv = false;
        bool bestHasTangent = false;

        auto testObject = [&](uint32_t idx, float& curBestT) noexcept {
            if (idx >= snap.objects.size()) {
                return;
            }
            const CompiledObject& obj = snap.objects[idx];
            const core::Ray localRay{
                obj.invLinear * curRay.origin + obj.invTranslation,
                obj.invLinear * curRay.dir,
            };
            if (obj.primitive == scene::PrimitiveType::Mesh) {
                if (obj.meshIndex < 0 || static_cast<size_t>(obj.meshIndex) >= snap.meshes.size() ||
                    !snap.meshes[static_cast<size_t>(obj.meshIndex)]) {
                    return;
                }
                const auto& mesh = snap.meshes[static_cast<size_t>(obj.meshIndex)];
                const scene::MeshHit mh = mesh->intersectLocalClosest(localRay, curTMin, curBestT);
                if (mh.hit && mh.t < curBestT) {
                    curBestT = mh.t;
                    found = true;
                    bestIdx = idx;
                    bestLocalGeomN = mh.geometricNormal;
                    bestLocalShadingN = mh.shadingNormal;
                    bestUv = mh.texCoord;
                    bestLocalTangent = mh.tangent;
                    bestFrontFace = mh.frontFace;
                    bestHasUv = mesh->hasTexCoords;
                    bestHasTangent = mesh->hasTangents;
                }
            } else {
                const scene::LocalHit lh =
                    scene::intersectUnitPrimitive(obj.primitive, localRay, curTMin, curBestT);
                if (lh.hit && lh.t < curBestT) {
                    curBestT = lh.t;
                    found = true;
                    bestIdx = idx;
                    bestLocalGeomN = lh.normal;
                    bestLocalShadingN = lh.normal;
                    bestUv = glm::vec2{0.0f};
                    bestLocalTangent = glm::vec4{1.0f, 0.0f, 0.0f, 1.0f};
                    bestFrontFace = lh.frontFace;
                    bestHasUv = false;
                    bestHasTangent = false;
                }
            }
        };

        if (!snap.bvh4.empty()) {
            snap.bvh4.traverseClosest(curRay, curTMin, bestT, testObject);
        } else {
            for (uint32_t i = 0; i < static_cast<uint32_t>(snap.objects.size()); ++i) {
                testObject(i, bestT);
            }
        }

        if (!found) {
            return DiagHit{};
        }

        const CompiledObject& hitObj = snap.objects[bestIdx];
        const glm::vec3 hitPos = curRay.at(bestT);
        const glm::vec3 V = safeNormalize(-curRay.dir, glm::vec3{0.0f, 1.0f, 0.0f});
        glm::vec3 worldGeomN = safeNormalize(hitObj.normalMatrix * bestLocalGeomN, V);
        if (glm::dot(worldGeomN, V) < 0.0f) {
            worldGeomN = -worldGeomN;
        }

        if (snap.hasAlphaObjects && isAlphaMaskDiscarded(snap, hitObj, bestUv, bestHasUv)) {
            if (passThroughs >= kMaxAlphaPassThroughs) {
                return DiagHit{};
            }
            const float hitMaxCoord = maxAbsComponent(hitPos);
            const float passBias =
                kBaseRayBias * (std::isfinite(hitMaxCoord) ? std::max(1.0f, hitMaxCoord) : 1.0f);
            const float forwardAdvance =
                std::max(0.0f, -glm::dot(worldGeomN, curRay.dir)) * passBias;
            accumT += bestT + forwardAdvance;
            if (std::isfinite(remainingT)) {
                remainingT -= (bestT + forwardAdvance);
                if (remainingT <= kBiasedRayTMin) {
                    return DiagHit{};
                }
            }
            curRay.origin = hitPos - worldGeomN * passBias;
            curTMin = kBiasedRayTMin;
            ++passThroughs;
            continue;
        }

        DiagHit best{};
        best.hit = true;
        best.t = accumT + bestT;
        best.objectIndex = bestIdx;
        best.position = hitPos;
        best.frontFace = bestFrontFace;
        best.texCoord = bestUv;
        best.hasTexCoord = bestHasUv;
        best.hasTangent = bestHasTangent;

        glm::vec3 worldRawShadingN =
            safeNormalize(hitObj.normalMatrix * bestLocalShadingN, worldGeomN);
        if (glm::dot(worldRawShadingN, worldGeomN) < 0.0f) {
            worldRawShadingN = -worldRawShadingN;
        }

        // Apply tangent-space normal map when present (matches PathTracerCpuEngine)
        if (hitObj.normalTexIndex >= 0 &&
            static_cast<size_t>(hitObj.normalTexIndex) < snap.textures.size() &&
            snap.textures[static_cast<size_t>(hitObj.normalTexIndex)] && best.hasTexCoord &&
            best.hasTangent) {
            const glm::vec3 worldT =
                safeNormalize(glm::mat3(hitObj.modelMatrix) * glm::vec3(bestLocalTangent),
                              glm::vec3{1.0f, 0.0f, 0.0f});
            const glm::vec3 orthoT =
                safeNormalize(worldT - worldRawShadingN * glm::dot(worldT, worldRawShadingN),
                              glm::vec3{1.0f, 0.0f, 0.0f});
            const float handedness = (bestLocalTangent.w < 0.0f) ? -1.0f : 1.0f;
            const glm::vec3 worldB = glm::cross(worldRawShadingN, orthoT) * handedness;
            const glm::vec4 nSample =
                snap.textures[static_cast<size_t>(hitObj.normalTexIndex)]->sampleBilinear(
                    best.texCoord);
            const float strength = std::clamp(hitObj.material.normalStrength, 0.0f, 4.0f);
            const glm::vec3 tsN = safeNormalize(glm::vec3{(nSample.r * 2.0f - 1.0f) * strength,
                                                          (nSample.g * 2.0f - 1.0f) * strength,
                                                          std::max(1e-4f, nSample.b * 2.0f - 1.0f)},
                                                glm::vec3{0.0f, 0.0f, 1.0f});
            worldRawShadingN = safeNormalize(
                orthoT * tsN.x + worldB * tsN.y + worldRawShadingN * tsN.z, worldGeomN);
        }

        best.geomN = worldGeomN;
        best.rawShadingN = worldRawShadingN;
        best.shadingN = ensureValidShadingNormal(worldGeomN, V, worldRawShadingN);
        return best;
    }
}

[[nodiscard]] bool isShadowOccluded(const SceneSnapshot& snap, const core::Ray& worldRay,
                                    float tMin, float tMax) noexcept {
    if (snap.hasAlphaObjects) {
        return intersectSnapshot(snap, worldRay, tMin, tMax).hit;
    }

    auto testObj = [&](uint32_t idx) noexcept -> bool {
        if (idx >= snap.objects.size()) {
            return false;
        }
        const CompiledObject& obj = snap.objects[idx];
        const core::Ray localRay{
            obj.invLinear * worldRay.origin + obj.invTranslation,
            obj.invLinear * worldRay.dir,
        };
        if (obj.primitive == scene::PrimitiveType::Mesh) {
            if (obj.meshIndex < 0 || static_cast<size_t>(obj.meshIndex) >= snap.meshes.size() ||
                !snap.meshes[static_cast<size_t>(obj.meshIndex)]) {
                return false;
            }
            return snap.meshes[static_cast<size_t>(obj.meshIndex)]->intersectLocalAnyHit(
                localRay, tMin, tMax);
        }
        float outT = 0.0f;
        bool outFront = true;
        return scene::intersectUnitPrimitiveShadow(obj.primitive, localRay, tMin, tMax, outT,
                                                   outFront);
    };

    if (!snap.bvh4.empty()) {
        return snap.bvh4.traverseAnyHit(worldRay, tMin, tMax, testObj);
    }
    for (uint32_t i = 0; i < static_cast<uint32_t>(snap.objects.size()); ++i) {
        if (testObj(i)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] glm::vec3 evaluateSkyRadiance(const SceneSnapshot& snap, const RenderConfig& config,
                                            const glm::vec3& dir) noexcept {
    if (snap.environmentTexIndex >= 0 &&
        static_cast<size_t>(snap.environmentTexIndex) < snap.textures.size() &&
        snap.textures[static_cast<size_t>(snap.environmentTexIndex)]) {
        return snap.textures[static_cast<size_t>(snap.environmentTexIndex)]->sampleEnvironment(
                   dir, config.environmentRotationDeg) *
               std::max(0.0f, config.environmentIntensity);
    }
    if (config.enableFog) {
        return glm::max(config.fogColor, glm::vec3{0.0f});
    }
    const glm::vec3 safeBg = glm::max(config.backgroundColor, glm::vec3{0.0f});
    if (!config.useSkyGradient) {
        return safeBg;
    }
    const glm::vec3 horizonColor = glm::mix(safeBg, glm::vec3{0.32f, 0.38f, 0.48f}, 0.65f);
    const glm::vec3 zenithColor{0.06f, 0.13f, 0.28f};
    const float y = std::clamp(dir.y, -1.0f, 1.0f);
    glm::vec3 bg{0.0f};
    if (y < 0.0f) {
        const float t = std::clamp(-y * 3.0f, 0.0f, 1.0f);
        const float smooth = t * t * (3.0f - 2.0f * t);
        bg = glm::mix(horizonColor, safeBg, smooth);
    } else {
        const float zenithT = std::pow(y, 0.55f);
        bg = glm::mix(horizonColor, zenithColor, zenithT);
    }
    // Match PathTracerCpuEngine horizon glow band
    const float horizonGlow = std::exp(-std::abs(y) * 9.0f) * 0.04f;
    return bg + glm::vec3{horizonGlow * 0.85f, horizonGlow * 0.92f, horizonGlow * 1.1f};
}

void buildOrthonormalBasis(const glm::vec3& n, glm::vec3& t, glm::vec3& b) noexcept {
    const glm::vec3 up =
        (std::abs(n.y) < 0.999f) ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{1.0f, 0.0f, 0.0f};
    t = safeNormalize(glm::cross(up, n), glm::vec3{1.0f, 0.0f, 0.0f});
    b = glm::cross(n, t);
}

[[nodiscard]] glm::vec3 sampleCosineHemisphere(const glm::vec3& n, glm::vec2 u) noexcept {
    const float r = std::sqrt(std::clamp(u.x, 0.0f, 1.0f));
    const float phi = 2.0f * core::kPi * u.y;
    const float x = r * std::cos(phi);
    const float z = r * std::sin(phi);
    const float y = std::sqrt(std::max(0.0f, 1.0f - u.x));
    glm::vec3 t{1.0f, 0.0f, 0.0f};
    glm::vec3 b{0.0f, 0.0f, 1.0f};
    buildOrthonormalBasis(n, t, b);
    return safeNormalize(t * x + n * y + b * z, n);
}

[[nodiscard]] glm::vec3 sampleGgxHalfVector(const glm::vec3& n, float alpha, glm::vec2 u) noexcept {
    const float a2 = std::max(alpha * alpha, 1e-6f);
    const float cosThetaSq = (1.0f - u.x) / std::max(1.0f + (a2 - 1.0f) * u.x, 1e-6f);
    const float cosTheta = std::sqrt(std::clamp(cosThetaSq, 0.0f, 1.0f));
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
    const float phi = 2.0f * core::kPi * u.y;
    glm::vec3 t{1.0f, 0.0f, 0.0f};
    glm::vec3 b{0.0f, 0.0f, 1.0f};
    buildOrthonormalBasis(n, t, b);
    return safeNormalize(
        t * (sinTheta * std::cos(phi)) + b * (sinTheta * std::sin(phi)) + n * cosTheta, n);
}

[[nodiscard]] float schlickFresnelScalar(float cosTheta, float etaI, float etaT) noexcept {
    const float r0 = (etaI - etaT) / std::max(etaI + etaT, 1e-6f);
    const float f0 = r0 * r0;
    const float m = std::clamp(1.0f - cosTheta, 0.0f, 1.0f);
    const float m2 = m * m;
    return f0 + (1.0f - f0) * (m2 * m2 * m);
}

[[nodiscard]] glm::vec3 falseColorHeat(float t) noexcept {
    const float x = std::clamp(t, 0.0f, 1.0f);
    if (x < 0.33f) {
        const float u = x / 0.33f;
        return glm::mix(glm::vec3{0.05f, 0.07f, 0.13f}, glm::vec3{0.0f, 0.85f, 0.95f}, u);
    }
    if (x < 0.66f) {
        const float u = (x - 0.33f) / 0.33f;
        return glm::mix(glm::vec3{0.0f, 0.85f, 0.95f}, glm::vec3{1.0f, 0.90f, 0.15f}, u);
    }
    const float u = (x - 0.66f) / 0.34f;
    return glm::mix(glm::vec3{1.0f, 0.90f, 0.15f}, glm::vec3{1.0f, 0.15f, 0.45f}, u);
}

[[nodiscard]] glm::vec3 objectIdHashColor(uint64_t id) noexcept {
    const uint32_t h = pcgHash(static_cast<uint32_t>(id ^ (id >> 32u)) + 0x9e3779b9u);
    const float hue = static_cast<float>(h & 0xFFFFu) / 65535.0f;
    const float sat = 0.65f + 0.25f * static_cast<float>((h >> 16u) & 0xFFu) / 255.0f;
    const float val = 0.80f + 0.18f * static_cast<float>((h >> 24u) & 0xFFu) / 255.0f;

    const float sector = hue * 6.0f;
    const int i = static_cast<int>(std::floor(sector)) % 6;
    const float f = sector - std::floor(sector);
    const float p = val * (1.0f - sat);
    const float q = val * (1.0f - sat * f);
    const float t = val * (1.0f - sat * (1.0f - f));
    switch (i) {
    case 0:
        return {val, t, p};
    case 1:
        return {q, val, p};
    case 2:
        return {p, val, t};
    case 3:
        return {p, q, val};
    case 4:
        return {t, p, val};
    default:
        return {val, p, q};
    }
}

[[nodiscard]] core::Aabb computeObjectWorldAabb(const scene::Scene& scene,
                                                const scene::SceneObject& obj) noexcept {
    core::Aabb localBox{};
    if (obj.primitive == scene::PrimitiveType::Mesh) {
        if (const auto mesh = scene.findMesh(obj.meshId); mesh && mesh->localBounds.valid()) {
            localBox = mesh->localBounds;
        } else {
            return {};
        }
    } else if (obj.primitive == scene::PrimitiveType::Plane) {
        localBox.min = glm::vec3{-0.5f, -1e-4f, -0.5f};
        localBox.max = glm::vec3{0.5f, 1e-4f, 0.5f};
    } else {
        localBox.min = glm::vec3{-0.5f, -0.5f, -0.5f};
        localBox.max = glm::vec3{0.5f, 0.5f, 0.5f};
    }

    const glm::mat4 model = obj.transform.modelMatrix();
    core::Aabb worldBox{};
    for (int cx = 0; cx < 2; ++cx) {
        for (int cy = 0; cy < 2; ++cy) {
            for (int cz = 0; cz < 2; ++cz) {
                const glm::vec3 corner{
                    cx == 0 ? localBox.min.x : localBox.max.x,
                    cy == 0 ? localBox.min.y : localBox.max.y,
                    cz == 0 ? localBox.min.z : localBox.max.z,
                };
                const glm::vec3 worldCorner = glm::vec3(model * glm::vec4(corner, 1.0f));
                if (isFiniteVec3(worldCorner)) {
                    worldBox.expand(worldCorner);
                }
            }
        }
    }
    return worldBox;
}

} // namespace

bool parseDiagnosticAovMode(std::string_view name, DiagnosticAovMode& outMode) noexcept {
    if (name.empty() || name.size() > 24u) {
        return false;
    }
    char buf[25]{};
    for (size_t i = 0; i < name.size(); ++i) {
        buf[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(name[i])));
    }
    const std::string_view lower(buf, name.size());
    if (lower == "albedo") {
        outMode = DiagnosticAovMode::Albedo;
        return true;
    }
    if (lower == "shading-normals" || lower == "shading_normals" || lower == "shading-normal" ||
        lower == "shading_normal") {
        outMode = DiagnosticAovMode::ShadingNormals;
        return true;
    }
    if (lower == "geom-normals" || lower == "geom_normals" || lower == "geo-normal" ||
        lower == "geo_normal") {
        outMode = DiagnosticAovMode::GeomNormals;
        return true;
    }
    if (lower == "normal-deviation" || lower == "normal_deviation" || lower == "normal-delta" ||
        lower == "normal_delta") {
        outMode = DiagnosticAovMode::NormalDeviation;
        return true;
    }
    if (lower == "depth") {
        outMode = DiagnosticAovMode::Depth;
        return true;
    }
    if (lower == "object-id" || lower == "object_id") {
        outMode = DiagnosticAovMode::ObjectId;
        return true;
    }
    return false;
}

ImageQualityStats computeFramebufferStats(const scene::Framebuffer& fb) {
    ImageQualityStats st{};
    const uint32_t w = fb.width();
    const uint32_t h = fb.height();
    size_t total = 0;
    size_t totalBytes = 0;
    if (!checkedRgba8Size(w, h, total, totalBytes)) {
        return st;
    }

    const auto linear = fb.linearPixels();
    const auto rgba8 = fb.rgba8Pixels();
    if (linear.size() < total) {
        return st;
    }

    st.width = w;
    st.height = h;
    st.pixelCount = static_cast<uint64_t>(total);

    std::vector<double> lumGrid(total, std::numeric_limits<double>::quiet_NaN());
    std::vector<double> validLums;
    validLums.reserve(total);

    double sumR = 0.0;
    double sumG = 0.0;
    double sumB = 0.0;
    double sumLum = 0.0;
    double minLum = std::numeric_limits<double>::infinity();
    double maxLum = 0.0;
    uint64_t validCount = 0;

    const bool hasRgba8 = rgba8.size() >= totalBytes;

    for (size_t i = 0; i < total; ++i) {
        const glm::vec3& px = linear[i];
        if (!isFiniteVec3(px)) {
            ++st.nanInfPixels;
            continue;
        }
        const double r = std::max(0.0, static_cast<double>(px.r));
        const double g = std::max(0.0, static_cast<double>(px.g));
        const double b = std::max(0.0, static_cast<double>(px.b));
        const double y = rec709Luminance(r, g, b);
        lumGrid[i] = y;
        validLums.push_back(y);

        sumR += r;
        sumG += g;
        sumB += b;
        sumLum += y;
        minLum = std::min(minLum, y);
        maxLum = std::max(maxLum, y);
        ++validCount;

        if (hasRgba8) {
            const size_t o = i * 4u;
            if (rgba8[o] >= 254u || rgba8[o + 1u] >= 254u || rgba8[o + 2u] >= 254u) {
                ++st.clippedWhitePixels;
            }
        } else if (std::max({r, g, b}) >= 0.995) {
            ++st.clippedWhitePixels;
        }
    }

    st.clippedWhitePct =
        (total > 0u)
            ? (100.0 * static_cast<double>(st.clippedWhitePixels) / static_cast<double>(total))
            : 0.0;

    if (validCount > 0u) {
        const double invN = 1.0 / static_cast<double>(validCount);
        st.minLuminance = minLum;
        st.maxLuminance = maxLum;
        st.meanLuminance = sumLum * invN;
        st.meanRgb = glm::dvec3{sumR * invN, sumG * invN, sumB * invN};

        std::sort(validLums.begin(), validLums.end());
        const size_t idx50 = (validLums.size() - 1u) / 2u;
        const size_t idx95 =
            static_cast<size_t>(std::floor(0.95 * static_cast<double>(validLums.size() - 1u)));
        st.p50Luminance = validLums[idx50];
        st.p95Luminance = validLums[idx95];
    }

    computeSpatialMetrics(lumGrid, w, h, st.fireflySpeckleCount, st.laplacianSharpness);
    return st;
}

ImageQualityStats computeRgba8Stats(std::span<const uint8_t> rgba8, uint32_t width,
                                    uint32_t height) {
    ImageQualityStats st{};
    size_t total = 0;
    size_t totalBytes = 0;
    if (!checkedRgba8Size(width, height, total, totalBytes) || rgba8.size() < totalBytes) {
        return st;
    }

    st.width = width;
    st.height = height;
    st.pixelCount = static_cast<uint64_t>(total);

    std::vector<double> lumGrid(total, 0.0);
    std::vector<double> sortedLums(total, 0.0);

    double sumR = 0.0;
    double sumG = 0.0;
    double sumB = 0.0;
    double sumLum = 0.0;
    double minLum = std::numeric_limits<double>::infinity();
    double maxLum = 0.0;

    for (size_t i = 0; i < total; ++i) {
        const size_t o = i * 4u;
        const uint8_t r8 = rgba8[o + 0u];
        const uint8_t g8 = rgba8[o + 1u];
        const uint8_t b8 = rgba8[o + 2u];
        if (r8 >= 254u || g8 >= 254u || b8 >= 254u) {
            ++st.clippedWhitePixels;
        }
        const double r = srgbByteToLinear01(r8);
        const double g = srgbByteToLinear01(g8);
        const double b = srgbByteToLinear01(b8);
        const double y = rec709Luminance(r, g, b);
        lumGrid[i] = y;
        sortedLums[i] = y;

        sumR += r;
        sumG += g;
        sumB += b;
        sumLum += y;
        minLum = std::min(minLum, y);
        maxLum = std::max(maxLum, y);
    }

    const double invN = 1.0 / static_cast<double>(total);
    st.clippedWhitePct = 100.0 * static_cast<double>(st.clippedWhitePixels) * invN;
    st.minLuminance = minLum;
    st.maxLuminance = maxLum;
    st.meanLuminance = sumLum * invN;
    st.meanRgb = glm::dvec3{sumR * invN, sumG * invN, sumB * invN};

    std::sort(sortedLums.begin(), sortedLums.end());
    st.p50Luminance = sortedLums[(sortedLums.size() - 1u) / 2u];
    st.p95Luminance = sortedLums[static_cast<size_t>(
        std::floor(0.95 * static_cast<double>(sortedLums.size() - 1u)))];

    computeSpatialMetrics(lumGrid, width, height, st.fireflySpeckleCount, st.laplacianSharpness);
    return st;
}

ImageDiffStats computeRgba8Diff(std::span<const uint8_t> aRgba8, std::span<const uint8_t> bRgba8,
                                uint32_t width, uint32_t height, float amplify,
                                std::vector<uint8_t>* outDiffRgba8) {
    ImageDiffStats diff{};
    size_t total = 0;
    size_t totalBytes = 0;
    if (!checkedRgba8Size(width, height, total, totalBytes) || aRgba8.size() < totalBytes ||
        bRgba8.size() < totalBytes) {
        return diff;
    }

    diff.width = width;
    diff.height = height;

    if (outDiffRgba8 != nullptr) {
        outDiffRgba8->resize(totalBytes);
    }

    const float safeAmp = (std::isfinite(amplify) && amplify >= 0.0f) ? amplify : 8.0f;
    double absSum = 0.0;
    double sqSum = 0.0;
    double maxDelta = 0.0;
    double lumSumA = 0.0;
    double lumSumB = 0.0;

    for (size_t i = 0; i < total; ++i) {
        const size_t o = i * 4u;
        const double dr =
            std::abs(static_cast<double>(aRgba8[o + 0u]) - static_cast<double>(bRgba8[o + 0u])) /
            255.0;
        const double dg =
            std::abs(static_cast<double>(aRgba8[o + 1u]) - static_cast<double>(bRgba8[o + 1u])) /
            255.0;
        const double db =
            std::abs(static_cast<double>(aRgba8[o + 2u]) - static_cast<double>(bRgba8[o + 2u])) /
            255.0;

        absSum += dr + dg + db;
        sqSum += dr * dr + dg * dg + db * db;
        const double pxMax = std::max({dr, dg, db});
        maxDelta = std::max(maxDelta, pxMax);
        if (aRgba8[o + 0u] != bRgba8[o + 0u] || aRgba8[o + 1u] != bRgba8[o + 1u] ||
            aRgba8[o + 2u] != bRgba8[o + 2u]) {
            ++diff.differentPixels;
        }

        lumSumA +=
            rec709Luminance(srgbByteToLinear01(aRgba8[o + 0u]), srgbByteToLinear01(aRgba8[o + 1u]),
                            srgbByteToLinear01(aRgba8[o + 2u]));
        lumSumB +=
            rec709Luminance(srgbByteToLinear01(bRgba8[o + 0u]), srgbByteToLinear01(bRgba8[o + 1u]),
                            srgbByteToLinear01(bRgba8[o + 2u]));

        if (outDiffRgba8 != nullptr) {
            const float heatT = std::clamp(static_cast<float>(pxMax) * safeAmp, 0.0f, 1.0f);
            const glm::vec3 rgb = falseColorHeat(heatT);
            (*outDiffRgba8)[o + 0u] = float01ToByte(rgb.r);
            (*outDiffRgba8)[o + 1u] = float01ToByte(rgb.g);
            (*outDiffRgba8)[o + 2u] = float01ToByte(rgb.b);
            (*outDiffRgba8)[o + 3u] = 255u;
        }
    }

    const double channels = static_cast<double>(total) * 3.0;
    diff.mae = absSum / channels;
    diff.rmse = std::sqrt(sqSum / channels);
    diff.psnrDb = (diff.rmse <= 1e-12)
                      ? kExactMatchPsnrDb
                      : std::min(kExactMatchPsnrDb - 1.0, 20.0 * std::log10(1.0 / diff.rmse));
    diff.maxChannelDelta = maxDelta;
    if (lumSumB > 1e-9) {
        diff.meanLumRatio = lumSumA / lumSumB;
    } else {
        diff.meanLumRatio = (lumSumA <= 1e-9) ? 1.0 : 999.0;
    }
    return diff;
}

SceneHealthReport inspectSceneHealth(const scene::Scene& scene) {
    SceneHealthReport rep{};
    rep.objectCount = scene.objects().size();
    rep.materialCount = scene.materials().size();
    rep.lightCount = scene.lights().size();
    rep.meshCount = scene.meshes().size();
    rep.textureCount = scene.textures().size();

    auto pushWarn = [&](std::string msg) {
        if (rep.warnings.size() < kMaxSceneWarnings) {
            rep.warnings.push_back(std::move(msg));
        }
    };

    const scene::Camera& cam = scene.renderCamera();
    if (!isFiniteVec3(cam.position) || !isFiniteVec3(cam.target) || !isFiniteVec3(cam.up) ||
        glm::length(cam.target - cam.position) < 1e-6f) {
        pushWarn("Render camera has degenerate or non-finite eye/target/up vectors");
    }

    size_t enabledLights = 0;
    for (const auto& light : scene.lights()) {
        if (light.enabled) {
            ++enabledLights;
        }
        if (!isFiniteVec3(light.transform.position) || !isFiniteVec3(light.color) ||
            !std::isfinite(light.intensity) || light.intensity < 0.0f) {
            pushWarn("Light '" + light.name + "' has non-finite or negative parameters");
        }
    }
    bool hasEmissiveMaterial = false;
    for (const auto& mat : scene.materials()) {
        if (mat.emissiveStrength > 0.0f &&
            (mat.emission.r > 0.0f || mat.emission.g > 0.0f || mat.emission.b > 0.0f)) {
            hasEmissiveMaterial = true;
            break;
        }
    }
    if (enabledLights == 0u && !hasEmissiveMaterial &&
        !scene.renderSettings().environmentTextureId.valid() &&
        !scene.renderSettings().useSkyGradient) {
        pushWarn(
            "Scene has zero enabled lights, no emissive materials, and no sky/HDRI environment");
    }

    rep.objects.reserve(scene.objects().size());
    for (const auto& obj : scene.objects()) {
        ObjectHealthInfo info{};
        info.id = obj.id.value;
        info.name = obj.name;
        info.primitive = std::string(scene::primitiveTypeName(obj.primitive));
        info.materialId = obj.materialId.value;
        info.visible = obj.visible;
        if (obj.visible) {
            ++rep.visibleObjectCount;
        }

        const scene::Material* mat = scene.findMaterial(obj.materialId);
        if (mat == nullptr) {
            info.missingMaterial = true;
            info.materialName = "<missing>";
            pushWarn("Object '" + obj.name + "' references missing materialId " +
                     std::to_string(obj.materialId.value));
        } else {
            info.materialName = mat->name;
            if (!isFiniteVec3(mat->albedo) || !std::isfinite(mat->roughness) ||
                !std::isfinite(mat->metallic) || !std::isfinite(mat->ior) ||
                (mat->transmission > 0.0f && mat->ior <= 0.0f)) {
                pushWarn("Material '" + mat->name + "' on object '" + obj.name +
                         "' has non-finite or invalid PBR parameters");
            }
        }

        if (!isFiniteVec3(obj.transform.position) || !isFiniteVec3(obj.transform.rotationDeg) ||
            !isFiniteVec3(obj.transform.scale) || std::abs(obj.transform.scale.x) < 1e-6f ||
            std::abs(obj.transform.scale.y) < 1e-6f || std::abs(obj.transform.scale.z) < 1e-6f) {
            pushWarn("Object '" + obj.name + "' has degenerate or non-finite transform");
        }

        info.worldBounds = computeObjectWorldAabb(scene, obj);
        if (obj.visible && info.worldBounds.valid()) {
            rep.sceneBounds.expand(info.worldBounds);
        }

        if (obj.primitive == scene::PrimitiveType::Mesh) {
            const auto mesh = scene.findMesh(obj.meshId);
            if (!mesh) {
                info.missingMesh = true;
                pushWarn("Mesh object '" + obj.name + "' references missing meshId " +
                         std::to_string(obj.meshId.value));
            } else if (mesh->empty()) {
                info.missingMesh = true;
                pushWarn("Mesh object '" + obj.name + "' references an empty mesh (0 triangles)");
            } else {
                info.vertexCount = mesh->vertexCount();
                info.triangleCount = mesh->triangleCount();

                for (size_t vi = 0; vi < mesh->positions.size(); ++vi) {
                    const bool posOk = isFiniteVec3(mesh->positions[vi]);
                    const bool nrmOk =
                        vi >= mesh->normals.size() || isFiniteVec3(mesh->normals[vi]);
                    if (!posOk || !nrmOk) {
                        ++info.nonFiniteVertices;
                    }
                }
                if (info.nonFiniteVertices > 0u) {
                    pushWarn("Mesh '" + obj.name + "' contains " +
                             std::to_string(info.nonFiniteVertices) + " non-finite vertices");
                }

                uint32_t invalidIndexTris = 0u;
                uint32_t degenerateTris = 0u;
                std::vector<glm::vec3> accumFaceN(mesh->positions.size(), glm::vec3{0.0f});
                const size_t triCount = mesh->indices.size() / 3u;
                for (size_t ti = 0; ti < triCount; ++ti) {
                    const uint32_t i0 = mesh->indices[ti * 3u + 0u];
                    const uint32_t i1 = mesh->indices[ti * 3u + 1u];
                    const uint32_t i2 = mesh->indices[ti * 3u + 2u];
                    if (i0 >= mesh->positions.size() || i1 >= mesh->positions.size() ||
                        i2 >= mesh->positions.size()) {
                        ++invalidIndexTris;
                        continue;
                    }
                    const glm::vec3 fn = glm::cross(mesh->positions[i1] - mesh->positions[i0],
                                                    mesh->positions[i2] - mesh->positions[i0]);
                    if (!isFiniteVec3(fn) || glm::dot(fn, fn) <= 1e-24f) {
                        ++degenerateTris;
                        continue;
                    }
                    accumFaceN[i0] += fn;
                    accumFaceN[i1] += fn;
                    accumFaceN[i2] += fn;
                }
                if (invalidIndexTris > 0u) {
                    pushWarn("Mesh '" + obj.name + "' contains " +
                             std::to_string(invalidIndexTris) +
                             " triangles with out-of-bounds vertex indices");
                }
                if (degenerateTris > 0u) {
                    pushWarn("Mesh '" + obj.name + "' contains " + std::to_string(degenerateTris) +
                             " degenerate zero-area triangles");
                }

                if (!mesh->positions.empty() && mesh->normals.size() == mesh->positions.size()) {
                    uint32_t checkedVerts = 0u;
                    for (size_t vi = 0; vi < mesh->positions.size(); ++vi) {
                        if (glm::dot(accumFaceN[vi], accumFaceN[vi]) <= 1e-24f) {
                            continue;
                        }
                        ++checkedVerts;
                        const glm::vec3 gN =
                            safeNormalize(accumFaceN[vi], glm::vec3{0.0f, 1.0f, 0.0f});
                        const glm::vec3 sN = safeNormalize(mesh->normals[vi], gN);
                        if (glm::dot(gN, sN) < kTiltedNormalCosThreshold) {
                            ++info.tiltedNormalVertices;
                        }
                    }
                    if (checkedVerts > 0u) {
                        info.tiltedNormalPct = 100.0 *
                                               static_cast<double>(info.tiltedNormalVertices) /
                                               static_cast<double>(checkedVerts);
                    }
                    if (info.tiltedNormalPct > 15.0) {
                        pushWarn("Mesh '" + obj.name + "' has " +
                                 std::to_string(info.tiltedNormalVertices) +
                                 " smooth normals tilted >35 deg from averaged face normals");
                    }
                }
            }
        }

        rep.objects.push_back(std::move(info));
    }

    return rep;
}

namespace {

[[nodiscard]] PixelTraceDebug tracePixelOnSnapshot(const SceneSnapshot& snap,
                                                   const RenderConfig& config, uint32_t px,
                                                   uint32_t py, uint32_t sampleIndex) {
    PixelTraceDebug out{};
    out.px = px;
    out.py = py;
    if (config.width == 0u || config.height == 0u || px >= config.width || py >= config.height) {
        out.terminatedReason = "out_of_bounds";
        return out;
    }

    const float aspect =
        static_cast<float>(config.width) / static_cast<float>(std::max(1u, config.height));
    const glm::vec2 uv{
        (static_cast<float>(px) + 0.5f) / static_cast<float>(config.width),
        (static_cast<float>(py) + 0.5f) / static_cast<float>(config.height),
    };
    core::Ray ray = snap.camera.screenPointToRay(uv, aspect);
    out.rayOrigin = ray.origin;
    out.rayDir = ray.dir;

    Pcg32Rng rng(px, py, sampleIndex);
    const uint32_t maxBounces = std::clamp(config.pathTracerBounces, 1u, 32u);
    glm::vec3 throughput{1.0f};
    glm::vec3 radiance{0.0f};

    for (uint32_t depth = 0u; depth <= maxBounces; ++depth) {
        const DiagHit hit =
            intersectSnapshot(snap, ray, kBiasedRayTMin, std::numeric_limits<float>::infinity());
        const DiagAreaLightHit areaHit = intersectAreaLights(
            snap, ray, kBiasedRayTMin, hit.hit ? hit.t : std::numeric_limits<float>::infinity());

        PixelBounceDebug b{};
        b.depth = depth;
        b.throughput = throughput;

        if (areaHit.hit && areaHit.light != nullptr) {
            b.hit = true;
            b.objectName = "Area Light";
            b.materialName = "<emitter>";
            b.hitPos = ray.at(areaHit.t);
            b.hitT = areaHit.t;
            b.geomN = areaHit.light->emitNormal;
            b.rawShadingN = areaHit.light->emitNormal;
            b.shadingN = areaHit.light->emitNormal;
            b.bsdfBranch = "area_light";
            b.directRadiance = areaHit.light->radiance;
            radiance += throughput * areaHit.light->radiance;
            out.bounces.push_back(std::move(b));
            out.terminatedReason = "area_light";
            out.finalRadiance = radiance;
            return out;
        }

        b.hit = hit.hit;
        if (!hit.hit) {
            const glm::vec3 sky = evaluateSkyRadiance(snap, config, ray.dir);
            b.directRadiance = sky;
            b.bsdfBranch = "sky";
            radiance += throughput * sky;
            out.bounces.push_back(std::move(b));
            out.terminatedReason = "sky";
            out.finalRadiance = radiance;
            return out;
        }

        const CompiledObject& obj = snap.objects[hit.objectIndex];
        const scene::Material& mat = obj.material;
        b.objectId = obj.sourceObjectId.value;
        b.objectName = obj.sourceObjectName;
        b.materialName = mat.name;
        b.hitPos = hit.position;
        b.hitT = hit.t;
        b.frontFace = hit.frontFace;
        b.geomN = hit.geomN;
        b.rawShadingN = hit.rawShadingN;
        b.shadingN = hit.shadingN;

        const glm::vec3 V = safeNormalize(-ray.dir, hit.geomN);
        b.vDotGeomN = glm::dot(V, hit.geomN);
        b.vDotRawShadingN = glm::dot(V, hit.rawShadingN);
        b.vDotShadingN = glm::dot(V, hit.shadingN);

        if (!hit.frontFace && mat.transmission > 0.01f && mat.volumeAttenuationDistance > 1e-6f) {
            const glm::vec3 attColor =
                glm::clamp(mat.volumeAttenuationColor, glm::vec3{1e-4f}, glm::vec3{1.0f});
            const glm::vec3 sigmaA = -glm::log(attColor) / mat.volumeAttenuationDistance;
            throughput *= glm::exp(-sigmaA * std::max(0.0f, hit.t));
            b.throughput = throughput;
        }

        glm::vec3 albedo = glm::clamp(mat.albedo, glm::vec3{0.0f}, glm::vec3{1.0f});
        if (obj.albedoTexIndex >= 0 &&
            static_cast<size_t>(obj.albedoTexIndex) < snap.textures.size() &&
            snap.textures[static_cast<size_t>(obj.albedoTexIndex)] && hit.hasTexCoord) {
            albedo *=
                glm::vec3(snap.textures[static_cast<size_t>(obj.albedoTexIndex)]->sampleBilinear(
                    hit.texCoord));
        }

        float rough = std::clamp(mat.roughness, 0.01f, 1.0f);
        float metallic = std::clamp(mat.metallic, 0.0f, 1.0f);
        if (obj.metallicRoughnessTexIndex >= 0 &&
            static_cast<size_t>(obj.metallicRoughnessTexIndex) < snap.textures.size() &&
            snap.textures[static_cast<size_t>(obj.metallicRoughnessTexIndex)] && hit.hasTexCoord) {
            const glm::vec4 mrSample =
                snap.textures[static_cast<size_t>(obj.metallicRoughnessTexIndex)]->sampleBilinear(
                    hit.texCoord);
            rough = std::clamp(rough * mrSample.g, 0.01f, 1.0f);
            metallic = std::clamp(metallic * mrSample.b, 0.0f, 1.0f);
        }

        glm::vec3 emission =
            glm::max(mat.emission, glm::vec3{0.0f}) * std::max(0.0f, mat.emissiveStrength);
        if (obj.emissiveTexIndex >= 0 &&
            static_cast<size_t>(obj.emissiveTexIndex) < snap.textures.size() &&
            snap.textures[static_cast<size_t>(obj.emissiveTexIndex)] && hit.hasTexCoord) {
            emission *=
                glm::vec3(snap.textures[static_cast<size_t>(obj.emissiveTexIndex)]->sampleBilinear(
                    hit.texCoord));
        }

        const float rayBias = computeScaleAwareBias(hit.position);

        glm::vec3 direct = emission;
        if (config.enableNextEventEstimation && mat.transmission < 0.5f && metallic < 0.99f) {
            const float diffuseWeight =
                (1.0f - metallic) * (1.0f - std::clamp(mat.transmission, 0.0f, 1.0f));
            for (const CompiledLight& light : snap.compiledLights) {
                glm::vec3 toLight{0.0f, 1.0f, 0.0f};
                float lightDist = std::numeric_limits<float>::infinity();
                float atten = 1.0f;
                if (light.type == scene::LightType::Directional) {
                    toLight = light.dirToLight;
                    lightDist = 1e20f;
                } else {
                    const glm::vec3 delta = light.position - hit.position;
                    const float distSq = std::max(glm::dot(delta, delta), 1e-4f);
                    lightDist = std::sqrt(distSq);
                    toLight = delta / lightDist;
                    atten = 1.0f / distSq;
                    if (light.type == scene::LightType::Area) {
                        const float cosL = glm::dot(-toLight, light.emitNormal);
                        const float facing =
                            light.doubleSided ? std::abs(cosL) : std::max(0.0f, cosL);
                        atten *= light.area * facing;
                    }
                }
                const float nDotL = glm::dot(hit.shadingN, toLight);
                const float gDotL = glm::dot(hit.geomN, toLight);
                if (nDotL <= 0.0f || gDotL <= 0.0f || atten <= 0.0f) {
                    continue;
                }
                const core::Ray shadowRay{hit.position + hit.geomN * rayBias, toLight};
                if (!config.enableShadows ||
                    !isShadowOccluded(snap, shadowRay, kBiasedRayTMin, lightDist - rayBias)) {
                    direct +=
                        (albedo * (diffuseWeight / core::kPi)) * light.radiance * (nDotL * atten);
                }
            }

            // Include a direct diagnostic NEE sample toward emissive scene geometry when present.
            if (snap.emissiveTable.valid()) {
                const auto& emTable = snap.emissiveTable;
                const uint32_t emCount = static_cast<uint32_t>(emTable.emitters.size());
                const float uPick = std::clamp(rng.nextFloat(), 0.0f, 0.99999994f);
                uint32_t lo = 0u;
                uint32_t hi = emCount;
                while (lo + 1u < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    if (emTable.cdf[mid] <= uPick) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                const EmissiveEmitter& emitter = emTable.emitters[std::min(lo, emCount - 1u)];
                if (emitter.pmf > 0.0f && emitter.invAreaOrScale > 0.0f &&
                    emitter.objectIndex < snap.objects.size()) {
                    const CompiledObject& emObj = snap.objects[emitter.objectIndex];
                    const scene::Material& emMat = emObj.material;
                    glm::vec3 samplePos{0.0f};
                    glm::vec3 outwardN{0.0f, 1.0f, 0.0f};
                    glm::vec2 sampleUv{0.0f};
                    bool hasUv = false;
                    bool validSample = false;
                    const glm::vec2 uSurf = rng.next2D();
                    if (emObj.primitive == scene::PrimitiveType::Mesh && emObj.meshIndex >= 0 &&
                        static_cast<size_t>(emObj.meshIndex) < snap.meshes.size()) {
                        const auto& meshPtr = snap.meshes[static_cast<size_t>(emObj.meshIndex)];
                        if (meshPtr && emitter.triangleIndex < meshPtr->triangleCount()) {
                            const size_t base = static_cast<size_t>(emitter.triangleIndex) * 3u;
                            const uint32_t i0 = meshPtr->indices[base + 0u];
                            const uint32_t i1 = meshPtr->indices[base + 1u];
                            const uint32_t i2 = meshPtr->indices[base + 2u];
                            if (i0 < meshPtr->positions.size() && i1 < meshPtr->positions.size() &&
                                i2 < meshPtr->positions.size()) {
                                const float su0 = std::sqrt(std::max(0.0f, uSurf.x));
                                const float b0 = 1.0f - su0;
                                const float b1 = uSurf.y * su0;
                                const float b2 = 1.0f - b0 - b1;
                                const glm::vec3& p0 = meshPtr->positions[i0];
                                const glm::vec3& p1 = meshPtr->positions[i1];
                                const glm::vec3& p2 = meshPtr->positions[i2];
                                samplePos = glm::vec3{emObj.modelMatrix *
                                                      glm::vec4{p0 * b0 + p1 * b1 + p2 * b2, 1.0f}};
                                outwardN = safeNormalize(
                                    emObj.normalMatrix * safeNormalize(glm::cross(p1 - p0, p2 - p0),
                                                                       glm::vec3{0.0f, 1.0f, 0.0f}),
                                    glm::vec3{0.0f, 1.0f, 0.0f});
                                if (meshPtr->hasTexCoords && i0 < meshPtr->texCoords.size() &&
                                    i1 < meshPtr->texCoords.size() &&
                                    i2 < meshPtr->texCoords.size()) {
                                    sampleUv = meshPtr->texCoords[i0] * b0 +
                                               meshPtr->texCoords[i1] * b1 +
                                               meshPtr->texCoords[i2] * b2;
                                    hasUv = true;
                                }
                                validSample = true;
                            }
                        }
                    } else if (emObj.primitive != scene::PrimitiveType::Mesh) {
                        const float uPart = rng.nextFloat();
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
                            if (halfSum > 1e-12f && std::isfinite(halfSum)) {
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
                                    const float sign =
                                        ((pick - aX - aY) < 0.5f * aZ) ? -1.0f : 1.0f;
                                    pLocal = glm::vec3{uSurf.x - 0.5f, uSurf.y - 0.5f, 0.5f * sign};
                                    nLocal = glm::vec3{0.0f, 0.0f, sign};
                                }
                                validSample = true;
                            }
                            break;
                        }
                        case scene::PrimitiveType::Sphere: {
                            const float z = 1.0f - 2.0f * uSurf.x;
                            const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
                            const float phi = core::kTwoPi * uSurf.y;
                            nLocal = glm::vec3{r * std::cos(phi), z, r * std::sin(phi)};
                            pLocal = 0.5f * nLocal;
                            validSample = true;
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
                                pLocal =
                                    glm::vec3{r * std::cos(phi), 0.5f * sign, r * std::sin(phi)};
                                nLocal = glm::vec3{0.0f, sign, 0.0f};
                            }
                            validSample = true;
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
                                nLocal = glm::vec3{kConeRadialScale * cp, kConeNormalY,
                                                   kConeRadialScale * sp};
                            } else {
                                const float r = 0.5f * std::sqrt(std::max(0.0f, uSurf.x));
                                const float phi = core::kTwoPi * uSurf.y;
                                pLocal = glm::vec3{r * std::cos(phi), -0.5f, r * std::sin(phi)};
                                nLocal = glm::vec3{0.0f, -1.0f, 0.0f};
                            }
                            validSample = true;
                            break;
                        }
                        case scene::PrimitiveType::Mesh:
                            break;
                        }
                        if (emObj.primitive == scene::PrimitiveType::Plane) {
                            validSample = true;
                        }
                        if (validSample) {
                            samplePos = glm::vec3{emObj.modelMatrix * glm::vec4{pLocal, 1.0f}};
                            outwardN = safeNormalize(emObj.normalMatrix * nLocal,
                                                     glm::vec3{0.0f, 1.0f, 0.0f});
                        }
                    }

                    if (validSample) {
                        const glm::vec3 delta = samplePos - hit.position;
                        const float distSq = glm::dot(delta, delta);
                        if (distSq > 1e-8f && std::isfinite(distSq)) {
                            const float dist = std::sqrt(distSq);
                            const glm::vec3 toLight = delta / dist;
                            const float nDotL = glm::dot(hit.shadingN, toLight);
                            const float gDotL = glm::dot(hit.geomN, toLight);
                            const float cosL = std::abs(glm::dot(outwardN, -toLight));
                            if (nDotL > 0.0f && gDotL > 0.0f && cosL > 1e-4f &&
                                !isAlphaMaskDiscarded(snap, emObj, sampleUv, hasUv)) {
                                glm::vec3 emRad = glm::max(emMat.emission, glm::vec3{0.0f}) *
                                                  std::max(0.0f, emMat.emissiveStrength);
                                if (hasUv && emObj.emissiveTexIndex >= 0 &&
                                    static_cast<size_t>(emObj.emissiveTexIndex) <
                                        snap.textures.size() &&
                                    snap.textures[static_cast<size_t>(emObj.emissiveTexIndex)]) {
                                    emRad *= glm::vec3(
                                        snap.textures[static_cast<size_t>(emObj.emissiveTexIndex)]
                                            ->sampleBilinear(sampleUv));
                                }
                                float pA = emitter.invAreaOrScale;
                                if (emObj.primitive != scene::PrimitiveType::Mesh &&
                                    emObj.primitive != scene::PrimitiveType::Plane &&
                                    emObj.primitive != scene::PrimitiveType::Box) {
                                    const glm::vec3 c0{emObj.modelMatrix[0]};
                                    const glm::vec3 c1{emObj.modelMatrix[1]};
                                    const glm::vec3 c2{emObj.modelMatrix[2]};
                                    const glm::vec3 ltN{glm::dot(c0, outwardN),
                                                        glm::dot(c1, outwardN),
                                                        glm::dot(c2, outwardN)};
                                    pA *= glm::length(ltN);
                                }
                                const float pNee = (emitter.pmf * pA * distSq) / cosL;
                                if (pNee > 1e-12f && std::isfinite(pNee)) {
                                    const glm::vec3 facingN = (glm::dot(outwardN, -toLight) >= 0.0f)
                                                                  ? outwardN
                                                                  : -outwardN;
                                    const glm::vec3 shadowOrigin =
                                        hit.position + hit.geomN * rayBias;
                                    const glm::vec3 shadowTarget =
                                        samplePos + facingN * computeScaleAwareBias(samplePos);
                                    const glm::vec3 shadowDelta = shadowTarget - shadowOrigin;
                                    const float shadowDist = glm::length(shadowDelta);
                                    const bool occluded =
                                        config.enableShadows && shadowDist > kBiasedRayTMin &&
                                        isShadowOccluded(
                                            snap, core::Ray{shadowOrigin, shadowDelta / shadowDist},
                                            kBiasedRayTMin, shadowDist * (1.0f - 1e-5f));
                                    if (!occluded) {
                                        direct += (albedo * (diffuseWeight / core::kPi)) * emRad *
                                                  (nDotL / pNee);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        b.directRadiance = direct;
        radiance += throughput * direct;

        if (depth == maxBounces) {
            b.bsdfBranch = "terminal";
            out.bounces.push_back(std::move(b));
            out.terminatedReason = "max_bounces";
            out.finalRadiance = radiance;
            return out;
        }

        const float alpha = rough * rough;
        const float transmission = std::clamp(mat.transmission, 0.0f, 1.0f);
        const float ior = std::clamp(mat.ior, 1.01f, 3.5f);

        glm::vec3 nextDir{0.0f};
        glm::vec3 nextWeight{1.0f};
        bool transmitSide = false;

        if (transmission > 0.01f && rng.nextFloat() < transmission) {
            const float etaI = hit.frontFace ? 1.0f : ior;
            const float etaT = hit.frontFace ? ior : 1.0f;
            const float eta = etaI / etaT;
            const glm::vec2 uGgx = rng.next2D();
            const glm::vec3 H =
                (rough < 0.03f) ? hit.shadingN : sampleGgxHalfVector(hit.shadingN, alpha, uGgx);
            const float cosTheta = std::clamp(glm::dot(V, H), 0.0f, 1.0f);
            const float fresnel = schlickFresnelScalar(cosTheta, etaI, etaT);
            const glm::vec3 refrDir = glm::refract(-V, H, eta);
            const bool tir = glm::dot(refrDir, refrDir) < 1e-6f;
            if (tir || rng.nextFloat() < fresnel) {
                b.bsdfBranch = tir ? "dielectric_tir" : "dielectric_reflect";
                nextDir = safeNormalize(glm::reflect(-V, H), hit.geomN);
                nextWeight = glm::vec3{1.0f};
            } else {
                b.bsdfBranch = "dielectric_refract";
                nextDir = safeNormalize(refrDir, -hit.geomN);
                nextWeight = albedo;
                transmitSide = true;
            }
        } else if (metallic > 0.01f && rng.nextFloat() < metallic) {
            b.bsdfBranch = "metallic_ggx";
            const glm::vec2 uGgx = rng.next2D();
            const glm::vec3 H = sampleGgxHalfVector(hit.shadingN, alpha, uGgx);
            nextDir = safeNormalize(glm::reflect(-V, H), hit.geomN);
            nextWeight = albedo;
        } else {
            const float specProb = std::clamp(
                schlickFresnelScalar(std::max(0.0f, glm::dot(V, hit.shadingN)), 1.0f, ior), 0.04f,
                0.95f);
            if (rng.nextFloat() < specProb) {
                b.bsdfBranch = "specular_ggx";
                const glm::vec2 uGgx = rng.next2D();
                const glm::vec3 H = sampleGgxHalfVector(hit.shadingN, alpha, uGgx);
                nextDir = safeNormalize(glm::reflect(-V, H), hit.geomN);
                nextWeight = glm::vec3{1.0f};
            } else {
                b.bsdfBranch = "diffuse_lambert";
                const glm::vec2 uCos = rng.next2D();
                nextDir = sampleCosineHemisphere(hit.shadingN, uCos);
                nextWeight = albedo;
            }
        }

        b.nextDir = nextDir;
        b.nextDirDotGeomN = glm::dot(nextDir, hit.geomN);

        const bool invalidHemi =
            transmitSide ? (b.nextDirDotGeomN >= 0.0f) : (b.nextDirDotGeomN <= 0.0f);
        if (invalidHemi) {
            out.bounces.push_back(std::move(b));
            out.terminatedReason = "below_geometric_horizon";
            out.finalRadiance = radiance;
            return out;
        }

        throughput *= nextWeight;
        b.throughput = throughput;
        out.bounces.push_back(std::move(b));

        if (std::max({throughput.r, throughput.g, throughput.b}) < 1e-5f) {
            out.terminatedReason = "absorbed";
            out.finalRadiance = radiance;
            return out;
        }

        const glm::vec3 offsetN = transmitSide ? -hit.geomN : hit.geomN;
        ray = core::Ray{hit.position + offsetN * rayBias, nextDir};
    }

    out.terminatedReason = "max_bounces";
    out.finalRadiance = radiance;
    return out;
}

} // namespace

PixelTraceDebug tracePixelDebug(const scene::Scene& scene, const RenderConfig& config, uint32_t px,
                                uint32_t py, uint32_t sampleIndex) {
    PixelTraceDebug out{};
    out.px = px;
    out.py = py;
    if (config.width == 0u || config.height == 0u || px >= config.width || py >= config.height) {
        out.terminatedReason = "out_of_bounds";
        return out;
    }

    const auto snap = SceneSnapshot::buildFromScene(scene);
    if (!snap) {
        out.terminatedReason = "snapshot_error";
        return out;
    }
    return tracePixelOnSnapshot(*snap, config, px, py, sampleIndex);
}

std::vector<PixelTraceDebug> tracePixelsDebug(const scene::Scene& scene, const RenderConfig& config,
                                              std::span<const glm::uvec2> pixels,
                                              uint32_t sampleIndex) {
    std::vector<PixelTraceDebug> results;
    results.reserve(pixels.size());
    if (pixels.empty()) {
        return results;
    }

    const auto snap = SceneSnapshot::buildFromScene(scene);
    for (const glm::uvec2 coord : pixels) {
        if (!snap) {
            PixelTraceDebug errTrace{};
            errTrace.px = coord.x;
            errTrace.py = coord.y;
            errTrace.terminatedReason = "snapshot_error";
            results.push_back(std::move(errTrace));
        } else {
            results.push_back(tracePixelOnSnapshot(*snap, config, coord.x, coord.y, sampleIndex));
        }
    }
    return results;
}

void renderDiagnosticAov(const scene::Scene& scene, const RenderConfig& config,
                         DiagnosticAovMode mode, scene::Framebuffer& outFramebuffer) {
    const uint32_t w = std::max(1u, config.width);
    const uint32_t h = std::max(1u, config.height);
    size_t totalPixels = 0;
    size_t totalBytes = 0;
    if (!checkedRgba8Size(w, h, totalPixels, totalBytes)) {
        return;
    }

    outFramebuffer.resizeAndClear(w, h, glm::vec3{0.0f}, 1.0f, false);

    const auto snap = SceneSnapshot::buildFromScene(scene);
    if (!snap) {
        return;
    }

    const float aspect = static_cast<float>(w) / static_cast<float>(h);
    const bool applySrgb = (mode == DiagnosticAovMode::Albedo);
    std::vector<glm::vec3> linearTile(totalPixels, glm::vec3{0.0f});
    std::vector<uint8_t> rgba8Strip;
    if (!applySrgb) {
        rgba8Strip.resize(totalBytes, 255u);
    }

    for (uint32_t y = 0u; y < h; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
        for (uint32_t x = 0u; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const core::Ray ray = snap->camera.screenPointToRay(glm::vec2{u, v}, aspect);
            const DiagHit hit = intersectSnapshot(*snap, ray, kBiasedRayTMin,
                                                  std::numeric_limits<float>::infinity());

            glm::vec3 color{0.02f, 0.025f, 0.04f};
            if (hit.hit) {
                const CompiledObject& obj = snap->objects[hit.objectIndex];
                switch (mode) {
                case DiagnosticAovMode::Albedo: {
                    color = glm::clamp(obj.material.albedo, glm::vec3{0.0f}, glm::vec3{1.0f});
                    if (obj.albedoTexIndex >= 0 &&
                        static_cast<size_t>(obj.albedoTexIndex) < snap->textures.size() &&
                        snap->textures[static_cast<size_t>(obj.albedoTexIndex)] &&
                        hit.hasTexCoord) {
                        color *= glm::vec3(
                            snap->textures[static_cast<size_t>(obj.albedoTexIndex)]->sampleBilinear(
                                hit.texCoord));
                    }
                    break;
                }
                case DiagnosticAovMode::ShadingNormals:
                    color = glm::clamp(hit.shadingN * 0.5f + glm::vec3{0.5f}, glm::vec3{0.0f},
                                       glm::vec3{1.0f});
                    break;
                case DiagnosticAovMode::GeomNormals:
                    color = glm::clamp(hit.geomN * 0.5f + glm::vec3{0.5f}, glm::vec3{0.0f},
                                       glm::vec3{1.0f});
                    break;
                case DiagnosticAovMode::NormalDeviation: {
                    const float cosA =
                        std::clamp(glm::dot(hit.geomN, hit.rawShadingN), -1.0f, 1.0f);
                    const float deg = std::acos(cosA) * core::kRadToDeg;
                    color = falseColorHeat(deg / 45.0f);
                    break;
                }
                case DiagnosticAovMode::Depth: {
                    const float d = 1.0f / (1.0f + 0.15f * std::max(0.0f, hit.t));
                    color = glm::vec3{d};
                    break;
                }
                case DiagnosticAovMode::ObjectId: {
                    const uint64_t oid = obj.sourceObjectId.valid()
                                             ? obj.sourceObjectId.value
                                             : static_cast<uint64_t>(hit.objectIndex + 1u);
                    color = objectIdHashColor(oid);
                    break;
                }
                }
            }
            const size_t idx = static_cast<size_t>(y) * w + x;
            linearTile[idx] = color;
            if (!applySrgb) {
                const size_t o = idx * 4u;
                rgba8Strip[o + 0u] = float01ToByte(color.r);
                rgba8Strip[o + 1u] = float01ToByte(color.g);
                rgba8Strip[o + 2u] = float01ToByte(color.b);
                rgba8Strip[o + 3u] = 255u;
            }
        }
    }

    if (applySrgb) {
        outFramebuffer.writeTile(0u, 0u, w, h, linearTile, 1.0f, false);
    } else {
        outFramebuffer.writePreResolvedStrip(0u, h, linearTile, rgba8Strip, w);
    }
}

} // namespace rs::render
