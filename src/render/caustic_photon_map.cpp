#include "render/caustic_photon_map.hpp"

#include "core/math.hpp"
#include "core/simd.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <numbers>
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
constexpr uint32_t kMinPhotonCount = 1000u;
constexpr uint32_t kMaxPhotonCount = 2000000u;
constexpr uint32_t kMaxPhotonDepth = 8u;
constexpr uint32_t kPhotonSeedSalt = 0xCA0571C5u;
constexpr uint32_t kMaxAlphaPassThroughs = 32u;
constexpr uint32_t kMaxFalseBoundaryPassThroughs = 16u;
constexpr int kMaxMediumStack = 6;
constexpr float kMinAlpha = 0.002f;
constexpr float kSmoothRoughnessCutoff = 0.005f;
constexpr float kMaxPreDivFluxLum = 1e6f;
constexpr float kMaxDepositedPhotonFluxLum = 50.0f;
constexpr uint32_t kMinHashTableSize = 1024u;
constexpr uint32_t kMaxHashTableSize = 1u << 21u;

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
    Pcg32Rng(uint32_t photonIdx, uint32_t salt) noexcept {
        const uint32_t h0 = pcgHash(photonIdx ^ pcgHash(salt + 0x9e3779b9u));
        const uint32_t h1 = pcgHash(salt ^ pcgHash(photonIdx + 0x85ebca6bu));
        const uint64_t initState = (static_cast<uint64_t>(pcgHash(h0 ^ h1)) << 32u) |
                                   static_cast<uint64_t>(pcgHash(h0 + h1 * 0x27d4eb2du + 1u));
        const uint64_t initSeq =
            (static_cast<uint64_t>(pcgHash(photonIdx * 0x27d4eb2du ^ salt)) << 32u) |
            static_cast<uint64_t>(pcgHash(salt * 0x165667b1u ^ (photonIdx + 17u)));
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

[[nodiscard]] inline glm::vec3 sampleCosineHemisphere(float u1, float u2) noexcept {
    const glm::vec2 disk = sampleConcentricDisk(glm::vec2{u1, u2});
    const float z = std::sqrt(std::max(0.0f, 1.0f - disk.x * disk.x - disk.y * disk.y));
    return glm::vec3{disk.x, disk.y, z};
}

[[nodiscard]] inline glm::vec3 sampleUniformCone(const glm::vec3& axis, float oneMinusCosMax,
                                                 float u1, float u2) noexcept {
    const float oneMinusCos = u1 * oneMinusCosMax;
    const float cosTheta = std::clamp(1.0f - oneMinusCos, -1.0f, 1.0f);
    const float sinTheta = std::sqrt(std::max(0.0f, oneMinusCos * (2.0f - oneMinusCos)));
    const float phi = core::kTwoPi * u2;
    const glm::vec3 t = makeFallbackTangent(axis);
    const glm::vec3 b = glm::cross(axis, t);
    return safeNormalize(
        t * (sinTheta * std::cos(phi)) + b * (sinTheta * std::sin(phi)) + axis * cosTheta, axis);
}

// ============================================================================
// Ray Traversal (BVH4 / SIMD AABB4 Scan matching PathTracerCpuEngine)
// ============================================================================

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
    outHit.localGeometricNormal = localHit.normal;
    outHit.frontFace = localHit.frontFace;
    outHit.isMesh = false;
    return true;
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

// ============================================================================
// Chromatic Dispersion, Nested Dielectrics, Fresnel & GGX Microfacet Helpers
// ============================================================================

[[nodiscard]] inline glm::vec3 evalSpectralRgbWeight(float u) noexcept {
    auto band = [](float x, float lo, float hi) noexcept -> float {
        if (x <= lo || x >= hi) {
            return 0.0f;
        }
        const float t = (x - lo) / (hi - lo);
        return 2.0f * (1.0f - std::cos(core::kTwoPi * t));
    };
    return glm::vec3{band(u, 0.5f, 1.0f), band(u, 0.25f, 0.75f), band(u, 0.0f, 0.5f)};
}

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

// ============================================================================
// Emissive Geometry Sampling (matching PathTracerCpuEngine exact area PDFs)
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
    if (maxComponent(lightRadiance) <= 1e-9f) {
        return false;
    }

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

// ============================================================================
// Caustic Casters & Emitter Power CDF
// ============================================================================

struct CausticCaster {
    glm::vec3 center{0.0f};
    float radius = 0.0f;
};

struct PointCasterCone {
    glm::vec3 axis{0.0f, 1.0f, 0.0f};
    float cosMax = -1.0f;
    float oneMinusCosMax = 2.0f;
    bool fullSphere = false;
};

struct LocalSurfaceCone {
    glm::vec3 axis{0.0f, 1.0f, 0.0f};
    float cosMax = 1.0f;
    float oneMinusCosMax = 0.0f;
    float omega = 0.0f;
};

enum class PhotonEmitterKind : uint8_t {
    Directional = 0,
    Point = 1,
    Area = 2,
    EmissiveTable = 3,
};

struct PhotonEmitter {
    PhotonEmitterKind kind = PhotonEmitterKind::Point;
    size_t lightIndex = 0u;
    float pmf = 0.0f;
    float totalCasterMeasure = 0.0f; // sum(A_k) for Directional, sum(Omega_k) for Point
    float safeArea = 0.0f;           // Area light surface area
    std::vector<float> casterCdf;    // Directional / Point per-caster selection CDF
    std::vector<PointCasterCone> pointCones;
};

[[nodiscard]] std::vector<float> buildNormalizedCdf(const std::vector<double>& weights,
                                                    double totalSum) {
    const size_t n = weights.size();
    std::vector<float> cdf(n + 1u, 0.0f);
    if (n == 0u || !(totalSum > 0.0) || !std::isfinite(totalSum)) {
        return cdf;
    }
    const double invTotal = 1.0 / totalSum;
    double running = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        running += weights[i];
        const float prev = cdf[i];
        const float c = static_cast<float>(running * invTotal);
        cdf[i + 1u] = std::clamp(c, prev, 1.0f);
    }
    cdf[n] = 1.0f;
    return cdf;
}

/// Samples an outgoing photon direction from surface point `samplePos` (unit normal `emitNormal`,
/// emission flag `doubleSided`) aimed into visible caustic caster bounding cones with exact
/// overlap-corrected mixture PDF, or cosine-hemisphere fallback if behind plane or enclosed.
/// Outputs `outDir` and `outCosOverPdfOmega = cosLight / p_Omega(outDir | samplePos)`.
[[nodiscard]] bool
sampleDirectionFromSurfaceTowardCasters(const glm::vec3& samplePos, const glm::vec3& emitNormal,
                                        bool doubleSided, const std::vector<CausticCaster>& casters,
                                        std::vector<LocalSurfaceCone>& scratchCones, Pcg32Rng& rng,
                                        glm::vec3& outDir, float& outCosOverPdfOmega) noexcept {
    scratchCones.clear();
    double sumOmegaD = 0.0;
    bool enclosesPoint = false;

    for (const CausticCaster& caster : casters) {
        const glm::vec3 toC = caster.center - samplePos;
        if (!doubleSided && glm::dot(toC, emitNormal) <= -caster.radius) {
            continue;
        }
        const float distSq = glm::dot(toC, toC);
        if (!std::isfinite(distSq) || distSq <= caster.radius * caster.radius) {
            enclosesPoint = true;
            break;
        }
        const float dist = std::sqrt(distSq);
        const double sinTheta = static_cast<double>(caster.radius) / static_cast<double>(dist);
        const double sin2 = std::min(sinTheta * sinTheta, 1.0);
        const double cosMaxD = std::sqrt(std::max(0.0, 1.0 - sin2));
        const double oneMinusCosMaxD = sin2 / (1.0 + cosMaxD);
        constexpr double kTwoPiD = 2.0 * std::numbers::pi_v<double>;
        const double omegaD = kTwoPiD * oneMinusCosMaxD;
        if (omegaD > 1e-12 && std::isfinite(omegaD)) {
            scratchCones.push_back(LocalSurfaceCone{
                toC / dist,
                static_cast<float>(cosMaxD),
                static_cast<float>(oneMinusCosMaxD),
                static_cast<float>(omegaD),
            });
            sumOmegaD += omegaD;
        }
    }

    if (enclosesPoint || scratchCones.empty() || !(sumOmegaD > 1e-12) ||
        !std::isfinite(sumOmegaD)) {
        const glm::vec3 chosenN =
            (doubleSided && rng.nextFloat() < 0.5f) ? -emitNormal : emitNormal;
        const glm::vec3 localDir = sampleCosineHemisphere(rng.nextFloat(), rng.nextFloat());
        if (localDir.z <= 1e-6f) {
            return false;
        }
        const glm::vec3 t = makeFallbackTangent(chosenN);
        const glm::vec3 b = glm::cross(chosenN, t);
        outDir = safeNormalize(t * localDir.x + b * localDir.y + chosenN * localDir.z, chosenN);
        outCosOverPdfOmega = doubleSided ? core::kTwoPi : core::kPi;
        return true;
    }

    const double uPick = static_cast<double>(rng.nextFloat()) * sumOmegaD;
    size_t chosenIdx = scratchCones.size() - 1u;
    double accum = 0.0;
    for (size_t i = 0u; i < scratchCones.size(); ++i) {
        accum += static_cast<double>(scratchCones[i].omega);
        if (uPick < accum) {
            chosenIdx = i;
            break;
        }
    }

    const float sumOmega = static_cast<float>(sumOmegaD);

    const LocalSurfaceCone& chosen = scratchCones[chosenIdx];
    const glm::vec3 dir =
        sampleUniformCone(chosen.axis, chosen.oneMinusCosMax, rng.nextFloat(), rng.nextFloat());

    const float cosLightRaw = glm::dot(dir, emitNormal);
    if (!doubleSided && cosLightRaw <= 1e-6f) {
        return false;
    }
    const float cosLight = doubleSided ? std::abs(cosLightRaw) : cosLightRaw;
    if (cosLight <= 1e-6f) {
        return false;
    }

    uint32_t overlapCount = 1u;
    for (size_t j = 0u; j < scratchCones.size(); ++j) {
        if (j == chosenIdx) {
            continue;
        }
        if (glm::dot(dir, scratchCones[j].axis) >= scratchCones[j].cosMax) {
            ++overlapCount;
        }
    }

    outDir = dir;
    outCosOverPdfOmega = cosLight * (sumOmega / static_cast<float>(overlapCount));
    return std::isfinite(outCosOverPdfOmega) && outCosOverPdfOmega > 0.0f;
}

/// Emits one forward photon ray `(outRay, outFlux)` from the unified power-weighted light CDF.
[[nodiscard]] bool emitCausticPhoton(const SceneSnapshot& snapshot, const RenderConfig& config,
                                     const std::vector<CausticCaster>& casters,
                                     const std::vector<PhotonEmitter>& emitters,
                                     const std::vector<float>& emitterCdf,
                                     const core::Aabb& sceneBounds,
                                     std::vector<LocalSurfaceCone>& scratchCones, Pcg32Rng& rng,
                                     core::Ray& outRay, glm::vec3& outFlux) noexcept {
    const uint32_t emitterCount = static_cast<uint32_t>(emitters.size());
    const float uEmitter = std::clamp(rng.nextFloat(), 0.0f, 0.99999994f);
    const uint32_t emitterIdx = sampleCdfIndex(emitterCdf.data(), emitterCount, uEmitter);
    if (emitterIdx >= emitterCount) {
        return false;
    }

    const PhotonEmitter& emitter = emitters[emitterIdx];
    if (!(emitter.pmf > 0.0f) || !std::isfinite(emitter.pmf)) {
        return false;
    }

    switch (emitter.kind) {
    case PhotonEmitterKind::Directional: {
        const CompiledLight& light = snapshot.compiledLights[emitter.lightIndex];
        const glm::vec3 lightRad = sanitizeNonNegVec3(light.radiance);
        const uint32_t casterCount = static_cast<uint32_t>(casters.size());
        const float uCaster = std::clamp(rng.nextFloat(), 0.0f, 0.99999994f);
        const uint32_t chosenIdx = sampleCdfIndex(emitter.casterCdf.data(), casterCount, uCaster);
        const CausticCaster& caster = casters[chosenIdx];

        glm::vec3 dirToLight = safeNormalize(light.dirToLight, glm::vec3{0.0f, 1.0f, 0.0f});
        if (light.angularRadiusRad > 1e-5f && std::isfinite(light.angularRadiusRad)) {
            const float clampedHalfAngle =
                std::clamp(light.angularRadiusRad, 0.0f, 0.49f * core::kPi);
            const float sinHalf = std::sin(0.5f * clampedHalfAngle);
            const float oneMinusCosMax = 2.0f * sinHalf * sinHalf;
            dirToLight =
                sampleUniformCone(dirToLight, oneMinusCosMax, rng.nextFloat(), rng.nextFloat());
        }

        const glm::vec3 photonDir = -dirToLight;
        const glm::vec3 lightT = makeFallbackTangent(dirToLight);
        const glm::vec3 lightB = glm::cross(dirToLight, lightT);
        const glm::vec2 disk = sampleConcentricDisk(rng.next2D()) * caster.radius;
        const glm::vec3 diskPoint = caster.center + lightT * disk.x + lightB * disk.y;

        // Place origin strictly behind the exact AABB support corner along +dirToLight so it
        // clears every object in the scene without inflating far-plane distance on large floors.
        const glm::vec3 supportCorner{
            (dirToLight.x >= 0.0f) ? sceneBounds.max.x : sceneBounds.min.x,
            (dirToLight.y >= 0.0f) ? sceneBounds.max.y : sceneBounds.min.y,
            (dirToLight.z >= 0.0f) ? sceneBounds.max.z : sceneBounds.min.z,
        };
        const float distToFront = glm::dot(supportCorner - diskPoint, dirToLight);
        const float minDepth = std::max(distToFront, caster.radius);
        const float pad = std::max(0.05f, 1e-3f * std::max(1.0f, std::abs(minDepth)));
        const float offsetDist = minDepth + pad;
        const glm::vec3 origin = diskPoint + dirToLight * offsetDist;

        uint32_t overlapCount = 1u;
        for (size_t j = 0u; j < casters.size(); ++j) {
            if (j == chosenIdx) {
                continue;
            }
            const glm::vec3 toC = casters[j].center - origin;
            const float proj = glm::dot(toC, photonDir);
            const glm::vec3 perp = toC - photonDir * proj;
            if (glm::dot(perp, perp) <= casters[j].radius * casters[j].radius) {
                ++overlapCount;
            }
        }

        outRay = core::Ray{origin, photonDir};
        outFlux = lightRad *
                  (emitter.totalCasterMeasure / (static_cast<float>(overlapCount) * emitter.pmf));
        return true;
    }

    case PhotonEmitterKind::Point: {
        const CompiledLight& light = snapshot.compiledLights[emitter.lightIndex];
        const glm::vec3 lightRad = sanitizeNonNegVec3(light.radiance);
        const uint32_t casterCount = static_cast<uint32_t>(casters.size());
        const float uCaster = std::clamp(rng.nextFloat(), 0.0f, 0.99999994f);
        const uint32_t chosenIdx = sampleCdfIndex(emitter.casterCdf.data(), casterCount, uCaster);
        const PointCasterCone& cone = emitter.pointCones[chosenIdx];

        glm::vec3 photonDir{0.0f, -1.0f, 0.0f};
        if (cone.fullSphere) {
            const float z = 1.0f - 2.0f * rng.nextFloat();
            const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            const float phi = core::kTwoPi * rng.nextFloat();
            photonDir = glm::vec3{r * std::cos(phi), z, r * std::sin(phi)};
        } else {
            photonDir =
                sampleUniformCone(cone.axis, cone.oneMinusCosMax, rng.nextFloat(), rng.nextFloat());
        }

        uint32_t overlapCount = 1u;
        for (size_t j = 0u; j < emitter.pointCones.size(); ++j) {
            if (j == chosenIdx) {
                continue;
            }
            const PointCasterCone& other = emitter.pointCones[j];
            if (other.fullSphere || glm::dot(photonDir, other.axis) >= other.cosMax) {
                ++overlapCount;
            }
        }

        outRay = core::Ray{light.position, photonDir};
        outFlux = lightRad *
                  (emitter.totalCasterMeasure / (static_cast<float>(overlapCount) * emitter.pmf));
        return true;
    }

    case PhotonEmitterKind::Area: {
        const CompiledLight& light = snapshot.compiledLights[emitter.lightIndex];
        const glm::vec3 lightRad = sanitizeNonNegVec3(light.radiance);
        const float u = rng.nextFloat() - 0.5f;
        const float v = rng.nextFloat() - 0.5f;
        const glm::vec3 samplePos =
            light.position + light.axisU * (u * light.width) + light.axisV * (v * light.height);
        const glm::vec3 emitNormal = safeNormalize(light.emitNormal, glm::vec3{0.0f, -1.0f, 0.0f});

        glm::vec3 photonDir{0.0f};
        float cosOverPdfOmega = 0.0f;
        if (!sampleDirectionFromSurfaceTowardCasters(samplePos, emitNormal, light.doubleSided,
                                                     casters, scratchCones, rng, photonDir,
                                                     cosOverPdfOmega)) {
            return false;
        }

        outRay = core::Ray{samplePos, photonDir};
        outFlux = lightRad * (emitter.safeArea * cosOverPdfOmega / emitter.pmf);
        return true;
    }

    case PhotonEmitterKind::EmissiveTable: {
        EmissivePointSample emSample{};
        if (!sampleEmissiveEmitterPoint(snapshot, rng, emSample)) {
            return false;
        }

        glm::vec3 lightRad{0.0f};
        bool lightIsDielectric = false;
        if (!evalEmissiveSampleRadiance(snapshot, config, *emSample.obj, emSample.uv,
                                        emSample.hasUv, lightRad, lightIsDielectric)) {
            return false;
        }

        const float pA =
            evalEmissiveAreaPdf(*emSample.obj, *emSample.emitter, emSample.outwardWorldN);
        if (!(pA > 0.0f) || !std::isfinite(pA)) {
            return false;
        }

        const bool doubleSided = !lightIsDielectric;
        glm::vec3 photonDir{0.0f};
        float cosOverPdfOmega = 0.0f;
        if (!sampleDirectionFromSurfaceTowardCasters(emSample.pos, emSample.outwardWorldN,
                                                     doubleSided, casters, scratchCones, rng,
                                                     photonDir, cosOverPdfOmega)) {
            return false;
        }

        const glm::vec3 emitSideN = (glm::dot(photonDir, emSample.outwardWorldN) >= 0.0f)
                                        ? emSample.outwardWorldN
                                        : -emSample.outwardWorldN;
        const float posScale = std::max(1.0f, maxAbsComponent(emSample.pos));
        const float spawnBias = kBaseRayBias * (std::isfinite(posScale) ? posScale : 1.0f);

        outRay = core::Ray{emSample.pos + emitSideN * spawnBias, photonDir};
        outFlux = lightRad * (cosOverPdfOmega / (emSample.emitter->pmf * pA * emitter.pmf));
        return true;
    }
    }

    return false;
}

inline void depositCausticPhoton(const glm::vec3& pos, const glm::vec3& geomN,
                                 const glm::vec3& preDivFlux, float invTotalPhotons,
                                 std::vector<CausticPhoton>& outPhotons) {
    if (!isFiniteVec3(pos) || !isFiniteVec3(geomN) || !isFiniteVec3(preDivFlux)) {
        return;
    }
    const glm::vec3 scaledFlux = clampLuminance(
        glm::max(preDivFlux, glm::vec3{0.0f}) * invTotalPhotons, kMaxDepositedPhotonFluxLum);
    if (!isFiniteVec3(scaledFlux) || maxComponent(scaledFlux) <= 1e-12f) {
        return;
    }

    CausticPhoton p{};
    p.posAndPad[0] = pos.x;
    p.posAndPad[1] = pos.y;
    p.posAndPad[2] = pos.z;
    p.posAndPad[3] = 0.0f;
    p.fluxAndPad[0] = scaledFlux.r;
    p.fluxAndPad[1] = scaledFlux.g;
    p.fluxAndPad[2] = scaledFlux.b;
    p.fluxAndPad[3] = 0.0f;
    p.normalAndPad[0] = geomN.x;
    p.normalAndPad[1] = geomN.y;
    p.normalAndPad[2] = geomN.z;
    p.normalAndPad[3] = 0.0f;
    outPhotons.push_back(p);
}

/// Traces one forward caustic photon along `L S+ D` paths, honoring nested dielectric medium
/// priorities, Beer-Lambert absorption, Cauchy chromatic dispersion, and AlphaMode::Mask cutouts.
void traceCausticPhoton(const SceneSnapshot& snapshot, const RenderConfig& config, core::Ray ray,
                        glm::vec3 flux, float invTotalPhotons, Pcg32Rng& rng,
                        std::vector<CausticPhoton>& outPhotons) {
    flux = clampLuminance(flux, kMaxPreDivFluxLum);
    if (!isFiniteVec3(flux) || maxComponent(flux) <= 1e-12f) {
        return;
    }

    std::array<DielectricMedium, kMaxMediumStack> mediumStack{};
    int mediumDepth = 0;
    float heroLambdaNm = 0.0f;
    uint32_t specularBounces = 0u;

    auto applySigmaAAbsorption = [&](const glm::vec3& sigmaA, float travelT) noexcept {
        if (maxComponent(sigmaA) > 0.0f && std::isfinite(travelT) && travelT > 0.0f) {
            flux *= glm::exp(-sigmaA * travelT);
        }
    };

    for (uint32_t bounce = 0u; bounce <= kMaxPhotonDepth; ++bounce) {
        SceneHit hit{};
        float accumT = 0.0f;
        bool pathTerminated = false;
        uint32_t alphaPassThroughs = 0u;
        uint32_t falseBoundaryPassThroughs = 0u;

        for (;;) {
            const float stepTMin =
                (bounce == 0u && alphaPassThroughs == 0u && falseBoundaryPassThroughs == 0u)
                    ? kBaseRayBias
                    : kBiasedRayTMin;
            hit = traceClosest(snapshot, ray, stepTMin, std::numeric_limits<float>::infinity(),
                               config.useBvh);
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

            // Nested dielectric false-boundary overlap pass-through (exact match with CPU PT).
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

        if (pathTerminated || !hit.hit || hit.object == nullptr) {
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
        float rawRoughness =
            std::isfinite(mat.roughness) ? std::clamp(mat.roughness, 0.0f, 1.0f) : 0.5f;
        float metallic = std::isfinite(mat.metallic) ? std::clamp(mat.metallic, 0.0f, 1.0f) : 0.0f;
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
            if (obj.normalTexIndex >= 0 && hit.hasTangent &&
                static_cast<size_t>(obj.normalTexIndex) < texCount) {
                const glm::vec3 nTex = glm::vec3{
                    snapshot.textures[static_cast<size_t>(obj.normalTexIndex)]->sampleBilinear(
                        hit.texCoord)};
                if (isFiniteVec3(nTex)) {
                    glm::vec3 tsN = nTex * 2.0f - glm::vec3{1.0f};
                    tsN.x *= normalStrength;
                    tsN.y *= normalStrength;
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
        baseColor = sanitizeClamp01(baseColor);

        const float glassWeight = (1.0f - metallic) * effTransmission;
        const float opaqueDielWeight = (1.0f - metallic) * (1.0f - effTransmission);
        const bool isDielectricHit = (glassWeight > 1e-4f);
        const bool isInternalExit = !hit.frontFace && isDielectricHit;

        // Beer-Lambert volume absorption along the traveled segment inside the active medium.
        const DielectricMedium activeMed = getActiveMedium(mediumStack, mediumDepth);
        const glm::vec3 hitSigmaA = isDielectricHit ? computeMediumSigmaA(mat) : glm::vec3{0.0f};
        if (mediumDepth > 0) {
            applySigmaAAbsorption(activeMed.sigmaA, hit.t);
        } else if (isInternalExit) {
            applySigmaAAbsorption(hitSigmaA, hit.t);
        }
        if (!isFiniteVec3(flux) || maxComponent(flux) <= 1e-12f) {
            break;
        }

        const bool isDiffuseReceiver =
            !isInternalExit && (opaqueDielWeight > 0.05f) && (rawRoughness > 0.15f);
        const bool isReflectiveConductor =
            config.enableReflections && (metallic > 0.5f) && (rawRoughness < 0.25f);

        // Non-specular diffuse receiver (without a dielectric transmission lobe): deposit & stop.
        if (isDiffuseReceiver && !isDielectricHit) {
            if (specularBounces >= 1u) {
                depositCausticPhoton(hit.position, hit.geometricNormal, flux, invTotalPhotons,
                                     outPhotons);
            }
            break;
        }

        // Mixed partially-transmissive rough dielectric + diffuse: deposit diffuse share if
        // already on a caustic path, then continue tracking the transmissive share.
        if (isDiffuseReceiver && isDielectricHit && specularBounces >= 1u) {
            depositCausticPhoton(hit.position, hit.geometricNormal, flux * opaqueDielWeight,
                                 invTotalPhotons, outPhotons);
        }

        if (bounce >= kMaxPhotonDepth) {
            break;
        }

        if (!isDielectricHit && !isReflectiveConductor) {
            break;
        }

        N = ensureValidShadingNormal(hit.geometricNormal, -ray.dir, N);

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

        const float clampedAniso =
            std::isfinite(mat.anisotropy) ? std::clamp(mat.anisotropy, 0.0f, 1.0f) : 0.0f;
        const float alpha = std::max(rawRoughness * rawRoughness, kMinAlpha);
        const float ax = std::max(alpha * (1.0f + clampedAniso), kMinAlpha);
        const float ay = std::max(alpha * (1.0f - clampedAniso), kMinAlpha);

        const float hitMaxCoord = maxAbsComponent(hit.position);
        const float posScale = std::isfinite(hitMaxCoord) ? std::max(1.0f, hitMaxCoord) : 1.0f;
        const float rayBias = kBaseRayBias * posScale;

        glm::vec3 wiLocal{0.0f, 0.0f, 1.0f};
        bool isTransmission = false;

        bool chooseDielectric = isDielectricHit;
        float lobeScale = 1.0f;
        if (isDielectricHit && isReflectiveConductor && hit.frontFace) {
            const float specSum = glassWeight + metallic;
            const float pGlass = glassWeight / std::max(specSum, 1e-8f);
            chooseDielectric = (rng.nextFloat() < pGlass);
            lobeScale = specSum;
        } else if (isDielectricHit && hit.frontFace) {
            lobeScale = glassWeight;
        } else if (!isDielectricHit) {
            lobeScale = metallic;
        }

        if (lobeScale < 1.0f) {
            flux *= lobeScale;
            if (!isFiniteVec3(flux) || maxComponent(flux) <= 1e-12f) {
                break;
            }
        }

        if (chooseDielectric) {
            const DielectricMedium hitMed{
                hit.objectIndex,
                std::isfinite(mat.ior) ? std::max(mat.ior, 1.0001f) : 1.5f,
                std::isfinite(mat.dispersion) ? std::clamp(mat.dispersion, 0.0f, 5.0f) : 0.0f,
                hitSigmaA,
                std::clamp(mat.mediumPriority, -100, 100),
            };

            DielectricMedium medI = activeMed;
            DielectricMedium medT = hitMed;
            if (!hit.frontFace) {
                medI = hitMed;
                medT = getActiveMediumExcluding(mediumStack, mediumDepth, hit.objectIndex);
            }

            // Lock a continuous hero wavelength on the first dispersive dielectric interface.
            if (heroLambdaNm <= 0.0f && (medI.dispersion > 1e-5f || medT.dispersion > 1e-5f)) {
                const float uSpec = rng.nextFloat();
                heroLambdaNm = 420.0f + 260.0f * uSpec;
                flux *= evalSpectralRgbWeight(uSpec);
                if (!isFiniteVec3(flux) || maxComponent(flux) <= 1e-12f) {
                    break;
                }
            }

            const float etaI = evalDispersiveIor(medI.ior, medI.dispersion, heroLambdaNm);
            const float etaT = evalDispersiveIor(medT.ior, medT.dispersion, heroLambdaNm);
            const float eta = etaI / etaT;
            const float eta2 = eta * eta;

            // Forward photon transport: radiant flux Phi is invariant across refraction (NO eta^2
            // radiance Jacobian; Jensen 2001).
            if (rawRoughness < kSmoothRoughnessCutoff) {
                const float cosI = std::clamp(woLocal.z, 0.0f, 1.0f);
                const float fresnel = fresnelDielectric(cosI, etaI, etaT);
                const float sin2T = eta2 * std::max(0.0f, 1.0f - cosI * cosI);

                if (!config.enableReflections) {
                    if (sin2T >= 1.0f || fresnel >= 1.0f) {
                        break;
                    }
                    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
                    wiLocal = glm::vec3{-eta * woLocal.x, -eta * woLocal.y, -cosT};
                    flux *= (1.0f - fresnel);
                    if (hit.frontFace) {
                        flux *= baseColor;
                    }
                    isTransmission = true;
                } else if (sin2T >= 1.0f || rng.nextFloat() < fresnel) {
                    wiLocal = glm::vec3{-woLocal.x, -woLocal.y, woLocal.z};
                    isTransmission = false;
                } else {
                    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
                    wiLocal = glm::vec3{-eta * woLocal.x, -eta * woLocal.y, -cosT};
                    if (hit.frontFace) {
                        flux *= baseColor;
                    }
                    isTransmission = true;
                }
            } else {
                const glm::vec3 h =
                    sampleGgxVndfAniso(woLocal, ax, ay, rng.nextFloat(), rng.nextFloat());
                const float vDotH = std::clamp(glm::dot(woLocal, h), 0.0f, 1.0f);
                const float fresnel = fresnelDielectric(vDotH, etaI, etaT);
                const float sin2T = eta2 * std::max(0.0f, 1.0f - vDotH * vDotH);
                const float g1 = std::max(ggxG1Aniso(woLocal, ax, ay), 1e-6f);

                if (!config.enableReflections) {
                    if (sin2T >= 1.0f || fresnel >= 1.0f) {
                        break;
                    }
                    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
                    wiLocal =
                        safeNormalize((eta * vDotH - cosT) * h - eta * woLocal, glm::vec3{0.0f});
                    if (wiLocal.z >= -1e-6f || glm::dot(wiLocal, wiLocal) < 0.5f) {
                        break;
                    }
                    const float g2 = ggxG2Aniso(woLocal, wiLocal, ax, ay);
                    flux *= (1.0f - fresnel) * (g2 / g1);
                    if (hit.frontFace) {
                        flux *= baseColor;
                    }
                    isTransmission = true;
                } else if (sin2T >= 1.0f || rng.nextFloat() < fresnel) {
                    wiLocal = 2.0f * vDotH * h - woLocal;
                    if (wiLocal.z <= 1e-6f) {
                        break;
                    }
                    const float g2 = ggxG2Aniso(woLocal, wiLocal, ax, ay);
                    flux *= (g2 / g1);
                    isTransmission = false;
                } else {
                    const float cosT = std::sqrt(std::max(0.0f, 1.0f - sin2T));
                    wiLocal =
                        safeNormalize((eta * vDotH - cosT) * h - eta * woLocal, glm::vec3{0.0f});
                    if (wiLocal.z >= -1e-6f || glm::dot(wiLocal, wiLocal) < 0.5f) {
                        break;
                    }
                    const float g2 = ggxG2Aniso(woLocal, wiLocal, ax, ay);
                    flux *= (g2 / g1);
                    if (hit.frontFace) {
                        flux *= baseColor;
                    }
                    isTransmission = true;
                }
            }

            if (isTransmission) {
                if (hit.frontFace) {
                    pushMedium(mediumStack, mediumDepth, hitMed);
                } else {
                    popMediumByObject(mediumStack, mediumDepth, hit.objectIndex);
                }
            } else if (!hit.frontFace && mediumDepth == 0) {
                pushMedium(mediumStack, mediumDepth, hitMed);
            }
        } else {
            // Reflective conductor (`metallic > 0.5f && roughness < 0.25f`).
            if (rawRoughness < kSmoothRoughnessCutoff) {
                const float vDotH = std::clamp(woLocal.z, 0.0f, 1.0f);
                wiLocal = glm::vec3{-woLocal.x, -woLocal.y, woLocal.z};
                flux *= fresnelSchlick(vDotH, baseColor);
            } else {
                const glm::vec3 h =
                    sampleGgxVndfAniso(woLocal, ax, ay, rng.nextFloat(), rng.nextFloat());
                const float vDotH = std::clamp(glm::dot(woLocal, h), 0.0f, 1.0f);
                wiLocal = 2.0f * vDotH * h - woLocal;
                if (wiLocal.z <= 1e-6f) {
                    break;
                }
                const float g1 = std::max(ggxG1Aniso(woLocal, ax, ay), 1e-6f);
                const float g2 = ggxG2Aniso(woLocal, wiLocal, ax, ay);
                flux *= fresnelSchlick(vDotH, baseColor) * (g2 / g1);
            }
            isTransmission = false;
        }

        if (!isFiniteVec3(flux) || maxComponent(flux) <= 1e-12f) {
            break;
        }

        glm::vec3 wiWorld =
            safeNormalize(T * wiLocal.x + B * wiLocal.y + N * wiLocal.z, isTransmission ? -N : N);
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

        const glm::vec3 nextOrigin = isTransmission
                                         ? (hit.position - hit.geometricNormal * rayBias)
                                         : (hit.position + hit.geometricNormal * rayBias);
        ray = core::Ray{nextOrigin, wiWorld};
        ++specularBounces;
    }
}

} // namespace

CausticPhotonMap buildCausticPhotonMap(const SceneSnapshot& snapshot, const RenderConfig& config) {
    if (!config.ptEnableCaustics || config.ptCausticPhotonCount == 0u ||
        !std::isfinite(config.ptCausticIntensity) || !(config.ptCausticIntensity > 0.0f) ||
        snapshot.objects.empty()) {
        return CausticPhotonMap{};
    }

    const float gatherRadius = std::isfinite(config.ptCausticGatherRadius)
                                   ? std::clamp(config.ptCausticGatherRadius, 0.005f, 2.0f)
                                   : 0.08f;
    const float intensity = std::clamp(config.ptCausticIntensity, 0.0f, 5.0f);
    if (!(intensity > 0.0f)) {
        return CausticPhotonMap{};
    }

    // 1. Collect specular/dielectric caustic casters and compute overall scene bounds.
    std::vector<CausticCaster> casters;
    core::Aabb sceneBounds{};
    for (const CompiledObject& obj : snapshot.objects) {
        if (!obj.worldAabb.valid()) {
            continue;
        }
        sceneBounds.expand(obj.worldAabb);

        const scene::Material& mat = obj.material;
        const float safeTrans = (config.enableRefractions && std::isfinite(mat.transmission))
                                    ? std::clamp(mat.transmission, 0.0f, 1.0f)
                                    : 0.0f;
        const float safeMetallic =
            std::isfinite(mat.metallic) ? std::clamp(mat.metallic, 0.0f, 1.0f) : 0.0f;
        const float safeRough =
            std::isfinite(mat.roughness) ? std::clamp(mat.roughness, 0.0f, 1.0f) : 0.5f;

        const bool isDielectricCaster =
            (safeTrans > 1e-4f) && (safeMetallic < 0.9999f || obj.metallicRoughnessTexIndex >= 0);
        const bool isReflectiveCaster =
            config.enableReflections && (safeMetallic > 0.5f) && (safeRough < 0.25f);
        if (!isDielectricCaster && !isReflectiveCaster) {
            continue;
        }

        const glm::vec3 center = obj.worldAabb.center();
        const float radius = 0.5f * glm::length(obj.worldAabb.extents()) + 1e-3f;
        if (isFiniteVec3(center) && std::isfinite(radius) && radius > 0.0f) {
            casters.push_back(CausticCaster{center, radius});
        }
    }

    if (casters.empty() || !sceneBounds.valid()) {
        return CausticPhotonMap{};
    }

    // 2. Collect all active light sources (Explicit lights + Emissive geometry) into a unified
    //    power-weighted emitter CDF (all weights in physical Watts).
    constexpr double kPiD = std::numbers::pi_v<double>;
    constexpr double kTwoPiD = 2.0 * kPiD;
    constexpr double kFourPiD = 4.0 * kPiD;

    std::vector<PhotonEmitter> emitters;
    std::vector<double> emitterWeights;
    double totalLightPowerD = 0.0;

    std::vector<double> casterDiskAreasD(casters.size(), 0.0);
    double sumCasterDiskAreaD = 0.0;
    for (size_t k = 0u; k < casters.size(); ++k) {
        const double r = static_cast<double>(casters[k].radius);
        const double area = kPiD * r * r;
        casterDiskAreasD[k] = area;
        sumCasterDiskAreaD += area;
    }

    for (size_t i = 0u; i < snapshot.compiledLights.size(); ++i) {
        const CompiledLight& light = snapshot.compiledLights[i];
        const glm::vec3 rad = sanitizeNonNegVec3(light.radiance);
        const float maxRad = maxComponent(rad);
        if (!(maxRad > 1e-9f) || !std::isfinite(maxRad)) {
            continue;
        }
        const double effLum =
            std::max(static_cast<double>(rec709Luminance(rad)), 0.01 * static_cast<double>(maxRad));

        if (light.type == scene::LightType::Directional) {
            if (!(sumCasterDiskAreaD > 0.0) || !std::isfinite(sumCasterDiskAreaD)) {
                continue;
            }
            const double powerD = effLum * sumCasterDiskAreaD;
            if (!(powerD > 0.0) || !std::isfinite(powerD)) {
                continue;
            }
            PhotonEmitter em{};
            em.kind = PhotonEmitterKind::Directional;
            em.lightIndex = i;
            em.totalCasterMeasure = static_cast<float>(sumCasterDiskAreaD);
            em.casterCdf = buildNormalizedCdf(casterDiskAreasD, sumCasterDiskAreaD);
            emitters.push_back(std::move(em));
            emitterWeights.push_back(powerD);
            totalLightPowerD += powerD;
        } else if (light.type == scene::LightType::Point) {
            std::vector<PointCasterCone> cones;
            cones.reserve(casters.size());
            std::vector<double> omegasD;
            omegasD.reserve(casters.size());
            double sumOmegaD = 0.0;

            for (const CausticCaster& caster : casters) {
                const glm::vec3 toC = caster.center - light.position;
                const float dist = glm::length(toC);
                if (std::isfinite(dist) && dist > caster.radius) {
                    const double sinTheta =
                        static_cast<double>(caster.radius) / static_cast<double>(dist);
                    const double sin2 = std::min(sinTheta * sinTheta, 1.0);
                    const double cosMaxD = std::sqrt(std::max(0.0, 1.0 - sin2));
                    const double oneMinusCosMaxD = sin2 / (1.0 + cosMaxD);
                    const double omegaD = kTwoPiD * oneMinusCosMaxD;
                    cones.push_back(PointCasterCone{
                        toC / dist,
                        static_cast<float>(cosMaxD),
                        static_cast<float>(oneMinusCosMaxD),
                        false,
                    });
                    omegasD.push_back(omegaD);
                    sumOmegaD += omegaD;
                } else {
                    cones.push_back(PointCasterCone{
                        glm::vec3{0.0f, 1.0f, 0.0f},
                        -1.0f,
                        2.0f,
                        true,
                    });
                    omegasD.push_back(kFourPiD);
                    sumOmegaD += kFourPiD;
                }
            }

            const double powerD = effLum * sumOmegaD;
            if (!(powerD > 0.0) || !std::isfinite(powerD)) {
                continue;
            }
            PhotonEmitter em{};
            em.kind = PhotonEmitterKind::Point;
            em.lightIndex = i;
            em.totalCasterMeasure = static_cast<float>(sumOmegaD);
            em.casterCdf = buildNormalizedCdf(omegasD, sumOmegaD);
            em.pointCones = std::move(cones);
            emitters.push_back(std::move(em));
            emitterWeights.push_back(powerD);
            totalLightPowerD += powerD;
        } else if (light.type == scene::LightType::Area) {
            const float safeArea = std::max(light.area, light.width * light.height);
            if (!(safeArea > 1e-8f) || !std::isfinite(safeArea)) {
                continue;
            }
            const double powerD =
                effLum * static_cast<double>(safeArea) * (light.doubleSided ? kTwoPiD : kPiD);
            if (!(powerD > 0.0) || !std::isfinite(powerD)) {
                continue;
            }
            PhotonEmitter em{};
            em.kind = PhotonEmitterKind::Area;
            em.lightIndex = i;
            em.safeArea = safeArea;
            emitters.push_back(std::move(em));
            emitterWeights.push_back(powerD);
            totalLightPowerD += powerD;
        }
    }

    if (snapshot.emissiveTable.valid() && std::isfinite(snapshot.emissiveTable.totalWeight) &&
        snapshot.emissiveTable.totalWeight > 0.0f) {
        const double powerD = static_cast<double>(snapshot.emissiveTable.totalWeight) * kPiD;
        if (powerD > 0.0 && std::isfinite(powerD)) {
            PhotonEmitter em{};
            em.kind = PhotonEmitterKind::EmissiveTable;
            emitters.push_back(std::move(em));
            emitterWeights.push_back(powerD);
            totalLightPowerD += powerD;
        }
    }

    if (emitters.empty() || !(totalLightPowerD > 0.0) || !std::isfinite(totalLightPowerD)) {
        return CausticPhotonMap{};
    }

    const std::vector<float> emitterCdf = buildNormalizedCdf(emitterWeights, totalLightPowerD);
    for (size_t i = 0u; i < emitters.size(); ++i) {
        emitters[i].pmf = std::max(0.0f, emitterCdf[i + 1u] - emitterCdf[i]);
    }

    // 3. Deterministic multithreaded forward caustic photon tracing (`L S+ D`).
    const uint32_t totalPhotons =
        std::clamp(config.ptCausticPhotonCount, kMinPhotonCount, kMaxPhotonCount);
    const float invTotalPhotons = 1.0f / static_cast<float>(totalPhotons);

    const uint32_t hwThreads =
        std::clamp(std::thread::hardware_concurrency(), 1u, kMaxWorkerThreads);
    const uint32_t requestedThreads =
        (config.threadCount > 0u) ? std::min(config.threadCount, kMaxWorkerThreads) : hwThreads;
    const uint32_t numThreads = std::max(1u, std::min(requestedThreads, totalPhotons));

    std::vector<std::vector<CausticPhoton>> threadPhotons(numThreads);

    auto runWorkerRange = [&](uint32_t threadIdx) {
        const uint32_t begin =
            static_cast<uint32_t>((static_cast<uint64_t>(totalPhotons) * threadIdx) / numThreads);
        const uint32_t end = static_cast<uint32_t>(
            (static_cast<uint64_t>(totalPhotons) * (threadIdx + 1u)) / numThreads);

        std::vector<CausticPhoton>& localOut = threadPhotons[threadIdx];
        localOut.reserve(static_cast<size_t>((end - begin) / 4u + 64u));

        std::vector<LocalSurfaceCone> scratchCones;
        scratchCones.reserve(casters.size());

        for (uint32_t photonIdx = begin; photonIdx < end; ++photonIdx) {
            Pcg32Rng rng{photonIdx, kPhotonSeedSalt};
            core::Ray ray{};
            glm::vec3 flux{0.0f};
            if (!emitCausticPhoton(snapshot, config, casters, emitters, emitterCdf, sceneBounds,
                                   scratchCones, rng, ray, flux)) {
                continue;
            }
            traceCausticPhoton(snapshot, config, ray, flux, invTotalPhotons, rng, localOut);
        }
    };

    if (numThreads == 1u) {
        runWorkerRange(0u);
    } else {
        std::vector<std::thread> helpers;
        helpers.reserve(numThreads - 1u);
        std::mutex errMutex;
        std::exception_ptr firstError = nullptr;

        struct ThreadJoinGuard {
            std::vector<std::thread>& threads;
            ~ThreadJoinGuard() noexcept {
                for (std::thread& t : threads) {
                    if (t.joinable()) {
                        t.join();
                    }
                }
            }
        } joinGuard{helpers};

        for (uint32_t t = 1u; t < numThreads; ++t) {
            helpers.emplace_back([&, t]() {
                try {
                    runWorkerRange(t);
                } catch (...) {
                    std::scoped_lock lock(errMutex);
                    if (!firstError) {
                        firstError = std::current_exception();
                    }
                }
            });
        }

        try {
            runWorkerRange(0u);
        } catch (...) {
            std::scoped_lock lock(errMutex);
            if (!firstError) {
                firstError = std::current_exception();
            }
        }

        for (std::thread& t : helpers) {
            if (t.joinable()) {
                t.join();
            }
        }
        if (firstError) {
            std::rethrow_exception(firstError);
        }
    }

    // 4. Pack O(1) spatial hash grid via deterministic counting sort in thread order.
    size_t totalDeposited = 0u;
    for (const std::vector<CausticPhoton>& bucket : threadPhotons) {
        totalDeposited += bucket.size();
    }
    if (totalDeposited == 0u) {
        return CausticPhotonMap{};
    }

    const size_t desiredTableSize =
        (totalDeposited > static_cast<size_t>(kMaxHashTableSize) / 2u)
            ? static_cast<size_t>(kMaxHashTableSize)
            : std::max<size_t>(static_cast<size_t>(kMinHashTableSize), totalDeposited * 2u);
    uint32_t tableSize = kMinHashTableSize;
    while (tableSize < kMaxHashTableSize && static_cast<size_t>(tableSize) < desiredTableSize) {
        tableSize <<= 1u;
    }
    const uint32_t hashMask = tableSize - 1u;

    auto photonBucketHash = [gatherRadius, hashMask](const CausticPhoton& p) noexcept -> uint32_t {
        auto toCell = [gatherRadius](float coord) noexcept -> int32_t {
            const float scaled = std::floor(coord / gatherRadius);
            if (!std::isfinite(scaled)) {
                return 0;
            }
            constexpr float kMaxGridCoord = 1e9f;
            return static_cast<int32_t>(std::clamp(scaled, -kMaxGridCoord, kMaxGridCoord));
        };
        return CausticPhotonMap::hashCell(toCell(p.posAndPad[0]), toCell(p.posAndPad[1]),
                                          toCell(p.posAndPad[2]), hashMask);
    };

    CausticPhotonMap out{};
    out.cellOffsets.assign(static_cast<size_t>(tableSize) + 1u, 0u);

    for (const std::vector<CausticPhoton>& local : threadPhotons) {
        for (const CausticPhoton& p : local) {
            const uint32_t h = photonBucketHash(p);
            ++out.cellOffsets[static_cast<size_t>(h) + 1u];
        }
    }

    for (uint32_t i = 0u; i < tableSize; ++i) {
        out.cellOffsets[static_cast<size_t>(i) + 1u] += out.cellOffsets[static_cast<size_t>(i)];
    }

    std::vector<uint32_t> writeCursor(
        out.cellOffsets.begin(), out.cellOffsets.begin() + static_cast<std::ptrdiff_t>(tableSize));
    out.photons.resize(totalDeposited);

    for (std::vector<CausticPhoton>& local : threadPhotons) {
        for (const CausticPhoton& p : local) {
            const uint32_t h = photonBucketHash(p);
            const uint32_t dstIdx = writeCursor[h]++;
            out.photons[dstIdx] = p;
        }
        std::vector<CausticPhoton>{}.swap(local);
    }

    out.gatherRadius = gatherRadius;
    out.intensity = intensity;
    out.hashMask = hashMask;
    return out;
}

} // namespace rs::render
