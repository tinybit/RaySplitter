#include "render/engines/whitted_cpu/whitted_cpu_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <utility>

namespace rs::render::whitted {

namespace {

constexpr float kBaseRayBias = 1e-4f;
constexpr float kAabbParallelEps = 1e-12f;
constexpr float kZeroNormalSqEps = 1e-12f;
constexpr uint32_t kMinTileSize = 8;
constexpr uint32_t kMaxTileSize = 128;
constexpr uint32_t kMaxSamplesPerPixel = 256;
constexpr uint32_t kHardMaxDepth = 32;
constexpr int kMaxGlassShadowInterfaces = 4;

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

/// Maps a 32-bit hash uniformly into [0, 1) using the top 24 bits to match float mantissa width.
[[nodiscard]] float hashToUnitFloat(uint32_t hash) noexcept {
    return static_cast<float>(hash >> 8u) * (1.0f / 16777216.0f);
}

[[nodiscard]] glm::vec2 sampleJitter(uint32_t x, uint32_t y, uint32_t sampleIndex) noexcept {
    const uint32_t seed =
        pcgHash(x ^ pcgHash(y + 0x9e3779b9u) ^ pcgHash(sampleIndex + 0x85ebca6bu));
    return glm::vec2{
        hashToUnitFloat(pcgHash(seed)),
        hashToUnitFloat(pcgHash(seed + 1u)),
    };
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

/// Finds the closest hit in the compiled snapshot using AABB early-out and precomputed inverse /
/// normal matrices (preserving the exact scale-invariant math of intersectTransformedPrimitive).
[[nodiscard]] SceneHit traceClosest(const SceneSnapshot& snapshot, const core::Ray& worldRay,
                                    float tMin, float tMax, uint64_t& rayCount) noexcept {
    ++rayCount;

    SceneHit best;
    best.t = tMax;

    for (const CompiledObject& obj : snapshot.objects) {
        if (!intersectAabb(worldRay, obj.worldAabb, tMin, best.t)) {
            continue;
        }

        const glm::vec3 localOrigin =
            glm::vec3{obj.invModelMatrix * glm::vec4{worldRay.origin, 1.0f}};
        const glm::vec3 localDirUnnorm =
            glm::vec3{obj.invModelMatrix * glm::vec4{worldRay.dir, 0.0f}};
        const float localDirLen = glm::length(localDirUnnorm);
        if (!std::isfinite(localDirLen) || localDirLen <= 0.0f) {
            continue;
        }

        const core::Ray localRay{localOrigin, localDirUnnorm / localDirLen};
        const float localTMin = std::isfinite(tMin) ? (tMin * localDirLen) : tMin;
        const float localTMax = std::isfinite(best.t) ? (best.t * localDirLen) : best.t;

        const scene::LocalHit localHit =
            scene::intersectUnitPrimitive(obj.primitive, localRay, localTMin, localTMax);
        if (!localHit.hit) {
            continue;
        }

        const float worldT = localHit.t / localDirLen;
        if (worldT < tMin || worldT >= best.t) {
            continue;
        }

        glm::vec3 worldNormal = obj.normalMatrix * localHit.normal;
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
        best.t = worldT;
        best.position = worldRay.at(worldT);
        best.normal = worldNormal;
        best.frontFace = localHit.frontFace;
        best.object = &obj;
    }

    return best;
}

/// Computes RGB shadow transmittance along `shadowRay` up to `maxT`.
/// Opaque hits block light completely; transmissive surfaces attenuate once per solid (on front
/// entry faces) and continue marching up to `kMaxGlassShadowInterfaces`. If the glass budget is
/// exhausted, remaining transmission is blocked so opaque walls behind glass never leak light.
[[nodiscard]] glm::vec3 traceShadow(const SceneSnapshot& snapshot, const core::Ray& shadowRay,
                                    float maxT, uint64_t& rayCount) noexcept {
    glm::vec3 transmittance{1.0f};
    core::Ray probe = shadowRay;
    float remainingT = maxT;

    for (int step = 0; step < kMaxGlassShadowInterfaces; ++step) {
        const SceneHit hit = traceClosest(snapshot, probe, kBaseRayBias, remainingT, rayCount);
        if (!hit.hit) {
            return transmittance;
        }

        const float transmission = std::clamp(hit.object->material.transmission, 0.0f, 1.0f);
        if (transmission <= 1e-4f) {
            return glm::vec3{0.0f};
        }

        // Attenuate once per glass primitive (front entry face) so entry+exit do not square loss.
        if (hit.frontFace) {
            const glm::vec3 tint =
                glm::clamp(hit.object->material.albedo, glm::vec3{0.08f}, glm::vec3{1.0f});
            transmittance *= transmission * tint;
            if (std::max({transmittance.r, transmittance.g, transmittance.b}) < 1e-3f) {
                return glm::vec3{0.0f};
            }
        }

        const float advance = hit.t + kBaseRayBias * (1.0f + hit.t * 1e-3f);
        if (std::isfinite(remainingT)) {
            remainingT -= advance;
            if (remainingT <= kBaseRayBias) {
                return transmittance;
            }
        }
        probe.origin = probe.at(advance);
    }

    // Budget exhausted: verify no further blocker sits between here and the light.
    const SceneHit finalCheck = traceClosest(snapshot, probe, kBaseRayBias, remainingT, rayCount);
    return finalCheck.hit ? glm::vec3{0.0f} : transmittance;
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
        traceClosest(snapshot, ray, kBaseRayBias, std::numeric_limits<float>::infinity(), rayCount);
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
                shadow = traceShadow(snapshot, core::Ray{offsetPosAbove, L}, shadowMaxT, rayCount);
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

} // namespace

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
        targetFramebuffer.clear(config.backgroundColor);
        if (config.acesToneMap || config.exposure != 1.0f) {
            targetFramebuffer.resolveToRgba8(config.exposure, config.acesToneMap);
        }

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
        m_nextTile.store(0, std::memory_order_relaxed);
        m_activeWorkers.store(numThreads + 1u, std::memory_order_release);
        {
            std::scoped_lock lock(m_stateMutex);
            m_tilesCompleted.store(0, std::memory_order_relaxed);
            m_tilesTotal.store(static_cast<uint32_t>(m_tiles.size()), std::memory_order_release);
            m_raysCast.store(0, std::memory_order_relaxed);
            m_state = RenderState::Running;
            m_startTime = std::chrono::steady_clock::now();
            m_finalElapsedMs = 0.0;
            m_errorMessage.clear();
        }
        m_running.store(true, std::memory_order_release);

        m_workers.reserve(numThreads);
        for (uint32_t i = 0; i < numThreads; ++i) {
            m_workers.emplace_back(&WhittedCpuEngine::workerLoop, this, snapshot, config,
                                   &targetFramebuffer);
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
        // state == Completed, all final tile and ray counts from every worker are visible.
        out.tilesCompleted = m_tilesCompleted.load(std::memory_order_acquire);
        out.tilesTotal = m_tilesTotal.load(std::memory_order_acquire);
        out.raysCast = m_raysCast.load(std::memory_order_acquire);
    }
    return out;
}

void WhittedCpuEngine::workerLoop(std::shared_ptr<const SceneSnapshot> snapshot,
                                  RenderConfig config, scene::Framebuffer* framebuffer) {
    const uint32_t spp = std::clamp(config.samplesPerPixel, 1u, kMaxSamplesPerPixel);
    const uint32_t gridX =
        (spp > 1u) ? static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(spp)))) : 1u;
    const uint32_t gridY = (spp > 1u) ? ((spp + gridX - 1u) / gridX) : 1u;
    const float invGridX = 1.0f / static_cast<float>(gridX);
    const float invGridY = 1.0f / static_cast<float>(gridY);
    const float invSpp = 1.0f / static_cast<float>(spp);

    const float invWidth = 1.0f / static_cast<float>(config.width);
    const float invHeight = 1.0f / static_cast<float>(config.height);
    const float aspect = static_cast<float>(config.width) / static_cast<float>(config.height);
    const uint32_t effectiveMaxDepth = std::min(config.maxDepth, kHardMaxDepth);

    const uint32_t clampedTileSize = std::clamp(config.tileSize, kMinTileSize, kMaxTileSize);
    std::vector<glm::vec3> tileLinear;
    tileLinear.reserve(static_cast<size_t>(clampedTileSize) * static_cast<size_t>(clampedTileSize));

    const uint32_t totalTiles = static_cast<uint32_t>(m_tiles.size());

    while (!m_cancelRequested.load(std::memory_order_acquire)) {
        const uint32_t tileIdx = m_nextTile.fetch_add(1, std::memory_order_relaxed);
        if (tileIdx >= totalTiles) {
            break;
        }

        const TileRect tile = m_tiles[tileIdx];
        tileLinear.resize(static_cast<size_t>(tile.width) * static_cast<size_t>(tile.height));

        uint64_t tileRays = 0;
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
                glm::vec3 accum{0.0f};

                if (spp == 1u) {
                    const glm::vec2 uv{(static_cast<float>(px) + 0.5f) * invWidth,
                                       (static_cast<float>(py) + 0.5f) * invHeight};
                    const core::Ray primary = snapshot->camera.screenPointToRay(uv, aspect);
                    const glm::vec3 sampleColor =
                        shadeRay(*snapshot, primary, config, 0, effectiveMaxDepth, 1.0f,
                                 m_cancelRequested, tileRays);
                    if (std::isfinite(sampleColor.r) && std::isfinite(sampleColor.g) &&
                        std::isfinite(sampleColor.b)) {
                        accum = glm::max(sampleColor, glm::vec3{0.0f});
                    }
                } else {
                    const uint32_t totalCells = gridX * gridY;
                    const uint32_t cellOffset =
                        pcgHash(px * 374761393u ^ py * 668265263u ^ 0x517cc1b7u) % totalCells;
                    for (uint32_t s = 0; s < spp; ++s) {
                        // Rotate stratum index per pixel so non-square SPP counts (e.g. 3, 5, 8)
                        // cover the full pixel area without systematic top-left bias.
                        const uint32_t cell = (s + cellOffset) % totalCells;
                        const uint32_t sx = cell % gridX;
                        const uint32_t sy = cell / gridX;
                        const glm::vec2 jitter = sampleJitter(px, py, s);
                        const float subX = (static_cast<float>(sx) + jitter.x) * invGridX;
                        const float subY = (static_cast<float>(sy) + jitter.y) * invGridY;
                        const glm::vec2 uv{(static_cast<float>(px) + subX) * invWidth,
                                           (static_cast<float>(py) + subY) * invHeight};
                        const core::Ray primary = snapshot->camera.screenPointToRay(uv, aspect);
                        const glm::vec3 sampleColor =
                            shadeRay(*snapshot, primary, config, 0, effectiveMaxDepth, 1.0f,
                                     m_cancelRequested, tileRays);
                        if (std::isfinite(sampleColor.r) && std::isfinite(sampleColor.g) &&
                            std::isfinite(sampleColor.b)) {
                            accum += glm::max(sampleColor, glm::vec3{0.0f});
                        }
                    }
                    accum *= invSpp;
                }

                tileLinear[rowOffset + tx] = accum;
            }
        }

        m_raysCast.fetch_add(tileRays, std::memory_order_release);
        if (aborted) {
            break;
        }

        framebuffer->writeTile(tile.x0, tile.y0, tile.width, tile.height, tileLinear,
                               config.exposure, config.acesToneMap);
        m_tilesCompleted.fetch_add(1, std::memory_order_release);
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
