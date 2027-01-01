#include "scene/picking.hpp"

#include "scene/primitive.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace rs::scene {

namespace {

constexpr float kZeroDirSqEps = 1e-30f;

[[nodiscard]] inline bool isFiniteVec3(const glm::vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline glm::vec3 safeNormalizeNormal(const glm::vec3& v) noexcept {
    if (!isFiniteVec3(v)) {
        return glm::vec3{0.0f, 1.0f, 0.0f};
    }
    const float lenSq = glm::dot(v, v);
    if (lenSq > kZeroDirSqEps && std::isfinite(lenSq)) {
        return v / std::sqrt(lenSq);
    }
    const float maxC = std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
    if (maxC > 0.0f && std::isfinite(maxC)) {
        const glm::vec3 scaled = v / maxC;
        const float sLenSq = glm::dot(scaled, scaled);
        if (sLenSq > 0.0f && std::isfinite(sLenSq)) {
            return scaled / std::sqrt(sLenSq);
        }
    }
    return glm::vec3{0.0f, 1.0f, 0.0f};
}

/// Intersects a world ray against an editor proxy sphere (light or render camera icon) using
/// Hearn & Baker's closest-approach discriminant to prevent float32 cancellation on far
/// orthographic rays (`orthoNear = -500`). Only accepts exterior entry hits (`t >= tMin`).
[[nodiscard]] WorldHit intersectSphereProxy(const core::Ray& ray, const glm::vec3& center,
                                            float radius, float tMin, float tMax) noexcept {
    if (!std::isfinite(radius) || radius <= 0.0f || !isFiniteVec3(center) ||
        !isFiniteVec3(ray.origin) || !isFiniteVec3(ray.dir)) {
        return {};
    }

    const float a = glm::dot(ray.dir, ray.dir);
    if (a < kZeroDirSqEps || !std::isfinite(a)) {
        return {};
    }

    const glm::vec3 oc = ray.origin - center;
    const float invA = 1.0f / a;
    const float tc = -glm::dot(oc, ray.dir) * invA;
    const glm::vec3 closest = oc + tc * ray.dir;
    const float q = radius * radius - glm::dot(closest, closest);
    if (!(q >= 0.0f)) {
        return {};
    }

    const float dt = std::sqrt(q * invA);
    const float t = tc - dt;
    if (!std::isfinite(t) || t < tMin || t > tMax) {
        return {};
    }

    WorldHit hit;
    hit.hit = true;
    hit.t = t;
    hit.position = ray.at(t);
    hit.normal = safeNormalizeNormal(closest - dt * ray.dir);
    hit.frontFace = true;
    return hit;
}

} // namespace

core::Aabb computeObjectWorldBounds(const Scene& scene, const SceneObject& obj) noexcept {
    const glm::mat4 model = obj.transform.modelMatrix();
    core::Aabb localBox{};
    if (obj.primitive == PrimitiveType::Mesh) {
        if (const auto mesh = scene.findMesh(obj.meshId);
            mesh && !mesh->empty() && mesh->localBounds.valid()) {
            localBox = mesh->localBounds;
        } else {
            return core::Aabb{};
        }
    } else if (obj.primitive == PrimitiveType::Plane) {
        localBox.min = glm::vec3{-0.5f, -1e-4f, -0.5f};
        localBox.max = glm::vec3{0.5f, 1e-4f, 0.5f};
    } else {
        localBox.min = glm::vec3{-0.5f};
        localBox.max = glm::vec3{0.5f};
    }

    core::Aabb worldBox{};
    for (int ix = 0; ix < 2; ++ix) {
        const float x = (ix == 0) ? localBox.min.x : localBox.max.x;
        for (int iy = 0; iy < 2; ++iy) {
            const float y = (iy == 0) ? localBox.min.y : localBox.max.y;
            for (int iz = 0; iz < 2; ++iz) {
                const float z = (iz == 0) ? localBox.min.z : localBox.max.z;
                worldBox.expand(glm::vec3{model * glm::vec4{x, y, z, 1.0f}});
            }
        }
    }
    return worldBox;
}

PickResult pickScene(const Scene& scene, const core::Ray& worldRay,
                     const PickOptions& options) noexcept {
    if (!isFiniteVec3(worldRay.origin) || !isFiniteVec3(worldRay.dir) ||
        glm::dot(worldRay.dir, worldRay.dir) < kZeroDirSqEps) {
        return {};
    }

    const float pickTMin =
        (std::isfinite(options.tMin) && options.tMin > 0.0f) ? options.tMin : core::kEpsilon;
    float bestT = (std::isfinite(options.tMax) && options.tMax > pickTMin)
                      ? options.tMax
                      : std::numeric_limits<float>::max();
    if (pickTMin > bestT) {
        return {};
    }

    PickResult best;

    for (const SceneObject& obj : scene.objects()) {
        if (!obj.visible) {
            continue;
        }
        if (obj.primitive == PrimitiveType::Mesh) {
            const auto mesh = scene.findMesh(obj.meshId);
            if (!mesh || mesh->empty()) {
                continue;
            }
            const glm::mat4 invModel = obj.transform.invModelMatrix();
            const core::Ray localRay{
                glm::vec3{invModel * glm::vec4{worldRay.origin, 1.0f}},
                glm::vec3{invModel * glm::vec4{worldRay.dir, 0.0f}},
            };
            const MeshHit meshHit = mesh->intersectLocalClosest(localRay, pickTMin, bestT);
            if (meshHit.hit && meshHit.t >= pickTMin && meshHit.t < bestT) {
                bestT = meshHit.t;
                best.selection = Selection{SelectionKind::Object, obj.id.value};
                best.distance = meshHit.t;
                best.hitPoint = worldRay.at(meshHit.t);
                const glm::vec3 transformedNormal =
                    obj.transform.normalMatrix() * meshHit.shadingNormal;
                glm::vec3 worldNormal = safeNormalizeNormal(transformedNormal);
                if (glm::dot(worldNormal, worldRay.dir) > 0.0f) {
                    worldNormal = -worldNormal;
                }
                best.hitNormal = worldNormal;
            }
            continue;
        }

        const WorldHit hit =
            intersectTransformedPrimitive(obj.primitive, obj.transform, worldRay, pickTMin, bestT);
        if (hit.hit && hit.t < bestT) {
            bestT = hit.t;
            best.selection = Selection{SelectionKind::Object, obj.id.value};
            best.distance = hit.t;
            best.hitPoint = hit.position;
            best.hitNormal = hit.normal;
        }
    }

    if (options.includeLights) {
        for (const Light& light : scene.lights()) {
            const WorldHit hit = intersectSphereProxy(worldRay, light.transform.position,
                                                      options.lightProxyRadius, pickTMin, bestT);
            if (hit.hit && hit.t < bestT) {
                bestT = hit.t;
                best.selection = Selection{SelectionKind::Light, light.id.value};
                best.distance = hit.t;
                best.hitPoint = hit.position;
                best.hitNormal = hit.normal;
            }
        }
    }

    if (options.includeRenderCamera) {
        const WorldHit hit = intersectSphereProxy(worldRay, scene.renderCamera().position,
                                                  options.cameraProxyRadius, pickTMin, bestT);
        if (hit.hit && hit.t < bestT) {
            bestT = hit.t;
            best.selection = Selection{SelectionKind::RenderCamera, 0};
            best.distance = hit.t;
            best.hitPoint = hit.position;
            best.hitNormal = hit.normal;
        }
    }

    return best;
}

std::vector<core::ObjectId> pickObjectsInScreenRect(const Scene& scene, const Camera& camera,
                                                    float aspect, glm::vec2 uvMin,
                                                    glm::vec2 uvMax) {
    std::vector<core::ObjectId> result;
    std::vector<core::ObjectId> centerOnlyPlanes;
    const glm::vec2 rMin{std::min(uvMin.x, uvMax.x), std::min(uvMin.y, uvMax.y)};
    const glm::vec2 rMax{std::max(uvMin.x, uvMax.x), std::max(uvMin.y, uvMax.y)};
    if (!std::isfinite(rMin.x) || !std::isfinite(rMin.y) || !std::isfinite(rMax.x) ||
        !std::isfinite(rMax.y) || rMax.x < 0.0f || rMax.y < 0.0f || rMin.x > 1.0f ||
        rMin.y > 1.0f) {
        return result;
    }

    const float safeAspect = std::max(0.01f, aspect);
    const glm::mat4 vp = camera.projectionMatrixZO(safeAspect) * camera.viewMatrix();
    const bool isOrtho = (camera.projection == ProjectionType::Orthographic);

    auto clipToUv = [&](const glm::vec4& clip, glm::vec2& outUv) noexcept -> bool {
        if (!isOrtho && clip.w <= 1e-4f) {
            return false;
        }
        if (std::abs(clip.w) < 1e-6f) {
            return false;
        }
        const glm::vec3 ndc = glm::vec3{clip} / clip.w;
        // ZO projection maps [near, far] to [0, 1] for both perspective and orthographic cameras.
        if (ndc.z < 0.0f || ndc.z > 1.0f) {
            return false;
        }
        outUv = glm::vec2{ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f};
        return std::isfinite(outUv.x) && std::isfinite(outUv.y);
    };

    auto projectToUv = [&](const glm::vec3& worldPt, glm::vec2& outUv) noexcept -> bool {
        return clipToUv(vp * glm::vec4{worldPt, 1.0f}, outUv);
    };

    constexpr std::array<std::pair<int, int>, 12> kBoxEdges = {{
        {0, 1},
        {2, 3},
        {4, 5},
        {6, 7}, // Z edges
        {0, 2},
        {1, 3},
        {4, 6},
        {5, 7}, // Y edges
        {0, 4},
        {1, 5},
        {2, 6},
        {3, 7}, // X edges
    }};

    for (const SceneObject& obj : scene.objects()) {
        if (!obj.visible) {
            continue;
        }
        const core::Aabb worldBox = computeObjectWorldBounds(scene, obj);
        if (!worldBox.valid()) {
            continue;
        }

        // For Plane objects (floors, walls, backdrops), test the ACTUAL transformed quad corners
        // (supporting arbitrary pitch/roll/yaw orientations). Full enclosure always selects the
        // Plane; center-only fallback selects it only when no other non-Plane object was boxed
        // (preventing boxing models on a floor from accidentally grabbing the floor).
        if (obj.primitive == PrimitiveType::Plane) {
            const glm::mat4 model = obj.transform.modelMatrix();
            constexpr std::array<glm::vec3, 4> kLocalQuadCorners = {{
                {-0.5f, 0.0f, -0.5f},
                {0.5f, 0.0f, -0.5f},
                {0.5f, 0.0f, 0.5f},
                {-0.5f, 0.0f, 0.5f},
            }};
            bool allCornersInside = true;
            for (const glm::vec3& lc : kLocalQuadCorners) {
                const glm::vec3 wc = glm::vec3{model * glm::vec4{lc, 1.0f}};
                glm::vec2 uv{};
                if (!projectToUv(wc, uv) || uv.x < rMin.x || uv.x > rMax.x || uv.y < rMin.y ||
                    uv.y > rMax.y) {
                    allCornersInside = false;
                    break;
                }
            }
            if (allCornersInside) {
                result.push_back(obj.id);
                continue;
            }
            const glm::vec3 worldCenter = glm::vec3{model * glm::vec4{0.0f, 0.0f, 0.0f, 1.0f}};
            glm::vec2 centerUv{};
            if (projectToUv(worldCenter, centerUv) && centerUv.x >= rMin.x &&
                centerUv.x <= rMax.x && centerUv.y >= rMin.y && centerUv.y <= rMax.y) {
                centerOnlyPlanes.push_back(obj.id);
            }
            continue;
        }

        glm::vec2 projMin{std::numeric_limits<float>::max()};
        glm::vec2 projMax{std::numeric_limits<float>::lowest()};
        int projectedCount = 0;

        auto includeUv = [&](const glm::vec2& uv) noexcept {
            projMin = glm::min(projMin, uv);
            projMax = glm::max(projMax, uv);
            ++projectedCount;
        };

        glm::vec2 uv{};
        if (projectToUv(worldBox.center(), uv)) {
            includeUv(uv);
        }

        std::array<glm::vec4, 8> clipCorners{};
        int idx = 0;
        for (int ix = 0; ix < 2; ++ix) {
            const float x = (ix == 0) ? worldBox.min.x : worldBox.max.x;
            for (int iy = 0; iy < 2; ++iy) {
                const float y = (iy == 0) ? worldBox.min.y : worldBox.max.y;
                for (int iz = 0; iz < 2; ++iz) {
                    const float z = (iz == 0) ? worldBox.min.z : worldBox.max.z;
                    clipCorners[static_cast<size_t>(idx)] = vp * glm::vec4{x, y, z, 1.0f};
                    if (clipToUv(clipCorners[static_cast<size_t>(idx)], uv)) {
                        includeUv(uv);
                    }
                    ++idx;
                }
            }
        }

        // Clip box edges against the near plane (clip.z >= 0) so large perspective boxes straddling
        // the camera near plane project their visible front edge endpoints accurately.
        for (const auto& [aIdx, bIdx] : kBoxEdges) {
            const glm::vec4& ca = clipCorners[static_cast<size_t>(aIdx)];
            const glm::vec4& cb = clipCorners[static_cast<size_t>(bIdx)];
            const bool aFront = (ca.z >= 0.0f) && (isOrtho || ca.w > 1e-4f);
            const bool bFront = (cb.z >= 0.0f) && (isOrtho || cb.w > 1e-4f);
            if (aFront != bFront) {
                const float denom = ca.z - cb.z;
                if (std::abs(denom) > 1e-7f) {
                    const float t = std::clamp(ca.z / denom, 0.0f, 1.0f);
                    const glm::vec4 clipped = ca + (cb - ca) * t;
                    if (clipToUv(clipped, uv)) {
                        includeUv(uv);
                    }
                }
            }
        }

        if (projectedCount == 0) {
            continue;
        }
        const bool overlaps = (projMax.x >= rMin.x && projMin.x <= rMax.x && projMax.y >= rMin.y &&
                               projMin.y <= rMax.y);
        if (overlaps) {
            result.push_back(obj.id);
        }
    }

    if (result.empty()) {
        return centerOnlyPlanes;
    }
    return result;
}

} // namespace rs::scene
