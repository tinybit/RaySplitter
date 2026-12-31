#include "scene/picking.hpp"

#include "scene/primitive.hpp"

#include <cmath>
#include <limits>

namespace rs::scene {

namespace {

constexpr float kPickTMin = core::kEpsilon;
constexpr float kZeroDirSqEps = 1e-12f;

/// Intersects a world ray against an editor proxy sphere (light or render camera icon).
/// Only accepts exterior entry hits (t >= tMin) so rays starting at a camera's own position
/// never self-pick the camera proxy sphere.
[[nodiscard]] WorldHit intersectSphereProxy(const core::Ray& ray, const glm::vec3& center,
                                            float radius, float tMin, float tMax) noexcept {
    if (radius <= 0.0f) {
        return {};
    }

    const float a = glm::dot(ray.dir, ray.dir);
    if (a < kZeroDirSqEps) {
        return {};
    }

    const glm::vec3 oc = ray.origin - center;
    const float h = glm::dot(oc, ray.dir);
    const float c = glm::dot(oc, oc) - radius * radius;
    const float disc = h * h - a * c;
    if (disc < 0.0f) {
        return {};
    }

    const float t = (-h - std::sqrt(disc)) / a;
    if (t < tMin || t > tMax) {
        return {};
    }

    WorldHit hit;
    hit.hit = true;
    hit.t = t;
    hit.position = ray.at(t);
    const glm::vec3 radial = hit.position - center;
    const float radialLenSq = glm::dot(radial, radial);
    hit.normal = (radialLenSq > kZeroDirSqEps) ? (radial / std::sqrt(radialLenSq))
                                               : glm::vec3{0.0f, 1.0f, 0.0f};
    hit.frontFace = true;
    return hit;
}

} // namespace

core::Aabb computeObjectWorldBounds(const Scene& scene, const SceneObject& obj) noexcept {
    const glm::mat4 model = obj.transform.modelMatrix();
    core::Aabb localBox{};
    if (obj.primitive == PrimitiveType::Mesh) {
        if (const auto mesh = scene.findMesh(obj.meshId); mesh && mesh->localBounds.valid()) {
            localBox = mesh->localBounds;
        } else {
            localBox.min = glm::vec3{-0.5f};
            localBox.max = glm::vec3{0.5f};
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
    if (glm::dot(worldRay.dir, worldRay.dir) < kZeroDirSqEps) {
        return {};
    }

    PickResult best;
    float bestT = std::numeric_limits<float>::max();

    for (const SceneObject& obj : scene.objects()) {
        if (!obj.visible) {
            continue;
        }
        if (obj.primitive == PrimitiveType::Mesh) {
            const auto mesh = scene.findMesh(obj.meshId);
            if (!mesh || mesh->empty()) {
                continue;
            }
            const glm::mat4 invModel = glm::inverse(obj.transform.modelMatrix());
            const core::Ray localRay{
                glm::vec3{invModel * glm::vec4{worldRay.origin, 1.0f}},
                glm::vec3{invModel * glm::vec4{worldRay.dir, 0.0f}},
            };
            const MeshHit meshHit = mesh->intersectLocalClosest(localRay, kPickTMin, bestT);
            if (meshHit.hit && meshHit.t >= kPickTMin && meshHit.t < bestT) {
                bestT = meshHit.t;
                best.selection = Selection{SelectionKind::Object, obj.id.value};
                best.distance = meshHit.t;
                best.hitPoint = worldRay.at(meshHit.t);
                const glm::vec3 transformedNormal =
                    obj.transform.normalMatrix() * meshHit.shadingNormal;
                const float normalLenSq = glm::dot(transformedNormal, transformedNormal);
                glm::vec3 worldNormal = (normalLenSq > kZeroDirSqEps)
                                            ? (transformedNormal / std::sqrt(normalLenSq))
                                            : glm::vec3{0.0f, 1.0f, 0.0f};
                if (glm::dot(worldNormal, worldRay.dir) > 0.0f) {
                    worldNormal = -worldNormal;
                }
                best.hitNormal = worldNormal;
            }
            continue;
        }

        const WorldHit hit =
            intersectTransformedPrimitive(obj.primitive, obj.transform, worldRay, kPickTMin, bestT);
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
                                                      options.lightProxyRadius, kPickTMin, bestT);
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
                                                  options.cameraProxyRadius, kPickTMin, bestT);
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
    const glm::vec2 rMin{std::min(uvMin.x, uvMax.x), std::min(uvMin.y, uvMax.y)};
    const glm::vec2 rMax{std::max(uvMin.x, uvMax.x), std::max(uvMin.y, uvMax.y)};
    if (rMax.x < 0.0f || rMax.y < 0.0f || rMin.x > 1.0f || rMin.y > 1.0f) {
        return result;
    }

    const float safeAspect = std::max(0.01f, aspect);
    const glm::mat4 vp = camera.projectionMatrixZO(safeAspect) * camera.viewMatrix();
    const bool isOrtho = (camera.projection == ProjectionType::Orthographic);

    auto projectToUv = [&](const glm::vec3& worldPt, glm::vec2& outUv) noexcept -> bool {
        const glm::vec4 clip = vp * glm::vec4{worldPt, 1.0f};
        if (!isOrtho && clip.w <= 1e-4f) {
            return false;
        }
        if (std::abs(clip.w) < 1e-6f) {
            return false;
        }
        const glm::vec3 ndc = glm::vec3{clip} / clip.w;
        if (!isOrtho && (ndc.z < 0.0f || ndc.z > 1.0f)) {
            return false;
        }
        outUv = glm::vec2{ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f};
        return std::isfinite(outUv.x) && std::isfinite(outUv.y);
    };

    for (const SceneObject& obj : scene.objects()) {
        if (!obj.visible) {
            continue;
        }
        const core::Aabb worldBox = computeObjectWorldBounds(scene, obj);
        if (!worldBox.valid()) {
            continue;
        }

        // For large floor/backdrop Planes, require the projected center OR all 4 corners to lie
        // inside the marquee so boxing models sitting on a floor never grabs the floor by mistake.
        if (obj.primitive == PrimitiveType::Plane) {
            glm::vec2 centerUv{};
            const bool centerInside = projectToUv(worldBox.center(), centerUv) &&
                                      centerUv.x >= rMin.x && centerUv.x <= rMax.x &&
                                      centerUv.y >= rMin.y && centerUv.y <= rMax.y;
            if (centerInside) {
                result.push_back(obj.id);
                continue;
            }
            bool allCornersInside = true;
            for (int ix = 0; ix < 2 && allCornersInside; ++ix) {
                const float x = (ix == 0) ? worldBox.min.x : worldBox.max.x;
                for (int iz = 0; iz < 2 && allCornersInside; ++iz) {
                    const float z = (iz == 0) ? worldBox.min.z : worldBox.max.z;
                    glm::vec2 uv{};
                    if (!projectToUv(glm::vec3{x, worldBox.center().y, z}, uv) || uv.x < rMin.x ||
                        uv.x > rMax.x || uv.y < rMin.y || uv.y > rMax.y) {
                        allCornersInside = false;
                    }
                }
            }
            if (allCornersInside) {
                result.push_back(obj.id);
            }
            continue;
        }

        glm::vec2 projMin{std::numeric_limits<float>::max()};
        glm::vec2 projMax{std::numeric_limits<float>::lowest()};
        int projectedCount = 0;

        glm::vec2 uv{};
        if (projectToUv(worldBox.center(), uv)) {
            projMin = glm::min(projMin, uv);
            projMax = glm::max(projMax, uv);
            ++projectedCount;
        }
        for (int ix = 0; ix < 2; ++ix) {
            const float x = (ix == 0) ? worldBox.min.x : worldBox.max.x;
            for (int iy = 0; iy < 2; ++iy) {
                const float y = (iy == 0) ? worldBox.min.y : worldBox.max.y;
                for (int iz = 0; iz < 2; ++iz) {
                    const float z = (iz == 0) ? worldBox.min.z : worldBox.max.z;
                    if (projectToUv(glm::vec3{x, y, z}, uv)) {
                        projMin = glm::min(projMin, uv);
                        projMax = glm::max(projMax, uv);
                        ++projectedCount;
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

    return result;
}

} // namespace rs::scene
