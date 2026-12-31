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

} // namespace rs::scene
