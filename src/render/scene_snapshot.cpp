#include "render/render_engine.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace rs::render {

namespace {

/// Transforms the 8 canonical unit-primitive corners into world space to form a tight AABB.
/// Flat planes are padded slightly in Y (and any collapsed world axis is padded to >= 2e-4)
/// so axis-aligned slab intersection never misses a zero-thickness surface.
[[nodiscard]] core::Aabb computeWorldAabb(scene::PrimitiveType type,
                                          const glm::mat4& modelMatrix) noexcept {
    constexpr float kHalfExtent = 0.5f;
    constexpr float kPlaneLocalPad = 1e-4f;
    constexpr float kMinWorldPad = 1e-4f;

    const float halfY = (type == scene::PrimitiveType::Plane) ? kPlaneLocalPad : kHalfExtent;

    core::Aabb bounds;
    for (int ix = 0; ix < 2; ++ix) {
        const float x = (ix == 0) ? -kHalfExtent : kHalfExtent;
        for (int iy = 0; iy < 2; ++iy) {
            const float y = (iy == 0) ? -halfY : halfY;
            for (int iz = 0; iz < 2; ++iz) {
                const float z = (iz == 0) ? -kHalfExtent : kHalfExtent;
                const glm::vec3 worldCorner = glm::vec3{modelMatrix * glm::vec4{x, y, z, 1.0f}};
                bounds.expand(worldCorner);
            }
        }
    }

    for (int axis = 0; axis < 3; ++axis) {
        if (bounds.max[axis] - bounds.min[axis] < 2.0f * kMinWorldPad) {
            bounds.min[axis] -= kMinWorldPad;
            bounds.max[axis] += kMinWorldPad;
        }
    }
    return bounds;
}

} // namespace

std::shared_ptr<const SceneSnapshot> SceneSnapshot::buildFromScene(const scene::Scene& scene) {
    auto snapshot = std::make_shared<SceneSnapshot>();
    snapshot->camera = scene.renderCamera();

    const auto& sceneObjects = scene.objects();
    snapshot->objects.reserve(sceneObjects.size());
    snapshot->worldAabbs.reserve(sceneObjects.size());
    for (const scene::SceneObject& obj : sceneObjects) {
        if (!obj.visible) {
            continue;
        }

        CompiledObject compiled;
        compiled.primitive = obj.primitive;
        compiled.modelMatrix = obj.transform.modelMatrix();
        compiled.invModelMatrix = glm::inverse(compiled.modelMatrix);
        compiled.invLinear = glm::mat3{compiled.invModelMatrix};
        compiled.invTranslation = glm::vec3{compiled.invModelMatrix[3]};
        compiled.normalMatrix = glm::transpose(glm::inverse(glm::mat3{compiled.modelMatrix}));
        compiled.worldAabb = computeWorldAabb(obj.primitive, compiled.modelMatrix);

        scene::Material mat = scene.resolveMaterial(obj.materialId);
        mat.albedo = glm::max(mat.albedo, glm::vec3{0.0f});
        mat.specular = glm::max(mat.specular, glm::vec3{0.0f});
        mat.emission = glm::max(mat.emission, glm::vec3{0.0f});
        mat.shininess = std::clamp(mat.shininess, 2.0f, 512.0f);
        mat.reflectivity = std::clamp(mat.reflectivity, 0.0f, 1.0f);
        mat.transmission = std::clamp(mat.transmission, 0.0f, 1.0f);
        mat.metallic = std::clamp(mat.metallic, 0.0f, 1.0f);
        mat.ior = std::max(mat.ior, 1.0001f);
        compiled.material = std::move(mat);

        if (compiled.material.transmission > 1e-4f) {
            snapshot->hasTransmissiveObjects = true;
        }
        snapshot->worldAabbs.push_back(compiled.worldAabb);
        snapshot->objects.push_back(std::move(compiled));
    }

    // Object-level analytic primitives are much heavier than ray-box tests: single-object leaves
    // ensure every BVH leaf box IS that exact object's tight AABB (zero wasted sibling transforms).
    scene::BvhBuildOptions bvhOpts{};
    bvhOpts.maxLeafPrimitives = 1;
    bvhOpts.intersectionCost = 6.0f;
    snapshot->bvh.build(snapshot->worldAabbs, bvhOpts);

    const auto& sceneLights = scene.lights();
    snapshot->lights.reserve(sceneLights.size());
    snapshot->compiledLights.reserve(sceneLights.size());
    for (const scene::Light& light : sceneLights) {
        if (!light.enabled) {
            continue;
        }
        snapshot->lights.push_back(light);
        if (std::isfinite(light.intensity) && light.intensity > 0.0f) {
            CompiledLight cl{};
            cl.type = light.type;
            cl.position = light.transform.position;
            cl.dirToLight = (light.type == scene::LightType::Directional)
                                ? -light.worldDirection()
                                : glm::vec3{0.0f, 1.0f, 0.0f};
            cl.radiance = glm::max(light.color, glm::vec3{0.0f}) * light.intensity;
            snapshot->compiledLights.push_back(cl);
        }
    }

    return snapshot;
}

} // namespace rs::render
