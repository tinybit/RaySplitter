#include "render/render_engine.hpp"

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
    std::vector<core::Aabb> worldBounds;
    worldBounds.reserve(sceneObjects.size());
    for (const scene::SceneObject& obj : sceneObjects) {
        if (!obj.visible) {
            continue;
        }

        CompiledObject compiled;
        compiled.primitive = obj.primitive;
        compiled.modelMatrix = obj.transform.modelMatrix();
        compiled.invModelMatrix = glm::inverse(compiled.modelMatrix);
        compiled.normalMatrix = glm::transpose(glm::inverse(glm::mat3{compiled.modelMatrix}));
        compiled.worldAabb = computeWorldAabb(obj.primitive, compiled.modelMatrix);
        compiled.material = scene.resolveMaterial(obj.materialId);
        if (compiled.material.transmission > 1e-4f) {
            snapshot->hasTransmissiveObjects = true;
        }
        worldBounds.push_back(compiled.worldAabb);
        snapshot->objects.push_back(std::move(compiled));
    }

    snapshot->bvh.build(worldBounds);

    const auto& sceneLights = scene.lights();
    snapshot->lights.reserve(sceneLights.size());
    for (const scene::Light& light : sceneLights) {
        if (!light.enabled) {
            continue;
        }
        snapshot->lights.push_back(light);
    }

    return snapshot;
}

} // namespace rs::render
