#include "render/render_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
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

/// Transforms all 8 corners of an arbitrary local-space AABB (e.g. TriangleMesh::localBounds)
/// into world space and pads any collapsed world axis by `1e-4f` so slab tests stay watertight.
[[nodiscard]] core::Aabb computeWorldAabbFromLocal(const core::Aabb& localBounds,
                                                   const glm::mat4& modelMatrix) noexcept {
    constexpr float kMinWorldPad = 1e-4f;

    core::Aabb bounds;
    if (!localBounds.valid()) {
        const glm::vec3 origin = glm::vec3{modelMatrix[3]};
        bounds.min = origin - glm::vec3{kMinWorldPad};
        bounds.max = origin + glm::vec3{kMinWorldPad};
        return bounds;
    }

    for (int ix = 0; ix < 2; ++ix) {
        const float x = (ix == 0) ? localBounds.min.x : localBounds.max.x;
        for (int iy = 0; iy < 2; ++iy) {
            const float y = (iy == 0) ? localBounds.min.y : localBounds.max.y;
            for (int iz = 0; iz < 2; ++iz) {
                const float z = (iz == 0) ? localBounds.min.z : localBounds.max.z;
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

    std::unordered_map<uint64_t, int32_t> meshIndexMap;
    std::unordered_map<uint64_t, int32_t> texIndexMap;

    auto registerTexture = [&](core::TextureId id) -> int32_t {
        if (!id.valid()) {
            return -1;
        }
        if (const auto it = texIndexMap.find(id.value); it != texIndexMap.end()) {
            return it->second;
        }
        const auto tex = scene.findTexture(id);
        if (!tex || !tex->valid()) {
            texIndexMap.emplace(id.value, -1);
            return -1;
        }
        const int32_t idx = static_cast<int32_t>(snapshot->textures.size());
        snapshot->textures.push_back(tex);
        texIndexMap.emplace(id.value, idx);
        return idx;
    };

    auto registerMesh = [&](core::MeshId id) -> int32_t {
        if (!id.valid()) {
            return -1;
        }
        if (const auto it = meshIndexMap.find(id.value); it != meshIndexMap.end()) {
            return it->second;
        }
        const auto mesh = scene.findMesh(id);
        if (!mesh || mesh->empty()) {
            meshIndexMap.emplace(id.value, -1);
            return -1;
        }
        const int32_t idx = static_cast<int32_t>(snapshot->meshes.size());
        snapshot->meshes.push_back(mesh);
        meshIndexMap.emplace(id.value, idx);
        return idx;
    };

    const auto& sceneObjects = scene.objects();
    snapshot->objects.reserve(sceneObjects.size());
    snapshot->worldAabbs.reserve(sceneObjects.size());
    for (const scene::SceneObject& obj : sceneObjects) {
        if (!obj.visible) {
            continue;
        }

        int32_t meshIndex = -1;
        if (obj.primitive == scene::PrimitiveType::Mesh) {
            meshIndex = registerMesh(obj.meshId);
            if (meshIndex < 0) {
                continue;
            }
        }

        CompiledObject compiled;
        compiled.primitive = obj.primitive;
        compiled.meshIndex = meshIndex;
        compiled.modelMatrix = obj.transform.modelMatrix();
        compiled.invModelMatrix = glm::inverse(compiled.modelMatrix);
        compiled.invLinear = glm::mat3{compiled.invModelMatrix};
        compiled.invTranslation = glm::vec3{compiled.invModelMatrix[3]};
        compiled.normalMatrix = glm::transpose(glm::inverse(glm::mat3{compiled.modelMatrix}));
        if (obj.primitive == scene::PrimitiveType::Mesh) {
            compiled.worldAabb = computeWorldAabbFromLocal(
                snapshot->meshes[static_cast<size_t>(meshIndex)]->localBounds,
                compiled.modelMatrix);
        } else {
            compiled.worldAabb = computeWorldAabb(obj.primitive, compiled.modelMatrix);
        }

        scene::Material mat = scene.resolveMaterial(obj.materialId);
        mat.albedo = glm::max(mat.albedo, glm::vec3{0.0f});
        mat.specular = glm::max(mat.specular, glm::vec3{0.0f});
        mat.emission = glm::max(mat.emission, glm::vec3{0.0f});
        mat.shininess = std::clamp(mat.shininess, 2.0f, 512.0f);
        mat.reflectivity = std::clamp(mat.reflectivity, 0.0f, 1.0f);
        mat.transmission = std::clamp(mat.transmission, 0.0f, 1.0f);
        mat.metallic = std::clamp(mat.metallic, 0.0f, 1.0f);
        mat.roughness = std::isfinite(mat.roughness) ? std::clamp(mat.roughness, 0.0f, 1.0f) : 0.5f;
        mat.ior = std::max(mat.ior, 1.0001f);
        mat.normalStrength =
            std::isfinite(mat.normalStrength) ? std::clamp(mat.normalStrength, 0.0f, 4.0f) : 1.0f;
        const float roundedShininess = std::round(mat.shininess);
        compiled.intShininess = (std::abs(mat.shininess - roundedShininess) < 1e-5f)
                                    ? static_cast<uint16_t>(roundedShininess)
                                    : 0u;
        compiled.albedoTexIndex = registerTexture(mat.albedoTextureId);
        compiled.normalTexIndex = registerTexture(mat.normalTextureId);
        compiled.metallicRoughnessTexIndex = registerTexture(mat.metallicRoughnessTextureId);
        compiled.emissiveTexIndex = registerTexture(mat.emissiveTextureId);
        compiled.material = std::move(mat);

        if (compiled.material.transmission > 1e-4f) {
            snapshot->hasTransmissiveObjects = true;
        }
        snapshot->worldAabbs.push_back(compiled.worldAabb);
        snapshot->objects.push_back(std::move(compiled));
    }

    snapshot->environmentTexIndex = registerTexture(scene.renderSettings().environmentTextureId);

    // Pack world AABBs into 4-wide SoA blocks (empty trailing lanes stay finite 0.0f and are
    // masked out by `validMask`) so small scenes (< kMinObjectsForBvh) test 4 boxes/SIMD pass.
    const size_t objCount = snapshot->worldAabbs.size();
    const size_t blockCount = (objCount + 3u) / 4u;
    snapshot->aabb4s.resize(blockCount);
    for (size_t b = 0; b < blockCount; ++b) {
        core::simd::Aabb4Block& blk = snapshot->aabb4s[b];
        blk.validMask = 0u;
        for (size_t lane = 0; lane < 4u; ++lane) {
            const size_t idx = b * 4u + lane;
            if (idx < objCount) {
                const core::Aabb& box = snapshot->worldAabbs[idx];
                blk.minX[lane] = box.min.x;
                blk.maxX[lane] = box.max.x;
                blk.minY[lane] = box.min.y;
                blk.maxY[lane] = box.max.y;
                blk.minZ[lane] = box.min.z;
                blk.maxZ[lane] = box.max.z;
                blk.validMask |= (1u << lane);
            } else {
                blk.minX[lane] = 0.0f;
                blk.maxX[lane] = 0.0f;
                blk.minY[lane] = 0.0f;
                blk.maxY[lane] = 0.0f;
                blk.minZ[lane] = 0.0f;
                blk.maxZ[lane] = 0.0f;
            }
        }
    }

    // Object-level analytic primitives are much heavier than ray-box tests: single-object leaves
    // ensure every BVH leaf box IS that exact object's tight AABB (zero wasted sibling transforms).
    // Collapse the SAH BVH2 into a 4-wide SIMD BVH4 to halve tree depth and test 4 children/step.
    scene::BvhBuildOptions bvhOpts{};
    bvhOpts.maxLeafPrimitives = 1;
    bvhOpts.intersectionCost = 6.0f;
    snapshot->bvh.build(snapshot->worldAabbs, bvhOpts);
    snapshot->bvh4.buildFromBvh2(snapshot->bvh);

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
