#include "render/render_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rs::render {

namespace {

/// Builds a normalized 2D piecewise-constant CDF (marginal over rows, conditional per row) over
/// an equirectangular environment texture weighted by `luminance * sin(theta)` for low-variance
/// HDRI importance sampling and MIS. Caps resolution at 512x256 so even 8K HDRIs build in < 2 ms.
[[nodiscard]] HdriImportanceTable buildHdriImportanceTable(const scene::Texture& tex) {
    HdriImportanceTable table{};
    if (!tex.valid()) {
        return table;
    }

    const uint32_t cdfW = std::min(tex.width, 512u);
    const uint32_t cdfH = std::min(tex.height, 256u);
    if (cdfW == 0u || cdfH == 0u) {
        return table;
    }

    const size_t wSz = static_cast<size_t>(cdfW);
    const size_t hSz = static_cast<size_t>(cdfH);
    const size_t rowStride = wSz + 1u;

    table.width = cdfW;
    table.height = cdfH;
    table.marginalCdf.assign(hSz + 1u, 0.0f);
    table.conditionalCdf.assign(hSz * rowStride, 0.0f);
    table.pixelPdf.assign(wSz * hSz, 0.0f);

    std::vector<float> weights(wSz * hSz, 0.0f);
    std::vector<double> rowSums(hSz, 0.0);
    double totalSum = 0.0;

    const float invW = 1.0f / static_cast<float>(cdfW);
    const float invH = 1.0f / static_cast<float>(cdfH);

    for (uint32_t y = 0u; y < cdfH; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) * invH;
        const float theta = v * core::kPi;
        const float sinTheta = std::max(std::sin(theta), 1e-4f);

        const size_t ySz = static_cast<size_t>(y);
        const size_t pixelRowBase = ySz * wSz;
        const size_t cdfRowBase = ySz * rowStride;

        double rowSum = 0.0;
        for (uint32_t x = 0u; x < cdfW; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) * invW;
            const glm::vec4 sample = tex.sampleBilinear(glm::vec2{u, v});
            const float r = (std::isfinite(sample.r) && sample.r > 0.0f) ? sample.r : 0.0f;
            const float g = (std::isfinite(sample.g) && sample.g > 0.0f) ? sample.g : 0.0f;
            const float b = (std::isfinite(sample.b) && sample.b > 0.0f) ? sample.b : 0.0f;
            const float lum = std::max(0.2126f * r + 0.7152f * g + 0.0722f * b, 1e-5f);
            const float w = lum * sinTheta;
            weights[pixelRowBase + static_cast<size_t>(x)] = w;
            rowSum += static_cast<double>(w);
        }

        rowSums[ySz] = rowSum;
        totalSum += rowSum;

        table.conditionalCdf[cdfRowBase] = 0.0f;
        const double invRowSum = (rowSum > 0.0) ? (1.0 / rowSum) : 0.0;
        double running = 0.0;
        for (uint32_t x = 0u; x < cdfW; ++x) {
            const size_t xSz = static_cast<size_t>(x);
            running += static_cast<double>(weights[pixelRowBase + xSz]);
            const float prev = table.conditionalCdf[cdfRowBase + xSz];
            const float c = static_cast<float>(running * invRowSum);
            table.conditionalCdf[cdfRowBase + xSz + 1u] = std::clamp(c, prev, 1.0f);
        }
        table.conditionalCdf[cdfRowBase + wSz] = 1.0f;
    }

    if (!(totalSum > 0.0) || !std::isfinite(totalSum)) {
        return HdriImportanceTable{};
    }

    table.totalWeight = static_cast<float>(totalSum);

    const double invTotal = 1.0 / totalSum;
    table.marginalCdf[0] = 0.0f;
    double runningMarginal = 0.0;
    for (uint32_t y = 0u; y < cdfH; ++y) {
        const size_t ySz = static_cast<size_t>(y);
        runningMarginal += rowSums[ySz];
        const float prev = table.marginalCdf[ySz];
        const float c = static_cast<float>(runningMarginal * invTotal);
        table.marginalCdf[ySz + 1u] = std::clamp(c, prev, 1.0f);
    }
    table.marginalCdf[hSz] = 1.0f;

    const size_t pixelCount = wSz * hSz;
    for (size_t i = 0; i < pixelCount; ++i) {
        table.pixelPdf[i] = static_cast<float>(static_cast<double>(weights[i]) * invTotal);
    }

    return table;
}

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
        mat.emissiveStrength =
            std::isfinite(mat.emissiveStrength) ? std::max(mat.emissiveStrength, 0.0f) : 1.0f;
        mat.shininess = std::clamp(mat.shininess, 2.0f, 512.0f);
        mat.reflectivity = std::clamp(mat.reflectivity, 0.0f, 1.0f);
        mat.transmission = std::clamp(mat.transmission, 0.0f, 1.0f);
        mat.metallic = std::clamp(mat.metallic, 0.0f, 1.0f);
        mat.roughness = std::isfinite(mat.roughness) ? std::clamp(mat.roughness, 0.0f, 1.0f) : 0.5f;
        mat.ior = std::max(mat.ior, 1.0001f);
        mat.anisotropy =
            std::isfinite(mat.anisotropy) ? std::clamp(mat.anisotropy, 0.0f, 1.0f) : 0.0f;
        mat.anisotropyRotationDeg =
            std::isfinite(mat.anisotropyRotationDeg) ? mat.anisotropyRotationDeg : 0.0f;
        mat.clearcoat = std::isfinite(mat.clearcoat) ? std::clamp(mat.clearcoat, 0.0f, 1.0f) : 0.0f;
        mat.clearcoatRoughness = std::isfinite(mat.clearcoatRoughness)
                                     ? std::clamp(mat.clearcoatRoughness, 0.01f, 1.0f)
                                     : 0.05f;
        mat.volumeAttenuationColor = glm::vec3{
            std::isfinite(mat.volumeAttenuationColor.r)
                ? std::clamp(mat.volumeAttenuationColor.r, 1e-4f, 1.0f)
                : 1.0f,
            std::isfinite(mat.volumeAttenuationColor.g)
                ? std::clamp(mat.volumeAttenuationColor.g, 1e-4f, 1.0f)
                : 1.0f,
            std::isfinite(mat.volumeAttenuationColor.b)
                ? std::clamp(mat.volumeAttenuationColor.b, 1e-4f, 1.0f)
                : 1.0f,
        };
        mat.volumeAttenuationDistance = std::isfinite(mat.volumeAttenuationDistance)
                                            ? std::max(mat.volumeAttenuationDistance, 0.0f)
                                            : 0.0f;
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
    if (snapshot->environmentTexIndex >= 0 &&
        static_cast<size_t>(snapshot->environmentTexIndex) < snapshot->textures.size()) {
        const auto& envTex = snapshot->textures[static_cast<size_t>(snapshot->environmentTexIndex)];
        if (envTex && envTex->valid()) {
            snapshot->hdriImportance = buildHdriImportanceTable(*envTex);
        }
    }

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
            cl.emitNormal = light.worldDirection();
            cl.dirToLight = (light.type == scene::LightType::Directional)
                                ? -cl.emitNormal
                                : glm::vec3{0.0f, 1.0f, 0.0f};
            cl.axisU = light.worldRight();
            cl.axisV = light.worldUp();
            cl.width = std::isfinite(light.width) ? std::max(0.01f, light.width) : 2.0f;
            cl.height = std::isfinite(light.height) ? std::max(0.01f, light.height) : 2.0f;
            cl.area = cl.width * cl.height;
            cl.radius = std::isfinite(light.radius) ? std::max(0.0f, light.radius) : 0.0f;
            const float safeAngDeg = std::isfinite(light.angularRadiusDeg)
                                         ? std::clamp(light.angularRadiusDeg, 0.0f, 45.0f)
                                         : 0.0f;
            cl.angularRadiusRad = safeAngDeg * core::kDegToRad;
            cl.doubleSided = light.doubleSided;
            cl.radiance = glm::max(light.color, glm::vec3{0.0f}) * light.intensity;
            if (light.type == scene::LightType::Area) {
                snapshot->hasAreaLights = true;
            }
            snapshot->compiledLights.push_back(cl);
        }
    }

    return snapshot;
}

} // namespace rs::render
