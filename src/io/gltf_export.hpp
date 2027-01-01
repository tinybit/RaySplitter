#pragma once

#include "core/ids.hpp"
#include "core/result.hpp"
#include "scene/light.hpp"
#include "scene/primitive.hpp"
#include "scene/scene.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace rs::io {

struct GlbObjectMapping {
    uint32_t gltfNodeIndex = 0;
    core::ObjectId objectId{};
    scene::PrimitiveType primitive = scene::PrimitiveType::Sphere;
    core::MeshId meshId{};
    core::MaterialId materialId{};
    std::string groupName;
    bool visible = true;
    bool hasMeshGeometry = true;
};

struct GlbMaterialMapping {
    uint32_t gltfMaterialIndex = 0;
    core::MaterialId materialId{};
    glm::vec3 specular{1.0f, 1.0f, 1.0f};
    float shininess = 32.0f;
    float reflectivity = 0.0f;
};

struct GlbLightMapping {
    uint32_t gltfLightIndex = 0;
    core::LightId lightId{};
    scene::LightType type = scene::LightType::Point;
    float radius = 0.0f;
    float angularRadiusDeg = 0.0f;
    float width = 2.0f;
    float height = 2.0f;
    bool doubleSided = false;
    bool enabled = true;
};

struct GlbTextureMapping {
    uint32_t gltfTextureIndex = 0;
    uint32_t gltfImageIndex = 0;
    core::TextureId textureId{};
};

struct GlbMeshMapping {
    uint32_t gltfMeshIndex = 0;
    core::MeshId meshId{};
};

struct GlbExportOptions {
    /// When true, omits hidden objects (`!obj.visible`) from the exported `.glb` (useful for
    /// standalone Blender/QuickLook export). Keep `false` for lossless `.raysplitter` archives.
    bool skipHiddenObjects = false;

    /// When true, omits disabled lights (`!light.enabled`) from the exported `.glb` because glTF
    /// `KHR_lights_punctual` has no enabled flag. Keep `false` for lossless `.raysplitter`
    /// archives where `studio.json` persists `enabled`.
    bool skipDisabledLights = true;

    /// When true (`.raysplitter` archive mode), preserves UV-less mesh fidelity (omitting textured
    /// material bindings on UV-less glTF primitives instead of synthesizing UVs) and embeds
    /// unreferenced meshes into `meshes[]` so `studio.json` can restore the full library.
    bool archiveMode = false;
};

struct GlbExportResult {
    std::vector<uint8_t> glbBytes;
    std::vector<GlbObjectMapping> objects;
    std::vector<GlbMaterialMapping> materials;
    std::vector<GlbLightMapping> lights;
    int32_t cameraNodeIndex = -1;
    std::vector<GlbTextureMapping> textures;
    std::vector<GlbMeshMapping> unreferencedMeshes;
};

/// Serializes `scene` into a standards-compliant Khronos glTF 2.0 Binary (`.glb`) payload in
/// memory, embedding all triangle meshes (deduplicated/instanced), proxy unit meshes for analytic
/// primitives, PNG/JPEG surface textures, full PBR materials + ratified KHR_materials_* extensions,
/// KHR_lights_punctual lights, Render Camera, and group nodes.
[[nodiscard]] core::Result<GlbExportResult>
serializeSceneToGlb(const scene::Scene& scene, const GlbExportOptions& options = {});

/// Atomically exports `scene` to a standalone `.glb` file on disk (compatible with macOS
/// QuickLook, Blender, Three.js, Unreal, and RaySplitter).
[[nodiscard]] core::Result<void> exportSceneToGlbFile(const scene::Scene& scene,
                                                      const std::filesystem::path& path,
                                                      const GlbExportOptions& options = {});

} // namespace rs::io
