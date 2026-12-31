#pragma once

#include "core/ids.hpp"
#include "core/result.hpp"
#include "scene/scene.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace rs::io {

struct MeshImportOptions {
    /// When true, uniformly scales the imported model so its largest bounding-box axis matches
    /// `targetMaxExtent` (handy for arbitrary-unit OBJ/CAD models).
    bool normalizeScale = false;
    float targetMaxExtent = 2.5f;

    /// When true, shifts the imported model vertically so its combined bounding box rests on y = 0
    /// (centered in X/Z around the origin if `centerXZ` is also true).
    bool placeOnGroundPlane = false;
    bool centerXZ = false;
};

struct MeshImportSummary {
    std::vector<core::ObjectId> addedObjects;
    std::vector<core::MeshId> addedMeshes;
    std::vector<core::MaterialId> addedMaterials;
    std::vector<core::TextureId> addedTextures;
    uint32_t totalVertices = 0;
    uint32_t totalTriangles = 0;
    std::vector<std::string> warnings;
};

/// Imports a `.obj` (with optional `.mtl`), `.gltf`, or `.glb` model into `scene`, creating
/// finalized `TriangleMesh` assets (with BLAS + BLAS4 + Tri4), `Material`s, `Texture`s, and
/// `SceneObject` instances. Dispatches automatically by lowercase file extension.
[[nodiscard]] core::Result<MeshImportSummary>
importModelIntoScene(const std::filesystem::path& path, scene::Scene& scene,
                     const MeshImportOptions& options = {});

/// Imports a Wavefront `.obj` + `.mtl` model into `scene` (splitting multi-material meshes
/// cleanly).
[[nodiscard]] core::Result<MeshImportSummary>
importObjIntoScene(const std::filesystem::path& path, scene::Scene& scene,
                   const MeshImportOptions& options = {});

/// Imports a glTF 2.0 `.gltf` or binary `.glb` scene/model into `scene`, flattening node TRS/matrix
/// hierarchies into world-space `SceneObject` transforms and loading PBR materials + textures.
[[nodiscard]] core::Result<MeshImportSummary>
importGltfIntoScene(const std::filesystem::path& path, scene::Scene& scene,
                    const MeshImportOptions& options = {});

/// Extracts a specific finalized `TriangleMesh` submesh from a source file on disk (used when
/// reloading external mesh references persisted in `.scene.json`).
[[nodiscard]] core::Result<scene::TriangleMesh>
loadSubmeshFromFile(const std::filesystem::path& path, uint32_t submeshIndex);

} // namespace rs::io
