#pragma once

#include "core/ids.hpp"
#include "core/math.hpp"
#include "core/simd.hpp"
#include "scene/bvh.hpp"
#include "scene/bvh4.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <string>
#include <vector>

namespace rs::scene {

/// Local-space triangle mesh intersection result with smooth interpolated shading attributes.
struct MeshHit {
    bool hit = false;
    float t = 0.0f;
    uint32_t triangleIndex = 0;
    float u = 0.0f; // Barycentric weight for vertex 1
    float v = 0.0f; // Barycentric weight for vertex 2 (vertex 0 weight is 1 - u - v)
    glm::vec3 shadingNormal{0.0f, 1.0f, 0.0f};   // Oriented unit local normal
    glm::vec3 geometricNormal{0.0f, 1.0f, 0.0f}; // Oriented unit local face normal
    glm::vec2 texCoord{0.0f, 0.0f};
    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f}; // Local tangent xyz + bitangent handedness w
    bool frontFace = true;
};

/// Immutable triangle mesh geometry asset with a precomputed two-level-ready Bottom-Level
/// Acceleration Structure (binary SAH `Bvh` for Metal GPU upload + 4-wide SIMD `Bvh4` with
/// leaf-contiguous `Tri4Block` packets for ARM64 NEON / x86-64 SSE2 CPU ray tracing).
///
/// Stored in `Scene` via `std::shared_ptr<const TriangleMesh>` so UndoStack snapshots,
/// SceneSnapshots, and duplicated instances share geometry & BLAS in O(1) time.
struct TriangleMesh {
    core::MeshId id{};
    std::string name = "Mesh";
    std::string sourcePath;          // UTF-8 path to source .obj / .gltf / .glb (if imported)
    uint32_t sourceSubmeshIndex = 0; // Submesh index inside multi-mesh source file

    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;   // Always parallel to `positions` after finalize()
    std::vector<glm::vec2> texCoords; // Always parallel to `positions` after finalize()
    std::vector<glm::vec4> tangents;  // Always parallel to `positions` after finalize()
    bool hasTexCoords = false;
    bool hasTangents = false;
    bool generatedDefaultTexCoords = false;
    bool generatedDefaultTangents = false;

    std::vector<uint32_t> indices; // Triangle index list (`indices.size() % 3 == 0`)

    // Precomputed acceleration data populated by finalize()
    core::Aabb localBounds{};
    Bvh blas{};   // Binary SAH BVH2 over triangles (also uploaded directly to Metal GPU)
    Bvh4 blas4{}; // 4-wide SIMD BVH4 over triangles (CPU BLAS traversal)

    // Leaf-contiguous 4-wide SoA triangle packets indexed by BLAS4 leaf start offset
    std::vector<core::simd::Tri4Block> tri4Blocks;
    std::vector<uint32_t> blas4LeafBlockStart;
    std::vector<uint32_t> blas4LeafBlockCount;

    [[nodiscard]] uint32_t vertexCount() const noexcept {
        return static_cast<uint32_t>(positions.size());
    }
    [[nodiscard]] uint32_t triangleCount() const noexcept {
        return static_cast<uint32_t>(indices.size() / 3u);
    }
    [[nodiscard]] bool empty() const noexcept { return positions.empty() || indices.size() < 3u; }

    /// Sanitizes geometry, generates missing smooth normals & Gram-Schmidt tangents, computes
    /// tight `localBounds`, builds binary SAH `blas` + 4-wide SIMD `blas4`, and packs `tri4Blocks`.
    /// Must be called after populating `positions` / `indices` before adding to `Scene`.
    void finalize();

    /// Watertight scalar Möller-Trumbore intersection for a single triangle (supports unnormalized
    /// local rays).
    [[nodiscard]] static bool intersectTriangle(const core::Ray& ray, const glm::vec3& v0,
                                                const glm::vec3& v1, const glm::vec3& v2,
                                                float tMin, float tMax, float& outT, float& outU,
                                                float& outV) noexcept;

    /// Intersects an unnormalized local-space ray against this mesh's BLAS4 + 4-wide SIMD
    /// `Tri4Block` packets and returns the closest hit with interpolated attributes.
    [[nodiscard]] MeshHit intersectLocalClosest(const core::Ray& localRay, float tMin,
                                                float tMax) const noexcept;

    /// Early-exit occlusion query in local space (opaque shadow rays).
    [[nodiscard]] bool intersectLocalAnyHit(const core::Ray& localRay, float tMin,
                                            float tMax) const noexcept;

    /// Closest shadow hit in local space returning `outT` and `outFrontFace` (for transmissive
    /// mesh shadows).
    [[nodiscard]] bool intersectLocalShadow(const core::Ray& localRay, float tMin, float tMax,
                                            float& outT, bool& outFrontFace) const noexcept;

    /// Built-in finalized procedural test/starter meshes.
    [[nodiscard]] static TriangleMesh makeUnitCube();
    [[nodiscard]] static TriangleMesh makeIcosphere(uint32_t subdivisions = 2);
};

} // namespace rs::scene
