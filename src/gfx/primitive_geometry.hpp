#pragma once

#include "scene/primitive.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <vector>

namespace rs::gfx {

struct MeshVertex {
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
};

struct CpuMeshData {
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> indices;
};

/// Generates canonical unit-space triangle mesh geometry matching rs::scene::primitive.hpp.
/// Shared across all interactive viewport backends (OpenGL, Metal, Vulkan).
[[nodiscard]] CpuMeshData generateUnitPrimitiveMesh(scene::PrimitiveType type);

} // namespace rs::gfx
