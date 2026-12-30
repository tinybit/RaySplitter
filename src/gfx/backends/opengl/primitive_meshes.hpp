#pragma once

#include "gfx/backends/opengl/gl_resources.hpp"
#include "scene/primitive.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <vector>

namespace rs::gfx::opengl {

struct MeshVertex {
    glm::vec3 position;
    glm::vec3 normal;
};

struct CpuMeshData {
    std::vector<MeshVertex> vertices;
    std::vector<uint32_t> indices;
};

/// Generates canonical unit-space triangle mesh geometry matching rs::scene::primitive.hpp.
[[nodiscard]] CpuMeshData generateUnitPrimitiveMesh(scene::PrimitiveType type);

/// Move-only GPU mesh buffer triple (VAO + VBO + EBO).
class GlMesh {
public:
    GlMesh() = default;

    void upload(const CpuMeshData& data);
    void draw() const noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return m_vao.valid() && m_indexCount > 0; }

private:
    GlVertexArray m_vao;
    GlBuffer m_vbo;
    GlBuffer m_ebo;
    GLsizei m_indexCount = 0;
};

} // namespace rs::gfx::opengl
