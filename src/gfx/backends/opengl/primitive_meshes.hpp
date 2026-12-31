#pragma once

#include "gfx/backends/opengl/gl_resources.hpp"
#include "gfx/primitive_geometry.hpp"

namespace rs::gfx::opengl {

/// Move-only GPU mesh buffer triple (VAO + VBO + EBO).
class GlMesh {
public:
    GlMesh() = default;

    void upload(const rs::gfx::CpuMeshData& data);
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
