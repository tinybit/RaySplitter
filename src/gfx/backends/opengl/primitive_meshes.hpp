#pragma once

#include "gfx/backends/opengl/gl_resources.hpp"
#include "gfx/primitive_geometry.hpp"

namespace rs::gfx::opengl {

/// Move-only GPU mesh buffer triple (VAO + VBO + EBO).
class GlMesh {
public:
    GlMesh() = default;
    ~GlMesh() = default;

    GlMesh(const GlMesh&) = delete;
    GlMesh& operator=(const GlMesh&) = delete;
    GlMesh(GlMesh&& other) noexcept;
    GlMesh& operator=(GlMesh&& other) noexcept;

    void upload(const rs::gfx::CpuMeshData& data);
    void draw() const noexcept;
    void reset() noexcept;
    void abandon() noexcept;

    [[nodiscard]] bool valid() const noexcept { return m_vao.valid() && m_indexCount > 0; }

private:
    GlVertexArray m_vao;
    GlBuffer m_vbo;
    GlBuffer m_ebo;
    GLsizei m_indexCount = 0;
};

} // namespace rs::gfx::opengl
