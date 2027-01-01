#include "gfx/backends/opengl/primitive_meshes.hpp"

#include "core/log.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace rs::gfx::opengl {

GlMesh::GlMesh(GlMesh&& other) noexcept
    : m_vao(std::move(other.m_vao)), m_vbo(std::move(other.m_vbo)), m_ebo(std::move(other.m_ebo)),
      m_indexCount(std::exchange(other.m_indexCount, 0)) {}

GlMesh& GlMesh::operator=(GlMesh&& other) noexcept {
    if (this != &other) {
        m_vao = std::move(other.m_vao);
        m_vbo = std::move(other.m_vbo);
        m_ebo = std::move(other.m_ebo);
        m_indexCount = std::exchange(other.m_indexCount, 0);
    }
    return *this;
}

void GlMesh::upload(const rs::gfx::CpuMeshData& data) {
    reset();
    if (data.vertices.empty() || data.indices.empty()) {
        return;
    }

    const size_t maxBufBytes = static_cast<size_t>(std::numeric_limits<GLsizeiptr>::max());
    if (data.indices.size() > static_cast<size_t>(std::numeric_limits<GLsizei>::max()) ||
        data.vertices.size() > maxBufBytes / sizeof(rs::gfx::MeshVertex) ||
        data.indices.size() > maxBufBytes / sizeof(uint32_t)) {
        core::logWarn("OpenGL", "GlMesh::upload skipped mesh exceeding GL buffer limits");
        return;
    }

    drainGlErrors();

    m_vao.create();
    m_vbo.create();
    m_ebo.create();
    if (!m_vao.valid() || !m_vbo.valid() || !m_ebo.valid()) {
        reset();
        core::logError("OpenGL", "GlMesh::upload failed to create VAO/VBO/EBO handles");
        return;
    }

    glBindVertexArray(m_vao.id());

    glBindBuffer(GL_ARRAY_BUFFER, m_vbo.id());
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(data.vertices.size() * sizeof(rs::gfx::MeshVertex)),
                 data.vertices.data(), GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_ebo.id());
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(data.indices.size() * sizeof(uint32_t)),
                 data.indices.data(), GL_STATIC_DRAW);

    const auto stride = static_cast<GLsizei>(sizeof(rs::gfx::MeshVertex));
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride,
                          reinterpret_cast<const void*>(offsetof(rs::gfx::MeshVertex, position)));

    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                          reinterpret_cast<const void*>(offsetof(rs::gfx::MeshVertex, normal)));

    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    if (const GLenum err = consumeGlError(); err != GL_NO_ERROR) {
        reset();
        core::logError("OpenGL", std::string("GlMesh::upload failed: ") + glErrorToString(err));
        return;
    }

    m_indexCount = static_cast<GLsizei>(data.indices.size());
    RS_GL_CHECK();
}

void GlMesh::draw() const noexcept {
    if (!valid()) {
        return;
    }
    glBindVertexArray(m_vao.id());
    glDrawElements(GL_TRIANGLES, m_indexCount, GL_UNSIGNED_INT, nullptr);
    glBindVertexArray(0);
}

void GlMesh::reset() noexcept {
    m_vao.reset();
    m_vbo.reset();
    m_ebo.reset();
    m_indexCount = 0;
}

void GlMesh::abandon() noexcept {
    m_vao.abandon();
    m_vbo.abandon();
    m_ebo.abandon();
    m_indexCount = 0;
}

} // namespace rs::gfx::opengl
