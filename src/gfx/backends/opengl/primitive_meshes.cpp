#include "gfx/backends/opengl/primitive_meshes.hpp"

#include <cstddef>
#include <cstdint>

namespace rs::gfx::opengl {

void GlMesh::upload(const rs::gfx::CpuMeshData& data) {
    reset();
    if (data.vertices.empty() || data.indices.empty()) {
        return;
    }

    m_vao.create();
    m_vbo.create();
    m_ebo.create();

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
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);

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

} // namespace rs::gfx::opengl
