#include "gfx/backends/opengl/primitive_meshes.hpp"

#include "core/math.hpp"

#include <cmath>
#include <cstddef>

namespace rs::gfx::opengl {

namespace {

[[nodiscard]] CpuMeshData generateSphereMesh() {
    constexpr uint32_t kStacks = 32;
    constexpr uint32_t kSlices = 32;
    constexpr float kRadius = 0.5f;

    CpuMeshData data;
    data.vertices.reserve((kStacks + 1) * (kSlices + 1));
    data.indices.reserve(kStacks * kSlices * 6);

    for (uint32_t stack = 0; stack <= kStacks; ++stack) {
        const float phi = core::kPi * (static_cast<float>(stack) / static_cast<float>(kStacks));
        const float sinPhi = std::sin(phi);
        const float cosPhi = std::cos(phi);

        for (uint32_t slice = 0; slice <= kSlices; ++slice) {
            const float theta =
                core::kTwoPi * (static_cast<float>(slice) / static_cast<float>(kSlices));
            const glm::vec3 normal{
                sinPhi * std::cos(theta),
                cosPhi,
                sinPhi * std::sin(theta),
            };
            data.vertices.push_back(MeshVertex{normal * kRadius, normal});
        }
    }

    const uint32_t stride = kSlices + 1;
    for (uint32_t stack = 0; stack < kStacks; ++stack) {
        for (uint32_t slice = 0; slice < kSlices; ++slice) {
            const uint32_t i0 = stack * stride + slice;
            const uint32_t i1 = (stack + 1) * stride + slice;
            const uint32_t i2 = stack * stride + (slice + 1);
            const uint32_t i3 = (stack + 1) * stride + (slice + 1);

            // Skip zero-area polar cap triangles while keeping outward CCW winding.
            if (stack != 0) {
                data.indices.push_back(i0);
                data.indices.push_back(i2);
                data.indices.push_back(i1);
            }
            if (stack != kStacks - 1) {
                data.indices.push_back(i2);
                data.indices.push_back(i3);
                data.indices.push_back(i1);
            }
        }
    }

    return data;
}

[[nodiscard]] CpuMeshData generateBoxMesh() {
    constexpr float kH = 0.5f;

    CpuMeshData data;
    data.vertices.reserve(24);
    data.indices.reserve(36);

    const auto pushQuad = [&](const glm::vec3& v0, const glm::vec3& v1, const glm::vec3& v2,
                              const glm::vec3& v3, const glm::vec3& normal) {
        const auto base = static_cast<uint32_t>(data.vertices.size());
        data.vertices.push_back(MeshVertex{v0, normal});
        data.vertices.push_back(MeshVertex{v1, normal});
        data.vertices.push_back(MeshVertex{v2, normal});
        data.vertices.push_back(MeshVertex{v3, normal});

        data.indices.push_back(base + 0);
        data.indices.push_back(base + 1);
        data.indices.push_back(base + 2);
        data.indices.push_back(base + 0);
        data.indices.push_back(base + 2);
        data.indices.push_back(base + 3);
    };

    // +X
    pushQuad({kH, -kH, kH}, {kH, -kH, -kH}, {kH, kH, -kH}, {kH, kH, kH}, {1.0f, 0.0f, 0.0f});
    // -X
    pushQuad({-kH, -kH, -kH}, {-kH, -kH, kH}, {-kH, kH, kH}, {-kH, kH, -kH}, {-1.0f, 0.0f, 0.0f});
    // +Y
    pushQuad({-kH, kH, kH}, {kH, kH, kH}, {kH, kH, -kH}, {-kH, kH, -kH}, {0.0f, 1.0f, 0.0f});
    // -Y
    pushQuad({-kH, -kH, -kH}, {kH, -kH, -kH}, {kH, -kH, kH}, {-kH, -kH, kH}, {0.0f, -1.0f, 0.0f});
    // +Z
    pushQuad({-kH, -kH, kH}, {kH, -kH, kH}, {kH, kH, kH}, {-kH, kH, kH}, {0.0f, 0.0f, 1.0f});
    // -Z
    pushQuad({kH, -kH, -kH}, {-kH, -kH, -kH}, {-kH, kH, -kH}, {kH, kH, -kH}, {0.0f, 0.0f, -1.0f});

    return data;
}

[[nodiscard]] CpuMeshData generateCylinderMesh() {
    constexpr uint32_t kSegments = 36;
    constexpr float kRadius = 0.5f;
    constexpr float kHalfHeight = 0.5f;

    CpuMeshData data;
    data.vertices.reserve((kSegments + 1) * 4 + 2);
    data.indices.reserve(kSegments * 12);

    // Side wall with smooth radial normals
    const auto sideBase = static_cast<uint32_t>(data.vertices.size());
    for (uint32_t i = 0; i <= kSegments; ++i) {
        const float theta = core::kTwoPi * (static_cast<float>(i) / static_cast<float>(kSegments));
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const glm::vec3 normal{c, 0.0f, s};
        data.vertices.push_back(MeshVertex{{kRadius * c, kHalfHeight, kRadius * s}, normal});
        data.vertices.push_back(MeshVertex{{kRadius * c, -kHalfHeight, kRadius * s}, normal});
    }
    for (uint32_t i = 0; i < kSegments; ++i) {
        const uint32_t top0 = sideBase + i * 2;
        const uint32_t bot0 = top0 + 1;
        const uint32_t top1 = top0 + 2;
        const uint32_t bot1 = top0 + 3;

        data.indices.push_back(top0);
        data.indices.push_back(top1);
        data.indices.push_back(bot0);

        data.indices.push_back(top1);
        data.indices.push_back(bot1);
        data.indices.push_back(bot0);
    }

    // Top cap (+Y flat normal)
    const auto topCenterIdx = static_cast<uint32_t>(data.vertices.size());
    const glm::vec3 upNormal{0.0f, 1.0f, 0.0f};
    data.vertices.push_back(MeshVertex{{0.0f, kHalfHeight, 0.0f}, upNormal});
    const auto topRingBase = static_cast<uint32_t>(data.vertices.size());
    for (uint32_t i = 0; i <= kSegments; ++i) {
        const float theta = core::kTwoPi * (static_cast<float>(i) / static_cast<float>(kSegments));
        data.vertices.push_back(MeshVertex{
            {kRadius * std::cos(theta), kHalfHeight, kRadius * std::sin(theta)}, upNormal});
    }
    for (uint32_t i = 0; i < kSegments; ++i) {
        data.indices.push_back(topCenterIdx);
        data.indices.push_back(topRingBase + i + 1);
        data.indices.push_back(topRingBase + i);
    }

    // Bottom cap (-Y flat normal)
    const auto bottomCenterIdx = static_cast<uint32_t>(data.vertices.size());
    const glm::vec3 downNormal{0.0f, -1.0f, 0.0f};
    data.vertices.push_back(MeshVertex{{0.0f, -kHalfHeight, 0.0f}, downNormal});
    const auto bottomRingBase = static_cast<uint32_t>(data.vertices.size());
    for (uint32_t i = 0; i <= kSegments; ++i) {
        const float theta = core::kTwoPi * (static_cast<float>(i) / static_cast<float>(kSegments));
        data.vertices.push_back(MeshVertex{
            {kRadius * std::cos(theta), -kHalfHeight, kRadius * std::sin(theta)}, downNormal});
    }
    for (uint32_t i = 0; i < kSegments; ++i) {
        data.indices.push_back(bottomCenterIdx);
        data.indices.push_back(bottomRingBase + i);
        data.indices.push_back(bottomRingBase + i + 1);
    }

    return data;
}

[[nodiscard]] CpuMeshData generateConeMesh() {
    constexpr uint32_t kSegments = 36;
    constexpr float kRadius = 0.5f;
    constexpr float kHalfHeight = 0.5f;
    // Outward normal for height = 1.0, base radius = 0.5 is proportional to (cos, 0.5, sin).
    const float slopeInvLen = 1.0f / std::sqrt(1.0f + kRadius * kRadius);

    CpuMeshData data;
    data.vertices.reserve(kSegments * 3 + kSegments + 3);
    data.indices.reserve(kSegments * 6);

    // Side wall: per-segment apex vertex avoids pinched normals at the tip.
    const auto baseRingStart = static_cast<uint32_t>(data.vertices.size());
    for (uint32_t i = 0; i <= kSegments; ++i) {
        const float theta = core::kTwoPi * (static_cast<float>(i) / static_cast<float>(kSegments));
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const glm::vec3 normal{c * slopeInvLen, kRadius * slopeInvLen, s * slopeInvLen};
        data.vertices.push_back(MeshVertex{{kRadius * c, -kHalfHeight, kRadius * s}, normal});
    }

    for (uint32_t i = 0; i < kSegments; ++i) {
        const float thetaMid =
            core::kTwoPi * ((static_cast<float>(i) + 0.5f) / static_cast<float>(kSegments));
        const glm::vec3 apexNormal{
            std::cos(thetaMid) * slopeInvLen,
            kRadius * slopeInvLen,
            std::sin(thetaMid) * slopeInvLen,
        };
        const auto apexIdx = static_cast<uint32_t>(data.vertices.size());
        data.vertices.push_back(MeshVertex{{0.0f, kHalfHeight, 0.0f}, apexNormal});

        data.indices.push_back(apexIdx);
        data.indices.push_back(baseRingStart + i + 1);
        data.indices.push_back(baseRingStart + i);
    }

    // Bottom cap (-Y flat normal)
    const auto bottomCenterIdx = static_cast<uint32_t>(data.vertices.size());
    const glm::vec3 downNormal{0.0f, -1.0f, 0.0f};
    data.vertices.push_back(MeshVertex{{0.0f, -kHalfHeight, 0.0f}, downNormal});
    const auto bottomRingBase = static_cast<uint32_t>(data.vertices.size());
    for (uint32_t i = 0; i <= kSegments; ++i) {
        const float theta = core::kTwoPi * (static_cast<float>(i) / static_cast<float>(kSegments));
        data.vertices.push_back(MeshVertex{
            {kRadius * std::cos(theta), -kHalfHeight, kRadius * std::sin(theta)}, downNormal});
    }
    for (uint32_t i = 0; i < kSegments; ++i) {
        data.indices.push_back(bottomCenterIdx);
        data.indices.push_back(bottomRingBase + i);
        data.indices.push_back(bottomRingBase + i + 1);
    }

    return data;
}

[[nodiscard]] CpuMeshData generatePlaneMesh() {
    constexpr float kH = 0.5f;
    const glm::vec3 normal{0.0f, 1.0f, 0.0f};

    CpuMeshData data;
    data.vertices = {
        MeshVertex{{-kH, 0.0f, kH}, normal},
        MeshVertex{{kH, 0.0f, kH}, normal},
        MeshVertex{{kH, 0.0f, -kH}, normal},
        MeshVertex{{-kH, 0.0f, -kH}, normal},
    };
    data.indices = {0, 1, 2, 0, 2, 3};
    return data;
}

} // namespace

CpuMeshData generateUnitPrimitiveMesh(scene::PrimitiveType type) {
    switch (type) {
    case scene::PrimitiveType::Sphere:
        return generateSphereMesh();
    case scene::PrimitiveType::Box:
        return generateBoxMesh();
    case scene::PrimitiveType::Cylinder:
        return generateCylinderMesh();
    case scene::PrimitiveType::Cone:
        return generateConeMesh();
    case scene::PrimitiveType::Plane:
        return generatePlaneMesh();
    case scene::PrimitiveType::Mesh:
        return CpuMeshData{};
    }
    return generateSphereMesh();
}

void GlMesh::upload(const CpuMeshData& data) {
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
                 static_cast<GLsizeiptr>(data.vertices.size() * sizeof(MeshVertex)),
                 data.vertices.data(), GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_ebo.id());
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(data.indices.size() * sizeof(uint32_t)),
                 data.indices.data(), GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(MeshVertex),
                          reinterpret_cast<const void*>(offsetof(MeshVertex, position)));

    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(MeshVertex),
                          reinterpret_cast<const void*>(offsetof(MeshVertex, normal)));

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
