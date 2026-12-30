#pragma once

#include "core/math.hpp"

#include <array>
#include <glm/glm.hpp>

namespace rs::scene {

enum class ProjectionType {
    Perspective,
    Orthographic,
};

/// API-agnostic geometric camera supporting both Perspective and Orthographic projection.
/// Right-handed Y-up coordinate system. Each graphics backend picks GL ([-1,1]) or ZO ([0,1])
/// depth.
struct Camera {
    ProjectionType projection = ProjectionType::Perspective;
    glm::vec3 position{4.5f, 3.5f, 6.5f};
    glm::vec3 target{0.0f, 0.5f, 0.0f};
    glm::vec3 up{0.0f, 1.0f, 0.0f};

    // Perspective parameters
    float fovYDeg = 45.0f;
    float nearPlane = 0.05f;
    float farPlane = 500.0f;

    // Orthographic parameters (vertical half-extent in world units)
    float orthoHalfHeight = 5.0f;
    float orthoNear = -500.0f;
    float orthoFar = 500.0f;

    [[nodiscard]] glm::vec3 forward() const noexcept;
    [[nodiscard]] glm::vec3 right() const noexcept;
    [[nodiscard]] glm::vec3 orthoUp() const noexcept;

    [[nodiscard]] glm::mat4 viewMatrix() const noexcept;

    /// Right-handed projection matrix with OpenGL depth range [-1, 1].
    [[nodiscard]] glm::mat4 projectionMatrixGL(float aspect) const noexcept;

    /// Right-handed projection matrix with Metal/Vulkan depth range [0, 1].
    [[nodiscard]] glm::mat4 projectionMatrixZO(float aspect) const noexcept;

    /// Converts normalized screen UV in [0, 1]^2 (origin at top-left) into a normalized world ray.
    /// Works identically for Perspective and Orthographic cameras.
    [[nodiscard]] core::Ray screenPointToRay(glm::vec2 uv01, float aspect) const noexcept;

    /// Returns the 8 world-space corners of the view frustum (4 near then 4 far: BL, BR, TR, TL).
    /// Useful for drawing the Scene Render Camera wireframe frustum in orthographic/editor views.
    [[nodiscard]] std::array<glm::vec3, 8> frustumCornersWorld(float aspect, float visualNear,
                                                               float visualFar) const noexcept;

    /// Zooms an orthographic camera by `zoomFactor` (< 1 zooms in, > 1 zooms out) while keeping
    /// the world-space point under normalized screen UV `uv01` (top-left origin) stationary.
    void zoomOrthographicAt(float zoomFactor, glm::vec2 uv01, float aspect, float minHalfHeight,
                            float maxHalfHeight) noexcept;

    [[nodiscard]] bool operator==(const Camera&) const noexcept = default;
};

} // namespace rs::scene
