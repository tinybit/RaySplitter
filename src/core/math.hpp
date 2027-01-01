#pragma once

#include <cmath>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <numbers>

namespace rs::core {

inline constexpr float kPi = std::numbers::pi_v<float>;
inline constexpr float kTwoPi = 2.0f * kPi;
inline constexpr float kDegToRad = kPi / 180.0f;
inline constexpr float kRadToDeg = 180.0f / kPi;
inline constexpr float kMinScale = 1e-4f;
inline constexpr float kEpsilon = 1e-5f;

/// World- or local-space ray. Direction is expected to be normalized for world rays,
/// though local transformed rays may be unnormalized until re-normalized by the caller.
struct Ray {
    glm::vec3 origin{0.0f};
    glm::vec3 dir{0.0f, 0.0f, -1.0f};

    [[nodiscard]] glm::vec3 at(float t) const noexcept { return origin + dir * t; }
};

/// Axis-aligned bounding box.
struct Aabb {
    glm::vec3 min{std::numeric_limits<float>::max()};
    glm::vec3 max{std::numeric_limits<float>::lowest()};

    [[nodiscard]] bool valid() const noexcept {
        return std::isfinite(min.x) && std::isfinite(min.y) && std::isfinite(min.z) &&
               std::isfinite(max.x) && std::isfinite(max.y) && std::isfinite(max.z) &&
               min.x <= max.x && min.y <= max.y && min.z <= max.z;
    }

    void expand(const glm::vec3& point) noexcept;
    void expand(const Aabb& other) noexcept;
    [[nodiscard]] glm::vec3 center() const noexcept;
    [[nodiscard]] glm::vec3 extents() const noexcept;
    [[nodiscard]] float surfaceArea() const noexcept;
};

/// Object transform in right-handed Y-up world space.
/// Rotation order is intrinsic XYZ (i.e. R = Rz * Ry * Rx) stored in degrees for editor UX.
struct Transform {
    glm::vec3 position{0.0f};
    glm::vec3 rotationDeg{0.0f};
    glm::vec3 scale{1.0f};

    /// Clamps each scale component's magnitude away from zero so model matrices stay invertible.
    [[nodiscard]] glm::vec3 safeScale() const noexcept;

    [[nodiscard]] glm::quat rotationQuat() const noexcept;
    [[nodiscard]] glm::mat4 modelMatrix() const noexcept;
    [[nodiscard]] glm::mat4 invModelMatrix() const noexcept;

    /// Inverse-transpose upper-3x3 matrix for transforming surface normals under non-uniform scale.
    [[nodiscard]] glm::mat3 normalMatrix() const noexcept;

    /// Decomposes a TRS matrix (e.g. from ImGuizmo) back into position, rotationDeg, and scale.
    [[nodiscard]] static Transform fromMatrix(const glm::mat4& matrix) noexcept;

    [[nodiscard]] bool operator==(const Transform&) const noexcept = default;
};

} // namespace rs::core
