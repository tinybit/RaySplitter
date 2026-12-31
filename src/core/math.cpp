#include "core/math.hpp"

#include <algorithm>
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>

namespace rs::core {

namespace {

[[nodiscard]] float clampScaleComponent(float value) noexcept {
    if (!std::isfinite(value)) {
        return kMinScale;
    }
    if (std::abs(value) < kMinScale) {
        // Preserve sign for negative values; map +/-0.0f to +kMinScale.
        return value < 0.0f ? -kMinScale : kMinScale;
    }
    return value;
}

} // namespace

void Aabb::expand(const glm::vec3& point) noexcept {
    min = glm::min(min, point);
    max = glm::max(max, point);
}

void Aabb::expand(const Aabb& other) noexcept {
    if (!other.valid()) {
        return;
    }
    min = glm::min(min, other.min);
    max = glm::max(max, other.max);
}

glm::vec3 Aabb::center() const noexcept {
    if (!valid()) {
        return glm::vec3{0.0f};
    }
    return 0.5f * (min + max);
}

glm::vec3 Aabb::extents() const noexcept {
    if (!valid()) {
        return glm::vec3{0.0f};
    }
    return max - min;
}

float Aabb::surfaceArea() const noexcept {
    if (!valid()) {
        return 0.0f;
    }
    const glm::vec3 e = max - min;
    return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
}

glm::vec3 Transform::safeScale() const noexcept {
    return glm::vec3{
        clampScaleComponent(scale.x),
        clampScaleComponent(scale.y),
        clampScaleComponent(scale.z),
    };
}

glm::quat Transform::rotationQuat() const noexcept {
    // R = Rz * Ry * Rx (applied to column vectors in X -> Y -> Z order).
    const glm::vec3 rad = rotationDeg * kDegToRad;
    const glm::quat qx = glm::angleAxis(rad.x, glm::vec3{1.0f, 0.0f, 0.0f});
    const glm::quat qy = glm::angleAxis(rad.y, glm::vec3{0.0f, 1.0f, 0.0f});
    const glm::quat qz = glm::angleAxis(rad.z, glm::vec3{0.0f, 0.0f, 1.0f});
    return glm::normalize(qz * qy * qx);
}

glm::mat4 Transform::modelMatrix() const noexcept {
    const glm::mat4 t = glm::translate(glm::mat4{1.0f}, position);
    const glm::mat4 r = glm::mat4_cast(rotationQuat());
    const glm::mat4 s = glm::scale(glm::mat4{1.0f}, safeScale());
    return t * r * s;
}

glm::mat4 Transform::invModelMatrix() const noexcept {
    return glm::inverse(modelMatrix());
}

glm::mat3 Transform::normalMatrix() const noexcept {
    return glm::transpose(glm::inverse(glm::mat3{modelMatrix()}));
}

Transform Transform::fromMatrix(const glm::mat4& matrix) noexcept {
    Transform result;
    const auto finiteOrZero = [](float v) noexcept { return std::isfinite(v) ? v : 0.0f; };
    result.position = glm::vec3{
        finiteOrZero(matrix[3].x),
        finiteOrZero(matrix[3].y),
        finiteOrZero(matrix[3].z),
    };

    const glm::vec3 c0{finiteOrZero(matrix[0].x), finiteOrZero(matrix[0].y),
                       finiteOrZero(matrix[0].z)};
    const glm::vec3 c1{finiteOrZero(matrix[1].x), finiteOrZero(matrix[1].y),
                       finiteOrZero(matrix[1].z)};
    const glm::vec3 c2{finiteOrZero(matrix[2].x), finiteOrZero(matrix[2].y),
                       finiteOrZero(matrix[2].z)};

    float sx = glm::length(c0);
    float sy = glm::length(c1);
    float sz = glm::length(c2);

    const bool c0Valid = sx >= kMinScale;
    const bool c1Valid = sy >= kMinScale;
    const bool c2Valid = sz >= kMinScale;

    glm::vec3 r0 = c0Valid ? (c0 / sx) : glm::vec3{1.0f, 0.0f, 0.0f};
    glm::vec3 r1 = c1Valid ? (c1 / sy) : glm::vec3{0.0f, 1.0f, 0.0f};
    glm::vec3 r2 = c2Valid ? (c2 / sz) : glm::vec3{0.0f, 0.0f, 1.0f};

    sx = std::max(sx, kMinScale);
    sy = std::max(sy, kMinScale);
    sz = std::max(sz, kMinScale);

    // If the third column collapsed while the first two form a valid plane, reconstruct an
    // orthonormal third axis via cross product instead of inserting a non-orthogonal (0,0,1).
    const glm::vec3 cross01 = glm::cross(r0, r1);
    const float crossLen = glm::length(cross01);
    if (!c2Valid && crossLen >= kEpsilon) {
        r2 = cross01 / crossLen;
    }

    glm::mat3 rot{r0, r1, r2};
    // Absorb negative-determinant reflection into X scale so `rot` remains a proper rotation.
    if (glm::determinant(rot) < 0.0f) {
        sx = -sx;
        rot[0] = -rot[0];
    }

    // Fallback to identity rotation if degenerate columns collapsed the basis.
    if (glm::length(glm::cross(rot[0], rot[1])) < kEpsilon ||
        std::abs(glm::determinant(rot)) < kEpsilon) {
        rot = glm::mat3{1.0f};
    }

    result.scale = glm::vec3{sx, sy, sz};

    // Extract Euler angles matching R = Rz * Ry * Rx (column-major: rot[col][row]):
    //   rot[0][0] = cz*cy, rot[0][1] = sz*cy, rot[0][2] = -sy
    //   rot[1][2] = cy*sx, rot[2][2] = cy*cx
    const float sinY = std::clamp(-rot[0][2], -1.0f, 1.0f);
    const float ry = std::asin(sinY);

    float rx = 0.0f;
    float rz = 0.0f;
    constexpr float kGimbalThreshold = 0.999999f;
    if (std::abs(sinY) < kGimbalThreshold) {
        rx = std::atan2(rot[1][2], rot[2][2]);
        rz = std::atan2(rot[0][1], rot[0][0]);
    } else {
        // Gimbal lock (ry = +/-90 deg): absorb combined roll/yaw into rx with rz = 0.
        // At sy = +1: rot[1][0] = sin(rx - rz), rot[1][1] = cos(rx - rz).
        // At sy = -1: rot[1][0] = -sin(rx + rz), rot[1][1] = cos(rx + rz).
        rx = (sinY > 0.0f) ? std::atan2(rot[1][0], rot[1][1]) : std::atan2(-rot[1][0], rot[1][1]);
        rz = 0.0f;
    }

    result.rotationDeg = glm::vec3{rx, ry, rz} * kRadToDeg;
    return result;
}

} // namespace rs::core
