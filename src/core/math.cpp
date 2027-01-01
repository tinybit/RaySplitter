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
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
        return;
    }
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
    return 0.5f * min + 0.5f * max;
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
    const double dx = static_cast<double>(max.x) - static_cast<double>(min.x);
    const double dy = static_cast<double>(max.y) - static_cast<double>(min.y);
    const double dz = static_cast<double>(max.z) - static_cast<double>(min.z);
    const double area = 2.0 * (dx * dy + dy * dz + dz * dx);
    if (!std::isfinite(area) || area <= 0.0) {
        return 0.0f;
    }
    return static_cast<float>(
        std::min<double>(area, static_cast<double>(std::numeric_limits<float>::max())));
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
    const auto finiteOrZero = [](float v) noexcept { return std::isfinite(v) ? v : 0.0f; };
    const glm::vec3 rad = glm::vec3{finiteOrZero(rotationDeg.x), finiteOrZero(rotationDeg.y),
                                    finiteOrZero(rotationDeg.z)} *
                          kDegToRad;
    const glm::quat qx = glm::angleAxis(rad.x, glm::vec3{1.0f, 0.0f, 0.0f});
    const glm::quat qy = glm::angleAxis(rad.y, glm::vec3{0.0f, 1.0f, 0.0f});
    const glm::quat qz = glm::angleAxis(rad.z, glm::vec3{0.0f, 0.0f, 1.0f});
    return glm::normalize(qz * qy * qx);
}

glm::mat4 Transform::modelMatrix() const noexcept {
    const auto finiteOrZero = [](float v) noexcept { return std::isfinite(v) ? v : 0.0f; };
    const glm::vec3 safePos{finiteOrZero(position.x), finiteOrZero(position.y),
                            finiteOrZero(position.z)};
    const glm::mat4 t = glm::translate(glm::mat4{1.0f}, safePos);
    const glm::mat4 r = glm::mat4_cast(rotationQuat());
    const glm::mat4 s = glm::scale(glm::mat4{1.0f}, safeScale());
    return t * r * s;
}

glm::mat4 Transform::invModelMatrix() const noexcept {
    // Analytic inverse of M = T * R * S is S^-1 * R^T * T^-1, avoiding cubic determinant overflow
    // on extreme scales (e.g. |s| >= 1e13) while being faster and more accurate than glm::inverse.
    const auto finiteOrZero = [](float v) noexcept { return std::isfinite(v) ? v : 0.0f; };
    const glm::vec3 safePos{finiteOrZero(position.x), finiteOrZero(position.y),
                            finiteOrZero(position.z)};
    const glm::vec3 s = safeScale();
    const glm::vec3 invS{1.0f / s.x, 1.0f / s.y, 1.0f / s.z};
    const glm::mat3 rT = glm::transpose(glm::mat3_cast(rotationQuat()));

    glm::mat4 inv{1.0f};
    // Row i of (S^-1 * R^T) is invS[i] * row i of R^T.
    for (int col = 0; col < 3; ++col) {
        inv[col][0] = rT[col][0] * invS.x;
        inv[col][1] = rT[col][1] * invS.y;
        inv[col][2] = rT[col][2] * invS.z;
    }
    const glm::vec3 invT = -(rT * safePos) * invS;
    inv[3][0] = invT.x;
    inv[3][1] = invT.y;
    inv[3][2] = invT.z;
    return inv;
}

glm::mat3 Transform::normalMatrix() const noexcept {
    // Analytic inverse-transpose of (R * S) is R * S^-1 — zero determinant overflow or inversion.
    const glm::vec3 s = safeScale();
    const glm::mat3 r = glm::mat3_cast(rotationQuat());
    return glm::mat3{
        r[0] * (1.0f / s.x),
        r[1] * (1.0f / s.y),
        r[2] * (1.0f / s.z),
    };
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

    // Threshold strictly below kMinScale so axes clamped at kMinScale (1e-4) never lose
    // orientation.
    constexpr float kBasisValidEps = 1e-7f;
    const bool c0Valid = std::isfinite(sx) && sx >= kBasisValidEps;
    const bool c1Valid = std::isfinite(sy) && sy >= kBasisValidEps;
    const bool c2Valid = std::isfinite(sz) && sz >= kBasisValidEps;

    glm::vec3 r0 = c0Valid ? (c0 / sx) : glm::vec3{1.0f, 0.0f, 0.0f};
    glm::vec3 r1 = c1Valid ? (c1 / sy) : glm::vec3{0.0f, 1.0f, 0.0f};
    glm::vec3 r2 = c2Valid ? (c2 / sz) : glm::vec3{0.0f, 0.0f, 1.0f};

    sx = std::isfinite(sx) ? std::max(sx, kMinScale) : kMinScale;
    sy = std::isfinite(sy) ? std::max(sy, kMinScale) : kMinScale;
    sz = std::isfinite(sz) ? std::max(sz, kMinScale) : kMinScale;

    // Reconstruct any single collapsed axis via cross product of the two valid axes.
    if (!c2Valid && c0Valid && c1Valid) {
        const glm::vec3 cross01 = glm::cross(r0, r1);
        const float len = glm::length(cross01);
        if (len >= kEpsilon) {
            r2 = cross01 / len;
        }
    } else if (!c0Valid && c1Valid && c2Valid) {
        const glm::vec3 cross12 = glm::cross(r1, r2);
        const float len = glm::length(cross12);
        if (len >= kEpsilon) {
            r0 = cross12 / len;
        }
    } else if (!c1Valid && c0Valid && c2Valid) {
        const glm::vec3 cross20 = glm::cross(r2, r0);
        const float len = glm::length(cross20);
        if (len >= kEpsilon) {
            r1 = cross20 / len;
        }
    }

    // Absorb negative-determinant reflection into X scale before orthonormalization.
    if (glm::determinant(glm::mat3{r0, r1, r2}) < 0.0f) {
        sx = -sx;
        r0 = -r0;
    }

    // Modified Gram-Schmidt orthonormalization projects sheared bases cleanly onto SO(3) while
    // keeping pure TRS rotation matrices exact to float32 precision.
    glm::mat3 rot{1.0f};
    const float len0 = glm::length(r0);
    if (len0 >= kEpsilon) {
        const glm::vec3 u0 = r0 / len0;
        glm::vec3 v1 = r1 - u0 * glm::dot(u0, r1);
        float len1 = glm::length(v1);
        if (len1 >= kEpsilon) {
            const glm::vec3 u1 = v1 / len1;
            const glm::vec3 u2 = glm::cross(u0, u1);
            const float len2 = glm::length(u2);
            if (len2 >= kEpsilon) {
                rot = glm::mat3{u0, u1, u2 / len2};
            }
        } else {
            // r0 and r1 were collinear; try reconstructing from (u0, r2).
            glm::vec3 v2 = r2 - u0 * glm::dot(u0, r2);
            const float len2 = glm::length(v2);
            if (len2 >= kEpsilon) {
                const glm::vec3 u2 = v2 / len2;
                const glm::vec3 u1 = glm::cross(u2, u0);
                rot = glm::mat3{u0, u1, u2};
            }
        }
    }

    result.scale = glm::vec3{sx, sy, sz};

    // Extract Euler angles matching R = Rz * Ry * Rx (column-major: rot[col][row]):
    //   rot[0][0] = cz*cy, rot[0][1] = sz*cy, rot[0][2] = -sy
    //   rot[1][2] = cy*sx, rot[2][2] = cy*cx
    const float sinY = std::clamp(-rot[0][2], -1.0f, 1.0f);
    const float ry = std::asin(sinY);

    float rx = 0.0f;
    float rz = 0.0f;
    constexpr float kGimbalThreshold = 0.9999999f;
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
