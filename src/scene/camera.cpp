#include "scene/camera.hpp"

#include <algorithm>
#include <cmath>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>

namespace rs::scene {

namespace {

[[nodiscard]] float safeAspectRatio(float aspect) noexcept {
    if (!std::isfinite(aspect) || aspect < core::kEpsilon) {
        return 1.0f;
    }
    return aspect;
}

[[nodiscard]] float safeFovYRad(float fovYDeg) noexcept {
    const float clamped = std::isfinite(fovYDeg) ? std::clamp(fovYDeg, 1.0f, 179.0f) : 45.0f;
    return clamped * core::kDegToRad;
}

[[nodiscard]] float safeOrthoHalfHeight(float orthoHalfHeight) noexcept {
    if (!std::isfinite(orthoHalfHeight) || orthoHalfHeight < core::kMinScale) {
        return core::kMinScale;
    }
    return orthoHalfHeight;
}

[[nodiscard]] std::pair<float, float> safePerspectiveClip(float nearPlane,
                                                          float farPlane) noexcept {
    const float safeNear = (std::isfinite(nearPlane) && nearPlane > 1e-4f) ? nearPlane : 1e-4f;
    const float safeFar =
        (std::isfinite(farPlane) && farPlane > safeNear + 1e-3f) ? farPlane : (safeNear + 100.0f);
    return {safeNear, safeFar};
}

[[nodiscard]] std::pair<float, float> safeOrthoClip(float orthoNear, float orthoFar) noexcept {
    const float safeNear = std::isfinite(orthoNear) ? orthoNear : -500.0f;
    float safeFar = std::isfinite(orthoFar) ? orthoFar : 500.0f;
    if (std::abs(safeFar - safeNear) < 1e-3f) {
        safeFar = safeNear + 1000.0f;
    }
    return {safeNear, safeFar};
}

} // namespace

glm::vec3 Camera::forward() const noexcept {
    const glm::vec3 delta = target - position;
    const float lenSq = glm::dot(delta, delta);
    if (lenSq < core::kEpsilon * core::kEpsilon) {
        return glm::vec3{0.0f, 0.0f, -1.0f};
    }
    return delta / std::sqrt(lenSq);
}

glm::vec3 Camera::right() const noexcept {
    const glm::vec3 f = forward();
    glm::vec3 upHint = up;
    const float upLenSq = glm::dot(upHint, upHint);
    if (upLenSq < core::kEpsilon * core::kEpsilon) {
        upHint = glm::vec3{0.0f, 1.0f, 0.0f};
    } else {
        upHint /= std::sqrt(upLenSq);
    }

    glm::vec3 r = glm::cross(f, upHint);
    float rLenSq = glm::dot(r, r);
    if (rLenSq < core::kEpsilon * core::kEpsilon) {
        // Forward is nearly collinear with `up`; fall back to -Z (Top-view convention) or +X.
        const glm::vec3 fallbackUp =
            (std::abs(f.z) < 0.9f) ? glm::vec3{0.0f, 0.0f, -1.0f} : glm::vec3{1.0f, 0.0f, 0.0f};
        r = glm::cross(f, fallbackUp);
        rLenSq = glm::dot(r, r);
    }
    return r / std::sqrt(rLenSq);
}

glm::vec3 Camera::orthoUp() const noexcept {
    return glm::normalize(glm::cross(right(), forward()));
}

glm::mat4 Camera::viewMatrix() const noexcept {
    // Using guarded basis vectors prevents NaN when position == target or forward || up,
    // while remaining algebraically identical to lookAtRH(position, target, up) otherwise.
    return glm::lookAtRH(position, position + forward(), orthoUp());
}

glm::mat4 Camera::projectionMatrixGL(float aspect) const noexcept {
    const float safeAspect = safeAspectRatio(aspect);
    if (projection == ProjectionType::Perspective) {
        const auto [safeNear, safeFar] = safePerspectiveClip(nearPlane, farPlane);
        return glm::perspectiveRH_NO(safeFovYRad(fovYDeg), safeAspect, safeNear, safeFar);
    }
    const float halfH = safeOrthoHalfHeight(orthoHalfHeight);
    const float halfW = halfH * safeAspect;
    const auto [safeNear, safeFar] = safeOrthoClip(orthoNear, orthoFar);
    return glm::orthoRH_NO(-halfW, halfW, -halfH, halfH, safeNear, safeFar);
}

glm::mat4 Camera::projectionMatrixZO(float aspect) const noexcept {
    const float safeAspect = safeAspectRatio(aspect);
    if (projection == ProjectionType::Perspective) {
        const auto [safeNear, safeFar] = safePerspectiveClip(nearPlane, farPlane);
        return glm::perspectiveRH_ZO(safeFovYRad(fovYDeg), safeAspect, safeNear, safeFar);
    }
    const float halfH = safeOrthoHalfHeight(orthoHalfHeight);
    const float halfW = halfH * safeAspect;
    const auto [safeNear, safeFar] = safeOrthoClip(orthoNear, orthoFar);
    return glm::orthoRH_ZO(-halfW, halfW, -halfH, halfH, safeNear, safeFar);
}

core::Ray Camera::screenPointToRay(glm::vec2 uv01, float aspect) const noexcept {
    const float safeAspect = safeAspectRatio(aspect);
    const glm::vec3 f = forward();
    const glm::vec3 r = right();
    const glm::vec3 u = orthoUp();

    // Map top-left screen UV [0, 1]^2 to NDC [-1, +1]^2 (+X right, +Y up).
    const float ndcX = 2.0f * uv01.x - 1.0f;
    const float ndcY = 1.0f - 2.0f * uv01.y;

    core::Ray ray;
    if (projection == ProjectionType::Perspective) {
        const float halfHeightAt1 = std::tan(0.5f * safeFovYRad(fovYDeg));
        const float halfWidthAt1 = halfHeightAt1 * safeAspect;
        ray.origin = position;
        ray.dir = glm::normalize(f + (ndcX * halfWidthAt1) * r + (ndcY * halfHeightAt1) * u);
    } else {
        const float halfH = safeOrthoHalfHeight(orthoHalfHeight);
        const float halfW = halfH * safeAspect;
        // Start on the orthographic near plane (position + forward * orthoNear), matching
        // inverse(ortho * view) at z_ndc = -1 so every object in [orthoNear, orthoFar]
        // — including objects behind `position` when orthoNear < 0 — is hit with t > 0.
        ray.origin = position + f * orthoNear + (ndcX * halfW) * r + (ndcY * halfH) * u;
        ray.dir = f;
    }
    return ray;
}

std::array<glm::vec3, 8> Camera::frustumCornersWorld(float aspect, float visualNear,
                                                     float visualFar) const noexcept {
    const float safeAspect = safeAspectRatio(aspect);
    const glm::vec3 f = forward();
    const glm::vec3 r = right();
    const glm::vec3 u = orthoUp();

    float nearHalfH = 0.0f;
    float nearHalfW = 0.0f;
    float farHalfH = 0.0f;
    float farHalfW = 0.0f;

    if (projection == ProjectionType::Perspective) {
        const float tanHalfFov = std::tan(0.5f * safeFovYRad(fovYDeg));
        nearHalfH = visualNear * tanHalfFov;
        nearHalfW = nearHalfH * safeAspect;
        farHalfH = visualFar * tanHalfFov;
        farHalfW = farHalfH * safeAspect;
    } else {
        nearHalfH = safeOrthoHalfHeight(orthoHalfHeight);
        nearHalfW = nearHalfH * safeAspect;
        farHalfH = nearHalfH;
        farHalfW = nearHalfW;
    }

    const glm::vec3 nearCenter = position + f * visualNear;
    const glm::vec3 farCenter = position + f * visualFar;

    return {
        // Near plane: BL, BR, TR, TL
        nearCenter - r * nearHalfW - u * nearHalfH,
        nearCenter + r * nearHalfW - u * nearHalfH,
        nearCenter + r * nearHalfW + u * nearHalfH,
        nearCenter - r * nearHalfW + u * nearHalfH,
        // Far plane: BL, BR, TR, TL
        farCenter - r * farHalfW - u * farHalfH,
        farCenter + r * farHalfW - u * farHalfH,
        farCenter + r * farHalfW + u * farHalfH,
        farCenter - r * farHalfW + u * farHalfH,
    };
}

void Camera::zoomOrthographicAt(float zoomFactor, glm::vec2 uv01, float aspect, float minHalfHeight,
                                float maxHalfHeight) noexcept {
    if (!std::isfinite(zoomFactor) || zoomFactor <= 0.0f) {
        return;
    }

    const float safeMin = std::max(minHalfHeight, core::kMinScale);
    const float safeMax = std::max(maxHalfHeight, safeMin);
    const float oldHalfH = std::clamp(safeOrthoHalfHeight(orthoHalfHeight), safeMin, safeMax);
    const float newHalfH = std::clamp(oldHalfH * zoomFactor, safeMin, safeMax);
    const float deltaHalfH = oldHalfH - newHalfH;
    orthoHalfHeight = newHalfH;

    if (std::abs(deltaHalfH) < 1e-7f) {
        return;
    }

    const float safeAspect = safeAspectRatio(aspect);
    const float clampedU = std::clamp(uv01.x, 0.0f, 1.0f);
    const float clampedV = std::clamp(uv01.y, 0.0f, 1.0f);
    const float ndcX = 2.0f * clampedU - 1.0f;
    const float ndcY = 1.0f - 2.0f * clampedV;

    // Shift camera in the view plane so the world point under `uv01` remains anchored:
    // P_before - P_after = (oldHalfH - newHalfH) * (ndcX * aspect * right + ndcY * orthoUp).
    const glm::vec3 shift =
        (ndcX * deltaHalfH * safeAspect) * right() + (ndcY * deltaHalfH) * orthoUp();
    position += shift;
    target += shift;
}

} // namespace rs::scene
