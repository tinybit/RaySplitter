#include "gfx/gizmo_math.hpp"

#include <algorithm>
#include <cmath>

namespace rs::gfx {

namespace {

[[nodiscard]] float clampComponentWithSign(float raw, float signRef) noexcept {
    const float sign = (signRef < 0.0f) ? -1.0f : 1.0f;
    if (!std::isfinite(raw)) {
        return sign * core::kMinScale;
    }
    const float mag = std::max(std::abs(raw), core::kMinScale);
    return sign * mag;
}

} // namespace

PreviewDimensions computeAspectLockedPreviewDim(uint32_t framePxW, uint32_t framePxH,
                                                float targetAspect, float scale, uint32_t maxDim,
                                                uint32_t minDim) noexcept {
    const uint32_t safeMax = std::max(1u, maxDim);
    const uint32_t safeMin = std::clamp(minDim, 1u, safeMax);
    const float safeAspect = (std::isfinite(targetAspect) && targetAspect > 0.0f)
                                 ? std::clamp(targetAspect, 1.0f / 64.0f, 64.0f)
                                 : 1.0f;
    const float safeScale =
        (std::isfinite(scale) && scale > 0.0f) ? std::clamp(scale, 0.01f, 4.0f) : 1.0f;

    const float availW = std::max(1.0f, static_cast<float>(std::max(1u, framePxW)) * safeScale);
    const float availH = std::max(1.0f, static_cast<float>(std::max(1u, framePxH)) * safeScale);

    float w = availW;
    float h = w / safeAspect;
    if (h > availH) {
        h = availH;
        w = h * safeAspect;
    }

    const float maxF = static_cast<float>(safeMax);
    const float minF = static_cast<float>(safeMin);

    // Uniformly scale down if either dimension exceeds maxDim.
    const float major = std::max(w, h);
    if (major > maxF) {
        const float k = maxF / major;
        w *= k;
        h *= k;
    }

    // Uniformly scale UP if the shorter dimension is below minDim, capped so the longer dimension
    // never exceeds maxDim (preserving aspect ratio on narrow/panoramic formats).
    const float minor = std::min(w, h);
    const float curMajor = std::max(w, h);
    if (minor < minF && minor > 1e-6f && curMajor > 1e-6f) {
        const float upFactor = std::min(minF / minor, maxF / curMajor);
        if (upFactor > 1.0f) {
            w *= upFactor;
            h *= upFactor;
        }
    }

    return PreviewDimensions{
        std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(w)), 1u, safeMax),
        std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(h)), 1u, safeMax),
    };
}

glm::vec3 quatToEulerDegXYZ(const glm::quat& q) noexcept {
    const float lenSq = glm::dot(q, q);
    const glm::quat unitQ =
        (std::isfinite(lenSq) && lenSq > 1e-12f) ? (q / std::sqrt(lenSq)) : glm::quat{1, 0, 0, 0};
    const glm::mat3 rot = glm::mat3_cast(unitQ);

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
        rx = (sinY > 0.0f) ? std::atan2(rot[1][0], rot[1][1]) : std::atan2(-rot[1][0], rot[1][1]);
        rz = 0.0f;
    }
    return glm::vec3{rx, ry, rz} * core::kRadToDeg;
}

glm::vec3 clampScalePreservingSign(const glm::vec3& rawScale,
                                   const glm::vec3& signReference) noexcept {
    return glm::vec3{
        clampComponentWithSign(rawScale.x, signReference.x),
        clampComponentWithSign(rawScale.y, signReference.y),
        clampComponentWithSign(rawScale.z, signReference.z),
    };
}

glm::vec3 applySingleObjectScale(const glm::vec3& startScale, const glm::quat& startQuat,
                                 const glm::vec3& factorAxes,
                                 const std::array<glm::vec3, 3>& dragAxes,
                                 bool localSpace) noexcept {
    const glm::vec3 safeFactor = glm::clamp(factorAxes, glm::vec3{0.01f}, glm::vec3{100.0f});
    const bool isUniform = (std::abs(safeFactor.x - safeFactor.y) < 1e-6f) &&
                           (std::abs(safeFactor.y - safeFactor.z) < 1e-6f);
    if (localSpace || isUniform) {
        return clampScalePreservingSign(startScale * safeFactor, startScale);
    }

    // Shear-free stretch projection of each object local axis under world/gizmo scaling tensor
    // S = B * diag(safeFactor) * B^T.
    const glm::mat3 basis{dragAxes[0], dragAxes[1], dragAxes[2]};
    const glm::mat3 basisT = glm::transpose(basis);
    const glm::mat3 objRot = glm::mat3_cast(glm::normalize(startQuat));

    glm::vec3 stretched{1.0f};
    for (int k = 0; k < 3; ++k) {
        const glm::vec3 inBasis = basisT * objRot[k];
        const glm::vec3 scaledInBasis = inBasis * safeFactor;
        const float axisStretch = glm::length(scaledInBasis);
        stretched[k] = startScale[k] * axisStretch;
    }
    return clampScalePreservingSign(stretched, startScale);
}

core::Transform applyMultiObjectScale(const core::Transform& startTransform, const glm::vec3& pivot,
                                      const glm::vec3& factorAxes,
                                      const std::array<glm::vec3, 3>& dragAxes) noexcept {
    const glm::vec3 safeFactor = glm::clamp(factorAxes, glm::vec3{0.01f}, glm::vec3{100.0f});
    const glm::mat3 basis{dragAxes[0], dragAxes[1], dragAxes[2]};
    const glm::mat3 basisT = glm::transpose(basis);

    core::Transform nextTf = startTransform;
    // Scale member offset around pivot cleanly along the gizmo basis axes.
    const glm::vec3 localOffset = basisT * (startTransform.position - pivot);
    nextTf.position = pivot + basis * (localOffset * safeFactor);

    // Keep rotation strictly unchanged (zero shear/twist) and project stretch onto local axes.
    nextTf.scale = applySingleObjectScale(startTransform.scale, startTransform.rotationQuat(),
                                          safeFactor, dragAxes, /*localSpace=*/false);
    return nextTf;
}

core::Transform applyMultiObjectRotate(const core::Transform& startTransform,
                                       const glm::vec3& pivot, const glm::quat& qDelta) noexcept {
    core::Transform nextTf = startTransform;
    nextTf.position = pivot + (qDelta * (startTransform.position - pivot));
    const glm::quat nextQ = glm::normalize(qDelta * startTransform.rotationQuat());
    nextTf.rotationDeg = quatToEulerDegXYZ(nextQ);
    // Preserve exact original scale (never route through fromMatrix()).
    nextTf.scale = startTransform.scale;
    return nextTf;
}

void applyRenderCameraRotate(scene::Camera& cam, const glm::vec3& startForward,
                             const glm::vec3& startUp, float startDist,
                             const glm::quat& qDelta) noexcept {
    const float safeDist = (std::isfinite(startDist) && startDist > 1e-5f) ? startDist : 1.0f;
    const glm::vec3 newFwd = glm::normalize(qDelta * startForward);
    glm::vec3 newUp = qDelta * startUp;
    // Orthonormalize `newUp` against `newFwd` so repeated pitch/roll stays numerically crisp.
    newUp -= newFwd * glm::dot(newUp, newFwd);
    const float upLen = glm::length(newUp);
    if (std::isfinite(upLen) && upLen > 1e-5f) {
        newUp /= upLen;
    } else {
        newUp = glm::vec3{0.0f, 1.0f, 0.0f};
    }

    cam.target = cam.position + newFwd * safeDist;
    cam.up = newUp;
}

float computeAspectAwareFrameDistance(float radius, float fovYDeg, float aspect, float minDist,
                                      float maxDist) noexcept {
    const float safeRadius = (std::isfinite(radius) && radius > 1e-4f) ? radius : 1.0f;
    const float safeAspect = (std::isfinite(aspect) && aspect > 0.05f) ? aspect : 1.0f;
    const float halfFovY = std::clamp(fovYDeg, 1.0f, 179.0f) * 0.5f * core::kDegToRad;
    const float halfFovX = std::atan(std::tan(halfFovY) * safeAspect);
    const float limitingHalfFov = std::min(halfFovY, halfFovX);
    const float sinHalf = std::max(std::sin(limitingHalfFov), 1e-3f);
    const float dist = (safeRadius / sinHalf) * 1.18f;
    return std::clamp(dist, minDist, maxDist);
}

float computeAspectAwareOrthoHalfHeight(float radius, float aspect, float minHalfH,
                                        float maxHalfH) noexcept {
    const float safeRadius = (std::isfinite(radius) && radius > 1e-4f) ? radius : 1.0f;
    const float safeAspect = (std::isfinite(aspect) && aspect > 0.05f) ? aspect : 1.0f;
    const float padRadius = safeRadius * 1.35f;
    // Vertical fit needs halfH >= padRadius; horizontal fit needs halfH * aspect >= padRadius.
    const float neededHalfH = std::max(padRadius, padRadius / safeAspect);
    return std::clamp(neededHalfH, minHalfH, maxHalfH);
}

float clampZoomDistancePreservingOutOfRange(float currentDist, float zoomFactor, float minDist,
                                            float maxDist) noexcept {
    if (!std::isfinite(currentDist) || !std::isfinite(zoomFactor) || zoomFactor <= 0.0f) {
        return std::clamp(currentDist, minDist, maxDist);
    }
    const float effectiveMax = std::max(maxDist, currentDist);
    const float effectiveMin = std::min(minDist, currentDist);
    const float candidate = currentDist * zoomFactor;
    if (!std::isfinite(candidate)) {
        return (zoomFactor > 1.0f) ? effectiveMax : effectiveMin;
    }
    return std::clamp(candidate, effectiveMin, effectiveMax);
}

} // namespace rs::gfx
