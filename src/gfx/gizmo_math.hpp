#pragma once

#include "core/math.hpp"
#include "scene/camera.hpp"

#include <array>
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

namespace rs::gfx {

struct PreviewDimensions {
    uint32_t width = 16u;
    uint32_t height = 16u;
};

/// Computes aspect-locked preview pixel dimensions fitting inside `[framePxW * scale, framePxH *
/// scale]`, clamped uniformly to `[minDim, maxDim]` so narrow or panoramic aspect ratios never
/// distort when hitting either bound.
[[nodiscard]] PreviewDimensions computeAspectLockedPreviewDim(uint32_t framePxW, uint32_t framePxH,
                                                              float targetAspect, float scale,
                                                              uint32_t maxDim,
                                                              uint32_t minDim = 16u) noexcept;

/// Extracts exact XYZ Euler angles (degrees, R = Rz * Ry * Rx) from a unit quaternion without
/// routing through a TRS matrix (never alters scale or loses orientation at small scales).
[[nodiscard]] glm::vec3 quatToEulerDegXYZ(const glm::quat& q) noexcept;

/// Preserves exact sign of each scale component while keeping |s| >= core::kMinScale.
[[nodiscard]] glm::vec3 clampScalePreservingSign(const glm::vec3& rawScale,
                                                 const glm::vec3& signReference) noexcept;

/// Applies a relative scale factor vector along `dragAxes` to a single object without shearing or
/// flipping negative scales. In local space (`localSpace == true`), `factorAxes` directly
/// multiplies `startScale`; in world space, each object local axis receives the exact projected
/// stretch along the world-basis scaling tensor `B * diag(factorAxes) * B^T`.
[[nodiscard]] glm::vec3 applySingleObjectScale(const glm::vec3& startScale,
                                               const glm::quat& startQuat,
                                               const glm::vec3& factorAxes,
                                               const std::array<glm::vec3, 3>& dragAxes,
                                               bool localSpace) noexcept;

/// Applies shear-free multi-object scaling around `pivot` along orthonormal `dragAxes`, preserving
/// each member's rotation and scale signs without `Transform::fromMatrix()` shear/twist.
[[nodiscard]] core::Transform
applyMultiObjectScale(const core::Transform& startTransform, const glm::vec3& pivot,
                      const glm::vec3& factorAxes,
                      const std::array<glm::vec3, 3>& dragAxes) noexcept;

/// Applies multi-object rotation around `pivot` directly in TRS space, preserving each member's
/// exact scale (including negative Y/Z scales and `kMinScale` axes).
[[nodiscard]] core::Transform applyMultiObjectRotate(const core::Transform& startTransform,
                                                     const glm::vec3& pivot,
                                                     const glm::quat& qDelta) noexcept;

/// Rotates a Render Camera by `qDelta`, updating BOTH `target` (preserving original `startDist`)
/// and `up` so Local Z roll works and pitching past +/-90 deg never flips 180 deg.
void applyRenderCameraRotate(scene::Camera& cam, const glm::vec3& startForward,
                             const glm::vec3& startUp, float startDist,
                             const glm::quat& qDelta) noexcept;

/// Computes aspect-aware perspective framing distance so a bounding sphere of `radius` fits
/// comfortably both vertically and horizontally in a pane with `aspect`.
[[nodiscard]] float computeAspectAwareFrameDistance(float radius, float fovYDeg, float aspect,
                                                    float minDist, float maxDist) noexcept;

/// Computes aspect-aware orthographic half-height so a bounding sphere of `radius` fits both
/// vertically and horizontally in a pane with `aspect`.
[[nodiscard]] float computeAspectAwareOrthoHalfHeight(float radius, float aspect, float minHalfH,
                                                      float maxHalfH) noexcept;

/// Applies a zoom multiplier to `currentDist` within `[minDist, maxDist]` without snapping an
/// already-out-of-range camera backwards when zooming further in that direction.
[[nodiscard]] float clampZoomDistancePreservingOutOfRange(float currentDist, float zoomFactor,
                                                          float minDist, float maxDist) noexcept;

} // namespace rs::gfx
