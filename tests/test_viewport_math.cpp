#include "gfx/gizmo_math.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <glm/gtc/quaternion.hpp>

using Catch::Approx;

namespace {

constexpr std::array<glm::vec3, 3> kWorldAxes = {{
    {1.0f, 0.0f, 0.0f},
    {0.0f, 1.0f, 0.0f},
    {0.0f, 0.0f, 1.0f},
}};

} // namespace

TEST_CASE("C6-024: computeAspectLockedPreviewDim preserves panoramic & narrow aspect ratios",
          "[gfx][viewport][audit]") {
    // 10:1 panoramic format at 0.25x scale inside 400x40 -> initial 100x10; scaling both up by
    // 16/10 = 1.6 produces 160x16 (exact 10:1 aspect ratio, both >= 16).
    const auto pano = rs::gfx::computeAspectLockedPreviewDim(400u, 40u, 10.0f, 0.25f, 960u, 16u);
    CHECK(pano.width == 160u);
    CHECK(pano.height == 16u);
    CHECK(static_cast<float>(pano.width) / static_cast<float>(pano.height) ==
          Approx(10.0f).margin(0.05f));

    // Extreme 50:1 panoramic capped at maxDim=480: scaling up must stop at width=480 instead of
    // independently inflating height to 16 (which would squash aspect to 30:1).
    const auto extremePano =
        rs::gfx::computeAspectLockedPreviewDim(1000u, 20u, 50.0f, 0.5f, 480u, 16u);
    CHECK(extremePano.width == 480u);
    CHECK(extremePano.height == 10u);

    // Tall 1:10 strip inside 40x400 at 0.25x scale -> 16x160.
    const auto tall = rs::gfx::computeAspectLockedPreviewDim(40u, 400u, 0.1f, 0.25f, 960u, 16u);
    CHECK(tall.width == 16u);
    CHECK(tall.height == 160u);
}

TEST_CASE(
    "C6-004 & C6-022: Single-object scale preserves small scales, negative signs & proportions",
    "[gfx][viewport][audit]") {
    const glm::quat ident{1.0f, 0.0f, 0.0f, 0.0f};

    // Small auto-scaled object (< 0.05) with factor = 1.0 stays completely unchanged.
    const glm::vec3 smallScale{0.02f, 0.015f, 0.03f};
    const glm::vec3 sNoOp =
        rs::gfx::applySingleObjectScale(smallScale, ident, glm::vec3{1.0f}, kWorldAxes, true);
    CHECK(sNoOp.x == Approx(0.02f));
    CHECK(sNoOp.y == Approx(0.015f));
    CHECK(sNoOp.z == Approx(0.03f));

    // Negative scales never flip sign (even when shrunk near kMinScale).
    const glm::vec3 negScale{-0.02f, -0.5f, -0.0005f};
    const glm::vec3 sNeg =
        rs::gfx::applySingleObjectScale(negScale, ident, glm::vec3{0.01f}, kWorldAxes, true);
    CHECK(sNeg.x < 0.0f);
    CHECK(sNeg.y < 0.0f);
    CHECK(sNeg.z == Approx(-rs::core::kMinScale));

    // Uniform center scale preserves exact non-uniform proportions.
    const glm::vec3 propScale{1.0f, 0.33f, 2.0f};
    const glm::vec3 sUniform =
        rs::gfx::applySingleObjectScale(propScale, ident, glm::vec3{1.5f}, kWorldAxes, true);
    CHECK(sUniform.x == Approx(1.5f));
    CHECK(sUniform.y == Approx(0.495f));
    CHECK(sUniform.z == Approx(3.0f));

    // World-space single-axis scale on a 90-deg Y-rotated object stretches its local Z (aligned
    // with world X) instead of local X.
    const glm::quat rotY90 = glm::angleAxis(90.0f * rs::core::kDegToRad, glm::vec3{0, 1, 0});
    const glm::vec3 worldXStretch = rs::gfx::applySingleObjectScale(
        glm::vec3{1.0f, 1.0f, 1.0f}, rotY90, glm::vec3{2.0f, 1.0f, 1.0f}, kWorldAxes, false);
    CHECK(worldXStretch.x == Approx(1.0f).margin(1e-4f));
    CHECK(worldXStretch.y == Approx(1.0f).margin(1e-4f));
    CHECK(worldXStretch.z == Approx(2.0f).margin(1e-4f));
}

TEST_CASE("C6-005: Multi-object non-uniform scale & rotate preserve rotations and negative scales",
          "[gfx][viewport][audit]") {
    rs::core::Transform member{};
    member.position = glm::vec3{2.0f, 1.0f, 0.0f};
    member.rotationDeg = glm::vec3{15.0f, 45.0f, -30.0f};
    member.scale = glm::vec3{1.0f, -2.0f, -0.5f};

    const glm::vec3 pivot{0.0f, 0.0f, 0.0f};

    // Non-uniform World X scale must not twist or shear the member's rotation, and must keep signs.
    const rs::core::Transform scaled =
        rs::gfx::applyMultiObjectScale(member, pivot, glm::vec3{3.0f, 1.0f, 1.0f}, kWorldAxes);
    CHECK(scaled.position.x == Approx(6.0f));
    CHECK(scaled.position.y == Approx(1.0f));
    CHECK(scaled.position.z == Approx(0.0f));
    CHECK(scaled.rotationDeg.x == Approx(member.rotationDeg.x));
    CHECK(scaled.rotationDeg.y == Approx(member.rotationDeg.y));
    CHECK(scaled.rotationDeg.z == Approx(member.rotationDeg.z));
    CHECK(scaled.scale.x > 0.0f);
    CHECK(scaled.scale.y < 0.0f);
    CHECK(scaled.scale.z < 0.0f);

    // Multi-object rotation must preserve negative Y/Z scales and kMinScale axes untouched.
    rs::core::Transform thinMember{};
    thinMember.position = glm::vec3{1.0f, 0.0f, 0.0f};
    thinMember.rotationDeg = glm::vec3{0.0f, 30.0f, 0.0f};
    thinMember.scale = glm::vec3{1.0f, -2.0f, -rs::core::kMinScale};

    const glm::quat q90 = glm::angleAxis(90.0f * rs::core::kDegToRad, glm::vec3{0, 1, 0});
    const rs::core::Transform rotated = rs::gfx::applyMultiObjectRotate(thinMember, pivot, q90);
    CHECK(rotated.position.x == Approx(0.0f).margin(1e-4f));
    CHECK(rotated.position.z == Approx(-1.0f).margin(1e-4f));
    CHECK(rotated.scale.x == Approx(1.0f));
    CHECK(rotated.scale.y == Approx(-2.0f));
    CHECK(rotated.scale.z == Approx(-rs::core::kMinScale));
    const glm::quat expectedQ =
        glm::angleAxis(120.0f * rs::core::kDegToRad, glm::vec3{0.0f, 1.0f, 0.0f});
    CHECK(std::abs(glm::dot(rotated.rotationQuat(), expectedQ)) == Approx(1.0f).margin(1e-5f));
}

TEST_CASE("C6-016: Render Camera rotation updates up vector for roll & preserves short focus dist",
          "[gfx][viewport][audit]") {
    rs::scene::Camera cam{};
    cam.position = glm::vec3{0.0f, 0.0f, 0.0f};
    cam.target = glm::vec3{0.0f, 0.0f, -0.1f}; // Short target distance (< 0.25)
    cam.up = glm::vec3{0.0f, 1.0f, 0.0f};

    const glm::vec3 startFwd = cam.forward();
    const glm::vec3 startUp = cam.orthoUp();
    const float startDist = glm::length(cam.target - cam.position);

    // Local Z roll by 90 degrees must roll cam.up onto -X (or +X) and keep exact distance 0.1.
    const glm::quat qRoll90 = glm::angleAxis(90.0f * rs::core::kDegToRad, startFwd);
    rs::gfx::applyRenderCameraRotate(cam, startFwd, startUp, startDist, qRoll90);
    CHECK(glm::length(cam.target - cam.position) == Approx(0.1f).margin(1e-5f));
    CHECK(std::abs(cam.up.x) == Approx(1.0f).margin(1e-4f));
    CHECK(std::abs(cam.up.y) == Approx(0.0f).margin(1e-4f));

    // Pitching 120 deg past zenith must keep up orthonormal and never flip 180 deg.
    const glm::quat qPitch120 = glm::angleAxis(120.0f * rs::core::kDegToRad, glm::vec3{1, 0, 0});
    rs::gfx::applyRenderCameraRotate(cam, startFwd, startUp, startDist, qPitch120);
    CHECK(glm::dot(cam.forward(), cam.up) == Approx(0.0f).margin(1e-4f));
    CHECK(cam.up.y < 0.0f); // Inverted smoothly past zenith instead of snapping upright!
}

TEST_CASE("C6-023 & C6-027: Aspect-aware framing & out-of-range zoom preservation",
          "[gfx][viewport][audit]") {
    // Narrow portrait pane (aspect 0.5) must pull further back than wide pane (aspect 2.0).
    const float distNarrow =
        rs::gfx::computeAspectAwareFrameDistance(2.0f, 45.0f, 0.5f, 0.16f, 200.0f);
    const float distWide =
        rs::gfx::computeAspectAwareFrameDistance(2.0f, 45.0f, 2.0f, 0.16f, 200.0f);
    CHECK(distNarrow > distWide * 1.5f);

    const float orthoNarrow = rs::gfx::computeAspectAwareOrthoHalfHeight(2.0f, 0.5f, 0.04f, 100.0f);
    const float orthoWide = rs::gfx::computeAspectAwareOrthoHalfHeight(2.0f, 2.0f, 0.04f, 100.0f);
    CHECK(orthoNarrow == Approx(orthoWide * 2.0f).margin(1e-4f));

    // Camera already at distance 350 (> maxDist 200): zooming OUT must not snap inward to 200!
    CHECK(rs::gfx::clampZoomDistancePreservingOutOfRange(350.0f, 1.1f, 0.08f, 200.0f) ==
          Approx(350.0f));
    // Zooming IN from 350 moves smoothly inward (350 * 0.9 = 315) without sudden jump to 200!
    CHECK(rs::gfx::clampZoomDistancePreservingOutOfRange(350.0f, 0.9f, 0.08f, 200.0f) ==
          Approx(315.0f));
}
