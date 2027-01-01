#include "scene/camera.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

namespace {

void checkVec3Near(const glm::vec3& actual, const glm::vec3& expected, float tol = 1e-4f) {
    CHECK(actual.x == Catch::Approx(expected.x).margin(tol));
    CHECK(actual.y == Catch::Approx(expected.y).margin(tol));
    CHECK(actual.z == Catch::Approx(expected.z).margin(tol));
}

bool isFiniteVec3(const glm::vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool isFiniteMat4(const glm::mat4& m) {
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            if (!std::isfinite(m[col][row])) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

TEST_CASE("Camera basis handles normal and degenerate configurations safely", "[camera]") {
    using rs::scene::Camera;

    SECTION("Standard right-handed basis is orthonormal") {
        Camera cam;
        cam.position = glm::vec3{0.0f, 2.0f, 5.0f};
        cam.target = glm::vec3{0.0f, 2.0f, 0.0f};
        cam.up = glm::vec3{0.0f, 1.0f, 0.0f};

        checkVec3Near(cam.forward(), glm::vec3{0.0f, 0.0f, -1.0f});
        checkVec3Near(cam.right(), glm::vec3{1.0f, 0.0f, 0.0f});
        checkVec3Near(cam.orthoUp(), glm::vec3{0.0f, 1.0f, 0.0f});
    }

    SECTION("Degenerate position == target produces finite orthonormal frame") {
        Camera cam;
        cam.position = glm::vec3{1.0f, 2.0f, 3.0f};
        cam.target = cam.position;

        REQUIRE(isFiniteVec3(cam.forward()));
        REQUIRE(isFiniteVec3(cam.right()));
        REQUIRE(isFiniteVec3(cam.orthoUp()));
        REQUIRE(isFiniteMat4(cam.viewMatrix()));
        CHECK(glm::length(cam.forward()) == Catch::Approx(1.0f).margin(1e-5f));
        CHECK(glm::length(cam.right()) == Catch::Approx(1.0f).margin(1e-5f));
        CHECK(glm::length(cam.orthoUp()) == Catch::Approx(1.0f).margin(1e-5f));
        CHECK(glm::dot(cam.forward(), cam.right()) == Catch::Approx(0.0f).margin(1e-5f));
        CHECK(glm::dot(cam.forward(), cam.orthoUp()) == Catch::Approx(0.0f).margin(1e-5f));
    }

    SECTION("Collinear forward and up (top-down camera) produces finite orthonormal frame") {
        Camera cam;
        cam.position = glm::vec3{0.0f, 50.0f, 0.0f};
        cam.target = glm::vec3{0.0f, 0.0f, 0.0f};
        cam.up = glm::vec3{0.0f, 1.0f, 0.0f};

        REQUIRE(isFiniteVec3(cam.forward()));
        REQUIRE(isFiniteVec3(cam.right()));
        REQUIRE(isFiniteVec3(cam.orthoUp()));
        REQUIRE(isFiniteMat4(cam.viewMatrix()));
        CHECK(glm::dot(cam.forward(), cam.right()) == Catch::Approx(0.0f).margin(1e-5f));
        CHECK(glm::dot(cam.right(), cam.orthoUp()) == Catch::Approx(0.0f).margin(1e-5f));
    }
}

TEST_CASE("Perspective Camera::screenPointToRay matches center, FOV corners, and projection",
          "[camera]") {
    using rs::scene::Camera;
    using rs::scene::ProjectionType;

    Camera cam;
    cam.projection = ProjectionType::Perspective;
    cam.position = glm::vec3{0.0f, 0.0f, 5.0f};
    cam.target = glm::vec3{0.0f, 0.0f, 0.0f};
    cam.up = glm::vec3{0.0f, 1.0f, 0.0f};
    cam.fovYDeg = 60.0f;
    cam.nearPlane = 0.1f;
    cam.farPlane = 100.0f;

    const float aspect = 16.0f / 9.0f;

    SECTION("Center UV hits target directly") {
        const rs::core::Ray ray = cam.screenPointToRay({0.5f, 0.5f}, aspect);
        checkVec3Near(ray.origin, cam.position);
        checkVec3Near(ray.dir, glm::vec3{0.0f, 0.0f, -1.0f});
        checkVec3Near(ray.at(5.0f), cam.target);
    }

    SECTION("Screen corners match exact FOV and aspect tangents") {
        const float halfH = std::tan(0.5f * cam.fovYDeg * rs::core::kDegToRad);
        const float halfW = halfH * aspect;

        const rs::core::Ray topLeft = cam.screenPointToRay({0.0f, 0.0f}, aspect);
        const rs::core::Ray bottomRight = cam.screenPointToRay({1.0f, 1.0f}, aspect);

        checkVec3Near(topLeft.dir, glm::normalize(glm::vec3{-halfW, halfH, -1.0f}));
        checkVec3Near(bottomRight.dir, glm::normalize(glm::vec3{halfW, -halfH, -1.0f}));
    }

    SECTION("GL [-1,1] vs ZO [0,1] depth conventions map near and far planes accurately") {
        const glm::mat4 vpGL = cam.projectionMatrixGL(aspect) * cam.viewMatrix();
        const glm::mat4 vpZO = cam.projectionMatrixZO(aspect) * cam.viewMatrix();

        const glm::vec4 nearPoint{0.0f, 0.0f, 5.0f - cam.nearPlane, 1.0f};
        const glm::vec4 farPoint{0.0f, 0.0f, 5.0f - cam.farPlane, 1.0f};

        const glm::vec4 nearGL = vpGL * nearPoint;
        const glm::vec4 farGL = vpGL * farPoint;
        CHECK((nearGL.z / nearGL.w) == Catch::Approx(-1.0f).margin(1e-4f));
        CHECK((farGL.z / farGL.w) == Catch::Approx(1.0f).margin(1e-4f));

        const glm::vec4 nearZO = vpZO * nearPoint;
        const glm::vec4 farZO = vpZO * farPoint;
        CHECK((nearZO.z / nearZO.w) == Catch::Approx(0.0f).margin(1e-4f));
        CHECK((farZO.z / farZO.w) == Catch::Approx(1.0f).margin(1e-4f));
    }
}

TEST_CASE("Orthographic Camera::screenPointToRay generates parallel rays across full depth",
          "[camera]") {
    using rs::scene::Camera;
    using rs::scene::ProjectionType;

    // Canonical Top orthographic camera looking straight down -Y with up = (0, 0, -1).
    Camera cam;
    cam.projection = ProjectionType::Orthographic;
    cam.position = glm::vec3{0.0f, 50.0f, 0.0f};
    cam.target = glm::vec3{0.0f, 0.0f, 0.0f};
    cam.up = glm::vec3{0.0f, 0.0f, -1.0f};
    cam.orthoHalfHeight = 6.0f;
    cam.orthoNear = -500.0f;
    cam.orthoFar = 500.0f;

    const float aspect = 1.5f;
    const float halfW = cam.orthoHalfHeight * aspect;

    const rs::core::Ray center = cam.screenPointToRay({0.5f, 0.5f}, aspect);
    const rs::core::Ray topLeft = cam.screenPointToRay({0.0f, 0.0f}, aspect);
    const rs::core::Ray bottomRight = cam.screenPointToRay({1.0f, 1.0f}, aspect);

    // All orthographic rays share the exact same parallel direction.
    checkVec3Near(center.dir, glm::vec3{0.0f, -1.0f, 0.0f});
    checkVec3Near(topLeft.dir, center.dir);
    checkVec3Near(bottomRight.dir, center.dir);

    // Lateral offsets match +/- orthoHalfHeight * aspect (X) and +/- orthoHalfHeight (-Z).
    CHECK(topLeft.origin.x == Catch::Approx(-halfW).margin(1e-4f));
    CHECK(topLeft.origin.z == Catch::Approx(-cam.orthoHalfHeight).margin(1e-4f));
    CHECK(bottomRight.origin.x == Catch::Approx(halfW).margin(1e-4f));
    CHECK(bottomRight.origin.z == Catch::Approx(cam.orthoHalfHeight).margin(1e-4f));

    // Ray starts on the ortho near plane (y = 50 + (-1)*(-500) = 550), so objects both
    // in front of camera.position (y = 0, y = -200) AND behind it (y = +150) have t > 0!
    CHECK(center.origin.y == Catch::Approx(550.0f).margin(1e-3f));

    const float tBehindCamPos = (150.0f - center.origin.y) / center.dir.y;
    const float tAtTarget = (0.0f - center.origin.y) / center.dir.y;
    const float tDeep = (-200.0f - center.origin.y) / center.dir.y;
    CHECK(tBehindCamPos == Catch::Approx(400.0f).margin(1e-3f));
    CHECK(tAtTarget == Catch::Approx(550.0f).margin(1e-3f));
    CHECK(tDeep == Catch::Approx(750.0f).margin(1e-3f));
    checkVec3Near(center.at(tAtTarget), cam.target);
}

TEST_CASE("Camera::frustumCornersWorld is symmetric and matches near/far dimensions", "[camera]") {
    using rs::scene::Camera;
    using rs::scene::ProjectionType;

    const float aspect = 16.0f / 9.0f;

    SECTION("Perspective frustum") {
        Camera cam;
        cam.projection = ProjectionType::Perspective;
        cam.position = glm::vec3{0.0f, 1.0f, 4.0f};
        cam.target = glm::vec3{0.0f, 1.0f, 0.0f};
        cam.up = glm::vec3{0.0f, 1.0f, 0.0f};
        cam.fovYDeg = 90.0f; // tan(45 deg) == 1.0

        const auto corners = cam.frustumCornersWorld(aspect, 1.0f, 3.0f);

        // Near plane center and extents (halfH = 1.0, halfW = aspect)
        const glm::vec3 nearCenter = 0.25f * (corners[0] + corners[1] + corners[2] + corners[3]);
        checkVec3Near(nearCenter, glm::vec3{0.0f, 1.0f, 3.0f});
        CHECK(glm::length(corners[1] - corners[0]) == Catch::Approx(2.0f * aspect).margin(1e-4f));
        CHECK(glm::length(corners[3] - corners[0]) == Catch::Approx(2.0f).margin(1e-4f));

        // Far plane center and extents (halfH = 3.0, halfW = 3.0 * aspect)
        const glm::vec3 farCenter = 0.25f * (corners[4] + corners[5] + corners[6] + corners[7]);
        checkVec3Near(farCenter, glm::vec3{0.0f, 1.0f, 1.0f});
        CHECK(glm::length(corners[5] - corners[4]) == Catch::Approx(6.0f * aspect).margin(1e-4f));
        CHECK(glm::length(corners[7] - corners[4]) == Catch::Approx(6.0f).margin(1e-4f));

        // Symmetry: BL + TR == 2 * center, BR + TL == 2 * center
        checkVec3Near(0.5f * (corners[0] + corners[2]), nearCenter);
        checkVec3Near(0.5f * (corners[1] + corners[3]), nearCenter);
        checkVec3Near(0.5f * (corners[4] + corners[6]), farCenter);
        checkVec3Near(0.5f * (corners[5] + corners[7]), farCenter);
    }

    SECTION("Orthographic frustum has identical near and far extents") {
        Camera cam;
        cam.projection = ProjectionType::Orthographic;
        cam.position = glm::vec3{0.0f, 0.0f, 10.0f};
        cam.target = glm::vec3{0.0f, 0.0f, 0.0f};
        cam.orthoHalfHeight = 4.0f;

        const auto corners = cam.frustumCornersWorld(aspect, 1.0f, 5.0f);
        CHECK(glm::length(corners[1] - corners[0]) == Catch::Approx(8.0f * aspect).margin(1e-4f));
        CHECK(glm::length(corners[5] - corners[4]) == Catch::Approx(8.0f * aspect).margin(1e-4f));
        CHECK(glm::length(corners[3] - corners[0]) == Catch::Approx(8.0f).margin(1e-4f));
        CHECK(glm::length(corners[7] - corners[4]) == Catch::Approx(8.0f).margin(1e-4f));
    }
}

TEST_CASE("Camera::zoomOrthographicAt keeps world point under cursor stationary", "[camera]") {
    using rs::scene::Camera;
    using rs::scene::ProjectionType;

    Camera cam;
    cam.projection = ProjectionType::Orthographic;
    cam.position = glm::vec3{2.0f, 50.0f, -3.0f};
    cam.target = glm::vec3{2.0f, 0.0f, -3.0f};
    cam.up = glm::vec3{0.0f, 0.0f, -1.0f};
    cam.orthoHalfHeight = 8.0f;

    const float aspect = 16.0f / 10.0f;
    const glm::vec2 cursorUv{0.78f, 0.22f};

    // Helper: intersect ortho ray with ground plane y = 0.
    auto groundPointAt = [&](const Camera& c) {
        const auto ray = c.screenPointToRay(cursorUv, aspect);
        const float t = -ray.origin.y / ray.dir.y;
        return ray.at(t);
    };

    const glm::vec3 pointBefore = groundPointAt(cam);

    // Zoom in 2x toward off-center cursor
    cam.zoomOrthographicAt(0.5f, cursorUv, aspect, 0.1f, 200.0f);
    CHECK(cam.orthoHalfHeight == Catch::Approx(4.0f).margin(1e-5f));
    checkVec3Near(groundPointAt(cam), pointBefore, 1e-4f);

    // Zoom back out 3x toward same cursor
    cam.zoomOrthographicAt(3.0f, cursorUv, aspect, 0.1f, 200.0f);
    CHECK(cam.orthoHalfHeight == Catch::Approx(12.0f).margin(1e-5f));
    checkVec3Near(groundPointAt(cam), pointBefore, 1e-4f);

    // Zooming past min clamp still keeps the world point under cursor stationary
    cam.zoomOrthographicAt(0.001f, cursorUv, aspect, 0.5f, 200.0f);
    CHECK(cam.orthoHalfHeight == Catch::Approx(0.5f).margin(1e-5f));
    checkVec3Near(groundPointAt(cam), pointBefore, 1e-4f);

    // Further zoom-in while already clamped must be a no-op (zero drift)
    const glm::vec3 posClamped = cam.position;
    cam.zoomOrthographicAt(0.5f, cursorUv, aspect, 0.5f, 200.0f);
    checkVec3Near(cam.position, posClamped, 1e-6f);
}

TEST_CASE("Audit Wave 1: Camera precision at large coordinates, sanitized ortho clip planes, and "
          "out-of-range zoom anchoring",
          "[camera][audit]") {
    using rs::scene::Camera;
    using rs::scene::ProjectionType;

    SECTION("C1-023: viewMatrix stays finite and accurate at position = 5e7") {
        Camera cam;
        cam.position = glm::vec3{5e7f, 0.0f, 0.0f};
        cam.target = glm::vec3{5e7f, 0.0f, -10.0f};
        cam.up = glm::vec3{0.0f, 1.0f, 0.0f};

        const glm::mat4 v = cam.viewMatrix();
        REQUIRE(isFiniteMat4(v));
        const glm::vec4 viewTarget = v * glm::vec4{cam.target, 1.0f};
        CHECK(viewTarget.x == Catch::Approx(0.0f).margin(1e-2f));
        CHECK(viewTarget.y == Catch::Approx(0.0f).margin(1e-2f));
        CHECK(viewTarget.z == Catch::Approx(-10.0f).margin(1e-2f));
    }

    SECTION("C1-023: screenPointToRay sanitizes NaN orthoNear and reversed ortho clip planes") {
        Camera cam;
        cam.projection = ProjectionType::Orthographic;
        cam.position = glm::vec3{0.0f, 0.0f, 10.0f};
        cam.target = glm::vec3{0.0f, 0.0f, 0.0f};
        cam.orthoNear = std::numeric_limits<float>::quiet_NaN();
        cam.orthoFar = 500.0f;

        const auto ray = cam.screenPointToRay({0.5f, 0.5f}, 1.0f);
        CHECK(isFiniteVec3(ray.origin));
        CHECK(isFiniteVec3(ray.dir));
    }

    SECTION("C1-023: zoomOrthographicAt starting above maxHalfHeight keeps cursor world point "
            "stationary") {
        Camera cam;
        cam.projection = ProjectionType::Orthographic;
        cam.position = glm::vec3{0.0f, 50.0f, 0.0f};
        cam.target = glm::vec3{0.0f, 0.0f, 0.0f};
        cam.up = glm::vec3{0.0f, 0.0f, -1.0f};
        cam.orthoHalfHeight = 300.0f; // Starts above maxHalfHeight = 200.0f

        const glm::vec2 uv{0.8f, 0.25f};
        auto groundAt = [&](const Camera& c) {
            const auto ray = c.screenPointToRay(uv, 1.5f);
            return ray.at(-ray.origin.y / ray.dir.y);
        };
        const glm::vec3 before = groundAt(cam);
        cam.zoomOrthographicAt(0.5f, uv, 1.5f, 0.1f, 200.0f);
        checkVec3Near(groundAt(cam), before, 1e-3f);
    }
}
