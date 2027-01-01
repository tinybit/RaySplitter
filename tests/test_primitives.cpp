#include "scene/primitive.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

namespace {

constexpr float kTMin = 1e-4f;
constexpr float kTMax = 1e6f;

void checkVec3Near(const glm::vec3& actual, const glm::vec3& expected, float tol = 1e-4f) {
    CHECK(actual.x == Catch::Approx(expected.x).margin(tol));
    CHECK(actual.y == Catch::Approx(expected.y).margin(tol));
    CHECK(actual.z == Catch::Approx(expected.z).margin(tol));
}

} // namespace

TEST_CASE("Unit Sphere analytic intersection", "[primitives]") {
    using rs::core::Ray;
    using rs::scene::intersectUnitPrimitive;
    using rs::scene::LocalHit;
    using rs::scene::PrimitiveType;

    SECTION("Direct front hit") {
        const Ray ray{{0.0f, 0.0f, 2.0f}, {0.0f, 0.0f, -1.0f}};
        const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Sphere, ray, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.t == Catch::Approx(1.5f).margin(1e-4f));
        CHECK(hit.frontFace);
        checkVec3Near(hit.normal, glm::vec3{0.0f, 0.0f, 1.0f});
    }

    SECTION("Miss and behind-origin rejection") {
        const Ray miss{{0.0f, 0.6f, 2.0f}, {0.0f, 0.0f, -1.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Sphere, miss, kTMin, kTMax).hit);

        const Ray behind{{0.0f, 0.0f, 2.0f}, {0.0f, 0.0f, 1.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Sphere, behind, kTMin, kTMax).hit);
    }

    SECTION("Interior ray origin exits with inward-flipped normal") {
        const Ray inside{{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
        const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Sphere, inside, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.t == Catch::Approx(0.5f).margin(1e-4f));
        CHECK_FALSE(hit.frontFace);
        checkVec3Near(hit.normal, glm::vec3{-1.0f, 0.0f, 0.0f});
    }

    SECTION("Far-origin orthographic ray avoids float32 discriminant cancellation") {
        const Ray farRay{{0.0f, 0.0f, 4096.0f}, {0.0f, 0.0f, -1.0f}};
        const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Sphere, farRay, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.t == Catch::Approx(4095.5f).margin(1e-3f));
        CHECK(hit.frontFace);
        checkVec3Near(hit.normal, glm::vec3{0.0f, 0.0f, 1.0f});

        // Verify Cylinder and Cone also remain numerically exact at far orthographic origins.
        const LocalHit cylHit =
            intersectUnitPrimitive(PrimitiveType::Cylinder, farRay, kTMin, kTMax);
        REQUIRE(cylHit.hit);
        CHECK(cylHit.t == Catch::Approx(4095.5f).margin(1e-3f));
        CHECK(cylHit.frontFace);
        checkVec3Near(cylHit.normal, glm::vec3{0.0f, 0.0f, 1.0f});

        const LocalHit coneHit = intersectUnitPrimitive(PrimitiveType::Cone, farRay, kTMin, kTMax);
        REQUIRE(coneHit.hit);
        // At y = 0 (halfway between apex y=+0.5 and base y=-0.5), unit cone radius is 0.25.
        CHECK(coneHit.t == Catch::Approx(4095.75f).margin(1e-3f));
        CHECK(coneHit.frontFace);
    }
}

TEST_CASE("Unit Box analytic intersection", "[primitives]") {
    using rs::core::Ray;
    using rs::scene::intersectUnitPrimitive;
    using rs::scene::LocalHit;
    using rs::scene::PrimitiveType;

    SECTION("All 6 faces return exact hit distance and outward face normal") {
        const glm::vec3 axes[6] = {
            {1.0f, 0.0f, 0.0f},  {-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
            {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},  {0.0f, 0.0f, -1.0f},
        };
        for (const glm::vec3& faceNormal : axes) {
            const Ray ray{faceNormal * 2.0f, -faceNormal};
            const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Box, ray, kTMin, kTMax);
            REQUIRE(hit.hit);
            CHECK(hit.t == Catch::Approx(1.5f).margin(1e-4f));
            CHECK(hit.frontFace);
            checkVec3Near(hit.normal, faceNormal);
        }
    }

    SECTION("Miss and behind-origin rejection") {
        const Ray miss{{0.6f, 0.0f, 2.0f}, {0.0f, 0.0f, -1.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Box, miss, kTMin, kTMax).hit);

        const Ray behind{{0.0f, 0.0f, 2.0f}, {0.0f, 0.0f, 1.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Box, behind, kTMin, kTMax).hit);
    }

    SECTION("Interior ray origin exits opposite face with frontFace == false") {
        const Ray inside{{0.1f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Box, inside, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.t == Catch::Approx(0.5f).margin(1e-4f));
        CHECK_FALSE(hit.frontFace);
        checkVec3Near(hit.normal, glm::vec3{0.0f, -1.0f, 0.0f});
    }
}

TEST_CASE("Unit Cylinder analytic intersection", "[primitives]") {
    using rs::core::Ray;
    using rs::scene::intersectUnitPrimitive;
    using rs::scene::LocalHit;
    using rs::scene::PrimitiveType;

    SECTION("Side wall hit") {
        const Ray ray{{2.0f, 0.1f, 0.0f}, {-1.0f, 0.0f, 0.0f}};
        const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Cylinder, ray, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.t == Catch::Approx(1.5f).margin(1e-4f));
        CHECK(hit.frontFace);
        checkVec3Near(hit.normal, glm::vec3{1.0f, 0.0f, 0.0f});
    }

    SECTION("Top and bottom disk cap hits") {
        const Ray topRay{{0.1f, 2.0f, -0.1f}, {0.0f, -1.0f, 0.0f}};
        const LocalHit topHit =
            intersectUnitPrimitive(PrimitiveType::Cylinder, topRay, kTMin, kTMax);
        REQUIRE(topHit.hit);
        CHECK(topHit.t == Catch::Approx(1.5f).margin(1e-4f));
        CHECK(topHit.frontFace);
        checkVec3Near(topHit.normal, glm::vec3{0.0f, 1.0f, 0.0f});

        const Ray botRay{{0.0f, -2.0f, 0.2f}, {0.0f, 1.0f, 0.0f}};
        const LocalHit botHit =
            intersectUnitPrimitive(PrimitiveType::Cylinder, botRay, kTMin, kTMax);
        REQUIRE(botHit.hit);
        CHECK(botHit.t == Catch::Approx(1.5f).margin(1e-4f));
        CHECK(botHit.frontFace);
        checkVec3Near(botHit.normal, glm::vec3{0.0f, -1.0f, 0.0f});
    }

    SECTION("Miss and behind-origin rejection") {
        const Ray missRadially{{0.6f, 0.0f, 2.0f}, {0.0f, 0.0f, -1.0f}};
        CHECK_FALSE(
            intersectUnitPrimitive(PrimitiveType::Cylinder, missRadially, kTMin, kTMax).hit);

        const Ray missAbove{{2.0f, 0.6f, 0.0f}, {-1.0f, 0.0f, 0.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Cylinder, missAbove, kTMin, kTMax).hit);

        const Ray behind{{2.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Cylinder, behind, kTMin, kTMax).hit);
    }

    SECTION("Interior ray origin hits wall or cap with inward normal") {
        const Ray toWall{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
        const LocalHit wallHit =
            intersectUnitPrimitive(PrimitiveType::Cylinder, toWall, kTMin, kTMax);
        REQUIRE(wallHit.hit);
        CHECK(wallHit.t == Catch::Approx(0.5f).margin(1e-4f));
        CHECK_FALSE(wallHit.frontFace);
        checkVec3Near(wallHit.normal, glm::vec3{0.0f, 0.0f, -1.0f});

        const Ray toCap{{0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        const LocalHit capHit =
            intersectUnitPrimitive(PrimitiveType::Cylinder, toCap, kTMin, kTMax);
        REQUIRE(capHit.hit);
        CHECK(capHit.t == Catch::Approx(0.5f).margin(1e-4f));
        CHECK_FALSE(capHit.frontFace);
        checkVec3Near(capHit.normal, glm::vec3{0.0f, -1.0f, 0.0f});
    }
}

TEST_CASE("Unit Cone analytic intersection with double-nappe rejection", "[primitives]") {
    using rs::core::Ray;
    using rs::scene::intersectUnitPrimitive;
    using rs::scene::LocalHit;
    using rs::scene::PrimitiveType;

    SECTION("Side wall hit computes exact slope-perpendicular outward normal") {
        // At y = 0, radius is 0.5 * (0.5 - 0) = 0.25.
        const Ray ray{{2.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}};
        const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Cone, ray, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.t == Catch::Approx(1.75f).margin(1e-4f));
        CHECK(hit.frontFace);

        const glm::vec3 expectedNormal = glm::normalize(glm::vec3{1.0f, 0.5f, 0.0f});
        checkVec3Near(hit.normal, expectedNormal);
        // Must be strictly orthogonal to the cone slant vector (0.5, -1.0, 0.0).
        CHECK(glm::dot(hit.normal, glm::vec3{0.5f, -1.0f, 0.0f}) ==
              Catch::Approx(0.0f).margin(1e-5f));
    }

    SECTION("Double-nappe rejection discards upper inverted cone y > +0.5") {
        // Horizontal ray through y = +0.75 intersects the upper mathematical nappe but must miss.
        const Ray upperNappe{{2.0f, 0.75f, 0.0f}, {-1.0f, 0.0f, 0.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Cone, upperNappe, kTMin, kTMax).hit);

        // Downward ray at x = 0.2 crosses the upper nappe at y = 0.9 (t = 1.1) and the real
        // cone at y = 0.1 (t = 1.9); double-nappe rejection must pick t = 1.9.
        const Ray downward{{0.2f, 2.0f, 0.0f}, {0.0f, -1.0f, 0.0f}};
        const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Cone, downward, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.t == Catch::Approx(1.9f).margin(1e-4f));
        CHECK(hit.frontFace);
        checkVec3Near(hit.normal, glm::normalize(glm::vec3{1.0f, 0.5f, 0.0f}));
    }

    SECTION("Bottom disk cap hit") {
        const Ray botRay{{0.1f, -2.0f, 0.1f}, {0.0f, 1.0f, 0.0f}};
        const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Cone, botRay, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.t == Catch::Approx(1.5f).margin(1e-4f));
        CHECK(hit.frontFace);
        checkVec3Near(hit.normal, glm::vec3{0.0f, -1.0f, 0.0f});
    }

    SECTION("Ray parallel to cone generatrix (quadratic a == 0 linear fallback)") {
        // Direction (0.5, -1.0, 0.0) has d.x^2 + d.z^2 - 0.25*d.y^2 == 0.
        const Ray slantRay{{-0.5f, 1.0f, 0.0f}, glm::normalize(glm::vec3{0.5f, -1.0f, 0.0f})};
        const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Cone, slantRay, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.frontFace);
        const glm::vec3 hitPos = slantRay.at(hit.t);
        CHECK(hitPos.y >= -0.5f - 1e-4f);
        CHECK(hitPos.y <= 0.5f + 1e-4f);
    }

    SECTION("Miss, behind-origin rejection, and interior ray origin") {
        const Ray miss{{2.0f, 0.0f, 0.6f}, {-1.0f, 0.0f, 0.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Cone, miss, kTMin, kTMax).hit);

        const Ray behind{{2.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Cone, behind, kTMin, kTMax).hit);

        const Ray inside{{0.0f, -0.25f, 0.0f}, {0.0f, -1.0f, 0.0f}};
        const LocalHit hit = intersectUnitPrimitive(PrimitiveType::Cone, inside, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.t == Catch::Approx(0.25f).margin(1e-4f));
        CHECK_FALSE(hit.frontFace);
        checkVec3Near(hit.normal, glm::vec3{0.0f, 1.0f, 0.0f});
    }
}

TEST_CASE("Unit Plane analytic intersection", "[primitives]") {
    using rs::core::Ray;
    using rs::scene::intersectUnitPrimitive;
    using rs::scene::LocalHit;
    using rs::scene::PrimitiveType;

    SECTION("Front hit from above and flipped back hit from below") {
        const Ray fromAbove{{0.25f, 2.0f, -0.25f}, {0.0f, -1.0f, 0.0f}};
        const LocalHit topHit =
            intersectUnitPrimitive(PrimitiveType::Plane, fromAbove, kTMin, kTMax);
        REQUIRE(topHit.hit);
        CHECK(topHit.t == Catch::Approx(2.0f).margin(1e-4f));
        CHECK(topHit.frontFace);
        checkVec3Near(topHit.normal, glm::vec3{0.0f, 1.0f, 0.0f});

        const Ray fromBelow{{0.0f, -1.5f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        const LocalHit botHit =
            intersectUnitPrimitive(PrimitiveType::Plane, fromBelow, kTMin, kTMax);
        REQUIRE(botHit.hit);
        CHECK(botHit.t == Catch::Approx(1.5f).margin(1e-4f));
        CHECK_FALSE(botHit.frontFace);
        checkVec3Near(botHit.normal, glm::vec3{0.0f, -1.0f, 0.0f});
    }

    SECTION("Out-of-bounds miss, parallel miss, and behind-origin rejection") {
        const Ray outOfBounds{{0.6f, 2.0f, 0.0f}, {0.0f, -1.0f, 0.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Plane, outOfBounds, kTMin, kTMax).hit);

        const Ray parallel{{0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Plane, parallel, kTMin, kTMax).hit);

        const Ray behind{{0.0f, 2.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        CHECK_FALSE(intersectUnitPrimitive(PrimitiveType::Plane, behind, kTMin, kTMax).hit);
    }
}

TEST_CASE(
    "Transformed primitives compute accurate world hits and unit normals under non-uniform scale",
    "[primitives]") {
    using rs::core::Ray;
    using rs::core::Transform;
    using rs::scene::intersectTransformedPrimitive;
    using rs::scene::PrimitiveType;
    using rs::scene::WorldHit;

    Transform transform;
    transform.position = glm::vec3{1.5f, -0.5f, 2.0f};
    transform.rotationDeg = glm::vec3{20.0f, 35.0f, -15.0f};
    transform.scale = glm::vec3{2.0f, 0.5f, 3.0f};

    const glm::mat4 model = transform.modelMatrix();
    const glm::mat3 normalMat = transform.normalMatrix();

    // Shoot a ray directly at the transformed center from well outside the object.
    const glm::vec3 rayOrigin = transform.position + glm::vec3{2.0f, 5.0f, 4.0f};
    const Ray worldRay{rayOrigin, glm::normalize(transform.position - rayOrigin)};

    const PrimitiveType allTypes[5] = {
        PrimitiveType::Sphere, PrimitiveType::Box,   PrimitiveType::Cylinder,
        PrimitiveType::Cone,   PrimitiveType::Plane,
    };

    for (const PrimitiveType type : allTypes) {
        const WorldHit hit = intersectTransformedPrimitive(type, transform, worldRay, kTMin, kTMax);
        REQUIRE(hit.hit);
        CHECK(hit.t > 0.0f);
        checkVec3Near(hit.position, worldRay.at(hit.t), 1e-3f);
        CHECK(glm::length(hit.normal) == Catch::Approx(1.0f).margin(1e-4f));
        CHECK(glm::dot(worldRay.dir, hit.normal) < 0.0f);
    }

    // Verify exact world normal orthogonality on the non-uniformly scaled, rotated Plane.
    const WorldHit planeHit =
        intersectTransformedPrimitive(PrimitiveType::Plane, transform, worldRay, kTMin, kTMax);
    REQUIRE(planeHit.hit);
    const glm::vec3 worldEdgeX = glm::vec3{model * glm::vec4{1.0f, 0.0f, 0.0f, 0.0f}};
    const glm::vec3 worldEdgeZ = glm::vec3{model * glm::vec4{0.0f, 0.0f, 1.0f, 0.0f}};
    CHECK(glm::dot(planeHit.normal, worldEdgeX) == Catch::Approx(0.0f).margin(1e-4f));
    CHECK(glm::dot(planeHit.normal, worldEdgeZ) == Catch::Approx(0.0f).margin(1e-4f));
    checkVec3Near(planeHit.normal, glm::normalize(normalMat * glm::vec3{0.0f, 1.0f, 0.0f}));

    // Verify ellipsoid normal on non-uniformly scaled Sphere matches normalMatrix * localNormal.
    const WorldHit sphereHit =
        intersectTransformedPrimitive(PrimitiveType::Sphere, transform, worldRay, kTMin, kTMax);
    REQUIRE(sphereHit.hit);
    const glm::vec3 localPos =
        glm::vec3{transform.invModelMatrix() * glm::vec4{sphereHit.position, 1.0f}};
    CHECK(glm::length(localPos) == Catch::Approx(0.5f).margin(1e-3f));
    const glm::vec3 expectedEllipsoidNormal = glm::normalize(normalMat * glm::normalize(localPos));
    checkVec3Near(sphereHit.normal, expectedEllipsoidNormal, 1e-3f);
}

TEST_CASE("Large-scale cone intersection stays scale-invariant without phantom hits",
          "[primitives]") {
    using rs::core::Ray;
    using rs::core::Transform;
    using rs::scene::intersectTransformedPrimitive;
    using rs::scene::PrimitiveType;
    using rs::scene::WorldHit;

    // Regression test: unscaled quadratic epsilon previously triggered the generatrix-parallel
    // fallback for scale >= 10000 and reported bogus phantom hits far outside the cone.
    Transform hugeCone;
    hugeCone.scale = glm::vec3{15000.0f, 15000.0f, 15000.0f};

    // At y = 0 (halfway between base y = -7500 and apex y = +7500), cone radius is 0.25 * 15000 =
    // 3750. Shooting from x = 20000 along -X must hit at x = +3750 -> t = 16250.
    const Ray ray{glm::vec3{20000.0f, 0.0f, 0.0f}, glm::vec3{-1.0f, 0.0f, 0.0f}};
    const WorldHit hit =
        intersectTransformedPrimitive(PrimitiveType::Cone, hugeCone, ray, kTMin, kTMax);
    REQUIRE(hit.hit);
    CHECK(hit.t == Catch::Approx(16250.0f).margin(1e-1f));
    CHECK(hit.position.x == Catch::Approx(3750.0f).margin(1e-1f));
    CHECK(glm::length(hit.normal) == Catch::Approx(1.0f).margin(1e-4f));
    CHECK(glm::dot(ray.dir, hit.normal) < 0.0f);

    // Ray well above the apex must cleanly miss (no phantom upper-nappe or linear-fallback hit).
    const Ray missRay{glm::vec3{20000.0f, 10000.0f, 0.0f}, glm::vec3{-1.0f, 0.0f, 0.0f}};
    CHECK_FALSE(
        intersectTransformedPrimitive(PrimitiveType::Cone, hugeCone, missRay, kTMin, kTMax).hit);
}

TEST_CASE("Audit Wave 1: Non-finite rays, far-origin cone apex normals, near-generatrix cone "
          "roots, and extreme-scale world normals",
          "[primitives][audit]") {
    using rs::core::Ray;
    using rs::core::Transform;
    using rs::scene::intersectTransformedPrimitive;
    using rs::scene::intersectUnitPrimitive;
    using rs::scene::intersectUnitPrimitiveShadow;
    using rs::scene::PrimitiveType;

    const float kNan = std::numeric_limits<float>::quiet_NaN();

    SECTION("C1-017: NaN rays never return hit == true on any primitive") {
        const Ray nanOrigin{glm::vec3{kNan, 0.0f, 2.0f}, glm::vec3{0.0f, 0.0f, -1.0f}};
        const Ray nanDir{glm::vec3{0.0f, 0.0f, 2.0f}, glm::vec3{0.0f, kNan, -1.0f}};
        const Transform id{};
        const PrimitiveType allTypes[5] = {
            PrimitiveType::Sphere, PrimitiveType::Box,   PrimitiveType::Cylinder,
            PrimitiveType::Cone,   PrimitiveType::Plane,
        };
        for (const PrimitiveType type : allTypes) {
            CHECK_FALSE(intersectUnitPrimitive(type, nanOrigin, kTMin, kTMax).hit);
            CHECK_FALSE(intersectUnitPrimitive(type, nanDir, kTMin, kTMax).hit);
            CHECK_FALSE(intersectTransformedPrimitive(type, id, nanOrigin, kTMin, kTMax).hit);
            CHECK_FALSE(intersectTransformedPrimitive(type, id, nanDir, kTMin, kTMax).hit);
            float t = 0.0f;
            bool front = true;
            CHECK_FALSE(intersectUnitPrimitiveShadow(type, nanOrigin, kTMin, kTMax, t, front));
            CHECK_FALSE(intersectUnitPrimitiveShadow(type, nanDir, kTMin, kTMax, t, front));
        }
    }

    SECTION("C1-018: Far-origin orthographic ray near cone apex keeps exact unit normal") {
        // Ray at y = 0.4999 (r = 5e-5) from z = 5000 along -Z.
        const Ray apexRay{glm::vec3{0.0f, 0.4999f, 5000.0f}, glm::vec3{0.0f, 0.0f, -1.0f}};
        const auto hit = intersectUnitPrimitive(PrimitiveType::Cone, apexRay, kTMin, 1e5f);
        REQUIRE(hit.hit);
        CHECK(glm::length(hit.normal) == Catch::Approx(1.0f).margin(1e-4f));
        const glm::vec3 expectedNormal = glm::normalize(glm::vec3{0.0f, 0.5f, 1.0f});
        checkVec3Near(hit.normal, expectedNormal, 1e-3f);
    }

    SECTION(
        "C1-031: Extreme scale >= 1e6 preserves true world normal instead of (0,1,0) fallback") {
        Transform giantSphere;
        giantSphere.scale = glm::vec3{1e7f, 1e7f, 1e7f};
        const Ray ray{glm::vec3{1e7f, 0.0f, 0.0f}, glm::vec3{-1.0f, 0.0f, 0.0f}};
        const auto hit =
            intersectTransformedPrimitive(PrimitiveType::Sphere, giantSphere, ray, 1e-2f, 1e9f);
        REQUIRE(hit.hit);
        checkVec3Near(hit.normal, glm::vec3{1.0f, 0.0f, 0.0f}, 1e-4f);
    }
}
