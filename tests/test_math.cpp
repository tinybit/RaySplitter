#include "core/math.hpp"
#include "core/simd.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>

namespace {

void checkVec3Near(const glm::vec3& actual, const glm::vec3& expected, float tol = 1e-4f) {
    CHECK(actual.x == Catch::Approx(expected.x).margin(tol));
    CHECK(actual.y == Catch::Approx(expected.y).margin(tol));
    CHECK(actual.z == Catch::Approx(expected.z).margin(tol));
}

void checkMat4Near(const glm::mat4& actual, const glm::mat4& expected, float tol = 1e-4f) {
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            CHECK(actual[col][row] == Catch::Approx(expected[col][row]).margin(tol));
        }
    }
}

} // namespace

TEST_CASE("Transform::safeScale clamps zero and tiny magnitudes while preserving sign", "[math]") {
    using rs::core::kMinScale;
    using rs::core::Transform;

    Transform t;
    t.scale = glm::vec3{0.0f, -0.0f, 1e-7f};
    checkVec3Near(t.safeScale(), glm::vec3{kMinScale, kMinScale, kMinScale}, 1e-7f);

    t.scale = glm::vec3{-1e-7f, -2.5f, 3.25f};
    checkVec3Near(t.safeScale(), glm::vec3{-kMinScale, -2.5f, 3.25f}, 1e-7f);

    t.scale = glm::vec3{
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    };
    const glm::vec3 guarded = t.safeScale();
    CHECK(std::isfinite(guarded.x));
    CHECK(std::isfinite(guarded.y));
    CHECK(std::isfinite(guarded.z));
    checkVec3Near(guarded, glm::vec3{kMinScale, kMinScale, kMinScale}, 1e-7f);
}

TEST_CASE("Transform rotation order is R = Rz * Ry * Rx", "[math]") {
    using rs::core::Transform;

    SECTION("Single-axis 90 degree right-handed rotations") {
        Transform rx;
        rx.rotationDeg = glm::vec3{90.0f, 0.0f, 0.0f};
        checkVec3Near(rx.rotationQuat() * glm::vec3{0.0f, 1.0f, 0.0f}, glm::vec3{0.0f, 0.0f, 1.0f});

        Transform ry;
        ry.rotationDeg = glm::vec3{0.0f, 90.0f, 0.0f};
        checkVec3Near(ry.rotationQuat() * glm::vec3{0.0f, 0.0f, 1.0f}, glm::vec3{1.0f, 0.0f, 0.0f});

        Transform rz;
        rz.rotationDeg = glm::vec3{0.0f, 0.0f, 90.0f};
        checkVec3Near(rz.rotationQuat() * glm::vec3{1.0f, 0.0f, 0.0f}, glm::vec3{0.0f, 1.0f, 0.0f});
    }

    SECTION("Combined rotation matches sequential Rx then Ry then Rz") {
        Transform combined;
        combined.rotationDeg = glm::vec3{25.0f, -40.0f, 65.0f};

        Transform tx;
        tx.rotationDeg.x = 25.0f;
        Transform ty;
        ty.rotationDeg.y = -40.0f;
        Transform tz;
        tz.rotationDeg.z = 65.0f;

        const glm::vec3 v{0.4f, -1.2f, 0.9f};
        const glm::vec3 expected =
            tz.rotationQuat() * (ty.rotationQuat() * (tx.rotationQuat() * v));
        const glm::vec3 actual = combined.rotationQuat() * v;
        checkVec3Near(actual, expected);
    }
}

TEST_CASE("Transform TRS composition, inversion, and fromMatrix round-trip", "[math]") {
    using rs::core::Transform;

    SECTION("General non-uniform TRS round-trip") {
        Transform original;
        original.position = glm::vec3{1.5f, -2.25f, 3.75f};
        original.rotationDeg = glm::vec3{25.0f, -40.0f, 65.0f};
        original.scale = glm::vec3{2.0f, 0.5f, 3.0f};

        const glm::mat4 m = original.modelMatrix();
        const glm::mat4 invM = original.invModelMatrix();
        checkMat4Near(m * invM, glm::mat4{1.0f});
        checkMat4Near(invM * m, glm::mat4{1.0f});

        const Transform decomposed = Transform::fromMatrix(m);
        checkVec3Near(decomposed.position, original.position);
        checkVec3Near(decomposed.rotationDeg, original.rotationDeg, 1e-3f);
        checkVec3Near(decomposed.scale, original.scale);
        checkMat4Near(decomposed.modelMatrix(), m);
    }

    SECTION("Gimbal lock rotations at ry = +/-90 deg round-trip to identical matrix") {
        for (const float ry : {90.0f, -90.0f}) {
            Transform original;
            original.position = glm::vec3{-1.0f, 2.0f, 0.5f};
            original.rotationDeg = glm::vec3{35.0f, ry, -20.0f};
            original.scale = glm::vec3{1.2f, 0.8f, 2.5f};

            const glm::mat4 m = original.modelMatrix();
            const Transform decomposed = Transform::fromMatrix(m);
            checkVec3Near(decomposed.position, original.position);
            checkVec3Near(decomposed.scale, original.scale);
            checkMat4Near(decomposed.modelMatrix(), m, 1e-3f);
        }
    }

    SECTION("Negative scale / reflection round-trips cleanly") {
        Transform reflected;
        reflected.position = glm::vec3{0.5f, 1.0f, -2.0f};
        reflected.rotationDeg = glm::vec3{15.0f, 30.0f, -45.0f};
        reflected.scale = glm::vec3{-2.0f, 1.5f, 3.0f};

        const glm::mat4 m = reflected.modelMatrix();
        const Transform decomposed = Transform::fromMatrix(m);
        checkMat4Near(decomposed.modelMatrix(), m, 1e-3f);
    }

    SECTION("Zero scale remains invertible via safeScale") {
        Transform degenerate;
        degenerate.position = glm::vec3{3.0f, 4.0f, 5.0f};
        degenerate.scale = glm::vec3{0.0f, 0.0f, 0.0f};

        const glm::mat4 m = degenerate.modelMatrix();
        const glm::mat4 invM = degenerate.invModelMatrix();
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                REQUIRE(std::isfinite(invM[col][row]));
            }
        }
        checkMat4Near(m * invM, glm::mat4{1.0f}, 1e-2f);
    }
}

TEST_CASE("Transform::normalMatrix preserves orthogonality under non-uniform scale", "[math]") {
    using rs::core::Transform;

    Transform t;
    t.position = glm::vec3{2.0f, -1.0f, 0.5f};
    t.rotationDeg = glm::vec3{35.0f, -50.0f, 20.0f};
    t.scale = glm::vec3{2.0f, 0.5f, 3.0f};

    const glm::mat3 linear = glm::mat3{t.modelMatrix()};
    const glm::mat3 nMat = t.normalMatrix();

    // Arbitrary unit local normal and two orthogonal local tangents.
    const glm::vec3 localNormal = glm::normalize(glm::vec3{0.6f, 0.5f, -0.6245f});
    const glm::vec3 localTangent1 =
        glm::normalize(glm::cross(localNormal, glm::vec3{0.0f, 1.0f, 0.0f}));
    const glm::vec3 localTangent2 = glm::cross(localNormal, localTangent1);

    const glm::vec3 worldNormal = glm::normalize(nMat * localNormal);
    const glm::vec3 worldTangent1 = linear * localTangent1;
    const glm::vec3 worldTangent2 = linear * localTangent2;

    CHECK(glm::dot(worldNormal, worldTangent1) == Catch::Approx(0.0f).margin(1e-4f));
    CHECK(glm::dot(worldNormal, worldTangent2) == Catch::Approx(0.0f).margin(1e-4f));
}

TEST_CASE("Aabb expansion, center, extents, and invalid handling", "[math]") {
    using rs::core::Aabb;

    Aabb box;
    CHECK_FALSE(box.valid());
    checkVec3Near(box.center(), glm::vec3{0.0f});
    checkVec3Near(box.extents(), glm::vec3{0.0f});

    box.expand(glm::vec3{-1.0f, 2.0f, 0.5f});
    REQUIRE(box.valid());
    checkVec3Near(box.center(), glm::vec3{-1.0f, 2.0f, 0.5f});
    checkVec3Near(box.extents(), glm::vec3{0.0f});

    box.expand(glm::vec3{3.0f, 6.0f, -1.5f});
    checkVec3Near(box.min, glm::vec3{-1.0f, 2.0f, -1.5f});
    checkVec3Near(box.max, glm::vec3{3.0f, 6.0f, 0.5f});
    checkVec3Near(box.center(), glm::vec3{1.0f, 4.0f, -0.5f});
    checkVec3Near(box.extents(), glm::vec3{4.0f, 4.0f, 2.0f});

    // Expanding by an empty/invalid Aabb must leave bounds unchanged.
    const Aabb emptyBox;
    box.expand(emptyBox);
    checkVec3Near(box.min, glm::vec3{-1.0f, 2.0f, -1.5f});
    checkVec3Near(box.max, glm::vec3{3.0f, 6.0f, 0.5f});

    // Expanding by another valid Aabb computes the union.
    Aabb other;
    other.expand(glm::vec3{-4.0f, 1.0f, 2.0f});
    other.expand(glm::vec3{0.0f, 8.0f, 3.0f});
    box.expand(other);
    checkVec3Near(box.min, glm::vec3{-4.0f, 1.0f, -1.5f});
    checkVec3Near(box.max, glm::vec3{3.0f, 8.0f, 3.0f});
    checkVec3Near(box.extents(), glm::vec3{7.0f, 7.0f, 4.5f});
}

TEST_CASE("SIMD fastInvSqrt, powInt, fastPowUnit, and fastExpNeg match stdlib tightly",
          "[math][simd]") {
    using namespace rs::core::simd;

    // 1. Hardware fastInvSqrt across 12 orders of magnitude
    for (const float x : {1e-6f, 0.01f, 0.25f, 0.5f, 1.0f, 2.0f, 3.14159f, 42.0f, 1e4f, 1e6f}) {
        const float exact = 1.0f / std::sqrt(x);
        const float approx = fastInvSqrt(x);
        const float relErr = std::abs(approx - exact) / exact;
        CHECK(relErr < 5e-5f);
    }

    // 2. Exact integer binary exponentiation powInt vs std::pow
    for (const uint32_t n : {2u, 3u, 8u, 32u, 64u, 96u, 128u, 180u, 256u, 512u}) {
        for (int i = 0; i <= 20; ++i) {
            const float x = static_cast<float>(i) / 20.0f;
            const float exact = std::pow(x, static_cast<float>(n));
            const float fast = powInt(x, n);
            CHECK(fast == Catch::Approx(exact).margin(1e-5f));
        }
    }

    // 3. Branchless IEEE-754 fastPowUnit for fractional exponents in [2, 512]
    for (const float p : {2.5f, 17.3f, 42.7f, 99.9f, 312.4f}) {
        CHECK(fastPowUnit(0.0f, p) == 0.0f);
        CHECK(fastPowUnit(1.0f, p) == 1.0f);
        for (int i = 1; i < 40; ++i) {
            const float x = static_cast<float>(i) / 40.0f;
            const float exact = std::pow(x, p);
            const float fast = fastPowUnit(x, p);
            CHECK(fast == Catch::Approx(exact).margin(2e-4f));
        }
    }

    // 4. Branchless fastExpNeg for exponential distance fog
    for (const float x : {0.0f, 0.01f, 0.1f, 0.5f, 1.0f, 2.5f, 5.0f, 10.0f, 20.0f, 50.0f}) {
        const float exact = std::exp(-x);
        const float fast = fastExpNeg(x);
        CHECK(fast == Catch::Approx(exact).margin(2e-5f));
    }
}

TEST_CASE("Audit Wave 1: Aabb finiteness, overflow-safe center, Transform::fromMatrix, and SIMD "
          "NaN/subnormal/deep-exponent edge cases",
          "[math][simd][audit]") {
    using rs::core::Aabb;
    using rs::core::kMinScale;
    using rs::core::Transform;
    using namespace rs::core::simd;

    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    SECTION("C1-007: Aabb rejects non-finite bounds/points and avoids center overflow") {
        Aabb infBox{glm::vec3{-kInf, 0.0f, 0.0f}, glm::vec3{kInf, 1.0f, 1.0f}};
        CHECK_FALSE(infBox.valid());

        Aabb box;
        box.expand(glm::vec3{1.0f, 2.0f, 3.0f});
        box.expand(glm::vec3{kNan, 0.0f, 0.0f});
        box.expand(glm::vec3{kInf, 0.0f, 0.0f});
        REQUIRE(box.valid());
        checkVec3Near(box.min, glm::vec3{1.0f, 2.0f, 3.0f});
        checkVec3Near(box.max, glm::vec3{1.0f, 2.0f, 3.0f});

        // Extreme finite bounds must not overflow center() to +Inf.
        Aabb hugeBox{glm::vec3{2.0e38f, 2.0e38f, 2.0e38f}, glm::vec3{3.0e38f, 3.0e38f, 3.0e38f}};
        REQUIRE(hugeBox.valid());
        const glm::vec3 c = hugeBox.center();
        CHECK(std::isfinite(c.x));
        CHECK(c.x == Catch::Approx(2.5e38f).epsilon(1e-5f));
        CHECK(std::isfinite(hugeBox.surfaceArea()));
    }

    SECTION("C1-013: Transform::fromMatrix preserves rotation at kMinScale, orthogonalizes shear, "
            "and invModelMatrix/normalMatrix stay finite at 1e13 scale") {
        // 1. Scale X at kMinScale with 90-deg rotation must NOT lose rotation.
        Transform tinyX;
        tinyX.rotationDeg = glm::vec3{0.0f, 90.0f, 0.0f};
        tinyX.scale = glm::vec3{kMinScale, 2.0f, 3.0f};
        const glm::mat4 tinyMat = tinyX.modelMatrix();
        const Transform decompTiny = Transform::fromMatrix(tinyMat);
        checkMat4Near(decompTiny.modelMatrix(), tinyMat, 1e-4f);

        // 2. Sheared TRS matrix must decompose to an orthonormal rotation (no shear distortion).
        glm::mat4 sheared{1.0f};
        sheared[0] = glm::vec4{1.0f, 0.0f, 0.0f, 0.0f};
        sheared[1] = glm::vec4{0.6f, 1.0f, 0.0f, 0.0f};
        sheared[2] = glm::vec4{0.0f, 0.4f, 1.0f, 0.0f};
        const Transform decompShear = Transform::fromMatrix(sheared);
        const glm::mat3 rotMat = glm::mat3_cast(decompShear.rotationQuat());
        CHECK(glm::dot(rotMat[0], rotMat[1]) == Catch::Approx(0.0f).margin(1e-5f));
        CHECK(glm::dot(rotMat[1], rotMat[2]) == Catch::Approx(0.0f).margin(1e-5f));
        CHECK(glm::determinant(rotMat) == Catch::Approx(1.0f).margin(1e-5f));

        // 3. Large scale (1e13)^3 > FLT_MAX must not produce NaN/Inf in
        // invModelMatrix/normalMatrix.
        Transform gigantic;
        gigantic.position = glm::vec3{10.0f, -20.0f, 30.0f};
        gigantic.rotationDeg = glm::vec3{15.0f, 30.0f, -45.0f};
        gigantic.scale = glm::vec3{1e13f, 2e13f, 3e13f};
        const glm::mat4 invM = gigantic.invModelMatrix();
        const glm::mat3 nMat = gigantic.normalMatrix();
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                CHECK(std::isfinite(invM[col][row]));
            }
        }
        for (int col = 0; col < 3; ++col) {
            for (int row = 0; row < 3; ++row) {
                CHECK(std::isfinite(nMat[col][row]));
            }
        }
        checkMat4Near(gigantic.modelMatrix() * invM, glm::mat4{1.0f}, 1e-4f);
    }

    SECTION("C1-014 & C1-033: fastExp2NonPos and fastPowUnit reject NaN, handle subnormals, and "
            "stay accurate below -24") {
        CHECK(fastExp2NonPos(kNan) == 0.0f);
        CHECK(fastPowUnit(kNan, 32.0f) == 0.0f);
        CHECK(fastPowUnit(0.5f, kNan) == 0.0f);

        // Subnormal x = 2^-130 raised to p = 0.5 should be ~2^-65 (~2.71e-20), NOT ~2^-63.5.
        const float subnormal = std::ldexp(1.0f, -130);
        const float expectedSub = std::pow(subnormal, 0.5f);
        const float actualSub = fastPowUnit(subnormal, 0.5f);
        CHECK(actualSub == Catch::Approx(expectedSub).epsilon(1e-3f));

        // C1-033: fastExp2NonPos(-30.0f) must match 2^-30 (~9.31e-10), not hard-cutoff to 0.
        const float exactNeg30 = std::exp2(-30.0f);
        const float actualNeg30 = fastExp2NonPos(-30.0f);
        CHECK(actualNeg30 == Catch::Approx(exactNeg30).epsilon(1e-4f));
    }
}
