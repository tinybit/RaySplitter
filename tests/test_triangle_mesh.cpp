#include "core/math.hpp"
#include "core/simd.hpp"
#include "scene/picking.hpp"
#include "scene/primitive.hpp"
#include "scene/scene.hpp"
#include "scene/texture.hpp"
#include "scene/triangle_mesh.hpp"

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace {

uint32_t nextU32(uint32_t& state) noexcept {
    state = state * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float nextUnitFloat(uint32_t& state) noexcept {
    return static_cast<float>(nextU32(state) >> 8u) * (1.0f / 16777216.0f);
}

glm::vec3 nextSignedVec3(uint32_t& state, float scale = 1.0f) noexcept {
    return glm::vec3{(nextUnitFloat(state) * 2.0f - 1.0f) * scale,
                     (nextUnitFloat(state) * 2.0f - 1.0f) * scale,
                     (nextUnitFloat(state) * 2.0f - 1.0f) * scale};
}

struct OracleMeshHit {
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    uint32_t triIdx = 0u;
    float u = 0.0f;
    float v = 0.0f;
    bool frontFace = true;
};

[[nodiscard]] OracleMeshHit bruteForceClosest(const rs::scene::TriangleMesh& mesh,
                                              const rs::core::Ray& ray, float tMin,
                                              float tMax) noexcept {
    OracleMeshHit best{};
    best.t = tMax;
    const uint32_t triCount = mesh.triangleCount();
    for (uint32_t ti = 0u; ti < triCount; ++ti) {
        const glm::vec3& v0 = mesh.positions[mesh.indices[ti * 3u + 0u]];
        const glm::vec3& v1 = mesh.positions[mesh.indices[ti * 3u + 1u]];
        const glm::vec3& v2 = mesh.positions[mesh.indices[ti * 3u + 2u]];
        float t = 0.0f;
        float u = 0.0f;
        float v = 0.0f;
        if (rs::scene::TriangleMesh::intersectTriangle(ray, v0, v1, v2, tMin, best.t, t, u, v)) {
            if (best.hit ? (t < best.t) : (t <= best.t)) {
                best.hit = true;
                best.t = t;
                best.triIdx = ti;
                best.u = u;
                best.v = v;
                const glm::vec3 geomCross = glm::cross(v1 - v0, v2 - v0);
                best.frontFace = glm::dot(ray.dir, geomCross) < 0.0f;
            }
        }
    }
    return best;
}

[[nodiscard]] bool bruteForceAnyHit(const rs::scene::TriangleMesh& mesh, const rs::core::Ray& ray,
                                    float tMin, float tMax) noexcept {
    const uint32_t triCount = mesh.triangleCount();
    for (uint32_t ti = 0u; ti < triCount; ++ti) {
        const glm::vec3& v0 = mesh.positions[mesh.indices[ti * 3u + 0u]];
        const glm::vec3& v1 = mesh.positions[mesh.indices[ti * 3u + 1u]];
        const glm::vec3& v2 = mesh.positions[mesh.indices[ti * 3u + 2u]];
        float t = 0.0f;
        float u = 0.0f;
        float v = 0.0f;
        if (rs::scene::TriangleMesh::intersectTriangle(ray, v0, v1, v2, tMin, tMax, t, u, v)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] rs::core::simd::Tri4Block packTri4(const std::array<glm::vec3, 4>& v0,
                                                 const std::array<glm::vec3, 4>& v1,
                                                 const std::array<glm::vec3, 4>& v2,
                                                 uint32_t validMask) noexcept {
    rs::core::simd::Tri4Block blk{};
    blk.validMask = validMask;
    for (size_t i = 0; i < 4u; ++i) {
        const glm::vec3 e1 = v1[i] - v0[i];
        const glm::vec3 e2 = v2[i] - v0[i];
        blk.v0x[i] = v0[i].x;
        blk.v0y[i] = v0[i].y;
        blk.v0z[i] = v0[i].z;
        blk.e1x[i] = e1.x;
        blk.e1y[i] = e1.y;
        blk.e1z[i] = e1.z;
        blk.e2x[i] = e2.x;
        blk.e2y[i] = e2.y;
        blk.e2z[i] = e2.z;
        blk.triIndex[i] = static_cast<uint32_t>(i);
    }
    return blk;
}

} // namespace

TEST_CASE("SIMD intersect4Triangles matches scalar TriangleMesh::intersectTriangle across 500 "
          "random triangles, unnormalized rays, grazing edges, degenerates, and partial masks",
          "[core][simd][mesh]") {
    using rs::core::Ray;
    using rs::core::simd::intersect4Triangles;
    using rs::core::simd::Tri4Block;
    using rs::scene::TriangleMesh;

    uint32_t rng = 0x51A07413u;

    // 1. 500 random triangles (125 full 4-wide packets + unnormalized ray scales)
    constexpr size_t kTriCount = 500;
    std::vector<std::array<glm::vec3, 3>> tris(kTriCount);
    for (size_t i = 0; i < kTriCount; ++i) {
        const glm::vec3 center = nextSignedVec3(rng, 2.5f);
        tris[i][0] = center + nextSignedVec3(rng, 1.2f);
        tris[i][1] = center + nextSignedVec3(rng, 1.2f);
        tris[i][2] = center + nextSignedVec3(rng, 1.2f);
    }

    constexpr float kTMin = 1e-4f;
    constexpr float kTMax = 50.0f;

    for (size_t b = 0; b + 3u < kTriCount; b += 4u) {
        std::array<glm::vec3, 4> v0{};
        std::array<glm::vec3, 4> v1{};
        std::array<glm::vec3, 4> v2{};
        for (size_t k = 0; k < 4u; ++k) {
            v0[k] = tris[b + k][0];
            v1[k] = tris[b + k][1];
            v2[k] = tris[b + k][2];
        }
        // Test both full mask (0b1111) and varied partial masks on every block.
        const uint32_t partialMask = ((b / 4u) % 4u == 0u) ? 0b0101u : 0b1111u;
        const Tri4Block blk = packTri4(v0, v1, v2, partialMask);

        // Aim 4 rays per block: 2 aimed directly at centroids inside triangles, 2 fully random,
        // with varying unnormalized direction lengths (0.05x to 15x).
        for (int r = 0; r < 4; ++r) {
            const glm::vec3 origin = nextSignedVec3(rng, 6.0f);
            glm::vec3 dir;
            if (r < 2) {
                const size_t targetLane = static_cast<size_t>(r * 2);
                const float w1 = nextUnitFloat(rng) * 0.5f;
                const float w2 = nextUnitFloat(rng) * 0.5f;
                const glm::vec3 target =
                    v0[targetLane] * (1.0f - w1 - w2) + v1[targetLane] * w1 + v2[targetLane] * w2;
                dir = target - origin;
            } else {
                dir = nextSignedVec3(rng, 1.0f);
            }
            const float len = glm::length(dir);
            if (len < 1e-5f) {
                dir = glm::vec3{0.0f, 0.0f, -1.0f};
            } else {
                const float scale = (r == 0) ? 0.05f : ((r == 1) ? 14.5f : 1.0f);
                dir = (dir / len) * scale;
            }
            const Ray ray{origin, dir};

            alignas(16) float simdT[4]{};
            alignas(16) float simdU[4]{};
            alignas(16) float simdV[4]{};
            const uint32_t simdMask =
                intersect4Triangles(ray.origin, ray.dir, blk, kTMin, kTMax, simdT, simdU, simdV);

            // Inactive lanes must never report hits.
            REQUIRE((simdMask & ~partialMask) == 0u);

            for (size_t k = 0; k < 4u; ++k) {
                if ((partialMask & (1u << k)) == 0u) {
                    continue;
                }
                float scalarT = 0.0f;
                float scalarU = 0.0f;
                float scalarV = 0.0f;
                const bool scalarHit = TriangleMesh::intersectTriangle(
                    ray, v0[k], v1[k], v2[k], kTMin, kTMax, scalarT, scalarU, scalarV);
                const bool simdHit = (simdMask & (1u << k)) != 0u;
                REQUIRE(simdHit == scalarHit);
                if (scalarHit) {
                    REQUIRE(simdT[k] == Catch::Approx(scalarT).epsilon(1e-3f).margin(5e-4f));
                    REQUIRE(simdU[k] == Catch::Approx(scalarU).epsilon(1e-3f).margin(5e-4f));
                    REQUIRE(simdV[k] == Catch::Approx(scalarV).epsilon(1e-3f).margin(5e-4f));
                }
            }
        }
    }

    // 2. Grazing edge hits, vertex hits, degenerate zero-area triangles, and partial validMask
    {
        const std::array<glm::vec3, 4> v0 = {{
            {0.0f, 0.0f, 0.0f}, // lane 0: valid unit right triangle on z = 0
            {0.0f, 0.0f, 0.0f}, // lane 1: degenerate collinear triangle (zero area)
            {0.5f, 0.5f, 0.0f}, // lane 2: degenerate coincident vertices
            {0.0f, 0.0f, 0.0f}, // lane 3: valid triangle masked OFF by validMask
        }};
        const std::array<glm::vec3, 4> v1 = {{
            {1.0f, 0.0f, 0.0f},
            {2.0f, 0.0f, 0.0f},
            {0.5f, 0.5f, 0.0f},
            {1.0f, 0.0f, 0.0f},
        }};
        const std::array<glm::vec3, 4> v2 = {{
            {0.0f, 1.0f, 0.0f},
            {4.0f, 0.0f, 0.0f},
            {0.5f, 0.5f, 0.0f},
            {0.0f, 1.0f, 0.0f},
        }};
        // Enable lanes 0, 1, 2; disable lane 3 even though lane 3 == lane 0 geometry!
        const Tri4Block blk = packTri4(v0, v1, v2, 0b0111u);

        // Hit directly on hypotenuse edge midpoint (0.5, 0.5, 0)
        const Ray edgeRay{{0.5f, 0.5f, 3.0f}, {0.0f, 0.0f, -1.0f}};
        alignas(16) float hitT[4]{};
        alignas(16) float hitU[4]{};
        alignas(16) float hitV[4]{};
        const uint32_t mask =
            intersect4Triangles(edgeRay.origin, edgeRay.dir, blk, 1e-4f, 100.0f, hitT, hitU, hitV);
        CHECK(mask == 0b0001u); // Only lane 0 hits; lanes 1 & 2 degenerate, lane 3 masked off!
        CHECK(hitT[0] == Catch::Approx(3.0f).margin(1e-5f));
        CHECK(hitU[0] == Catch::Approx(0.5f).margin(1e-5f));
        CHECK(hitV[0] == Catch::Approx(0.5f).margin(1e-5f));

        // Exact vertex hit at (0, 0, 0)
        const Ray vertRay{{0.0f, 0.0f, 2.0f}, {0.0f, 0.0f, -1.0f}};
        const uint32_t vMask =
            intersect4Triangles(vertRay.origin, vertRay.dir, blk, 1e-4f, 100.0f, hitT, hitU, hitV);
        CHECK(vMask == 0b0001u);
        CHECK(hitT[0] == Catch::Approx(2.0f).margin(1e-5f));

        // Parallel grazing ray lying in z = 0 plane (det == 0) must miss cleanly without NaN
        const Ray parallelRay{{-1.0f, 0.25f, 0.0f}, {1.0f, 0.0f, 0.0f}};
        const uint32_t pMask = intersect4Triangles(parallelRay.origin, parallelRay.dir, blk, 1e-4f,
                                                   100.0f, hitT, hitU, hitV);
        CHECK(pMask == 0u);
    }
}

TEST_CASE("TriangleMesh makeUnitCube and makeIcosphere(3) BLAS4 + SIMD Tri4 match O(N) brute-force "
          "across 500 random and cardinal rays",
          "[scene][mesh][bvh4][simd]") {
    using rs::core::Ray;
    using rs::scene::MeshHit;
    using rs::scene::TriangleMesh;

    const TriangleMesh cube = TriangleMesh::makeUnitCube();
    REQUIRE(cube.vertexCount() == 24u);
    REQUIRE(cube.triangleCount() == 12u);
    REQUIRE(cube.hasTexCoords);
    REQUIRE(cube.hasTangents);
    REQUIRE_FALSE(cube.blas.empty());
    REQUIRE_FALSE(cube.blas4.empty());
    REQUIRE_FALSE(cube.tri4Blocks.empty());
    CHECK(cube.localBounds.min.x == Catch::Approx(-0.5f));
    CHECK(cube.localBounds.max.x == Catch::Approx(0.5f));
    CHECK(cube.localBounds.min.y == Catch::Approx(-0.5f));
    CHECK(cube.localBounds.max.y == Catch::Approx(0.5f));
    CHECK(cube.localBounds.min.z == Catch::Approx(-0.5f));
    CHECK(cube.localBounds.max.z == Catch::Approx(0.5f));

    const TriangleMesh ico = TriangleMesh::makeIcosphere(3u);
    REQUIRE(ico.triangleCount() == 1280u);
    REQUIRE(ico.hasTexCoords);
    REQUIRE(ico.hasTangents);
    REQUIRE_FALSE(ico.blas.empty());
    REQUIRE_FALSE(ico.blas4.empty());
    REQUIRE_FALSE(ico.tri4Blocks.empty());
    for (size_t i = 0; i < ico.positions.size(); ++i) {
        CHECK(glm::length(ico.positions[i]) == Catch::Approx(0.5f).margin(1e-4f));
        CHECK(glm::length(ico.normals[i]) == Catch::Approx(1.0f).margin(1e-4f));
        const glm::vec3 t{ico.tangents[i]};
        CHECK(glm::length(t) == Catch::Approx(1.0f).margin(1e-4f));
        CHECK(std::abs(glm::dot(ico.normals[i], t)) < 1e-4f);
        CHECK(std::abs(ico.tangents[i].w) == Catch::Approx(1.0f));
    }

    auto verifyMeshVsOracle = [](const TriangleMesh& mesh, uint32_t seed) {
        uint32_t rng = seed;
        constexpr float kTMin = 1e-4f;
        constexpr float kTMax = 100.0f;

        // 6 cardinal exterior rays + 6 cardinal interior rays + 500 random rays
        std::vector<Ray> rays = {
            Ray{{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, -1.0f}},
            Ray{{0.0f, 0.0f, -3.0f}, {0.0f, 0.0f, 1.0f}},
            Ray{{3.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}},
            Ray{{-3.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}},
            Ray{{0.0f, 3.0f, 0.0f}, {0.0f, -1.0f, 0.0f}},
            Ray{{0.0f, -3.0f, 0.0f}, {0.0f, 1.0f, 0.0f}},
            // Rays originating inside the closed mesh (must report frontFace == false)
            Ray{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}},
            Ray{{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}},
            Ray{{0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}},
            // Unnormalized direction ray
            Ray{{0.0f, 0.0f, 3.0f}, {0.0f, 0.0f, -2.5f}},
        };

        rays.reserve(rays.size() + 500u);
        for (int r = 0; r < 500; ++r) {
            const glm::vec3 origin = nextSignedVec3(rng, 2.5f);
            glm::vec3 target =
                (r % 5 == 0) ? nextSignedVec3(rng, 1.5f) : nextSignedVec3(rng, 0.45f);
            glm::vec3 dir = target - origin;
            const float len = glm::length(dir);
            if (len < 1e-5f) {
                dir = glm::vec3{0.0f, 0.0f, -1.0f};
            } else {
                const float scale = (r % 7 == 0) ? 0.35f : ((r % 11 == 0) ? 4.2f : 1.0f);
                dir = (dir / len) * scale;
            }
            rays.push_back(Ray{origin, dir});
        }

        uint32_t hitCount = 0u;
        for (const Ray& ray : rays) {
            const OracleMeshHit oracle = bruteForceClosest(mesh, ray, kTMin, kTMax);
            const MeshHit blasHit = mesh.intersectLocalClosest(ray, kTMin, kTMax);
            REQUIRE(blasHit.hit == oracle.hit);
            if (oracle.hit) {
                ++hitCount;
                REQUIRE(blasHit.t == Catch::Approx(oracle.t).margin(1e-4f));
                CHECK(glm::length(blasHit.geometricNormal) == Catch::Approx(1.0f).margin(1e-4f));
                CHECK(glm::length(blasHit.shadingNormal) == Catch::Approx(1.0f).margin(1e-4f));
                // Both normals must face the incoming ray.
                CHECK(glm::dot(blasHit.geometricNormal, ray.dir) <= 1e-5f);
                CHECK(glm::dot(blasHit.shadingNormal, ray.dir) <= 1e-5f);
            }

            // Early-exit any-hit check against bounded range
            constexpr float kShadowMaxT = 2.6f;
            const bool oracleAny = bruteForceAnyHit(mesh, ray, kTMin, kShadowMaxT);
            const bool blasAny = mesh.intersectLocalAnyHit(ray, kTMin, kShadowMaxT);
            REQUIRE(blasAny == oracleAny);

            // Shadow closest-hit check
            float shadowT = 0.0f;
            bool shadowFront = true;
            const bool blasShadow =
                mesh.intersectLocalShadow(ray, kTMin, kTMax, shadowT, shadowFront);
            REQUIRE(blasShadow == oracle.hit);
            if (oracle.hit) {
                REQUIRE(shadowT == Catch::Approx(oracle.t).margin(1e-4f));
            }
        }
        CHECK(hitCount > 100u);
    };

    verifyMeshVsOracle(cube, 0xC0BE1234u);
    verifyMeshVsOracle(ico, 0x1C05934Eu);
}

TEST_CASE("TriangleMesh::finalize strips invalid indices, pads flat bounds, and auto-generates "
          "smooth normals",
          "[scene][mesh]") {
    using rs::core::Ray;
    using rs::scene::TriangleMesh;

    // Flat quad on y = 0 with no normals, no UVs, and one invalid out-of-range triangle
    TriangleMesh flat;
    flat.positions = {
        {-1.0f, 0.0f, 1.0f},
        {1.0f, 0.0f, 1.0f},
        {1.0f, 0.0f, -1.0f},
        {-1.0f, 0.0f, -1.0f},
    };
    flat.indices = {
        0u, 1u, 2u, 0u, 2u, 3u, 0u, 1u, 99u, // out of range -> must be stripped
    };
    flat.finalize();

    REQUIRE(flat.triangleCount() == 2u);
    CHECK(flat.normals.size() == 4u);
    CHECK(flat.texCoords.size() == 4u);
    CHECK(flat.tangents.size() == 4u);
    CHECK_FALSE(flat.hasTexCoords);
    CHECK_FALSE(flat.hasTangents);
    // Flat Y axis must be padded so slab intersection never misses
    CHECK(flat.localBounds.min.y < 0.0f);
    CHECK(flat.localBounds.max.y > 0.0f);

    for (const glm::vec3& n : flat.normals) {
        CHECK(n.x == Catch::Approx(0.0f).margin(1e-5f));
        CHECK(n.y == Catch::Approx(1.0f).margin(1e-5f));
        CHECK(n.z == Catch::Approx(0.0f).margin(1e-5f));
    }

    const auto hit =
        flat.intersectLocalClosest(Ray{{0.0f, 2.0f, 0.0f}, {0.0f, -1.0f, 0.0f}}, 1e-4f, 100.0f);
    REQUIRE(hit.hit);
    CHECK(hit.t == Catch::Approx(2.0f).margin(1e-5f));
    CHECK(hit.frontFace);
    CHECK(hit.shadingNormal.y == Catch::Approx(1.0f).margin(1e-5f));

    // Empty mesh stays safe on all intersection entrypoints
    TriangleMesh emptyMesh;
    emptyMesh.finalize();
    CHECK(emptyMesh.empty());
    CHECK_FALSE(
        emptyMesh.intersectLocalClosest(Ray{{0.0f, 0.0f, 2.0f}, {0.0f, 0.0f, -1.0f}}, 1e-4f, 100.0f)
            .hit);
    CHECK_FALSE(emptyMesh.intersectLocalAnyHit(Ray{{0.0f, 0.0f, 2.0f}, {0.0f, 0.0f, -1.0f}}, 1e-4f,
                                               100.0f));
    float st = 0.0f;
    bool sf = true;
    CHECK_FALSE(emptyMesh.intersectLocalShadow(Ray{{0.0f, 0.0f, 2.0f}, {0.0f, 0.0f, -1.0f}}, 1e-4f,
                                               100.0f, st, sf));
}

TEST_CASE("Texture valid(), sRGB-to-linear bilinear wrap sampling, equirectangular HDRI "
          "environment sampling, and procedural checkerboard",
          "[scene][texture]") {
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;

    // 1. Validity checks
    Texture emptyTex;
    CHECK_FALSE(emptyTex.valid());
    emptyTex.width = 2u;
    emptyTex.height = 2u;
    CHECK_FALSE(emptyTex.valid()); // missing pixel payload

    // 2. 2x2 sRGB RGBA8 texture verifying exact IEC 61966-2-1 decoding, alpha linearity, bilinear
    //    blending, and wrap/negative UV addressing.
    Texture srgbTex;
    srgbTex.colorSpace = TextureColorSpace::Srgb;
    srgbTex.width = 2u;
    srgbTex.height = 2u;
    // (0,0)=black, (1,0)=mid-gray (128), (0,1)=white, (1,1)=red (255,0,0,128)
    srgbTex.rgba8 = {
        0u,   0u,   0u,   255u, // (0, 0) center uv = (0.25, 0.25)
        128u, 128u, 128u, 255u, // (1, 0) center uv = (0.75, 0.25)
        255u, 255u, 255u, 255u, // (0, 1) center uv = (0.25, 0.75)
        255u, 0u,   0u,   128u, // (1, 1) center uv = (0.75, 0.75)
    };
    REQUIRE(srgbTex.valid());

    // Exact IEC 61966-2-1 decoding for byte 128: ((128/255 + 0.055)/1.055)^2.4 ≈ 0.2158605
    const float expectedMidLinear =
        static_cast<float>(std::pow(((128.0 / 255.0) + 0.055) / 1.055, 2.4));

    const glm::vec4 s00 = srgbTex.sampleBilinear({0.25f, 0.25f});
    CHECK(s00.r == Catch::Approx(0.0f).margin(1e-6f));
    CHECK(s00.a == Catch::Approx(1.0f).margin(1e-6f));

    const glm::vec4 s10 = srgbTex.sampleBilinear({0.75f, 0.25f});
    CHECK(s10.r == Catch::Approx(expectedMidLinear).margin(1e-5f));
    CHECK(s10.g == Catch::Approx(expectedMidLinear).margin(1e-5f));
    CHECK(s10.b == Catch::Approx(expectedMidLinear).margin(1e-5f));
    CHECK(s10.a == Catch::Approx(1.0f).margin(1e-6f));

    // Alpha stays linear (128 / 255 ≈ 0.50196), while R=255 -> 1.0
    const glm::vec4 s11 = srgbTex.sampleBilinear({0.75f, 0.75f});
    CHECK(s11.r == Catch::Approx(1.0f).margin(1e-6f));
    CHECK(s11.g == Catch::Approx(0.0f).margin(1e-6f));
    CHECK(s11.a == Catch::Approx(128.0f / 255.0f).margin(1e-5f));

    // Exact 50/50 bilinear blend between (0,0) and (1,0) at uv=(0.5, 0.25)
    const glm::vec4 midTop = srgbTex.sampleBilinear({0.5f, 0.25f});
    CHECK(midTop.r == Catch::Approx(expectedMidLinear * 0.5f).margin(1e-5f));

    // Wrap & negative UV equivalence: uv + (3, -5) == uv
    const glm::vec4 wrapped = srgbTex.sampleBilinear({-0.25f, -0.75f}); // wraps to (0.75, 0.25)
    CHECK(wrapped.r == Catch::Approx(s10.r).margin(1e-5f));
    CHECK(wrapped.g == Catch::Approx(s10.g).margin(1e-5f));
    CHECK(wrapped.b == Catch::Approx(s10.b).margin(1e-5f));

    const glm::vec4 multiWrap = srgbTex.sampleBilinear({3.75f, -4.25f}); // wraps to (0.75, 0.75)
    CHECK(multiWrap.r == Catch::Approx(s11.r).margin(1e-5f));
    CHECK(multiWrap.a == Catch::Approx(s11.a).margin(1e-5f));

    // Non-finite UV must never produce NaN
    const glm::vec4 nanSample = srgbTex.sampleBilinear(
        {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()});
    CHECK(std::isfinite(nanSample.r));
    CHECK(std::isfinite(nanSample.a));

    // Linear RGBA8 texture must NOT apply sRGB curve
    Texture linTex = srgbTex;
    linTex.colorSpace = TextureColorSpace::Linear;
    const glm::vec4 lin10 = linTex.sampleBilinear({0.75f, 0.25f});
    CHECK(lin10.r == Catch::Approx(128.0f / 255.0f).margin(1e-5f));

    // 3. HDR float equirectangular environment map with distinct poles & azimuth quadrants
    Texture hdri;
    hdri.colorSpace = TextureColorSpace::HdrFloat;
    hdri.width = 4u;
    hdri.height = 3u;
    hdri.rgbFloat.resize(4u * 3u * 3u, 0.0f);
    auto setHdrPixel = [&](uint32_t x, uint32_t y, glm::vec3 c) {
        const size_t base = (static_cast<size_t>(y) * 4u + static_cast<size_t>(x)) * 3u;
        hdri.rgbFloat[base + 0u] = c.r;
        hdri.rgbFloat[base + 1u] = c.g;
        hdri.rgbFloat[base + 2u] = c.b;
    };
    // Row 0 (North pole / +Y zenith): bright HDR sky (0, 0, 10)
    for (uint32_t x = 0u; x < 4u; ++x) {
        setHdrPixel(x, 0u, {0.0f, 0.0f, 10.0f});
    }
    // Row 1 (Equator): 4 distinct HDR colors at u centers 0.125, 0.375, 0.625, 0.875
    setHdrPixel(0u, 1u, {2.0f, 0.0f, 0.0f});
    setHdrPixel(1u, 1u, {0.0f, 4.0f, 0.0f});
    setHdrPixel(2u, 1u, {0.0f, 0.0f, 6.0f});
    setHdrPixel(3u, 1u, {8.0f, 8.0f, 0.0f});
    // Row 2 (South pole / -Y nadir): warm HDR ground (5, 2, 0)
    for (uint32_t x = 0u; x < 4u; ++x) {
        setHdrPixel(x, 2u, {5.0f, 2.0f, 0.0f});
    }
    REQUIRE(hdri.valid());
    REQUIRE(hdri.isHdr());

    // Zenith (+Y) must clamp vertically to row 0 with ZERO bleed from South pole (row 2)!
    const glm::vec3 zenith = hdri.sampleEnvironment({0.0f, 1.0f, 0.0f});
    CHECK(zenith.r == Catch::Approx(0.0f).margin(1e-5f));
    CHECK(zenith.g == Catch::Approx(0.0f).margin(1e-5f));
    CHECK(zenith.b == Catch::Approx(10.0f).margin(1e-5f));

    // Nadir (-Y) must clamp vertically to row 2 with ZERO bleed from North pole (row 0)!
    const glm::vec3 nadir = hdri.sampleEnvironment({0.0f, -1.0f, 0.0f});
    CHECK(nadir.r == Catch::Approx(5.0f).margin(1e-5f));
    CHECK(nadir.g == Catch::Approx(2.0f).margin(1e-5f));
    CHECK(nadir.b == Catch::Approx(0.0f).margin(1e-5f));

    // Equator direction +X -> u = 0.5 -> exact 50/50 blend of pixel 1 (0,4,0) and pixel 2 (0,0,6)
    const glm::vec3 eqPosX = hdri.sampleEnvironment({1.0f, 0.0f, 0.0f}, 0.0f);
    CHECK(eqPosX.r == Catch::Approx(0.0f).margin(1e-5f));
    CHECK(eqPosX.g == Catch::Approx(2.0f).margin(1e-5f));
    CHECK(eqPosX.b == Catch::Approx(3.0f).margin(1e-5f));

    // Rotating +90 deg shifts u from 0.5 to 0.75 -> 50/50 blend of pixel 2 (0,0,6) and pixel 3
    // (8,8,0)
    const glm::vec3 eqPosXRot90 = hdri.sampleEnvironment({1.0f, 0.0f, 0.0f}, 90.0f);
    CHECK(eqPosXRot90.r == Catch::Approx(4.0f).margin(1e-5f));
    CHECK(eqPosXRot90.g == Catch::Approx(4.0f).margin(1e-5f));
    CHECK(eqPosXRot90.b == Catch::Approx(3.0f).margin(1e-5f));

    // Rotating +90 deg on +X must match unrotated +Z (since atan2(1,0)/(2pi)+0.5 == 0.75)
    const glm::vec3 eqPosZ = hdri.sampleEnvironment({0.0f, 0.0f, 1.0f}, 0.0f);
    CHECK(eqPosZ.r == Catch::Approx(eqPosXRot90.r).margin(1e-5f));
    CHECK(eqPosZ.g == Catch::Approx(eqPosXRot90.g).margin(1e-5f));
    CHECK(eqPosZ.b == Catch::Approx(eqPosXRot90.b).margin(1e-5f));

    // 4. Procedural checkerboard
    const Texture checker = Texture::makeCheckerboard(16u, 16u, 4u);
    REQUIRE(checker.valid());
    CHECK(checker.width == 16u);
    CHECK(checker.height == 16u);
    const glm::vec4 cell00 = checker.sampleBilinear({2.0f / 16.0f, 2.0f / 16.0f});
    const glm::vec4 cell10 = checker.sampleBilinear({6.0f / 16.0f, 2.0f / 16.0f});
    CHECK(cell00.r > cell10.r + 0.5f);
}

TEST_CASE("Scene mesh/texture CRUD, duplicateObject zero-copy instancing, syncIdCounters, "
          "equality, and pickScene on transformed PrimitiveType::Mesh",
          "[scene][mesh][picking]") {
    using rs::core::MeshId;
    using rs::core::Ray;
    using rs::core::TextureId;
    using rs::core::Transform;
    using rs::scene::PickOptions;
    using rs::scene::PickResult;
    using rs::scene::pickScene;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::SelectionKind;
    using rs::scene::Texture;
    using rs::scene::TriangleMesh;

    Scene scene;

    // 1. addMesh auto-finalizes an unfinalized mesh
    TriangleMesh rawTri;
    rawTri.name = "Single Tri";
    rawTri.positions = {{-0.5f, -0.5f, 0.0f}, {0.5f, -0.5f, 0.0f}, {0.0f, 0.5f, 0.0f}};
    rawTri.indices = {0u, 1u, 2u};
    REQUIRE(rawTri.blas.empty());
    const MeshId triMeshId = scene.addMesh(std::move(rawTri));
    REQUIRE(triMeshId.valid());
    const auto foundTri = scene.findMesh(triMeshId);
    REQUIRE(foundTri != nullptr);
    CHECK_FALSE(foundTri->blas.empty());
    CHECK_FALSE(foundTri->blas4.empty());

    // 2. Add unit cube mesh + texture asset CRUD
    const MeshId cubeMeshId = scene.addMesh(TriangleMesh::makeUnitCube());
    REQUIRE(cubeMeshId.valid());
    REQUIRE(cubeMeshId != triMeshId);

    const TextureId texId = scene.addTexture(Texture::makeCheckerboard(8u, 8u, 2u));
    REQUIRE(texId.valid());
    REQUIRE(scene.findTexture(texId) != nullptr);
    CHECK(scene.findTexture(texId)->valid());

    // 3. addMeshObject + duplicateObject shares identical shared_ptr<const TriangleMesh>
    const Transform cubeTf{
        glm::vec3{0.0f, 0.0f, 0.0f},
        glm::vec3{0.0f, 45.0f, 0.0f},
        glm::vec3{2.0f, 1.0f, 2.0f},
    };
    const auto objId = scene.addMeshObject(cubeMeshId, "Rotated Mesh Cube", cubeTf);
    REQUIRE(objId.valid());
    const auto* obj = scene.findObject(objId);
    REQUIRE(obj != nullptr);
    CHECK(obj->primitive == PrimitiveType::Mesh);
    CHECK(obj->meshId == cubeMeshId);

    const auto dupId = scene.duplicateObject(objId);
    REQUIRE(dupId.valid());
    const auto* origObj = scene.findObject(objId);
    const auto* dupObj = scene.findObject(dupId);
    REQUIRE(origObj != nullptr);
    REQUIRE(dupObj != nullptr);
    CHECK(dupObj->primitive == PrimitiveType::Mesh);
    CHECK(dupObj->meshId == cubeMeshId);
    CHECK(scene.findMesh(dupObj->meshId).get() == scene.findMesh(origObj->meshId).get());
    CHECK(scene.meshes().size() == 2u); // Zero geometry duplication!

    // 4. Scene equality (pointer fast-path and separate-instance deep equality)
    const Scene copied = scene;
    CHECK(copied == scene);

    Scene deepClone;
    deepClone.addMesh(TriangleMesh::makeUnitCube());
    deepClone.addTexture(Texture::makeCheckerboard(8u, 8u, 2u));
    Scene deepClone2;
    deepClone2.addMesh(TriangleMesh::makeUnitCube());
    deepClone2.addTexture(Texture::makeCheckerboard(8u, 8u, 2u));
    REQUIRE(deepClone.meshes().front().get() != deepClone2.meshes().front().get());
    REQUIRE(deepClone.textures().front().get() != deepClone2.textures().front().get());
    CHECK(deepClone == deepClone2);

    Scene modified = scene;
    CHECK(modified.removeTexture(texId));
    CHECK_FALSE(modified == scene);
    CHECK(modified.findTexture(texId) == nullptr);

    // 5. addMeshWithId / addTextureWithId / syncIdCounters
    auto highMesh = std::make_shared<TriangleMesh>(TriangleMesh::makeIcosphere(1u));
    highMesh->id = MeshId{50u};
    const MeshId addedHighMesh = scene.addMeshWithId(highMesh);
    CHECK(addedHighMesh == MeshId{50u});

    auto highTex = std::make_shared<Texture>(Texture::makeCheckerboard(4u, 4u, 2u));
    highTex->id = TextureId{75u};
    const TextureId addedHighTex = scene.addTextureWithId(highTex);
    CHECK(addedHighTex == TextureId{75u});

    scene.syncIdCounters();
    CHECK(scene.addMesh(TriangleMesh::makeUnitCube()).value == 51u);
    CHECK(scene.addTexture(Texture::makeCheckerboard(4u, 4u, 2u)).value == 76u);

    // 6. pickScene against transformed PrimitiveType::Mesh (non-uniform scale + rotation + offset)
    Scene pickTestScene;
    const MeshId pickCubeId = pickTestScene.addMesh(TriangleMesh::makeUnitCube());
    const Transform targetTf{
        glm::vec3{2.0f, 1.0f, -3.0f},
        glm::vec3{0.0f, 0.0f, 0.0f},
        glm::vec3{2.0f, 4.0f, 1.0f}, // spans x:[1,3], y:[-1,3], z:[-3.5,-2.5]
    };
    const auto meshObjId = pickTestScene.addMeshObject(pickCubeId, "Scaled Cube", targetTf);

    PickOptions opts;
    opts.includeLights = false;
    opts.includeRenderCamera = false;

    // Ray straight along -Z hitting the front face z = -2.5 at distance 7.5 from z = +5.0
    const Ray hitRay{{2.25f, 2.0f, 5.0f}, {0.0f, 0.0f, -1.0f}};
    const PickResult res = pickScene(pickTestScene, hitRay, opts);
    REQUIRE(res.hit());
    CHECK(res.selection.kind == SelectionKind::Object);
    CHECK(res.selection.id == meshObjId.value);
    CHECK(res.distance == Catch::Approx(7.5f).margin(1e-4f));
    CHECK(res.hitPoint.x == Catch::Approx(2.25f).margin(1e-4f));
    CHECK(res.hitPoint.y == Catch::Approx(2.0f).margin(1e-4f));
    CHECK(res.hitPoint.z == Catch::Approx(-2.5f).margin(1e-4f));
    CHECK(res.hitNormal.x == Catch::Approx(0.0f).margin(1e-4f));
    CHECK(res.hitNormal.y == Catch::Approx(0.0f).margin(1e-4f));
    CHECK(res.hitNormal.z == Catch::Approx(1.0f).margin(1e-4f));

    // Rotate 45 deg around Y and scale non-uniformly: ray along -Z hits front edge at exact
    // transformed distance and produces a unit normal facing the ray.
    pickTestScene.findObject(meshObjId)->transform = Transform{
        glm::vec3{0.0f, 0.0f, 0.0f},
        glm::vec3{0.0f, 45.0f, 0.0f},
        glm::vec3{2.0f, 1.0f, 2.0f},
    };
    const Ray rotRay{{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, -1.0f}};
    const PickResult rotRes = pickScene(pickTestScene, rotRay, opts);
    REQUIRE(rotRes.hit());
    CHECK(rotRes.selection.id == meshObjId.value);
    // 2x2 cube rotated 45 deg has front corner at z = +sqrt(2) -> distance = 5 - sqrt(2)
    CHECK(rotRes.distance == Catch::Approx(5.0f - std::sqrt(2.0f)).margin(1e-3f));
    CHECK(glm::length(rotRes.hitNormal) == Catch::Approx(1.0f).margin(1e-4f));
    CHECK(glm::dot(rotRes.hitNormal, rotRay.dir) < 0.0f);

    // Miss ray and invisible mesh handling
    CHECK_FALSE(
        pickScene(pickTestScene, Ray{{10.0f, 0.0f, 5.0f}, {0.0f, 0.0f, -1.0f}}, opts).hit());
    pickTestScene.findObject(meshObjId)->visible = false;
    CHECK_FALSE(pickScene(pickTestScene, rotRay, opts).hit());

    // PrimitiveType::Mesh in intersectUnitPrimitive / intersectUnitPrimitiveShadow misses cleanly
    CHECK_FALSE(rs::scene::intersectUnitPrimitive(PrimitiveType::Mesh, rotRay, 1e-4f, 100.0f).hit);
    float shadowT = 0.0f;
    bool shadowFront = true;
    CHECK_FALSE(rs::scene::intersectUnitPrimitiveShadow(PrimitiveType::Mesh, rotRay, 1e-4f, 100.0f,
                                                        shadowT, shadowFront));
}

TEST_CASE("Audit Wave 1: Tiny triangles, watertight far origins, silhouette normals, finalize "
          "idempotency, icosphere UV seam, checkerboard overflow, and Scene ID safety",
          "[scene][mesh][texture][audit]") {
    using rs::core::Ray;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TriangleMesh;

    SECTION("C1-002: Small-unit triangles (1e-4 edges) hit cleanly in scalar & SIMD, Inf det "
            "rejected") {
        TriangleMesh tiny;
        tiny.positions = {
            {0.0f, 0.0f, 0.0f},
            {1e-4f, 0.0f, 0.0f},
            {0.0f, 1e-4f, 0.0f},
        };
        tiny.indices = {0u, 1u, 2u};
        tiny.finalize();

        const Ray ray{glm::vec3{2e-5f, 2e-5f, 1.0f}, glm::vec3{0.0f, 0.0f, -1.0f}};
        float t = 0.0f, u = 0.0f, v = 0.0f;
        REQUIRE(TriangleMesh::intersectTriangle(ray, tiny.positions[0], tiny.positions[1],
                                                tiny.positions[2], 1e-5f, 10.0f, t, u, v));
        CHECK(t == Catch::Approx(1.0f).margin(1e-5f));

        const auto hit = tiny.intersectLocalClosest(ray, 1e-5f, 10.0f);
        REQUIRE(hit.hit);
        CHECK(hit.t == Catch::Approx(1.0f).margin(1e-5f));
        CHECK(hit.geometricNormal.z == Catch::Approx(1.0f).margin(1e-4f));

        // Infinite ray direction must never fabricate a hit at t == 0.
        const float kInf = std::numeric_limits<float>::infinity();
        const Ray infRay{glm::vec3{0.0f, 0.0f, 1.0f}, glm::vec3{0.0f, 0.0f, -kInf}};
        CHECK_FALSE(tiny.intersectLocalClosest(infRay, 0.0f, 10.0f).hit);
    }

    SECTION(
        "C1-012: Shared triangle edge stays watertight from far orthographic origin (z = 5000)") {
        // Two coplanar triangles sharing diagonal x == y on z = 0.
        TriangleMesh quad;
        quad.positions = {
            {-1.0f, -1.0f, 0.0f},
            {1.0f, -1.0f, 0.0f},
            {1.0f, 1.0f, 0.0f},
            {-1.0f, 1.0f, 0.0f},
        };
        quad.indices = {0u, 1u, 2u, 0u, 2u, 3u};
        quad.finalize();

        for (int i = -10; i <= 10; ++i) {
            const float c = static_cast<float>(i) * 0.073f;
            const Ray farRay{glm::vec3{c, c, 5000.0f}, glm::vec3{0.0f, 0.0f, -1.0f}};
            const auto hit = quad.intersectLocalClosest(farRay, 1e-4f, 10000.0f);
            REQUIRE(hit.hit);
            CHECK(hit.t == Catch::Approx(5000.0f).margin(1e-2f));
        }
    }

    SECTION(
        "C1-020: Grazing silhouette shading normal is bent rather than flipped inside surface") {
        TriangleMesh tri;
        tri.positions = {
            {0.0f, 0.0f, 0.0f},
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
        };
        // Geometric normal is +Z; smooth vertex normals tilt strongly toward +X (+0.85, 0, +0.527).
        const glm::vec3 tilted = glm::normalize(glm::vec3{0.9f, 0.0f, 0.4359f});
        tri.normals = {tilted, tilted, tilted};
        tri.indices = {0u, 1u, 2u};
        tri.finalize();

        // Grazing ray coming from (-X, +Z) toward (+X, -Z): dot(ray.dir, geomN) < 0 (front face!),
        // but dot(ray.dir, tilted) > 0! Bent shading normal must still face +Z (dot(shadeN, geomN)
        // > 0).
        const Ray grazing{glm::vec3{-2.0f, 0.25f, 0.4f},
                          glm::normalize(glm::vec3{2.25f, 0.0f, -0.4f})};
        const auto hit = tri.intersectLocalClosest(grazing, 1e-4f, 100.0f);
        REQUIRE(hit.hit);
        CHECK(hit.frontFace);
        CHECK(glm::dot(hit.shadingNormal, grazing.dir) <= 1e-5f);
        CHECK(glm::dot(hit.shadingNormal, hit.geometricNormal) > 0.0f);
    }

    SECTION("C1-027: TriangleMesh::finalize() is strictly idempotent") {
        TriangleMesh noUv;
        noUv.positions = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        noUv.indices = {0u, 1u, 2u};
        noUv.finalize();
        REQUIRE_FALSE(noUv.hasTexCoords);
        REQUIRE_FALSE(noUv.hasTangents);

        noUv.finalize();
        CHECK_FALSE(noUv.hasTexCoords);
        CHECK_FALSE(noUv.hasTangents);
    }

    SECTION(
        "C1-028: makeIcosphere splits longitude UV seam cleanly (no triangle spans > 0.5 in U)") {
        const TriangleMesh ico = TriangleMesh::makeIcosphere(2u);
        for (uint32_t t = 0u; t < ico.triangleCount(); ++t) {
            const float u0 = ico.texCoords[ico.indices[t * 3u + 0u]].x;
            const float u1 = ico.texCoords[ico.indices[t * 3u + 1u]].x;
            const float u2 = ico.texCoords[ico.indices[t * 3u + 2u]].x;
            const float span = std::max({u0, u1, u2}) - std::min({u0, u1, u2});
            CHECK(span <= 0.55f);
        }
    }

    SECTION("C1-009: Texture::makeCheckerboard guards width*height*4 multiplication overflow") {
        const Texture overflowed = Texture::makeCheckerboard(0x80000000u, 0x80000000u, 8u);
        CHECK_FALSE(overflowed.valid());
    }

    SECTION("C1-008: Scene guards UINT64_MAX ID wrap, scrubs dangling refs on remove, and prunes "
            "orphaned assets") {
        Scene scene;
        rs::scene::SceneObject maxObj;
        maxObj.id = rs::core::ObjectId{std::numeric_limits<uint64_t>::max()};
        maxObj.name = "MaxID";
        scene.addObjectWithId(maxObj);
        scene.syncIdCounters();

        const auto nextId = scene.addObject(rs::scene::PrimitiveType::Sphere, "AfterMax");
        CHECK(nextId.valid());
        CHECK(nextId.value != 0u);
        CHECK(nextId != maxObj.id);

        // Removing a texture must scrub references on materials & environment map so ID cannot
        // hijack.
        const auto texId = scene.addTexture(Texture::makeCheckerboard(4u, 4u, 2u));
        scene.materials().front().albedoTextureId = texId;
        scene.renderSettings().environmentTextureId = texId;
        REQUIRE(scene.removeTexture(texId));
        CHECK_FALSE(scene.materials().front().albedoTextureId.valid());
        CHECK_FALSE(scene.renderSettings().environmentTextureId.valid());

        // pruneUnreferencedAssets reclaims orphaned meshes & textures while keeping live assets.
        const auto liveMeshId = scene.addMesh(TriangleMesh::makeUnitCube());
        const auto orphanMeshId = scene.addMesh(TriangleMesh::makeUnitCube());
        const auto liveTexId = scene.addTexture(Texture::makeCheckerboard(4u, 4u, 2u));
        const auto orphanTexId = scene.addTexture(Texture::makeCheckerboard(4u, 4u, 2u));
        scene.addMeshObject(liveMeshId, "LiveMesh");
        scene.materials().front().albedoTextureId = liveTexId;

        const size_t pruned = scene.pruneUnreferencedAssets();
        CHECK(pruned == 2u);
        CHECK(scene.findMesh(liveMeshId) != nullptr);
        CHECK(scene.findMesh(orphanMeshId) == nullptr);
        CHECK(scene.findTexture(liveTexId) != nullptr);
        CHECK(scene.findTexture(orphanTexId) == nullptr);
    }
}
