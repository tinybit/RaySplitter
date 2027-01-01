#include "core/math.hpp"
#include "core/simd.hpp"
#include "render/registry.hpp"
#include "render/render_engine.hpp"
#include "scene/bvh.hpp"
#include "scene/bvh4.hpp"
#include "scene/framebuffer.hpp"
#include "scene/primitive.hpp"
#include "scene/scene.hpp"

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

struct TestSphere {
    glm::vec3 center{0.0f};
    float radius = 0.5f;

    [[nodiscard]] rs::core::Aabb bounds() const noexcept {
        return rs::core::Aabb{center - glm::vec3{radius}, center + glm::vec3{radius}};
    }

    [[nodiscard]] bool intersect(const rs::core::Ray& ray, float tMin, float tMax,
                                 float& outT) const noexcept {
        const glm::vec3 oc = ray.origin - center;
        const float a = glm::dot(ray.dir, ray.dir);
        const float h = glm::dot(oc, ray.dir);
        const float c = glm::dot(oc, oc) - radius * radius;
        const float disc = h * h - a * c;
        if (disc < 0.0f) {
            return false;
        }
        const float sqrtDisc = std::sqrt(disc);
        float t = (-h - sqrtDisc) / a;
        if (t < tMin || t >= tMax) {
            t = (-h + sqrtDisc) / a;
            if (t < tMin || t >= tMax) {
                return false;
            }
        }
        outT = t;
        return true;
    }
};

uint32_t nextU32(uint32_t& state) noexcept {
    state = state * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float nextUnitFloat(uint32_t& state) noexcept {
    return static_cast<float>(nextU32(state) >> 8u) * (1.0f / 16777216.0f);
}

} // namespace

TEST_CASE("Bvh handles empty, single, invalid, and degenerate identical-centroid bounds cleanly",
          "[scene][bvh]") {
    using rs::core::Aabb;
    using rs::core::Ray;
    using rs::scene::Bvh;

    // 1. Empty build
    Bvh emptyBvh;
    emptyBvh.build({});
    CHECK(emptyBvh.empty());
    CHECK(emptyBvh.stats().nodeCount == 0u);
    float bestT = 100.0f;
    emptyBvh.traverseClosest(Ray{{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, -1.0f}}, 1e-4f, bestT,
                             [](uint32_t, float&) {});
    CHECK(bestT == 100.0f);
    CHECK_FALSE(emptyBvh.traverseAnyHit(Ray{{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, -1.0f}}, 1e-4f, 100.0f,
                                        [](uint32_t) { return true; }));

    // 2. Mixed invalid + single valid AABB
    const std::vector<Aabb> singleBounds = {
        Aabb{}, // invalid default AABB
        Aabb{glm::vec3{-1.0f}, glm::vec3{1.0f}},
    };
    Bvh singleBvh;
    singleBvh.build(singleBounds);
    REQUIRE_FALSE(singleBvh.empty());
    CHECK(singleBvh.stats().primitiveCount == 1u);
    CHECK(singleBvh.stats().leafCount == 1u);

    uint32_t visitedIdx = 999u;
    singleBvh.traverseClosest(Ray{{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, -1.0f}}, 1e-4f, bestT,
                              [&](uint32_t idx, float& t) {
                                  visitedIdx = idx;
                                  t = 4.0f;
                              });
    CHECK(visitedIdx == 1u);
    CHECK(bestT == Catch::Approx(4.0f));

    // 3. Pathological: 50 concentric boxes sharing identical centroid (0, 0, 0)
    std::vector<Aabb> concentric;
    concentric.reserve(50);
    for (int i = 1; i <= 50; ++i) {
        const float half = static_cast<float>(i) * 0.1f;
        concentric.push_back(Aabb{glm::vec3{-half}, glm::vec3{half}});
    }
    Bvh degenBvh;
    degenBvh.build(concentric);
    REQUIRE_FALSE(degenBvh.empty());
    CHECK(degenBvh.stats().primitiveCount == 50u);

    uint32_t visitedCount = 0;
    bestT = 100.0f;
    degenBvh.traverseClosest(Ray{{0.0f, 0.0f, 10.0f}, {0.0f, 0.0f, -1.0f}}, 1e-4f, bestT,
                             [&](uint32_t, float&) { ++visitedCount; });
    CHECK(visitedCount == 50u);
}

TEST_CASE("Bvh cardinal axis-parallel rays on exact AABB faces are watertight and NaN-free",
          "[scene][bvh]") {
    using rs::core::Aabb;
    using rs::core::Ray;
    using rs::scene::Bvh;

    const std::vector<Aabb> boxes = {
        Aabb{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{2.0f, 2.0f, 2.0f}},
        Aabb{glm::vec3{4.0f, 0.0f, 0.0f}, glm::vec3{6.0f, 2.0f, 2.0f}},
    };

    Bvh bvh;
    bvh.build(boxes, rs::scene::BvhBuildOptions{.maxLeafPrimitives = 1});
    REQUIRE_FALSE(bvh.empty());

    // Ray sits exactly on y = 0, z = 0 boundary edge and travels purely along +X (dir.y = dir.z =
    // 0).
    const Ray edgeRay{glm::vec3{-3.0f, 0.0f, 0.0f}, glm::vec3{1.0f, 0.0f, 0.0f}};
    uint32_t hits = 0;
    float bestT = std::numeric_limits<float>::infinity();
    bvh.traverseClosest(edgeRay, 1e-4f, bestT, [&](uint32_t, float&) { ++hits; });
    CHECK(hits == 2u);

    // Parallel ray strictly outside (y = -0.01) must never false-hit.
    const Ray missRay{glm::vec3{-3.0f, -0.01f, 0.0f}, glm::vec3{1.0f, 0.0f, 0.0f}};
    CHECK_FALSE(bvh.traverseAnyHit(missRay, 1e-4f, std::numeric_limits<float>::infinity(),
                                   [](uint32_t) { return true; }));
}

TEST_CASE("Bvh closest-hit and any-hit match brute-force oracle across 500 random spheres and "
          "1,000 rays",
          "[scene][bvh]") {
    using rs::core::Aabb;
    using rs::core::Ray;
    using rs::scene::Bvh;

    uint32_t rng = 0xC0FFEE42u;
    constexpr size_t kSphereCount = 500;
    std::vector<TestSphere> spheres;
    std::vector<Aabb> bounds;
    spheres.reserve(kSphereCount);
    bounds.reserve(kSphereCount);

    for (size_t i = 0; i < kSphereCount; ++i) {
        TestSphere s;
        s.center =
            glm::vec3{(nextUnitFloat(rng) - 0.5f) * 40.0f, (nextUnitFloat(rng) - 0.5f) * 20.0f,
                      (nextUnitFloat(rng) - 0.5f) * 40.0f};
        s.radius = 0.25f + nextUnitFloat(rng) * 1.25f;
        spheres.push_back(s);
        bounds.push_back(s.bounds());
    }

    Bvh bvh;
    bvh.build(bounds);
    REQUIRE_FALSE(bvh.empty());
    CHECK(bvh.stats().primitiveCount == kSphereCount);
    CHECK(bvh.stats().maxDepth > 1u);
    CHECK(bvh.stats().maxDepth <= 32u);

    constexpr float kTMin = 1e-4f;
    for (int r = 0; r < 1000; ++r) {
        const glm::vec3 origin{(nextUnitFloat(rng) - 0.5f) * 50.0f,
                               (nextUnitFloat(rng) - 0.5f) * 25.0f,
                               (nextUnitFloat(rng) - 0.5f) * 50.0f};
        glm::vec3 dir{(nextUnitFloat(rng) - 0.5f) * 2.0f, (nextUnitFloat(rng) - 0.5f) * 2.0f,
                      (nextUnitFloat(rng) - 0.5f) * 2.0f};
        const float len = glm::length(dir);
        dir = (len > 1e-5f) ? (dir / len) : glm::vec3{0.0f, 0.0f, -1.0f};
        const Ray ray{origin, dir};

        // Brute-force oracle
        float oracleT = std::numeric_limits<float>::infinity();
        uint32_t oracleIdx = std::numeric_limits<uint32_t>::max();
        for (uint32_t i = 0; i < static_cast<uint32_t>(kSphereCount); ++i) {
            float hitT = 0.0f;
            if (spheres[i].intersect(ray, kTMin, oracleT, hitT)) {
                oracleT = hitT;
                oracleIdx = i;
            }
        }

        // BVH closest-hit
        float bvhT = std::numeric_limits<float>::infinity();
        uint32_t bvhIdx = std::numeric_limits<uint32_t>::max();
        bvh.traverseClosest(ray, kTMin, bvhT, [&](uint32_t idx, float& currentBestT) {
            float hitT = 0.0f;
            if (spheres[idx].intersect(ray, kTMin, currentBestT, hitT)) {
                currentBestT = hitT;
                bvhIdx = idx;
            }
        });

        REQUIRE(bvhIdx == oracleIdx);
        if (oracleIdx != std::numeric_limits<uint32_t>::max()) {
            REQUIRE(bvhT == Catch::Approx(oracleT).margin(1e-5f));
        }

        // BVH any-hit occlusion vs oracle within bounded distance 18.0
        constexpr float kShadowMaxT = 18.0f;
        const bool oracleOccluded =
            (oracleIdx != std::numeric_limits<uint32_t>::max() && oracleT < kShadowMaxT);
        const bool bvhOccluded = bvh.traverseAnyHit(ray, kTMin, kShadowMaxT, [&](uint32_t idx) {
            float hitT = 0.0f;
            return spheres[idx].intersect(ray, kTMin, kShadowMaxT, hitT);
        });
        REQUIRE(bvhOccluded == oracleOccluded);
    }
}

TEST_CASE("WhittedCpuEngine SAH BVH matches O(N) linear scan bit-for-bit on a 200-object mixed "
          "scene",
          "[render][whitted][bvh]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::ReconstructionFilter;
    using rs::scene::Scene;

    Scene scene;

    Material floorMat;
    floorMat.albedo = glm::vec3{0.55f, 0.58f, 0.62f};
    floorMat.reflectivity = 0.25f;
    const auto floorId = scene.addMaterial(floorMat);

    Material opaqueMat;
    opaqueMat.albedo = glm::vec3{0.80f, 0.30f, 0.25f};
    opaqueMat.reflectivity = 0.20f;
    const auto opaqueId = scene.addMaterial(opaqueMat);

    Material glassMat;
    glassMat.albedo = glm::vec3{0.90f, 0.96f, 1.0f};
    glassMat.transmission = 0.90f;
    glassMat.ior = 1.5f;
    const auto glassId = scene.addMaterial(glassMat);

    scene.addObject(PrimitiveType::Plane, "Floor",
                    Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{30.0f, 1.0f, 30.0f}},
                    floorId);

    constexpr std::array<PrimitiveType, 4> kPrims = {
        PrimitiveType::Sphere,
        PrimitiveType::Box,
        PrimitiveType::Cylinder,
        PrimitiveType::Cone,
    };
    uint32_t rng = 0x5150u;
    for (uint32_t i = 0; i < 200; ++i) {
        const uint32_t gx = i % 15u;
        const uint32_t gz = i / 15u;
        const float s = 0.4f + nextUnitFloat(rng) * 0.4f;
        Transform tf;
        tf.position = glm::vec3{static_cast<float>(gx) * 1.2f - 8.4f, s * 0.5f,
                                static_cast<float>(gz) * 1.2f - 8.4f};
        tf.rotationDeg = glm::vec3{0.0f, nextUnitFloat(rng) * 360.0f, 0.0f};
        tf.scale = glm::vec3{s};
        const auto matId = (i % 6u == 0u) ? glassId : opaqueId;
        scene.addObject(kPrims[i % kPrims.size()], "P" + std::to_string(i), tf, matId);
    }

    const auto sunId = scene.addLight(
        LightType::Directional, "Sun",
        Transform{glm::vec3{5.0f, 10.0f, 5.0f}, glm::vec3{-45.0f, 35.0f, 0.0f}, glm::vec3{1.0f}});
    if (auto* sun = scene.findLight(sunId)) {
        sun->intensity = 1.5f;
    }

    auto& cam = scene.renderCamera();
    cam.position = glm::vec3{11.0f, 8.0f, 12.0f};
    cam.target = glm::vec3{0.0f, 0.5f, 0.0f};

    const auto snapshot = SceneSnapshot::buildFromScene(scene);
    REQUIRE_FALSE(snapshot->bvh.empty());
    CHECK(snapshot->bvh.stats().primitiveCount == 201u);

    RenderConfig cfg;
    cfg.width = 160;
    cfg.height = 100;
    cfg.samplesPerPixel = 4;
    cfg.reconstructionFilter = ReconstructionFilter::Mitchell;
    cfg.adaptiveSampling = false;
    cfg.maxDepth = 4;
    cfg.threadCount = 4;

    auto renderOnce = [&](bool useBvh, Framebuffer& fb) {
        cfg.useBvh = useBvh;
        auto engRes = rs::render::createRenderEngine("whitted_cpu");
        REQUIRE(engRes.isOk());
        auto eng = std::move(engRes).value();
        REQUIRE(eng->startRender(snapshot, cfg, fb).isOk());
        eng->wait();
        REQUIRE(eng->progress().state == RenderState::Completed);
        return eng->progress().raysCast;
    };

    Framebuffer fbBvh;
    Framebuffer fbLinear;
    const uint64_t raysBvh = renderOnce(true, fbBvh);
    const uint64_t raysLin = renderOnce(false, fbLinear);
    CHECK(raysBvh == raysLin);

    std::vector<uint8_t> rgbaBvh;
    std::vector<uint8_t> rgbaLinear;
    uint32_t w1 = 0, h1 = 0, w2 = 0, h2 = 0;
    REQUIRE(fbBvh.copyRgba8(rgbaBvh, w1, h1));
    REQUIRE(fbLinear.copyRgba8(rgbaLinear, w2, h2));
    CHECK(w1 == w2);
    CHECK(h1 == h2);
    CHECK(rgbaBvh == rgbaLinear);
}

TEST_CASE("SIMD intersect4Aabbs matches scalar Bvh::intersectAabb across 1,000 random and "
          "cardinal rays",
          "[core][simd][bvh4]") {
    using rs::core::Aabb;
    using rs::core::Ray;
    using rs::core::simd::Aabb4Block;
    using rs::scene::Bvh;

    uint32_t rng = 0xDEADBEEFu;
    // Test partial block (3 valid lanes, 1 unused lane) to prove validMask strictly suppresses
    // unused slots regardless of ray origin/direction.
    std::array<Aabb, 3> boxes = {{
        Aabb{glm::vec3{-2.0f, -1.0f, -3.0f}, glm::vec3{0.5f, 2.0f, 1.0f}},
        Aabb{glm::vec3{1.0f, 0.0f, -1.0f}, glm::vec3{4.0f, 3.0f, 2.5f}},
        Aabb{glm::vec3{-0.5f, -0.5f, -0.5f}, glm::vec3{0.5f, 0.5f, 0.5f}},
    }};

    Aabb4Block blk{};
    blk.validMask = 0b0111u;
    for (int i = 0; i < 4; ++i) {
        if (i < 3) {
            blk.minX[i] = boxes[static_cast<size_t>(i)].min.x;
            blk.maxX[i] = boxes[static_cast<size_t>(i)].max.x;
            blk.minY[i] = boxes[static_cast<size_t>(i)].min.y;
            blk.maxY[i] = boxes[static_cast<size_t>(i)].max.y;
            blk.minZ[i] = boxes[static_cast<size_t>(i)].min.z;
            blk.maxZ[i] = boxes[static_cast<size_t>(i)].max.z;
        } else {
            blk.minX[i] = blk.maxX[i] = blk.minY[i] = blk.maxY[i] = blk.minZ[i] = blk.maxZ[i] =
                0.0f;
        }
    }

    auto verifyRay = [&](const Ray& ray, float tMin, float tMax) {
        const Bvh::RaySlabData slab = Bvh::makeRaySlabData(ray);
        alignas(16) float tNear4[4]{};
        const uint32_t simdMask = rs::core::simd::intersect4Aabbs(
            slab.origin, slab.invDir, slab.zeroAxisMask, blk.minX, blk.maxX, blk.minY, blk.maxY,
            blk.minZ, blk.maxZ, blk.validMask, tMin, tMax, tNear4);

        // Unused lane 3 must NEVER hit.
        REQUIRE((simdMask & 8u) == 0u);

        for (int i = 0; i < 3; ++i) {
            float scalarTNear = 0.0f;
            const bool scalarHit =
                Bvh::intersectAabb(slab, boxes[static_cast<size_t>(i)].min,
                                   boxes[static_cast<size_t>(i)].max, tMin, tMax, scalarTNear);
            const bool simdHit = ((simdMask & (1u << i)) != 0u);
            REQUIRE(simdHit == scalarHit);
            if (scalarHit) {
                REQUIRE(tNear4[i] == Catch::Approx(scalarTNear).margin(1e-5f));
            }
        }
    };

    // Cardinal axis-aligned rays including exact face/origin hits.
    verifyRay(Ray{{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}}, 1e-4f, 100.0f);
    verifyRay(Ray{{-5.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}}, 1e-4f, 100.0f);
    verifyRay(Ray{{2.0f, -5.0f, 1.0f}, {0.0f, 1.0f, 0.0f}}, 1e-4f, 100.0f);
    verifyRay(Ray{{0.0f, 0.0f, -10.0f}, {0.0f, 0.0f, 1.0f}}, 1e-4f, 100.0f);

    for (int r = 0; r < 1000; ++r) {
        const glm::vec3 origin{(nextUnitFloat(rng) - 0.5f) * 12.0f,
                               (nextUnitFloat(rng) - 0.5f) * 12.0f,
                               (nextUnitFloat(rng) - 0.5f) * 12.0f};
        glm::vec3 dir{(nextUnitFloat(rng) - 0.5f) * 2.0f, (nextUnitFloat(rng) - 0.5f) * 2.0f,
                      (nextUnitFloat(rng) - 0.5f) * 2.0f};
        const float len = glm::length(dir);
        dir = (len > 1e-5f) ? (dir / len) : glm::vec3{0.0f, 0.0f, -1.0f};
        verifyRay(Ray{origin, dir}, 1e-4f, 25.0f);
    }
}

TEST_CASE("4-wide SIMD Bvh4 matches brute-force oracle across 500 spheres, cuts depth in half, "
          "and handles edge cases",
          "[scene][bvh4][simd]") {
    using rs::core::Aabb;
    using rs::core::Ray;
    using rs::scene::Bvh;
    using rs::scene::Bvh4;

    // 1. Empty & single primitive
    {
        Bvh b2;
        Bvh4 b4;
        b4.buildFromBvh2(b2);
        CHECK(b4.empty());

        const std::vector<Aabb> one = {Aabb{glm::vec3{-1.0f}, glm::vec3{1.0f}}};
        b2.build(one);
        b4.buildFromBvh2(b2);
        REQUIRE_FALSE(b4.empty());
        CHECK(b4.stats().primitiveCount == 1u);
        uint32_t hitIdx = 999u;
        float bestT = 100.0f;
        b4.traverseClosest(Ray{{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, -1.0f}}, 1e-4f, bestT,
                           [&](uint32_t idx, float& t) {
                               hitIdx = idx;
                               t = 4.0f;
                           });
        CHECK(hitIdx == 0u);
        CHECK(bestT == Catch::Approx(4.0f));
    }

    // 2. 500 random spheres + 1,000 rays vs brute-force oracle
    uint32_t rng = 0xB4B44444u;
    constexpr size_t kSphereCount = 500;
    std::vector<TestSphere> spheres;
    std::vector<Aabb> bounds;
    spheres.reserve(kSphereCount);
    bounds.reserve(kSphereCount);
    for (size_t i = 0; i < kSphereCount; ++i) {
        TestSphere s;
        s.center =
            glm::vec3{(nextUnitFloat(rng) - 0.5f) * 40.0f, (nextUnitFloat(rng) - 0.5f) * 20.0f,
                      (nextUnitFloat(rng) - 0.5f) * 40.0f};
        s.radius = 0.25f + nextUnitFloat(rng) * 1.25f;
        spheres.push_back(s);
        bounds.push_back(s.bounds());
    }

    Bvh bvh2;
    bvh2.build(bounds,
               rs::scene::BvhBuildOptions{.maxLeafPrimitives = 1, .intersectionCost = 6.0f});
    Bvh4 bvh4;
    bvh4.buildFromBvh2(bvh2);
    REQUIRE_FALSE(bvh4.empty());
    CHECK(bvh4.stats().primitiveCount == kSphereCount);
    // 4-wide collapse must strictly reduce tree depth compared to binary BVH2.
    CHECK(bvh4.stats().maxDepth < bvh2.stats().maxDepth);

    constexpr float kTMin = 1e-4f;
    for (int r = 0; r < 1000; ++r) {
        const glm::vec3 origin{(nextUnitFloat(rng) - 0.5f) * 50.0f,
                               (nextUnitFloat(rng) - 0.5f) * 25.0f,
                               (nextUnitFloat(rng) - 0.5f) * 50.0f};
        glm::vec3 dir{(nextUnitFloat(rng) - 0.5f) * 2.0f, (nextUnitFloat(rng) - 0.5f) * 2.0f,
                      (nextUnitFloat(rng) - 0.5f) * 2.0f};
        const float len = glm::length(dir);
        dir = (len > 1e-5f) ? (dir / len) : glm::vec3{0.0f, 0.0f, -1.0f};
        const Ray ray{origin, dir};

        float oracleT = std::numeric_limits<float>::infinity();
        uint32_t oracleIdx = std::numeric_limits<uint32_t>::max();
        for (uint32_t i = 0; i < static_cast<uint32_t>(kSphereCount); ++i) {
            float hitT = 0.0f;
            if (spheres[i].intersect(ray, kTMin, oracleT, hitT)) {
                oracleT = hitT;
                oracleIdx = i;
            }
        }

        float bvh4T = std::numeric_limits<float>::infinity();
        uint32_t bvh4Idx = std::numeric_limits<uint32_t>::max();
        bvh4.traverseClosest(ray, kTMin, bvh4T, [&](uint32_t idx, float& currentBestT) {
            float hitT = 0.0f;
            if (spheres[idx].intersect(ray, kTMin, currentBestT, hitT)) {
                currentBestT = hitT;
                bvh4Idx = idx;
            }
        });

        REQUIRE(bvh4Idx == oracleIdx);
        if (oracleIdx != std::numeric_limits<uint32_t>::max()) {
            REQUIRE(bvh4T == Catch::Approx(oracleT).margin(1e-5f));
        }

        constexpr float kShadowMaxT = 18.0f;
        const bool oracleOccluded =
            (oracleIdx != std::numeric_limits<uint32_t>::max() && oracleT < kShadowMaxT);
        const bool bvh4Occluded = bvh4.traverseAnyHit(ray, kTMin, kShadowMaxT, [&](uint32_t idx) {
            float hitT = 0.0f;
            return spheres[idx].intersect(ray, kTMin, kShadowMaxT, hitT);
        });
        REQUIRE(bvh4Occluded == oracleOccluded);
    }
}

TEST_CASE("Audit Wave 1: Bvh/Bvh4 stack depth, >65535 coincident leaves, NaN/Inf slab rays, and "
          "negative-tExit slab padding",
          "[scene][bvh][bvh4][audit]") {
    using rs::core::Aabb;
    using rs::core::Ray;
    using rs::scene::Bvh;
    using rs::scene::Bvh4;

    SECTION("C1-006: >65,535 coincident-centroid primitives never truncate in Bvh4") {
        constexpr uint32_t kCount = 70000u;
        std::vector<Aabb> boxes(kCount, Aabb{glm::vec3{-1.0f}, glm::vec3{1.0f}});
        Bvh bvh2;
        bvh2.build(boxes);
        Bvh4 bvh4;
        bvh4.buildFromBvh2(bvh2);

        REQUIRE(bvh2.stats().primitiveCount == kCount);
        REQUIRE(bvh4.stats().primitiveCount == kCount);

        uint32_t visited = 0u;
        float bestT = 100.0f;
        bvh4.traverseClosest(Ray{{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, -1.0f}}, 1e-4f, bestT,
                             [&](uint32_t, float&) { ++visited; });
        CHECK(visited == kCount);
    }

    SECTION("C1-016 & C1-025: NaN rays never false-hit AABBs and negative tExit intervals expand") {
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();
        const Ray nanRay{glm::vec3{kNan, 0.0f, 0.0f}, glm::vec3{0.0f, 0.0f, -1.0f}};
        const Bvh::RaySlabData nanSlab = Bvh::makeRaySlabData(nanRay);
        float tNear = 0.0f;
        CHECK_FALSE(
            Bvh::intersectAabb(nanSlab, glm::vec3{-1.0f}, glm::vec3{1.0f}, 0.0f, 100.0f, tNear));

        alignas(16) const float minX[4] = {-1.0f, 0.0f, 0.0f, 0.0f};
        alignas(16) const float maxX[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        alignas(16) const float minY[4] = {-1.0f, 0.0f, 0.0f, 0.0f};
        alignas(16) const float maxY[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        alignas(16) const float minZ[4] = {-1.0f, 0.0f, 0.0f, 0.0f};
        alignas(16) const float maxZ[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        alignas(16) float outT[4]{};
        CHECK(rs::core::simd::intersect4Aabbs(nanSlab.origin, nanSlab.invDir, nanSlab.zeroAxisMask,
                                              minX, maxX, minY, maxY, minZ, maxZ, 0b0001u, 0.0f,
                                              100.0f, outT) == 0u);

        // +Inf tEnter must not false-hit when tMax == +Inf.
        const Ray overflowRay{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{1e-14f, 1e-14f, 1e-14f}};
        const Bvh::RaySlabData overflowSlab = Bvh::makeRaySlabData(overflowRay);
        CHECK_FALSE(Bvh::intersectAabb(overflowSlab, glm::vec3{1e30f}, glm::vec3{2e30f}, 0.0f, kInf,
                                       tNear));

        // Negative-tExit exact-touching box must not shrink inward and miss!
        const Ray negRay{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{1.0f, 1.0f, 1.0f}};
        const Bvh::RaySlabData negSlab = Bvh::makeRaySlabData(negRay);
        CHECK(
            Bvh::intersectAabb(negSlab, glm::vec3{-2.0f}, glm::vec3{-2.0f}, -10.0f, -1.0f, tNear));
    }

    SECTION("C1-007: Bvh::build handles extreme finite coordinates without SAH binning UB") {
        std::vector<Aabb> extremeBoxes = {
            Aabb{glm::vec3{-2e38f, -1.0f, -1.0f}, glm::vec3{-1e38f, 1.0f, 1.0f}},
            Aabb{glm::vec3{1e38f, -1.0f, -1.0f}, glm::vec3{2e38f, 1.0f, 1.0f}},
            Aabb{glm::vec3{-1.0f}, glm::vec3{1.0f}},
            Aabb{glm::vec3{2.0f, -1.0f, -1.0f}, glm::vec3{3.0f, 1.0f, 1.0f}},
            Aabb{glm::vec3{4.0f, -1.0f, -1.0f}, glm::vec3{5.0f, 1.0f, 1.0f}},
        };
        Bvh bvh;
        bvh.build(extremeBoxes, rs::scene::BvhBuildOptions{.maxLeafPrimitives = 1u});
        REQUIRE(bvh.stats().primitiveCount == 5u);
    }
}
