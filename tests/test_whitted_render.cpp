#include "render/registry.hpp"
#include "render/render_engine.hpp"
#include "scene/framebuffer.hpp"
#include "scene/scene.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

[[nodiscard]] float luminance(const glm::vec3& rgb) noexcept {
    return 0.2126f * rgb.r + 0.7152f * rgb.g + 0.0722f * rgb.b;
}

[[nodiscard]] rs::render::RenderProgress renderBlocking(const rs::scene::Scene& scene,
                                                        const rs::render::RenderConfig& config,
                                                        rs::scene::Framebuffer& framebuffer) {
    auto engineResult = rs::render::createRenderEngine("whitted_cpu");
    REQUIRE(engineResult.isOk());
    auto engine = std::move(engineResult.value());

    const auto snapshot = rs::render::SceneSnapshot::buildFromScene(scene);
    const auto startResult = engine->startRender(snapshot, config, framebuffer);
    REQUIRE(startResult.isOk());

    engine->wait();
    REQUIRE_FALSE(engine->isRunning());
    return engine->progress();
}

} // namespace

TEST_CASE("SceneSnapshot filters visibility/lights, resolves materials, and builds valid AABBs",
          "[render][snapshot]") {
    using rs::core::Transform;
    using rs::render::SceneSnapshot;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    Scene scene;

    Material redMat;
    redMat.name = "Red";
    redMat.albedo = glm::vec3{0.9f, 0.1f, 0.1f};
    const auto redMatId = scene.addMaterial(redMat);

    const auto visibleSphereId = scene.addObject(
        PrimitiveType::Sphere, "Visible Sphere",
        Transform{glm::vec3{2.0f, 1.0f, -3.0f}, glm::vec3{0.0f}, glm::vec3{2.0f, 4.0f, 2.0f}},
        redMatId);
    const auto hiddenBoxId =
        scene.addObject(PrimitiveType::Box, "Hidden Box",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}}, redMatId);
    scene.findObject(hiddenBoxId)->visible = false;

    const auto planeId = scene.addObject(
        PrimitiveType::Plane, "Flat Ground",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{10.0f, 1.0f, 6.0f}},
        redMatId);

    const auto enabledLightId =
        scene.addLight(LightType::Point, "Enabled Key",
                       Transform{glm::vec3{0.0f, 5.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
    const auto disabledLightId =
        scene.addLight(LightType::Directional, "Disabled Fill",
                       Transform{glm::vec3{0.0f, 5.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
    scene.findLight(disabledLightId)->enabled = false;

    scene.renderCamera().position = glm::vec3{1.0f, 2.0f, 8.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.5f, 0.0f};

    const auto snapshot = SceneSnapshot::buildFromScene(scene);
    REQUIRE(snapshot != nullptr);
    CHECK(snapshot->camera == scene.renderCamera());
    REQUIRE(snapshot->objects.size() == 2);
    REQUIRE(snapshot->lights.size() == 1);
    CHECK(snapshot->lights[0].id == enabledLightId);

    // Mutating the scene afterward must not affect the immutable snapshot.
    scene.findMaterial(redMatId)->albedo = glm::vec3{0.0f, 0.0f, 1.0f};
    scene.findObject(visibleSphereId)->transform.position.x = 99.0f;
    CHECK(snapshot->objects[0].material.albedo.r == Catch::Approx(0.9f));
    CHECK(snapshot->objects[0].material.albedo.b == Catch::Approx(0.1f));

    // Check tight AABB on scaled sphere: center (2, 1, -3), half-extents (1, 2, 1).
    const auto& sphereBox = snapshot->objects[0].worldAabb;
    REQUIRE(sphereBox.valid());
    CHECK(sphereBox.min.x == Catch::Approx(1.0f).margin(1e-4f));
    CHECK(sphereBox.max.x == Catch::Approx(3.0f).margin(1e-4f));
    CHECK(sphereBox.min.y == Catch::Approx(-1.0f).margin(1e-4f));
    CHECK(sphereBox.max.y == Catch::Approx(3.0f).margin(1e-4f));
    CHECK(sphereBox.min.z == Catch::Approx(-4.0f).margin(1e-4f));
    CHECK(sphereBox.max.z == Catch::Approx(-2.0f).margin(1e-4f));

    // Check flat Plane AABB has non-zero Y padding so slab intersection never misses it.
    (void)planeId;
    const auto& planeBox = snapshot->objects[1].worldAabb;
    REQUIRE(planeBox.valid());
    CHECK(planeBox.min.x == Catch::Approx(-5.0f).margin(1e-4f));
    CHECK(planeBox.max.x == Catch::Approx(5.0f).margin(1e-4f));
    CHECK(planeBox.min.z == Catch::Approx(-3.0f).margin(1e-4f));
    CHECK(planeBox.max.z == Catch::Approx(3.0f).margin(1e-4f));
    CHECK(planeBox.min.y < 0.0f);
    CHECK(planeBox.max.y > 0.0f);
}

TEST_CASE("Render engine registry lists and instantiates whitted_cpu and rejects unknown IDs",
          "[render][registry]") {
    const auto engines = rs::render::availableRenderEngines();
    REQUIRE(engines.size() >= 1);
    CHECK(engines[0].id == "whitted_cpu");
    CHECK(engines[0].displayName == "Whitted CPU (Blinn-Phong)");

    auto engineRes = rs::render::createRenderEngine("whitted_cpu");
    REQUIRE(engineRes.isOk());
    REQUIRE(engineRes.value() != nullptr);
    CHECK(std::string{engineRes.value()->id()} == "whitted_cpu");
    CHECK(std::string{engineRes.value()->displayName()} == "Whitted CPU (Blinn-Phong)");
    CHECK_FALSE(engineRes.value()->isRunning());

    auto upperRes = rs::render::createRenderEngine("WHITTED_CPU");
    REQUIRE(upperRes.isOk());

    auto unknownRes = rs::render::createRenderEngine("nonexistent_gpu_engine");
    REQUIRE(unknownRes.isErr());
    CHECK_FALSE(unknownRes.error().empty());

    // Validate startRender input error guards.
    rs::scene::Framebuffer fb;
    rs::render::RenderConfig cfg;
    cfg.width = 16;
    cfg.height = 16;
    CHECK(engineRes.value()->startRender(nullptr, cfg, fb).isErr());

    const auto snap = rs::render::SceneSnapshot::buildFromScene(rs::scene::Scene{});
    cfg.width = 0;
    CHECK(engineRes.value()->startRender(snap, cfg, fb).isErr());
}

TEST_CASE("WhittedCpuEngine determinism: 1 thread vs 4 threads are bit-for-bit identical",
          "[render][whitted][determinism]") {
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Scene;

    const Scene scene = Scene::createDefaultScene();

    RenderConfig cfg;
    cfg.width = 48;
    cfg.height = 36;
    cfg.samplesPerPixel = 4;
    cfg.maxDepth = 4;
    cfg.tileSize = 16;

    cfg.threadCount = 1;
    Framebuffer fb1;
    const auto prog1 = renderBlocking(scene, cfg, fb1);
    CHECK(prog1.state == RenderState::Completed);
    CHECK(prog1.tilesTotal > 0);
    CHECK(prog1.tilesCompleted == prog1.tilesTotal);
    CHECK(prog1.raysCast > 0);
    CHECK(prog1.pixelsCompleted == 48u * 36u);
    CHECK(prog1.samplesEvaluated > 0);

    cfg.threadCount = 4;
    Framebuffer fb4;
    const auto prog4 = renderBlocking(scene, cfg, fb4);
    CHECK(prog4.state == RenderState::Completed);
    CHECK(prog4.tilesCompleted == prog4.tilesTotal);
    CHECK(prog4.raysCast == prog1.raysCast);
    CHECK(prog4.samplesEvaluated == prog1.samplesEvaluated);
    CHECK(prog4.pixelsCompleted == prog1.pixelsCompleted);

    std::vector<uint8_t> rgba1;
    std::vector<uint8_t> rgba4;
    uint32_t w1 = 0;
    uint32_t h1 = 0;
    uint32_t w4 = 0;
    uint32_t h4 = 0;
    REQUIRE(fb1.copyRgba8(rgba1, w1, h1));
    REQUIRE(fb4.copyRgba8(rgba4, w4, h4));
    REQUIRE(w1 == 48);
    REQUIRE(h1 == 36);
    REQUIRE(w4 == w1);
    REQUIRE(h4 == h1);
    CHECK(rgba1 == rgba4);
}

TEST_CASE("WhittedCpuEngine hard shadows darken occluded plane relative to lit neighbor",
          "[render][whitted][shadows]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    Scene scene;

    Material whiteMat;
    whiteMat.name = "Matte White";
    whiteMat.albedo = glm::vec3{0.85f, 0.85f, 0.85f};
    whiteMat.specular = glm::vec3{0.0f};
    const auto whiteId = scene.addMaterial(whiteMat);

    // Ground plane at y = 0.
    scene.addObject(
        PrimitiveType::Plane, "Ground",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{12.0f, 1.0f, 12.0f}},
        whiteId);

    // Blocker sphere hovering at (0, 2.5, 0) casts shadow directly onto (0, 0, 0).
    const auto blockerId = scene.addObject(
        PrimitiveType::Sphere, "Blocker",
        Transform{glm::vec3{0.0f, 2.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.2f, 1.2f, 1.2f}},
        whiteId);

    const auto keyId =
        scene.addLight(LightType::Point, "Overhead Light",
                       Transform{glm::vec3{0.0f, 6.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
    scene.findLight(keyId)->intensity = 8.0f;

    // Camera looks at the ground plane at an angle so (0, 0, 0) is visible underneath the hovering
    // blocker sphere and (2.5, 0, 0) to the right is directly lit.
    scene.renderCamera().position = glm::vec3{0.0f, 1.5f, 5.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
    scene.renderCamera().fovYDeg = 45.0f;

    RenderConfig cfg;
    cfg.width = 64;
    cfg.height = 64;
    cfg.samplesPerPixel = 1;
    cfg.maxDepth = 2;
    cfg.useSkyGradient = false;
    cfg.ambientStrength = 0.05f;
    cfg.enableShadows = true;
    cfg.acesToneMap = false;
    cfg.threadCount = 2;

    Framebuffer fbShadowsOn;
    const auto progOn = renderBlocking(scene, cfg, fbShadowsOn);
    REQUIRE(progOn.state == RenderState::Completed);

    // Center pixel hits (0, 0, 0) directly inside the shadow; right-side pixel hits lit ground.
    const auto shadowedOpt = fbShadowsOn.sampleLinearPixel(32, 32);
    const auto litOpt = fbShadowsOn.sampleLinearPixel(52, 32);
    REQUIRE(shadowedOpt.has_value());
    REQUIRE(litOpt.has_value());

    const float shadowedLum = luminance(*shadowedOpt);
    const float litLum = luminance(*litOpt);
    CHECK(litLum > 0.25f);
    CHECK(shadowedLum < litLum * 0.35f);

    // Disabling shadows must restore direct lighting at the center pixel.
    cfg.enableShadows = false;
    Framebuffer fbShadowsOff;
    const auto progOff = renderBlocking(scene, cfg, fbShadowsOff);
    REQUIRE(progOff.state == RenderState::Completed);

    const auto unshadowedOpt = fbShadowsOff.sampleLinearPixel(32, 32);
    REQUIRE(unshadowedOpt.has_value());
    CHECK(luminance(*unshadowedOpt) > shadowedLum * 3.0f);

    // Transmissive glass blocker must cast a luminous tinted shadow brighter than opaque blocker.
    Material glassMat;
    glassMat.name = "Clear Glass Blocker";
    glassMat.albedo = glm::vec3{0.95f, 0.98f, 1.0f};
    glassMat.transmission = 0.9f;
    glassMat.ior = 1.5f;
    const auto glassId = scene.addMaterial(glassMat);
    scene.findObject(blockerId)->materialId = glassId;

    cfg.enableShadows = true;
    Framebuffer fbGlassShadow;
    REQUIRE(renderBlocking(scene, cfg, fbGlassShadow).state == RenderState::Completed);
    const auto glassShadowOpt = fbGlassShadow.sampleLinearPixel(32, 32);
    REQUIRE(glassShadowOpt.has_value());
    const float glassShadowLum = luminance(*glassShadowOpt);
    CHECK(glassShadowLum > shadowedLum * 3.0f);
    CHECK(glassShadowLum < litLum);
}

TEST_CASE("WhittedCpuEngine mirror reflection reflects red sphere in 100% reflective ground plane",
          "[render][whitted][reflection]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    Scene scene;

    Material mirrorMat;
    mirrorMat.name = "Pure Mirror";
    mirrorMat.albedo = glm::vec3{0.0f, 0.0f, 0.0f};
    mirrorMat.specular = glm::vec3{0.0f};
    mirrorMat.reflectivity = 1.0f;
    const auto mirrorId = scene.addMaterial(mirrorMat);

    Material redEmitterMat;
    redEmitterMat.name = "Pure Red";
    redEmitterMat.albedo = glm::vec3{1.0f, 0.0f, 0.0f};
    redEmitterMat.emission = glm::vec3{1.5f, 0.0f, 0.0f};
    const auto redId = scene.addMaterial(redEmitterMat);

    // 100% reflective ground plane at y = 0.
    scene.addObject(
        PrimitiveType::Plane, "Mirror Plane",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{16.0f, 1.0f, 16.0f}},
        mirrorId);

    // Pure red sphere positioned at the exact mirror reflection point of camera (0, 2, 4)
    // looking at origin (0, 0, 0): incident dir (0, -2, -4) reflects to (0, +2, -4).
    scene.addObject(
        PrimitiveType::Sphere, "Red Sphere",
        Transform{glm::vec3{0.0f, 2.0f, -4.0f}, glm::vec3{0.0f}, glm::vec3{2.0f, 2.0f, 2.0f}},
        redId);

    scene.renderCamera().position = glm::vec3{0.0f, 2.0f, 4.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
    scene.renderCamera().fovYDeg = 40.0f;

    RenderConfig cfg;
    cfg.width = 41;
    cfg.height = 41;
    cfg.samplesPerPixel = 1;
    cfg.maxDepth = 3;
    cfg.backgroundColor = glm::vec3{0.0f, 0.0f, 0.0f};
    cfg.useSkyGradient = false;
    cfg.enableReflections = true;
    cfg.acesToneMap = false;
    cfg.threadCount = 2;

    Framebuffer fb;
    const auto prog = renderBlocking(scene, cfg, fb);
    REQUIRE(prog.state == RenderState::Completed);

    // Center pixel (20, 20) of 41x41 hits mirror plane at (0, 0, 0) and reflects red sphere.
    const auto centerPixel = fb.sampleLinearPixel(20, 20);
    REQUIRE(centerPixel.has_value());
    CHECK(centerPixel->r > 1.0f);
    CHECK(centerPixel->g < 0.05f);
    CHECK(centerPixel->b < 0.05f);

    // Disabling reflections turns the black mirror plane dark.
    cfg.enableReflections = false;
    Framebuffer fbNoRefl;
    REQUIRE(renderBlocking(scene, cfg, fbNoRefl).state == RenderState::Completed);
    const auto centerNoRefl = fbNoRefl.sampleLinearPixel(20, 20);
    REQUIRE(centerNoRefl.has_value());
    CHECK(centerNoRefl->r < 0.05f);
}

TEST_CASE("WhittedCpuEngine dielectric glass refraction transmits bright green backdrop",
          "[render][whitted][refraction]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    Scene scene;

    Material glassMat;
    glassMat.name = "Test Glass";
    glassMat.albedo = glm::vec3{1.0f, 1.0f, 1.0f};
    glassMat.specular = glm::vec3{0.0f};
    glassMat.reflectivity = 0.0f;
    glassMat.transmission = 0.95f;
    glassMat.ior = 1.5f;
    const auto glassId = scene.addMaterial(glassMat);

    Material greenBackdropMat;
    greenBackdropMat.name = "Emissive Green";
    greenBackdropMat.albedo = glm::vec3{0.0f, 1.0f, 0.0f};
    greenBackdropMat.emission = glm::vec3{0.0f, 2.0f, 0.0f};
    const auto greenId = scene.addMaterial(greenBackdropMat);

    // Glass sphere centered at origin (diameter 2).
    scene.addObject(
        PrimitiveType::Sphere, "Glass Sphere",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{2.0f, 2.0f, 2.0f}},
        glassId);

    // Bright emissive green backdrop box behind the glass sphere.
    scene.addObject(
        PrimitiveType::Box, "Green Backdrop",
        Transform{glm::vec3{0.0f, 0.0f, -4.0f}, glm::vec3{0.0f}, glm::vec3{10.0f, 10.0f, 1.0f}},
        greenId);

    scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 4.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
    scene.renderCamera().fovYDeg = 45.0f;

    RenderConfig cfg;
    cfg.width = 41;
    cfg.height = 41;
    cfg.samplesPerPixel = 1;
    cfg.maxDepth = 5;
    cfg.backgroundColor = glm::vec3{0.0f, 0.0f, 0.0f};
    cfg.useSkyGradient = false;
    cfg.ambientStrength = 0.0f;
    cfg.enableRefractions = true;
    cfg.acesToneMap = false;
    cfg.threadCount = 2;

    Framebuffer fb;
    const auto prog = renderBlocking(scene, cfg, fb);
    REQUIRE(prog.state == RenderState::Completed);

    // Center ray enters front of glass sphere, exits back, and hits emissive green backdrop.
    const auto centerPixel = fb.sampleLinearPixel(20, 20);
    REQUIRE(centerPixel.has_value());
    CHECK(centerPixel->g > 1.0f);
    CHECK(centerPixel->r < 0.05f);
    CHECK(centerPixel->b < 0.05f);

    // Off-center ray (non-normal incidence) bends via Snell's law and still transmits green
    // backdrop.
    const auto offCenterPixel = fb.sampleLinearPixel(24, 20);
    REQUIRE(offCenterPixel.has_value());
    CHECK(offCenterPixel->g > 0.5f);
    CHECK(offCenterPixel->g > offCenterPixel->r * 5.0f);
}

TEST_CASE("WhittedCpuEngine exponential distance fog shifts distant geometry toward fogColor",
          "[render][whitted][fog]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    Scene scene;

    Material redMat;
    redMat.name = "Emissive Red";
    redMat.albedo = glm::vec3{1.0f, 0.0f, 0.0f};
    redMat.emission = glm::vec3{1.0f, 0.0f, 0.0f};
    const auto redId = scene.addMaterial(redMat);

    // Box front face sits at z = -10 (distance 15 from camera at z = +5).
    scene.addObject(
        PrimitiveType::Box, "Distant Wall",
        Transform{glm::vec3{0.0f, 0.0f, -10.5f}, glm::vec3{0.0f}, glm::vec3{20.0f, 20.0f, 1.0f}},
        redId);

    scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 5.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, -10.0f};

    RenderConfig cfg;
    cfg.width = 25;
    cfg.height = 25;
    cfg.samplesPerPixel = 1;
    cfg.maxDepth = 1;
    cfg.useSkyGradient = false;
    cfg.ambientStrength = 0.0f;
    cfg.enableFog = false;
    cfg.fogDensity = 0.20f;
    cfg.fogColor = glm::vec3{0.1f, 0.3f, 0.9f};
    cfg.acesToneMap = false;
    cfg.threadCount = 1;

    Framebuffer fbClear;
    REQUIRE(renderBlocking(scene, cfg, fbClear).state == RenderState::Completed);
    const auto clearPixel = fbClear.sampleLinearPixel(12, 12);
    REQUIRE(clearPixel.has_value());
    CHECK(clearPixel->r == Catch::Approx(1.0f).margin(1e-3f));
    CHECK(clearPixel->b == Catch::Approx(0.0f).margin(1e-3f));

    cfg.enableFog = true;
    Framebuffer fbFog;
    REQUIRE(renderBlocking(scene, cfg, fbFog).state == RenderState::Completed);
    const auto fogPixel = fbFog.sampleLinearPixel(12, 12);
    REQUIRE(fogPixel.has_value());

    const float expectedFogFactor = 1.0f - std::exp(-cfg.fogDensity * 15.0f);
    const glm::vec3 expectedColor = glm::mix(*clearPixel, cfg.fogColor, expectedFogFactor);
    CHECK(fogPixel->r == Catch::Approx(expectedColor.r).margin(1e-2f));
    CHECK(fogPixel->g == Catch::Approx(expectedColor.g).margin(1e-2f));
    CHECK(fogPixel->b == Catch::Approx(expectedColor.b).margin(1e-2f));
    CHECK(fogPixel->b > 0.7f);
    CHECK(fogPixel->r < 0.3f);
}

TEST_CASE("WhittedCpuEngine orthographic Render Camera matches ortho framing without distortion",
          "[render][whitted][orthographic]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::ProjectionType;
    using rs::scene::Scene;

    Scene scene;

    Material redMat;
    redMat.emission = glm::vec3{1.0f, 0.0f, 0.0f};
    const auto redId = scene.addMaterial(redMat);

    Material blueMat;
    blueMat.emission = glm::vec3{0.0f, 0.0f, 1.0f};
    const auto blueId = scene.addMaterial(blueMat);

    // Two unit-scale spheres at identical X offsets (-1, +1) but very different Z depths.
    // Under orthographic projection both project to exact symmetric X screen positions.
    scene.addObject(PrimitiveType::Sphere, "Near Left Red",
                    Transform{glm::vec3{-1.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}},
                    redId);
    scene.addObject(PrimitiveType::Sphere, "Far Right Blue",
                    Transform{glm::vec3{1.0f, 0.0f, -12.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}},
                    blueId);

    auto& cam = scene.renderCamera();
    cam.projection = ProjectionType::Orthographic;
    cam.position = glm::vec3{0.0f, 0.0f, 5.0f};
    cam.target = glm::vec3{0.0f, 0.0f, 0.0f};
    cam.orthoHalfHeight = 2.0f; // Square aspect => X spans [-2, +2], so x = +/-1 is u = 0.25/0.75.

    RenderConfig cfg;
    cfg.width = 64;
    cfg.height = 64;
    cfg.samplesPerPixel = 1;
    cfg.maxDepth = 1;
    cfg.backgroundColor = glm::vec3{0.0f};
    cfg.useSkyGradient = false;
    cfg.ambientStrength = 0.0f;
    cfg.acesToneMap = false;
    cfg.threadCount = 2;

    Framebuffer fb;
    const auto prog = renderBlocking(scene, cfg, fb);
    REQUIRE(prog.state == RenderState::Completed);

    // u = 0.25 -> x = 16 hits Near Left Red; u = 0.75 -> x = 48 hits Far Right Blue; center misses.
    const auto leftPixel = fb.sampleLinearPixel(16, 32);
    const auto centerPixel = fb.sampleLinearPixel(32, 32);
    const auto rightPixel = fb.sampleLinearPixel(48, 32);
    REQUIRE(leftPixel.has_value());
    REQUIRE(centerPixel.has_value());
    REQUIRE(rightPixel.has_value());

    CHECK(leftPixel->r > 0.9f);
    CHECK(leftPixel->b < 0.05f);
    CHECK(luminance(*centerPixel) < 0.05f);
    CHECK(rightPixel->b > 0.9f);
    CHECK(rightPixel->r < 0.05f);
}

TEST_CASE("WhittedCpuEngine cooperative cancellation exits cleanly and allows restart",
          "[render][whitted][cancel]") {
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::Scene;

    const Scene scene = Scene::createDefaultScene();
    const auto snapshot = SceneSnapshot::buildFromScene(scene);

    Framebuffer fb;
    auto engineRes = rs::render::createRenderEngine("whitted_cpu");
    REQUIRE(engineRes.isOk());
    auto engine = std::move(engineRes.value());

    RenderConfig heavyCfg;
    heavyCfg.width = 512;
    heavyCfg.height = 512;
    heavyCfg.samplesPerPixel = 16;
    heavyCfg.maxDepth = 6;
    heavyCfg.tileSize = 16;

    REQUIRE(engine->startRender(snapshot, heavyCfg, fb).isOk());

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    engine->cancel();
    engine->wait();

    CHECK_FALSE(engine->isRunning());
    const auto prog = engine->progress();
    CHECK((prog.state == RenderState::Cancelled || prog.state == RenderState::Completed));

    // Engine must cleanly accept a subsequent render after cancellation.
    RenderConfig smallCfg;
    smallCfg.width = 32;
    smallCfg.height = 24;
    smallCfg.samplesPerPixel = 1;
    smallCfg.maxDepth = 2;
    smallCfg.threadCount = 2;
    REQUIRE(engine->startRender(snapshot, smallCfg, fb).isOk());
    engine->wait();
    CHECK_FALSE(engine->isRunning());
    CHECK(engine->progress().state == RenderState::Completed);
}

TEST_CASE("Framebuffer writeTile, copyRgba8, sampleLinearPixel thread safety and ACES tone mapping",
          "[framebuffer][render]") {
    using rs::scene::Framebuffer;

    SECTION("ACES filmic tone mapping preserves HDR highlight roll-off and guards NaN/negative") {
        Framebuffer fb{4, 1};
        const std::vector<glm::vec3> hdrRow = {
            glm::vec3{0.5f, 0.5f, 0.5f},
            glm::vec3{1.0f, 1.0f, 1.0f},
            glm::vec3{4.0f, 4.0f, 4.0f},
            glm::vec3{std::numeric_limits<float>::quiet_NaN(), -2.0f,
                      std::numeric_limits<float>::infinity()},
        };

        fb.writeTile(0, 0, 4, 1, hdrRow, 1.0f, true);

        std::vector<uint8_t> rgba;
        uint32_t w = 0;
        uint32_t h = 0;
        REQUIRE(fb.copyRgba8(rgba, w, h));
        REQUIRE(w == 4);
        REQUIRE(h == 1);

        // ACES must compress HDR smoothly: 0.5 < 1.0 < 4.0 without premature hard clip at 1.0.
        CHECK(rgba[0] > 0);
        CHECK(rgba[4] > rgba[0]);
        CHECK(rgba[4] < 245);
        CHECK(rgba[8] > rgba[4]);
        CHECK(rgba[8] <= 255);

        // NaN, negative, and Inf inputs must guard cleanly to 0 with opaque alpha.
        CHECK(rgba[12] == 0);
        CHECK(rgba[13] == 0);
        CHECK(rgba[14] == 0);
        CHECK(rgba[15] == 255);

        // Exposure scaling changes resolved output cleanly.
        fb.resolveToRgba8(2.0f, true);
        std::vector<uint8_t> brighter;
        REQUIRE(fb.copyRgba8(brighter, w, h));
        CHECK(brighter[0] > rgba[0]);
    }

    SECTION("writeTile clips out-of-bounds rectangles safely without corrupting memory") {
        Framebuffer fb{8, 8};
        fb.clear(glm::vec3{0.0f});
        const uint64_t revBefore = fb.revision();

        // Completely out of bounds -> ignored cleanly.
        const std::vector<glm::vec3> tile(16, glm::vec3{1.0f, 0.0f, 0.0f});
        fb.writeTile(10, 10, 4, 4, tile, 1.0f, false);
        CHECK(fb.revision() == revBefore);

        // Partially overhanging right and bottom edges -> clips to [6..7] x [6..7].
        fb.writeTile(6, 6, 4, 4, tile, 1.0f, false);
        CHECK(fb.revision() > revBefore);

        const auto inside = fb.sampleLinearPixel(7, 7);
        const auto outside = fb.sampleLinearPixel(5, 5);
        REQUIRE(inside.has_value());
        REQUIRE(outside.has_value());
        CHECK(inside->r == Catch::Approx(1.0f));
        CHECK(outside->r == Catch::Approx(0.0f));
        CHECK_FALSE(fb.sampleLinearPixel(8, 0).has_value());
    }

    SECTION("Concurrent writeTile writers and copyRgba8/sampleLinearPixel readers are race-free") {
        constexpr uint32_t kSize = 64;
        constexpr uint32_t kTile = 16;
        Framebuffer fb{kSize, kSize};
        fb.clear(glm::vec3{0.0f});

        std::atomic<bool> writersDone{false};
        std::vector<std::thread> writers;
        std::vector<std::thread> readers;

        // 4 writer threads each own a horizontal band of four 16x16 tiles.
        for (uint32_t band = 0; band < 4; ++band) {
            writers.emplace_back([&fb, band]() {
                const uint32_t y0 = band * kTile;
                std::vector<glm::vec3> tile(static_cast<size_t>(kTile) * kTile);
                for (uint32_t tx = 0; tx < 4; ++tx) {
                    const uint32_t x0 = tx * kTile;
                    const glm::vec3 color{
                        static_cast<float>(tx + 1) * 0.2f,
                        static_cast<float>(band + 1) * 0.2f,
                        0.5f,
                    };
                    std::fill(tile.begin(), tile.end(), color);
                    fb.writeTile(x0, y0, kTile, kTile, tile, 1.0f, true);
                }
            });
        }

        // 2 reader threads continuously snapshot RGBA8 and sample linear pixels concurrently.
        // Record validation in atomics (Catch2 CHECK macros are not safe to invoke concurrently).
        std::atomic<bool> readersValid{true};
        for (uint32_t r = 0; r < 2; ++r) {
            readers.emplace_back([&fb, &writersDone, &readersValid, r]() {
                std::vector<uint8_t> scratch;
                uint32_t w = 0;
                uint32_t h = 0;
                uint32_t iter = 0;
                while (!writersDone.load(std::memory_order_acquire) || iter < 16u) {
                    if (fb.copyRgba8(scratch, w, h)) {
                        if (w != kSize || h != kSize ||
                            scratch.size() != static_cast<size_t>(kSize) * kSize * 4) {
                            readersValid.store(false, std::memory_order_relaxed);
                        }
                    } else {
                        readersValid.store(false, std::memory_order_relaxed);
                    }
                    const auto px = fb.sampleLinearPixel((r * 17u) % kSize, (iter * 7u) % kSize);
                    if (!px.has_value()) {
                        readersValid.store(false, std::memory_order_relaxed);
                    }
                    ++iter;
                }
            });
        }

        for (auto& t : writers) {
            t.join();
        }
        writersDone.store(true, std::memory_order_release);
        for (auto& t : readers) {
            t.join();
        }
        CHECK(readersValid.load(std::memory_order_acquire));

        // Verify all 16 tiles landed accurately.
        for (uint32_t band = 0; band < 4; ++band) {
            for (uint32_t tx = 0; tx < 4; ++tx) {
                const auto px = fb.sampleLinearPixel(tx * kTile + 8, band * kTile + 8);
                REQUIRE(px.has_value());
                CHECK(px->r == Catch::Approx(static_cast<float>(tx + 1) * 0.2f));
                CHECK(px->g == Catch::Approx(static_cast<float>(band + 1) * 0.2f));
                CHECK(px->b == Catch::Approx(0.5f));
            }
        }
    }
}

TEST_CASE("WhittedCpuEngine sky gradient is continuous across the horizon y = 0", "[render]") {
    using rs::render::RenderConfig;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::Scene;

    Scene scene;
    scene.objects().clear();
    scene.lights().clear();
    scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 0.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, -1.0f};
    scene.renderCamera().fovYDeg = 40.0f;

    const auto snapshot = SceneSnapshot::buildFromScene(scene);

    Framebuffer fb;
    auto engineRes = rs::render::createRenderEngine("whitted_cpu");
    REQUIRE(engineRes.isOk());
    auto engine = std::move(engineRes.value());

    RenderConfig cfg;
    cfg.width = 16;
    cfg.height = 64;
    cfg.samplesPerPixel = 1;
    cfg.useSkyGradient = true;
    cfg.acesToneMap = false;
    cfg.threadCount = 2;

    REQUIRE(engine->startRender(snapshot, cfg, fb).isOk());
    engine->wait();

    // Pixels straddling the horizontal midline (y = 31 just above horizon, y = 32 just below)
    // must transition smoothly with no step discontinuity.
    const auto justAbove = fb.sampleLinearPixel(8, 31);
    const auto justBelow = fb.sampleLinearPixel(8, 32);
    REQUIRE(justAbove.has_value());
    REQUIRE(justBelow.has_value());
    CHECK(glm::length(*justAbove - *justBelow) < 0.05f);
}

TEST_CASE("WhittedCpuEngine preserves self-emission on reflective surfaces and rejects oversized",
          "[render]") {
    using rs::render::RenderConfig;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    Scene scene;
    scene.objects().clear();
    scene.lights().clear();
    scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 3.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};

    Material emissiveMirror{};
    emissiveMirror.name = "Emissive Mirror";
    emissiveMirror.albedo = glm::vec3{0.0f};
    emissiveMirror.reflectivity = 1.0f;
    emissiveMirror.emission = glm::vec3{0.0f, 0.9f, 0.2f};
    const auto matId = scene.addMaterial(emissiveMirror);
    scene.addObject(PrimitiveType::Sphere, "Glow",
                    rs::core::Transform{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {2.0f, 2.0f, 2.0f}},
                    matId);

    const auto snapshot = SceneSnapshot::buildFromScene(scene);

    Framebuffer fb;
    auto engineRes = rs::render::createRenderEngine("whitted_cpu");
    REQUIRE(engineRes.isOk());
    auto engine = std::move(engineRes.value());

    RenderConfig cfg;
    cfg.width = 16;
    cfg.height = 16;
    cfg.samplesPerPixel = 1;
    cfg.useSkyGradient = false;
    cfg.backgroundColor = glm::vec3{0.0f};
    cfg.acesToneMap = false;
    cfg.threadCount = 1;

    REQUIRE(engine->startRender(snapshot, cfg, fb).isOk());
    engine->wait();

    const auto center = fb.sampleLinearPixel(8, 8);
    REQUIRE(center.has_value());
    CHECK(center->g == Catch::Approx(0.9f).margin(1e-3f));
    CHECK(center->b == Catch::Approx(0.2f).margin(1e-3f));

    // Oversized resolution (> 16384) must fail gracefully via Result::err without throwing.
    RenderConfig huge = cfg;
    huge.width = 32768;
    huge.height = 32768;
    CHECK(engine->startRender(snapshot, huge, fb).isErr());
    CHECK_FALSE(engine->isRunning());
}

TEST_CASE(
    "WhittedCpuEngine all sample patterns and reconstruction filters render deterministically",
    "[render][whitted][sampling][filters]") {
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::ReconstructionFilter;
    using rs::scene::SamplePattern;
    using rs::scene::Scene;

    const Scene scene = Scene::createDefaultScene();

    const std::array<SamplePattern, 4> patterns = {
        SamplePattern::R2QuasiRandom,
        SamplePattern::Stratified,
        SamplePattern::UniformGrid,
        SamplePattern::Random,
    };

    for (const SamplePattern pattern : patterns) {
        RenderConfig cfg;
        cfg.width = 32;
        cfg.height = 24;
        cfg.samplesPerPixel = 12;
        cfg.maxDepth = 3;
        cfg.tileSize = 16;
        cfg.samplePattern = pattern;
        cfg.reconstructionFilter = ReconstructionFilter::Mitchell;
        cfg.filterRadius = 1.5f;
        cfg.adaptiveSampling = true;
        cfg.minAdaptiveSamples = 4;
        cfg.adaptiveThreshold = 0.015f;

        cfg.threadCount = 1;
        Framebuffer fb1;
        const auto prog1 = renderBlocking(scene, cfg, fb1);
        REQUIRE(prog1.state == RenderState::Completed);
        CHECK(prog1.pixelsCompleted == 32u * 24u);
        CHECK(prog1.samplesEvaluated >= 32u * 24u * 4u);
        CHECK(prog1.samplesEvaluated <= 32u * 24u * 12u);

        cfg.threadCount = 4;
        Framebuffer fb4;
        const auto prog4 = renderBlocking(scene, cfg, fb4);
        REQUIRE(prog4.state == RenderState::Completed);
        CHECK(prog4.raysCast == prog1.raysCast);
        CHECK(prog4.samplesEvaluated == prog1.samplesEvaluated);
        CHECK(prog4.pixelsCompleted == prog1.pixelsCompleted);

        std::vector<uint8_t> rgba1;
        std::vector<uint8_t> rgba4;
        uint32_t w1 = 0;
        uint32_t h1 = 0;
        uint32_t w4 = 0;
        uint32_t h4 = 0;
        REQUIRE(fb1.copyRgba8(rgba1, w1, h1));
        REQUIRE(fb4.copyRgba8(rgba4, w4, h4));
        CHECK(w1 == w4);
        CHECK(h1 == h4);
        CHECK(rgba1 == rgba4);
    }

    const std::array<ReconstructionFilter, 5> filters = {
        ReconstructionFilter::Mitchell, ReconstructionFilter::BlackmanHarris,
        ReconstructionFilter::Gaussian, ReconstructionFilter::Tent,
        ReconstructionFilter::Box,
    };

    for (const ReconstructionFilter filter : filters) {
        RenderConfig cfg;
        cfg.width = 32;
        cfg.height = 24;
        cfg.samplesPerPixel = 8;
        cfg.maxDepth = 3;
        cfg.tileSize = 16;
        cfg.samplePattern = SamplePattern::R2QuasiRandom;
        cfg.reconstructionFilter = filter;
        cfg.filterRadius = 1.5f;
        cfg.adaptiveSampling = false;

        cfg.threadCount = 1;
        Framebuffer fb1;
        const auto prog1 = renderBlocking(scene, cfg, fb1);
        REQUIRE(prog1.state == RenderState::Completed);
        CHECK(prog1.pixelsCompleted == 32u * 24u);
        CHECK(prog1.samplesEvaluated == 32u * 24u * 8u);
        CHECK(prog1.avgSamplesPerPixel() == Catch::Approx(8.0f));

        cfg.threadCount = 4;
        Framebuffer fb4;
        const auto prog4 = renderBlocking(scene, cfg, fb4);
        REQUIRE(prog4.state == RenderState::Completed);
        CHECK(prog4.raysCast == prog1.raysCast);
        CHECK(prog4.samplesEvaluated == prog1.samplesEvaluated);

        std::vector<uint8_t> rgba1;
        std::vector<uint8_t> rgba4;
        uint32_t w1 = 0;
        uint32_t h1 = 0;
        uint32_t w4 = 0;
        uint32_t h4 = 0;
        REQUIRE(fb1.copyRgba8(rgba1, w1, h1));
        REQUIRE(fb4.copyRgba8(rgba4, w4, h4));
        CHECK(w1 == w4);
        CHECK(h1 == h4);
        CHECK(rgba1 == rgba4);

        // Every linear pixel must be finite and non-negative (even for Mitchell negative lobes).
        bool allPixelsValid = true;
        float totalLum = 0.0f;
        for (uint32_t y = 0; y < cfg.height; ++y) {
            for (uint32_t x = 0; x < cfg.width; ++x) {
                const auto px = fb1.sampleLinearPixel(x, y);
                if (!px.has_value() || !std::isfinite(px->r) || !std::isfinite(px->g) ||
                    !std::isfinite(px->b) || px->r < 0.0f || px->g < 0.0f || px->b < 0.0f) {
                    allPixelsValid = false;
                } else {
                    totalLum += luminance(*px);
                }
            }
        }
        CHECK(allPixelsValid);
        CHECK(totalLum > 1.0f);
    }
}

TEST_CASE("WhittedCpuEngine adaptive sampling saves work on flat regions and refines edges",
          "[render][whitted][adaptive]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::ReconstructionFilter;
    using rs::scene::SamplePattern;
    using rs::scene::Scene;

    Scene scene;

    Material whiteEmitter;
    whiteEmitter.name = "White Emitter";
    whiteEmitter.albedo = glm::vec3{1.0f};
    whiteEmitter.emission = glm::vec3{1.0f};
    const auto whiteId = scene.addMaterial(whiteEmitter);

    // High-contrast white sphere against pure black sky: ~90% of pixels are uniform flat regions
    // while a sharp circular silhouette separates them.
    scene.addObject(
        PrimitiveType::Sphere, "Hero Sphere",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{2.0f, 2.0f, 2.0f}},
        whiteId);

    scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 5.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
    scene.renderCamera().fovYDeg = 45.0f;

    const std::array<SamplePattern, 3> adaptivePatterns = {
        SamplePattern::R2QuasiRandom,
        SamplePattern::Stratified,
        SamplePattern::UniformGrid,
    };

    for (const SamplePattern pattern : adaptivePatterns) {
        RenderConfig cfg;
        cfg.width = 64;
        cfg.height = 64;
        cfg.samplesPerPixel = 32;
        cfg.maxDepth = 1;
        cfg.tileSize = 16;
        cfg.samplePattern = pattern;
        cfg.reconstructionFilter = ReconstructionFilter::BlackmanHarris;
        cfg.filterRadius = 1.25f;
        cfg.adaptiveSampling = true;
        cfg.minAdaptiveSamples = 4;
        cfg.adaptiveThreshold = 0.015f;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.useSkyGradient = false;
        cfg.ambientStrength = 0.0f;
        cfg.acesToneMap = false;
        cfg.threadCount = 4;

        Framebuffer fbAdaptive;
        const auto progAdaptive = renderBlocking(scene, cfg, fbAdaptive);
        REQUIRE(progAdaptive.state == RenderState::Completed);
        CHECK(progAdaptive.pixelsCompleted == 64u * 64u);
        CHECK(progAdaptive.avgSamplesPerPixel() > static_cast<float>(cfg.minAdaptiveSamples));
        CHECK(progAdaptive.avgSamplesPerPixel() < static_cast<float>(cfg.samplesPerPixel) * 0.6f);

        // Flat sphere center and flat sky corner must converge accurately.
        const auto centerPx = fbAdaptive.sampleLinearPixel(32, 32);
        const auto skyPx = fbAdaptive.sampleLinearPixel(4, 4);
        REQUIRE(centerPx.has_value());
        REQUIRE(skyPx.has_value());
        CHECK(luminance(*centerPx) == Catch::Approx(1.0f).margin(1e-2f));
        CHECK(luminance(*skyPx) == Catch::Approx(0.0f).margin(1e-2f));

        // Sample heatmap confirms high-contrast silhouette edges spend far more samples than flat
        // sky (navy/cyan low-red vs gold/crimson high-red).
        cfg.showSampleHeatmap = true;
        Framebuffer fbHeat;
        REQUIRE(renderBlocking(scene, cfg, fbHeat).state == RenderState::Completed);

        const auto flatSkyHeat = fbHeat.sampleLinearPixel(4, 4);
        REQUIRE(flatSkyHeat.has_value());

        float maxEdgeHeatRed = 0.0f;
        for (uint32_t x = 40; x < 56; ++x) {
            const auto edgeHeat = fbHeat.sampleLinearPixel(x, 32);
            REQUIRE(edgeHeat.has_value());
            maxEdgeHeatRed = std::max(maxEdgeHeatRed, edgeHeat->r);
        }
        CHECK(flatSkyHeat->r < 0.10f);
        CHECK(maxEdgeHeatRed > 0.70f);
    }
}

TEST_CASE("WhittedCpuEngine sample heatmap outputs valid non-black false-color visualization",
          "[render][whitted][heatmap]") {
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Scene;

    const Scene scene = Scene::createDefaultScene();

    // Non-adaptive heatmap: every pixel evaluates 100% of max SPP -> uniform crimson.
    RenderConfig cfg;
    cfg.width = 32;
    cfg.height = 24;
    cfg.samplesPerPixel = 8;
    cfg.maxDepth = 2;
    cfg.tileSize = 16;
    cfg.adaptiveSampling = false;
    cfg.showSampleHeatmap = true;
    cfg.acesToneMap = false;
    cfg.threadCount = 2;

    Framebuffer fbFull;
    REQUIRE(renderBlocking(scene, cfg, fbFull).state == RenderState::Completed);
    const auto fullSample = fbFull.sampleLinearPixel(16, 12);
    REQUIRE(fullSample.has_value());
    CHECK(fullSample->r == Catch::Approx(0.95f).margin(1e-3f));
    CHECK(fullSample->g == Catch::Approx(0.15f).margin(1e-3f));
    CHECK(fullSample->b == Catch::Approx(0.12f).margin(1e-3f));

    // Adaptive heatmap: every pixel must be finite, non-black, and in [0, 1], containing both
    // cool low-sample flat regions and warm high-sample edges.
    cfg.samplesPerPixel = 16;
    cfg.adaptiveSampling = true;
    cfg.minAdaptiveSamples = 4;
    cfg.adaptiveThreshold = 0.015f;

    Framebuffer fbAdaptiveHeat;
    REQUIRE(renderBlocking(scene, cfg, fbAdaptiveHeat).state == RenderState::Completed);

    bool allValidAndNonBlack = true;
    bool sawCoolPixel = false;
    bool sawWarmPixel = false;
    for (uint32_t y = 0; y < cfg.height; ++y) {
        for (uint32_t x = 0; x < cfg.width; ++x) {
            const auto px = fbAdaptiveHeat.sampleLinearPixel(x, y);
            if (!px.has_value() || !std::isfinite(px->r) || !std::isfinite(px->g) ||
                !std::isfinite(px->b) || px->r < 0.0f || px->g < 0.0f || px->b < 0.0f ||
                px->r > 1.0f || px->g > 1.0f || px->b > 1.0f || luminance(*px) <= 0.05f) {
                allValidAndNonBlack = false;
            } else {
                if (px->b > px->r) {
                    sawCoolPixel = true;
                }
                if (px->r > px->b) {
                    sawWarmPixel = true;
                }
            }
        }
    }
    CHECK(allValidAndNonBlack);
    CHECK(sawCoolPixel);
    CHECK(sawWarmPixel);
}

TEST_CASE("WhittedCpuEngine thin-lens Depth of Field blurs out-of-focus edge and keeps focal "
          "target sharp",
          "[render][whitted][dof]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::ReconstructionFilter;
    using rs::scene::SamplePattern;
    using rs::scene::Scene;

    Scene scene;

    Material whiteEmitter;
    whiteEmitter.name = "White Target";
    whiteEmitter.albedo = glm::vec3{1.0f};
    whiteEmitter.emission = glm::vec3{1.0f};
    const auto whiteId = scene.addMaterial(whiteEmitter);

    // Camera at z = +6 looking at z = 0 (focal plane distance = 6.0).
    scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 6.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
    scene.renderCamera().fovYDeg = 40.0f;

    // Left target: thin emissive card right on the focal plane (z = 0, distance 6).
    // Inner right silhouette projects to px ~= 34.5 on an 80x60 frame.
    scene.addObject(
        PrimitiveType::Box, "In-Focus Target",
        Transform{glm::vec3{-1.0f, 0.0f, -0.01f}, glm::vec3{0.0f}, glm::vec3{1.2f, 2.4f, 0.02f}},
        whiteId);

    // Right target: thin emissive card far behind the focal plane (z = -12, distance 18).
    // Inner left silhouette projects to px ~= 45.5 on an 80x60 frame with a wide blur circle.
    scene.addObject(
        PrimitiveType::Box, "Out-Of-Focus Target",
        Transform{glm::vec3{3.0f, 0.0f, -12.025f}, glm::vec3{0.0f}, glm::vec3{3.6f, 7.2f, 0.05f}},
        whiteId);

    RenderConfig cfg;
    cfg.width = 80;
    cfg.height = 60;
    cfg.samplesPerPixel = 64;
    cfg.maxDepth = 1;
    cfg.tileSize = 16;
    cfg.samplePattern = SamplePattern::R2QuasiRandom;
    cfg.reconstructionFilter = ReconstructionFilter::Box;
    cfg.adaptiveSampling = false;
    cfg.backgroundColor = glm::vec3{0.0f};
    cfg.useSkyGradient = false;
    cfg.ambientStrength = 0.0f;
    cfg.acesToneMap = false;
    cfg.enableDof = false;
    cfg.aperture = 0.60f;
    cfg.focusDistance = 6.0f;
    cfg.threadCount = 4;

    Framebuffer fbPinhole;
    REQUIRE(renderBlocking(scene, cfg, fbPinhole).state == RenderState::Completed);

    cfg.enableDof = true;
    Framebuffer fbDof4;
    const auto progDof4 = renderBlocking(scene, cfg, fbDof4);
    REQUIRE(progDof4.state == RenderState::Completed);

    // Verify DoF is bit-for-bit deterministic across 1 vs 4 threads.
    cfg.threadCount = 1;
    Framebuffer fbDof1;
    const auto progDof1 = renderBlocking(scene, cfg, fbDof1);
    REQUIRE(progDof1.state == RenderState::Completed);
    CHECK(progDof1.raysCast == progDof4.raysCast);
    std::vector<uint8_t> rgbaDof1;
    std::vector<uint8_t> rgbaDof4;
    uint32_t w1 = 0;
    uint32_t h1 = 0;
    uint32_t w4 = 0;
    uint32_t h4 = 0;
    REQUIRE(fbDof1.copyRgba8(rgbaDof1, w1, h1));
    REQUIRE(fbDof4.copyRgba8(rgbaDof4, w4, h4));
    CHECK(w1 == w4);
    CHECK(h1 == h4);
    CHECK(rgbaDof1 == rgbaDof4);

    // Measure horizontal edge transition width (pixels with 0.05 < lum < 0.95) and L1 difference
    // vs pinhole along midline y = 30 around each target's inner silhouette edge.
    auto countTransitionPixels = [](const Framebuffer& fb, uint32_t xBegin, uint32_t xEnd,
                                    uint32_t y) -> uint32_t {
        uint32_t count = 0;
        for (uint32_t x = xBegin; x <= xEnd; ++x) {
            const auto px = fb.sampleLinearPixel(x, y);
            REQUIRE(px.has_value());
            const float lum = luminance(*px);
            if (lum > 0.05f && lum < 0.95f) {
                ++count;
            }
        }
        return count;
    };

    auto edgeL1Diff = [](const Framebuffer& a, const Framebuffer& b, uint32_t xBegin, uint32_t xEnd,
                         uint32_t y) -> float {
        float sum = 0.0f;
        for (uint32_t x = xBegin; x <= xEnd; ++x) {
            const auto pa = a.sampleLinearPixel(x, y);
            const auto pb = b.sampleLinearPixel(x, y);
            REQUIRE(pa.has_value());
            REQUIRE(pb.has_value());
            sum += std::abs(luminance(*pa) - luminance(*pb));
        }
        return sum;
    };

    const uint32_t pinholeRightWidth = countTransitionPixels(fbPinhole, 40, 53, 30);
    const uint32_t dofRightWidth = countTransitionPixels(fbDof4, 40, 53, 30);
    const uint32_t dofLeftWidth = countTransitionPixels(fbDof4, 28, 39, 30);

    CHECK(pinholeRightWidth <= 1u);
    CHECK(dofRightWidth >= 4u);
    CHECK(dofLeftWidth <= 2u);
    CHECK(dofRightWidth > dofLeftWidth * 2u);

    const float inFocusDiff = edgeL1Diff(fbPinhole, fbDof4, 28, 39, 30);
    const float outOfFocusDiff = edgeL1Diff(fbPinhole, fbDof4, 40, 53, 30);
    CHECK(inFocusDiff < 0.25f);
    CHECK(outOfFocusDiff > 1.0f);
    CHECK(outOfFocusDiff > inFocusDiff * 5.0f);
}

TEST_CASE("WhittedCpuEngine Film-Tile Splatting eliminates Mitchell negative-lobe speckles and "
          "stays bit-exact across threads",
          "[render][whitted][aa][splat]") {
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::ReconstructionFilter;
    using rs::scene::SamplePattern;
    using rs::scene::Scene;

    const Scene scene = Scene::createDefaultScene();

    RenderConfig cfg;
    cfg.width = 320;
    cfg.height = 200;
    cfg.samplesPerPixel = 16;
    cfg.samplePattern = SamplePattern::R2QuasiRandom;
    cfg.reconstructionFilter = ReconstructionFilter::Mitchell;
    cfg.filterRadius = 1.5f;
    cfg.adaptiveSampling = true;
    cfg.minAdaptiveSamples = 4;
    cfg.adaptiveThreshold = 0.015f;
    cfg.maxDepth = 5;
    cfg.tileSize = 16; // Force many cross-tile filter seams.
    cfg.threadCount = 4;

    Framebuffer fb4;
    const auto prog4 = renderBlocking(scene, cfg, fb4);
    REQUIRE(prog4.state == RenderState::Completed);

    // 1. Verify bit-for-bit determinism across 1 thread vs 4 threads with cross-tile splatting.
    cfg.threadCount = 1;
    Framebuffer fb1;
    const auto prog1 = renderBlocking(scene, cfg, fb1);
    REQUIRE(prog1.state == RenderState::Completed);
    CHECK(prog1.raysCast == prog4.raysCast);

    std::vector<uint8_t> rgba1;
    std::vector<uint8_t> rgba4;
    uint32_t w1 = 0, h1 = 0, w4 = 0, h4 = 0;
    REQUIRE(fb1.copyRgba8(rgba1, w1, h1));
    REQUIRE(fb4.copyRgba8(rgba4, w4, h4));
    CHECK(w1 == w4);
    CHECK(h1 == h4);
    CHECK(rgba1 == rgba4);

    // 2. Verify ZERO isolated single-pixel speckle dots inside smooth regions under Mitchell +
    // Adaptive AA (previously caused catastrophic weightSum cancellation on ~0.1% of pixels).
    uint32_t smoothSpeckles = 0;
    for (uint32_t y = 1; y + 1 < h4; ++y) {
        for (uint32_t x = 1; x + 1 < w4; ++x) {
            const size_t o = (static_cast<size_t>(y) * w4 + x) * 4u;
            const size_t oL = o - 4u;
            const size_t oR = o + 4u;
            const size_t oU = o - static_cast<size_t>(w4) * 4u;
            const size_t oD = o + static_cast<size_t>(w4) * 4u;

            int nbSpread = 0;
            for (size_t ch = 0; ch < 3; ++ch) {
                const int a = rgba4[oL + ch];
                const int b = rgba4[oR + ch];
                const int c = rgba4[oU + ch];
                const int d = rgba4[oD + ch];
                const int sp = std::max({a, b, c, d}) - std::min({a, b, c, d});
                nbSpread = std::max(nbSpread, sp);
            }
            if (nbSpread <= 15) {
                float maxDev = 0.0f;
                for (size_t ch = 0; ch < 3; ++ch) {
                    const float avg = 0.25f * static_cast<float>(rgba4[oL + ch] + rgba4[oR + ch] +
                                                                 rgba4[oU + ch] + rgba4[oD + ch]);
                    maxDev = std::max(maxDev, std::abs(static_cast<float>(rgba4[o + ch]) - avg));
                }
                if (maxDev > 25.0f) {
                    ++smoothSpeckles;
                }
            }
        }
    }
    CHECK(smoothSpeckles == 0u);

    // 3. Verify exact constant-color reproduction across borders & corners under Mitchell.
    Scene flatScene;
    RenderConfig flatCfg;
    flatCfg.width = 48;
    flatCfg.height = 48;
    flatCfg.samplesPerPixel = 8;
    flatCfg.reconstructionFilter = ReconstructionFilter::Mitchell;
    flatCfg.filterRadius = 1.5f;
    flatCfg.adaptiveSampling = true;
    flatCfg.minAdaptiveSamples = 4;
    flatCfg.useSkyGradient = false;
    flatCfg.backgroundColor = glm::vec3{0.25f, 0.50f, 0.75f};
    flatCfg.acesToneMap = false;
    flatCfg.tileSize = 16;
    flatCfg.threadCount = 4;

    Framebuffer fbFlat;
    REQUIRE(renderBlocking(flatScene, flatCfg, fbFlat).state == RenderState::Completed);
    for (uint32_t y = 0; y < flatCfg.height; ++y) {
        for (uint32_t x = 0; x < flatCfg.width; ++x) {
            const auto px = fbFlat.sampleLinearPixel(x, y);
            REQUIRE(px.has_value());
            CHECK(px->r == Catch::Approx(0.25f).margin(1e-4f));
            CHECK(px->g == Catch::Approx(0.50f).margin(1e-4f));
            CHECK(px->b == Catch::Approx(0.75f).margin(1e-4f));
        }
    }
}

TEST_CASE("WhittedCpuEngine hybrid glass and mirror reflection is not pruned by tiny Fresnel",
          "[render][whitted][reflection]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    Scene scene;

    // Bright emissive green wall behind the camera to be reflected by the hybrid surface.
    Material emitter;
    emitter.albedo = glm::vec3{0.0f};
    emitter.emission = glm::vec3{0.0f, 2.0f, 0.0f};
    const auto emitterId = scene.addMaterial(emitter);

    // Hybrid material: IOR 1.01 gives normal-incidence Fresnel ~= 2.5e-5 (< 1e-3 throughput
    // cutoff), while explicit mirrorWeight = 0.8 * (1 - 0.5) = 0.4 must still reflect the bright
    // wall.
    Material hybrid;
    hybrid.albedo = glm::vec3{0.0f};
    hybrid.transmission = 0.5f;
    hybrid.ior = 1.01f;
    hybrid.reflectivity = 0.8f;
    const auto hybridId = scene.addMaterial(hybrid);

    scene.addObject(
        PrimitiveType::Box, "HybridMirror",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{4.0f, 4.0f, 0.5f}},
        hybridId);
    scene.addObject(
        PrimitiveType::Box, "GreenBackdropBehindCamera",
        Transform{glm::vec3{0.0f, 0.0f, 8.0f}, glm::vec3{0.0f}, glm::vec3{20.0f, 20.0f, 0.5f}},
        emitterId);

    auto& cam = scene.renderCamera();
    cam.position = glm::vec3{0.0f, 0.0f, 3.0f};
    cam.target = glm::vec3{0.0f, 0.0f, 0.0f};

    RenderConfig cfg;
    cfg.width = 16;
    cfg.height = 16;
    cfg.samplesPerPixel = 1;
    cfg.maxDepth = 3;
    cfg.backgroundColor = glm::vec3{0.0f};
    cfg.useSkyGradient = false;
    cfg.ambientStrength = 0.0f;
    cfg.acesToneMap = false;
    cfg.threadCount = 1;

    Framebuffer fb;
    REQUIRE(renderBlocking(scene, cfg, fb).state == RenderState::Completed);

    const auto center = fb.sampleLinearPixel(8, 8);
    REQUIRE(center.has_value());
    CHECK(center->g > 0.5f);
}

TEST_CASE("Framebuffer resizeAndClear and copyDirtyRgba8 track exact dirty bounds",
          "[scene][framebuffer]") {
    using rs::scene::DirtyRect;
    using rs::scene::Framebuffer;

    Framebuffer fb;
    fb.resizeAndClear(32, 24, glm::vec3{0.0f}, 1.0f, false);

    std::vector<uint8_t> staging;
    uint32_t w = 0, h = 0;
    DirtyRect dirty{};
    REQUIRE(fb.copyDirtyRgba8(staging, w, h, dirty));
    CHECK(w == 32u);
    CHECK(h == 24u);
    CHECK(dirty.x0 == 0u);
    CHECK(dirty.y0 == 0u);
    CHECK(dirty.width == 32u);
    CHECK(dirty.height == 24u);

    // No writes since last copy => empty dirty rect.
    REQUIRE(fb.copyDirtyRgba8(staging, w, h, dirty));
    CHECK_FALSE(dirty.valid());

    // Write a single 4x4 tile at (8, 12) => dirty rect covers exactly [8..12) x [12..16).
    const std::vector<glm::vec3> tile(16, glm::vec3{1.0f, 0.0f, 0.0f});
    fb.writeTile(8, 12, 4, 4, tile, 1.0f, false);
    REQUIRE(fb.copyDirtyRgba8(staging, w, h, dirty));
    CHECK(dirty.x0 == 8u);
    CHECK(dirty.y0 == 12u);
    CHECK(dirty.width == 4u);
    CHECK(dirty.height == 4u);

    const size_t redOffset = (12u * 32u + 8u) * 4u;
    CHECK(staging[redOffset + 0u] == 255u);
    CHECK(staging[redOffset + 1u] == 0u);
    CHECK(staging[redOffset + 2u] == 0u);
    CHECK(staging[0] == 0u);

    // Concurrent lock-free stress: 8 disjoint tile writers + concurrent copyDirtyRgba8 reader must
    // deliver every single pixel into the staging buffer without losing any dirty tile.
    Framebuffer stressFb;
    stressFb.resizeAndClear(64, 64, glm::vec3{0.0f}, 1.0f, false);
    std::vector<uint8_t> liveStaging;
    DirtyRect liveDirty{};
    REQUIRE(stressFb.copyDirtyRgba8(liveStaging, w, h, liveDirty)); // initial full sync

    std::atomic<bool> writersDone{false};
    std::vector<std::thread> writers;
    for (uint32_t band = 0; band < 8u; ++band) {
        writers.emplace_back([&, band]() {
            const std::vector<glm::vec3> bandTile(64u * 8u, glm::vec3{0.0f, 1.0f, 0.0f});
            stressFb.writeTile(0u, band * 8u, 64u, 8u, bandTile, 1.0f, false);
        });
    }

    // Drain dirty rects concurrently while writers are running.
    std::thread reader([&]() {
        while (!writersDone.load(std::memory_order_acquire)) {
            uint32_t rw = 0, rh = 0;
            DirtyRect d{};
            (void)stressFb.copyDirtyRgba8(liveStaging, rw, rh, d);
            (void)stressFb.sampleLinearPixel(32, 32);
        }
    });

    for (auto& t : writers) {
        t.join();
    }
    writersDone.store(true, std::memory_order_release);
    reader.join();

    // One final dirty-rect sync after writers join must leave liveStaging 100% green (zero lost
    // dirty tiles across the atomic 64-bit packed dirty box).
    REQUIRE(stressFb.copyDirtyRgba8(liveStaging, w, h, liveDirty));
    for (size_t i = 0; i < 64u * 64u; ++i) {
        REQUIRE(liveStaging[i * 4u + 0u] == 0u);
        REQUIRE(liveStaging[i * 4u + 1u] == 255u);
        REQUIRE(liveStaging[i * 4u + 2u] == 0u);
        REQUIRE(liveStaging[i * 4u + 3u] == 255u);
    }
}

#if defined(__APPLE__)
TEST_CASE("WhittedMetalEngine matches WhittedCpuEngine on default scene, BVH, filters, and DoF",
          "[render][whitted][metal]") {
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::ReconstructionFilter;
    using rs::scene::Scene;

    const auto engines = rs::render::availableRenderEngines();
    bool hasMetal = false;
    for (const auto& info : engines) {
        if (info.id == "whitted_metal_gpu") {
            hasMetal = true;
            break;
        }
    }
    if (!hasMetal) {
        // Headless macOS CI VM without a virtual Metal GPU skips gracefully.
        SUCCEED("No Metal GPU available on this host; skipping GPU parity assertions");
        return;
    }

    const Scene scene = Scene::createDefaultScene();
    const auto snapshot = SceneSnapshot::buildFromScene(scene);

    RenderConfig cfg;
    cfg.width = 160;
    cfg.height = 100;
    cfg.samplesPerPixel = 4;
    cfg.adaptiveSampling = false;
    cfg.reconstructionFilter = ReconstructionFilter::Box;
    cfg.maxDepth = 5;
    cfg.threadCount = 4;

    Framebuffer fbCpu;
    Framebuffer fbGpu;
    {
        auto cpuRes = rs::render::createRenderEngine("whitted_cpu");
        REQUIRE(cpuRes.isOk());
        REQUIRE(cpuRes.value()->startRender(snapshot, cfg, fbCpu).isOk());
        cpuRes.value()->wait();
        REQUIRE(cpuRes.value()->progress().state == RenderState::Completed);
    }
    {
        auto gpuRes = rs::render::createRenderEngine("whitted_metal_gpu");
        REQUIRE(gpuRes.isOk());
        REQUIRE(gpuRes.value()->startRender(snapshot, cfg, fbGpu).isOk());
        gpuRes.value()->wait();
        const auto prog = gpuRes.value()->progress();
        REQUIRE(prog.state == RenderState::Completed);
        CHECK(prog.raysCast > 0u);
        CHECK(prog.samplesEvaluated == static_cast<uint64_t>(cfg.width) * cfg.height * 4u);
    }

    std::vector<uint8_t> rgbaCpu;
    std::vector<uint8_t> rgbaGpu;
    uint32_t w1 = 0, h1 = 0, w2 = 0, h2 = 0;
    REQUIRE(fbCpu.copyRgba8(rgbaCpu, w1, h1));
    REQUIRE(fbGpu.copyRgba8(rgbaGpu, w2, h2));
    REQUIRE(w1 == w2);
    REQUIRE(h1 == h2);

    // Mean absolute channel error across all 16,000 pixels (all 5 primitives, glass, mirror,
    // shadows, sky) must be tiny (< 1.5 sRGB levels out of 255).
    double totalAbsDiff = 0.0;
    const size_t pixelCount = static_cast<size_t>(w1) * static_cast<size_t>(h1);
    for (size_t i = 0; i < pixelCount; ++i) {
        for (size_t c = 0; c < 3u; ++c) {
            totalAbsDiff += std::abs(static_cast<double>(rgbaCpu[i * 4u + c]) -
                                     static_cast<double>(rgbaGpu[i * 4u + c]));
        }
    }
    const double mae = totalAbsDiff / static_cast<double>(pixelCount * 3u);
    CHECK(mae < 1.5);

    // Verify Mitchell reconstruction filter + adaptive sampling + DoF + Fog all succeed cleanly.
    RenderConfig fancyCfg = cfg;
    fancyCfg.samplesPerPixel = 8;
    fancyCfg.adaptiveSampling = true;
    fancyCfg.reconstructionFilter = ReconstructionFilter::Mitchell;
    fancyCfg.enableDof = true;
    fancyCfg.aperture = 0.08f;
    fancyCfg.focusDistance = 6.5f;
    fancyCfg.enableFog = true;
    fancyCfg.fogDensity = 0.04f;

    Framebuffer fbFancy;
    auto gpuRes = rs::render::createRenderEngine("whitted_metal_gpu");
    REQUIRE(gpuRes.isOk());
    REQUIRE(gpuRes.value()->startRender(snapshot, fancyCfg, fbFancy).isOk());
    gpuRes.value()->wait();
    CHECK(gpuRes.value()->progress().state == RenderState::Completed);
    CHECK(gpuRes.value()->progress().samplesEvaluated > 0u);

    // Verify GPU SAH BVH vs GPU linear scan match closely on a 64-object scene.
    Scene bvhScene;
    rs::scene::Material mat;
    mat.albedo = glm::vec3{0.7f, 0.35f, 0.25f};
    mat.reflectivity = 0.2f;
    const auto matId = bvhScene.addMaterial(mat);
    for (int i = 0; i < 64; ++i) {
        const float gx = static_cast<float>(i % 8) * 1.3f - 4.5f;
        const float gz = static_cast<float>(i / 8) * 1.3f - 4.5f;
        bvhScene.addObject(
            static_cast<rs::scene::PrimitiveType>(i % 4), "Obj" + std::to_string(i),
            rs::core::Transform{glm::vec3{gx, 0.4f, gz}, glm::vec3{0.0f}, glm::vec3{0.7f}}, matId);
    }
    bvhScene.addLight(rs::scene::LightType::Directional, "Sun",
                      rs::core::Transform{glm::vec3{5.0f, 10.0f, 5.0f},
                                          glm::vec3{-45.0f, 35.0f, 0.0f}, glm::vec3{1.0f}});
    bvhScene.renderCamera().position = glm::vec3{8.0f, 6.0f, 9.0f};
    bvhScene.renderCamera().target = glm::vec3{0.0f, 0.4f, 0.0f};
    const auto bvhSnap = SceneSnapshot::buildFromScene(bvhScene);

    RenderConfig bvhCfg = cfg;
    bvhCfg.samplesPerPixel = 1;
    Framebuffer fbGpuBvh;
    Framebuffer fbGpuLin;
    bvhCfg.useBvh = true;
    REQUIRE(gpuRes.value()->startRender(bvhSnap, bvhCfg, fbGpuBvh).isOk());
    gpuRes.value()->wait();
    REQUIRE(gpuRes.value()->progress().state == RenderState::Completed);

    bvhCfg.useBvh = false;
    REQUIRE(gpuRes.value()->startRender(bvhSnap, bvhCfg, fbGpuLin).isOk());
    gpuRes.value()->wait();
    REQUIRE(gpuRes.value()->progress().state == RenderState::Completed);

    std::vector<uint8_t> rgbaBvh, rgbaLin;
    REQUIRE(fbGpuBvh.copyRgba8(rgbaBvh, w1, h1));
    REQUIRE(fbGpuLin.copyRgba8(rgbaLin, w2, h2));
    CHECK(rgbaBvh == rgbaLin);
}
#endif
