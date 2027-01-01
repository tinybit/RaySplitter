#include "render/registry.hpp"
#include "render/render_engine.hpp"
#include "scene/framebuffer.hpp"
#include "scene/scene.hpp"
#include "scene/texture.hpp"
#include "scene/triangle_mesh.hpp"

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
    CHECK(engines[0].displayName == "Whitted (CPU)");

    auto engineRes = rs::render::createRenderEngine("whitted_cpu");
    REQUIRE(engineRes.isOk());
    REQUIRE(engineRes.value() != nullptr);
    CHECK(std::string{engineRes.value()->id()} == "whitted_cpu");
    CHECK(std::string{engineRes.value()->displayName()} == "Whitted (CPU)");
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
    scene.findLight(keyId)->intensity = 65.0f;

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

TEST_CASE("WhittedCpuEngine renders triangle mesh (icosphere + instanced transformed cubes) with "
          "two-level BVH deterministically",
          "[render][whitted][mesh][bvh]") {
    using rs::core::MeshId;
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::TriangleMesh;

    Scene scene;

    Material groundMat;
    groundMat.name = "Matte Ground";
    groundMat.albedo = glm::vec3{0.85f, 0.85f, 0.85f};
    groundMat.specular = glm::vec3{0.0f};
    const auto groundMatId = scene.addMaterial(groundMat);

    Material redMat;
    redMat.name = "Mesh Red";
    redMat.albedo = glm::vec3{0.92f, 0.14f, 0.14f};
    redMat.specular = glm::vec3{0.3f};
    redMat.shininess = 48.0f;
    const auto redMatId = scene.addMaterial(redMat);

    Material blueMat;
    blueMat.name = "Cube Blue";
    blueMat.albedo = glm::vec3{0.15f, 0.35f, 0.92f};
    blueMat.specular = glm::vec3{0.3f};
    blueMat.shininess = 48.0f;
    const auto blueMatId = scene.addMaterial(blueMat);

    // Matte ground plane at y = 0.
    scene.addObject(
        PrimitiveType::Plane, "Ground",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{20.0f, 1.0f, 20.0f}},
        groundMatId);

    // Mesh 1: smooth icosphere hovering above (0, 0, 0) to cast a crisp shadow directly on origin.
    const auto icoMeshId = scene.addMesh(TriangleMesh::makeIcosphere(2));
    scene.addMeshObject(
        icoMeshId, "Hovering Icosphere",
        Transform{glm::vec3{0.0f, 2.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.2f, 1.2f, 1.2f}},
        redMatId);

    // Mesh 2: single shared unit cube instanced 7 times with distinct transforms (9 total visible
    // objects >= 8, exercising the full two-level TLAS BVH4 -> per-mesh BLAS4 + Tri4Block path).
    const auto cubeMeshId = scene.addMesh(TriangleMesh::makeUnitCube());
    const std::array<Transform, 7> cubeTransforms = {{
        {glm::vec3{-2.6f, 0.55f, -1.6f}, glm::vec3{0.0f, 25.0f, 0.0f}, glm::vec3{1.1f, 1.1f, 1.1f}},
        {glm::vec3{-3.8f, 0.65f, -2.8f}, glm::vec3{10.0f, 45.0f, 0.0f},
         glm::vec3{0.9f, 1.3f, 0.9f}},
        {glm::vec3{2.6f, 0.55f, -1.6f}, glm::vec3{0.0f, -30.0f, 0.0f}, glm::vec3{1.1f, 1.1f, 1.1f}},
        {glm::vec3{3.8f, 0.65f, -2.8f}, glm::vec3{-8.0f, 60.0f, 0.0f}, glm::vec3{1.0f, 1.3f, 0.8f}},
        {glm::vec3{-2.2f, 0.50f, 1.6f}, glm::vec3{0.0f, 15.0f, 0.0f}, glm::vec3{0.9f, 1.0f, 0.9f}},
        {glm::vec3{2.2f, 0.50f, 1.6f}, glm::vec3{0.0f, -20.0f, 0.0f}, glm::vec3{0.9f, 1.0f, 0.9f}},
        {glm::vec3{0.0f, 0.60f, -3.5f}, glm::vec3{0.0f, 45.0f, 0.0f}, glm::vec3{1.2f, 1.2f, 1.2f}},
    }};
    for (size_t i = 0; i < cubeTransforms.size(); ++i) {
        scene.addMeshObject(cubeMeshId, "Cube Instance " + std::to_string(i), cubeTransforms[i],
                            blueMatId);
    }

    // Add a dangling mesh reference to verify SceneSnapshot skips missing meshes cleanly.
    scene.addMeshObject(MeshId{999999u}, "Missing Mesh", Transform{}, redMatId);

    const auto keyId =
        scene.addLight(LightType::Point, "Overhead Light",
                       Transform{glm::vec3{0.0f, 6.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
    scene.findLight(keyId)->intensity = 65.0f;

    // 1. Snapshot deduplication & missing-mesh skip verification.
    const auto checkSnap = SceneSnapshot::buildFromScene(scene);
    REQUIRE(checkSnap != nullptr);
    CHECK(checkSnap->objects.size() == 9u);
    CHECK(checkSnap->meshes.size() == 2u);

    // 2. Hero view: non-black hits on icosphere + instanced cubes, 1T vs 4T determinism, and
    // two-level BVH vs linear scan parity.
    scene.renderCamera().position = glm::vec3{0.0f, 2.0f, 6.2f};
    scene.renderCamera().target = glm::vec3{0.0f, 1.0f, 0.0f};
    scene.renderCamera().fovYDeg = 50.0f;

    RenderConfig cfg;
    cfg.width = 64;
    cfg.height = 48;
    cfg.samplesPerPixel = 2;
    cfg.maxDepth = 3;
    cfg.tileSize = 16;
    cfg.adaptiveSampling = false;
    cfg.useSkyGradient = false;
    cfg.backgroundColor = glm::vec3{0.0f};
    cfg.ambientStrength = 0.08f;
    cfg.acesToneMap = false;

    cfg.threadCount = 1;
    cfg.useBvh = true;
    Framebuffer fb1;
    const auto prog1 = renderBlocking(scene, cfg, fb1);
    REQUIRE(prog1.state == RenderState::Completed);

    cfg.threadCount = 4;
    Framebuffer fb4;
    const auto prog4 = renderBlocking(scene, cfg, fb4);
    REQUIRE(prog4.state == RenderState::Completed);
    CHECK(prog4.raysCast == prog1.raysCast);

    cfg.useBvh = false;
    Framebuffer fbLinear;
    REQUIRE(renderBlocking(scene, cfg, fbLinear).state == RenderState::Completed);

    std::vector<uint8_t> rgba1, rgba4, rgbaLin;
    uint32_t w1 = 0, h1 = 0, w4 = 0, h4 = 0, wL = 0, hL = 0;
    REQUIRE(fb1.copyRgba8(rgba1, w1, h1));
    REQUIRE(fb4.copyRgba8(rgba4, w4, h4));
    REQUIRE(fbLinear.copyRgba8(rgbaLin, wL, hL));
    CHECK(rgba1 == rgba4);
    CHECK(rgba1 == rgbaLin);

    uint32_t redMeshPixels = 0u;
    uint32_t blueCubePixels = 0u;
    for (uint32_t y = 0; y < cfg.height; ++y) {
        for (uint32_t x = 0; x < cfg.width; ++x) {
            const auto px = fb4.sampleLinearPixel(x, y);
            REQUIRE(px.has_value());
            if (px->r > 0.12f && px->r > px->b * 2.0f) {
                ++redMeshPixels;
            }
            if (px->b > 0.12f && px->b > px->r * 2.0f) {
                ++blueCubePixels;
            }
        }
    }
    CHECK(redMeshPixels > 20u);
    CHECK(blueCubePixels > 40u);

    // 3. Shadow cast by triangle mesh onto ground plane.
    scene.renderCamera().position = glm::vec3{0.0f, 1.5f, 5.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
    scene.renderCamera().fovYDeg = 45.0f;

    RenderConfig shadowCfg;
    shadowCfg.width = 64;
    shadowCfg.height = 64;
    shadowCfg.samplesPerPixel = 1;
    shadowCfg.maxDepth = 2;
    shadowCfg.useSkyGradient = false;
    shadowCfg.ambientStrength = 0.05f;
    shadowCfg.enableShadows = true;
    shadowCfg.acesToneMap = false;
    shadowCfg.threadCount = 2;

    Framebuffer fbShadowOn;
    REQUIRE(renderBlocking(scene, shadowCfg, fbShadowOn).state == RenderState::Completed);
    const auto shadowedPx = fbShadowOn.sampleLinearPixel(32, 32);
    const auto litPx = fbShadowOn.sampleLinearPixel(52, 32);
    REQUIRE(shadowedPx.has_value());
    REQUIRE(litPx.has_value());
    const float shadowedLum = luminance(*shadowedPx);
    const float litLum = luminance(*litPx);
    CHECK(litLum > 0.25f);
    CHECK(shadowedLum < litLum * 0.35f);

    shadowCfg.enableShadows = false;
    Framebuffer fbShadowOff;
    REQUIRE(renderBlocking(scene, shadowCfg, fbShadowOff).state == RenderState::Completed);
    const auto unshadowedPx = fbShadowOff.sampleLinearPixel(32, 32);
    REQUIRE(unshadowedPx.has_value());
    CHECK(luminance(*unshadowedPx) > shadowedLum * 3.0f);

    // 4. Mirror reflection of triangle mesh in a 100% reflective ground plane.
    Scene mirrorScene;
    Material mirrorMat;
    mirrorMat.name = "Pure Mirror";
    mirrorMat.albedo = glm::vec3{0.0f};
    mirrorMat.specular = glm::vec3{0.0f};
    mirrorMat.reflectivity = 1.0f;
    const auto mirrorMatId = mirrorScene.addMaterial(mirrorMat);

    Material redEmitter;
    redEmitter.name = "Emissive Mesh Red";
    redEmitter.albedo = glm::vec3{1.0f, 0.0f, 0.0f};
    redEmitter.emission = glm::vec3{1.5f, 0.0f, 0.0f};
    const auto redEmitterId = mirrorScene.addMaterial(redEmitter);

    mirrorScene.addObject(
        PrimitiveType::Plane, "Mirror Ground",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{16.0f, 1.0f, 16.0f}},
        mirrorMatId);

    const auto reflectIcoId = mirrorScene.addMesh(TriangleMesh::makeIcosphere(2));
    mirrorScene.addMeshObject(
        reflectIcoId, "Reflected Icosphere",
        Transform{glm::vec3{0.0f, 2.0f, -4.0f}, glm::vec3{0.0f}, glm::vec3{2.0f, 2.0f, 2.0f}},
        redEmitterId);

    mirrorScene.renderCamera().position = glm::vec3{0.0f, 2.0f, 4.0f};
    mirrorScene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
    mirrorScene.renderCamera().fovYDeg = 40.0f;

    RenderConfig reflCfg;
    reflCfg.width = 41;
    reflCfg.height = 41;
    reflCfg.samplesPerPixel = 1;
    reflCfg.maxDepth = 3;
    reflCfg.backgroundColor = glm::vec3{0.0f};
    reflCfg.useSkyGradient = false;
    reflCfg.enableReflections = true;
    reflCfg.acesToneMap = false;
    reflCfg.threadCount = 2;

    Framebuffer fbRefl;
    REQUIRE(renderBlocking(mirrorScene, reflCfg, fbRefl).state == RenderState::Completed);
    const auto reflCenter = fbRefl.sampleLinearPixel(20, 20);
    REQUIRE(reflCenter.has_value());
    CHECK(reflCenter->r > 1.0f);
    CHECK(reflCenter->g < 0.05f);
    CHECK(reflCenter->b < 0.05f);
}

TEST_CASE("WhittedCpuEngine samples albedo texture and tangent-space normal map on textured mesh",
          "[render][whitted][texture][normalmap]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::ProjectionType;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;
    using rs::scene::TriangleMesh;

    // Part A: 2x2 checkerboard albedo texture on the +Z face of a unit cube.
    {
        Scene scene;
        const auto checkerTexId = scene.addTexture(Texture::makeCheckerboard(64, 64, 32));

        Material checkerMat;
        checkerMat.name = "Checkerboard Matte";
        checkerMat.albedo = glm::vec3{1.0f, 1.0f, 1.0f};
        checkerMat.specular = glm::vec3{0.0f};
        checkerMat.albedoTextureId = checkerTexId;
        const auto checkerMatId = scene.addMaterial(checkerMat);

        const auto cubeId = scene.addMesh(TriangleMesh::makeUnitCube());
        scene.addMeshObject(
            cubeId, "Textured Cube",
            Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{2.0f, 2.0f, 2.0f}},
            checkerMatId);

        // Directional light shining directly along -Z (dirToLight = +Z onto front +Z cube face).
        const auto lightId = scene.addLight(
            LightType::Directional, "Front Light",
            Transform{glm::vec3{0.0f}, glm::vec3{90.0f, 0.0f, 0.0f}, glm::vec3{1.0f}});
        scene.findLight(lightId)->color = glm::vec3{1.0f};
        scene.findLight(lightId)->intensity = 3.5f;

        auto& cam = scene.renderCamera();
        cam.projection = ProjectionType::Orthographic;
        cam.position = glm::vec3{0.0f, 0.0f, 4.0f};
        cam.target = glm::vec3{0.0f, 0.0f, 0.0f};
        cam.orthoHalfHeight = 1.0f;

        RenderConfig cfg;
        cfg.width = 64;
        cfg.height = 64;
        cfg.samplesPerPixel = 1;
        cfg.maxDepth = 1;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.ambientStrength = 0.0f;
        cfg.acesToneMap = false;
        cfg.threadCount = 2;

        Framebuffer fb;
        REQUIRE(renderBlocking(scene, cfg, fb).state == RenderState::Completed);

        const auto topLeft = fb.sampleLinearPixel(16, 16);
        const auto topRight = fb.sampleLinearPixel(48, 16);
        const auto botLeft = fb.sampleLinearPixel(16, 48);
        const auto botRight = fb.sampleLinearPixel(48, 48);
        REQUIRE(topLeft.has_value());
        REQUIRE(topRight.has_value());
        REQUIRE(botLeft.has_value());
        REQUIRE(botRight.has_value());

        const float brightA = luminance(*topLeft);
        const float brightB = luminance(*botRight);
        const float darkA = luminance(*topRight);
        const float darkB = luminance(*botLeft);

        CHECK(brightA > 0.8f);
        CHECK(brightB > 0.8f);
        CHECK(darkA < 0.1f);
        CHECK(darkB < 0.1f);
        CHECK(brightA > darkA * 15.0f);
        CHECK(brightB > darkB * 15.0f);
    }

    // Part B: tangent-space normal map tilting left half toward +X and right half toward -X.
    {
        Scene scene;

        Texture normalMap;
        normalMap.name = "Split Tangent Normal";
        normalMap.colorSpace = TextureColorSpace::Linear;
        normalMap.width = 16;
        normalMap.height = 16;
        normalMap.rgba8.resize(16u * 16u * 4u);
        for (uint32_t y = 0; y < 16u; ++y) {
            for (uint32_t x = 0; x < 16u; ++x) {
                const size_t base = (static_cast<size_t>(y) * 16u + x) * 4u;
                // Left half: tsN ~= (+0.8, 0, +0.6); Right half: tsN ~= (-0.8, 0, +0.6).
                normalMap.rgba8[base + 0u] = (x < 8u) ? 230u : 26u;
                normalMap.rgba8[base + 1u] = 128u;
                normalMap.rgba8[base + 2u] = 204u;
                normalMap.rgba8[base + 3u] = 255u;
            }
        }
        const auto normalTexId = scene.addTexture(std::move(normalMap));

        Material normalMat;
        normalMat.name = "Normal Mapped Matte";
        normalMat.albedo = glm::vec3{0.8f, 0.8f, 0.8f};
        normalMat.specular = glm::vec3{0.0f};
        normalMat.normalTextureId = normalTexId;
        normalMat.normalStrength = 1.0f;
        const auto normalMatId = scene.addMaterial(normalMat);

        const auto cubeId = scene.addMesh(TriangleMesh::makeUnitCube());
        scene.addMeshObject(
            cubeId, "Normal Cube",
            Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{2.0f, 2.0f, 2.0f}},
            normalMatId);

        // Directional light coming from (+0.866, 0, +0.5): strongly illuminates +X-tilted normals
        // on the left half and turns away from -X-tilted normals on the right half.
        const auto lightId = scene.addLight(
            LightType::Directional, "Side Key",
            Transform{glm::vec3{0.0f}, glm::vec3{90.0f, 60.0f, 0.0f}, glm::vec3{1.0f}});
        scene.findLight(lightId)->color = glm::vec3{1.0f};
        scene.findLight(lightId)->intensity = rs::core::kPi;

        auto& cam = scene.renderCamera();
        cam.projection = ProjectionType::Orthographic;
        cam.position = glm::vec3{0.0f, 0.0f, 4.0f};
        cam.target = glm::vec3{0.0f, 0.0f, 0.0f};
        cam.orthoHalfHeight = 1.0f;

        RenderConfig cfg;
        cfg.width = 64;
        cfg.height = 64;
        cfg.samplesPerPixel = 1;
        cfg.maxDepth = 1;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.ambientStrength = 0.0f;
        cfg.acesToneMap = false;
        cfg.threadCount = 2;

        Framebuffer fbNormal;
        REQUIRE(renderBlocking(scene, cfg, fbNormal).state == RenderState::Completed);

        const auto leftNormal = fbNormal.sampleLinearPixel(16, 32);
        const auto rightNormal = fbNormal.sampleLinearPixel(48, 32);
        REQUIRE(leftNormal.has_value());
        REQUIRE(rightNormal.has_value());
        CHECK(luminance(*leftNormal) > 0.65f);
        CHECK(luminance(*rightNormal) < 0.05f);

        // Setting normalStrength = 0 flattens the perturbation so both halves match equally.
        scene.findMaterial(normalMatId)->normalStrength = 0.0f;
        Framebuffer fbFlat;
        REQUIRE(renderBlocking(scene, cfg, fbFlat).state == RenderState::Completed);
        const auto leftFlat = fbFlat.sampleLinearPixel(16, 32);
        const auto rightFlat = fbFlat.sampleLinearPixel(48, 32);
        REQUIRE(leftFlat.has_value());
        REQUIRE(rightFlat.has_value());
        CHECK(luminance(*leftFlat) == Catch::Approx(0.4f).margin(0.05f));
        CHECK(luminance(*rightFlat) == Catch::Approx(0.4f).margin(0.05f));
    }
}

TEST_CASE("WhittedCpuEngine samples HDRI equirectangular environment map for sky backdrop and "
          "reflections",
          "[render][whitted][hdri][environment]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;

    // Build synthetic 64x32 HDR float equirectangular map: dim blue everywhere except a bright
    // HDR directional patch (8.0, 4.0, 1.0) centered at u = 0.25, v = 0.5 (world dir (0, 0, -1)).
    Texture hdri;
    hdri.name = "Synthetic HDRI";
    hdri.colorSpace = TextureColorSpace::HdrFloat;
    hdri.width = 64;
    hdri.height = 32;
    hdri.rgbFloat.resize(64u * 32u * 3u);
    for (uint32_t y = 0; y < 32u; ++y) {
        for (uint32_t x = 0; x < 64u; ++x) {
            const bool inPatch = (x >= 12u && x <= 20u && y >= 12u && y <= 20u);
            const size_t base = (static_cast<size_t>(y) * 64u + x) * 3u;
            hdri.rgbFloat[base + 0u] = inPatch ? 8.0f : 0.05f;
            hdri.rgbFloat[base + 1u] = inPatch ? 4.0f : 0.08f;
            hdri.rgbFloat[base + 2u] = inPatch ? 1.0f : 0.15f;
        }
    }

    Scene scene;
    const auto envTexId = scene.addTexture(std::move(hdri));
    scene.renderSettings().environmentTextureId = envTexId;

    // Part A: Sky backdrop directly samples HDR radiance, scales with intensity, and rotates.
    scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 0.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, -1.0f};
    scene.renderCamera().fovYDeg = 45.0f;

    RenderConfig cfg;
    cfg.width = 33;
    cfg.height = 33;
    cfg.samplesPerPixel = 1;
    cfg.maxDepth = 3;
    cfg.useSkyGradient = true;
    cfg.environmentIntensity = 1.0f;
    cfg.environmentRotationDeg = 0.0f;
    cfg.acesToneMap = false;
    cfg.threadCount = 2;

    Framebuffer fbSky0;
    REQUIRE(renderBlocking(scene, cfg, fbSky0).state == RenderState::Completed);
    const auto skyCenter0 = fbSky0.sampleLinearPixel(16, 16);
    REQUIRE(skyCenter0.has_value());
    CHECK(skyCenter0->r == Catch::Approx(8.0f).margin(0.1f));
    CHECK(skyCenter0->g == Catch::Approx(4.0f).margin(0.1f));
    CHECK(skyCenter0->b == Catch::Approx(1.0f).margin(0.1f));

    // Intensity multiplier scales linear HDR radiance proportionally.
    cfg.environmentIntensity = 2.0f;
    Framebuffer fbSky2x;
    REQUIRE(renderBlocking(scene, cfg, fbSky2x).state == RenderState::Completed);
    const auto skyCenter2x = fbSky2x.sampleLinearPixel(16, 16);
    REQUIRE(skyCenter2x.has_value());
    CHECK(skyCenter2x->r == Catch::Approx(16.0f).margin(0.2f));

    // Rotating the HDRI by 180 degrees moves the bright patch behind the camera (+Z),
    // leaving -Z showing the dim blue base radiance.
    cfg.environmentIntensity = 1.0f;
    cfg.environmentRotationDeg = 180.0f;
    Framebuffer fbSky180;
    REQUIRE(renderBlocking(scene, cfg, fbSky180).state == RenderState::Completed);
    const auto skyCenter180 = fbSky180.sampleLinearPixel(16, 16);
    REQUIRE(skyCenter180.has_value());
    CHECK(skyCenter180->r < 0.2f);
    CHECK(skyCenter180->b > skyCenter180->r);

    // Part B: 100% reflective sphere reflects +Z back toward the rotated HDR patch.
    Material mirrorMat;
    mirrorMat.name = "Chrome Sphere";
    mirrorMat.albedo = glm::vec3{0.0f};
    mirrorMat.specular = glm::vec3{0.0f};
    mirrorMat.reflectivity = 1.0f;
    const auto mirrorId = scene.addMaterial(mirrorMat);
    scene.addObject(
        PrimitiveType::Sphere, "Mirror Ball",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{2.0f, 2.0f, 2.0f}},
        mirrorId);

    scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 4.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};

    // At rotation = 0 deg, center reflection goes along +Z (u = 0.75 -> dim blue).
    cfg.environmentRotationDeg = 0.0f;
    Framebuffer fbMirror0;
    REQUIRE(renderBlocking(scene, cfg, fbMirror0).state == RenderState::Completed);
    const auto mirrorCenter0 = fbMirror0.sampleLinearPixel(16, 16);
    REQUIRE(mirrorCenter0.has_value());
    CHECK(mirrorCenter0->r < 0.2f);
    CHECK(mirrorCenter0->b > mirrorCenter0->r);

    // At rotation = 180 deg, center reflection along +Z hits the bright HDR patch (u = 0.25).
    cfg.environmentRotationDeg = 180.0f;
    Framebuffer fbMirror180;
    REQUIRE(renderBlocking(scene, cfg, fbMirror180).state == RenderState::Completed);
    const auto mirrorCenter180 = fbMirror180.sampleLinearPixel(16, 16);
    REQUIRE(mirrorCenter180.has_value());
    CHECK(mirrorCenter180->r == Catch::Approx(8.0f).margin(0.1f));
    CHECK(mirrorCenter180->g == Catch::Approx(4.0f).margin(0.1f));
    CHECK(mirrorCenter180->b == Catch::Approx(1.0f).margin(0.1f));
}

#if defined(__APPLE__)
TEST_CASE("WhittedMetalEngine matches WhittedCpuEngine on triangle meshes, BLAS, textures, normal "
          "maps, and HDRI",
          "[render][whitted][metal][mesh][texture][hdri]") {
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
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;
    using rs::scene::TriangleMesh;

    const auto engines = rs::render::availableRenderEngines();
    bool hasMetal = false;
    for (const auto& info : engines) {
        if (info.id == "whitted_metal_gpu") {
            hasMetal = true;
            break;
        }
    }
    if (!hasMetal) {
        SUCCEED("No Metal GPU available on this host; skipping GPU mesh/texture/HDRI parity");
        return;
    }

    Scene scene;

    // 1. Equirectangular float32 HDRI sky environment map
    Texture hdri;
    hdri.name = "Synthetic Studio HDRI";
    hdri.colorSpace = TextureColorSpace::HdrFloat;
    hdri.width = 32;
    hdri.height = 16;
    hdri.rgbFloat.resize(static_cast<size_t>(hdri.width) * hdri.height * 3u);
    for (uint32_t y = 0; y < hdri.height; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(hdri.height);
        for (uint32_t x = 0; x < hdri.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(hdri.width);
            const float sunSpot =
                (std::abs(u - 0.35f) < 0.12f && std::abs(v - 0.30f) < 0.15f) ? 3.5f : 0.0f;
            const size_t idx = (static_cast<size_t>(y) * hdri.width + x) * 3u;
            hdri.rgbFloat[idx + 0u] = 0.12f + 0.25f * (1.0f - v) + sunSpot * 1.1f;
            hdri.rgbFloat[idx + 1u] = 0.16f + 0.30f * (1.0f - v) + sunSpot * 0.85f;
            hdri.rgbFloat[idx + 2u] = 0.24f + 0.45f * (1.0f - v) + sunSpot * 0.50f;
        }
    }
    const auto hdriId = scene.addTexture(std::move(hdri));
    scene.renderSettings().environmentTextureId = hdriId;
    scene.renderSettings().environmentIntensity = 1.25f;
    scene.renderSettings().environmentRotationDeg = 30.0f;

    // 2. Checkerboard albedo + split tangent-space normal map + metallic-roughness map
    const auto checkerId = scene.addTexture(Texture::makeCheckerboard(16, 16, 4));

    Texture normalMap;
    normalMap.name = "Tilted Normal";
    normalMap.colorSpace = TextureColorSpace::Linear;
    normalMap.width = 8;
    normalMap.height = 8;
    normalMap.rgba8.resize(static_cast<size_t>(normalMap.width) * normalMap.height * 4u);
    for (uint32_t y = 0; y < normalMap.height; ++y) {
        for (uint32_t x = 0; x < normalMap.width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * normalMap.width + x) * 4u;
            normalMap.rgba8[idx + 0u] = (x < 4u) ? 186u : 70u;
            normalMap.rgba8[idx + 1u] = 128u;
            normalMap.rgba8[idx + 2u] = 240u;
            normalMap.rgba8[idx + 3u] = 255u;
        }
    }
    const auto normalMapId = scene.addTexture(std::move(normalMap));

    // 3. Textured cube mesh + smooth metallic icosphere mesh + glossy ground plane
    const auto cubeMeshId = scene.addMesh(TriangleMesh::makeUnitCube());
    const auto icoMeshId = scene.addMesh(TriangleMesh::makeIcosphere(2));

    Material groundMat;
    groundMat.name = "Reflective Ground";
    groundMat.albedo = glm::vec3{0.35f, 0.38f, 0.42f};
    groundMat.reflectivity = 0.40f;
    const auto groundMatId = scene.addMaterial(groundMat);

    Material texturedMat;
    texturedMat.name = "Checker Normal Cube";
    texturedMat.albedo = glm::vec3{1.0f};
    texturedMat.specular = glm::vec3{0.8f};
    texturedMat.shininess = 48.0f;
    texturedMat.albedoTextureId = checkerId;
    texturedMat.normalTextureId = normalMapId;
    texturedMat.normalStrength = 0.85f;
    const auto texturedMatId = scene.addMaterial(texturedMat);

    Material chromeIcoMat;
    chromeIcoMat.name = "Chrome Icosphere";
    chromeIcoMat.albedo = glm::vec3{0.90f, 0.72f, 0.35f};
    chromeIcoMat.specular = glm::vec3{1.0f, 0.9f, 0.7f};
    chromeIcoMat.shininess = 128.0f;
    chromeIcoMat.reflectivity = 0.65f;
    chromeIcoMat.metallic = 0.85f;
    const auto chromeIcoMatId = scene.addMaterial(chromeIcoMat);

    scene.addObject(
        PrimitiveType::Plane, "Ground",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{16.0f, 1.0f, 16.0f}},
        groundMatId);
    scene.addMeshObject(
        cubeMeshId, "Textured Cube",
        Transform{glm::vec3{-1.15f, 0.75f, 0.2f}, glm::vec3{0.0f, 22.0f, 0.0f}, glm::vec3{1.5f}},
        texturedMatId);
    scene.addMeshObject(icoMeshId, "Chrome Icosphere",
                        Transform{glm::vec3{1.15f, 0.90f, -0.2f}, glm::vec3{0.0f}, glm::vec3{1.8f}},
                        chromeIcoMatId);

    scene.addLight(LightType::Point, "Key",
                   Transform{glm::vec3{3.5f, 5.5f, 4.5f}, glm::vec3{0.0f}, glm::vec3{1.0f}});

    scene.renderCamera().position = glm::vec3{0.0f, 2.2f, 5.4f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.8f, 0.0f};
    scene.renderCamera().fovYDeg = 42.0f;

    const auto snapshot = SceneSnapshot::buildFromScene(scene);
    REQUIRE(snapshot->meshes.size() == 2u);
    REQUIRE(snapshot->textures.size() == 3u);
    REQUIRE(snapshot->environmentTexIndex >= 0);

    RenderConfig cfg = RenderConfig::fromSceneSettings(scene.renderSettings(), "whitted_cpu");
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
        REQUIRE(gpuRes.value()->progress().state == RenderState::Completed);
    }

    std::vector<uint8_t> rgbaCpu;
    std::vector<uint8_t> rgbaGpu;
    uint32_t w1 = 0, h1 = 0, w2 = 0, h2 = 0;
    REQUIRE(fbCpu.copyRgba8(rgbaCpu, w1, h1));
    REQUIRE(fbGpu.copyRgba8(rgbaGpu, w2, h2));
    REQUIRE(w1 == w2);
    REQUIRE(h1 == h2);

    double totalAbsDiff = 0.0;
    const size_t pixelCount = static_cast<size_t>(w1) * static_cast<size_t>(h1);
    for (size_t i = 0; i < pixelCount; ++i) {
        for (size_t c = 0; c < 3u; ++c) {
            totalAbsDiff += std::abs(static_cast<double>(rgbaCpu[i * 4u + c]) -
                                     static_cast<double>(rgbaGpu[i * 4u + c]));
        }
    }
    const double mae = totalAbsDiff / static_cast<double>(pixelCount * 3u);
    CHECK(mae < 2.0);
}
#endif

TEST_CASE("Audit Wave 3: SceneSnapshot HDRI CDF/NaN guards, Box-room interior lighting, ortho "
          "fog, Area light doubleSided, disabled-refraction shadows, and framebuffer preservation",
          "[render][whitted][audit]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::ProjectionType;
    using rs::scene::ReconstructionFilter;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;

    std::vector<std::string> engines = {"whitted_cpu"};
#if defined(RS_HAS_METAL_ENGINE)
    if (rs::render::whitted_metal::WhittedMetalEngine::isAvailable()) {
        engines.emplace_back("whitted_metal_gpu");
    }
#endif

    auto renderWith = [](const std::string& engineId,
                         const std::shared_ptr<const SceneSnapshot>& snap, const RenderConfig& cfg,
                         Framebuffer& fb) {
        auto res = rs::render::createRenderEngine(engineId);
        REQUIRE(res.isOk());
        auto eng = std::move(res).value();
        REQUIRE(eng->startRender(snap, cfg, fb).isOk());
        eng->wait();
        REQUIRE(eng->progress().state == RenderState::Completed);
    };

    SECTION("C3-010: buildHdriImportanceTable area-integrates tiny 1-texel sun, isolates NaNs, and "
            "matches exact quantized CDF differences") {
        Scene scene;
        Texture hdri;
        hdri.colorSpace = TextureColorSpace::HdrFloat;
        hdri.width = 1024u; // Downsampled 2x to 512x256 in CDF
        hdri.height = 512u;
        hdri.rgbFloat.assign(static_cast<size_t>(hdri.width) * hdri.height * 3u, 0.01f);
        // Place a bright 1-texel sun at an off-center sub-texel (201, 255) AND a NaN texel nearby.
        const size_t sunBase = (255u * size_t{hdri.width} + 201u) * 3u;
        hdri.rgbFloat[sunBase + 0u] = 5000.0f;
        hdri.rgbFloat[sunBase + 1u] = 5000.0f;
        hdri.rgbFloat[sunBase + 2u] = 5000.0f;
        const size_t nanBase = (255u * size_t{hdri.width} + 200u) * 3u;
        hdri.rgbFloat[nanBase + 0u] = std::numeric_limits<float>::quiet_NaN();

        const auto texId = scene.addTexture(std::move(hdri));
        scene.renderSettings().environmentTextureId = texId;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        REQUIRE(snap->hdriImportance.valid());
        const auto& tbl = snap->hdriImportance;
        REQUIRE(tbl.width == 512u);
        REQUIRE(tbl.height == 256u);

        // Cell (100, 127) covers texels [200..201] x [254..255]: must capture the sun (NOT NaN or
        // missed) and dominate average pixel PDF!
        const float sunCellPdf = tbl.pixelPdf[127u * tbl.width + 100u];
        CHECK(std::isfinite(sunCellPdf));
        CHECK(sunCellPdf > 0.05f);

        // Exact CDF-vs-PDF parity across the entire table.
        double pdfSum = 0.0;
        for (uint32_t y = 0u; y < tbl.height; ++y) {
            const float pRow = tbl.marginalCdf[y + 1u] - tbl.marginalCdf[y];
            const size_t cdfRow = static_cast<size_t>(y) * (tbl.width + 1u);
            for (uint32_t x = 0u; x < tbl.width; ++x) {
                const float pCol =
                    tbl.conditionalCdf[cdfRow + x + 1u] - tbl.conditionalCdf[cdfRow + x];
                const float pdf = tbl.pixelPdf[static_cast<size_t>(y) * tbl.width + x];
                REQUIRE(pdf == Catch::Approx(pRow * pCol).margin(1e-6f));
                pdfSum += static_cast<double>(pdf);
            }
        }
        CHECK(pdfSum == Catch::Approx(1.0).margin(1e-3));
    }

    SECTION("C3-001: Point light inside an enclosing Box room illuminates interior sphere on CPU & "
            "Metal") {
        Scene scene;
        Material matte;
        matte.albedo = glm::vec3{0.85f, 0.85f, 0.85f};
        matte.roughness = 0.9f;
        const auto matId = scene.addMaterial(matte);

        // Large enclosing box room [-10, +10]^3.
        scene.addObject(PrimitiveType::Box, "Room",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{20.0f}}, matId);
        // Interior sphere at origin illuminated by interior point light at (0, 2, 2).
        scene.addObject(PrimitiveType::Sphere, "Target",
                        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{2.0f}},
                        matId);
        const auto lid = scene.addLight(
            LightType::Point, "RoomLight",
            Transform{glm::vec3{0.0f, 2.0f, 2.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(lid)->intensity = 25.0f;

        scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 4.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};

        const auto snap = SceneSnapshot::buildFromScene(scene);
        RenderConfig cfg{};
        cfg.width = 48;
        cfg.height = 48;
        cfg.samplesPerPixel = 1;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = ReconstructionFilter::Box;
        cfg.ambientStrength = 0.0f; // Zero ambient -> ONLY direct interior light can illuminate!
        cfg.enableShadows = true;
        cfg.useBvh = true;

        for (const std::string& engId : engines) {
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            const auto center = fb.sampleLinearPixel(24, 24);
            REQUIRE(center.has_value());
            INFO("Engine: " << engId);
            CHECK(center->r > 0.25f);
            CHECK(center->g > 0.25f);
            CHECK(center->b > 0.25f);
        }
    }

    SECTION(
        "C3-004: Orthographic camera with fog uses distance from camera, not orthoNear = -500") {
        Scene scene;
        Material redMat;
        redMat.albedo = glm::vec3{0.95f, 0.05f, 0.05f};
        const auto redId = scene.addMaterial(redMat);
        scene.addObject(PrimitiveType::Sphere, "RedSphere",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{4.0f}}, redId);
        const auto lid = scene.addLight(
            LightType::Point, "FrontKey",
            Transform{glm::vec3{0.0f, 0.0f, 5.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(lid)->intensity = 10.0f;

        auto& cam = scene.renderCamera();
        cam.projection = ProjectionType::Orthographic;
        cam.position = glm::vec3{0.0f, 0.0f, 5.0f};
        cam.target = glm::vec3{0.0f, 0.0f, 0.0f};
        cam.orthoHalfHeight = 3.0f;
        cam.orthoNear = -500.0f;
        cam.orthoFar = 500.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        RenderConfig cfg{};
        cfg.width = 48;
        cfg.height = 48;
        cfg.samplesPerPixel = 1;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = ReconstructionFilter::Box;
        cfg.enableFog = true;
        cfg.fogDensity = 0.05f;
        cfg.fogColor = glm::vec3{0.0f, 0.0f, 1.0f}; // Pure blue fog

        for (const std::string& engId : engines) {
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            const auto center = fb.sampleLinearPixel(24, 24);
            REQUIRE(center.has_value());
            INFO("Engine: " << engId);
            // Distance is ~3 units (not 503!), so sphere must stay strongly red rather than solid
            // blue.
            CHECK(center->r > center->b);
        }
    }

    SECTION("C3-021: One-sided Area light does not illuminate geometry behind its emitting plane") {
        Scene scene;
        Material matte;
        matte.albedo = glm::vec3{1.0f};
        const auto matId = scene.addMaterial(matte);
        // Sphere at y = +3, camera at (0, 2, 4), Area light at (0, 0, 3) emitting DOWN (-Y):
        // Light sits in front of the sphere's +Z face (dot(N, L) > 0), but the sphere sits on
        // the BACK (+Y) side of the Area light's -Y emission plane!
        scene.addObject(PrimitiveType::Sphere, "AboveSphere",
                        Transform{glm::vec3{0.0f, 3.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{2.0f}},
                        matId);
        const auto areaId = scene.addLight(
            LightType::Area, "DownwardSoftbox",
            Transform{glm::vec3{0.0f, 0.0f, 3.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(areaId)->intensity = 25.0f;
        scene.findLight(areaId)->doubleSided = false;

        scene.renderCamera().position = glm::vec3{0.0f, 2.0f, 4.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 3.0f, 0.0f};

        RenderConfig cfg{};
        cfg.width = 32;
        cfg.height = 32;
        cfg.samplesPerPixel = 1;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = ReconstructionFilter::Box;
        cfg.ambientStrength = 0.0f;

        const auto snapOneSided = SceneSnapshot::buildFromScene(scene);
        scene.findLight(areaId)->doubleSided = true;
        const auto snapDoubleSided = SceneSnapshot::buildFromScene(scene);

        for (const std::string& engId : engines) {
            Framebuffer fbOne;
            Framebuffer fbTwo;
            renderWith(engId, snapOneSided, cfg, fbOne);
            renderWith(engId, snapDoubleSided, cfg, fbTwo);
            const auto pOne = fbOne.sampleLinearPixel(16, 16);
            const auto pTwo = fbTwo.sampleLinearPixel(16, 16);
            REQUIRE(pOne.has_value());
            REQUIRE(pTwo.has_value());
            INFO("Engine: " << engId);
            CHECK(pOne->r < 1e-3f);
            CHECK(pTwo->r > 0.1f);
        }
    }

    SECTION("C3-022: Transmissive glass casts opaque shadow when enableRefractions == false") {
        Scene scene;
        Material floorMat;
        floorMat.albedo = glm::vec3{1.0f};
        const auto floorId = scene.addMaterial(floorMat);
        Material glassMat;
        glassMat.albedo = glm::vec3{1.0f};
        glassMat.transmission = 0.98f;
        glassMat.ior = 1.5f;
        const auto glassId = scene.addMaterial(glassMat);

        scene.addObject(PrimitiveType::Plane, "Floor",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{10.0f, 1.0f, 10.0f}},
                        floorId);
        scene.addObject(PrimitiveType::Sphere, "GlassBlocker",
                        Transform{glm::vec3{0.0f, 3.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{2.0f}},
                        glassId);
        const auto lid = scene.addLight(
            LightType::Point, "Overhead",
            Transform{glm::vec3{0.0f, 8.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(lid)->intensity = 25.0f;

        scene.renderCamera().position = glm::vec3{0.0f, 1.2f, 3.5f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        const auto snap = SceneSnapshot::buildFromScene(scene);

        RenderConfig cfg{};
        cfg.width = 48;
        cfg.height = 48;
        cfg.samplesPerPixel = 1;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = ReconstructionFilter::Box;
        cfg.ambientStrength = 0.0f;
        cfg.enableShadows = true;
        cfg.enableRefractions = false;

        for (const std::string& engId : engines) {
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            const auto shadowCenter = fb.sampleLinearPixel(24, 24);
            REQUIRE(shadowCenter.has_value());
            INFO("Engine: " << engId);
            CHECK(shadowCenter->r < 1e-3f);
        }
    }

    SECTION("C3-014, C3-015, C3-026, C3-031: NaN sanitization, depth 20, spp==0 parity, and "
            "failed startRender preserves existing framebuffer") {
        Scene scene = Scene::createDefaultScene();
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        scene.materials().back().shininess = kNan;
        scene.materials().back().ior = kNan;
        scene.renderSettings().focusDistance = kNan;
        scene.renderSettings().whitted.ambientStrength = kNan;
        scene.renderCamera().orthoNear = kNan;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        RenderConfig cfg = RenderConfig::fromSceneSettings(scene.renderSettings(), "whitted_cpu");
        cfg.width = 32;
        cfg.height = 32;
        cfg.samplesPerPixel = 0; // C3-031: clamped to 1 on both CPU and Metal
        cfg.maxDepth = 20;       // C3-015: > 16 works cleanly on both CPU and Metal
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = ReconstructionFilter::Box;

        for (const std::string& engId : engines) {
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            const auto goodPixel = fb.sampleLinearPixel(16, 16);
            REQUIRE(goodPixel.has_value());
            CHECK(std::isfinite(goodPixel->r));
            CHECK(std::isfinite(goodPixel->g));
            CHECK(std::isfinite(goodPixel->b));

            // C3-026: Failing startRender must NOT destroy the completed framebuffer!
            RenderConfig badCfg = cfg;
            badCfg.width = 0;
            auto engRes = rs::render::createRenderEngine(engId);
            REQUIRE(engRes.isOk());
            CHECK(engRes.value()->startRender(snap, badCfg, fb).isErr());
            CHECK(fb.width() == 32u);
            CHECK(fb.height() == 32u);
            const auto preserved = fb.sampleLinearPixel(16, 16);
            REQUIRE(preserved.has_value());
            CHECK(preserved->r == Catch::Approx(goodPixel->r));
        }
    }
}

TEST_CASE(
    "Whitted and Path Tracer match photometric exposure on Point, Directional & default scenes",
    "[render][lighting]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    // 1. Exact Lambertian direct irradiance match on a matte plane under Point + Directional lights
    //    (zero ambient / black background, 1 bounce) -> Whitted CPU, Whitted Metal, and Path Tracer
    //    CPU must all agree on exact (albedo / pi) * (intensity / d^2 * ndotl).
    {
        Scene scene;
        Material matte;
        matte.name = "Matte";
        matte.albedo = glm::vec3{0.5f, 0.4f, 0.3f};
        matte.specular = glm::vec3{0.0f};
        matte.roughness = 1.0f;
        matte.metallic = 0.0f;
        const auto matteId = scene.addMaterial(matte);

        scene.addObject(PrimitiveType::Plane, "Floor",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{20.0f, 1.0f, 20.0f}},
                        matteId);

        const auto ptId = scene.addLight(
            LightType::Point, "KeyPoint",
            Transform{glm::vec3{0.0f, 5.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(ptId)->color = glm::vec3{1.0f};
        scene.findLight(ptId)->intensity = 50.0f; // At d=5m: 50/25 = 2.0 irradiance
        scene.findLight(ptId)->radius = 0.0f;

        scene.renderCamera().position = glm::vec3{0.0f, 3.0f, 3.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};

        RenderConfig cfg{};
        cfg.width = 32;
        cfg.height = 32;
        cfg.samplesPerPixel = 8;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = rs::scene::ReconstructionFilter::Box;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.ambientStrength = 0.0f;
        cfg.maxDepth = 1;
        cfg.pathTracerBounces = 1;
        cfg.acesToneMap = false;

        const auto snap = SceneSnapshot::buildFromScene(scene);

        auto renderEngine = [&](const char* engId) -> glm::vec3 {
            auto engRes = rs::render::createRenderEngine(engId);
            REQUIRE(engRes.isOk());
            Framebuffer fb;
            REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
            engRes.value()->wait();
            REQUIRE(engRes.value()->progress().state == RenderState::Completed);
            const auto px = fb.sampleLinearPixel(16, 16);
            REQUIRE(px.has_value());
            return *px;
        };

        // Expected analytical diffuse radiance at origin: albedo * (1 / pi) * (50 / 25) = albedo *
        // 2/pi
        const glm::vec3 expected = matte.albedo * (2.0f / rs::core::kPi);
        const glm::vec3 whittedCpu = renderEngine("whitted_cpu");
        const glm::vec3 ptCpu = renderEngine("pathtracer_cpu");

        CHECK(whittedCpu.r == Catch::Approx(expected.r).margin(0.02f));
        CHECK(whittedCpu.g == Catch::Approx(expected.g).margin(0.02f));
        CHECK(whittedCpu.b == Catch::Approx(expected.b).margin(0.02f));
        CHECK(whittedCpu.r == Catch::Approx(ptCpu.r).margin(0.025f));
        CHECK(whittedCpu.g == Catch::Approx(ptCpu.g).margin(0.025f));
        CHECK(whittedCpu.b == Catch::Approx(ptCpu.b).margin(0.025f));
    }

    // 2. Default starter scene: mean ground exposure stays well-balanced (not blown out) and
    //    Whitted vs Path Tracer mean scene luminance stays within 25% of each other.
    {
        const Scene defaultScene = Scene::createDefaultScene();
        const auto snap = SceneSnapshot::buildFromScene(defaultScene);
        RenderConfig cfg =
            RenderConfig::fromSceneSettings(defaultScene.renderSettings(), "whitted_cpu");
        cfg.width = 64;
        cfg.height = 40;
        cfg.samplesPerPixel = 8;
        cfg.adaptiveSampling = false;
        cfg.maxDepth = 4;
        cfg.pathTracerBounces = 4;

        auto meanLum = [&](const char* engId) -> float {
            auto engRes = rs::render::createRenderEngine(engId);
            REQUIRE(engRes.isOk());
            Framebuffer fb;
            REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
            engRes.value()->wait();
            REQUIRE(engRes.value()->progress().state == RenderState::Completed);
            double sum = 0.0;
            uint32_t count = 0;
            for (uint32_t y = 0; y < cfg.height; ++y) {
                for (uint32_t x = 0; x < cfg.width; ++x) {
                    if (const auto px = fb.sampleLinearPixel(x, y)) {
                        sum += luminance(*px);
                        ++count;
                    }
                }
            }
            return (count > 0u) ? static_cast<float>(sum / static_cast<double>(count)) : 0.0f;
        };

        const float whittedMean = meanLum("whitted_cpu");
        const float ptMean = meanLum("pathtracer_cpu");
        CHECK(whittedMean > 0.12f);
        CHECK(whittedMean < 0.45f);
        CHECK(ptMean > 0.12f);
        CHECK(ptMean < 0.45f);
        CHECK(std::abs(whittedMean - ptMean) < std::max(whittedMean, ptMean) * 0.25f);
    }
}

TEST_CASE("Distributed Whitted (1984): Soft shadows, glossy reflections, RTAO, volumetric "
          "god-rays & Metal HW RT parity",
          "[render][whitted][distributed]") {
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
    using rs::scene::TriangleMesh;

    std::vector<std::string> engines = {"whitted_cpu"};
    for (const auto& info : rs::render::availableRenderEngines()) {
        if (info.id == "whitted_metal_gpu") {
            engines.emplace_back("whitted_metal_gpu");
            break;
        }
    }

    auto renderWith = [](const std::string& engineId,
                         const std::shared_ptr<const SceneSnapshot>& snap, const RenderConfig& cfg,
                         Framebuffer& fb) {
        auto res = rs::render::createRenderEngine(engineId);
        REQUIRE(res.isOk());
        auto eng = std::move(res).value();
        REQUIRE(eng->startRender(snap, cfg, fb).isOk());
        eng->wait();
        REQUIRE(eng->progress().state == RenderState::Completed);
    };

    auto computeNormalizedSrgbMaeVec = [](const std::vector<uint8_t>& rgbaA,
                                          const std::vector<uint8_t>& rgbaB) -> double {
        REQUIRE(rgbaA.size() == rgbaB.size());
        REQUIRE(rgbaA.size() >= 4u);
        REQUIRE((rgbaA.size() % 4u) == 0u);
        const size_t pixelCount = rgbaA.size() / 4u;
        double totalAbsDiff = 0.0;
        for (size_t i = 0; i < pixelCount; ++i) {
            for (size_t c = 0; c < 3u; ++c) {
                totalAbsDiff += std::abs(static_cast<double>(rgbaA[i * 4u + c]) -
                                         static_cast<double>(rgbaB[i * 4u + c])) /
                                255.0;
            }
        }
        return totalAbsDiff / static_cast<double>(pixelCount * 3u);
    };

    auto computeNormalizedSrgbMae = [&](const Framebuffer& a, const Framebuffer& b) -> double {
        std::vector<uint8_t> rgbaA;
        std::vector<uint8_t> rgbaB;
        uint32_t wA = 0, hA = 0, wB = 0, hB = 0;
        REQUIRE(a.copyRgba8(rgbaA, wA, hA));
        REQUIRE(b.copyRgba8(rgbaB, wB, hB));
        REQUIRE(wA == wB);
        REQUIRE(hA == hB);
        return computeNormalizedSrgbMaeVec(rgbaA, rgbaB);
    };

    auto meanPatchLum = [](const Framebuffer& fb, uint32_t x0, uint32_t x1, uint32_t y0,
                           uint32_t y1) -> float {
        double sum = 0.0;
        uint32_t count = 0u;
        for (uint32_t y = y0; y <= y1; ++y) {
            for (uint32_t x = x0; x <= x1; ++x) {
                const auto px = fb.sampleLinearPixel(x, y);
                REQUIRE(px.has_value());
                sum += static_cast<double>(luminance(*px));
                ++count;
            }
        }
        return (count > 0u) ? static_cast<float>(sum / static_cast<double>(count)) : 0.0f;
    };

    SECTION("SECTION 1 — Distributed Soft Shadows (Umbra + Penumbra)") {
        Scene scene;

        Material matteWhite;
        matteWhite.name = "Matte Ground";
        matteWhite.albedo = glm::vec3{0.85f, 0.85f, 0.85f};
        matteWhite.specular = glm::vec3{0.0f};
        matteWhite.roughness = 1.0f;
        const auto whiteId = scene.addMaterial(matteWhite);

        // Ground plane at y = 0.
        scene.addObject(
            PrimitiveType::Plane, "Ground",
            Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{20.0f, 1.0f, 20.0f}},
            whiteId);

        // Opaque sphere blocker at (0, 1.5, 0) with radius 0.6 (unit sphere radius = 0.5 ->
        // scale = 1.2).
        scene.addObject(
            PrimitiveType::Sphere, "Blocker",
            Transform{glm::vec3{0.0f, 1.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.2f, 1.2f, 1.2f}},
            whiteId);

        // Overhead spherical Point light at (0, 5.0, 0) with radius = 1.2, intensity = 60.0.
        const auto lightId = scene.addLight(
            LightType::Point, "Overhead Soft Light",
            Transform{glm::vec3{0.0f, 5.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(lightId)->color = glm::vec3{1.0f};
        scene.findLight(lightId)->intensity = 60.0f;
        scene.findLight(lightId)->radius = 1.2f;

        // Camera views the ground plane underneath the blocker: center row y = 32 sweeps from
        // umbra at x_px = 48 (x = 0.0 m) across the penumbra [0.34..1.37 m] to lit ground at
        // x_px = 76 (x ~= 1.64 m).
        scene.renderCamera().position = glm::vec3{0.0f, 1.2f, 5.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 40.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);

        RenderConfig cfg{};
        cfg.width = 96;
        cfg.height = 64;
        cfg.samplesPerPixel = 16;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = ReconstructionFilter::Box;
        cfg.maxDepth = 2;
        cfg.ambientStrength = 0.0f;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.enableShadows = true;
        cfg.acesToneMap = false;
        cfg.threadCount = 4;

        std::vector<std::vector<uint8_t>> hardRgbas(engines.size());
        std::vector<float> softScanlineMeans(engines.size(), 0.0f);

        for (size_t idx = 0; idx < engines.size(); ++idx) {
            const std::string& engId = engines[idx];
            INFO("Engine: " << engId);

            // Soft shadows enabled -> wide intermediate penumbra gradient.
            cfg.enableSoftShadows = true;
            Framebuffer fbSoft;
            renderWith(engId, snap, cfg, fbSoft);

            const auto umbraSoftPx = fbSoft.sampleLinearPixel(48, 32);
            const auto litSoftPx = fbSoft.sampleLinearPixel(76, 32);
            REQUIRE(umbraSoftPx.has_value());
            REQUIRE(litSoftPx.has_value());
            const float umbraSoftLum = luminance(*umbraSoftPx);
            const float litSoftLum = luminance(*litSoftPx);
            CHECK(litSoftLum > 0.30f);
            CHECK(umbraSoftLum < litSoftLum * 0.05f);

            uint32_t softPenumbraCount = 0u;
            double scanSum = 0.0;
            for (uint32_t x = 48u; x <= 76u; ++x) {
                const auto px = fbSoft.sampleLinearPixel(x, 32);
                REQUIRE(px.has_value());
                const float lum = luminance(*px);
                scanSum += static_cast<double>(lum);
                if (lum > 0.05f * litSoftLum && lum < 0.95f * litSoftLum) {
                    ++softPenumbraCount;
                }
            }
            softScanlineMeans[idx] = static_cast<float>(scanSum / 29.0);
            CHECK(softPenumbraCount >= 6u);

            // Soft shadows disabled -> crisp binary hard shadow edge (no penumbra gradient).
            cfg.enableSoftShadows = false;
            Framebuffer fbHard;
            renderWith(engId, snap, cfg, fbHard);

            uint32_t wHard = 0u, hHard = 0u;
            REQUIRE(fbHard.copyRgba8(hardRgbas[idx], wHard, hHard));
            REQUIRE(wHard == cfg.width);
            REQUIRE(hHard == cfg.height);

            const auto umbraHardPx = fbHard.sampleLinearPixel(48, 32);
            const auto litHardPx = fbHard.sampleLinearPixel(76, 32);
            REQUIRE(umbraHardPx.has_value());
            REQUIRE(litHardPx.has_value());
            const float umbraHardLum = luminance(*umbraHardPx);
            const float litHardLum = luminance(*litHardPx);
            CHECK(litHardLum > 0.30f);
            CHECK(umbraHardLum < litHardLum * 0.05f);

            uint32_t hardPenumbraCount = 0u;
            for (uint32_t x = 48u; x <= 76u; ++x) {
                const auto px = fbHard.sampleLinearPixel(x, 32);
                REQUIRE(px.has_value());
                const float lum = luminance(*px);
                if (lum > 0.05f * litHardLum && lum < 0.95f * litHardLum) {
                    ++hardPenumbraCount;
                }
            }
            CHECK(hardPenumbraCount <= 1u);
            CHECK(softPenumbraCount > hardPenumbraCount * 4u);
        }

        if (engines.size() > 1u) {
            CHECK(computeNormalizedSrgbMaeVec(hardRgbas[0], hardRgbas[1]) < 0.01);
            CHECK(std::abs(softScanlineMeans[0] - softScanlineMeans[1]) <
                  std::max(softScanlineMeans[0], softScanlineMeans[1]) * 0.15f);
        }
    }

    SECTION("SECTION 2 — Glossy Reflections & Frosted Glass") {
        Scene scene;

        Material glossyGround;
        glossyGround.name = "Glossy Ground";
        glossyGround.albedo = glm::vec3{0.0f};
        glossyGround.specular = glm::vec3{0.0f};
        glossyGround.reflectivity = 1.0f;
        glossyGround.roughness = 0.35f;
        glossyGround.metallic = 0.0f;
        const auto groundId = scene.addMaterial(glossyGround);

        Material brightSphereMat;
        brightSphereMat.name = "Bright Emissive Sphere";
        brightSphereMat.albedo = glm::vec3{1.0f};
        brightSphereMat.emission = glm::vec3{2.0f, 2.0f, 2.0f};
        const auto sphereMatId = scene.addMaterial(brightSphereMat);

        scene.addObject(
            PrimitiveType::Plane, "Glossy Floor",
            Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{20.0f, 1.0f, 20.0f}},
            groundId);
        scene.addObject(
            PrimitiveType::Sphere, "Reflected Sphere",
            Transform{glm::vec3{0.0f, 2.0f, -4.0f}, glm::vec3{0.0f}, glm::vec3{2.0f, 2.0f, 2.0f}},
            sphereMatId);

        scene.renderCamera().position = glm::vec3{0.0f, 2.0f, 4.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 40.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);

        RenderConfig cfg{};
        cfg.width = 80;
        cfg.height = 60;
        cfg.samplesPerPixel = 16;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = ReconstructionFilter::Box;
        cfg.maxDepth = 3;
        cfg.ambientStrength = 0.0f;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.enableReflections = true;
        cfg.acesToneMap = false;
        cfg.threadCount = 4;

        std::vector<std::vector<uint8_t>> crispRgbas(engines.size());
        std::vector<float> glossyScanMeans(engines.size(), 0.0f);

        for (size_t idx = 0; idx < engines.size(); ++idx) {
            const std::string& engId = engines[idx];
            INFO("Engine: " << engId);

            // Crisp mirror mode: sharp step boundary at reflected sphere silhouette.
            cfg.enableGlossyReflRefr = false;
            Framebuffer fbCrisp;
            renderWith(engId, snap, cfg, fbCrisp);

            uint32_t wCrisp = 0u, hCrisp = 0u;
            REQUIRE(fbCrisp.copyRgba8(crispRgbas[idx], wCrisp, hCrisp));
            REQUIRE(wCrisp == cfg.width);
            REQUIRE(hCrisp == cfg.height);

            const auto crispCenter = fbCrisp.sampleLinearPixel(40, 30);
            const auto crispOutside = fbCrisp.sampleLinearPixel(56, 30);
            REQUIRE(crispCenter.has_value());
            REQUIRE(crispOutside.has_value());
            const float crispPeak = luminance(*crispCenter);
            CHECK(crispPeak > 1.5f);
            CHECK(luminance(*crispOutside) < 0.02f);

            uint32_t crispTransition = 0u;
            for (uint32_t x = 40u; x <= 75u; ++x) {
                const auto px = fbCrisp.sampleLinearPixel(x, 30);
                REQUIRE(px.has_value());
                const float lum = luminance(*px);
                if (lum > 0.05f * crispPeak && lum < 0.95f * crispPeak) {
                    ++crispTransition;
                }
            }
            CHECK(crispTransition <= 2u);

            // Glossy reflection mode: blurred transition across boundary + luminance spread.
            cfg.enableGlossyReflRefr = true;
            Framebuffer fbGlossy;
            renderWith(engId, snap, cfg, fbGlossy);

            float glossyPeak = 0.0f;
            double glossySum = 0.0;
            double l1Diff = 0.0;
            std::vector<float> glossyLums;
            glossyLums.reserve(36u);
            for (uint32_t x = 40u; x <= 75u; ++x) {
                const auto pxG = fbGlossy.sampleLinearPixel(x, 30);
                const auto pxC = fbCrisp.sampleLinearPixel(x, 30);
                REQUIRE(pxG.has_value());
                REQUIRE(pxC.has_value());
                const float lumG = luminance(*pxG);
                const float lumC = luminance(*pxC);
                glossyLums.push_back(lumG);
                glossyPeak = std::max(glossyPeak, lumG);
                glossySum += static_cast<double>(lumG);
                l1Diff += static_cast<double>(std::abs(lumG - lumC));
            }
            glossyScanMeans[idx] = static_cast<float>(glossySum / 36.0);
            CHECK(glossyPeak > 0.05f);
            CHECK(l1Diff > 0.5);

            uint32_t glossyTransition = 0u;
            double varianceSum = 0.0;
            for (const float lumG : glossyLums) {
                const double d =
                    static_cast<double>(lumG) - static_cast<double>(glossyScanMeans[idx]);
                varianceSum += d * d;
                if (lumG > 0.05f * glossyPeak && lumG < 0.95f * glossyPeak) {
                    ++glossyTransition;
                }
            }
            CHECK(varianceSum / 36.0 > 1e-4);
            CHECK(glossyTransition >= 4u);
            CHECK(glossyTransition > crispTransition);
        }

        if (engines.size() > 1u) {
            CHECK(computeNormalizedSrgbMaeVec(crispRgbas[0], crispRgbas[1]) < 0.01);
            CHECK(std::abs(glossyScanMeans[0] - glossyScanMeans[1]) <
                  std::max(glossyScanMeans[0], glossyScanMeans[1]) * 0.25f + 0.02f);
        }
    }

    SECTION("SECTION 3 — Ray-Traced Ambient Occlusion (RTAO)") {
        Scene scene;

        Material matte;
        matte.name = "Matte Plaster";
        matte.albedo = glm::vec3{0.8f, 0.8f, 0.8f};
        matte.specular = glm::vec3{0.0f};
        matte.reflectivity = 0.0f;
        const auto matteId = scene.addMaterial(matte);

        // Ground plane at y = 0 and a unit cube resting directly on the floor at (0, 0.5, 0).
        scene.addObject(
            PrimitiveType::Plane, "Floor",
            Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{20.0f, 1.0f, 20.0f}},
            matteId);
        scene.addObject(
            PrimitiveType::Box, "Resting Cube",
            Transform{glm::vec3{0.0f, 0.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f, 1.0f, 1.0f}},
            matteId);

        // Zero direct lights — illumination comes purely from ambient * RTAO.
        scene.lights().clear();

        // Camera at (0, 3.5, 5.0) looking at origin:
        // - Strip x in [30..34], y = 36 hits floor at z ~= +0.64 m (14 cm in front of cube crease).
        // - Patch x in [58..61], y in [31..33] hits open floor at x ~= +2.5 m (> 2.0 m from cube,
        //   strictly beyond aoRadius = 1.5 m).
        scene.renderCamera().position = glm::vec3{0.0f, 3.5f, 5.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 50.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);

        RenderConfig cfg{};
        cfg.width = 64;
        cfg.height = 64;
        cfg.samplesPerPixel = 8;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = ReconstructionFilter::Box;
        cfg.maxDepth = 2;
        cfg.ambientStrength = 0.25f;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.aoRadius = 1.5f;
        cfg.aoStrength = 0.85f;
        cfg.aoSamples = 4u;
        cfg.acesToneMap = false;
        cfg.threadCount = 4;

        std::vector<float> creaseAoLums(engines.size(), 0.0f);
        std::vector<float> openAoLums(engines.size(), 0.0f);

        for (size_t idx = 0; idx < engines.size(); ++idx) {
            const std::string& engId = engines[idx];
            INFO("Engine: " << engId);

            // RTAO disabled -> identical flat ambient on crease and open floor.
            cfg.enableAmbientOcclusion = false;
            Framebuffer fbAoOff;
            renderWith(engId, snap, cfg, fbAoOff);
            const float creaseOff = meanPatchLum(fbAoOff, 30u, 34u, 36u, 36u);
            const float openOff = meanPatchLum(fbAoOff, 58u, 61u, 31u, 33u);
            CHECK(openOff > 0.15f);
            CHECK(creaseOff == Catch::Approx(openOff).margin(1e-3f));

            // RTAO enabled -> crease next to cube is significantly darker than open floor.
            cfg.enableAmbientOcclusion = true;
            Framebuffer fbAoOn;
            renderWith(engId, snap, cfg, fbAoOn);
            const float creaseOn = meanPatchLum(fbAoOn, 30u, 34u, 36u, 36u);
            const float openOn = meanPatchLum(fbAoOn, 58u, 61u, 31u, 33u);
            creaseAoLums[idx] = creaseOn;
            openAoLums[idx] = openOn;

            CHECK(openOn == Catch::Approx(openOff).margin(0.02f));
            CHECK(creaseOn < openOn * 0.85f);
            CHECK(creaseOn < creaseOff * 0.85f);
        }

        if (engines.size() > 1u) {
            CHECK(openAoLums[0] == Catch::Approx(openAoLums[1]).margin(0.02f));
            CHECK(std::abs(creaseAoLums[0] - creaseAoLums[1]) <
                  std::max(openAoLums[0], openAoLums[1]) * 0.12f);
        }
    }

    SECTION("SECTION 4 — Single-Scattering Volumetric God-Rays") {
        Scene scene;

        Material pureBlack;
        pureBlack.name = "Pure Black Wall";
        pureBlack.albedo = glm::vec3{0.0f};
        pureBlack.specular = glm::vec3{0.0f};
        pureBlack.reflectivity = 0.0f;
        pureBlack.roughness = 1.0f;
        const auto blackId = scene.addMaterial(pureBlack);

        // Pure black matte back wall at z = -4.0 gives every primary ray a finite, identical
        // march interval with zero surface radiance contribution.
        scene.addObject(
            PrimitiveType::Box, "Dark Back Wall",
            Transform{glm::vec3{0.0f, 0.0f, -4.5f}, glm::vec3{0.0f}, glm::vec3{30.0f, 20.0f, 1.0f}},
            blackId);

        // Opaque horizontal roof slab covering x in [-12.0, +1.8] at y = +2.0, casting a deep
        // shadow volume across the entire left half of the room while leaving the right half open.
        scene.addObject(
            PrimitiveType::Box, "Roof Slab Blocker",
            Transform{glm::vec3{-5.1f, 2.0f, 1.0f}, glm::vec3{0.0f}, glm::vec3{13.8f, 0.2f, 20.0f}},
            blackId);

        // Bright overhead Point light shining down past the roof opening into the right-side fog.
        const auto lightId = scene.addLight(
            LightType::Point, "Shaft Light",
            Transform{glm::vec3{2.5f, 4.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(lightId)->color = glm::vec3{1.0f};
        scene.findLight(lightId)->intensity = 80.0f;
        scene.findLight(lightId)->radius = 0.0f;

        // Camera looking sideways across the dark room below the roof slab.
        scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 6.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 45.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);

        RenderConfig cfg{};
        cfg.width = 64;
        cfg.height = 48;
        cfg.samplesPerPixel = 4;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = ReconstructionFilter::Box;
        cfg.maxDepth = 2;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.useSkyGradient = false;
        cfg.ambientStrength = 0.0f;
        cfg.enableShadows = true;
        cfg.enableSoftShadows = false;
        cfg.enableFog = true;
        cfg.fogDensity = 0.08f;
        cfg.fogColor = glm::vec3{0.0f};
        cfg.fogAnisotropy = 0.55f;
        cfg.fogScatterStrength = 2.0f;
        cfg.fogSteps = 24u;
        cfg.acesToneMap = false;
        cfg.threadCount = 4;

        std::vector<float> litVolLums(engines.size(), 0.0f);
        std::vector<float> shadowedVolLums(engines.size(), 0.0f);

        for (size_t idx = 0; idx < engines.size(); ++idx) {
            const std::string& engId = engines[idx];
            INFO("Engine: " << engId);

            // Distance fog only (black fogColor, volumetric off) -> both sides remain black.
            cfg.enableVolumetricFog = false;
            Framebuffer fbVolOff;
            renderWith(engId, snap, cfg, fbVolOff);
            CHECK(meanPatchLum(fbVolOff, 10u, 14u, 22u, 26u) < 1e-3f);
            CHECK(meanPatchLum(fbVolOff, 54u, 58u, 22u, 26u) < 1e-3f);

            // Volumetric single-scattering enabled -> lit right shaft glows, shadowed left stays
            // dark.
            cfg.enableVolumetricFog = true;
            Framebuffer fbVolOn;
            renderWith(engId, snap, cfg, fbVolOn);

            const float shadowedLum = meanPatchLum(fbVolOn, 10u, 14u, 22u, 26u);
            const float litLum = meanPatchLum(fbVolOn, 54u, 58u, 22u, 26u);
            shadowedVolLums[idx] = shadowedLum;
            litVolLums[idx] = litLum;

            CHECK(litLum > 0.02f);
            CHECK(shadowedLum < litLum * 0.15f);
        }

        if (engines.size() > 1u) {
            CHECK(std::abs(litVolLums[0] - litVolLums[1]) <
                  std::max(litVolLums[0], litVolLums[1]) * 0.25f + 0.01f);
            CHECK(std::abs(shadowedVolLums[0] - shadowedVolLums[1]) < 0.01f);
        }
    }

    SECTION("SECTION 5 — Whitted Metal HW RT Multi-Mesh Parity") {
        Scene scene;

        Material groundMat;
        groundMat.name = "Reflective Ground";
        groundMat.albedo = glm::vec3{0.40f, 0.42f, 0.46f};
        groundMat.specular = glm::vec3{0.3f};
        groundMat.shininess = 64.0f;
        groundMat.reflectivity = 0.35f;
        const auto groundMatId = scene.addMaterial(groundMat);

        Material redIcoMat;
        redIcoMat.name = "Glossy Red Icosphere";
        redIcoMat.albedo = glm::vec3{0.85f, 0.18f, 0.16f};
        redIcoMat.specular = glm::vec3{0.6f};
        redIcoMat.shininess = 64.0f;
        redIcoMat.reflectivity = 0.25f;
        const auto redIcoMatId = scene.addMaterial(redIcoMat);

        Material goldIcoMat;
        goldIcoMat.name = "Reflective Gold Icosphere";
        goldIcoMat.albedo = glm::vec3{0.90f, 0.72f, 0.30f};
        goldIcoMat.specular = glm::vec3{0.9f, 0.85f, 0.65f};
        goldIcoMat.shininess = 128.0f;
        goldIcoMat.reflectivity = 0.55f;
        goldIcoMat.metallic = 0.7f;
        const auto goldIcoMatId = scene.addMaterial(goldIcoMat);

        Material blueCubeMat;
        blueCubeMat.name = "Instanced Blue Cube";
        blueCubeMat.albedo = glm::vec3{0.18f, 0.45f, 0.90f};
        blueCubeMat.specular = glm::vec3{0.5f};
        blueCubeMat.shininess = 48.0f;
        blueCubeMat.reflectivity = 0.15f;
        const auto blueCubeMatId = scene.addMaterial(blueCubeMat);

        scene.addObject(
            PrimitiveType::Plane, "Ground",
            Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{20.0f, 1.0f, 20.0f}},
            groundMatId);

        // High-subdivision icosphere (1280 tris) and unit cube instanced across 9 mesh objects
        // (10 total objects >= 8, exercising CPU TLAS BVH4 + BLAS4 and Metal HW RT TLAS/BLAS).
        const auto icoMeshId = scene.addMesh(TriangleMesh::makeIcosphere(3));
        const auto cubeMeshId = scene.addMesh(TriangleMesh::makeUnitCube());

        scene.addMeshObject(
            icoMeshId, "Red Icosphere",
            Transform{glm::vec3{-1.6f, 0.9f, 0.0f}, glm::vec3{0.0f, 15.0f, 0.0f}, glm::vec3{1.6f}},
            redIcoMatId);
        scene.addMeshObject(icoMeshId, "Gold Icosphere",
                            Transform{glm::vec3{1.5f, 0.85f, -0.4f}, glm::vec3{0.0f, -20.0f, 0.0f},
                                      glm::vec3{1.5f}},
                            goldIcoMatId);
        scene.addMeshObject(
            icoMeshId, "Hovering Shadow Icosphere",
            Transform{glm::vec3{0.0f, 2.2f, -0.8f}, glm::vec3{0.0f}, glm::vec3{0.9f}},
            blueCubeMatId);

        const std::array<Transform, 6> cubeInstances = {{
            {glm::vec3{-2.8f, 0.55f, -1.8f}, glm::vec3{0.0f, 30.0f, 0.0f},
             glm::vec3{1.0f, 1.1f, 1.0f}},
            {glm::vec3{2.8f, 0.60f, -1.8f}, glm::vec3{8.0f, -35.0f, 0.0f},
             glm::vec3{0.9f, 1.2f, 0.9f}},
            {glm::vec3{0.0f, 0.50f, 0.6f}, glm::vec3{0.0f, 45.0f, 0.0f},
             glm::vec3{1.0f, 1.0f, 1.0f}},
            {glm::vec3{-1.1f, 0.40f, 1.8f}, glm::vec3{0.0f, 18.0f, 0.0f},
             glm::vec3{0.8f, 0.8f, 0.8f}},
            {glm::vec3{1.2f, 0.45f, 1.6f}, glm::vec3{0.0f, -25.0f, 0.0f},
             glm::vec3{0.9f, 0.9f, 0.9f}},
            {glm::vec3{0.0f, 0.65f, -2.6f}, glm::vec3{-6.0f, 20.0f, 0.0f},
             glm::vec3{1.2f, 1.3f, 1.0f}},
        }};
        for (size_t i = 0; i < cubeInstances.size(); ++i) {
            scene.addMeshObject(cubeMeshId, "Cube Instance " + std::to_string(i), cubeInstances[i],
                                blueCubeMatId);
        }

        const auto keyId = scene.addLight(
            LightType::Point, "Key Point",
            Transform{glm::vec3{3.0f, 6.0f, 4.5f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(keyId)->color = glm::vec3{1.0f, 0.97f, 0.92f};
        scene.findLight(keyId)->intensity = 75.0f;
        scene.findLight(keyId)->radius = 0.0f;

        scene.renderCamera().position = glm::vec3{0.0f, 2.8f, 6.5f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.8f, -0.2f};
        scene.renderCamera().fovYDeg = 42.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        REQUIRE(snap->meshes.size() == 2u);
        REQUIRE(snap->objects.size() == 10u);

        RenderConfig cfg{};
        cfg.width = 160;
        cfg.height = 100;
        cfg.samplesPerPixel = 4;
        cfg.adaptiveSampling = false;
        cfg.reconstructionFilter = ReconstructionFilter::Box;
        cfg.maxDepth = 4;
        cfg.enableShadows = true;
        cfg.enableReflections = true;
        cfg.enableSoftShadows = false;
        cfg.enableGlossyReflRefr = false;
        cfg.enableAmbientOcclusion = false;
        cfg.enableVolumetricFog = false;
        cfg.useBvh = true;
        cfg.threadCount = 4;

        Framebuffer fbCpu;
        renderWith("whitted_cpu", snap, cfg, fbCpu);
        CHECK(meanPatchLum(fbCpu, 0u, cfg.width - 1u, 0u, cfg.height - 1u) > 0.05f);

        if (engines.size() > 1u) {
            Framebuffer fbGpu;
            renderWith("whitted_metal_gpu", snap, cfg, fbGpu);
            const double mae = computeNormalizedSrgbMae(fbCpu, fbGpu);
            CHECK(mae < 0.015);
        }
    }
}
