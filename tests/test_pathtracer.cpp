#include "render/registry.hpp"
#include "render/render_engine.hpp"
#include "scene/framebuffer.hpp"
#include "scene/scene.hpp"
#include "scene/texture.hpp"

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

[[nodiscard]] float luminance(const glm::vec3& rgb) noexcept {
    return 0.2126f * rgb.r + 0.7152f * rgb.g + 0.0722f * rgb.b;
}

[[nodiscard]] rs::render::RenderProgress renderPathTraced(const rs::scene::Scene& scene,
                                                          const rs::render::RenderConfig& config,
                                                          rs::scene::Framebuffer& framebuffer) {
    auto engineResult = rs::render::createRenderEngine("pathtracer_cpu");
    REQUIRE(engineResult.isOk());
    auto engine = std::move(engineResult.value());

    const auto snapshot = rs::render::SceneSnapshot::buildFromScene(scene);
    REQUIRE(snapshot != nullptr);

    const auto startResult = engine->startRender(snapshot, config, framebuffer);
    REQUIRE(startResult.isOk());

    engine->wait();
    REQUIRE_FALSE(engine->isRunning());
    return engine->progress();
}

[[nodiscard]] rs::scene::Texture makeSolidHdri(uint32_t width, uint32_t height,
                                               const glm::vec3& radiance) {
    rs::scene::Texture tex;
    tex.name = "Solid HDRI";
    tex.colorSpace = rs::scene::TextureColorSpace::HdrFloat;
    tex.width = width;
    tex.height = height;
    tex.rgbFloat.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);
    for (size_t i = 0; i < static_cast<size_t>(width) * static_cast<size_t>(height); ++i) {
        tex.rgbFloat[i * 3u + 0u] = radiance.r;
        tex.rgbFloat[i * 3u + 1u] = radiance.g;
        tex.rgbFloat[i * 3u + 2u] = radiance.b;
    }
    return tex;
}

[[nodiscard]] glm::vec3 averageRegion(const rs::scene::Framebuffer& fb, uint32_t x0, uint32_t y0,
                                      uint32_t x1, uint32_t y1) {
    glm::vec3 sum{0.0f};
    uint32_t count = 0u;
    for (uint32_t y = y0; y <= y1; ++y) {
        for (uint32_t x = x0; x <= x1; ++x) {
            const auto px = fb.sampleLinearPixel(x, y);
            REQUIRE(px.has_value());
            REQUIRE(std::isfinite(px->r));
            REQUIRE(std::isfinite(px->g));
            REQUIRE(std::isfinite(px->b));
            sum += *px;
            ++count;
        }
    }
    REQUIRE(count > 0u);
    return sum / static_cast<float>(count);
}

[[nodiscard]] float regionLuminanceVariance(const rs::scene::Framebuffer& fb, uint32_t x0,
                                            uint32_t y0, uint32_t x1, uint32_t y1) {
    std::vector<float> vals;
    vals.reserve(static_cast<size_t>(x1 - x0 + 1u) * static_cast<size_t>(y1 - y0 + 1u));
    double sum = 0.0;
    for (uint32_t y = y0; y <= y1; ++y) {
        for (uint32_t x = x0; x <= x1; ++x) {
            const auto px = fb.sampleLinearPixel(x, y);
            REQUIRE(px.has_value());
            const float l = luminance(*px);
            REQUIRE(std::isfinite(l));
            vals.push_back(l);
            sum += static_cast<double>(l);
        }
    }
    const double mean = sum / static_cast<double>(vals.size());
    double varSum = 0.0;
    for (const float v : vals) {
        const double d = static_cast<double>(v) - mean;
        varSum += d * d;
    }
    return static_cast<float>(varSum / static_cast<double>(vals.size()));
}

} // namespace

TEST_CASE("Registry lists and instantiates pathtracer_cpu (and pathtracer_metal_gpu on Metal)",
          "[render][pathtracer][registry]") {
    const auto engines = rs::render::availableRenderEngines();

    const auto cpuIt =
        std::find_if(engines.begin(), engines.end(), [](const rs::render::RenderEngineInfo& info) {
            return info.id == "pathtracer_cpu";
        });
    REQUIRE(cpuIt != engines.end());
    CHECK(cpuIt->displayName == "Path Tracer (CPU)");
    CHECK_FALSE(cpuIt->details.empty());

    auto cpuRes = rs::render::createRenderEngine("pathtracer_cpu");
    REQUIRE(cpuRes.isOk());
    REQUIRE(cpuRes.value() != nullptr);
    CHECK(std::string{cpuRes.value()->id()} == "pathtracer_cpu");
    CHECK(std::string{cpuRes.value()->displayName()} == "Path Tracer (CPU)");
    CHECK_FALSE(cpuRes.value()->isRunning());

    auto upperRes = rs::render::createRenderEngine("PATHTRACER_CPU");
    REQUIRE(upperRes.isOk());

    // Input validation guards.
    rs::scene::Framebuffer fb;
    rs::render::RenderConfig cfg;
    cfg.width = 16;
    cfg.height = 16;
    CHECK(cpuRes.value()->startRender(nullptr, cfg, fb).isErr());

    const auto snap = rs::render::SceneSnapshot::buildFromScene(rs::scene::Scene{});
    cfg.width = 0;
    CHECK(cpuRes.value()->startRender(snap, cfg, fb).isErr());
    cfg.width = 16;
    cfg.height = 0;
    CHECK(cpuRes.value()->startRender(snap, cfg, fb).isErr());

#if defined(RS_HAS_METAL_ENGINE)
    const auto metalIt =
        std::find_if(engines.begin(), engines.end(), [](const rs::render::RenderEngineInfo& info) {
            return info.id == "pathtracer_metal_gpu";
        });
    if (metalIt != engines.end()) {
        CHECK(metalIt->displayName == "Path Tracer (Metal GPU)");
        auto metalRes = rs::render::createRenderEngine("pathtracer_metal_gpu");
        REQUIRE(metalRes.isOk());
        REQUIRE(metalRes.value() != nullptr);
        CHECK(std::string{metalRes.value()->id()} == "pathtracer_metal_gpu");
        CHECK(std::string{metalRes.value()->displayName()} == "Path Tracer (Metal GPU)");
    }
#endif
}

TEST_CASE("PathTracerCpuEngine determinism: 1 thread vs 4 threads are bit-for-bit identical",
          "[render][pathtracer][determinism]") {
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Scene;

    const Scene scene = Scene::createDefaultScene();

    RenderConfig cfg;
    cfg.width = 40;
    cfg.height = 30;
    cfg.samplesPerPixel = 8;
    cfg.pathTracerBounces = 4;
    cfg.tileSize = 16;
    cfg.acesToneMap = true;

    cfg.threadCount = 1;
    Framebuffer fb1;
    const auto prog1 = renderPathTraced(scene, cfg, fb1);
    CHECK(prog1.state == RenderState::Completed);
    CHECK(prog1.tilesTotal > 0u);
    CHECK(prog1.tilesCompleted == prog1.tilesTotal);
    CHECK(prog1.raysCast > 0u);
    CHECK(prog1.pixelsCompleted == 40u * 30u);
    CHECK(prog1.samplesEvaluated == 40u * 30u * 8u);

    cfg.threadCount = 4;
    Framebuffer fb4;
    const auto prog4 = renderPathTraced(scene, cfg, fb4);
    CHECK(prog4.state == RenderState::Completed);
    CHECK(prog4.tilesCompleted == prog4.tilesTotal);
    CHECK(prog4.raysCast == prog1.raysCast);
    CHECK(prog4.samplesEvaluated == prog1.samplesEvaluated);
    CHECK(prog4.pixelsCompleted == prog1.pixelsCompleted);

    std::vector<uint8_t> rgba1;
    std::vector<uint8_t> rgba4;
    uint32_t w1 = 0u;
    uint32_t h1 = 0u;
    uint32_t w4 = 0u;
    uint32_t h4 = 0u;
    REQUIRE(fb1.copyRgba8(rgba1, w1, h1));
    REQUIRE(fb4.copyRgba8(rgba4, w4, h4));
    REQUIRE(w1 == 40u);
    REQUIRE(h1 == 30u);
    REQUIRE(w4 == w1);
    REQUIRE(h4 == h1);
    CHECK(rgba1 == rgba4);

    const auto lin1 = fb1.linearPixels();
    const auto lin4 = fb4.linearPixels();
    REQUIRE(lin1.size() == lin4.size());
    for (size_t i = 0; i < lin1.size(); ++i) {
        CHECK(lin1[i] == lin4[i]);
    }
}

TEST_CASE("PathTracerCpuEngine White Furnace energy conservation for diffuse and metallic spheres",
          "[render][pathtracer][furnace]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    auto runFurnaceCase = [](const Material& mat) {
        Scene scene;
        const auto envId = scene.addTexture(makeSolidHdri(16u, 8u, glm::vec3{1.0f}));
        scene.renderSettings().environmentTextureId = envId;

        const auto matId = scene.addMaterial(mat);
        scene.addObject(PrimitiveType::Sphere, "Furnace Sphere",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{1.8f, 1.8f, 1.8f}},
                        matId);

        scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 3.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 45.0f;

        RenderConfig cfg;
        cfg.width = 24;
        cfg.height = 24;
        cfg.samplesPerPixel = 32;
        cfg.pathTracerBounces = 6;
        cfg.russianRouletteDepth = 4;
        cfg.fireflyClamp = 10.0f;
        cfg.enableNextEventEstimation = true;
        cfg.enableHdriImportanceSampling = true;
        cfg.environmentIntensity = 1.0f;
        cfg.acesToneMap = false;
        cfg.threadCount = 4;

        Framebuffer fb;
        const auto prog = renderPathTraced(scene, cfg, fb);
        REQUIRE(prog.state == RenderState::Completed);

        // Verify zero NaNs, zero negative radiance, and no energy blow-up across the entire frame.
        const auto pixels = fb.linearPixels();
        REQUIRE(pixels.size() == 24u * 24u);
        for (const glm::vec3& p : pixels) {
            REQUIRE(std::isfinite(p.r));
            REQUIRE(std::isfinite(p.g));
            REQUIRE(std::isfinite(p.b));
            CHECK(p.r >= 0.0f);
            CHECK(p.g >= 0.0f);
            CHECK(p.b >= 0.0f);
            CHECK(std::max({p.r, p.g, p.b}) <= 1.15f);
        }

        const glm::vec3 centerAvg = averageRegion(fb, 9u, 9u, 14u, 14u);
        CHECK(centerAvg.r >= 0.85f);
        CHECK(centerAvg.g >= 0.85f);
        CHECK(centerAvg.b >= 0.85f);
        CHECK(centerAvg.r <= 1.08f);
        CHECK(centerAvg.g <= 1.08f);
        CHECK(centerAvg.b <= 1.08f);
    };

    SECTION("Pure white diffuse sphere") {
        Material whiteDiffuse;
        whiteDiffuse.name = "White Diffuse";
        whiteDiffuse.albedo = glm::vec3{1.0f, 1.0f, 1.0f};
        whiteDiffuse.metallic = 0.0f;
        whiteDiffuse.roughness = 0.7f;
        whiteDiffuse.ior = 1.5f;
        runFurnaceCase(whiteDiffuse);
    }

    SECTION("Smooth white metallic sphere") {
        Material whiteMetal;
        whiteMetal.name = "White Metal";
        whiteMetal.albedo = glm::vec3{1.0f, 1.0f, 1.0f};
        whiteMetal.metallic = 1.0f;
        whiteMetal.roughness = 0.25f;
        runFurnaceCase(whiteMetal);
    }
}

TEST_CASE("PathTracerCpuEngine global illumination transfers red color bleeding onto white cube",
          "[render][pathtracer][gi]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    Scene scene;

    Material redWallMat;
    redWallMat.name = "Red Wall";
    redWallMat.albedo = glm::vec3{0.95f, 0.03f, 0.03f};
    redWallMat.metallic = 0.0f;
    redWallMat.roughness = 0.95f;
    const auto redMatId = scene.addMaterial(redWallMat);

    Material whiteCubeMat;
    whiteCubeMat.name = "White Cube";
    whiteCubeMat.albedo = glm::vec3{0.90f, 0.90f, 0.90f};
    whiteCubeMat.metallic = 0.0f;
    whiteCubeMat.roughness = 0.95f;
    const auto whiteMatId = scene.addMaterial(whiteCubeMat);

    // Bright red wall at x = -1.9 facing +X.
    scene.addObject(
        PrimitiveType::Box, "Red Wall",
        Transform{glm::vec3{-2.0f, 1.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{0.2f, 3.6f, 4.0f}},
        redMatId);

    // White diffuse cube whose left face at x = -0.7 faces the red wall (-X).
    scene.addObject(
        PrimitiveType::Box, "White Cube",
        Transform{glm::vec3{-0.1f, 0.6f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.2f, 1.2f, 1.2f}},
        whiteMatId);

    // Directional sun shining toward (-0.866, -0.5, 0) => dirToLight = (+0.866, +0.5, 0).
    // Directly illuminates the red wall (+X normal) while the white cube's left face (-X normal)
    // is 100% in self-shadow and receives ONLY indirect GI bounce from the red wall.
    const auto sunId = scene.addLight(
        LightType::Directional, "Cornell Sun",
        Transform{glm::vec3{0.0f, 4.0f, 0.0f}, glm::vec3{0.0f, 0.0f, -60.0f}, glm::vec3{1.0f}});
    scene.findLight(sunId)->color = glm::vec3{1.0f, 1.0f, 1.0f};
    scene.findLight(sunId)->intensity = 8.0f;

    // Camera positioned between the red wall and cube looking cleanly at the cube's left face.
    scene.renderCamera().position = glm::vec3{-1.75f, 0.6f, 1.5f};
    scene.renderCamera().target = glm::vec3{-0.7f, 0.6f, 0.0f};
    scene.renderCamera().fovYDeg = 35.0f;

    RenderConfig cfg;
    cfg.width = 24;
    cfg.height = 24;
    cfg.samplesPerPixel = 32;
    cfg.useSkyGradient = false;
    cfg.backgroundColor = glm::vec3{0.0f};
    cfg.acesToneMap = false;
    cfg.threadCount = 4;

    // Direct-only (0 indirect bounces): cube left face must receive zero direct illumination.
    cfg.pathTracerBounces = 0;
    Framebuffer fbDirect;
    REQUIRE(renderPathTraced(scene, cfg, fbDirect).state == RenderState::Completed);
    const glm::vec3 directAvg = averageRegion(fbDirect, 10u, 10u, 13u, 13u);
    CHECK(luminance(directAvg) < 1e-4f);

    // Multi-bounce GI: cube left face picks up strong red color bleeding from the red wall.
    cfg.pathTracerBounces = 4;
    Framebuffer fbGi;
    REQUIRE(renderPathTraced(scene, cfg, fbGi).state == RenderState::Completed);
    const glm::vec3 giAvg = averageRegion(fbGi, 10u, 10u, 13u, 13u);
    CHECK(giAvg.r > 0.05f);
    CHECK(giAvg.r > giAvg.b * 1.25f);
    CHECK(giAvg.r > giAvg.g * 1.25f);
}

TEST_CASE("PathTracerCpuEngine Area light produces smooth soft shadows and is directly visible",
          "[render][pathtracer][area_light]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    SECTION("Smooth penumbra soft shadow transition") {
        Scene scene;

        Material matteWhite;
        matteWhite.name = "Matte White";
        matteWhite.albedo = glm::vec3{0.85f, 0.85f, 0.85f};
        matteWhite.metallic = 0.0f;
        matteWhite.roughness = 0.9f;
        const auto matId = scene.addMaterial(matteWhite);

        scene.addObject(
            PrimitiveType::Plane, "Ground",
            Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{16.0f, 1.0f, 16.0f}},
            matId);
        scene.addObject(
            PrimitiveType::Box, "Occluder",
            Transform{glm::vec3{0.0f, 1.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{2.2f, 0.1f, 2.2f}},
            matId);

        const auto areaId = scene.addLight(
            LightType::Area, "Overhead Softbox",
            Transform{glm::vec3{0.0f, 5.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        auto* area = scene.findLight(areaId);
        REQUIRE(area != nullptr);
        area->color = glm::vec3{1.0f, 1.0f, 1.0f};
        area->intensity = 20.0f;
        area->width = 2.4f;
        area->height = 2.4f;
        area->doubleSided = false;

        // Camera below the blocker height looking across umbra (x=0), penumbra (x~1.5), lit
        // (x>2.5).
        scene.renderCamera().position = glm::vec3{1.5f, 1.1f, 3.8f};
        scene.renderCamera().target = glm::vec3{1.5f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 42.0f;

        RenderConfig cfg;
        cfg.width = 64;
        cfg.height = 32;
        cfg.samplesPerPixel = 32;
        cfg.pathTracerBounces = 2;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.acesToneMap = false;
        cfg.threadCount = 4;

        Framebuffer fb;
        REQUIRE(renderPathTraced(scene, cfg, fb).state == RenderState::Completed);

        const float umbraLum = luminance(averageRegion(fb, 14u, 15u, 17u, 17u));
        const float litLum = luminance(averageRegion(fb, 50u, 15u, 53u, 17u));
        CHECK(litLum > 0.20f);
        CHECK(umbraLum < litLum * 0.20f);

        const float lowBand = umbraLum + 0.15f * (litLum - umbraLum);
        const float highBand = litLum - 0.15f * (litLum - umbraLum);
        uint32_t penumbraPixels = 0u;
        for (uint32_t x = 16u; x <= 52u; ++x) {
            const auto px = fb.sampleLinearPixel(x, 16u);
            REQUIRE(px.has_value());
            const float l = luminance(*px);
            if (l > lowBand && l < highBand) {
                ++penumbraPixels;
            }
        }
        CHECK(penumbraPixels >= 4u);
    }

    SECTION("Direct camera visibility of Area light rectangle") {
        Scene scene;
        const auto areaId = scene.addLight(
            LightType::Area, "Ceiling Softbox",
            Transform{glm::vec3{0.0f, 3.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        auto* area = scene.findLight(areaId);
        REQUIRE(area != nullptr);
        area->color = glm::vec3{1.0f, 0.8f, 0.6f};
        area->intensity = 10.0f;
        area->width = 2.0f;
        area->height = 2.0f;
        area->doubleSided = false;

        scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 3.0f, 0.0f};
        scene.renderCamera().up = glm::vec3{0.0f, 0.0f, -1.0f};
        scene.renderCamera().fovYDeg = 60.0f;

        RenderConfig cfg;
        cfg.width = 16;
        cfg.height = 16;
        cfg.samplesPerPixel = 4;
        cfg.pathTracerBounces = 1;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.acesToneMap = false;
        cfg.threadCount = 2;

        Framebuffer fb;
        REQUIRE(renderPathTraced(scene, cfg, fb).state == RenderState::Completed);

        const auto center = fb.sampleLinearPixel(8u, 8u);
        const auto corner = fb.sampleLinearPixel(0u, 0u);
        REQUIRE(center.has_value());
        REQUIRE(corner.has_value());

        CHECK(center->r == Catch::Approx(10.0f).margin(1e-3f));
        CHECK(center->g == Catch::Approx(8.0f).margin(1e-3f));
        CHECK(center->b == Catch::Approx(6.0f).margin(1e-3f));
        CHECK(luminance(*corner) == Catch::Approx(0.0f).margin(1e-4f));
    }
}

TEST_CASE("PathTracerCpuEngine renders anisotropic GGX, clearcoat, and Beer-Lambert tinted glass",
          "[render][pathtracer][pbr_materials]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    SECTION("Anisotropic GGX stretches specular highlight asymmetrically along rotated tangent") {
        auto renderAniso = [](float anisotropy, float rotationDeg, float& outHoriz,
                              float& outVert) {
            Scene scene;

            Material metal;
            metal.name = "Brushed Metal";
            metal.albedo = glm::vec3{0.95f, 0.95f, 0.95f};
            metal.metallic = 1.0f;
            metal.roughness = 0.45f;
            metal.anisotropy = anisotropy;
            metal.anisotropyRotationDeg = rotationDeg;
            const auto matId = scene.addMaterial(metal);

            scene.addObject(
                PrimitiveType::Plane, "Metal Plate",
                Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{20.0f, 1.0f, 20.0f}}, matId);

            const auto lightId = scene.addLight(
                LightType::Point, "Overhead Key",
                Transform{glm::vec3{0.0f, 2.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
            scene.findLight(lightId)->intensity = 40.0f;

            scene.renderCamera().position = glm::vec3{0.0f, 3.0f, 0.0f};
            scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
            scene.renderCamera().up = glm::vec3{0.0f, 0.0f, -1.0f};
            scene.renderCamera().fovYDeg = 45.0f;

            RenderConfig cfg;
            cfg.width = 32;
            cfg.height = 32;
            cfg.samplesPerPixel = 4;
            cfg.pathTracerBounces = 0;
            cfg.useSkyGradient = false;
            cfg.backgroundColor = glm::vec3{0.0f};
            cfg.acesToneMap = false;
            cfg.threadCount = 2;

            Framebuffer fb;
            REQUIRE(renderPathTraced(scene, cfg, fb).state == RenderState::Completed);

            const float leftL = luminance(averageRegion(fb, 6u, 15u, 8u, 16u));
            const float rightL = luminance(averageRegion(fb, 23u, 15u, 25u, 16u));
            const float topL = luminance(averageRegion(fb, 15u, 6u, 16u, 8u));
            const float botL = luminance(averageRegion(fb, 15u, 23u, 16u, 25u));
            outHoriz = 0.5f * (leftL + rightL);
            outVert = 0.5f * (topL + botL);
        };

        float isoH = 0.0f;
        float isoV = 0.0f;
        renderAniso(0.0f, 0.0f, isoH, isoV);
        CHECK(isoH > 0.01f);
        CHECK(std::abs(isoH - isoV) / std::max(isoH, isoV) < 0.20f);

        float aniso0H = 0.0f;
        float aniso0V = 0.0f;
        renderAniso(0.9f, 0.0f, aniso0H, aniso0V);
        CHECK(aniso0H > aniso0V * 2.5f);

        float aniso90H = 0.0f;
        float aniso90V = 0.0f;
        renderAniso(0.9f, 90.0f, aniso90H, aniso90V);
        CHECK(aniso90V > aniso90H * 2.5f);
    }

    SECTION("Clearcoat adds bright glossy specular highlight over dark rough diffuse substrate") {
        auto renderClearcoatPeak = [](float clearcoat) -> float {
            Scene scene;

            Material mat;
            mat.name = "Lacquered Substrate";
            mat.albedo = glm::vec3{0.04f, 0.04f, 0.06f};
            mat.metallic = 0.0f;
            mat.roughness = 0.95f;
            mat.clearcoat = clearcoat;
            mat.clearcoatRoughness = 0.15f;
            const auto matId = scene.addMaterial(mat);

            scene.addObject(
                PrimitiveType::Sphere, "Sphere",
                Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{1.8f, 1.8f, 1.8f}}, matId);

            const auto lightId = scene.addLight(
                LightType::Point, "Key",
                Transform{glm::vec3{0.0f, 0.0f, 3.2f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
            scene.findLight(lightId)->intensity = 30.0f;

            scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 3.0f};
            scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
            scene.renderCamera().fovYDeg = 45.0f;

            RenderConfig cfg;
            cfg.width = 32;
            cfg.height = 32;
            cfg.samplesPerPixel = 4;
            cfg.pathTracerBounces = 0;
            cfg.useSkyGradient = false;
            cfg.backgroundColor = glm::vec3{0.0f};
            cfg.acesToneMap = false;
            cfg.threadCount = 2;

            Framebuffer fb;
            REQUIRE(renderPathTraced(scene, cfg, fb).state == RenderState::Completed);

            float maxLum = 0.0f;
            for (const glm::vec3& px : fb.linearPixels()) {
                REQUIRE(std::isfinite(px.r));
                REQUIRE(std::isfinite(px.g));
                REQUIRE(std::isfinite(px.b));
                maxLum = std::max(maxLum, luminance(px));
            }
            return maxLum;
        };

        const float peakBase = renderClearcoatPeak(0.0f);
        const float peakCoat = renderClearcoatPeak(1.0f);
        CHECK(peakBase > 0.01f);
        CHECK(peakCoat > peakBase * 2.5f);
    }

    SECTION("Beer-Lambert glass slab transmits green-tinted volume absorption") {
        Scene scene;

        Material glass;
        glass.name = "Emerald Glass";
        glass.albedo = glm::vec3{1.0f, 1.0f, 1.0f};
        glass.metallic = 0.0f;
        glass.roughness = 0.0f;
        glass.transmission = 1.0f;
        glass.ior = 1.5f;
        glass.volumeAttenuationColor = glm::vec3{0.12f, 0.95f, 0.18f};
        glass.volumeAttenuationDistance = 0.8f;
        const auto matId = scene.addMaterial(glass);

        // 1.0m-thick glass slab centered at origin perpendicular to camera ray.
        scene.addObject(PrimitiveType::Box, "Glass Slab",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{4.0f, 4.0f, 1.0f}},
                        matId);

        scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 3.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 45.0f;

        RenderConfig cfg;
        cfg.width = 16;
        cfg.height = 16;
        cfg.samplesPerPixel = 16;
        cfg.pathTracerBounces = 6;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{1.0f, 1.0f, 1.0f};
        cfg.acesToneMap = false;
        cfg.threadCount = 2;

        Framebuffer fb;
        REQUIRE(renderPathTraced(scene, cfg, fb).state == RenderState::Completed);

        const glm::vec3 centerAvg = averageRegion(fb, 6u, 6u, 9u, 9u);
        CHECK(centerAvg.g > 0.50f);
        CHECK(centerAvg.g > centerAvg.r * 1.4f);
        CHECK(centerAvg.g > centerAvg.b * 1.4f);
    }
}

TEST_CASE("PathTracerCpuEngine HDRI 2D-CDF importance sampling, cancellation, and denoiser",
          "[render][pathtracer][hdri][denoise][cancel]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    SECTION("2D-CDF HDRI importance sampling illuminates diffuse sphere from small hot patch") {
        Scene scene;

        // 64x32 HDRI dark everywhere except a small bright warm patch straight behind the camera
        // (u ~ 0.75 => +Z, v ~ 0.5 => equator) so the front center of the sphere is smoothly lit.
        rs::scene::Texture hdri = makeSolidHdri(64u, 32u, glm::vec3{0.0f});
        for (uint32_t y = 14u; y <= 17u; ++y) {
            for (uint32_t x = 46u; x <= 50u; ++x) {
                const size_t idx = (static_cast<size_t>(y) * 64u + x) * 3u;
                hdri.rgbFloat[idx + 0u] = 15.0f;
                hdri.rgbFloat[idx + 1u] = 13.0f;
                hdri.rgbFloat[idx + 2u] = 11.0f;
            }
        }
        const auto envId = scene.addTexture(std::move(hdri));
        scene.renderSettings().environmentTextureId = envId;

        Material diffuse;
        diffuse.name = "Diffuse Receiver";
        diffuse.albedo = glm::vec3{0.85f, 0.85f, 0.85f};
        diffuse.metallic = 0.0f;
        diffuse.roughness = 0.9f;
        const auto matId = scene.addMaterial(diffuse);

        scene.addObject(PrimitiveType::Sphere, "Receiver Sphere",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{1.8f, 1.8f, 1.8f}},
                        matId);

        scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 3.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 45.0f;

        const auto snap = rs::render::SceneSnapshot::buildFromScene(scene);
        REQUIRE(snap != nullptr);
        CHECK(snap->hdriImportance.valid());

        RenderConfig cfg;
        cfg.width = 24;
        cfg.height = 24;
        cfg.samplesPerPixel = 16;
        cfg.pathTracerBounces = 3;
        cfg.enableNextEventEstimation = true;
        cfg.enableHdriImportanceSampling = true;
        cfg.environmentIntensity = 1.0f;
        cfg.acesToneMap = false;
        cfg.threadCount = 4;

        Framebuffer fb;
        auto engineRes = rs::render::createRenderEngine("pathtracer_cpu");
        REQUIRE(engineRes.isOk());
        auto engine = std::move(engineRes.value());
        REQUIRE(engine->startRender(snap, cfg, fb).isOk());
        engine->wait();
        REQUIRE(engine->progress().state == RenderState::Completed);

        const glm::vec3 centerAvg = averageRegion(fb, 9u, 9u, 14u, 14u);
        CHECK(luminance(centerAvg) > 0.08f);
        CHECK(centerAvg.r > centerAvg.b);
        CHECK(regionLuminanceVariance(fb, 10u, 10u, 13u, 13u) < 0.05f);
    }

    SECTION("Cooperative cancellation exits promptly") {
        const Scene scene = Scene::createDefaultScene();
        const auto snap = rs::render::SceneSnapshot::buildFromScene(scene);
        REQUIRE(snap != nullptr);

        RenderConfig cfg;
        cfg.width = 128;
        cfg.height = 128;
        cfg.samplesPerPixel = 128;
        cfg.pathTracerBounces = 8;
        cfg.tileSize = 32;
        cfg.threadCount = 2;

        Framebuffer fb;
        auto engineRes = rs::render::createRenderEngine("pathtracer_cpu");
        REQUIRE(engineRes.isOk());
        auto engine = std::move(engineRes.value());

        REQUIRE(engine->startRender(snap, cfg, fb).isOk());
        std::this_thread::sleep_for(std::chrono::milliseconds(2));

        const auto cancelStart = std::chrono::steady_clock::now();
        engine->cancel();
        engine->wait();
        const auto cancelEnd = std::chrono::steady_clock::now();
        const double cancelMs =
            std::chrono::duration<double, std::milli>(cancelEnd - cancelStart).count();

        CHECK_FALSE(engine->isRunning());
        const auto prog = engine->progress();
        CHECK(prog.state == RenderState::Cancelled);
        CHECK(cancelMs < 2000.0);
    }

    SECTION("Edge-preserving denoise reduces noise variance while preserving sharp step edges") {
        constexpr uint32_t kWidth = 48u;
        constexpr uint32_t kHeight = 48u;
        Framebuffer fb(kWidth, kHeight);

        for (uint32_t y = 0u; y < kHeight; ++y) {
            for (uint32_t x = 0u; x < kWidth; ++x) {
                const uint32_t h = (x * 73856093u) ^ (y * 19349663u) ^ 0x9e3779b9u;
                const uint32_t m = ((h ^ (h >> 16u)) * 0x45d9f3bu);
                const float u = static_cast<float>((m ^ (m >> 16u)) & 0xFFFFu) / 65535.0f;
                const float noise = (u * 2.0f - 1.0f) * 0.08f;
                const float base = (x < kWidth / 2u) ? 0.15f : 0.85f;
                const float c = std::max(0.0f, base + noise);
                fb.setPixelLinear(x, y, glm::vec3{c, c, c});
            }
        }

        const float leftVarBefore = regionLuminanceVariance(fb, 4u, 4u, 19u, 43u);
        const float rightVarBefore = regionLuminanceVariance(fb, 28u, 4u, 43u, 43u);
        REQUIRE(leftVarBefore > 1e-3f);
        REQUIRE(rightVarBefore > 1e-3f);

        // Inject an isolated single-pixel white firefly spike in the dark region.
        fb.setPixelLinear(12u, 24u, glm::vec3{12.0f, 12.0f, 12.0f});

        fb.applyEdgePreservingDenoise(1.0f, false);

        // Isolated firefly must be eliminated cleanly instead of preserved by bilateral weights.
        const auto despeckled = fb.sampleLinearPixel(12u, 24u);
        REQUIRE(despeckled.has_value());
        CHECK(luminance(*despeckled) < 0.40f);

        const float leftVarAfter = regionLuminanceVariance(fb, 4u, 4u, 19u, 43u);
        const float rightVarAfter = regionLuminanceVariance(fb, 28u, 4u, 43u, 43u);
        CHECK(leftVarAfter < leftVarBefore * 0.4f);
        CHECK(rightVarAfter < rightVarBefore * 0.4f);

        // Verify the crisp vertical step edge at x = 23 | 24 stays sharp.
        const float leftEdgeMean = luminance(averageRegion(fb, 23u, 6u, 23u, 41u));
        const float rightEdgeMean = luminance(averageRegion(fb, 24u, 6u, 24u, 41u));
        CHECK((rightEdgeMean - leftEdgeMean) > 0.45f);

        for (const glm::vec3& px : fb.linearPixels()) {
            REQUIRE(std::isfinite(px.r));
            REQUIRE(std::isfinite(px.g));
            REQUIRE(std::isfinite(px.b));
            CHECK(px.r >= 0.0f);
            CHECK(px.g >= 0.0f);
            CHECK(px.b >= 0.0f);
        }
    }
}

#if defined(__APPLE__)
TEST_CASE("PathTracerMetalEngine matches PathTracerCpuEngine on GI, PBR materials, Area light, "
          "mesh, and HDRI",
          "[render][pathtracer][metal]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;
    using rs::scene::TriangleMesh;

    const auto engines = rs::render::availableRenderEngines();
    bool hasMetalPt = false;
    for (const auto& info : engines) {
        if (info.id == "pathtracer_metal_gpu") {
            hasMetalPt = true;
            break;
        }
    }
    if (!hasMetalPt) {
        SUCCEED("No Metal GPU available on this host; skipping Metal path tracer parity");
        return;
    }

    Scene scene;

    // Studio HDRI
    Texture hdri;
    hdri.name = "Parity HDRI";
    hdri.colorSpace = TextureColorSpace::HdrFloat;
    hdri.width = 16;
    hdri.height = 8;
    hdri.rgbFloat.resize(static_cast<size_t>(hdri.width) * hdri.height * 3u);
    for (uint32_t y = 0; y < hdri.height; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(hdri.height);
        for (uint32_t x = 0; x < hdri.width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * hdri.width + x) * 3u;
            hdri.rgbFloat[idx + 0u] = 0.25f + 0.55f * (1.0f - v);
            hdri.rgbFloat[idx + 1u] = 0.28f + 0.52f * (1.0f - v);
            hdri.rgbFloat[idx + 2u] = 0.34f + 0.60f * (1.0f - v);
        }
    }
    const auto hdriId = scene.addTexture(std::move(hdri));
    scene.renderSettings().environmentTextureId = hdriId;
    scene.renderSettings().environmentIntensity = 1.0f;

    Material floorMat;
    floorMat.name = "Floor";
    floorMat.albedo = glm::vec3{0.72f, 0.72f, 0.70f};
    floorMat.roughness = 0.85f;
    const auto floorId = scene.addMaterial(floorMat);

    Material anisoGold;
    anisoGold.name = "Aniso Gold";
    anisoGold.albedo = glm::vec3{0.92f, 0.70f, 0.28f};
    anisoGold.metallic = 1.0f;
    anisoGold.roughness = 0.28f;
    anisoGold.anisotropy = 0.75f;
    anisoGold.anisotropyRotationDeg = 30.0f;
    const auto anisoId = scene.addMaterial(anisoGold);

    Material coatMat;
    coatMat.name = "Clearcoat Blue";
    coatMat.albedo = glm::vec3{0.12f, 0.24f, 0.65f};
    coatMat.roughness = 0.55f;
    coatMat.clearcoat = 0.9f;
    coatMat.clearcoatRoughness = 0.05f;
    const auto coatId = scene.addMaterial(coatMat);

    Material glassMat;
    glassMat.name = "Tinted Glass";
    glassMat.albedo = glm::vec3{0.98f};
    glassMat.roughness = 0.02f;
    glassMat.transmission = 1.0f;
    glassMat.ior = 1.5f;
    glassMat.volumeAttenuationColor = glm::vec3{0.35f, 0.90f, 0.55f};
    glassMat.volumeAttenuationDistance = 1.5f;
    const auto glassId = scene.addMaterial(glassMat);

    const auto icoMeshId = scene.addMesh(TriangleMesh::makeIcosphere(2));

    scene.addObject(PrimitiveType::Plane, "Floor",
                    Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{12.0f, 1.0f, 12.0f}},
                    floorId);
    scene.addMeshObject(icoMeshId, "Aniso Mesh",
                        Transform{glm::vec3{-1.2f, 0.8f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.6f}},
                        anisoId);
    scene.addObject(PrimitiveType::Sphere, "Glass Ball",
                    Transform{glm::vec3{0.0f, 0.7f, 0.7f}, glm::vec3{0.0f}, glm::vec3{1.4f}},
                    glassId);
    scene.addObject(
        PrimitiveType::Cylinder, "Coat Cyl",
        Transform{glm::vec3{1.25f, 0.65f, -0.1f}, glm::vec3{0.0f}, glm::vec3{1.1f, 1.3f, 1.1f}},
        coatId);

    const auto areaId = scene.addLight(
        LightType::Area, "Softbox",
        Transform{glm::vec3{0.0f, 4.2f, 1.0f}, glm::vec3{15.0f, 0.0f, 0.0f}, glm::vec3{1.0f}});
    if (auto* l = scene.findLight(areaId)) {
        l->color = glm::vec3{1.0f, 0.95f, 0.88f};
        l->intensity = 10.0f;
        l->width = 2.4f;
        l->height = 2.0f;
    }

    scene.renderCamera().position = glm::vec3{0.0f, 2.1f, 5.2f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.75f, 0.0f};
    scene.renderCamera().fovYDeg = 42.0f;

    const auto snapshot = SceneSnapshot::buildFromScene(scene);

    RenderConfig cfg = RenderConfig::fromSceneSettings(scene.renderSettings());
    cfg.width = 96;
    cfg.height = 64;
    cfg.samplesPerPixel = 64;
    cfg.pathTracerBounces = 6;
    cfg.russianRouletteDepth = 3;
    cfg.fireflyClamp = 10.0f;
    cfg.enableNextEventEstimation = true;
    cfg.enableHdriImportanceSampling = true;
    cfg.enableDenoise = false;
    cfg.threadCount = 4;

    Framebuffer fbCpu;
    Framebuffer fbGpu;
    {
        auto cpuRes = rs::render::createRenderEngine("pathtracer_cpu");
        REQUIRE(cpuRes.isOk());
        REQUIRE(cpuRes.value()->startRender(snapshot, cfg, fbCpu).isOk());
        cpuRes.value()->wait();
        REQUIRE(cpuRes.value()->progress().state == RenderState::Completed);
    }
    {
        auto gpuRes = rs::render::createRenderEngine("pathtracer_metal_gpu");
        REQUIRE(gpuRes.isOk());
        REQUIRE(gpuRes.value()->startRender(snapshot, cfg, fbGpu).isOk());
        gpuRes.value()->wait();
        const auto prog = gpuRes.value()->progress();
        REQUIRE(prog.state == RenderState::Completed);
        CHECK(prog.raysCast > 0u);
    }

    // Compare global mean radiance and image-wide sRGB MAE across Monte Carlo estimates.
    const glm::vec3 meanCpu = averageRegion(fbCpu, 0u, 0u, cfg.width - 1u, cfg.height - 1u);
    const glm::vec3 meanGpu = averageRegion(fbGpu, 0u, 0u, cfg.width - 1u, cfg.height - 1u);
    CHECK(meanCpu.r == Catch::Approx(meanGpu.r).margin(0.06f));
    CHECK(meanCpu.g == Catch::Approx(meanGpu.g).margin(0.06f));
    CHECK(meanCpu.b == Catch::Approx(meanGpu.b).margin(0.06f));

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
    CHECK(mae < 8.0);
}
#endif
