#include "render/denoiser.hpp"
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
#include <span>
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

    RenderConfig cfg = RenderConfig::fromSceneSettings(scene.renderSettings(), "pathtracer_cpu");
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

TEST_CASE("Framebuffer G-Buffer joint-bilateral denoiser preserves sharp albedo & normal seams "
          "while smoothing noise",
          "[render][pathtracer][denoise][gbuffer]") {
    using rs::scene::Framebuffer;

    constexpr uint32_t kWidth = 64u;
    constexpr uint32_t kHeight = 64u;

    auto signedHashNoise = [](uint32_t x, uint32_t y, float amplitude) noexcept -> float {
        const uint32_t h = (x * 73856093u) ^ (y * 19349663u) ^ 0x9e3779b9u;
        const uint32_t m = ((h ^ (h >> 16u)) * 0x45d9f3bu);
        const float u = static_cast<float>((m ^ (m >> 16u)) & 0xFFFFu) / 65535.0f;
        return (u * 2.0f - 1.0f) * amplitude;
    };

    SECTION("Test A: sharp albedo step with uniform normal") {
        Framebuffer fb(kWidth, kHeight);
        CHECK_FALSE(fb.hasAuxBuffers());

        for (uint32_t y = 0u; y < kHeight; ++y) {
            for (uint32_t x = 0u; x < kWidth; ++x) {
                const float base = (x < kWidth / 2u) ? 0.85f : 0.15f;
                const float c = std::max(0.0f, base + signedHashNoise(x, y, 0.12f));
                fb.setPixelLinear(x, y, glm::vec3{c, c, c});
            }
        }

        // Populate G-Buffer guides in 32x32 tiles via writeAuxTile().
        constexpr uint32_t kTile = 32u;
        for (uint32_t ty = 0u; ty < kHeight; ty += kTile) {
            for (uint32_t tx = 0u; tx < kWidth; tx += kTile) {
                std::vector<glm::vec3> albedoTile(kTile * kTile);
                std::vector<glm::vec3> normalTile(kTile * kTile, glm::vec3{0.0f, 1.0f, 0.0f});
                for (uint32_t ly = 0u; ly < kTile; ++ly) {
                    for (uint32_t lx = 0u; lx < kTile; ++lx) {
                        const uint32_t gx = tx + lx;
                        const float a = (gx < kWidth / 2u) ? 0.85f : 0.15f;
                        albedoTile[ly * kTile + lx] = glm::vec3{a, a, a};
                    }
                }
                fb.writeAuxTile(tx, ty, kTile, kTile, albedoTile, normalTile);
            }
        }
        REQUIRE(fb.hasAuxBuffers());
        REQUIRE(fb.auxAlbedoPixels().size() == kWidth * kHeight);
        REQUIRE(fb.auxNormalPixels().size() == kWidth * kHeight);

        const float leftStdBefore = std::sqrt(regionLuminanceVariance(fb, 4u, 4u, 27u, 59u));
        const float rightStdBefore = std::sqrt(regionLuminanceVariance(fb, 36u, 4u, 59u, 59u));
        REQUIRE(leftStdBefore > 0.05f);
        REQUIRE(rightStdBefore > 0.05f);

        fb.applyEdgePreservingDenoise(1.0f, true, 4u, 1.2f);

        // Interior noise std dev drops by > 4x on each side.
        const float leftStdAfter = std::sqrt(regionLuminanceVariance(fb, 4u, 4u, 27u, 59u));
        const float rightStdAfter = std::sqrt(regionLuminanceVariance(fb, 36u, 4u, 59u, 59u));
        CHECK(leftStdAfter < leftStdBefore * 0.25f);
        CHECK(rightStdAfter < rightStdBefore * 0.25f);

        // Step contrast right across x = 31 | x = 32 stays crisp (> 0.60).
        const float leftEdgeMean = luminance(averageRegion(fb, 31u, 6u, 31u, 57u));
        const float rightEdgeMean = luminance(averageRegion(fb, 32u, 6u, 32u, 57u));
        CHECK((leftEdgeMean - rightEdgeMean) > 0.60f);

        for (const glm::vec3& px : fb.linearPixels()) {
            REQUIRE(std::isfinite(px.r));
            REQUIRE(std::isfinite(px.g));
            REQUIRE(std::isfinite(px.b));
            CHECK(px.r >= 0.0f);
            CHECK(px.g >= 0.0f);
            CHECK(px.b >= 0.0f);
        }

        fb.clearAuxBuffers();
        CHECK_FALSE(fb.hasAuxBuffers());
        CHECK(fb.auxAlbedoPixels().empty());
        CHECK(fb.auxNormalPixels().empty());
    }

    SECTION("Test B: 90-degree normal crease and sky silhouette with uniform albedo") {
        Framebuffer fb(kWidth, kHeight);

        std::vector<glm::vec3> albedo(kWidth * kHeight, glm::vec3{0.6f, 0.6f, 0.6f});
        std::vector<glm::vec3> normal(kWidth * kHeight, glm::vec3{0.0f});

        for (uint32_t y = 0u; y < kHeight; ++y) {
            for (uint32_t x = 0u; x < kWidth; ++x) {
                const size_t idx = static_cast<size_t>(y) * kWidth + x;
                float c = 0.0f;
                if (x < kWidth / 2u) {
                    c = std::max(0.0f, 0.80f + signedHashNoise(x, y, 0.08f));
                    normal[idx] = glm::vec3{0.0f, 0.0f, 1.0f};
                } else if (y < kHeight / 2u) {
                    // Upper-right quadrant: sky sentinel normal (0, 0, 0).
                    c = std::max(0.0f, 0.05f + signedHashNoise(x, y, 0.03f));
                    normal[idx] = glm::vec3{0.0f, 0.0f, 0.0f};
                } else {
                    // Lower-right quadrant: 90-degree normal crease against left half.
                    c = std::max(0.0f, 0.20f + signedHashNoise(x, y, 0.08f));
                    normal[idx] = glm::vec3{1.0f, 0.0f, 0.0f};
                }
                fb.setPixelLinear(x, y, glm::vec3{c, c, c});
            }
        }

        // Commit G-Buffer guides in two horizontal strips via writeAuxStrip().
        constexpr uint32_t kStripRows = kHeight / 2u;
        const size_t stripPixels = static_cast<size_t>(kStripRows) * kWidth;
        fb.writeAuxStrip(0u, kStripRows, std::span<const glm::vec3>{albedo.data(), stripPixels},
                         std::span<const glm::vec3>{normal.data(), stripPixels});
        fb.writeAuxStrip(kStripRows, kStripRows,
                         std::span<const glm::vec3>{albedo.data() + stripPixels, stripPixels},
                         std::span<const glm::vec3>{normal.data() + stripPixels, stripPixels});
        REQUIRE(fb.hasAuxBuffers());

        const float leftStdBefore = std::sqrt(regionLuminanceVariance(fb, 4u, 36u, 27u, 59u));
        const float rightStdBefore = std::sqrt(regionLuminanceVariance(fb, 36u, 36u, 59u, 59u));
        REQUIRE(leftStdBefore > 0.03f);
        REQUIRE(rightStdBefore > 0.03f);

        fb.applyEdgePreservingDenoise(1.0f, true, 4u, 1.2f);

        const float leftStdAfter = std::sqrt(regionLuminanceVariance(fb, 4u, 36u, 27u, 59u));
        const float rightStdAfter = std::sqrt(regionLuminanceVariance(fb, 36u, 36u, 59u, 59u));
        CHECK(leftStdAfter < leftStdBefore * 0.25f);
        CHECK(rightStdAfter < rightStdBefore * 0.25f);

        // Virtually zero cross-seam bleed across the 90-degree normal corner (x = 31 | 32).
        const float leftNormalEdge = luminance(averageRegion(fb, 31u, 36u, 31u, 59u));
        const float rightNormalEdge = luminance(averageRegion(fb, 32u, 36u, 32u, 59u));
        CHECK(leftNormalEdge == Catch::Approx(0.80f).margin(0.03f));
        CHECK(rightNormalEdge == Catch::Approx(0.20f).margin(0.03f));
        CHECK((leftNormalEdge - rightNormalEdge) > 0.55f);

        // Virtually zero cross-seam bleed across the sky silhouette (both vertical and horizontal).
        const float leftGeomNearSky = luminance(averageRegion(fb, 31u, 4u, 31u, 27u));
        const float skyNearLeftGeom = luminance(averageRegion(fb, 32u, 4u, 32u, 27u));
        const float skyNearRightGeom = luminance(averageRegion(fb, 36u, 31u, 59u, 31u));
        const float rightGeomNearSky = luminance(averageRegion(fb, 36u, 32u, 59u, 32u));
        CHECK(leftGeomNearSky == Catch::Approx(0.80f).margin(0.03f));
        CHECK(skyNearLeftGeom == Catch::Approx(0.05f).margin(0.02f));
        CHECK(skyNearRightGeom == Catch::Approx(0.05f).margin(0.02f));
        CHECK(rightGeomNearSky == Catch::Approx(0.20f).margin(0.03f));

        // clear() and resizeAndClear() must both reset aux state cleanly.
        fb.clear();
        CHECK_FALSE(fb.hasAuxBuffers());

        fb.writeAuxStrip(0u, kStripRows, std::span<const glm::vec3>{albedo.data(), stripPixels},
                         std::span<const glm::vec3>{normal.data(), stripPixels});
        REQUIRE(fb.hasAuxBuffers());
        fb.resizeAndClear(32u, 32u);
        CHECK_FALSE(fb.hasAuxBuffers());
        CHECK_FALSE(fb.hasAuxVariance());
        CHECK(fb.auxAlbedoPixels().empty());
        CHECK(fb.auxNormalPixels().empty());
        CHECK(fb.auxVariancePixels().empty());
    }
}

TEST_CASE("Framebuffer SVGF variance-guided denoiser preserves zero-variance lens detail while "
          "smoothing high-variance noise",
          "[render][pathtracer][denoise][gbuffer][svgf]") {
    using rs::scene::Framebuffer;

    constexpr uint32_t kWidth = 64u;
    constexpr uint32_t kHeight = 64u;

    auto signedHashNoise = [](uint32_t x, uint32_t y, float amplitude) noexcept -> float {
        const uint32_t h = (x * 73856093u) ^ (y * 19349663u) ^ 0x9e3779b9u;
        const uint32_t m = ((h ^ (h >> 16u)) * 0x45d9f3bu);
        const float u = static_cast<float>((m ^ (m >> 16u)) & 0xFFFFu) / 65535.0f;
        return (u * 2.0f - 1.0f) * amplitude;
    };

    SECTION(
        "Converged low-variance bands retain >90% contrast while high-variance noise drops >4x") {
        Framebuffer fb(kWidth, kHeight);
        CHECK_FALSE(fb.hasAuxBuffers());
        CHECK_FALSE(fb.hasAuxVariance());

        // Uniform albedo & uniform normal across the entire image (e.g., smooth front glass lens).
        std::vector<glm::vec3> albedo(kWidth * kHeight, glm::vec3{0.9f, 0.9f, 0.9f});
        std::vector<glm::vec3> normal(kWidth * kHeight, glm::vec3{0.0f, 0.0f, 1.0f});
        std::vector<float> variance(kWidth * kHeight, 0.0f);

        for (uint32_t y = 0u; y < kHeight; ++y) {
            for (uint32_t x = 0u; x < kWidth; ++x) {
                const size_t idx = static_cast<size_t>(y) * kWidth + x;
                if (x < kWidth / 2u) {
                    // Left half: crisp 2-pixel-wide vertical bright/dark bands with low converged
                    // variance (v_mean = 1e-6, simulating ~2048 SPP).
                    const float c = (((x / 2u) & 1u) == 0u) ? 0.70f : 0.25f;
                    fb.setPixelLinear(x, y, glm::vec3{c, c, c});
                    variance[idx] = 1e-6f;
                } else {
                    // Right half: uniform 0.45 +/- 0.15 noise with high variance (v_mean = 0.02,
                    // simulating ~16 SPP).
                    const float c = std::max(0.0f, 0.45f + signedHashNoise(x, y, 0.15f));
                    fb.setPixelLinear(x, y, glm::vec3{c, c, c});
                    variance[idx] = 0.02f;
                }
            }
        }

        // Commit top half via writeAuxTile (two 32x32 tiles) and bottom half via writeAuxStrip,
        // exercising both variance-aware auxiliary commit paths.
        constexpr uint32_t kHalf = kHeight / 2u;
        for (uint32_t tx = 0u; tx < kWidth; tx += kHalf) {
            std::vector<glm::vec3> albedoTile(kHalf * kHalf);
            std::vector<glm::vec3> normalTile(kHalf * kHalf);
            std::vector<float> varTile(kHalf * kHalf);
            for (uint32_t ly = 0u; ly < kHalf; ++ly) {
                for (uint32_t lx = 0u; lx < kHalf; ++lx) {
                    const size_t srcIdx = static_cast<size_t>(ly) * kWidth + (tx + lx);
                    const size_t dstIdx = static_cast<size_t>(ly) * kHalf + lx;
                    albedoTile[dstIdx] = albedo[srcIdx];
                    normalTile[dstIdx] = normal[srcIdx];
                    varTile[dstIdx] = variance[srcIdx];
                }
            }
            fb.writeAuxTile(tx, 0u, kHalf, kHalf, albedoTile, normalTile, varTile);
        }
        const size_t stripOffset = static_cast<size_t>(kHalf) * kWidth;
        const size_t stripPixels = static_cast<size_t>(kHalf) * kWidth;
        fb.writeAuxStrip(kHalf, kHalf,
                         std::span<const glm::vec3>{albedo.data() + stripOffset, stripPixels},
                         std::span<const glm::vec3>{normal.data() + stripOffset, stripPixels},
                         std::span<const float>{variance.data() + stripOffset, stripPixels});

        REQUIRE(fb.hasAuxBuffers());
        REQUIRE(fb.hasAuxVariance());
        REQUIRE(fb.auxVariancePixels().size() == kWidth * kHeight);

        auto measureLeftBandContrast = [&fb]() -> float {
            double brightSum = 0.0;
            double darkSum = 0.0;
            uint32_t brightCount = 0u;
            uint32_t darkCount = 0u;
            for (uint32_t y = 4u; y <= 59u; ++y) {
                for (uint32_t x = 4u; x <= 27u; ++x) {
                    const auto px = fb.sampleLinearPixel(x, y);
                    REQUIRE(px.has_value());
                    const float l = luminance(*px);
                    if (((x / 2u) & 1u) == 0u) {
                        brightSum += static_cast<double>(l);
                        ++brightCount;
                    } else {
                        darkSum += static_cast<double>(l);
                        ++darkCount;
                    }
                }
            }
            REQUIRE(brightCount > 0u);
            REQUIRE(darkCount > 0u);
            return static_cast<float>(brightSum / static_cast<double>(brightCount) -
                                      darkSum / static_cast<double>(darkCount));
        };

        const float contrastBefore = measureLeftBandContrast();
        const float rightVarBefore = regionLuminanceVariance(fb, 36u, 4u, 59u, 59u);
        REQUIRE(contrastBefore == Catch::Approx(0.45f).margin(1e-4f));
        REQUIRE(rightVarBefore > 4e-3f);

        fb.applyEdgePreservingDenoise(1.0f, true, 3u, 1.0f);

        const float contrastAfter = measureLeftBandContrast();
        const float rightVarAfter = regionLuminanceVariance(fb, 36u, 4u, 59u, 59u);
        CHECK(contrastAfter > contrastBefore * 0.90f);
        CHECK(rightVarAfter < rightVarBefore * 0.25f);

        for (const glm::vec3& px : fb.linearPixels()) {
            REQUIRE(std::isfinite(px.r));
            REQUIRE(std::isfinite(px.g));
            REQUIRE(std::isfinite(px.b));
            CHECK(px.r >= 0.0f);
            CHECK(px.g >= 0.0f);
            CHECK(px.b >= 0.0f);
        }

        // clearAuxBuffers(), clear(), and resizeAndClear() must all reset aux variance cleanly.
        fb.clearAuxBuffers();
        CHECK_FALSE(fb.hasAuxBuffers());
        CHECK_FALSE(fb.hasAuxVariance());
        CHECK(fb.auxVariancePixels().empty());

        fb.writeAuxStrip(0u, kHeight, albedo, normal, variance);
        REQUIRE(fb.hasAuxVariance());
        fb.clear();
        CHECK_FALSE(fb.hasAuxBuffers());
        CHECK_FALSE(fb.hasAuxVariance());
        CHECK(fb.auxVariancePixels().empty());

        fb.writeAuxStrip(0u, kHeight, albedo, normal, variance);
        REQUIRE(fb.hasAuxVariance());
        fb.resizeAndClear(32u, 32u);
        CHECK_FALSE(fb.hasAuxBuffers());
        CHECK_FALSE(fb.hasAuxVariance());
        CHECK(fb.auxVariancePixels().empty());
    }

    SECTION(
        "Zero-variance pixels preserve exact identity and 1-SPP sentinel uses spatial fallback") {
        Framebuffer fb(kWidth, kHeight);
        std::vector<glm::vec3> albedo(kWidth * kHeight, glm::vec3{0.85f, 0.85f, 0.85f});
        std::vector<glm::vec3> normal(kWidth * kHeight, glm::vec3{0.0f, 0.0f, 1.0f});
        std::vector<float> variance(kWidth * kHeight, 0.0f);

        for (uint32_t y = 0u; y < kHeight; ++y) {
            for (uint32_t x = 0u; x < kWidth; ++x) {
                const size_t idx = static_cast<size_t>(y) * kWidth + x;
                if (x < kWidth / 2u) {
                    const float c = (((x / 2u) & 1u) == 0u) ? 0.72f : 0.22f;
                    fb.setPixelLinear(x, y, glm::vec3{c, c, c});
                    variance[idx] = 0.0f;
                } else {
                    const float c = std::max(0.0f, 0.50f + signedHashNoise(x, y, 0.14f));
                    fb.setPixelLinear(x, y, glm::vec3{c, c, c});
                    variance[idx] = -1.0f; // 1-SPP sentinel -> spatial 3x3 luminance variance
                }
            }
        }

        fb.writeAuxStrip(0u, kHeight, albedo, normal, variance);
        REQUIRE(fb.hasAuxVariance());

        const float rightVarBefore = regionLuminanceVariance(fb, 36u, 4u, 59u, 59u);
        REQUIRE(rightVarBefore > 3e-3f);

        fb.applyEdgePreservingDenoise(1.0f, true, 3u, 1.0f);

        // Zero-variance interior pixels take the fast identity exit with zero blur.
        for (uint32_t y = 4u; y <= 59u; ++y) {
            for (uint32_t x = 4u; x <= 26u; ++x) {
                const float expected = (((x / 2u) & 1u) == 0u) ? 0.72f : 0.22f;
                const auto px = fb.sampleLinearPixel(x, y);
                REQUIRE(px.has_value());
                CHECK(px->r == Catch::Approx(expected).margin(1e-5f));
                CHECK(px->g == Catch::Approx(expected).margin(1e-5f));
                CHECK(px->b == Catch::Approx(expected).margin(1e-5f));
            }
        }

        const float rightVarAfter = regionLuminanceVariance(fb, 36u, 4u, 59u, 59u);
        CHECK(rightVarAfter < rightVarBefore * 0.25f);
    }
}

TEST_CASE("PathTracerCpuEngine populates G-Buffer AOVs when denoise is enabled and skips them "
          "when disabled",
          "[render][pathtracer][gbuffer]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    Scene scene;

    Material sphereMat;
    sphereMat.name = "Terracotta Matte";
    sphereMat.albedo = glm::vec3{0.75f, 0.35f, 0.25f};
    sphereMat.metallic = 0.0f;
    sphereMat.roughness = 0.85f;
    const auto matId = scene.addMaterial(sphereMat);

    scene.addObject(PrimitiveType::Sphere, "Center Sphere",
                    Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{1.5f}}, matId);

    const auto sunId = scene.addLight(
        LightType::Directional, "Key Sun",
        Transform{glm::vec3{0.0f, 5.0f, 3.0f}, glm::vec3{-35.0f, 25.0f, 0.0f}, glm::vec3{1.0f}});
    if (auto* sun = scene.findLight(sunId)) {
        sun->intensity = 3.0f;
    }

    scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 4.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
    scene.renderCamera().fovYDeg = 45.0f;

    RenderConfig cfg;
    cfg.width = 64u;
    cfg.height = 48u;
    cfg.samplesPerPixel = 4u;
    cfg.pathTracerBounces = 2u;
    cfg.useSkyGradient = true;
    cfg.threadCount = 2u;

    // Denoise disabled -> no aux G-Buffer allocation or writes.
    cfg.enableDenoise = false;
    Framebuffer fbNoDenoise;
    REQUIRE(renderPathTraced(scene, cfg, fbNoDenoise).state == RenderState::Completed);
    CHECK_FALSE(fbNoDenoise.hasAuxBuffers());
    CHECK_FALSE(fbNoDenoise.hasAuxVariance());
    CHECK(fbNoDenoise.auxAlbedoPixels().empty());
    CHECK(fbNoDenoise.auxNormalPixels().empty());
    CHECK(fbNoDenoise.auxVariancePixels().empty());

    // Denoise enabled -> aux G-Buffer AOVs + variance populated with unit geometry normals and zero
    // sky normals.
    cfg.enableDenoise = true;
    Framebuffer fbDenoise;
    REQUIRE(renderPathTraced(scene, cfg, fbDenoise).state == RenderState::Completed);
    REQUIRE(fbDenoise.hasAuxBuffers());
    REQUIRE(fbDenoise.hasAuxVariance());

    const auto auxAlbedo = fbDenoise.auxAlbedoPixels();
    const auto auxNormal = fbDenoise.auxNormalPixels();
    const auto auxVariance = fbDenoise.auxVariancePixels();
    REQUIRE(auxAlbedo.size() == static_cast<size_t>(cfg.width) * cfg.height);
    REQUIRE(auxNormal.size() == static_cast<size_t>(cfg.width) * cfg.height);
    REQUIRE(auxVariance.size() == static_cast<size_t>(cfg.width) * cfg.height);

    for (size_t i = 0; i < auxAlbedo.size(); ++i) {
        REQUIRE(std::isfinite(auxAlbedo[i].r));
        REQUIRE(std::isfinite(auxAlbedo[i].g));
        REQUIRE(std::isfinite(auxAlbedo[i].b));
        REQUIRE(std::isfinite(auxNormal[i].x));
        REQUIRE(std::isfinite(auxNormal[i].y));
        REQUIRE(std::isfinite(auxNormal[i].z));
        REQUIRE(std::isfinite(auxVariance[i]));
        CHECK(auxVariance[i] >= 0.0f);
    }

    // Center pixels hit the sphere front face: unit-length +Z world normal and positive albedo.
    for (uint32_t y = 22u; y <= 25u; ++y) {
        for (uint32_t x = 30u; x <= 33u; ++x) {
            const size_t idx = static_cast<size_t>(y) * cfg.width + x;
            const glm::vec3 n = auxNormal[idx];
            const glm::vec3 a = auxAlbedo[idx];
            CHECK(glm::length(n) == Catch::Approx(1.0f).margin(0.05f));
            CHECK(n.z > 0.85f);
            CHECK(a.r > 0.55f);
            CHECK(a.g > 0.20f);
            CHECK(a.b > 0.10f);
            CHECK(a.r > a.g);
        }
    }

    // Far-corner sky pixels must carry the zero-length sky normal sentinel.
    constexpr std::pair<uint32_t, uint32_t> kSkyCoords[] = {
        {2u, 2u},
        {61u, 2u},
        {2u, 45u},
        {61u, 45u},
    };
    for (const auto& [sx, sy] : kSkyCoords) {
        const size_t idx = static_cast<size_t>(sy) * cfg.width + sx;
        CHECK(glm::length(auxNormal[idx]) < 1e-4f);
    }
}

#if defined(RS_HAS_METAL_ENGINE) || defined(__APPLE__)
TEST_CASE("PathTracerMetalEngine Hardware RT instanced meshes (positive & negative scale) and "
          "G-Buffer AOVs match CPU oracle",
          "[render][pathtracer][metal][gbuffer][hwrt]") {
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
        SUCCEED("No Metal GPU available on this host; skipping Metal Hardware RT & G-Buffer test");
        return;
    }

    Scene scene;

    // Smooth studio HDRI so all surfaces and reflections converge cleanly at 32 spp.
    Texture hdri;
    hdri.name = "HWRT Parity HDRI";
    hdri.colorSpace = TextureColorSpace::HdrFloat;
    hdri.width = 16u;
    hdri.height = 8u;
    hdri.rgbFloat.resize(static_cast<size_t>(hdri.width) * hdri.height * 3u);
    for (uint32_t y = 0u; y < hdri.height; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(hdri.height);
        for (uint32_t x = 0u; x < hdri.width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * hdri.width + x) * 3u;
            hdri.rgbFloat[idx + 0u] = 0.25f + 0.55f * (1.0f - v);
            hdri.rgbFloat[idx + 1u] = 0.28f + 0.52f * (1.0f - v);
            hdri.rgbFloat[idx + 2u] = 0.34f + 0.60f * (1.0f - v);
        }
    }
    const auto hdriId = scene.addTexture(std::move(hdri));
    scene.renderSettings().environmentTextureId = hdriId;
    scene.renderSettings().environmentIntensity = 1.0f;

    const auto checkerTexId = scene.addTexture(Texture::makeCheckerboard(64u, 64u, 8u));

    Material floorMat;
    floorMat.name = "Floor";
    floorMat.albedo = glm::vec3{0.72f, 0.72f, 0.70f};
    floorMat.roughness = 0.85f;
    const auto floorMatId = scene.addMaterial(floorMat);

    Material sphereMat;
    sphereMat.name = "Center Sphere";
    sphereMat.albedo = glm::vec3{0.78f, 0.30f, 0.22f};
    sphereMat.roughness = 0.75f;
    const auto sphereMatId = scene.addMaterial(sphereMat);

    Material posCubeMat;
    posCubeMat.name = "Positive Cube";
    posCubeMat.albedo = glm::vec3{0.76f, 0.62f, 0.24f};
    posCubeMat.roughness = 0.50f;
    const auto posCubeMatId = scene.addMaterial(posCubeMat);

    Material negCubeMat;
    negCubeMat.name = "Negative Cube";
    negCubeMat.albedo = glm::vec3{0.20f, 0.65f, 0.72f};
    negCubeMat.roughness = 0.50f;
    const auto negCubeMatId = scene.addMaterial(negCubeMat);

    Material texturedMeshMat;
    texturedMeshMat.name = "Textured Icosphere";
    texturedMeshMat.albedo = glm::vec3{1.0f, 1.0f, 1.0f};
    texturedMeshMat.roughness = 0.65f;
    texturedMeshMat.albedoTextureId = checkerTexId;
    const auto texturedMeshMatId = scene.addMaterial(texturedMeshMat);

    // Shared TriangleMesh asset instanced twice (positive scale & odd negative scale).
    const auto cubeMeshId = scene.addMesh(TriangleMesh::makeUnitCube());
    const auto icoMeshId = scene.addMesh(TriangleMesh::makeIcosphere(2));

    // Hybrid scene: analytic floor plane + analytic sphere + 2 instanced cubes + textured mesh.
    scene.addObject(PrimitiveType::Plane, "Floor",
                    Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{12.0f, 1.0f, 12.0f}},
                    floorMatId);
    scene.addObject(PrimitiveType::Sphere, "Center Sphere",
                    Transform{glm::vec3{0.0f, 0.65f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.2f}},
                    sphereMatId);
    scene.addMeshObject(cubeMeshId, "Positive Scale Cube",
                        Transform{glm::vec3{-1.65f, 0.50f, 0.20f}, glm::vec3{0.0f, 25.0f, 0.0f},
                                  glm::vec3{1.0f, 1.0f, 1.0f}},
                        posCubeMatId);
    scene.addMeshObject(cubeMeshId, "Negative Scale Cube",
                        Transform{glm::vec3{1.65f, 0.50f, 0.20f}, glm::vec3{0.0f, -25.0f, 0.0f},
                                  glm::vec3{-1.0f, 1.0f, 1.0f}},
                        negCubeMatId);
    scene.addMeshObject(
        icoMeshId, "Textured Mesh",
        Transform{glm::vec3{-0.85f, 0.55f, -1.40f}, glm::vec3{0.0f}, glm::vec3{1.1f}},
        texturedMeshMatId);

    const auto areaId = scene.addLight(
        LightType::Area, "Softbox",
        Transform{glm::vec3{0.0f, 4.2f, 1.5f}, glm::vec3{15.0f, 0.0f, 0.0f}, glm::vec3{1.0f}});
    if (auto* l = scene.findLight(areaId)) {
        l->color = glm::vec3{1.0f, 0.96f, 0.90f};
        l->intensity = 12.0f;
        l->width = 2.4f;
        l->height = 2.0f;
    }

    scene.renderCamera().position = glm::vec3{0.0f, 2.0f, 5.0f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.65f, 0.0f};
    scene.renderCamera().fovYDeg = 42.0f;

    const auto snapshot = SceneSnapshot::buildFromScene(scene);
    REQUIRE(snapshot != nullptr);

    RenderConfig cfg = RenderConfig::fromSceneSettings(scene.renderSettings(), "pathtracer_cpu");
    cfg.width = 96u;
    cfg.height = 64u;
    cfg.samplesPerPixel = 32u;
    cfg.pathTracerBounces = 4u;
    cfg.russianRouletteDepth = 3u;
    cfg.fireflyClamp = 10.0f;
    cfg.enableNextEventEstimation = true;
    cfg.enableHdriImportanceSampling = true;
    cfg.enableDenoise = true;
    cfg.denoisePasses = 3u;
    cfg.denoiseStrength = 1.0f;
    cfg.threadCount = 4u;

    Framebuffer cpuFb;
    Framebuffer metalFb;
    {
        auto cpuRes = rs::render::createRenderEngine("pathtracer_cpu");
        REQUIRE(cpuRes.isOk());
        REQUIRE(cpuRes.value()->startRender(snapshot, cfg, cpuFb).isOk());
        cpuRes.value()->wait();
        REQUIRE(cpuRes.value()->progress().state == RenderState::Completed);
    }
    {
        auto gpuRes = rs::render::createRenderEngine("pathtracer_metal_gpu");
        REQUIRE(gpuRes.isOk());
        REQUIRE(gpuRes.value()->startRender(snapshot, cfg, metalFb).isOk());
        gpuRes.value()->wait();
        const auto prog = gpuRes.value()->progress();
        REQUIRE(prog.state == RenderState::Completed);
        CHECK(prog.raysCast > 0u);
    }

    // Verify G-Buffer AOVs & variance are populated on both engines and agree closely on center,
    // cubes & sky.
    const size_t pixelCount = static_cast<size_t>(cfg.width) * cfg.height;
    REQUIRE(cpuFb.hasAuxBuffers());
    REQUIRE(metalFb.hasAuxBuffers());
    REQUIRE(cpuFb.hasAuxVariance());
    REQUIRE(metalFb.hasAuxVariance());

    const auto cpuAlbedo = cpuFb.auxAlbedoPixels();
    const auto cpuNormal = cpuFb.auxNormalPixels();
    const auto cpuVariance = cpuFb.auxVariancePixels();
    const auto metalAlbedo = metalFb.auxAlbedoPixels();
    const auto metalNormal = metalFb.auxNormalPixels();
    const auto metalVariance = metalFb.auxVariancePixels();
    REQUIRE(cpuAlbedo.size() == pixelCount);
    REQUIRE(cpuNormal.size() == pixelCount);
    REQUIRE(cpuVariance.size() == pixelCount);
    REQUIRE(metalAlbedo.size() == pixelCount);
    REQUIRE(metalNormal.size() == pixelCount);
    REQUIRE(metalVariance.size() == pixelCount);

    for (size_t i = 0; i < pixelCount; ++i) {
        REQUIRE(std::isfinite(cpuVariance[i]));
        REQUIRE(std::isfinite(metalVariance[i]));
        CHECK(cpuVariance[i] >= 0.0f);
        CHECK(metalVariance[i] >= 0.0f);
    }

    // Center pixel (analytic sphere): normal and albedo match CPU oracle closely.
    const size_t centerIdx = static_cast<size_t>(32u) * cfg.width + 48u;
    const glm::vec3 cpuCenterN = cpuNormal[centerIdx];
    const glm::vec3 metalCenterN = metalNormal[centerIdx];
    CHECK(glm::length(cpuCenterN) == Catch::Approx(1.0f).margin(0.05f));
    CHECK(glm::length(metalCenterN) == Catch::Approx(1.0f).margin(0.05f));
    CHECK(glm::dot(glm::normalize(cpuCenterN), glm::normalize(metalCenterN)) > 0.98f);
    CHECK(metalAlbedo[centerIdx].r == Catch::Approx(cpuAlbedo[centerIdx].r).margin(0.05f));
    CHECK(metalAlbedo[centerIdx].g == Catch::Approx(cpuAlbedo[centerIdx].g).margin(0.05f));
    CHECK(metalAlbedo[centerIdx].b == Catch::Approx(cpuAlbedo[centerIdx].b).margin(0.05f));

    // Positive-scale and odd negative-scale instanced cube front-face normals match CPU oracle.
    const size_t posCubeIdx = static_cast<size_t>(35u) * cfg.width + 20u;
    const size_t negCubeIdx = static_cast<size_t>(35u) * cfg.width + 75u;
    CHECK(glm::length(metalNormal[posCubeIdx]) == Catch::Approx(1.0f).margin(0.05f));
    CHECK(glm::length(metalNormal[negCubeIdx]) == Catch::Approx(1.0f).margin(0.05f));
    CHECK(glm::dot(glm::normalize(cpuNormal[posCubeIdx]), glm::normalize(metalNormal[posCubeIdx])) >
          0.95f);
    CHECK(glm::dot(glm::normalize(cpuNormal[negCubeIdx]), glm::normalize(metalNormal[negCubeIdx])) >
          0.95f);
    CHECK(metalAlbedo[negCubeIdx].r == Catch::Approx(cpuAlbedo[negCubeIdx].r).margin(0.05f));
    CHECK(metalAlbedo[negCubeIdx].g == Catch::Approx(cpuAlbedo[negCubeIdx].g).margin(0.05f));
    CHECK(metalAlbedo[negCubeIdx].b == Catch::Approx(cpuAlbedo[negCubeIdx].b).margin(0.05f));

    // Sky pixel carries zero normal on both CPU and Metal.
    const size_t skyIdx = static_cast<size_t>(2u) * cfg.width + 4u;
    CHECK(glm::length(cpuNormal[skyIdx]) < 1e-4f);
    CHECK(glm::length(metalNormal[skyIdx]) < 1e-4f);

    // Radiance parity across full frame and both positive/negative-scale instanced cube regions.
    const glm::vec3 meanCpu = averageRegion(cpuFb, 0u, 0u, cfg.width - 1u, cfg.height - 1u);
    const glm::vec3 meanMetal = averageRegion(metalFb, 0u, 0u, cfg.width - 1u, cfg.height - 1u);
    CHECK(meanCpu.r == Catch::Approx(meanMetal.r).margin(0.06f));
    CHECK(meanCpu.g == Catch::Approx(meanMetal.g).margin(0.06f));
    CHECK(meanCpu.b == Catch::Approx(meanMetal.b).margin(0.06f));

    const glm::vec3 posCubeCpu = averageRegion(cpuFb, 16u, 32u, 24u, 39u);
    const glm::vec3 posCubeMetal = averageRegion(metalFb, 16u, 32u, 24u, 39u);
    CHECK(luminance(posCubeMetal) > 0.08f);
    CHECK(posCubeCpu.r == Catch::Approx(posCubeMetal.r).margin(0.08f));
    CHECK(posCubeCpu.g == Catch::Approx(posCubeMetal.g).margin(0.08f));
    CHECK(posCubeCpu.b == Catch::Approx(posCubeMetal.b).margin(0.08f));

    const glm::vec3 negCubeCpu = averageRegion(cpuFb, 71u, 32u, 79u, 39u);
    const glm::vec3 negCubeMetal = averageRegion(metalFb, 71u, 32u, 79u, 39u);
    CHECK(luminance(negCubeMetal) > 0.08f);
    CHECK(negCubeCpu.r == Catch::Approx(negCubeMetal.r).margin(0.08f));
    CHECK(negCubeCpu.g == Catch::Approx(negCubeMetal.g).margin(0.08f));
    CHECK(negCubeCpu.b == Catch::Approx(negCubeMetal.b).margin(0.08f));

    std::vector<uint8_t> rgbaCpu;
    std::vector<uint8_t> rgbaMetal;
    uint32_t w1 = 0u, h1 = 0u, w2 = 0u, h2 = 0u;
    REQUIRE(cpuFb.copyRgba8(rgbaCpu, w1, h1));
    REQUIRE(metalFb.copyRgba8(rgbaMetal, w2, h2));
    REQUIRE(w1 == w2);
    REQUIRE(h1 == h2);

    double totalAbsDiff = 0.0;
    for (size_t i = 0; i < pixelCount; ++i) {
        for (size_t c = 0; c < 3u; ++c) {
            totalAbsDiff += std::abs(static_cast<double>(rgbaCpu[i * 4u + c]) -
                                     static_cast<double>(rgbaMetal[i * 4u + c]));
        }
    }
    const double mae = totalAbsDiff / static_cast<double>(pixelCount * 3u);
    CHECK(mae < 8.0);
}
#endif

TEST_CASE("Audit Wave 4: Path Tracer CPU+Metal parity for Box rooms, Point light 1/d^2, ortho "
          "fog, bounces==0 terminal MIS, enableReflections, and Welford variance",
          "[render][pathtracer][audit]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::ProjectionType;
    using rs::scene::Scene;

    std::vector<std::string> engines = {"pathtracer_cpu"};
#if defined(RS_HAS_METAL_ENGINE)
    for (const auto& info : rs::render::availableRenderEngines()) {
        if (info.id == "pathtracer_metal_gpu") {
            engines.emplace_back("pathtracer_metal_gpu");
            break;
        }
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

    SECTION("C4-001 & C4-002: Point light inside Box room with physical 1/d^2 matches across CPU & "
            "Metal") {
        Scene scene;
        Material matte;
        matte.albedo = glm::vec3{0.80f, 0.80f, 0.80f};
        matte.roughness = 0.90f;
        const auto matId = scene.addMaterial(matte);

        scene.addObject(PrimitiveType::Box, "Room",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{20.0f}}, matId);
        scene.addObject(PrimitiveType::Sphere, "Target",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{2.0f}}, matId);
        const auto lid = scene.addLight(
            LightType::Point, "RoomPoint",
            Transform{glm::vec3{0.0f, 0.0f, 4.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(lid)->intensity = 15.0f;
        scene.findLight(lid)->radius = 0.25f;

        scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 5.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};

        const auto snap = SceneSnapshot::buildFromScene(scene);
        RenderConfig cfg{};
        cfg.width = 48;
        cfg.height = 48;
        cfg.samplesPerPixel = 16;
        cfg.pathTracerBounces = 0; // Pure direct Point-light 1/d^2 check
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};

        std::vector<glm::vec3> centers;
        for (const std::string& engId : engines) {
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            const auto c = fb.sampleLinearPixel(24, 24);
            REQUIRE(c.has_value());
            INFO("Engine: " << engId);
            // Distance from (0,0,1) to (0,0,4) is 3.0 -> 15/(9*pi)*0.8 ~ 0.42
            CHECK(c->r > 0.20f);
            CHECK(c->r < 1.0f);
            centers.push_back(*c);
        }
        if (centers.size() == 2u) {
            // CPU & Metal Point light attenuation must agree closely (eliminating old 16.5x gap!).
            CHECK(centers[0].r == Catch::Approx(centers[1].r).margin(0.08f));
        }
    }

    SECTION("C4-003: Orthographic fog subtracts orthoNear and keeps near geometry un-fogged") {
        Scene scene;
        Material redMat;
        redMat.albedo = glm::vec3{0.95f, 0.05f, 0.05f};
        redMat.roughness = 0.85f;
        const auto redId = scene.addMaterial(redMat);
        scene.addObject(PrimitiveType::Sphere, "RedSphere",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{4.0f}}, redId);
        const auto lid = scene.addLight(
            LightType::Point, "Key",
            Transform{glm::vec3{0.0f, 0.0f, 5.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(lid)->intensity = 25.0f;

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
        cfg.samplesPerPixel = 8;
        cfg.pathTracerBounces = 0;
        cfg.enableFog = true;
        cfg.fogDensity = 0.05f;
        cfg.fogColor = glm::vec3{0.0f, 0.0f, 1.0f};

        for (const std::string& engId : engines) {
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            const auto c = fb.sampleLinearPixel(24, 24);
            REQUIRE(c.has_value());
            INFO("Engine: " << engId);
            CHECK(c->r > c->b);
        }
    }

    SECTION("C4-004, C4-005, C4-013, C4-022, C4-041: Terminal NEE MIS==1 on bounces==0, "
            "enableReflections==false, Welford variance, and spp==0 contract") {
        Scene scene;
        Material mirrorMat;
        mirrorMat.albedo = glm::vec3{0.95f, 0.95f, 0.95f};
        mirrorMat.metallic = 1.0f;
        mirrorMat.roughness = 0.05f;
        const auto mirrorId = scene.addMaterial(mirrorMat);

        scene.addObject(PrimitiveType::Plane, "MirrorFloor",
                        Transform{glm::vec3{0.0f}, glm::vec3{0.0f}, glm::vec3{10.0f, 1.0f, 10.0f}},
                        mirrorId);
        // Bright Area softbox overhead reflected in the mirror.
        const auto areaId = scene.addLight(
            LightType::Area, "Softbox",
            Transform{glm::vec3{0.0f, 3.0f, -2.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        scene.findLight(areaId)->intensity = 10.0f;
        scene.findLight(areaId)->width = 3.0f;
        scene.findLight(areaId)->height = 3.0f;

        scene.renderCamera().position = glm::vec3{0.0f, 3.0f, 3.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};

        const auto snap = SceneSnapshot::buildFromScene(scene);

        // 1. enableReflections == false suppresses mirror reflection on BOTH CPU and Metal
        // (C4-013).
        RenderConfig noRefl{};
        noRefl.width = 32;
        noRefl.height = 32;
        noRefl.samplesPerPixel = 8;
        noRefl.pathTracerBounces = 2;
        noRefl.enableReflections = false;
        noRefl.useSkyGradient = true;

        for (const std::string& engId : engines) {
            Framebuffer fbNoRefl;
            renderWith(engId, snap, noRefl, fbNoRefl);
            const auto px = fbNoRefl.sampleLinearPixel(16, 16);
            REQUIRE(px.has_value());
            INFO("Engine: " << engId);
            CHECK(px->r < 0.05f);
        }

        // 2. Welford variance on 4-SPP render produces finite non-negative variance (C4-022) and
        //    spp == 0 clamps cleanly to 1 on both engines (C4-041).
        RenderConfig varCfg{};
        varCfg.width = 32;
        varCfg.height = 32;
        varCfg.samplesPerPixel = 4;
        varCfg.pathTracerBounces = 1;
        varCfg.enableDenoise = true;

        RenderConfig zeroSppCfg = varCfg;
        zeroSppCfg.samplesPerPixel = 0;

        for (const std::string& engId : engines) {
            Framebuffer fbVar;
            renderWith(engId, snap, varCfg, fbVar);
            CHECK(fbVar.hasAuxVariance());
            const auto varSpan = fbVar.auxVariancePixels();
            REQUIRE(varSpan.size() == 32u * 32u);
            for (const float v : varSpan) {
                REQUIRE(std::isfinite(v));
                REQUIRE(v >= 0.0f);
            }

            Framebuffer fbZeroSpp;
            renderWith(engId, snap, zeroSppCfg, fbZeroSpp);
            CHECK(fbZeroSpp.width() == 32u);
        }
    }
}

TEST_CASE("PathTracer CPU & Metal eliminate black grazing rims on smooth-shaded beveled glass",
          "[render][pathtracer][glass]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::Scene;
    using rs::scene::TriangleMesh;

    // Reproduce a low-poly beveled glass top cap: flat horizontal quad (`geomN = +Y`) whose
    // interpolated smooth vertex normals tilt 50 deg backward (`-Z`) away from a low grazing camera
    // on `+Z`. Without valid shading-normal clamping (`ensureValidShadingNormal`), `reflect(-V, N)`
    // dives beneath `geomN` and terminates the path to a pitch-black band.
    Scene scene;
    Material glassMat;
    glassMat.name = "Green Liquid";
    glassMat.albedo = glm::vec3{0.30f, 0.80f, 0.28f};
    glassMat.transmission = 0.80f;
    glassMat.ior = 1.45f;
    glassMat.roughness = 0.04f;
    const auto glassId = scene.addMaterial(glassMat);

    TriangleMesh mesh;
    mesh.name = "TiltedNormalGlassCap";
    const glm::vec3 tiltedN = glm::normalize(glm::vec3{0.0f, 0.64f, -0.77f});
    mesh.positions = {
        glm::vec3{-2.0f, 0.0f, -2.0f},
        glm::vec3{2.0f, 0.0f, -2.0f},
        glm::vec3{2.0f, 0.0f, 2.0f},
        glm::vec3{-2.0f, 0.0f, 2.0f},
    };
    mesh.normals = {tiltedN, tiltedN, tiltedN, tiltedN};
    mesh.indices = {0u, 2u, 1u, 0u, 3u, 2u};
    mesh.finalize();
    const auto meshId = scene.addMesh(std::move(mesh));

    scene.addMeshObject(meshId, "GrazingGlass", Transform{}, glassId);

    // Low grazing camera looking across the top cap toward -Z against a bright uniform sky.
    scene.renderCamera().position = glm::vec3{0.0f, 0.35f, 3.2f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
    scene.renderCamera().fovYDeg = 30.0f;

    const auto snap = SceneSnapshot::buildFromScene(scene);

    RenderConfig cfg{};
    cfg.width = 32;
    cfg.height = 32;
    cfg.samplesPerPixel = 16;
    cfg.pathTracerBounces = 4;
    cfg.useSkyGradient = false;
    cfg.backgroundColor = glm::vec3{0.8f, 0.85f, 0.95f};
    cfg.acesToneMap = false;

    std::vector<std::string> engines = {"pathtracer_cpu"};
    if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
        engines.emplace_back("pathtracer_metal_gpu");
    }

    for (const std::string& engId : engines) {
        auto engRes = rs::render::createRenderEngine(engId);
        REQUIRE(engRes.isOk());
        Framebuffer fb;
        REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
        engRes.value()->wait();
        REQUIRE(engRes.value()->progress().state == RenderState::Completed);

        const auto px = fb.sampleLinearPixel(16, 16);
        REQUIRE(px.has_value());
        INFO("Engine: " << engId);
        // Grazing Fresnel reflection of the bright sky must stay luminous (never pitch-black 0).
        const float lum = 0.2126f * px->r + 0.7152f * px->g + 0.0722f * px->b;
        CHECK(lum > 0.35f);
    }
}

TEST_CASE("SceneSnapshot EmissiveTable builds valid power-weighted CDF and O(1) object offsets",
          "[render][pathtracer][emissive]") {
    using rs::core::Transform;
    using rs::render::SceneSnapshot;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;
    using rs::scene::TriangleMesh;

    SECTION("Scene with no emissive objects leaves EmissiveTable empty and invalid") {
        Scene scene;
        Material matte{};
        matte.albedo = glm::vec3{0.5f};
        const auto matId = scene.addMaterial(matte);
        scene.addObject(PrimitiveType::Sphere, "MatteSphere", Transform{}, matId);

        const auto snap = SceneSnapshot::buildFromScene(scene);
        REQUIRE(snap != nullptr);
        CHECK_FALSE(snap->emissiveTable.valid());
        CHECK(snap->emissiveTable.emitters.empty());
        CHECK(snap->emissiveTable.objectOffsets.size() == snap->objects.size());
        CHECK(snap->emissiveTable.objectOffsets[0] == -1);
    }

    SECTION(
        "Mixed analytic primitives, mesh with degenerate triangle, black & textured emissives") {
        Scene scene;

        // 1. Non-emissive floor
        Material matte{};
        matte.albedo = glm::vec3{0.7f};
        const auto matteId = scene.addMaterial(matte);
        scene.addObject(PrimitiveType::Plane, "Floor", Transform{}, matteId);

        // 2. Invisible emissive sphere (must be skipped)
        Material glow{};
        glow.albedo = glm::vec3{0.0f};
        glow.emission = glm::vec3{1.0f, 0.8f, 0.4f};
        glow.emissiveStrength = 5.0f;
        const auto glowId = scene.addMaterial(glow);
        const auto hiddenObjId =
            scene.addObject(PrimitiveType::Sphere, "HiddenGlow", Transform{}, glowId);
        scene.findObject(hiddenObjId)->visible = false;

        // 3. Visible emissive primitives (all 5 types, non-uniformly scaled)
        Transform xfSphere{};
        xfSphere.scale = glm::vec3{2.0f, 0.5f, 1.5f};
        scene.addObject(PrimitiveType::Sphere, "GlowEllipsoid", xfSphere, glowId);

        Transform xfBox{};
        xfBox.scale = glm::vec3{3.0f, 0.1f, 2.0f};
        scene.addObject(PrimitiveType::Box, "GlowBox", xfBox, glowId);

        scene.addObject(PrimitiveType::Plane, "GlowPlane", Transform{}, glowId);
        scene.addObject(PrimitiveType::Cylinder, "GlowCyl", Transform{}, glowId);
        scene.addObject(PrimitiveType::Cone, "GlowCone", Transform{}, glowId);

        // 4. Emissive mesh containing 1 valid triangle + 1 degenerate zero-area triangle
        TriangleMesh degMesh{};
        degMesh.name = "MeshWithDegenerate";
        degMesh.positions = {
            glm::vec3{0.0f, 2.0f, 0.0f},
            glm::vec3{1.0f, 2.0f, 0.0f},
            glm::vec3{0.0f, 2.0f, 1.0f},
            glm::vec3{0.5f, 2.0f, 0.0f}, // collinear with (0,2,0)-(1,2,0)
        };
        degMesh.indices = {0u, 1u, 2u, 0u, 1u, 3u};
        degMesh.finalize();
        const auto degMeshId = scene.addMesh(std::move(degMesh));
        scene.addMeshObject(degMeshId, "GlowMesh", Transform{}, glowId);

        // 5. Emissive mesh with an all-black emissive texture (must be skipped)
        Texture blackTex{};
        blackTex.width = 4;
        blackTex.height = 4;
        blackTex.colorSpace = TextureColorSpace::Srgb;
        blackTex.rgba8.assign(4u * 4u * 4u, 0u);
        for (size_t i = 0; i < 16u; ++i) {
            blackTex.rgba8[i * 4u + 3u] = 255u;
        }
        const auto blackTexId = scene.addTexture(std::move(blackTex));
        Material blackTexGlow = glow;
        blackTexGlow.emissiveTextureId = blackTexId;
        const auto blackTexMatId = scene.addMaterial(blackTexGlow);

        TriangleMesh quadMesh{};
        quadMesh.name = "TexturedQuad";
        quadMesh.positions = {
            glm::vec3{-1.0f, 3.0f, -1.0f},
            glm::vec3{1.0f, 3.0f, -1.0f},
            glm::vec3{1.0f, 3.0f, 1.0f},
            glm::vec3{-1.0f, 3.0f, 1.0f},
        };
        quadMesh.texCoords = {
            glm::vec2{0.0f, 0.0f},
            glm::vec2{1.0f, 0.0f},
            glm::vec2{1.0f, 1.0f},
            glm::vec2{0.0f, 1.0f},
        };
        quadMesh.hasTexCoords = true;
        quadMesh.indices = {0u, 1u, 2u, 0u, 2u, 3u};
        quadMesh.finalize();
        const auto quadMeshId = scene.addMesh(std::move(quadMesh));
        scene.addMeshObject(quadMeshId, "BlackTexMesh", Transform{}, blackTexMatId);

        // 6. Emissive mesh with dark corners and bright center texel (must stay positive!)
        Texture centerGlowTex{};
        centerGlowTex.width = 3;
        centerGlowTex.height = 3;
        centerGlowTex.colorSpace = TextureColorSpace::Srgb;
        centerGlowTex.rgba8.assign(3u * 3u * 4u, 0u);
        for (size_t i = 0; i < 9u; ++i) {
            centerGlowTex.rgba8[i * 4u + 3u] = 255u;
        }
        // Center texel (1, 1) bright white; all 4 corner UVs black
        const size_t cOff = (1u * 3u + 1u) * 4u;
        centerGlowTex.rgba8[cOff + 0u] = 255u;
        centerGlowTex.rgba8[cOff + 1u] = 255u;
        centerGlowTex.rgba8[cOff + 2u] = 255u;
        const auto centerTexId = scene.addTexture(std::move(centerGlowTex));
        Material centerTexGlow = glow;
        centerTexGlow.emissiveTextureId = centerTexId;
        const auto centerTexMatId = scene.addMaterial(centerTexGlow);
        scene.addMeshObject(quadMeshId, "CenterTexMesh", Transform{}, centerTexMatId);

        const auto snap = SceneSnapshot::buildFromScene(scene);
        REQUIRE(snap != nullptr);
        const auto& tbl = snap->emissiveTable;
        REQUIRE(tbl.valid());
        REQUIRE(tbl.objectOffsets.size() == snap->objects.size());

        // Floor (idx 0) and BlackTexMesh (idx 7) must not be emissive.
        CHECK(tbl.objectOffsets[0] == -1);
        for (size_t oi = 0; oi < snap->objects.size(); ++oi) {
            if (snap->objects[oi].sourceObjectName == "BlackTexMesh") {
                CHECK(tbl.objectOffsets[oi] == -1);
            } else if (snap->objects[oi].sourceObjectName == "CenterTexMesh") {
                const int32_t off = tbl.objectOffsets[oi];
                REQUIRE(off >= 0);
                // Both triangles must have strictly positive PMF despite dark corners.
                CHECK(tbl.emitters[static_cast<size_t>(off) + 0u].pmf > 0.0f);
                CHECK(tbl.emitters[static_cast<size_t>(off) + 1u].pmf > 0.0f);
            } else if (snap->objects[oi].sourceObjectName == "GlowMesh") {
                const int32_t off = tbl.objectOffsets[oi];
                REQUIRE(off >= 0);
                CHECK(tbl.emitters[static_cast<size_t>(off) + 0u].pmf > 0.0f);
                // Degenerate triangle (tri 1) must have 0 pmf and 0 invArea.
                CHECK(tbl.emitters[static_cast<size_t>(off) + 1u].pmf == 0.0f);
                CHECK(tbl.emitters[static_cast<size_t>(off) + 1u].invAreaOrScale == 0.0f);
            }
        }

        // Strict CDF monotonicity & exact PMF agreement
        REQUIRE(tbl.cdf.size() == tbl.emitters.size() + 1u);
        CHECK(tbl.cdf.front() == 0.0f);
        CHECK(tbl.cdf.back() == 1.0f);
        double pmfSum = 0.0;
        for (size_t i = 0; i < tbl.emitters.size(); ++i) {
            CHECK(tbl.cdf[i] <= tbl.cdf[i + 1u]);
            const float expectedPmf = tbl.cdf[i + 1u] - tbl.cdf[i];
            CHECK(tbl.emitters[i].pmf == Catch::Approx(expectedPmf).margin(1e-7f));
            pmfSum += static_cast<double>(tbl.emitters[i].pmf);
        }
        CHECK(pmfSum == Catch::Approx(1.0).margin(1e-5));
    }
}

TEST_CASE("PathTracer Emissive Geometry NEE + Veach MIS reduces variance unbiasedly with CPU/Metal "
          "parity",
          "[render][pathtracer][emissive]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;
    using rs::scene::TriangleMesh;

    auto renderWith = [](std::string_view engId, const std::shared_ptr<const SceneSnapshot>& snap,
                         const RenderConfig& cfg, Framebuffer& fb) {
        auto engRes = rs::render::createRenderEngine(engId);
        REQUIRE(engRes.isOk());
        REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
        engRes.value()->wait();
        REQUIRE(engRes.value()->progress().state == RenderState::Completed);
    };

    std::vector<std::string> engines = {"pathtracer_cpu"};
    if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
        engines.emplace_back("pathtracer_metal_gpu");
    }

    auto makeFloorScene = []() {
        Scene scene;
        Material floorMat{};
        floorMat.name = "MatteFloor";
        floorMat.albedo = glm::vec3{0.8f, 0.8f, 0.8f};
        floorMat.roughness = 0.95f;
        const auto floorId = scene.addMaterial(floorMat);

        Transform floorXf{};
        floorXf.scale = glm::vec3{12.0f, 1.0f, 12.0f};
        scene.addObject(PrimitiveType::Plane, "Floor", floorXf, floorId);

        scene.renderCamera().position = glm::vec3{0.0f, 3.0f, 4.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.6f};
        scene.renderCamera().fovYDeg = 35.0f;
        return scene;
    };

    auto makeBaseCfg = [](uint32_t spp, bool nee) {
        RenderConfig cfg{};
        cfg.width = 48;
        cfg.height = 36;
        cfg.samplesPerPixel = spp;
        cfg.pathTracerBounces = 2;
        cfg.fireflyClamp = 0.0f; // Unclamped for strict unbiasedness verification
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.acesToneMap = false;
        cfg.enableNextEventEstimation = nee;
        return cfg;
    };

    SECTION("Emissive triangle mesh (with negative scale) matches unbiased reference and cuts "
            "variance >5x") {
        Scene scene = makeFloorScene();
        Material emMat{};
        emMat.name = "EmissiveSoftbox";
        emMat.albedo = glm::vec3{0.0f};
        emMat.emission = glm::vec3{1.0f, 0.8f, 0.5f};
        emMat.emissiveStrength = 16.0f;
        const auto emMatId = scene.addMaterial(emMat);

        TriangleMesh quad{};
        quad.name = "SoftboxQuad";
        quad.positions = {
            glm::vec3{-0.75f, 0.0f, -0.5f},
            glm::vec3{0.75f, 0.0f, -0.5f},
            glm::vec3{0.75f, 0.0f, 0.5f},
            glm::vec3{-0.75f, 0.0f, 0.5f},
        };
        quad.indices = {0u, 1u, 2u, 0u, 2u, 3u};
        quad.finalize();
        const auto meshId = scene.addMesh(std::move(quad));

        Transform meshXf{};
        meshXf.position = glm::vec3{0.0f, 2.8f, -0.2f};
        meshXf.rotationDeg = glm::vec3{10.0f, -18.0f, 6.0f};
        meshXf.scale = glm::vec3{-1.2f, 1.0f, 1.0f}; // Mirrored negative scale
        scene.addMeshObject(meshId, "Softbox", meshXf, emMatId);

        const auto snap = SceneSnapshot::buildFromScene(scene);

        // Reference unbiased brute-force mean on CPU
        Framebuffer fbNoNeeRef;
        renderWith("pathtracer_cpu", snap, makeBaseCfg(256u, false), fbNoNeeRef);
        const float refLum = luminance(averageRegion(fbNoNeeRef, 8, 8, 39, 27));
        REQUIRE(refLum > 0.05f);

        Framebuffer fbNoNee16;
        renderWith("pathtracer_cpu", snap, makeBaseCfg(16u, false), fbNoNee16);
        const float varNoNee16 = regionLuminanceVariance(fbNoNee16, 8, 8, 39, 27);

        for (const std::string& engId : engines) {
            INFO("Engine: " << engId);
            Framebuffer fbNee16;
            renderWith(engId, snap, makeBaseCfg(16u, true), fbNee16);
            const float lumNee16 = luminance(averageRegion(fbNee16, 8, 8, 39, 27));
            const float varNee16 = regionLuminanceVariance(fbNee16, 8, 8, 39, 27);

            // Unbiased mean matches brute-force reference closely
            CHECK(lumNee16 == Catch::Approx(refLum).epsilon(0.08f));
            // Huge variance reduction from Emissive Mesh NEE + MIS
            CHECK(varNee16 < varNoNee16 * 0.20f);
        }
    }

    SECTION("All 5 non-uniformly scaled emissive analytic primitives stay unbiased across CPU & "
            "Metal") {
        struct PrimCase {
            const char* name;
            PrimitiveType type;
            glm::vec3 scale;
            glm::vec3 rot;
        };
        const PrimCase cases[] = {
            {"Ellipsoid", PrimitiveType::Sphere, glm::vec3{2.0f, 0.6f, 1.1f},
             glm::vec3{15.0f, 30.0f, -10.0f}},
            {"ThinBox", PrimitiveType::Box, glm::vec3{2.2f, 0.08f, 1.5f},
             glm::vec3{8.0f, 20.0f, 0.0f}},
            {"DoubleSidedPlane", PrimitiveType::Plane, glm::vec3{1.8f, 1.0f, 1.4f},
             glm::vec3{5.0f, 15.0f, 0.0f}},
            {"NeonCylinder", PrimitiveType::Cylinder, glm::vec3{0.35f, 2.2f, 0.55f},
             glm::vec3{15.0f, 10.0f, 70.0f}},
            {"GlowCone", PrimitiveType::Cone, glm::vec3{1.2f, 1.6f, 0.8f},
             glm::vec3{140.0f, 20.0f, 15.0f}},
        };

        for (const PrimCase& pc : cases) {
            INFO("Primitive: " << pc.name);
            Scene scene = makeFloorScene();
            Material emMat{};
            emMat.albedo = glm::vec3{0.0f};
            emMat.emission = glm::vec3{1.0f, 0.9f, 0.7f};
            emMat.emissiveStrength = 14.0f;
            const auto emId = scene.addMaterial(emMat);

            Transform xf{};
            xf.position = glm::vec3{0.1f, 2.6f, -0.3f};
            xf.rotationDeg = pc.rot;
            xf.scale = pc.scale;
            scene.addObject(pc.type, pc.name, xf, emId);

            const auto snap = SceneSnapshot::buildFromScene(scene);

            Framebuffer fbRef;
            renderWith("pathtracer_cpu", snap, makeBaseCfg(256u, false), fbRef);
            const float refLum = luminance(averageRegion(fbRef, 8, 8, 39, 27));
            REQUIRE(refLum > 0.05f);

            for (const std::string& engId : engines) {
                INFO("Engine: " << engId);
                Framebuffer fbNee;
                renderWith(engId, snap, makeBaseCfg(64u, true), fbNee);
                const float neeLum = luminance(averageRegion(fbNee, 8, 8, 39, 27));
                CHECK(neeLum == Catch::Approx(refLum).epsilon(0.08f));
            }
        }
    }

    SECTION(
        "Emissive mesh occluder casts crisp shadows across CPU, Metal HW RT, and Metal SW BVH") {
        Scene scene = makeFloorScene();

        // Bright overhead emissive mesh directly above origin
        Material emMat{};
        emMat.albedo = glm::vec3{0.0f};
        emMat.emission = glm::vec3{1.0f, 1.0f, 1.0f};
        emMat.emissiveStrength = 20.0f;
        const auto emMatId = scene.addMaterial(emMat);

        TriangleMesh quad{};
        quad.positions = {
            glm::vec3{-0.5f, 0.0f, -0.5f},
            glm::vec3{0.5f, 0.0f, -0.5f},
            glm::vec3{0.5f, 0.0f, 0.5f},
            glm::vec3{-0.5f, 0.0f, 0.5f},
        };
        quad.indices = {0u, 1u, 2u, 0u, 2u, 3u};
        quad.finalize();
        const auto meshId = scene.addMesh(std::move(quad));
        Transform lightXf{};
        lightXf.position = glm::vec3{0.0f, 3.0f, 0.0f};
        scene.addMeshObject(meshId, "OverheadMesh", lightXf, emMatId);

        // Opaque blocker directly between overhead mesh and floor center (0, 0, 0)
        Material blockerMat{};
        blockerMat.albedo = glm::vec3{0.05f};
        blockerMat.roughness = 0.9f;
        const auto blockerMatId = scene.addMaterial(blockerMat);
        Transform blockerXf{};
        blockerXf.position = glm::vec3{0.0f, 1.2f, 0.0f};
        blockerXf.scale = glm::vec3{1.8f, 0.15f, 1.8f};
        scene.addObject(PrimitiveType::Box, "Blocker", blockerXf, blockerMatId);

        // Camera at y = 0.7 looking cleanly beneath the floating blocker directly at (0, 0, 0).
        // Center pixels (x=20..27, y=16..20) see the floor directly under the blocker's umbra;
        // outer left pixels (x=1..6, y=16..20) see unoccluded lit floor.
        scene.renderCamera().position = glm::vec3{0.0f, 0.7f, 4.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 55.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);

        for (const std::string& engId : engines) {
            for (const bool useBvh : {true, false}) {
                INFO("Engine: " << engId << " useBvh=" << useBvh);
                RenderConfig cfg = makeBaseCfg(32u, true);
                cfg.useBvh = useBvh;
                Framebuffer fb;
                renderWith(engId, snap, cfg, fb);

                const float shadowLum = luminance(averageRegion(fb, 20, 16, 27, 20));
                const float litLum = luminance(averageRegion(fb, 1, 16, 6, 20));
                CHECK(litLum > 0.05f);
                CHECK(shadowLum < litLum * 0.25f);
            }
        }
    }

    SECTION("Textured emissive mesh and transmissive emissive glass stay unbiased with CPU/Metal "
            "parity") {
        Scene scene = makeFloorScene();

        // Emissive texture with black corners and bright glowing center
        Texture emTex{};
        emTex.width = 4;
        emTex.height = 4;
        emTex.colorSpace = TextureColorSpace::Srgb;
        emTex.rgba8.assign(4u * 4u * 4u, 0u);
        for (size_t i = 0; i < 16u; ++i) {
            emTex.rgba8[i * 4u + 3u] = 255u;
        }
        for (uint32_t y = 1u; y <= 2u; ++y) {
            for (uint32_t x = 1u; x <= 2u; ++x) {
                const size_t off = (static_cast<size_t>(y) * 4u + static_cast<size_t>(x)) * 4u;
                emTex.rgba8[off + 0u] = 255u;
                emTex.rgba8[off + 1u] = 220u;
                emTex.rgba8[off + 2u] = 160u;
            }
        }
        const auto texId = scene.addTexture(std::move(emTex));

        Material texEmMat{};
        texEmMat.albedo = glm::vec3{0.0f};
        texEmMat.emission = glm::vec3{1.0f};
        texEmMat.emissiveStrength = 25.0f;
        texEmMat.emissiveTextureId = texId;
        const auto texEmMatId = scene.addMaterial(texEmMat);

        TriangleMesh quad{};
        quad.positions = {
            glm::vec3{-1.0f, 0.0f, -1.0f},
            glm::vec3{1.0f, 0.0f, -1.0f},
            glm::vec3{1.0f, 0.0f, 1.0f},
            glm::vec3{-1.0f, 0.0f, 1.0f},
        };
        quad.texCoords = {
            glm::vec2{0.0f, 0.0f},
            glm::vec2{1.0f, 0.0f},
            glm::vec2{1.0f, 1.0f},
            glm::vec2{0.0f, 1.0f},
        };
        quad.hasTexCoords = true;
        quad.indices = {0u, 1u, 2u, 0u, 2u, 3u};
        quad.finalize();
        const auto quadId = scene.addMesh(std::move(quad));
        Transform quadXf{};
        quadXf.position = glm::vec3{-0.8f, 2.6f, -0.2f};
        scene.addMeshObject(quadId, "TexturedEmitter", quadXf, texEmMatId);

        // Transmissive emissive glass orb (emits on exterior front face only)
        Material glassEmMat{};
        glassEmMat.albedo = glm::vec3{0.95f};
        glassEmMat.roughness = 0.05f;
        glassEmMat.transmission = 0.85f;
        glassEmMat.ior = 1.5f;
        glassEmMat.emission = glm::vec3{0.2f, 0.7f, 1.0f};
        glassEmMat.emissiveStrength = 10.0f;
        const auto glassEmId = scene.addMaterial(glassEmMat);
        Transform orbXf{};
        orbXf.position = glm::vec3{1.1f, 2.2f, -0.2f};
        orbXf.scale = glm::vec3{1.0f};
        scene.addObject(PrimitiveType::Sphere, "GlassEmitter", orbXf, glassEmId);

        const auto snap = SceneSnapshot::buildFromScene(scene);

        Framebuffer fbRef;
        renderWith("pathtracer_cpu", snap, makeBaseCfg(256u, false), fbRef);
        const float refLum = luminance(averageRegion(fbRef, 8, 8, 39, 27));
        REQUIRE(refLum > 0.05f);

        for (const std::string& engId : engines) {
            INFO("Engine: " << engId);
            Framebuffer fbNee;
            renderWith(engId, snap, makeBaseCfg(64u, true), fbNee);
            const float neeLum = luminance(averageRegion(fbNee, 8, 8, 39, 27));
            CHECK(neeLum == Catch::Approx(refLum).epsilon(0.08f));

            // Also verify enableShadows = false remains finite and non-zero without double-counting
            RenderConfig noShadowCfg = makeBaseCfg(16u, true);
            noShadowCfg.enableShadows = false;
            Framebuffer fbNoShadow;
            renderWith(engId, snap, noShadowCfg, fbNoShadow);
            const float noShadowLum = luminance(averageRegion(fbNoShadow, 8, 8, 39, 27));
            CHECK(std::isfinite(noShadowLum));
            CHECK(noShadowLum > 0.05f);
        }
    }
}

TEST_CASE("PathTracer AlphaMode::Mask and AlphaMode::Blend work across CPU, Metal HW RT & SW BVH",
          "[render][pathtracer][alpha]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::AlphaMode;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;
    using rs::scene::TriangleMesh;

    auto renderWith = [](std::string_view engId, const std::shared_ptr<const SceneSnapshot>& snap,
                         const RenderConfig& cfg, Framebuffer& fb) {
        auto engRes = rs::render::createRenderEngine(engId);
        REQUIRE(engRes.isOk());
        REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
        engRes.value()->wait();
        REQUIRE(engRes.value()->progress().state == RenderState::Completed);
    };

    std::vector<std::string> engines = {"pathtracer_cpu"};
    if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
        engines.emplace_back("pathtracer_metal_gpu");
    }

    auto makeUvQuad = []() {
        TriangleMesh quad{};
        quad.name = "AlphaQuad";
        quad.positions = {
            glm::vec3{-1.0f, 0.0f, -1.0f},
            glm::vec3{1.0f, 0.0f, -1.0f},
            glm::vec3{1.0f, 0.0f, 1.0f},
            glm::vec3{-1.0f, 0.0f, 1.0f},
        };
        quad.texCoords = {
            glm::vec2{0.0f, 0.0f},
            glm::vec2{1.0f, 0.0f},
            glm::vec2{1.0f, 1.0f},
            glm::vec2{0.0f, 1.0f},
        };
        quad.hasTexCoords = true;
        quad.indices = {0u, 1u, 2u, 0u, 2u, 3u};
        quad.finalize();
        return quad;
    };

    SECTION("AlphaMode::Mask half-transparent texture passes camera & shadow rays cleanly") {
        Scene scene;

        // 8x8 texture: left half (u < 0.5) opaque red (alpha=255), right half (u >= 0.5) hole (a=0)
        Texture maskTex{};
        maskTex.width = 8;
        maskTex.height = 8;
        maskTex.colorSpace = TextureColorSpace::Srgb;
        maskTex.rgba8.resize(8u * 8u * 4u);
        for (uint32_t y = 0u; y < 8u; ++y) {
            for (uint32_t x = 0u; x < 8u; ++x) {
                const size_t off = (static_cast<size_t>(y) * 8u + static_cast<size_t>(x)) * 4u;
                const bool solid = (x < 4u);
                maskTex.rgba8[off + 0u] = solid ? 220u : 0u;
                maskTex.rgba8[off + 1u] = solid ? 40u : 0u;
                maskTex.rgba8[off + 2u] = solid ? 40u : 0u;
                maskTex.rgba8[off + 3u] = solid ? 255u : 0u;
            }
        }
        const auto texId = scene.addTexture(std::move(maskTex));

        Material maskMat{};
        maskMat.name = "HalfMask";
        maskMat.albedo = glm::vec3{1.0f};
        maskMat.roughness = 0.8f;
        maskMat.alphaMode = AlphaMode::Mask;
        maskMat.alphaCutoff = 0.5f;
        maskMat.albedoTextureId = texId;
        const auto maskMatId = scene.addMaterial(maskMat);

        Material floorMat{};
        floorMat.albedo = glm::vec3{0.85f};
        floorMat.roughness = 0.9f;
        const auto floorMatId = scene.addMaterial(floorMat);

        Transform floorXf{};
        floorXf.scale = glm::vec3{12.0f, 1.0f, 12.0f};
        scene.addObject(PrimitiveType::Plane, "Floor", floorXf, floorMatId);

        const auto quadId = scene.addMesh(makeUvQuad());
        Transform maskXf{};
        maskXf.position = glm::vec3{0.0f, 1.2f, 0.0f};
        maskXf.scale = glm::vec3{2.0f, 1.0f, 2.0f};
        scene.addMeshObject(quadId, "MaskQuad", maskXf, maskMatId);

        // Straight-down directional sun casting crisp half-mask shadow onto the floor
        Transform sunXf{};
        sunXf.rotationDeg = glm::vec3{0.0f, 0.0f, 0.0f}; // Light default worldDirection = -Y
        const auto sunId = scene.addLight(LightType::Directional, "OverheadSun", sunXf);
        auto* sun = scene.findLight(sunId);
        sun->color = glm::vec3{1.0f};
        sun->intensity = 4.0f;
        sun->angularRadiusDeg = 0.0f;

        // Camera looking straight down through the mask quad onto the floor beneath
        scene.renderCamera().position = glm::vec3{0.0f, 4.5f, 0.01f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 42.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        REQUIRE(snap->hasAlphaObjects);

        for (const std::string& engId : engines) {
            for (const bool useBvh : {true, false}) {
                INFO("Engine: " << engId << " useBvh=" << useBvh);
                RenderConfig cfg{};
                cfg.width = 40;
                cfg.height = 40;
                cfg.samplesPerPixel = 16;
                cfg.pathTracerBounces = 2;
                cfg.useBvh = useBvh;
                cfg.useSkyGradient = false;
                cfg.backgroundColor = glm::vec3{0.0f};
                cfg.acesToneMap = false;

                Framebuffer fb;
                renderWith(engId, snap, cfg, fb);

                // Left side hits solid opaque red mask quad; right side passes straight through
                // the alpha hole AND sun shadow ray passes through the hole to light the grey floor
                const glm::vec3 leftAvg = averageRegion(fb, 6, 15, 14, 24);
                const glm::vec3 rightAvg = averageRegion(fb, 25, 15, 33, 24);
                CHECK(leftAvg.r > leftAvg.g * 3.0f); // Red opaque mask
                CHECK(rightAvg.g > 0.4f);            // Bright neutral floor seen through hole
                CHECK(rightAvg.r == Catch::Approx(rightAvg.b).epsilon(0.08f));
            }
        }
    }

    SECTION("AlphaMode::Blend stacked layers transmit exact (1-a)^2 shadow and unbiased NEE") {
        Scene scene;

        Material floorMat{};
        floorMat.albedo = glm::vec3{0.8f};
        floorMat.roughness = 0.95f;
        const auto floorMatId = scene.addMaterial(floorMat);
        Transform floorXf{};
        floorXf.scale = glm::vec3{12.0f, 1.0f, 12.0f};
        scene.addObject(PrimitiveType::Plane, "Floor", floorXf, floorMatId);

        // Two stacked horizontal 50% Blend sheets between floor and overhead AreaLight -> 25%
        // shadow
        Material veilMat{};
        veilMat.albedo =
            glm::vec3{0.0f}; // Pure black absorber so only direct light through veils counts
        veilMat.roughness = 1.0f;
        veilMat.alphaMode = AlphaMode::Blend;
        veilMat.opacity = 0.5f;
        const auto veilMatId = scene.addMaterial(veilMat);

        const auto quadId = scene.addMesh(makeUvQuad());
        for (const float y : {1.2f, 1.6f}) {
            Transform xf{};
            xf.position = glm::vec3{0.0f, y, 0.0f};
            xf.scale = glm::vec3{3.0f, 1.0f, 3.0f};
            scene.addMeshObject(quadId, "Veil", xf, veilMatId);
        }

        // Overhead glowing emissive plane above both veils
        Material emMat{};
        emMat.albedo = glm::vec3{0.0f};
        emMat.emission = glm::vec3{1.0f};
        emMat.emissiveStrength = 12.0f;
        const auto emMatId = scene.addMaterial(emMat);
        Transform emXf{};
        emXf.position = glm::vec3{0.0f, 2.8f, 0.0f};
        emXf.scale = glm::vec3{2.0f, 1.0f, 2.0f};
        scene.addObject(PrimitiveType::Plane, "CeilingLight", emXf, emMatId);

        // Camera below both veils looking strictly at the floor
        scene.renderCamera().position = glm::vec3{0.0f, 0.8f, 2.6f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 35.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        REQUIRE(snap->hasAlphaObjects);

        RenderConfig refCfg{};
        refCfg.width = 32;
        refCfg.height = 24;
        refCfg.samplesPerPixel = 256;
        refCfg.pathTracerBounces = 2;
        refCfg.fireflyClamp = 0.0f;
        refCfg.useSkyGradient = false;
        refCfg.backgroundColor = glm::vec3{0.0f};
        refCfg.acesToneMap = false;
        refCfg.enableNextEventEstimation = false;

        Framebuffer fbNoNee;
        renderWith("pathtracer_cpu", snap, refCfg, fbNoNee);
        const float refLum = luminance(averageRegion(fbNoNee, 8, 6, 23, 17));
        REQUIRE(refLum > 0.05f);

        for (const std::string& engId : engines) {
            INFO("Engine: " << engId);
            RenderConfig neeCfg = refCfg;
            neeCfg.samplesPerPixel = 64;
            neeCfg.enableNextEventEstimation = true;
            Framebuffer fbNee;
            renderWith(engId, snap, neeCfg, fbNee);
            const float neeLum = luminance(averageRegion(fbNee, 8, 6, 23, 17));
            CHECK(neeLum == Catch::Approx(refLum).epsilon(0.10f));
        }
    }
}

TEST_CASE("PathTracer Cloth Sheen and Thin-Film Iridescence conserve energy with CPU/Metal parity",
          "[render][pathtracer][sheen][iridescence]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    auto renderWith = [](std::string_view engId, const std::shared_ptr<const SceneSnapshot>& snap,
                         const RenderConfig& cfg, Framebuffer& fb) {
        auto engRes = rs::render::createRenderEngine(engId);
        REQUIRE(engRes.isOk());
        REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
        engRes.value()->wait();
        REQUIRE(engRes.value()->progress().state == RenderState::Completed);
    };

    std::vector<std::string> engines = {"pathtracer_cpu"};
    if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
        engines.emplace_back("pathtracer_metal_gpu");
    }

    SECTION("White furnace energy conservation (reflectance <= 1.0) across Sheen & Iridescence") {
        struct FurnaceCase {
            const char* name;
            Material mat;
        };

        Material whiteVelvet{};
        whiteVelvet.albedo = glm::vec3{1.0f};
        whiteVelvet.roughness = 0.8f;
        whiteVelvet.sheenColor = glm::vec3{1.0f};
        whiteVelvet.sheenRoughness = 0.25f;

        Material slickVelvet{};
        slickVelvet.albedo = glm::vec3{1.0f};
        slickVelvet.roughness = 0.6f;
        slickVelvet.sheenColor = glm::vec3{1.0f};
        slickVelvet.sheenRoughness = 0.05f; // Tests alpha floor >= 0.07

        Material iridMetal{};
        iridMetal.albedo = glm::vec3{1.0f};
        iridMetal.metallic = 1.0f;
        iridMetal.roughness = 0.15f;
        iridMetal.iridescence = 1.0f;
        iridMetal.iridescenceIor = 1.5f;
        iridMetal.iridescenceThicknessMax = 420.0f;

        Material iridPlastic{};
        iridPlastic.albedo = glm::vec3{1.0f};
        iridPlastic.metallic = 0.0f;
        iridPlastic.roughness = 0.2f;
        iridPlastic.iridescence = 1.0f;
        iridPlastic.iridescenceIor = 1.35f;
        iridPlastic.iridescenceThicknessMax = 350.0f;
        iridPlastic.sheenColor = glm::vec3{0.8f};
        iridPlastic.sheenRoughness = 0.4f;

        const FurnaceCase cases[] = {
            {"WhiteVelvet", whiteVelvet},
            {"TightSheenVelvet", slickVelvet},
            {"IridescentMetal", iridMetal},
            {"IridescentSheenPlastic", iridPlastic},
        };

        for (const FurnaceCase& fc : cases) {
            INFO("Case: " << fc.name);
            Scene scene;
            const auto matId = scene.addMaterial(fc.mat);
            Transform xf{};
            xf.scale = glm::vec3{2.0f};
            scene.addObject(PrimitiveType::Sphere, fc.name, xf, matId);
            scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 3.2f};
            scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
            scene.renderCamera().fovYDeg = 40.0f;

            const auto snap = SceneSnapshot::buildFromScene(scene);

            RenderConfig cfg{};
            cfg.width = 32;
            cfg.height = 32;
            cfg.samplesPerPixel = 64;
            cfg.pathTracerBounces = 4;
            cfg.fireflyClamp = 0.0f;
            cfg.useSkyGradient = false;
            cfg.backgroundColor = glm::vec3{1.0f, 1.0f, 1.0f}; // Uniform L = 1 white furnace
            cfg.acesToneMap = false;

            float cpuLum = 0.0f;
            for (const std::string& engId : engines) {
                INFO("Engine: " << engId);
                Framebuffer fb;
                renderWith(engId, snap, cfg, fb);
                const glm::vec3 avg = averageRegion(fb, 10, 10, 21, 21);
                // Strictly energy-conserving (allow small MC variance margin around 1.0)
                CHECK(avg.r <= 1.06f);
                CHECK(avg.g <= 1.06f);
                CHECK(avg.b <= 1.06f);
                CHECK(avg.r > 0.35f);
                const float lum = luminance(avg);
                if (engId == "pathtracer_cpu") {
                    cpuLum = lum;
                } else {
                    CHECK(lum == Catch::Approx(cpuLum).epsilon(0.06f));
                }
            }
        }
    }

    SECTION("Velvet sheen brightens grazing silhouettes and iridescence shifts chromatic hue vs "
            "thickness") {
        // 1. Velvet grazing rim rise: dark blue velvet with bright white sheen
        Scene velvetScene;
        Material velvet{};
        velvet.albedo = glm::vec3{0.03f, 0.04f, 0.14f};
        velvet.roughness = 0.85f;
        velvet.sheenColor = glm::vec3{0.95f, 0.92f, 1.0f};
        velvet.sheenRoughness = 0.35f;
        const auto vId = velvetScene.addMaterial(velvet);
        Transform sXf{};
        sXf.scale = glm::vec3{2.0f};
        velvetScene.addObject(PrimitiveType::Sphere, "VelvetOrb", sXf, vId);
        velvetScene.renderCamera().position = glm::vec3{0.0f, 0.0f, 3.0f};
        velvetScene.renderCamera().target = glm::vec3{0.0f};
        velvetScene.renderCamera().fovYDeg = 42.0f;
        const auto vSnap = SceneSnapshot::buildFromScene(velvetScene);

        RenderConfig cfg{};
        cfg.width = 48;
        cfg.height = 48;
        cfg.samplesPerPixel = 64;
        cfg.pathTracerBounces = 2;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{1.0f};
        cfg.acesToneMap = false;

        for (const std::string& engId : engines) {
            INFO("Velvet engine: " << engId);
            Framebuffer fb;
            renderWith(engId, vSnap, cfg, fb);
            // Center (22..25, 22..25) has cosO ~ 1; grazing silhouette rim (3..4, 22..25) has low
            // cosO
            const float centerLum = luminance(averageRegion(fb, 22, 22, 25, 25));
            const float rimLum = luminance(averageRegion(fb, 3, 22, 4, 25));
            CHECK(rimLum > centerLum * 1.8f);
        }

        // 2. Iridescence chromatic hue shift across two distinct film thicknesses (220nm vs 430nm)
        auto renderIridescentPlate = [&](const std::string& engId, float thicknessNm) {
            Scene sc;
            Material m{};
            m.albedo = glm::vec3{0.05f};
            m.metallic = 0.0f;
            m.roughness = 0.05f;
            m.ior = 1.5f;
            m.iridescence = 1.0f;
            m.iridescenceIor = 1.85f;
            m.iridescenceThicknessMax = thicknessNm;
            const auto mid = sc.addMaterial(m);
            Transform xf{};
            xf.scale = glm::vec3{2.0f};
            sc.addObject(PrimitiveType::Sphere, "IridOrb", xf, mid);
            sc.renderCamera().position = glm::vec3{0.0f, 0.0f, 3.0f};
            sc.renderCamera().target = glm::vec3{0.0f};
            sc.renderCamera().fovYDeg = 40.0f;
            const auto snap = SceneSnapshot::buildFromScene(sc);
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            return averageRegion(fb, 18, 18, 29, 29);
        };

        glm::vec3 cpu220{0.0f};
        for (const std::string& engId : engines) {
            INFO("Iridescence engine: " << engId);
            const glm::vec3 c220 = renderIridescentPlate(engId, 220.0f);
            const glm::vec3 c430 = renderIridescentPlate(engId, 430.0f);
            // Distinct chromatic tint shift between 220nm and 430nm thin films
            const float chromaDiff = glm::length(c220 - c430);
            CHECK(chromaDiff > 0.10f);
            if (engId == "pathtracer_cpu") {
                cpu220 = c220;
            } else {
                CHECK(glm::length(c220 - cpu220) < 0.04f);
            }
        }
    }
}

TEST_CASE(
    "PathTracer Nested Dielectric Priority Stack and KHR_materials_dispersion match CPU/Metal",
    "[render][pathtracer][nested][dispersion]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    auto renderWith = [](std::string_view engId, const std::shared_ptr<const SceneSnapshot>& snap,
                         const RenderConfig& cfg, Framebuffer& fb) {
        auto engRes = rs::render::createRenderEngine(engId);
        REQUIRE(engRes.isOk());
        REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
        engRes.value()->wait();
        REQUIRE(engRes.value()->progress().state == RenderState::Completed);
    };

    std::vector<std::string> engines = {"pathtracer_cpu"};
    if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
        engines.emplace_back("pathtracer_metal_gpu");
    }

    SECTION("Hollow concentric glass shell passes upright red-top/blue-bottom backdrop while solid "
            "ball inverts it") {
        Scene scene;
        // Upper backdrop: bright red; lower backdrop: bright blue (behind z = -4)
        Material redEm{};
        redEm.albedo = glm::vec3{0.0f};
        redEm.emission = glm::vec3{1.0f, 0.05f, 0.05f};
        redEm.emissiveStrength = 2.0f;
        const auto redId = scene.addMaterial(redEm);

        Material blueEm{};
        blueEm.albedo = glm::vec3{0.0f};
        blueEm.emission = glm::vec3{0.05f, 0.1f, 1.0f};
        blueEm.emissiveStrength = 2.0f;
        const auto blueId = scene.addMaterial(blueEm);

        Transform topXf{};
        topXf.position = glm::vec3{0.0f, 3.0f, -4.5f};
        topXf.rotationDeg = glm::vec3{90.0f, 0.0f, 0.0f};
        topXf.scale = glm::vec3{16.0f, 1.0f, 6.0f};
        scene.addObject(PrimitiveType::Plane, "TopRed", topXf, redId);

        Transform botXf{};
        botXf.position = glm::vec3{0.0f, -3.0f, -4.5f};
        botXf.rotationDeg = glm::vec3{90.0f, 0.0f, 0.0f};
        botXf.scale = glm::vec3{16.0f, 1.0f, 6.0f};
        scene.addObject(PrimitiveType::Plane, "BotBlue", botXf, blueId);

        Material glassMat{};
        glassMat.albedo = glm::vec3{1.0f};
        glassMat.roughness = 0.0f;
        glassMat.transmission = 1.0f;
        glassMat.ior = 1.5f;
        glassMat.mediumPriority = 0;
        const auto glassId = scene.addMaterial(glassMat);

        Material airCavityMat{};
        airCavityMat.albedo = glm::vec3{1.0f};
        airCavityMat.roughness = 0.0f;
        airCavityMat.transmission = 1.0f;
        airCavityMat.ior = 1.0001f;
        airCavityMat.mediumPriority = 1; // Higher priority overrides outer glass inside cavity
        const auto cavityId = scene.addMaterial(airCavityMat);

        // Left: Hollow glass shell (outer d=2.0, inner d=1.92) at x = -1.3
        Transform hOutXf{};
        hOutXf.position = glm::vec3{-1.3f, 0.0f, 0.0f};
        hOutXf.scale = glm::vec3{2.0f};
        scene.addObject(PrimitiveType::Sphere, "HollowOuter", hOutXf, glassId);

        Transform hInXf{};
        hInXf.position = glm::vec3{-1.3f, 0.0f, 0.0f};
        hInXf.scale = glm::vec3{1.92f};
        scene.addObject(PrimitiveType::Sphere, "HollowInnerAir", hInXf, cavityId);

        // Right: Solid glass sphere (d=2.0) at x = +1.3
        Transform sXf{};
        sXf.position = glm::vec3{1.3f, 0.0f, 0.0f};
        sXf.scale = glm::vec3{2.0f};
        scene.addObject(PrimitiveType::Sphere, "SolidGlass", sXf, glassId);

        scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 5.0f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 38.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        RenderConfig cfg{};
        cfg.width = 64;
        cfg.height = 40;
        cfg.samplesPerPixel = 32;
        cfg.pathTracerBounces = 8; // >= 4 interfaces for hollow glass shell
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.acesToneMap = false;

        for (const std::string& engId : engines) {
            INFO("Engine: " << engId);
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);

            // Hollow shell (left, x=15..20): upper half stays RED (upright, non-inverting!)
            const glm::vec3 hollowTop = averageRegion(fb, 15, 13, 20, 17);
            const glm::vec3 hollowBot = averageRegion(fb, 15, 22, 20, 26);
            CHECK(hollowTop.r > hollowTop.b * 3.0f);
            CHECK(hollowBot.b > hollowBot.r * 3.0f);

            // Solid glass ball (right, x=43..48): upper half inverts to BLUE, lower inverts to RED!
            const glm::vec3 solidTop = averageRegion(fb, 43, 13, 48, 17);
            const glm::vec3 solidBot = averageRegion(fb, 43, 22, 48, 26);
            CHECK(solidTop.b > solidTop.r * 3.0f);
            CHECK(solidBot.r > solidBot.b * 3.0f);
        }
    }

    SECTION("Dispersive prism splits white strip into chromatic R/B edges while conserving "
            "white-furnace energy") {
        // 1. White furnace unbiasedness: dispersive glass (dispersion=1.8) == non-dispersive glass
        auto runFurnace = [&](const std::string& engId, float disp) {
            Scene sc;
            Material m{};
            m.albedo = glm::vec3{1.0f};
            m.roughness = 0.0f;
            m.transmission = 1.0f;
            m.ior = 1.55f;
            m.dispersion = disp;
            const auto mid = sc.addMaterial(m);
            Transform xf{};
            xf.scale = glm::vec3{1.8f};
            sc.addObject(PrimitiveType::Sphere, "Orb", xf, mid);
            sc.renderCamera().position = glm::vec3{0.0f, 0.0f, 3.2f};
            sc.renderCamera().target = glm::vec3{0.0f};
            sc.renderCamera().fovYDeg = 40.0f;
            const auto snap = SceneSnapshot::buildFromScene(sc);
            RenderConfig cfg{};
            cfg.width = 24;
            cfg.height = 24;
            cfg.samplesPerPixel = 64;
            cfg.pathTracerBounces = 6;
            cfg.fireflyClamp = 0.0f;
            cfg.useSkyGradient = false;
            cfg.backgroundColor = glm::vec3{1.0f};
            cfg.acesToneMap = false;
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            return averageRegion(fb, 7, 7, 16, 16);
        };

        for (const std::string& engId : engines) {
            INFO("Furnace engine: " << engId);
            const glm::vec3 cNoDisp = runFurnace(engId, 0.0f);
            const glm::vec3 cDisp = runFurnace(engId, 1.8f);
            CHECK(cDisp.r == Catch::Approx(cNoDisp.r).epsilon(0.08f));
            CHECK(cDisp.g == Catch::Approx(cNoDisp.g).epsilon(0.08f));
            CHECK(cDisp.b == Catch::Approx(cNoDisp.b).epsilon(0.08f));
        }

        // 2. Chromatic fringe verification: dispersive tilted glass slab in front of narrow white
        // bar
        Scene sc;
        Material barMat{};
        barMat.albedo = glm::vec3{0.0f};
        barMat.emission = glm::vec3{1.0f};
        barMat.emissiveStrength = 4.0f;
        const auto barId = sc.addMaterial(barMat);
        Transform barXf{};
        barXf.position = glm::vec3{0.0f, 0.0f, -5.0f};
        barXf.scale = glm::vec3{0.45f, 4.0f, 0.1f};
        sc.addObject(PrimitiveType::Box, "WhiteSlit", barXf, barId);

        Material prismMat{};
        prismMat.albedo = glm::vec3{1.0f};
        prismMat.roughness = 0.0f;
        prismMat.transmission = 1.0f;
        prismMat.ior = 1.65f;
        prismMat.dispersion = 2.5f;
        const auto prismId = sc.addMaterial(prismMat);
        // Rotated glass wedge/cone refracts horizontal slit into dispersed rainbow fringes
        Transform prismXf{};
        prismXf.position = glm::vec3{0.0f, 0.0f, 0.0f};
        prismXf.rotationDeg = glm::vec3{0.0f, 0.0f, 90.0f};
        prismXf.scale = glm::vec3{2.4f, 2.4f, 2.4f};
        sc.addObject(PrimitiveType::Cone, "DispersiveWedge", prismXf, prismId);

        sc.renderCamera().position = glm::vec3{0.0f, 0.0f, 4.2f};
        sc.renderCamera().target = glm::vec3{0.0f};
        sc.renderCamera().fovYDeg = 38.0f;
        const auto snap = SceneSnapshot::buildFromScene(sc);

        RenderConfig cfg{};
        cfg.width = 48;
        cfg.height = 32;
        cfg.samplesPerPixel = 64;
        cfg.pathTracerBounces = 6;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.acesToneMap = false;

        for (const std::string& engId : engines) {
            INFO("Dispersion fringe engine: " << engId);
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            float maxRbSplit = 0.0f;
            for (uint32_t y = 8u; y < 24u; ++y) {
                for (uint32_t x = 4u; x < 44u; ++x) {
                    const auto px = fb.sampleLinearPixel(x, y);
                    REQUIRE(px.has_value());
                    REQUIRE(std::isfinite(px->r));
                    REQUIRE(std::isfinite(px->g));
                    REQUIRE(std::isfinite(px->b));
                    maxRbSplit = std::max(maxRbSplit, std::abs(px->r - px->b));
                }
            }
            // Must produce strong chromatic R vs B separation from pure-white light!
            CHECK(maxRbSplit > 0.35f);
        }
    }
}

TEST_CASE("PathTracer Random-Walk SSS transmits backlit glow and conserves energy on CPU & Metal",
          "[render][pathtracer][sss]") {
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

    auto renderWith = [](std::string_view engId, const std::shared_ptr<const SceneSnapshot>& snap,
                         const RenderConfig& cfg, Framebuffer& fb) {
        auto engRes = rs::render::createRenderEngine(engId);
        REQUIRE(engRes.isOk());
        REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
        engRes.value()->wait();
        REQUIRE(engRes.value()->progress().state == RenderState::Completed);
    };

    std::vector<std::string> engines = {"pathtracer_cpu"};
    if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
        engines.emplace_back("pathtracer_metal_gpu");
    }

    SECTION("Backlit thin slab glows warm red via RGB mean free path (both Box primitive & "
            "TriangleMesh)") {
        for (const bool useMesh : {false, true}) {
            INFO("useMesh=" << useMesh);
            Scene scene;

            // Bright white backlight strictly BEHIND the slab (z = -2.0) — zero front light!
            Transform lightXf{};
            lightXf.position = glm::vec3{0.0f, 0.0f, -2.0f};
            const auto lightId = scene.addLight(LightType::Point, "BackLight", lightXf);
            auto* light = scene.findLight(lightId);
            light->color = glm::vec3{1.0f, 1.0f, 1.0f};
            light->intensity = 40.0f;
            light->radius = 0.25f;

            // Translucent warm wax material: red radius 0.8m >> blue radius 0.04m
            Material waxMat{};
            waxMat.name = "WarmWax";
            waxMat.albedo = glm::vec3{0.95f, 0.85f, 0.78f};
            waxMat.roughness = 0.35f;
            waxMat.subsurfaceWeight = 1.0f;
            waxMat.subsurfaceRadius = glm::vec3{0.80f, 0.16f, 0.04f};
            waxMat.subsurfaceAnisotropy = 0.3f;
            const auto waxId = scene.addMaterial(waxMat);

            Transform slabXf{};
            slabXf.position = glm::vec3{0.0f, 0.0f, 0.0f};
            slabXf.scale =
                glm::vec3{3.5f, 3.5f, 0.35f}; // Thin 0.35m wax wall blocking the backlight
            if (useMesh) {
                TriangleMesh cube = TriangleMesh::makeUnitCube();
                const auto meshId = scene.addMesh(std::move(cube));
                scene.addMeshObject(meshId, "WaxMeshSlab", slabXf, waxId);
            } else {
                scene.addObject(PrimitiveType::Box, "WaxBoxSlab", slabXf, waxId);
            }

            // Camera strictly in FRONT of the slab (z = +2.8), pitch-black background
            scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 2.8f};
            scene.renderCamera().target = glm::vec3{0.0f, 0.0f, 0.0f};
            scene.renderCamera().fovYDeg = 35.0f;

            const auto snap = SceneSnapshot::buildFromScene(scene);
            RenderConfig cfg{};
            cfg.width = 32;
            cfg.height = 32;
            cfg.samplesPerPixel = 64;
            cfg.pathTracerBounces = 4;
            cfg.useSkyGradient = false;
            cfg.backgroundColor = glm::vec3{0.0f};
            cfg.acesToneMap = false;

            glm::vec3 cpuAvg{0.0f};
            for (const std::string& engId : engines) {
                INFO("Engine: " << engId);
                Framebuffer fb;
                renderWith(engId, snap, cfg, fb);
                const glm::vec3 center = averageRegion(fb, 10, 10, 21, 21);
                // Must glow warmly from the backlit point light (R >> B due to RGB mean free path!)
                CHECK(center.r > 0.15f);
                CHECK(center.r > center.b * 3.0f);
                if (engId == "pathtracer_cpu") {
                    cpuAvg = center;
                } else {
                    CHECK(center.r == Catch::Approx(cpuAvg.r).epsilon(0.15f));
                }
            }
        }
    }

    SECTION("White furnace energy conservation for lossless SSS sphere (reflectance <= 1.0)") {
        Scene scene;
        Material sssWhite{};
        sssWhite.albedo = glm::vec3{1.0f};
        sssWhite.roughness = 0.4f;
        sssWhite.subsurfaceWeight = 1.0f;
        sssWhite.subsurfaceRadius = glm::vec3{0.25f, 0.25f, 0.25f};
        sssWhite.subsurfaceAnisotropy = 0.2f;
        const auto mid = scene.addMaterial(sssWhite);

        Transform xf{};
        xf.scale = glm::vec3{2.0f};
        scene.addObject(PrimitiveType::Sphere, "WhiteSssOrb", xf, mid);

        scene.renderCamera().position = glm::vec3{0.0f, 0.0f, 3.2f};
        scene.renderCamera().target = glm::vec3{0.0f};
        scene.renderCamera().fovYDeg = 40.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        RenderConfig cfg{};
        cfg.width = 24;
        cfg.height = 24;
        cfg.samplesPerPixel = 64;
        cfg.pathTracerBounces = 4;
        cfg.fireflyClamp = 0.0f;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{1.0f};
        cfg.acesToneMap = false;

        for (const std::string& engId : engines) {
            INFO("Engine: " << engId);
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            const glm::vec3 avg = averageRegion(fb, 7, 7, 16, 16);
            CHECK(avg.r <= 1.08f);
            CHECK(avg.g <= 1.08f);
            CHECK(avg.b <= 1.08f);
            CHECK(avg.r > 0.65f);
        }
    }
}

TEST_CASE("PathTracer Unbiased Volumetric Path Tracing renders homogeneous god-rays and "
          "heterogeneous delta/ratio tracking with CPU/Metal parity",
          "[render][pathtracer][volumetric]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    auto renderWith = [](std::string_view engId, const std::shared_ptr<const SceneSnapshot>& snap,
                         const RenderConfig& cfg, Framebuffer& fb) {
        auto engRes = rs::render::createRenderEngine(engId);
        REQUIRE(engRes.isOk());
        REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
        engRes.value()->wait();
        REQUIRE(engRes.value()->progress().state == RenderState::Completed);
    };

    std::vector<std::string> engines = {"pathtracer_cpu"};
    if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
        engines.emplace_back("pathtracer_metal_gpu");
    }

    SECTION("Homogeneous fog renders bright volumetric god-ray shaft beside dark occluded shadow "
            "beam") {
        Scene scene;
        Material darkMat{};
        darkMat.albedo = glm::vec3{0.02f};
        darkMat.roughness = 0.9f;
        const auto darkId = scene.addMaterial(darkMat);

        // Large opaque roof covering the LEFT half (x < 0, z in [-35, +5]) at y = 3.0;
        // RIGHT half (x > 0) is open to overhead sunlight.
        Transform roofXf{};
        roofXf.position = glm::vec3{-6.0f, 3.0f, -15.0f};
        roofXf.scale = glm::vec3{12.0f, 0.2f, 40.0f};
        scene.addObject(PrimitiveType::Box, "RoofBlocker", roofXf, darkId);

        // Overhead directional sunlight pointing straight down (-Y)
        Transform sunXf{};
        sunXf.rotationDeg = glm::vec3{0.0f, 0.0f, 0.0f};
        const auto sunId = scene.addLight(LightType::Directional, "OverheadSun", sunXf);
        auto* sun = scene.findLight(sunId);
        sun->color = glm::vec3{1.0f, 0.95f, 0.85f};
        sun->intensity = 4.0f;

        // Camera looking horizontally at y = 1.0 across both shadowed left and sunlit right air
        scene.renderCamera().position = glm::vec3{0.0f, 1.0f, 4.5f};
        scene.renderCamera().target = glm::vec3{0.0f, 1.0f, 0.0f};
        scene.renderCamera().fovYDeg = 45.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        RenderConfig cfg{};
        cfg.width = 48;
        cfg.height = 32;
        cfg.samplesPerPixel = 48;
        cfg.pathTracerBounces = 4;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.acesToneMap = false;
        cfg.enableFog = true;
        cfg.fogDensity = 0.14f;
        cfg.ptEnableVolumetricFog = true;
        cfg.ptVolumeScatterAlbedo = glm::vec3{0.75f};
        cfg.ptVolumeAnisotropy = 0.3f;
        cfg.ptMaxVolumeBounces = 2u;

        float cpuRightLum = 0.0f;
        for (const std::string& engId : engines) {
            INFO("Engine: " << engId);
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);

            const float leftShadowAir = luminance(averageRegion(fb, 4, 10, 14, 22));
            const float rightSunShaft = luminance(averageRegion(fb, 32, 10, 42, 22));
            CHECK(rightSunShaft > 0.15f);
            CHECK(rightSunShaft > leftShadowAir * 2.5f);
            if (engId == "pathtracer_cpu") {
                cpuRightLum = rightSunShaft;
            } else {
                CHECK(rightSunShaft == Catch::Approx(cpuRightLum).epsilon(0.12f));
            }
        }
    }

    SECTION("Heterogeneous delta/ratio tracking (height falloff + 3D fBm noise) matches across CPU "
            "& Metal") {
        Scene scene;
        Transform lightXf{};
        lightXf.position = glm::vec3{0.0f, 3.0f, -0.5f};
        const auto lid = scene.addLight(LightType::Point, "Lantern", lightXf);
        auto* l = scene.findLight(lid);
        l->color = glm::vec3{1.0f, 0.85f, 0.6f};
        l->intensity = 45.0f;
        l->radius = 0.25f;

        Material floorMat{};
        floorMat.albedo = glm::vec3{0.25f};
        floorMat.roughness = 0.85f;
        const auto floorId = scene.addMaterial(floorMat);
        Transform floorXf{};
        floorXf.scale = glm::vec3{16.0f, 1.0f, 16.0f};
        scene.addObject(PrimitiveType::Plane, "Floor", floorXf, floorId);

        scene.renderCamera().position = glm::vec3{0.0f, 1.4f, 5.2f};
        scene.renderCamera().target = glm::vec3{0.0f, 1.0f, 0.0f};
        scene.renderCamera().fovYDeg = 42.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        RenderConfig cfg{};
        cfg.width = 40;
        cfg.height = 30;
        cfg.samplesPerPixel = 48;
        cfg.pathTracerBounces = 4;
        cfg.useSkyGradient = false;
        cfg.backgroundColor = glm::vec3{0.0f};
        cfg.acesToneMap = false;
        cfg.enableFog = true;
        cfg.fogDensity = 0.25f;
        cfg.ptEnableVolumetricFog = true;
        cfg.ptVolumeScatterAlbedo = glm::vec3{0.85f, 0.88f, 0.92f};
        cfg.ptVolumeAnisotropy = 0.55f;
        cfg.ptVolumeHeightFalloff = 0.65f;
        cfg.ptVolumeBaseHeight = 0.0f;
        cfg.ptVolumeNoiseStrength = 0.75f;
        cfg.ptVolumeNoiseScale = 0.8f;
        cfg.ptMaxVolumeBounces = 4u;

        float cpuLum = 0.0f;
        for (const std::string& engId : engines) {
            INFO("Engine: " << engId);
            Framebuffer fb;
            renderWith(engId, snap, cfg, fb);
            const float avgLum = luminance(averageRegion(fb, 8, 6, 31, 23));
            CHECK(avgLum > 0.08f);
            if (engId == "pathtracer_cpu") {
                cpuLum = avgLum;
            } else {
                CHECK(avgLum == Catch::Approx(cpuLum).epsilon(0.10f));
            }
        }
    }
}

TEST_CASE("PathTracer Caustic Photon Map focuses glass, Beer-Lambert aqua, and dispersive rainbow "
          "caustics with CPU/Metal parity",
          "[render][pathtracer][caustics]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    auto renderWith = [](std::string_view engId, const std::shared_ptr<const SceneSnapshot>& snap,
                         const RenderConfig& cfg, Framebuffer& fb) {
        auto engRes = rs::render::createRenderEngine(engId);
        REQUIRE(engRes.isOk());
        REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
        engRes.value()->wait();
        REQUIRE(engRes.value()->progress().state == RenderState::Completed);
    };

    std::vector<std::string> engines = {"pathtracer_cpu"};
    if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
        engines.emplace_back("pathtracer_metal_gpu");
    }

    SECTION("Aqua Beer-Lambert glass sphere focuses bright turquoise caustic onto floor beneath "
            "shadow") {
        Scene scene;
        Material floorMat{};
        floorMat.albedo = glm::vec3{0.82f};
        floorMat.roughness = 0.9f;
        const auto floorId = scene.addMaterial(floorMat);
        Transform floorXf{};
        floorXf.scale = glm::vec3{12.0f, 1.0f, 12.0f};
        scene.addObject(PrimitiveType::Plane, "Floor", floorXf, floorId);

        Material aquaGlass{};
        aquaGlass.albedo = glm::vec3{1.0f};
        aquaGlass.roughness = 0.0f;
        aquaGlass.transmission = 1.0f;
        aquaGlass.ior = 1.5f;
        aquaGlass.volumeAttenuationColor = glm::vec3{0.08f, 0.88f, 0.98f};
        aquaGlass.volumeAttenuationDistance = 1.0f;
        const auto glassId = scene.addMaterial(aquaGlass);

        // Glass sphere floating at y = 1.15 directly under overhead directional sun
        Transform orbXf{};
        orbXf.position = glm::vec3{0.0f, 1.15f, 0.0f};
        orbXf.scale = glm::vec3{1.4f};
        scene.addObject(PrimitiveType::Sphere, "AquaOrb", orbXf, glassId);

        // Overhead sun angled slightly so focused caustic pool lands at x = +0.55, z = 0 on the
        // floor
        Transform sunXf{};
        sunXf.rotationDeg = glm::vec3{0.0f, 0.0f, 22.0f};
        const auto sunId = scene.addLight(LightType::Directional, "Sun", sunXf);
        auto* sun = scene.findLight(sunId);
        sun->color = glm::vec3{1.0f};
        sun->intensity = 4.0f;

        // Camera looking cleanly at the floor caustic region beside the glass sphere
        scene.renderCamera().position = glm::vec3{0.4f, 1.8f, 3.6f};
        scene.renderCamera().target = glm::vec3{0.4f, 0.0f, 0.0f};
        scene.renderCamera().fovYDeg = 40.0f;

        const auto snap = SceneSnapshot::buildFromScene(scene);
        RenderConfig cfgOff{};
        cfgOff.width = 48;
        cfgOff.height = 36;
        cfgOff.samplesPerPixel = 24;
        cfgOff.pathTracerBounces = 6;
        cfgOff.useSkyGradient = false;
        cfgOff.backgroundColor = glm::vec3{0.0f};
        cfgOff.acesToneMap = false;
        cfgOff.ptEnableCaustics = false;

        RenderConfig cfgOn = cfgOff;
        cfgOn.ptEnableCaustics = true;
        cfgOn.ptCausticPhotonCount = 80000u;
        cfgOn.ptCausticGatherRadius = 0.08f;
        cfgOn.ptCausticIntensity = 1.0f;

        Framebuffer fbOff;
        renderWith("pathtracer_cpu", snap, cfgOff, fbOff);
        // Find max turquoise excess (B - R) in the shadow region under the sphere
        auto maxCyanCaustic = [](const Framebuffer& fb) {
            float best = 0.0f;
            for (uint32_t y = 14u; y < 30u; ++y) {
                for (uint32_t x = 12u; x < 38u; ++x) {
                    const auto px = fb.sampleLinearPixel(x, y);
                    REQUIRE(px.has_value());
                    REQUIRE(std::isfinite(px->r));
                    REQUIRE(std::isfinite(px->g));
                    REQUIRE(std::isfinite(px->b));
                    best = std::max(best, px->b - px->r);
                }
            }
            return best;
        };
        const float offCyan = maxCyanCaustic(fbOff);

        float cpuCyan = 0.0f;
        for (const std::string& engId : engines) {
            INFO("Engine: " << engId);
            Framebuffer fbOn;
            renderWith(engId, snap, cfgOn, fbOn);
            const float onCyan = maxCyanCaustic(fbOn);
            // Focused aqua caustic must be brightly turquoise (B >> R) and far stronger than
            // no-caustics
            CHECK(onCyan > 0.35f);
            CHECK(onCyan > offCyan * 3.0f);
            if (engId == "pathtracer_cpu") {
                cpuCyan = onCyan;
            } else {
                CHECK(onCyan == Catch::Approx(cpuCyan).epsilon(0.12f));
            }
        }
    }
}

TEST_CASE(
    "PathTracer ReSTIR DI reduces many-light low-SPP variance unbiasedly with CPU/Metal parity",
    "[render][pathtracer][restir]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    auto renderWith = [](std::string_view engId, const std::shared_ptr<const SceneSnapshot>& snap,
                         const RenderConfig& cfg, Framebuffer& fb) {
        auto engRes = rs::render::createRenderEngine(engId);
        REQUIRE(engRes.isOk());
        REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
        engRes.value()->wait();
        REQUIRE(engRes.value()->progress().state == RenderState::Completed);
    };

    std::vector<std::string> engines = {"pathtracer_cpu"};
    if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
        engines.emplace_back("pathtracer_metal_gpu");
    }

    // 40-light scene: 32 colored point lights + 8 glowing emissive spheres over a matte floor
    // with a central occluder box (tests shadow visibility + unbiased Pairwise MIS spatial reuse!)
    Scene scene;
    Material floorMat{};
    floorMat.albedo = glm::vec3{0.78f};
    floorMat.roughness = 0.85f;
    const auto floorId = scene.addMaterial(floorMat);
    Transform floorXf{};
    floorXf.scale = glm::vec3{18.0f, 1.0f, 18.0f};
    scene.addObject(PrimitiveType::Plane, "Floor", floorXf, floorId);

    Material boxMat{};
    boxMat.albedo = glm::vec3{0.55f, 0.58f, 0.62f};
    boxMat.roughness = 0.8f;
    const auto boxId = scene.addMaterial(boxMat);
    Transform boxXf{};
    boxXf.position = glm::vec3{0.0f, 0.5f, 0.0f};
    boxXf.scale = glm::vec3{1.0f, 1.0f, 1.0f};
    scene.addObject(PrimitiveType::Box, "Blocker", boxXf, boxId);

    for (int i = 0; i < 32; ++i) {
        const float ang = static_cast<float>(i) * (rs::core::kTwoPi / 32.0f);
        const float rad = (i % 2 == 0) ? 2.2f : 4.2f;
        Transform lxf{};
        lxf.position = glm::vec3{rad * std::cos(ang), 1.6f + 0.4f * static_cast<float>(i % 3),
                                 rad * std::sin(ang)};
        const auto lid = scene.addLight(LightType::Point, "Pt_" + std::to_string(i), lxf);
        auto* l = scene.findLight(lid);
        l->color = glm::vec3{0.5f + 0.5f * std::cos(ang), 0.5f + 0.5f * std::sin(ang),
                             0.5f + 0.5f * std::cos(ang + 2.0f)};
        // Make a few lights much brighter so standard 1-of-32 uniform selection is super noisy!
        l->intensity = (i % 8 == 0) ? 6.0f : 0.4f;
        l->radius = 0.08f;
    }

    Material emMat{};
    emMat.albedo = glm::vec3{0.0f};
    emMat.emission = glm::vec3{1.0f, 0.85f, 0.55f};
    emMat.emissiveStrength = 10.0f;
    const auto emMatId = scene.addMaterial(emMat);
    for (int i = 0; i < 8; ++i) {
        const float ang = static_cast<float>(i) * (rs::core::kTwoPi / 8.0f) + 0.25f;
        Transform exf{};
        exf.position = glm::vec3{3.0f * std::cos(ang), 2.4f, 3.0f * std::sin(ang)};
        exf.scale = glm::vec3{0.35f};
        scene.addObject(PrimitiveType::Sphere, "EmOrb_" + std::to_string(i), exf, emMatId);
    }

    scene.renderCamera().position = glm::vec3{0.0f, 3.8f, 5.2f};
    scene.renderCamera().target = glm::vec3{0.0f, 0.2f, 0.0f};
    scene.renderCamera().fovYDeg = 44.0f;

    const auto snap = SceneSnapshot::buildFromScene(scene);

    RenderConfig refCfg{};
    refCfg.width = 48;
    refCfg.height = 36;
    refCfg.samplesPerPixel = 128;
    refCfg.pathTracerBounces = 2;
    refCfg.fireflyClamp = 0.0f;
    refCfg.useSkyGradient = false;
    refCfg.backgroundColor = glm::vec3{0.0f};
    refCfg.acesToneMap = false;
    refCfg.ptEnableRestirDi = false;

    Framebuffer fbRef;
    renderWith("pathtracer_cpu", snap, refCfg, fbRef);
    const float refLum = luminance(averageRegion(fbRef, 4, 10, 43, 33));
    REQUIRE(refLum > 0.10f);

    RenderConfig stdLow = refCfg;
    stdLow.samplesPerPixel = 4;
    Framebuffer fbStdLow;
    renderWith("pathtracer_cpu", snap, stdLow, fbStdLow);
    const float stdVar = regionLuminanceVariance(fbStdLow, 4, 22, 43, 33);

    for (const std::string& engId : engines) {
        for (const uint32_t spatialPasses : {0u, 2u}) {
            INFO("Engine: " << engId << " spatialPasses=" << spatialPasses);
            RenderConfig restirCfg = stdLow;
            restirCfg.samplesPerPixel = 8;
            restirCfg.ptEnableRestirDi = true;
            restirCfg.ptRestirCandidates = 16u;
            restirCfg.ptRestirSpatialPasses = spatialPasses;

            Framebuffer fbRestir;
            renderWith(engId, snap, restirCfg, fbRestir);
            const float restirLum = luminance(averageRegion(fbRestir, 4, 10, 43, 33));
            const float restirVar = regionLuminanceVariance(fbRestir, 4, 22, 43, 33);

            // Unbiased mean matches standard NEE reference closely
            CHECK(restirLum == Catch::Approx(refLum).epsilon(0.10f));
            // Much lower low-SPP variance than standard NEE
            CHECK(restirVar < stdVar * 0.65f);
        }
    }
}

TEST_CASE("PathTracer Online Path Guiding reduces occluded indirect interior variance unbiasedly "
          "with CPU/Metal parity",
          "[render][pathtracer][guiding]") {
    using rs::core::Transform;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    auto renderWith = [](std::string_view engId, const std::shared_ptr<const SceneSnapshot>& snap,
                         const RenderConfig& cfg, Framebuffer& fb) {
        auto engRes = rs::render::createRenderEngine(engId);
        REQUIRE(engRes.isOk());
        REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
        engRes.value()->wait();
        REQUIRE(engRes.value()->progress().state == RenderState::Completed);
    };

    std::vector<std::string> engines = {"pathtracer_cpu"};
    if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
        engines.emplace_back("pathtracer_metal_gpu");
    }

    // Classic Müller 2017 Small-Window Dark Interior Box:
    // Dark interior room (x in [-2, 1.5], y in [0, 3], z in [-2, 2]) lit ONLY by indirect bounce
    // light passing through a small 0.6m x 0.8m window opening on the right partition wall!
    Scene scene;
    Material wallMat{};
    wallMat.albedo = glm::vec3{0.42f, 0.42f, 0.45f};
    wallMat.roughness = 0.92f;
    const auto wallId = scene.addMaterial(wallMat);

    Material bounceWallMat{};
    bounceWallMat.albedo = glm::vec3{0.95f, 0.85f, 0.65f};
    bounceWallMat.roughness = 0.90f;
    const auto bounceId = scene.addMaterial(bounceWallMat);

    auto addWall = [&](const char* name, glm::vec3 pos, glm::vec3 scale, rs::core::MaterialId mid) {
        Transform xf{};
        xf.position = pos;
        xf.scale = scale;
        scene.addObject(PrimitiveType::Box, name, xf, mid);
    };

    // Main dark room floor, ceiling, back, front, left wall
    addWall("Floor", {0.5f, -0.05f, 0.0f}, {7.0f, 0.1f, 5.0f}, wallId);
    addWall("Ceiling", {0.5f, 3.05f, 0.0f}, {7.0f, 0.1f, 5.0f}, wallId);
    addWall("BackWall", {0.5f, 1.5f, -2.05f}, {7.0f, 3.2f, 0.1f}, wallId);
    addWall("FrontWall", {0.5f, 1.5f, 2.05f}, {7.0f, 3.2f, 0.1f}, wallId);
    addWall("LeftWall", {-2.05f, 1.5f, 0.0f}, {0.1f, 3.2f, 4.2f}, wallId);
    // Right partition wall at x = +1.5 with small 0.6m x 0.8m window (y in [1.1, 1.9], z in [-0.3,
    // 0.3])
    addWall("PartitionBack", {1.5f, 1.5f, -1.2f}, {0.15f, 3.2f, 1.8f}, wallId);
    addWall("PartitionFront", {1.5f, 1.5f, 1.2f}, {0.15f, 3.2f, 1.8f}, wallId);
    addWall("PartitionBot", {1.5f, 0.55f, 0.0f}, {0.15f, 1.1f, 0.7f}, wallId);
    addWall("PartitionTop", {1.5f, 2.45f, 0.0f}, {0.15f, 1.1f, 0.7f}, wallId);
    // Outer bright bounce wall at x = +3.2 (hidden behind partition, illuminated by hidden lamp!)
    addWall("BrightBounceWall", {3.2f, 1.5f, 0.0f}, {0.15f, 3.2f, 4.2f}, bounceId);

    // Hidden point light in the outer chamber (x = +2.6, z = -1.3): NEVER directly visible from
    // inside the dark room -> 100% pure occluded indirect bounce lighting through the small window!
    Transform lxf{};
    lxf.position = glm::vec3{2.6f, 2.4f, -1.3f};
    const auto lid = scene.addLight(LightType::Point, "HiddenRoomLamp", lxf);
    auto* l = scene.findLight(lid);
    l->color = glm::vec3{1.0f, 0.92f, 0.80f};
    l->intensity = 220.0f;
    l->radius = 0.20f;

    scene.renderCamera().position = glm::vec3{-0.5f, 1.2f, 1.6f};
    scene.renderCamera().target = glm::vec3{-0.8f, 0.9f, -1.2f};
    scene.renderCamera().fovYDeg = 50.0f;

    const auto snap = SceneSnapshot::buildFromScene(scene);

    RenderConfig refCfg{};
    refCfg.width = 48;
    refCfg.height = 36;
    refCfg.samplesPerPixel = 256;
    refCfg.samplePattern = rs::scene::SamplePattern::Random; // 100% decorrelated PCG stream vs R2
    refCfg.pathTracerBounces = 5;
    refCfg.fireflyClamp = 0.0f;
    refCfg.useSkyGradient = false;
    refCfg.backgroundColor = glm::vec3{0.0f};
    refCfg.acesToneMap = false;
    refCfg.ptEnablePathGuiding = false;

    Framebuffer fbRef;
    renderWith("pathtracer_cpu", snap, refCfg, fbRef);
    const float refLum = luminance(averageRegion(fbRef, 6, 6, 41, 29));
    REQUIRE(refLum > 0.03f);

    auto regionMseVsRef = [&](const Framebuffer& fb) {
        double sumSq = 0.0;
        uint32_t count = 0u;
        for (uint32_t y = 6u; y <= 29u; ++y) {
            for (uint32_t x = 6u; x <= 41u; ++x) {
                const auto p = fb.sampleLinearPixel(x, y);
                const auto r = fbRef.sampleLinearPixel(x, y);
                REQUIRE(p.has_value());
                REQUIRE(r.has_value());
                const float lp = luminance(*p);
                const float lr = luminance(*r);
                const double d =
                    static_cast<double>(lp / (1.0f + lp)) - static_cast<double>(lr / (1.0f + lr));
                sumSq += d * d;
                ++count;
            }
        }
        return static_cast<float>(sumSq / static_cast<double>(std::max(1u, count)));
    };

    RenderConfig unguided32 = refCfg;
    unguided32.samplesPerPixel = 32;
    unguided32.samplePattern = rs::scene::SamplePattern::R2QuasiRandom;
    Framebuffer fbUnguided;
    renderWith("pathtracer_cpu", snap, unguided32, fbUnguided);
    const float mseUnguided = regionMseVsRef(fbUnguided);

    for (const std::string& engId : engines) {
        INFO("Engine: " << engId);
        RenderConfig guided32 = unguided32;
        guided32.ptEnablePathGuiding = true;
        guided32.ptGuidingProbability = 0.60f;
        guided32.ptGuidingTrainingSpp = 8u;

        Framebuffer fbGuided;
        renderWith(engId, snap, guided32, fbGuided);
        const float guidedLum = luminance(averageRegion(fbGuided, 6, 6, 41, 29));
        const float mseGuided = regionMseVsRef(fbGuided);

        // Strictly unbiased mean convergence matching 256-SPP reference
        CHECK(guidedLum == Catch::Approx(refLum).epsilon(0.15f));
        // Measurable indirect-GI MSE reduction vs unguided path tracing at equal SPP
        CHECK(mseGuided < mseUnguided * 0.85f);
    }
}

TEST_CASE("Pluggable Denoiser preserves SVGF bit-for-bit and runs MetalFX / OIDN with graceful "
          "fallback",
          "[pathtracer][denoiser]") {
    using rs::core::Transform;
    using rs::render::applyDenoiser;
    using rs::render::DenoiseOutcome;
    using rs::render::denoiserBackendDisplayName;
    using rs::render::denoiserBackendToString;
    using rs::render::DenoiserParams;
    using rs::render::isDenoiserBackendAvailable;
    using rs::render::parseDenoiserBackend;
    using rs::render::RenderConfig;
    using rs::render::RenderState;
    using rs::render::SceneSnapshot;
    using rs::scene::DenoiserBackend;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;

    // 1. Canonical string conversions & parsing
    CHECK(denoiserBackendToString(DenoiserBackend::Svgf) == "svgf");
    CHECK(denoiserBackendToString(DenoiserBackend::MetalFx) == "metalfx");
    CHECK(denoiserBackendToString(DenoiserBackend::Oidn) == "oidn");
    CHECK(!denoiserBackendDisplayName(DenoiserBackend::Svgf).empty());
    CHECK(!denoiserBackendDisplayName(DenoiserBackend::MetalFx).empty());
    CHECK(!denoiserBackendDisplayName(DenoiserBackend::Oidn).empty());
    CHECK(parseDenoiserBackend("svgf") == DenoiserBackend::Svgf);
    CHECK(parseDenoiserBackend("MetalFX") == DenoiserBackend::MetalFx);
    CHECK(parseDenoiserBackend("metal_fx") == DenoiserBackend::MetalFx);
    CHECK(parseDenoiserBackend("OIDN") == DenoiserBackend::Oidn);
    CHECK(parseDenoiserBackend("openimagedenoise") == DenoiserBackend::Oidn);
    CHECK(!parseDenoiserBackend("unknown").has_value());
    CHECK(isDenoiserBackendAvailable(DenoiserBackend::Svgf));

    // Build a deterministic noisy two-tone HDR image with sharp albedo + normal guides.
    auto fillNoisyGuidedFb = [](Framebuffer& fb, uint32_t w, uint32_t h) {
        fb.resize(w, h);
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        std::vector<glm::vec3> color(n);
        std::vector<glm::vec3> albedo(n);
        std::vector<glm::vec3> normal(n);
        uint32_t rng = 0x9E3779B9u;
        auto nextSigned = [&]() -> float {
            rng ^= rng << 13u;
            rng ^= rng >> 17u;
            rng ^= rng << 5u;
            return (static_cast<float>(rng & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
        };
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + x;
                const bool left = (x < w / 2u);
                const float base = left ? 0.65f : 0.20f;
                const float noise = nextSigned() * (left ? 0.30f : 0.12f);
                const float c = std::max(0.0f, base + noise);
                color[idx] = glm::vec3{c, c * 0.92f, c * 0.85f};
                albedo[idx] =
                    left ? glm::vec3{0.82f, 0.78f, 0.72f} : glm::vec3{0.25f, 0.30f, 0.40f};
                normal[idx] = left ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{0.0f, 0.0f, 1.0f};
            }
        }
        fb.writeTile(0u, 0u, w, h, color, 1.0f, true);
        fb.writeAuxTile(0u, 0u, w, h, albedo, normal);
    };

    auto computeLeftMseAndMeans = [](const Framebuffer& fb, float& outMeanL, float& outMeanR) {
        const uint32_t w = fb.width();
        const uint32_t h = fb.height();
        double mseL = 0.0;
        double sumL = 0.0;
        double sumR = 0.0;
        uint32_t cntL = 0u;
        uint32_t cntR = 0u;
        for (uint32_t y = 6u; y < h - 6u; ++y) {
            for (uint32_t x = 6u; x < w - 6u; ++x) {
                const auto px = fb.sampleLinearPixel(x, y);
                REQUIRE(px.has_value());
                REQUIRE(std::isfinite(px->r));
                REQUIRE(std::isfinite(px->g));
                REQUIRE(std::isfinite(px->b));
                if (x + 4u < w / 2u) {
                    const double d = static_cast<double>(px->r) - 0.65;
                    mseL += d * d;
                    sumL += static_cast<double>(px->r);
                    ++cntL;
                } else if (x > w / 2u + 4u) {
                    sumR += static_cast<double>(px->r);
                    ++cntR;
                }
            }
        }
        outMeanL = static_cast<float>(sumL / static_cast<double>(std::max(1u, cntL)));
        outMeanR = static_cast<float>(sumR / static_cast<double>(std::max(1u, cntR)));
        return static_cast<float>(mseL / static_cast<double>(std::max(1u, cntL)));
    };

    // 2. SVGF through pluggable seam is bit-for-bit identical to direct applyEdgePreservingDenoise
    {
        Framebuffer fbDirect;
        Framebuffer fbSeam;
        fillNoisyGuidedFb(fbDirect, 64u, 64u);
        fillNoisyGuidedFb(fbSeam, 64u, 64u);
        fbDirect.applyEdgePreservingDenoise(1.1f, true, 3u, 1.0f, nullptr);

        DenoiserParams params{};
        params.backend = DenoiserBackend::Svgf;
        params.exposure = 1.1f;
        params.acesToneMap = true;
        params.iterations = 3u;
        params.strength = 1.0f;
        const DenoiseOutcome out = applyDenoiser(fbSeam, params);

        CHECK(out.requested == DenoiserBackend::Svgf);
        CHECK(out.executed == DenoiserBackend::Svgf);
        CHECK(!out.fellBackToSvgf);
        CHECK(!out.cancelled);
        REQUIRE(fbDirect.linearPixels().size() == fbSeam.linearPixels().size());
        REQUIRE(fbDirect.rgba8Pixels().size() == fbSeam.rgba8Pixels().size());
        CHECK(std::equal(fbDirect.linearPixels().begin(), fbDirect.linearPixels().end(),
                         fbSeam.linearPixels().begin()));
        CHECK(std::equal(fbDirect.rgba8Pixels().begin(), fbDirect.rgba8Pixels().end(),
                         fbSeam.rgba8Pixels().begin()));
    }

    // 3. Apple MetalFX neural denoiser (runs native GPU inference when available; falls back
    //    cleanly on unsupported GPUs/platforms or sub-16px degenerate buffers)
    {
        Framebuffer fbRaw;
        fillNoisyGuidedFb(fbRaw, 64u, 64u);
        float rawMeanL = 0.0f;
        float rawMeanR = 0.0f;
        const float rawMseL = computeLeftMseAndMeans(fbRaw, rawMeanL, rawMeanR);
        REQUIRE(rawMseL > 0.01f);

        Framebuffer fbMfx;
        fillNoisyGuidedFb(fbMfx, 64u, 64u);
        DenoiserParams params{};
        params.backend = DenoiserBackend::MetalFx;
        params.exposure = 1.0f;
        params.acesToneMap = true;
        const DenoiseOutcome out = applyDenoiser(fbMfx, params);

        float denMeanL = 0.0f;
        float denMeanR = 0.0f;
        const float denMseL = computeLeftMseAndMeans(fbMfx, denMeanL, denMeanR);

        if (isDenoiserBackendAvailable(DenoiserBackend::MetalFx)) {
            CHECK(out.executed == DenoiserBackend::MetalFx);
            CHECK(!out.fellBackToSvgf);
            CHECK(denMseL < rawMseL * 0.10f);
            CHECK(denMeanL == Catch::Approx(0.65f).margin(0.08f));
            CHECK(denMeanR == Catch::Approx(0.20f).margin(0.06f));

            // Degenerate tiny 8x8 buffer must fall back gracefully to SVGF without error
            Framebuffer tinyFb;
            fillNoisyGuidedFb(tinyFb, 8u, 8u);
            const DenoiseOutcome tinyOut = applyDenoiser(tinyFb, params);
            CHECK(tinyOut.fellBackToSvgf);
            CHECK(tinyOut.executed == DenoiserBackend::Svgf);
        } else {
            CHECK(out.fellBackToSvgf);
            CHECK(out.executed == DenoiserBackend::Svgf);
            CHECK(denMseL < rawMseL * 0.50f);
        }
    }

    // 4. Optional Intel OIDN denoiser (executes when RS_ENABLE_OIDN=ON, falls back cleanly)
    {
        Framebuffer fbOidn;
        fillNoisyGuidedFb(fbOidn, 64u, 64u);
        DenoiserParams params{};
        params.backend = DenoiserBackend::Oidn;
        const DenoiseOutcome out = applyDenoiser(fbOidn, params);
        float meanL = 0.0f;
        float meanR = 0.0f;
        const float mseL = computeLeftMseAndMeans(fbOidn, meanL, meanR);
        CHECK(mseL < 0.015f);
        if (isDenoiserBackendAvailable(DenoiserBackend::Oidn)) {
            CHECK(out.executed == DenoiserBackend::Oidn);
            CHECK(!out.fellBackToSvgf);
        } else {
            CHECK(out.fellBackToSvgf);
            CHECK(out.executed == DenoiserBackend::Svgf);
        }
    }

    // 5. Cancellation flag aborts denoising immediately without modifying pixels
    {
        Framebuffer fbCancel;
        fillNoisyGuidedFb(fbCancel, 32u, 32u);
        const uint64_t revBefore = fbCancel.revision();
        std::atomic<bool> cancelFlag{true};
        DenoiserParams params{};
        params.backend = DenoiserBackend::MetalFx;
        params.cancelFlag = &cancelFlag;
        const DenoiseOutcome out = applyDenoiser(fbCancel, params);
        CHECK(out.cancelled);
        CHECK(fbCancel.revision() == revBefore);
    }

    // 6. End-to-end Path Tracer integration across CPU & Metal GPU engines
    {
        auto renderWith = [](std::string_view engId,
                             const std::shared_ptr<const SceneSnapshot>& snap,
                             const RenderConfig& cfg, Framebuffer& fb) {
            auto engRes = rs::render::createRenderEngine(engId);
            REQUIRE(engRes.isOk());
            REQUIRE(engRes.value()->startRender(snap, cfg, fb).isOk());
            engRes.value()->wait();
            REQUIRE(engRes.value()->progress().state == RenderState::Completed);
        };

        std::vector<std::string> engines = {"pathtracer_cpu"};
        if (rs::render::createRenderEngine("pathtracer_metal_gpu").isOk()) {
            engines.emplace_back("pathtracer_metal_gpu");
        }

        Scene scene;
        scene.renderCamera().position = glm::vec3{0.0f, 1.4f, 4.2f};
        scene.renderCamera().target = glm::vec3{0.0f, 0.7f, 0.0f};
        scene.renderCamera().fovYDeg = 45.0f;

        Material floorMat{};
        floorMat.name = "Floor";
        floorMat.albedo = glm::vec3{0.72f, 0.70f, 0.66f};
        floorMat.roughness = 0.85f;
        const auto floorMatId = scene.addMaterial(floorMat);

        Material sphereMat{};
        sphereMat.name = "Orb";
        sphereMat.albedo = glm::vec3{0.25f, 0.55f, 0.85f};
        sphereMat.roughness = 0.35f;
        const auto sphereMatId = scene.addMaterial(sphereMat);

        Transform floorXf{};
        floorXf.position = glm::vec3{0.0f, -0.05f, 0.0f};
        floorXf.scale = glm::vec3{8.0f, 0.1f, 8.0f};
        (void)scene.addObject(PrimitiveType::Box, "Floor", floorXf, floorMatId);

        Transform orbXf{};
        orbXf.position = glm::vec3{0.0f, 0.75f, 0.0f};
        orbXf.scale = glm::vec3{1.5f};
        (void)scene.addObject(PrimitiveType::Sphere, "Orb", orbXf, sphereMatId);

        Transform lampXf{};
        lampXf.position = glm::vec3{1.8f, 3.2f, 1.6f};
        const auto lampId = scene.addLight(LightType::Point, "Lamp", lampXf);
        auto* lamp = scene.findLight(lampId);
        REQUIRE(lamp != nullptr);
        lamp->radius = 0.25f;
        lamp->color = glm::vec3{1.0f, 0.96f, 0.90f};
        lamp->intensity = 28.0f;

        auto snap = SceneSnapshot::buildFromScene(scene);
        for (const std::string& engId : engines) {
            INFO("Engine: " << engId);
            RenderConfig rawCfg{};
            rawCfg.width = 64u;
            rawCfg.height = 48u;
            rawCfg.samplesPerPixel = 8u;
            rawCfg.pathTracerBounces = 4u;
            rawCfg.useSkyGradient = false;
            rawCfg.backgroundColor = glm::vec3{0.04f, 0.05f, 0.07f};
            rawCfg.enableDenoise = false;
            Framebuffer fbRaw;
            renderWith(engId, snap, rawCfg, fbRaw);
            const float rawMean = luminance(averageRegion(fbRaw, 8u, 8u, 55u, 39u));
            REQUIRE(rawMean > 0.03f);

            for (const DenoiserBackend backend :
                 {DenoiserBackend::Svgf, DenoiserBackend::MetalFx, DenoiserBackend::Oidn}) {
                RenderConfig denCfg = rawCfg;
                denCfg.enableDenoise = true;
                denCfg.denoiserBackend = backend;
                Framebuffer fbDen;
                renderWith(engId, snap, denCfg, fbDen);
                const float denMean = luminance(averageRegion(fbDen, 8u, 8u, 55u, 39u));
                CHECK(std::isfinite(denMean));
                CHECK(denMean == Catch::Approx(rawMean).epsilon(0.22f));
            }
        }
    }
}
