#include "core/log.hpp"
#include "io/image_io.hpp"
#include "io/io_utils.hpp"
#include "render/diagnostics.hpp"
#include "scene/scene.hpp"
#include "script/lua_engine.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <lauxlib.h>
#include <lua.h>
#include <lualib.h>
#include <string>
#include <string_view>

namespace {

struct TempDirGuard {
    std::filesystem::path dir;

    explicit TempDirGuard(const std::string& tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() /
              ("raysplitter_lua_test_" + tag + "_" + std::to_string(stamp));
        std::filesystem::create_directories(dir);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

} // namespace

TEST_CASE("LuaEngine enforces strict rs namespace hygiene", "[lua][script]") {
    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const auto res = engine.runString(R"lua(
        assert(type(rs) == "table", "rs global table missing")
        assert(type(rs.version) == "string" and #rs.version > 0)

        local allowed = {
            version = true,
            scene = true,
            camera = true,
            render = true,
            image = true,
            log = true,
        }
        for k, _ in pairs(rs) do
            assert(allowed[k], "Unexpected top-level rs key: " .. tostring(k))
        end
        assert(rs.ui == nil, "rs.ui must not exist in headless rs_script")
    )lua");
    REQUIRE(res.isOk());
}

TEST_CASE("LuaEngine rs.scene and rs.camera CRUD, save/load, and health check", "[lua][script]") {
    TempDirGuard tmp("scene");
    const std::string scenePath = rs::io::pathToUtf8Safe(tmp.dir / "roundtrip.scene.json");

    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const std::string script = "local outPath = [[" + scenePath + "]]\n" +
                               R"lua(
            rs.scene.clear()
            assert(#rs.scene.objects() == 0)
            assert(#rs.scene.lights() == 0)

            local matId = rs.scene.addMaterial({
                name = "AquaGel",
                albedo = {0.1, 0.75, 0.95},
                roughness = 0.04,
                transmission = 1.0,
                ior = 1.42,
                clearcoat = 1.0,
                volumeAttenuationColor = {0.05, 0.65, 0.95},
                volumeAttenuationDistance = 0.8,
            })
            assert(matId > 0)

            local sphereId = rs.scene.addObject("sphere", {
                name = "GelSphere",
                position = {0.0, 1.0, 0.0},
                scale = 1.5,
                materialId = matId,
            })
            local boxId = rs.scene.addObject("box", {
                name = "Pedestal",
                position = {0.0, -0.5, 0.0},
                scale = {3.0, 0.5, 3.0},
            })
            assert(#rs.scene.objects() == 2)

            rs.scene.updateObject(sphereId, {
                name = "GelSphereRenamed",
                position = {0.25, 1.1, 0.0},
            })

            local lightId = rs.scene.addLight("area", {
                name = "StudioSoftbox",
                position = {0.0, 4.0, 1.0},
                color = {1.0, 0.98, 0.95},
                intensity = 18.0,
                width = 3.0,
                height = 2.0,
            })
            assert(#rs.scene.lights() == 1)

            rs.camera.lookAt({0.0, 2.0, 5.5}, {0.0, 0.8, 0.0})
            rs.camera.set({ fovYDeg = 42.0 })
            local cam = rs.camera.get()
            assert(math.abs(cam.fovYDeg - 42.0) < 1e-3)
            assert(math.abs(cam.position[3] - 5.5) < 1e-3)

            local h = rs.scene.health()
            assert(h.objectCount == 2)
            assert(h.visibleObjectCount == 2)
            assert(h.lightCount == 1)
            assert(h.bounds.valid == true)

            rs.scene.save(outPath)
            rs.scene.clear()
            assert(#rs.scene.objects() == 0)

            rs.scene.load(outPath)
            assert(#rs.scene.objects() == 2)
            assert(#rs.scene.lights() == 1)

            assert(rs.scene.removeObject(boxId) == true)
            assert(#rs.scene.objects() == 1)
            assert(rs.scene.removeLight(lightId) == true)
            assert(#rs.scene.lights() == 0)
        )lua";

    const auto res = engine.runString(script);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
    REQUIRE(scene.objects().size() == 1u);
    REQUIRE(scene.objects()[0].name == "GelSphereRenamed");
}

TEST_CASE("LuaEngine rs.render, rs.image, AOVs, and tracePixel work end-to-end", "[lua][script]") {
    TempDirGuard tmp("render");
    const std::string pngA = rs::io::pathToUtf8Safe(tmp.dir / "render_a.png");
    const std::string pngDiff = rs::io::pathToUtf8Safe(tmp.dir / "diff.png");
    const std::string pngAov = rs::io::pathToUtf8Safe(tmp.dir / "aov_normal.png");

    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const std::string script = "local pngA = [[" + pngA + "]]\n" + "local pngDiff = [[" + pngDiff +
                               "]]\n" + "local pngAov = [[" + pngAov + "]]\n" +
                               R"lua(
            local engines = rs.render.engines()
            assert(#engines >= 2, "Expected at least whitted_cpu and pathtracer_cpu")

            local imgA, metaA = rs.render.render({
                engine = "pathtracer_cpu",
                width = 48,
                height = 36,
                spp = 4,
                bounces = 4,
                output = pngA,
            })
            assert(imgA:width() == 48 and imgA:height() == 36)
            assert(metaA.width == 48 and metaA.height == 36)
            assert(metaA.raysCast > 0)

            local stA = imgA:stats()
            assert(stA.pixelCount == 48 * 36)
            assert(stA.nanInfPixels == 0)
            assert(stA.meanLuminance > 0.01)

            local r, g, b, a = imgA:pixel(24, 18)
            assert(r >= 0 and r <= 255 and a == 255)

            local loaded = rs.image.load(pngA)
            assert(loaded:width() == 48 and loaded:height() == 36)

            local sameDiff, sameHeatmap = rs.image.diff(imgA, loaded)
            assert(sameDiff.mae < 1e-6)
            assert(sameDiff.rmse < 1e-6)
            assert(sameDiff.differentPixels == 0)
            assert(sameHeatmap:width() == 48 and sameHeatmap:height() == 36)

            -- Render a different engine & verify non-zero diff + heatmap export
            local imgB = rs.render.render({
                engine = "whitted_cpu",
                width = 48,
                height = 36,
                spp = 1,
                maxDepth = 3,
            })
            local diffStats, heatmap = rs.image.diff(imgA, imgB, { amplify = 6.0, output = pngDiff })
            assert(diffStats.differentPixels > 0)
            assert(heatmap:width() == 48 and heatmap:height() == 36)

            -- Diagnostic AOVs
            for _, mode in ipairs({"albedo", "shading-normals", "geom-normals", "normal-deviation", "depth", "object-id"}) do
                local aov = rs.render.aov(mode, { width = 32, height = 24 })
                assert(aov:width() == 32 and aov:height() == 24)
            end
            local savedAov = rs.render.aov("shading-normals", { width = 32, height = 24, output = pngAov })
            assert(savedAov:stats().pixelCount == 32 * 24)

            -- Deterministic pixel trace at image center
            local trace = rs.render.tracePixel(24, 18, { width = 48, height = 36, sampleIndex = 0 })
            assert(trace.px == 24 and trace.py == 18)
            assert(#trace.bounces >= 1)
            assert(trace.bounces[1].hit == true)
            assert(#trace.terminatedReason > 0)
        )lua";

    const auto res = engine.runString(script);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
    REQUIRE(std::filesystem::exists(pngA));
    REQUIRE(std::filesystem::exists(pngDiff));
    REQUIRE(std::filesystem::exists(pngAov));
}

TEST_CASE("LuaEngine rs.log ring buffer capture and error counting", "[lua][script]") {
    rs::core::setLogCaptureEnabled(true);
    rs::core::clearCapturedLogs();

    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const auto res = engine.runString(R"lua(
        rs.log.clear()
        assert(rs.log.errorCount() == 0)
        rs.log.info("hello from lua", "TestCat")
        rs.log.warn("be careful")
        rs.log.error("synthetic failure")
        assert(rs.log.errorCount() == 1)

        local entries = rs.log.entries()
        assert(#entries >= 3)
        local foundInfo = false
        for _, e in ipairs(entries) do
            if e.category == "TestCat" and e.message == "hello from lua" and e.level == "info" then
                foundInfo = true
            end
        end
        assert(foundInfo, "Expected TestCat log entry in rs.log.entries()")
        rs.log.clear()
        assert(rs.log.errorCount() == 0)
    )lua");
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
    rs::core::setLogCaptureEnabled(false);
}

TEST_CASE("LuaEngine validates bad arguments strictly without crashing", "[lua][script]") {
    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    REQUIRE(engine.runString(R"lua(rs.scene.addObject("not_a_primitive"))lua").isErr());
    REQUIRE(engine.runString(R"lua(rs.scene.addLight("laser"))lua").isErr());
    REQUIRE(engine.runString(R"lua(rs.render.aov("bogus-aov"))lua").isErr());
    REQUIRE(engine.runString(R"lua(rs.render.tracePixel(999, 999, { width = 16, height = 16 }))lua")
                .isErr());
    REQUIRE(engine.runString(R"lua(rs.camera.lookAt({0,0,0}, {0,0,0}))lua").isErr());
    REQUIRE(engine.runString(R"lua(rs.scene.updateObject(999999, { name = "Nope" }))lua").isErr());
}

TEST_CASE("LuaEngine coroutine stepping and extension registration", "[lua][script]") {
    TempDirGuard tmp("coro");
    const std::filesystem::path scriptPath = tmp.dir / "coro.lua";
    {
        std::ofstream ofs(scriptPath);
        ofs << "assert(rs.ext.ping() == 42)\n"
            << "coroutine.yield()\n"
            << "rs.scene.addObject('sphere', { name = 'FromCoro', position = {1, 2, 3} })\n"
            << "coroutine.yield()\n";
    }

    rs::scene::Scene scene;
    rs::script::LuaEngine engine(scene);
    engine.registerExtension([](lua_State* L) {
        lua_getglobal(L, "rs");
        lua_newtable(L);
        lua_pushcfunction(L, [](lua_State* s) -> int {
            lua_pushinteger(s, 42);
            return 1;
        });
        lua_setfield(L, -2, "ping");
        lua_setfield(L, -2, "ext");
        lua_pop(L, 1);
    });

    REQUIRE(engine.startCoroutineFile(scriptPath).isOk());
    REQUIRE(engine.isCoroutineActive());

    std::string err;
    REQUIRE(engine.resumeCoroutine(err) == rs::script::LuaEngine::CoroutineStepStatus::Yielded);
    REQUIRE(scene.objects().empty());

    REQUIRE(engine.resumeCoroutine(err) == rs::script::LuaEngine::CoroutineStepStatus::Yielded);
    REQUIRE(scene.objects().size() == 1u);
    REQUIRE(scene.objects()[0].name == "FromCoro");

    REQUIRE(engine.resumeCoroutine(err) == rs::script::LuaEngine::CoroutineStepStatus::Finished);
    REQUIRE(!engine.isCoroutineActive());
    REQUIRE(err.empty());
}

TEST_CASE("R72-003 RsImage metatable is protected against script __gc tampering",
          "[lua][lua_repro]") {
    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const auto res = engine.runString(R"lua(
        local img = rs.render.aov("depth", { width = 16, height = 16 })
        local mt = getmetatable(img)
        assert(type(mt) ~= "table", "RsImage metatable must not be exposed as a mutable table")
    )lua");
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
}

TEST_CASE("R72-011 rs.image.diff dimension mismatch formats exact dimensions", "[lua][lua_repro]") {
    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const auto res = engine.runString(R"lua(
        local a = rs.render.aov("depth", { width = 16, height = 12 })
        local b = rs.render.aov("depth", { width = 20, height = 10 })
        local ok, err = pcall(rs.image.diff, a, b)
        assert(not ok)
        assert(string.find(err, "16x12", 1, true), "Expected 16x12 in error, got: " .. tostring(err))
        assert(string.find(err, "20x10", 1, true), "Expected 20x10 in error, got: " .. tostring(err))
    )lua");
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
}

TEST_CASE("R72-002 raw table reads block reentrant __index mutation and longjmp",
          "[lua][lua_repro]") {
    rs::scene::Scene scene;
    rs::script::LuaEngine engine(scene);

    const auto res = engine.runString(R"lua(
        local id = rs.scene.addObject("sphere", { name = "Target", position = {0, 0, 0} })
        local trapCalled = false
        local patch = setmetatable({ name = "SafeName" }, {
            __index = function(_, k)
                trapCalled = true
                rs.scene.clear()
                error("metamethod should not execute for " .. tostring(k))
            end
        })
        rs.scene.updateObject(id, patch)
        assert(not trapCalled, "__index metamethod must not run on plain option tables")
        assert(#rs.scene.objects() == 1 and rs.scene.objects()[1].name == "SafeName")
    )lua");
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
}

TEST_CASE("R72-005 tracePixel and object-id AOV stay aligned after a visible missing mesh",
          "[lua][lua_repro]") {
    rs::scene::Scene scene;
    rs::scene::SceneObject brokenMesh{};
    brokenMesh.name = "BrokenMesh";
    brokenMesh.primitive = rs::scene::PrimitiveType::Mesh;
    brokenMesh.meshId = rs::core::MeshId{9999u};
    brokenMesh.visible = true;
    (void)scene.addObjectWithId(brokenMesh);

    rs::core::Transform sphereXf{};
    sphereXf.position = {0.0f, 0.0f, 0.0f};
    sphereXf.scale = {2.0f, 2.0f, 2.0f};
    const rs::core::ObjectId realSphereId =
        scene.addObject(rs::scene::PrimitiveType::Sphere, "RealSphere", sphereXf);
    scene.renderCamera().position = {0.0f, 0.0f, 4.0f};
    scene.renderCamera().target = {0.0f, 0.0f, 0.0f};

    rs::render::RenderConfig cfg{};
    cfg.width = 32;
    cfg.height = 32;
    cfg.pathTracerBounces = 2;

    const auto trace = rs::render::tracePixelDebug(scene, cfg, 16, 16, 0);
    REQUIRE(!trace.bounces.empty());
    REQUIRE(trace.bounces[0].hit);
    REQUIRE(trace.bounces[0].objectId == realSphereId.value);
    REQUIRE(trace.bounces[0].objectName == "RealSphere");
}

TEST_CASE("R72-010 data AOVs encode linear values without sRGB gamma distortion",
          "[lua][lua_repro]") {
    rs::scene::Scene scene;
    rs::core::Transform planeXf{};
    planeXf.position = {0.0f, 0.0f, 0.0f};
    planeXf.scale = {20.0f, 1.0f, 20.0f};
    (void)scene.addObject(rs::scene::PrimitiveType::Plane, "FlatPlane", planeXf);
    scene.renderCamera().position = {0.0f, 5.0f, 0.01f};
    scene.renderCamera().target = {0.0f, 0.0f, 0.0f};

    rs::render::RenderConfig cfg{};
    cfg.width = 16;
    cfg.height = 16;

    rs::scene::Framebuffer fb;
    rs::render::renderDiagnosticAov(scene, cfg, rs::render::DiagnosticAovMode::GeomNormals, fb);
    const auto rgba = fb.rgba8Pixels();
    const size_t center = (8u * 16u + 8u) * 4u;
    // Normal (0, 1, 0) -> (0.5, 1.0, 0.5) linearly -> (128, 255, 128), NOT sRGB (188, 255, 188)
    REQUIRE(std::abs(static_cast<int>(rgba[center + 0u]) - 128) <= 2);
    REQUIRE(rgba[center + 1u] >= 253u);
    REQUIRE(std::abs(static_cast<int>(rgba[center + 2u]) - 128) <= 2);
}

TEST_CASE("R72-009 LuaEngine::runFile rejects binary bytecode chunks", "[lua][lua_repro]") {
    TempDirGuard tmp("bytecode");
    const std::filesystem::path binScript = tmp.dir / "compiled.luac";
    {
        std::ofstream ofs(binScript, std::ios::binary);
        ofs << "\x1bLua\x54\x00";
    }
    rs::scene::Scene scene;
    rs::script::LuaEngine engine(scene);
    REQUIRE(engine.runFile(binScript).isErr());
}

TEST_CASE("R72-016 LuaEngine closes suspended coroutine to-be-closed variables",
          "[lua][lua_repro]") {
    TempDirGuard tmp("tbc");
    const std::filesystem::path scriptPath = tmp.dir / "tbc.lua";
    {
        std::ofstream ofs(scriptPath);
        ofs << "closed_flag = false\n"
            << "local guard <close> = setmetatable({}, { __close = function() closed_flag = true "
               "end })\n"
            << "coroutine.yield()\n";
    }
    rs::scene::Scene scene;
    rs::script::LuaEngine engine(scene);
    REQUIRE(engine.startCoroutineFile(scriptPath).isOk());
    std::string err;
    REQUIRE(engine.resumeCoroutine(err) == rs::script::LuaEngine::CoroutineStepStatus::Yielded);

    // Replacing coroutine must close the previous thread and trigger __close
    const std::filesystem::path script2 = tmp.dir / "check.lua";
    {
        std::ofstream ofs(script2);
        ofs << "assert(closed_flag == true, 'Expected <close> finalizer to run on thread close')\n";
    }
    REQUIRE(engine.startCoroutineFile(script2).isOk());
    REQUIRE(engine.resumeCoroutine(err) == rs::script::LuaEngine::CoroutineStepStatus::Finished);
}

TEST_CASE("R72-017 JSON log escapes invalid UTF-8 bytes safely", "[lua][lua_repro]") {
    TempDirGuard tmp("jsonlog");
    const std::filesystem::path logPath = tmp.dir / "invalid_utf8.jsonl";
    REQUIRE(rs::core::setJsonLogFile(logPath));
    rs::core::logInfo("Test", std::string("bad\xff\xfeutf8"));
    rs::core::clearJsonLogFile();

    std::ifstream ifs(logPath, std::ios::binary);
    const std::string content((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());
    REQUIRE(content.find('\xff') == std::string::npos);
    REQUIRE(content.find('\xfe') == std::string::npos);
}

TEST_CASE("R72-018 and R72-022 reject float overflow, NUL paths, and coincident camera.set",
          "[lua][lua_repro]") {
    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    REQUIRE(engine.runString(R"lua(rs.scene.addObject("sphere", { position = {1e100, 0, 0} }))lua")
                .isErr());
    REQUIRE(engine.runString(R"lua(rs.camera.set({ position = {1, 1, 1}, target = {1, 1, 1} }))lua")
                .isErr());
    REQUIRE(engine.runString("rs.scene.load('foo\\0bar.scene.json')").isErr());
}

TEST_CASE("R72-020 diagnostics rejects overflow dimensions and ranks exact PSNR above imperfect",
          "[lua][lua_repro]") {
    std::vector<uint8_t> empty;
    const auto overflowDiff =
        rs::render::computeRgba8Diff(empty, empty, 0x80000000u, 0x80000000u, 8.0f, nullptr);
    REQUIRE(overflowDiff.width == 0u);
    REQUIRE(overflowDiff.height == 0u);

    // 1920x1080 image with 1-byte difference -> ~116 dB; exact match MUST score higher!
    std::vector<uint8_t> imgA(64u * 64u * 4u, 128u);
    std::vector<uint8_t> imgB = imgA;
    const auto exactDiff = rs::render::computeRgba8Diff(imgA, imgB, 64u, 64u, 8.0f, nullptr);
    imgB[0] = 129u;
    const auto nearDiff = rs::render::computeRgba8Diff(imgA, imgB, 64u, 64u, 8.0f, nullptr);
    REQUIRE(exactDiff.psnrDb > nearDiff.psnrDb);
    REQUIRE(std::isfinite(exactDiff.psnrDb));

    // Also verify Framebuffer stats directly detect injected NaN pixels
    rs::scene::Framebuffer nanFb(4, 4);
    nanFb.clear(glm::vec3{0.5f});
    nanFb.setPixelLinear(1, 1, glm::vec3{std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f});
    const auto nanStats = rs::render::computeFramebufferStats(nanFb);
    REQUIRE(nanStats.nanInfPixels == 1u);
}

TEST_CASE("LuaEngine rs.scene.addMesh builds finalized procedural meshes in memory",
          "[lua][script]") {
    rs::scene::Scene scene;
    rs::script::LuaEngine engine(scene);

    const auto res = engine.runString(R"lua(
        local matId = rs.scene.addMaterial({ name = "Cyan", albedo = {0.1, 0.8, 0.95}, roughness = 0.2 })
        local objId, meshId = rs.scene.addMesh({
            name = "ProceduralQuad",
            materialId = matId,
            position = {0.0, 0.0, 0.0},
            positions = {
                {-1.0, -1.0, 0.0},
                { 1.0, -1.0, 0.0},
                { 1.0,  1.0, 0.0},
                {-1.0,  1.0, 0.0},
            },
            normals = {
                {0.0, 0.0, 1.0},
                {0.0, 0.0, 1.0},
                {0.0, 0.0, 1.0},
                {0.0, 0.0, 1.0},
            },
            texCoords = {
                {0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0},
            },
            indices = { 0, 1, 2, 0, 2, 3 },
        })
        assert(objId > 0 and meshId > 0)

        rs.camera.lookAt({0.0, 0.0, 3.0}, {0.0, 0.0, 0.0})
        local h = rs.scene.health()
        assert(h.objectCount == 1 and h.meshCount == 1 and #h.warnings == 0)
        assert(h.objects[1].vertexCount == 4 and h.objects[1].triangleCount == 2)

        local tr = rs.render.tracePixel(16, 16, { width = 32, height = 32 })
        assert(#tr.bounces >= 1 and tr.bounces[1].hit and tr.bounces[1].objectId == objId)
        assert(tr.bounces[1].objectName == "ProceduralQuad")

        -- Validation errors
        assert(not pcall(rs.scene.addMesh, { positions = {{0,0,0},{1,0,0},{0,1,0}}, indices = {0, 1, 9} }))
        assert(not pcall(rs.scene.addMesh, { positions = {{0,0,0},{1,0,0},{0,1,0}}, indices = {0, 1} }))
        assert(not pcall(rs.scene.addMesh, { positions = {{0,0,0},{1,0,0},{0,1,0}}, normals = {{0,1,0}}, indices = {0, 1, 2} }))
    )lua");
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
    REQUIRE(scene.meshes().size() == 1u);
    REQUIRE(scene.objects().size() == 1u);
}

TEST_CASE("LuaEngine rs.scene.renderSettings and setRenderSettings persist cleanly",
          "[lua][script]") {
    TempDirGuard tmp("rendersettings");
    const std::string projPath = rs::io::pathToUtf8Safe(tmp.dir / "baked.raysplitter");

    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const std::string script = "local projPath = [[" + projPath + "]]\n" +
                               R"lua(
            rs.scene.setRenderSettings({
                width = 1920,
                height = 1080,
                exposure = 1.35,
                acesToneMap = true,
                enableDof = true,
                aperture = 0.05,
                focusDistance = 5.2,
                pathTracer = {
                    samplesPerPixel = 128,
                    maxBounces = 12,
                    enableDenoise = true,
                    denoisePasses = 4,
                },
                whitted = {
                    samplesPerPixel = 8,
                    maxDepth = 6,
                    enableSoftShadows = true,
                },
            })

            local rs0 = rs.scene.renderSettings()
            assert(rs0.width == 1920 and rs0.height == 1080)
            assert(math.abs(rs0.exposure - 1.35) < 1e-4)
            assert(rs0.pathTracer.samplesPerPixel == 128 and rs0.pathTracer.maxBounces == 12)
            assert(rs0.pathTracer.enableDenoise == true and rs0.pathTracer.denoisePasses == 4)
            assert(rs0.whitted.samplesPerPixel == 8 and rs0.whitted.maxDepth == 6)

            rs.scene.save(projPath)
            rs.scene.reset()
            rs.scene.load(projPath)

            local rs1 = rs.scene.renderSettings()
            assert(rs1.width == 1920 and rs1.height == 1080)
            assert(math.abs(rs1.exposure - 1.35) < 1e-4)
            assert(rs1.pathTracer.maxBounces == 12 and rs1.pathTracer.enableDenoise == true)
            assert(rs1.whitted.maxDepth == 6)

            assert(not pcall(rs.scene.setRenderSettings, { exposure = -1.0 }))
            assert(not pcall(rs.scene.setRenderSettings, { pathTracer = "bad" }))
        )lua";

    const auto res = engine.runString(script);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
}

TEST_CASE("LuaEngine rs.render.tracePixels batch matches single tracePixel identically",
          "[lua][script]") {
    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const auto res = engine.runString(R"lua(
        local coords = { {0, 0}, {32, 24}, {40, 24}, {63, 47} }
        local batch = rs.render.tracePixels(coords, { width = 64, height = 48, sampleIndex = 3, bounces = 6 })
        assert(#batch == #coords)

        for i, c in ipairs(coords) do
            local single = rs.render.tracePixel(c[1], c[2], { width = 64, height = 48, sampleIndex = 3, bounces = 6 })
            local b = batch[i]
            assert(b.px == single.px and b.py == single.py)
            assert(b.terminatedReason == single.terminatedReason)
            assert(#b.bounces == #single.bounces)
            assert(math.abs(b.finalRadiance[1] - single.finalRadiance[1]) < 1e-5)
            assert(math.abs(b.finalRadiance[2] - single.finalRadiance[2]) < 1e-5)
            assert(math.abs(b.finalRadiance[3] - single.finalRadiance[3]) < 1e-5)
        end

        assert(#rs.render.tracePixels({}, { width = 64, height = 48 }) == 0)
        assert(not pcall(rs.render.tracePixels, { {999, 0} }, { width = 64, height = 48 }))
    )lua");
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
}

TEST_CASE("LuaEngine rs.scene.loadTexture and material texture slot bindings work end-to-end",
          "[lua][script]") {
    namespace fs = std::filesystem;
    const fs::path pngPath = fs::temp_directory_path() / "rs_lua_load_texture_test.png";
    std::error_code ec;
    fs::remove(pngPath, ec);

    // Save a tiny 4x4 bright cyan PNG via Framebuffer -> saveRgba8ToPng
    std::vector<uint8_t> pixels(4u * 4u * 4u, 255u);
    for (size_t i = 0; i < 16u; ++i) {
        pixels[i * 4u + 0u] = 20u;
        pixels[i * 4u + 1u] = 220u;
        pixels[i * 4u + 2u] = 255u;
        pixels[i * 4u + 3u] = 255u;
    }
    REQUIRE(rs::io::saveRgba8ToPng(4u, 4u, pixels, pngPath).isOk());

    rs::scene::Scene scene;
    rs::script::LuaEngine engine(scene);
    const std::string script = "local p = [=[" + pngPath.string() + "]=]\n" + R"lua(
        local tidSrgb = rs.scene.loadTexture(p)
        local tidLin = rs.scene.loadTexture(p, "linear")
        assert(tidSrgb > 0 and tidLin > tidSrgb)

        local mid = rs.scene.addMaterial({
            name = "TexturedGlow",
            albedo = {1, 1, 1},
            emission = {1, 1, 1},
            emissiveStrength = 5.0,
            normalStrength = 1.5,
            albedoTextureId = tidSrgb,
            normalTextureId = tidLin,
            metallicRoughnessTextureId = tidLin,
            emissiveTextureId = tidSrgb,
        })
        assert(mid > 0)

        -- Invalid texture ID and invalid colorSpace must error cleanly
        assert(not pcall(rs.scene.addMaterial, { emissiveTextureId = 999999 }))
        assert(not pcall(rs.scene.loadTexture, p, "bogus_space"))
    )lua";

    const auto res = engine.runString(script);
    fs::remove(pngPath, ec);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());

    REQUIRE(scene.textures().size() == 2u);
    const rs::scene::Material* mat = nullptr;
    for (const auto& m : scene.materials()) {
        if (m.name == "TexturedGlow") {
            mat = &m;
            break;
        }
    }
    REQUIRE(mat != nullptr);
    CHECK(mat->albedoTextureId.valid());
    CHECK(mat->normalTextureId.valid());
    CHECK(mat->metallicRoughnessTextureId.valid());
    CHECK(mat->emissiveTextureId.valid());
    CHECK(mat->normalStrength == Catch::Approx(1.5f));
}

TEST_CASE("LuaEngine rs.scene.addMaterial supports alphaMode, alphaCutoff, and opacity",
          "[lua][script][alpha]") {
    rs::scene::Scene scene;
    rs::script::LuaEngine engine(scene);

    const auto res = engine.runString(R"lua(
        local maskId = rs.scene.addMaterial({
            name = "CutoutLeaf",
            alphaMode = "mask",
            alphaCutoff = 0.35,
            opacity = 0.9,
        })
        assert(maskId > 0)

        local blendId = rs.scene.addMaterial({
            name = "GlassCurtain",
            alphaMode = "BLEND",
            opacity = 0.45,
        })
        assert(blendId > 0)

        local opaqueId = rs.scene.addMaterial({
            name = "SolidWall",
            alphaMode = "Opaque",
        })
        assert(opaqueId > 0)

        local defaultId = rs.scene.addMaterial({
            name = "DefaultAlpha",
        })
        assert(defaultId > 0)

        -- Invalid alphaMode / out-of-range alphaCutoff / opacity must error cleanly
        assert(not pcall(rs.scene.addMaterial, { alphaMode = "additive" }))
        assert(not pcall(rs.scene.addMaterial, { alphaMode = 42 }))
        assert(not pcall(rs.scene.addMaterial, { alphaCutoff = -0.1 }))
        assert(not pcall(rs.scene.addMaterial, { alphaCutoff = 1.5 }))
        assert(not pcall(rs.scene.addMaterial, { opacity = -0.05 }))
        assert(not pcall(rs.scene.addMaterial, { opacity = 1.25 }))
    )lua");
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());

    const auto findByName = [&](std::string_view name) -> const rs::scene::Material* {
        for (const auto& m : scene.materials()) {
            if (m.name == name) {
                return &m;
            }
        }
        return nullptr;
    };

    const auto* maskMat = findByName("CutoutLeaf");
    REQUIRE(maskMat != nullptr);
    CHECK(maskMat->alphaMode == rs::scene::AlphaMode::Mask);
    CHECK(maskMat->alphaCutoff == Catch::Approx(0.35f));
    CHECK(maskMat->opacity == Catch::Approx(0.9f));

    const auto* blendMat = findByName("GlassCurtain");
    REQUIRE(blendMat != nullptr);
    CHECK(blendMat->alphaMode == rs::scene::AlphaMode::Blend);
    CHECK(blendMat->alphaCutoff == Catch::Approx(0.5f));
    CHECK(blendMat->opacity == Catch::Approx(0.45f));

    const auto* opaqueMat = findByName("SolidWall");
    REQUIRE(opaqueMat != nullptr);
    CHECK(opaqueMat->alphaMode == rs::scene::AlphaMode::Opaque);
    CHECK(opaqueMat->alphaCutoff == Catch::Approx(0.5f));
    CHECK(opaqueMat->opacity == Catch::Approx(1.0f));

    const auto* defaultMat = findByName("DefaultAlpha");
    REQUIRE(defaultMat != nullptr);
    CHECK(defaultMat->alphaMode == rs::scene::AlphaMode::Opaque);
    CHECK(defaultMat->alphaCutoff == Catch::Approx(0.5f));
    CHECK(defaultMat->opacity == Catch::Approx(1.0f));
}

TEST_CASE("LuaEngine rs.scene.addMaterial supports sheen, iridescence, and extension textures",
          "[lua][script][sheen][iridescence]") {
    namespace fs = std::filesystem;
    const fs::path pngPath = fs::temp_directory_path() / "rs_lua_sheen_irid_test.png";
    std::error_code ec;
    fs::remove(pngPath, ec);

    std::vector<uint8_t> pixels(4u * 4u * 4u, 200u);
    REQUIRE(rs::io::saveRgba8ToPng(4u, 4u, pixels, pngPath).isOk());

    rs::scene::Scene scene;
    rs::script::LuaEngine engine(scene);
    const std::string script = "local p = [=[" + pngPath.string() + "]=]\n" + R"lua(
        local tidSrgb = rs.scene.loadTexture(p, "srgb")
        local tidLin = rs.scene.loadTexture(p, "linear")
        assert(tidSrgb > 0 and tidLin > tidSrgb)

        local velvetId = rs.scene.addMaterial({
            name = "LuaVelvet",
            sheenColor = {0.85, 0.35, 0.55},
            sheenRoughness = 0.28,
            sheenColorTextureId = tidSrgb,
            sheenRoughnessTextureId = tidLin,
        })
        assert(velvetId > 0)

        local filmId = rs.scene.addMaterial({
            name = "LuaThinFilm",
            iridescence = 0.9,
            iridescenceIor = 1.6,
            iridescenceThicknessMin = 150.0,
            iridescenceThicknessMax = 650.0,
            iridescenceTextureId = tidLin,
            iridescenceThicknessTextureId = tidLin,
        })
        assert(filmId > 0)

        local defaultId = rs.scene.addMaterial({
            name = "LuaDefaultSheenIrid",
        })
        assert(defaultId > 0)

        -- Out-of-range scalars and unknown texture IDs must fail cleanly
        assert(not pcall(rs.scene.addMaterial, { sheenRoughness = 0.0 }))
        assert(not pcall(rs.scene.addMaterial, { sheenRoughness = 1.2 }))
        assert(not pcall(rs.scene.addMaterial, { iridescence = -0.1 }))
        assert(not pcall(rs.scene.addMaterial, { iridescence = 1.1 }))
        assert(not pcall(rs.scene.addMaterial, { iridescenceIor = 0.8 }))
        assert(not pcall(rs.scene.addMaterial, { iridescenceIor = 3.5 }))
        assert(not pcall(rs.scene.addMaterial, { iridescenceThicknessMin = -5.0 }))
        assert(not pcall(rs.scene.addMaterial, { iridescenceThicknessMax = 2500.0 }))
        assert(not pcall(rs.scene.addMaterial, { sheenColorTextureId = 999999 }))
        assert(not pcall(rs.scene.addMaterial, { sheenRoughnessTextureId = 999999 }))
        assert(not pcall(rs.scene.addMaterial, { iridescenceTextureId = 999999 }))
        assert(not pcall(rs.scene.addMaterial, { iridescenceThicknessTextureId = 999999 }))
    )lua";

    const auto res = engine.runString(script);
    fs::remove(pngPath, ec);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());

    const auto findByName = [&](std::string_view name) -> const rs::scene::Material* {
        for (const auto& m : scene.materials()) {
            if (m.name == name) {
                return &m;
            }
        }
        return nullptr;
    };

    const auto* velvet = findByName("LuaVelvet");
    REQUIRE(velvet != nullptr);
    CHECK(velvet->sheenColor.r == Catch::Approx(0.85f));
    CHECK(velvet->sheenColor.g == Catch::Approx(0.35f));
    CHECK(velvet->sheenColor.b == Catch::Approx(0.55f));
    CHECK(velvet->sheenRoughness == Catch::Approx(0.28f));
    CHECK(velvet->sheenColorTextureId.valid());
    CHECK(velvet->sheenRoughnessTextureId.valid());

    const auto* film = findByName("LuaThinFilm");
    REQUIRE(film != nullptr);
    CHECK(film->iridescence == Catch::Approx(0.9f));
    CHECK(film->iridescenceIor == Catch::Approx(1.6f));
    CHECK(film->iridescenceThicknessMin == Catch::Approx(150.0f));
    CHECK(film->iridescenceThicknessMax == Catch::Approx(650.0f));
    CHECK(film->iridescenceTextureId.valid());
    CHECK(film->iridescenceThicknessTextureId.valid());

    const auto* def = findByName("LuaDefaultSheenIrid");
    REQUIRE(def != nullptr);
    CHECK(def->sheenColor.r == 0.0f);
    CHECK(def->sheenColor.g == 0.0f);
    CHECK(def->sheenColor.b == 0.0f);
    CHECK(def->sheenRoughness == Catch::Approx(0.5f));
    CHECK(def->iridescence == 0.0f);
    CHECK(def->iridescenceIor == Catch::Approx(1.3f));
    CHECK(def->iridescenceThicknessMin == Catch::Approx(100.0f));
    CHECK(def->iridescenceThicknessMax == Catch::Approx(400.0f));
    CHECK_FALSE(def->sheenColorTextureId.valid());
    CHECK_FALSE(def->sheenRoughnessTextureId.valid());
    CHECK_FALSE(def->iridescenceTextureId.valid());
    CHECK_FALSE(def->iridescenceThicknessTextureId.valid());
}

TEST_CASE("LuaEngine rs.scene.addMaterial supports dispersion and mediumPriority",
          "[lua][script][dispersion][nested_dielectrics]") {
    rs::scene::Scene scene;
    rs::script::LuaEngine engine(scene);
    const std::string script = R"lua(
        local prismId = rs.scene.addMaterial({
            name = "LuaPrism",
            transmission = 1.0,
            ior = 1.62,
            dispersion = 0.55,
            mediumPriority = 12,
        })
        assert(prismId > 0)

        local bubbleId = rs.scene.addMaterial({
            name = "LuaBubble",
            transmission = 1.0,
            ior = 1.0,
            dispersion = 5.0,
            mediumPriority = -100,
        })
        assert(bubbleId > 0)

        local topId = rs.scene.addMaterial({
            name = "LuaTopPriority",
            dispersion = 0.0,
            mediumPriority = 100,
        })
        assert(topId > 0)

        local defaultId = rs.scene.addMaterial({
            name = "LuaDefaultDispersion",
        })
        assert(defaultId > 0)

        -- Invalid dispersion and mediumPriority values must fail cleanly
        assert(not pcall(rs.scene.addMaterial, { dispersion = -0.01 }))
        assert(not pcall(rs.scene.addMaterial, { dispersion = 5.01 }))
        assert(not pcall(rs.scene.addMaterial, { dispersion = 0/0 }))
        assert(not pcall(rs.scene.addMaterial, { dispersion = 1/0 }))
        assert(not pcall(rs.scene.addMaterial, { dispersion = "0.5" }))
        assert(not pcall(rs.scene.addMaterial, { mediumPriority = -101 }))
        assert(not pcall(rs.scene.addMaterial, { mediumPriority = 101 }))
        assert(not pcall(rs.scene.addMaterial, { mediumPriority = 1.5 }))
        assert(not pcall(rs.scene.addMaterial, { mediumPriority = 0/0 }))
        assert(not pcall(rs.scene.addMaterial, { mediumPriority = "10" }))
        assert(not pcall(rs.scene.addMaterial, { mediumPriority = true }))
    )lua";

    const auto res = engine.runString(script);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());

    const auto findByName = [&](std::string_view name) -> const rs::scene::Material* {
        for (const auto& m : scene.materials()) {
            if (m.name == name) {
                return &m;
            }
        }
        return nullptr;
    };

    const auto* prism = findByName("LuaPrism");
    REQUIRE(prism != nullptr);
    CHECK(prism->dispersion == Catch::Approx(0.55f));
    CHECK(prism->mediumPriority == 12);

    const auto* bubble = findByName("LuaBubble");
    REQUIRE(bubble != nullptr);
    CHECK(bubble->dispersion == Catch::Approx(5.0f));
    CHECK(bubble->mediumPriority == -100);

    const auto* top = findByName("LuaTopPriority");
    REQUIRE(top != nullptr);
    CHECK(top->dispersion == 0.0f);
    CHECK(top->mediumPriority == 100);

    const auto* def = findByName("LuaDefaultDispersion");
    REQUIRE(def != nullptr);
    CHECK(def->dispersion == 0.0f);
    CHECK(def->mediumPriority == 0);
}

TEST_CASE("LuaEngine rs.scene.addMaterial supports subsurface scattering fields",
          "[lua][script][sss]") {
    rs::scene::Scene scene;
    rs::script::LuaEngine engine(scene);
    const std::string script = R"lua(
        local waxId = rs.scene.addMaterial({
            name = "LuaWax",
            albedo = {0.95, 0.85, 0.72},
            subsurfaceWeight = 0.75,
            subsurfaceRadius = {1.4, 0.35, 0.15},
            subsurfaceAnisotropy = 0.45,
        })
        assert(waxId > 0)

        local boundsLowId = rs.scene.addMaterial({
            name = "LuaBoundsLow",
            subsurfaceWeight = 0.0,
            subsurfaceRadius = {0.001, 0.001, 0.001},
            subsurfaceAnisotropy = -0.9,
        })
        assert(boundsLowId > 0)

        local boundsHighId = rs.scene.addMaterial({
            name = "LuaBoundsHigh",
            subsurfaceWeight = 1.0,
            subsurfaceRadius = {100.0, 50.0, 0.001},
            subsurfaceAnisotropy = 0.9,
        })
        assert(boundsHighId > 0)

        local defaultId = rs.scene.addMaterial({
            name = "LuaDefaultSSS",
        })
        assert(defaultId > 0)

        -- Invalid SSS values must fail cleanly
        assert(not pcall(rs.scene.addMaterial, { subsurfaceWeight = -0.01 }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceWeight = 1.01 }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceWeight = 0/0 }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceWeight = 1/0 }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceWeight = "0.5" }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceRadius = {0.0, 0.2, 0.1} }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceRadius = {0.0005, 0.2, 0.1} }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceRadius = {-1.0, 0.2, 0.1} }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceRadius = {100.1, 0.2, 0.1} }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceRadius = {0/0, 0.2, 0.1} }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceRadius = {1/0, 0.2, 0.1} }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceRadius = {1.0, 0.2} }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceRadius = "bad" }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceAnisotropy = -0.91 }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceAnisotropy = 0.91 }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceAnisotropy = 0/0 }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceAnisotropy = 1/0 }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceAnisotropy = "0.2" }))
        assert(not pcall(rs.scene.addMaterial, { subsurfaceAnisotropy = true }))
    )lua";

    const auto res = engine.runString(script);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());

    const auto findByName = [&](std::string_view name) -> const rs::scene::Material* {
        for (const auto& m : scene.materials()) {
            if (m.name == name) {
                return &m;
            }
        }
        return nullptr;
    };

    const auto* wax = findByName("LuaWax");
    REQUIRE(wax != nullptr);
    CHECK(wax->subsurfaceWeight == Catch::Approx(0.75f));
    CHECK(wax->subsurfaceRadius.x == Catch::Approx(1.4f));
    CHECK(wax->subsurfaceRadius.y == Catch::Approx(0.35f));
    CHECK(wax->subsurfaceRadius.z == Catch::Approx(0.15f));
    CHECK(wax->subsurfaceAnisotropy == Catch::Approx(0.45f));

    const auto* low = findByName("LuaBoundsLow");
    REQUIRE(low != nullptr);
    CHECK(low->subsurfaceWeight == 0.0f);
    CHECK(low->subsurfaceRadius.x == Catch::Approx(0.001f));
    CHECK(low->subsurfaceRadius.y == Catch::Approx(0.001f));
    CHECK(low->subsurfaceRadius.z == Catch::Approx(0.001f));
    CHECK(low->subsurfaceAnisotropy == Catch::Approx(-0.9f));

    const auto* high = findByName("LuaBoundsHigh");
    REQUIRE(high != nullptr);
    CHECK(high->subsurfaceWeight == Catch::Approx(1.0f));
    CHECK(high->subsurfaceRadius.x == Catch::Approx(100.0f));
    CHECK(high->subsurfaceRadius.y == Catch::Approx(50.0f));
    CHECK(high->subsurfaceRadius.z == Catch::Approx(0.001f));
    CHECK(high->subsurfaceAnisotropy == Catch::Approx(0.9f));

    const auto* def = findByName("LuaDefaultSSS");
    REQUIRE(def != nullptr);
    CHECK(def->subsurfaceWeight == 0.0f);
    CHECK(def->subsurfaceRadius.x == Catch::Approx(1.0f));
    CHECK(def->subsurfaceRadius.y == Catch::Approx(0.2f));
    CHECK(def->subsurfaceRadius.z == Catch::Approx(0.1f));
    CHECK(def->subsurfaceAnisotropy == 0.0f);
}

TEST_CASE("LuaEngine exposes, validates, and persists PathTracer volumetric scattering settings",
          "[lua][script][volumetric]") {
    TempDirGuard tmp("lua_volumetric_pt");
    const std::string projPath = rs::io::pathToUtf8Safe(tmp.dir / "volumetric.raysplitter");

    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const std::string script = "local projPath = [[" + projPath + "]]\n" +
                               R"lua(
        -- 1. Verify safe defaults before any mutation
        local def = rs.scene.renderSettings().pathTracer
        assert(def.enableVolumetricFog == false)
        assert(math.abs(def.volumeScatterAlbedo[1] - 0.85) < 1e-4)
        assert(math.abs(def.volumeScatterAlbedo[2] - 0.88) < 1e-4)
        assert(math.abs(def.volumeScatterAlbedo[3] - 0.92) < 1e-4)
        assert(math.abs(def.volumeAnisotropy - 0.55) < 1e-4)
        assert(math.abs(def.volumeHeightFalloff - 0.0) < 1e-4)
        assert(math.abs(def.volumeBaseHeight - 0.0) < 1e-4)
        assert(math.abs(def.volumeNoiseStrength - 0.0) < 1e-4)
        assert(math.abs(def.volumeNoiseScale - 0.5) < 1e-4)
        assert(def.maxVolumeBounces == 4)

        -- 2. Set all 8 volumetric fields and verify getter + .raysplitter persistence
        rs.scene.setRenderSettings({
            enableFog = true,
            fogDensity = 0.08,
            pathTracer = {
                enableVolumetricFog = true,
                volumeScatterAlbedo = {0.72, 0.81, 0.95},
                volumeAnisotropy = -0.35,
                volumeHeightFalloff = 1.25,
                volumeBaseHeight = -4.5,
                volumeNoiseStrength = 0.6,
                volumeNoiseScale = 2.25,
                maxVolumeBounces = 9,
            },
        })

        local pt0 = rs.scene.renderSettings().pathTracer
        assert(pt0.enableVolumetricFog == true)
        assert(math.abs(pt0.volumeScatterAlbedo[1] - 0.72) < 1e-4)
        assert(math.abs(pt0.volumeScatterAlbedo[2] - 0.81) < 1e-4)
        assert(math.abs(pt0.volumeScatterAlbedo[3] - 0.95) < 1e-4)
        assert(math.abs(pt0.volumeAnisotropy - (-0.35)) < 1e-4)
        assert(math.abs(pt0.volumeHeightFalloff - 1.25) < 1e-4)
        assert(math.abs(pt0.volumeBaseHeight - (-4.5)) < 1e-4)
        assert(math.abs(pt0.volumeNoiseStrength - 0.6) < 1e-4)
        assert(math.abs(pt0.volumeNoiseScale - 2.25) < 1e-4)
        assert(pt0.maxVolumeBounces == 9)

        rs.scene.save(projPath)
        rs.scene.reset()
        rs.scene.load(projPath)

        local pt1 = rs.scene.renderSettings().pathTracer
        assert(pt1.enableVolumetricFog == true)
        assert(math.abs(pt1.volumeScatterAlbedo[1] - 0.72) < 1e-4)
        assert(math.abs(pt1.volumeScatterAlbedo[2] - 0.81) < 1e-4)
        assert(math.abs(pt1.volumeScatterAlbedo[3] - 0.95) < 1e-4)
        assert(math.abs(pt1.volumeAnisotropy - (-0.35)) < 1e-4)
        assert(math.abs(pt1.volumeHeightFalloff - 1.25) < 1e-4)
        assert(math.abs(pt1.volumeBaseHeight - (-4.5)) < 1e-4)
        assert(math.abs(pt1.volumeNoiseStrength - 0.6) < 1e-4)
        assert(math.abs(pt1.volumeNoiseScale - 2.25) < 1e-4)
        assert(pt1.maxVolumeBounces == 9)

        -- 3. Valid boundary values succeed cleanly
        rs.scene.setRenderSettings({
            pathTracer = {
                volumeScatterAlbedo = {0.0, 0.5, 0.99},
                volumeAnisotropy = -0.9,
                volumeHeightFalloff = 5.0,
                volumeBaseHeight = -1000.0,
                volumeNoiseStrength = 1.0,
                volumeNoiseScale = 0.01,
                maxVolumeBounces = 1,
            },
        })
        rs.scene.setRenderSettings({
            pathTracer = {
                volumeAnisotropy = 0.9,
                volumeHeightFalloff = 0.0,
                volumeBaseHeight = 1000.0,
                volumeNoiseStrength = 0.0,
                volumeNoiseScale = 50.0,
                maxVolumeBounces = 16,
            },
        })

        -- 4. Out-of-range, non-finite, and wrong-type values must fail cleanly
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { enableVolumetricFog = "yes" } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeScatterAlbedo = {-0.01, 0.5, 0.5} } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeScatterAlbedo = {0.5, 1.0, 0.5} } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeScatterAlbedo = {0/0, 0.5, 0.5} } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeScatterAlbedo = {0.5, 0.5} } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeAnisotropy = -0.91 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeAnisotropy = 0.91 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeAnisotropy = 0/0 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeHeightFalloff = -0.1 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeHeightFalloff = 5.01 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeBaseHeight = -1001.0 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeBaseHeight = 1001.0 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeNoiseStrength = -0.01 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeNoiseStrength = 1.01 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeNoiseScale = 0.005 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { volumeNoiseScale = 50.1 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { maxVolumeBounces = 0 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { maxVolumeBounces = 17 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { maxVolumeBounces = 2.5 } }))

        -- 5. rs.render.render supports volumetricFog boolean override and rejects non-booleans
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, volumetricFog = "yes" }))
        local volImg = rs.render.render({
            engine = "pathtracer_cpu",
            width = 16,
            height = 16,
            spp = 1,
            bounces = 2,
            fog = true,
            volumetricFog = true,
        })
        assert(volImg:width() == 16 and volImg:height() == 16)
        assert(volImg:stats().nanInfPixels == 0)
    )lua";

    const auto res = engine.runString(script);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
}

TEST_CASE("LuaEngine exposes, validates, and persists PathTracer caustic photon map settings",
          "[lua][script][caustics]") {
    TempDirGuard tmp("lua_caustics_pt");
    const std::string projPath = rs::io::pathToUtf8Safe(tmp.dir / "caustics.raysplitter");

    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const std::string script = "local projPath = [[" + projPath + "]]\n" +
                               R"lua(
        -- 1. Verify safe defaults before any mutation
        local def = rs.scene.renderSettings().pathTracer
        assert(def.enableCaustics == false)
        assert(def.causticPhotonCount == 100000)
        assert(math.abs(def.causticGatherRadius - 0.08) < 1e-4)
        assert(math.abs(def.causticIntensity - 1.0) < 1e-4)

        -- 2. Set all 4 caustic fields and verify getter + .raysplitter persistence
        rs.scene.setRenderSettings({
            pathTracer = {
                enableCaustics = true,
                causticPhotonCount = 250000,
                causticGatherRadius = 0.125,
                causticIntensity = 1.75,
            },
        })

        local pt0 = rs.scene.renderSettings().pathTracer
        assert(pt0.enableCaustics == true)
        assert(pt0.causticPhotonCount == 250000)
        assert(math.abs(pt0.causticGatherRadius - 0.125) < 1e-4)
        assert(math.abs(pt0.causticIntensity - 1.75) < 1e-4)

        rs.scene.save(projPath)
        rs.scene.reset()
        rs.scene.load(projPath)

        local pt1 = rs.scene.renderSettings().pathTracer
        assert(pt1.enableCaustics == true)
        assert(pt1.causticPhotonCount == 250000)
        assert(math.abs(pt1.causticGatherRadius - 0.125) < 1e-4)
        assert(math.abs(pt1.causticIntensity - 1.75) < 1e-4)

        -- 3. Valid boundary values succeed cleanly
        rs.scene.setRenderSettings({
            pathTracer = {
                causticPhotonCount = 1000,
                causticGatherRadius = 0.005,
                causticIntensity = 0.0,
            },
        })
        rs.scene.setRenderSettings({
            pathTracer = {
                causticPhotonCount = 2000000,
                causticGatherRadius = 2.0,
                causticIntensity = 5.0,
            },
        })

        -- 4. Out-of-range, non-finite, and wrong-type values must fail cleanly
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { enableCaustics = "yes" } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { causticPhotonCount = 999 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { causticPhotonCount = 2000001 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { causticPhotonCount = 1000.5 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { causticGatherRadius = 0.004 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { causticGatherRadius = 2.01 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { causticGatherRadius = 0/0 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { causticIntensity = -0.01 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { causticIntensity = 5.01 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { causticIntensity = math.huge } }))

        -- 5. rs.render.render supports caustic overrides and rejects invalid inputs
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, caustics = "yes" }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, causticPhotons = 500 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, causticPhotons = 2000001 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, causticPhotons = 1000.5 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, causticRadius = 0.001 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, causticRadius = 2.5 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, causticRadius = 0/0 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, causticIntensity = -0.1 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, causticIntensity = 5.5 }))

        local causticImg = rs.render.render({
            engine = "pathtracer_cpu",
            width = 16,
            height = 16,
            spp = 1,
            bounces = 2,
            caustics = true,
            causticPhotons = 1000,
            causticRadius = 0.1,
            causticIntensity = 1.25,
        })
        assert(causticImg:width() == 16 and causticImg:height() == 16)
        assert(causticImg:stats().nanInfPixels == 0)
    )lua";

    const auto res = engine.runString(script);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
}

TEST_CASE("LuaEngine exposes, validates, and persists PathTracer ReSTIR DI settings",
          "[lua][script][restir]") {
    TempDirGuard tmp("lua_restir_di_pt");
    const std::string projPath = rs::io::pathToUtf8Safe(tmp.dir / "restir_di.raysplitter");

    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const std::string script = "local projPath = [[" + projPath + "]]\n" +
                               R"lua(
        -- 1. Verify safe defaults before any mutation
        local def = rs.scene.renderSettings().pathTracer
        assert(def.enableRestirDi == false)
        assert(def.restirCandidates == 16)
        assert(def.restirSpatialPasses == 1)

        -- 2. Set all 3 ReSTIR DI fields and verify getter + .raysplitter persistence
        rs.scene.setRenderSettings({
            pathTracer = {
                enableRestirDi = true,
                restirCandidates = 32,
                restirSpatialPasses = 2,
            },
        })

        local pt0 = rs.scene.renderSettings().pathTracer
        assert(pt0.enableRestirDi == true)
        assert(pt0.restirCandidates == 32)
        assert(pt0.restirSpatialPasses == 2)

        rs.scene.save(projPath)
        rs.scene.reset()
        rs.scene.load(projPath)

        local pt1 = rs.scene.renderSettings().pathTracer
        assert(pt1.enableRestirDi == true)
        assert(pt1.restirCandidates == 32)
        assert(pt1.restirSpatialPasses == 2)

        -- 3. Valid boundary values succeed cleanly
        rs.scene.setRenderSettings({
            pathTracer = {
                restirCandidates = 4,
                restirSpatialPasses = 0,
            },
        })
        local ptMin = rs.scene.renderSettings().pathTracer
        assert(ptMin.restirCandidates == 4)
        assert(ptMin.restirSpatialPasses == 0)

        rs.scene.setRenderSettings({
            pathTracer = {
                restirCandidates = 64,
                restirSpatialPasses = 3,
            },
        })
        local ptMax = rs.scene.renderSettings().pathTracer
        assert(ptMax.restirCandidates == 64)
        assert(ptMax.restirSpatialPasses == 3)

        -- 4. Out-of-range, non-integer, and wrong-type values must fail cleanly
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { enableRestirDi = "yes" } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { enableRestirDi = 1 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { restirCandidates = 3 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { restirCandidates = 65 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { restirCandidates = 16.5 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { restirCandidates = "16" } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { restirSpatialPasses = -1 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { restirSpatialPasses = 4 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { restirSpatialPasses = 1.5 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { restirSpatialPasses = "1" } }))

        -- 5. rs.render.render supports ReSTIR DI overrides and rejects invalid inputs
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, restirDi = "yes" }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, restirDi = 1 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, restirCandidates = 3 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, restirCandidates = 65 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, restirCandidates = 8.5 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, restirSpatialPasses = -1 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, restirSpatialPasses = 4 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, restirSpatialPasses = 1.5 }))

        local restirImg = rs.render.render({
            engine = "pathtracer_cpu",
            width = 16,
            height = 16,
            spp = 1,
            bounces = 2,
            restirDi = true,
            restirCandidates = 8,
            restirSpatialPasses = 1,
        })
        assert(restirImg:width() == 16 and restirImg:height() == 16)
        assert(restirImg:stats().nanInfPixels == 0)

        local risOnlyImg = rs.render.render({
            engine = "pathtracer_cpu",
            width = 16,
            height = 16,
            spp = 1,
            bounces = 2,
            restirDi = true,
            restirCandidates = 4,
            restirSpatialPasses = 0,
        })
        assert(risOnlyImg:width() == 16 and risOnlyImg:height() == 16)
        assert(risOnlyImg:stats().nanInfPixels == 0)
    )lua";

    const auto res = engine.runString(script);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
}

TEST_CASE("LuaEngine exposes, validates, and persists PathTracer online path guiding settings",
          "[lua][script][path_guiding]") {
    TempDirGuard tmp("lua_path_guiding_pt");
    const std::string projPath = rs::io::pathToUtf8Safe(tmp.dir / "path_guiding.raysplitter");

    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);

    const std::string script = "local projPath = [[" + projPath + "]]\n" +
                               R"lua(
        -- 1. Verify safe defaults before any mutation
        local def = rs.scene.renderSettings().pathTracer
        assert(def.enablePathGuiding == false)
        assert(math.abs(def.guidingProbability - 0.5) < 1e-4)
        assert(def.guidingTrainingSpp == 4)

        -- 2. Set all 3 path guiding fields and verify getter + .raysplitter persistence
        rs.scene.setRenderSettings({
            pathTracer = {
                enablePathGuiding = true,
                guidingProbability = 0.65,
                guidingTrainingSpp = 8,
            },
        })

        local pt0 = rs.scene.renderSettings().pathTracer
        assert(pt0.enablePathGuiding == true)
        assert(math.abs(pt0.guidingProbability - 0.65) < 1e-4)
        assert(pt0.guidingTrainingSpp == 8)

        rs.scene.save(projPath)
        rs.scene.reset()
        rs.scene.load(projPath)

        local pt1 = rs.scene.renderSettings().pathTracer
        assert(pt1.enablePathGuiding == true)
        assert(math.abs(pt1.guidingProbability - 0.65) < 1e-4)
        assert(pt1.guidingTrainingSpp == 8)

        -- 3. Valid boundary values succeed cleanly
        rs.scene.setRenderSettings({
            pathTracer = {
                guidingProbability = 0.1,
                guidingTrainingSpp = 1,
            },
        })
        local ptMin = rs.scene.renderSettings().pathTracer
        assert(math.abs(ptMin.guidingProbability - 0.1) < 1e-4)
        assert(ptMin.guidingTrainingSpp == 1)

        rs.scene.setRenderSettings({
            pathTracer = {
                guidingProbability = 0.85,
                guidingTrainingSpp = 16,
            },
        })
        local ptMax = rs.scene.renderSettings().pathTracer
        assert(math.abs(ptMax.guidingProbability - 0.85) < 1e-4)
        assert(ptMax.guidingTrainingSpp == 16)

        -- 4. Out-of-range, non-finite, non-integer, and wrong-type values must fail cleanly
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { enablePathGuiding = "yes" } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { enablePathGuiding = 1 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { guidingProbability = 0.09 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { guidingProbability = 0.86 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { guidingProbability = 0/0 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { guidingProbability = math.huge } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { guidingProbability = "0.5" } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { guidingTrainingSpp = 0 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { guidingTrainingSpp = 17 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { guidingTrainingSpp = 4.5 } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { guidingTrainingSpp = "4" } }))

        -- 5. rs.render.render supports path guiding overrides and rejects invalid inputs
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, pathGuiding = "yes" }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, pathGuiding = 1 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, guidingProbability = 0.05 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, guidingProbability = 0.9 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, guidingProbability = 0/0 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, guidingTrainingSpp = 0 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, guidingTrainingSpp = 17 }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, guidingTrainingSpp = 2.5 }))

        local guidedImg = rs.render.render({
            engine = "pathtracer_cpu",
            width = 16,
            height = 16,
            spp = 1,
            bounces = 2,
            pathGuiding = true,
            guidingProbability = 0.6,
            guidingTrainingSpp = 2,
        })
        assert(guidedImg:width() == 16 and guidedImg:height() == 16)
        assert(guidedImg:stats().nanInfPixels == 0)
    )lua";

    const auto res = engine.runString(script);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
}

TEST_CASE("Lua scripting exposes pluggable denoiser backends and validation",
          "[script][lua][pathtracer][denoiser]") {
    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    rs::script::LuaEngine engine(scene);
    const char* script = R"lua(
        -- 1. rs.render.denoisers() lists svgf, metalfx, oidn with svgf always available
        local denoisers = rs.render.denoisers()
        assert(#denoisers == 3)
        local byId = {}
        for _, d in ipairs(denoisers) do
            assert(type(d.id) == "string" and type(d.displayName) == "string" and type(d.available) == "boolean")
            byId[d.id] = d
        end
        assert(byId.svgf ~= nil and byId.svgf.available == true)
        assert(byId.metalfx ~= nil)
        assert(byId.oidn ~= nil)

        -- 2. pathTracer.denoiserBackend defaults to "svgf" and round-trips through setRenderSettings
        assert(rs.scene.renderSettings().pathTracer.denoiserBackend == "svgf")
        rs.scene.setRenderSettings({ pathTracer = { enableDenoise = true, denoiserBackend = "metalfx" } })
        assert(rs.scene.renderSettings().pathTracer.denoiserBackend == "metalfx")
        rs.scene.setRenderSettings({ pathTracer = { denoiserBackend = "oidn" } })
        assert(rs.scene.renderSettings().pathTracer.denoiserBackend == "oidn")
        rs.scene.setRenderSettings({ pathTracer = { denoiserBackend = "svgf" } })
        assert(rs.scene.renderSettings().pathTracer.denoiserBackend == "svgf")

        -- 3. Invalid denoiser backend strings / types are rejected cleanly
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { denoiserBackend = "bogus" } }))
        assert(not pcall(rs.scene.setRenderSettings, { pathTracer = { denoiserBackend = 42 } }))
        assert(not pcall(rs.render.render, { width = 16, height = 16, spp = 1, denoiser = "bogus" }))

        -- 4. rs.render.render accepts svgf, metalfx, and oidn (falling back to svgf gracefully if unavailable)
        rs.scene.addObject("sphere", { name = "Orb", position = {0, 0.5, 0} })
        rs.scene.addLight("point", { position = {3, 4, 3}, intensity = 25 })
        for _, backend in ipairs({ "svgf", "metalfx", "oidn" }) do
            local img = rs.render.render({
                engine = "pathtracer_cpu",
                width = 32,
                height = 32,
                spp = 2,
                bounces = 2,
                denoiser = backend,
            })
            assert(img:width() == 32 and img:height() == 32)
            assert(img:stats().nanInfPixels == 0)
        end
    )lua";

    const auto res = engine.runString(script);
    INFO((res.isErr() ? res.error() : std::string{}));
    REQUIRE(res.isOk());
}
