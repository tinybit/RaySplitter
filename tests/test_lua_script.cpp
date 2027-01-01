#include "core/log.hpp"
#include "io/io_utils.hpp"
#include "render/diagnostics.hpp"
#include "scene/scene.hpp"
#include "script/lua_engine.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <lua.hpp>
#include <string>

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
