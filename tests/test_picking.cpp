#include "scene/framebuffer.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

TEST_CASE("pickScene handles occlusion, visibility, proxies, and misses", "[picking]") {
    using rs::core::Ray;
    using rs::core::Transform;
    using rs::scene::LightType;
    using rs::scene::PickOptions;
    using rs::scene::PickResult;
    using rs::scene::pickScene;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::SelectionKind;

    Scene scene;
    scene.renderCamera().position = glm::vec3{0.0f, 3.0f, 0.0f};

    const auto frontId =
        scene.addObject(PrimitiveType::Sphere, "Front Sphere",
                        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
    const auto backId =
        scene.addObject(PrimitiveType::Box, "Back Box",
                        Transform{glm::vec3{0.0f, 0.0f, -4.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
    const auto lightId =
        scene.addLight(LightType::Point, "Key Light",
                       Transform{glm::vec3{4.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});

    SECTION("Front object occludes back object along the same ray") {
        const Ray ray{{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, -1.0f}};
        const PickResult res = pickScene(scene, ray);
        REQUIRE(res.hit());
        CHECK(res.selection.kind == SelectionKind::Object);
        CHECK(res.selection.id == frontId.value);
        CHECK(res.distance == Catch::Approx(4.5f).margin(1e-4f));
    }

    SECTION("Invisible front object is skipped so back object is picked") {
        scene.findObject(frontId)->visible = false;
        const Ray ray{{0.0f, 0.0f, 5.0f}, {0.0f, 0.0f, -1.0f}};
        const PickResult res = pickScene(scene, ray);
        REQUIRE(res.hit());
        CHECK(res.selection.kind == SelectionKind::Object);
        CHECK(res.selection.id == backId.value);
        CHECK(res.distance == Catch::Approx(8.5f).margin(1e-4f));
    }

    SECTION("Light proxy picking and includeLights option") {
        const Ray rayToLight{{4.0f, 0.0f, 5.0f}, {0.0f, 0.0f, -1.0f}};
        const PickResult hitLight = pickScene(scene, rayToLight);
        REQUIRE(hitLight.hit());
        CHECK(hitLight.selection.kind == SelectionKind::Light);
        CHECK(hitLight.selection.id == lightId.value);

        PickOptions noLights;
        noLights.includeLights = false;
        CHECK_FALSE(pickScene(scene, rayToLight, noLights).hit());
    }

    SECTION("Render camera proxy picking, includeRenderCamera flag, and no self-picking") {
        const Ray rayToCam{{0.0f, 3.0f, 5.0f}, {0.0f, 0.0f, -1.0f}};
        const PickResult hitCam = pickScene(scene, rayToCam);
        REQUIRE(hitCam.hit());
        CHECK(hitCam.selection.kind == SelectionKind::RenderCamera);

        PickOptions noCam;
        noCam.includeRenderCamera = false;
        CHECK_FALSE(pickScene(scene, rayToCam, noCam).hit());

        // Ray originating directly from renderCamera.position looking at Front Sphere must not
        // self-pick the camera proxy sphere.
        const Ray fromCam{
            scene.renderCamera().position,
            glm::normalize(glm::vec3{0.0f, 0.0f, 0.0f} - scene.renderCamera().position),
        };
        const PickResult fromCamPick = pickScene(scene, fromCam);
        REQUIRE(fromCamPick.hit());
        CHECK(fromCamPick.selection.kind == SelectionKind::Object);
        CHECK(fromCamPick.selection.id == frontId.value);
    }

    SECTION("Miss returns empty selection") {
        const Ray missRay{{0.0f, 10.0f, 5.0f}, {0.0f, 0.0f, -1.0f}};
        const PickResult res = pickScene(scene, missRay);
        CHECK_FALSE(res.hit());
        CHECK(res.selection.isEmpty());
        CHECK(res.selection.kind == SelectionKind::None);
    }
}

TEST_CASE("Scene default scene, duplication, material fallback, and ID sync", "[scene]") {
    using rs::scene::Scene;

    Scene scene = Scene::createDefaultScene();
    CHECK(scene.objects().size() >= 6);
    CHECK(scene.lights().size() >= 2);
    CHECK(scene.materials().size() >= 2);

    const auto firstObjId = scene.objects().front().id;
    const float origX = scene.objects().front().transform.position.x;
    const auto dupObjId = scene.duplicateObject(firstObjId);
    REQUIRE(dupObjId.valid());
    REQUIRE(dupObjId != firstObjId);
    CHECK(scene.findObject(dupObjId)->transform.position.x == Catch::Approx(origX + 0.5f));

    const auto firstLightId = scene.lights().front().id;
    const auto dupLightId = scene.duplicateLight(firstLightId);
    REQUIRE(dupLightId.valid());
    REQUIRE(dupLightId != firstLightId);

    // Missing material ID falls back safely to the default material.
    const rs::scene::Material& fallback = scene.resolveMaterial(rs::core::MaterialId{99999});
    CHECK(fallback.id == scene.materials().front().id);

    // syncIdCounters lifts next IDs above any manually injected high ID.
    rs::scene::SceneObject customObj;
    customObj.id = rs::core::ObjectId{42};
    customObj.name = "High ID";
    scene.objects().push_back(customObj);
    scene.syncIdCounters();
    const auto nextId = scene.addObject(rs::scene::PrimitiveType::Sphere);
    CHECK(nextId.value == 43);
}

TEST_CASE("Framebuffer linear-to-sRGB conversion and revision tracking", "[framebuffer]") {
    using rs::scene::Framebuffer;

    Framebuffer fb{4, 2};
    CHECK(fb.width() == 4);
    CHECK(fb.height() == 2);
    CHECK(fb.linearPixels().size() == 8);
    CHECK(fb.rgba8Pixels().size() == 32);

    const uint64_t rev0 = fb.revision();
    fb.clear(glm::vec3{0.0f, 1.0f, 0.5f});
    CHECK(fb.revision() > rev0);

    // Linear 0 -> 0, linear 1 -> 255, linear 0.5 -> sRGB ~188, alpha == 255.
    const auto pixels = fb.rgba8Pixels();
    CHECK(pixels[0] == 0);
    CHECK(pixels[1] == 255);
    CHECK(pixels[2] >= 186);
    CHECK(pixels[2] <= 190);
    CHECK(pixels[3] == 255);

    // Out-of-range linear values clamp cleanly without wraparound.
    fb.setPixelLinear(1, 0, glm::vec3{-0.5f, 2.5f, 0.0f});
    CHECK(fb.rgba8Pixels()[4] == 0);
    CHECK(fb.rgba8Pixels()[5] == 255);
    CHECK(fb.rgba8Pixels()[6] == 0);
    CHECK(fb.rgba8Pixels()[7] == 255);

    const uint64_t rev1 = fb.revision();
    fb.resolveToRgba8();
    CHECK(fb.revision() > rev1);
}
