#include "scene/framebuffer.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <span>
#include <vector>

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

TEST_CASE("Selection multi-object API and pruneInvalid", "[picking][selection]") {
    using rs::core::ObjectId;
    using rs::scene::LightType;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::Selection;
    using rs::scene::SelectionKind;

    Scene scene;
    const ObjectId id1 = scene.addObject(PrimitiveType::Sphere, "Obj 1");
    const ObjectId id2 = scene.addObject(PrimitiveType::Box, "Obj 2");
    const ObjectId id3 = scene.addObject(PrimitiveType::Cone, "Obj 3");
    const auto lightId = scene.addLight(LightType::Point, "Point Light");

    Selection sel{};
    CHECK(sel.isEmpty());
    CHECK(sel.selectedObjectCount() == 0u);
    CHECK_FALSE(sel.isMultiObject());
    CHECK(sel.selectedObjectIds().empty());

    SECTION("setSingleObject, addObject, toggleObject, and removeObject") {
        sel.setSingleObject(id1);
        CHECK(sel.kind == SelectionKind::Object);
        CHECK(sel.id == id1.value);
        CHECK(sel.selectedObjectCount() == 1u);
        CHECK_FALSE(sel.isMultiObject());
        CHECK(sel.isObjectSelected(id1));
        CHECK_FALSE(sel.isObjectSelected(id2));
        CHECK(sel.selectedObjectIds() == std::vector<ObjectId>{id1});

        // Invalid ID clears selection cleanly.
        sel.setSingleObject(ObjectId{});
        CHECK(sel.isEmpty());
        CHECK(sel.selectedObjectCount() == 0u);

        // addObject deduplicates and ignores invalid IDs.
        sel.addObject(id1);
        sel.addObject(id2);
        sel.addObject(id2);
        sel.addObject(ObjectId{});
        CHECK(sel.kind == SelectionKind::Object);
        CHECK(sel.selectedObjectCount() == 2u);
        CHECK(sel.isMultiObject());
        CHECK(sel.isObjectSelected(id1));
        CHECK(sel.isObjectSelected(id2));
        CHECK(sel.selectedObjectIds() == std::vector<ObjectId>{id1, id2});

        // toggleObject adds unselected and removes selected IDs.
        sel.toggleObject(id3);
        CHECK(sel.selectedObjectCount() == 3u);
        CHECK(sel.isObjectSelected(id3));

        sel.toggleObject(id2);
        CHECK(sel.selectedObjectCount() == 2u);
        CHECK_FALSE(sel.isObjectSelected(id2));
        CHECK(sel.isObjectSelected(id1));
        CHECK(sel.isObjectSelected(id3));

        // Removing the primary ID promotes a remaining extra ID.
        sel.removeObject(id1);
        CHECK(sel.kind == SelectionKind::Object);
        CHECK(sel.selectedObjectCount() == 1u);
        CHECK_FALSE(sel.isMultiObject());
        CHECK(sel.isObjectSelected(id3));
        CHECK_FALSE(sel.isObjectSelected(id1));

        // Toggling off the last object returns to SelectionKind::None.
        sel.toggleObject(id3);
        CHECK(sel.isEmpty());
        CHECK(sel.kind == SelectionKind::None);
        CHECK(sel.selectedObjectCount() == 0u);
    }

    SECTION("setObjects replaces, deduplicates, and ignores invalid IDs") {
        const std::array<ObjectId, 4> batch = {id3, ObjectId{}, id1, id3};
        sel.setObjects(batch);
        CHECK(sel.kind == SelectionKind::Object);
        CHECK(sel.selectedObjectCount() == 2u);
        CHECK(sel.isMultiObject());
        CHECK(sel.selectedObjectIds() == std::vector<ObjectId>{id3, id1});

        sel.setObjects(std::span<const ObjectId>{});
        CHECK(sel.isEmpty());
    }

    SECTION("pruneInvalid drops deleted objects and lights cleanly") {
        const std::array<ObjectId, 3> all = {id3, id1, id2};
        sel.setObjects(all);
        REQUIRE(sel.id == id3.value);

        // Delete both the primary selected object and one extra object.
        REQUIRE(scene.removeObject(id3));
        REQUIRE(scene.removeObject(id2));
        sel.pruneInvalid(scene);
        CHECK(sel.kind == SelectionKind::Object);
        CHECK(sel.selectedObjectCount() == 1u);
        CHECK_FALSE(sel.isMultiObject());
        CHECK(sel.isObjectSelected(id1));
        CHECK(sel.selectedObjectIds() == std::vector<ObjectId>{id1});

        // Deleting the last remaining selected object clears selection completely.
        REQUIRE(scene.removeObject(id1));
        sel.pruneInvalid(scene);
        CHECK(sel.isEmpty());

        // Light and RenderCamera pruning behavior.
        sel = Selection{SelectionKind::Light, lightId.value};
        sel.pruneInvalid(scene);
        CHECK(sel.kind == SelectionKind::Light);
        REQUIRE(scene.removeLight(lightId));
        sel.pruneInvalid(scene);
        CHECK(sel.isEmpty());

        sel = Selection{SelectionKind::RenderCamera, 0};
        sel.pruneInvalid(scene);
        CHECK(sel.kind == SelectionKind::RenderCamera);
    }
}

TEST_CASE("pickObjectsInScreenRect supports perspective, ortho, floor planes, and visibility",
          "[picking][marquee]") {
    using rs::core::ObjectId;
    using rs::core::Transform;
    using rs::scene::Camera;
    using rs::scene::pickObjectsInScreenRect;
    using rs::scene::PrimitiveType;
    using rs::scene::ProjectionType;
    using rs::scene::Scene;
    using rs::scene::TriangleMesh;

    constexpr float kAspect = 16.0f / 9.0f;

    Scene scene;
    const auto cubeMeshId = scene.addMesh(TriangleMesh::makeUnitCube());

    // Large ground floor plane centered at world origin (projected to screen center (0.5, 0.5)).
    const ObjectId floorId = scene.addObject(
        PrimitiveType::Plane, "Ground Floor",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{20.0f, 1.0f, 20.0f}});

    // Left cluster standing on the floor: a sphere + a triangle mesh + a hidden sphere.
    const ObjectId sphereLeftId = scene.addObject(
        PrimitiveType::Sphere, "Left Sphere",
        Transform{glm::vec3{-2.2f, 0.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{0.6f, 0.6f, 0.6f}});
    const ObjectId meshLeftId = scene.addMeshObject(
        cubeMeshId, "Left Mesh",
        Transform{glm::vec3{-1.2f, 0.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{0.6f, 0.6f, 0.6f}});
    const ObjectId hiddenLeftId = scene.addObject(
        PrimitiveType::Sphere, "Hidden Sphere",
        Transform{glm::vec3{-1.7f, 0.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{0.6f, 0.6f, 0.6f}});
    scene.findObject(hiddenLeftId)->visible = false;

    // Right outlier outside the left-cluster marquee.
    const ObjectId sphereRightId = scene.addObject(
        PrimitiveType::Sphere, "Right Sphere",
        Transform{glm::vec3{2.6f, 0.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{0.6f, 0.6f, 0.6f}});

    auto contains = [](const std::vector<ObjectId>& ids, ObjectId target) {
        return std::find(ids.begin(), ids.end(), target) != ids.end();
    };

    SECTION("Perspective camera marquee selects visible cluster without grabbing the floor plane") {
        Camera persp;
        persp.projection = ProjectionType::Perspective;
        persp.position = glm::vec3{0.0f, 2.0f, 10.0f};
        persp.target = glm::vec3{0.0f, 0.0f, 0.0f};
        persp.up = glm::vec3{0.0f, 1.0f, 0.0f};
        persp.fovYDeg = 45.0f;

        // Marquee over the left cluster (floor center at (0.5, 0.5) lies outside).
        const auto picked = pickObjectsInScreenRect(scene, persp, kAspect, glm::vec2{0.28f, 0.32f},
                                                    glm::vec2{0.47f, 0.55f});
        CHECK(picked.size() == 2u);
        CHECK(contains(picked, sphereLeftId));
        CHECK(contains(picked, meshLeftId));
        CHECK_FALSE(contains(picked, floorId));
        CHECK_FALSE(contains(picked, hiddenLeftId));
        CHECK_FALSE(contains(picked, sphereRightId));

        // Reversed marquee corners produce identical results.
        const auto reversed = pickObjectsInScreenRect(
            scene, persp, kAspect, glm::vec2{0.47f, 0.55f}, glm::vec2{0.28f, 0.32f});
        CHECK(reversed == picked);

        // Boxing over the floor's projected center (0.5, 0.5) explicitly selects the floor plane.
        const auto pickedFloor = pickObjectsInScreenRect(
            scene, persp, kAspect, glm::vec2{0.48f, 0.48f}, glm::vec2{0.52f, 0.52f});
        CHECK(pickedFloor == std::vector<ObjectId>{floorId});
    }

    SECTION("Orthographic camera marquee selects visible cluster without grabbing the floor") {
        Camera ortho;
        ortho.projection = ProjectionType::Orthographic;
        ortho.position = glm::vec3{0.0f, 0.0f, 10.0f};
        ortho.target = glm::vec3{0.0f, 0.0f, 0.0f};
        ortho.up = glm::vec3{0.0f, 1.0f, 0.0f};
        ortho.orthoHalfHeight = 4.0f;

        const auto picked = pickObjectsInScreenRect(scene, ortho, kAspect, glm::vec2{0.28f, 0.32f},
                                                    glm::vec2{0.47f, 0.55f});
        CHECK(picked.size() == 2u);
        CHECK(contains(picked, sphereLeftId));
        CHECK(contains(picked, meshLeftId));
        CHECK_FALSE(contains(picked, floorId));
        CHECK_FALSE(contains(picked, hiddenLeftId));
        CHECK_FALSE(contains(picked, sphereRightId));

        const auto pickedFloor = pickObjectsInScreenRect(
            scene, ortho, kAspect, glm::vec2{0.48f, 0.48f}, glm::vec2{0.52f, 0.52f});
        CHECK(pickedFloor == std::vector<ObjectId>{floorId});
    }
}

TEST_CASE("Audit Wave 1: Far-ortho proxy picking, default-scene floor marquee, tilted Plane "
          "marquee, Framebuffer writeMaskedTile/setPixelLinear/exposure/SVGF",
          "[picking][framebuffer][audit]") {
    using rs::core::ObjectId;
    using rs::core::Ray;
    using rs::core::Transform;
    using rs::scene::Camera;
    using rs::scene::Framebuffer;
    using rs::scene::LightType;
    using rs::scene::pickObjectsInScreenRect;
    using rs::scene::pickScene;
    using rs::scene::PrimitiveType;
    using rs::scene::ProjectionType;
    using rs::scene::Scene;
    using rs::scene::SelectionKind;

    SECTION(
        "C1-010: Far-origin orthographic ray picks Light proxy accurately without cancellation") {
        Scene scene;
        const auto lightId = scene.addLight(
            LightType::Point, "Far Light",
            Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        const Ray farOrthoRay{glm::vec3{0.0f, 0.0f, 5000.0f}, glm::vec3{0.0f, 0.0f, -1.0f}};
        const auto hit = pickScene(scene, farOrthoRay);
        REQUIRE(hit.hit());
        CHECK(hit.selection.kind == SelectionKind::Light);
        CHECK(hit.selection.id == lightId.value);
        CHECK(hit.distance == Catch::Approx(5000.0f - 0.28f).margin(1e-2f));
    }

    SECTION("C1-019: Boxing Center Sphere in default scene does not grab Ground Plane, and "
            "vertical wall Plane uses actual transformed corners") {
        Scene def = Scene::createDefaultScene();
        Camera cam = def.renderCamera();
        // Box around screen center where Center Sphere sits right over Ground Plane's center.
        const auto picked = pickObjectsInScreenRect(def, cam, 16.0f / 9.0f, glm::vec2{0.35f, 0.30f},
                                                    glm::vec2{0.65f, 0.70f});
        REQUIRE_FALSE(picked.empty());
        // Ground Plane is objects()[0]; it must NOT be dragged into the selection!
        const ObjectId groundId = def.objects().front().id;
        CHECK(std::find(picked.begin(), picked.end(), groundId) == picked.end());

        // Orthographic depth clip: object beyond orthoFar must NOT be marquee-selected.
        Scene orthoScene;
        const ObjectId behindFar = orthoScene.addObject(
            PrimitiveType::Sphere, "BehindFar",
            Transform{glm::vec3{0.0f, 0.0f, -600.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
        Camera ortho;
        ortho.projection = ProjectionType::Orthographic;
        ortho.position = glm::vec3{0.0f, 0.0f, 10.0f};
        ortho.target = glm::vec3{0.0f, 0.0f, 0.0f};
        ortho.orthoHalfHeight = 5.0f;
        ortho.orthoNear = -50.0f;
        ortho.orthoFar = 50.0f;
        const auto orthoPicked = pickObjectsInScreenRect(
            orthoScene, ortho, 1.0f, glm::vec2{0.0f, 0.0f}, glm::vec2{1.0f, 1.0f});
        CHECK(std::find(orthoPicked.begin(), orthoPicked.end(), behindFar) == orthoPicked.end());
    }

    SECTION("C1-004, C1-021, C1-030: writeMaskedTile accepts 0xFF mask, setPixelLinear bumps "
            "revision, and non-ACES +Inf exposure maps to white (255)") {
        Framebuffer fb{4, 4};
        const std::vector<glm::vec3> tile(4, glm::vec3{1.0f, 0.0f, 0.0f});
        const std::vector<uint8_t> mask255 = {0xFFu, 0x00u, 0x02u, 0xFFu};
        fb.writeMaskedTile(0, 0, 2, 2, tile, mask255, 1.0f, false);
        // 4x4 framebuffer: row 0 pixels (0,0)=byte 0, (1,0)=byte 4; row 1 (0,1)=byte 16,
        // (1,1)=byte 20.
        CHECK(fb.rgba8Pixels()[0] == 255u);
        CHECK(fb.rgba8Pixels()[4] == 0u);
        CHECK(fb.rgba8Pixels()[16] == 255u);
        CHECK(fb.rgba8Pixels()[20] == 255u);

        const uint64_t revBefore = fb.revision();
        fb.setPixelLinear(2, 2, glm::vec3{0.5f, 0.5f, 0.5f});
        CHECK(fb.revision() > revBefore);

        // Non-ACES positive overflow: 1e38 * 100 -> +Inf must encode as white (255), NOT black (0).
        const std::vector<glm::vec3> bright(1, glm::vec3{1e38f, 1e38f, 1e38f});
        fb.writeTile(0, 0, 1, 1, bright, 100.0f, false);
        CHECK(fb.rgba8Pixels()[0] == 255u);
        CHECK(fb.rgba8Pixels()[1] == 255u);
        CHECK(fb.rgba8Pixels()[2] == 255u);
    }

    SECTION("C1-022: SVGF exact zero-variance bright pixel is preserved untouched by despeckler, "
            "and variance-less aux overwrite clears stale variance") {
        constexpr uint32_t kW = 8;
        constexpr uint32_t kH = 8;
        Framebuffer fb{kW, kH};
        std::vector<glm::vec3> lin(kW * kH, glm::vec3{0.1f, 0.1f, 0.1f});
        lin[4 * kW + 4] = glm::vec3{20.0f, 20.0f, 20.0f}; // Crisp deterministic specular glint
        fb.writeTile(0, 0, kW, kH, lin, 1.0f, false);

        std::vector<glm::vec3> albedo(kW * kH, glm::vec3{0.8f});
        std::vector<glm::vec3> normal(kW * kH, glm::vec3{0.0f, 1.0f, 0.0f});
        std::vector<float> zeroVar(kW * kH, 0.0f);
        fb.writeAuxTile(0, 0, kW, kH, albedo, normal, zeroVar);

        fb.applyEdgePreservingDenoise(1.0f, false, 3u, 1.0f);
        const auto px = fb.sampleLinearPixel(4, 4);
        REQUIRE(px.has_value());
        CHECK(px->r == Catch::Approx(20.0f).margin(1e-3f));

        // Overwriting aux without variance must reset tile variance to -1 sentinel, not keep 0.0.
        fb.writeAuxTile(0, 0, kW, kH, albedo, normal);
        CHECK(fb.auxVariancePixels()[0] < 0.0f);
    }
}
