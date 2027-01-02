#include "gfx/image_utils.hpp"
#include "gfx/primitive_geometry.hpp"
#include "gfx/viewport_draw_list.hpp"
#include "scene/scene.hpp"
#include "scene/texture.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace {

void checkBoundsAndNormals(const rs::gfx::CpuMeshData& mesh, const glm::vec3& expectedMin,
                           const glm::vec3& expectedMax) {
    REQUIRE_FALSE(mesh.vertices.empty());
    REQUIRE_FALSE(mesh.indices.empty());
    REQUIRE(mesh.indices.size() % 3u == 0u);

    glm::vec3 minPos{std::numeric_limits<float>::max()};
    glm::vec3 maxPos{std::numeric_limits<float>::lowest()};

    for (const rs::gfx::MeshVertex& v : mesh.vertices) {
        CHECK(std::isfinite(v.position.x));
        CHECK(std::isfinite(v.position.y));
        CHECK(std::isfinite(v.position.z));
        CHECK(glm::length(v.normal) == Catch::Approx(1.0f).margin(1e-4f));
        minPos = glm::min(minPos, v.position);
        maxPos = glm::max(maxPos, v.position);
    }

    for (const uint32_t idx : mesh.indices) {
        CHECK(idx < mesh.vertices.size());
    }

    CHECK(minPos.x == Catch::Approx(expectedMin.x).margin(1e-4f));
    CHECK(minPos.y == Catch::Approx(expectedMin.y).margin(1e-4f));
    CHECK(minPos.z == Catch::Approx(expectedMin.z).margin(1e-4f));
    CHECK(maxPos.x == Catch::Approx(expectedMax.x).margin(1e-4f));
    CHECK(maxPos.y == Catch::Approx(expectedMax.y).margin(1e-4f));
    CHECK(maxPos.z == Catch::Approx(expectedMax.z).margin(1e-4f));
}

} // namespace

TEST_CASE("generateUnitPrimitiveMesh builds canonical unit geometry", "[gfx][primitive_geometry]") {
    using rs::gfx::CpuMeshData;
    using rs::gfx::generateUnitPrimitiveMesh;
    using rs::scene::PrimitiveType;

    SECTION("Sphere has radius 0.5 and unit radial normals") {
        const CpuMeshData sphere = generateUnitPrimitiveMesh(PrimitiveType::Sphere);
        checkBoundsAndNormals(sphere, glm::vec3{-0.5f}, glm::vec3{0.5f});
        for (const auto& v : sphere.vertices) {
            CHECK(glm::length(v.position) == Catch::Approx(0.5f).margin(1e-4f));
            CHECK(glm::dot(glm::normalize(v.position), v.normal) ==
                  Catch::Approx(1.0f).margin(1e-4f));
        }
    }

    SECTION("Box spans [-0.5, 0.5]^3 with 24 vertices and 36 indices") {
        const CpuMeshData box = generateUnitPrimitiveMesh(PrimitiveType::Box);
        CHECK(box.vertices.size() == 24u);
        CHECK(box.indices.size() == 36u);
        checkBoundsAndNormals(box, glm::vec3{-0.5f}, glm::vec3{0.5f});
    }

    SECTION("Cylinder has radius 0.5 and height 1.0") {
        const CpuMeshData cyl = generateUnitPrimitiveMesh(PrimitiveType::Cylinder);
        checkBoundsAndNormals(cyl, glm::vec3{-0.5f}, glm::vec3{0.5f});
        for (const auto& v : cyl.vertices) {
            const float radial = std::hypot(v.position.x, v.position.z);
            CHECK(radial <= 0.5f + 1e-4f);
        }
    }

    SECTION("Cone has base radius 0.5 at y=-0.5 and apex at y=+0.5") {
        const CpuMeshData cone = generateUnitPrimitiveMesh(PrimitiveType::Cone);
        checkBoundsAndNormals(cone, glm::vec3{-0.5f}, glm::vec3{0.5f});
        bool hasApex = false;
        for (const auto& v : cone.vertices) {
            if (v.position.y > 0.49f) {
                hasApex = true;
                CHECK(v.position.x == Catch::Approx(0.0f).margin(1e-4f));
                CHECK(v.position.z == Catch::Approx(0.0f).margin(1e-4f));
            }
        }
        CHECK(hasApex);
    }

    SECTION("Plane spans [-0.5, 0.5] in XZ at y=0 with +Y normals") {
        const CpuMeshData plane = generateUnitPrimitiveMesh(PrimitiveType::Plane);
        CHECK(plane.vertices.size() == 4u);
        CHECK(plane.indices.size() == 6u);
        checkBoundsAndNormals(plane, glm::vec3{-0.5f, 0.0f, -0.5f}, glm::vec3{0.5f, 0.0f, 0.5f});
        for (const auto& v : plane.vertices) {
            CHECK(v.normal.x == Catch::Approx(0.0f));
            CHECK(v.normal.y == Catch::Approx(1.0f));
            CHECK(v.normal.z == Catch::Approx(0.0f));
        }
    }

    SECTION("Mesh primitive type returns empty CpuMeshData") {
        const CpuMeshData empty = generateUnitPrimitiveMesh(PrimitiveType::Mesh);
        CHECK(empty.vertices.empty());
        CHECK(empty.indices.empty());
    }
}

TEST_CASE("computeClampedTextureSize preserves aspect ratio and guards edge cases",
          "[gfx][image_utils]") {
    using rs::gfx::computeClampedTextureSize;
    using rs::gfx::TextureDimensions;

    SECTION("No-op when dimensions already fit within maxDim") {
        const TextureDimensions fits = computeClampedTextureSize(1920u, 1080u, 4096u);
        CHECK(fits.width == 1920u);
        CHECK(fits.height == 1080u);

        const TextureDimensions exact = computeClampedTextureSize(4096u, 4096u, 4096u);
        CHECK(exact.width == 4096u);
        CHECK(exact.height == 4096u);
    }

    SECTION("Aspect-preserving clamp for landscape, portrait, and extreme aspect ratios") {
        const TextureDimensions landscape = computeClampedTextureSize(16384u, 8192u, 4096u);
        CHECK(landscape.width == 4096u);
        CHECK(landscape.height == 2048u);

        const TextureDimensions portrait = computeClampedTextureSize(3000u, 9000u, 3000u);
        CHECK(portrait.width == 1000u);
        CHECK(portrait.height == 3000u);

        const TextureDimensions strip = computeClampedTextureSize(10000u, 1u, 100u);
        CHECK(strip.width == 100u);
        CHECK(strip.height == 1u);
    }

    SECTION("Zero dimensions and zero maxDim are guarded safely") {
        CHECK(computeClampedTextureSize(0u, 100u, 512u).width == 0u);
        CHECK(computeClampedTextureSize(0u, 100u, 512u).height == 0u);
        CHECK(computeClampedTextureSize(100u, 0u, 512u).width == 0u);
        CHECK(computeClampedTextureSize(100u, 0u, 512u).height == 0u);

        const TextureDimensions minClamp = computeClampedTextureSize(64u, 32u, 0u);
        CHECK(minClamp.width == 1u);
        CHECK(minClamp.height == 1u);
    }
}

TEST_CASE("downsampleRgba8Area accurately box-filters and guards invalid inputs",
          "[gfx][image_utils]") {
    using rs::gfx::downsampleRgba8Area;

    SECTION("Uniform color is preserved exactly across non-integer scale ratios") {
        constexpr uint32_t kSrcW = 7u;
        constexpr uint32_t kSrcH = 5u;
        constexpr uint32_t kDstW = 3u;
        constexpr uint32_t kDstH = 2u;

        std::vector<uint8_t> src(kSrcW * kSrcH * 4u);
        for (size_t i = 0; i < src.size(); i += 4u) {
            src[i + 0u] = 42u;
            src[i + 1u] = 137u;
            src[i + 2u] = 211u;
            src[i + 3u] = 180u;
        }

        const std::vector<uint8_t> dst = downsampleRgba8Area(src, kSrcW, kSrcH, kDstW, kDstH);
        REQUIRE(dst.size() == static_cast<size_t>(kDstW) * static_cast<size_t>(kDstH) * 4u);
        for (size_t i = 0; i < dst.size(); i += 4u) {
            CHECK(dst[i + 0u] == 42u);
            CHECK(dst[i + 1u] == 137u);
            CHECK(dst[i + 2u] == 211u);
            CHECK(dst[i + 3u] == 180u);
        }
    }

    SECTION("2x2 black-and-white checkerboard averages to exact mid-gray") {
        const std::array<uint8_t, 16u> checker = {
            0u,   0u,   0u,   255u, // (0, 0) black
            255u, 255u, 255u, 255u, // (1, 0) white
            255u, 255u, 255u, 255u, // (0, 1) white
            0u,   0u,   0u,   255u, // (1, 1) black
        };

        const std::vector<uint8_t> dst = downsampleRgba8Area(checker, 2u, 2u, 1u, 1u);
        REQUIRE(dst.size() == 4u);
        CHECK(dst[0] == 128u);
        CHECK(dst[1] == 128u);
        CHECK(dst[2] == 128u);
        CHECK(dst[3] == 255u);
    }

    SECTION("Empty, zero-dimension, and undersized buffers return empty vector") {
        const std::array<uint8_t, 8u> smallBuf = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
        CHECK(downsampleRgba8Area({}, 2u, 2u, 1u, 1u).empty());
        CHECK(downsampleRgba8Area(smallBuf, 0u, 2u, 1u, 1u).empty());
        CHECK(downsampleRgba8Area(smallBuf, 2u, 0u, 1u, 1u).empty());
        CHECK(downsampleRgba8Area(smallBuf, 2u, 1u, 0u, 1u).empty());
        CHECK(downsampleRgba8Area(smallBuf, 2u, 1u, 1u, 0u).empty());
        CHECK(downsampleRgba8Area(smallBuf, 2u, 2u, 1u, 1u).empty()); // Needs 16 bytes, only 8
    }
}

TEST_CASE("buildViewportDrawList default scene, lights, and perspective vs ortho grids",
          "[gfx][viewport_draw_list]") {
    using rs::gfx::buildViewportDrawList;
    using rs::gfx::GridPlane;
    using rs::gfx::kMaxPreviewLights;
    using rs::gfx::ShadingMode;
    using rs::gfx::ViewportDrawList;
    using rs::gfx::ViewportRenderRequest;
    using rs::scene::LightType;
    using rs::scene::ProjectionType;
    using rs::scene::Scene;

    Scene scene = Scene::createDefaultScene();

    SECTION("Perspective viewport puts grid in overlayLines and populates visible meshItems") {
        ViewportRenderRequest req{};
        req.pixelWidth = 1280u;
        req.pixelHeight = 720u;
        req.camera.projection = ProjectionType::Perspective;
        req.showGrid = true;
        req.showLightGizmos = false;
        req.showRenderCameraFrustum = false;
        req.shadingMode = ShadingMode::Shaded;

        ViewportDrawList list{};
        buildViewportDrawList(scene, req, list);

        CHECK(list.pixelWidth == 1280u);
        CHECK(list.pixelHeight == 720u);
        CHECK(list.aspect == Catch::Approx(1280.0f / 720.0f));
        CHECK_FALSE(list.isOrtho);
        CHECK(list.shadingMode == ShadingMode::Shaded);
        CHECK(list.meshItems.size() == scene.objects().size());
        CHECK(list.lightCount > 0u);
        CHECK(list.lightCount <= kMaxPreviewLights);
        CHECK(list.backgroundLines.empty());
        CHECK_FALSE(list.overlayLines.empty());
        CHECK(list.overlayLines.size() % 2u == 0u);
        CHECK(list.selectionCageLines.empty());
    }

    SECTION("Orthographic viewport puts grid in backgroundLines on all 3 planes") {
        for (const GridPlane plane : {GridPlane::XZ, GridPlane::XY, GridPlane::YZ}) {
            ViewportRenderRequest req{};
            req.pixelWidth = 0u; // Clamps safely to 1
            req.pixelHeight = 0u;
            req.camera.projection = ProjectionType::Orthographic;
            req.gridPlane = plane;
            req.showGrid = true;
            req.showLightGizmos = false;
            req.showRenderCameraFrustum = false;

            ViewportDrawList list{};
            buildViewportDrawList(scene, req, list);

            CHECK(list.pixelWidth == 1u);
            CHECK(list.pixelHeight == 1u);
            CHECK(list.aspect == Catch::Approx(1.0f));
            CHECK(list.isOrtho);
            CHECK_FALSE(list.backgroundLines.empty());
            CHECK(list.backgroundLines.size() % 2u == 0u);
            CHECK(list.overlayLines.empty());

            for (const auto& v : list.backgroundLines) {
                if (plane == GridPlane::XZ) {
                    CHECK(v.position.y == Catch::Approx(0.0f));
                } else if (plane == GridPlane::XY) {
                    CHECK(v.position.z == Catch::Approx(0.0f));
                } else {
                    CHECK(v.position.x == Catch::Approx(0.0f));
                }
            }
        }
    }

    SECTION("Light collection skips disabled lights, clamps at 8, and distinguishes light types") {
        Scene lightScene;
        // 2 disabled lights should be skipped
        const auto dis0 = lightScene.addLight(LightType::Point, "Disabled 0");
        lightScene.findLight(dis0)->enabled = false;

        // 1 directional light
        const auto dirId = lightScene.addLight(LightType::Directional, "Sun");
        auto* dirLight = lightScene.findLight(dirId);
        dirLight->transform.rotationDeg = glm::vec3{35.0f, 20.0f, 0.0f};
        dirLight->color = glm::vec3{1.0f, 0.5f, 0.25f};
        dirLight->intensity = 3.0f;

        // 1 area light with negative intensity (should clamp to 0)
        const auto areaId = lightScene.addLight(LightType::Area, "Softbox");
        auto* areaLight = lightScene.findLight(areaId);
        areaLight->transform.position = glm::vec3{1.0f, 4.0f, -2.0f};
        areaLight->intensity = -5.0f;

        // 1 disabled light in the middle
        const auto dis1 = lightScene.addLight(LightType::Area, "Disabled 1");
        lightScene.findLight(dis1)->enabled = false;

        // 8 more enabled point lights -> total 10 enabled, must clamp at 8
        for (int i = 0; i < 8; ++i) {
            const auto pid = lightScene.addLight(LightType::Point, "Pt");
            auto* pt = lightScene.findLight(pid);
            pt->transform.position = glm::vec3{static_cast<float>(i), 2.0f, 0.0f};
            pt->color = glm::vec3{0.5f, 0.5f, 1.0f};
            pt->intensity = 2.0f;
        }

        ViewportRenderRequest req{};
        req.showGrid = false;
        req.showLightGizmos = false;
        req.showRenderCameraFrustum = false;

        ViewportDrawList list{};
        buildViewportDrawList(lightScene, req, list);

        REQUIRE(list.lightCount == kMaxPreviewLights);
        const auto* liveDirLight = lightScene.findLight(dirId);
        REQUIRE(liveDirLight != nullptr);
        CHECK(list.lights[0].isDirectional);
        CHECK(glm::length(list.lights[0].positionOrDirection - liveDirLight->worldDirection()) ==
              Catch::Approx(0.0f).margin(1e-5f));
        CHECK(list.lights[0].colorIntensity.r == Catch::Approx(3.0f));
        CHECK(list.lights[0].colorIntensity.g == Catch::Approx(1.5f));
        CHECK(list.lights[0].colorIntensity.b == Catch::Approx(0.75f));

        CHECK_FALSE(list.lights[1].isDirectional);
        CHECK(list.lights[1].positionOrDirection.x == Catch::Approx(1.0f));
        CHECK(list.lights[1].positionOrDirection.y == Catch::Approx(4.0f));
        CHECK(list.lights[1].positionOrDirection.z == Catch::Approx(-2.0f));
        CHECK(list.lights[1].colorIntensity.r == Catch::Approx(0.0f));
        CHECK(list.lights[1].colorIntensity.g == Catch::Approx(0.0f));
        CHECK(list.lights[1].colorIntensity.b == Catch::Approx(0.0f));

        for (uint32_t i = 2u; i < list.lightCount; ++i) {
            CHECK_FALSE(list.lights[i].isDirectional);
            CHECK(list.lights[i].colorIntensity.b == Catch::Approx(2.0f));
        }
    }
}

TEST_CASE("buildViewportDrawList handles visibility, negative scale, and multi-selection cages",
          "[gfx][viewport_draw_list]") {
    using rs::core::ObjectId;
    using rs::core::Transform;
    using rs::gfx::buildViewportDrawList;
    using rs::gfx::ShadingMode;
    using rs::gfx::ViewportDrawList;
    using rs::gfx::ViewportRenderRequest;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::Selection;
    using rs::scene::TriangleMesh;

    Scene scene;
    const auto meshId = scene.addMesh(TriangleMesh::makeUnitCube());

    // Green material to also exercise green-surface cyan cage contrast path.
    Material greenMat;
    greenMat.name = "Emerald";
    greenMat.albedo = glm::vec3{0.1f, 0.85f, 0.2f};
    greenMat.emission = glm::vec3{0.5f, 0.25f, 0.0f};
    greenMat.emissiveStrength = 2.0f;
    const auto greenMatId = scene.addMaterial(greenMat);

    const ObjectId sphereId = scene.addObject(
        PrimitiveType::Sphere, "Sphere",
        Transform{glm::vec3{0.0f, 0.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{2.0f, 3.0f, 4.0f}},
        greenMatId);
    const ObjectId boxId = scene.addObject(
        PrimitiveType::Box, "NegBox",
        Transform{glm::vec3{2.0f, 0.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{-1.0f, 2.0f, 3.0f}});
    const ObjectId cylId = scene.addObject(
        PrimitiveType::Cylinder, "EvenNegCyl",
        Transform{glm::vec3{4.0f, 0.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{-1.0f, -2.0f, 3.0f}});
    const ObjectId coneId = scene.addObject(
        PrimitiveType::Cone, "TripleNegCone",
        Transform{glm::vec3{6.0f, 0.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{-1.0f, -2.0f, -3.0f}});
    const ObjectId planeId = scene.addObject(
        PrimitiveType::Plane, "Floor",
        Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f}, glm::vec3{14.0f, 1.0f, 14.0f}});
    const ObjectId meshObjId = scene.addMeshObject(
        meshId, "CubeMesh",
        Transform{glm::vec3{-2.0f, 0.5f, 0.0f}, glm::vec3{0.0f}, glm::vec3{1.0f}});

    // Missing/empty mesh object should be skipped cleanly.
    scene.addMeshObject(rs::core::MeshId{99999u}, "MissingMesh");

    const std::array<ObjectId, 6> allSix = {sphereId, boxId, cylId, coneId, planeId, meshObjId};

    SECTION("Negative determinant parity and material emission scaling") {
        ViewportRenderRequest req{};
        req.showGrid = false;
        req.showLightGizmos = false;
        req.showRenderCameraFrustum = false;
        req.selection.setSingleObject(sphereId);

        ViewportDrawList list{};
        buildViewportDrawList(scene, req, list);

        REQUIRE(list.meshItems.size() == 6u);
        CHECK_FALSE(list.meshItems[0].negativeDeterminant); // (+2, +3, +4)
        CHECK(list.meshItems[0].selected);
        CHECK(list.meshItems[0].emission.r == Catch::Approx(1.0f));
        CHECK(list.meshItems[0].emission.g == Catch::Approx(0.5f));
        CHECK(list.meshItems[0].wireframeColor.r == Catch::Approx(1.0f));
        CHECK(list.meshItems[0].wireframeOverlayColor.r == Catch::Approx(1.0f));

        CHECK(list.meshItems[1].negativeDeterminant); // (-1, +2, +3)
        CHECK_FALSE(list.meshItems[1].selected);
        CHECK(list.meshItems[1].wireframeOverlayColor.r == Catch::Approx(0.10f));
        CHECK_FALSE(list.meshItems[2].negativeDeterminant); // (-1, -2, +3)
        CHECK(list.meshItems[3].negativeDeterminant);       // (-1, -2, -3)
        CHECK_FALSE(list.meshItems[4].negativeDeterminant);
        CHECK_FALSE(list.meshItems[5].negativeDeterminant);
        CHECK(list.meshItems[5].mesh != nullptr);
    }

    SECTION("Visibility toggle removes object from both meshItems and selectionCageLines") {
        scene.findObject(boxId)->visible = false;

        ViewportRenderRequest req{};
        req.shadingMode = ShadingMode::Shaded;
        req.showGrid = false;
        req.showLightGizmos = false;
        req.showRenderCameraFrustum = false;
        req.selection.setSingleObject(boxId);

        ViewportDrawList list{};
        buildViewportDrawList(scene, req, list);

        CHECK(list.meshItems.size() == 5u);
        CHECK(list.selectionCageLines.empty());
    }

    SECTION("Multi-selection generates cages for all 6 primitive types only in Shaded mode") {
        ViewportRenderRequest req{};
        req.showGrid = false;
        req.showLightGizmos = false;
        req.showRenderCameraFrustum = false;

        // Verify each primitive type individually produces non-empty cage lines in Shaded mode.
        size_t sumIndividual = 0u;
        for (const ObjectId oid : allSix) {
            req.shadingMode = ShadingMode::Shaded;
            req.selection.setSingleObject(oid);
            ViewportDrawList singleList{};
            buildViewportDrawList(scene, req, singleList);
            CHECK_FALSE(singleList.selectionCageLines.empty());
            CHECK(singleList.selectionCageLines.size() % 2u == 0u);
            sumIndividual += singleList.selectionCageLines.size();

            // Emerald sphere should switch cage accent color to cyan (b > g).
            if (oid == sphereId) {
                CHECK(singleList.selectionCageLines.front().color.b >
                      singleList.selectionCageLines.front().color.g);
            }
        }

        // Selecting all 6 simultaneously matches the exact sum of individual cages.
        req.shadingMode = ShadingMode::Shaded;
        req.selection.setObjects(allSix);
        ViewportDrawList multiList{};
        buildViewportDrawList(scene, req, multiList);
        CHECK(multiList.selectionCageLines.size() == sumIndividual);

        // Wireframe and ShadedWireframe modes produce empty selectionCageLines.
        req.shadingMode = ShadingMode::Wireframe;
        buildViewportDrawList(scene, req, multiList);
        CHECK(multiList.selectionCageLines.empty());

        req.shadingMode = ShadingMode::ShadedWireframe;
        buildViewportDrawList(scene, req, multiList);
        CHECK(multiList.selectionCageLines.empty());
    }
}

TEST_CASE("buildViewportDrawList light gizmos and render camera frustum lines",
          "[gfx][viewport_draw_list]") {
    using rs::gfx::buildViewportDrawList;
    using rs::gfx::ViewportDrawList;
    using rs::gfx::ViewportRenderRequest;
    using rs::scene::LightType;
    using rs::scene::Scene;
    using rs::scene::Selection;
    using rs::scene::SelectionKind;

    SECTION("Point, Directional, single-sided Area, and double-sided Area gizmos") {
        auto buildSingleLightGizmo = [](LightType type, bool doubleSided, bool selected) {
            Scene s;
            const auto lid = s.addLight(type, "TestLight");
            auto* l = s.findLight(lid);
            l->doubleSided = doubleSided;
            l->width = 3.0f;
            l->height = 1.5f;

            ViewportRenderRequest req{};
            req.showGrid = false;
            req.showLightGizmos = true;
            req.showRenderCameraFrustum = false;
            if (selected) {
                req.selection = Selection{SelectionKind::Light, lid.value};
            }

            ViewportDrawList list{};
            buildViewportDrawList(s, req, list);
            return list.overlayLines;
        };

        const auto pointLines = buildSingleLightGizmo(LightType::Point, false, false);
        CHECK(pointLines.size() == 36u); // 12 octahedron + 6 rays = 18 segments

        const auto dirLines = buildSingleLightGizmo(LightType::Directional, false, false);
        CHECK(dirLines.size() == 38u); // 12 octahedron + 5 arrow + 2 parallel rays = 19 segments

        const auto areaSingle = buildSingleLightGizmo(LightType::Area, false, false);
        CHECK(areaSingle.size() == 46u); // 4 frame + 2 cross + 12 octa + 5 arrow = 23 segments

        const auto areaDouble = buildSingleLightGizmo(LightType::Area, true, true);
        CHECK(areaDouble.size() == 56u); // +5 reverse arrow segments = 28 segments
        CHECK(areaDouble.front().color.r == Catch::Approx(1.0f));
        CHECK(areaDouble.front().color.g == Catch::Approx(0.80f));
        CHECK(areaDouble.front().color.b == Catch::Approx(0.20f));
    }

    SECTION("Render camera frustum lines respect flag and selection color") {
        Scene s;
        ViewportRenderRequest req{};
        req.showGrid = false;
        req.showLightGizmos = false;
        req.showRenderCameraFrustum = true;
        req.renderCameraAspect = 16.0f / 9.0f;

        ViewportDrawList list{};
        buildViewportDrawList(s, req, list);
        CHECK(list.overlayLines.size() == 62u); // 12 eye + 12 frustum + 4 rays + 3 up-tri = 31 segs
        CHECK(list.overlayLines.front().color.b == Catch::Approx(0.95f));

        req.selection = Selection{SelectionKind::RenderCamera, 0u};
        buildViewportDrawList(s, req, list);
        CHECK(list.overlayLines.size() == 62u);
        CHECK(list.overlayLines.front().color.r == Catch::Approx(1.0f));
        CHECK(list.overlayLines.front().color.g == Catch::Approx(0.82f));
        CHECK(list.overlayLines.front().color.b == Catch::Approx(0.22f));

        req.showRenderCameraFrustum = false;
        buildViewportDrawList(s, req, list);
        CHECK(list.overlayLines.empty());
    }
}

TEST_CASE("buildViewportDrawList albedo texture resolution and draw list reuse",
          "[gfx][viewport_draw_list]") {
    using rs::gfx::buildViewportDrawList;
    using rs::gfx::ViewportDrawList;
    using rs::gfx::ViewportRenderRequest;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;
    using rs::scene::TriangleMesh;

    Scene scene;

    // 1. Valid sRGB LDR texture
    Texture srgbTex = Texture::makeCheckerboard(8u, 8u, 4u);
    srgbTex.colorSpace = TextureColorSpace::Srgb;
    const auto srgbTexId = scene.addTexture(std::move(srgbTex));

    // 2. Valid Linear LDR texture
    Texture linearTex = Texture::makeCheckerboard(8u, 8u, 4u);
    linearTex.colorSpace = TextureColorSpace::Linear;
    const auto linearTexId = scene.addTexture(std::move(linearTex));

    // 3. Valid HDR float texture (must be skipped for LDR viewport preview)
    Texture hdrTex;
    hdrTex.name = "EnvHDR";
    hdrTex.colorSpace = TextureColorSpace::HdrFloat;
    hdrTex.width = 4u;
    hdrTex.height = 2u;
    hdrTex.rgbFloat.assign(4u * 2u * 3u, 1.5f);
    REQUIRE(hdrTex.valid());
    REQUIRE(hdrTex.isHdr());
    const auto hdrTexId = scene.addTexture(std::move(hdrTex));

    // UV-mapped mesh vs non-UV mesh
    const auto uvMeshId = scene.addMesh(TriangleMesh::makeUnitCube());

    TriangleMesh noUvMesh;
    noUvMesh.name = "NoUvTri";
    noUvMesh.positions = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
    noUvMesh.indices = {0u, 1u, 2u};
    noUvMesh.finalize();
    REQUIRE_FALSE(noUvMesh.hasTexCoords);
    const auto noUvMeshId = scene.addMesh(std::move(noUvMesh));

    Material matSrgb;
    matSrgb.albedoTextureId = srgbTexId;
    const auto matSrgbId = scene.addMaterial(matSrgb);

    Material matLinear;
    matLinear.albedoTextureId = linearTexId;
    const auto matLinearId = scene.addMaterial(matLinear);

    Material matHdr;
    matHdr.albedoTextureId = hdrTexId;
    const auto matHdrId = scene.addMaterial(matHdr);

    const auto uvSrgbObj = scene.addMeshObject(uvMeshId, "UvSrgb", {}, matSrgbId);
    scene.addMeshObject(uvMeshId, "UvLinear", {}, matLinearId);
    scene.addMeshObject(uvMeshId, "UvHdr", {}, matHdrId);
    scene.addMeshObject(noUvMeshId, "NoUvSrgb", {}, matSrgbId);
    scene.addObject(PrimitiveType::Sphere, "AnalyticSphere", {}, matSrgbId);

    ViewportDrawList list{};
    ViewportRenderRequest req{};
    req.showGrid = true;
    req.showLightGizmos = true;
    req.showRenderCameraFrustum = true;
    req.selection.setSingleObject(uvSrgbObj);
    scene.addLight(rs::scene::LightType::Point, "Key");

    buildViewportDrawList(scene, req, list);

    REQUIRE(list.meshItems.size() == 5u);

    // UV mesh + sRGB LDR texture
    REQUIRE(list.meshItems[0].albedoTexture != nullptr);
    CHECK(list.meshItems[0].albedoTexture->id == srgbTexId);
    CHECK(list.meshItems[0].albedoTextureIsSrgb);

    // UV mesh + Linear LDR texture
    REQUIRE(list.meshItems[1].albedoTexture != nullptr);
    CHECK(list.meshItems[1].albedoTexture->id == linearTexId);
    CHECK_FALSE(list.meshItems[1].albedoTextureIsSrgb);

    // UV mesh + HDR texture -> skipped
    CHECK(list.meshItems[2].albedoTexture == nullptr);
    CHECK_FALSE(list.meshItems[2].albedoTextureIsSrgb);

    // Non-UV mesh + sRGB LDR texture -> skipped
    CHECK(list.meshItems[3].albedoTexture == nullptr);
    CHECK_FALSE(list.meshItems[3].albedoTextureIsSrgb);

    // Analytic primitive + sRGB LDR texture -> skipped
    CHECK(list.meshItems[4].albedoTexture == nullptr);
    CHECK_FALSE(list.meshItems[4].albedoTextureIsSrgb);

    // Populate backgroundLines too before testing reuse clearing.
    req.camera.projection = rs::scene::ProjectionType::Orthographic;
    buildViewportDrawList(scene, req, list);
    REQUIRE_FALSE(list.backgroundLines.empty());
    REQUIRE_FALSE(list.overlayLines.empty());
    REQUIRE_FALSE(list.selectionCageLines.empty());
    REQUIRE(list.lightCount == 1u);

    const size_t meshCap = list.meshItems.capacity();
    const size_t bgCap = list.backgroundLines.capacity();
    const size_t overlayCap = list.overlayLines.capacity();
    const size_t cageCap = list.selectionCageLines.capacity();

    // Reuse draw list for an empty scene with all overlays disabled.
    Scene emptyScene;
    ViewportRenderRequest emptyReq{};
    emptyReq.showGrid = false;
    emptyReq.showLightGizmos = false;
    emptyReq.showRenderCameraFrustum = false;

    buildViewportDrawList(emptyScene, emptyReq, list);

    CHECK(list.lightCount == 0u);
    CHECK(list.meshItems.empty());
    CHECK(list.backgroundLines.empty());
    CHECK(list.overlayLines.empty());
    CHECK(list.selectionCageLines.empty());

    // Capacities are preserved across reuse for zero per-frame heap allocations.
    CHECK(list.meshItems.capacity() >= meshCap);
    CHECK(list.backgroundLines.capacity() >= bgCap);
    CHECK(list.overlayLines.capacity() >= overlayCap);
    CHECK(list.selectionCageLines.capacity() >= cageCap);
}

TEST_CASE("Audit Wave 5: image_utils overflow/precision and viewport_draw_list "
          "NaN/aspect/large-coord/Plane-cage/O(N) fixes",
          "[gfx][audit]") {
    using rs::core::MaterialId;
    using rs::core::MeshId;
    using rs::core::ObjectId;
    using rs::core::TextureId;
    using rs::core::Transform;
    using rs::gfx::buildViewportDrawList;
    using rs::gfx::downsampleRgba8Area;
    using rs::gfx::GridPlane;
    using rs::gfx::ShadingMode;
    using rs::gfx::ViewportDrawList;
    using rs::gfx::ViewportRenderRequest;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::ProjectionType;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;
    using rs::scene::TriangleMesh;

    SECTION("C5-005: downsampleRgba8Area guards size_t and ptrdiff_t byte-count overflows") {
        const std::array<uint8_t, 4u> singlePx = {10u, 20u, 30u, 255u};

        // Overflow in srcW * srcH * 4 (both wraparound and > PTRDIFF_MAX).
        CHECK(downsampleRgba8Area(singlePx, 0xFFFFFFFFu, 0xFFFFFFFFu, 1u, 1u).empty());
        CHECK(downsampleRgba8Area(singlePx, 0x80000000u, 0x80000000u, 1u, 1u).empty());
        CHECK(downsampleRgba8Area(singlePx, 0x40000001u, 4u, 1u, 1u).empty());

        // Overflow in dstW * dstH * 4 (wraps 64-bit size_t to 0 or exceeds PTRDIFF_MAX).
        CHECK(downsampleRgba8Area(singlePx, 1u, 1u, 0x80000000u, 0x80000000u).empty());
        CHECK(downsampleRgba8Area(singlePx, 1u, 1u, 0x80000000u, 0x40000000u).empty());
        CHECK(downsampleRgba8Area(singlePx, 1u, 1u, 0xFFFFFFFFu, 0xFFFFFFFFu).empty());
    }

    SECTION("C5-029(a): downsampleRgba8Area uses double precision without float32 drift") {
        // 1,000,000 pixels of (129, 131, 65, 255): float32 row/column accumulation loses precision
        // once the running sum crosses 2^25 (129 -> 128, 131 -> 129), whereas double stays exact.
        constexpr uint32_t kStripLen = 1'000'000u;
        std::vector<uint8_t> strip(static_cast<size_t>(kStripLen) * 4u);
        for (size_t i = 0; i < strip.size(); i += 4u) {
            strip[i + 0u] = 129u;
            strip[i + 1u] = 131u;
            strip[i + 2u] = 65u;
            strip[i + 3u] = 255u;
        }

        const std::vector<uint8_t> horiz1 = downsampleRgba8Area(strip, kStripLen, 1u, 1u, 1u);
        REQUIRE(horiz1.size() == 4u);
        CHECK(horiz1[0] == 129u);
        CHECK(horiz1[1] == 131u);
        CHECK(horiz1[2] == 65u);
        CHECK(horiz1[3] == 255u);

        const std::vector<uint8_t> vert1 = downsampleRgba8Area(strip, 1u, kStripLen, 1u, 1u);
        REQUIRE(vert1.size() == 4u);
        CHECK(vert1[0] == 129u);
        CHECK(vert1[1] == 131u);
        CHECK(vert1[2] == 65u);
        CHECK(vert1[3] == 255u);

        // Non-integer box ratio also preserves exact double-precision edge weights.
        const std::vector<uint8_t> horiz3 = downsampleRgba8Area(strip, kStripLen, 1u, 3u, 1u);
        REQUIRE(horiz3.size() == 12u);
        for (size_t i = 0; i < horiz3.size(); i += 4u) {
            CHECK(horiz3[i + 0u] == 129u);
            CHECK(horiz3[i + 1u] == 131u);
            CHECK(horiz3[i + 2u] == 65u);
            CHECK(horiz3[i + 3u] == 255u);
        }
    }

    SECTION("C5-014: appendGridLines sanitizes NaN/Inf/extreme camera values safely") {
        Scene emptyScene;
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();
        const float kHuge = std::numeric_limits<float>::max() * 0.5f;

        struct BadCase {
            glm::vec3 pos;
            glm::vec3 target;
            float orthoHalfH;
        };
        const std::array<BadCase, 4> cases = {{
            {glm::vec3{kNan, 5.0f, kNan}, glm::vec3{kNan, kNan, kNan}, kNan},
            {glm::vec3{kInf, -kInf, 0.0f}, glm::vec3{-kInf, kInf, kInf}, kInf},
            {glm::vec3{kHuge, kHuge, -kHuge}, glm::vec3{-kHuge, kHuge, kHuge}, kHuge},
            {glm::vec3{0.0f, 10.0f, 0.0f}, glm::vec3{0.0f}, -100.0f},
        }};

        for (const ProjectionType proj :
             {ProjectionType::Perspective, ProjectionType::Orthographic}) {
            for (const GridPlane plane : {GridPlane::XZ, GridPlane::XY, GridPlane::YZ}) {
                for (const BadCase& c : cases) {
                    ViewportRenderRequest req{};
                    req.pixelWidth = 1280u;
                    req.pixelHeight = 720u;
                    req.camera.projection = proj;
                    req.camera.position = c.pos;
                    req.camera.target = c.target;
                    req.camera.orthoHalfHeight = c.orthoHalfH;
                    req.gridPlane = plane;
                    req.showGrid = true;
                    req.showLightGizmos = false;
                    req.showRenderCameraFrustum = false;

                    ViewportDrawList list{};
                    buildViewportDrawList(emptyScene, req, list);

                    const auto& gridLines = (proj == ProjectionType::Orthographic)
                                                ? list.backgroundLines
                                                : list.overlayLines;
                    REQUIRE_FALSE(gridLines.empty());
                    CHECK(gridLines.size() % 2u == 0u);
                    for (const auto& v : gridLines) {
                        CHECK(std::isfinite(v.position.x));
                        CHECK(std::isfinite(v.position.y));
                        CHECK(std::isfinite(v.position.z));
                        CHECK(std::isfinite(v.color.r));
                        CHECK(std::isfinite(v.color.g));
                        CHECK(std::isfinite(v.color.b));
                    }
                }
            }
        }
    }

    SECTION("C5-021: orthographic grid scales with aspect and centers at |coord| > 500,000") {
        Scene emptyScene;

        auto extractUvBounds = [](const std::vector<rs::gfx::LineVertex>& verts, GridPlane plane) {
            float minU = std::numeric_limits<float>::max();
            float maxU = std::numeric_limits<float>::lowest();
            float minV = std::numeric_limits<float>::max();
            float maxV = std::numeric_limits<float>::lowest();
            for (const auto& v : verts) {
                float u = 0.0f;
                float w = 0.0f;
                switch (plane) {
                case GridPlane::XZ:
                    u = v.position.x;
                    w = v.position.z;
                    break;
                case GridPlane::XY:
                    u = v.position.x;
                    w = v.position.y;
                    break;
                case GridPlane::YZ:
                    u = v.position.z;
                    w = v.position.y;
                    break;
                }
                minU = std::min(minU, u);
                maxU = std::max(maxU, u);
                minV = std::min(minV, w);
                maxV = std::max(maxV, w);
            }
            return std::array<float, 4>{minU, maxU, minV, maxV};
        };

        // 16:9 wide orthographic viewports at orthoHalfHeight = 55 and 160 must cover the full
        // horizontal span [targetU - halfW, targetU + halfW] even at worst-case major-line offset.
        const std::array<std::pair<float, float>, 2> wideCases = {{{55.0f, 4.9f}, {160.0f, 12.4f}}};
        for (const auto& [halfH, offset] : wideCases) {
            for (const GridPlane plane : {GridPlane::XZ, GridPlane::XY, GridPlane::YZ}) {
                ViewportRenderRequest req{};
                req.pixelWidth = 1920u;
                req.pixelHeight = 1080u;
                req.camera.projection = ProjectionType::Orthographic;
                req.camera.orthoHalfHeight = halfH;
                req.camera.target = glm::vec3{offset, offset, offset};
                req.camera.position = req.camera.target + glm::vec3{0.0f, 50.0f, 0.0f};
                req.gridPlane = plane;
                req.showGrid = true;
                req.showLightGizmos = false;
                req.showRenderCameraFrustum = false;

                ViewportDrawList list{};
                buildViewportDrawList(emptyScene, req, list);
                REQUIRE_FALSE(list.backgroundLines.empty());

                const float halfW = halfH * (1920.0f / 1080.0f);
                const auto [minU, maxU, minV, maxV] = extractUvBounds(list.backgroundLines, plane);
                CHECK(minU <= offset - halfW);
                CHECK(maxU >= offset + halfW);
                CHECK(minV <= offset - halfH);
                CHECK(maxV >= offset + halfH);
            }
        }

        // Large world coordinates (|coord| > 500,000) must keep the grid centered under target.
        const glm::vec3 farTarget{650'002.25f, -750'001.75f, 825'003.75f};
        for (const GridPlane plane : {GridPlane::XZ, GridPlane::XY, GridPlane::YZ}) {
            ViewportRenderRequest req{};
            req.pixelWidth = 1920u;
            req.pixelHeight = 1080u;
            req.camera.projection = ProjectionType::Orthographic;
            req.camera.orthoHalfHeight = 10.0f;
            req.camera.target = farTarget;
            req.camera.position = farTarget + glm::vec3{0.0f, 50.0f, 0.0f};
            req.gridPlane = plane;
            req.showGrid = true;
            req.showLightGizmos = false;
            req.showRenderCameraFrustum = false;

            ViewportDrawList list{};
            buildViewportDrawList(emptyScene, req, list);
            REQUIRE_FALSE(list.backgroundLines.empty());

            const auto [minU, maxU, minV, maxV] = extractUvBounds(list.backgroundLines, plane);
            const float targetU = (plane == GridPlane::YZ) ? farTarget.z : farTarget.x;
            const float targetV = (plane == GridPlane::XZ) ? farTarget.z : farTarget.y;
            CHECK(minU < targetU);
            CHECK(maxU > targetU);
            CHECK(minV < targetV);
            CHECK(maxV > targetV);
            CHECK(0.5f * (minU + maxU) == Catch::Approx(targetU).margin(5.0f));
            CHECK(0.5f * (minV + maxV) == Catch::Approx(targetV).margin(5.0f));
        }

        // Perspective grid also follows large coordinates smoothly without clamping at +/-500,000.
        ViewportRenderRequest perspReq{};
        perspReq.pixelWidth = 1920u;
        perspReq.pixelHeight = 1080u;
        perspReq.camera.projection = ProjectionType::Perspective;
        perspReq.camera.target = farTarget;
        perspReq.camera.position = farTarget + glm::vec3{6.0f, 5.0f, 6.0f};
        perspReq.gridPlane = GridPlane::XZ;
        perspReq.showGrid = true;
        perspReq.showLightGizmos = false;
        perspReq.showRenderCameraFrustum = false;

        ViewportDrawList perspList{};
        buildViewportDrawList(emptyScene, perspReq, perspList);
        REQUIRE_FALSE(perspList.overlayLines.empty());
        const auto [pMinU, pMaxU, pMinV, pMaxV] =
            extractUvBounds(perspList.overlayLines, GridPlane::XZ);
        CHECK(pMinU < farTarget.x);
        CHECK(pMaxU > farTarget.x);
        CHECK(pMinV < farTarget.z);
        CHECK(pMaxV > farTarget.z);
    }

    SECTION("C5-026: Plane selection cage stays 1 mm from surface regardless of scale.y") {
        Scene scene;
        const ObjectId posScalePlane =
            scene.addObject(PrimitiveType::Plane, "HugeScaleY",
                            Transform{glm::vec3{0.0f, 2.5f, 0.0f}, glm::vec3{0.0f},
                                      glm::vec3{14.0f, 1000.0f, 14.0f}});
        const ObjectId negScalePlane =
            scene.addObject(PrimitiveType::Plane, "NegScaleY",
                            Transform{glm::vec3{0.0f, -1.0f, 0.0f}, glm::vec3{0.0f},
                                      glm::vec3{14.0f, -1000.0f, 14.0f}});
        const ObjectId wallPlane =
            scene.addObject(PrimitiveType::Plane, "RotatedWall",
                            Transform{glm::vec3{0.0f, 0.0f, 3.0f}, glm::vec3{90.0f, 0.0f, 0.0f},
                                      glm::vec3{10.0f, 500.0f, 10.0f}});

        // Camera above +Y facing horizontal planes -> cage must sit at planeY + 0.001f.
        ViewportRenderRequest req{};
        req.shadingMode = ShadingMode::Shaded;
        req.showGrid = false;
        req.showLightGizmos = false;
        req.showRenderCameraFrustum = false;
        req.camera.projection = ProjectionType::Perspective;
        req.camera.position = glm::vec3{0.0f, 8.0f, 8.0f};
        req.camera.target = glm::vec3{0.0f, 0.0f, 0.0f};

        ViewportDrawList list{};

        req.selection.setSingleObject(posScalePlane);
        buildViewportDrawList(scene, req, list);
        REQUIRE_FALSE(list.selectionCageLines.empty());
        for (const auto& v : list.selectionCageLines) {
            CHECK(v.position.y == Catch::Approx(2.5f + 0.001f).margin(1e-4f));
        }

        // Camera below the plane -> cage shifts to planeY - 0.001f (still 1 mm, never 1 m).
        req.camera.position = glm::vec3{0.0f, -5.0f, 8.0f};
        buildViewportDrawList(scene, req, list);
        REQUIRE_FALSE(list.selectionCageLines.empty());
        for (const auto& v : list.selectionCageLines) {
            CHECK(v.position.y == Catch::Approx(2.5f - 0.001f).margin(1e-4f));
        }

        // Negative scale.y = -1000 with camera above -> still sits at planeY + 0.001f.
        req.camera.position = glm::vec3{0.0f, 5.0f, 8.0f};
        req.selection.setSingleObject(negScalePlane);
        buildViewportDrawList(scene, req, list);
        REQUIRE_FALSE(list.selectionCageLines.empty());
        for (const auto& v : list.selectionCageLines) {
            CHECK(v.position.y == Catch::Approx(-1.0f + 0.001f).margin(1e-4f));
        }

        // Rotated vertical wall (local +Y rotated to world +Z) with scale.y = 500 -> z = 3.001f.
        req.camera.position = glm::vec3{0.0f, 0.0f, 10.0f};
        req.selection.setSingleObject(wallPlane);
        buildViewportDrawList(scene, req, list);
        REQUIRE_FALSE(list.selectionCageLines.empty());
        for (const auto& v : list.selectionCageLines) {
            CHECK(v.position.z == Catch::Approx(3.0f + 0.001f).margin(1e-4f));
        }
    }

    SECTION("C5-022: O(1) lookup tables resolve large multi-asset scenes and selections") {
        Scene scene;
        constexpr size_t kNumAssets = 64u;
        constexpr size_t kNumMaterials = 256u;
        constexpr size_t kNumObjects = 1000u;

        std::vector<TextureId> texIds;
        texIds.reserve(kNumAssets);
        std::vector<MeshId> meshIds;
        meshIds.reserve(kNumAssets);
        for (size_t i = 0; i < kNumAssets; ++i) {
            Texture tex = Texture::makeCheckerboard(4u, 4u, 2u);
            tex.colorSpace = (i % 2u == 0u) ? TextureColorSpace::Srgb : TextureColorSpace::Linear;
            texIds.push_back(scene.addTexture(std::move(tex)));
            meshIds.push_back(scene.addMesh(TriangleMesh::makeUnitCube()));
        }

        std::vector<MaterialId> matIds;
        matIds.reserve(kNumMaterials);
        for (size_t i = 0; i < kNumMaterials; ++i) {
            Material mat;
            mat.albedo = glm::vec3{static_cast<float>(i % 16u) / 15.0f,
                                   static_cast<float>((i / 16u) % 16u) / 15.0f, 0.5f};
            mat.albedoTextureId = texIds[i % kNumAssets];
            matIds.push_back(scene.addMaterial(std::move(mat)));
        }

        std::vector<ObjectId> selectedIds;
        selectedIds.reserve(kNumObjects / 2u);
        for (size_t i = 0; i < kNumObjects; ++i) {
            const MaterialId matId = matIds[i % kNumMaterials];
            const Transform xform{glm::vec3{static_cast<float>(i), 0.0f, 0.0f}};
            ObjectId oid{};
            if (i % 2u == 0u) {
                oid = scene.addMeshObject(meshIds[i % kNumAssets], "MeshObj", xform, matId);
            } else {
                oid = scene.addObject(PrimitiveType::Box, "BoxObj", xform, matId);
            }
            if (i % 2u == 0u) {
                selectedIds.push_back(oid);
            }
        }

        ViewportRenderRequest req{};
        req.shadingMode = ShadingMode::Shaded;
        req.showGrid = false;
        req.showLightGizmos = false;
        req.showRenderCameraFrustum = false;
        req.selection.setObjects(selectedIds);

        ViewportDrawList list{};
        buildViewportDrawList(scene, req, list);

        REQUIRE(list.meshItems.size() == kNumObjects);
        size_t selectedCount = 0u;
        for (size_t i = 0; i < kNumObjects; ++i) {
            const auto& item = list.meshItems[i];
            const size_t matIdx = i % kNumMaterials;
            const float expectedR = static_cast<float>(matIdx % 16u) / 15.0f;
            const float expectedG = static_cast<float>((matIdx / 16u) % 16u) / 15.0f;
            CHECK(item.albedo.r == Catch::Approx(expectedR));
            CHECK(item.albedo.g == Catch::Approx(expectedG));

            const bool expectSelected = (i % 2u == 0u);
            CHECK(item.selected == expectSelected);
            if (item.selected) {
                ++selectedCount;
            }

            if (i % 2u == 0u) {
                REQUIRE(item.mesh != nullptr);
                CHECK(item.mesh->id == meshIds[i % kNumAssets]);
                REQUIRE(item.albedoTexture != nullptr);
                CHECK(item.albedoTexture->id == texIds[matIdx % kNumAssets]);
                CHECK(item.albedoTextureIsSrgb == ((matIdx % kNumAssets) % 2u == 0u));
            } else {
                CHECK(item.mesh == nullptr);
                CHECK(item.albedoTexture == nullptr);
            }
        }
        CHECK(selectedCount == selectedIds.size());
        CHECK_FALSE(list.selectionCageLines.empty());
        CHECK(list.selectionCageLines.size() % 2u == 0u);
    }
}

TEST_CASE("buildViewportDrawList propagates and sanitizes alpha cutout and opacity",
          "[gfx][viewport_draw_list]") {
    using rs::gfx::buildViewportDrawList;
    using rs::gfx::ViewportDrawList;
    using rs::gfx::ViewportRenderRequest;
    using rs::scene::AlphaMode;
    using rs::scene::Material;
    using rs::scene::PrimitiveType;
    using rs::scene::Scene;
    using rs::scene::Texture;
    using rs::scene::TextureColorSpace;
    using rs::scene::TriangleMesh;

    Scene scene;
    const auto meshId = scene.addMesh(TriangleMesh::makeUnitCube());

    Texture tex = Texture::makeCheckerboard(4u, 4u, 2u);
    tex.colorSpace = TextureColorSpace::Srgb;
    const auto texId = scene.addTexture(std::move(tex));

    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    // 0: Default material values
    Material matDefault;
    const auto matDefaultId = scene.addMaterial(matDefault);

    // 1: AlphaMode::Mask with valid cutoff/opacity and albedo texture
    Material matMask;
    matMask.alphaMode = AlphaMode::Mask;
    matMask.alphaCutoff = 0.35f;
    matMask.opacity = 0.80f;
    matMask.albedoTextureId = texId;
    const auto matMaskId = scene.addMaterial(matMask);

    // 2: AlphaMode::Blend with valid translucent opacity and boundary cutoff
    Material matBlend;
    matBlend.alphaMode = AlphaMode::Blend;
    matBlend.alphaCutoff = 0.0f;
    matBlend.opacity = 0.40f;
    const auto matBlendId = scene.addMaterial(matBlend);

    // 3: Out-of-range low values clamp to 0.0f
    Material matLowClamp;
    matLowClamp.alphaMode = AlphaMode::Mask;
    matLowClamp.alphaCutoff = -0.5f;
    matLowClamp.opacity = -1.25f;
    const auto matLowClampId = scene.addMaterial(matLowClamp);

    // 4: Out-of-range high values clamp to 1.0f
    Material matHighClamp;
    matHighClamp.alphaMode = AlphaMode::Blend;
    matHighClamp.alphaCutoff = 2.5f;
    matHighClamp.opacity = 3.0f;
    const auto matHighClampId = scene.addMaterial(matHighClamp);

    // 5: NaN values fall back to defaults (cutoff = 0.5f, opacity = 1.0f)
    Material matNan;
    matNan.alphaMode = AlphaMode::Mask;
    matNan.alphaCutoff = kNan;
    matNan.opacity = kNan;
    const auto matNanId = scene.addMaterial(matNan);

    // 6: +Inf / -Inf values fall back to defaults (cutoff = 0.5f, opacity = 1.0f)
    Material matInf;
    matInf.alphaMode = AlphaMode::Blend;
    matInf.alphaCutoff = kInf;
    matInf.opacity = -kInf;
    const auto matInfId = scene.addMaterial(matInf);

    // 7: Invalid raw AlphaMode enum value sanitizes safely to Opaque
    Material matBadEnum;
    matBadEnum.alphaMode = static_cast<AlphaMode>(99u);
    matBadEnum.alphaCutoff = -kInf;
    matBadEnum.opacity = kInf;
    const auto matBadEnumId = scene.addMaterial(matBadEnum);

    scene.addObject(PrimitiveType::Sphere, "DefaultObj", {}, matDefaultId);
    scene.addMeshObject(meshId, "MaskMesh", {}, matMaskId);
    scene.addObject(PrimitiveType::Plane, "BlendPlane", {}, matBlendId);
    scene.addObject(PrimitiveType::Box, "LowClampBox", {}, matLowClampId);
    scene.addObject(PrimitiveType::Cylinder, "HighClampCyl", {}, matHighClampId);
    scene.addObject(PrimitiveType::Cone, "NanCone", {}, matNanId);
    scene.addObject(PrimitiveType::Sphere, "InfSphere", {}, matInfId);
    scene.addObject(PrimitiveType::Box, "BadEnumBox", {}, matBadEnumId);

    ViewportRenderRequest req{};
    req.showGrid = false;
    req.showLightGizmos = false;
    req.showRenderCameraFrustum = false;

    ViewportDrawList list{};
    buildViewportDrawList(scene, req, list);

    REQUIRE(list.meshItems.size() == 8u);

    CHECK(list.meshItems[0].alphaMode == AlphaMode::Opaque);
    CHECK(list.meshItems[0].alphaCutoff == Catch::Approx(0.5f));
    CHECK(list.meshItems[0].opacity == Catch::Approx(1.0f));

    CHECK(list.meshItems[1].alphaMode == AlphaMode::Mask);
    CHECK(list.meshItems[1].alphaCutoff == Catch::Approx(0.35f));
    CHECK(list.meshItems[1].opacity == Catch::Approx(0.80f));
    CHECK(list.meshItems[1].albedoTexture != nullptr);

    CHECK(list.meshItems[2].alphaMode == AlphaMode::Blend);
    CHECK(list.meshItems[2].alphaCutoff == Catch::Approx(0.0f));
    CHECK(list.meshItems[2].opacity == Catch::Approx(0.40f));

    CHECK(list.meshItems[3].alphaMode == AlphaMode::Mask);
    CHECK(list.meshItems[3].alphaCutoff == Catch::Approx(0.0f));
    CHECK(list.meshItems[3].opacity == Catch::Approx(0.0f));

    CHECK(list.meshItems[4].alphaMode == AlphaMode::Blend);
    CHECK(list.meshItems[4].alphaCutoff == Catch::Approx(1.0f));
    CHECK(list.meshItems[4].opacity == Catch::Approx(1.0f));

    CHECK(list.meshItems[5].alphaMode == AlphaMode::Mask);
    CHECK(list.meshItems[5].alphaCutoff == Catch::Approx(0.5f));
    CHECK(list.meshItems[5].opacity == Catch::Approx(1.0f));

    CHECK(list.meshItems[6].alphaMode == AlphaMode::Blend);
    CHECK(list.meshItems[6].alphaCutoff == Catch::Approx(0.5f));
    CHECK(list.meshItems[6].opacity == Catch::Approx(1.0f));

    CHECK(list.meshItems[7].alphaMode == AlphaMode::Opaque);
    CHECK(list.meshItems[7].alphaCutoff == Catch::Approx(0.5f));
    CHECK(list.meshItems[7].opacity == Catch::Approx(1.0f));
}
