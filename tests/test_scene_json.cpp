#include "io/scene_json.hpp"

#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>

namespace {

constexpr double kFloatMargin = 1e-5;

void requireVec3Near(const glm::vec3& actual, const glm::vec3& expected) {
    REQUIRE(actual.x == Catch::Approx(expected.x).margin(kFloatMargin));
    REQUIRE(actual.y == Catch::Approx(expected.y).margin(kFloatMargin));
    REQUIRE(actual.z == Catch::Approx(expected.z).margin(kFloatMargin));
}

void requireTransformNear(const rs::core::Transform& actual, const rs::core::Transform& expected) {
    requireVec3Near(actual.position, expected.position);
    requireVec3Near(actual.rotationDeg, expected.rotationDeg);
    requireVec3Near(actual.scale, expected.scale);
}

void requireSceneEquivalent(const rs::scene::Scene& actual, const rs::scene::Scene& expected) {
    // Render settings
    const auto& actualSettings = actual.renderSettings();
    const auto& expectedSettings = expected.renderSettings();
    REQUIRE(actualSettings.width == expectedSettings.width);
    REQUIRE(actualSettings.height == expectedSettings.height);
    REQUIRE(actualSettings.samplesPerPixel == expectedSettings.samplesPerPixel);
    REQUIRE(actualSettings.maxDepth == expectedSettings.maxDepth);
    requireVec3Near(actualSettings.backgroundColor, expectedSettings.backgroundColor);
    REQUIRE(actualSettings.samplePattern == expectedSettings.samplePattern);
    REQUIRE(actualSettings.reconstructionFilter == expectedSettings.reconstructionFilter);
    REQUIRE(actualSettings.filterRadius ==
            Catch::Approx(expectedSettings.filterRadius).margin(kFloatMargin));
    REQUIRE(actualSettings.adaptiveSampling == expectedSettings.adaptiveSampling);
    REQUIRE(actualSettings.minAdaptiveSamples == expectedSettings.minAdaptiveSamples);
    REQUIRE(actualSettings.adaptiveThreshold ==
            Catch::Approx(expectedSettings.adaptiveThreshold).margin(kFloatMargin));
    REQUIRE(actualSettings.showSampleHeatmap == expectedSettings.showSampleHeatmap);
    REQUIRE(actualSettings.enableDof == expectedSettings.enableDof);
    REQUIRE(actualSettings.aperture ==
            Catch::Approx(expectedSettings.aperture).margin(kFloatMargin));
    REQUIRE(actualSettings.focusDistance ==
            Catch::Approx(expectedSettings.focusDistance).margin(kFloatMargin));
    REQUIRE(actualSettings.useSkyGradient == expectedSettings.useSkyGradient);
    REQUIRE(actualSettings.ambientStrength ==
            Catch::Approx(expectedSettings.ambientStrength).margin(kFloatMargin));
    REQUIRE(actualSettings.enableShadows == expectedSettings.enableShadows);
    REQUIRE(actualSettings.enableReflections == expectedSettings.enableReflections);
    REQUIRE(actualSettings.enableRefractions == expectedSettings.enableRefractions);
    REQUIRE(actualSettings.enableFog == expectedSettings.enableFog);
    REQUIRE(actualSettings.fogDensity ==
            Catch::Approx(expectedSettings.fogDensity).margin(kFloatMargin));
    requireVec3Near(actualSettings.fogColor, expectedSettings.fogColor);
    REQUIRE(actualSettings.exposure ==
            Catch::Approx(expectedSettings.exposure).margin(kFloatMargin));
    REQUIRE(actualSettings.acesToneMap == expectedSettings.acesToneMap);
    REQUIRE(actualSettings.threadCount == expectedSettings.threadCount);

    // Render camera
    const auto& actualCam = actual.renderCamera();
    const auto& expectedCam = expected.renderCamera();
    REQUIRE(actualCam.projection == expectedCam.projection);
    requireVec3Near(actualCam.position, expectedCam.position);
    requireVec3Near(actualCam.target, expectedCam.target);
    requireVec3Near(actualCam.up, expectedCam.up);
    REQUIRE(actualCam.fovYDeg == Catch::Approx(expectedCam.fovYDeg).margin(kFloatMargin));
    REQUIRE(actualCam.nearPlane == Catch::Approx(expectedCam.nearPlane).margin(kFloatMargin));
    REQUIRE(actualCam.farPlane == Catch::Approx(expectedCam.farPlane).margin(kFloatMargin));
    REQUIRE(actualCam.orthoHalfHeight ==
            Catch::Approx(expectedCam.orthoHalfHeight).margin(kFloatMargin));
    REQUIRE(actualCam.orthoNear == Catch::Approx(expectedCam.orthoNear).margin(kFloatMargin));
    REQUIRE(actualCam.orthoFar == Catch::Approx(expectedCam.orthoFar).margin(kFloatMargin));

    // Materials
    REQUIRE(actual.materials().size() == expected.materials().size());
    for (size_t i = 0; i < expected.materials().size(); ++i) {
        const auto& a = actual.materials()[i];
        const auto& e = expected.materials()[i];
        REQUIRE(a.id == e.id);
        REQUIRE(a.name == e.name);
        requireVec3Near(a.albedo, e.albedo);
        requireVec3Near(a.specular, e.specular);
        REQUIRE(a.shininess == Catch::Approx(e.shininess).margin(kFloatMargin));
        REQUIRE(a.reflectivity == Catch::Approx(e.reflectivity).margin(kFloatMargin));
        REQUIRE(a.transmission == Catch::Approx(e.transmission).margin(kFloatMargin));
        REQUIRE(a.ior == Catch::Approx(e.ior).margin(kFloatMargin));
        requireVec3Near(a.emission, e.emission);
        REQUIRE(a.metallic == Catch::Approx(e.metallic).margin(kFloatMargin));
        REQUIRE(a.roughness == Catch::Approx(e.roughness).margin(kFloatMargin));
    }

    // Objects
    REQUIRE(actual.objects().size() == expected.objects().size());
    for (size_t i = 0; i < expected.objects().size(); ++i) {
        const auto& a = actual.objects()[i];
        const auto& e = expected.objects()[i];
        REQUIRE(a.id == e.id);
        REQUIRE(a.name == e.name);
        REQUIRE(a.primitive == e.primitive);
        REQUIRE(a.visible == e.visible);
        REQUIRE(a.materialId == e.materialId);
        requireTransformNear(a.transform, e.transform);
    }

    // Lights
    REQUIRE(actual.lights().size() == expected.lights().size());
    for (size_t i = 0; i < expected.lights().size(); ++i) {
        const auto& a = actual.lights()[i];
        const auto& e = expected.lights()[i];
        REQUIRE(a.id == e.id);
        REQUIRE(a.name == e.name);
        REQUIRE(a.type == e.type);
        REQUIRE(a.enabled == e.enabled);
        requireVec3Near(a.color, e.color);
        REQUIRE(a.intensity == Catch::Approx(e.intensity).margin(kFloatMargin));
        requireTransformNear(a.transform, e.transform);
    }
}

struct TempSceneFileGuard {
    std::filesystem::path path;

    explicit TempSceneFileGuard(std::string_view tag) {
        static std::atomic<uint64_t> s_counter{0};
        const auto nowTicks = std::chrono::steady_clock::now().time_since_epoch().count();
        const uint64_t seq = s_counter.fetch_add(1, std::memory_order_relaxed);
        const std::string filename = "raysplitter_test_" + std::string(tag) + "_" +
                                     std::to_string(nowTicks) + "_" + std::to_string(seq) +
                                     ".scene.json";
        path = std::filesystem::temp_directory_path() / filename;
    }

    ~TempSceneFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        std::filesystem::path tmp = path;
        tmp += ".tmp";
        std::filesystem::remove(tmp, ec);
        std::filesystem::path bak = path;
        bak += ".bak";
        std::filesystem::remove(bak, ec);
    }

    TempSceneFileGuard(const TempSceneFileGuard&) = delete;
    TempSceneFileGuard& operator=(const TempSceneFileGuard&) = delete;
};

} // namespace

TEST_CASE("Scene JSON round-trips default scene accurately", "[io][scene_json]") {
    const rs::scene::Scene original = rs::scene::Scene::createDefaultScene();

    const auto serialized = rs::io::serializeSceneToJson(original);
    REQUIRE(serialized.isOk());
    REQUIRE_FALSE(serialized.value().empty());
    REQUIRE(serialized.value().find("\"schemaVersion\": 1") != std::string::npos);
    REQUIRE(serialized.value().find("\"RaySplitter\"") != std::string::npos);

    const auto deserialized = rs::io::deserializeSceneFromJson(serialized.value());
    REQUIRE(deserialized.isOk());

    requireSceneEquivalent(deserialized.value(), original);
}

TEST_CASE("Scene JSON round-trips all primitives, lights, and orthographic camera",
          "[io][scene_json]") {
    rs::scene::Scene scene;
    auto& settings = scene.renderSettings();
    settings.width = 1920;
    settings.height = 1080;
    settings.samplesPerPixel = 16;
    settings.maxDepth = 8;
    settings.backgroundColor = {0.15f, 0.25f, 0.35f};
    settings.samplePattern = rs::scene::SamplePattern::Stratified;
    settings.reconstructionFilter = rs::scene::ReconstructionFilter::BlackmanHarris;
    settings.filterRadius = 2.25f;
    settings.adaptiveSampling = false;
    settings.minAdaptiveSamples = 8;
    settings.adaptiveThreshold = 0.004f;
    settings.showSampleHeatmap = true;
    settings.enableDof = true;
    settings.aperture = 0.22f;
    settings.focusDistance = 11.25f;
    settings.useSkyGradient = false;
    settings.ambientStrength = 0.25f;
    settings.enableShadows = false;
    settings.enableReflections = false;
    settings.enableRefractions = false;
    settings.enableFog = true;
    settings.fogDensity = 0.085f;
    settings.fogColor = {0.42f, 0.53f, 0.64f};
    settings.exposure = 1.75f;
    settings.acesToneMap = false;
    settings.threadCount = 6;

    auto& cam = scene.renderCamera();
    cam.projection = rs::scene::ProjectionType::Orthographic;
    cam.position = {10.0f, 12.0f, -8.0f};
    cam.target = {1.0f, 2.0f, 3.0f};
    cam.up = {0.0f, 0.0f, -1.0f};
    cam.fovYDeg = 60.0f;
    cam.nearPlane = 0.1f;
    cam.farPlane = 250.0f;
    cam.orthoHalfHeight = 7.5f;
    cam.orthoNear = -100.0f;
    cam.orthoFar = 100.0f;

    rs::scene::Material glass{};
    glass.name = "Glass";
    glass.albedo = {0.95f, 0.98f, 1.0f};
    glass.specular = {0.9f, 0.9f, 0.9f};
    glass.shininess = 128.0f;
    glass.reflectivity = 0.15f;
    glass.transmission = 0.85f;
    glass.ior = 1.52f;
    glass.emission = {0.01f, 0.02f, 0.03f};
    glass.metallic = 0.05f;
    glass.roughness = 0.08f;
    const auto glassId = scene.addMaterial(glass);

    const rs::core::Transform t1{{1.0f, 2.0f, 3.0f}, {15.0f, 30.0f, 45.0f}, {1.5f, 0.5f, 2.0f}};
    const rs::core::Transform t2{{-2.0f, 0.0f, 4.0f}, {0.0f, -90.0f, 0.0f}, {-1.0f, 2.0f, 1.0f}};

    scene.addObject(rs::scene::PrimitiveType::Sphere, "S", t1, glassId);
    scene.addObject(rs::scene::PrimitiveType::Box, "B", t2, glassId);
    scene.addObject(rs::scene::PrimitiveType::Cylinder, "Cy", t1, glassId);
    scene.addObject(rs::scene::PrimitiveType::Cone, "Co", t2, glassId);
    const auto planeId = scene.addObject(rs::scene::PrimitiveType::Plane, "Pl", t1, glassId);
    auto* plane = scene.findObject(planeId);
    REQUIRE(plane != nullptr);
    plane->visible = false;

    const auto ptId = scene.addLight(rs::scene::LightType::Point, "Point", t1);
    auto* ptLight = scene.findLight(ptId);
    REQUIRE(ptLight != nullptr);
    ptLight->color = {1.0f, 0.8f, 0.6f};
    ptLight->intensity = 4.5f;

    const auto dirId = scene.addLight(rs::scene::LightType::Directional, "Sun", t2);
    auto* dirLight = scene.findLight(dirId);
    REQUIRE(dirLight != nullptr);
    dirLight->enabled = false;
    dirLight->color = {0.9f, 0.95f, 1.0f};
    dirLight->intensity = 1.25f;

    const auto serialized = rs::io::serializeSceneToJson(scene);
    REQUIRE(serialized.isOk());

    const auto loaded = rs::io::deserializeSceneFromJson(serialized.value());
    REQUIRE(loaded.isOk());

    requireSceneEquivalent(loaded.value(), scene);
}

TEST_CASE("Deserialization restores ID high-water marks without collisions", "[io][scene_json]") {
    constexpr std::string_view kJson = R"({
        "schemaVersion": 1,
        "app": "RaySplitter",
        "materials": [
            { "id": 17, "name": "Gold", "albedo": [0.9, 0.7, 0.2] }
        ],
        "objects": [
            {
                "id": 42,
                "name": "Hero Sphere",
                "primitive": "sphere",
                "materialId": 17,
                "transform": { "position": [0, 1, 0], "rotationDeg": [0, 0, 0], "scale": [1, 1, 1] }
            }
        ],
        "lights": [
            {
                "id": 99,
                "name": "Key",
                "type": "point",
                "color": [1, 1, 1],
                "intensity": 3.0
            }
        ]
    })";

    auto loadedRes = rs::io::deserializeSceneFromJson(kJson);
    REQUIRE(loadedRes.isOk());

    rs::scene::Scene scene = std::move(loadedRes).value();
    REQUIRE(scene.findObject(rs::core::ObjectId{42}) != nullptr);
    REQUIRE(scene.findMaterial(rs::core::MaterialId{17}) != nullptr);
    REQUIRE(scene.findLight(rs::core::LightId{99}) != nullptr);

    const auto nextObjectId = scene.addObject(rs::scene::PrimitiveType::Box, "After Load");
    REQUIRE(nextObjectId.value >= 43);
    REQUIRE(nextObjectId != rs::core::ObjectId{42});
    REQUIRE(scene.findObject(nextObjectId) != nullptr);

    rs::scene::Material extraMat{};
    extraMat.name = "Extra";
    const auto nextMaterialId = scene.addMaterial(extraMat);
    REQUIRE(nextMaterialId.value >= 18);
    REQUIRE(nextMaterialId != rs::core::MaterialId{17});

    const auto nextLightId = scene.addLight(rs::scene::LightType::Directional, "Fill");
    REQUIRE(nextLightId.value >= 100);
    REQUIRE(nextLightId != rs::core::LightId{99});
}

TEST_CASE("Disk save/load round-trip and atomic overwrite", "[io][scene_json]") {
    TempSceneFileGuard tempFile("disk_roundtrip");

    const rs::scene::Scene original = rs::scene::Scene::createDefaultScene();
    const auto saveRes1 = rs::io::saveSceneToFile(original, tempFile.path);
    REQUIRE(saveRes1.isOk());
    REQUIRE(std::filesystem::exists(tempFile.path));

    std::filesystem::path tempArtifact = tempFile.path;
    tempArtifact += ".tmp";
    REQUIRE_FALSE(std::filesystem::exists(tempArtifact));

    const auto loadRes1 = rs::io::loadSceneFromFile(tempFile.path);
    REQUIRE(loadRes1.isOk());
    requireSceneEquivalent(loadRes1.value(), original);

    // Modify scene and atomically overwrite the existing file on disk.
    rs::scene::Scene updated = original;
    updated.renderSettings().width = 800;
    updated.renderSettings().height = 600;
    updated.renderCamera().projection = rs::scene::ProjectionType::Orthographic;
    updated.addObject(
        rs::scene::PrimitiveType::Cone, "Added After Save",
        rs::core::Transform{{3.0f, 1.0f, -2.0f}, {0.0f, 45.0f, 0.0f}, {1.0f, 2.0f, 1.0f}});

    const auto saveRes2 = rs::io::saveSceneToFile(updated, tempFile.path);
    REQUIRE(saveRes2.isOk());
    REQUIRE_FALSE(std::filesystem::exists(tempArtifact));

    const auto loadRes2 = rs::io::loadSceneFromFile(tempFile.path);
    REQUIRE(loadRes2.isOk());
    requireSceneEquivalent(loadRes2.value(), updated);
}

TEST_CASE("Zero-scale sanitization prevents singular transforms", "[io][scene_json]") {
    constexpr std::string_view kJson = R"({
        "schemaVersion": 1,
        "materials": [],
        "objects": [
            {
                "id": 1,
                "name": "Collapsed Box",
                "primitive": "box",
                "transform": {
                    "position": [1, 2, 3],
                    "rotationDeg": [0, 30, 0],
                    "scale": [0, 0, 0]
                }
            }
        ],
        "lights": [
            {
                "id": 1,
                "name": "Collapsed Light",
                "type": "directional",
                "transform": {
                    "position": [0, 5, 0],
                    "rotationDeg": [45, 0, 0],
                    "scale": [0, -0.0000001, 0]
                }
            }
        ]
    })";

    const auto loadedRes = rs::io::deserializeSceneFromJson(kJson);
    REQUIRE(loadedRes.isOk());

    const auto& scene = loadedRes.value();
    // Empty materials array must still guarantee at least one fallback material.
    REQUIRE_FALSE(scene.materials().empty());

    REQUIRE(scene.objects().size() == 1);
    const glm::vec3 objScale = scene.objects()[0].transform.scale;
    REQUIRE(std::abs(objScale.x) >= rs::core::kMinScale);
    REQUIRE(std::abs(objScale.y) >= rs::core::kMinScale);
    REQUIRE(std::abs(objScale.z) >= rs::core::kMinScale);

    REQUIRE(scene.lights().size() == 1);
    const glm::vec3 lightScale = scene.lights()[0].transform.scale;
    REQUIRE(std::abs(lightScale.x) >= rs::core::kMinScale);
    REQUIRE(std::abs(lightScale.y) >= rs::core::kMinScale);
    REQUIRE(std::abs(lightScale.z) >= rs::core::kMinScale);
}

TEST_CASE("Scene JSON deserialization rejects invalid inputs cleanly", "[io][scene_json]") {
    SECTION("Malformed JSON syntax") {
        const auto res = rs::io::deserializeSceneFromJson("{ \"schemaVersion\": 1, broken }");
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("Empty JSON input") {
        const auto res = rs::io::deserializeSceneFromJson("");
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("Non-object root") {
        REQUIRE(rs::io::deserializeSceneFromJson("[1, 2, 3]").isErr());
        REQUIRE(rs::io::deserializeSceneFromJson("42").isErr());
        REQUIRE(rs::io::deserializeSceneFromJson("\"hello\"").isErr());
        REQUIRE(rs::io::deserializeSceneFromJson("null").isErr());
    }

    SECTION("Missing schemaVersion") {
        const auto res =
            rs::io::deserializeSceneFromJson(R"({"app": "RaySplitter", "objects": []})");
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("Non-integer schemaVersion") {
        REQUIRE(rs::io::deserializeSceneFromJson(R"({"schemaVersion": "1"})").isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(R"({"schemaVersion": true})").isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(R"({"schemaVersion": 1.5})").isErr());
    }

    SECTION("Unsupported schemaVersion") {
        const auto futureRes = rs::io::deserializeSceneFromJson(R"({"schemaVersion": 99})");
        REQUIRE(futureRes.isErr());
        REQUIRE_FALSE(futureRes.error().empty());

        const auto zeroRes = rs::io::deserializeSceneFromJson(R"({"schemaVersion": 0})");
        REQUIRE(zeroRes.isErr());
    }

    SECTION("Unknown primitive string") {
        constexpr std::string_view kJson = R"({
            "schemaVersion": 1,
            "objects": [
                { "id": 1, "name": "Bad", "primitive": "torus" }
            ]
        })";
        const auto res = rs::io::deserializeSceneFromJson(kJson);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("Unknown light type string") {
        constexpr std::string_view kJson = R"({
            "schemaVersion": 1,
            "lights": [
                { "id": 1, "name": "Bad", "type": "spotlight" }
            ]
        })";
        const auto res = rs::io::deserializeSceneFromJson(kJson);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("Unknown camera projection string") {
        constexpr std::string_view kJson = R"({
            "schemaVersion": 1,
            "renderCamera": { "projection": "fisheye" }
        })";
        const auto res = rs::io::deserializeSceneFromJson(kJson);
        REQUIRE(res.isErr());
    }

    SECTION("Invalid vec3 array lengths and element types") {
        constexpr std::string_view kTooShort = R"({
            "schemaVersion": 1,
            "renderSettings": { "backgroundColor": [0.1, 0.2] }
        })";
        REQUIRE(rs::io::deserializeSceneFromJson(kTooShort).isErr());

        constexpr std::string_view kTooLong = R"({
            "schemaVersion": 1,
            "renderSettings": { "backgroundColor": [0.1, 0.2, 0.3, 0.4] }
        })";
        REQUIRE(rs::io::deserializeSceneFromJson(kTooLong).isErr());

        constexpr std::string_view kBadElement = R"({
            "schemaVersion": 1,
            "renderCamera": { "position": [1.0, "two", 3.0] }
        })";
        REQUIRE(rs::io::deserializeSceneFromJson(kBadElement).isErr());

        constexpr std::string_view kOverflowFloat = R"({
            "schemaVersion": 1,
            "renderCamera": { "position": [1e50, 0.0, 0.0] }
        })";
        REQUIRE(rs::io::deserializeSceneFromJson(kOverflowFloat).isErr());
    }

    SECTION("Missing file on disk") {
        const std::filesystem::path missingPath =
            std::filesystem::temp_directory_path() /
            "raysplitter_definitely_missing_9f83a1.scene.json";
        std::error_code ec;
        std::filesystem::remove(missingPath, ec);

        const auto res = rs::io::loadSceneFromFile(missingPath);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("Duplicate entity IDs") {
        constexpr std::string_view kDuplicateObj = R"({
            "schemaVersion": 1,
            "objects": [
                { "id": 5, "name": "A", "primitive": "sphere" },
                { "id": 5, "name": "B", "primitive": "box" }
            ]
        })";
        const auto res = rs::io::deserializeSceneFromJson(kDuplicateObj);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }
}

TEST_CASE("Deserialization accepts case-insensitive enum names and minimal JSON",
          "[io][scene_json]") {
    constexpr std::string_view kJson = R"({
        "schemaVersion": 1,
        "renderCamera": { "projection": "Orthographic" },
        "objects": [
            { "name": "CapSphere", "primitive": "Sphere" }
        ],
        "lights": [
            { "name": "CapDir", "type": "DIRECTIONAL" }
        ]
    })";

    const auto res = rs::io::deserializeSceneFromJson(kJson);
    REQUIRE(res.isOk());

    const auto& scene = res.value();
    REQUIRE(scene.renderCamera().projection == rs::scene::ProjectionType::Orthographic);
    REQUIRE_FALSE(scene.materials().empty());
    REQUIRE(scene.objects().size() == 1);
    REQUIRE(scene.objects()[0].primitive == rs::scene::PrimitiveType::Sphere);
    REQUIRE(scene.objects()[0].id.valid());
    REQUIRE(scene.objects()[0].materialId == scene.materials().front().id);
    REQUIRE(scene.lights().size() == 1);
    REQUIRE(scene.lights()[0].type == rs::scene::LightType::Directional);
    REQUIRE(scene.lights()[0].id.valid());
}

TEST_CASE("Legacy v1 renderSettings JSON loads cleanly with Epic 2 defaults", "[io][scene_json]") {
    constexpr std::string_view kLegacyV1Json = R"({
        "schemaVersion": 1,
        "app": "RaySplitter",
        "renderSettings": {
            "width": 640,
            "height": 480,
            "samplesPerPixel": 2,
            "maxDepth": 4,
            "backgroundColor": [0.1, 0.2, 0.3]
        }
    })";

    const auto res = rs::io::deserializeSceneFromJson(kLegacyV1Json);
    REQUIRE(res.isOk());

    const rs::scene::RenderSettings defaults{};
    const auto& loaded = res.value().renderSettings();
    REQUIRE(loaded.width == 640);
    REQUIRE(loaded.height == 480);
    REQUIRE(loaded.samplesPerPixel == 2);
    REQUIRE(loaded.maxDepth == 4);
    requireVec3Near(loaded.backgroundColor, glm::vec3{0.1f, 0.2f, 0.3f});

    REQUIRE(loaded.samplePattern == rs::scene::SamplePattern::R2QuasiRandom);
    REQUIRE(loaded.reconstructionFilter == rs::scene::ReconstructionFilter::Mitchell);
    REQUIRE(loaded.filterRadius == Catch::Approx(defaults.filterRadius).margin(kFloatMargin));
    REQUIRE(loaded.adaptiveSampling == true);
    REQUIRE(loaded.minAdaptiveSamples == defaults.minAdaptiveSamples);
    REQUIRE(loaded.adaptiveThreshold ==
            Catch::Approx(defaults.adaptiveThreshold).margin(kFloatMargin));
    REQUIRE(loaded.showSampleHeatmap == false);
    REQUIRE(loaded.enableDof == false);
    REQUIRE(loaded.aperture == Catch::Approx(defaults.aperture).margin(kFloatMargin));
    REQUIRE(loaded.focusDistance == Catch::Approx(defaults.focusDistance).margin(kFloatMargin));

    REQUIRE(loaded.useSkyGradient == defaults.useSkyGradient);
    REQUIRE(loaded.ambientStrength == Catch::Approx(defaults.ambientStrength).margin(kFloatMargin));
    REQUIRE(loaded.enableShadows == defaults.enableShadows);
    REQUIRE(loaded.enableReflections == defaults.enableReflections);
    REQUIRE(loaded.enableRefractions == defaults.enableRefractions);
    REQUIRE(loaded.enableFog == defaults.enableFog);
    REQUIRE(loaded.fogDensity == Catch::Approx(defaults.fogDensity).margin(kFloatMargin));
    requireVec3Near(loaded.fogColor, defaults.fogColor);
    REQUIRE(loaded.exposure == Catch::Approx(defaults.exposure).margin(kFloatMargin));
    REQUIRE(loaded.acesToneMap == defaults.acesToneMap);
    REQUIRE(loaded.threadCount == defaults.threadCount);

    SECTION("Invalid types on Epic 2 renderSettings fields are rejected") {
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"enableFog": "yes"}})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"fogColor": [0.1, 0.2]}})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"threadCount": -2}})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"exposure": 1e50}})")
                    .isErr());
    }

    SECTION("Invalid samplePattern and reconstructionFilter values are rejected cleanly") {
        const auto badPattern = rs::io::deserializeSceneFromJson(
            R"({"schemaVersion": 1, "renderSettings": {"samplePattern": "halton"}})");
        REQUIRE(badPattern.isErr());
        REQUIRE_FALSE(badPattern.error().empty());

        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"samplePattern": 42}})")
                    .isErr());

        const auto badFilter = rs::io::deserializeSceneFromJson(
            R"({"schemaVersion": 1, "renderSettings": {"reconstructionFilter": "lanczos"}})");
        REQUIRE(badFilter.isErr());
        REQUIRE_FALSE(badFilter.error().empty());

        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"reconstructionFilter": true}})")
                    .isErr());

        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"adaptiveSampling": "true"}})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"minAdaptiveSamples": -1}})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"filterRadius": 1e50}})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"enableDof": 1}})")
                    .isErr());
    }
}

TEST_CASE("SamplePattern and ReconstructionFilter enums round-trip and parse case-insensitively",
          "[io][scene_json]") {
    constexpr std::array<rs::scene::SamplePattern, 4> kPatterns = {
        rs::scene::SamplePattern::R2QuasiRandom,
        rs::scene::SamplePattern::Stratified,
        rs::scene::SamplePattern::UniformGrid,
        rs::scene::SamplePattern::Random,
    };
    constexpr std::array<rs::scene::ReconstructionFilter, 5> kFilters = {
        rs::scene::ReconstructionFilter::Mitchell, rs::scene::ReconstructionFilter::BlackmanHarris,
        rs::scene::ReconstructionFilter::Gaussian, rs::scene::ReconstructionFilter::Tent,
        rs::scene::ReconstructionFilter::Box,
    };

    for (const auto pattern : kPatterns) {
        for (const auto filter : kFilters) {
            rs::scene::Scene scene;
            scene.renderSettings().samplePattern = pattern;
            scene.renderSettings().reconstructionFilter = filter;

            const auto serialized = rs::io::serializeSceneToJson(scene);
            REQUIRE(serialized.isOk());

            const auto loaded = rs::io::deserializeSceneFromJson(serialized.value());
            REQUIRE(loaded.isOk());
            REQUIRE(loaded.value().renderSettings().samplePattern == pattern);
            REQUIRE(loaded.value().renderSettings().reconstructionFilter == filter);
        }
    }

    constexpr std::string_view kCaseInsensitiveJson = R"({
        "schemaVersion": 1,
        "renderSettings": {
            "samplePattern": "UNIFORM_GRID",
            "reconstructionFilter": "Blackman_Harris"
        }
    })";
    const auto parsed = rs::io::deserializeSceneFromJson(kCaseInsensitiveJson);
    REQUIRE(parsed.isOk());
    REQUIRE(parsed.value().renderSettings().samplePattern == rs::scene::SamplePattern::UniformGrid);
    REQUIRE(parsed.value().renderSettings().reconstructionFilter ==
            rs::scene::ReconstructionFilter::BlackmanHarris);
}
