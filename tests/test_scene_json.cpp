#include "io/image_io.hpp"
#include "io/io_utils.hpp"
#include "io/scene_json.hpp"
#include "render/render_engine.hpp"

#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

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
    // Render settings (shared)
    const auto& actualSettings = actual.renderSettings();
    const auto& expectedSettings = expected.renderSettings();
    REQUIRE(actualSettings.width == expectedSettings.width);
    REQUIRE(actualSettings.height == expectedSettings.height);
    requireVec3Near(actualSettings.backgroundColor, expectedSettings.backgroundColor);
    REQUIRE(actualSettings.enableDof == expectedSettings.enableDof);
    REQUIRE(actualSettings.aperture ==
            Catch::Approx(expectedSettings.aperture).margin(kFloatMargin));
    REQUIRE(actualSettings.focusDistance ==
            Catch::Approx(expectedSettings.focusDistance).margin(kFloatMargin));
    REQUIRE(actualSettings.useSkyGradient == expectedSettings.useSkyGradient);
    REQUIRE(actualSettings.environmentTextureId == expectedSettings.environmentTextureId);
    REQUIRE(actualSettings.environmentIntensity ==
            Catch::Approx(expectedSettings.environmentIntensity).margin(kFloatMargin));
    REQUIRE(actualSettings.environmentRotationDeg ==
            Catch::Approx(expectedSettings.environmentRotationDeg).margin(kFloatMargin));
    REQUIRE(actualSettings.enableFog == expectedSettings.enableFog);
    REQUIRE(actualSettings.fogDensity ==
            Catch::Approx(expectedSettings.fogDensity).margin(kFloatMargin));
    requireVec3Near(actualSettings.fogColor, expectedSettings.fogColor);
    REQUIRE(actualSettings.exposure ==
            Catch::Approx(expectedSettings.exposure).margin(kFloatMargin));
    REQUIRE(actualSettings.acesToneMap == expectedSettings.acesToneMap);
    REQUIRE(actualSettings.threadCount == expectedSettings.threadCount);

    // Whitted & Distributed settings
    const auto& aw = actualSettings.whitted;
    const auto& ew = expectedSettings.whitted;
    REQUIRE(aw.samplesPerPixel == ew.samplesPerPixel);
    REQUIRE(aw.maxDepth == ew.maxDepth);
    REQUIRE(aw.samplePattern == ew.samplePattern);
    REQUIRE(aw.reconstructionFilter == ew.reconstructionFilter);
    REQUIRE(aw.filterRadius == Catch::Approx(ew.filterRadius).margin(kFloatMargin));
    REQUIRE(aw.adaptiveSampling == ew.adaptiveSampling);
    REQUIRE(aw.minAdaptiveSamples == ew.minAdaptiveSamples);
    REQUIRE(aw.adaptiveThreshold == Catch::Approx(ew.adaptiveThreshold).margin(kFloatMargin));
    REQUIRE(aw.showSampleHeatmap == ew.showSampleHeatmap);
    REQUIRE(aw.ambientStrength == Catch::Approx(ew.ambientStrength).margin(kFloatMargin));
    REQUIRE(aw.enableShadows == ew.enableShadows);
    REQUIRE(aw.enableReflections == ew.enableReflections);
    REQUIRE(aw.enableRefractions == ew.enableRefractions);
    REQUIRE(aw.enableSoftShadows == ew.enableSoftShadows);
    REQUIRE(aw.enableGlossyReflRefr == ew.enableGlossyReflRefr);
    REQUIRE(aw.enableAmbientOcclusion == ew.enableAmbientOcclusion);
    REQUIRE(aw.aoRadius == Catch::Approx(ew.aoRadius).margin(kFloatMargin));
    REQUIRE(aw.aoStrength == Catch::Approx(ew.aoStrength).margin(kFloatMargin));
    REQUIRE(aw.aoSamples == ew.aoSamples);
    REQUIRE(aw.enableVolumetricFog == ew.enableVolumetricFog);
    REQUIRE(aw.fogAnisotropy == Catch::Approx(ew.fogAnisotropy).margin(kFloatMargin));
    REQUIRE(aw.fogScatterStrength == Catch::Approx(ew.fogScatterStrength).margin(kFloatMargin));
    REQUIRE(aw.fogSteps == ew.fogSteps);

    // Path Tracer settings
    const auto& apt = actualSettings.pathTracer;
    const auto& ept = expectedSettings.pathTracer;
    REQUIRE(apt.samplesPerPixel == ept.samplesPerPixel);
    REQUIRE(apt.samplePattern == ept.samplePattern);
    REQUIRE(apt.maxBounces == ept.maxBounces);
    REQUIRE(apt.russianRouletteDepth == ept.russianRouletteDepth);
    REQUIRE(apt.fireflyClamp == Catch::Approx(ept.fireflyClamp).margin(kFloatMargin));
    REQUIRE(apt.enableShadows == ept.enableShadows);
    REQUIRE(apt.enableReflections == ept.enableReflections);
    REQUIRE(apt.enableRefractions == ept.enableRefractions);
    REQUIRE(apt.enableNextEventEstimation == ept.enableNextEventEstimation);
    REQUIRE(apt.enableHdriImportanceSampling == ept.enableHdriImportanceSampling);
    REQUIRE(apt.enableDenoise == ept.enableDenoise);
    REQUIRE(apt.denoiseStrength == Catch::Approx(ept.denoiseStrength).margin(kFloatMargin));
    REQUIRE(apt.denoisePasses == ept.denoisePasses);
    REQUIRE(apt.enableVolumetricFog == ept.enableVolumetricFog);
    requireVec3Near(apt.volumeScatterAlbedo, ept.volumeScatterAlbedo);
    REQUIRE(apt.volumeAnisotropy == Catch::Approx(ept.volumeAnisotropy).margin(kFloatMargin));
    REQUIRE(apt.volumeHeightFalloff == Catch::Approx(ept.volumeHeightFalloff).margin(kFloatMargin));
    REQUIRE(apt.volumeBaseHeight == Catch::Approx(ept.volumeBaseHeight).margin(kFloatMargin));
    REQUIRE(apt.volumeNoiseStrength == Catch::Approx(ept.volumeNoiseStrength).margin(kFloatMargin));
    REQUIRE(apt.volumeNoiseScale == Catch::Approx(ept.volumeNoiseScale).margin(kFloatMargin));
    REQUIRE(apt.maxVolumeBounces == ept.maxVolumeBounces);
    REQUIRE(apt.enableCaustics == ept.enableCaustics);
    REQUIRE(apt.causticPhotonCount == ept.causticPhotonCount);
    REQUIRE(apt.causticGatherRadius == Catch::Approx(ept.causticGatherRadius).margin(kFloatMargin));
    REQUIRE(apt.causticIntensity == Catch::Approx(ept.causticIntensity).margin(kFloatMargin));
    REQUIRE(apt.enableRestirDi == ept.enableRestirDi);
    REQUIRE(apt.restirCandidates == ept.restirCandidates);
    REQUIRE(apt.restirSpatialPasses == ept.restirSpatialPasses);
    REQUIRE(apt.enablePathGuiding == ept.enablePathGuiding);
    REQUIRE(apt.guidingProbability == Catch::Approx(ept.guidingProbability).margin(kFloatMargin));
    REQUIRE(apt.guidingTrainingSpp == ept.guidingTrainingSpp);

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
        REQUIRE(a.alphaMode == e.alphaMode);
        REQUIRE(a.alphaCutoff == Catch::Approx(e.alphaCutoff).margin(kFloatMargin));
        REQUIRE(a.opacity == Catch::Approx(e.opacity).margin(kFloatMargin));
        requireVec3Near(a.sheenColor, e.sheenColor);
        REQUIRE(a.sheenRoughness == Catch::Approx(e.sheenRoughness).margin(kFloatMargin));
        REQUIRE(a.iridescence == Catch::Approx(e.iridescence).margin(kFloatMargin));
        REQUIRE(a.iridescenceIor == Catch::Approx(e.iridescenceIor).margin(kFloatMargin));
        REQUIRE(a.iridescenceThicknessMin ==
                Catch::Approx(e.iridescenceThicknessMin).margin(kFloatMargin));
        REQUIRE(a.iridescenceThicknessMax ==
                Catch::Approx(e.iridescenceThicknessMax).margin(kFloatMargin));
        REQUIRE(a.dispersion == Catch::Approx(e.dispersion).margin(kFloatMargin));
        REQUIRE(a.mediumPriority == e.mediumPriority);
        REQUIRE(a.subsurfaceWeight == Catch::Approx(e.subsurfaceWeight).margin(kFloatMargin));
        requireVec3Near(a.subsurfaceRadius, e.subsurfaceRadius);
        REQUIRE(a.subsurfaceAnisotropy ==
                Catch::Approx(e.subsurfaceAnisotropy).margin(kFloatMargin));
        REQUIRE(a.sheenColorTextureId == e.sheenColorTextureId);
        REQUIRE(a.sheenRoughnessTextureId == e.sheenRoughnessTextureId);
        REQUIRE(a.iridescenceTextureId == e.iridescenceTextureId);
        REQUIRE(a.iridescenceThicknessTextureId == e.iridescenceThicknessTextureId);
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
    settings.backgroundColor = {0.15f, 0.25f, 0.35f};
    settings.enableDof = true;
    settings.aperture = 0.22f;
    settings.focusDistance = 11.25f;
    settings.useSkyGradient = false;
    settings.enableFog = true;
    settings.fogDensity = 0.085f;
    settings.fogColor = {0.42f, 0.53f, 0.64f};
    settings.exposure = 1.75f;
    settings.acesToneMap = false;
    settings.threadCount = 6;
    settings.whitted.samplesPerPixel = 16;
    settings.whitted.maxDepth = 8;
    settings.whitted.samplePattern = rs::scene::SamplePattern::Stratified;
    settings.whitted.reconstructionFilter = rs::scene::ReconstructionFilter::BlackmanHarris;
    settings.whitted.filterRadius = 2.25f;
    settings.whitted.adaptiveSampling = false;
    settings.whitted.minAdaptiveSamples = 8;
    settings.whitted.adaptiveThreshold = 0.004f;
    settings.whitted.showSampleHeatmap = true;
    settings.whitted.ambientStrength = 0.25f;
    settings.whitted.enableShadows = false;
    settings.whitted.enableReflections = false;
    settings.whitted.enableRefractions = false;
    settings.pathTracer.samplesPerPixel = 128;
    settings.pathTracer.samplePattern = rs::scene::SamplePattern::Random;
    settings.pathTracer.maxBounces = 10;
    settings.pathTracer.russianRouletteDepth = 4;
    settings.pathTracer.fireflyClamp = 7.5f;
    settings.pathTracer.enableShadows = true;
    settings.pathTracer.enableReflections = true;
    settings.pathTracer.enableRefractions = false;
    settings.pathTracer.enableNextEventEstimation = false;
    settings.pathTracer.enableHdriImportanceSampling = false;
    settings.pathTracer.enableDenoise = true;
    settings.pathTracer.denoiseStrength = 1.4f;
    settings.pathTracer.denoisePasses = 4u;
    settings.pathTracer.enableVolumetricFog = true;
    settings.pathTracer.volumeScatterAlbedo = {0.72f, 0.81f, 0.94f};
    settings.pathTracer.volumeAnisotropy = -0.25f;
    settings.pathTracer.volumeHeightFalloff = 0.75f;
    settings.pathTracer.volumeBaseHeight = 3.5f;
    settings.pathTracer.volumeNoiseStrength = 0.45f;
    settings.pathTracer.volumeNoiseScale = 1.5f;
    settings.pathTracer.maxVolumeBounces = 6u;
    settings.pathTracer.enableCaustics = true;
    settings.pathTracer.causticPhotonCount = 250000u;
    settings.pathTracer.causticGatherRadius = 0.12f;
    settings.pathTracer.causticIntensity = 1.35f;
    settings.pathTracer.enableRestirDi = true;
    settings.pathTracer.restirCandidates = 32u;
    settings.pathTracer.restirSpatialPasses = 2u;
    settings.pathTracer.enablePathGuiding = true;
    settings.pathTracer.guidingProbability = 0.65f;
    settings.pathTracer.guidingTrainingSpp = 8u;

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
    REQUIRE(loaded.whitted.samplesPerPixel == 2);
    REQUIRE(loaded.pathTracer.samplesPerPixel == 2);
    REQUIRE(loaded.whitted.maxDepth == 4);
    requireVec3Near(loaded.backgroundColor, glm::vec3{0.1f, 0.2f, 0.3f});

    REQUIRE(loaded.whitted.samplePattern == rs::scene::SamplePattern::R2QuasiRandom);
    REQUIRE(loaded.pathTracer.samplePattern == rs::scene::SamplePattern::R2QuasiRandom);
    REQUIRE(loaded.whitted.reconstructionFilter == rs::scene::ReconstructionFilter::Mitchell);
    REQUIRE(loaded.whitted.filterRadius ==
            Catch::Approx(defaults.whitted.filterRadius).margin(kFloatMargin));
    REQUIRE(loaded.whitted.adaptiveSampling == true);
    REQUIRE(loaded.whitted.minAdaptiveSamples == defaults.whitted.minAdaptiveSamples);
    REQUIRE(loaded.whitted.adaptiveThreshold ==
            Catch::Approx(defaults.whitted.adaptiveThreshold).margin(kFloatMargin));
    REQUIRE(loaded.whitted.showSampleHeatmap == false);
    REQUIRE(loaded.enableDof == false);
    REQUIRE(loaded.aperture == Catch::Approx(defaults.aperture).margin(kFloatMargin));
    REQUIRE(loaded.focusDistance == Catch::Approx(defaults.focusDistance).margin(kFloatMargin));

    REQUIRE(loaded.useSkyGradient == defaults.useSkyGradient);
    REQUIRE(loaded.whitted.ambientStrength ==
            Catch::Approx(defaults.whitted.ambientStrength).margin(kFloatMargin));
    REQUIRE(loaded.whitted.enableShadows == defaults.whitted.enableShadows);
    REQUIRE(loaded.whitted.enableReflections == defaults.whitted.enableReflections);
    REQUIRE(loaded.whitted.enableRefractions == defaults.whitted.enableRefractions);
    REQUIRE(loaded.pathTracer.enableShadows == defaults.pathTracer.enableShadows);
    REQUIRE(loaded.pathTracer.enableReflections == defaults.pathTracer.enableReflections);
    REQUIRE(loaded.pathTracer.enableRefractions == defaults.pathTracer.enableRefractions);
    REQUIRE(loaded.pathTracer.maxBounces == defaults.pathTracer.maxBounces);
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
            scene.renderSettings().whitted.samplePattern = pattern;
            scene.renderSettings().whitted.reconstructionFilter = filter;
            scene.renderSettings().pathTracer.samplePattern = pattern;

            const auto serialized = rs::io::serializeSceneToJson(scene);
            REQUIRE(serialized.isOk());

            const auto loaded = rs::io::deserializeSceneFromJson(serialized.value());
            REQUIRE(loaded.isOk());
            REQUIRE(loaded.value().renderSettings().whitted.samplePattern == pattern);
            REQUIRE(loaded.value().renderSettings().whitted.reconstructionFilter == filter);
            REQUIRE(loaded.value().renderSettings().pathTracer.samplePattern == pattern);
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
    REQUIRE(parsed.value().renderSettings().whitted.samplePattern ==
            rs::scene::SamplePattern::UniformGrid);
    REQUIRE(parsed.value().renderSettings().pathTracer.samplePattern ==
            rs::scene::SamplePattern::UniformGrid);
    REQUIRE(parsed.value().renderSettings().whitted.reconstructionFilter ==
            rs::scene::ReconstructionFilter::BlackmanHarris);
}

TEST_CASE("Audit Wave 2: scene_json UTF-8, UINT64_MAX IDs, relative path resolution, submesh "
          "cache, and embedded textures",
          "[io][scene_json][audit]") {
    struct TempDirGuard {
        std::filesystem::path dir;

        explicit TempDirGuard(std::string_view tag) {
            static std::atomic<uint64_t> s_dirCounter{0};
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            const uint64_t seq = s_dirCounter.fetch_add(1u, std::memory_order_relaxed);
            dir = std::filesystem::temp_directory_path() /
                  ("raysplitter_scene_json_audit_" + std::string(tag) + "_" +
                   std::to_string(ticks) + "_" + std::to_string(seq));
            std::filesystem::create_directories(dir);
        }

        ~TempDirGuard() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }

        TempDirGuard(const TempDirGuard&) = delete;
        TempDirGuard& operator=(const TempDirGuard&) = delete;
    };

    struct ScopedCurrentPathGuard {
        std::filesystem::path original;

        explicit ScopedCurrentPathGuard(const std::filesystem::path& target)
            : original(std::filesystem::current_path()) {
            std::filesystem::current_path(target);
        }

        ~ScopedCurrentPathGuard() {
            std::error_code ec;
            std::filesystem::current_path(original, ec);
        }

        ScopedCurrentPathGuard(const ScopedCurrentPathGuard&) = delete;
        ScopedCurrentPathGuard& operator=(const ScopedCurrentPathGuard&) = delete;
    };

    const auto writeText = [](const std::filesystem::path& p, std::string_view text) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        REQUIRE(out.is_open());
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        REQUIRE(static_cast<bool>(out));
    };

    const auto writeSolidPng = [](const std::filesystem::path& p, uint8_t r, uint8_t g, uint8_t b) {
        constexpr uint32_t kDim = 2u;
        std::vector<uint8_t> rgba(static_cast<size_t>(kDim) * kDim * 4u, 255u);
        for (size_t i = 0; i < static_cast<size_t>(kDim) * kDim; ++i) {
            rgba[i * 4u + 0u] = r;
            rgba[i * 4u + 1u] = g;
            rgba[i * 4u + 2u] = b;
            rgba[i * 4u + 3u] = 255u;
        }
        const auto res = rs::io::saveRgba8ToPng(kDim, kDim, rgba, p);
        REQUIRE(res.isOk());
    };

    SECTION("C2-002: Embedded procedural LDR, linear, and HDR textures round-trip losslessly") {
        rs::scene::Scene original;

        rs::scene::Texture checker = rs::scene::Texture::makeCheckerboard(8u, 8u, 2u);
        checker.name = "Procedural Checker";
        REQUIRE(checker.sourcePath.empty());
        const auto checkerId = original.addTexture(checker);

        rs::scene::Texture linearTex{};
        linearTex.name = "Procedural Normal";
        linearTex.colorSpace = rs::scene::TextureColorSpace::Linear;
        linearTex.width = 4u;
        linearTex.height = 4u;
        linearTex.rgba8.resize(4u * 4u * 4u);
        for (size_t i = 0; i < 4u * 4u; ++i) {
            linearTex.rgba8[i * 4u + 0u] = 128u;
            linearTex.rgba8[i * 4u + 1u] = 128u;
            linearTex.rgba8[i * 4u + 2u] = 255u;
            linearTex.rgba8[i * 4u + 3u] = 255u;
        }
        const auto linearId = original.addTexture(linearTex);

        rs::scene::Texture hdrTex{};
        hdrTex.name = "Procedural HDRI";
        hdrTex.colorSpace = rs::scene::TextureColorSpace::HdrFloat;
        hdrTex.width = 4u;
        hdrTex.height = 2u;
        hdrTex.rgbFloat.resize(4u * 2u * 3u);
        for (size_t i = 0; i < 4u * 2u; ++i) {
            hdrTex.rgbFloat[i * 3u + 0u] = 12.5f + static_cast<float>(i);
            hdrTex.rgbFloat[i * 3u + 1u] = 4.25f;
            hdrTex.rgbFloat[i * 3u + 2u] = 0.75f;
        }
        const auto hdrId = original.addTexture(hdrTex);

        rs::scene::Material mat{};
        mat.name = "Procedural Material";
        mat.albedoTextureId = checkerId;
        mat.normalTextureId = linearId;
        const auto matId = original.addMaterial(mat);
        original.renderSettings().environmentTextureId = hdrId;

        const auto jsonRes = rs::io::serializeSceneToJson(original);
        REQUIRE(jsonRes.isOk());

        const auto loadedRes = rs::io::deserializeSceneFromJson(jsonRes.value());
        REQUIRE(loadedRes.isOk());
        const auto& loaded = loadedRes.value();

        REQUIRE(loaded.textures().size() == 3u);

        const auto loadedChecker = loaded.findTexture(checkerId);
        REQUIRE(loadedChecker != nullptr);
        REQUIRE(loadedChecker->sourcePath.empty());
        REQUIRE(loadedChecker->name == "Procedural Checker");
        REQUIRE(loadedChecker->colorSpace == rs::scene::TextureColorSpace::Srgb);
        REQUIRE(loadedChecker->width == 8u);
        REQUIRE(loadedChecker->height == 8u);
        REQUIRE(loadedChecker->rgba8 == checker.rgba8);

        const auto loadedLinear = loaded.findTexture(linearId);
        REQUIRE(loadedLinear != nullptr);
        REQUIRE(loadedLinear->sourcePath.empty());
        REQUIRE(loadedLinear->colorSpace == rs::scene::TextureColorSpace::Linear);
        REQUIRE(loadedLinear->rgba8 == linearTex.rgba8);

        const auto loadedHdr = loaded.findTexture(hdrId);
        REQUIRE(loadedHdr != nullptr);
        REQUIRE(loadedHdr->sourcePath.empty());
        REQUIRE(loadedHdr->colorSpace == rs::scene::TextureColorSpace::HdrFloat);
        REQUIRE(loadedHdr->width == 4u);
        REQUIRE(loadedHdr->height == 2u);
        REQUIRE(loadedHdr->rgbFloat == hdrTex.rgbFloat);

        const auto* loadedMat = loaded.findMaterial(matId);
        REQUIRE(loadedMat != nullptr);
        REQUIRE(loadedMat->albedoTextureId == checkerId);
        REQUIRE(loadedMat->normalTextureId == linearId);
        REQUIRE(loaded.renderSettings().environmentTextureId == hdrId);

        // Legacy empty-sourcePath textures without embedded data are skipped and their dangling
        // references are scrubbed so subsequent texture additions cannot hijack removed IDs.
        constexpr std::string_view kLegacyEmptyTexJson = R"({
            "schemaVersion": 1,
            "renderSettings": { "environmentTextureId": 7 },
            "textures": [
                { "id": 7, "name": "Legacy Dropped", "sourcePath": "", "colorSpace": "srgb" }
            ],
            "materials": [
                { "id": 1, "name": "Mat", "albedoTextureId": 7 }
            ]
        })";
        const auto legacyRes = rs::io::deserializeSceneFromJson(kLegacyEmptyTexJson);
        REQUIRE(legacyRes.isOk());
        REQUIRE(legacyRes.value().textures().empty());
        REQUIRE_FALSE(legacyRes.value().renderSettings().environmentTextureId.valid());
        REQUIRE_FALSE(legacyRes.value().materials().front().albedoTextureId.valid());
    }

    SECTION("C2-003: Non-UTF-8 strings serialize safely without throwing type_error.316") {
        rs::scene::Scene scene;
        const std::string badBytes = std::string("Bad") + "\xFF\xFE" + "Name";
        const std::string badGroup = std::string("Grp") + "\x80\xC0";

        scene.renderCameraName() = badBytes;

        rs::scene::Texture tex = rs::scene::Texture::makeCheckerboard(4u, 4u, 2u);
        tex.name = badBytes;
        const auto texId = scene.addTexture(std::move(tex));

        rs::scene::TriangleMesh mesh = rs::scene::TriangleMesh::makeUnitCube();
        mesh.name = badBytes;
        const auto meshId = scene.addMesh(std::move(mesh));

        rs::scene::Material mat{};
        mat.name = badBytes;
        mat.albedoTextureId = texId;
        const auto matId = scene.addMaterial(std::move(mat));

        const auto objId = scene.addMeshObject(meshId, badBytes, rs::core::Transform{}, matId);
        auto* obj = scene.findObject(objId);
        REQUIRE(obj != nullptr);
        obj->groupName = badGroup;

        const auto lightId = scene.addLight(rs::scene::LightType::Point, badBytes);

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\xEF\xBF\xBD") != std::string::npos);

        const auto deserialized = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(deserialized.isOk());
        const auto& loaded = deserialized.value();
        const std::string expectedSanitized = rs::io::sanitizeUtf8(badBytes);
        REQUIRE(loaded.renderCameraName() == expectedSanitized);
        REQUIRE(loaded.findObject(objId) != nullptr);
        REQUIRE(loaded.findObject(objId)->name == expectedSanitized);
        REQUIRE(loaded.findObject(objId)->groupName == rs::io::sanitizeUtf8(badGroup));
        REQUIRE(loaded.findMaterial(matId) != nullptr);
        REQUIRE(loaded.findMaterial(matId)->name == expectedSanitized);
        REQUIRE(loaded.findLight(lightId) != nullptr);
        REQUIRE(loaded.findLight(lightId)->name == expectedSanitized);
        REQUIRE(loaded.findMesh(meshId) != nullptr);
        REQUIRE(loaded.findMesh(meshId)->name == expectedSanitized);
        REQUIRE(loaded.findTexture(texId) != nullptr);
        REQUIRE(loaded.findTexture(texId)->name == expectedSanitized);
    }

    SECTION("C2-004: Dangling meshId, materialId, and textureId references are scrubbed cleanly") {
        constexpr std::string_view kDanglingJson = R"({
            "schemaVersion": 1,
            "renderSettings": { "environmentTextureId": 666 },
            "materials": [
                {
                    "id": 10,
                    "name": "ValidMat",
                    "albedoTextureId": 555,
                    "normalTextureId": 556,
                    "metallicRoughnessTextureId": 557,
                    "emissiveTextureId": 558
                }
            ],
            "objects": [
                { "id": 1, "name": "DanglingMeshObj", "primitive": "mesh", "meshId": 999, "materialId": 888 },
                { "id": 2, "name": "MissingMeshIdObj", "primitive": "mesh", "materialId": 10 },
                { "id": 3, "name": "SphereWithMeshId", "primitive": "sphere", "meshId": 777, "materialId": 10 }
            ]
        })";

        const auto loadedRes = rs::io::deserializeSceneFromJson(kDanglingJson);
        REQUIRE(loadedRes.isOk());
        const auto& loaded = loadedRes.value();

        REQUIRE_FALSE(loaded.renderSettings().environmentTextureId.valid());
        const auto* mat = loaded.findMaterial(rs::core::MaterialId{10});
        REQUIRE(mat != nullptr);
        REQUIRE_FALSE(mat->albedoTextureId.valid());
        REQUIRE_FALSE(mat->normalTextureId.valid());
        REQUIRE_FALSE(mat->metallicRoughnessTextureId.valid());
        REQUIRE_FALSE(mat->emissiveTextureId.valid());

        const auto* obj1 = loaded.findObject(rs::core::ObjectId{1});
        REQUIRE(obj1 != nullptr);
        REQUIRE_FALSE(obj1->meshId.valid());
        REQUIRE(obj1->materialId == rs::core::MaterialId{10});

        const auto* obj2 = loaded.findObject(rs::core::ObjectId{2});
        REQUIRE(obj2 != nullptr);
        REQUIRE_FALSE(obj2->meshId.valid());

        const auto* obj3 = loaded.findObject(rs::core::ObjectId{3});
        REQUIRE(obj3 != nullptr);
        REQUIRE_FALSE(obj3->meshId.valid());

        // Subsequent save & reload must succeed cleanly with zero dangling IDs persisted.
        const auto reserialized = rs::io::serializeSceneToJson(loaded);
        REQUIRE(reserialized.isOk());
        const auto reloaded = rs::io::deserializeSceneFromJson(reserialized.value());
        REQUIRE(reloaded.isOk());
        REQUIRE(reloaded.value().objects().size() == 3u);
    }

    SECTION("C2-009: Reject UINT64_MAX entity IDs and counter overflow") {
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion":1,"objects":[{"id":18446744073709551615,"primitive":"sphere"}]})")
                .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion":1,"materials":[{"id":18446744073709551615,"name":"Bad"}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion":1,"lights":[{"id":18446744073709551615,"type":"point"}]})")
                    .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion":1,"meshes":[{"id":18446744073709551615,"positions":[[0,0,0],[1,0,0],[0,1,0]],"indices":[0,1,2]}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion":1,"textures":[{"id":18446744073709551615,"sourcePath":""}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion":1,"objects":[{"id":1,"primitive":"mesh","meshId":18446744073709551615}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion":1,"objects":[{"id":1,"primitive":"sphere","materialId":18446744073709551615}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion":1,"materials":[{"id":1,"albedoTextureId":18446744073709551615}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion":1,"renderSettings":{"environmentTextureId":18446744073709551615}})")
                .isErr());

        // Auto-assignment must never allocate UINT64_MAX when another entity uses UINT64_MAX - 1.
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion":1,"objects":[{"id":18446744073709551614,"primitive":"sphere"},{"primitive":"box"}]})")
                .isErr());
    }

    SECTION("C2-016: Relative paths prefer scene dir over CWD, rebase on Save As, cache submeshes, "
            "and gracefully tolerate missing external assets") {
        TempDirGuard tmp("c2_016");
        const std::filesystem::path cwdDir = tmp.dir / "cwd_dir";
        const std::filesystem::path sceneDir = tmp.dir / "scene_dir";
        const std::filesystem::path otherDir = tmp.dir / "other_dir";
        std::filesystem::create_directories(cwdDir);
        std::filesystem::create_directories(sceneDir);
        std::filesystem::create_directories(otherDir);

        // Conflicting assets in CWD (x = 99.0, solid red) vs sceneDir (x = 11/22/33, solid green).
        writeText(cwdDir / "prop.obj", R"(
o CwdWrongPart
v 99.0 0.0 0.0
v 100.0 0.0 0.0
v 99.0 1.0 0.0
f 1 2 3
)");
        writeSolidPng(cwdDir / "albedo.png", 255u, 0u, 0u);

        writeText(sceneDir / "prop.obj", R"(
o PartZero
v 11.0 0.0 0.0
v 12.0 0.0 0.0
v 11.0 1.0 0.0
f 1 2 3

o PartOne
v 22.0 0.0 0.0
v 23.0 0.0 0.0
v 22.0 1.0 0.0
f 4 5 6

o PartTwo
v 33.0 0.0 0.0
v 34.0 0.0 0.0
v 33.0 1.0 0.0
f 7 8 9
)");
        writeSolidPng(sceneDir / "albedo.png", 0u, 255u, 0u);

        const std::filesystem::path sceneFile = sceneDir / "project.scene.json";
        writeText(sceneFile, R"({
            "schemaVersion": 1,
            "textures": [
                { "id": 1, "name": "Albedo", "sourcePath": "albedo.png", "colorSpace": "srgb" }
            ],
            "meshes": [
                { "id": 10, "name": "Sub0", "sourcePath": "prop.obj", "sourceSubmeshIndex": 0 },
                { "id": 11, "name": "Sub1", "sourcePath": "prop.obj", "sourceSubmeshIndex": 1 },
                { "id": 12, "name": "Sub2", "sourcePath": "prop.obj", "sourceSubmeshIndex": 2 },
                { "id": 13, "name": "Sub1Dup", "sourcePath": "prop.obj", "sourceSubmeshIndex": 1 }
            ],
            "materials": [
                { "id": 1, "name": "GreenMat", "albedoTextureId": 1 }
            ],
            "objects": [
                { "id": 1, "name": "Obj0", "primitive": "mesh", "meshId": 10, "materialId": 1 },
                { "id": 2, "name": "Obj1", "primitive": "mesh", "meshId": 11, "materialId": 1 },
                { "id": 3, "name": "Obj2", "primitive": "mesh", "meshId": 12, "materialId": 1 },
                { "id": 4, "name": "Obj1Dup", "primitive": "mesh", "meshId": 13, "materialId": 1 }
            ]
        })");

        {
            ScopedCurrentPathGuard cwdGuard(cwdDir);

            const auto loadRes = rs::io::loadSceneFromFile(sceneFile);
            REQUIRE(loadRes.isOk());
            const auto& loaded = loadRes.value();

            // Must resolve sceneDir/albedo.png (green), NOT cwdDir/albedo.png (red).
            const auto tex = loaded.findTexture(rs::core::TextureId{1});
            REQUIRE(tex != nullptr);
            REQUIRE(tex->rgba8.size() >= 4u);
            REQUIRE(tex->rgba8[0] == 0u);
            REQUIRE(tex->rgba8[1] == 255u);
            REQUIRE(tex->rgba8[2] == 0u);

            // Must resolve all 3 distinct submeshes + cached duplicate from sceneDir/prop.obj.
            const auto m0 = loaded.findMesh(rs::core::MeshId{10});
            const auto m1 = loaded.findMesh(rs::core::MeshId{11});
            const auto m2 = loaded.findMesh(rs::core::MeshId{12});
            const auto m1Dup = loaded.findMesh(rs::core::MeshId{13});
            REQUIRE(m0 != nullptr);
            REQUIRE(m1 != nullptr);
            REQUIRE(m2 != nullptr);
            REQUIRE(m1Dup != nullptr);
            REQUIRE(m0->positions[0].x == Catch::Approx(11.0f).margin(kFloatMargin));
            REQUIRE(m1->positions[0].x == Catch::Approx(22.0f).margin(kFloatMargin));
            REQUIRE(m2->positions[0].x == Catch::Approx(33.0f).margin(kFloatMargin));
            REQUIRE(m1Dup->positions[0].x == Catch::Approx(22.0f).margin(kFloatMargin));

            // Save As into a completely separate directory must rebase paths so reloading works.
            const std::filesystem::path savedAsPath = otherDir / "saved_as.scene.json";
            REQUIRE(rs::io::saveSceneToFile(loaded, savedAsPath).isOk());
            const auto reloadSavedAs = rs::io::loadSceneFromFile(savedAsPath);
            REQUIRE(reloadSavedAs.isOk());
            REQUIRE(reloadSavedAs.value().findMesh(rs::core::MeshId{10}) != nullptr);
            REQUIRE(reloadSavedAs.value().findMesh(rs::core::MeshId{10})->positions[0].x ==
                    Catch::Approx(11.0f).margin(kFloatMargin));
            REQUIRE(reloadSavedAs.value().findTexture(rs::core::TextureId{1}) != nullptr);
            REQUIRE(reloadSavedAs.value().findTexture(rs::core::TextureId{1})->rgba8[1] == 255u);

            // Saving inside sceneDir must store portable relative paths so moving the folder works.
            const std::filesystem::path portablePath = sceneDir / "portable.scene.json";
            REQUIRE(rs::io::saveSceneToFile(loaded, portablePath).isOk());
            {
                std::ifstream in(portablePath, std::ios::binary);
                const std::string savedText((std::istreambuf_iterator<char>(in)),
                                            std::istreambuf_iterator<char>());
                REQUIRE(savedText.find("\"sourcePath\": \"prop.obj\"") != std::string::npos);
                REQUIRE(savedText.find("\"sourcePath\": \"albedo.png\"") != std::string::npos);
            }
        }

        // Move the entire sceneDir folder and verify portable reload still finds both assets.
        const std::filesystem::path movedDir = tmp.dir / "moved_scene_dir";
        std::filesystem::rename(sceneDir, movedDir);
        const auto movedLoad = rs::io::loadSceneFromFile(movedDir / "portable.scene.json");
        REQUIRE(movedLoad.isOk());
        REQUIRE(movedLoad.value().findMesh(rs::core::MeshId{12}) != nullptr);
        REQUIRE(movedLoad.value().findMesh(rs::core::MeshId{12})->positions[0].x ==
                Catch::Approx(33.0f).margin(kFloatMargin));

        // Missing external assets are tolerated gracefully and their references are scrubbed.
        const std::filesystem::path missingAssetsScene = tmp.dir / "missing_assets.scene.json";
        writeText(missingAssetsScene, R"({
            "schemaVersion": 1,
            "renderSettings": { "environmentTextureId": 2 },
            "textures": [
                { "id": 2, "name": "GoneTex", "sourcePath": "does_not_exist.png", "colorSpace": "srgb" }
            ],
            "meshes": [
                { "id": 3, "name": "GoneMesh", "sourcePath": "does_not_exist.obj", "sourceSubmeshIndex": 0 }
            ],
            "materials": [
                { "id": 1, "name": "Mat", "albedoTextureId": 2 }
            ],
            "objects": [
                { "id": 1, "name": "MissingMeshObj", "primitive": "mesh", "meshId": 3, "materialId": 1 },
                { "id": 2, "name": "SurvivingSphere", "primitive": "sphere", "materialId": 1 }
            ]
        })");
        const auto missingLoad = rs::io::loadSceneFromFile(missingAssetsScene);
        REQUIRE(missingLoad.isOk());
        REQUIRE(missingLoad.value().textures().empty());
        REQUIRE(missingLoad.value().meshes().empty());
        REQUIRE_FALSE(missingLoad.value().renderSettings().environmentTextureId.valid());
        const auto* missingMat = missingLoad.value().findMaterial(rs::core::MaterialId{1});
        REQUIRE(missingMat != nullptr);
        REQUIRE_FALSE(missingMat->albedoTextureId.valid());
        const auto* missingObj = missingLoad.value().findObject(rs::core::ObjectId{1});
        REQUIRE(missingObj != nullptr);
        REQUIRE_FALSE(missingObj->meshId.valid());
        REQUIRE(missingLoad.value().findObject(rs::core::ObjectId{2}) != nullptr);
    }

    SECTION("C2-024: threadCount is capped to a safe upper bound on deserialization") {
        const auto cappedRes = rs::io::deserializeSceneFromJson(
            R"({"schemaVersion": 1, "renderSettings": { "threadCount": 4294967295 }})");
        REQUIRE(cappedRes.isOk());
        REQUIRE(cappedRes.value().renderSettings().threadCount == 256u);

        const auto autoRes = rs::io::deserializeSceneFromJson(
            R"({"schemaVersion": 1, "renderSettings": { "threadCount": 0 }})");
        REQUIRE(autoRes.isOk());
        REQUIRE(autoRes.value().renderSettings().threadCount == 0u);

        const auto normalRes = rs::io::deserializeSceneFromJson(
            R"({"schemaVersion": 1, "renderSettings": { "threadCount": 16 }})");
        REQUIRE(normalRes.isOk());
        REQUIRE(normalRes.value().renderSettings().threadCount == 16u);
    }

    SECTION(
        "C2-010 & C2-031: Atomic write hygiene, path validation, size cap, and version checks") {
        TempDirGuard tmp("c2_031");

        // Reject empty path, directory path, and trailing-slash path without filename.
        REQUIRE(rs::io::loadSceneFromFile(std::filesystem::path{}).isErr());
        REQUIRE(rs::io::loadSceneFromFile(tmp.dir).isErr());
        REQUIRE(rs::io::loadSceneFromFile(tmp.dir / "").isErr());
        REQUIRE(rs::io::saveSceneToFile(rs::scene::Scene{}, tmp.dir).isErr());
        REQUIRE(rs::io::saveSceneToFile(rs::scene::Scene{}, tmp.dir / "").isErr());

#if !defined(_WIN32)
        // Reject non-regular files (e.g. character devices).
        REQUIRE(rs::io::loadSceneFromFile("/dev/null").isErr());
#endif

        // Reject files exceeding kMaxJsonFileBytes (256 MiB) before reading into memory.
        const std::filesystem::path hugePath = tmp.dir / "oversized.scene.json";
        writeText(hugePath, "{}");
        std::error_code resizeEc;
        std::filesystem::resize_file(hugePath, rs::io::kMaxJsonFileBytes + 1u, resizeEc);
        if (!resizeEc) {
            const auto hugeRes = rs::io::loadSceneFromFile(hugePath);
            REQUIRE(hugeRes.isErr());
            REQUIRE_FALSE(hugeRes.error().empty());
        }

        // Validate optional "version" field cleanly alongside "schemaVersion".
        REQUIRE(rs::io::deserializeSceneFromJson(R"({"schemaVersion": 1, "version": 0})").isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(R"({"schemaVersion": 1, "version": 2})").isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(R"({"schemaVersion": 1, "version": 99})").isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(R"({"schemaVersion": 1, "version": "1"})").isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(R"({"schemaVersion": 1, "version": 1})").isOk());

        // Atomic write via atomicWriteFile must leave zero temp or .bak siblings behind.
        const std::filesystem::path targetDir = tmp.dir / "atomic_dir";
        std::filesystem::create_directories(targetDir);
        const std::filesystem::path targetFile = targetDir / "atomic.scene.json";
        const rs::scene::Scene sceneA = rs::scene::Scene::createDefaultScene();
        REQUIRE(rs::io::saveSceneToFile(sceneA, targetFile).isOk());
        REQUIRE(rs::io::saveSceneToFile(sceneA, targetFile).isOk());

        size_t entryCount = 0;
        for (const auto& entry : std::filesystem::directory_iterator(targetDir)) {
            REQUIRE(entry.path().filename() == "atomic.scene.json");
            ++entryCount;
        }
        REQUIRE(entryCount == 1u);
    }
}

TEST_CASE("Distributed Whitted (1984) renderSettings round-trip, legacy defaults, clamping, and "
          "type validation",
          "[io][scene_json][whitted]") {
    SECTION("All 10 Distributed Whitted fields round-trip accurately with non-default values") {
        rs::scene::Scene scene;
        auto& wh = scene.renderSettings().whitted;
        wh.enableSoftShadows = false;
        wh.enableGlossyReflRefr = true;
        wh.enableAmbientOcclusion = true;
        wh.aoRadius = 4.25f;
        wh.aoStrength = 0.85f;
        wh.aoSamples = 8u;
        wh.enableVolumetricFog = true;
        wh.fogAnisotropy = -0.35f;
        wh.fogScatterStrength = 2.75f;
        wh.fogSteps = 64u;

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\"whitted\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"enableSoftShadows\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"enableGlossyReflRefr\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"enableAmbientOcclusion\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"aoRadius\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"aoStrength\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"aoSamples\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"enableVolumetricFog\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"fogAnisotropy\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"fogScatterStrength\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"fogSteps\"") != std::string::npos);

        const auto loadedRes = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(loadedRes.isOk());
        const auto& loaded = loadedRes.value().renderSettings().whitted;
        REQUIRE(loaded.enableSoftShadows == false);
        REQUIRE(loaded.enableGlossyReflRefr == true);
        REQUIRE(loaded.enableAmbientOcclusion == true);
        REQUIRE(loaded.aoRadius == Catch::Approx(4.25f).margin(kFloatMargin));
        REQUIRE(loaded.aoStrength == Catch::Approx(0.85f).margin(kFloatMargin));
        REQUIRE(loaded.aoSamples == 8u);
        REQUIRE(loaded.enableVolumetricFog == true);
        REQUIRE(loaded.fogAnisotropy == Catch::Approx(-0.35f).margin(kFloatMargin));
        REQUIRE(loaded.fogScatterStrength == Catch::Approx(2.75f).margin(kFloatMargin));
        REQUIRE(loaded.fogSteps == 64u);
    }

    SECTION("Legacy JSON omitting Distributed Whitted fields loads with exact safe defaults") {
        constexpr std::string_view kLegacyJson = R"({
            "schemaVersion": 1,
            "app": "RaySplitter",
            "renderSettings": {
                "width": 1280,
                "height": 720,
                "samplesPerPixel": 8,
                "enableFog": true
            }
        })";

        const auto loadedRes = rs::io::deserializeSceneFromJson(kLegacyJson);
        REQUIRE(loadedRes.isOk());

        const rs::scene::RenderSettings defaults{};
        const auto& loaded = loadedRes.value().renderSettings().whitted;
        REQUIRE(loaded.samplesPerPixel == 8u);
        REQUIRE(loadedRes.value().renderSettings().pathTracer.samplesPerPixel == 8u);
        REQUIRE(loaded.enableSoftShadows == true);
        REQUIRE(loaded.enableGlossyReflRefr == false);
        REQUIRE(loaded.enableAmbientOcclusion == false);
        REQUIRE(loaded.aoRadius == Catch::Approx(defaults.whitted.aoRadius).margin(kFloatMargin));
        REQUIRE(loaded.aoStrength ==
                Catch::Approx(defaults.whitted.aoStrength).margin(kFloatMargin));
        REQUIRE(loaded.aoSamples == defaults.whitted.aoSamples);
        REQUIRE(loaded.enableVolumetricFog == false);
        REQUIRE(loaded.fogAnisotropy ==
                Catch::Approx(defaults.whitted.fogAnisotropy).margin(kFloatMargin));
        REQUIRE(loaded.fogScatterStrength ==
                Catch::Approx(defaults.whitted.fogScatterStrength).margin(kFloatMargin));
        REQUIRE(loaded.fogSteps == defaults.whitted.fogSteps);
    }

    SECTION("Out-of-range numeric Distributed Whitted fields clamp safely and bad types fail") {
        constexpr std::string_view kOutOfRangeLow = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "aoRadius": 0.001,
                "aoStrength": -2.0,
                "aoSamples": 0,
                "fogAnisotropy": -1.5,
                "fogScatterStrength": -3.0,
                "fogSteps": 1
            }
        })";
        const auto lowRes = rs::io::deserializeSceneFromJson(kOutOfRangeLow);
        REQUIRE(lowRes.isOk());
        const auto& low = lowRes.value().renderSettings().whitted;
        REQUIRE(low.aoRadius == Catch::Approx(0.05f).margin(kFloatMargin));
        REQUIRE(low.aoStrength == Catch::Approx(0.0f).margin(kFloatMargin));
        REQUIRE(low.aoSamples == 1u);
        REQUIRE(low.fogAnisotropy == Catch::Approx(-0.9f).margin(kFloatMargin));
        REQUIRE(low.fogScatterStrength == Catch::Approx(0.0f).margin(kFloatMargin));
        REQUIRE(low.fogSteps == 4u);

        constexpr std::string_view kOutOfRangeHigh = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "aoRadius": 500.0,
                "aoStrength": 5.0,
                "aoSamples": 64,
                "fogAnisotropy": 2.5,
                "fogScatterStrength": 50.0,
                "fogSteps": 1024
            }
        })";
        const auto highRes = rs::io::deserializeSceneFromJson(kOutOfRangeHigh);
        REQUIRE(highRes.isOk());
        const auto& high = highRes.value().renderSettings().whitted;
        REQUIRE(high.aoRadius == Catch::Approx(50.0f).margin(kFloatMargin));
        REQUIRE(high.aoStrength == Catch::Approx(1.0f).margin(kFloatMargin));
        REQUIRE(high.aoSamples == 16u);
        REQUIRE(high.fogAnisotropy == Catch::Approx(0.9f).margin(kFloatMargin));
        REQUIRE(high.fogScatterStrength == Catch::Approx(10.0f).margin(kFloatMargin));
        REQUIRE(high.fogSteps == 128u);

        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"enableSoftShadows": "true"}})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"enableGlossyReflRefr": 1}})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"aoSamples": -4}})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"fogSteps": "24"}})")
                    .isErr());
    }
}

TEST_CASE("Modular whitted and pathTracer settings round-trip independently and preserve legacy "
          "flat JSON compatibility",
          "[io][scene_json][modular]") {
    SECTION("Independent whitted and pathTracer settings round-trip through JSON and "
            "RenderConfig::fromSceneSettings") {
        rs::scene::Scene scene;
        auto& rs = scene.renderSettings();
        rs.width = 1600u;
        rs.height = 900u;
        rs.exposure = 1.25f;

        rs.whitted.samplesPerPixel = 12u;
        rs.whitted.maxDepth = 7u;
        rs.whitted.samplePattern = rs::scene::SamplePattern::Stratified;
        rs.whitted.reconstructionFilter = rs::scene::ReconstructionFilter::Gaussian;
        rs.whitted.enableShadows = false;
        rs.whitted.enableReflections = false;
        rs.whitted.enableRefractions = true;
        rs.whitted.enableAmbientOcclusion = true;
        rs.whitted.aoRadius = 3.5f;
        rs.whitted.aoSamples = 6u;

        rs.pathTracer.samplesPerPixel = 256u;
        rs.pathTracer.samplePattern = rs::scene::SamplePattern::R2QuasiRandom;
        rs.pathTracer.maxBounces = 12u;
        rs.pathTracer.russianRouletteDepth = 5u;
        rs.pathTracer.fireflyClamp = 8.5f;
        rs.pathTracer.enableShadows = true;
        rs.pathTracer.enableReflections = true;
        rs.pathTracer.enableRefractions = false;
        rs.pathTracer.enableNextEventEstimation = false;
        rs.pathTracer.enableHdriImportanceSampling = false;
        rs.pathTracer.enableDenoise = true;
        rs.pathTracer.denoiseStrength = 1.75f;
        rs.pathTracer.denoisePasses = 4u;

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\"whitted\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"pathTracer\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"maxBounces\"") != std::string::npos);

        const auto loadedRes = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(loadedRes.isOk());
        const auto& loadedRs = loadedRes.value().renderSettings();

        REQUIRE(loadedRs.whitted.samplesPerPixel == 12u);
        REQUIRE(loadedRs.whitted.maxDepth == 7u);
        REQUIRE(loadedRs.whitted.samplePattern == rs::scene::SamplePattern::Stratified);
        REQUIRE(loadedRs.whitted.reconstructionFilter == rs::scene::ReconstructionFilter::Gaussian);
        REQUIRE(loadedRs.whitted.enableShadows == false);
        REQUIRE(loadedRs.whitted.enableReflections == false);
        REQUIRE(loadedRs.whitted.enableRefractions == true);
        REQUIRE(loadedRs.whitted.enableAmbientOcclusion == true);
        REQUIRE(loadedRs.whitted.aoRadius == Catch::Approx(3.5f).margin(kFloatMargin));
        REQUIRE(loadedRs.whitted.aoSamples == 6u);

        REQUIRE(loadedRs.pathTracer.samplesPerPixel == 256u);
        REQUIRE(loadedRs.pathTracer.samplePattern == rs::scene::SamplePattern::R2QuasiRandom);
        REQUIRE(loadedRs.pathTracer.maxBounces == 12u);
        REQUIRE(loadedRs.pathTracer.russianRouletteDepth == 5u);
        REQUIRE(loadedRs.pathTracer.fireflyClamp == Catch::Approx(8.5f).margin(kFloatMargin));
        REQUIRE(loadedRs.pathTracer.enableShadows == true);
        REQUIRE(loadedRs.pathTracer.enableReflections == true);
        REQUIRE(loadedRs.pathTracer.enableRefractions == false);
        REQUIRE(loadedRs.pathTracer.enableNextEventEstimation == false);
        REQUIRE(loadedRs.pathTracer.enableHdriImportanceSampling == false);
        REQUIRE(loadedRs.pathTracer.enableDenoise == true);
        REQUIRE(loadedRs.pathTracer.denoiseStrength == Catch::Approx(1.75f).margin(kFloatMargin));
        REQUIRE(loadedRs.pathTracer.denoisePasses == 4u);

        const auto whittedCfg =
            rs::render::RenderConfig::fromSceneSettings(loadedRs, "whitted_cpu");
        REQUIRE(whittedCfg.width == 1600u);
        REQUIRE(whittedCfg.height == 900u);
        REQUIRE(whittedCfg.samplesPerPixel == 12u);
        REQUIRE(whittedCfg.enableShadows == false);
        REQUIRE(whittedCfg.enableReflections == false);
        REQUIRE(whittedCfg.enableRefractions == true);
        REQUIRE(whittedCfg.samplePattern == rs::scene::SamplePattern::Stratified);
        REQUIRE(whittedCfg.maxDepth == 7u);
        REQUIRE(whittedCfg.reconstructionFilter == rs::scene::ReconstructionFilter::Gaussian);

        const auto ptCfg = rs::render::RenderConfig::fromSceneSettings(loadedRs, "pathtracer_cpu");
        REQUIRE(ptCfg.width == 1600u);
        REQUIRE(ptCfg.height == 900u);
        REQUIRE(ptCfg.samplesPerPixel == 256u);
        REQUIRE(ptCfg.enableShadows == true);
        REQUIRE(ptCfg.enableReflections == true);
        REQUIRE(ptCfg.enableRefractions == false);
        REQUIRE(ptCfg.samplePattern == rs::scene::SamplePattern::R2QuasiRandom);
        REQUIRE(ptCfg.pathTracerBounces == 12u);
        REQUIRE(ptCfg.russianRouletteDepth == 5u);
        REQUIRE(ptCfg.fireflyClamp == Catch::Approx(8.5f).margin(kFloatMargin));
        REQUIRE(ptCfg.enableNextEventEstimation == false);
        REQUIRE(ptCfg.enableHdriImportanceSampling == false);
        REQUIRE(ptCfg.enableDenoise == true);
        REQUIRE(ptCfg.denoiseStrength == Catch::Approx(1.75f).margin(kFloatMargin));
        REQUIRE(ptCfg.denoisePasses == 4u);
    }

    SECTION("Legacy flat v1-v4 JSON without whitted/pathTracer sub-objects deserializes cleanly") {
        constexpr std::string_view kLegacyV4Json = R"({
            "schemaVersion": 1,
            "app": "RaySplitter",
            "renderSettings": {
                "width": 1280,
                "height": 720,
                "samplesPerPixel": 24,
                "maxDepth": 6,
                "samplePattern": "stratified",
                "reconstructionFilter": "blackman_harris",
                "filterRadius": 2.0,
                "adaptiveSampling": false,
                "minAdaptiveSamples": 6,
                "adaptiveThreshold": 0.01,
                "showSampleHeatmap": true,
                "ambientStrength": 0.18,
                "enableShadows": false,
                "enableReflections": true,
                "enableRefractions": false,
                "enableSoftShadows": false,
                "enableGlossyReflRefr": true,
                "enableAmbientOcclusion": true,
                "aoRadius": 2.5,
                "aoStrength": 0.75,
                "aoSamples": 5,
                "enableVolumetricFog": true,
                "fogAnisotropy": 0.35,
                "fogScatterStrength": 1.8,
                "fogSteps": 32,
                "pathTracerBounces": 10,
                "russianRouletteDepth": 4,
                "fireflyClamp": 6.0,
                "enableNextEventEstimation": false,
                "enableHdriImportanceSampling": false,
                "enableDenoise": true,
                "denoiseStrength": 2.25,
                "denoisePasses": 5,
                "exposure": 1.5,
                "acesToneMap": false,
                "threadCount": 8
            }
        })";

        const auto loadedRes = rs::io::deserializeSceneFromJson(kLegacyV4Json);
        REQUIRE(loadedRes.isOk());
        const auto& rs = loadedRes.value().renderSettings();

        // Shared top-level settings
        REQUIRE(rs.width == 1280u);
        REQUIRE(rs.height == 720u);
        REQUIRE(rs.exposure == Catch::Approx(1.5f).margin(kFloatMargin));
        REQUIRE(rs.acesToneMap == false);
        REQUIRE(rs.threadCount == 8u);

        // Shared legacy keys applied to BOTH engines
        REQUIRE(rs.whitted.samplesPerPixel == 24u);
        REQUIRE(rs.pathTracer.samplesPerPixel == 24u);
        REQUIRE(rs.whitted.samplePattern == rs::scene::SamplePattern::Stratified);
        REQUIRE(rs.pathTracer.samplePattern == rs::scene::SamplePattern::Stratified);
        REQUIRE(rs.whitted.enableShadows == false);
        REQUIRE(rs.pathTracer.enableShadows == false);
        REQUIRE(rs.whitted.enableReflections == true);
        REQUIRE(rs.pathTracer.enableReflections == true);
        REQUIRE(rs.whitted.enableRefractions == false);
        REQUIRE(rs.pathTracer.enableRefractions == false);

        // Whitted-only legacy fields
        REQUIRE(rs.whitted.maxDepth == 6u);
        REQUIRE(rs.whitted.reconstructionFilter == rs::scene::ReconstructionFilter::BlackmanHarris);
        REQUIRE(rs.whitted.filterRadius == Catch::Approx(2.0f).margin(kFloatMargin));
        REQUIRE(rs.whitted.adaptiveSampling == false);
        REQUIRE(rs.whitted.minAdaptiveSamples == 6u);
        REQUIRE(rs.whitted.adaptiveThreshold == Catch::Approx(0.01f).margin(kFloatMargin));
        REQUIRE(rs.whitted.showSampleHeatmap == true);
        REQUIRE(rs.whitted.ambientStrength == Catch::Approx(0.18f).margin(kFloatMargin));
        REQUIRE(rs.whitted.enableSoftShadows == false);
        REQUIRE(rs.whitted.enableGlossyReflRefr == true);
        REQUIRE(rs.whitted.enableAmbientOcclusion == true);
        REQUIRE(rs.whitted.aoRadius == Catch::Approx(2.5f).margin(kFloatMargin));
        REQUIRE(rs.whitted.aoStrength == Catch::Approx(0.75f).margin(kFloatMargin));
        REQUIRE(rs.whitted.aoSamples == 5u);
        REQUIRE(rs.whitted.enableVolumetricFog == true);
        REQUIRE(rs.whitted.fogAnisotropy == Catch::Approx(0.35f).margin(kFloatMargin));
        REQUIRE(rs.whitted.fogScatterStrength == Catch::Approx(1.8f).margin(kFloatMargin));
        REQUIRE(rs.whitted.fogSteps == 32u);

        // PathTracer-only legacy fields
        REQUIRE(rs.pathTracer.maxBounces == 10u);
        REQUIRE(rs.pathTracer.russianRouletteDepth == 4u);
        REQUIRE(rs.pathTracer.fireflyClamp == Catch::Approx(6.0f).margin(kFloatMargin));
        REQUIRE(rs.pathTracer.enableNextEventEstimation == false);
        REQUIRE(rs.pathTracer.enableHdriImportanceSampling == false);
        REQUIRE(rs.pathTracer.enableDenoise == true);
        REQUIRE(rs.pathTracer.denoiseStrength == Catch::Approx(2.25f).margin(kFloatMargin));
        REQUIRE(rs.pathTracer.denoisePasses == 5u);
        // Top-level legacy v4 enableVolumetricFog was Whitted-only and must not bleed into
        // pathTracer
        REQUIRE(rs.pathTracer.enableVolumetricFog == false);
    }

    SECTION("Nested objects override legacy fallback, support pathTracerBounces alias, clamp "
            "ranges, and reject non-object types") {
        constexpr std::string_view kHybridJson = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "samplesPerPixel": 10,
                "enableShadows": false,
                "whitted": {
                    "samplesPerPixel": 18,
                    "aoRadius": 0.001,
                    "fogSteps": 999
                },
                "pathTracer": {
                    "samplesPerPixel": 192,
                    "enableShadows": true,
                    "pathTracerBounces": 14,
                    "denoiseStrength": 9.5,
                    "denoisePasses": 0
                }
            }
        })";
        const auto hybridRes = rs::io::deserializeSceneFromJson(kHybridJson);
        REQUIRE(hybridRes.isOk());
        const auto& rs = hybridRes.value().renderSettings();
        REQUIRE(rs.whitted.samplesPerPixel == 18u);
        REQUIRE(rs.whitted.enableShadows == false); // Inherited from legacy fallback
        REQUIRE(rs.whitted.aoRadius == Catch::Approx(0.05f).margin(kFloatMargin));
        REQUIRE(rs.whitted.fogSteps == 128u);
        REQUIRE(rs.pathTracer.samplesPerPixel == 192u);
        REQUIRE(rs.pathTracer.enableShadows == true); // Overridden by nested pathTracer
        REQUIRE(rs.pathTracer.maxBounces == 14u);     // Legacy alias inside pathTracer
        REQUIRE(rs.pathTracer.denoiseStrength == Catch::Approx(3.0f).margin(kFloatMargin));
        REQUIRE(rs.pathTracer.denoisePasses == 1u);

        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"whitted": 42}})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "renderSettings": {"pathTracer": []}})")
                    .isErr());
    }
}

TEST_CASE("Material alphaMode, alphaCutoff, and opacity round-trip, default, clamp, and validate",
          "[io][scene_json][alpha]") {
    SECTION("All AlphaMode values, alphaCutoff, and opacity round-trip losslessly") {
        rs::scene::Scene scene;

        rs::scene::Material maskMat{};
        maskMat.name = "LeafCutout";
        maskMat.alphaMode = rs::scene::AlphaMode::Mask;
        maskMat.alphaCutoff = 0.35f;
        maskMat.opacity = 0.85f;
        const auto maskId = scene.addMaterial(maskMat);

        rs::scene::Material blendMat{};
        blendMat.name = "TranslucentVeil";
        blendMat.alphaMode = rs::scene::AlphaMode::Blend;
        blendMat.alphaCutoff = 0.25f;
        blendMat.opacity = 0.45f;
        const auto blendId = scene.addMaterial(blendMat);

        rs::scene::Material opaqueMat{};
        opaqueMat.name = "OpaqueRock";
        opaqueMat.alphaMode = rs::scene::AlphaMode::Opaque;
        opaqueMat.alphaCutoff = 0.6f;
        opaqueMat.opacity = 0.9f;
        const auto opaqueId = scene.addMaterial(opaqueMat);

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\"alphaMode\": \"mask\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"alphaMode\": \"blend\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"alphaMode\": \"opaque\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"alphaCutoff\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"opacity\"") != std::string::npos);

        const auto loadedRes = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(loadedRes.isOk());
        requireSceneEquivalent(loadedRes.value(), scene);

        const auto* loadedMask = loadedRes.value().findMaterial(maskId);
        REQUIRE(loadedMask != nullptr);
        REQUIRE(loadedMask->alphaMode == rs::scene::AlphaMode::Mask);
        REQUIRE(loadedMask->alphaCutoff == Catch::Approx(0.35f).margin(kFloatMargin));
        REQUIRE(loadedMask->opacity == Catch::Approx(0.85f).margin(kFloatMargin));

        const auto* loadedBlend = loadedRes.value().findMaterial(blendId);
        REQUIRE(loadedBlend != nullptr);
        REQUIRE(loadedBlend->alphaMode == rs::scene::AlphaMode::Blend);
        REQUIRE(loadedBlend->alphaCutoff == Catch::Approx(0.25f).margin(kFloatMargin));
        REQUIRE(loadedBlend->opacity == Catch::Approx(0.45f).margin(kFloatMargin));

        const auto* loadedOpaque = loadedRes.value().findMaterial(opaqueId);
        REQUIRE(loadedOpaque != nullptr);
        REQUIRE(loadedOpaque->alphaMode == rs::scene::AlphaMode::Opaque);
        REQUIRE(loadedOpaque->alphaCutoff == Catch::Approx(0.6f).margin(kFloatMargin));
        REQUIRE(loadedOpaque->opacity == Catch::Approx(0.9f).margin(kFloatMargin));
    }

    SECTION(
        "Omitted alpha fields default cleanly, case-insensitive modes parse, and bounds clamp") {
        constexpr std::string_view kJson = R"({
            "schemaVersion": 1,
            "materials": [
                { "id": 1, "name": "LegacyMat" },
                { "id": 2, "name": "UpperMask", "alphaMode": "MASK", "alphaCutoff": -0.5, "opacity": 2.5 },
                { "id": 3, "name": "MixedBlend", "alphaMode": "Blend", "alphaCutoff": 1.75, "opacity": -0.25 }
            ]
        })";
        const auto res = rs::io::deserializeSceneFromJson(kJson);
        REQUIRE(res.isOk());

        const auto* m1 = res.value().findMaterial(rs::core::MaterialId{1});
        REQUIRE(m1 != nullptr);
        REQUIRE(m1->alphaMode == rs::scene::AlphaMode::Opaque);
        REQUIRE(m1->alphaCutoff == Catch::Approx(0.5f).margin(kFloatMargin));
        REQUIRE(m1->opacity == Catch::Approx(1.0f).margin(kFloatMargin));

        const auto* m2 = res.value().findMaterial(rs::core::MaterialId{2});
        REQUIRE(m2 != nullptr);
        REQUIRE(m2->alphaMode == rs::scene::AlphaMode::Mask);
        REQUIRE(m2->alphaCutoff == Catch::Approx(0.0f).margin(kFloatMargin));
        REQUIRE(m2->opacity == Catch::Approx(1.0f).margin(kFloatMargin));

        const auto* m3 = res.value().findMaterial(rs::core::MaterialId{3});
        REQUIRE(m3 != nullptr);
        REQUIRE(m3->alphaMode == rs::scene::AlphaMode::Blend);
        REQUIRE(m3->alphaCutoff == Catch::Approx(1.0f).margin(kFloatMargin));
        REQUIRE(m3->opacity == Catch::Approx(0.0f).margin(kFloatMargin));
    }

    SECTION("Invalid alphaMode string and bad types are rejected cleanly") {
        const auto badMode = rs::io::deserializeSceneFromJson(
            R"({"schemaVersion": 1, "materials": [{"id": 1, "alphaMode": "additive"}]})");
        REQUIRE(badMode.isErr());
        REQUIRE_FALSE(badMode.error().empty());

        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "alphaMode": 1}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "alphaCutoff": "0.5"}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "opacity": true}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "opacity": 1e50}]})")
                    .isErr());
    }
}

TEST_CASE("Material sheen and iridescence fields and texture slots round-trip, default, clamp, and "
          "scrub",
          "[io][scene_json][sheen][iridescence]") {
    SECTION("Active sheen and iridescence fields and all 4 texture slots round-trip losslessly") {
        rs::scene::Scene scene;

        rs::scene::Texture scTex = rs::scene::Texture::makeCheckerboard(4u, 4u, 2u);
        scTex.name = "SheenColor";
        scTex.colorSpace = rs::scene::TextureColorSpace::Srgb;
        const auto scTexId = scene.addTexture(std::move(scTex));

        rs::scene::Texture srTex = rs::scene::Texture::makeCheckerboard(4u, 4u, 2u);
        srTex.name = "SheenRoughness";
        srTex.colorSpace = rs::scene::TextureColorSpace::Linear;
        const auto srTexId = scene.addTexture(std::move(srTex));

        rs::scene::Texture irTex = rs::scene::Texture::makeCheckerboard(4u, 4u, 2u);
        irTex.name = "IridescenceFactor";
        irTex.colorSpace = rs::scene::TextureColorSpace::Linear;
        const auto irTexId = scene.addTexture(std::move(irTex));

        rs::scene::Texture itTex = rs::scene::Texture::makeCheckerboard(4u, 4u, 2u);
        itTex.name = "IridescenceThickness";
        itTex.colorSpace = rs::scene::TextureColorSpace::Linear;
        const auto itTexId = scene.addTexture(std::move(itTex));

        rs::scene::Material mat{};
        mat.name = "VelvetIridescent";
        mat.sheenColor = {0.82f, 0.34f, 0.64f};
        mat.sheenRoughness = 0.27f;
        mat.iridescence = 0.78f;
        mat.iridescenceIor = 1.62f;
        mat.iridescenceThicknessMin = 140.0f;
        mat.iridescenceThicknessMax = 680.0f;
        mat.sheenColorTextureId = scTexId;
        mat.sheenRoughnessTextureId = srTexId;
        mat.iridescenceTextureId = irTexId;
        mat.iridescenceThicknessTextureId = itTexId;
        const auto matId = scene.addMaterial(std::move(mat));

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\"sheenColor\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"sheenRoughness\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"iridescence\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"iridescenceIor\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"iridescenceThicknessMin\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"iridescenceThicknessMax\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"sheenColorTextureId\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"sheenRoughnessTextureId\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"iridescenceTextureId\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"iridescenceThicknessTextureId\"") != std::string::npos);

        const auto loadedRes = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(loadedRes.isOk());
        requireSceneEquivalent(loadedRes.value(), scene);

        const auto* loaded = loadedRes.value().findMaterial(matId);
        REQUIRE(loaded != nullptr);
        requireVec3Near(loaded->sheenColor, {0.82f, 0.34f, 0.64f});
        REQUIRE(loaded->sheenRoughness == Catch::Approx(0.27f).margin(kFloatMargin));
        REQUIRE(loaded->iridescence == Catch::Approx(0.78f).margin(kFloatMargin));
        REQUIRE(loaded->iridescenceIor == Catch::Approx(1.62f).margin(kFloatMargin));
        REQUIRE(loaded->iridescenceThicknessMin == Catch::Approx(140.0f).margin(kFloatMargin));
        REQUIRE(loaded->iridescenceThicknessMax == Catch::Approx(680.0f).margin(kFloatMargin));
        REQUIRE(loaded->sheenColorTextureId == scTexId);
        REQUIRE(loaded->sheenRoughnessTextureId == srTexId);
        REQUIRE(loaded->iridescenceTextureId == irTexId);
        REQUIRE(loaded->iridescenceThicknessTextureId == itTexId);
    }

    SECTION("Omitted sheen/iridescence fields default cleanly, out-of-range values clamp, and "
            "dangling texture IDs scrub") {
        constexpr std::string_view kJson = R"({
            "schemaVersion": 1,
            "materials": [
                { "id": 1, "name": "LegacyMat" },
                {
                    "id": 2,
                    "name": "ClampedAndDangling",
                    "sheenColor": [-0.5, 0.5, 2.0],
                    "sheenRoughness": 0.0,
                    "iridescence": 1.8,
                    "iridescenceIor": 5.0,
                    "iridescenceThicknessMin": -50.0,
                    "iridescenceThicknessMax": 5000.0,
                    "sheenColorTextureId": 901,
                    "sheenRoughnessTextureId": 902,
                    "iridescenceTextureId": 903,
                    "iridescenceThicknessTextureId": 904
                }
            ]
        })";
        const auto res = rs::io::deserializeSceneFromJson(kJson);
        REQUIRE(res.isOk());

        const auto* m1 = res.value().findMaterial(rs::core::MaterialId{1});
        REQUIRE(m1 != nullptr);
        requireVec3Near(m1->sheenColor, {0.0f, 0.0f, 0.0f});
        REQUIRE(m1->sheenRoughness == Catch::Approx(0.5f).margin(kFloatMargin));
        REQUIRE(m1->iridescence == Catch::Approx(0.0f).margin(kFloatMargin));
        REQUIRE(m1->iridescenceIor == Catch::Approx(1.3f).margin(kFloatMargin));
        REQUIRE(m1->iridescenceThicknessMin == Catch::Approx(100.0f).margin(kFloatMargin));
        REQUIRE(m1->iridescenceThicknessMax == Catch::Approx(400.0f).margin(kFloatMargin));
        REQUIRE_FALSE(m1->sheenColorTextureId.valid());
        REQUIRE_FALSE(m1->sheenRoughnessTextureId.valid());
        REQUIRE_FALSE(m1->iridescenceTextureId.valid());
        REQUIRE_FALSE(m1->iridescenceThicknessTextureId.valid());

        const auto* m2 = res.value().findMaterial(rs::core::MaterialId{2});
        REQUIRE(m2 != nullptr);
        requireVec3Near(m2->sheenColor, {0.0f, 0.5f, 1.0f});
        REQUIRE(m2->sheenRoughness == Catch::Approx(0.01f).margin(kFloatMargin));
        REQUIRE(m2->iridescence == Catch::Approx(1.0f).margin(kFloatMargin));
        REQUIRE(m2->iridescenceIor == Catch::Approx(3.0f).margin(kFloatMargin));
        REQUIRE(m2->iridescenceThicknessMin == Catch::Approx(0.0f).margin(kFloatMargin));
        REQUIRE(m2->iridescenceThicknessMax == Catch::Approx(2000.0f).margin(kFloatMargin));
        REQUIRE_FALSE(m2->sheenColorTextureId.valid());
        REQUIRE_FALSE(m2->sheenRoughnessTextureId.valid());
        REQUIRE_FALSE(m2->iridescenceTextureId.valid());
        REQUIRE_FALSE(m2->iridescenceThicknessTextureId.valid());
    }

    SECTION("Invalid sheen and iridescence field types are rejected cleanly") {
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "sheenColor": [1, 2]}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "sheenRoughness": "0.5"}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "iridescence": true}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "iridescenceIor": 1e50}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "sheenColorTextureId": -1}]})")
                    .isErr());
    }
}

TEST_CASE("Material dispersion and mediumPriority round-trip, default, clamp, and validate",
          "[io][scene_json][dispersion][nested_dielectrics]") {
    SECTION("Active dispersion and signed mediumPriority values round-trip losslessly") {
        rs::scene::Scene scene;

        rs::scene::Material diamond{};
        diamond.name = "Diamond";
        diamond.transmission = 1.0f;
        diamond.ior = 2.417f;
        diamond.dispersion = 0.45f;
        diamond.mediumPriority = 15;
        const auto diamondId = scene.addMaterial(std::move(diamond));

        rs::scene::Material bubble{};
        bubble.name = "AirBubble";
        bubble.transmission = 1.0f;
        bubble.ior = 1.0f;
        bubble.dispersion = 0.0f;
        bubble.mediumPriority = -12;
        const auto bubbleId = scene.addMaterial(std::move(bubble));

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\"dispersion\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"mediumPriority\"") != std::string::npos);

        const auto loadedRes = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(loadedRes.isOk());
        requireSceneEquivalent(loadedRes.value(), scene);

        const auto* loadedDiamond = loadedRes.value().findMaterial(diamondId);
        REQUIRE(loadedDiamond != nullptr);
        REQUIRE(loadedDiamond->dispersion == Catch::Approx(0.45f).margin(kFloatMargin));
        REQUIRE(loadedDiamond->mediumPriority == 15);

        const auto* loadedBubble = loadedRes.value().findMaterial(bubbleId);
        REQUIRE(loadedBubble != nullptr);
        REQUIRE(loadedBubble->dispersion == 0.0f);
        REQUIRE(loadedBubble->mediumPriority == -12);
    }

    SECTION("Omitted dispersion/mediumPriority default cleanly and out-of-range values clamp") {
        constexpr std::string_view kJson = R"({
            "schemaVersion": 1,
            "materials": [
                { "id": 1, "name": "LegacyMat" },
                { "id": 2, "name": "ClampedHigh", "dispersion": 12.5, "mediumPriority": 500 },
                { "id": 3, "name": "ClampedLow", "dispersion": -0.75, "mediumPriority": -500 }
            ]
        })";
        const auto res = rs::io::deserializeSceneFromJson(kJson);
        REQUIRE(res.isOk());

        const auto* m1 = res.value().findMaterial(rs::core::MaterialId{1});
        REQUIRE(m1 != nullptr);
        REQUIRE(m1->dispersion == 0.0f);
        REQUIRE(m1->mediumPriority == 0);

        const auto* m2 = res.value().findMaterial(rs::core::MaterialId{2});
        REQUIRE(m2 != nullptr);
        REQUIRE(m2->dispersion == Catch::Approx(5.0f).margin(kFloatMargin));
        REQUIRE(m2->mediumPriority == 100);

        const auto* m3 = res.value().findMaterial(rs::core::MaterialId{3});
        REQUIRE(m3 != nullptr);
        REQUIRE(m3->dispersion == 0.0f);
        REQUIRE(m3->mediumPriority == -100);
    }

    SECTION("Invalid dispersion and mediumPriority types or non-finite values are rejected") {
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "dispersion": "0.5"}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "dispersion": true}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "dispersion": 1e50}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "mediumPriority": 1.5}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "mediumPriority": 1.0}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "mediumPriority": "5"}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "mediumPriority": true}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "mediumPriority": null}]})")
                    .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "materials": [{"id": 1, "mediumPriority": 999999999999}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "materials": [{"id": 1, "mediumPriority": -999999999999}]})")
                .isErr());

        rs::scene::Scene badScene;
        rs::scene::Material nanMat{};
        nanMat.dispersion = std::nanf("");
        badScene.addMaterial(std::move(nanMat));
        REQUIRE(rs::io::serializeSceneToJson(badScene).isErr());
    }
}

TEST_CASE("Material subsurface scattering fields round-trip, default, clamp, and validate",
          "[io][scene_json][sss]") {
    SECTION("Active subsurfaceWeight, subsurfaceRadius, and subsurfaceAnisotropy round-trip "
            "losslessly") {
        rs::scene::Scene scene;

        rs::scene::Material wax{};
        wax.name = "WarmWax";
        wax.albedo = {0.95f, 0.88f, 0.78f};
        wax.subsurfaceWeight = 0.85f;
        wax.subsurfaceRadius = {1.2f, 0.35f, 0.15f};
        wax.subsurfaceAnisotropy = 0.45f;
        const auto waxId = scene.addMaterial(std::move(wax));

        rs::scene::Material jade{};
        jade.name = "BackScatterJade";
        jade.albedo = {0.25f, 0.75f, 0.45f};
        jade.subsurfaceWeight = 0.6f;
        jade.subsurfaceRadius = {0.05f, 0.8f, 0.25f};
        jade.subsurfaceAnisotropy = -0.65f;
        const auto jadeId = scene.addMaterial(std::move(jade));

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\"subsurfaceWeight\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"subsurfaceRadius\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"subsurfaceAnisotropy\"") != std::string::npos);

        const auto loadedRes = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(loadedRes.isOk());
        requireSceneEquivalent(loadedRes.value(), scene);

        const auto* loadedWax = loadedRes.value().findMaterial(waxId);
        REQUIRE(loadedWax != nullptr);
        REQUIRE(loadedWax->subsurfaceWeight == Catch::Approx(0.85f).margin(kFloatMargin));
        requireVec3Near(loadedWax->subsurfaceRadius, {1.2f, 0.35f, 0.15f});
        REQUIRE(loadedWax->subsurfaceAnisotropy == Catch::Approx(0.45f).margin(kFloatMargin));

        const auto* loadedJade = loadedRes.value().findMaterial(jadeId);
        REQUIRE(loadedJade != nullptr);
        REQUIRE(loadedJade->subsurfaceWeight == Catch::Approx(0.6f).margin(kFloatMargin));
        requireVec3Near(loadedJade->subsurfaceRadius, {0.05f, 0.8f, 0.25f});
        REQUIRE(loadedJade->subsurfaceAnisotropy == Catch::Approx(-0.65f).margin(kFloatMargin));
    }

    SECTION("Omitted SSS fields default cleanly and out-of-range values clamp") {
        constexpr std::string_view kJson = R"({
            "schemaVersion": 1,
            "materials": [
                { "id": 1, "name": "LegacyMat" },
                {
                    "id": 2,
                    "name": "ClampedHigh",
                    "subsurfaceWeight": 2.5,
                    "subsurfaceRadius": [500.0, 120.0, 100.5],
                    "subsurfaceAnisotropy": 1.5
                },
                {
                    "id": 3,
                    "name": "ClampedLow",
                    "subsurfaceWeight": -0.5,
                    "subsurfaceRadius": [-2.0, 0.0, 0.0001],
                    "subsurfaceAnisotropy": -1.8
                }
            ]
        })";
        const auto res = rs::io::deserializeSceneFromJson(kJson);
        REQUIRE(res.isOk());

        const auto* m1 = res.value().findMaterial(rs::core::MaterialId{1});
        REQUIRE(m1 != nullptr);
        REQUIRE(m1->subsurfaceWeight == 0.0f);
        requireVec3Near(m1->subsurfaceRadius, {1.0f, 0.2f, 0.1f});
        REQUIRE(m1->subsurfaceAnisotropy == 0.0f);

        const auto* m2 = res.value().findMaterial(rs::core::MaterialId{2});
        REQUIRE(m2 != nullptr);
        REQUIRE(m2->subsurfaceWeight == Catch::Approx(1.0f).margin(kFloatMargin));
        requireVec3Near(m2->subsurfaceRadius, {100.0f, 100.0f, 100.0f});
        REQUIRE(m2->subsurfaceAnisotropy == Catch::Approx(0.9f).margin(kFloatMargin));

        const auto* m3 = res.value().findMaterial(rs::core::MaterialId{3});
        REQUIRE(m3 != nullptr);
        REQUIRE(m3->subsurfaceWeight == 0.0f);
        requireVec3Near(m3->subsurfaceRadius, {0.001f, 0.001f, 0.001f});
        REQUIRE(m3->subsurfaceAnisotropy == Catch::Approx(-0.9f).margin(kFloatMargin));
    }

    SECTION("Invalid SSS field types and non-finite values are rejected cleanly") {
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "subsurfaceWeight": "0.5"}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "subsurfaceWeight": true}]})")
                    .isErr());
        REQUIRE(rs::io::deserializeSceneFromJson(
                    R"({"schemaVersion": 1, "materials": [{"id": 1, "subsurfaceWeight": 1e50}]})")
                    .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "materials": [{"id": 1, "subsurfaceRadius": [1.0, 0.2]}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "materials": [{"id": 1, "subsurfaceRadius": [1.0, "bad", 0.1]}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "materials": [{"id": 1, "subsurfaceRadius": [1e50, 0.2, 0.1]}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "materials": [{"id": 1, "subsurfaceAnisotropy": "0.2"}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "materials": [{"id": 1, "subsurfaceAnisotropy": false}]})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "materials": [{"id": 1, "subsurfaceAnisotropy": 1e50}]})")
                .isErr());

        {
            rs::scene::Scene badScene;
            rs::scene::Material nanMat{};
            nanMat.subsurfaceWeight = std::nanf("");
            badScene.addMaterial(std::move(nanMat));
            REQUIRE(rs::io::serializeSceneToJson(badScene).isErr());
        }
        {
            rs::scene::Scene badScene;
            rs::scene::Material nanRadiusMat{};
            nanRadiusMat.subsurfaceRadius = {1.0f, std::nanf(""), 0.1f};
            badScene.addMaterial(std::move(nanRadiusMat));
            REQUIRE(rs::io::serializeSceneToJson(badScene).isErr());
        }
        {
            rs::scene::Scene badScene;
            rs::scene::Material infAnisoMat{};
            infAnisoMat.subsurfaceAnisotropy = std::numeric_limits<float>::infinity();
            badScene.addMaterial(std::move(infAnisoMat));
            REQUIRE(rs::io::serializeSceneToJson(badScene).isErr());
        }
    }
}

TEST_CASE("PathTracer volumetric scattering fields round-trip, default, clamp, and validate",
          "[io][scene_json][volumetric]") {
    SECTION("All 8 PathTracer volumetric fields round-trip losslessly and feed RenderConfig") {
        rs::scene::Scene scene;
        auto& rs = scene.renderSettings();
        rs.enableFog = true;
        rs.fogDensity = 0.08f;
        rs.pathTracer.enableVolumetricFog = true;
        rs.pathTracer.volumeScatterAlbedo = {0.72f, 0.84f, 0.95f};
        rs.pathTracer.volumeAnisotropy = -0.35f;
        rs.pathTracer.volumeHeightFalloff = 1.4f;
        rs.pathTracer.volumeBaseHeight = -6.25f;
        rs.pathTracer.volumeNoiseStrength = 0.65f;
        rs.pathTracer.volumeNoiseScale = 2.75f;
        rs.pathTracer.maxVolumeBounces = 9u;

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\"volumeScatterAlbedo\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"volumeAnisotropy\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"volumeHeightFalloff\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"volumeBaseHeight\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"volumeNoiseStrength\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"volumeNoiseScale\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"maxVolumeBounces\"") != std::string::npos);

        const auto loadedRes = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(loadedRes.isOk());
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableVolumetricFog == true);
        requireVec3Near(lpt.volumeScatterAlbedo, {0.72f, 0.84f, 0.95f});
        REQUIRE(lpt.volumeAnisotropy == Catch::Approx(-0.35f).margin(kFloatMargin));
        REQUIRE(lpt.volumeHeightFalloff == Catch::Approx(1.4f).margin(kFloatMargin));
        REQUIRE(lpt.volumeBaseHeight == Catch::Approx(-6.25f).margin(kFloatMargin));
        REQUIRE(lpt.volumeNoiseStrength == Catch::Approx(0.65f).margin(kFloatMargin));
        REQUIRE(lpt.volumeNoiseScale == Catch::Approx(2.75f).margin(kFloatMargin));
        REQUIRE(lpt.maxVolumeBounces == 9u);

        const auto ptCfg = rs::render::RenderConfig::fromSceneSettings(
            loadedRes.value().renderSettings(), "pathtracer_cpu");
        REQUIRE(ptCfg.ptEnableVolumetricFog == true);
        requireVec3Near(ptCfg.ptVolumeScatterAlbedo, {0.72f, 0.84f, 0.95f});
        REQUIRE(ptCfg.ptVolumeAnisotropy == Catch::Approx(-0.35f).margin(kFloatMargin));
        REQUIRE(ptCfg.ptVolumeHeightFalloff == Catch::Approx(1.4f).margin(kFloatMargin));
        REQUIRE(ptCfg.ptVolumeBaseHeight == Catch::Approx(-6.25f).margin(kFloatMargin));
        REQUIRE(ptCfg.ptVolumeNoiseStrength == Catch::Approx(0.65f).margin(kFloatMargin));
        REQUIRE(ptCfg.ptVolumeNoiseScale == Catch::Approx(2.75f).margin(kFloatMargin));
        REQUIRE(ptCfg.ptMaxVolumeBounces == 9u);
    }

    SECTION("Omitted PathTracer volumetric fields load with exact safe defaults") {
        constexpr std::string_view kOlderJson = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "pathTracer": {
                    "samplesPerPixel": 32,
                    "maxBounces": 6
                }
            }
        })";
        const auto loadedRes = rs::io::deserializeSceneFromJson(kOlderJson);
        REQUIRE(loadedRes.isOk());

        const rs::scene::PathTracerSettings defaults{};
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableVolumetricFog == defaults.enableVolumetricFog);
        requireVec3Near(lpt.volumeScatterAlbedo, defaults.volumeScatterAlbedo);
        REQUIRE(lpt.volumeAnisotropy ==
                Catch::Approx(defaults.volumeAnisotropy).margin(kFloatMargin));
        REQUIRE(lpt.volumeHeightFalloff ==
                Catch::Approx(defaults.volumeHeightFalloff).margin(kFloatMargin));
        REQUIRE(lpt.volumeBaseHeight ==
                Catch::Approx(defaults.volumeBaseHeight).margin(kFloatMargin));
        REQUIRE(lpt.volumeNoiseStrength ==
                Catch::Approx(defaults.volumeNoiseStrength).margin(kFloatMargin));
        REQUIRE(lpt.volumeNoiseScale ==
                Catch::Approx(defaults.volumeNoiseScale).margin(kFloatMargin));
        REQUIRE(lpt.maxVolumeBounces == defaults.maxVolumeBounces);
    }

    SECTION("Out-of-range volumetric fields clamp safely and invalid types/non-finites fail") {
        constexpr std::string_view kClampedHigh = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "pathTracer": {
                    "enableVolumetricFog": true,
                    "volumeScatterAlbedo": [2.0, -0.5, 1.0],
                    "volumeAnisotropy": 2.5,
                    "volumeHeightFalloff": 12.0,
                    "volumeBaseHeight": 9999.0,
                    "volumeNoiseStrength": 4.0,
                    "volumeNoiseScale": 250.0,
                    "maxVolumeBounces": 64
                }
            }
        })";
        const auto highRes = rs::io::deserializeSceneFromJson(kClampedHigh);
        REQUIRE(highRes.isOk());
        const auto& hpt = highRes.value().renderSettings().pathTracer;
        requireVec3Near(hpt.volumeScatterAlbedo, {0.99f, 0.0f, 0.99f});
        REQUIRE(hpt.volumeAnisotropy == Catch::Approx(0.9f).margin(kFloatMargin));
        REQUIRE(hpt.volumeHeightFalloff == Catch::Approx(5.0f).margin(kFloatMargin));
        REQUIRE(hpt.volumeBaseHeight == Catch::Approx(1000.0f).margin(kFloatMargin));
        REQUIRE(hpt.volumeNoiseStrength == Catch::Approx(1.0f).margin(kFloatMargin));
        REQUIRE(hpt.volumeNoiseScale == Catch::Approx(50.0f).margin(kFloatMargin));
        REQUIRE(hpt.maxVolumeBounces == 16u);

        constexpr std::string_view kClampedLow = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "pathTracer": {
                    "volumeAnisotropy": -3.0,
                    "volumeHeightFalloff": -1.0,
                    "volumeBaseHeight": -9999.0,
                    "volumeNoiseStrength": -2.0,
                    "volumeNoiseScale": 0.0,
                    "maxVolumeBounces": 0
                }
            }
        })";
        const auto lowRes = rs::io::deserializeSceneFromJson(kClampedLow);
        REQUIRE(lowRes.isOk());
        const auto& lpt = lowRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.volumeAnisotropy == Catch::Approx(-0.9f).margin(kFloatMargin));
        REQUIRE(lpt.volumeHeightFalloff == Catch::Approx(0.0f).margin(kFloatMargin));
        REQUIRE(lpt.volumeBaseHeight == Catch::Approx(-1000.0f).margin(kFloatMargin));
        REQUIRE(lpt.volumeNoiseStrength == Catch::Approx(0.0f).margin(kFloatMargin));
        REQUIRE(lpt.volumeNoiseScale == Catch::Approx(0.01f).margin(kFloatMargin));
        REQUIRE(lpt.maxVolumeBounces == 1u);

        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"enableVolumetricFog": "yes"}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"volumeScatterAlbedo": [0.8, 0.8]}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"volumeAnisotropy": "0.5"}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"volumeNoiseScale": 1e50}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"maxVolumeBounces": -1}}})")
                .isErr());

        {
            rs::scene::Scene badScene;
            badScene.renderSettings().pathTracer.volumeScatterAlbedo = {0.8f, std::nanf(""), 0.9f};
            REQUIRE(rs::io::serializeSceneToJson(badScene).isErr());
        }
        {
            rs::scene::Scene badScene;
            badScene.renderSettings().pathTracer.volumeNoiseScale =
                std::numeric_limits<float>::infinity();
            REQUIRE(rs::io::serializeSceneToJson(badScene).isErr());
        }
    }
}

TEST_CASE("PathTracer caustic photon map fields round-trip, default, clamp, and validate",
          "[io][scene_json][caustics]") {
    SECTION("All 4 PathTracer caustic fields round-trip losslessly and feed RenderConfig") {
        rs::scene::Scene scene;
        auto& pt = scene.renderSettings().pathTracer;
        pt.enableCaustics = true;
        pt.causticPhotonCount = 350000u;
        pt.causticGatherRadius = 0.14f;
        pt.causticIntensity = 1.65f;

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\"enableCaustics\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"causticPhotonCount\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"causticGatherRadius\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"causticIntensity\"") != std::string::npos);

        const auto loadedRes = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(loadedRes.isOk());
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableCaustics == true);
        REQUIRE(lpt.causticPhotonCount == 350000u);
        REQUIRE(lpt.causticGatherRadius == Catch::Approx(0.14f).margin(kFloatMargin));
        REQUIRE(lpt.causticIntensity == Catch::Approx(1.65f).margin(kFloatMargin));

        const auto ptCfg = rs::render::RenderConfig::fromSceneSettings(
            loadedRes.value().renderSettings(), "pathtracer_cpu");
        REQUIRE(ptCfg.ptEnableCaustics == true);
        REQUIRE(ptCfg.ptCausticPhotonCount == 350000u);
        REQUIRE(ptCfg.ptCausticGatherRadius == Catch::Approx(0.14f).margin(kFloatMargin));
        REQUIRE(ptCfg.ptCausticIntensity == Catch::Approx(1.65f).margin(kFloatMargin));
    }

    SECTION("Omitted PathTracer caustic fields load with exact safe defaults") {
        constexpr std::string_view kOlderJson = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "enableCaustics": true,
                "pathTracer": {
                    "samplesPerPixel": 32,
                    "maxBounces": 6
                }
            }
        })";
        const auto loadedRes = rs::io::deserializeSceneFromJson(kOlderJson);
        REQUIRE(loadedRes.isOk());

        const rs::scene::PathTracerSettings defaults{};
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableCaustics == defaults.enableCaustics);
        REQUIRE(lpt.causticPhotonCount == defaults.causticPhotonCount);
        REQUIRE(lpt.causticGatherRadius ==
                Catch::Approx(defaults.causticGatherRadius).margin(kFloatMargin));
        REQUIRE(lpt.causticIntensity ==
                Catch::Approx(defaults.causticIntensity).margin(kFloatMargin));
    }

    SECTION("Out-of-range caustic fields clamp safely and invalid types/non-finites fail") {
        constexpr std::string_view kClampedHigh = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "pathTracer": {
                    "enableCaustics": true,
                    "causticPhotonCount": 5000000,
                    "causticGatherRadius": 8.0,
                    "causticIntensity": 12.5
                }
            }
        })";
        const auto highRes = rs::io::deserializeSceneFromJson(kClampedHigh);
        REQUIRE(highRes.isOk());
        const auto& hpt = highRes.value().renderSettings().pathTracer;
        REQUIRE(hpt.enableCaustics == true);
        REQUIRE(hpt.causticPhotonCount == 2000000u);
        REQUIRE(hpt.causticGatherRadius == Catch::Approx(2.0f).margin(kFloatMargin));
        REQUIRE(hpt.causticIntensity == Catch::Approx(5.0f).margin(kFloatMargin));

        constexpr std::string_view kClampedLow = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "pathTracer": {
                    "causticPhotonCount": 50,
                    "causticGatherRadius": 0.0,
                    "causticIntensity": -2.5
                }
            }
        })";
        const auto lowRes = rs::io::deserializeSceneFromJson(kClampedLow);
        REQUIRE(lowRes.isOk());
        const auto& lpt = lowRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.causticPhotonCount == 1000u);
        REQUIRE(lpt.causticGatherRadius == Catch::Approx(0.005f).margin(kFloatMargin));
        REQUIRE(lpt.causticIntensity == Catch::Approx(0.0f).margin(kFloatMargin));

        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"enableCaustics": "yes"}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"causticPhotonCount": -1}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"causticPhotonCount": 1000.5}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"causticGatherRadius": "0.1"}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"causticIntensity": 1e50}}})")
                .isErr());

        {
            rs::scene::Scene badScene;
            badScene.renderSettings().pathTracer.causticGatherRadius = std::nanf("");
            REQUIRE(rs::io::serializeSceneToJson(badScene).isErr());
        }
        {
            rs::scene::Scene badScene;
            badScene.renderSettings().pathTracer.causticIntensity =
                std::numeric_limits<float>::infinity();
            REQUIRE(rs::io::serializeSceneToJson(badScene).isErr());
        }
    }
}

TEST_CASE("PathTracer ReSTIR DI fields round-trip, default, clamp, and validate",
          "[io][scene_json][restir]") {
    SECTION("All 3 PathTracer ReSTIR DI fields round-trip losslessly and feed RenderConfig") {
        rs::scene::Scene scene;
        auto& pt = scene.renderSettings().pathTracer;
        pt.enableRestirDi = true;
        pt.restirCandidates = 32u;
        pt.restirSpatialPasses = 2u;

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\"enableRestirDi\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"restirCandidates\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"restirSpatialPasses\"") != std::string::npos);

        const auto loadedRes = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(loadedRes.isOk());
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableRestirDi == true);
        REQUIRE(lpt.restirCandidates == 32u);
        REQUIRE(lpt.restirSpatialPasses == 2u);

        const auto ptCfg = rs::render::RenderConfig::fromSceneSettings(
            loadedRes.value().renderSettings(), "pathtracer_cpu");
        REQUIRE(ptCfg.ptEnableRestirDi == true);
        REQUIRE(ptCfg.ptRestirCandidates == 32u);
        REQUIRE(ptCfg.ptRestirSpatialPasses == 2u);
    }

    SECTION("Omitted PathTracer ReSTIR DI fields load with exact safe defaults") {
        constexpr std::string_view kOlderJson = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "enableRestirDi": true,
                "pathTracer": {
                    "samplesPerPixel": 32,
                    "maxBounces": 6
                }
            }
        })";
        const auto loadedRes = rs::io::deserializeSceneFromJson(kOlderJson);
        REQUIRE(loadedRes.isOk());

        const rs::scene::PathTracerSettings defaults{};
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableRestirDi == defaults.enableRestirDi);
        REQUIRE(lpt.restirCandidates == defaults.restirCandidates);
        REQUIRE(lpt.restirSpatialPasses == defaults.restirSpatialPasses);
    }

    SECTION("Out-of-range ReSTIR DI fields clamp safely and invalid types fail") {
        constexpr std::string_view kClampedHigh = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "pathTracer": {
                    "enableRestirDi": true,
                    "restirCandidates": 128,
                    "restirSpatialPasses": 9
                }
            }
        })";
        const auto highRes = rs::io::deserializeSceneFromJson(kClampedHigh);
        REQUIRE(highRes.isOk());
        const auto& hpt = highRes.value().renderSettings().pathTracer;
        REQUIRE(hpt.enableRestirDi == true);
        REQUIRE(hpt.restirCandidates == 64u);
        REQUIRE(hpt.restirSpatialPasses == 3u);

        constexpr std::string_view kClampedLow = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "pathTracer": {
                    "restirCandidates": 0,
                    "restirSpatialPasses": 0
                }
            }
        })";
        const auto lowRes = rs::io::deserializeSceneFromJson(kClampedLow);
        REQUIRE(lowRes.isOk());
        const auto& lpt = lowRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.restirCandidates == 4u);
        REQUIRE(lpt.restirSpatialPasses == 0u);

        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"enableRestirDi": "yes"}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"restirCandidates": -1}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"restirCandidates": 16.5}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"restirSpatialPasses": -1}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"restirSpatialPasses": 1.5}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"restirSpatialPasses": "2"}}})")
                .isErr());
    }
}

TEST_CASE("PathTracer online path guiding fields round-trip, default, clamp, and validate",
          "[io][scene_json][path_guiding]") {
    SECTION("All 3 PathTracer path guiding fields round-trip losslessly and feed RenderConfig") {
        rs::scene::Scene scene;
        auto& pt = scene.renderSettings().pathTracer;
        pt.enablePathGuiding = true;
        pt.guidingProbability = 0.65f;
        pt.guidingTrainingSpp = 8u;

        const auto serialized = rs::io::serializeSceneToJson(scene);
        REQUIRE(serialized.isOk());
        REQUIRE(serialized.value().find("\"enablePathGuiding\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"guidingProbability\"") != std::string::npos);
        REQUIRE(serialized.value().find("\"guidingTrainingSpp\"") != std::string::npos);

        const auto loadedRes = rs::io::deserializeSceneFromJson(serialized.value());
        REQUIRE(loadedRes.isOk());
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enablePathGuiding == true);
        REQUIRE(lpt.guidingProbability == Catch::Approx(0.65f).margin(kFloatMargin));
        REQUIRE(lpt.guidingTrainingSpp == 8u);

        const auto ptCfg = rs::render::RenderConfig::fromSceneSettings(
            loadedRes.value().renderSettings(), "pathtracer_cpu");
        REQUIRE(ptCfg.ptEnablePathGuiding == true);
        REQUIRE(ptCfg.ptGuidingProbability == Catch::Approx(0.65f).margin(kFloatMargin));
        REQUIRE(ptCfg.ptGuidingTrainingSpp == 8u);
    }

    SECTION("Omitted PathTracer path guiding fields load with exact safe defaults") {
        constexpr std::string_view kOlderJson = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "enablePathGuiding": true,
                "pathTracer": {
                    "samplesPerPixel": 32,
                    "maxBounces": 6
                }
            }
        })";
        const auto loadedRes = rs::io::deserializeSceneFromJson(kOlderJson);
        REQUIRE(loadedRes.isOk());

        const rs::scene::PathTracerSettings defaults{};
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enablePathGuiding == defaults.enablePathGuiding);
        REQUIRE(lpt.guidingProbability ==
                Catch::Approx(defaults.guidingProbability).margin(kFloatMargin));
        REQUIRE(lpt.guidingTrainingSpp == defaults.guidingTrainingSpp);
    }

    SECTION("Out-of-range path guiding fields clamp safely and invalid types/non-finites fail") {
        constexpr std::string_view kClampedHigh = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "pathTracer": {
                    "enablePathGuiding": true,
                    "guidingProbability": 2.5,
                    "guidingTrainingSpp": 64
                }
            }
        })";
        const auto highRes = rs::io::deserializeSceneFromJson(kClampedHigh);
        REQUIRE(highRes.isOk());
        const auto& hpt = highRes.value().renderSettings().pathTracer;
        REQUIRE(hpt.enablePathGuiding == true);
        REQUIRE(hpt.guidingProbability == Catch::Approx(0.85f).margin(kFloatMargin));
        REQUIRE(hpt.guidingTrainingSpp == 16u);

        constexpr std::string_view kClampedLow = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "pathTracer": {
                    "guidingProbability": -0.5,
                    "guidingTrainingSpp": 0
                }
            }
        })";
        const auto lowRes = rs::io::deserializeSceneFromJson(kClampedLow);
        REQUIRE(lowRes.isOk());
        const auto& lpt = lowRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.guidingProbability == Catch::Approx(0.1f).margin(kFloatMargin));
        REQUIRE(lpt.guidingTrainingSpp == 1u);

        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"enablePathGuiding": "yes"}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"guidingProbability": "0.5"}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"guidingProbability": 1e50}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"guidingTrainingSpp": -1}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"guidingTrainingSpp": 4.5}}})")
                .isErr());
        REQUIRE(
            rs::io::deserializeSceneFromJson(
                R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"guidingTrainingSpp": "4"}}})")
                .isErr());

        {
            rs::scene::Scene badScene;
            badScene.renderSettings().pathTracer.guidingProbability = std::nanf("");
            REQUIRE(rs::io::serializeSceneToJson(badScene).isErr());
        }
        {
            rs::scene::Scene badScene;
            badScene.renderSettings().pathTracer.guidingProbability =
                std::numeric_limits<float>::infinity();
            REQUIRE(rs::io::serializeSceneToJson(badScene).isErr());
        }
    }
}

TEST_CASE("Scene JSON round-trips pluggable denoiserBackend and validates inputs",
          "[io][scene_json][pathtracer][denoiser]") {
    using rs::scene::DenoiserBackend;

    // 1. Default omitted denoiserBackend loads as Svgf (backward-compatible)
    {
        constexpr std::string_view kLegacy = R"({
            "schemaVersion": 1,
            "renderSettings": {
                "pathTracer": {
                    "enableDenoise": true
                }
            }
        })";
        const auto res = rs::io::deserializeSceneFromJson(kLegacy);
        REQUIRE(res.isOk());
        REQUIRE(res.value().renderSettings().pathTracer.enableDenoise == true);
        REQUIRE(res.value().renderSettings().pathTracer.denoiserBackend == DenoiserBackend::Svgf);
    }

    // 2. Round-trip every DenoiserBackend enum value
    for (const DenoiserBackend backend :
         {DenoiserBackend::Svgf, DenoiserBackend::MetalFx, DenoiserBackend::Oidn}) {
        rs::scene::Scene src;
        src.renderSettings().pathTracer.enableDenoise = true;
        src.renderSettings().pathTracer.denoiserBackend = backend;

        const auto jsonRes = rs::io::serializeSceneToJson(src);
        REQUIRE(jsonRes.isOk());
        const auto loadedRes = rs::io::deserializeSceneFromJson(jsonRes.value());
        REQUIRE(loadedRes.isOk());
        REQUIRE(loadedRes.value().renderSettings().pathTracer.enableDenoise == true);
        REQUIRE(loadedRes.value().renderSettings().pathTracer.denoiserBackend == backend);
    }

    // 3. Invalid type & unknown backend string rejected cleanly
    REQUIRE(
        rs::io::deserializeSceneFromJson(
            R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"denoiserBackend": 123}}})")
            .isErr());
    REQUIRE(
        rs::io::deserializeSceneFromJson(
            R"({"schemaVersion": 1, "renderSettings": {"pathTracer": {"denoiserBackend": "magic_ai"}}})")
            .isErr());
}
