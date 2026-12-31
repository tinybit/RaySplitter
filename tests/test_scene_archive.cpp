#include "core/math.hpp"
#include "io/gltf_export.hpp"
#include "io/image_io.hpp"
#include "io/mesh_import.hpp"
#include "io/scene_archive.hpp"
#include "io/texture_io.hpp"
#include "scene/triangle_mesh.hpp"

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
#include <glm/glm.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wtype-limits"
#pragma GCC diagnostic ignored "-Wpedantic"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#endif

#if defined(__has_include)
#if __has_include(<cgltf.h>)
#include <cgltf.h>
#else
#include "../third_party/cgltf/cgltf.h"
#endif
#if __has_include(<miniz.h>)
#include <miniz.h>
#else
#include "../third_party/miniz/miniz.h"
#endif
#else
#include "../third_party/cgltf/cgltf.h"
#include "../third_party/miniz/miniz.h"
#endif

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace {

constexpr double kEps = 1e-3;
constexpr double kStrictEps = 1e-4;

struct TempDirGuard {
    std::filesystem::path dir;

    explicit TempDirGuard(std::string_view tag) {
        static std::atomic<uint64_t> s_seq{0};
        const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
        const uint64_t seq = s_seq.fetch_add(1, std::memory_order_relaxed);
        dir = std::filesystem::temp_directory_path() /
              ("raysplitter_archive_test_" + std::string(tag) + "_" + std::to_string(ticks) + "_" +
               std::to_string(seq));
        std::filesystem::create_directories(dir);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

struct CgltfDeleter {
    void operator()(cgltf_data* data) const noexcept {
        if (data != nullptr) {
            cgltf_free(data);
        }
    }
};

using CgltfDataPtr = std::unique_ptr<cgltf_data, CgltfDeleter>;

struct MzFreeDeleter {
    void operator()(void* ptr) const noexcept {
        if (ptr != nullptr) {
            mz_free(ptr);
        }
    }
};

using MzHeapPtr = std::unique_ptr<void, MzFreeDeleter>;

void requireVec3Near(const glm::vec3& actual, const glm::vec3& expected, double margin = kEps) {
    REQUIRE(actual.x == Catch::Approx(expected.x).margin(margin));
    REQUIRE(actual.y == Catch::Approx(expected.y).margin(margin));
    REQUIRE(actual.z == Catch::Approx(expected.z).margin(margin));
}

void requireTransformNear(const rs::core::Transform& actual, const rs::core::Transform& expected,
                          double margin = kEps) {
    requireVec3Near(actual.position, expected.position, margin);
    requireVec3Near(actual.rotationDeg, expected.rotationDeg, margin);
    requireVec3Near(actual.scale, expected.scale, margin);
}

void writeTextFile(const std::filesystem::path& path, std::string_view text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    REQUIRE(static_cast<bool>(out));
}

void writeBinaryFile(const std::filesystem::path& path, const void* data, size_t size) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    if (size > 0u) {
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
    REQUIRE(static_cast<bool>(out));
}

[[nodiscard]] std::vector<uint8_t> readBinaryFileBytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    REQUIRE(in.is_open());
    const std::streampos endPos = in.tellg();
    REQUIRE(endPos > 0);
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(endPos));
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    REQUIRE(static_cast<bool>(in));
    return bytes;
}

[[nodiscard]] uint32_t readLeU32(const std::vector<uint8_t>& bytes, size_t offset) {
    REQUIRE(bytes.size() >= offset + 4u);
    return static_cast<uint32_t>(bytes[offset + 0u]) |
           (static_cast<uint32_t>(bytes[offset + 1u]) << 8u) |
           (static_cast<uint32_t>(bytes[offset + 2u]) << 16u) |
           (static_cast<uint32_t>(bytes[offset + 3u]) << 24u);
}

void writeTestPng(const std::filesystem::path& path) {
    // 4x4 RGBA8 PNG: top 2 rows bright red (255, 0, 0, 255), bottom 2 rows bright blue (0, 0, 255).
    constexpr uint32_t kWidth = 4u;
    constexpr uint32_t kHeight = 4u;
    std::vector<uint8_t> rgba(static_cast<size_t>(kWidth) * kHeight * 4u, 0u);
    for (uint32_t y = 0u; y < kHeight; ++y) {
        for (uint32_t x = 0u; x < kWidth; ++x) {
            const size_t idx = (static_cast<size_t>(y) * kWidth + x) * 4u;
            if (y < 2u) {
                rgba[idx + 0u] = 255u;
                rgba[idx + 1u] = 0u;
                rgba[idx + 2u] = 0u;
                rgba[idx + 3u] = 255u;
            } else {
                rgba[idx + 0u] = 0u;
                rgba[idx + 1u] = 0u;
                rgba[idx + 2u] = 255u;
                rgba[idx + 3u] = 255u;
            }
        }
    }
    const auto res = rs::io::saveRgba8ToPng(kWidth, kHeight, rgba, path);
    REQUIRE(res.isOk());
}

void writeMultiMaterialObjFixture(const std::filesystem::path& dir,
                                  const std::filesystem::path& objPath) {
    writeTestPng(dir / "albedo.png");

    constexpr std::string_view kMtl = R"(
newmtl MatTextured
Kd 0.9 0.8 0.7
Ks 0.5 0.5 0.5
Ns 64.0
d 1.0
Ni 1.45
Pr 0.30
Pm 0.20
map_Kd albedo.png

newmtl MatGlass
Kd 0.95 0.98 1.0
Ks 1.0 1.0 1.0
Ns 200.0
d 0.20
Ni 1.52
Ke 0.1 0.2 0.3
)";
    writeTextFile(dir / "test_model.mtl", kMtl);

    constexpr std::string_view kObj = R"(
mtllib test_model.mtl
o DualQuadPanel

v 0.0 1.0 0.0
v 2.0 1.0 0.0
v 2.0 3.0 0.0
v 0.0 3.0 0.0

v 0.0 1.0 1.0
v 2.0 1.0 1.0
v 2.0 3.0 1.0
v 0.0 3.0 1.0

vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
vt 0.0 1.0

usemtl MatTextured
f 1/1 2/2 3/3 4/4

usemtl MatGlass
f 5/1 6/2 7/3 8/4
)";
    writeTextFile(objPath, kObj);
}

void writeRadianceHdrFixture(const std::filesystem::path& hdrPath) {
    // 4x2 uncompressed Radiance RGBE image:
    // Pixel (0, 0): (128, 64, 32, 132) -> RGB = (8.0, 4.0, 2.0) (HDR luminance > 4.0).
    // Remaining 7 pixels: (128, 128, 128, 130) -> RGB = (2.0, 2.0, 2.0).
    constexpr std::string_view kHeader = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n";
    std::vector<uint8_t> bytes;
    bytes.reserve(kHeader.size() + 4u * 2u * 4u);
    bytes.insert(bytes.end(), kHeader.begin(), kHeader.end());

    const std::array<uint8_t, 4> brightSun = {128u, 64u, 32u, 132u};
    const std::array<uint8_t, 4> brightSky = {128u, 128u, 128u, 130u};
    bytes.insert(bytes.end(), brightSun.begin(), brightSun.end());
    for (int i = 1; i < 8; ++i) {
        bytes.insert(bytes.end(), brightSky.begin(), brightSky.end());
    }
    writeBinaryFile(hdrPath, bytes.data(), bytes.size());
}

void writeZipWithEntries(const std::filesystem::path& zipPath,
                         const std::vector<std::pair<std::string, std::string>>& entries) {
    struct ZipWriterCleanup {
        mz_zip_archive zip{};
        bool active = false;

        ZipWriterCleanup() noexcept { mz_zip_zero_struct(&zip); }
        ~ZipWriterCleanup() noexcept {
            if (active) {
                (void)mz_zip_writer_end(&zip);
            }
        }
    } writer;

    REQUIRE(mz_zip_writer_init_heap(&writer.zip, 0u, 4096u) != MZ_FALSE);
    writer.active = true;
    for (const auto& entry : entries) {
        REQUIRE(mz_zip_writer_add_mem(&writer.zip, entry.first.c_str(), entry.second.data(),
                                      entry.second.size(),
                                      static_cast<mz_uint>(MZ_DEFAULT_LEVEL)) != MZ_FALSE);
    }
    void* rawMem = nullptr;
    size_t memSize = 0u;
    const mz_bool fin = mz_zip_writer_finalize_heap_archive(&writer.zip, &rawMem, &memSize);
    MzHeapPtr heapMem(rawMem);
    REQUIRE(fin != MZ_FALSE);
    writer.active = false;
    REQUIRE(mz_zip_writer_end(&writer.zip) != MZ_FALSE);
    REQUIRE(heapMem != nullptr);
    REQUIRE(memSize > 0u);
    writeBinaryFile(zipPath, heapMem.get(), memSize);
}

[[nodiscard]] CgltfDataPtr parseAndValidateGlb(const std::vector<uint8_t>& glbBytes) {
    REQUIRE(glbBytes.size() >= 20u);
    REQUIRE(readLeU32(glbBytes, 0u) == 0x46546C67u); // "glTF"
    REQUIRE(readLeU32(glbBytes, 4u) == 2u);          // version 2

    cgltf_options options{};
    cgltf_data* rawData = nullptr;
    REQUIRE(cgltf_parse(&options, glbBytes.data(), glbBytes.size(), &rawData) ==
            cgltf_result_success);
    REQUIRE(rawData != nullptr);
    CgltfDataPtr data(rawData);

    REQUIRE(cgltf_load_buffers(&options, data.get(), nullptr) == cgltf_result_success);
    REQUIRE(cgltf_validate(data.get()) == cgltf_result_success);
    return data;
}

} // namespace

TEST_CASE("serializeSceneToGlb and exportSceneToGlbFile produce valid Khronos glTF 2.0 binary",
          "[io][gltf_export][scene_archive]") {
    TempDirGuard tmp("glb_export");
    rs::scene::Scene scene;

    // Surface checkerboard texture
    rs::scene::Texture checker = rs::scene::Texture::makeCheckerboard(16u, 16u, 4u);
    checker.name = "Checker Albedo";
    const rs::core::TextureId checkerTexId = scene.addTexture(std::move(checker));

    // Full PBR + KHR_materials_* extensions material
    rs::scene::Material pbrMat{};
    pbrMat.name = "Rich PBR Showcase";
    pbrMat.albedo = {0.82f, 0.45f, 0.25f};
    pbrMat.metallic = 0.65f;
    pbrMat.roughness = 0.22f;
    pbrMat.anisotropy = 0.72f;
    pbrMat.anisotropyRotationDeg = 35.0f;
    pbrMat.clearcoat = 0.85f;
    pbrMat.clearcoatRoughness = 0.08f;
    pbrMat.transmission = 0.40f;
    pbrMat.ior = 1.54f;
    pbrMat.volumeAttenuationColor = {0.30f, 0.85f, 0.65f};
    pbrMat.volumeAttenuationDistance = 1.75f;
    pbrMat.emission = {0.90f, 0.40f, 0.15f};
    pbrMat.emissiveStrength = 3.5f;
    pbrMat.albedoTextureId = checkerTexId;
    const rs::core::MaterialId pbrMatId = scene.addMaterial(std::move(pbrMat));

    // All 5 analytic primitives
    scene.addObject(
        rs::scene::PrimitiveType::Sphere, "Hero Sphere",
        rs::core::Transform{{0.0f, 0.75f, 0.0f}, {0.0f, 15.0f, 0.0f}, {1.5f, 1.5f, 1.5f}},
        pbrMatId);
    scene.addObject(
        rs::scene::PrimitiveType::Box, "Hero Box",
        rs::core::Transform{{-2.0f, 0.5f, 0.0f}, {0.0f, 30.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
        pbrMatId);
    scene.addObject(rs::scene::PrimitiveType::Cylinder, "Hero Cylinder",
                    rs::core::Transform{{2.0f, 0.7f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.8f, 1.4f, 0.8f}},
                    pbrMatId);
    scene.addObject(rs::scene::PrimitiveType::Cone, "Hero Cone",
                    rs::core::Transform{{0.0f, 0.6f, 2.0f}, {0.0f, 0.0f, 0.0f}, {1.0f, 1.2f, 1.0f}},
                    pbrMatId);
    const rs::core::ObjectId planeId = scene.addObject(
        rs::scene::PrimitiveType::Plane, "Hidden Plane",
        rs::core::Transform{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {10.0f, 1.0f, 10.0f}},
        pbrMatId);
    if (auto* planeObj = scene.findObject(planeId)) {
        planeObj->visible = false;
    }

    // Finalized TriangleMesh icosphere
    rs::scene::TriangleMesh ico = rs::scene::TriangleMesh::makeIcosphere(2u);
    ico.name = "Hero Icosphere";
    const rs::core::MeshId icoMeshId = scene.addMesh(std::move(ico));
    scene.addMeshObject(
        icoMeshId, "Icosphere Object",
        rs::core::Transform{{0.0f, 1.5f, -2.0f}, {10.0f, 25.0f, 0.0f}, {1.1f, 1.1f, 1.1f}},
        pbrMatId);

    // Point, Directional, and Area lights
    const rs::core::LightId ptId = scene.addLight(
        rs::scene::LightType::Point, "Key Point",
        rs::core::Transform{{4.0f, 6.0f, 4.0f}, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}});
    if (auto* l = scene.findLight(ptId)) {
        l->color = {1.0f, 0.95f, 0.90f};
        l->intensity = 4.0f;
        l->radius = 0.5f;
    }

    const rs::core::LightId dirId = scene.addLight(
        rs::scene::LightType::Directional, "Sun Dir",
        rs::core::Transform{{-3.0f, 8.0f, -2.0f}, {-40.0f, 15.0f, 20.0f}, {1.0f, 1.0f, 1.0f}});
    if (auto* l = scene.findLight(dirId)) {
        l->color = {0.80f, 0.88f, 1.0f};
        l->intensity = 1.5f;
        l->angularRadiusDeg = 4.0f;
    }

    const rs::core::LightId areaId = scene.addLight(
        rs::scene::LightType::Area, "Studio Softbox",
        rs::core::Transform{{0.0f, 4.5f, 2.5f}, {-30.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}});
    if (auto* l = scene.findLight(areaId)) {
        l->color = {1.0f, 0.90f, 0.80f};
        l->intensity = 6.0f;
        l->width = 3.0f;
        l->height = 1.5f;
        l->doubleSided = true;
    }

    // Render Camera
    scene.renderCamera().projection = rs::scene::ProjectionType::Perspective;
    scene.renderCamera().position = {5.0f, 3.5f, 7.0f};
    scene.renderCamera().target = {0.0f, 0.8f, 0.0f};
    scene.renderCamera().fovYDeg = 50.0f;
    scene.renderCamera().nearPlane = 0.1f;
    scene.renderCamera().farPlane = 300.0f;

    // Serialize in memory (keeping hidden objects)
    const auto glbRes =
        rs::io::serializeSceneToGlb(scene, rs::io::GlbExportOptions{.skipHiddenObjects = false});
    REQUIRE(glbRes.isOk());

    const rs::io::GlbExportResult& exported = glbRes.value();
    REQUIRE(exported.objects.size() == scene.objects().size());
    REQUIRE(exported.materials.size() == scene.materials().size());
    REQUIRE(exported.lights.size() == 3u);
    REQUIRE(exported.cameraNodeIndex >= 0);

    CgltfDataPtr data = parseAndValidateGlb(exported.glbBytes);

    // Verify meshes, embedded images, materials, KHR_lights_punctual, and camera
    REQUIRE(data->meshes_count >= 6u);
    REQUIRE(data->images_count >= 1u);
    REQUIRE(data->materials_count == scene.materials().size());
    REQUIRE(data->lights_count == 3u);
    REQUIRE(data->cameras_count >= 1u);
    REQUIRE(static_cast<size_t>(exported.cameraNodeIndex) < data->nodes_count);
    REQUIRE(data->nodes[exported.cameraNodeIndex].camera != nullptr);

    // Locate the exported PBR material and verify all KHR_materials_* extensions
    const rs::io::GlbMaterialMapping* pbrMapping = nullptr;
    for (const auto& m : exported.materials) {
        if (m.materialId == pbrMatId) {
            pbrMapping = &m;
            break;
        }
    }
    REQUIRE(pbrMapping != nullptr);
    REQUIRE(static_cast<size_t>(pbrMapping->gltfMaterialIndex) < data->materials_count);

    const cgltf_material& gm = data->materials[pbrMapping->gltfMaterialIndex];
    REQUIRE(gm.has_pbr_metallic_roughness != 0);
    REQUIRE(gm.pbr_metallic_roughness.base_color_factor[0] == Catch::Approx(0.82f).margin(kEps));
    REQUIRE(gm.pbr_metallic_roughness.base_color_factor[1] == Catch::Approx(0.45f).margin(kEps));
    REQUIRE(gm.pbr_metallic_roughness.base_color_factor[2] == Catch::Approx(0.25f).margin(kEps));
    REQUIRE(gm.pbr_metallic_roughness.metallic_factor == Catch::Approx(0.65f).margin(kEps));
    REQUIRE(gm.pbr_metallic_roughness.roughness_factor == Catch::Approx(0.22f).margin(kEps));
    REQUIRE(gm.pbr_metallic_roughness.base_color_texture.texture != nullptr);
    REQUIRE(gm.pbr_metallic_roughness.base_color_texture.texture->image != nullptr);
    REQUIRE(gm.pbr_metallic_roughness.base_color_texture.texture->image->buffer_view != nullptr);

    REQUIRE(gm.has_anisotropy != 0);
    REQUIRE(gm.anisotropy.anisotropy_strength == Catch::Approx(0.72f).margin(kEps));
    REQUIRE(gm.anisotropy.anisotropy_rotation ==
            Catch::Approx(35.0f * rs::core::kDegToRad).margin(kEps));

    REQUIRE(gm.has_clearcoat != 0);
    REQUIRE(gm.clearcoat.clearcoat_factor == Catch::Approx(0.85f).margin(kEps));
    REQUIRE(gm.clearcoat.clearcoat_roughness_factor == Catch::Approx(0.08f).margin(kEps));

    REQUIRE(gm.has_transmission != 0);
    REQUIRE(gm.transmission.transmission_factor == Catch::Approx(0.40f).margin(kEps));

    REQUIRE(gm.has_ior != 0);
    REQUIRE(gm.ior.ior == Catch::Approx(1.54f).margin(kEps));

    REQUIRE(gm.has_volume != 0);
    REQUIRE(gm.volume.attenuation_color[0] == Catch::Approx(0.30f).margin(kEps));
    REQUIRE(gm.volume.attenuation_color[1] == Catch::Approx(0.85f).margin(kEps));
    REQUIRE(gm.volume.attenuation_color[2] == Catch::Approx(0.65f).margin(kEps));
    REQUIRE(gm.volume.attenuation_distance == Catch::Approx(1.75f).margin(kEps));

    REQUIRE(gm.has_emissive_strength != 0);
    REQUIRE(gm.emissive_strength.emissive_strength == Catch::Approx(3.5f).margin(kEps));
    REQUIRE(gm.emissive_factor[0] == Catch::Approx(0.90f).margin(kEps));
    REQUIRE(gm.emissive_factor[1] == Catch::Approx(0.40f).margin(kEps));
    REQUIRE(gm.emissive_factor[2] == Catch::Approx(0.15f).margin(kEps));

    SECTION("skipHiddenObjects omits hidden objects while remaining valid glTF 2.0") {
        const auto visibleOnlyRes =
            rs::io::serializeSceneToGlb(scene, rs::io::GlbExportOptions{.skipHiddenObjects = true});
        REQUIRE(visibleOnlyRes.isOk());
        REQUIRE(visibleOnlyRes.value().objects.size() == scene.objects().size() - 1u);
        (void)parseAndValidateGlb(visibleOnlyRes.value().glbBytes);
    }

    SECTION("exportSceneToGlbFile writes a valid standalone .glb cleanly to disk") {
        const std::filesystem::path glbPath = tmp.dir / "exported_scene.glb";
        const auto fileRes = rs::io::exportSceneToGlbFile(scene, glbPath);
        REQUIRE(fileRes.isOk());
        REQUIRE(std::filesystem::exists(glbPath));

        std::filesystem::path tmpArtifact = glbPath;
        tmpArtifact += ".tmp";
        REQUIRE_FALSE(std::filesystem::exists(tmpArtifact));

        const std::vector<uint8_t> diskBytes = readBinaryFileBytes(glbPath);
        CgltfDataPtr diskData = parseAndValidateGlb(diskBytes);
        REQUIRE(diskData->lights_count == 3u);
        REQUIRE(diskData->cameras_count >= 1u);
    }
}

TEST_CASE(".raysplitter archive lossless round-trip survives complete source deletion",
          "[io][scene_archive]") {
    TempDirGuard tmp("portable_roundtrip");
    const std::filesystem::path sourcesDir = tmp.dir / "sources";
    std::filesystem::create_directories(sourcesDir);

    const std::filesystem::path objPath = sourcesDir / "test_model.obj";
    const std::filesystem::path hdrPath = sourcesDir / "studio_sky.hdr";
    const std::filesystem::path archivePath = tmp.dir / "project.raysplitter";

    writeMultiMaterialObjFixture(sourcesDir, objPath);
    writeRadianceHdrFixture(hdrPath);

    rs::scene::Scene original;

    // 1. Import external .obj + .mtl + PNG texture from sources/
    const auto importRes = rs::io::importModelIntoScene(objPath, original);
    REQUIRE(importRes.isOk());
    const auto& summary = importRes.value();
    REQUIRE(summary.addedMeshes.size() == 2u);
    REQUIRE(summary.addedObjects.size() == 2u);
    REQUIRE(summary.addedTextures.size() == 1u);

    const rs::core::ObjectId importedObj0Id = summary.addedObjects[0];
    const rs::core::MeshId sharedMeshId = summary.addedMeshes[0];
    const rs::core::TextureId importedAlbedoTexId = summary.addedTextures[0];

    // Duplicate the imported mesh object to verify instanced MeshId sharing across save/load.
    const rs::core::ObjectId instancedObjId = original.duplicateObject(importedObj0Id);
    REQUIRE(instancedObjId.valid());
    if (auto* instObj = original.findObject(instancedObjId)) {
        instObj->name = "Instanced Quad";
        instObj->groupName = "Hero Assembly";
        instObj->transform.position = {3.25f, 0.5f, -1.75f};
        instObj->transform.rotationDeg = {0.0f, 45.0f, 0.0f};
    }

    // 2. Load external Radiance .hdr environment map from sources/
    auto envLoadRes = rs::io::loadEnvironmentMapFromFile(hdrPath);
    REQUIRE(envLoadRes.isOk());
    const rs::core::TextureId envTexId = original.addTexture(std::move(envLoadRes).value());

    // 3. Add a procedural normal texture + rich PBR/Whitted material
    rs::scene::Texture normalChecker = rs::scene::Texture::makeCheckerboard(8u, 8u, 2u);
    normalChecker.name = "Normal Checker";
    normalChecker.colorSpace = rs::scene::TextureColorSpace::Linear;
    const rs::core::TextureId normalTexId = original.addTexture(std::move(normalChecker));

    rs::scene::Material studioMat{};
    studioMat.name = "Aniso Clearcoat Glass";
    studioMat.albedo = {0.78f, 0.52f, 0.34f};
    studioMat.specular = {0.92f, 0.78f, 0.64f};
    studioMat.shininess = 148.0f;
    studioMat.reflectivity = 0.42f;
    studioMat.metallic = 0.55f;
    studioMat.roughness = 0.24f;
    studioMat.anisotropy = 0.65f;
    studioMat.anisotropyRotationDeg = 42.0f;
    studioMat.clearcoat = 0.75f;
    studioMat.clearcoatRoughness = 0.09f;
    studioMat.transmission = 0.35f;
    studioMat.ior = 1.56f;
    studioMat.volumeAttenuationColor = {0.25f, 0.80f, 0.55f};
    studioMat.volumeAttenuationDistance = 2.2f;
    studioMat.emission = {0.85f, 0.35f, 0.10f};
    studioMat.emissiveStrength = 4.25f;
    studioMat.albedoTextureId = importedAlbedoTexId;
    studioMat.normalTextureId = normalTexId;
    studioMat.normalStrength = 0.80f;
    const rs::core::MaterialId studioMatId = original.addMaterial(std::move(studioMat));

    // 4. Add analytic primitives (including hidden & grouped)
    const rs::core::ObjectId sphereId = original.addObject(
        rs::scene::PrimitiveType::Sphere, "Analytic Sphere",
        rs::core::Transform{{1.5f, 0.75f, -2.0f}, {15.0f, 35.0f, 10.0f}, {1.5f, 1.25f, 1.5f}},
        studioMatId);

    const rs::core::ObjectId boxId = original.addObject(
        rs::scene::PrimitiveType::Box, "Hidden Grouped Box",
        rs::core::Transform{{-2.0f, 0.6f, 0.5f}, {0.0f, 28.0f, 0.0f}, {1.2f, 1.2f, 1.2f}},
        studioMatId);
    if (auto* boxObj = original.findObject(boxId)) {
        boxObj->groupName = "Studio Props";
        boxObj->visible = false;
    }

    const rs::core::ObjectId planeId = original.addObject(
        rs::scene::PrimitiveType::Plane, "Studio Floor",
        rs::core::Transform{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {14.0f, 1.0f, 14.0f}},
        studioMatId);

    // 5. Add Point, Directional, and Area lights
    const rs::core::LightId pointId = original.addLight(
        rs::scene::LightType::Point, "Key Point",
        rs::core::Transform{{4.0f, 6.0f, 3.0f}, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}});
    if (auto* l = original.findLight(pointId)) {
        l->color = {1.0f, 0.96f, 0.90f};
        l->intensity = 3.75f;
        l->radius = 0.60f;
    }

    const rs::core::LightId dirId = original.addLight(
        rs::scene::LightType::Directional, "Disabled Fill Sun",
        rs::core::Transform{{-5.0f, 7.0f, -3.0f}, {-35.0f, 10.0f, 25.0f}, {1.0f, 1.0f, 1.0f}});
    if (auto* l = original.findLight(dirId)) {
        l->color = {0.72f, 0.84f, 1.0f};
        l->intensity = 0.95f;
        l->angularRadiusDeg = 5.5f;
        l->enabled = false;
    }

    const rs::core::LightId areaId = original.addLight(
        rs::scene::LightType::Area, "Overhead Softbox",
        rs::core::Transform{{0.5f, 4.75f, 1.25f}, {-25.0f, 20.0f, -5.0f}, {1.0f, 1.0f, 1.0f}});
    if (auto* l = original.findLight(areaId)) {
        l->color = {1.0f, 0.92f, 0.82f};
        l->intensity = 5.5f;
        l->width = 3.5f;
        l->height = 1.75f;
        l->doubleSided = true;
    }

    // 6. Custom Render Camera & name
    original.renderCameraName() = "Hero Beauty Cam";
    auto& cam = original.renderCamera();
    cam.projection = rs::scene::ProjectionType::Perspective;
    cam.position = {6.2f, 4.1f, 8.4f};
    cam.target = {0.4f, 1.2f, -0.3f};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fovYDeg = 38.5f;
    cam.nearPlane = 0.08f;
    cam.farPlane = 420.0f;
    cam.orthoHalfHeight = 6.5f;
    cam.orthoNear = -200.0f;
    cam.orthoFar = 200.0f;

    // 7. Full Path Tracer + Denoise RenderSettings
    auto& rsCfg = original.renderSettings();
    rsCfg.width = 1280u;
    rsCfg.height = 720u;
    rsCfg.samplesPerPixel = 32u;
    rsCfg.maxDepth = 7u;
    rsCfg.backgroundColor = {0.11f, 0.13f, 0.17f};
    rsCfg.samplePattern = rs::scene::SamplePattern::Stratified;
    rsCfg.reconstructionFilter = rs::scene::ReconstructionFilter::BlackmanHarris;
    rsCfg.filterRadius = 1.85f;
    rsCfg.adaptiveSampling = true;
    rsCfg.minAdaptiveSamples = 6u;
    rsCfg.adaptiveThreshold = 0.008f;
    rsCfg.showSampleHeatmap = false;
    rsCfg.enableDof = true;
    rsCfg.aperture = 0.14f;
    rsCfg.focusDistance = 6.25f;
    rsCfg.useSkyGradient = false;
    rsCfg.environmentTextureId = envTexId;
    rsCfg.environmentIntensity = 2.4f;
    rsCfg.environmentRotationDeg = 135.0f;
    rsCfg.ambientStrength = 0.09f;
    rsCfg.enableShadows = true;
    rsCfg.enableReflections = true;
    rsCfg.enableRefractions = true;
    rsCfg.enableFog = true;
    rsCfg.fogDensity = 0.03f;
    rsCfg.fogColor = {0.18f, 0.22f, 0.28f};
    rsCfg.exposure = 1.35f;
    rsCfg.acesToneMap = true;
    rsCfg.threadCount = 4u;
    rsCfg.pathTracerBounces = 12u;
    rsCfg.russianRouletteDepth = 4u;
    rsCfg.fireflyClamp = 6.5f;
    rsCfg.enableNextEventEstimation = true;
    rsCfg.enableHdriImportanceSampling = true;
    rsCfg.enableDenoise = true;
    rsCfg.denoiseStrength = 1.65f;
    rsCfg.denoisePasses = 4u;

    // Save to project.raysplitter
    const auto saveRes = rs::io::saveProjectToFile(original, archivePath);
    REQUIRE(saveRes.isOk());
    REQUIRE(std::filesystem::exists(archivePath));

    std::filesystem::path tmpArtifact = archivePath;
    tmpArtifact += ".tmp";
    REQUIRE_FALSE(std::filesystem::exists(tmpArtifact));

    // DELETE the entire sources/ folder from disk to prove 100% self-contained portability!
    std::error_code rmEc;
    std::filesystem::remove_all(sourcesDir, rmEc);
    REQUIRE_FALSE(rmEc);
    REQUIRE_FALSE(std::filesystem::exists(sourcesDir));

    // Reload via unified loadProjectFromFile
    const auto loadRes = rs::io::loadProjectFromFile(archivePath);
    REQUIRE(loadRes.isOk());
    rs::scene::Scene loaded = std::move(loadRes).value();

    // Verify analytic primitives reloaded as exact analytic types (NOT tessellated Mesh!)
    const auto* loadedSphere = loaded.findObject(sphereId);
    REQUIRE(loadedSphere != nullptr);
    REQUIRE(loadedSphere->primitive == rs::scene::PrimitiveType::Sphere);
    REQUIRE_FALSE(loadedSphere->meshId.valid());
    REQUIRE(loadedSphere->name == "Analytic Sphere");
    REQUIRE(loadedSphere->visible);
    REQUIRE(loadedSphere->materialId == studioMatId);
    requireTransformNear(loadedSphere->transform, original.findObject(sphereId)->transform);

    const auto* loadedBox = loaded.findObject(boxId);
    REQUIRE(loadedBox != nullptr);
    REQUIRE(loadedBox->primitive == rs::scene::PrimitiveType::Box);
    REQUIRE_FALSE(loadedBox->meshId.valid());
    REQUIRE(loadedBox->groupName == "Studio Props");
    REQUIRE_FALSE(loadedBox->visible);
    requireTransformNear(loadedBox->transform, original.findObject(boxId)->transform);

    const auto* loadedPlane = loaded.findObject(planeId);
    REQUIRE(loadedPlane != nullptr);
    REQUIRE(loadedPlane->primitive == rs::scene::PrimitiveType::Plane);
    REQUIRE_FALSE(loadedPlane->meshId.valid());
    requireTransformNear(loadedPlane->transform, original.findObject(planeId)->transform);

    // Verify imported meshes + instanced mesh sharing (and NO proxy meshes leaked into meshes())
    REQUIRE(loaded.meshes().size() == original.meshes().size());

    const auto* loadedMeshObj0 = loaded.findObject(importedObj0Id);
    const auto* loadedInstObj = loaded.findObject(instancedObjId);
    REQUIRE(loadedMeshObj0 != nullptr);
    REQUIRE(loadedInstObj != nullptr);
    REQUIRE(loadedMeshObj0->primitive == rs::scene::PrimitiveType::Mesh);
    REQUIRE(loadedInstObj->primitive == rs::scene::PrimitiveType::Mesh);
    REQUIRE(loadedMeshObj0->meshId == sharedMeshId);
    REQUIRE(loadedInstObj->meshId == sharedMeshId);
    REQUIRE(loadedInstObj->groupName == "Hero Assembly");
    requireTransformNear(loadedInstObj->transform, original.findObject(instancedObjId)->transform);

    const auto origMesh = original.findMesh(sharedMeshId);
    const auto reloadedMesh = loaded.findMesh(sharedMeshId);
    REQUIRE(origMesh != nullptr);
    REQUIRE(reloadedMesh != nullptr);
    REQUIRE(loaded.findMesh(loadedMeshObj0->meshId).get() ==
            loaded.findMesh(loadedInstObj->meshId).get());
    REQUIRE(reloadedMesh->sourcePath.empty());
    REQUIRE(reloadedMesh->vertexCount() == origMesh->vertexCount());
    REQUIRE(reloadedMesh->triangleCount() == origMesh->triangleCount());
    REQUIRE(reloadedMesh->hasTexCoords);
    REQUIRE(reloadedMesh->normals.size() == reloadedMesh->vertexCount());
    REQUIRE_FALSE(reloadedMesh->blas.empty());
    REQUIRE_FALSE(reloadedMesh->blas4.empty());
    REQUIRE_FALSE(reloadedMesh->tri4Blocks.empty());

    const rs::core::Ray localRay{glm::vec3{1.0f, 2.0f, 2.0f}, glm::vec3{0.0f, 0.0f, -1.0f}};
    const rs::scene::MeshHit meshHit = reloadedMesh->intersectLocalClosest(localRay, 1e-4f, 100.0f);
    REQUIRE(meshHit.hit);
    REQUIRE(meshHit.t == Catch::Approx(2.0f).margin(kEps));

    // Verify PBR extensions + Whitted extras + embedded surface textures
    const auto* loadedMat = loaded.findMaterial(studioMatId);
    REQUIRE(loadedMat != nullptr);
    REQUIRE(loadedMat->name == "Aniso Clearcoat Glass");
    requireVec3Near(loadedMat->albedo, {0.78f, 0.52f, 0.34f});
    requireVec3Near(loadedMat->specular, {0.92f, 0.78f, 0.64f});
    REQUIRE(loadedMat->shininess == Catch::Approx(148.0f).margin(kEps));
    REQUIRE(loadedMat->reflectivity == Catch::Approx(0.42f).margin(kEps));
    REQUIRE(loadedMat->metallic == Catch::Approx(0.55f).margin(kEps));
    REQUIRE(loadedMat->roughness == Catch::Approx(0.24f).margin(kEps));
    REQUIRE(loadedMat->anisotropy == Catch::Approx(0.65f).margin(kEps));
    REQUIRE(loadedMat->anisotropyRotationDeg == Catch::Approx(42.0f).margin(kEps));
    REQUIRE(loadedMat->clearcoat == Catch::Approx(0.75f).margin(kEps));
    REQUIRE(loadedMat->clearcoatRoughness == Catch::Approx(0.09f).margin(kEps));
    REQUIRE(loadedMat->transmission == Catch::Approx(0.35f).margin(kEps));
    REQUIRE(loadedMat->ior == Catch::Approx(1.56f).margin(kEps));
    requireVec3Near(loadedMat->volumeAttenuationColor, {0.25f, 0.80f, 0.55f});
    REQUIRE(loadedMat->volumeAttenuationDistance == Catch::Approx(2.2f).margin(kEps));
    requireVec3Near(loadedMat->emission, {0.85f, 0.35f, 0.10f});
    REQUIRE(loadedMat->emissiveStrength == Catch::Approx(4.25f).margin(kEps));
    REQUIRE(loadedMat->normalStrength == Catch::Approx(0.80f).margin(kEps));

    REQUIRE(loadedMat->albedoTextureId.valid());
    const auto reloadedAlbedoTex = loaded.findTexture(loadedMat->albedoTextureId);
    REQUIRE(reloadedAlbedoTex != nullptr);
    REQUIRE(reloadedAlbedoTex->valid());
    REQUIRE(reloadedAlbedoTex->sourcePath.empty());
    REQUIRE(reloadedAlbedoTex->colorSpace == rs::scene::TextureColorSpace::Srgb);
    REQUIRE(reloadedAlbedoTex->width == 4u);
    REQUIRE(reloadedAlbedoTex->height == 4u);
    REQUIRE(reloadedAlbedoTex->rgba8[0] == 255u);
    REQUIRE(reloadedAlbedoTex->rgba8[2] == 0u);
    REQUIRE(reloadedAlbedoTex->rgba8[48] == 0u);
    REQUIRE(reloadedAlbedoTex->rgba8[50] == 255u);

    REQUIRE(loadedMat->normalTextureId.valid());
    const auto reloadedNormalTex = loaded.findTexture(loadedMat->normalTextureId);
    REQUIRE(reloadedNormalTex != nullptr);
    REQUIRE(reloadedNormalTex->valid());
    REQUIRE(reloadedNormalTex->sourcePath.empty());
    REQUIRE(reloadedNormalTex->colorSpace == rs::scene::TextureColorSpace::Linear);
    REQUIRE(reloadedNormalTex->width == 8u);
    REQUIRE(reloadedNormalTex->height == 8u);

    // Verify embedded float32 Radiance .hdr environment map (HDR luminance > 1.0!)
    REQUIRE(loaded.renderSettings().environmentTextureId.valid());
    const auto reloadedEnvTex = loaded.findTexture(loaded.renderSettings().environmentTextureId);
    REQUIRE(reloadedEnvTex != nullptr);
    REQUIRE(reloadedEnvTex->valid());
    REQUIRE(reloadedEnvTex->isHdr());
    REQUIRE(reloadedEnvTex->colorSpace == rs::scene::TextureColorSpace::HdrFloat);
    REQUIRE(reloadedEnvTex->sourcePath.empty());
    REQUIRE(reloadedEnvTex->width == 4u);
    REQUIRE(reloadedEnvTex->height == 2u);
    REQUIRE(reloadedEnvTex->rgbFloat.size() == 24u);
    REQUIRE(reloadedEnvTex->rgbFloat[0] == Catch::Approx(8.0f).margin(kEps));
    REQUIRE(reloadedEnvTex->rgbFloat[1] == Catch::Approx(4.0f).margin(kEps));
    REQUIRE(reloadedEnvTex->rgbFloat[2] == Catch::Approx(2.0f).margin(kEps));
    const float hdrLuminance = 0.2126f * reloadedEnvTex->rgbFloat[0] +
                               0.7152f * reloadedEnvTex->rgbFloat[1] +
                               0.0722f * reloadedEnvTex->rgbFloat[2];
    REQUIRE(hdrLuminance > 1.0f);

    // Verify lights (Point, Directional, Area)
    REQUIRE(loaded.lights().size() == 3u);

    const auto* loadedPoint = loaded.findLight(pointId);
    REQUIRE(loadedPoint != nullptr);
    REQUIRE(loadedPoint->type == rs::scene::LightType::Point);
    REQUIRE(loadedPoint->name == "Key Point");
    REQUIRE(loadedPoint->enabled);
    requireVec3Near(loadedPoint->color, {1.0f, 0.96f, 0.90f});
    REQUIRE(loadedPoint->intensity == Catch::Approx(3.75f).margin(kEps));
    REQUIRE(loadedPoint->radius == Catch::Approx(0.60f).margin(kEps));
    requireTransformNear(loadedPoint->transform, original.findLight(pointId)->transform);

    const auto* loadedDir = loaded.findLight(dirId);
    REQUIRE(loadedDir != nullptr);
    REQUIRE(loadedDir->type == rs::scene::LightType::Directional);
    REQUIRE_FALSE(loadedDir->enabled);
    REQUIRE(loadedDir->angularRadiusDeg == Catch::Approx(5.5f).margin(kEps));
    requireTransformNear(loadedDir->transform, original.findLight(dirId)->transform);

    const auto* loadedArea = loaded.findLight(areaId);
    REQUIRE(loadedArea != nullptr);
    REQUIRE(loadedArea->type == rs::scene::LightType::Area);
    REQUIRE(loadedArea->name == "Overhead Softbox");
    REQUIRE(loadedArea->enabled);
    requireVec3Near(loadedArea->color, {1.0f, 0.92f, 0.82f});
    REQUIRE(loadedArea->intensity == Catch::Approx(5.5f).margin(kEps));
    REQUIRE(loadedArea->width == Catch::Approx(3.5f).margin(kEps));
    REQUIRE(loadedArea->height == Catch::Approx(1.75f).margin(kEps));
    REQUIRE(loadedArea->doubleSided);
    requireTransformNear(loadedArea->transform, original.findLight(areaId)->transform);

    // Verify Render Camera & Name
    REQUIRE(loaded.renderCameraName() == "Hero Beauty Cam");
    REQUIRE(loaded.renderCamera().projection == rs::scene::ProjectionType::Perspective);
    requireVec3Near(loaded.renderCamera().position, cam.position, kStrictEps);
    requireVec3Near(loaded.renderCamera().target, cam.target, kStrictEps);
    requireVec3Near(loaded.renderCamera().up, cam.up, kStrictEps);
    REQUIRE(loaded.renderCamera().fovYDeg == Catch::Approx(38.5f).margin(kStrictEps));
    REQUIRE(loaded.renderCamera().nearPlane == Catch::Approx(0.08f).margin(kStrictEps));
    REQUIRE(loaded.renderCamera().farPlane == Catch::Approx(420.0f).margin(kStrictEps));
    REQUIRE(loaded.renderCamera().orthoHalfHeight == Catch::Approx(6.5f).margin(kStrictEps));

    // Verify all RenderSettings (including Path Tracer & Denoiser controls)
    const auto& loadedCfg = loaded.renderSettings();
    REQUIRE(loadedCfg.width == 1280u);
    REQUIRE(loadedCfg.height == 720u);
    REQUIRE(loadedCfg.samplesPerPixel == 32u);
    REQUIRE(loadedCfg.maxDepth == 7u);
    requireVec3Near(loadedCfg.backgroundColor, rsCfg.backgroundColor, kStrictEps);
    REQUIRE(loadedCfg.samplePattern == rs::scene::SamplePattern::Stratified);
    REQUIRE(loadedCfg.reconstructionFilter == rs::scene::ReconstructionFilter::BlackmanHarris);
    REQUIRE(loadedCfg.filterRadius == Catch::Approx(1.85f).margin(kStrictEps));
    REQUIRE(loadedCfg.adaptiveSampling == true);
    REQUIRE(loadedCfg.minAdaptiveSamples == 6u);
    REQUIRE(loadedCfg.adaptiveThreshold == Catch::Approx(0.008f).margin(kStrictEps));
    REQUIRE(loadedCfg.enableDof == true);
    REQUIRE(loadedCfg.aperture == Catch::Approx(0.14f).margin(kStrictEps));
    REQUIRE(loadedCfg.focusDistance == Catch::Approx(6.25f).margin(kStrictEps));
    REQUIRE(loadedCfg.useSkyGradient == false);
    REQUIRE(loadedCfg.environmentIntensity == Catch::Approx(2.4f).margin(kStrictEps));
    REQUIRE(loadedCfg.environmentRotationDeg == Catch::Approx(135.0f).margin(kStrictEps));
    REQUIRE(loadedCfg.ambientStrength == Catch::Approx(0.09f).margin(kStrictEps));
    REQUIRE(loadedCfg.enableFog == true);
    REQUIRE(loadedCfg.fogDensity == Catch::Approx(0.03f).margin(kStrictEps));
    requireVec3Near(loadedCfg.fogColor, rsCfg.fogColor, kStrictEps);
    REQUIRE(loadedCfg.exposure == Catch::Approx(1.35f).margin(kStrictEps));
    REQUIRE(loadedCfg.acesToneMap == true);
    REQUIRE(loadedCfg.threadCount == 4u);
    REQUIRE(loadedCfg.pathTracerBounces == 12u);
    REQUIRE(loadedCfg.russianRouletteDepth == 4u);
    REQUIRE(loadedCfg.fireflyClamp == Catch::Approx(6.5f).margin(kStrictEps));
    REQUIRE(loadedCfg.enableNextEventEstimation == true);
    REQUIRE(loadedCfg.enableHdriImportanceSampling == true);
    REQUIRE(loadedCfg.enableDenoise == true);
    REQUIRE(loadedCfg.denoiseStrength == Catch::Approx(1.65f).margin(kStrictEps));
    REQUIRE(loadedCfg.denoisePasses == 4u);

    // Verify ID high-water marks synced (no collisions when adding new entities)
    const auto newObjId = loaded.addObject(rs::scene::PrimitiveType::Cone, "Post-Load Cone");
    REQUIRE(newObjId != sphereId);
    REQUIRE(newObjId != boxId);
    REQUIRE(newObjId != planeId);
    REQUIRE(newObjId != instancedObjId);
    REQUIRE(loaded.findObject(newObjId) != nullptr);

    const auto newMatId = loaded.addMaterial(rs::scene::Material{});
    REQUIRE(newMatId != studioMatId);

    const auto newLightId = loaded.addLight(rs::scene::LightType::Point, "Post-Load Light");
    REQUIRE(newLightId != areaId);

    // Verify re-saving a loaded archive works cleanly (second-generation round-trip)
    const std::filesystem::path archivePath2 = tmp.dir / "project_resaved.raysplitter";
    REQUIRE(rs::io::saveProjectToFile(loaded, archivePath2).isOk());
    const auto reload2 = rs::io::loadProjectFromFile(archivePath2);
    REQUIRE(reload2.isOk());
    REQUIRE(reload2.value().objects().size() == loaded.objects().size());
    REQUIRE(reload2.value().lights().size() == loaded.lights().size());
    REQUIRE(reload2.value().renderSettings().environmentTextureId.valid());
}

TEST_CASE("Procedural unencoded HDR and LDR environment maps round-trip in .raysplitter",
          "[io][scene_archive]") {
    TempDirGuard tmp("procedural_env");

    SECTION("Procedural float32 HDR environment encodes Radiance RGBE (width >= 8)") {
        rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();

        // Width = 12 >= 8 specifically tests stb_image uncompressed RGBE detection on wide scans.
        rs::scene::Texture procHdr{};
        procHdr.name = "Procedural Sun Sky";
        procHdr.colorSpace = rs::scene::TextureColorSpace::HdrFloat;
        procHdr.width = 12u;
        procHdr.height = 4u;
        procHdr.rgbFloat.resize(12u * 4u * 3u, 0.0f);
        // Pixel (0, 0): pure black (0, 0, 0)
        // Pixel (1, 0): HDR bright sun (8.0, 4.0, 2.0)
        procHdr.rgbFloat[3u] = 8.0f;
        procHdr.rgbFloat[4u] = 4.0f;
        procHdr.rgbFloat[5u] = 2.0f;
        // Pixel (5, 2): mid-range sky (0.5, 1.0, 2.0)
        const size_t midBase = (2u * 12u + 5u) * 3u;
        procHdr.rgbFloat[midBase + 0u] = 0.5f;
        procHdr.rgbFloat[midBase + 1u] = 1.0f;
        procHdr.rgbFloat[midBase + 2u] = 2.0f;

        scene.renderSettings().environmentTextureId = scene.addTexture(std::move(procHdr));

        const std::filesystem::path archivePath = tmp.dir / "hdr_env.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(scene, archivePath).isOk());

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());

        const auto& loaded = loadedRes.value();
        REQUIRE(loaded.renderSettings().environmentTextureId.valid());
        const auto env = loaded.findTexture(loaded.renderSettings().environmentTextureId);
        REQUIRE(env != nullptr);
        REQUIRE(env->valid());
        REQUIRE(env->isHdr());
        REQUIRE(env->name == "Procedural Sun Sky");
        REQUIRE(env->width == 12u);
        REQUIRE(env->height == 4u);
        REQUIRE(env->rgbFloat[0] == Catch::Approx(0.0f).margin(kEps));
        REQUIRE(env->rgbFloat[3] == Catch::Approx(8.0f).margin(0.05));
        REQUIRE(env->rgbFloat[4] == Catch::Approx(4.0f).margin(0.05));
        REQUIRE(env->rgbFloat[5] == Catch::Approx(2.0f).margin(0.05));
        REQUIRE(env->rgbFloat[midBase + 0u] == Catch::Approx(0.5f).margin(0.02));
        REQUIRE(env->rgbFloat[midBase + 1u] == Catch::Approx(1.0f).margin(0.02));
        REQUIRE(env->rgbFloat[midBase + 2u] == Catch::Approx(2.0f).margin(0.02));
    }

    SECTION("Procedural LDR RGBA8 environment encodes PNG in memory") {
        rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
        rs::scene::Texture procLdr = rs::scene::Texture::makeCheckerboard(8u, 8u, 2u);
        procLdr.name = "Procedural Checker Sky";
        const std::vector<uint8_t> expectedRgba = procLdr.rgba8;

        scene.renderSettings().environmentTextureId = scene.addTexture(std::move(procLdr));

        const std::filesystem::path archivePath = tmp.dir / "ldr_env.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(scene, archivePath).isOk());

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());

        const auto& loaded = loadedRes.value();
        const auto env = loaded.findTexture(loaded.renderSettings().environmentTextureId);
        REQUIRE(env != nullptr);
        REQUIRE(env->valid());
        REQUIRE_FALSE(env->isHdr());
        REQUIRE(env->name == "Procedural Checker Sky");
        REQUIRE(env->width == 8u);
        REQUIRE(env->height == 8u);
        REQUIRE(env->rgba8 == expectedRgba);
    }
}

TEST_CASE("hasRaySplitterArchiveExtension and unified project dispatch work across formats",
          "[io][scene_archive]") {
    REQUIRE(rs::io::hasRaySplitterArchiveExtension("studio.raysplitter"));
    REQUIRE(rs::io::hasRaySplitterArchiveExtension("STUDIO.RAYSPLITTER"));
    REQUIRE(rs::io::hasRaySplitterArchiveExtension("/tmp/my.scene.RaySplitter"));
    REQUIRE_FALSE(rs::io::hasRaySplitterArchiveExtension("studio.scene.json"));
    REQUIRE_FALSE(rs::io::hasRaySplitterArchiveExtension("model.glb"));
    REQUIRE_FALSE(rs::io::hasRaySplitterArchiveExtension("no_extension"));
    REQUIRE_FALSE(rs::io::hasRaySplitterArchiveExtension(""));

    TempDirGuard tmp("dispatch");
    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();

    // Legacy .scene.json dispatch
    const std::filesystem::path jsonPath = tmp.dir / "legacy.scene.json";
    REQUIRE(rs::io::saveProjectToFile(scene, jsonPath).isOk());
    const auto loadedJson = rs::io::loadProjectFromFile(jsonPath);
    REQUIRE(loadedJson.isOk());
    REQUIRE(loadedJson.value().objects().size() == scene.objects().size());

    // Atomic overwrite on .raysplitter
    const std::filesystem::path archivePath = tmp.dir / "atomic.raysplitter";
    REQUIRE(rs::io::saveProjectToFile(scene, archivePath).isOk());
    scene.renderSettings().samplesPerPixel = 64u;
    REQUIRE(rs::io::saveProjectToFile(scene, archivePath).isOk());

    std::filesystem::path tmpArtifact = archivePath;
    tmpArtifact += ".tmp";
    std::filesystem::path bakArtifact = archivePath;
    bakArtifact += ".raysplitter.bak";
    REQUIRE_FALSE(std::filesystem::exists(tmpArtifact));
    REQUIRE_FALSE(std::filesystem::exists(bakArtifact));

    const auto loadedArchive = rs::io::loadProjectFromFile(archivePath);
    REQUIRE(loadedArchive.isOk());
    REQUIRE(loadedArchive.value().renderSettings().samplesPerPixel == 64u);
}

TEST_CASE("Corrupt and missing .raysplitter archives are rejected cleanly", "[io][scene_archive]") {
    TempDirGuard tmp("corrupt_archives");

    SECTION("Missing archive file") {
        const auto res = rs::io::loadSceneArchiveFromFile(tmp.dir / "does_not_exist.raysplitter");
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("Empty path and directory path") {
        REQUIRE(rs::io::loadSceneArchiveFromFile({}).isErr());
        REQUIRE(rs::io::loadSceneArchiveFromFile(tmp.dir).isErr());
        REQUIRE(rs::io::saveSceneArchiveToFile(rs::scene::Scene{}, {}).isErr());
        REQUIRE(rs::io::saveSceneArchiveToFile(rs::scene::Scene{}, tmp.dir).isErr());
    }

    SECTION("Empty 0-byte file") {
        const std::filesystem::path emptyPath = tmp.dir / "empty.raysplitter";
        writeBinaryFile(emptyPath, nullptr, 0u);
        const auto res = rs::io::loadSceneArchiveFromFile(emptyPath);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("Non-ZIP garbage bytes") {
        const std::filesystem::path garbagePath = tmp.dir / "garbage.raysplitter";
        const std::array<uint8_t, 16> garbage = {
            0xDEu, 0xADu, 0xBEu, 0xEFu, 0x01u, 0x02u, 0x03u, 0x04u,
            0x11u, 0x22u, 0x33u, 0x44u, 0x55u, 0x66u, 0x77u, 0x88u,
        };
        writeBinaryFile(garbagePath, garbage.data(), garbage.size());
        const auto res = rs::io::loadSceneArchiveFromFile(garbagePath);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("ZIP missing studio.json") {
        const std::filesystem::path zipPath = tmp.dir / "missing_studio.raysplitter";
        writeZipWithEntries(zipPath, {{"scene.glb", "dummy_glb_payload"}});
        const auto res = rs::io::loadSceneArchiveFromFile(zipPath);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("ZIP missing scene.glb") {
        const std::filesystem::path zipPath = tmp.dir / "missing_glb.raysplitter";
        writeZipWithEntries(zipPath, {{"studio.json", R"({"archiveVersion": 1})"}});
        const auto res = rs::io::loadSceneArchiveFromFile(zipPath);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("ZIP with unsupported archiveVersion in studio.json") {
        const std::filesystem::path zipPath = tmp.dir / "bad_version.raysplitter";
        writeZipWithEntries(zipPath, {
                                         {"studio.json", R"({"archiveVersion": 99})"},
                                         {"scene.glb", "dummy_glb_payload"},
                                     });
        const auto res = rs::io::loadSceneArchiveFromFile(zipPath);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }

    SECTION("ZIP with corrupt scene.glb bytes") {
        const std::filesystem::path zipPath = tmp.dir / "corrupt_glb.raysplitter";
        writeZipWithEntries(zipPath, {
                                         {"studio.json", R"({"archiveVersion": 1})"},
                                         {"scene.glb", "not a valid glTF binary chunk"},
                                     });
        const auto res = rs::io::loadSceneArchiveFromFile(zipPath);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }
}
