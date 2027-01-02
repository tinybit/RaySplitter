#include "core/math.hpp"
#include "io/gltf_export.hpp"
#include "io/image_io.hpp"
#include "io/mesh_import.hpp"
#include "io/scene_archive.hpp"
#include "io/texture_io.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <glm/glm.hpp>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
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

    // 7. Full Modular Whitted (including Distributed 1984) + Path Tracer RenderSettings
    auto& rsCfg = original.renderSettings();
    rsCfg.width = 1280u;
    rsCfg.height = 720u;
    rsCfg.backgroundColor = {0.11f, 0.13f, 0.17f};
    rsCfg.enableDof = true;
    rsCfg.aperture = 0.14f;
    rsCfg.focusDistance = 6.25f;
    rsCfg.useSkyGradient = false;
    rsCfg.environmentTextureId = envTexId;
    rsCfg.environmentIntensity = 2.4f;
    rsCfg.environmentRotationDeg = 135.0f;
    rsCfg.enableFog = true;
    rsCfg.fogDensity = 0.03f;
    rsCfg.fogColor = {0.18f, 0.22f, 0.28f};
    rsCfg.exposure = 1.35f;
    rsCfg.acesToneMap = true;
    rsCfg.threadCount = 4u;

    rsCfg.whitted.samplesPerPixel = 32u;
    rsCfg.whitted.maxDepth = 7u;
    rsCfg.whitted.samplePattern = rs::scene::SamplePattern::Stratified;
    rsCfg.whitted.reconstructionFilter = rs::scene::ReconstructionFilter::BlackmanHarris;
    rsCfg.whitted.filterRadius = 1.85f;
    rsCfg.whitted.adaptiveSampling = true;
    rsCfg.whitted.minAdaptiveSamples = 6u;
    rsCfg.whitted.adaptiveThreshold = 0.008f;
    rsCfg.whitted.showSampleHeatmap = false;
    rsCfg.whitted.ambientStrength = 0.09f;
    rsCfg.whitted.enableShadows = true;
    rsCfg.whitted.enableReflections = true;
    rsCfg.whitted.enableRefractions = true;
    rsCfg.whitted.enableSoftShadows = false;
    rsCfg.whitted.enableGlossyReflRefr = true;
    rsCfg.whitted.enableAmbientOcclusion = true;
    rsCfg.whitted.aoRadius = 3.25f;
    rsCfg.whitted.aoStrength = 0.72f;
    rsCfg.whitted.aoSamples = 6u;
    rsCfg.whitted.enableVolumetricFog = true;
    rsCfg.whitted.fogAnisotropy = -0.25f;
    rsCfg.whitted.fogScatterStrength = 1.8f;
    rsCfg.whitted.fogSteps = 48u;

    rsCfg.pathTracer.samplesPerPixel = 128u;
    rsCfg.pathTracer.samplePattern = rs::scene::SamplePattern::R2QuasiRandom;
    rsCfg.pathTracer.maxBounces = 12u;
    rsCfg.pathTracer.russianRouletteDepth = 4u;
    rsCfg.pathTracer.fireflyClamp = 6.5f;
    rsCfg.pathTracer.enableShadows = false;
    rsCfg.pathTracer.enableReflections = true;
    rsCfg.pathTracer.enableRefractions = false;
    rsCfg.pathTracer.enableNextEventEstimation = true;
    rsCfg.pathTracer.enableHdriImportanceSampling = true;
    rsCfg.pathTracer.enableDenoise = true;
    rsCfg.pathTracer.denoiseStrength = 1.65f;
    rsCfg.pathTracer.denoisePasses = 4u;
    rsCfg.pathTracer.enableVolumetricFog = true;
    rsCfg.pathTracer.volumeScatterAlbedo = {0.72f, 0.81f, 0.94f};
    rsCfg.pathTracer.volumeAnisotropy = 0.42f;
    rsCfg.pathTracer.volumeHeightFalloff = 0.85f;
    rsCfg.pathTracer.volumeBaseHeight = -2.5f;
    rsCfg.pathTracer.volumeNoiseStrength = 0.65f;
    rsCfg.pathTracer.volumeNoiseScale = 1.75f;
    rsCfg.pathTracer.maxVolumeBounces = 7u;
    rsCfg.pathTracer.enableCaustics = true;
    rsCfg.pathTracer.causticPhotonCount = 250000u;
    rsCfg.pathTracer.causticGatherRadius = 0.12f;
    rsCfg.pathTracer.causticIntensity = 1.35f;
    rsCfg.pathTracer.enableRestirDi = true;
    rsCfg.pathTracer.restirCandidates = 32u;
    rsCfg.pathTracer.restirSpatialPasses = 2u;
    rsCfg.pathTracer.enablePathGuiding = true;
    rsCfg.pathTracer.guidingProbability = 0.65f;
    rsCfg.pathTracer.guidingTrainingSpp = 8u;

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

    // Verify all RenderSettings (shared, Distributed Whitted, and Path Tracer controls)
    const auto& loadedCfg = loaded.renderSettings();
    REQUIRE(loadedCfg.width == 1280u);
    REQUIRE(loadedCfg.height == 720u);
    requireVec3Near(loadedCfg.backgroundColor, rsCfg.backgroundColor, kStrictEps);
    REQUIRE(loadedCfg.enableDof == true);
    REQUIRE(loadedCfg.aperture == Catch::Approx(0.14f).margin(kStrictEps));
    REQUIRE(loadedCfg.focusDistance == Catch::Approx(6.25f).margin(kStrictEps));
    REQUIRE(loadedCfg.useSkyGradient == false);
    REQUIRE(loadedCfg.environmentIntensity == Catch::Approx(2.4f).margin(kStrictEps));
    REQUIRE(loadedCfg.environmentRotationDeg == Catch::Approx(135.0f).margin(kStrictEps));
    REQUIRE(loadedCfg.enableFog == true);
    REQUIRE(loadedCfg.fogDensity == Catch::Approx(0.03f).margin(kStrictEps));
    requireVec3Near(loadedCfg.fogColor, rsCfg.fogColor, kStrictEps);
    REQUIRE(loadedCfg.exposure == Catch::Approx(1.35f).margin(kStrictEps));
    REQUIRE(loadedCfg.acesToneMap == true);
    REQUIRE(loadedCfg.threadCount == 4u);

    REQUIRE(loadedCfg.whitted.samplesPerPixel == 32u);
    REQUIRE(loadedCfg.whitted.maxDepth == 7u);
    REQUIRE(loadedCfg.whitted.samplePattern == rs::scene::SamplePattern::Stratified);
    REQUIRE(loadedCfg.whitted.reconstructionFilter ==
            rs::scene::ReconstructionFilter::BlackmanHarris);
    REQUIRE(loadedCfg.whitted.filterRadius == Catch::Approx(1.85f).margin(kStrictEps));
    REQUIRE(loadedCfg.whitted.adaptiveSampling == true);
    REQUIRE(loadedCfg.whitted.minAdaptiveSamples == 6u);
    REQUIRE(loadedCfg.whitted.adaptiveThreshold == Catch::Approx(0.008f).margin(kStrictEps));
    REQUIRE(loadedCfg.whitted.showSampleHeatmap == false);
    REQUIRE(loadedCfg.whitted.ambientStrength == Catch::Approx(0.09f).margin(kStrictEps));
    REQUIRE(loadedCfg.whitted.enableShadows == true);
    REQUIRE(loadedCfg.whitted.enableReflections == true);
    REQUIRE(loadedCfg.whitted.enableRefractions == true);
    REQUIRE(loadedCfg.whitted.enableSoftShadows == false);
    REQUIRE(loadedCfg.whitted.enableGlossyReflRefr == true);
    REQUIRE(loadedCfg.whitted.enableAmbientOcclusion == true);
    REQUIRE(loadedCfg.whitted.aoRadius == Catch::Approx(3.25f).margin(kStrictEps));
    REQUIRE(loadedCfg.whitted.aoStrength == Catch::Approx(0.72f).margin(kStrictEps));
    REQUIRE(loadedCfg.whitted.aoSamples == 6u);
    REQUIRE(loadedCfg.whitted.enableVolumetricFog == true);
    REQUIRE(loadedCfg.whitted.fogAnisotropy == Catch::Approx(-0.25f).margin(kStrictEps));
    REQUIRE(loadedCfg.whitted.fogScatterStrength == Catch::Approx(1.8f).margin(kStrictEps));
    REQUIRE(loadedCfg.whitted.fogSteps == 48u);

    REQUIRE(loadedCfg.pathTracer.samplesPerPixel == 128u);
    REQUIRE(loadedCfg.pathTracer.samplePattern == rs::scene::SamplePattern::R2QuasiRandom);
    REQUIRE(loadedCfg.pathTracer.maxBounces == 12u);
    REQUIRE(loadedCfg.pathTracer.russianRouletteDepth == 4u);
    REQUIRE(loadedCfg.pathTracer.fireflyClamp == Catch::Approx(6.5f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.enableShadows == false);
    REQUIRE(loadedCfg.pathTracer.enableReflections == true);
    REQUIRE(loadedCfg.pathTracer.enableRefractions == false);
    REQUIRE(loadedCfg.pathTracer.enableNextEventEstimation == true);
    REQUIRE(loadedCfg.pathTracer.enableHdriImportanceSampling == true);
    REQUIRE(loadedCfg.pathTracer.enableDenoise == true);
    REQUIRE(loadedCfg.pathTracer.denoiseStrength == Catch::Approx(1.65f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.denoisePasses == 4u);
    REQUIRE(loadedCfg.pathTracer.enableVolumetricFog == true);
    REQUIRE(loadedCfg.pathTracer.volumeScatterAlbedo.x == Catch::Approx(0.72f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.volumeScatterAlbedo.y == Catch::Approx(0.81f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.volumeScatterAlbedo.z == Catch::Approx(0.94f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.volumeAnisotropy == Catch::Approx(0.42f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.volumeHeightFalloff == Catch::Approx(0.85f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.volumeBaseHeight == Catch::Approx(-2.5f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.volumeNoiseStrength == Catch::Approx(0.65f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.volumeNoiseScale == Catch::Approx(1.75f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.maxVolumeBounces == 7u);
    REQUIRE(loadedCfg.pathTracer.enableCaustics == true);
    REQUIRE(loadedCfg.pathTracer.causticPhotonCount == 250000u);
    REQUIRE(loadedCfg.pathTracer.causticGatherRadius == Catch::Approx(0.12f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.causticIntensity == Catch::Approx(1.35f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.enableRestirDi == true);
    REQUIRE(loadedCfg.pathTracer.restirCandidates == 32u);
    REQUIRE(loadedCfg.pathTracer.restirSpatialPasses == 2u);
    REQUIRE(loadedCfg.pathTracer.enablePathGuiding == true);
    REQUIRE(loadedCfg.pathTracer.guidingProbability == Catch::Approx(0.65f).margin(kStrictEps));
    REQUIRE(loadedCfg.pathTracer.guidingTrainingSpp == 8u);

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
    scene.renderSettings().whitted.samplesPerPixel = 64u;
    scene.renderSettings().pathTracer.samplesPerPixel = 192u;
    REQUIRE(rs::io::saveProjectToFile(scene, archivePath).isOk());

    std::filesystem::path tmpArtifact = archivePath;
    tmpArtifact += ".tmp";
    std::filesystem::path bakArtifact = archivePath;
    bakArtifact += ".raysplitter.bak";
    REQUIRE_FALSE(std::filesystem::exists(tmpArtifact));
    REQUIRE_FALSE(std::filesystem::exists(bakArtifact));

    const auto loadedArchive = rs::io::loadProjectFromFile(archivePath);
    REQUIRE(loadedArchive.isOk());
    REQUIRE(loadedArchive.value().renderSettings().whitted.samplesPerPixel == 64u);
    REQUIRE(loadedArchive.value().renderSettings().pathTracer.samplesPerPixel == 192u);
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

TEST_CASE("Audit Wave 2: glTF export & .raysplitter fidelity, escaping, ZIP64/bounds safety, and "
          "standalone glTF interop",
          "[io][archive][gltf][audit]") {
    TempDirGuard tmp("audit_wave2");

    const auto makeMinimalGlbFromJson = [](std::string jsonText) -> std::vector<uint8_t> {
        while ((jsonText.size() % 4u) != 0u) {
            jsonText.push_back(' ');
        }
        const uint32_t jsonLen = static_cast<uint32_t>(jsonText.size());
        const uint32_t totalLen = 12u + 8u + jsonLen;
        std::vector<uint8_t> glb;
        glb.reserve(totalLen);
        const auto pushU32 = [&](uint32_t v) {
            glb.push_back(static_cast<uint8_t>(v & 0xFFu));
            glb.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
            glb.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
            glb.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
        };
        pushU32(0x46546C67u); // "glTF"
        pushU32(2u);          // version 2
        pushU32(totalLen);
        pushU32(jsonLen);
        pushU32(0x4E4F534Au); // "JSON"
        glb.insert(glb.end(), jsonText.begin(), jsonText.end());
        return glb;
    };

    const auto writeZipBinaryEntries =
        [](const std::filesystem::path& zipPath,
           const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries,
           mz_uint level = static_cast<mz_uint>(MZ_DEFAULT_LEVEL)) {
            struct ZipCleanup {
                mz_zip_archive zip{};
                bool active = false;
                ZipCleanup() noexcept { mz_zip_zero_struct(&zip); }
                ~ZipCleanup() noexcept {
                    if (active) {
                        (void)mz_zip_writer_end(&zip);
                    }
                }
            } writer;

            REQUIRE(mz_zip_writer_init_heap(&writer.zip, 0u, 4096u) != MZ_FALSE);
            writer.active = true;
            for (const auto& entry : entries) {
                REQUIRE(mz_zip_writer_add_mem(&writer.zip, entry.first.c_str(), entry.second.data(),
                                              entry.second.size(), level) != MZ_FALSE);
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
        };

    SECTION("C2-003: Non-UTF-8 names never throw during GLB export or .raysplitter save/load") {
        rs::scene::Scene scene;

        rs::scene::Texture tex = rs::scene::Texture::makeCheckerboard(4u, 4u, 2u);
        tex.name = std::string("Tex\xFF\xFE\xED\xA0\x80");
        const auto texId = scene.addTexture(std::move(tex));

        rs::scene::Material mat{};
        mat.name = std::string("Mat\x80\x81\xFF");
        mat.albedoTextureId = texId;
        const auto matId = scene.addMaterial(std::move(mat));

        const auto objId =
            scene.addObject(rs::scene::PrimitiveType::Box, std::string("Obj\xC0\xAF\xFF"),
                            rs::core::Transform{}, matId);
        if (auto* obj = scene.findObject(objId)) {
            obj->groupName = std::string("Grp\xF0\x28\x8C\xBC");
        }

        scene.addLight(rs::scene::LightType::Point, std::string("Lgt\xFE\xFF"));
        scene.renderCameraName() = std::string("Cam\xFF");

        const auto glbRes = rs::io::serializeSceneToGlb(scene);
        REQUIRE(glbRes.isOk());
        (void)parseAndValidateGlb(glbRes.value().glbBytes);

        const std::filesystem::path archivePath = tmp.dir / "non_utf8.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(scene, archivePath).isOk());

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());
        REQUIRE(loadedRes.value().objects().size() == 1u);
        REQUIRE(loadedRes.value().lights().size() == 1u);
    }

    SECTION(
        "C2-004: Dangling and empty meshId objects round-trip cleanly while corrupt meshes fail") {
        rs::scene::Scene scene;
        rs::scene::TriangleMesh ico = rs::scene::TriangleMesh::makeIcosphere(1u);
        ico.name = "Valid Ico";
        const auto validMeshId = scene.addMesh(std::move(ico));

        const auto validObjId = scene.addMeshObject(validMeshId, "Valid Mesh Obj");
        const auto danglingObjId =
            scene.addMeshObject(rs::core::MeshId{9999u}, "Dangling Mesh Obj");
        const auto emptyMeshObjId = scene.addMeshObject(rs::core::MeshId{}, "Empty MeshId Obj");

        const std::filesystem::path archivePath = tmp.dir / "dangling_mesh.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(scene, archivePath).isOk());

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());
        const auto& loaded = loadedRes.value();

        const auto* loadedValid = loaded.findObject(validObjId);
        const auto* loadedDangling = loaded.findObject(danglingObjId);
        const auto* loadedEmpty = loaded.findObject(emptyMeshObjId);
        REQUIRE(loadedValid != nullptr);
        REQUIRE(loadedDangling != nullptr);
        REQUIRE(loadedEmpty != nullptr);

        REQUIRE(loadedValid->primitive == rs::scene::PrimitiveType::Mesh);
        REQUIRE(loadedValid->meshId == validMeshId);
        REQUIRE(loaded.findMesh(loadedValid->meshId) != nullptr);

        REQUIRE(loadedDangling->primitive == rs::scene::PrimitiveType::Mesh);
        REQUIRE_FALSE(loadedDangling->meshId.valid());
        REQUIRE(loadedEmpty->primitive == rs::scene::PrimitiveType::Mesh);
        REQUIRE_FALSE(loadedEmpty->meshId.valid());

        // Second-generation save/load stays clean.
        const std::filesystem::path archivePath2 = tmp.dir / "dangling_mesh_gen2.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(loaded, archivePath2).isOk());
        REQUIRE(rs::io::loadSceneArchiveFromFile(archivePath2).isOk());

        // Valid mesh entries (hasMeshGeometry omitted / true) pointing to a meshless node must
        // STILL fail cleanly with an error.
        const std::vector<uint8_t> meshlessGlb = makeMinimalGlbFromJson(
            R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"NoMesh"}]})");
        const std::string badStudio =
            R"({"archiveVersion":1,"objects":[{"gltfNodeIndex":0,"id":1,"primitive":"mesh","meshId":1}],"lights":[]})";
        const std::filesystem::path badPath = tmp.dir / "corrupt_meshless.raysplitter";
        writeZipBinaryEntries(
            badPath, {{"scene.glb", meshlessGlb},
                      {"studio.json", std::vector<uint8_t>(badStudio.begin(), badStudio.end())}});
        const auto badRes = rs::io::loadSceneArchiveFromFile(badPath);
        REQUIRE(badRes.isErr());
    }

    SECTION("C2-005: Quotes and backslashes in names survive double round-trip verbatim") {
        const std::string kObjName = R"(Hero "Quoted" \Path\To\Obj)";
        const std::string kGroupName = R"(Group "A" \B)";
        const std::string kMatName = R"(Mat "Gold" \\Rough\1)";
        const std::string kMeshName = R"(Mesh "Ico" \Sub\0)";
        const std::string kLightName = R"(Light "Key" \Rig)";
        const std::string kCamName = R"(Cam "Hero" \Shot1)";
        const std::string kTexName = R"(Tex "Albedo" \Map.png)";

        rs::scene::Scene original;

        rs::scene::Texture tex = rs::scene::Texture::makeCheckerboard(4u, 4u, 2u);
        tex.name = kTexName;
        const auto texId = original.addTexture(std::move(tex));

        rs::scene::Material mat{};
        mat.name = kMatName;
        mat.albedoTextureId = texId;
        const auto matId = original.addMaterial(std::move(mat));

        rs::scene::TriangleMesh mesh = rs::scene::TriangleMesh::makeIcosphere(1u);
        mesh.name = kMeshName;
        const auto meshId = original.addMesh(std::move(mesh));

        const auto objId = original.addMeshObject(meshId, kObjName, rs::core::Transform{}, matId);
        if (auto* obj = original.findObject(objId)) {
            obj->groupName = kGroupName;
        }
        const auto lightId = original.addLight(rs::scene::LightType::Point, kLightName);
        original.renderCameraName() = kCamName;

        const std::filesystem::path p1 = tmp.dir / "escape_rt1.raysplitter";
        const std::filesystem::path p2 = tmp.dir / "escape_rt2.raysplitter";

        REQUIRE(rs::io::saveSceneArchiveToFile(original, p1).isOk());
        const auto load1 = rs::io::loadSceneArchiveFromFile(p1);
        REQUIRE(load1.isOk());

        REQUIRE(rs::io::saveSceneArchiveToFile(load1.value(), p2).isOk());
        const auto load2 = rs::io::loadSceneArchiveFromFile(p2);
        REQUIRE(load2.isOk());

        for (const rs::scene::Scene* s : {&load1.value(), &load2.value()}) {
            REQUIRE(s->findObject(objId) != nullptr);
            REQUIRE(s->findObject(objId)->name == kObjName);
            REQUIRE(s->findObject(objId)->groupName == kGroupName);
            REQUIRE(s->findMaterial(matId) != nullptr);
            REQUIRE(s->findMaterial(matId)->name == kMatName);
            REQUIRE(s->findMesh(meshId) != nullptr);
            REQUIRE(s->findMesh(meshId)->name == kMeshName);
            REQUIRE(s->findLight(lightId) != nullptr);
            REQUIRE(s->findLight(lightId)->name == kLightName);
            REQUIRE(s->renderCameraName() == kCamName);
            REQUIRE(s->findTexture(texId) != nullptr);
            REQUIRE(s->findTexture(texId)->name == kTexName);
        }
    }

    SECTION("C2-001 & C2-007(a): GLB bounds pre-validation and malformed ZIP header rejection") {
        // C2-001: Unsupported required extension (Draco) rejected by validateGltfDataBounds().
        const std::vector<uint8_t> dracoGlb = makeMinimalGlbFromJson(
            R"({"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"],"scene":0,"scenes":[{}]})");
        const std::string emptyStudio = R"({"archiveVersion":1,"objects":[],"lights":[]})";
        const std::filesystem::path dracoPath = tmp.dir / "draco_rejected.raysplitter";
        writeZipBinaryEntries(
            dracoPath,
            {{"scene.glb", dracoGlb},
             {"studio.json", std::vector<uint8_t>(emptyStudio.begin(), emptyStudio.end())}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(dracoPath).isErr());

        // C2-007(a) / C2-020: Forge central-directory compressed size == 0 for a stored non-empty
        // entry and verify extractZipEntry rejects it before extraction.
        const std::vector<uint8_t> minimalGlb =
            makeMinimalGlbFromJson(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{}]})");
        const std::filesystem::path forgedZipPath = tmp.dir / "forged_zip64.raysplitter";
        writeZipBinaryEntries(
            forgedZipPath,
            {{"scene.glb", minimalGlb},
             {"studio.json", std::vector<uint8_t>(emptyStudio.begin(), emptyStudio.end())}},
            static_cast<mz_uint>(MZ_NO_COMPRESSION));

        std::vector<uint8_t> zipBytes = readBinaryFileBytes(forgedZipPath);
        // Locate Central Directory File Header signature (0x02014B50) for "studio.json" and zero
        // its compressed size field (offset +20, 4 bytes LE) while keeping uncompressed size > 0.
        bool patched = false;
        for (size_t i = 0; i + 46u + 11u <= zipBytes.size(); ++i) {
            if (zipBytes[i] == 0x50u && zipBytes[i + 1u] == 0x4Bu && zipBytes[i + 2u] == 0x01u &&
                zipBytes[i + 3u] == 0x02u) {
                const uint16_t nameLen = static_cast<uint16_t>(zipBytes[i + 28u]) |
                                         (static_cast<uint16_t>(zipBytes[i + 29u]) << 8u);
                if (nameLen == 11u &&
                    std::memcmp(zipBytes.data() + i + 46u, "studio.json", 11u) == 0) {
                    zipBytes[i + 20u] = 0u;
                    zipBytes[i + 21u] = 0u;
                    zipBytes[i + 22u] = 0u;
                    zipBytes[i + 23u] = 0u;
                    patched = true;
                    break;
                }
            }
        }
        REQUIRE(patched);
        writeBinaryFile(forgedZipPath, zipBytes.data(), zipBytes.size());
        REQUIRE(rs::io::loadSceneArchiveFromFile(forgedZipPath).isErr());
    }

    SECTION("C2-009, C2-024, C2-033: Reject UINT64_MAX IDs, missing objects/lights, cap threads") {
        const std::vector<uint8_t> minimalGlb = makeMinimalGlbFromJson(
            R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"N0"}],"materials":[{"name":"M0"}]})");

        // C2-009: UINT64_MAX on object id rejected.
        {
            const std::string json =
                R"({"archiveVersion":1,"objects":[{"gltfNodeIndex":0,"id":18446744073709551615,"primitive":"sphere"}],"lights":[]})";
            const std::filesystem::path p = tmp.dir / "u64max_obj.raysplitter";
            writeZipBinaryEntries(
                p, {{"scene.glb", minimalGlb},
                    {"studio.json", std::vector<uint8_t>(json.begin(), json.end())}});
            REQUIRE(rs::io::loadSceneArchiveFromFile(p).isErr());
        }

        // C2-009: UINT64_MAX on material id rejected.
        {
            const std::string json =
                R"({"archiveVersion":1,"materials":[{"gltfMaterialIndex":0,"id":18446744073709551615}],"objects":[],"lights":[]})";
            const std::filesystem::path p = tmp.dir / "u64max_mat.raysplitter";
            writeZipBinaryEntries(
                p, {{"scene.glb", minimalGlb},
                    {"studio.json", std::vector<uint8_t>(json.begin(), json.end())}});
            REQUIRE(rs::io::loadSceneArchiveFromFile(p).isErr());
        }

        // C2-033: Missing 'objects' array rejected.
        {
            const std::string json = R"({"archiveVersion":1,"lights":[]})";
            const std::filesystem::path p = tmp.dir / "missing_objects.raysplitter";
            writeZipBinaryEntries(
                p, {{"scene.glb", minimalGlb},
                    {"studio.json", std::vector<uint8_t>(json.begin(), json.end())}});
            REQUIRE(rs::io::loadSceneArchiveFromFile(p).isErr());
        }

        // C2-033: Missing 'lights' array rejected.
        {
            const std::string json = R"({"archiveVersion":1,"objects":[]})";
            const std::filesystem::path p = tmp.dir / "missing_lights.raysplitter";
            writeZipBinaryEntries(
                p, {{"scene.glb", minimalGlb},
                    {"studio.json", std::vector<uint8_t>(json.begin(), json.end())}});
            REQUIRE(rs::io::loadSceneArchiveFromFile(p).isErr());
        }

        // C2-024: threadCount capped <= 256.
        {
            const std::string json =
                R"({"archiveVersion":1,"renderSettings":{"threadCount":99999},"objects":[],"lights":[]})";
            const std::filesystem::path p = tmp.dir / "cap_threads.raysplitter";
            writeZipBinaryEntries(
                p, {{"scene.glb", minimalGlb},
                    {"studio.json", std::vector<uint8_t>(json.begin(), json.end())}});
            const auto loadedRes = rs::io::loadSceneArchiveFromFile(p);
            REQUIRE(loadedRes.isOk());
            REQUIRE(loadedRes.value().renderSettings().threadCount == 256u);
        }

        // Legacy flat studio.json renderSettings backward compatibility & nested overrides.
        {
            const std::string legacyFlat = R"({
                "archiveVersion": 1,
                "renderSettings": {
                    "samplesPerPixel": 20,
                    "maxDepth": 6,
                    "samplePattern": "stratified",
                    "enableShadows": false,
                    "enableAmbientOcclusion": true,
                    "aoRadius": 2.75,
                    "pathTracerBounces": 11,
                    "enableDenoise": true,
                    "denoiseStrength": 1.8,
                    "denoisePasses": 4
                },
                "objects": [],
                "lights": []
            })";
            const std::filesystem::path p = tmp.dir / "legacy_flat_studio.raysplitter";
            writeZipBinaryEntries(
                p, {{"scene.glb", minimalGlb},
                    {"studio.json", std::vector<uint8_t>(legacyFlat.begin(), legacyFlat.end())}});
            const auto loadedRes = rs::io::loadSceneArchiveFromFile(p);
            REQUIRE(loadedRes.isOk());
            const auto& rs = loadedRes.value().renderSettings();
            REQUIRE(rs.whitted.samplesPerPixel == 20u);
            REQUIRE(rs.pathTracer.samplesPerPixel == 20u);
            REQUIRE(rs.whitted.maxDepth == 6u);
            REQUIRE(rs.whitted.samplePattern == rs::scene::SamplePattern::Stratified);
            REQUIRE(rs.pathTracer.samplePattern == rs::scene::SamplePattern::Stratified);
            REQUIRE(rs.whitted.enableShadows == false);
            REQUIRE(rs.pathTracer.enableShadows == false);
            REQUIRE(rs.whitted.enableAmbientOcclusion == true);
            REQUIRE(rs.whitted.aoRadius == Catch::Approx(2.75f).margin(kStrictEps));
            REQUIRE(rs.pathTracer.maxBounces == 11u);
            REQUIRE(rs.pathTracer.enableDenoise == true);
            REQUIRE(rs.pathTracer.denoiseStrength == Catch::Approx(1.8f).margin(kStrictEps));
            REQUIRE(rs.pathTracer.denoisePasses == 4u);
        }

        // Non-object whitted / pathTracer fields rejected cleanly in studio.json.
        {
            const std::string badWhitted =
                R"({"archiveVersion":1,"renderSettings":{"whitted":true},"objects":[],"lights":[]})";
            const std::filesystem::path p = tmp.dir / "bad_whitted.raysplitter";
            writeZipBinaryEntries(
                p, {{"scene.glb", minimalGlb},
                    {"studio.json", std::vector<uint8_t>(badWhitted.begin(), badWhitted.end())}});
            REQUIRE(rs::io::loadSceneArchiveFromFile(p).isErr());
        }
        {
            const std::string badPt =
                R"({"archiveVersion":1,"renderSettings":{"pathTracer":"bad"},"objects":[],"lights":[]})";
            const std::filesystem::path p = tmp.dir / "bad_pt.raysplitter";
            writeZipBinaryEntries(
                p, {{"scene.glb", minimalGlb},
                    {"studio.json", std::vector<uint8_t>(badPt.begin(), badPt.end())}});
            REQUIRE(rs::io::loadSceneArchiveFromFile(p).isErr());
        }
    }

    SECTION(
        "C2-012: Exact Euler (0,135,0), negative Y/Z scale, and kMinScale round-trip bit-exact") {
        rs::scene::Scene original;
        const rs::core::Transform t1{
            glm::vec3{1.25f, -4.5f, 7.75f},
            glm::vec3{0.0f, 135.0f, 0.0f},
            glm::vec3{1.5f, -2.25f, -3.5f},
        };
        const rs::core::Transform t2{
            glm::vec3{-2.0f, 0.5f, 3.0f},
            glm::vec3{25.0f, -145.0f, 60.0f},
            glm::vec3{rs::core::kMinScale, -rs::core::kMinScale, rs::core::kMinScale},
        };

        const auto id1 = original.addObject(rs::scene::PrimitiveType::Box, "NegScaleBox", t1);
        const auto id2 = original.addObject(rs::scene::PrimitiveType::Sphere, "MinScaleSphere", t2);

        const std::filesystem::path archivePath = tmp.dir / "exact_transform.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(original, archivePath).isOk());

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());

        const auto* o1 = loadedRes.value().findObject(id1);
        const auto* o2 = loadedRes.value().findObject(id2);
        REQUIRE(o1 != nullptr);
        REQUIRE(o2 != nullptr);

        REQUIRE(o1->transform.position == t1.position);
        REQUIRE(o1->transform.rotationDeg == t1.rotationDeg);
        REQUIRE(o1->transform.scale == t1.scale);

        REQUIRE(o2->transform.position == t2.position);
        REQUIRE(o2->transform.rotationDeg == t2.rotationDeg);
        REQUIRE(o2->transform.scale == t2.scale);
    }

    SECTION(
        "C2-013 & C2-036: Dormant material fields, shared TextureId, HDR surface maps, lossless "
        "procedural HDRI, and unreferenced assets") {
        rs::scene::Scene original;

        // Shared LDR texture used on BOTH albedo and normal slots.
        rs::scene::Texture sharedTex = rs::scene::Texture::makeCheckerboard(8u, 8u, 2u);
        sharedTex.name = "Shared Albedo+Normal";
        const auto sharedTexId = original.addTexture(std::move(sharedTex));

        // HDR float32 surface texture map (not environment!).
        rs::scene::Texture hdrSurf{};
        hdrSurf.name = "HDR Emissive Map";
        hdrSurf.colorSpace = rs::scene::TextureColorSpace::HdrFloat;
        hdrSurf.width = 4u;
        hdrSurf.height = 2u;
        hdrSurf.rgbFloat.assign(4u * 2u * 3u, 0.0f);
        hdrSurf.rgbFloat[0] = 12.5f;
        hdrSurf.rgbFloat[1] = 3.25e-6f;
        hdrSurf.rgbFloat[2] = 0.00025f;
        const auto hdrSurfId = original.addTexture(std::move(hdrSurf));

        // Procedural float32 HDRI environment with tiny channels (< 1e-5) that RGBE would lose.
        rs::scene::Texture procEnv{};
        procEnv.name = "Lossless Small-Channel HDRI";
        procEnv.colorSpace = rs::scene::TextureColorSpace::HdrFloat;
        procEnv.width = 8u;
        procEnv.height = 4u;
        procEnv.rgbFloat.assign(8u * 4u * 3u, 0.0f);
        procEnv.rgbFloat[0] = 3.5e-7f;
        procEnv.rgbFloat[1] = 1.2e-6f;
        procEnv.rgbFloat[2] = 9.75e-8f;
        procEnv.rgbFloat[3] = 15.0f;
        procEnv.rgbFloat[4] = 6.25f;
        procEnv.rgbFloat[5] = 2.5f;
        const auto envTexId = original.addTexture(std::move(procEnv));
        original.renderSettings().environmentTextureId = envTexId;

        // Unreferenced texture and unreferenced mesh.
        rs::scene::Texture unrefTex = rs::scene::Texture::makeCheckerboard(4u, 4u, 1u);
        unrefTex.name = "Unreferenced Tex";
        const auto unrefTexId = original.addTexture(std::move(unrefTex));

        rs::scene::TriangleMesh unrefMesh = rs::scene::TriangleMesh::makeIcosphere(1u);
        unrefMesh.name = "Unreferenced Mesh";
        const auto unrefMeshId = original.addMesh(std::move(unrefMesh));

        // Material with dormant extension fields (clearcoat == 0, anisotropy == 0,
        // transmission == 0) + over-bright (emission, emissiveStrength) + shared TextureId + HDR
        // emissive map.
        rs::scene::Material mat{};
        mat.name = "Fidelity Stress Mat";
        mat.albedo = {0.33f, 0.66f, 0.99f};
        mat.specular = {0.42f, 0.52f, 0.62f};
        mat.shininess = 88.5f;
        mat.reflectivity = 0.27f;
        mat.metallic = 0.15f;
        mat.roughness = 0.44f;
        mat.clearcoat = 0.0f;
        mat.clearcoatRoughness = 0.37f;
        mat.anisotropy = 0.0f;
        mat.anisotropyRotationDeg = 123.5f;
        mat.transmission = 0.0f;
        mat.ior = 1.72f;
        mat.volumeAttenuationColor = {0.15f, 0.45f, 0.85f};
        mat.volumeAttenuationDistance = 4.25f;
        mat.emission = {3.5f, 1.5f, 0.5f};
        mat.emissiveStrength = 2.25f;
        mat.normalStrength = 2.35f;
        mat.albedoTextureId = sharedTexId;
        mat.normalTextureId = sharedTexId;
        mat.emissiveTextureId = hdrSurfId;
        const auto matId = original.addMaterial(std::move(mat));

        original.addObject(rs::scene::PrimitiveType::Sphere, "Test Sphere", rs::core::Transform{},
                           matId);

        const auto lightId = original.addLight(rs::scene::LightType::Point, "Overbright Point");
        if (auto* l = original.findLight(lightId)) {
            l->color = {2.5f, 1.25f, 0.75f};
            l->intensity = 3.0f;
        }

        const std::filesystem::path archivePath = tmp.dir / "fidelity_full.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(original, archivePath).isOk());

        // Verify archive contains both environment.hdr (compat) and environment.rsf32 (lossless).
        {
            const std::vector<uint8_t> zipBytes = readBinaryFileBytes(archivePath);
            mz_zip_archive zip{};
            mz_zip_zero_struct(&zip);
            REQUIRE(mz_zip_reader_init_mem(&zip, zipBytes.data(), zipBytes.size(), 0u) != MZ_FALSE);
            REQUIRE(mz_zip_reader_locate_file(&zip, "environment.hdr", nullptr, 0u) >= 0);
            REQUIRE(mz_zip_reader_locate_file(&zip, "environment.rsf32", nullptr, 0u) >= 0);
            (void)mz_zip_reader_end(&zip);
        }

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());
        const auto& loaded = loadedRes.value();

        // Shared TextureId preserved with zero duplication (exact texture count).
        REQUIRE(loaded.textures().size() == original.textures().size());
        const auto* loadedMat = loaded.findMaterial(matId);
        REQUIRE(loadedMat != nullptr);
        REQUIRE(loadedMat->albedoTextureId == sharedTexId);
        REQUIRE(loadedMat->normalTextureId == sharedTexId);
        REQUIRE(loadedMat->emissiveTextureId == hdrSurfId);

        // Dormant material fields and exact (emission, emissiveStrength) preserved verbatim.
        REQUIRE(loadedMat->clearcoat == 0.0f);
        REQUIRE(loadedMat->clearcoatRoughness == Catch::Approx(0.37f).margin(kStrictEps));
        REQUIRE(loadedMat->anisotropy == 0.0f);
        REQUIRE(loadedMat->anisotropyRotationDeg == Catch::Approx(123.5f).margin(kStrictEps));
        REQUIRE(loadedMat->transmission == 0.0f);
        REQUIRE(loadedMat->ior == Catch::Approx(1.72f).margin(kStrictEps));
        requireVec3Near(loadedMat->volumeAttenuationColor, {0.15f, 0.45f, 0.85f}, kStrictEps);
        REQUIRE(loadedMat->volumeAttenuationDistance == Catch::Approx(4.25f).margin(kStrictEps));
        REQUIRE(loadedMat->normalStrength == Catch::Approx(2.35f).margin(kStrictEps));
        requireVec3Near(loadedMat->emission, {3.5f, 1.5f, 0.5f}, kStrictEps);
        REQUIRE(loadedMat->emissiveStrength == Catch::Approx(2.25f).margin(kStrictEps));

        // Exact overbright light (color, intensity) preserved.
        const auto* loadedLight = loaded.findLight(lightId);
        REQUIRE(loadedLight != nullptr);
        requireVec3Near(loadedLight->color, {2.5f, 1.25f, 0.75f}, kStrictEps);
        REQUIRE(loadedLight->intensity == Catch::Approx(3.0f).margin(kStrictEps));

        // HDR surface texture preserved as HdrFloat bit-exact.
        const auto loadedHdrSurf = loaded.findTexture(hdrSurfId);
        REQUIRE(loadedHdrSurf != nullptr);
        REQUIRE(loadedHdrSurf->isHdr());
        REQUIRE(loadedHdrSurf->rgbFloat[0] == 12.5f);
        REQUIRE(loadedHdrSurf->rgbFloat[1] == 3.25e-6f);
        REQUIRE(loadedHdrSurf->rgbFloat[2] == 0.00025f);

        // Lossless procedural HDRI tiny channels (< 1e-5) preserved bit-exact.
        REQUIRE(loaded.renderSettings().environmentTextureId == envTexId);
        const auto loadedEnv = loaded.findTexture(envTexId);
        REQUIRE(loadedEnv != nullptr);
        REQUIRE(loadedEnv->isHdr());
        REQUIRE(loadedEnv->rgbFloat[0] == 3.5e-7f);
        REQUIRE(loadedEnv->rgbFloat[1] == 1.2e-6f);
        REQUIRE(loadedEnv->rgbFloat[2] == 9.75e-8f);
        REQUIRE(loadedEnv->rgbFloat[3] == 15.0f);
        REQUIRE(loadedEnv->rgbFloat[4] == 6.25f);
        REQUIRE(loadedEnv->rgbFloat[5] == 2.5f);

        // Unreferenced texture & mesh preserved.
        REQUIRE(loaded.findTexture(unrefTexId) != nullptr);
        REQUIRE(loaded.findMesh(unrefMeshId) != nullptr);
    }

    SECTION(
        "C2-014: meshId 0 fallback is never overwritten by a later object's explicit meshId 1") {
        rs::scene::Scene src;

        // Mesh A: single triangle (3 vertices).
        rs::scene::TriangleMesh meshA{};
        meshA.name = "Mesh A Tri";
        meshA.positions = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        meshA.indices = {0u, 1u, 2u};
        meshA.finalize();
        const auto idA = src.addMesh(std::move(meshA));

        // Mesh B: icosphere (many vertices).
        rs::scene::TriangleMesh meshB = rs::scene::TriangleMesh::makeIcosphere(1u);
        meshB.name = "Mesh B Ico";
        const size_t meshBVerts = meshB.vertexCount();
        REQUIRE(meshBVerts > 3u);
        const auto idB = src.addMesh(std::move(meshB));

        src.addMeshObject(idA, "Obj0 Fallback");
        src.addMeshObject(idB, "Obj1 Explicit");

        const auto glbRes =
            rs::io::serializeSceneToGlb(src, rs::io::GlbExportOptions{.archiveMode = true});
        REQUIRE(glbRes.isOk());
        REQUIRE(glbRes.value().objects.size() == 2u);

        const uint32_t node0 = glbRes.value().objects[0].gltfNodeIndex;
        const uint32_t node1 = glbRes.value().objects[1].gltfNodeIndex;

        nlohmann::json studio = {
            {"archiveVersion", 1},
            {"objects",
             nlohmann::json::array({
                 {{"gltfNodeIndex", node0}, {"id", 10}, {"primitive", "mesh"}, {"meshId", 0}},
                 {{"gltfNodeIndex", node1}, {"id", 11}, {"primitive", "mesh"}, {"meshId", 1}},
             })},
            {"lights", nlohmann::json::array()},
        };
        const std::string studioStr = studio.dump();

        const std::filesystem::path archivePath = tmp.dir / "meshid_collision.raysplitter";
        writeZipBinaryEntries(
            archivePath,
            {{"scene.glb", glbRes.value().glbBytes},
             {"studio.json", std::vector<uint8_t>(studioStr.begin(), studioStr.end())}});

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());
        const auto& loaded = loadedRes.value();

        const auto* obj0 = loaded.findObject(rs::core::ObjectId{10});
        const auto* obj1 = loaded.findObject(rs::core::ObjectId{11});
        REQUIRE(obj0 != nullptr);
        REQUIRE(obj1 != nullptr);
        REQUIRE(obj0->meshId.valid());
        REQUIRE(obj1->meshId == rs::core::MeshId{1});
        REQUIRE(obj0->meshId != obj1->meshId);
        REQUIRE(loaded.meshes().size() == 2u);

        const auto loadedMesh0 = loaded.findMesh(obj0->meshId);
        const auto loadedMesh1 = loaded.findMesh(obj1->meshId);
        REQUIRE(loadedMesh0 != nullptr);
        REQUIRE(loadedMesh1 != nullptr);
        REQUIRE(loadedMesh0->vertexCount() == 3u);
        REQUIRE(loadedMesh1->vertexCount() == meshBVerts);
    }

    SECTION(
        "C2-015: Mislabeled encodedMimeType and dimension-mismatched encodedBytes are ignored") {
        // 1. Fake BMP bytes mislabeled as "image/png".
        rs::scene::Scene scene;
        rs::scene::Texture bmpMislabeled = rs::scene::Texture::makeCheckerboard(4u, 4u, 2u);
        bmpMislabeled.name = "Mislabeled BMP";
        bmpMislabeled.encodedBytes = {uint8_t{'B'}, uint8_t{'M'}, 0x36u, 0x00u,
                                      0x00u,        0x00u,        0x00u, 0x00u};
        bmpMislabeled.encodedMimeType = "image/png";
        const auto bmpTexId = scene.addTexture(std::move(bmpMislabeled));

        // 2. Real 2x2 PNG bytes attached to a 4x4 texture (dimension mismatch).
        const std::filesystem::path png2x2Path = tmp.dir / "tiny_2x2.png";
        const std::vector<uint8_t> rgba2x2(2u * 2u * 4u, 128u);
        REQUIRE(rs::io::saveRgba8ToPng(2u, 2u, rgba2x2, png2x2Path).isOk());
        const std::vector<uint8_t> png2x2Bytes = readBinaryFileBytes(png2x2Path);

        rs::scene::Texture dimMismatch = rs::scene::Texture::makeCheckerboard(4u, 4u, 2u);
        dimMismatch.name = "Dim Mismatch";
        dimMismatch.encodedBytes = png2x2Bytes;
        dimMismatch.encodedMimeType = "image/png";
        const auto mismatchTexId = scene.addTexture(std::move(dimMismatch));

        rs::scene::Material mat{};
        mat.name = "Texture Sanity Mat";
        mat.albedoTextureId = bmpTexId;
        mat.normalTextureId = mismatchTexId;
        const auto matId = scene.addMaterial(std::move(mat));
        scene.addObject(rs::scene::PrimitiveType::Box, "Textured Box", rs::core::Transform{},
                        matId);

        const auto glbRes = rs::io::serializeSceneToGlb(scene);
        REQUIRE(glbRes.isOk());
        CgltfDataPtr data = parseAndValidateGlb(glbRes.value().glbBytes);
        REQUIRE(data->images_count == 2u);

        constexpr std::array<uint8_t, 8> kPngSig = {0x89u, uint8_t{'P'}, uint8_t{'N'}, uint8_t{'G'},
                                                    0x0Du, 0x0Au,        0x1Au,        0x0Au};
        for (cgltf_size i = 0; i < data->images_count; ++i) {
            const cgltf_image& img = data->images[i];
            REQUIRE(img.buffer_view != nullptr);
            const uint8_t* ptr = cgltf_buffer_view_data(img.buffer_view);
            REQUIRE(ptr != nullptr);
            REQUIRE(img.buffer_view->size >= kPngSig.size());
            REQUIRE(std::memcmp(ptr, kPngSig.data(), kPngSig.size()) == 0);

            const auto decoded = rs::io::loadTextureFromMemory(
                std::span<const uint8_t>(ptr, static_cast<size_t>(img.buffer_view->size)),
                rs::scene::TextureColorSpace::Srgb, "decoded");
            REQUIRE(decoded.isOk());
            REQUIRE(decoded.value().width == 4u);
            REQUIRE(decoded.value().height == 4u);
        }
    }

    SECTION("C2-021: Overflowing emission/intensity/ortho products never emit JSON null in GLB") {
        rs::scene::Scene scene;
        rs::scene::Material mat{};
        mat.name = "Overflow Emissive";
        mat.emission = {1e30f, 2e30f, 0.0f};
        mat.emissiveStrength = 1e20f;
        const auto matId = scene.addMaterial(std::move(mat));
        scene.addObject(rs::scene::PrimitiveType::Sphere, "Bright Sphere", rs::core::Transform{},
                        matId);

        const auto lightId = scene.addLight(rs::scene::LightType::Point, "Overflow Point");
        if (auto* l = scene.findLight(lightId)) {
            l->color = {1e30f, 1e30f, 1e30f};
            l->intensity = 1e20f;
        }

        scene.renderSettings().width = 4000u;
        scene.renderSettings().height = 1000u;
        auto& cam = scene.renderCamera();
        cam.projection = rs::scene::ProjectionType::Orthographic;
        cam.orthoHalfHeight = 1e38f;
        cam.orthoNear = -3e38f;
        cam.orthoFar = 3e38f;

        const auto glbRes = rs::io::serializeSceneToGlb(scene);
        REQUIRE(glbRes.isOk());
        const std::vector<uint8_t>& glbBytes = glbRes.value().glbBytes;

        const uint32_t jsonChunkLen = readLeU32(glbBytes, 12u);
        REQUIRE(glbBytes.size() >= 20u + jsonChunkLen);
        const std::string jsonChunk(reinterpret_cast<const char*>(glbBytes.data() + 20u),
                                    jsonChunkLen);
        REQUIRE(jsonChunk.find("null") == std::string::npos);

        const auto parsedJson = nlohmann::json::parse(jsonChunk);
        REQUIRE(parsedJson.is_object());
        (void)parseAndValidateGlb(glbBytes);
    }

    SECTION(
        "C2-022: Standalone GLB skips disabled lights, protects UV-less textured primitives, and "
        "translates orthographic camera frustum") {
        rs::scene::Scene scene;

        // Textured material + UV-less triangle mesh.
        rs::scene::Texture tex = rs::scene::Texture::makeCheckerboard(4u, 4u, 2u);
        const auto texId = scene.addTexture(std::move(tex));
        rs::scene::Material texMat{};
        texMat.name = "Textured Mat";
        texMat.albedoTextureId = texId;
        const auto texMatId = scene.addMaterial(std::move(texMat));

        rs::scene::TriangleMesh uvLess{};
        uvLess.name = "UV-less Tri";
        uvLess.positions = {{0.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}, {0.0f, 2.0f, 0.0f}};
        uvLess.indices = {0u, 1u, 2u};
        uvLess.finalize();
        REQUIRE_FALSE(uvLess.hasTexCoords);
        const auto uvLessMeshId = scene.addMesh(std::move(uvLess));
        const auto uvLessObjId =
            scene.addMeshObject(uvLessMeshId, "UV-less Obj", rs::core::Transform{}, texMatId);

        // One enabled light and one disabled light.
        scene.addLight(rs::scene::LightType::Point, "Enabled Point");
        const auto disabledLightId =
            scene.addLight(rs::scene::LightType::Directional, "Disabled Sun");
        if (auto* l = scene.findLight(disabledLightId)) {
            l->enabled = false;
        }

        // Orthographic camera with negative orthoNear.
        auto& cam = scene.renderCamera();
        cam.projection = rs::scene::ProjectionType::Orthographic;
        cam.position = {0.0f, 0.0f, 10.0f};
        cam.target = {0.0f, 0.0f, 0.0f}; // forward = (0, 0, -1), -forward = (0, 0, +1)
        cam.up = {0.0f, 1.0f, 0.0f};
        cam.orthoHalfHeight = 4.0f;
        cam.orthoNear = -200.0f;
        cam.orthoFar = 300.0f;

        // 1. Standalone GLB checks.
        const auto standaloneRes = rs::io::serializeSceneToGlb(scene);
        REQUIRE(standaloneRes.isOk());
        CgltfDataPtr data = parseAndValidateGlb(standaloneRes.value().glbBytes);

        // Disabled light omitted in standalone .glb.
        REQUIRE(data->lights_count == 1u);
        REQUIRE(data->lights[0].name != nullptr);
        REQUIRE(std::string_view(data->lights[0].name) == "Enabled Point");

        // Every primitive bound to a textured material has TEXCOORD_0.
        for (cgltf_size m = 0; m < data->meshes_count; ++m) {
            for (cgltf_size p = 0; p < data->meshes[m].primitives_count; ++p) {
                const cgltf_primitive& prim = data->meshes[m].primitives[p];
                if (prim.material != nullptr) {
                    const bool hasMatTex =
                        prim.material->pbr_metallic_roughness.base_color_texture.texture !=
                            nullptr ||
                        prim.material->pbr_metallic_roughness.metallic_roughness_texture.texture !=
                            nullptr ||
                        prim.material->normal_texture.texture != nullptr ||
                        prim.material->emissive_texture.texture != nullptr;
                    if (hasMatTex) {
                        REQUIRE(cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, 0) !=
                                nullptr);
                    }
                }
            }
        }

        // Orthographic camera node translated backward along -forward by |orthoNear| (= 200 ->
        // z = 210), with znear > 0 and zfar = orthoFar - orthoNear (= 500).
        REQUIRE(standaloneRes.value().cameraNodeIndex >= 0);
        const cgltf_node& camNode = data->nodes[standaloneRes.value().cameraNodeIndex];
        REQUIRE(camNode.camera != nullptr);
        REQUIRE(camNode.camera->type == cgltf_camera_type_orthographic);
        REQUIRE(camNode.has_translation != 0);
        REQUIRE(camNode.translation[0] == Catch::Approx(0.0f).margin(kEps));
        REQUIRE(camNode.translation[1] == Catch::Approx(0.0f).margin(kEps));
        REQUIRE(camNode.translation[2] == Catch::Approx(210.0f).margin(kEps));
        REQUIRE(camNode.camera->data.orthographic.znear > 0.0f);
        REQUIRE(camNode.camera->data.orthographic.zfar == Catch::Approx(500.0f).margin(kEps));

        // 2. Archive round-trip still preserves the disabled light AND UV-less mesh fidelity.
        const std::filesystem::path archivePath = tmp.dir / "interop_archive.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(scene, archivePath).isOk());
        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());
        const auto& loaded = loadedRes.value();
        REQUIRE(loaded.lights().size() == 2u);
        REQUIRE(loaded.findLight(disabledLightId) != nullptr);
        REQUIRE_FALSE(loaded.findLight(disabledLightId)->enabled);
        const auto* loadedUvLessObj = loaded.findObject(uvLessObjId);
        REQUIRE(loadedUvLessObj != nullptr);
        REQUIRE(loadedUvLessObj->materialId == texMatId);
        const auto loadedUvLessMesh = loaded.findMesh(loadedUvLessObj->meshId);
        REQUIRE(loadedUvLessMesh != nullptr);
        REQUIRE_FALSE(loadedUvLessMesh->hasTexCoords);
    }
}

TEST_CASE("GLB export and .raysplitter archive round-trip alphaMode, alphaCutoff, and opacity",
          "[io][gltf_export][scene_archive][alpha]") {
    TempDirGuard tmp("alpha_roundtrip");

    rs::scene::Scene original;

    rs::scene::Material maskMat{};
    maskMat.name = "Foliage Cutout";
    maskMat.albedo = {0.20f, 0.72f, 0.24f};
    maskMat.alphaMode = rs::scene::AlphaMode::Mask;
    maskMat.alphaCutoff = 0.35f;
    maskMat.opacity = 0.85f;
    const auto maskMatId = original.addMaterial(maskMat);

    rs::scene::Material blendMat{};
    blendMat.name = "Translucent Veil";
    blendMat.albedo = {0.88f, 0.90f, 0.96f};
    blendMat.alphaMode = rs::scene::AlphaMode::Blend;
    blendMat.alphaCutoff = 0.22f; // dormant in BLEND; preserved via studio.json
    blendMat.opacity = 0.45f;
    const auto blendMatId = original.addMaterial(blendMat);

    rs::scene::Material opaqueMat{};
    opaqueMat.name = "Solid Plaster";
    opaqueMat.albedo = {0.75f, 0.74f, 0.72f};
    opaqueMat.alphaMode = rs::scene::AlphaMode::Opaque;
    opaqueMat.alphaCutoff = 0.65f; // dormant in OPAQUE; preserved via studio.json
    opaqueMat.opacity = 0.90f;
    const auto opaqueMatId = original.addMaterial(opaqueMat);

    original.addObject(rs::scene::PrimitiveType::Plane, "Leaf", rs::core::Transform{}, maskMatId);
    original.addObject(rs::scene::PrimitiveType::Box, "Veil", rs::core::Transform{}, blendMatId);
    original.addObject(rs::scene::PrimitiveType::Sphere, "Plaster", rs::core::Transform{},
                       opaqueMatId);

    // 1. Standalone GLB export passes cgltf_validate and encodes alphaMode / alphaCutoff /
    // baseColorFactor[3].
    const auto glbRes = rs::io::serializeSceneToGlb(original);
    REQUIRE(glbRes.isOk());
    CgltfDataPtr data = parseAndValidateGlb(glbRes.value().glbBytes);

    const uint32_t jsonChunkLen = readLeU32(glbRes.value().glbBytes, 12u);
    const std::string jsonChunk(reinterpret_cast<const char*>(glbRes.value().glbBytes.data() + 20u),
                                jsonChunkLen);
    const auto glbJson = nlohmann::json::parse(jsonChunk);
    REQUIRE(glbJson.contains("materials"));

    auto findGltfMatIdx = [&](rs::core::MaterialId id) -> uint32_t {
        for (const auto& m : glbRes.value().materials) {
            if (m.materialId == id) {
                return m.gltfMaterialIndex;
            }
        }
        FAIL("MaterialId missing from GLB export mappings");
        return 0u;
    };

    const uint32_t maskIdx = findGltfMatIdx(maskMatId);
    const uint32_t blendIdx = findGltfMatIdx(blendMatId);
    const uint32_t opaqueIdx = findGltfMatIdx(opaqueMatId);

    REQUIRE(data->materials[maskIdx].alpha_mode == cgltf_alpha_mode_mask);
    REQUIRE(data->materials[maskIdx].alpha_cutoff == Catch::Approx(0.35f).margin(kEps));
    REQUIRE(data->materials[maskIdx].pbr_metallic_roughness.base_color_factor[3] ==
            Catch::Approx(0.85f).margin(kEps));

    REQUIRE(data->materials[blendIdx].alpha_mode == cgltf_alpha_mode_blend);
    REQUIRE(data->materials[blendIdx].pbr_metallic_roughness.base_color_factor[3] ==
            Catch::Approx(0.45f).margin(kEps));
    REQUIRE_FALSE(glbJson["materials"][blendIdx].contains("alphaCutoff"));

    REQUIRE(data->materials[opaqueIdx].alpha_mode == cgltf_alpha_mode_opaque);
    REQUIRE(data->materials[opaqueIdx].pbr_metallic_roughness.base_color_factor[3] ==
            Catch::Approx(0.90f).margin(kEps));
    REQUIRE_FALSE(glbJson["materials"][opaqueIdx].contains("alphaMode"));
    REQUIRE_FALSE(glbJson["materials"][opaqueIdx].contains("alphaCutoff"));

    // 2. Full .raysplitter archive round-trip preserves active and dormant alpha fields losslessly.
    const std::filesystem::path archivePath = tmp.dir / "alpha_project.raysplitter";
    REQUIRE(rs::io::saveSceneArchiveToFile(original, archivePath).isOk());

    const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
    REQUIRE(loadedRes.isOk());
    const auto& loaded = loadedRes.value();

    const auto* loadedMask = loaded.findMaterial(maskMatId);
    REQUIRE(loadedMask != nullptr);
    REQUIRE(loadedMask->alphaMode == rs::scene::AlphaMode::Mask);
    REQUIRE(loadedMask->alphaCutoff == Catch::Approx(0.35f).margin(kStrictEps));
    REQUIRE(loadedMask->opacity == Catch::Approx(0.85f).margin(kStrictEps));

    const auto* loadedBlend = loaded.findMaterial(blendMatId);
    REQUIRE(loadedBlend != nullptr);
    REQUIRE(loadedBlend->alphaMode == rs::scene::AlphaMode::Blend);
    REQUIRE(loadedBlend->alphaCutoff == Catch::Approx(0.22f).margin(kStrictEps));
    REQUIRE(loadedBlend->opacity == Catch::Approx(0.45f).margin(kStrictEps));

    const auto* loadedOpaque = loaded.findMaterial(opaqueMatId);
    REQUIRE(loadedOpaque != nullptr);
    REQUIRE(loadedOpaque->alphaMode == rs::scene::AlphaMode::Opaque);
    REQUIRE(loadedOpaque->alphaCutoff == Catch::Approx(0.65f).margin(kStrictEps));
    REQUIRE(loadedOpaque->opacity == Catch::Approx(0.90f).margin(kStrictEps));

    // 3. Loading a .raysplitter archive whose studio.json omits material overrides still reads
    // alphaMode, alphaCutoff, and baseColorFactor[3] directly from scene.glb.
    {
        const std::string minimalStudio = R"({"archiveVersion":1,"objects":[],"lights":[]})";
        const std::filesystem::path glbOnlyArchive = tmp.dir / "alpha_glb_fallback.raysplitter";
        struct ZipCleanup {
            mz_zip_archive zip{};
            bool active = false;
            ZipCleanup() noexcept { mz_zip_zero_struct(&zip); }
            ~ZipCleanup() noexcept {
                if (active) {
                    (void)mz_zip_writer_end(&zip);
                }
            }
        } writer;
        REQUIRE(mz_zip_writer_init_heap(&writer.zip, 0u, 4096u) != MZ_FALSE);
        writer.active = true;
        REQUIRE(mz_zip_writer_add_mem(&writer.zip, "scene.glb", glbRes.value().glbBytes.data(),
                                      glbRes.value().glbBytes.size(),
                                      static_cast<mz_uint>(MZ_DEFAULT_LEVEL)) != MZ_FALSE);
        REQUIRE(mz_zip_writer_add_mem(&writer.zip, "studio.json", minimalStudio.data(),
                                      minimalStudio.size(),
                                      static_cast<mz_uint>(MZ_DEFAULT_LEVEL)) != MZ_FALSE);
        void* rawMem = nullptr;
        size_t memSize = 0u;
        const mz_bool fin = mz_zip_writer_finalize_heap_archive(&writer.zip, &rawMem, &memSize);
        MzHeapPtr heapMem(rawMem);
        REQUIRE(fin != MZ_FALSE);
        writer.active = false;
        REQUIRE(mz_zip_writer_end(&writer.zip) != MZ_FALSE);
        writeBinaryFile(glbOnlyArchive, heapMem.get(), memSize);

        const auto fallbackRes = rs::io::loadSceneArchiveFromFile(glbOnlyArchive);
        REQUIRE(fallbackRes.isOk());
        REQUIRE(fallbackRes.value().materials().size() == original.materials().size());
        const auto& fbMask = fallbackRes.value().materials()[maskIdx];
        const auto& fbBlend = fallbackRes.value().materials()[blendIdx];
        const auto& fbOpaque = fallbackRes.value().materials()[opaqueIdx];

        REQUIRE(fbMask.alphaMode == rs::scene::AlphaMode::Mask);
        REQUIRE(fbMask.alphaCutoff == Catch::Approx(0.35f).margin(kEps));
        REQUIRE(fbMask.opacity == Catch::Approx(0.85f).margin(kEps));

        REQUIRE(fbBlend.alphaMode == rs::scene::AlphaMode::Blend);
        REQUIRE(fbBlend.alphaCutoff == Catch::Approx(0.5f).margin(kEps));
        REQUIRE(fbBlend.opacity == Catch::Approx(0.45f).margin(kEps));

        REQUIRE(fbOpaque.alphaMode == rs::scene::AlphaMode::Opaque);
        REQUIRE(fbOpaque.opacity == Catch::Approx(0.90f).margin(kEps));
    }

    // 4. Invalid alphaMode string in studio.json is rejected cleanly.
    {
        const std::string badStudio =
            R"({"archiveVersion":1,"materials":[{"gltfMaterialIndex":0,"alphaMode":"additive"}],"objects":[],"lights":[]})";
        const std::filesystem::path badPath = tmp.dir / "bad_alpha_mode.raysplitter";
        writeZipWithEntries(badPath, {{"scene.glb", std::string(reinterpret_cast<const char*>(
                                                                    glbRes.value().glbBytes.data()),
                                                                glbRes.value().glbBytes.size())},
                                      {"studio.json", badStudio}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badPath).isErr());
    }
}

TEST_CASE("GLB export and .raysplitter archive round-trip sheen and iridescence extensions",
          "[io][gltf_export][scene_archive][sheen][iridescence]") {
    TempDirGuard tmp("sheen_irid_roundtrip");

    rs::scene::Scene original;

    rs::scene::Texture sheenColorTex = rs::scene::Texture::makeCheckerboard(8u, 8u, 2u);
    sheenColorTex.name = "Velvet Sheen Color";
    sheenColorTex.colorSpace = rs::scene::TextureColorSpace::Srgb;
    const auto sheenColorTexId = original.addTexture(std::move(sheenColorTex));

    rs::scene::Texture sheenRoughTex = rs::scene::Texture::makeCheckerboard(8u, 8u, 4u);
    sheenRoughTex.name = "Velvet Sheen Roughness";
    sheenRoughTex.colorSpace = rs::scene::TextureColorSpace::Linear;
    const auto sheenRoughTexId = original.addTexture(std::move(sheenRoughTex));

    rs::scene::Texture iridTex = rs::scene::Texture::makeCheckerboard(8u, 8u, 2u);
    iridTex.name = "Soap Iridescence Factor";
    iridTex.colorSpace = rs::scene::TextureColorSpace::Linear;
    const auto iridTexId = original.addTexture(std::move(iridTex));

    rs::scene::Texture iridThickTex = rs::scene::Texture::makeCheckerboard(8u, 8u, 4u);
    iridThickTex.name = "Soap Iridescence Thickness";
    iridThickTex.colorSpace = rs::scene::TextureColorSpace::Linear;
    const auto iridThickTexId = original.addTexture(std::move(iridThickTex));

    rs::scene::Material velvetMat{};
    velvetMat.name = "Velvet Cloth";
    velvetMat.albedo = {0.35f, 0.08f, 0.14f};
    velvetMat.sheenColor = {0.88f, 0.42f, 0.56f};
    velvetMat.sheenRoughness = 0.32f;
    velvetMat.sheenColorTextureId = sheenColorTexId;
    velvetMat.sheenRoughnessTextureId = sheenRoughTexId;
    const auto velvetMatId = original.addMaterial(velvetMat);

    rs::scene::Material soapMat{};
    soapMat.name = "Iridescent Soap";
    soapMat.albedo = {0.92f, 0.94f, 0.96f};
    soapMat.iridescence = 0.85f;
    soapMat.iridescenceIor = 1.65f;
    soapMat.iridescenceThicknessMin = 180.0f;
    soapMat.iridescenceThicknessMax = 640.0f;
    soapMat.iridescenceTextureId = iridTexId;
    soapMat.iridescenceThicknessTextureId = iridThickTexId;
    const auto soapMatId = original.addMaterial(soapMat);

    rs::scene::Material dormantMat{};
    dormantMat.name = "Dormant Matte";
    dormantMat.albedo = {0.6f, 0.6f, 0.6f};
    dormantMat.sheenColor = {0.0f, 0.0f, 0.0f};
    dormantMat.sheenRoughness = 0.77f; // dormant in GLB; preserved via studio.json
    dormantMat.iridescence = 0.0f;
    dormantMat.iridescenceIor = 1.90f;
    dormantMat.iridescenceThicknessMin = 140.0f;
    dormantMat.iridescenceThicknessMax = 520.0f;
    const auto dormantMatId = original.addMaterial(dormantMat);

    original.addObject(rs::scene::PrimitiveType::Sphere, "VelvetSphere", rs::core::Transform{},
                       velvetMatId);
    original.addObject(rs::scene::PrimitiveType::Sphere, "SoapBubble", rs::core::Transform{},
                       soapMatId);
    original.addObject(rs::scene::PrimitiveType::Box, "DormantBox", rs::core::Transform{},
                       dormantMatId);

    // 1. Standalone GLB export passes cgltf_validate and emits KHR_materials_sheen /
    // KHR_materials_iridescence with textures and extensionsUsed.
    const auto glbRes = rs::io::serializeSceneToGlb(original);
    REQUIRE(glbRes.isOk());
    CgltfDataPtr data = parseAndValidateGlb(glbRes.value().glbBytes);

    const uint32_t jsonChunkLen = readLeU32(glbRes.value().glbBytes, 12u);
    const std::string jsonChunk(reinterpret_cast<const char*>(glbRes.value().glbBytes.data() + 20u),
                                jsonChunkLen);
    const auto glbJson = nlohmann::json::parse(jsonChunk);
    REQUIRE(glbJson.contains("extensionsUsed"));
    const auto& extsUsed = glbJson["extensionsUsed"];
    REQUIRE(std::find(extsUsed.begin(), extsUsed.end(), "KHR_materials_sheen") != extsUsed.end());
    REQUIRE(std::find(extsUsed.begin(), extsUsed.end(), "KHR_materials_iridescence") !=
            extsUsed.end());

    auto findGltfMatIdx = [&](rs::core::MaterialId id) -> uint32_t {
        for (const auto& m : glbRes.value().materials) {
            if (m.materialId == id) {
                return m.gltfMaterialIndex;
            }
        }
        FAIL("MaterialId missing from GLB export mappings");
        return 0u;
    };

    const uint32_t velvetIdx = findGltfMatIdx(velvetMatId);
    const uint32_t soapIdx = findGltfMatIdx(soapMatId);
    const uint32_t dormantIdx = findGltfMatIdx(dormantMatId);

    REQUIRE(data->materials[velvetIdx].has_sheen != 0);
    REQUIRE(data->materials[velvetIdx].has_iridescence == 0);
    REQUIRE(data->materials[velvetIdx].sheen.sheen_color_factor[0] ==
            Catch::Approx(0.88f).margin(kEps));
    REQUIRE(data->materials[velvetIdx].sheen.sheen_color_factor[1] ==
            Catch::Approx(0.42f).margin(kEps));
    REQUIRE(data->materials[velvetIdx].sheen.sheen_color_factor[2] ==
            Catch::Approx(0.56f).margin(kEps));
    REQUIRE(data->materials[velvetIdx].sheen.sheen_roughness_factor ==
            Catch::Approx(0.32f).margin(kEps));
    REQUIRE(data->materials[velvetIdx].sheen.sheen_color_texture.texture != nullptr);
    REQUIRE(data->materials[velvetIdx].sheen.sheen_roughness_texture.texture != nullptr);

    REQUIRE(data->materials[soapIdx].has_iridescence != 0);
    REQUIRE(data->materials[soapIdx].has_sheen == 0);
    REQUIRE(data->materials[soapIdx].iridescence.iridescence_factor ==
            Catch::Approx(0.85f).margin(kEps));
    REQUIRE(data->materials[soapIdx].iridescence.iridescence_ior ==
            Catch::Approx(1.65f).margin(kEps));
    REQUIRE(data->materials[soapIdx].iridescence.iridescence_thickness_min ==
            Catch::Approx(180.0f).margin(kEps));
    REQUIRE(data->materials[soapIdx].iridescence.iridescence_thickness_max ==
            Catch::Approx(640.0f).margin(kEps));
    REQUIRE(data->materials[soapIdx].iridescence.iridescence_texture.texture != nullptr);
    REQUIRE(data->materials[soapIdx].iridescence.iridescence_thickness_texture.texture != nullptr);

    REQUIRE(data->materials[dormantIdx].has_sheen == 0);
    REQUIRE(data->materials[dormantIdx].has_iridescence == 0);

    // 2. Full .raysplitter archive round-trip preserves active, dormant, and texture slot fields.
    const std::filesystem::path archivePath = tmp.dir / "sheen_irid.raysplitter";
    REQUIRE(rs::io::saveSceneArchiveToFile(original, archivePath).isOk());

    const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
    REQUIRE(loadedRes.isOk());
    const auto& loaded = loadedRes.value();

    const auto* loadedVelvet = loaded.findMaterial(velvetMatId);
    REQUIRE(loadedVelvet != nullptr);
    REQUIRE(loadedVelvet->sheenColor.r == Catch::Approx(0.88f).margin(kStrictEps));
    REQUIRE(loadedVelvet->sheenColor.g == Catch::Approx(0.42f).margin(kStrictEps));
    REQUIRE(loadedVelvet->sheenColor.b == Catch::Approx(0.56f).margin(kStrictEps));
    REQUIRE(loadedVelvet->sheenRoughness == Catch::Approx(0.32f).margin(kStrictEps));
    REQUIRE(loadedVelvet->sheenColorTextureId == sheenColorTexId);
    REQUIRE(loadedVelvet->sheenRoughnessTextureId == sheenRoughTexId);

    const auto* loadedSoap = loaded.findMaterial(soapMatId);
    REQUIRE(loadedSoap != nullptr);
    REQUIRE(loadedSoap->iridescence == Catch::Approx(0.85f).margin(kStrictEps));
    REQUIRE(loadedSoap->iridescenceIor == Catch::Approx(1.65f).margin(kStrictEps));
    REQUIRE(loadedSoap->iridescenceThicknessMin == Catch::Approx(180.0f).margin(kStrictEps));
    REQUIRE(loadedSoap->iridescenceThicknessMax == Catch::Approx(640.0f).margin(kStrictEps));
    REQUIRE(loadedSoap->iridescenceTextureId == iridTexId);
    REQUIRE(loadedSoap->iridescenceThicknessTextureId == iridThickTexId);

    const auto* loadedDormant = loaded.findMaterial(dormantMatId);
    REQUIRE(loadedDormant != nullptr);
    REQUIRE(loadedDormant->sheenColor.r == 0.0f);
    REQUIRE(loadedDormant->sheenRoughness == Catch::Approx(0.77f).margin(kStrictEps));
    REQUIRE(loadedDormant->iridescence == 0.0f);
    REQUIRE(loadedDormant->iridescenceIor == Catch::Approx(1.90f).margin(kStrictEps));
    REQUIRE(loadedDormant->iridescenceThicknessMin == Catch::Approx(140.0f).margin(kStrictEps));
    REQUIRE(loadedDormant->iridescenceThicknessMax == Catch::Approx(520.0f).margin(kStrictEps));

    // 3. Loading a .raysplitter archive whose studio.json omits material overrides still reads
    // KHR_materials_sheen and KHR_materials_iridescence factors + textures directly from scene.glb.
    {
        const std::string minimalStudio = R"({"archiveVersion":1,"objects":[],"lights":[]})";
        const std::filesystem::path glbOnlyArchive = tmp.dir / "sheen_irid_glb_only.raysplitter";
        writeZipWithEntries(glbOnlyArchive,
                            {{"scene.glb", std::string(reinterpret_cast<const char*>(
                                                           glbRes.value().glbBytes.data()),
                                                       glbRes.value().glbBytes.size())},
                             {"studio.json", minimalStudio}});

        const auto fbRes = rs::io::loadSceneArchiveFromFile(glbOnlyArchive);
        REQUIRE(fbRes.isOk());
        REQUIRE(fbRes.value().materials().size() == original.materials().size());

        const auto& fbVelvet = fbRes.value().materials()[velvetIdx];
        REQUIRE(fbVelvet.sheenColor.r == Catch::Approx(0.88f).margin(kEps));
        REQUIRE(fbVelvet.sheenColor.g == Catch::Approx(0.42f).margin(kEps));
        REQUIRE(fbVelvet.sheenColor.b == Catch::Approx(0.56f).margin(kEps));
        REQUIRE(fbVelvet.sheenRoughness == Catch::Approx(0.32f).margin(kEps));
        REQUIRE(fbVelvet.sheenColorTextureId.valid());
        REQUIRE(fbVelvet.sheenRoughnessTextureId.valid());
        const auto fbSheenColorTex = fbRes.value().findTexture(fbVelvet.sheenColorTextureId);
        const auto fbSheenRoughTex = fbRes.value().findTexture(fbVelvet.sheenRoughnessTextureId);
        REQUIRE(fbSheenColorTex != nullptr);
        REQUIRE(fbSheenRoughTex != nullptr);
        REQUIRE(fbSheenColorTex->colorSpace == rs::scene::TextureColorSpace::Srgb);
        REQUIRE(fbSheenRoughTex->colorSpace == rs::scene::TextureColorSpace::Linear);

        const auto& fbSoap = fbRes.value().materials()[soapIdx];
        REQUIRE(fbSoap.iridescence == Catch::Approx(0.85f).margin(kEps));
        REQUIRE(fbSoap.iridescenceIor == Catch::Approx(1.65f).margin(kEps));
        REQUIRE(fbSoap.iridescenceThicknessMin == Catch::Approx(180.0f).margin(kEps));
        REQUIRE(fbSoap.iridescenceThicknessMax == Catch::Approx(640.0f).margin(kEps));
        REQUIRE(fbSoap.iridescenceTextureId.valid());
        REQUIRE(fbSoap.iridescenceThicknessTextureId.valid());
        const auto fbIridTex = fbRes.value().findTexture(fbSoap.iridescenceTextureId);
        const auto fbIridThickTex = fbRes.value().findTexture(fbSoap.iridescenceThicknessTextureId);
        REQUIRE(fbIridTex != nullptr);
        REQUIRE(fbIridThickTex != nullptr);
        REQUIRE(fbIridTex->colorSpace == rs::scene::TextureColorSpace::Linear);
        REQUIRE(fbIridThickTex->colorSpace == rs::scene::TextureColorSpace::Linear);
    }

    // 4. Explicit studio.json overrides supersede scene.glb extension values cleanly.
    {
        const nlohmann::json overrideStudio = {
            {"archiveVersion", 1},
            {"materials", nlohmann::json::array({
                              {{"gltfMaterialIndex", velvetIdx},
                               {"sheenColor", {0.2, 0.4, 0.6}},
                               {"sheenRoughness", 0.9}},
                              {{"gltfMaterialIndex", soapIdx},
                               {"iridescence", 0.4},
                               {"iridescenceIor", 2.1},
                               {"iridescenceThicknessMin", 220.0},
                               {"iridescenceThicknessMax", 800.0}},
                          })},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path ovPath = tmp.dir / "sheen_irid_override.raysplitter";
        writeZipWithEntries(ovPath, {{"scene.glb", std::string(reinterpret_cast<const char*>(
                                                                   glbRes.value().glbBytes.data()),
                                                               glbRes.value().glbBytes.size())},
                                     {"studio.json", overrideStudio.dump()}});

        const auto ovRes = rs::io::loadSceneArchiveFromFile(ovPath);
        REQUIRE(ovRes.isOk());
        const auto& ovVelvet = ovRes.value().materials()[velvetIdx];
        REQUIRE(ovVelvet.sheenColor.r == Catch::Approx(0.2f).margin(kEps));
        REQUIRE(ovVelvet.sheenColor.g == Catch::Approx(0.4f).margin(kEps));
        REQUIRE(ovVelvet.sheenColor.b == Catch::Approx(0.6f).margin(kEps));
        REQUIRE(ovVelvet.sheenRoughness == Catch::Approx(0.9f).margin(kEps));

        const auto& ovSoap = ovRes.value().materials()[soapIdx];
        REQUIRE(ovSoap.iridescence == Catch::Approx(0.4f).margin(kEps));
        REQUIRE(ovSoap.iridescenceIor == Catch::Approx(2.1f).margin(kEps));
        REQUIRE(ovSoap.iridescenceThicknessMin == Catch::Approx(220.0f).margin(kEps));
        REQUIRE(ovSoap.iridescenceThicknessMax == Catch::Approx(800.0f).margin(kEps));
    }
}

TEST_CASE("GLB export and .raysplitter archive round-trip dispersion and mediumPriority",
          "[io][gltf_export][scene_archive][dispersion][nested_dielectrics]") {
    TempDirGuard tmp("dispersion_priority_roundtrip");

    rs::scene::Scene original;

    rs::scene::Material diamondMat{};
    diamondMat.name = "Dispersive Diamond";
    diamondMat.albedo = {1.0f, 1.0f, 1.0f};
    diamondMat.transmission = 1.0f;
    diamondMat.ior = 2.417f;
    diamondMat.dispersion = 0.45f;
    diamondMat.mediumPriority = 10;
    const auto diamondMatId = original.addMaterial(diamondMat);

    rs::scene::Material liquidMat{};
    liquidMat.name = "Nested Liquid";
    liquidMat.albedo = {0.95f, 0.98f, 1.0f};
    liquidMat.transmission = 1.0f;
    liquidMat.ior = 1.333f;
    liquidMat.dispersion = 0.0f; // non-dispersive: must not emit KHR_materials_dispersion
    liquidMat.mediumPriority = -4;
    const auto liquidMatId = original.addMaterial(liquidMat);

    original.addObject(rs::scene::PrimitiveType::Sphere, "DiamondSphere", rs::core::Transform{},
                       diamondMatId);
    original.addObject(rs::scene::PrimitiveType::Box, "LiquidBox", rs::core::Transform{},
                       liquidMatId);

    // 1. Standalone GLB export passes cgltf_validate and emits KHR_materials_dispersion only
    // for materials with dispersion > kExtThreshold.
    const auto glbRes = rs::io::serializeSceneToGlb(original);
    REQUIRE(glbRes.isOk());
    CgltfDataPtr data = parseAndValidateGlb(glbRes.value().glbBytes);

    const uint32_t jsonChunkLen = readLeU32(glbRes.value().glbBytes, 12u);
    const std::string jsonChunk(reinterpret_cast<const char*>(glbRes.value().glbBytes.data() + 20u),
                                jsonChunkLen);
    const auto glbJson = nlohmann::json::parse(jsonChunk);
    REQUIRE(glbJson.contains("extensionsUsed"));
    const auto& extsUsed = glbJson["extensionsUsed"];
    REQUIRE(std::find(extsUsed.begin(), extsUsed.end(), "KHR_materials_dispersion") !=
            extsUsed.end());

    auto findGltfMatIdx = [&](rs::core::MaterialId id) -> uint32_t {
        for (const auto& m : glbRes.value().materials) {
            if (m.materialId == id) {
                return m.gltfMaterialIndex;
            }
        }
        FAIL("MaterialId missing from GLB export mappings");
        return 0u;
    };

    const uint32_t diamondIdx = findGltfMatIdx(diamondMatId);
    const uint32_t liquidIdx = findGltfMatIdx(liquidMatId);

    REQUIRE(data->materials[diamondIdx].has_dispersion != 0);
    REQUIRE(data->materials[diamondIdx].dispersion.dispersion == Catch::Approx(0.45f).margin(kEps));
    REQUIRE(data->materials[liquidIdx].has_dispersion == 0);

    // 2. Full .raysplitter archive round-trip preserves both dispersion and mediumPriority.
    const std::filesystem::path archivePath = tmp.dir / "dispersion_priority.raysplitter";
    REQUIRE(rs::io::saveSceneArchiveToFile(original, archivePath).isOk());

    const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
    REQUIRE(loadedRes.isOk());
    const auto& loaded = loadedRes.value();

    const auto* loadedDiamond = loaded.findMaterial(diamondMatId);
    REQUIRE(loadedDiamond != nullptr);
    REQUIRE(loadedDiamond->dispersion == Catch::Approx(0.45f).margin(kStrictEps));
    REQUIRE(loadedDiamond->mediumPriority == 10);

    const auto* loadedLiquid = loaded.findMaterial(liquidMatId);
    REQUIRE(loadedLiquid != nullptr);
    REQUIRE(loadedLiquid->dispersion == 0.0f);
    REQUIRE(loadedLiquid->mediumPriority == -4);

    // 3. Loading a .raysplitter archive whose studio.json omits material overrides still reads
    // KHR_materials_dispersion directly from embedded scene.glb (mediumPriority defaults to 0).
    {
        const std::string minimalStudio = R"({"archiveVersion":1,"objects":[],"lights":[]})";
        const std::filesystem::path glbOnlyArchive = tmp.dir / "dispersion_glb_only.raysplitter";
        writeZipWithEntries(glbOnlyArchive,
                            {{"scene.glb", std::string(reinterpret_cast<const char*>(
                                                           glbRes.value().glbBytes.data()),
                                                       glbRes.value().glbBytes.size())},
                             {"studio.json", minimalStudio}});

        const auto fbRes = rs::io::loadSceneArchiveFromFile(glbOnlyArchive);
        REQUIRE(fbRes.isOk());
        REQUIRE(fbRes.value().materials().size() == original.materials().size());

        const auto& fbDiamond = fbRes.value().materials()[diamondIdx];
        REQUIRE(fbDiamond.dispersion == Catch::Approx(0.45f).margin(kEps));
        REQUIRE(fbDiamond.mediumPriority == 0);

        const auto& fbLiquid = fbRes.value().materials()[liquidIdx];
        REQUIRE(fbLiquid.dispersion == 0.0f);
        REQUIRE(fbLiquid.mediumPriority == 0);
    }

    // 4. Explicit studio.json overrides supersede scene.glb dispersion and clamp cleanly;
    // non-integer mediumPriority values are rejected.
    {
        const nlohmann::json overrideStudio = {
            {"archiveVersion", 1},
            {"materials",
             nlohmann::json::array({
                 {{"gltfMaterialIndex", diamondIdx}, {"dispersion", 0.0}, {"mediumPriority", 250}},
                 {{"gltfMaterialIndex", liquidIdx}, {"dispersion", 7.5}, {"mediumPriority", -250}},
             })},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path ovPath = tmp.dir / "dispersion_override.raysplitter";
        writeZipWithEntries(ovPath, {{"scene.glb", std::string(reinterpret_cast<const char*>(
                                                                   glbRes.value().glbBytes.data()),
                                                               glbRes.value().glbBytes.size())},
                                     {"studio.json", overrideStudio.dump()}});

        const auto ovRes = rs::io::loadSceneArchiveFromFile(ovPath);
        REQUIRE(ovRes.isOk());
        const auto& ovDiamond = ovRes.value().materials()[diamondIdx];
        REQUIRE(ovDiamond.dispersion == 0.0f);
        REQUIRE(ovDiamond.mediumPriority == 100);

        const auto& ovLiquid = ovRes.value().materials()[liquidIdx];
        REQUIRE(ovLiquid.dispersion == Catch::Approx(5.0f).margin(kEps));
        REQUIRE(ovLiquid.mediumPriority == -100);

        const nlohmann::json badPrioStudio = {
            {"archiveVersion", 1},
            {"materials", nlohmann::json::array({
                              {{"gltfMaterialIndex", diamondIdx}, {"mediumPriority", 1.5}},
                          })},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badPath = tmp.dir / "dispersion_bad_prio.raysplitter";
        writeZipWithEntries(badPath, {{"scene.glb", std::string(reinterpret_cast<const char*>(
                                                                    glbRes.value().glbBytes.data()),
                                                                glbRes.value().glbBytes.size())},
                                      {"studio.json", badPrioStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badPath).isErr());
    }
}

TEST_CASE(".raysplitter archive round-trips, defaults, clamps, and validates subsurface "
          "scattering fields",
          "[io][scene_archive][sss]") {
    TempDirGuard tmp("sss_roundtrip");

    rs::scene::Scene original;

    rs::scene::Material waxMat{};
    waxMat.name = "Warm Wax";
    waxMat.albedo = {0.95f, 0.88f, 0.78f};
    waxMat.roughness = 0.35f;
    waxMat.subsurfaceWeight = 0.85f;
    waxMat.subsurfaceRadius = {1.5f, 0.35f, 0.12f};
    waxMat.subsurfaceAnisotropy = 0.4f;
    const auto waxMatId = original.addMaterial(waxMat);

    rs::scene::Material jadeMat{};
    jadeMat.name = "BackScatter Jade";
    jadeMat.albedo = {0.25f, 0.75f, 0.45f};
    jadeMat.roughness = 0.2f;
    jadeMat.subsurfaceWeight = 0.5f;
    jadeMat.subsurfaceRadius = {0.08f, 0.75f, 0.22f};
    jadeMat.subsurfaceAnisotropy = -0.55f;
    const auto jadeMatId = original.addMaterial(jadeMat);

    original.addObject(rs::scene::PrimitiveType::Sphere, "WaxSphere", rs::core::Transform{},
                       waxMatId);
    original.addObject(rs::scene::PrimitiveType::Box, "JadeBox", rs::core::Transform{}, jadeMatId);

    const auto glbRes = rs::io::serializeSceneToGlb(original);
    REQUIRE(glbRes.isOk());

    auto findGltfMatIdx = [&](rs::core::MaterialId id) -> uint32_t {
        for (const auto& m : glbRes.value().materials) {
            if (m.materialId == id) {
                return m.gltfMaterialIndex;
            }
        }
        FAIL("MaterialId missing from GLB export mappings");
        return 0u;
    };

    const uint32_t waxIdx = findGltfMatIdx(waxMatId);
    const uint32_t jadeIdx = findGltfMatIdx(jadeMatId);

    // 1. Full .raysplitter archive round-trip preserves all SSS fields losslessly.
    const std::filesystem::path archivePath = tmp.dir / "sss_roundtrip.raysplitter";
    REQUIRE(rs::io::saveSceneArchiveToFile(original, archivePath).isOk());

    const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
    REQUIRE(loadedRes.isOk());
    const auto& loaded = loadedRes.value();

    const auto* loadedWax = loaded.findMaterial(waxMatId);
    REQUIRE(loadedWax != nullptr);
    REQUIRE(loadedWax->subsurfaceWeight == Catch::Approx(0.85f).margin(kStrictEps));
    REQUIRE(loadedWax->subsurfaceRadius.x == Catch::Approx(1.5f).margin(kStrictEps));
    REQUIRE(loadedWax->subsurfaceRadius.y == Catch::Approx(0.35f).margin(kStrictEps));
    REQUIRE(loadedWax->subsurfaceRadius.z == Catch::Approx(0.12f).margin(kStrictEps));
    REQUIRE(loadedWax->subsurfaceAnisotropy == Catch::Approx(0.4f).margin(kStrictEps));

    const auto* loadedJade = loaded.findMaterial(jadeMatId);
    REQUIRE(loadedJade != nullptr);
    REQUIRE(loadedJade->subsurfaceWeight == Catch::Approx(0.5f).margin(kStrictEps));
    REQUIRE(loadedJade->subsurfaceRadius.x == Catch::Approx(0.08f).margin(kStrictEps));
    REQUIRE(loadedJade->subsurfaceRadius.y == Catch::Approx(0.75f).margin(kStrictEps));
    REQUIRE(loadedJade->subsurfaceRadius.z == Catch::Approx(0.22f).margin(kStrictEps));
    REQUIRE(loadedJade->subsurfaceAnisotropy == Catch::Approx(-0.55f).margin(kStrictEps));

    // 2. Archive omitting studio.json material overrides defaults SSS parameters cleanly.
    {
        const std::string minimalStudio = R"({"archiveVersion":1,"objects":[],"lights":[]})";
        const std::filesystem::path glbOnlyArchive = tmp.dir / "sss_glb_only.raysplitter";
        writeZipWithEntries(glbOnlyArchive,
                            {{"scene.glb", std::string(reinterpret_cast<const char*>(
                                                           glbRes.value().glbBytes.data()),
                                                       glbRes.value().glbBytes.size())},
                             {"studio.json", minimalStudio}});

        const auto fbRes = rs::io::loadSceneArchiveFromFile(glbOnlyArchive);
        REQUIRE(fbRes.isOk());
        REQUIRE(fbRes.value().materials().size() == original.materials().size());

        const auto& fbWax = fbRes.value().materials()[waxIdx];
        REQUIRE(fbWax.subsurfaceWeight == 0.0f);
        REQUIRE(fbWax.subsurfaceRadius.x == Catch::Approx(1.0f).margin(kEps));
        REQUIRE(fbWax.subsurfaceRadius.y == Catch::Approx(0.2f).margin(kEps));
        REQUIRE(fbWax.subsurfaceRadius.z == Catch::Approx(0.1f).margin(kEps));
        REQUIRE(fbWax.subsurfaceAnisotropy == 0.0f);
    }

    // 3. Explicit studio.json overrides clamp out-of-range SSS values and reject bad types.
    {
        const nlohmann::json overrideStudio = {
            {"archiveVersion", 1},
            {"materials", nlohmann::json::array({
                              {{"gltfMaterialIndex", waxIdx},
                               {"subsurfaceWeight", 2.5},
                               {"subsurfaceRadius", {500.0, 0.0, -3.0}},
                               {"subsurfaceAnisotropy", 1.5}},
                              {{"gltfMaterialIndex", jadeIdx},
                               {"subsurfaceWeight", -0.5},
                               {"subsurfaceRadius", {0.0001, 150.0, 2.5}},
                               {"subsurfaceAnisotropy", -1.5}},
                          })},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path ovPath = tmp.dir / "sss_override.raysplitter";
        writeZipWithEntries(ovPath, {{"scene.glb", std::string(reinterpret_cast<const char*>(
                                                                   glbRes.value().glbBytes.data()),
                                                               glbRes.value().glbBytes.size())},
                                     {"studio.json", overrideStudio.dump()}});

        const auto ovRes = rs::io::loadSceneArchiveFromFile(ovPath);
        REQUIRE(ovRes.isOk());

        const auto& ovWax = ovRes.value().materials()[waxIdx];
        REQUIRE(ovWax.subsurfaceWeight == Catch::Approx(1.0f).margin(kStrictEps));
        REQUIRE(ovWax.subsurfaceRadius.x == Catch::Approx(100.0f).margin(kStrictEps));
        REQUIRE(ovWax.subsurfaceRadius.y == Catch::Approx(0.001f).margin(kStrictEps));
        REQUIRE(ovWax.subsurfaceRadius.z == Catch::Approx(0.001f).margin(kStrictEps));
        REQUIRE(ovWax.subsurfaceAnisotropy == Catch::Approx(0.9f).margin(kStrictEps));

        const auto& ovJade = ovRes.value().materials()[jadeIdx];
        REQUIRE(ovJade.subsurfaceWeight == 0.0f);
        REQUIRE(ovJade.subsurfaceRadius.x == Catch::Approx(0.001f).margin(kStrictEps));
        REQUIRE(ovJade.subsurfaceRadius.y == Catch::Approx(100.0f).margin(kStrictEps));
        REQUIRE(ovJade.subsurfaceRadius.z == Catch::Approx(2.5f).margin(kStrictEps));
        REQUIRE(ovJade.subsurfaceAnisotropy == Catch::Approx(-0.9f).margin(kStrictEps));

        const nlohmann::json badRadiusStudio = {
            {"archiveVersion", 1},
            {"materials", nlohmann::json::array({
                              {{"gltfMaterialIndex", waxIdx}, {"subsurfaceRadius", {1.0, 0.2}}},
                          })},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badPath = tmp.dir / "sss_bad_radius.raysplitter";
        writeZipWithEntries(badPath, {{"scene.glb", std::string(reinterpret_cast<const char*>(
                                                                    glbRes.value().glbBytes.data()),
                                                                glbRes.value().glbBytes.size())},
                                      {"studio.json", badRadiusStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badPath).isErr());
    }

    // 4. Non-finite SSS values fail archive serialization cleanly.
    {
        rs::scene::Scene badScene;
        rs::scene::Material nanMat{};
        nanMat.name = "NanSSS";
        nanMat.subsurfaceRadius = {1.0f, std::nanf(""), 0.1f};
        const auto badMatId = badScene.addMaterial(std::move(nanMat));
        badScene.addObject(rs::scene::PrimitiveType::Sphere, "S", rs::core::Transform{}, badMatId);
        REQUIRE(rs::io::saveSceneArchiveToFile(badScene, tmp.dir / "sss_nan.raysplitter").isErr());
    }
}

TEST_CASE(".raysplitter archive round-trips, defaults, clamps, and validates PathTracer "
          "volumetric fields",
          "[io][scene_archive][volumetric]") {
    TempDirGuard tmp("pt_volumetric_roundtrip");

    rs::scene::Scene original;
    original.addObject(rs::scene::PrimitiveType::Sphere, "S");
    auto& pt = original.renderSettings().pathTracer;
    pt.enableVolumetricFog = true;
    pt.volumeScatterAlbedo = {0.68f, 0.77f, 0.91f};
    pt.volumeAnisotropy = -0.45f;
    pt.volumeHeightFalloff = 1.35f;
    pt.volumeBaseHeight = -12.5f;
    pt.volumeNoiseStrength = 0.75f;
    pt.volumeNoiseScale = 3.25f;
    pt.maxVolumeBounces = 11u;

    const auto glbRes = rs::io::serializeSceneToGlb(original);
    REQUIRE(glbRes.isOk());
    const std::string glbStr(reinterpret_cast<const char*>(glbRes.value().glbBytes.data()),
                             glbRes.value().glbBytes.size());

    // 1. Full archive round-trip preserves all 8 volumetric fields losslessly.
    {
        const std::filesystem::path archivePath = tmp.dir / "pt_vol_full.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(original, archivePath).isOk());

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableVolumetricFog == true);
        REQUIRE(lpt.volumeScatterAlbedo.x == Catch::Approx(0.68f).margin(kStrictEps));
        REQUIRE(lpt.volumeScatterAlbedo.y == Catch::Approx(0.77f).margin(kStrictEps));
        REQUIRE(lpt.volumeScatterAlbedo.z == Catch::Approx(0.91f).margin(kStrictEps));
        REQUIRE(lpt.volumeAnisotropy == Catch::Approx(-0.45f).margin(kStrictEps));
        REQUIRE(lpt.volumeHeightFalloff == Catch::Approx(1.35f).margin(kStrictEps));
        REQUIRE(lpt.volumeBaseHeight == Catch::Approx(-12.5f).margin(kStrictEps));
        REQUIRE(lpt.volumeNoiseStrength == Catch::Approx(0.75f).margin(kStrictEps));
        REQUIRE(lpt.volumeNoiseScale == Catch::Approx(3.25f).margin(kStrictEps));
        REQUIRE(lpt.maxVolumeBounces == 11u);
    }

    // 2. Older archive omitting volumetric fields under pathTracer loads with exact safe defaults.
    {
        const std::string legacyStudio =
            R"({"archiveVersion":1,"renderSettings":{"enableVolumetricFog":true,"pathTracer":{"samplesPerPixel":64}},"objects":[],"lights":[]})";
        const std::filesystem::path legacyPath = tmp.dir / "pt_vol_omitted.raysplitter";
        writeZipWithEntries(legacyPath, {{"scene.glb", glbStr}, {"studio.json", legacyStudio}});

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(legacyPath);
        REQUIRE(loadedRes.isOk());
        const rs::scene::PathTracerSettings defaults{};
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(loadedRes.value().renderSettings().whitted.enableVolumetricFog == true);
        REQUIRE(lpt.enableVolumetricFog == defaults.enableVolumetricFog);
        REQUIRE(lpt.volumeScatterAlbedo.x ==
                Catch::Approx(defaults.volumeScatterAlbedo.x).margin(kStrictEps));
        REQUIRE(lpt.volumeScatterAlbedo.y ==
                Catch::Approx(defaults.volumeScatterAlbedo.y).margin(kStrictEps));
        REQUIRE(lpt.volumeScatterAlbedo.z ==
                Catch::Approx(defaults.volumeScatterAlbedo.z).margin(kStrictEps));
        REQUIRE(lpt.volumeAnisotropy ==
                Catch::Approx(defaults.volumeAnisotropy).margin(kStrictEps));
        REQUIRE(lpt.volumeHeightFalloff ==
                Catch::Approx(defaults.volumeHeightFalloff).margin(kStrictEps));
        REQUIRE(lpt.volumeBaseHeight ==
                Catch::Approx(defaults.volumeBaseHeight).margin(kStrictEps));
        REQUIRE(lpt.volumeNoiseStrength ==
                Catch::Approx(defaults.volumeNoiseStrength).margin(kStrictEps));
        REQUIRE(lpt.volumeNoiseScale ==
                Catch::Approx(defaults.volumeNoiseScale).margin(kStrictEps));
        REQUIRE(lpt.maxVolumeBounces == defaults.maxVolumeBounces);
    }

    // 3. Out-of-range volumetric values clamp safely and bad types fail cleanly.
    {
        const nlohmann::json highStudio = {
            {"archiveVersion", 1},
            {"renderSettings",
             {{"pathTracer",
               {{"enableVolumetricFog", true},
                {"volumeScatterAlbedo", {2.0, -0.5, 1.5}},
                {"volumeAnisotropy", 1.8},
                {"volumeHeightFalloff", 99.0},
                {"volumeBaseHeight", 2500.0},
                {"volumeNoiseStrength", 3.0},
                {"volumeNoiseScale", 500.0},
                {"maxVolumeBounces", 99}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path highPath = tmp.dir / "pt_vol_clamp_high.raysplitter";
        writeZipWithEntries(highPath, {{"scene.glb", glbStr}, {"studio.json", highStudio.dump()}});

        const auto highRes = rs::io::loadSceneArchiveFromFile(highPath);
        REQUIRE(highRes.isOk());
        const auto& hpt = highRes.value().renderSettings().pathTracer;
        REQUIRE(hpt.volumeScatterAlbedo.x == Catch::Approx(0.99f).margin(kStrictEps));
        REQUIRE(hpt.volumeScatterAlbedo.y == Catch::Approx(0.0f).margin(kStrictEps));
        REQUIRE(hpt.volumeScatterAlbedo.z == Catch::Approx(0.99f).margin(kStrictEps));
        REQUIRE(hpt.volumeAnisotropy == Catch::Approx(0.9f).margin(kStrictEps));
        REQUIRE(hpt.volumeHeightFalloff == Catch::Approx(5.0f).margin(kStrictEps));
        REQUIRE(hpt.volumeBaseHeight == Catch::Approx(1000.0f).margin(kStrictEps));
        REQUIRE(hpt.volumeNoiseStrength == Catch::Approx(1.0f).margin(kStrictEps));
        REQUIRE(hpt.volumeNoiseScale == Catch::Approx(50.0f).margin(kStrictEps));
        REQUIRE(hpt.maxVolumeBounces == 16u);

        const nlohmann::json lowStudio = {
            {"archiveVersion", 1},
            {"renderSettings",
             {{"pathTracer",
               {{"volumeAnisotropy", -2.5},
                {"volumeHeightFalloff", -1.0},
                {"volumeBaseHeight", -5000.0},
                {"volumeNoiseStrength", -0.5},
                {"volumeNoiseScale", 0.0},
                {"maxVolumeBounces", 0}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path lowPath = tmp.dir / "pt_vol_clamp_low.raysplitter";
        writeZipWithEntries(lowPath, {{"scene.glb", glbStr}, {"studio.json", lowStudio.dump()}});

        const auto lowRes = rs::io::loadSceneArchiveFromFile(lowPath);
        REQUIRE(lowRes.isOk());
        const auto& lpt = lowRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.volumeAnisotropy == Catch::Approx(-0.9f).margin(kStrictEps));
        REQUIRE(lpt.volumeHeightFalloff == Catch::Approx(0.0f).margin(kStrictEps));
        REQUIRE(lpt.volumeBaseHeight == Catch::Approx(-1000.0f).margin(kStrictEps));
        REQUIRE(lpt.volumeNoiseStrength == Catch::Approx(0.0f).margin(kStrictEps));
        REQUIRE(lpt.volumeNoiseScale == Catch::Approx(0.01f).margin(kStrictEps));
        REQUIRE(lpt.maxVolumeBounces == 1u);

        const nlohmann::json badStudio = {
            {"archiveVersion", 1},
            {"renderSettings", {{"pathTracer", {{"volumeScatterAlbedo", {0.5, 0.5}}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badPath = tmp.dir / "pt_vol_bad_albedo.raysplitter";
        writeZipWithEntries(badPath, {{"scene.glb", glbStr}, {"studio.json", badStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badPath).isErr());
    }

    // 4. Non-finite volumetric values fail archive serialization cleanly.
    {
        rs::scene::Scene badScene;
        badScene.renderSettings().pathTracer.volumeAnisotropy = std::nanf("");
        REQUIRE(
            rs::io::saveSceneArchiveToFile(badScene, tmp.dir / "pt_vol_nan.raysplitter").isErr());
    }
}

TEST_CASE(".raysplitter archive round-trips, defaults, clamps, and validates PathTracer "
          "caustic photon map fields",
          "[io][scene_archive][caustics]") {
    TempDirGuard tmp("pt_caustics_roundtrip");

    rs::scene::Scene original;
    original.addObject(rs::scene::PrimitiveType::Sphere, "S");
    auto& pt = original.renderSettings().pathTracer;
    pt.enableCaustics = true;
    pt.causticPhotonCount = 350000u;
    pt.causticGatherRadius = 0.14f;
    pt.causticIntensity = 1.65f;

    const auto glbRes = rs::io::serializeSceneToGlb(original);
    REQUIRE(glbRes.isOk());
    const std::string glbStr(reinterpret_cast<const char*>(glbRes.value().glbBytes.data()),
                             glbRes.value().glbBytes.size());

    // 1. Full archive round-trip preserves all 4 caustic fields losslessly.
    {
        const std::filesystem::path archivePath = tmp.dir / "pt_caustics_full.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(original, archivePath).isOk());

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableCaustics == true);
        REQUIRE(lpt.causticPhotonCount == 350000u);
        REQUIRE(lpt.causticGatherRadius == Catch::Approx(0.14f).margin(kStrictEps));
        REQUIRE(lpt.causticIntensity == Catch::Approx(1.65f).margin(kStrictEps));
    }

    // 2. Older archive omitting caustic fields under pathTracer loads with exact safe defaults.
    {
        const std::string legacyStudio =
            R"({"archiveVersion":1,"renderSettings":{"enableCaustics":true,"pathTracer":{"samplesPerPixel":64}},"objects":[],"lights":[]})";
        const std::filesystem::path legacyPath = tmp.dir / "pt_caustics_omitted.raysplitter";
        writeZipWithEntries(legacyPath, {{"scene.glb", glbStr}, {"studio.json", legacyStudio}});

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(legacyPath);
        REQUIRE(loadedRes.isOk());
        const rs::scene::PathTracerSettings defaults{};
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableCaustics == defaults.enableCaustics);
        REQUIRE(lpt.causticPhotonCount == defaults.causticPhotonCount);
        REQUIRE(lpt.causticGatherRadius ==
                Catch::Approx(defaults.causticGatherRadius).margin(kStrictEps));
        REQUIRE(lpt.causticIntensity ==
                Catch::Approx(defaults.causticIntensity).margin(kStrictEps));
    }

    // 3. Out-of-range caustic values clamp safely and bad types fail cleanly.
    {
        const nlohmann::json highStudio = {
            {"archiveVersion", 1},
            {"renderSettings",
             {{"pathTracer",
               {{"enableCaustics", true},
                {"causticPhotonCount", 5000000},
                {"causticGatherRadius", 10.0},
                {"causticIntensity", 9.5}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path highPath = tmp.dir / "pt_caustics_clamp_high.raysplitter";
        writeZipWithEntries(highPath, {{"scene.glb", glbStr}, {"studio.json", highStudio.dump()}});

        const auto highRes = rs::io::loadSceneArchiveFromFile(highPath);
        REQUIRE(highRes.isOk());
        const auto& hpt = highRes.value().renderSettings().pathTracer;
        REQUIRE(hpt.enableCaustics == true);
        REQUIRE(hpt.causticPhotonCount == 2000000u);
        REQUIRE(hpt.causticGatherRadius == Catch::Approx(2.0f).margin(kStrictEps));
        REQUIRE(hpt.causticIntensity == Catch::Approx(5.0f).margin(kStrictEps));

        const nlohmann::json lowStudio = {
            {"archiveVersion", 1},
            {"renderSettings",
             {{"pathTracer",
               {{"causticPhotonCount", 0},
                {"causticGatherRadius", -0.5},
                {"causticIntensity", -1.0}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path lowPath = tmp.dir / "pt_caustics_clamp_low.raysplitter";
        writeZipWithEntries(lowPath, {{"scene.glb", glbStr}, {"studio.json", lowStudio.dump()}});

        const auto lowRes = rs::io::loadSceneArchiveFromFile(lowPath);
        REQUIRE(lowRes.isOk());
        const auto& lpt = lowRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.causticPhotonCount == 1000u);
        REQUIRE(lpt.causticGatherRadius == Catch::Approx(0.005f).margin(kStrictEps));
        REQUIRE(lpt.causticIntensity == Catch::Approx(0.0f).margin(kStrictEps));

        const nlohmann::json badTypeStudio = {
            {"archiveVersion", 1},
            {"renderSettings", {{"pathTracer", {{"enableCaustics", "yes"}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badTypePath = tmp.dir / "pt_caustics_bad_type.raysplitter";
        writeZipWithEntries(badTypePath,
                            {{"scene.glb", glbStr}, {"studio.json", badTypeStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badTypePath).isErr());

        const nlohmann::json badCountStudio = {
            {"archiveVersion", 1},
            {"renderSettings", {{"pathTracer", {{"causticPhotonCount", -5}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badCountPath = tmp.dir / "pt_caustics_bad_count.raysplitter";
        writeZipWithEntries(badCountPath,
                            {{"scene.glb", glbStr}, {"studio.json", badCountStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badCountPath).isErr());
    }

    // 4. Non-finite caustic values fail archive serialization cleanly.
    {
        rs::scene::Scene badScene;
        badScene.renderSettings().pathTracer.causticGatherRadius = std::nanf("");
        REQUIRE(rs::io::saveSceneArchiveToFile(badScene, tmp.dir / "pt_caustics_nan.raysplitter")
                    .isErr());
    }
    {
        rs::scene::Scene badScene;
        badScene.renderSettings().pathTracer.causticIntensity =
            std::numeric_limits<float>::infinity();
        REQUIRE(rs::io::saveSceneArchiveToFile(badScene, tmp.dir / "pt_caustics_inf.raysplitter")
                    .isErr());
    }
}

TEST_CASE(".raysplitter archive round-trips, defaults, clamps, and validates PathTracer "
          "ReSTIR DI fields",
          "[io][scene_archive][restir]") {
    TempDirGuard tmp("pt_restir_di_roundtrip");

    rs::scene::Scene original;
    original.addObject(rs::scene::PrimitiveType::Sphere, "S");
    auto& pt = original.renderSettings().pathTracer;
    pt.enableRestirDi = true;
    pt.restirCandidates = 32u;
    pt.restirSpatialPasses = 2u;

    const auto glbRes = rs::io::serializeSceneToGlb(original);
    REQUIRE(glbRes.isOk());
    const std::string glbStr(reinterpret_cast<const char*>(glbRes.value().glbBytes.data()),
                             glbRes.value().glbBytes.size());

    // 1. Full archive round-trip preserves all 3 ReSTIR DI fields losslessly.
    {
        const std::filesystem::path archivePath = tmp.dir / "pt_restir_full.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(original, archivePath).isOk());

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableRestirDi == true);
        REQUIRE(lpt.restirCandidates == 32u);
        REQUIRE(lpt.restirSpatialPasses == 2u);
    }

    // 2. Older archive omitting ReSTIR DI fields under pathTracer loads with exact safe defaults.
    {
        const std::string legacyStudio =
            R"({"archiveVersion":1,"renderSettings":{"enableRestirDi":true,"pathTracer":{"samplesPerPixel":64}},"objects":[],"lights":[]})";
        const std::filesystem::path legacyPath = tmp.dir / "pt_restir_omitted.raysplitter";
        writeZipWithEntries(legacyPath, {{"scene.glb", glbStr}, {"studio.json", legacyStudio}});

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(legacyPath);
        REQUIRE(loadedRes.isOk());
        const rs::scene::PathTracerSettings defaults{};
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enableRestirDi == defaults.enableRestirDi);
        REQUIRE(lpt.restirCandidates == defaults.restirCandidates);
        REQUIRE(lpt.restirSpatialPasses == defaults.restirSpatialPasses);
    }

    // 3. Out-of-range ReSTIR DI values clamp safely and bad types fail cleanly.
    {
        const nlohmann::json highStudio = {
            {"archiveVersion", 1},
            {"renderSettings",
             {{"pathTracer",
               {{"enableRestirDi", true},
                {"restirCandidates", 256},
                {"restirSpatialPasses", 12}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path highPath = tmp.dir / "pt_restir_clamp_high.raysplitter";
        writeZipWithEntries(highPath, {{"scene.glb", glbStr}, {"studio.json", highStudio.dump()}});

        const auto highRes = rs::io::loadSceneArchiveFromFile(highPath);
        REQUIRE(highRes.isOk());
        const auto& hpt = highRes.value().renderSettings().pathTracer;
        REQUIRE(hpt.enableRestirDi == true);
        REQUIRE(hpt.restirCandidates == 64u);
        REQUIRE(hpt.restirSpatialPasses == 3u);

        const nlohmann::json lowStudio = {
            {"archiveVersion", 1},
            {"renderSettings",
             {{"pathTracer", {{"restirCandidates", 1}, {"restirSpatialPasses", 0}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path lowPath = tmp.dir / "pt_restir_clamp_low.raysplitter";
        writeZipWithEntries(lowPath, {{"scene.glb", glbStr}, {"studio.json", lowStudio.dump()}});

        const auto lowRes = rs::io::loadSceneArchiveFromFile(lowPath);
        REQUIRE(lowRes.isOk());
        const auto& lpt = lowRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.restirCandidates == 4u);
        REQUIRE(lpt.restirSpatialPasses == 0u);

        const nlohmann::json badTypeStudio = {
            {"archiveVersion", 1},
            {"renderSettings", {{"pathTracer", {{"enableRestirDi", "yes"}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badTypePath = tmp.dir / "pt_restir_bad_type.raysplitter";
        writeZipWithEntries(badTypePath,
                            {{"scene.glb", glbStr}, {"studio.json", badTypeStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badTypePath).isErr());

        const nlohmann::json badCandidatesStudio = {
            {"archiveVersion", 1},
            {"renderSettings", {{"pathTracer", {{"restirCandidates", -4}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badCandPath = tmp.dir / "pt_restir_bad_candidates.raysplitter";
        writeZipWithEntries(badCandPath,
                            {{"scene.glb", glbStr}, {"studio.json", badCandidatesStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badCandPath).isErr());

        const nlohmann::json badPassesStudio = {
            {"archiveVersion", 1},
            {"renderSettings", {{"pathTracer", {{"restirSpatialPasses", 1.5}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badPassesPath = tmp.dir / "pt_restir_bad_passes.raysplitter";
        writeZipWithEntries(badPassesPath,
                            {{"scene.glb", glbStr}, {"studio.json", badPassesStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badPassesPath).isErr());
    }
}

TEST_CASE(".raysplitter archive round-trips, defaults, clamps, and validates PathTracer "
          "online path guiding fields",
          "[io][scene_archive][path_guiding]") {
    TempDirGuard tmp("pt_path_guiding_roundtrip");

    rs::scene::Scene original;
    original.addObject(rs::scene::PrimitiveType::Sphere, "S");
    auto& pt = original.renderSettings().pathTracer;
    pt.enablePathGuiding = true;
    pt.guidingProbability = 0.65f;
    pt.guidingTrainingSpp = 8u;

    const auto glbRes = rs::io::serializeSceneToGlb(original);
    REQUIRE(glbRes.isOk());
    const std::string glbStr(reinterpret_cast<const char*>(glbRes.value().glbBytes.data()),
                             glbRes.value().glbBytes.size());

    // 1. Full archive round-trip preserves all 3 path guiding fields losslessly.
    {
        const std::filesystem::path archivePath = tmp.dir / "pt_path_guiding_full.raysplitter";
        REQUIRE(rs::io::saveSceneArchiveToFile(original, archivePath).isOk());

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loadedRes.isOk());
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enablePathGuiding == true);
        REQUIRE(lpt.guidingProbability == Catch::Approx(0.65f).margin(kStrictEps));
        REQUIRE(lpt.guidingTrainingSpp == 8u);
    }

    // 2. Older archive omitting path guiding fields under pathTracer loads with exact safe
    // defaults.
    {
        const std::string legacyStudio =
            R"({"archiveVersion":1,"renderSettings":{"enablePathGuiding":true,"pathTracer":{"samplesPerPixel":64}},"objects":[],"lights":[]})";
        const std::filesystem::path legacyPath = tmp.dir / "pt_path_guiding_omitted.raysplitter";
        writeZipWithEntries(legacyPath, {{"scene.glb", glbStr}, {"studio.json", legacyStudio}});

        const auto loadedRes = rs::io::loadSceneArchiveFromFile(legacyPath);
        REQUIRE(loadedRes.isOk());
        const rs::scene::PathTracerSettings defaults{};
        const auto& lpt = loadedRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.enablePathGuiding == defaults.enablePathGuiding);
        REQUIRE(lpt.guidingProbability ==
                Catch::Approx(defaults.guidingProbability).margin(kStrictEps));
        REQUIRE(lpt.guidingTrainingSpp == defaults.guidingTrainingSpp);
    }

    // 3. Out-of-range path guiding values clamp safely and bad types fail cleanly.
    {
        const nlohmann::json highStudio = {
            {"archiveVersion", 1},
            {"renderSettings",
             {{"pathTracer",
               {{"enablePathGuiding", true},
                {"guidingProbability", 2.5},
                {"guidingTrainingSpp", 64}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path highPath = tmp.dir / "pt_path_guiding_clamp_high.raysplitter";
        writeZipWithEntries(highPath, {{"scene.glb", glbStr}, {"studio.json", highStudio.dump()}});

        const auto highRes = rs::io::loadSceneArchiveFromFile(highPath);
        REQUIRE(highRes.isOk());
        const auto& hpt = highRes.value().renderSettings().pathTracer;
        REQUIRE(hpt.enablePathGuiding == true);
        REQUIRE(hpt.guidingProbability == Catch::Approx(0.85f).margin(kStrictEps));
        REQUIRE(hpt.guidingTrainingSpp == 16u);

        const nlohmann::json lowStudio = {
            {"archiveVersion", 1},
            {"renderSettings",
             {{"pathTracer", {{"guidingProbability", -0.5}, {"guidingTrainingSpp", 0}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path lowPath = tmp.dir / "pt_path_guiding_clamp_low.raysplitter";
        writeZipWithEntries(lowPath, {{"scene.glb", glbStr}, {"studio.json", lowStudio.dump()}});

        const auto lowRes = rs::io::loadSceneArchiveFromFile(lowPath);
        REQUIRE(lowRes.isOk());
        const auto& lpt = lowRes.value().renderSettings().pathTracer;
        REQUIRE(lpt.guidingProbability == Catch::Approx(0.1f).margin(kStrictEps));
        REQUIRE(lpt.guidingTrainingSpp == 1u);

        const nlohmann::json badTypeStudio = {
            {"archiveVersion", 1},
            {"renderSettings", {{"pathTracer", {{"enablePathGuiding", "yes"}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badTypePath = tmp.dir / "pt_path_guiding_bad_type.raysplitter";
        writeZipWithEntries(badTypePath,
                            {{"scene.glb", glbStr}, {"studio.json", badTypeStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badTypePath).isErr());

        const nlohmann::json badProbStudio = {
            {"archiveVersion", 1},
            {"renderSettings", {{"pathTracer", {{"guidingProbability", "0.5"}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badProbPath = tmp.dir / "pt_path_guiding_bad_prob.raysplitter";
        writeZipWithEntries(badProbPath,
                            {{"scene.glb", glbStr}, {"studio.json", badProbStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badProbPath).isErr());

        const nlohmann::json badSppNegStudio = {
            {"archiveVersion", 1},
            {"renderSettings", {{"pathTracer", {{"guidingTrainingSpp", -2}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badSppNegPath =
            tmp.dir / "pt_path_guiding_bad_spp_neg.raysplitter";
        writeZipWithEntries(badSppNegPath,
                            {{"scene.glb", glbStr}, {"studio.json", badSppNegStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badSppNegPath).isErr());

        const nlohmann::json badSppFloatStudio = {
            {"archiveVersion", 1},
            {"renderSettings", {{"pathTracer", {{"guidingTrainingSpp", 2.5}}}}},
            {"objects", nlohmann::json::array()},
            {"lights", nlohmann::json::array()},
        };
        const std::filesystem::path badSppFloatPath =
            tmp.dir / "pt_path_guiding_bad_spp_float.raysplitter";
        writeZipWithEntries(badSppFloatPath,
                            {{"scene.glb", glbStr}, {"studio.json", badSppFloatStudio.dump()}});
        REQUIRE(rs::io::loadSceneArchiveFromFile(badSppFloatPath).isErr());
    }

    // 4. Non-finite path guiding values fail archive serialization cleanly.
    {
        rs::scene::Scene badScene;
        badScene.renderSettings().pathTracer.guidingProbability = std::nanf("");
        REQUIRE(
            rs::io::saveSceneArchiveToFile(badScene, tmp.dir / "pt_path_guiding_nan.raysplitter")
                .isErr());
    }
    {
        rs::scene::Scene badScene;
        badScene.renderSettings().pathTracer.guidingProbability =
            std::numeric_limits<float>::infinity();
        REQUIRE(
            rs::io::saveSceneArchiveToFile(badScene, tmp.dir / "pt_path_guiding_inf.raysplitter")
                .isErr());
    }
}

TEST_CASE("Scene Archive round-trips pluggable denoiserBackend and validates inputs",
          "[io][scene_archive][pathtracer][denoiser]") {
    using rs::scene::DenoiserBackend;
    TempDirGuard tmp("rs_archive_denoiser");

    for (const DenoiserBackend backend :
         {DenoiserBackend::Svgf, DenoiserBackend::MetalFx, DenoiserBackend::Oidn}) {
        rs::scene::Scene src;
        src.renderSettings().pathTracer.enableDenoise = true;
        src.renderSettings().pathTracer.denoiserBackend = backend;

        const std::filesystem::path archivePath =
            tmp.dir / ("denoiser_" + std::to_string(static_cast<int>(backend)) + ".raysplitter");
        REQUIRE(rs::io::saveSceneArchiveToFile(src, archivePath).isOk());

        const auto loaded = rs::io::loadSceneArchiveFromFile(archivePath);
        REQUIRE(loaded.isOk());
        REQUIRE(loaded.value().renderSettings().pathTracer.enableDenoise == true);
        REQUIRE(loaded.value().renderSettings().pathTracer.denoiserBackend == backend);
    }

    // Invalid denoiserBackend rejected cleanly
    rs::scene::Scene emptyScene;
    const auto glbRes = rs::io::serializeSceneToGlb(emptyScene);
    REQUIRE(glbRes.isOk());
    const std::string glbStr(reinterpret_cast<const char*>(glbRes.value().glbBytes.data()),
                             glbRes.value().glbBytes.size());

    const nlohmann::json badBackend = {
        {"archiveVersion", 1},
        {"renderSettings", {{"pathTracer", {{"denoiserBackend", "nonexistent"}}}}},
        {"objects", nlohmann::json::array()},
        {"lights", nlohmann::json::array()},
    };
    const std::filesystem::path badPath = tmp.dir / "bad_denoiser.raysplitter";
    writeZipWithEntries(badPath, {{"scene.glb", glbStr}, {"studio.json", badBackend.dump()}});
    REQUIRE(rs::io::loadSceneArchiveFromFile(badPath).isErr());
}
