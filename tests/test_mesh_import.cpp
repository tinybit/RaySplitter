#include "io/image_io.hpp"
#include "io/mesh_import.hpp"
#include "io/recent_files.hpp"
#include "io/scene_json.hpp"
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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <glm/glm.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr double kEps = 1e-4;

struct TempDirGuard {
    std::filesystem::path dir;

    explicit TempDirGuard(std::string_view tag) {
        static std::atomic<uint64_t> s_seq{0};
        const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
        const uint64_t seq = s_seq.fetch_add(1, std::memory_order_relaxed);
        dir = std::filesystem::temp_directory_path() /
              ("raysplitter_mesh_test_" + std::string(tag) + "_" + std::to_string(ticks) + "_" +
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

void writeTextFile(const std::filesystem::path& path, std::string_view text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    REQUIRE(static_cast<bool>(out));
}

void writeBinaryFile(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    REQUIRE(static_cast<bool>(out));
}

std::vector<uint8_t> readBinaryFileBytes(const std::filesystem::path& path) {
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

void appendLeU32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void appendBytes(std::vector<uint8_t>& out, const void* src, size_t size) {
    const auto* ptr = static_cast<const uint8_t*>(src);
    out.insert(out.end(), ptr, ptr + size);
}

void writeTestPng(const std::filesystem::path& path) {
    // 4x4 RGBA8 PNG: top 2 rows bright red (255, 0, 0, 255), bottom 2 rows bright blue (0, 0, 255).
    constexpr uint32_t kWidth = 4;
    constexpr uint32_t kHeight = 4;
    std::vector<uint8_t> rgba(static_cast<size_t>(kWidth) * kHeight * 4u, 0u);
    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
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

    // One shape containing 2 quads (triangulated into 4 triangles) across 2 materials.
    // Quad 1 lies in z = 0 (x in [0, 2], y in [1, 3]) with UVs (0,0)-(1,1) and NO explicit vn
    // so finalize() generates smooth normals & tangents.
    // Quad 2 lies in z = 1 (x in [0, 2], y in [1, 3]) with MatGlass.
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

void writeTwoNodeCubeGlb(const std::filesystem::path& dir, const std::filesystem::path& glbPath) {
    // Generate a valid 4x4 PNG to embed inside the GLB binary chunk.
    const std::filesystem::path tempPng = dir / "embedded_albedo_src.png";
    writeTestPng(tempPng);
    const std::vector<uint8_t> pngBytes = readBinaryFileBytes(tempPng);

    // 24-vertex unit cube [-0.5, +0.5]^3 (6 faces * 4 verts, 12 triangles = 36 uint16 indices).
    struct FaceDef {
        glm::vec3 normal;
        std::array<glm::vec3, 4> corners;
    };
    const std::array<FaceDef, 6> faces = {{
        {{0.0f, 0.0f, 1.0f},
         {{{-0.5f, -0.5f, 0.5f}, {0.5f, -0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {-0.5f, 0.5f, 0.5f}}}},
        {{0.0f, 0.0f, -1.0f},
         {{{0.5f, -0.5f, -0.5f},
           {-0.5f, -0.5f, -0.5f},
           {-0.5f, 0.5f, -0.5f},
           {0.5f, 0.5f, -0.5f}}}},
        {{1.0f, 0.0f, 0.0f},
         {{{0.5f, -0.5f, 0.5f}, {0.5f, -0.5f, -0.5f}, {0.5f, 0.5f, -0.5f}, {0.5f, 0.5f, 0.5f}}}},
        {{-1.0f, 0.0f, 0.0f},
         {{{-0.5f, -0.5f, -0.5f},
           {-0.5f, -0.5f, 0.5f},
           {-0.5f, 0.5f, 0.5f},
           {-0.5f, 0.5f, -0.5f}}}},
        {{0.0f, 1.0f, 0.0f},
         {{{-0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, -0.5f}, {-0.5f, 0.5f, -0.5f}}}},
        {{0.0f, -1.0f, 0.0f},
         {{{-0.5f, -0.5f, -0.5f},
           {0.5f, -0.5f, -0.5f},
           {0.5f, -0.5f, 0.5f},
           {-0.5f, -0.5f, 0.5f}}}},
    }};

    const std::array<glm::vec2, 4> faceUvs = {
        {{0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}}};

    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> texCoords;
    std::vector<uint16_t> indices;
    positions.reserve(24u * 3u);
    normals.reserve(24u * 3u);
    texCoords.reserve(24u * 2u);
    indices.reserve(36u);

    for (size_t f = 0; f < faces.size(); ++f) {
        const auto base = static_cast<uint16_t>(f * 4u);
        for (size_t c = 0; c < 4u; ++c) {
            positions.push_back(faces[f].corners[c].x);
            positions.push_back(faces[f].corners[c].y);
            positions.push_back(faces[f].corners[c].z);
            normals.push_back(faces[f].normal.x);
            normals.push_back(faces[f].normal.y);
            normals.push_back(faces[f].normal.z);
            texCoords.push_back(faceUvs[c].x);
            texCoords.push_back(faceUvs[c].y);
        }
        indices.push_back(static_cast<uint16_t>(base + 0u));
        indices.push_back(static_cast<uint16_t>(base + 1u));
        indices.push_back(static_cast<uint16_t>(base + 2u));
        indices.push_back(static_cast<uint16_t>(base + 0u));
        indices.push_back(static_cast<uint16_t>(base + 2u));
        indices.push_back(static_cast<uint16_t>(base + 3u));
    }

    std::vector<uint8_t> binData;
    const size_t posOffset = binData.size();
    const size_t posByteLen = positions.size() * sizeof(float);
    appendBytes(binData, positions.data(), posByteLen);

    const size_t normOffset = binData.size();
    const size_t normByteLen = normals.size() * sizeof(float);
    appendBytes(binData, normals.data(), normByteLen);

    const size_t uvOffset = binData.size();
    const size_t uvByteLen = texCoords.size() * sizeof(float);
    appendBytes(binData, texCoords.data(), uvByteLen);

    const size_t idxOffset = binData.size();
    const size_t idxByteLen = indices.size() * sizeof(uint16_t);
    appendBytes(binData, indices.data(), idxByteLen);

    while ((binData.size() % 4u) != 0u) {
        binData.push_back(0u);
    }
    const size_t imgOffset = binData.size();
    const size_t imgByteLen = pngBytes.size();
    appendBytes(binData, pngBytes.data(), imgByteLen);

    while ((binData.size() % 4u) != 0u) {
        binData.push_back(0u);
    }

    nlohmann::json gltf = {
        {"asset", {{"version", "2.0"}, {"generator", "RaySplitterTest"}}},
        {"extensionsUsed", {"KHR_materials_ior", "KHR_materials_transmission"}},
        {"scene", 0},
        {"scenes", nlohmann::json::array({{{"nodes", {0}}}})},
        {"nodes", nlohmann::json::array({
                      {
                          {"name", "ParentCube"},
                          {"mesh", 0},
                          {"translation", {2.0, 1.0, -1.0}},
                          {"children", {1}},
                      },
                      {
                          {"name", "ChildCube"},
                          {"mesh", 0},
                          {"translation", {0.0, 3.0, 0.0}},
                          {"scale", {0.5, 0.5, 0.5}},
                      },
                  })},
        {"meshes",
         nlohmann::json::array({
             {
                 {"name", "UnitCube"},
                 {"primitives",
                  nlohmann::json::array({
                      {
                          {"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}},
                          {"indices", 3},
                          {"material", 0},
                          {"mode", 4},
                      },
                  })},
             },
         })},
        {"materials", nlohmann::json::array({
                          {
                              {"name", "BrushedCopper"},
                              {"pbrMetallicRoughness",
                               {
                                   {"baseColorFactor", {0.9, 0.5, 0.3, 1.0}},
                                   {"metallicFactor", 0.8},
                                   {"roughnessFactor", 0.25},
                                   {"baseColorTexture", {{"index", 0}}},
                               }},
                              {"emissiveFactor", {0.05, 0.02, 0.0}},
                              {"extensions",
                               {
                                   {"KHR_materials_ior", {{"ior", 1.6}}},
                                   {"KHR_materials_transmission", {{"transmissionFactor", 0.15}}},
                               }},
                          },
                      })},
        {"textures", nlohmann::json::array({{{"source", 0}, {"name", "EmbeddedAlbedoTex"}}})},
        {"images",
         nlohmann::json::array({
             {{"bufferView", 4}, {"mimeType", "image/png"}, {"name", "EmbeddedAlbedoImg"}},
         })},
        {"buffers", nlohmann::json::array({{{"byteLength", binData.size()}}})},
        {"bufferViews", nlohmann::json::array({
                            {{"buffer", 0},
                             {"byteOffset", posOffset},
                             {"byteLength", posByteLen},
                             {"target", 34962}},
                            {{"buffer", 0},
                             {"byteOffset", normOffset},
                             {"byteLength", normByteLen},
                             {"target", 34962}},
                            {{"buffer", 0},
                             {"byteOffset", uvOffset},
                             {"byteLength", uvByteLen},
                             {"target", 34962}},
                            {{"buffer", 0},
                             {"byteOffset", idxOffset},
                             {"byteLength", idxByteLen},
                             {"target", 34963}},
                            {{"buffer", 0}, {"byteOffset", imgOffset}, {"byteLength", imgByteLen}},
                        })},
        {"accessors",
         nlohmann::json::array({
             {{"bufferView", 0},
              {"componentType", 5126},
              {"count", 24},
              {"type", "VEC3"},
              {"min", {-0.5, -0.5, -0.5}},
              {"max", {0.5, 0.5, 0.5}}},
             {{"bufferView", 1}, {"componentType", 5126}, {"count", 24}, {"type", "VEC3"}},
             {{"bufferView", 2}, {"componentType", 5126}, {"count", 24}, {"type", "VEC2"}},
             {{"bufferView", 3}, {"componentType", 5123}, {"count", 36}, {"type", "SCALAR"}},
         })},
    };

    std::string jsonStr = gltf.dump();
    while ((jsonStr.size() % 4u) != 0u) {
        jsonStr.push_back(' ');
    }

    const uint32_t totalLength =
        static_cast<uint32_t>(12u + 8u + jsonStr.size() + 8u + binData.size());

    std::vector<uint8_t> glb;
    glb.reserve(totalLength);
    // GLB Header
    appendLeU32(glb, 0x46546C67u); // "glTF"
    appendLeU32(glb, 2u);          // version 2
    appendLeU32(glb, totalLength);
    // JSON Chunk
    appendLeU32(glb, static_cast<uint32_t>(jsonStr.size()));
    appendLeU32(glb, 0x4E4F534Au); // "JSON"
    appendBytes(glb, jsonStr.data(), jsonStr.size());
    // BIN Chunk
    appendLeU32(glb, static_cast<uint32_t>(binData.size()));
    appendLeU32(glb, 0x004E4942u); // "BIN\0"
    appendBytes(glb, binData.data(), binData.size());

    writeBinaryFile(glbPath, glb);
}

void writeRadianceHdrFixture(const std::filesystem::path& hdrPath) {
    // Valid 4x2 uncompressed Radiance RGBE image (width < 8 stores raw 4-byte RGBE pixels).
    // Pixel (0, 0): (128, 64, 32, 132) -> 2^(132-136) = 1/16 -> RGB = (8.0, 4.0, 2.0) HDR!
    // Remaining 7 pixels: (128, 128, 128, 130) -> 2^(130-136) = 1/64 -> RGB = (2.0, 2.0, 2.0).
    constexpr std::string_view kHeader = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n";
    std::vector<uint8_t> bytes;
    bytes.reserve(kHeader.size() + 4u * 2u * 4u);
    appendBytes(bytes, kHeader.data(), kHeader.size());

    const std::array<uint8_t, 4> brightSun = {128u, 64u, 32u, 132u};
    const std::array<uint8_t, 4> brightSky = {128u, 128u, 128u, 130u};
    appendBytes(bytes, brightSun.data(), brightSun.size());
    for (int i = 1; i < 8; ++i) {
        appendBytes(bytes, brightSky.data(), brightSky.size());
    }
    writeBinaryFile(hdrPath, bytes);
}

} // namespace

TEST_CASE("OBJ + MTL + PNG multi-material import splits submeshes, flips UVs, and builds BLAS",
          "[io][mesh_import]") {
    TempDirGuard tmp("obj_multimat");
    const std::filesystem::path objPath = tmp.dir / "test_model.obj";
    writeMultiMaterialObjFixture(tmp.dir, objPath);

    rs::scene::Scene scene;
    const auto importRes = rs::io::importModelIntoScene(objPath, scene);
    REQUIRE(importRes.isOk());

    const auto& summary = importRes.value();
    REQUIRE(summary.addedMeshes.size() == 2u);
    REQUIRE(summary.addedObjects.size() == 2u);
    REQUIRE(summary.addedMaterials.size() == 2u);
    REQUIRE(summary.addedTextures.size() == 1u);
    REQUIRE(summary.totalVertices == 8u);
    REQUIRE(summary.totalTriangles == 4u);

    // Submesh 0 (MatTextured)
    const auto* obj0 = scene.findObject(summary.addedObjects[0]);
    REQUIRE(obj0 != nullptr);
    REQUIRE(obj0->primitive == rs::scene::PrimitiveType::Mesh);
    REQUIRE(obj0->meshId == summary.addedMeshes[0]);

    const auto mesh0 = scene.findMesh(summary.addedMeshes[0]);
    REQUIRE(mesh0 != nullptr);
    REQUIRE(mesh0->vertexCount() == 4u);
    REQUIRE(mesh0->triangleCount() == 2u);
    REQUIRE(mesh0->sourcePath == rs::io::RecentFiles::pathToUtf8(objPath));
    REQUIRE(mesh0->sourceSubmeshIndex == 0u);
    REQUIRE(mesh0->hasTexCoords);
    REQUIRE(mesh0->normals.size() == 4u);
    REQUIRE(mesh0->tangents.size() == 4u);
    REQUIRE(mesh0->hasTangents);
    REQUIRE(mesh0->localBounds.valid());
    REQUIRE_FALSE(mesh0->blas.empty());
    REQUIRE_FALSE(mesh0->blas4.empty());
    REQUIRE_FALSE(mesh0->tri4Blocks.empty());

    // Verify OBJ V-flip independently of ear-clipping vertex insertion order:
    // bottom-left vertex (0, 1, 0) had OBJ vt(0, 0) -> top-left UV(0, 1);
    // top-right vertex (2, 3, 0) had OBJ vt(1, 1) -> top-left UV(1, 0).
    bool sawBottomLeft = false;
    bool sawTopRight = false;
    for (size_t i = 0; i < mesh0->positions.size(); ++i) {
        const glm::vec3& p = mesh0->positions[i];
        const glm::vec2& uv = mesh0->texCoords[i];
        if (glm::length(p - glm::vec3{0.0f, 1.0f, 0.0f}) < kEps) {
            REQUIRE(uv.x == Catch::Approx(0.0f).margin(kEps));
            REQUIRE(uv.y == Catch::Approx(1.0f).margin(kEps));
            sawBottomLeft = true;
        } else if (glm::length(p - glm::vec3{2.0f, 3.0f, 0.0f}) < kEps) {
            REQUIRE(uv.x == Catch::Approx(1.0f).margin(kEps));
            REQUIRE(uv.y == Catch::Approx(0.0f).margin(kEps));
            sawTopRight = true;
        }
    }
    REQUIRE(sawBottomLeft);
    REQUIRE(sawTopRight);

    // Verify smooth normals are normalized +Z on the front quad.
    for (const glm::vec3& n : mesh0->normals) {
        REQUIRE(glm::length(n) == Catch::Approx(1.0f).margin(kEps));
        REQUIRE(n.z == Catch::Approx(1.0f).margin(kEps));
    }

    // Verify BLAS ray query hits the quad cleanly.
    const rs::core::Ray hitRay{glm::vec3{1.0f, 2.0f, 2.0f}, glm::vec3{0.0f, 0.0f, -1.0f}};
    const rs::scene::MeshHit meshHit = mesh0->intersectLocalClosest(hitRay, 1e-4f, 100.0f);
    REQUIRE(meshHit.hit);
    REQUIRE(meshHit.t == Catch::Approx(2.0f).margin(kEps));

    // Verify MatTextured + decoded PNG albedo texture.
    const auto* mat0 = scene.findMaterial(obj0->materialId);
    REQUIRE(mat0 != nullptr);
    REQUIRE(mat0->name == "MatTextured");
    REQUIRE(mat0->albedo.x == Catch::Approx(0.9f).margin(kEps));
    REQUIRE(mat0->albedo.y == Catch::Approx(0.8f).margin(kEps));
    REQUIRE(mat0->albedo.z == Catch::Approx(0.7f).margin(kEps));
    REQUIRE(mat0->shininess == Catch::Approx(64.0f).margin(kEps));
    REQUIRE(mat0->ior == Catch::Approx(1.45f).margin(kEps));
    REQUIRE(mat0->roughness == Catch::Approx(0.30f).margin(kEps));
    REQUIRE(mat0->metallic == Catch::Approx(0.20f).margin(kEps));
    REQUIRE(mat0->albedoTextureId.valid());

    const auto tex0 = scene.findTexture(mat0->albedoTextureId);
    REQUIRE(tex0 != nullptr);
    REQUIRE(tex0->valid());
    REQUIRE(tex0->width == 4u);
    REQUIRE(tex0->height == 4u);
    REQUIRE(tex0->colorSpace == rs::scene::TextureColorSpace::Srgb);
    REQUIRE(tex0->rgba8[0] == 255u);
    REQUIRE(tex0->rgba8[2] == 0u);

    // Submesh 1 (MatGlass)
    const auto* obj1 = scene.findObject(summary.addedObjects[1]);
    REQUIRE(obj1 != nullptr);
    const auto mesh1 = scene.findMesh(summary.addedMeshes[1]);
    REQUIRE(mesh1 != nullptr);
    REQUIRE(mesh1->sourceSubmeshIndex == 1u);
    REQUIRE(mesh1->vertexCount() == 4u);
    REQUIRE(mesh1->triangleCount() == 2u);

    const auto* mat1 = scene.findMaterial(obj1->materialId);
    REQUIRE(mat1 != nullptr);
    REQUIRE(mat1->name == "MatGlass");
    REQUIRE(mat1->transmission == Catch::Approx(0.8f).margin(kEps));
    REQUIRE(mat1->ior == Catch::Approx(1.52f).margin(kEps));
    REQUIRE(mat1->emission.x == Catch::Approx(0.1f).margin(kEps));
    REQUIRE(mat1->emission.y == Catch::Approx(0.2f).margin(kEps));
    REQUIRE(mat1->emission.z == Catch::Approx(0.3f).margin(kEps));

    // Verify loadSubmeshFromFile reloads exact submesh 1 cleanly.
    const auto reloadedSubmesh = rs::io::loadSubmeshFromFile(objPath, 1u);
    REQUIRE(reloadedSubmesh.isOk());
    REQUIRE(reloadedSubmesh.value().vertexCount() == 4u);
    REQUIRE(reloadedSubmesh.value().triangleCount() == 2u);
    REQUIRE(reloadedSubmesh.value().positions[0].z == Catch::Approx(1.0f).margin(kEps));

    SECTION("Import options normalize scale, center XZ, and place combined bounds on y = 0") {
        rs::scene::Scene placedScene;
        rs::io::MeshImportOptions opts{};
        opts.normalizeScale = true;
        opts.targetMaxExtent = 4.0f;
        opts.placeOnGroundPlane = true;
        opts.centerXZ = true;

        const auto placedRes = rs::io::importModelIntoScene(objPath, placedScene, opts);
        REQUIRE(placedRes.isOk());

        rs::core::Aabb worldBounds{};
        for (const auto objId : placedRes.value().addedObjects) {
            const auto* obj = placedScene.findObject(objId);
            REQUIRE(obj != nullptr);
            const auto mesh = placedScene.findMesh(obj->meshId);
            REQUIRE(mesh != nullptr);
            const glm::mat4 m = obj->transform.modelMatrix();
            for (const glm::vec3& p : mesh->positions) {
                worldBounds.expand(glm::vec3(m * glm::vec4(p, 1.0f)));
            }
        }
        const glm::vec3 ext = worldBounds.extents();
        const float maxExt = std::max({ext.x, ext.y, ext.z});
        REQUIRE(maxExt == Catch::Approx(4.0f).margin(kEps));
        REQUIRE(worldBounds.min.y == Catch::Approx(0.0f).margin(kEps));
        REQUIRE(worldBounds.center().x == Catch::Approx(0.0f).margin(kEps));
        REQUIRE(worldBounds.center().z == Catch::Approx(0.0f).margin(kEps));
    }
}

TEST_CASE("Binary .glb glTF 2.0 import shares instanced MeshId, composes hierarchy, and decodes "
          "embedded PBR texture",
          "[io][mesh_import]") {
    TempDirGuard tmp("glb_instanced");
    const std::filesystem::path glbPath = tmp.dir / "two_cubes.glb";
    writeTwoNodeCubeGlb(tmp.dir, glbPath);

    rs::scene::Scene scene;
    const auto importRes = rs::io::importModelIntoScene(glbPath, scene);
    REQUIRE(importRes.isOk());

    const auto& summary = importRes.value();
    REQUIRE(summary.addedMeshes.size() == 1u);
    REQUIRE(summary.addedObjects.size() == 2u);
    REQUIRE(summary.addedMaterials.size() == 1u);
    REQUIRE(summary.addedTextures.size() == 1u);
    REQUIRE(summary.totalVertices == 24u);
    REQUIRE(summary.totalTriangles == 12u);

    const auto* parentObj = scene.findObject(summary.addedObjects[0]);
    const auto* childObj = scene.findObject(summary.addedObjects[1]);
    REQUIRE(parentObj != nullptr);
    REQUIRE(childObj != nullptr);

    // Instanced nodes share the exact same MeshId & BLAS.
    REQUIRE(parentObj->meshId == summary.addedMeshes[0]);
    REQUIRE(childObj->meshId == summary.addedMeshes[0]);
    REQUIRE(parentObj->materialId == childObj->materialId);

    // Parent world transform: translation (2, 1, -1), scale (1, 1, 1).
    REQUIRE(parentObj->name == "ParentCube");
    REQUIRE(parentObj->transform.position.x == Catch::Approx(2.0f).margin(kEps));
    REQUIRE(parentObj->transform.position.y == Catch::Approx(1.0f).margin(kEps));
    REQUIRE(parentObj->transform.position.z == Catch::Approx(-1.0f).margin(kEps));
    REQUIRE(parentObj->transform.scale.x == Catch::Approx(1.0f).margin(kEps));

    // Child world transform composed with parent: position (2, 4, -1), scale (0.5, 0.5, 0.5).
    REQUIRE(childObj->name == "ChildCube");
    REQUIRE(childObj->transform.position.x == Catch::Approx(2.0f).margin(kEps));
    REQUIRE(childObj->transform.position.y == Catch::Approx(4.0f).margin(kEps));
    REQUIRE(childObj->transform.position.z == Catch::Approx(-1.0f).margin(kEps));
    REQUIRE(childObj->transform.scale.x == Catch::Approx(0.5f).margin(kEps));
    REQUIRE(childObj->transform.scale.y == Catch::Approx(0.5f).margin(kEps));
    REQUIRE(childObj->transform.scale.z == Catch::Approx(0.5f).margin(kEps));

    // Verify PBR material mapping + KHR extensions.
    const auto* mat = scene.findMaterial(parentObj->materialId);
    REQUIRE(mat != nullptr);
    REQUIRE(mat->name == "BrushedCopper");
    REQUIRE(mat->albedo.x == Catch::Approx(0.9f).margin(kEps));
    REQUIRE(mat->albedo.y == Catch::Approx(0.5f).margin(kEps));
    REQUIRE(mat->albedo.z == Catch::Approx(0.3f).margin(kEps));
    REQUIRE(mat->metallic == Catch::Approx(0.8f).margin(kEps));
    REQUIRE(mat->roughness == Catch::Approx(0.25f).margin(kEps));
    REQUIRE(mat->shininess > 100.0f);
    REQUIRE(mat->reflectivity > 0.55f);
    REQUIRE(mat->ior == Catch::Approx(1.6f).margin(kEps));
    REQUIRE(mat->transmission == Catch::Approx(0.15f).margin(kEps));
    REQUIRE(mat->emission.x == Catch::Approx(0.05f).margin(kEps));
    REQUIRE(mat->emission.y == Catch::Approx(0.02f).margin(kEps));
    REQUIRE(mat->albedoTextureId.valid());

    // Verify embedded PNG texture decoded accurately from the GLB bufferView.
    const auto tex = scene.findTexture(mat->albedoTextureId);
    REQUIRE(tex != nullptr);
    REQUIRE(tex->valid());
    REQUIRE(tex->width == 4u);
    REQUIRE(tex->height == 4u);
    REQUIRE(tex->colorSpace == rs::scene::TextureColorSpace::Srgb);
    REQUIRE(tex->rgba8[0] == 255u);
    REQUIRE(tex->rgba8[1] == 0u);
    REQUIRE(tex->rgba8[2] == 0u);
    // Bottom row is blue (row 3, col 0 -> offset 12 * 4 = 48).
    REQUIRE(tex->rgba8[48] == 0u);
    REQUIRE(tex->rgba8[50] == 255u);

    // Verify finalized mesh & BLAS + loadSubmeshFromFile.
    const auto mesh = scene.findMesh(summary.addedMeshes[0]);
    REQUIRE(mesh != nullptr);
    REQUIRE(mesh->vertexCount() == 24u);
    REQUIRE(mesh->triangleCount() == 12u);
    REQUIRE_FALSE(mesh->blas.empty());
    REQUIRE_FALSE(mesh->blas4.empty());

    const auto reloaded = rs::io::loadSubmeshFromFile(glbPath, 0u);
    REQUIRE(reloaded.isOk());
    REQUIRE(reloaded.value().vertexCount() == 24u);
    REQUIRE(reloaded.value().triangleCount() == 12u);
}

TEST_CASE("Radiance .hdr environment map decodes float32 HDR luminance > 1.0", "[io][texture_io]") {
    TempDirGuard tmp("radiance_hdr");
    const std::filesystem::path hdrPath = tmp.dir / "studio_sky.hdr";
    writeRadianceHdrFixture(hdrPath);

    const auto envRes = rs::io::loadEnvironmentMapFromFile(hdrPath);
    REQUIRE(envRes.isOk());

    const rs::scene::Texture& env = envRes.value();
    REQUIRE(env.valid());
    REQUIRE(env.isHdr());
    REQUIRE(env.colorSpace == rs::scene::TextureColorSpace::HdrFloat);
    REQUIRE(env.width == 4u);
    REQUIRE(env.height == 2u);
    REQUIRE(env.rgbFloat.size() == 24u);
    REQUIRE(env.sourcePath == rs::io::RecentFiles::pathToUtf8(hdrPath));

    REQUIRE(env.rgbFloat[0] == Catch::Approx(8.0f).margin(kEps));
    REQUIRE(env.rgbFloat[1] == Catch::Approx(4.0f).margin(kEps));
    REQUIRE(env.rgbFloat[2] == Catch::Approx(2.0f).margin(kEps));

    const float luminance =
        0.2126f * env.rgbFloat[0] + 0.7152f * env.rgbFloat[1] + 0.0722f * env.rgbFloat[2];
    REQUIRE(luminance > 4.0f);

    // LDR PNG environment map auto-detects Srgb.
    const std::filesystem::path pngPath = tmp.dir / "ldr_sky.png";
    writeTestPng(pngPath);
    const auto ldrRes = rs::io::loadEnvironmentMapFromFile(pngPath);
    REQUIRE(ldrRes.isOk());
    REQUIRE_FALSE(ldrRes.value().isHdr());
    REQUIRE(ldrRes.value().colorSpace == rs::scene::TextureColorSpace::Srgb);
}

TEST_CASE("Scene JSON round-trips inline meshes, external OBJ meshes, textures, material slots, "
          "and HDRI environment",
          "[io][scene_json][mesh_import]") {
    TempDirGuard tmp("scene_json_epic3");
    const std::filesystem::path objPath = tmp.dir / "test_model.obj";
    const std::filesystem::path hdrPath = tmp.dir / "env.hdr";
    const std::filesystem::path scenePath = tmp.dir / "epic3_roundtrip.scene.json";

    writeMultiMaterialObjFixture(tmp.dir, objPath);
    writeRadianceHdrFixture(hdrPath);

    rs::scene::Scene original;

    // 1. Add inline procedural TriangleMesh (empty sourcePath)
    rs::scene::TriangleMesh inlineCube = rs::scene::TriangleMesh::makeUnitCube();
    inlineCube.name = "Procedural Cube";
    const rs::core::MeshId inlineMeshId = original.addMesh(std::move(inlineCube));

    // 2. Import external .obj + .mtl + PNG texture
    const auto objRes = rs::io::importModelIntoScene(objPath, original);
    REQUIRE(objRes.isOk());
    const rs::core::TextureId albedoTexId = objRes.value().addedTextures[0];

    // 3. Load HDRI environment map & configure RenderSettings
    auto hdrRes = rs::io::loadEnvironmentMapFromFile(hdrPath);
    REQUIRE(hdrRes.isOk());
    const rs::core::TextureId envTexId = original.addTexture(std::move(hdrRes).value());

    original.renderSettings().environmentTextureId = envTexId;
    original.renderSettings().environmentIntensity = 2.25f;
    original.renderSettings().environmentRotationDeg = 45.0f;

    // 4. Add textured Material referencing multiple texture slots + assign to inline mesh object
    rs::scene::Material customMat{};
    customMat.name = "Full Textured PBR";
    customMat.albedo = {0.85f, 0.75f, 0.65f};
    customMat.metallic = 0.4f;
    customMat.roughness = 0.35f;
    customMat.albedoTextureId = albedoTexId;
    customMat.normalTextureId = albedoTexId;
    customMat.metallicRoughnessTextureId = albedoTexId;
    customMat.emissiveTextureId = albedoTexId;
    customMat.normalStrength = 0.75f;
    const rs::core::MaterialId customMatId = original.addMaterial(std::move(customMat));

    const rs::core::Transform inlineTransform{
        glm::vec3{-2.5f, 0.5f, 1.25f},
        glm::vec3{0.0f, 30.0f, 0.0f},
        glm::vec3{1.5f, 1.0f, 2.0f},
    };
    const rs::core::ObjectId inlineObjId =
        original.addMeshObject(inlineMeshId, "Inline Cube Object", inlineTransform, customMatId);

    // Save & reload through disk .scene.json
    const auto saveRes = rs::io::saveSceneToFile(original, scenePath);
    REQUIRE(saveRes.isOk());

    const auto loadRes = rs::io::loadSceneFromFile(scenePath);
    REQUIRE(loadRes.isOk());
    rs::scene::Scene loaded = std::move(loadRes).value();

    // Verify HDRI environment settings
    REQUIRE(loaded.renderSettings().environmentTextureId == envTexId);
    REQUIRE(loaded.renderSettings().environmentIntensity == Catch::Approx(2.25f).margin(kEps));
    REQUIRE(loaded.renderSettings().environmentRotationDeg == Catch::Approx(45.0f).margin(kEps));

    // Verify textures reloaded (both PNG and HDR)
    REQUIRE(loaded.textures().size() == original.textures().size());
    const auto loadedAlbedoTex = loaded.findTexture(albedoTexId);
    REQUIRE(loadedAlbedoTex != nullptr);
    REQUIRE(loadedAlbedoTex->valid());
    REQUIRE(loadedAlbedoTex->width == 4u);
    REQUIRE(loadedAlbedoTex->height == 4u);

    const auto loadedEnvTex = loaded.findTexture(envTexId);
    REQUIRE(loadedEnvTex != nullptr);
    REQUIRE(loadedEnvTex->valid());
    REQUIRE(loadedEnvTex->isHdr());
    REQUIRE(loadedEnvTex->rgbFloat[0] == Catch::Approx(8.0f).margin(kEps));

    // Verify meshes reloaded (1 inline + 2 external OBJ submeshes)
    REQUIRE(loaded.meshes().size() == 3u);

    const auto loadedInlineMesh = loaded.findMesh(inlineMeshId);
    REQUIRE(loadedInlineMesh != nullptr);
    REQUIRE(loadedInlineMesh->name == "Procedural Cube");
    REQUIRE(loadedInlineMesh->sourcePath.empty());
    REQUIRE(loadedInlineMesh->vertexCount() == original.findMesh(inlineMeshId)->vertexCount());
    REQUIRE(loadedInlineMesh->triangleCount() == original.findMesh(inlineMeshId)->triangleCount());
    REQUIRE_FALSE(loadedInlineMesh->blas.empty());
    REQUIRE_FALSE(loadedInlineMesh->blas4.empty());

    const auto loadedExternalMesh = loaded.findMesh(objRes.value().addedMeshes[1]);
    REQUIRE(loadedExternalMesh != nullptr);
    REQUIRE(loadedExternalMesh->sourcePath == rs::io::RecentFiles::pathToUtf8(objPath));
    REQUIRE(loadedExternalMesh->sourceSubmeshIndex == 1u);
    REQUIRE(loadedExternalMesh->vertexCount() == 4u);
    REQUIRE(loadedExternalMesh->triangleCount() == 2u);
    REQUIRE_FALSE(loadedExternalMesh->blas.empty());

    // Verify material texture slots & normalStrength
    const auto* loadedCustomMat = loaded.findMaterial(customMatId);
    REQUIRE(loadedCustomMat != nullptr);
    REQUIRE(loadedCustomMat->albedoTextureId == albedoTexId);
    REQUIRE(loadedCustomMat->normalTextureId == albedoTexId);
    REQUIRE(loadedCustomMat->metallicRoughnessTextureId == albedoTexId);
    REQUIRE(loadedCustomMat->emissiveTextureId == albedoTexId);
    REQUIRE(loadedCustomMat->normalStrength == Catch::Approx(0.75f).margin(kEps));

    // Verify inline mesh object & meshId
    const auto* loadedInlineObj = loaded.findObject(inlineObjId);
    REQUIRE(loadedInlineObj != nullptr);
    REQUIRE(loadedInlineObj->primitive == rs::scene::PrimitiveType::Mesh);
    REQUIRE(loadedInlineObj->meshId == inlineMeshId);
    REQUIRE(loadedInlineObj->materialId == customMatId);
    REQUIRE(loadedInlineObj->transform.position.x == Catch::Approx(-2.5f).margin(kEps));

    // Verify ID high-water marks do not collide after load
    const rs::core::MeshId nextMeshId = loaded.addMesh(rs::scene::TriangleMesh::makeUnitCube());
    REQUIRE(nextMeshId.value > objRes.value().addedMeshes.back().value);
    const rs::core::TextureId nextTexId =
        loaded.addTexture(rs::scene::Texture::makeCheckerboard(8, 8, 2));
    REQUIRE(nextTexId.value > envTexId.value);
}

TEST_CASE("Mesh and texture loaders reject invalid paths and corrupt data cleanly",
          "[io][mesh_import][texture_io]") {
    TempDirGuard tmp("error_paths");
    rs::scene::Scene scene;

    REQUIRE(rs::io::importModelIntoScene(tmp.dir / "model.fbx", scene).isErr());
    REQUIRE(rs::io::importModelIntoScene(tmp.dir / "missing.obj", scene).isErr());
    REQUIRE(rs::io::importModelIntoScene(tmp.dir / "missing.glb", scene).isErr());
    REQUIRE(rs::io::loadTextureFromFile(tmp.dir / "missing.png").isErr());
    REQUIRE(rs::io::loadEnvironmentMapFromFile(tmp.dir / "missing.hdr").isErr());

    const std::array<uint8_t, 8> garbage = {0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u, 0x08u};
    REQUIRE(rs::io::loadTextureFromMemory(garbage, rs::scene::TextureColorSpace::Srgb, "corrupt")
                .isErr());
    REQUIRE(rs::io::loadTextureFromMemory({}, rs::scene::TextureColorSpace::Srgb, "empty").isErr());

    const std::filesystem::path objPath = tmp.dir / "test_model.obj";
    writeMultiMaterialObjFixture(tmp.dir, objPath);
    REQUIRE(rs::io::loadSubmeshFromFile(objPath, 99u).isErr());
}

TEST_CASE("Audit Wave 2: mesh_import security, UTF-8/JSON escaping, sparse accessors, glTF "
          "defaults, vertex compaction, and atomic rollback",
          "[io][mesh_import][audit]") {
    TempDirGuard tmp("wave2_mesh_audit");

    SECTION("C2-003 & C2-008: Latin-1 MTL name sanitized to valid UTF-8 and traversal blocked") {
        // Latin-1 byte 0xE9 ('é') in material name + path traversal map_Kd ../secret.png
        const std::string mtlText = "newmtl M\xE9tal\n"
                                    "Kd 0.0 0.0 0.0\n"
                                    "map_Kd ../secret.png\n";
        writeTextFile(tmp.dir / "latin1.mtl", mtlText);
        writeTextFile(tmp.dir / "latin1.obj", "mtllib latin1.mtl\n"
                                              "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                              "usemtl M\xE9tal\n"
                                              "f 1 2 3\n");

        rs::scene::Scene scene;
        const auto res = rs::io::importModelIntoScene(tmp.dir / "latin1.obj", scene);
        REQUIRE(res.isOk());
        // Serializing to JSON must NOT throw nlohmann::json::type_error.316!
        const auto jsonRes = rs::io::serializeSceneToJson(scene);
        REQUIRE(jsonRes.isOk());
        // Traversal map_Kd must be rejected (no texture loaded).
        CHECK(res.value().addedTextures.empty());
        // Explicit Kd 0 0 0 must NOT be overwritten to white.
        const auto* mat = scene.findMaterial(res.value().addedMaterials.front());
        REQUIRE(mat != nullptr);
        CHECK(mat->albedo.r == Catch::Approx(0.0f));
    }

    SECTION("C2-001, C2-005, C2-017, C2-023, C2-028, C2-029: glTF bounds, Draco rejection, "
            "sparse indices, flat normals, omitted PBR defaults, compaction, and atomic rollback") {
        // 1. Unsupported required extension (Draco) must fail and leave scene untouched (C2-017,
        // C2-028).
        const std::filesystem::path dracoPath = tmp.dir / "draco.gltf";
        writeTextFile(dracoPath, R"({
            "asset": { "version": "2.0" },
            "extensionsRequired": ["KHR_draco_mesh_compression"]
        })");
        rs::scene::Scene untouched;
        const size_t origObjCount = untouched.objects().size();
        CHECK(rs::io::importModelIntoScene(dracoPath, untouched).isErr());
        CHECK(untouched.objects().size() == origObjCount);

        // 2. Overflowing accessor stride * count must fail pre-validation cleanly (C2-001).
        const std::filesystem::path overflowPath = tmp.dir / "overflow.gltf";
        writeTextFile(overflowPath, R"({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 64 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 64, "byteStride": 16 }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 500000000, "type": "VEC3"
            }]
        })");
        CHECK(rs::io::importModelIntoScene(overflowPath, untouched).isErr());

        // 3. Multi-primitive glTF sharing 6-vertex buffer, missing NORMAL -> flat normals,
        //    omitted pbrMetallicRoughness -> glTF defaults (1,1,1), m=1, r=1, escaped JSON name,
        //    and vertex compaction per primitive!
        std::vector<uint8_t> bin;
        const std::array<float, 18> pos = {
            // Prim 0 triangle (indices 0,1,2) on z = 0 (+Z normal)
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            0.0f,
            // Prim 1 triangle (indices 3,4,5) on y = 0 (+Y normal)
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            1.0f,
            0.0f,
            0.0f,
        };
        const std::array<uint16_t, 3> idx0 = {0, 1, 2};
        const std::array<uint16_t, 3> idx1 = {3, 4, 5};
        const size_t posOff = bin.size();
        appendBytes(bin, pos.data(), sizeof(pos));
        const size_t idx0Off = bin.size();
        appendBytes(bin, idx0.data(), sizeof(idx0));
        while (bin.size() % 4u != 0u)
            bin.push_back(0u);
        const size_t idx1Off = bin.size();
        appendBytes(bin, idx1.data(), sizeof(idx1));
        while (bin.size() % 4u != 0u)
            bin.push_back(0u);
        writeBinaryFile(tmp.dir / "shared.bin", bin);

        nlohmann::json gltf = {
            {"asset", {{"version", "2.0"}}},
            {"scene", 0},
            {"scenes", nlohmann::json::array({{{"nodes", {0}}}})},
            {"nodes", nlohmann::json::array({{{"name", "Node \"Quoted\" \\ Slash"}, {"mesh", 0}}})},
            {"meshes",
             nlohmann::json::array(
                 {{{"name", "SharedMesh"},
                   {"primitives",
                    nlohmann::json::array({
                        {{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"material", 0}},
                        {{"attributes", {{"POSITION", 0}}}, {"indices", 2}, {"material", 0}},
                    })}}})},
            {"materials", nlohmann::json::array({{{"name", "DefaultPbrMat"}}})},
            {"buffers",
             nlohmann::json::array({{{"uri", "shared.bin"}, {"byteLength", bin.size()}}})},
            {"bufferViews",
             nlohmann::json::array({
                 {{"buffer", 0}, {"byteOffset", posOff}, {"byteLength", sizeof(pos)}},
                 {{"buffer", 0}, {"byteOffset", idx0Off}, {"byteLength", sizeof(idx0)}},
                 {{"buffer", 0}, {"byteOffset", idx1Off}, {"byteLength", sizeof(idx1)}},
             })},
            {"accessors",
             nlohmann::json::array({
                 {{"bufferView", 0}, {"componentType", 5126}, {"count", 6}, {"type", "VEC3"}},
                 {{"bufferView", 1}, {"componentType", 5123}, {"count", 3}, {"type", "SCALAR"}},
                 {{"bufferView", 2}, {"componentType", 5123}, {"count", 3}, {"type", "SCALAR"}},
             })},
        };
        const std::filesystem::path sharedGltf = tmp.dir / "shared.gltf";
        writeTextFile(sharedGltf, gltf.dump(2));

        rs::scene::Scene loaded;
        const auto res = rs::io::importModelIntoScene(sharedGltf, loaded);
        REQUIRE(res.isOk());
        REQUIRE(res.value().addedMeshes.size() == 2u);
        REQUIRE(res.value().addedObjects.size() == 2u);

        // Escaped JSON node name unescaped cleanly (C2-005).
        const auto* obj0 = loaded.findObject(res.value().addedObjects[0]);
        REQUIRE(obj0 != nullptr);
        CHECK(obj0->name == "Node \"Quoted\" \\ Slash_0");

        // Each primitive compacted to 3 vertices, not 6 (C2-029), with flat face normal (C2-023a).
        const auto mesh0 = loaded.findMesh(res.value().addedMeshes[0]);
        const auto mesh1 = loaded.findMesh(res.value().addedMeshes[1]);
        REQUIRE(mesh0 != nullptr);
        REQUIRE(mesh1 != nullptr);
        CHECK(mesh0->vertexCount() == 3u);
        CHECK(mesh1->vertexCount() == 3u);
        CHECK(mesh0->normals[0].z == Catch::Approx(1.0f).margin(1e-4f));
        CHECK(mesh1->normals[0].y == Catch::Approx(1.0f).margin(1e-4f));

        // Omitted pbrMetallicRoughness uses glTF 2.0 spec defaults (1,1,1), m=1, r=1 (C2-023b).
        const auto* mat = loaded.findMaterial(res.value().addedMaterials[0]);
        REQUIRE(mat != nullptr);
        CHECK(mat->albedo.r == Catch::Approx(1.0f));
        CHECK(mat->metallic == Catch::Approx(1.0f));
        CHECK(mat->roughness == Catch::Approx(1.0f));
    }
}

TEST_CASE("glTF 2.0 and OBJ/MTL import alphaMode, alphaCutoff, opacity, and map_d opacity maps",
          "[io][mesh_import][alpha]") {
    TempDirGuard tmp("alpha_import");

    SECTION("glTF 2.0 MASK, BLEND, and OPAQUE materials import alphaCutoff and baseColorFactor "
            "alpha") {
        std::vector<uint8_t> bin;
        const std::array<float, 9> pos = {
            0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
        };
        const std::array<uint16_t, 3> idx = {0u, 1u, 2u};
        const size_t posOff = bin.size();
        appendBytes(bin, pos.data(), sizeof(pos));
        const size_t idxOff = bin.size();
        appendBytes(bin, idx.data(), sizeof(idx));
        while ((bin.size() % 4u) != 0u) {
            bin.push_back(0u);
        }
        writeBinaryFile(tmp.dir / "alpha_tri.bin", bin);

        nlohmann::json gltf = {
            {"asset", {{"version", "2.0"}}},
            {"scene", 0},
            {"scenes", nlohmann::json::array({{{"nodes", {0}}}})},
            {"nodes", nlohmann::json::array({{{"name", "AlphaTri"}, {"mesh", 0}}})},
            {"meshes",
             nlohmann::json::array({{
                 {"name", "AlphaMesh"},
                 {"primitives",
                  nlohmann::json::array({
                      {{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"material", 0}},
                      {{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"material", 1}},
                      {{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"material", 2}},
                  })},
             }})},
            {"materials", nlohmann::json::array({
                              {
                                  {"name", "LeafMask"},
                                  {"alphaMode", "MASK"},
                                  {"alphaCutoff", 0.35},
                                  {"pbrMetallicRoughness",
                                   {{"baseColorFactor", {0.2, 0.8, 0.3, 0.9}},
                                    {"metallicFactor", 0.0},
                                    {"roughnessFactor", 0.6}}},
                              },
                              {
                                  {"name", "CurtainBlend"},
                                  {"alphaMode", "BLEND"},
                                  {"pbrMetallicRoughness",
                                   {{"baseColorFactor", {0.9, 0.95, 1.0, 0.4}},
                                    {"metallicFactor", 0.0},
                                    {"roughnessFactor", 0.5}}},
                              },
                              {
                                  {"name", "DefaultOpaque"},
                                  {"pbrMetallicRoughness",
                                   {{"baseColorFactor", {0.5, 0.5, 0.5, 0.75}},
                                    {"metallicFactor", 0.1},
                                    {"roughnessFactor", 0.4}}},
                              },
                          })},
            {"buffers",
             nlohmann::json::array({{{"uri", "alpha_tri.bin"}, {"byteLength", bin.size()}}})},
            {"bufferViews",
             nlohmann::json::array({
                 {{"buffer", 0}, {"byteOffset", posOff}, {"byteLength", sizeof(pos)}},
                 {{"buffer", 0}, {"byteOffset", idxOff}, {"byteLength", sizeof(idx)}},
             })},
            {"accessors",
             nlohmann::json::array({
                 {{"bufferView", 0}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"}},
                 {{"bufferView", 1}, {"componentType", 5123}, {"count", 3}, {"type", "SCALAR"}},
             })},
        };
        const std::filesystem::path gltfPath = tmp.dir / "alpha_modes.gltf";
        writeTextFile(gltfPath, gltf.dump(2));

        rs::scene::Scene scene;
        const auto res = rs::io::importModelIntoScene(gltfPath, scene);
        REQUIRE(res.isOk());
        REQUIRE(res.value().addedMaterials.size() == 3u);

        const auto* maskMat = scene.findMaterial(res.value().addedMaterials[0]);
        REQUIRE(maskMat != nullptr);
        REQUIRE(maskMat->name == "LeafMask");
        REQUIRE(maskMat->alphaMode == rs::scene::AlphaMode::Mask);
        REQUIRE(maskMat->alphaCutoff == Catch::Approx(0.35f).margin(kEps));
        REQUIRE(maskMat->opacity == Catch::Approx(0.9f).margin(kEps));

        const auto* blendMat = scene.findMaterial(res.value().addedMaterials[1]);
        REQUIRE(blendMat != nullptr);
        REQUIRE(blendMat->name == "CurtainBlend");
        REQUIRE(blendMat->alphaMode == rs::scene::AlphaMode::Blend);
        REQUIRE(blendMat->alphaCutoff == Catch::Approx(0.5f).margin(kEps));
        REQUIRE(blendMat->opacity == Catch::Approx(0.4f).margin(kEps));

        const auto* opaqueMat = scene.findMaterial(res.value().addedMaterials[2]);
        REQUIRE(opaqueMat != nullptr);
        REQUIRE(opaqueMat->name == "DefaultOpaque");
        REQUIRE(opaqueMat->alphaMode == rs::scene::AlphaMode::Opaque);
        REQUIRE(opaqueMat->alphaCutoff == Catch::Approx(0.5f).margin(kEps));
        REQUIRE(opaqueMat->opacity == Catch::Approx(0.75f).margin(kEps));
    }

    SECTION("OBJ/MTL map_d opacity map packs luminance into alpha channel and blocks traversal") {
        // 4x4 albedo: solid red (top) / blue (bottom)
        writeTestPng(tmp.dir / "leaf_color.png");

        // 4x4 opacity mask: left 2 columns white (255), right 2 columns black (0)
        std::vector<uint8_t> maskRgba(4u * 4u * 4u, 255u);
        for (uint32_t y = 0u; y < 4u; ++y) {
            for (uint32_t x = 0u; x < 4u; ++x) {
                const size_t base = (static_cast<size_t>(y) * 4u + x) * 4u;
                const uint8_t v = (x < 2u) ? 255u : 0u;
                maskRgba[base + 0u] = v;
                maskRgba[base + 1u] = v;
                maskRgba[base + 2u] = v;
                maskRgba[base + 3u] = 255u;
            }
        }
        REQUIRE(rs::io::saveRgba8ToPng(4u, 4u, maskRgba, tmp.dir / "leaf_mask.png").isOk());

        constexpr std::string_view kMtl = R"(
newmtl LeafWithAlbedo
Kd 1.0 1.0 1.0
map_Kd leaf_color.png
map_d leaf_mask.png

newmtl MaskOnly
Kd 0.2 0.7 0.3
map_d leaf_mask.png

newmtl TraversalBlocked
Kd 0.6 0.6 0.6
map_d ../secret_mask.png
)";
        writeTextFile(tmp.dir / "leaves.mtl", kMtl);

        constexpr std::string_view kObj = R"(
mtllib leaves.mtl
v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 1 0
vt 0 1
usemtl LeafWithAlbedo
f 1/1 2/2 3/3
usemtl MaskOnly
f 1/1 2/2 3/3
usemtl TraversalBlocked
f 1/1 2/2 3/3
)";
        const std::filesystem::path objPath = tmp.dir / "leaves.obj";
        writeTextFile(objPath, kObj);

        rs::scene::Scene scene;
        const auto res = rs::io::importModelIntoScene(objPath, scene);
        REQUIRE(res.isOk());
        REQUIRE(res.value().addedMaterials.size() == 3u);
        REQUIRE(res.value().addedTextures.size() == 2u);

        const auto findByName = [&](std::string_view name) -> const rs::scene::Material* {
            for (const auto matId : res.value().addedMaterials) {
                const auto* m = scene.findMaterial(matId);
                if (m != nullptr && m->name == name) {
                    return m;
                }
            }
            return nullptr;
        };

        // 1. Combined map_Kd RGB + map_d luminance alpha
        const auto* leafMat = findByName("LeafWithAlbedo");
        REQUIRE(leafMat != nullptr);
        REQUIRE(leafMat->alphaMode == rs::scene::AlphaMode::Mask);
        REQUIRE(leafMat->alphaCutoff == Catch::Approx(0.5f).margin(kEps));
        REQUIRE(leafMat->albedoTextureId.valid());
        const auto leafTex = scene.findTexture(leafMat->albedoTextureId);
        REQUIRE(leafTex != nullptr);
        REQUIRE(leafTex->width == 4u);
        REQUIRE(leafTex->height == 4u);
        // Row 0, Col 0 -> red RGB from leaf_color.png, alpha 255 from left half of leaf_mask.png
        REQUIRE(leafTex->rgba8[0] == 255u);
        REQUIRE(leafTex->rgba8[1] == 0u);
        REQUIRE(leafTex->rgba8[2] == 0u);
        REQUIRE(leafTex->rgba8[3] == 255u);
        // Row 0, Col 3 -> red RGB from leaf_color.png, alpha 0 from right half of leaf_mask.png
        REQUIRE(leafTex->rgba8[3u * 4u + 0u] == 255u);
        REQUIRE(leafTex->rgba8[3u * 4u + 3u] == 0u);
        // Row 3, Col 0 -> blue RGB from leaf_color.png, alpha 255
        REQUIRE(leafTex->rgba8[12u * 4u + 2u] == 255u);
        REQUIRE(leafTex->rgba8[12u * 4u + 3u] == 255u);

        // 2. map_d without map_Kd -> solid white RGB + opacity alpha, Kd preserved
        const auto* maskOnlyMat = findByName("MaskOnly");
        REQUIRE(maskOnlyMat != nullptr);
        REQUIRE(maskOnlyMat->alphaMode == rs::scene::AlphaMode::Mask);
        REQUIRE(maskOnlyMat->alphaCutoff == Catch::Approx(0.5f).margin(kEps));
        REQUIRE(maskOnlyMat->albedo.g == Catch::Approx(0.7f).margin(kEps));
        REQUIRE(maskOnlyMat->albedoTextureId.valid());
        const auto maskOnlyTex = scene.findTexture(maskOnlyMat->albedoTextureId);
        REQUIRE(maskOnlyTex != nullptr);
        REQUIRE(maskOnlyTex->rgba8[0] == 255u);
        REQUIRE(maskOnlyTex->rgba8[1] == 255u);
        REQUIRE(maskOnlyTex->rgba8[2] == 255u);
        REQUIRE(maskOnlyTex->rgba8[3] == 255u);
        REQUIRE(maskOnlyTex->rgba8[3u * 4u + 0u] == 255u);
        REQUIRE(maskOnlyTex->rgba8[3u * 4u + 3u] == 0u);

        // 3. Traversal map_d rejected cleanly (remains Opaque with no texture)
        const auto* blockedMat = findByName("TraversalBlocked");
        REQUIRE(blockedMat != nullptr);
        REQUIRE(blockedMat->alphaMode == rs::scene::AlphaMode::Opaque);
        REQUIRE_FALSE(blockedMat->albedoTextureId.valid());
        REQUIRE_FALSE(res.value().warnings.empty());
    }
}

TEST_CASE("glTF import loads KHR_materials_sheen and KHR_materials_iridescence extensions",
          "[io][mesh_import][gltf][sheen][iridescence]") {
    TempDirGuard tmp("gltf_sheen_iridescence");

    writeTestPng(tmp.dir / "sheen_color.png");
    writeTestPng(tmp.dir / "sheen_rough.png");
    writeTestPng(tmp.dir / "irid_factor.png");
    writeTestPng(tmp.dir / "irid_thick.png");

    std::vector<uint8_t> bin;
    const std::array<float, 9> pos = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const std::array<float, 6> uvs = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    const std::array<uint16_t, 3> idx = {0u, 1u, 2u};
    const size_t posOff = bin.size();
    appendBytes(bin, pos.data(), sizeof(pos));
    const size_t uvOff = bin.size();
    appendBytes(bin, uvs.data(), sizeof(uvs));
    const size_t idxOff = bin.size();
    appendBytes(bin, idx.data(), sizeof(idx));
    while ((bin.size() % 4u) != 0u) {
        bin.push_back(0u);
    }
    writeBinaryFile(tmp.dir / "tri.bin", bin);

    nlohmann::json gltf = {
        {"asset", {{"version", "2.0"}}},
        {"extensionsUsed", {"KHR_materials_sheen", "KHR_materials_iridescence"}},
        {"scene", 0},
        {"scenes", nlohmann::json::array({{{"nodes", {0}}}})},
        {"nodes", nlohmann::json::array({{{"name", "SheenIridTri"}, {"mesh", 0}}})},
        {"meshes", nlohmann::json::array({{
                       {"name", "TriMesh"},
                       {"primitives", nlohmann::json::array({
                                          {{"attributes", {{"POSITION", 0}, {"TEXCOORD_0", 1}}},
                                           {"indices", 2},
                                           {"material", 0}},
                                          {{"attributes", {{"POSITION", 0}, {"TEXCOORD_0", 1}}},
                                           {"indices", 2},
                                           {"material", 1}},
                                          {{"attributes", {{"POSITION", 0}, {"TEXCOORD_0", 1}}},
                                           {"indices", 2},
                                           {"material", 2}},
                                      })},
                   }})},
        {"images", nlohmann::json::array({
                       {{"uri", "sheen_color.png"}},
                       {{"uri", "sheen_rough.png"}},
                       {{"uri", "irid_factor.png"}},
                       {{"uri", "irid_thick.png"}},
                   })},
        {"textures", nlohmann::json::array({
                         {{"source", 0}},
                         {{"source", 1}},
                         {{"source", 2}},
                         {{"source", 3}},
                     })},
        {"materials",
         nlohmann::json::array({
             {
                 {"name", "VelvetSheen"},
                 {"pbrMetallicRoughness",
                  {{"baseColorFactor", {0.4, 0.1, 0.15, 1.0}},
                   {"metallicFactor", 0.0},
                   {"roughnessFactor", 0.8}}},
                 {"extensions",
                  {{"KHR_materials_sheen",
                    {{"sheenColorFactor", {0.9, 0.5, 0.6}},
                     {"sheenRoughnessFactor", 0.35},
                     {"sheenColorTexture", {{"index", 0}}},
                     {"sheenRoughnessTexture", {{"index", 1}}}}}}},
             },
             {
                 {"name", "BeetleIridescence"},
                 {"pbrMetallicRoughness",
                  {{"baseColorFactor", {0.1, 0.25, 0.2, 1.0}},
                   {"metallicFactor", 0.8},
                   {"roughnessFactor", 0.2}}},
                 {"extensions",
                  {{"KHR_materials_iridescence",
                    {{"iridescenceFactor", 0.95},
                     {"iridescenceIor", 1.75},
                     {"iridescenceThicknessMinimum", 150.0},
                     {"iridescenceThicknessMaximum", 720.0},
                     {"iridescenceTexture", {{"index", 2}}},
                     {"iridescenceThicknessTexture", {{"index", 3}}}}}}},
             },
             {
                 {"name", "ClampedDefaults"},
                 {"extensions",
                  {{"KHR_materials_sheen",
                    {{"sheenColorFactor", {1.5, -0.2, 0.4}}, {"sheenRoughnessFactor", 0.0}}},
                   {"KHR_materials_iridescence", {{"iridescenceFactor", 1.4}}}}},
             },
         })},
        {"buffers", nlohmann::json::array({{{"uri", "tri.bin"}, {"byteLength", bin.size()}}})},
        {"bufferViews", nlohmann::json::array({
                            {{"buffer", 0}, {"byteOffset", posOff}, {"byteLength", sizeof(pos)}},
                            {{"buffer", 0}, {"byteOffset", uvOff}, {"byteLength", sizeof(uvs)}},
                            {{"buffer", 0}, {"byteOffset", idxOff}, {"byteLength", sizeof(idx)}},
                        })},
        {"accessors",
         nlohmann::json::array({
             {{"bufferView", 0}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"}},
             {{"bufferView", 1}, {"componentType", 5126}, {"count", 3}, {"type", "VEC2"}},
             {{"bufferView", 2}, {"componentType", 5123}, {"count", 3}, {"type", "SCALAR"}},
         })},
    };
    const std::filesystem::path gltfPath = tmp.dir / "sheen_irid.gltf";
    writeTextFile(gltfPath, gltf.dump(2));

    rs::scene::Scene scene;
    const auto res = rs::io::importModelIntoScene(gltfPath, scene);
    REQUIRE(res.isOk());
    REQUIRE(res.value().addedMaterials.size() == 3u);

    const auto* velvet = scene.findMaterial(res.value().addedMaterials[0]);
    REQUIRE(velvet != nullptr);
    REQUIRE(velvet->name == "VelvetSheen");
    REQUIRE(velvet->sheenColor.r == Catch::Approx(0.9f).margin(kEps));
    REQUIRE(velvet->sheenColor.g == Catch::Approx(0.5f).margin(kEps));
    REQUIRE(velvet->sheenColor.b == Catch::Approx(0.6f).margin(kEps));
    REQUIRE(velvet->sheenRoughness == Catch::Approx(0.35f).margin(kEps));
    REQUIRE(velvet->sheenColorTextureId.valid());
    REQUIRE(velvet->sheenRoughnessTextureId.valid());
    const auto scTex = scene.findTexture(velvet->sheenColorTextureId);
    const auto srTex = scene.findTexture(velvet->sheenRoughnessTextureId);
    REQUIRE(scTex != nullptr);
    REQUIRE(srTex != nullptr);
    REQUIRE(scTex->colorSpace == rs::scene::TextureColorSpace::Srgb);
    REQUIRE(srTex->colorSpace == rs::scene::TextureColorSpace::Linear);

    const auto* beetle = scene.findMaterial(res.value().addedMaterials[1]);
    REQUIRE(beetle != nullptr);
    REQUIRE(beetle->name == "BeetleIridescence");
    REQUIRE(beetle->iridescence == Catch::Approx(0.95f).margin(kEps));
    REQUIRE(beetle->iridescenceIor == Catch::Approx(1.75f).margin(kEps));
    REQUIRE(beetle->iridescenceThicknessMin == Catch::Approx(150.0f).margin(kEps));
    REQUIRE(beetle->iridescenceThicknessMax == Catch::Approx(720.0f).margin(kEps));
    REQUIRE(beetle->iridescenceTextureId.valid());
    REQUIRE(beetle->iridescenceThicknessTextureId.valid());
    const auto irTex = scene.findTexture(beetle->iridescenceTextureId);
    const auto itTex = scene.findTexture(beetle->iridescenceThicknessTextureId);
    REQUIRE(irTex != nullptr);
    REQUIRE(itTex != nullptr);
    REQUIRE(irTex->colorSpace == rs::scene::TextureColorSpace::Linear);
    REQUIRE(itTex->colorSpace == rs::scene::TextureColorSpace::Linear);

    const auto* clamped = scene.findMaterial(res.value().addedMaterials[2]);
    REQUIRE(clamped != nullptr);
    REQUIRE(clamped->sheenColor.r == Catch::Approx(1.0f).margin(kEps));
    REQUIRE(clamped->sheenColor.g == Catch::Approx(0.0f).margin(kEps));
    REQUIRE(clamped->sheenColor.b == Catch::Approx(0.4f).margin(kEps));
    REQUIRE(clamped->sheenRoughness == Catch::Approx(0.01f).margin(kEps));
    REQUIRE(clamped->iridescence == Catch::Approx(1.0f).margin(kEps));
    REQUIRE(clamped->iridescenceIor == Catch::Approx(1.3f).margin(kEps));
    REQUIRE(clamped->iridescenceThicknessMin == Catch::Approx(100.0f).margin(kEps));
    REQUIRE(clamped->iridescenceThicknessMax == Catch::Approx(400.0f).margin(kEps));
}

TEST_CASE("glTF import loads KHR_materials_dispersion extension",
          "[io][mesh_import][gltf][dispersion]") {
    TempDirGuard tmp("gltf_dispersion");

    std::vector<uint8_t> bin;
    const std::array<float, 9> pos = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const std::array<uint16_t, 3> idx = {0u, 1u, 2u};
    const size_t posOff = bin.size();
    appendBytes(bin, pos.data(), sizeof(pos));
    const size_t idxOff = bin.size();
    appendBytes(bin, idx.data(), sizeof(idx));
    while ((bin.size() % 4u) != 0u) {
        bin.push_back(0u);
    }
    writeBinaryFile(tmp.dir / "tri.bin", bin);

    nlohmann::json gltf = {
        {"asset", {{"version", "2.0"}}},
        {"extensionsUsed",
         {"KHR_materials_transmission", "KHR_materials_ior", "KHR_materials_dispersion"}},
        {"scene", 0},
        {"scenes", nlohmann::json::array({{{"nodes", {0}}}})},
        {"nodes", nlohmann::json::array({{{"name", "DispersionPrism"}, {"mesh", 0}}})},
        {"meshes", nlohmann::json::array({{
                       {"name", "PrismMesh"},
                       {"primitives",
                        nlohmann::json::array({
                            {{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"material", 0}},
                            {{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"material", 1}},
                            {{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"material", 2}},
                            {{"attributes", {{"POSITION", 0}}}, {"indices", 1}, {"material", 3}},
                        })},
                   }})},
        {"materials",
         nlohmann::json::array({
             {
                 {"name", "FlintGlass"},
                 {"extensions",
                  {{"KHR_materials_transmission", {{"transmissionFactor", 1.0}}},
                   {"KHR_materials_ior", {{"ior", 1.62}}},
                   {"KHR_materials_dispersion", {{"dispersion", 0.55}}}}},
             },
             {
                 {"name", "ClampedHigh"},
                 {"extensions", {{"KHR_materials_dispersion", {{"dispersion", 12.5}}}}},
             },
             {
                 {"name", "ClampedLow"},
                 {"extensions", {{"KHR_materials_dispersion", {{"dispersion", -0.8}}}}},
             },
             {
                 {"name", "NonDispersive"},
                 {"extensions", {{"KHR_materials_transmission", {{"transmissionFactor", 1.0}}}}},
             },
         })},
        {"buffers", nlohmann::json::array({{{"uri", "tri.bin"}, {"byteLength", bin.size()}}})},
        {"bufferViews", nlohmann::json::array({
                            {{"buffer", 0}, {"byteOffset", posOff}, {"byteLength", sizeof(pos)}},
                            {{"buffer", 0}, {"byteOffset", idxOff}, {"byteLength", sizeof(idx)}},
                        })},
        {"accessors",
         nlohmann::json::array({
             {{"bufferView", 0}, {"componentType", 5126}, {"count", 3}, {"type", "VEC3"}},
             {{"bufferView", 1}, {"componentType", 5123}, {"count", 3}, {"type", "SCALAR"}},
         })},
    };
    const std::filesystem::path gltfPath = tmp.dir / "dispersion.gltf";
    writeTextFile(gltfPath, gltf.dump(2));

    rs::scene::Scene scene;
    const auto res = rs::io::importModelIntoScene(gltfPath, scene);
    REQUIRE(res.isOk());
    REQUIRE(res.value().addedMaterials.size() == 4u);

    const auto* flint = scene.findMaterial(res.value().addedMaterials[0]);
    REQUIRE(flint != nullptr);
    REQUIRE(flint->name == "FlintGlass");
    REQUIRE(flint->transmission == Catch::Approx(1.0f).margin(kEps));
    REQUIRE(flint->ior == Catch::Approx(1.62f).margin(kEps));
    REQUIRE(flint->dispersion == Catch::Approx(0.55f).margin(kEps));
    REQUIRE(flint->mediumPriority == 0);

    const auto* high = scene.findMaterial(res.value().addedMaterials[1]);
    REQUIRE(high != nullptr);
    REQUIRE(high->dispersion == Catch::Approx(5.0f).margin(kEps));

    const auto* low = scene.findMaterial(res.value().addedMaterials[2]);
    REQUIRE(low != nullptr);
    REQUIRE(low->dispersion == 0.0f);

    const auto* nonDisp = scene.findMaterial(res.value().addedMaterials[3]);
    REQUIRE(nonDisp != nullptr);
    REQUIRE(nonDisp->dispersion == 0.0f);
    REQUIRE(nonDisp->mediumPriority == 0);
}
