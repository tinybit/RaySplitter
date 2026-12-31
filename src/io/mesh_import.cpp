#include "io/mesh_import.hpp"

#include "core/math.hpp"
#include "io/recent_files.hpp"
#include "io/texture_io.hpp"
#include "scene/material.hpp"
#include "scene/texture.hpp"
#include "scene/triangle_mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#define TINYOBJLOADER_IMPLEMENTATION
#define CGLTF_IMPLEMENTATION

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

#include <cgltf.h>
#include <tiny_obj_loader.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace rs::io {
namespace {

constexpr uint32_t kMaxGltfHierarchyDepth = 256;
constexpr size_t kExactBoundsVertexLimit = 100000;

[[nodiscard]] std::string toLowerAscii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char ch : text) {
        if (ch >= 'A' && ch <= 'Z') {
            out.push_back(static_cast<char>(ch - 'A' + 'a'));
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

[[nodiscard]] std::string_view trimAsciiWhitespace(std::string_view text) noexcept {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' ||
                             text.front() == '\n')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' ||
                             text.back() == '\n')) {
        text.remove_suffix(1);
    }
    return text;
}

[[nodiscard]] float finiteOr(float value, float fallback) noexcept {
    return std::isfinite(value) ? value : fallback;
}

[[nodiscard]] float clampFinite(float value, float minVal, float maxVal, float fallback) noexcept {
    if (!std::isfinite(value)) {
        return fallback;
    }
    return std::clamp(value, minVal, maxVal);
}

[[nodiscard]] glm::vec3 clampFiniteVec3(const float* src, float minVal, float maxVal,
                                        const glm::vec3& fallback) noexcept {
    return glm::vec3{
        clampFinite(src[0], minVal, maxVal, fallback.x),
        clampFinite(src[1], minVal, maxVal, fallback.y),
        clampFinite(src[2], minVal, maxVal, fallback.z),
    };
}

[[nodiscard]] std::filesystem::path resolveAssetPath(const std::filesystem::path& baseDir,
                                                     std::string_view rawName) {
    const std::string_view trimmed = trimAsciiWhitespace(rawName);
    if (trimmed.empty()) {
        return {};
    }

    std::string normalized(trimmed);
    std::replace(normalized.begin(), normalized.end(), '\\', '/');
    const std::filesystem::path relPath = RecentFiles::utf8ToPath(normalized);
    const std::filesystem::path combined = relPath.is_absolute() ? relPath : (baseDir / relPath);

    std::error_code ec;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(combined, ec);
    if (!ec && !canonical.empty()) {
        return canonical;
    }
    return combined.lexically_normal();
}

[[nodiscard]] core::Result<std::vector<uint8_t>> readBinaryFile(const std::filesystem::path& path,
                                                                std::string_view label) {
    if (path.empty()) {
        return core::Result<std::vector<uint8_t>>::err(std::string(label) +
                                                       " file path cannot be empty");
    }

    const std::string utf8Path = RecentFiles::pathToUtf8(path);
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        if (ec) {
            return core::Result<std::vector<uint8_t>>::err("Failed to inspect " +
                                                           std::string(label) + " file '" +
                                                           utf8Path + "': " + ec.message());
        }
        return core::Result<std::vector<uint8_t>>::err(std::string(label) +
                                                       " file does not exist: '" + utf8Path + "'");
    }
    if (std::filesystem::is_directory(path, ec)) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(label) + " path is a directory, not a file: '" + utf8Path + "'");
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return core::Result<std::vector<uint8_t>>::err("Failed to open " + std::string(label) +
                                                       " file: '" + utf8Path + "'");
    }

    const std::streampos endPos = in.tellg();
    if (endPos < 0) {
        return core::Result<std::vector<uint8_t>>::err("Failed to determine " + std::string(label) +
                                                       " file size: '" + utf8Path + "'");
    }

    const auto byteCount = static_cast<size_t>(endPos);
    if (byteCount == 0) {
        return core::Result<std::vector<uint8_t>>::err(std::string(label) + " file is empty: '" +
                                                       utf8Path + "'");
    }

    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(byteCount);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in || in.gcount() != static_cast<std::streamsize>(bytes.size())) {
        return core::Result<std::vector<uint8_t>>::err("I/O error reading " + std::string(label) +
                                                       " file: '" + utf8Path + "'");
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(bytes));
}

void pushWarningLines(const std::string& raw, std::vector<std::string>& warnings) {
    size_t start = 0;
    while (start < raw.size()) {
        size_t end = raw.find('\n', start);
        if (end == std::string::npos) {
            end = raw.size();
        }
        const std::string_view line =
            trimAsciiWhitespace(std::string_view(raw).substr(start, end - start));
        if (!line.empty()) {
            warnings.emplace_back(line);
        }
        start = end + 1;
    }
}

void expandWorldBoundsForMesh(core::Aabb& bounds, const scene::TriangleMesh& mesh,
                              const glm::mat4& modelMatrix) {
    if (!mesh.positions.empty() && mesh.positions.size() <= kExactBoundsVertexLimit) {
        for (const glm::vec3& p : mesh.positions) {
            const glm::vec4 wp = modelMatrix * glm::vec4(p, 1.0f);
            bounds.expand(glm::vec3(wp));
        }
        return;
    }

    if (!mesh.localBounds.valid()) {
        return;
    }

    const glm::vec3& bMin = mesh.localBounds.min;
    const glm::vec3& bMax = mesh.localBounds.max;
    const std::array<glm::vec3, 8> corners = {{
        {bMin.x, bMin.y, bMin.z},
        {bMax.x, bMin.y, bMin.z},
        {bMin.x, bMax.y, bMin.z},
        {bMax.x, bMax.y, bMin.z},
        {bMin.x, bMin.y, bMax.z},
        {bMax.x, bMin.y, bMax.z},
        {bMin.x, bMax.y, bMax.z},
        {bMax.x, bMax.y, bMax.z},
    }};
    for (const glm::vec3& corner : corners) {
        const glm::vec4 wp = modelMatrix * glm::vec4(corner, 1.0f);
        bounds.expand(glm::vec3(wp));
    }
}

void applyImportTransformOptions(scene::Scene& scene,
                                 const std::vector<core::ObjectId>& addedObjects,
                                 const MeshImportOptions& options) {
    if (addedObjects.empty() ||
        (!options.normalizeScale && !options.placeOnGroundPlane && !options.centerXZ)) {
        return;
    }

    core::Aabb combinedBounds{};
    for (const core::ObjectId objId : addedObjects) {
        const scene::SceneObject* obj = scene.findObject(objId);
        if (obj == nullptr || !obj->meshId.valid()) {
            continue;
        }
        const auto mesh = scene.findMesh(obj->meshId);
        if (!mesh) {
            continue;
        }
        expandWorldBoundsForMesh(combinedBounds, *mesh, obj->transform.modelMatrix());
    }

    if (!combinedBounds.valid()) {
        return;
    }

    float uniformScale = 1.0f;
    if (options.normalizeScale && std::isfinite(options.targetMaxExtent) &&
        options.targetMaxExtent > 0.0f) {
        const glm::vec3 extents = combinedBounds.extents();
        const float maxExtent = std::max({extents.x, extents.y, extents.z});
        if (maxExtent > core::kEpsilon) {
            uniformScale = options.targetMaxExtent / maxExtent;
        }
    }

    // Scale rigidly around the combined bounds center, then shift XZ / Y so all sub-parts move
    // as one locked assembly without disturbing child rotations.
    const glm::vec3 pivot = combinedBounds.center();
    const glm::vec3 scaledMin = pivot + (combinedBounds.min - pivot) * uniformScale;

    glm::vec3 delta{0.0f};
    if (options.centerXZ) {
        delta.x = -pivot.x;
        delta.z = -pivot.z;
    }
    if (options.placeOnGroundPlane) {
        delta.y = -scaledMin.y;
    }

    // Because uniformScale commutes with any rotation matrix R, G * (T * R * S) =
    // T(uniformScale * p + offset) * R * S(uniformScale * s) with zero Euler drift.
    const glm::vec3 offset = pivot * (1.0f - uniformScale) + delta;

    for (const core::ObjectId objId : addedObjects) {
        scene::SceneObject* obj = scene.findObject(objId);
        if (obj == nullptr) {
            continue;
        }
        obj->transform.position = obj->transform.position * uniformScale + offset;
        obj->transform.scale = obj->transform.scale * uniformScale;
        obj->transform.scale = obj->transform.safeScale();
    }
}

void assignImportGroupName(scene::Scene& scene, const std::vector<core::ObjectId>& addedObjects,
                           const std::filesystem::path& sourcePath) {
    if (addedObjects.size() < 2u) {
        return;
    }
    std::string baseName = RecentFiles::pathToUtf8(sourcePath.stem());
    if (baseName.empty()) {
        baseName = "Imported Model";
    }
    auto groupExists = [&](const std::string& candidate) {
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == candidate) {
                return true;
            }
        }
        return false;
    };
    std::string uniqueName = baseName;
    uint32_t suffix = 2u;
    while (groupExists(uniqueName)) {
        uniqueName = baseName + " (" + std::to_string(suffix++) + ")";
    }
    for (const core::ObjectId objId : addedObjects) {
        if (auto* obj = scene.findObject(objId)) {
            obj->groupName = uniqueName;
        }
    }
}

struct FileTextureCacheKey {
    std::string canonicalPath;
    scene::TextureColorSpace colorSpace = scene::TextureColorSpace::Srgb;

    [[nodiscard]] bool operator==(const FileTextureCacheKey& other) const noexcept = default;
};

struct FileTextureCacheKeyHash {
    [[nodiscard]] size_t operator()(const FileTextureCacheKey& key) const noexcept {
        const size_t h1 = std::hash<std::string>{}(key.canonicalPath);
        const size_t h2 = std::hash<int>{}(static_cast<int>(key.colorSpace));
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

using FileTextureCache =
    std::unordered_map<FileTextureCacheKey, core::TextureId, FileTextureCacheKeyHash>;

[[nodiscard]] core::TextureId loadOrReuseFileTexture(const std::filesystem::path& resolvedPath,
                                                     scene::TextureColorSpace colorSpace,
                                                     scene::Scene& scene, FileTextureCache& cache,
                                                     MeshImportSummary& summary) {
    if (resolvedPath.empty()) {
        return {};
    }

    const FileTextureCacheKey key{RecentFiles::pathToUtf8(resolvedPath), colorSpace};
    if (const auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }

    auto texRes = loadTextureFromFile(resolvedPath, colorSpace);
    if (!texRes) {
        summary.warnings.push_back(texRes.error());
        cache.emplace(key, core::TextureId{});
        return {};
    }

    const core::TextureId texId = scene.addTexture(std::move(texRes).value());
    summary.addedTextures.push_back(texId);
    cache.emplace(key, texId);
    return texId;
}

// =============================================================================
// Wavefront .obj / .mtl Implementation
// =============================================================================

/// UTF-8 safe MaterialReader backed by std::filesystem::path + std::ifstream.
class FilesystemMaterialReader final : public tinyobj::MaterialReader {
public:
    explicit FilesystemMaterialReader(std::filesystem::path baseDir)
        : m_baseDir(std::move(baseDir)) {}

    bool operator()(const std::string& matId, std::vector<tinyobj::material_t>* materials,
                    std::map<std::string, int>* matMap, std::string* warn,
                    std::string* err) override {
        const std::filesystem::path mtlPath = resolveAssetPath(m_baseDir, matId);
        std::ifstream matStream(mtlPath, std::ios::binary);
        if (!matStream.is_open()) {
            if (warn != nullptr) {
                *warn += "Material file [" + matId + "] not found in [" +
                         RecentFiles::pathToUtf8(m_baseDir) + "]\n";
            }
            return false;
        }
        tinyobj::LoadMtl(matMap, materials, &matStream, warn, err);
        return true;
    }

private:
    std::filesystem::path m_baseDir;
};

struct ObjVertexKey {
    int vIdx = -1;
    int vnIdx = -1;
    int vtIdx = -1;

    [[nodiscard]] bool operator==(const ObjVertexKey& other) const noexcept = default;
};

struct ObjVertexKeyHash {
    [[nodiscard]] size_t operator()(const ObjVertexKey& k) const noexcept {
        size_t h = std::hash<int>{}(k.vIdx);
        h ^= std::hash<int>{}(k.vnIdx) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.vtIdx) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct ObjSubmeshBucket {
    int materialId = -1;
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec2> texCoords;
    std::vector<uint32_t> indices;
    std::unordered_map<ObjVertexKey, uint32_t, ObjVertexKeyHash> vertexMap;
    bool allVerticesHaveNormals = true;
    bool hasAnyTexCoord = false;
};

struct ExtractedObjSubmesh {
    scene::TriangleMesh mesh;
    int mtlMaterialId = -1;
};

struct ParsedObjData {
    std::vector<ExtractedObjSubmesh> submeshes;
    std::vector<tinyobj::material_t> materials;
    std::vector<std::string> warnings;
};

[[nodiscard]] core::Result<ParsedObjData>
parseObjSubmeshes(const std::filesystem::path& path,
                  std::optional<uint32_t> onlySubmeshIndex = std::nullopt) {
    if (path.empty()) {
        return core::Result<ParsedObjData>::err("OBJ file path cannot be empty");
    }

    const std::string utf8Path = RecentFiles::pathToUtf8(path);
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        if (ec) {
            return core::Result<ParsedObjData>::err("Failed to inspect OBJ file '" + utf8Path +
                                                    "': " + ec.message());
        }
        return core::Result<ParsedObjData>::err("OBJ file does not exist: '" + utf8Path + "'");
    }
    if (std::filesystem::is_directory(path, ec)) {
        return core::Result<ParsedObjData>::err("OBJ path is a directory, not a file: '" +
                                                utf8Path + "'");
    }

    std::ifstream objStream(path, std::ios::binary);
    if (!objStream.is_open()) {
        return core::Result<ParsedObjData>::err("Failed to open OBJ file for reading: '" +
                                                utf8Path + "'");
    }

    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warn;
    std::string err;

    FilesystemMaterialReader mtlReader(path.parent_path());
    const bool ok = tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, &objStream,
                                     &mtlReader, /*triangulate=*/true,
                                     /*default_vcols_fallback=*/false);
    if (!ok) {
        const std::string msg = err.empty()
                                    ? ("Failed to parse OBJ file '" + utf8Path + "'")
                                    : ("Failed to parse OBJ file '" + utf8Path + "': " + err);
        return core::Result<ParsedObjData>::err(msg);
    }

    ParsedObjData result;
    pushWarningLines(warn, result.warnings);

    const std::string stemName = RecentFiles::pathToUtf8(path.stem());
    const size_t numPositions = attrib.vertices.size() / 3u;
    const size_t numNormals = attrib.normals.size() / 3u;
    const size_t numTexCoords = attrib.texcoords.size() / 2u;

    uint32_t runningSubmeshIndex = 0;

    for (size_t shapeIdx = 0; shapeIdx < shapes.size(); ++shapeIdx) {
        const tinyobj::shape_t& shape = shapes[shapeIdx];
        const tinyobj::mesh_t& srcMesh = shape.mesh;

        // Deterministic first-appearance ordering of material buckets inside each shape.
        std::vector<ObjSubmeshBucket> buckets;
        std::unordered_map<int, size_t> matToBucket;

        size_t indexOffset = 0;
        for (size_t faceIdx = 0; faceIdx < srcMesh.num_face_vertices.size(); ++faceIdx) {
            const size_t fv = static_cast<size_t>(srcMesh.num_face_vertices[faceIdx]);
            if (indexOffset + fv > srcMesh.indices.size()) {
                break;
            }
            if (fv < 3) {
                indexOffset += fv;
                continue;
            }

            const int matId =
                (faceIdx < srcMesh.material_ids.size()) ? srcMesh.material_ids[faceIdx] : -1;

            size_t bucketIdx = 0;
            if (const auto it = matToBucket.find(matId); it != matToBucket.end()) {
                bucketIdx = it->second;
            } else {
                bucketIdx = buckets.size();
                matToBucket.emplace(matId, bucketIdx);
                ObjSubmeshBucket bucket;
                bucket.materialId = matId;
                buckets.push_back(std::move(bucket));
            }

            ObjSubmeshBucket& bucket = buckets[bucketIdx];

            auto getOrInsertVertex = [&](const tinyobj::index_t& idx) -> std::optional<uint32_t> {
                if (idx.vertex_index < 0 || static_cast<size_t>(idx.vertex_index) >= numPositions) {
                    return std::nullopt;
                }

                const int validVn =
                    (idx.normal_index >= 0 && static_cast<size_t>(idx.normal_index) < numNormals)
                        ? idx.normal_index
                        : -1;
                const int validVt = (idx.texcoord_index >= 0 &&
                                     static_cast<size_t>(idx.texcoord_index) < numTexCoords)
                                        ? idx.texcoord_index
                                        : -1;

                const ObjVertexKey key{idx.vertex_index, validVn, validVt};
                if (const auto it = bucket.vertexMap.find(key); it != bucket.vertexMap.end()) {
                    return it->second;
                }

                if (bucket.positions.size() >=
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                    return std::nullopt;
                }

                const auto newIdx = static_cast<uint32_t>(bucket.positions.size());
                bucket.vertexMap.emplace(key, newIdx);

                const size_t vBase = static_cast<size_t>(idx.vertex_index) * 3u;
                bucket.positions.emplace_back(finiteOr(attrib.vertices[vBase + 0u], 0.0f),
                                              finiteOr(attrib.vertices[vBase + 1u], 0.0f),
                                              finiteOr(attrib.vertices[vBase + 2u], 0.0f));

                if (validVn >= 0) {
                    const size_t vnBase = static_cast<size_t>(validVn) * 3u;
                    const glm::vec3 n{
                        finiteOr(attrib.normals[vnBase + 0u], 0.0f),
                        finiteOr(attrib.normals[vnBase + 1u], 0.0f),
                        finiteOr(attrib.normals[vnBase + 2u], 0.0f),
                    };
                    const float len = glm::length(n);
                    if (len > core::kEpsilon) {
                        bucket.normals.push_back(n / len);
                    } else {
                        bucket.normals.emplace_back(0.0f, 1.0f, 0.0f);
                        bucket.allVerticesHaveNormals = false;
                    }
                } else {
                    bucket.normals.emplace_back(0.0f, 1.0f, 0.0f);
                    bucket.allVerticesHaveNormals = false;
                }

                if (validVt >= 0) {
                    const size_t vtBase = static_cast<size_t>(validVt) * 2u;
                    const float rawU = finiteOr(attrib.texcoords[vtBase + 0u], 0.0f);
                    const float rawV = finiteOr(attrib.texcoords[vtBase + 1u], 0.0f);
                    // OBJ uses bottom-left UV origin; flip V to top-left origin for uniform
                    // Texture::sampleBilinear sampling across OBJ and glTF.
                    bucket.texCoords.emplace_back(rawU, 1.0f - rawV);
                    bucket.hasAnyTexCoord = true;
                } else {
                    bucket.texCoords.emplace_back(0.0f, 0.0f);
                }

                return newIdx;
            };

            // Triangulate defensively as a fan if any face still has > 3 vertices.
            for (size_t k = 1; k + 1 < fv; ++k) {
                const auto i0 = getOrInsertVertex(srcMesh.indices[indexOffset]);
                const auto i1 = getOrInsertVertex(srcMesh.indices[indexOffset + k]);
                const auto i2 = getOrInsertVertex(srcMesh.indices[indexOffset + k + 1u]);
                if (i0 && i1 && i2) {
                    bucket.indices.push_back(*i0);
                    bucket.indices.push_back(*i1);
                    bucket.indices.push_back(*i2);
                }
            }

            indexOffset += fv;
        }

        const bool multiMaterialShape = buckets.size() > 1;
        for (ObjSubmeshBucket& bucket : buckets) {
            if (bucket.positions.empty() || bucket.indices.size() < 3u) {
                continue;
            }

            const uint32_t currentSubmeshIdx = runningSubmeshIndex++;
            if (onlySubmeshIndex.has_value() && currentSubmeshIdx != *onlySubmeshIndex) {
                continue;
            }

            scene::TriangleMesh mesh;
            std::string meshName = !shape.name.empty() ? shape.name : stemName;
            if (meshName.empty()) {
                meshName = "OBJ Mesh";
            }
            if (bucket.materialId >= 0 &&
                static_cast<size_t>(bucket.materialId) < materials.size() &&
                !materials[static_cast<size_t>(bucket.materialId)].name.empty()) {
                if (multiMaterialShape || shape.name.empty()) {
                    meshName += " (" + materials[static_cast<size_t>(bucket.materialId)].name + ")";
                }
            }

            mesh.name = std::move(meshName);
            mesh.sourcePath = utf8Path;
            mesh.sourceSubmeshIndex = currentSubmeshIdx;
            mesh.positions = std::move(bucket.positions);
            if (bucket.allVerticesHaveNormals) {
                mesh.normals = std::move(bucket.normals);
            }
            if (bucket.hasAnyTexCoord) {
                mesh.texCoords = std::move(bucket.texCoords);
                mesh.hasTexCoords = true;
            }
            mesh.indices = std::move(bucket.indices);
            mesh.finalize();

            result.submeshes.push_back(ExtractedObjSubmesh{std::move(mesh), bucket.materialId});
            if (onlySubmeshIndex.has_value()) {
                result.materials = std::move(materials);
                return core::Result<ParsedObjData>::ok(std::move(result));
            }
        }
    }

    if (onlySubmeshIndex.has_value()) {
        return core::Result<ParsedObjData>::err(
            "Submesh index " + std::to_string(*onlySubmeshIndex) + " out of range for OBJ file '" +
            utf8Path + "' (available: " + std::to_string(runningSubmeshIndex) + ")");
    }

    result.materials = std::move(materials);
    return core::Result<ParsedObjData>::ok(std::move(result));
}

[[nodiscard]] scene::Material convertObjMaterial(const tinyobj::material_t& mtl, size_t mtlIndex,
                                                 const std::filesystem::path& baseDir,
                                                 scene::Scene& scene, FileTextureCache& texCache,
                                                 MeshImportSummary& summary) {
    scene::Material mat{};
    mat.name = mtl.name.empty() ? ("OBJ Material " + std::to_string(mtlIndex)) : mtl.name;

    mat.albedo = clampFiniteVec3(mtl.diffuse, 0.0f, 1.0f, glm::vec3{0.78f, 0.78f, 0.80f});
    mat.specular = clampFiniteVec3(mtl.specular, 0.0f, 1.0f, glm::vec3{0.35f});
    mat.shininess = clampFinite(mtl.shininess, 2.0f, 512.0f, 32.0f);

    if (std::isfinite(mtl.dissolve) && mtl.dissolve < 0.99f) {
        mat.transmission = std::clamp(1.0f - mtl.dissolve, 0.0f, 1.0f);
    }

    // tinyobj initializes ior to 1.0 when `Ni` is absent in the .mtl file.
    if (std::isfinite(mtl.ior) && mtl.ior > 1.001f) {
        mat.ior = std::clamp(mtl.ior, 1.0f, 3.0f);
    } else {
        mat.ior = 1.5f;
    }

    mat.emission = glm::vec3{
        std::max(0.0f, finiteOr(mtl.emission[0], 0.0f)),
        std::max(0.0f, finiteOr(mtl.emission[1], 0.0f)),
        std::max(0.0f, finiteOr(mtl.emission[2], 0.0f)),
    };

    mat.metallic = clampFinite(mtl.metallic, 0.0f, 1.0f, 0.0f);
    if (std::isfinite(mtl.roughness) && mtl.roughness > 0.0f) {
        mat.roughness = std::clamp(mtl.roughness, 0.0f, 1.0f);
    } else {
        mat.roughness = std::clamp(std::sqrt(2.0f / (mat.shininess + 2.0f)), 0.04f, 1.0f);
    }

    if (mat.metallic > 0.0f) {
        mat.reflectivity = std::clamp(mat.metallic * (1.0f - mat.roughness), 0.0f, 0.95f);
    } else if (mtl.illum == 3 || mtl.illum == 5 || mtl.illum == 8) {
        const float maxSpec = std::max({mat.specular.r, mat.specular.g, mat.specular.b});
        mat.reflectivity = std::clamp(maxSpec * 0.5f, 0.0f, 0.85f);
    }

    // Textures
    if (!mtl.diffuse_texname.empty()) {
        const std::filesystem::path texPath = resolveAssetPath(baseDir, mtl.diffuse_texname);
        mat.albedoTextureId = loadOrReuseFileTexture(texPath, scene::TextureColorSpace::Srgb, scene,
                                                     texCache, summary);
        // Many MTL files specify `map_Kd` without `Kd`; avoid multiplying the texture by black.
        if (mat.albedoTextureId.valid() && mat.albedo.r == 0.0f && mat.albedo.g == 0.0f &&
            mat.albedo.b == 0.0f) {
            mat.albedo = glm::vec3{1.0f};
        }
    }

    if (!mtl.normal_texname.empty()) {
        const std::filesystem::path texPath = resolveAssetPath(baseDir, mtl.normal_texname);
        mat.normalTextureId = loadOrReuseFileTexture(texPath, scene::TextureColorSpace::Linear,
                                                     scene, texCache, summary);
    } else if (!mtl.bump_texname.empty()) {
        const std::filesystem::path texPath = resolveAssetPath(baseDir, mtl.bump_texname);
        mat.normalTextureId = loadOrReuseFileTexture(texPath, scene::TextureColorSpace::Linear,
                                                     scene, texCache, summary);
        if (std::isfinite(mtl.bump_texopt.bump_multiplier) &&
            mtl.bump_texopt.bump_multiplier > 0.0f) {
            mat.normalStrength = std::clamp(mtl.bump_texopt.bump_multiplier, 0.0f, 4.0f);
        }
    }

    if (!mtl.emissive_texname.empty()) {
        const std::filesystem::path texPath = resolveAssetPath(baseDir, mtl.emissive_texname);
        mat.emissiveTextureId = loadOrReuseFileTexture(texPath, scene::TextureColorSpace::Srgb,
                                                       scene, texCache, summary);
        if (mat.emissiveTextureId.valid() && mat.emission.r == 0.0f && mat.emission.g == 0.0f &&
            mat.emission.b == 0.0f) {
            mat.emission = glm::vec3{1.0f};
        }
    }

    const std::string& mrTexName =
        !mtl.metallic_texname.empty() ? mtl.metallic_texname : mtl.roughness_texname;
    if (!mrTexName.empty()) {
        const std::filesystem::path texPath = resolveAssetPath(baseDir, mrTexName);
        mat.metallicRoughnessTextureId = loadOrReuseFileTexture(
            texPath, scene::TextureColorSpace::Linear, scene, texCache, summary);
    }

    return mat;
}

// =============================================================================
// glTF 2.0 / .glb Implementation
// =============================================================================

struct CgltfDeleter {
    void operator()(cgltf_data* data) const noexcept {
        if (data != nullptr) {
            cgltf_free(data);
        }
    }
};

using CgltfDataPtr = std::unique_ptr<cgltf_data, CgltfDeleter>;

cgltf_result cgltfReadFileUtf8(const cgltf_memory_options* memoryOptions,
                               const cgltf_file_options* /*fileOptions*/, const char* path,
                               cgltf_size* size, void** data) {
    if (path == nullptr || size == nullptr || data == nullptr) {
        return cgltf_result_invalid_options;
    }

    const std::filesystem::path fsPath = RecentFiles::utf8ToPath(path);
    std::ifstream in(fsPath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return cgltf_result_file_not_found;
    }

    const std::streampos endPos = in.tellg();
    if (endPos < 0) {
        return cgltf_result_io_error;
    }

    const auto fileSize = static_cast<cgltf_size>(endPos);
    const cgltf_size readSize = (*size > 0) ? *size : fileSize;
    if (fileSize < readSize) {
        return cgltf_result_data_too_short;
    }

    in.seekg(0, std::ios::beg);

    const cgltf_size allocSize = readSize > 0 ? readSize : 1;
    void* buffer = (memoryOptions != nullptr && memoryOptions->alloc_func != nullptr)
                       ? memoryOptions->alloc_func(memoryOptions->user_data, allocSize)
                       : std::malloc(allocSize);
    if (buffer == nullptr) {
        return cgltf_result_out_of_memory;
    }

    if (readSize > 0) {
        in.read(static_cast<char*>(buffer), static_cast<std::streamsize>(readSize));
        if (!in || in.gcount() != static_cast<std::streamsize>(readSize)) {
            if (memoryOptions != nullptr && memoryOptions->free_func != nullptr) {
                memoryOptions->free_func(memoryOptions->user_data, buffer);
            } else {
                std::free(buffer);
            }
            return cgltf_result_io_error;
        }
    }

    *size = readSize;
    *data = buffer;
    return cgltf_result_success;
}

void cgltfReleaseFileUtf8(const cgltf_memory_options* memoryOptions,
                          const cgltf_file_options* /*fileOptions*/, void* data) {
    if (data == nullptr) {
        return;
    }
    if (memoryOptions != nullptr && memoryOptions->free_func != nullptr) {
        memoryOptions->free_func(memoryOptions->user_data, data);
    } else {
        std::free(data);
    }
}

[[nodiscard]] std::string_view cgltfResultToString(cgltf_result res) noexcept {
    switch (res) {
    case cgltf_result_success:
        return "success";
    case cgltf_result_data_too_short:
        return "data too short";
    case cgltf_result_unknown_format:
        return "unknown format";
    case cgltf_result_invalid_json:
        return "invalid JSON";
    case cgltf_result_invalid_gltf:
        return "invalid glTF structure";
    case cgltf_result_invalid_options:
        return "invalid options";
    case cgltf_result_file_not_found:
        return "referenced buffer file not found";
    case cgltf_result_io_error:
        return "I/O error";
    case cgltf_result_out_of_memory:
        return "out of memory";
    case cgltf_result_legacy_gltf:
        return "legacy glTF 1.0 is not supported";
    case cgltf_result_max_enum:
        break;
    }
    return "unknown cgltf error";
}

[[nodiscard]] core::Result<std::vector<uint8_t>> decodeBase64(std::string_view encoded) {
    static constexpr auto kDecodeTable = []() constexpr {
        std::array<int8_t, 256> table{};
        for (auto& v : table) {
            v = -1;
        }
        for (int i = 0; i < 26; ++i) {
            table[static_cast<size_t>('A' + i)] = static_cast<int8_t>(i);
            table[static_cast<size_t>('a' + i)] = static_cast<int8_t>(26 + i);
        }
        for (int i = 0; i < 10; ++i) {
            table[static_cast<size_t>('0' + i)] = static_cast<int8_t>(52 + i);
        }
        table[static_cast<size_t>('+')] = 62;
        table[static_cast<size_t>('/')] = 63;
        return table;
    }();

    std::vector<uint8_t> out;
    out.reserve((encoded.size() / 4u) * 3u);

    uint32_t accum = 0;
    int bits = 0;
    bool sawPadding = false;

    for (const char ch : encoded) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            continue;
        }
        if (ch == '=') {
            sawPadding = true;
            continue;
        }
        if (sawPadding) {
            return core::Result<std::vector<uint8_t>>::err(
                "Invalid base64 data URI: non-padding character after '='");
        }
        const int8_t val = kDecodeTable[static_cast<unsigned char>(ch)];
        if (val < 0) {
            return core::Result<std::vector<uint8_t>>::err(
                "Invalid base64 data URI: unexpected character");
        }
        accum = (accum << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((accum >> bits) & 0xFFu));
        }
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(out));
}

struct ParsedGltfDocument {
    // `fileBytes` MUST be declared before `data` so `data` (which may point into `fileBytes` for
    // `.glb` binary chunks) is freed before `fileBytes` is destroyed.
    std::vector<uint8_t> fileBytes;
    CgltfDataPtr data;
};

[[nodiscard]] core::Result<ParsedGltfDocument> loadGltfDocument(const std::filesystem::path& path) {
    auto bytesRes = readBinaryFile(path, "glTF");
    if (!bytesRes) {
        return core::Result<ParsedGltfDocument>::err(bytesRes.error());
    }

    ParsedGltfDocument doc;
    doc.fileBytes = std::move(bytesRes).value();

    cgltf_options options{};
    options.file.read = &cgltfReadFileUtf8;
    options.file.release = &cgltfReleaseFileUtf8;

    const std::string utf8Path = RecentFiles::pathToUtf8(path);

    cgltf_data* rawData = nullptr;
    const cgltf_result parseRes =
        cgltf_parse(&options, doc.fileBytes.data(), doc.fileBytes.size(), &rawData);
    if (parseRes != cgltf_result_success || rawData == nullptr) {
        return core::Result<ParsedGltfDocument>::err(
            "Failed to parse glTF file '" + utf8Path +
            "': " + std::string(cgltfResultToString(parseRes)));
    }
    doc.data.reset(rawData);

    const cgltf_result bufRes = cgltf_load_buffers(&options, doc.data.get(), utf8Path.c_str());
    if (bufRes != cgltf_result_success) {
        return core::Result<ParsedGltfDocument>::err(
            "Failed to load glTF buffers for '" + utf8Path +
            "': " + std::string(cgltfResultToString(bufRes)));
    }

    const cgltf_result valRes = cgltf_validate(doc.data.get());
    if (valRes != cgltf_result_success) {
        return core::Result<ParsedGltfDocument>::err(
            "Invalid glTF asset '" + utf8Path + "': " + std::string(cgltfResultToString(valRes)));
    }

    return core::Result<ParsedGltfDocument>::ok(std::move(doc));
}

[[nodiscard]] bool readAccessorElementFloats(const cgltf_accessor* accessor,
                                             std::vector<float>& out, size_t expectedComps) {
    if (accessor == nullptr || accessor->count == 0) {
        return false;
    }
    const cgltf_size compCount = cgltf_num_components(accessor->type);
    if (compCount < expectedComps || compCount > 4) {
        return false;
    }

    if (accessor->is_sparse) {
        const cgltf_size totalFloats = accessor->count * compCount;
        std::vector<float> unpacked(totalFloats, 0.0f);
        if (cgltf_accessor_unpack_floats(accessor, unpacked.data(), totalFloats) != totalFloats) {
            return false;
        }
        out.resize(accessor->count * expectedComps);
        for (cgltf_size i = 0; i < accessor->count; ++i) {
            for (size_t c = 0; c < expectedComps; ++c) {
                out[i * expectedComps + c] = unpacked[i * compCount + c];
            }
        }
        return true;
    }

    out.resize(accessor->count * expectedComps);
    float elem[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (cgltf_size i = 0; i < accessor->count; ++i) {
        if (!cgltf_accessor_read_float(accessor, i, elem, compCount)) {
            return false;
        }
        for (size_t c = 0; c < expectedComps; ++c) {
            out[i * expectedComps + c] = elem[c];
        }
    }
    return true;
}

[[nodiscard]] std::optional<scene::TriangleMesh>
extractGltfPrimitive(const cgltf_mesh& gltfMesh, size_t primIdx, const std::string& utf8Path,
                     const std::string& stemName, uint32_t submeshIndex,
                     std::vector<std::string>& warnings) {
    const cgltf_primitive& prim = gltfMesh.primitives[primIdx];
    if (prim.type != cgltf_primitive_type_triangles) {
        warnings.push_back("Skipping non-triangle glTF primitive (mode " +
                           std::to_string(static_cast<int>(prim.type)) + ") in '" + utf8Path + "'");
        return std::nullopt;
    }

    const cgltf_accessor* posAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
    if (posAcc == nullptr || posAcc->count == 0) {
        warnings.push_back("Skipping glTF primitive without POSITION attribute in '" + utf8Path +
                           "'");
        return std::nullopt;
    }
    if (posAcc->count > static_cast<cgltf_size>(std::numeric_limits<uint32_t>::max())) {
        warnings.push_back("Skipping glTF primitive exceeding uint32 vertex limit in '" + utf8Path +
                           "'");
        return std::nullopt;
    }

    const size_t vertexCount = static_cast<size_t>(posAcc->count);
    std::vector<float> posFloats;
    if (!readAccessorElementFloats(posAcc, posFloats, 3)) {
        warnings.push_back("Failed to read POSITION accessor in '" + utf8Path + "'");
        return std::nullopt;
    }

    scene::TriangleMesh mesh;
    std::string baseName = (gltfMesh.name != nullptr && gltfMesh.name[0] != '\0')
                               ? std::string(gltfMesh.name)
                               : stemName;
    if (baseName.empty()) {
        baseName = "glTF Mesh";
    }
    if (gltfMesh.primitives_count > 1) {
        baseName += "_" + std::to_string(primIdx);
    }
    mesh.name = std::move(baseName);
    mesh.sourcePath = utf8Path;
    mesh.sourceSubmeshIndex = submeshIndex;

    mesh.positions.reserve(vertexCount);
    for (size_t v = 0; v < vertexCount; ++v) {
        mesh.positions.emplace_back(finiteOr(posFloats[v * 3u + 0u], 0.0f),
                                    finiteOr(posFloats[v * 3u + 1u], 0.0f),
                                    finiteOr(posFloats[v * 3u + 2u], 0.0f));
    }

    if (const cgltf_accessor* normAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_normal, 0);
        normAcc != nullptr && normAcc->count == posAcc->count) {
        std::vector<float> normFloats;
        if (readAccessorElementFloats(normAcc, normFloats, 3)) {
            mesh.normals.reserve(vertexCount);
            bool allValid = true;
            for (size_t v = 0; v < vertexCount; ++v) {
                const glm::vec3 n{
                    finiteOr(normFloats[v * 3u + 0u], 0.0f),
                    finiteOr(normFloats[v * 3u + 1u], 0.0f),
                    finiteOr(normFloats[v * 3u + 2u], 0.0f),
                };
                const float len = glm::length(n);
                if (len > core::kEpsilon) {
                    mesh.normals.push_back(n / len);
                } else {
                    allValid = false;
                    break;
                }
            }
            if (!allValid) {
                mesh.normals.clear();
            }
        }
    }

    if (const cgltf_accessor* uvAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, 0);
        uvAcc != nullptr && uvAcc->count == posAcc->count) {
        std::vector<float> uvFloats;
        if (readAccessorElementFloats(uvAcc, uvFloats, 2)) {
            mesh.texCoords.reserve(vertexCount);
            for (size_t v = 0; v < vertexCount; ++v) {
                // glTF UV origin is already top-left, matching Texture::sampleBilinear.
                mesh.texCoords.emplace_back(finiteOr(uvFloats[v * 2u + 0u], 0.0f),
                                            finiteOr(uvFloats[v * 2u + 1u], 0.0f));
            }
            mesh.hasTexCoords = true;
        }
    }

    if (const cgltf_accessor* tanAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_tangent, 0);
        tanAcc != nullptr && tanAcc->count == posAcc->count) {
        std::vector<float> tanFloats;
        if (readAccessorElementFloats(tanAcc, tanFloats, 4)) {
            mesh.tangents.reserve(vertexCount);
            bool allValid = true;
            for (size_t v = 0; v < vertexCount; ++v) {
                const glm::vec3 t{
                    finiteOr(tanFloats[v * 4u + 0u], 0.0f),
                    finiteOr(tanFloats[v * 4u + 1u], 0.0f),
                    finiteOr(tanFloats[v * 4u + 2u], 0.0f),
                };
                const float len = glm::length(t);
                if (len > core::kEpsilon) {
                    const float handedness = (tanFloats[v * 4u + 3u] < 0.0f) ? -1.0f : 1.0f;
                    mesh.tangents.emplace_back(t / len, handedness);
                } else {
                    allValid = false;
                    break;
                }
            }
            if (allValid) {
                mesh.hasTangents = true;
            } else {
                mesh.tangents.clear();
            }
        }
    }

    if (prim.indices != nullptr) {
        const size_t triCount = static_cast<size_t>(prim.indices->count / 3u);
        mesh.indices.reserve(triCount * 3u);
        for (size_t t = 0; t < triCount; ++t) {
            const cgltf_size i0 = cgltf_accessor_read_index(prim.indices, t * 3u + 0u);
            const cgltf_size i1 = cgltf_accessor_read_index(prim.indices, t * 3u + 1u);
            const cgltf_size i2 = cgltf_accessor_read_index(prim.indices, t * 3u + 2u);
            if (i0 < vertexCount && i1 < vertexCount && i2 < vertexCount) {
                mesh.indices.push_back(static_cast<uint32_t>(i0));
                mesh.indices.push_back(static_cast<uint32_t>(i1));
                mesh.indices.push_back(static_cast<uint32_t>(i2));
            }
        }
    } else {
        const size_t triCount = vertexCount / 3u;
        mesh.indices.reserve(triCount * 3u);
        for (size_t i = 0; i < triCount * 3u; ++i) {
            mesh.indices.push_back(static_cast<uint32_t>(i));
        }
    }

    if (mesh.indices.size() < 3u) {
        warnings.push_back("Skipping glTF primitive with zero valid triangles in '" + utf8Path +
                           "'");
        return std::nullopt;
    }

    mesh.finalize();
    return mesh;
}

struct GltfImageCacheKey {
    const cgltf_image* image = nullptr;
    scene::TextureColorSpace colorSpace = scene::TextureColorSpace::Srgb;

    [[nodiscard]] bool operator==(const GltfImageCacheKey& other) const noexcept = default;
};

struct GltfImageCacheKeyHash {
    [[nodiscard]] size_t operator()(const GltfImageCacheKey& key) const noexcept {
        const size_t h1 = std::hash<const cgltf_image*>{}(key.image);
        const size_t h2 = std::hash<int>{}(static_cast<int>(key.colorSpace));
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

using GltfImageCache =
    std::unordered_map<GltfImageCacheKey, core::TextureId, GltfImageCacheKeyHash>;

struct GltfPrimitiveKey {
    size_t meshIdx = 0;
    size_t primIdx = 0;

    [[nodiscard]] bool operator==(const GltfPrimitiveKey& other) const noexcept = default;
};

struct GltfPrimitiveKeyHash {
    [[nodiscard]] size_t operator()(const GltfPrimitiveKey& key) const noexcept {
        const size_t h1 = std::hash<size_t>{}(key.meshIdx);
        const size_t h2 = std::hash<size_t>{}(key.primIdx);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

[[nodiscard]] core::TextureId loadGltfTexture(const cgltf_data* data, const cgltf_texture* gltfTex,
                                              scene::TextureColorSpace colorSpace,
                                              const std::filesystem::path& baseDir,
                                              scene::Scene& scene, GltfImageCache& imageCache,
                                              FileTextureCache& fileCache,
                                              MeshImportSummary& summary) {
    if (gltfTex == nullptr || gltfTex->image == nullptr) {
        return {};
    }

    const cgltf_image* image = gltfTex->image;
    const GltfImageCacheKey cacheKey{image, colorSpace};
    if (const auto it = imageCache.find(cacheKey); it != imageCache.end()) {
        return it->second;
    }

    std::string texName;
    if (gltfTex->name != nullptr && gltfTex->name[0] != '\0') {
        texName = gltfTex->name;
    } else if (image->name != nullptr && image->name[0] != '\0') {
        texName = image->name;
    } else {
        const size_t imgIdx = static_cast<size_t>(cgltf_image_index(data, image));
        texName = "glTF Texture " + std::to_string(imgIdx);
    }

    core::TextureId resultId{};

    if (image->buffer_view != nullptr) {
        const uint8_t* ptr = cgltf_buffer_view_data(image->buffer_view);
        const size_t byteLen = static_cast<size_t>(image->buffer_view->size);
        const bool boundsOk = ptr != nullptr && byteLen > 0 &&
                              (image->buffer_view->data != nullptr ||
                               (image->buffer_view->buffer != nullptr &&
                                image->buffer_view->offset + image->buffer_view->size <=
                                    image->buffer_view->buffer->size));
        if (!boundsOk) {
            summary.warnings.push_back("Invalid embedded buffer_view for glTF texture '" + texName +
                                       "'");
        } else {
            auto texRes =
                loadTextureFromMemory(std::span<const uint8_t>(ptr, byteLen), colorSpace, texName);
            if (!texRes) {
                summary.warnings.push_back(texRes.error());
            } else {
                resultId = scene.addTexture(std::move(texRes).value());
                summary.addedTextures.push_back(resultId);
            }
        }
    } else if (image->uri != nullptr && image->uri[0] != '\0') {
        const std::string_view uriView(image->uri);
        const std::string lowerPrefix =
            toLowerAscii(uriView.substr(0, std::min<size_t>(5u, uriView.size())));
        if (lowerPrefix == "data:") {
            const size_t commaPos = uriView.find(',');
            const std::string headerLower = (commaPos != std::string_view::npos)
                                                ? toLowerAscii(uriView.substr(0, commaPos))
                                                : "";
            if (commaPos == std::string_view::npos ||
                headerLower.find(";base64") == std::string::npos) {
                summary.warnings.push_back("Unsupported non-base64 data URI for glTF texture '" +
                                           texName + "'");
            } else {
                auto decodedRes = decodeBase64(uriView.substr(commaPos + 1u));
                if (!decodedRes) {
                    summary.warnings.push_back("Failed to decode base64 glTF texture '" + texName +
                                               "': " + decodedRes.error());
                } else {
                    auto texRes = loadTextureFromMemory(decodedRes.value(), colorSpace, texName);
                    if (!texRes) {
                        summary.warnings.push_back(texRes.error());
                    } else {
                        resultId = scene.addTexture(std::move(texRes).value());
                        summary.addedTextures.push_back(resultId);
                    }
                }
            }
        } else {
            std::string decodedUri(image->uri);
            decodedUri.push_back('\0');
            const cgltf_size decodedLen = cgltf_decode_uri(decodedUri.data());
            decodedUri.resize(static_cast<size_t>(decodedLen));

            const std::filesystem::path resolvedPath = resolveAssetPath(baseDir, decodedUri);
            resultId = loadOrReuseFileTexture(resolvedPath, colorSpace, scene, fileCache, summary);
        }
    } else {
        summary.warnings.push_back("glTF texture '" + texName +
                                   "' has neither buffer_view nor URI");
    }

    imageCache.emplace(cacheKey, resultId);
    return resultId;
}

[[nodiscard]] core::MaterialId getOrCreateGltfMaterial(
    const cgltf_data* data, const cgltf_material* gltfMat, const std::filesystem::path& baseDir,
    scene::Scene& scene, std::unordered_map<const cgltf_material*, core::MaterialId>& matCache,
    GltfImageCache& imageCache, FileTextureCache& fileCache, MeshImportSummary& summary) {
    if (gltfMat == nullptr) {
        return scene.materials().empty() ? core::MaterialId{} : scene.materials().front().id;
    }

    if (const auto it = matCache.find(gltfMat); it != matCache.end()) {
        return it->second;
    }

    const size_t matIdx = static_cast<size_t>(cgltf_material_index(data, gltfMat));
    scene::Material mat{};
    mat.name = (gltfMat->name != nullptr && gltfMat->name[0] != '\0')
                   ? std::string(gltfMat->name)
                   : ("glTF Material " + std::to_string(matIdx));

    if (gltfMat->has_pbr_metallic_roughness) {
        const cgltf_pbr_metallic_roughness& pbr = gltfMat->pbr_metallic_roughness;
        mat.albedo = clampFiniteVec3(pbr.base_color_factor, 0.0f, 1.0f, glm::vec3{1.0f});
        mat.metallic = clampFinite(pbr.metallic_factor, 0.0f, 1.0f, 0.0f);
        mat.roughness = clampFinite(pbr.roughness_factor, 0.0f, 1.0f, 0.5f);

        if (pbr.base_color_texture.texture != nullptr) {
            mat.albedoTextureId = loadGltfTexture(data, pbr.base_color_texture.texture,
                                                  scene::TextureColorSpace::Srgb, baseDir, scene,
                                                  imageCache, fileCache, summary);
        }
        if (pbr.metallic_roughness_texture.texture != nullptr) {
            mat.metallicRoughnessTextureId = loadGltfTexture(
                data, pbr.metallic_roughness_texture.texture, scene::TextureColorSpace::Linear,
                baseDir, scene, imageCache, fileCache, summary);
        }
    }

    // Derive crisp Whitted Blinn-Phong highlights and reflection from PBR metallic/roughness.
    const float r = std::clamp(mat.roughness, 0.04f, 1.0f);
    const float r4 = r * r * r * r;
    mat.shininess = std::clamp(2.0f / std::max(r4, 0.004f) - 2.0f, 4.0f, 512.0f);
    mat.specular = glm::mix(glm::vec3{0.35f}, mat.albedo, mat.metallic);

    const float metalReflectivity = mat.metallic * (1.0f - mat.roughness);
    const float smoothDielectricFresnel =
        (1.0f - mat.metallic) * 0.08f * (1.0f - mat.roughness) * (1.0f - mat.roughness);
    mat.reflectivity = std::clamp(metalReflectivity + smoothDielectricFresnel, 0.0f, 0.95f);

    if (gltfMat->normal_texture.texture != nullptr) {
        mat.normalTextureId =
            loadGltfTexture(data, gltfMat->normal_texture.texture, scene::TextureColorSpace::Linear,
                            baseDir, scene, imageCache, fileCache, summary);
        mat.normalStrength = clampFinite(gltfMat->normal_texture.scale, 0.0f, 4.0f, 1.0f);
    }

    mat.emission = glm::vec3{
        std::max(0.0f, finiteOr(gltfMat->emissive_factor[0], 0.0f)),
        std::max(0.0f, finiteOr(gltfMat->emissive_factor[1], 0.0f)),
        std::max(0.0f, finiteOr(gltfMat->emissive_factor[2], 0.0f)),
    };
    if (gltfMat->has_emissive_strength) {
        mat.emissiveStrength =
            std::max(0.0f, finiteOr(gltfMat->emissive_strength.emissive_strength, 1.0f));
    }
    if (gltfMat->emissive_texture.texture != nullptr) {
        mat.emissiveTextureId =
            loadGltfTexture(data, gltfMat->emissive_texture.texture, scene::TextureColorSpace::Srgb,
                            baseDir, scene, imageCache, fileCache, summary);
    }

    if (gltfMat->has_transmission) {
        mat.transmission = clampFinite(gltfMat->transmission.transmission_factor, 0.0f, 1.0f, 0.0f);
    }
    if (gltfMat->has_ior && std::isfinite(gltfMat->ior.ior) && gltfMat->ior.ior >= 1.0f) {
        mat.ior = std::clamp(gltfMat->ior.ior, 1.0f, 3.0f);
    }
    if (gltfMat->has_anisotropy) {
        mat.anisotropy = clampFinite(gltfMat->anisotropy.anisotropy_strength, 0.0f, 1.0f, 0.0f);
        mat.anisotropyRotationDeg =
            finiteOr(gltfMat->anisotropy.anisotropy_rotation, 0.0f) * core::kRadToDeg;
    }
    if (gltfMat->has_clearcoat) {
        mat.clearcoat = clampFinite(gltfMat->clearcoat.clearcoat_factor, 0.0f, 1.0f, 0.0f);
        mat.clearcoatRoughness =
            clampFinite(gltfMat->clearcoat.clearcoat_roughness_factor, 0.01f, 1.0f, 0.05f);
    }
    if (gltfMat->has_volume) {
        mat.volumeAttenuationColor =
            clampFiniteVec3(gltfMat->volume.attenuation_color, 0.001f, 1.0f, glm::vec3{1.0f});
        const float attDist = gltfMat->volume.attenuation_distance;
        // cgltf defaults omitted attenuationDistance to FLT_MAX (glTF +Infinity = no absorption).
        mat.volumeAttenuationDistance = (std::isfinite(attDist) && attDist > 0.0f &&
                                         attDist < 0.5f * std::numeric_limits<float>::max())
                                            ? attDist
                                            : 0.0f;
    }

    const core::MaterialId matId = scene.addMaterial(std::move(mat));
    summary.addedMaterials.push_back(matId);
    matCache.emplace(gltfMat, matId);
    return matId;
}

[[nodiscard]] glm::mat4 cgltfMatrixToGlm(const cgltf_float raw[16]) noexcept {
    glm::mat4 mat{1.0f};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            mat[col][row] = finiteOr(raw[col * 4 + row], (col == row) ? 1.0f : 0.0f);
        }
    }
    return mat;
}

[[nodiscard]] core::Result<scene::TriangleMesh> loadGltfSubmesh(const std::filesystem::path& path,
                                                                uint32_t submeshIndex) {
    auto docRes = loadGltfDocument(path);
    if (!docRes) {
        return core::Result<scene::TriangleMesh>::err(docRes.error());
    }

    const cgltf_data* data = docRes.value().data.get();
    const std::string utf8Path = RecentFiles::pathToUtf8(path);
    const std::string stemName = RecentFiles::pathToUtf8(path.stem());

    std::vector<std::string> warnings;
    uint32_t runningSubmeshIndex = 0;

    for (size_t meshIdx = 0; meshIdx < data->meshes_count; ++meshIdx) {
        const cgltf_mesh& gltfMesh = data->meshes[meshIdx];
        for (size_t primIdx = 0; primIdx < gltfMesh.primitives_count; ++primIdx) {
            const cgltf_primitive& prim = gltfMesh.primitives[primIdx];
            if (prim.type != cgltf_primitive_type_triangles) {
                continue;
            }
            const uint32_t currentIdx = runningSubmeshIndex++;
            if (currentIdx != submeshIndex) {
                continue;
            }

            auto extracted =
                extractGltfPrimitive(gltfMesh, primIdx, utf8Path, stemName, currentIdx, warnings);
            if (!extracted.has_value()) {
                return core::Result<scene::TriangleMesh>::err("Failed to extract glTF submesh " +
                                                              std::to_string(submeshIndex) +
                                                              " from '" + utf8Path + "'");
            }
            return core::Result<scene::TriangleMesh>::ok(std::move(*extracted));
        }
    }

    return core::Result<scene::TriangleMesh>::err(
        "Submesh index " + std::to_string(submeshIndex) + " out of range for glTF file '" +
        utf8Path + "' (available: " + std::to_string(runningSubmeshIndex) + ")");
}

} // namespace

core::Result<MeshImportSummary> importObjIntoScene(const std::filesystem::path& path,
                                                   scene::Scene& scene,
                                                   const MeshImportOptions& options) {
    try {
        auto parsedRes = parseObjSubmeshes(path);
        if (!parsedRes) {
            return core::Result<MeshImportSummary>::err(parsedRes.error());
        }

        ParsedObjData parsed = std::move(parsedRes).value();
        if (parsed.submeshes.empty()) {
            return core::Result<MeshImportSummary>::err("OBJ file contains no valid triangles: '" +
                                                        RecentFiles::pathToUtf8(path) + "'");
        }

        MeshImportSummary summary;
        summary.warnings = std::move(parsed.warnings);

        const std::filesystem::path baseDir = path.parent_path();
        FileTextureCache texCache;
        std::unordered_map<int, core::MaterialId> mtlToSceneMat;

        const core::MaterialId defaultMatId =
            scene.materials().empty() ? core::MaterialId{} : scene.materials().front().id;

        for (ExtractedObjSubmesh& item : parsed.submeshes) {
            core::MaterialId resolvedMatId = defaultMatId;
            if (item.mtlMaterialId >= 0 &&
                static_cast<size_t>(item.mtlMaterialId) < parsed.materials.size()) {
                if (const auto it = mtlToSceneMat.find(item.mtlMaterialId);
                    it != mtlToSceneMat.end()) {
                    resolvedMatId = it->second;
                } else {
                    scene::Material mat = convertObjMaterial(
                        parsed.materials[static_cast<size_t>(item.mtlMaterialId)],
                        static_cast<size_t>(item.mtlMaterialId), baseDir, scene, texCache, summary);
                    resolvedMatId = scene.addMaterial(std::move(mat));
                    summary.addedMaterials.push_back(resolvedMatId);
                    mtlToSceneMat.emplace(item.mtlMaterialId, resolvedMatId);
                }
            }

            summary.totalVertices += item.mesh.vertexCount();
            summary.totalTriangles += item.mesh.triangleCount();

            const std::string objName = item.mesh.name;
            const core::MeshId meshId = scene.addMesh(std::move(item.mesh));
            summary.addedMeshes.push_back(meshId);

            const core::ObjectId objId =
                scene.addMeshObject(meshId, objName, core::Transform{}, resolvedMatId);
            summary.addedObjects.push_back(objId);
        }

        applyImportTransformOptions(scene, summary.addedObjects, options);
        assignImportGroupName(scene, summary.addedObjects, path);
        return core::Result<MeshImportSummary>::ok(std::move(summary));
    } catch (const std::exception& ex) {
        return core::Result<MeshImportSummary>::err(std::string("Failed to import OBJ model: ") +
                                                    ex.what());
    } catch (...) {
        return core::Result<MeshImportSummary>::err("Unknown error importing OBJ model");
    }
}

core::Result<MeshImportSummary> importGltfIntoScene(const std::filesystem::path& path,
                                                    scene::Scene& scene,
                                                    const MeshImportOptions& options) {
    try {
        auto docRes = loadGltfDocument(path);
        if (!docRes) {
            return core::Result<MeshImportSummary>::err(docRes.error());
        }

        const cgltf_data* data = docRes.value().data.get();
        const std::string utf8Path = RecentFiles::pathToUtf8(path);
        const std::string stemName = RecentFiles::pathToUtf8(path.stem());
        const std::filesystem::path baseDir = path.parent_path();

        MeshImportSummary summary;

        // Pre-assign deterministic submesh indices in (meshIdx, primIdx) order so
        // loadSubmeshFromFile() always matches regardless of glTF node traversal order.
        std::unordered_map<GltfPrimitiveKey, uint32_t, GltfPrimitiveKeyHash> primSubmeshIndex;
        uint32_t runningSubmeshIndex = 0;
        for (size_t meshIdx = 0; meshIdx < data->meshes_count; ++meshIdx) {
            const cgltf_mesh& gltfMesh = data->meshes[meshIdx];
            for (size_t primIdx = 0; primIdx < gltfMesh.primitives_count; ++primIdx) {
                if (gltfMesh.primitives[primIdx].type == cgltf_primitive_type_triangles) {
                    primSubmeshIndex.emplace(GltfPrimitiveKey{meshIdx, primIdx},
                                             runningSubmeshIndex++);
                }
            }
        }

        std::unordered_map<GltfPrimitiveKey, core::MeshId, GltfPrimitiveKeyHash> meshCache;
        std::unordered_map<const cgltf_material*, core::MaterialId> matCache;
        GltfImageCache imageCache;
        FileTextureCache fileCache;

        auto getOrCreatePrimitiveMesh = [&](size_t meshIdx, size_t primIdx) -> core::MeshId {
            const GltfPrimitiveKey key{meshIdx, primIdx};
            if (const auto it = meshCache.find(key); it != meshCache.end()) {
                return it->second;
            }

            const cgltf_mesh& gltfMesh = data->meshes[meshIdx];
            const auto subIt = primSubmeshIndex.find(key);
            const uint32_t submeshIdx = (subIt != primSubmeshIndex.end()) ? subIt->second : 0u;

            auto extracted = extractGltfPrimitive(gltfMesh, primIdx, utf8Path, stemName, submeshIdx,
                                                  summary.warnings);
            if (!extracted.has_value()) {
                meshCache.emplace(key, core::MeshId{});
                return {};
            }

            summary.totalVertices += extracted->vertexCount();
            summary.totalTriangles += extracted->triangleCount();

            const core::MeshId meshId = scene.addMesh(std::move(*extracted));
            summary.addedMeshes.push_back(meshId);
            meshCache.emplace(key, meshId);
            return meshId;
        };

        auto instantiateMeshPrimitives = [&](const cgltf_mesh* gltfMesh,
                                             const std::string& nodeBaseName,
                                             const core::Transform& worldTransform) {
            if (gltfMesh == nullptr) {
                return;
            }
            const size_t meshIdx = static_cast<size_t>(cgltf_mesh_index(data, gltfMesh));
            for (size_t primIdx = 0; primIdx < gltfMesh->primitives_count; ++primIdx) {
                const core::MeshId meshId = getOrCreatePrimitiveMesh(meshIdx, primIdx);
                if (!meshId.valid()) {
                    continue;
                }

                const core::MaterialId matId =
                    getOrCreateGltfMaterial(data, gltfMesh->primitives[primIdx].material, baseDir,
                                            scene, matCache, imageCache, fileCache, summary);

                std::string objName = nodeBaseName;
                if (objName.empty()) {
                    if (const auto meshPtr = scene.findMesh(meshId)) {
                        objName = meshPtr->name;
                    } else {
                        objName = "glTF Object";
                    }
                } else if (gltfMesh->primitives_count > 1) {
                    objName += "_" + std::to_string(primIdx);
                }

                const core::ObjectId objId =
                    scene.addMeshObject(meshId, std::move(objName), worldTransform, matId);
                summary.addedObjects.push_back(objId);
            }
        };

        std::unordered_set<const cgltf_node*> activeStack;
        auto traverseNode = [&](auto&& self, const cgltf_node* node, uint32_t depth) -> void {
            if (node == nullptr || depth > kMaxGltfHierarchyDepth) {
                return;
            }
            if (!activeStack.insert(node).second) {
                summary.warnings.push_back("Detected cyclic glTF node hierarchy in '" + utf8Path +
                                           "'");
                return;
            }

            if (node->mesh != nullptr) {
                cgltf_float rawWorld[16];
                cgltf_node_transform_world(node, rawWorld);
                core::Transform worldTransform =
                    core::Transform::fromMatrix(cgltfMatrixToGlm(rawWorld));
                worldTransform.scale = worldTransform.safeScale();

                const std::string nodeName =
                    (node->name != nullptr && node->name[0] != '\0') ? std::string(node->name) : "";
                instantiateMeshPrimitives(node->mesh, nodeName, worldTransform);
            }

            for (size_t i = 0; i < node->children_count; ++i) {
                self(self, node->children[i], depth + 1u);
            }
            activeStack.erase(node);
        };

        if (data->scene != nullptr) {
            for (size_t i = 0; i < data->scene->nodes_count; ++i) {
                traverseNode(traverseNode, data->scene->nodes[i], 0u);
            }
        } else if (data->scenes_count > 0) {
            for (size_t i = 0; i < data->scenes[0].nodes_count; ++i) {
                traverseNode(traverseNode, data->scenes[0].nodes[i], 0u);
            }
        } else {
            for (size_t i = 0; i < data->nodes_count; ++i) {
                if (data->nodes[i].parent == nullptr) {
                    traverseNode(traverseNode, &data->nodes[i], 0u);
                }
            }
        }

        // Fallback for mesh-only glTF files without any scene/node definitions.
        if (summary.addedObjects.empty() && data->nodes_count == 0 && data->meshes_count > 0) {
            for (size_t meshIdx = 0; meshIdx < data->meshes_count; ++meshIdx) {
                instantiateMeshPrimitives(&data->meshes[meshIdx], {}, core::Transform{});
            }
        }

        if (summary.addedObjects.empty()) {
            return core::Result<MeshImportSummary>::err(
                "glTF file contains no valid triangle meshes: '" + utf8Path + "'");
        }

        applyImportTransformOptions(scene, summary.addedObjects, options);
        assignImportGroupName(scene, summary.addedObjects, path);
        return core::Result<MeshImportSummary>::ok(std::move(summary));
    } catch (const std::exception& ex) {
        return core::Result<MeshImportSummary>::err(std::string("Failed to import glTF model: ") +
                                                    ex.what());
    } catch (...) {
        return core::Result<MeshImportSummary>::err("Unknown error importing glTF model");
    }
}

core::Result<MeshImportSummary> importModelIntoScene(const std::filesystem::path& path,
                                                     scene::Scene& scene,
                                                     const MeshImportOptions& options) {
    try {
        if (path.empty()) {
            return core::Result<MeshImportSummary>::err("Model file path cannot be empty");
        }

        const std::string ext = toLowerAscii(RecentFiles::pathToUtf8(path.extension()));
        if (ext == ".obj") {
            return importObjIntoScene(path, scene, options);
        }
        if (ext == ".gltf" || ext == ".glb") {
            return importGltfIntoScene(path, scene, options);
        }

        return core::Result<MeshImportSummary>::err("Unsupported 3D model format '" + ext +
                                                    "' for '" + RecentFiles::pathToUtf8(path) +
                                                    "' (supported formats: .obj, .gltf, .glb)");
    } catch (const std::exception& ex) {
        return core::Result<MeshImportSummary>::err(std::string("Failed to import 3D model: ") +
                                                    ex.what());
    } catch (...) {
        return core::Result<MeshImportSummary>::err("Unknown error importing 3D model");
    }
}

core::Result<scene::TriangleMesh> loadSubmeshFromFile(const std::filesystem::path& path,
                                                      uint32_t submeshIndex) {
    try {
        if (path.empty()) {
            return core::Result<scene::TriangleMesh>::err("Mesh source path cannot be empty");
        }

        const std::string ext = toLowerAscii(RecentFiles::pathToUtf8(path.extension()));
        if (ext == ".obj") {
            auto parsedRes = parseObjSubmeshes(path, submeshIndex);
            if (!parsedRes) {
                return core::Result<scene::TriangleMesh>::err(parsedRes.error());
            }
            if (parsedRes.value().submeshes.empty()) {
                return core::Result<scene::TriangleMesh>::err(
                    "OBJ submesh " + std::to_string(submeshIndex) + " not found in '" +
                    RecentFiles::pathToUtf8(path) + "'");
            }
            return core::Result<scene::TriangleMesh>::ok(
                std::move(parsedRes.value().submeshes.front().mesh));
        }

        if (ext == ".gltf" || ext == ".glb") {
            return loadGltfSubmesh(path, submeshIndex);
        }

        return core::Result<scene::TriangleMesh>::err("Unsupported mesh source format '" + ext +
                                                      "' for '" + RecentFiles::pathToUtf8(path) +
                                                      "' (supported formats: .obj, .gltf, .glb)");
    } catch (const std::exception& ex) {
        return core::Result<scene::TriangleMesh>::err(std::string("Failed to load mesh submesh: ") +
                                                      ex.what());
    } catch (...) {
        return core::Result<scene::TriangleMesh>::err("Unknown error loading mesh submesh");
    }
}

} // namespace rs::io
