#include "io/mesh_import.hpp"

#include "core/log.hpp"
#include "core/math.hpp"
#include "io/io_utils.hpp"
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
#include <sstream>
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

[[nodiscard]] core::Result<std::vector<uint8_t>> readBinaryFile(const std::filesystem::path& path,
                                                                std::string_view label) {
    if (path.empty()) {
        return core::Result<std::vector<uint8_t>>::err(std::string(label) +
                                                       " file path cannot be empty");
    }

    const std::string utf8Path = pathToUtf8Safe(path);
    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::status(path, ec);
    if (ec || !std::filesystem::exists(st)) {
        if (ec) {
            return core::Result<std::vector<uint8_t>>::err("Failed to inspect " +
                                                           std::string(label) + " file '" +
                                                           utf8Path + "': " + ec.message());
        }
        return core::Result<std::vector<uint8_t>>::err(std::string(label) +
                                                       " file does not exist: '" + utf8Path + "'");
    }
    if (std::filesystem::is_directory(st)) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(label) + " path is a directory, not a file: '" + utf8Path + "'");
    }
    if (!std::filesystem::is_regular_file(st)) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(label) + " path is not a regular file: '" + utf8Path + "'");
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

    const auto byteCount = static_cast<uint64_t>(endPos);
    if (byteCount == 0u) {
        return core::Result<std::vector<uint8_t>>::err(std::string(label) + " file is empty: '" +
                                                       utf8Path + "'");
    }
    if (byteCount > kMaxGltfBufferBytes) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(label) + " file exceeds safe size limit: '" + utf8Path + "'");
    }

    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(byteCount));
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
            warnings.push_back(sanitizeUtf8(line));
        }
        start = end + 1;
    }
}

struct DoubleAabb {
    glm::dvec3 min{std::numeric_limits<double>::max()};
    glm::dvec3 max{std::numeric_limits<double>::lowest()};

    [[nodiscard]] bool valid() const noexcept {
        return std::isfinite(min.x) && std::isfinite(min.y) && std::isfinite(min.z) &&
               std::isfinite(max.x) && std::isfinite(max.y) && std::isfinite(max.z) &&
               min.x <= max.x && min.y <= max.y && min.z <= max.z;
    }

    void expand(const glm::dvec3& p) noexcept {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            return;
        }
        min = glm::min(min, p);
        max = glm::max(max, p);
    }

    [[nodiscard]] glm::dvec3 center() const noexcept {
        return valid() ? (0.5 * min + 0.5 * max) : glm::dvec3{0.0};
    }

    [[nodiscard]] glm::dvec3 extents() const noexcept {
        return valid() ? (max - min) : glm::dvec3{0.0};
    }
};

void expandWorldBoundsForMesh(DoubleAabb& bounds, const scene::TriangleMesh& mesh,
                              const glm::mat4& modelMatrix) {
    const glm::dmat4 dModel(modelMatrix);
    if (!mesh.indices.empty() && mesh.indices.size() <= kExactBoundsVertexLimit * 3u) {
        // Expand strictly over vertices referenced by triangles (ignores unreferenced vertices).
        std::vector<uint8_t> visited(mesh.positions.size(), 0u);
        for (const uint32_t idx : mesh.indices) {
            if (idx < mesh.positions.size() && visited[idx] == 0u) {
                visited[idx] = 1u;
                const glm::dvec4 wp = dModel * glm::dvec4(glm::dvec3(mesh.positions[idx]), 1.0);
                bounds.expand(glm::dvec3(wp));
            }
        }
        return;
    }

    if (!mesh.localBounds.valid()) {
        return;
    }

    const glm::dvec3 bMin(mesh.localBounds.min);
    const glm::dvec3 bMax(mesh.localBounds.max);
    const std::array<glm::dvec3, 8> corners = {{
        {bMin.x, bMin.y, bMin.z},
        {bMax.x, bMin.y, bMin.z},
        {bMin.x, bMax.y, bMin.z},
        {bMax.x, bMax.y, bMin.z},
        {bMin.x, bMin.y, bMax.z},
        {bMax.x, bMin.y, bMax.z},
        {bMin.x, bMax.y, bMax.z},
        {bMax.x, bMax.y, bMax.z},
    }};
    for (const glm::dvec3& corner : corners) {
        const glm::dvec4 wp = dModel * glm::dvec4(corner, 1.0);
        bounds.expand(glm::dvec3(wp));
    }
}

void applyImportTransformOptions(scene::Scene& scene,
                                 const std::vector<core::ObjectId>& addedObjects,
                                 const MeshImportOptions& options) {
    if (addedObjects.empty() ||
        (!options.normalizeScale && !options.placeOnGroundPlane && !options.centerXZ)) {
        return;
    }

    DoubleAabb combinedBounds{};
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

    double uniformScale = 1.0;
    if (options.normalizeScale && std::isfinite(options.targetMaxExtent) &&
        options.targetMaxExtent > 0.0f) {
        const glm::dvec3 extents = combinedBounds.extents();
        const double maxExtent = std::max({extents.x, extents.y, extents.z});
        if (std::isfinite(maxExtent) && maxExtent > static_cast<double>(core::kEpsilon)) {
            uniformScale = static_cast<double>(options.targetMaxExtent) / maxExtent;
        }
    }

    // If normalizing a gigantic (>25,000-unit) CAD model would push any object's scale below
    // kMinScale (1e-4), bake the normalization factor directly into the imported mesh vertex
    // positions so positions and scales remain 100% consistent with zero kMinScale distortion.
    bool needsVertexScaleBake = false;
    for (const core::ObjectId objId : addedObjects) {
        const scene::SceneObject* obj = scene.findObject(objId);
        if (obj == nullptr) {
            continue;
        }
        const glm::vec3 s = obj->transform.safeScale();
        const double minAbsS =
            std::min({std::abs(static_cast<double>(s.x)), std::abs(static_cast<double>(s.y)),
                      std::abs(static_cast<double>(s.z))});
        if (minAbsS * uniformScale < static_cast<double>(core::kMinScale) * 2.0) {
            needsVertexScaleBake = true;
            break;
        }
    }

    double transformScaleFactor = uniformScale;
    if (needsVertexScaleBake && uniformScale < 1.0) {
        std::unordered_set<uint64_t> bakedMeshes;
        for (const core::ObjectId objId : addedObjects) {
            const scene::SceneObject* obj = scene.findObject(objId);
            if (obj == nullptr || !obj->meshId.valid() ||
                !bakedMeshes.insert(obj->meshId.value).second) {
                continue;
            }
            const auto meshPtr = scene.findMesh(obj->meshId);
            if (!meshPtr) {
                continue;
            }
            scene::TriangleMesh copy = *meshPtr;
            for (glm::vec3& p : copy.positions) {
                p = glm::vec3(glm::dvec3(p) * uniformScale);
            }
            copy.finalize();
            scene.addMeshWithId(std::make_shared<const scene::TriangleMesh>(std::move(copy)));
        }
        // Positions were scaled by uniformScale directly; object scales stay unchanged while
        // object positions still scale rigidly by uniformScale.
        transformScaleFactor = 1.0;
    }

    const glm::dvec3 pivot = combinedBounds.center();
    const glm::dvec3 scaledMin = pivot + (combinedBounds.min - pivot) * uniformScale;

    glm::dvec3 delta{0.0};
    if (options.centerXZ) {
        delta.x = -pivot.x;
        delta.z = -pivot.z;
    }
    if (options.placeOnGroundPlane) {
        delta.y = -scaledMin.y;
    }

    const glm::dvec3 offset = pivot * (1.0 - uniformScale) + delta;

    for (const core::ObjectId objId : addedObjects) {
        scene::SceneObject* obj = scene.findObject(objId);
        if (obj == nullptr) {
            continue;
        }
        const glm::dvec3 newPos = glm::dvec3(obj->transform.position) * uniformScale + offset;
        obj->transform.position = glm::vec3{
            std::isfinite(newPos.x) ? static_cast<float>(newPos.x) : 0.0f,
            std::isfinite(newPos.y) ? static_cast<float>(newPos.y) : 0.0f,
            std::isfinite(newPos.z) ? static_cast<float>(newPos.z) : 0.0f,
        };
        obj->transform.scale = glm::vec3(glm::dvec3(obj->transform.scale) * transformScaleFactor);
        obj->transform.scale = obj->transform.safeScale();
    }
}

void assignImportGroupName(scene::Scene& scene, const std::vector<core::ObjectId>& addedObjects,
                           const std::filesystem::path& sourcePath) {
    if (addedObjects.size() < 2u) {
        return;
    }
    std::string baseName = sanitizeUtf8(pathToUtf8Safe(sourcePath.stem()));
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

    const FileTextureCacheKey key{pathToUtf8Safe(resolvedPath), colorSpace};
    if (const auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }

    auto texRes = loadTextureFromFile(resolvedPath, colorSpace);
    if (!texRes) {
        summary.warnings.push_back(sanitizeUtf8(texRes.error()));
        cache.emplace(key, core::TextureId{});
        return {};
    }

    const core::TextureId texId = scene.addTexture(std::move(texRes).value());
    summary.addedTextures.push_back(texId);
    cache.emplace(key, texId);
    return texId;
}

/// Detects grayscale height bump maps vs tangent-space RGB normal maps and converts height fields
/// to tangent-space normal maps so `bump` / `map_Bump` behaves accurately in RaySplitter.
[[nodiscard]] bool isLikelyGrayscaleHeightMap(const scene::Texture& tex) noexcept {
    if (!tex.valid() || tex.isHdr() || tex.rgba8.empty()) {
        return false;
    }
    const size_t pixelCount = static_cast<size_t>(tex.width) * static_cast<size_t>(tex.height);
    const size_t step = std::max<size_t>(1u, pixelCount / 1024u);
    size_t checked = 0u;
    size_t grayCount = 0u;
    for (size_t i = 0; i < pixelCount; i += step) {
        const uint8_t r = tex.rgba8[i * 4u + 0u];
        const uint8_t g = tex.rgba8[i * 4u + 1u];
        const uint8_t b = tex.rgba8[i * 4u + 2u];
        const int diffRG = std::abs(static_cast<int>(r) - static_cast<int>(g));
        const int diffGB = std::abs(static_cast<int>(g) - static_cast<int>(b));
        const int diffRB = std::abs(static_cast<int>(r) - static_cast<int>(b));
        if (diffRG <= 2 && diffGB <= 2 && diffRB <= 2) {
            ++grayCount;
        }
        ++checked;
    }
    return checked > 0u && (grayCount * 100u >= checked * 95u);
}

[[nodiscard]] scene::Texture convertHeightMapToNormalMap(const scene::Texture& heightTex) {
    scene::Texture normTex;
    normTex.name = sanitizeUtf8(heightTex.name) + " (Normal)";
    normTex.colorSpace = scene::TextureColorSpace::Linear;
    normTex.width = heightTex.width;
    normTex.height = heightTex.height;
    const size_t w = static_cast<size_t>(heightTex.width);
    const size_t h = static_cast<size_t>(heightTex.height);
    normTex.rgba8.resize(w * h * 4u);

    auto sampleH = [&](int64_t x, int64_t y) noexcept -> float {
        const size_t wx = static_cast<size_t>(
            ((x % static_cast<int64_t>(w)) + static_cast<int64_t>(w)) % static_cast<int64_t>(w));
        const size_t wy = static_cast<size_t>(
            ((y % static_cast<int64_t>(h)) + static_cast<int64_t>(h)) % static_cast<int64_t>(h));
        const size_t base = (wy * w + wx) * 4u;
        return static_cast<float>(heightTex.rgba8[base]) / 255.0f;
    };

    constexpr float kBumpScale = 2.0f;
    for (size_t y = 0; y < h; ++y) {
        for (size_t x = 0; x < w; ++x) {
            const int64_t ix = static_cast<int64_t>(x);
            const int64_t iy = static_cast<int64_t>(y);
            const float dhdx = (sampleH(ix + 1, iy) - sampleH(ix - 1, iy)) * 0.5f * kBumpScale;
            const float dhdy = (sampleH(ix, iy + 1) - sampleH(ix, iy - 1)) * 0.5f * kBumpScale;
            const glm::vec3 n = glm::normalize(glm::vec3{-dhdx, -dhdy, 1.0f});
            const size_t base = (y * w + x) * 4u;
            normTex.rgba8[base + 0u] =
                static_cast<uint8_t>(std::clamp((n.x * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            normTex.rgba8[base + 1u] =
                static_cast<uint8_t>(std::clamp((n.y * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            normTex.rgba8[base + 2u] =
                static_cast<uint8_t>(std::clamp((n.z * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            normTex.rgba8[base + 3u] = 255u;
        }
    }
    return normTex;
}

/// Packs separate OBJ `map_Pm` (metallic) and/or `map_Pr` (roughness) maps into glTF 2.0
/// metallic-roughness Linear RGBA8 layout (G = roughness, B = metallic).
[[nodiscard]] scene::Texture packObjMetallicRoughnessTexture(const scene::Texture* metallicTex,
                                                             const scene::Texture* roughnessTex,
                                                             float fallbackMetallic,
                                                             float fallbackRoughness) {
    const uint32_t outW =
        std::max(metallicTex ? metallicTex->width : 0u, roughnessTex ? roughnessTex->width : 0u);
    const uint32_t outH =
        std::max(metallicTex ? metallicTex->height : 0u, roughnessTex ? roughnessTex->height : 0u);

    scene::Texture packed;
    packed.name = "OBJ MetallicRoughness";
    packed.colorSpace = scene::TextureColorSpace::Linear;
    packed.width = outW;
    packed.height = outH;
    packed.rgba8.resize(static_cast<size_t>(outW) * static_cast<size_t>(outH) * 4u, 255u);

    for (uint32_t y = 0; y < outH; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(outH);
        for (uint32_t x = 0; x < outW; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(outW);
            const float rough = roughnessTex
                                    ? std::clamp(roughnessTex->sampleBilinear({u, v}).r, 0.0f, 1.0f)
                                    : std::clamp(fallbackRoughness, 0.0f, 1.0f);
            const float metal = metallicTex
                                    ? std::clamp(metallicTex->sampleBilinear({u, v}).r, 0.0f, 1.0f)
                                    : std::clamp(fallbackMetallic, 0.0f, 1.0f);
            const size_t base =
                (static_cast<size_t>(y) * static_cast<size_t>(outW) + static_cast<size_t>(x)) * 4u;
            packed.rgba8[base + 0u] = 255u;
            packed.rgba8[base + 1u] = static_cast<uint8_t>(std::lround(rough * 255.0f));
            packed.rgba8[base + 2u] = static_cast<uint8_t>(std::lround(metal * 255.0f));
            packed.rgba8[base + 3u] = 255u;
        }
    }
    return packed;
}

[[nodiscard]] uint8_t linearToSrgbByte(float c) noexcept {
    const float clamped = std::clamp(std::isfinite(c) ? c : 0.0f, 0.0f, 1.0f);
    const float srgb = (clamped <= 0.0031308f) ? (clamped * 12.92f)
                                               : (1.055f * std::pow(clamped, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::lround(std::clamp(srgb, 0.0f, 1.0f) * 255.0f));
}

/// Packs an OBJ `map_d` opacity map's luminance into the alpha channel of an sRGB RGBA8
/// albedo/opacity texture (combining with `albedoTex` RGB if present, or solid white RGB).
[[nodiscard]] scene::Texture packObjAlbedoOpacityTexture(const scene::Texture* albedoTex,
                                                         const scene::Texture& opacityTex,
                                                         std::string_view materialName) {
    const uint32_t outW = std::max(albedoTex ? albedoTex->width : 0u, opacityTex.width);
    const uint32_t outH = std::max(albedoTex ? albedoTex->height : 0u, opacityTex.height);

    scene::Texture packed;
    packed.name = materialName.empty() ? std::string("OBJ AlbedoOpacity")
                                       : (sanitizeUtf8(materialName) + " (Albedo+Opacity)");
    packed.colorSpace = scene::TextureColorSpace::Srgb;
    if (outW == 0u || outH == 0u) {
        return packed;
    }
    packed.width = outW;
    packed.height = outH;
    packed.rgba8.resize(static_cast<size_t>(outW) * static_cast<size_t>(outH) * 4u, 255u);

    const bool albedoDirectCopy = albedoTex != nullptr && !albedoTex->isHdr() &&
                                  albedoTex->valid() && albedoTex->width == outW &&
                                  albedoTex->height == outH;
    const bool opacityDirectCopy = !opacityTex.isHdr() && opacityTex.valid() &&
                                   opacityTex.width == outW && opacityTex.height == outH;

    for (uint32_t y = 0; y < outH; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(outH);
        for (uint32_t x = 0; x < outW; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(outW);
            const size_t base =
                (static_cast<size_t>(y) * static_cast<size_t>(outW) + static_cast<size_t>(x)) * 4u;

            if (albedoDirectCopy) {
                packed.rgba8[base + 0u] = albedoTex->rgba8[base + 0u];
                packed.rgba8[base + 1u] = albedoTex->rgba8[base + 1u];
                packed.rgba8[base + 2u] = albedoTex->rgba8[base + 2u];
            } else if (albedoTex != nullptr && albedoTex->valid()) {
                const glm::vec4 c = albedoTex->sampleBilinear({u, v});
                packed.rgba8[base + 0u] = linearToSrgbByte(c.r);
                packed.rgba8[base + 1u] = linearToSrgbByte(c.g);
                packed.rgba8[base + 2u] = linearToSrgbByte(c.b);
            } else {
                packed.rgba8[base + 0u] = 255u;
                packed.rgba8[base + 1u] = 255u;
                packed.rgba8[base + 2u] = 255u;
            }

            float lum = 1.0f;
            if (opacityDirectCopy) {
                const float r = static_cast<float>(opacityTex.rgba8[base + 0u]) / 255.0f;
                const float g = static_cast<float>(opacityTex.rgba8[base + 1u]) / 255.0f;
                const float b = static_cast<float>(opacityTex.rgba8[base + 2u]) / 255.0f;
                lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            } else if (opacityTex.valid()) {
                const glm::vec4 o = opacityTex.sampleBilinear({u, v});
                lum = 0.2126f * o.r + 0.7152f * o.g + 0.0722f * o.b;
            }
            packed.rgba8[base + 3u] = static_cast<uint8_t>(
                std::lround(std::clamp(std::isfinite(lum) ? lum : 1.0f, 0.0f, 1.0f) * 255.0f));
        }
    }
    return packed;
}

// =============================================================================
// Wavefront .obj / .mtl Implementation
// =============================================================================

/// Scans an `.mtl` text buffer to record which `newmtl` definitions explicitly declared `Kd`
/// (so `Kd 0 0 0` + `map_Kd` is preserved while omitted `Kd` defaults to white `(1,1,1)`).
void scanMtlExplicitKd(std::string_view mtlText, std::unordered_set<std::string>& outExplicitKd) {
    std::string currentMat;
    size_t pos = 0;
    while (pos < mtlText.size()) {
        size_t end = mtlText.find('\n', pos);
        if (end == std::string_view::npos) {
            end = mtlText.size();
        }
        const std::string_view line = trimAsciiWhitespace(mtlText.substr(pos, end - pos));
        pos = end + 1u;
        if (line.empty() || line.front() == '#') {
            continue;
        }
        if (line.starts_with("newmtl ") || line.starts_with("newmtl\t")) {
            currentMat = std::string(trimAsciiWhitespace(line.substr(6)));
        } else if (!currentMat.empty() && (line.starts_with("Kd ") || line.starts_with("Kd\t"))) {
            outExplicitKd.insert(currentMat);
        }
    }
}

/// Scans an `.obj` text buffer for:
/// 1. `mtllib` filenames (including filenames with spaces that tinyobj splits on whitespace)
/// 2. Per-face raw `usemtl` names so submesh bucketing is invariant even if `.mtl` is missing!
struct ObjRawMetadata {
    std::vector<std::string> mtllibLines;
    // Ordered list of (usemtlName, smoothingOff) per triangulated OBJ face matching tinyobj order.
    std::vector<std::pair<std::string, bool>> faceMeta;
    bool hasAnySmoothingDirective = false;
};

void scanObjRawMetadata(std::string_view objText, ObjRawMetadata& out) {
    std::string currentUsemtl;
    bool smoothingOff = false;
    size_t pos = 0;
    while (pos < objText.size()) {
        size_t end = objText.find('\n', pos);
        if (end == std::string_view::npos) {
            end = objText.size();
        }
        const std::string_view line = trimAsciiWhitespace(objText.substr(pos, end - pos));
        pos = end + 1u;
        if (line.empty() || line.front() == '#') {
            continue;
        }
        if (line.starts_with("mtllib ") || line.starts_with("mtllib\t")) {
            const std::string_view rest = trimAsciiWhitespace(line.substr(6));
            if (!rest.empty()) {
                out.mtllibLines.emplace_back(rest);
            }
        } else if (line.starts_with("usemtl ") || line.starts_with("usemtl\t")) {
            currentUsemtl = std::string(trimAsciiWhitespace(line.substr(6)));
        } else if (line.starts_with("s ") || line.starts_with("s\t")) {
            const std::string_view val = trimAsciiWhitespace(line.substr(1));
            out.hasAnySmoothingDirective = true;
            smoothingOff = (val == "off" || val == "0");
        } else if (line.starts_with("f ") || line.starts_with("f\t")) {
            // Count whitespace-delimited vertex tokens to match tinyobj's fan/ear-clip triangles.
            size_t verts = 0;
            size_t p = 1;
            while (p < line.size()) {
                while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) {
                    ++p;
                }
                if (p < line.size() && line[p] == '#') {
                    break;
                }
                if (p < line.size()) {
                    ++verts;
                    while (p < line.size() && line[p] != ' ' && line[p] != '\t') {
                        ++p;
                    }
                }
            }
            const size_t triCount = (verts >= 3u) ? (verts - 2u) : 0u;
            for (size_t t = 0; t < triCount; ++t) {
                out.faceMeta.emplace_back(currentUsemtl, smoothingOff);
            }
        }
    }
}

/// Safe UTF-8 MaterialReader strictly confining `.mtl` resolution inside `baseDir` (blocks `../`,
/// absolute paths, and `/dev/zero`), tracking each material's owning MTL directory and explicit Kd.
class FilesystemMaterialReader final : public tinyobj::MaterialReader {
public:
    explicit FilesystemMaterialReader(std::filesystem::path baseDir)
        : m_baseDir(std::move(baseDir)) {}

    bool loadMtlFileSafe(const std::string& rawMatFile, std::vector<tinyobj::material_t>* materials,
                         std::map<std::string, int>* matMap, std::string* warn, std::string* err) {
        const auto resolvedRes = resolveSafeRelativeAssetPath(m_baseDir, rawMatFile, false);
        if (!resolvedRes) {
            if (warn != nullptr) {
                *warn += "Material file [" + sanitizeUtf8(rawMatFile) +
                         "] rejected or not found: " + resolvedRes.error() + "\n";
            }
            return false;
        }

        const std::filesystem::path& mtlPath = resolvedRes.value();
        const std::string canonicalKey = pathToUtf8Safe(mtlPath);
        if (!m_loadedMtlFiles.insert(canonicalKey).second) {
            return true; // Already loaded
        }

        auto bytesRes = readBinaryFile(mtlPath, "MTL");
        if (!bytesRes) {
            if (warn != nullptr) {
                *warn += bytesRes.error() + "\n";
            }
            return false;
        }

        const std::string mtlText(reinterpret_cast<const char*>(bytesRes.value().data()),
                                  bytesRes.value().size());
        scanMtlExplicitKd(mtlText, m_explicitKdMaterials);

        const size_t beforeCount = materials ? materials->size() : 0u;
        std::istringstream matStream(mtlText);
        tinyobj::LoadMtl(matMap, materials, &matStream, warn, err);

        const std::filesystem::path mtlDir = mtlPath.parent_path();
        if (materials != nullptr) {
            for (size_t i = beforeCount; i < materials->size(); ++i) {
                m_materialDirByIndex[i] = mtlDir;
            }
        }
        return true;
    }

    bool operator()(const std::string& matId, std::vector<tinyobj::material_t>* materials,
                    std::map<std::string, int>* matMap, std::string* warn,
                    std::string* err) override {
        return loadMtlFileSafe(matId, materials, matMap, warn, err);
    }

    [[nodiscard]] const std::unordered_map<size_t, std::filesystem::path>&
    materialDirs() const noexcept {
        return m_materialDirByIndex;
    }

    [[nodiscard]] const std::unordered_set<std::string>& explicitKdMaterials() const noexcept {
        return m_explicitKdMaterials;
    }

private:
    std::filesystem::path m_baseDir;
    std::unordered_set<std::string> m_loadedMtlFiles;
    std::unordered_map<size_t, std::filesystem::path> m_materialDirByIndex;
    std::unordered_set<std::string> m_explicitKdMaterials;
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
    std::string materialKey;
    int materialId = -1;
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec2> texCoords;
    std::vector<uint32_t> indices;
    std::unordered_map<ObjVertexKey, uint32_t, ObjVertexKeyHash> vertexMap;
    bool hasAnyExplicitNormal = false;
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
    std::unordered_map<size_t, std::filesystem::path> materialDirs;
    std::unordered_set<std::string> explicitKdMaterials;
    std::vector<std::string> warnings;
};

[[nodiscard]] core::Result<ParsedObjData>
parseObjSubmeshes(const std::filesystem::path& path,
                  std::optional<uint32_t> onlySubmeshIndex = std::nullopt) {
    auto objBytesRes = readBinaryFile(path, "OBJ");
    if (!objBytesRes) {
        return core::Result<ParsedObjData>::err(objBytesRes.error());
    }

    const std::string utf8Path = pathToUtf8Safe(path);
    const std::string objText(reinterpret_cast<const char*>(objBytesRes.value().data()),
                              objBytesRes.value().size());

    ObjRawMetadata rawMeta;
    scanObjRawMetadata(objText, rawMeta);

    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
    std::string warn;
    std::string err;

    FilesystemMaterialReader mtlReader(path.parent_path());
    std::istringstream objStream(objText);
    const bool ok = tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, &objStream,
                                     &mtlReader, /*triangulate=*/true,
                                     /*default_vcols_fallback=*/false);
    if (!ok) {
        const std::string msg =
            err.empty() ? ("Failed to parse OBJ file '" + utf8Path + "'")
                        : ("Failed to parse OBJ file '" + utf8Path + "': " + sanitizeUtf8(err));
        return core::Result<ParsedObjData>::err(msg);
    }

    // Handle `mtllib` filenames containing spaces (which tinyobj splits on whitespace) if any
    // were missed by tinyobj's callback.
    std::map<std::string, int> nameToMatIdx;
    for (size_t i = 0; i < materials.size(); ++i) {
        nameToMatIdx[materials[i].name] = static_cast<int>(i);
    }
    for (const std::string& rawMtl : rawMeta.mtllibLines) {
        if (rawMtl.find(' ') != std::string::npos) {
            mtlReader.loadMtlFileSafe(rawMtl, &materials, &nameToMatIdx, &warn, &err);
        }
    }

    ParsedObjData result;
    pushWarningLines(warn, result.warnings);

    const std::string stemName = sanitizeUtf8(pathToUtf8Safe(path.stem()));
    const size_t numPositions = attrib.vertices.size() / 3u;
    const size_t numNormals = attrib.normals.size() / 3u;
    const size_t numTexCoords = attrib.texcoords.size() / 2u;

    uint32_t runningSubmeshIndex = 0;

    // Count total faces across tinyobj shapes to align with rawMeta if shapes were NOT triangulated
    // from n-gons (when shapes have triangulated faces >= rawMeta.faceMeta.size(), fall back
    // cleanly).
    size_t totalTinyobjFaces = 0;
    for (const auto& s : shapes) {
        totalTinyobjFaces += s.mesh.num_face_vertices.size();
    }
    const bool faceMetaAligned = (totalTinyobjFaces == rawMeta.faceMeta.size());
    size_t globalFaceCursor = 0;

    for (size_t shapeIdx = 0; shapeIdx < shapes.size(); ++shapeIdx) {
        const tinyobj::shape_t& shape = shapes[shapeIdx];
        const tinyobj::mesh_t& srcMesh = shape.mesh;

        // Bucket deterministically by `usemtl` material name (C2-030) so missing `.mtl` on reload
        // never shifts `sourceSubmeshIndex`.
        std::vector<ObjSubmeshBucket> buckets;
        std::unordered_map<std::string, size_t> keyToBucket;

        size_t indexOffset = 0;
        for (size_t faceIdx = 0; faceIdx < srcMesh.num_face_vertices.size(); ++faceIdx) {
            const size_t curGlobalFace = globalFaceCursor++;
            const size_t fv = static_cast<size_t>(srcMesh.num_face_vertices[faceIdx]);
            if (indexOffset + fv > srcMesh.indices.size()) {
                break;
            }
            if (fv < 3) {
                indexOffset += fv;
                continue;
            }

            int matId =
                (faceIdx < srcMesh.material_ids.size()) ? srcMesh.material_ids[faceIdx] : -1;
            std::string bucketKey;
            bool forceFlatFace = false;

            if (faceMetaAligned && curGlobalFace < rawMeta.faceMeta.size()) {
                bucketKey = rawMeta.faceMeta[curGlobalFace].first;
                forceFlatFace = rawMeta.faceMeta[curGlobalFace].second;
                if (matId < 0 && !bucketKey.empty()) {
                    if (const auto it = nameToMatIdx.find(bucketKey); it != nameToMatIdx.end()) {
                        matId = it->second;
                    }
                }
            } else if (matId >= 0 && static_cast<size_t>(matId) < materials.size()) {
                bucketKey = materials[static_cast<size_t>(matId)].name;
            }

            if (rawMeta.hasAnySmoothingDirective && faceIdx < srcMesh.smoothing_group_ids.size() &&
                srcMesh.smoothing_group_ids[faceIdx] == 0u) {
                // Explicit `s off` or `s 0` requests flat face shading when explicit vn is absent.
                forceFlatFace = true;
            }

            size_t bucketIdx = 0;
            if (const auto it = keyToBucket.find(bucketKey); it != keyToBucket.end()) {
                bucketIdx = it->second;
            } else {
                bucketIdx = buckets.size();
                keyToBucket.emplace(bucketKey, bucketIdx);
                ObjSubmeshBucket bucket;
                bucket.materialKey = bucketKey;
                bucket.materialId = matId;
                buckets.push_back(std::move(bucket));
            }

            ObjSubmeshBucket& bucket = buckets[bucketIdx];

            // Determine whether all vertices of this face supply valid explicit normals.
            bool faceHasExplicitNormals = true;
            for (size_t k = 0; k < fv; ++k) {
                const tinyobj::index_t& idx = srcMesh.indices[indexOffset + k];
                if (idx.normal_index < 0 || static_cast<size_t>(idx.normal_index) >= numNormals) {
                    faceHasExplicitNormals = false;
                    break;
                }
            }

            auto appendUnsharedVertex =
                [&](const tinyobj::index_t& idx,
                    const glm::vec3& flatNormal) -> std::optional<uint32_t> {
                if (idx.vertex_index < 0 || static_cast<size_t>(idx.vertex_index) >= numPositions) {
                    return std::nullopt;
                }
                if (bucket.positions.size() >=
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                    return std::nullopt;
                }
                const auto newIdx = static_cast<uint32_t>(bucket.positions.size());
                const size_t vBase = static_cast<size_t>(idx.vertex_index) * 3u;
                bucket.positions.emplace_back(finiteOr(attrib.vertices[vBase + 0u], 0.0f),
                                              finiteOr(attrib.vertices[vBase + 1u], 0.0f),
                                              finiteOr(attrib.vertices[vBase + 2u], 0.0f));
                bucket.normals.push_back(flatNormal);
                const int validVt = (idx.texcoord_index >= 0 &&
                                     static_cast<size_t>(idx.texcoord_index) < numTexCoords)
                                        ? idx.texcoord_index
                                        : -1;
                if (validVt >= 0) {
                    const size_t vtBase = static_cast<size_t>(validVt) * 2u;
                    bucket.texCoords.emplace_back(
                        finiteOr(attrib.texcoords[vtBase + 0u], 0.0f),
                        1.0f - finiteOr(attrib.texcoords[vtBase + 1u], 0.0f));
                    bucket.hasAnyTexCoord = true;
                } else {
                    bucket.texCoords.emplace_back(0.0f, 0.0f);
                }
                return newIdx;
            };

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
                        bucket.hasAnyExplicitNormal = true;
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
                    bucket.texCoords.emplace_back(rawU, 1.0f - rawV);
                    bucket.hasAnyTexCoord = true;
                } else {
                    bucket.texCoords.emplace_back(0.0f, 0.0f);
                }

                return newIdx;
            };

            // Use flat per-face normals when `s off` is active without explicit normals, OR when
            // this bucket mixes faces with explicit normals and faces missing normals (C2-023c).
            const bool emitFlatTriangle =
                !faceHasExplicitNormals && (forceFlatFace || bucket.hasAnyExplicitNormal);

            for (size_t k = 1; k + 1 < fv; ++k) {
                const tinyobj::index_t& t0 = srcMesh.indices[indexOffset];
                const tinyobj::index_t& t1 = srcMesh.indices[indexOffset + k];
                const tinyobj::index_t& t2 = srcMesh.indices[indexOffset + k + 1u];

                if (emitFlatTriangle) {
                    if (t0.vertex_index < 0 || t1.vertex_index < 0 || t2.vertex_index < 0 ||
                        static_cast<size_t>(t0.vertex_index) >= numPositions ||
                        static_cast<size_t>(t1.vertex_index) >= numPositions ||
                        static_cast<size_t>(t2.vertex_index) >= numPositions) {
                        continue;
                    }
                    const auto readPos = [&](int vIdx) {
                        const size_t b = static_cast<size_t>(vIdx) * 3u;
                        return glm::vec3{finiteOr(attrib.vertices[b + 0u], 0.0f),
                                         finiteOr(attrib.vertices[b + 1u], 0.0f),
                                         finiteOr(attrib.vertices[b + 2u], 0.0f)};
                    };
                    const glm::vec3 cross =
                        glm::cross(readPos(t1.vertex_index) - readPos(t0.vertex_index),
                                   readPos(t2.vertex_index) - readPos(t0.vertex_index));
                    const float len = glm::length(cross);
                    const glm::vec3 flatN = (len > 1e-20f && std::isfinite(len))
                                                ? (cross / len)
                                                : glm::vec3{0.0f, 1.0f, 0.0f};
                    const auto i0 = appendUnsharedVertex(t0, flatN);
                    const auto i1 = appendUnsharedVertex(t1, flatN);
                    const auto i2 = appendUnsharedVertex(t2, flatN);
                    if (i0 && i1 && i2) {
                        bucket.indices.push_back(*i0);
                        bucket.indices.push_back(*i1);
                        bucket.indices.push_back(*i2);
                    }
                } else {
                    const auto i0 = getOrInsertVertex(t0);
                    const auto i1 = getOrInsertVertex(t1);
                    const auto i2 = getOrInsertVertex(t2);
                    if (i0 && i1 && i2) {
                        bucket.indices.push_back(*i0);
                        bucket.indices.push_back(*i1);
                        bucket.indices.push_back(*i2);
                    }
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
            std::string meshName = !shape.name.empty() ? sanitizeUtf8(shape.name) : stemName;
            if (meshName.empty()) {
                meshName = "OBJ Mesh";
            }
            const std::string matDisplayName =
                (bucket.materialId >= 0 &&
                 static_cast<size_t>(bucket.materialId) < materials.size() &&
                 !materials[static_cast<size_t>(bucket.materialId)].name.empty())
                    ? sanitizeUtf8(materials[static_cast<size_t>(bucket.materialId)].name)
                    : sanitizeUtf8(bucket.materialKey);
            if (!matDisplayName.empty() && (multiMaterialShape || shape.name.empty())) {
                meshName += " (" + matDisplayName + ")";
            }

            mesh.name = std::move(meshName);
            mesh.sourcePath = utf8Path;
            mesh.sourceSubmeshIndex = currentSubmeshIdx;
            mesh.positions = std::move(bucket.positions);
            if (bucket.allVerticesHaveNormals && !bucket.normals.empty()) {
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
                result.materialDirs = mtlReader.materialDirs();
                result.explicitKdMaterials = mtlReader.explicitKdMaterials();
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
    result.materialDirs = mtlReader.materialDirs();
    result.explicitKdMaterials = mtlReader.explicitKdMaterials();
    return core::Result<ParsedObjData>::ok(std::move(result));
}

[[nodiscard]] core::Result<std::filesystem::path>
resolveObjTextureSafe(const std::filesystem::path& mtlDir, const std::filesystem::path& objDir,
                      std::string_view rawTexName) {
    const std::string_view trimmed = trimAsciiWhitespace(rawTexName);
    if (trimmed.empty()) {
        return core::Result<std::filesystem::path>::err("Empty texture path");
    }
    // Check MTL directory first (C2-023d), then fall back to OBJ directory if distinct.
    auto mtlRes = resolveSafeRelativeAssetPath(mtlDir, trimmed, false);
    if (mtlRes) {
        return mtlRes;
    }
    if (!objDir.empty() && objDir != mtlDir) {
        auto objRes = resolveSafeRelativeAssetPath(objDir, trimmed, false);
        if (objRes) {
            return objRes;
        }
    }
    return mtlRes;
}

[[nodiscard]] scene::Material
convertObjMaterial(const tinyobj::material_t& mtl, size_t mtlIndex,
                   const std::filesystem::path& mtlDir, const std::filesystem::path& objDir,
                   const std::unordered_set<std::string>& explicitKdMaterials, scene::Scene& scene,
                   FileTextureCache& texCache, MeshImportSummary& summary) {
    scene::Material mat{};
    mat.name =
        mtl.name.empty() ? ("OBJ Material " + std::to_string(mtlIndex)) : sanitizeUtf8(mtl.name);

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

    // Textures (confined strictly inside MTL/OBJ base directory via resolveSafeRelativeAssetPath).
    std::optional<scene::Texture> opacityTex;
    if (!mtl.alpha_texname.empty()) {
        const auto texPathRes = resolveObjTextureSafe(mtlDir, objDir, mtl.alpha_texname);
        if (!texPathRes) {
            summary.warnings.push_back("Rejected/missing map_d '" +
                                       sanitizeUtf8(mtl.alpha_texname) +
                                       "': " + texPathRes.error());
        } else {
            auto loaded = loadTextureFromFile(texPathRes.value(), scene::TextureColorSpace::Linear);
            if (loaded) {
                opacityTex = std::move(loaded).value();
            } else {
                summary.warnings.push_back(sanitizeUtf8(loaded.error()));
            }
        }
    }

    if (opacityTex.has_value()) {
        std::shared_ptr<const scene::Texture> cachedAlbedo;
        std::optional<scene::Texture> loadedAlbedo;
        if (!mtl.diffuse_texname.empty()) {
            const auto texPathRes = resolveObjTextureSafe(mtlDir, objDir, mtl.diffuse_texname);
            if (!texPathRes) {
                summary.warnings.push_back("Rejected/missing map_Kd '" +
                                           sanitizeUtf8(mtl.diffuse_texname) +
                                           "': " + texPathRes.error());
            } else {
                const FileTextureCacheKey cacheKey{pathToUtf8Safe(texPathRes.value()),
                                                   scene::TextureColorSpace::Srgb};
                if (const auto it = texCache.find(cacheKey);
                    it != texCache.end() && it->second.valid()) {
                    cachedAlbedo = scene.findTexture(it->second);
                }
                if (!cachedAlbedo) {
                    auto loaded =
                        loadTextureFromFile(texPathRes.value(), scene::TextureColorSpace::Srgb);
                    if (loaded) {
                        loadedAlbedo = std::move(loaded).value();
                    } else {
                        summary.warnings.push_back(sanitizeUtf8(loaded.error()));
                    }
                }
            }
        }

        const scene::Texture* albedoPtr =
            cachedAlbedo ? cachedAlbedo.get() : (loadedAlbedo ? &(*loadedAlbedo) : nullptr);
        scene::Texture packed = packObjAlbedoOpacityTexture(albedoPtr, *opacityTex, mat.name);
        if (packed.valid()) {
            mat.albedoTextureId = scene.addTexture(std::move(packed));
            summary.addedTextures.push_back(mat.albedoTextureId);
            mat.alphaMode = scene::AlphaMode::Mask;
            mat.alphaCutoff = 0.5f;

            // Default Kd to white ONLY if Kd was omitted in the .mtl (preserve explicit Kd 0 0 0).
            const bool hadExplicitKd = explicitKdMaterials.contains(mtl.name);
            if (!hadExplicitKd && mat.albedo.r == 0.0f && mat.albedo.g == 0.0f &&
                mat.albedo.b == 0.0f) {
                mat.albedo = glm::vec3{1.0f};
            }
        }
    } else if (!mtl.diffuse_texname.empty()) {
        const auto texPathRes = resolveObjTextureSafe(mtlDir, objDir, mtl.diffuse_texname);
        if (!texPathRes) {
            summary.warnings.push_back("Rejected/missing map_Kd '" +
                                       sanitizeUtf8(mtl.diffuse_texname) +
                                       "': " + texPathRes.error());
        } else {
            mat.albedoTextureId = loadOrReuseFileTexture(
                texPathRes.value(), scene::TextureColorSpace::Srgb, scene, texCache, summary);
            // Default Kd to white ONLY if Kd was omitted in the .mtl (preserve explicit Kd 0 0 0).
            const bool hadExplicitKd = explicitKdMaterials.contains(mtl.name);
            if (mat.albedoTextureId.valid() && !hadExplicitKd && mat.albedo.r == 0.0f &&
                mat.albedo.g == 0.0f && mat.albedo.b == 0.0f) {
                mat.albedo = glm::vec3{1.0f};
            }
        }
    }

    if (!mtl.normal_texname.empty()) {
        const auto texPathRes = resolveObjTextureSafe(mtlDir, objDir, mtl.normal_texname);
        if (!texPathRes) {
            summary.warnings.push_back("Rejected/missing norm '" +
                                       sanitizeUtf8(mtl.normal_texname) +
                                       "': " + texPathRes.error());
        } else {
            mat.normalTextureId = loadOrReuseFileTexture(
                texPathRes.value(), scene::TextureColorSpace::Linear, scene, texCache, summary);
        }
    } else if (!mtl.bump_texname.empty()) {
        const auto texPathRes = resolveObjTextureSafe(mtlDir, objDir, mtl.bump_texname);
        if (!texPathRes) {
            summary.warnings.push_back("Rejected/missing bump '" + sanitizeUtf8(mtl.bump_texname) +
                                       "': " + texPathRes.error());
        } else {
            auto bumpRes =
                loadTextureFromFile(texPathRes.value(), scene::TextureColorSpace::Linear);
            if (!bumpRes) {
                summary.warnings.push_back(sanitizeUtf8(bumpRes.error()));
            } else {
                scene::Texture bumpTex = std::move(bumpRes).value();
                if (isLikelyGrayscaleHeightMap(bumpTex)) {
                    scene::Texture converted = convertHeightMapToNormalMap(bumpTex);
                    mat.normalTextureId = scene.addTexture(std::move(converted));
                    summary.addedTextures.push_back(mat.normalTextureId);
                } else {
                    mat.normalTextureId =
                        loadOrReuseFileTexture(texPathRes.value(), scene::TextureColorSpace::Linear,
                                               scene, texCache, summary);
                }
            }
            if (std::isfinite(mtl.bump_texopt.bump_multiplier) &&
                mtl.bump_texopt.bump_multiplier > 0.0f) {
                mat.normalStrength = std::clamp(mtl.bump_texopt.bump_multiplier, 0.0f, 4.0f);
            }
        }
    }

    if (!mtl.emissive_texname.empty()) {
        const auto texPathRes = resolveObjTextureSafe(mtlDir, objDir, mtl.emissive_texname);
        if (!texPathRes) {
            summary.warnings.push_back("Rejected/missing map_Ke '" +
                                       sanitizeUtf8(mtl.emissive_texname) +
                                       "': " + texPathRes.error());
        } else {
            mat.emissiveTextureId = loadOrReuseFileTexture(
                texPathRes.value(), scene::TextureColorSpace::Srgb, scene, texCache, summary);
            if (mat.emissiveTextureId.valid() && mat.emission.r == 0.0f && mat.emission.g == 0.0f &&
                mat.emission.b == 0.0f) {
                mat.emission = glm::vec3{1.0f};
            }
        }
    }

    // Properly pack OBJ `map_Pm` (metallic) and `map_Pr` (roughness) into G=roughness, B=metallic.
    const bool hasMetalTex = !mtl.metallic_texname.empty();
    const bool hasRoughTex = !mtl.roughness_texname.empty();
    if (hasMetalTex || hasRoughTex) {
        std::optional<scene::Texture> metalTex;
        std::optional<scene::Texture> roughTex;
        if (hasMetalTex) {
            const auto resPath = resolveObjTextureSafe(mtlDir, objDir, mtl.metallic_texname);
            if (resPath) {
                auto loaded =
                    loadTextureFromFile(resPath.value(), scene::TextureColorSpace::Linear);
                if (loaded) {
                    metalTex = std::move(loaded).value();
                } else {
                    summary.warnings.push_back(sanitizeUtf8(loaded.error()));
                }
            } else {
                summary.warnings.push_back("Rejected/missing map_Pm '" +
                                           sanitizeUtf8(mtl.metallic_texname) +
                                           "': " + resPath.error());
            }
        }
        if (hasRoughTex) {
            if (hasMetalTex && mtl.roughness_texname == mtl.metallic_texname && metalTex) {
                // Same combined ORM/metallicRoughness texture assigned to both slots.
                const auto resPath = resolveObjTextureSafe(mtlDir, objDir, mtl.roughness_texname);
                if (resPath) {
                    mat.metallicRoughnessTextureId =
                        loadOrReuseFileTexture(resPath.value(), scene::TextureColorSpace::Linear,
                                               scene, texCache, summary);
                }
            } else {
                const auto resPath = resolveObjTextureSafe(mtlDir, objDir, mtl.roughness_texname);
                if (resPath) {
                    auto loaded =
                        loadTextureFromFile(resPath.value(), scene::TextureColorSpace::Linear);
                    if (loaded) {
                        roughTex = std::move(loaded).value();
                    } else {
                        summary.warnings.push_back(sanitizeUtf8(loaded.error()));
                    }
                } else {
                    summary.warnings.push_back("Rejected/missing map_Pr '" +
                                               sanitizeUtf8(mtl.roughness_texname) +
                                               "': " + resPath.error());
                }
            }
        }
        if (!mat.metallicRoughnessTextureId.valid() &&
            (metalTex.has_value() || roughTex.has_value())) {
            scene::Texture packed = packObjMetallicRoughnessTexture(
                metalTex ? &(*metalTex) : nullptr, roughTex ? &(*roughTex) : nullptr,
                metalTex ? 1.0f : mat.metallic, roughTex ? 1.0f : mat.roughness);
            mat.metallicRoughnessTextureId = scene.addTexture(std::move(packed));
            summary.addedTextures.push_back(mat.metallicRoughnessTextureId);
            if (metalTex) {
                mat.metallic = 1.0f;
            }
            if (roughTex) {
                mat.roughness = 1.0f;
            }
        }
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

struct CgltfFileUserData {
    std::filesystem::path baseDir;
};

cgltf_result cgltfReadFileUtf8(const cgltf_memory_options* memoryOptions,
                               const cgltf_file_options* fileOptions, const char* path,
                               cgltf_size* size, void** data) {
    try {
        if (path == nullptr || size == nullptr || data == nullptr) {
            return cgltf_result_invalid_options;
        }

        const std::filesystem::path rawFsPath = utf8ToPathSafe(path);
        std::filesystem::path fsPath = rawFsPath;

        // Confine external buffer reads strictly inside the owning glTF document's base directory.
        if (fileOptions != nullptr && fileOptions->user_data != nullptr) {
            const auto* user = static_cast<const CgltfFileUserData*>(fileOptions->user_data);
            std::error_code ec;
            const std::filesystem::path canonBase =
                std::filesystem::weakly_canonical(user->baseDir, ec);
            const std::filesystem::path canonTarget =
                std::filesystem::weakly_canonical(rawFsPath, ec);
            if (ec || canonBase.empty() || canonTarget.empty()) {
                return cgltf_result_file_not_found;
            }
            const auto [baseIt, targetIt] = std::mismatch(canonBase.begin(), canonBase.end(),
                                                          canonTarget.begin(), canonTarget.end());
            if (baseIt != canonBase.end()) {
                return cgltf_result_io_error;
            }
            const std::filesystem::file_status st = std::filesystem::status(canonTarget, ec);
            if (ec || !std::filesystem::exists(st)) {
                return cgltf_result_file_not_found;
            }
            if (!std::filesystem::is_regular_file(st)) {
                return cgltf_result_io_error;
            }
            fsPath = canonTarget;
        }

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
        if (readSize > kMaxGltfBufferBytes) {
            return cgltf_result_out_of_memory;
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
    } catch (...) {
        return cgltf_result_io_error;
    }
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
    if (encoded.size() > (kMaxGltfBufferBytes / 3u) * 4u + 256u) {
        return core::Result<std::vector<uint8_t>>::err("Base64 data URI exceeds safe memory limit");
    }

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

    CgltfFileUserData fileUserData{path.parent_path()};
    cgltf_options options{};
    options.file.read = &cgltfReadFileUtf8;
    options.file.release = &cgltfReleaseFileUtf8;
    options.file.user_data = &fileUserData;

    const std::string utf8Path = pathToUtf8Safe(path);

    cgltf_data* rawData = nullptr;
    const cgltf_result parseRes =
        cgltf_parse(&options, doc.fileBytes.data(), doc.fileBytes.size(), &rawData);
    if (parseRes != cgltf_result_success || rawData == nullptr) {
        return core::Result<ParsedGltfDocument>::err(
            "Failed to parse glTF file '" + utf8Path +
            "': " + std::string(cgltfResultToString(parseRes)));
    }
    doc.data.reset(rawData);

    // Overflow-safe 64-bit pre-validation MUST run BEFORE buffer loading and cgltf_validate()!
    const auto preValRes = validateGltfDataBounds(doc.data.get());
    if (!preValRes) {
        return core::Result<ParsedGltfDocument>::err("Invalid glTF asset '" + utf8Path +
                                                     "': " + preValRes.error());
    }

    // Validate every external buffer URI stays strictly inside path.parent_path() before loading.
    for (cgltf_size i = 0; i < doc.data->buffers_count; ++i) {
        const cgltf_buffer& buf = doc.data->buffers[i];
        if (buf.uri == nullptr || buf.uri[0] == '\0') {
            continue;
        }
        const std::string decodedUri = decodeGltfJsonString(buf.uri);
        const std::string lowerPrefix = toLowerAscii(
            std::string_view(decodedUri).substr(0, std::min<size_t>(5u, decodedUri.size())));
        if (lowerPrefix == "data:") {
            continue;
        }
        const auto safeBufRes =
            resolveSafeRelativeAssetPath(path.parent_path(), decodedUri, /*percentDecode=*/true);
        if (!safeBufRes) {
            return core::Result<ParsedGltfDocument>::err("Rejected glTF buffer URI '" + decodedUri +
                                                         "': " + safeBufRes.error());
        }
    }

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

[[nodiscard]] uint32_t readScalarUintAt(const uint8_t* ptr,
                                        cgltf_component_type compType) noexcept {
    switch (compType) {
    case cgltf_component_type_r_8u:
        return static_cast<uint32_t>(ptr[0]);
    case cgltf_component_type_r_16u: {
        uint16_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return static_cast<uint32_t>(v);
    }
    case cgltf_component_type_r_32u: {
        uint32_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
    }
    default:
        return 0u;
    }
}

/// Decodes a glTF index accessor with full support for sparse index overrides (C2-017:
/// `cgltf_accessor_read_index()` ignores `accessor->is_sparse`).
[[nodiscard]] bool readGltfIndexAccessor(const cgltf_accessor* acc,
                                         std::vector<uint32_t>& outIndices) {
    if (acc == nullptr || acc->count == 0) {
        return false;
    }
    outIndices.assign(static_cast<size_t>(acc->count), 0u);
    if (acc->buffer_view != nullptr) {
        for (cgltf_size i = 0; i < acc->count; ++i) {
            outIndices[static_cast<size_t>(i)] =
                static_cast<uint32_t>(cgltf_accessor_read_index(acc, i));
        }
    }
    if (acc->is_sparse) {
        const cgltf_accessor_sparse& sp = acc->sparse;
        const uint8_t* idxPtr = cgltf_buffer_view_data(sp.indices_buffer_view);
        const uint8_t* valPtr = cgltf_buffer_view_data(sp.values_buffer_view);
        if (idxPtr == nullptr || valPtr == nullptr) {
            return false;
        }
        idxPtr += sp.indices_byte_offset;
        valPtr += sp.values_byte_offset;
        const cgltf_size idxStride = cgltf_component_size(sp.indices_component_type);
        const cgltf_size valStride = cgltf_component_size(acc->component_type);
        for (cgltf_size k = 0; k < sp.count; ++k) {
            const uint32_t targetIdx =
                readScalarUintAt(idxPtr + k * idxStride, sp.indices_component_type);
            if (targetIdx >= outIndices.size()) {
                return false;
            }
            outIndices[targetIdx] = readScalarUintAt(valPtr + k * valStride, acc->component_type);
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

    if (cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, 1) != nullptr) {
        warnings.push_back(
            "glTF primitive uses TEXCOORD_1+ (only TEXCOORD_0 is currently sampled)");
    }

    const size_t vertexCount = static_cast<size_t>(posAcc->count);
    std::vector<float> posFloats;
    if (!readAccessorElementFloats(posAcc, posFloats, 3)) {
        warnings.push_back("Failed to read POSITION accessor in '" + utf8Path + "'");
        return std::nullopt;
    }

    std::vector<uint32_t> rawIndices;
    if (prim.indices != nullptr) {
        std::vector<uint32_t> allIdx;
        if (!readGltfIndexAccessor(prim.indices, allIdx)) {
            warnings.push_back("Failed to decode glTF index accessor in '" + utf8Path + "'");
            return std::nullopt;
        }
        const size_t triCount = allIdx.size() / 3u;
        rawIndices.reserve(triCount * 3u);
        for (size_t t = 0; t < triCount; ++t) {
            const uint32_t i0 = allIdx[t * 3u + 0u];
            const uint32_t i1 = allIdx[t * 3u + 1u];
            const uint32_t i2 = allIdx[t * 3u + 2u];
            if (i0 < vertexCount && i1 < vertexCount && i2 < vertexCount) {
                rawIndices.push_back(i0);
                rawIndices.push_back(i1);
                rawIndices.push_back(i2);
            }
        }
    } else {
        const size_t triCount = vertexCount / 3u;
        rawIndices.reserve(triCount * 3u);
        for (size_t i = 0; i < triCount * 3u; ++i) {
            rawIndices.push_back(static_cast<uint32_t>(i));
        }
    }

    if (rawIndices.size() < 3u) {
        warnings.push_back("Skipping glTF primitive with zero valid triangles in '" + utf8Path +
                           "'");
        return std::nullopt;
    }

    std::vector<glm::vec3> fullPositions;
    fullPositions.reserve(vertexCount);
    for (size_t v = 0; v < vertexCount; ++v) {
        fullPositions.emplace_back(finiteOr(posFloats[v * 3u + 0u], 0.0f),
                                   finiteOr(posFloats[v * 3u + 1u], 0.0f),
                                   finiteOr(posFloats[v * 3u + 2u], 0.0f));
    }

    std::vector<glm::vec3> fullNormals;
    if (const cgltf_accessor* normAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_normal, 0);
        normAcc != nullptr && normAcc->count == posAcc->count) {
        std::vector<float> normFloats;
        if (readAccessorElementFloats(normAcc, normFloats, 3)) {
            fullNormals.reserve(vertexCount);
            bool allValid = true;
            for (size_t v = 0; v < vertexCount; ++v) {
                const glm::vec3 n{
                    finiteOr(normFloats[v * 3u + 0u], 0.0f),
                    finiteOr(normFloats[v * 3u + 1u], 0.0f),
                    finiteOr(normFloats[v * 3u + 2u], 0.0f),
                };
                const float len = glm::length(n);
                if (len > core::kEpsilon) {
                    fullNormals.push_back(n / len);
                } else {
                    allValid = false;
                    break;
                }
            }
            if (!allValid) {
                fullNormals.clear();
            }
        }
    }

    std::vector<glm::vec2> fullTexCoords;
    bool hasTexCoords = false;
    if (const cgltf_accessor* uvAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, 0);
        uvAcc != nullptr && uvAcc->count == posAcc->count) {
        std::vector<float> uvFloats;
        if (readAccessorElementFloats(uvAcc, uvFloats, 2)) {
            fullTexCoords.reserve(vertexCount);
            for (size_t v = 0; v < vertexCount; ++v) {
                fullTexCoords.emplace_back(finiteOr(uvFloats[v * 2u + 0u], 0.0f),
                                           finiteOr(uvFloats[v * 2u + 1u], 0.0f));
            }
            hasTexCoords = true;
        }
    }

    std::vector<glm::vec4> fullTangents;
    bool hasTangents = false;
    if (const cgltf_accessor* tanAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_tangent, 0);
        tanAcc != nullptr && tanAcc->count == posAcc->count) {
        std::vector<float> tanFloats;
        if (readAccessorElementFloats(tanAcc, tanFloats, 4)) {
            fullTangents.reserve(vertexCount);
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
                    fullTangents.emplace_back(t / len, handedness);
                } else {
                    allValid = false;
                    break;
                }
            }
            if (allValid) {
                hasTangents = true;
            } else {
                fullTangents.clear();
            }
        }
    }

    scene::TriangleMesh mesh;
    std::string baseName = (gltfMesh.name != nullptr && gltfMesh.name[0] != '\0')
                               ? decodeGltfJsonString(gltfMesh.name)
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

    if (fullNormals.empty()) {
        // Per glTF 2.0 spec §3.7.2.1: when NORMAL is omitted, compute flat face normals per
        // triangle (C2-023a) rather than averaging smooth normals across hard edges.
        const size_t triCount = rawIndices.size() / 3u;
        mesh.positions.reserve(triCount * 3u);
        mesh.normals.reserve(triCount * 3u);
        if (hasTexCoords) {
            mesh.texCoords.reserve(triCount * 3u);
            mesh.hasTexCoords = true;
        }
        if (hasTangents) {
            mesh.tangents.reserve(triCount * 3u);
            mesh.hasTangents = true;
        }
        mesh.indices.reserve(triCount * 3u);

        for (size_t t = 0; t < triCount; ++t) {
            const uint32_t i0 = rawIndices[t * 3u + 0u];
            const uint32_t i1 = rawIndices[t * 3u + 1u];
            const uint32_t i2 = rawIndices[t * 3u + 2u];
            const glm::vec3& p0 = fullPositions[i0];
            const glm::vec3& p1 = fullPositions[i1];
            const glm::vec3& p2 = fullPositions[i2];
            const glm::vec3 cross = glm::cross(p1 - p0, p2 - p0);
            const float len = glm::length(cross);
            const glm::vec3 flatN =
                (len > 1e-20f && std::isfinite(len)) ? (cross / len) : glm::vec3{0.0f, 1.0f, 0.0f};

            const uint32_t base = static_cast<uint32_t>(mesh.positions.size());
            mesh.positions.push_back(p0);
            mesh.positions.push_back(p1);
            mesh.positions.push_back(p2);
            mesh.normals.push_back(flatN);
            mesh.normals.push_back(flatN);
            mesh.normals.push_back(flatN);
            if (hasTexCoords) {
                mesh.texCoords.push_back(fullTexCoords[i0]);
                mesh.texCoords.push_back(fullTexCoords[i1]);
                mesh.texCoords.push_back(fullTexCoords[i2]);
            }
            if (hasTangents) {
                mesh.tangents.push_back(fullTangents[i0]);
                mesh.tangents.push_back(fullTangents[i1]);
                mesh.tangents.push_back(fullTangents[i2]);
            }
            mesh.indices.push_back(base + 0u);
            mesh.indices.push_back(base + 1u);
            mesh.indices.push_back(base + 2u);
        }
    } else {
        // Compact vertices to ONLY those referenced by this primitive's indices (C2-029) so
        // multi-primitive glTF meshes sharing one large vertex accessor never duplicate it N times.
        constexpr uint32_t kUnmapped = std::numeric_limits<uint32_t>::max();
        std::vector<uint32_t> remap(vertexCount, kUnmapped);
        uint32_t usedCount = 0u;
        for (const uint32_t idx : rawIndices) {
            if (remap[idx] == kUnmapped) {
                remap[idx] = usedCount++;
            }
        }

        if (usedCount < vertexCount) {
            mesh.positions.resize(usedCount);
            mesh.normals.resize(usedCount);
            if (hasTexCoords) {
                mesh.texCoords.resize(usedCount);
                mesh.hasTexCoords = true;
            }
            if (hasTangents) {
                mesh.tangents.resize(usedCount);
                mesh.hasTangents = true;
            }
            for (size_t oldIdx = 0; oldIdx < vertexCount; ++oldIdx) {
                const uint32_t newIdx = remap[oldIdx];
                if (newIdx == kUnmapped) {
                    continue;
                }
                mesh.positions[newIdx] = fullPositions[oldIdx];
                mesh.normals[newIdx] = fullNormals[oldIdx];
                if (hasTexCoords) {
                    mesh.texCoords[newIdx] = fullTexCoords[oldIdx];
                }
                if (hasTangents) {
                    mesh.tangents[newIdx] = fullTangents[oldIdx];
                }
            }
            mesh.indices.reserve(rawIndices.size());
            for (const uint32_t oldIdx : rawIndices) {
                mesh.indices.push_back(remap[oldIdx]);
            }
        } else {
            mesh.positions = std::move(fullPositions);
            mesh.normals = std::move(fullNormals);
            if (hasTexCoords) {
                mesh.texCoords = std::move(fullTexCoords);
                mesh.hasTexCoords = true;
            }
            if (hasTangents) {
                mesh.tangents = std::move(fullTangents);
                mesh.hasTangents = true;
            }
            mesh.indices = std::move(rawIndices);
        }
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
        texName = decodeGltfJsonString(gltfTex->name);
    } else if (image->name != nullptr && image->name[0] != '\0') {
        texName = decodeGltfJsonString(image->name);
    } else {
        const size_t imgIdx = static_cast<size_t>(cgltf_image_index(data, image));
        texName = "glTF Texture " + std::to_string(imgIdx);
    }

    if (image->mime_type != nullptr) {
        const std::string lowerMime = toLowerAscii(image->mime_type);
        if (lowerMime == "image/webp" || lowerMime == "image/ktx2") {
            summary.warnings.push_back("Unsupported glTF texture format '" + lowerMime +
                                       "' for texture '" + texName + "'");
        }
    }

    core::TextureId resultId{};

    if (image->buffer_view != nullptr) {
        const cgltf_buffer_view* bv = image->buffer_view;
        const uint8_t* ptr = cgltf_buffer_view_data(bv);
        const size_t byteLen = static_cast<size_t>(bv->size);
        // Overflow-safe bounds check (C2-001: avoids bv->offset + bv->size wraparound).
        const bool boundsOk =
            ptr != nullptr && byteLen > 0 &&
            (bv->data != nullptr || (bv->buffer != nullptr && bv->offset <= bv->buffer->size &&
                                     bv->size <= bv->buffer->size - bv->offset));
        if (!boundsOk) {
            summary.warnings.push_back("Invalid embedded buffer_view for glTF texture '" + texName +
                                       "'");
        } else {
            auto texRes =
                loadTextureFromMemory(std::span<const uint8_t>(ptr, byteLen), colorSpace, texName);
            if (!texRes) {
                summary.warnings.push_back(sanitizeUtf8(texRes.error()));
            } else {
                resultId = scene.addTexture(std::move(texRes).value());
                summary.addedTextures.push_back(resultId);
            }
        }
    } else if (image->uri != nullptr && image->uri[0] != '\0') {
        const std::string unescapedUri = decodeGltfJsonString(image->uri);
        const std::string_view uriView(unescapedUri);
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
                        summary.warnings.push_back(sanitizeUtf8(texRes.error()));
                    } else {
                        resultId = scene.addTexture(std::move(texRes).value());
                        summary.addedTextures.push_back(resultId);
                    }
                }
            }
        } else {
            const auto safePathRes =
                resolveSafeRelativeAssetPath(baseDir, uriView, /*percentDecode=*/true);
            if (!safePathRes) {
                summary.warnings.push_back("Rejected external glTF texture URI '" + unescapedUri +
                                           "': " + safePathRes.error());
            } else {
                resultId = loadOrReuseFileTexture(safePathRes.value(), colorSpace, scene, fileCache,
                                                  summary);
            }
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
                   ? decodeGltfJsonString(gltfMat->name)
                   : ("glTF Material " + std::to_string(matIdx));

    if (gltfMat->has_pbr_metallic_roughness) {
        const cgltf_pbr_metallic_roughness& pbr = gltfMat->pbr_metallic_roughness;
        mat.albedo = clampFiniteVec3(pbr.base_color_factor, 0.0f, 1.0f, glm::vec3{1.0f});
        mat.opacity = clampFinite(pbr.base_color_factor[3], 0.0f, 1.0f, 1.0f);
        mat.metallic = clampFinite(pbr.metallic_factor, 0.0f, 1.0f, 1.0f);
        mat.roughness = clampFinite(pbr.roughness_factor, 0.0f, 1.0f, 1.0f);

        if (pbr.base_color_texture.has_transform || pbr.metallic_roughness_texture.has_transform) {
            summary.warnings.push_back(
                "glTF material '" + mat.name +
                "' uses KHR_texture_transform (not yet applied to UV sampling)");
        }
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
    } else {
        // Per glTF 2.0 spec §5.22: omitted pbrMetallicRoughness defaults to baseColor=(1,1,1,1),
        // metallicFactor=1.0, roughnessFactor=1.0 (C2-023b).
        mat.albedo = glm::vec3{1.0f};
        mat.opacity = 1.0f;
        mat.metallic = 1.0f;
        mat.roughness = 1.0f;
    }

    switch (gltfMat->alpha_mode) {
    case cgltf_alpha_mode_mask:
        mat.alphaMode = scene::AlphaMode::Mask;
        break;
    case cgltf_alpha_mode_blend:
        mat.alphaMode = scene::AlphaMode::Blend;
        break;
    case cgltf_alpha_mode_opaque:
    default:
        mat.alphaMode = scene::AlphaMode::Opaque;
        break;
    }
    mat.alphaCutoff = clampFinite(gltfMat->alpha_cutoff, 0.0f, 1.0f, 0.5f);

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
    if (gltfMat->has_sheen) {
        mat.sheenColor =
            clampFiniteVec3(gltfMat->sheen.sheen_color_factor, 0.0f, 1.0f, glm::vec3{0.0f});
        mat.sheenRoughness = clampFinite(gltfMat->sheen.sheen_roughness_factor, 0.01f, 1.0f, 0.5f);
        if (gltfMat->sheen.sheen_color_texture.texture != nullptr) {
            mat.sheenColorTextureId = loadGltfTexture(
                data, gltfMat->sheen.sheen_color_texture.texture, scene::TextureColorSpace::Srgb,
                baseDir, scene, imageCache, fileCache, summary);
        }
        if (gltfMat->sheen.sheen_roughness_texture.texture != nullptr) {
            mat.sheenRoughnessTextureId = loadGltfTexture(
                data, gltfMat->sheen.sheen_roughness_texture.texture,
                scene::TextureColorSpace::Linear, baseDir, scene, imageCache, fileCache, summary);
        }
    }
    if (gltfMat->has_iridescence) {
        mat.iridescence = clampFinite(gltfMat->iridescence.iridescence_factor, 0.0f, 1.0f, 0.0f);
        mat.iridescenceIor = clampFinite(gltfMat->iridescence.iridescence_ior, 1.0f, 3.0f, 1.3f);
        mat.iridescenceThicknessMin =
            clampFinite(gltfMat->iridescence.iridescence_thickness_min, 0.0f, 2000.0f, 100.0f);
        mat.iridescenceThicknessMax =
            clampFinite(gltfMat->iridescence.iridescence_thickness_max, 0.0f, 2000.0f, 400.0f);
        if (gltfMat->iridescence.iridescence_texture.texture != nullptr) {
            mat.iridescenceTextureId = loadGltfTexture(
                data, gltfMat->iridescence.iridescence_texture.texture,
                scene::TextureColorSpace::Linear, baseDir, scene, imageCache, fileCache, summary);
        }
        if (gltfMat->iridescence.iridescence_thickness_texture.texture != nullptr) {
            mat.iridescenceThicknessTextureId = loadGltfTexture(
                data, gltfMat->iridescence.iridescence_thickness_texture.texture,
                scene::TextureColorSpace::Linear, baseDir, scene, imageCache, fileCache, summary);
        }
    }
    if (gltfMat->has_dispersion) {
        mat.dispersion = clampFinite(gltfMat->dispersion.dispersion, 0.0f, 5.0f, 0.0f);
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

[[nodiscard]] bool hasSignificantShear(const glm::mat4& m) noexcept {
    const glm::vec3 c0{m[0].x, m[0].y, m[0].z};
    const glm::vec3 c1{m[1].x, m[1].y, m[1].z};
    const glm::vec3 c2{m[2].x, m[2].y, m[2].z};
    const float l0 = glm::length(c0);
    const float l1 = glm::length(c1);
    const float l2 = glm::length(c2);
    if (l0 < 1e-6f || l1 < 1e-6f || l2 < 1e-6f) {
        return false;
    }
    const glm::vec3 u0 = c0 / l0;
    const glm::vec3 u1 = c1 / l1;
    const glm::vec3 u2 = c2 / l2;
    constexpr float kShearEps = 1e-3f;
    return std::abs(glm::dot(u0, u1)) > kShearEps || std::abs(glm::dot(u1, u2)) > kShearEps ||
           std::abs(glm::dot(u2, u0)) > kShearEps;
}

[[nodiscard]] scene::TriangleMesh bakeLinearTransformIntoMesh(const scene::TriangleMesh& src,
                                                              const glm::mat4& linearPart) {
    scene::TriangleMesh baked = src;
    const glm::mat3 lin3(linearPart);
    const float det = glm::determinant(lin3);
    const glm::mat3 normMat =
        (std::abs(det) > 1e-12f && std::isfinite(det)) ? glm::transpose(glm::inverse(lin3)) : lin3;

    for (glm::vec3& p : baked.positions) {
        p = lin3 * p;
    }
    for (glm::vec3& n : baked.normals) {
        const glm::vec3 tn = normMat * n;
        const float len = glm::length(tn);
        n = (len > 1e-20f && std::isfinite(len)) ? (tn / len) : glm::vec3{0.0f, 1.0f, 0.0f};
    }
    if (det < 0.0f) {
        // Negative determinant flips winding; swap indices to preserve outward CCW triangles.
        for (size_t i = 0; i + 2u < baked.indices.size(); i += 3u) {
            std::swap(baked.indices[i + 1u], baked.indices[i + 2u]);
        }
    }
    baked.tangents.clear();
    baked.hasTangents = false;
    baked.generatedDefaultTangents = false;
    baked.finalize();
    return baked;
}

[[nodiscard]] core::Result<scene::TriangleMesh> loadGltfSubmesh(const std::filesystem::path& path,
                                                                uint32_t submeshIndex) {
    auto docRes = loadGltfDocument(path);
    if (!docRes) {
        return core::Result<scene::TriangleMesh>::err(docRes.error());
    }

    const cgltf_data* data = docRes.value().data.get();
    const std::string utf8Path = pathToUtf8Safe(path);
    const std::string stemName = sanitizeUtf8(pathToUtf8Safe(path.stem()));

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
                                                        pathToUtf8Safe(path) + "'");
        }

        // Stage into a temporary scene copy so any error/exception leaves caller `scene` intact.
        scene::Scene staged = scene;
        MeshImportSummary summary;
        summary.warnings = std::move(parsed.warnings);

        const std::filesystem::path objDir = path.parent_path();
        FileTextureCache texCache;
        std::unordered_map<int, core::MaterialId> mtlToSceneMat;

        const core::MaterialId defaultMatId =
            staged.materials().empty() ? core::MaterialId{} : staged.materials().front().id;

        for (ExtractedObjSubmesh& item : parsed.submeshes) {
            core::MaterialId resolvedMatId = defaultMatId;
            if (item.mtlMaterialId >= 0 &&
                static_cast<size_t>(item.mtlMaterialId) < parsed.materials.size()) {
                if (const auto it = mtlToSceneMat.find(item.mtlMaterialId);
                    it != mtlToSceneMat.end()) {
                    resolvedMatId = it->second;
                } else {
                    const size_t idx = static_cast<size_t>(item.mtlMaterialId);
                    const auto dirIt = parsed.materialDirs.find(idx);
                    const std::filesystem::path mtlDir =
                        (dirIt != parsed.materialDirs.end() && !dirIt->second.empty())
                            ? dirIt->second
                            : objDir;
                    scene::Material mat =
                        convertObjMaterial(parsed.materials[idx], idx, mtlDir, objDir,
                                           parsed.explicitKdMaterials, staged, texCache, summary);
                    resolvedMatId = staged.addMaterial(std::move(mat));
                    summary.addedMaterials.push_back(resolvedMatId);
                    mtlToSceneMat.emplace(item.mtlMaterialId, resolvedMatId);
                }
            }

            summary.totalVertices += item.mesh.vertexCount();
            summary.totalTriangles += item.mesh.triangleCount();

            const std::string objName = item.mesh.name;
            const core::MeshId meshId = staged.addMesh(std::move(item.mesh));
            summary.addedMeshes.push_back(meshId);

            const core::ObjectId objId =
                staged.addMeshObject(meshId, objName, core::Transform{}, resolvedMatId);
            summary.addedObjects.push_back(objId);
        }

        applyImportTransformOptions(staged, summary.addedObjects, options);
        assignImportGroupName(staged, summary.addedObjects, path);
        scene = std::move(staged);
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
        const std::string utf8Path = pathToUtf8Safe(path);
        const std::string stemName = sanitizeUtf8(pathToUtf8Safe(path.stem()));
        const std::filesystem::path baseDir = path.parent_path();

        // Stage into a temporary scene copy so failures leave caller `scene` untouched (C2-028).
        scene::Scene staged = scene;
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

            const core::MeshId meshId = staged.addMesh(std::move(*extracted));
            summary.addedMeshes.push_back(meshId);
            meshCache.emplace(key, meshId);
            return meshId;
        };

        auto instantiateMeshPrimitives = [&](const cgltf_mesh* gltfMesh,
                                             const std::string& nodeBaseName,
                                             const glm::mat4& worldMat) {
            if (gltfMesh == nullptr) {
                return;
            }
            const bool sheared = hasSignificantShear(worldMat);
            core::Transform worldTransform{};
            if (sheared) {
                worldTransform.position = glm::vec3{worldMat[3].x, worldMat[3].y, worldMat[3].z};
                worldTransform.rotationDeg = glm::vec3{0.0f};
                worldTransform.scale = glm::vec3{1.0f};
            } else {
                worldTransform = core::Transform::fromMatrix(worldMat);
                worldTransform.scale = worldTransform.safeScale();
            }

            const size_t meshIdx = static_cast<size_t>(cgltf_mesh_index(data, gltfMesh));
            for (size_t primIdx = 0; primIdx < gltfMesh->primitives_count; ++primIdx) {
                core::MeshId meshId = getOrCreatePrimitiveMesh(meshIdx, primIdx);
                if (!meshId.valid()) {
                    continue;
                }

                if (sheared) {
                    if (const auto baseMesh = staged.findMesh(meshId)) {
                        scene::TriangleMesh baked =
                            bakeLinearTransformIntoMesh(*baseMesh, worldMat);
                        baked.sourcePath.clear(); // Baked shear diverges from raw source mesh
                        meshId = staged.addMesh(std::move(baked));
                        summary.addedMeshes.push_back(meshId);
                    }
                }

                const core::MaterialId matId =
                    getOrCreateGltfMaterial(data, gltfMesh->primitives[primIdx].material, baseDir,
                                            staged, matCache, imageCache, fileCache, summary);

                std::string objName = nodeBaseName;
                if (objName.empty()) {
                    if (const auto meshPtr = staged.findMesh(meshId)) {
                        objName = meshPtr->name;
                    } else {
                        objName = "glTF Object";
                    }
                } else if (gltfMesh->primitives_count > 1) {
                    objName += "_" + std::to_string(primIdx);
                }

                const core::ObjectId objId =
                    staged.addMeshObject(meshId, std::move(objName), worldTransform, matId);
                summary.addedObjects.push_back(objId);
            }
        };

        std::unordered_set<const cgltf_node*> activeStack;
        std::string hierarchyError;
        auto traverseNode = [&](auto&& self, const cgltf_node* node, uint32_t depth) -> void {
            if (node == nullptr || !hierarchyError.empty()) {
                return;
            }
            if (depth > kMaxGltfHierarchyDepth) {
                hierarchyError = "glTF node hierarchy exceeds maximum depth (" +
                                 std::to_string(kMaxGltfHierarchyDepth) + ") in '" + utf8Path + "'";
                return;
            }
            if (!activeStack.insert(node).second) {
                hierarchyError = "Detected cyclic glTF node hierarchy in '" + utf8Path + "'";
                return;
            }

            if (node->has_mesh_gpu_instancing) {
                summary.warnings.push_back(
                    "glTF node uses EXT_mesh_gpu_instancing (instance transforms ignored)");
            }

            if (node->mesh != nullptr) {
                cgltf_float rawWorld[16];
                cgltf_node_transform_world(node, rawWorld);
                const std::string nodeName = (node->name != nullptr && node->name[0] != '\0')
                                                 ? decodeGltfJsonString(node->name)
                                                 : "";
                instantiateMeshPrimitives(node->mesh, nodeName, cgltfMatrixToGlm(rawWorld));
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

        if (!hierarchyError.empty()) {
            return core::Result<MeshImportSummary>::err(hierarchyError);
        }

        // Fallback for mesh-only glTF files without any scene/node definitions.
        if (summary.addedObjects.empty() && data->nodes_count == 0 && data->meshes_count > 0) {
            for (size_t meshIdx = 0; meshIdx < data->meshes_count; ++meshIdx) {
                instantiateMeshPrimitives(&data->meshes[meshIdx], {}, glm::mat4{1.0f});
            }
        }

        if (summary.addedObjects.empty()) {
            return core::Result<MeshImportSummary>::err(
                "glTF file contains no valid triangle meshes: '" + utf8Path + "'");
        }

        applyImportTransformOptions(staged, summary.addedObjects, options);
        assignImportGroupName(staged, summary.addedObjects, path);
        scene = std::move(staged);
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

        const std::string ext = toLowerAscii(pathToUtf8Safe(path.extension()));
        if (ext == ".obj") {
            return importObjIntoScene(path, scene, options);
        }
        if (ext == ".gltf" || ext == ".glb") {
            return importGltfIntoScene(path, scene, options);
        }

        return core::Result<MeshImportSummary>::err("Unsupported 3D model format '" + ext +
                                                    "' for '" + pathToUtf8Safe(path) +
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

        const std::string ext = toLowerAscii(pathToUtf8Safe(path.extension()));
        if (ext == ".obj") {
            auto parsedRes = parseObjSubmeshes(path, submeshIndex);
            if (!parsedRes) {
                return core::Result<scene::TriangleMesh>::err(parsedRes.error());
            }
            if (parsedRes.value().submeshes.empty()) {
                return core::Result<scene::TriangleMesh>::err(
                    "OBJ submesh " + std::to_string(submeshIndex) + " not found in '" +
                    pathToUtf8Safe(path) + "'");
            }
            return core::Result<scene::TriangleMesh>::ok(
                std::move(parsedRes.value().submeshes.front().mesh));
        }

        if (ext == ".gltf" || ext == ".glb") {
            return loadGltfSubmesh(path, submeshIndex);
        }

        return core::Result<scene::TriangleMesh>::err("Unsupported mesh source format '" + ext +
                                                      "' for '" + pathToUtf8Safe(path) +
                                                      "' (supported formats: .obj, .gltf, .glb)");
    } catch (const std::exception& ex) {
        return core::Result<scene::TriangleMesh>::err(std::string("Failed to load mesh submesh: ") +
                                                      ex.what());
    } catch (...) {
        return core::Result<scene::TriangleMesh>::err("Unknown error loading mesh submesh");
    }
}

} // namespace rs::io
