#include "io/scene_json.hpp"

#include "core/log.hpp"
#include "io/io_utils.hpp"
#include "io/mesh_import.hpp"
#include "io/texture_io.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#define STBI_WRITE_NO_STDIO

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wtype-limits"
#pragma GCC diagnostic ignored "-Wpedantic"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#endif

#include <stb_image_write.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace rs::io {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kAppName = "RaySplitter";
constexpr uint32_t kMaxRenderThreadCount = 256u;
constexpr uint32_t kRgbaChannels = 4u;
constexpr uint32_t kHdrChannels = 3u;
constexpr size_t kMaxEmbeddedTextureBytes = 64ull * 1024ull * 1024ull; // 64 MiB raw/encoded cap
constexpr uint64_t kMaxDecodedTexturePixels =
    static_cast<uint64_t>(kMaxImageDimension) * static_cast<uint64_t>(kMaxImageDimension);

// -----------------------------------------------------------------------------
// Base64 & Embedded Texture Payload Helpers (C2-002)
// -----------------------------------------------------------------------------

[[nodiscard]] std::string encodeBase64(std::span<const uint8_t> bytes) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (bytes.empty()) {
        return {};
    }

    std::string out;
    out.reserve(((bytes.size() + 2u) / 3u) * 4u);

    size_t i = 0;
    while (i + 3u <= bytes.size()) {
        const uint32_t triple = (static_cast<uint32_t>(bytes[i + 0u]) << 16u) |
                                (static_cast<uint32_t>(bytes[i + 1u]) << 8u) |
                                static_cast<uint32_t>(bytes[i + 2u]);
        out.push_back(kAlphabet[(triple >> 18u) & 0x3Fu]);
        out.push_back(kAlphabet[(triple >> 12u) & 0x3Fu]);
        out.push_back(kAlphabet[(triple >> 6u) & 0x3Fu]);
        out.push_back(kAlphabet[triple & 0x3Fu]);
        i += 3u;
    }

    const size_t rem = bytes.size() - i;
    if (rem == 1u) {
        const uint32_t v = static_cast<uint32_t>(bytes[i]) << 16u;
        out.push_back(kAlphabet[(v >> 18u) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 12u) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2u) {
        const uint32_t v =
            (static_cast<uint32_t>(bytes[i]) << 16u) | (static_cast<uint32_t>(bytes[i + 1u]) << 8u);
        out.push_back(kAlphabet[(v >> 18u) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 12u) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 6u) & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

[[nodiscard]] core::Result<std::vector<uint8_t>>
decodeBase64(std::string_view encoded, size_t maxDecodedBytes, std::string_view context) {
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
    const size_t estimatedBytes = (encoded.size() / 4u) * 3u;
    out.reserve(std::min(estimatedBytes, maxDecodedBytes));

    uint32_t accum = 0u;
    int bits = 0;
    size_t dataChars = 0u;
    size_t padChars = 0u;

    for (const char ch : encoded) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            continue;
        }
        if (ch == '=') {
            ++padChars;
            if (padChars > 2u) {
                return core::Result<std::vector<uint8_t>>::err(std::string(context) +
                                                               ": invalid base64 padding");
            }
            continue;
        }
        if (padChars > 0u) {
            return core::Result<std::vector<uint8_t>>::err(
                std::string(context) + ": invalid base64 data after '=' padding");
        }
        const int8_t val = kDecodeTable[static_cast<unsigned char>(ch)];
        if (val < 0) {
            return core::Result<std::vector<uint8_t>>::err(std::string(context) +
                                                           ": invalid base64 character");
        }
        ++dataChars;
        accum = (accum << 6u) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= maxDecodedBytes) {
                return core::Result<std::vector<uint8_t>>::err(
                    std::string(context) + ": embedded base64 payload exceeds safe size limit");
            }
            out.push_back(static_cast<uint8_t>((accum >> bits) & 0xFFu));
        }
    }

    if ((dataChars % 4u) == 1u) {
        return core::Result<std::vector<uint8_t>>::err(std::string(context) +
                                                       ": truncated base64 payload");
    }
    if (padChars > 0u && ((dataChars + padChars) % 4u) != 0u) {
        return core::Result<std::vector<uint8_t>>::err(std::string(context) +
                                                       ": misaligned base64 padding");
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(out));
}

struct MemoryPngWriteContext {
    std::vector<uint8_t>* buffer = nullptr;
    size_t maxBytes = 0;
    bool failed = false;
};

void writePngToVectorCallback(void* context, void* data, int size) {
    auto* ctx = static_cast<MemoryPngWriteContext*>(context);
    if (ctx == nullptr || ctx->buffer == nullptr || ctx->failed) {
        return;
    }
    if (size < 0 || (size > 0 && data == nullptr)) {
        ctx->failed = true;
        return;
    }
    if (size == 0) {
        return;
    }
    const size_t chunkSize = static_cast<size_t>(size);
    if (chunkSize > ctx->maxBytes || ctx->buffer->size() > ctx->maxBytes - chunkSize) {
        ctx->failed = true;
        return;
    }
    try {
        const auto* bytes = static_cast<const uint8_t*>(data);
        ctx->buffer->insert(ctx->buffer->end(), bytes, bytes + chunkSize);
    } catch (...) {
        ctx->failed = true;
    }
}

[[nodiscard]] core::Result<std::vector<uint8_t>>
encodeRgba8TextureToPng(const scene::Texture& texture, std::string_view context) {
    if (texture.width == 0u || texture.height == 0u) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(context) + ": cannot encode embedded texture with zero dimensions");
    }

    constexpr uint64_t kMaxFilteredBytes =
        static_cast<uint64_t>(std::numeric_limits<int>::max()) / 2u;
    const uint64_t stride64 =
        static_cast<uint64_t>(texture.width) * static_cast<uint64_t>(kRgbaChannels);
    const uint64_t filteredBytes = (stride64 + 1u) * static_cast<uint64_t>(texture.height);
    if (texture.width > kMaxImageDimension || texture.height > kMaxImageDimension ||
        filteredBytes > kMaxPngFilteredBytes || filteredBytes > kMaxFilteredBytes) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(context) + ": embedded texture dimensions exceed safe PNG encoder limits");
    }

    const uint64_t pixelCount =
        static_cast<uint64_t>(texture.width) * static_cast<uint64_t>(texture.height);
    const size_t requiredBytes =
        static_cast<size_t>(pixelCount * static_cast<uint64_t>(kRgbaChannels));
    if (texture.rgba8.size() < requiredBytes) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(context) + ": embedded texture rgba8 buffer is undersized");
    }

    std::vector<uint8_t> pngBytes;
    MemoryPngWriteContext ctx{&pngBytes, kMaxEmbeddedTextureBytes, false};
    const int encodedOk =
        stbi_write_png_to_func(&writePngToVectorCallback, &ctx, static_cast<int>(texture.width),
                               static_cast<int>(texture.height), static_cast<int>(kRgbaChannels),
                               texture.rgba8.data(), static_cast<int>(stride64));
    if (encodedOk == 0 || ctx.failed || pngBytes.empty()) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(context) + ": failed to encode embedded texture to PNG");
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(pngBytes));
}

[[nodiscard]] core::Result<std::vector<uint8_t>>
encodeHdrFloatToBytes(const scene::Texture& texture, std::string_view context) {
    if (texture.width == 0u || texture.height == 0u || texture.width > kMaxImageDimension ||
        texture.height > kMaxImageDimension) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(context) + ": embedded HDR texture dimensions out of safe bounds");
    }

    const uint64_t pixelCount =
        static_cast<uint64_t>(texture.width) * static_cast<uint64_t>(texture.height);
    const uint64_t floatCount = pixelCount * static_cast<uint64_t>(kHdrChannels);
    const uint64_t byteCount = floatCount * sizeof(uint32_t);
    if (pixelCount > kMaxDecodedTexturePixels || byteCount > kMaxEmbeddedTextureBytes) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(context) + ": embedded HDR texture exceeds safe JSON payload limit");
    }
    if (texture.rgbFloat.size() < static_cast<size_t>(floatCount)) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string(context) + ": embedded HDR texture rgbFloat buffer is undersized");
    }

    std::vector<uint8_t> out;
    out.resize(static_cast<size_t>(byteCount));
    for (size_t i = 0; i < static_cast<size_t>(floatCount); ++i) {
        const float v = texture.rgbFloat[i];
        if (!std::isfinite(v)) {
            return core::Result<std::vector<uint8_t>>::err(
                std::string(context) + ": embedded HDR texture contains non-finite float values");
        }
        const uint32_t bits = std::bit_cast<uint32_t>(v);
        const size_t offset = i * 4u;
        out[offset + 0u] = static_cast<uint8_t>(bits & 0xFFu);
        out[offset + 1u] = static_cast<uint8_t>((bits >> 8u) & 0xFFu);
        out[offset + 2u] = static_cast<uint8_t>((bits >> 16u) & 0xFFu);
        out[offset + 3u] = static_cast<uint8_t>((bits >> 24u) & 0xFFu);
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(out));
}

[[nodiscard]] core::Result<std::vector<float>>
decodeHdrFloatFromBytes(std::span<const uint8_t> bytes, uint32_t width, uint32_t height,
                        std::string_view context) {
    if (width == 0u || height == 0u || width > kMaxImageDimension || height > kMaxImageDimension) {
        return core::Result<std::vector<float>>::err(
            std::string(context) + ": embedded HDR texture dimensions out of safe bounds");
    }
    const uint64_t pixelCount = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    const uint64_t floatCount = pixelCount * static_cast<uint64_t>(kHdrChannels);
    const uint64_t expectedBytes = floatCount * sizeof(uint32_t);
    if (pixelCount > kMaxDecodedTexturePixels || expectedBytes > kMaxEmbeddedTextureBytes ||
        bytes.size() != static_cast<size_t>(expectedBytes)) {
        return core::Result<std::vector<float>>::err(
            std::string(context) + ": embedded HDR float payload size does not match dimensions");
    }

    std::vector<float> out(static_cast<size_t>(floatCount), 0.0f);
    for (size_t i = 0; i < out.size(); ++i) {
        const size_t offset = i * 4u;
        const uint32_t bits = static_cast<uint32_t>(bytes[offset + 0u]) |
                              (static_cast<uint32_t>(bytes[offset + 1u]) << 8u) |
                              (static_cast<uint32_t>(bytes[offset + 2u]) << 16u) |
                              (static_cast<uint32_t>(bytes[offset + 3u]) << 24u);
        const float v = std::bit_cast<float>(bits);
        if (!std::isfinite(v)) {
            return core::Result<std::vector<float>>::err(
                std::string(context) + ": embedded HDR float payload contains non-finite values");
        }
        out[i] = v;
    }

    return core::Result<std::vector<float>>::ok(std::move(out));
}

// -----------------------------------------------------------------------------
// Portable Path Resolution & Rebasing Helpers (C2-016)
// -----------------------------------------------------------------------------

[[nodiscard]] std::string pathToGenericUtf8Safe(const std::filesystem::path& path) {
    try {
        if (path.empty()) {
            return {};
        }
        const std::u8string u8 = path.generic_u8string();
        std::string out;
        out.reserve(u8.size());
        for (const char8_t ch : u8) {
            out.push_back(static_cast<char>(static_cast<unsigned char>(ch)));
        }
        return out;
    } catch (...) {
        return {};
    }
}

[[nodiscard]] std::string makePathCacheKey(const std::filesystem::path& path) {
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::weakly_canonical(path, ec);
    if (!ec && !canon.empty()) {
        return pathToUtf8Safe(canon);
    }
    return pathToUtf8Safe(path.lexically_normal());
}

[[nodiscard]] std::string rebaseAssetPathForSave(std::string_view rawSourcePath,
                                                 const std::filesystem::path& sceneDir) {
    if (rawSourcePath.empty()) {
        return {};
    }
    const std::string cleanRaw = sanitizeUtf8(rawSourcePath);
    if (sceneDir.empty()) {
        return cleanRaw;
    }

    const std::filesystem::path assetPath = utf8ToPathSafe(cleanRaw);
    if (assetPath.empty()) {
        return cleanRaw;
    }

    std::error_code ec;
    const std::filesystem::path absSceneDir = std::filesystem::weakly_canonical(sceneDir, ec);
    if (ec || absSceneDir.empty()) {
        return cleanRaw;
    }

    std::filesystem::path absAsset;
    if (assetPath.is_absolute()) {
        absAsset = std::filesystem::weakly_canonical(assetPath, ec);
        if (ec || absAsset.empty()) {
            absAsset = assetPath.lexically_normal();
        }
    } else {
        const std::filesystem::path underSceneDir = absSceneDir / assetPath;
        if (std::filesystem::exists(underSceneDir, ec) && !ec) {
            absAsset = std::filesystem::weakly_canonical(underSceneDir, ec);
            if (ec || absAsset.empty()) {
                absAsset = underSceneDir.lexically_normal();
            }
        } else {
            ec.clear();
            if (std::filesystem::exists(assetPath, ec) && !ec) {
                absAsset = std::filesystem::weakly_canonical(assetPath, ec);
                if (ec || absAsset.empty()) {
                    absAsset = std::filesystem::absolute(assetPath, ec);
                }
            } else {
                return sanitizeUtf8(pathToGenericUtf8Safe(assetPath.lexically_normal()));
            }
        }
    }

    const std::filesystem::path rel = absAsset.lexically_relative(absSceneDir);
    if (!rel.empty() && !rel.is_absolute()) {
        const auto firstComp = rel.begin();
        if (firstComp != rel.end() && *firstComp != "..") {
            return sanitizeUtf8(pathToGenericUtf8Safe(rel));
        }
    }

    return sanitizeUtf8(pathToUtf8Safe(absAsset));
}

struct ResolvedAssetPath {
    std::filesystem::path diskPath;
    std::string storedSourcePath;
};

[[nodiscard]] ResolvedAssetPath resolveSceneAssetPath(std::string_view rawUtf8,
                                                      const std::filesystem::path& baseDir) {
    const std::filesystem::path rawPath = utf8ToPathSafe(rawUtf8);
    if (rawPath.empty()) {
        return {};
    }

    if (rawPath.is_absolute()) {
        return ResolvedAssetPath{rawPath, sanitizeUtf8(rawUtf8)};
    }

    std::error_code ec;
    if (!baseDir.empty()) {
        // Check scene file's parent directory FIRST before ever falling back to CWD.
        const std::filesystem::path candidate = (baseDir / rawPath).lexically_normal();
        if (std::filesystem::exists(candidate, ec) && !ec) {
            if (baseDir.is_absolute()) {
                return ResolvedAssetPath{candidate, sanitizeUtf8(pathToUtf8Safe(candidate))};
            }
            const std::filesystem::path canon = std::filesystem::weakly_canonical(candidate, ec);
            const std::filesystem::path& stored = (!ec && !canon.empty()) ? canon : candidate;
            return ResolvedAssetPath{candidate, sanitizeUtf8(pathToUtf8Safe(stored))};
        }

        // Handle Windows-style relative separators when loading on POSIX.
        if (rawUtf8.find('\\') != std::string_view::npos) {
            std::string slashNormalized(rawUtf8);
            std::replace(slashNormalized.begin(), slashNormalized.end(), '\\', '/');
            const std::filesystem::path altCandidate =
                (baseDir / utf8ToPathSafe(slashNormalized)).lexically_normal();
            ec.clear();
            if (std::filesystem::exists(altCandidate, ec) && !ec) {
                if (baseDir.is_absolute()) {
                    return ResolvedAssetPath{altCandidate,
                                             sanitizeUtf8(pathToUtf8Safe(altCandidate))};
                }
                const std::filesystem::path canon =
                    std::filesystem::weakly_canonical(altCandidate, ec);
                const std::filesystem::path& stored =
                    (!ec && !canon.empty()) ? canon : altCandidate;
                return ResolvedAssetPath{altCandidate, sanitizeUtf8(pathToUtf8Safe(stored))};
            }
        }

        // Retry against canonical baseDir in case baseDir is a symlink traversed with '..'.
        ec.clear();
        const std::filesystem::path canonBase = std::filesystem::weakly_canonical(baseDir, ec);
        if (!ec && !canonBase.empty()) {
            const std::filesystem::path canonCand = (canonBase / rawPath).lexically_normal();
            ec.clear();
            if (std::filesystem::exists(canonCand, ec) && !ec) {
                return ResolvedAssetPath{canonCand, sanitizeUtf8(pathToUtf8Safe(canonCand))};
            }
        }

        // Fallback to CWD only when the asset does not exist relative to the scene directory.
        ec.clear();
        if (std::filesystem::exists(rawPath, ec) && !ec) {
            const std::filesystem::path canon = std::filesystem::weakly_canonical(rawPath, ec);
            const std::filesystem::path& stored = (!ec && !canon.empty()) ? canon : rawPath;
            return ResolvedAssetPath{rawPath, sanitizeUtf8(pathToUtf8Safe(stored))};
        }

        return ResolvedAssetPath{candidate, sanitizeUtf8(rawUtf8)};
    }

    return ResolvedAssetPath{rawPath, sanitizeUtf8(rawUtf8)};
}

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

[[nodiscard]] std::string joinContext(std::string_view parent, std::string_view child) {
    std::string out;
    out.reserve(parent.size() + 1 + child.size());
    out.append(parent);
    out.push_back('.');
    out.append(child);
    return out;
}

[[nodiscard]] std::string indexedContext(std::string_view arrayName, size_t index) {
    return std::string(arrayName) + "[" + std::to_string(index) + "]";
}

[[nodiscard]] std::string_view projectionToString(scene::ProjectionType type) noexcept {
    switch (type) {
    case scene::ProjectionType::Perspective:
        return "perspective";
    case scene::ProjectionType::Orthographic:
        return "orthographic";
    }
    return "perspective";
}

[[nodiscard]] core::Result<scene::ProjectionType> projectionFromString(std::string_view text,
                                                                       std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "perspective") {
        return core::Result<scene::ProjectionType>::ok(scene::ProjectionType::Perspective);
    }
    if (lower == "orthographic") {
        return core::Result<scene::ProjectionType>::ok(scene::ProjectionType::Orthographic);
    }
    return core::Result<scene::ProjectionType>::err(
        std::string(context) + ": unknown projection type '" + std::string(text) + "'");
}

[[nodiscard]] std::string_view primitiveToString(scene::PrimitiveType type) noexcept {
    switch (type) {
    case scene::PrimitiveType::Sphere:
        return "sphere";
    case scene::PrimitiveType::Box:
        return "box";
    case scene::PrimitiveType::Cylinder:
        return "cylinder";
    case scene::PrimitiveType::Cone:
        return "cone";
    case scene::PrimitiveType::Plane:
        return "plane";
    case scene::PrimitiveType::Mesh:
        return "mesh";
    }
    return "sphere";
}

[[nodiscard]] core::Result<scene::PrimitiveType> primitiveFromString(std::string_view text,
                                                                     std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "sphere") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Sphere);
    }
    if (lower == "box") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Box);
    }
    if (lower == "cylinder") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Cylinder);
    }
    if (lower == "cone") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Cone);
    }
    if (lower == "plane") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Plane);
    }
    if (lower == "mesh") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Mesh);
    }
    return core::Result<scene::PrimitiveType>::err(
        std::string(context) + ": unknown primitive type '" + std::string(text) + "'");
}

[[nodiscard]] std::string_view
textureColorSpaceToString(scene::TextureColorSpace colorSpace) noexcept {
    switch (colorSpace) {
    case scene::TextureColorSpace::Srgb:
        return "srgb";
    case scene::TextureColorSpace::Linear:
        return "linear";
    case scene::TextureColorSpace::HdrFloat:
        return "hdr_float";
    }
    return "srgb";
}

[[nodiscard]] core::Result<scene::TextureColorSpace>
textureColorSpaceFromString(std::string_view text, std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "srgb") {
        return core::Result<scene::TextureColorSpace>::ok(scene::TextureColorSpace::Srgb);
    }
    if (lower == "linear") {
        return core::Result<scene::TextureColorSpace>::ok(scene::TextureColorSpace::Linear);
    }
    if (lower == "hdr_float" || lower == "hdr") {
        return core::Result<scene::TextureColorSpace>::ok(scene::TextureColorSpace::HdrFloat);
    }
    return core::Result<scene::TextureColorSpace>::err(
        std::string(context) + ": unknown texture colorSpace '" + std::string(text) +
        "' (expected srgb, linear, or hdr_float)");
}

[[nodiscard]] std::string_view lightTypeToString(scene::LightType type) noexcept {
    switch (type) {
    case scene::LightType::Point:
        return "point";
    case scene::LightType::Directional:
        return "directional";
    case scene::LightType::Area:
        return "area";
    }
    return "point";
}

[[nodiscard]] core::Result<scene::LightType> lightTypeFromString(std::string_view text,
                                                                 std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "point") {
        return core::Result<scene::LightType>::ok(scene::LightType::Point);
    }
    if (lower == "directional") {
        return core::Result<scene::LightType>::ok(scene::LightType::Directional);
    }
    if (lower == "area") {
        return core::Result<scene::LightType>::ok(scene::LightType::Area);
    }
    return core::Result<scene::LightType>::err(std::string(context) + ": unknown light type '" +
                                               std::string(text) + "'");
}

[[nodiscard]] std::string_view samplePatternToString(scene::SamplePattern pattern) noexcept {
    switch (pattern) {
    case scene::SamplePattern::R2QuasiRandom:
        return "r2";
    case scene::SamplePattern::Stratified:
        return "stratified";
    case scene::SamplePattern::UniformGrid:
        return "uniform_grid";
    case scene::SamplePattern::Random:
        return "random";
    }
    return "r2";
}

[[nodiscard]] core::Result<scene::SamplePattern> samplePatternFromString(std::string_view text,
                                                                         std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "r2") {
        return core::Result<scene::SamplePattern>::ok(scene::SamplePattern::R2QuasiRandom);
    }
    if (lower == "stratified") {
        return core::Result<scene::SamplePattern>::ok(scene::SamplePattern::Stratified);
    }
    if (lower == "uniform_grid") {
        return core::Result<scene::SamplePattern>::ok(scene::SamplePattern::UniformGrid);
    }
    if (lower == "random") {
        return core::Result<scene::SamplePattern>::ok(scene::SamplePattern::Random);
    }
    return core::Result<scene::SamplePattern>::err(
        std::string(context) + ": unknown sample pattern '" + std::string(text) +
        "' (expected r2, stratified, uniform_grid, or random)");
}

[[nodiscard]] std::string_view denoiserBackendToString(scene::DenoiserBackend backend) noexcept {
    switch (backend) {
    case scene::DenoiserBackend::Svgf:
        return "svgf";
    case scene::DenoiserBackend::MetalFx:
        return "metalfx";
    case scene::DenoiserBackend::Oidn:
        return "oidn";
    }
    return "svgf";
}

[[nodiscard]] core::Result<scene::DenoiserBackend>
denoiserBackendFromString(std::string_view text, std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "svgf" || lower == "atrous" || lower == "bilateral") {
        return core::Result<scene::DenoiserBackend>::ok(scene::DenoiserBackend::Svgf);
    }
    if (lower == "metalfx" || lower == "metal_fx" || lower == "metal-fx") {
        return core::Result<scene::DenoiserBackend>::ok(scene::DenoiserBackend::MetalFx);
    }
    if (lower == "oidn" || lower == "openimagedenoise" || lower == "intel_oidn" ||
        lower == "intel-oidn") {
        return core::Result<scene::DenoiserBackend>::ok(scene::DenoiserBackend::Oidn);
    }
    return core::Result<scene::DenoiserBackend>::err(
        std::string(context) + ": unknown denoiser backend '" + std::string(text) +
        "' (expected svgf, metalfx, or oidn)");
}

[[nodiscard]] std::string_view
reconstructionFilterToString(scene::ReconstructionFilter filter) noexcept {
    switch (filter) {
    case scene::ReconstructionFilter::Mitchell:
        return "mitchell";
    case scene::ReconstructionFilter::BlackmanHarris:
        return "blackman_harris";
    case scene::ReconstructionFilter::Gaussian:
        return "gaussian";
    case scene::ReconstructionFilter::Tent:
        return "tent";
    case scene::ReconstructionFilter::Box:
        return "box";
    }
    return "mitchell";
}

[[nodiscard]] core::Result<scene::ReconstructionFilter>
reconstructionFilterFromString(std::string_view text, std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "mitchell") {
        return core::Result<scene::ReconstructionFilter>::ok(scene::ReconstructionFilter::Mitchell);
    }
    if (lower == "blackman_harris") {
        return core::Result<scene::ReconstructionFilter>::ok(
            scene::ReconstructionFilter::BlackmanHarris);
    }
    if (lower == "gaussian") {
        return core::Result<scene::ReconstructionFilter>::ok(scene::ReconstructionFilter::Gaussian);
    }
    if (lower == "tent") {
        return core::Result<scene::ReconstructionFilter>::ok(scene::ReconstructionFilter::Tent);
    }
    if (lower == "box") {
        return core::Result<scene::ReconstructionFilter>::ok(scene::ReconstructionFilter::Box);
    }
    return core::Result<scene::ReconstructionFilter>::err(
        std::string(context) + ": unknown reconstruction filter '" + std::string(text) +
        "' (expected mitchell, blackman_harris, gaussian, tent, or box)");
}

[[nodiscard]] std::string_view alphaModeToString(scene::AlphaMode mode) noexcept {
    switch (mode) {
    case scene::AlphaMode::Opaque:
        return "opaque";
    case scene::AlphaMode::Mask:
        return "mask";
    case scene::AlphaMode::Blend:
        return "blend";
    }
    return "opaque";
}

[[nodiscard]] core::Result<scene::AlphaMode> alphaModeFromString(std::string_view text,
                                                                 std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "opaque") {
        return core::Result<scene::AlphaMode>::ok(scene::AlphaMode::Opaque);
    }
    if (lower == "mask") {
        return core::Result<scene::AlphaMode>::ok(scene::AlphaMode::Mask);
    }
    if (lower == "blend") {
        return core::Result<scene::AlphaMode>::ok(scene::AlphaMode::Blend);
    }
    return core::Result<scene::AlphaMode>::err(std::string(context) + ": unknown alpha mode '" +
                                               std::string(text) +
                                               "' (expected opaque, mask, or blend)");
}

// -----------------------------------------------------------------------------
// Serialization Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] core::Result<double> finiteFloatToJson(float value, std::string_view context) {
    if (!std::isfinite(value)) {
        return core::Result<double>::err(std::string(context) +
                                         ": cannot serialize non-finite floating-point value");
    }
    return core::Result<double>::ok(static_cast<double>(value));
}

[[nodiscard]] core::Result<Json> vec2ToJson(const glm::vec2& vec, std::string_view context) {
    if (!std::isfinite(vec.x) || !std::isfinite(vec.y)) {
        return core::Result<Json>::err(std::string(context) +
                                       ": cannot serialize vec2 containing non-finite components");
    }
    return core::Result<Json>::ok(Json::array({
        static_cast<double>(vec.x),
        static_cast<double>(vec.y),
    }));
}

[[nodiscard]] core::Result<Json> vec3ToJson(const glm::vec3& vec, std::string_view context) {
    if (!std::isfinite(vec.x) || !std::isfinite(vec.y) || !std::isfinite(vec.z)) {
        return core::Result<Json>::err(std::string(context) +
                                       ": cannot serialize vec3 containing non-finite components");
    }
    return core::Result<Json>::ok(Json::array({
        static_cast<double>(vec.x),
        static_cast<double>(vec.y),
        static_cast<double>(vec.z),
    }));
}

[[nodiscard]] core::Result<Json> vec4ToJson(const glm::vec4& vec, std::string_view context) {
    if (!std::isfinite(vec.x) || !std::isfinite(vec.y) || !std::isfinite(vec.z) ||
        !std::isfinite(vec.w)) {
        return core::Result<Json>::err(std::string(context) +
                                       ": cannot serialize vec4 containing non-finite components");
    }
    return core::Result<Json>::ok(Json::array({
        static_cast<double>(vec.x),
        static_cast<double>(vec.y),
        static_cast<double>(vec.z),
        static_cast<double>(vec.w),
    }));
}

[[nodiscard]] core::Result<Json> transformToJson(const core::Transform& transform,
                                                 std::string_view context) {
    auto posRes = vec3ToJson(transform.position, joinContext(context, "position"));
    if (!posRes) {
        return posRes;
    }
    auto rotRes = vec3ToJson(transform.rotationDeg, joinContext(context, "rotationDeg"));
    if (!rotRes) {
        return rotRes;
    }
    auto scaleRes = vec3ToJson(transform.scale, joinContext(context, "scale"));
    if (!scaleRes) {
        return scaleRes;
    }

    Json out = Json::object();
    out["position"] = std::move(posRes).value();
    out["rotationDeg"] = std::move(rotRes).value();
    out["scale"] = std::move(scaleRes).value();
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> whittedSettingsToJson(const scene::WhittedSettings& whitted,
                                                       std::string_view ctx) {
    auto filterRadiusRes =
        finiteFloatToJson(whitted.filterRadius, joinContext(ctx, "filterRadius"));
    if (!filterRadiusRes) {
        return core::Result<Json>::err(filterRadiusRes.error());
    }
    auto adaptiveThresholdRes =
        finiteFloatToJson(whitted.adaptiveThreshold, joinContext(ctx, "adaptiveThreshold"));
    if (!adaptiveThresholdRes) {
        return core::Result<Json>::err(adaptiveThresholdRes.error());
    }
    auto ambientRes =
        finiteFloatToJson(whitted.ambientStrength, joinContext(ctx, "ambientStrength"));
    if (!ambientRes) {
        return core::Result<Json>::err(ambientRes.error());
    }
    auto aoRadiusRes = finiteFloatToJson(whitted.aoRadius, joinContext(ctx, "aoRadius"));
    if (!aoRadiusRes) {
        return core::Result<Json>::err(aoRadiusRes.error());
    }
    auto aoStrengthRes = finiteFloatToJson(whitted.aoStrength, joinContext(ctx, "aoStrength"));
    if (!aoStrengthRes) {
        return core::Result<Json>::err(aoStrengthRes.error());
    }
    auto fogAnisotropyRes =
        finiteFloatToJson(whitted.fogAnisotropy, joinContext(ctx, "fogAnisotropy"));
    if (!fogAnisotropyRes) {
        return core::Result<Json>::err(fogAnisotropyRes.error());
    }
    auto fogScatterRes =
        finiteFloatToJson(whitted.fogScatterStrength, joinContext(ctx, "fogScatterStrength"));
    if (!fogScatterRes) {
        return core::Result<Json>::err(fogScatterRes.error());
    }

    Json out = Json::object();
    out["samplesPerPixel"] = whitted.samplesPerPixel;
    out["maxDepth"] = whitted.maxDepth;
    out["samplePattern"] = samplePatternToString(whitted.samplePattern);
    out["reconstructionFilter"] = reconstructionFilterToString(whitted.reconstructionFilter);
    out["filterRadius"] = filterRadiusRes.value();
    out["adaptiveSampling"] = whitted.adaptiveSampling;
    out["minAdaptiveSamples"] = whitted.minAdaptiveSamples;
    out["adaptiveThreshold"] = adaptiveThresholdRes.value();
    out["showSampleHeatmap"] = whitted.showSampleHeatmap;
    out["ambientStrength"] = ambientRes.value();
    out["enableShadows"] = whitted.enableShadows;
    out["enableReflections"] = whitted.enableReflections;
    out["enableRefractions"] = whitted.enableRefractions;
    out["enableSoftShadows"] = whitted.enableSoftShadows;
    out["enableGlossyReflRefr"] = whitted.enableGlossyReflRefr;
    out["enableAmbientOcclusion"] = whitted.enableAmbientOcclusion;
    out["aoRadius"] = aoRadiusRes.value();
    out["aoStrength"] = aoStrengthRes.value();
    out["aoSamples"] = whitted.aoSamples;
    out["enableVolumetricFog"] = whitted.enableVolumetricFog;
    out["fogAnisotropy"] = fogAnisotropyRes.value();
    out["fogScatterStrength"] = fogScatterRes.value();
    out["fogSteps"] = whitted.fogSteps;
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json>
pathTracerSettingsToJson(const scene::PathTracerSettings& pathTracer, std::string_view ctx) {
    auto fireflyClampRes =
        finiteFloatToJson(pathTracer.fireflyClamp, joinContext(ctx, "fireflyClamp"));
    if (!fireflyClampRes) {
        return core::Result<Json>::err(fireflyClampRes.error());
    }
    auto denoiseStrengthRes =
        finiteFloatToJson(pathTracer.denoiseStrength, joinContext(ctx, "denoiseStrength"));
    if (!denoiseStrengthRes) {
        return core::Result<Json>::err(denoiseStrengthRes.error());
    }
    auto volumeScatterAlbedoRes =
        vec3ToJson(pathTracer.volumeScatterAlbedo, joinContext(ctx, "volumeScatterAlbedo"));
    if (!volumeScatterAlbedoRes) {
        return volumeScatterAlbedoRes;
    }
    auto volumeAnisotropyRes =
        finiteFloatToJson(pathTracer.volumeAnisotropy, joinContext(ctx, "volumeAnisotropy"));
    if (!volumeAnisotropyRes) {
        return core::Result<Json>::err(volumeAnisotropyRes.error());
    }
    auto volumeHeightFalloffRes =
        finiteFloatToJson(pathTracer.volumeHeightFalloff, joinContext(ctx, "volumeHeightFalloff"));
    if (!volumeHeightFalloffRes) {
        return core::Result<Json>::err(volumeHeightFalloffRes.error());
    }
    auto volumeBaseHeightRes =
        finiteFloatToJson(pathTracer.volumeBaseHeight, joinContext(ctx, "volumeBaseHeight"));
    if (!volumeBaseHeightRes) {
        return core::Result<Json>::err(volumeBaseHeightRes.error());
    }
    auto volumeNoiseStrengthRes =
        finiteFloatToJson(pathTracer.volumeNoiseStrength, joinContext(ctx, "volumeNoiseStrength"));
    if (!volumeNoiseStrengthRes) {
        return core::Result<Json>::err(volumeNoiseStrengthRes.error());
    }
    auto volumeNoiseScaleRes =
        finiteFloatToJson(pathTracer.volumeNoiseScale, joinContext(ctx, "volumeNoiseScale"));
    if (!volumeNoiseScaleRes) {
        return core::Result<Json>::err(volumeNoiseScaleRes.error());
    }
    auto causticGatherRadiusRes =
        finiteFloatToJson(pathTracer.causticGatherRadius, joinContext(ctx, "causticGatherRadius"));
    if (!causticGatherRadiusRes) {
        return core::Result<Json>::err(causticGatherRadiusRes.error());
    }
    auto causticIntensityRes =
        finiteFloatToJson(pathTracer.causticIntensity, joinContext(ctx, "causticIntensity"));
    if (!causticIntensityRes) {
        return core::Result<Json>::err(causticIntensityRes.error());
    }
    auto guidingProbabilityRes =
        finiteFloatToJson(pathTracer.guidingProbability, joinContext(ctx, "guidingProbability"));
    if (!guidingProbabilityRes) {
        return core::Result<Json>::err(guidingProbabilityRes.error());
    }

    Json out = Json::object();
    out["samplesPerPixel"] = pathTracer.samplesPerPixel;
    out["samplePattern"] = samplePatternToString(pathTracer.samplePattern);
    out["maxBounces"] = pathTracer.maxBounces;
    out["russianRouletteDepth"] = pathTracer.russianRouletteDepth;
    out["fireflyClamp"] = fireflyClampRes.value();
    out["enableShadows"] = pathTracer.enableShadows;
    out["enableReflections"] = pathTracer.enableReflections;
    out["enableRefractions"] = pathTracer.enableRefractions;
    out["enableNextEventEstimation"] = pathTracer.enableNextEventEstimation;
    out["enableHdriImportanceSampling"] = pathTracer.enableHdriImportanceSampling;
    out["enableDenoise"] = pathTracer.enableDenoise;
    out["denoiserBackend"] = denoiserBackendToString(pathTracer.denoiserBackend);
    out["denoiseStrength"] = denoiseStrengthRes.value();
    out["denoisePasses"] = pathTracer.denoisePasses;
    out["enableVolumetricFog"] = pathTracer.enableVolumetricFog;
    out["volumeScatterAlbedo"] = std::move(volumeScatterAlbedoRes).value();
    out["volumeAnisotropy"] = volumeAnisotropyRes.value();
    out["volumeHeightFalloff"] = volumeHeightFalloffRes.value();
    out["volumeBaseHeight"] = volumeBaseHeightRes.value();
    out["volumeNoiseStrength"] = volumeNoiseStrengthRes.value();
    out["volumeNoiseScale"] = volumeNoiseScaleRes.value();
    out["maxVolumeBounces"] = pathTracer.maxVolumeBounces;
    out["enableCaustics"] = pathTracer.enableCaustics;
    out["causticPhotonCount"] = pathTracer.causticPhotonCount;
    out["causticGatherRadius"] = causticGatherRadiusRes.value();
    out["causticIntensity"] = causticIntensityRes.value();
    out["enableRestirDi"] = pathTracer.enableRestirDi;
    out["restirCandidates"] = pathTracer.restirCandidates;
    out["restirSpatialPasses"] = pathTracer.restirSpatialPasses;
    out["enablePathGuiding"] = pathTracer.enablePathGuiding;
    out["guidingProbability"] = guidingProbabilityRes.value();
    out["guidingTrainingSpp"] = pathTracer.guidingTrainingSpp;
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json>
renderSettingsToJson(const scene::RenderSettings& settings,
                     const std::unordered_set<uint64_t>& validTextureIds) {
    auto bgRes = vec3ToJson(settings.backgroundColor, "renderSettings.backgroundColor");
    if (!bgRes) {
        return bgRes;
    }
    auto apertureRes = finiteFloatToJson(settings.aperture, "renderSettings.aperture");
    if (!apertureRes) {
        return core::Result<Json>::err(apertureRes.error());
    }
    auto focusDistanceRes =
        finiteFloatToJson(settings.focusDistance, "renderSettings.focusDistance");
    if (!focusDistanceRes) {
        return core::Result<Json>::err(focusDistanceRes.error());
    }
    auto envIntensityRes =
        finiteFloatToJson(settings.environmentIntensity, "renderSettings.environmentIntensity");
    if (!envIntensityRes) {
        return core::Result<Json>::err(envIntensityRes.error());
    }
    auto envRotationRes =
        finiteFloatToJson(settings.environmentRotationDeg, "renderSettings.environmentRotationDeg");
    if (!envRotationRes) {
        return core::Result<Json>::err(envRotationRes.error());
    }
    auto fogDensityRes = finiteFloatToJson(settings.fogDensity, "renderSettings.fogDensity");
    if (!fogDensityRes) {
        return core::Result<Json>::err(fogDensityRes.error());
    }
    auto fogColorRes = vec3ToJson(settings.fogColor, "renderSettings.fogColor");
    if (!fogColorRes) {
        return fogColorRes;
    }
    auto exposureRes = finiteFloatToJson(settings.exposure, "renderSettings.exposure");
    if (!exposureRes) {
        return core::Result<Json>::err(exposureRes.error());
    }
    auto whittedRes = whittedSettingsToJson(settings.whitted, "renderSettings.whitted");
    if (!whittedRes) {
        return whittedRes;
    }
    auto pathTracerRes = pathTracerSettingsToJson(settings.pathTracer, "renderSettings.pathTracer");
    if (!pathTracerRes) {
        return pathTracerRes;
    }

    const uint64_t envTexIdValue = (settings.environmentTextureId.valid() &&
                                    validTextureIds.contains(settings.environmentTextureId.value))
                                       ? settings.environmentTextureId.value
                                       : 0u;

    Json out = Json::object();
    out["width"] = settings.width;
    out["height"] = settings.height;
    out["backgroundColor"] = std::move(bgRes).value();
    out["enableDof"] = settings.enableDof;
    out["aperture"] = apertureRes.value();
    out["focusDistance"] = focusDistanceRes.value();
    out["useSkyGradient"] = settings.useSkyGradient;
    out["environmentTextureId"] = envTexIdValue;
    out["environmentIntensity"] = envIntensityRes.value();
    out["environmentRotationDeg"] = envRotationRes.value();
    out["enableFog"] = settings.enableFog;
    out["fogDensity"] = fogDensityRes.value();
    out["fogColor"] = std::move(fogColorRes).value();
    out["exposure"] = exposureRes.value();
    out["acesToneMap"] = settings.acesToneMap;
    out["threadCount"] = settings.threadCount;
    out["whitted"] = std::move(whittedRes).value();
    out["pathTracer"] = std::move(pathTracerRes).value();
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> cameraToJson(const scene::Camera& camera) {
    auto posRes = vec3ToJson(camera.position, "renderCamera.position");
    if (!posRes) {
        return posRes;
    }
    auto targetRes = vec3ToJson(camera.target, "renderCamera.target");
    if (!targetRes) {
        return targetRes;
    }
    auto upRes = vec3ToJson(camera.up, "renderCamera.up");
    if (!upRes) {
        return upRes;
    }
    auto fovRes = finiteFloatToJson(camera.fovYDeg, "renderCamera.fovYDeg");
    if (!fovRes) {
        return core::Result<Json>::err(fovRes.error());
    }
    auto nearRes = finiteFloatToJson(camera.nearPlane, "renderCamera.nearPlane");
    if (!nearRes) {
        return core::Result<Json>::err(nearRes.error());
    }
    auto farRes = finiteFloatToJson(camera.farPlane, "renderCamera.farPlane");
    if (!farRes) {
        return core::Result<Json>::err(farRes.error());
    }
    auto orthoHalfRes = finiteFloatToJson(camera.orthoHalfHeight, "renderCamera.orthoHalfHeight");
    if (!orthoHalfRes) {
        return core::Result<Json>::err(orthoHalfRes.error());
    }
    auto orthoNearRes = finiteFloatToJson(camera.orthoNear, "renderCamera.orthoNear");
    if (!orthoNearRes) {
        return core::Result<Json>::err(orthoNearRes.error());
    }
    auto orthoFarRes = finiteFloatToJson(camera.orthoFar, "renderCamera.orthoFar");
    if (!orthoFarRes) {
        return core::Result<Json>::err(orthoFarRes.error());
    }

    Json out = Json::object();
    out["projection"] = projectionToString(camera.projection);
    out["position"] = std::move(posRes).value();
    out["target"] = std::move(targetRes).value();
    out["up"] = std::move(upRes).value();
    out["fovYDeg"] = fovRes.value();
    out["nearPlane"] = nearRes.value();
    out["farPlane"] = farRes.value();
    out["orthoHalfHeight"] = orthoHalfRes.value();
    out["orthoNear"] = orthoNearRes.value();
    out["orthoFar"] = orthoFarRes.value();
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json>
materialToJson(const scene::Material& material, size_t index,
               const std::unordered_set<uint64_t>& validTextureIds) {
    const std::string ctx = indexedContext("materials", index);
    auto albedoRes = vec3ToJson(material.albedo, joinContext(ctx, "albedo"));
    if (!albedoRes) {
        return albedoRes;
    }
    auto specRes = vec3ToJson(material.specular, joinContext(ctx, "specular"));
    if (!specRes) {
        return specRes;
    }
    auto emissionRes = vec3ToJson(material.emission, joinContext(ctx, "emission"));
    if (!emissionRes) {
        return emissionRes;
    }
    auto shininessRes = finiteFloatToJson(material.shininess, joinContext(ctx, "shininess"));
    if (!shininessRes) {
        return core::Result<Json>::err(shininessRes.error());
    }
    auto reflRes = finiteFloatToJson(material.reflectivity, joinContext(ctx, "reflectivity"));
    if (!reflRes) {
        return core::Result<Json>::err(reflRes.error());
    }
    auto transRes = finiteFloatToJson(material.transmission, joinContext(ctx, "transmission"));
    if (!transRes) {
        return core::Result<Json>::err(transRes.error());
    }
    auto iorRes = finiteFloatToJson(material.ior, joinContext(ctx, "ior"));
    if (!iorRes) {
        return core::Result<Json>::err(iorRes.error());
    }
    auto metallicRes = finiteFloatToJson(material.metallic, joinContext(ctx, "metallic"));
    if (!metallicRes) {
        return core::Result<Json>::err(metallicRes.error());
    }
    auto roughnessRes = finiteFloatToJson(material.roughness, joinContext(ctx, "roughness"));
    if (!roughnessRes) {
        return core::Result<Json>::err(roughnessRes.error());
    }
    auto emissiveStrengthRes =
        finiteFloatToJson(material.emissiveStrength, joinContext(ctx, "emissiveStrength"));
    if (!emissiveStrengthRes) {
        return core::Result<Json>::err(emissiveStrengthRes.error());
    }
    auto anisotropyRes = finiteFloatToJson(material.anisotropy, joinContext(ctx, "anisotropy"));
    if (!anisotropyRes) {
        return core::Result<Json>::err(anisotropyRes.error());
    }
    auto anisotropyRotRes = finiteFloatToJson(material.anisotropyRotationDeg,
                                              joinContext(ctx, "anisotropyRotationDeg"));
    if (!anisotropyRotRes) {
        return core::Result<Json>::err(anisotropyRotRes.error());
    }
    auto clearcoatRes = finiteFloatToJson(material.clearcoat, joinContext(ctx, "clearcoat"));
    if (!clearcoatRes) {
        return core::Result<Json>::err(clearcoatRes.error());
    }
    auto clearcoatRoughRes =
        finiteFloatToJson(material.clearcoatRoughness, joinContext(ctx, "clearcoatRoughness"));
    if (!clearcoatRoughRes) {
        return core::Result<Json>::err(clearcoatRoughRes.error());
    }
    auto volColorRes =
        vec3ToJson(material.volumeAttenuationColor, joinContext(ctx, "volumeAttenuationColor"));
    if (!volColorRes) {
        return volColorRes;
    }
    auto volDistRes = finiteFloatToJson(material.volumeAttenuationDistance,
                                        joinContext(ctx, "volumeAttenuationDistance"));
    if (!volDistRes) {
        return core::Result<Json>::err(volDistRes.error());
    }
    auto alphaCutoffRes = finiteFloatToJson(material.alphaCutoff, joinContext(ctx, "alphaCutoff"));
    if (!alphaCutoffRes) {
        return core::Result<Json>::err(alphaCutoffRes.error());
    }
    auto opacityRes = finiteFloatToJson(material.opacity, joinContext(ctx, "opacity"));
    if (!opacityRes) {
        return core::Result<Json>::err(opacityRes.error());
    }
    auto sheenColorRes = vec3ToJson(material.sheenColor, joinContext(ctx, "sheenColor"));
    if (!sheenColorRes) {
        return sheenColorRes;
    }
    auto sheenRoughRes =
        finiteFloatToJson(material.sheenRoughness, joinContext(ctx, "sheenRoughness"));
    if (!sheenRoughRes) {
        return core::Result<Json>::err(sheenRoughRes.error());
    }
    auto iridescenceRes = finiteFloatToJson(material.iridescence, joinContext(ctx, "iridescence"));
    if (!iridescenceRes) {
        return core::Result<Json>::err(iridescenceRes.error());
    }
    auto iridescenceIorRes =
        finiteFloatToJson(material.iridescenceIor, joinContext(ctx, "iridescenceIor"));
    if (!iridescenceIorRes) {
        return core::Result<Json>::err(iridescenceIorRes.error());
    }
    auto iridescenceThickMinRes = finiteFloatToJson(material.iridescenceThicknessMin,
                                                    joinContext(ctx, "iridescenceThicknessMin"));
    if (!iridescenceThickMinRes) {
        return core::Result<Json>::err(iridescenceThickMinRes.error());
    }
    auto iridescenceThickMaxRes = finiteFloatToJson(material.iridescenceThicknessMax,
                                                    joinContext(ctx, "iridescenceThicknessMax"));
    if (!iridescenceThickMaxRes) {
        return core::Result<Json>::err(iridescenceThickMaxRes.error());
    }
    auto dispersionRes = finiteFloatToJson(material.dispersion, joinContext(ctx, "dispersion"));
    if (!dispersionRes) {
        return core::Result<Json>::err(dispersionRes.error());
    }
    auto subsurfaceWeightRes =
        finiteFloatToJson(material.subsurfaceWeight, joinContext(ctx, "subsurfaceWeight"));
    if (!subsurfaceWeightRes) {
        return core::Result<Json>::err(subsurfaceWeightRes.error());
    }
    auto subsurfaceRadiusRes =
        vec3ToJson(material.subsurfaceRadius, joinContext(ctx, "subsurfaceRadius"));
    if (!subsurfaceRadiusRes) {
        return subsurfaceRadiusRes;
    }
    auto subsurfaceAnisotropyRes =
        finiteFloatToJson(material.subsurfaceAnisotropy, joinContext(ctx, "subsurfaceAnisotropy"));
    if (!subsurfaceAnisotropyRes) {
        return core::Result<Json>::err(subsurfaceAnisotropyRes.error());
    }
    auto normalStrengthRes =
        finiteFloatToJson(material.normalStrength, joinContext(ctx, "normalStrength"));
    if (!normalStrengthRes) {
        return core::Result<Json>::err(normalStrengthRes.error());
    }

    const auto sanitizeTexId = [&](core::TextureId id) -> uint64_t {
        return (id.valid() && validTextureIds.contains(id.value)) ? id.value : 0u;
    };

    Json out = Json::object();
    out["id"] = material.id.value;
    out["name"] = sanitizeUtf8(material.name);
    out["albedo"] = std::move(albedoRes).value();
    out["specular"] = std::move(specRes).value();
    out["shininess"] = shininessRes.value();
    out["reflectivity"] = reflRes.value();
    out["transmission"] = transRes.value();
    out["ior"] = iorRes.value();
    out["emission"] = std::move(emissionRes).value();
    out["emissiveStrength"] = emissiveStrengthRes.value();
    out["metallic"] = metallicRes.value();
    out["roughness"] = roughnessRes.value();
    out["anisotropy"] = anisotropyRes.value();
    out["anisotropyRotationDeg"] = anisotropyRotRes.value();
    out["clearcoat"] = clearcoatRes.value();
    out["clearcoatRoughness"] = clearcoatRoughRes.value();
    out["volumeAttenuationColor"] = std::move(volColorRes).value();
    out["volumeAttenuationDistance"] = volDistRes.value();
    out["alphaMode"] = alphaModeToString(material.alphaMode);
    out["alphaCutoff"] = alphaCutoffRes.value();
    out["opacity"] = opacityRes.value();
    out["sheenColor"] = std::move(sheenColorRes).value();
    out["sheenRoughness"] = sheenRoughRes.value();
    out["iridescence"] = iridescenceRes.value();
    out["iridescenceIor"] = iridescenceIorRes.value();
    out["iridescenceThicknessMin"] = iridescenceThickMinRes.value();
    out["iridescenceThicknessMax"] = iridescenceThickMaxRes.value();
    out["dispersion"] = dispersionRes.value();
    out["mediumPriority"] = material.mediumPriority;
    out["subsurfaceWeight"] = subsurfaceWeightRes.value();
    out["subsurfaceRadius"] = std::move(subsurfaceRadiusRes).value();
    out["subsurfaceAnisotropy"] = subsurfaceAnisotropyRes.value();
    out["albedoTextureId"] = sanitizeTexId(material.albedoTextureId);
    out["normalTextureId"] = sanitizeTexId(material.normalTextureId);
    out["metallicRoughnessTextureId"] = sanitizeTexId(material.metallicRoughnessTextureId);
    out["emissiveTextureId"] = sanitizeTexId(material.emissiveTextureId);
    out["sheenColorTextureId"] = sanitizeTexId(material.sheenColorTextureId);
    out["sheenRoughnessTextureId"] = sanitizeTexId(material.sheenRoughnessTextureId);
    out["iridescenceTextureId"] = sanitizeTexId(material.iridescenceTextureId);
    out["iridescenceThicknessTextureId"] = sanitizeTexId(material.iridescenceThicknessTextureId);
    out["normalStrength"] = normalStrengthRes.value();
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> textureToJson(const scene::Texture& texture, size_t index,
                                               const std::filesystem::path& sceneDir) {
    const std::string ctx = indexedContext("textures", index);
    Json out = Json::object();
    out["id"] = texture.id.value;
    out["name"] = sanitizeUtf8(texture.name);
    out["colorSpace"] = textureColorSpaceToString(texture.colorSpace);

    if (!texture.sourcePath.empty()) {
        out["sourcePath"] = rebaseAssetPathForSave(texture.sourcePath, sceneDir);
        return core::Result<Json>::ok(std::move(out));
    }

    // Embedded / procedural texture with empty sourcePath: serialize payload losslessly so
    // `.scene.json` never silently drops procedural or GLB-embedded textures (C2-002).
    out["sourcePath"] = "";
    if (!texture.valid()) {
        return core::Result<Json>::ok(std::move(out));
    }

    const std::string_view magicMime = detectImageMimeFromMagic(texture.encodedBytes);
    const bool encodedMatchesSpace =
        !magicMime.empty() && ((magicMime == "image/vnd.radiance") == texture.isHdr());
    if (encodedMatchesSpace && texture.encodedBytes.size() <= kMaxEmbeddedTextureBytes) {
        out["embeddedMimeType"] = std::string(magicMime);
        out["embeddedBytesBase64"] = encodeBase64(texture.encodedBytes);
        return core::Result<Json>::ok(std::move(out));
    }

    if (!texture.isHdr()) {
        auto pngRes = encodeRgba8TextureToPng(texture, ctx);
        if (!pngRes) {
            return core::Result<Json>::err(pngRes.error());
        }
        out["embeddedMimeType"] = "image/png";
        out["embeddedBytesBase64"] = encodeBase64(pngRes.value());
        return core::Result<Json>::ok(std::move(out));
    }

    auto hdrRes = encodeHdrFloatToBytes(texture, ctx);
    if (!hdrRes) {
        return core::Result<Json>::err(hdrRes.error());
    }
    out["width"] = texture.width;
    out["height"] = texture.height;
    out["embeddedHdrFloatBase64"] = encodeBase64(hdrRes.value());
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> meshToJson(const scene::TriangleMesh& mesh, size_t index,
                                            const std::filesystem::path& sceneDir) {
    const std::string ctx = indexedContext("meshes", index);
    Json out = Json::object();
    out["id"] = mesh.id.value;
    out["name"] = sanitizeUtf8(mesh.name);

    if (!mesh.sourcePath.empty()) {
        out["sourcePath"] = rebaseAssetPathForSave(mesh.sourcePath, sceneDir);
        out["sourceSubmeshIndex"] = mesh.sourceSubmeshIndex;
        return core::Result<Json>::ok(std::move(out));
    }

    Json positionsJson = Json::array();
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        auto posRes = vec3ToJson(mesh.positions[i], joinContext(ctx, "positions"));
        if (!posRes) {
            return posRes;
        }
        positionsJson.push_back(std::move(posRes).value());
    }
    out["positions"] = std::move(positionsJson);

    if (mesh.normals.size() == mesh.positions.size()) {
        Json normalsJson = Json::array();
        for (size_t i = 0; i < mesh.normals.size(); ++i) {
            auto normRes = vec3ToJson(mesh.normals[i], joinContext(ctx, "normals"));
            if (!normRes) {
                return normRes;
            }
            normalsJson.push_back(std::move(normRes).value());
        }
        out["normals"] = std::move(normalsJson);
    }

    if (mesh.hasTexCoords && mesh.texCoords.size() == mesh.positions.size()) {
        Json texCoordsJson = Json::array();
        for (size_t i = 0; i < mesh.texCoords.size(); ++i) {
            auto uvRes = vec2ToJson(mesh.texCoords[i], joinContext(ctx, "texCoords"));
            if (!uvRes) {
                return uvRes;
            }
            texCoordsJson.push_back(std::move(uvRes).value());
        }
        out["texCoords"] = std::move(texCoordsJson);
    }

    if (mesh.hasTangents && mesh.tangents.size() == mesh.positions.size()) {
        Json tangentsJson = Json::array();
        for (size_t i = 0; i < mesh.tangents.size(); ++i) {
            auto tanRes = vec4ToJson(mesh.tangents[i], joinContext(ctx, "tangents"));
            if (!tanRes) {
                return tanRes;
            }
            tangentsJson.push_back(std::move(tanRes).value());
        }
        out["tangents"] = std::move(tangentsJson);
    }

    out["indices"] = mesh.indices;
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> objectToJson(const scene::SceneObject& object, size_t index,
                                              const std::unordered_set<uint64_t>& validMeshIds) {
    const std::string ctx = indexedContext("objects", index);
    auto transformRes = transformToJson(object.transform, joinContext(ctx, "transform"));
    if (!transformRes) {
        return transformRes;
    }

    Json out = Json::object();
    out["id"] = object.id.value;
    out["name"] = sanitizeUtf8(object.name);
    if (!object.groupName.empty()) {
        out["groupName"] = sanitizeUtf8(object.groupName);
    }
    out["primitive"] = primitiveToString(object.primitive);
    if (object.primitive == scene::PrimitiveType::Mesh && object.meshId.valid() &&
        validMeshIds.contains(object.meshId.value)) {
        out["meshId"] = object.meshId.value;
    }
    out["visible"] = object.visible;
    out["materialId"] = object.materialId.value;
    out["transform"] = std::move(transformRes).value();
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> lightToJson(const scene::Light& light, size_t index) {
    const std::string ctx = indexedContext("lights", index);
    auto colorRes = vec3ToJson(light.color, joinContext(ctx, "color"));
    if (!colorRes) {
        return colorRes;
    }
    auto intensityRes = finiteFloatToJson(light.intensity, joinContext(ctx, "intensity"));
    if (!intensityRes) {
        return core::Result<Json>::err(intensityRes.error());
    }
    auto radiusRes = finiteFloatToJson(light.radius, joinContext(ctx, "radius"));
    if (!radiusRes) {
        return core::Result<Json>::err(radiusRes.error());
    }
    auto angularRadiusRes =
        finiteFloatToJson(light.angularRadiusDeg, joinContext(ctx, "angularRadiusDeg"));
    if (!angularRadiusRes) {
        return core::Result<Json>::err(angularRadiusRes.error());
    }
    auto widthRes = finiteFloatToJson(light.width, joinContext(ctx, "width"));
    if (!widthRes) {
        return core::Result<Json>::err(widthRes.error());
    }
    auto heightRes = finiteFloatToJson(light.height, joinContext(ctx, "height"));
    if (!heightRes) {
        return core::Result<Json>::err(heightRes.error());
    }
    auto transformRes = transformToJson(light.transform, joinContext(ctx, "transform"));
    if (!transformRes) {
        return transformRes;
    }

    Json out = Json::object();
    out["id"] = light.id.value;
    out["name"] = sanitizeUtf8(light.name);
    out["type"] = lightTypeToString(light.type);
    out["enabled"] = light.enabled;
    out["color"] = std::move(colorRes).value();
    out["intensity"] = intensityRes.value();
    out["radius"] = radiusRes.value();
    out["angularRadiusDeg"] = angularRadiusRes.value();
    out["width"] = widthRes.value();
    out["height"] = heightRes.value();
    out["doubleSided"] = light.doubleSided;
    out["transform"] = std::move(transformRes).value();
    return core::Result<Json>::ok(std::move(out));
}

// -----------------------------------------------------------------------------
// Deserialization & Validation Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] core::Result<float> parseFiniteFloat(const Json& value, std::string_view context) {
    if (!value.is_number()) {
        return core::Result<float>::err(std::string(context) + ": expected a finite number");
    }
    const double asDouble = value.get<double>();
    const float asFloat = static_cast<float>(asDouble);
    // Check finiteness after narrowing to float to catch double->float overflow to Inf.
    if (!std::isfinite(asDouble) || !std::isfinite(asFloat)) {
        return core::Result<float>::err(std::string(context) +
                                        ": number must be finite (NaN/Inf rejected)");
    }
    return core::Result<float>::ok(asFloat);
}

[[nodiscard]] core::Result<glm::vec2> parseVec2(const Json& value, std::string_view context) {
    if (!value.is_array() || value.size() != 2) {
        return core::Result<glm::vec2>::err(std::string(context) +
                                            ": expected a 2-element numeric array");
    }

    glm::vec2 out{0.0f};
    for (size_t i = 0; i < 2; ++i) {
        auto compRes =
            parseFiniteFloat(value.at(i), std::string(context) + "[" + std::to_string(i) + "]");
        if (!compRes) {
            return core::Result<glm::vec2>::err(compRes.error());
        }
        out[static_cast<glm::length_t>(i)] = compRes.value();
    }
    return core::Result<glm::vec2>::ok(out);
}

[[nodiscard]] core::Result<glm::vec3> parseVec3(const Json& value, std::string_view context) {
    if (!value.is_array() || value.size() != 3) {
        return core::Result<glm::vec3>::err(std::string(context) +
                                            ": expected a 3-element numeric array");
    }

    glm::vec3 out{0.0f};
    for (size_t i = 0; i < 3; ++i) {
        auto compRes =
            parseFiniteFloat(value.at(i), std::string(context) + "[" + std::to_string(i) + "]");
        if (!compRes) {
            return core::Result<glm::vec3>::err(compRes.error());
        }
        out[static_cast<glm::length_t>(i)] = compRes.value();
    }
    return core::Result<glm::vec3>::ok(out);
}

[[nodiscard]] core::Result<glm::vec4> parseVec4(const Json& value, std::string_view context) {
    if (!value.is_array() || value.size() != 4) {
        return core::Result<glm::vec4>::err(std::string(context) +
                                            ": expected a 4-element numeric array");
    }

    glm::vec4 out{0.0f};
    for (size_t i = 0; i < 4; ++i) {
        auto compRes =
            parseFiniteFloat(value.at(i), std::string(context) + "[" + std::to_string(i) + "]");
        if (!compRes) {
            return core::Result<glm::vec4>::err(compRes.error());
        }
        out[static_cast<glm::length_t>(i)] = compRes.value();
    }
    return core::Result<glm::vec4>::ok(out);
}

[[nodiscard]] core::Result<std::vector<glm::vec2>> parseVec2Array(const Json& arr,
                                                                  std::string_view context) {
    if (!arr.is_array()) {
        return core::Result<std::vector<glm::vec2>>::err(std::string(context) +
                                                         ": expected a JSON array");
    }
    std::vector<glm::vec2> out;
    if (arr.empty()) {
        return core::Result<std::vector<glm::vec2>>::ok(std::move(out));
    }

    if (arr.at(0).is_number()) {
        if (arr.size() % 2 != 0) {
            return core::Result<std::vector<glm::vec2>>::err(
                std::string(context) + ": flat vec2 array length must be a multiple of 2");
        }
        out.reserve(arr.size() / 2u);
        for (size_t i = 0; i < arr.size(); i += 2u) {
            auto xRes = parseFiniteFloat(arr.at(i + 0u), indexedContext(context, i + 0u));
            if (!xRes) {
                return core::Result<std::vector<glm::vec2>>::err(xRes.error());
            }
            auto yRes = parseFiniteFloat(arr.at(i + 1u), indexedContext(context, i + 1u));
            if (!yRes) {
                return core::Result<std::vector<glm::vec2>>::err(yRes.error());
            }
            out.emplace_back(xRes.value(), yRes.value());
        }
        return core::Result<std::vector<glm::vec2>>::ok(std::move(out));
    }

    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        auto vRes = parseVec2(arr.at(i), indexedContext(context, i));
        if (!vRes) {
            return core::Result<std::vector<glm::vec2>>::err(vRes.error());
        }
        out.push_back(vRes.value());
    }
    return core::Result<std::vector<glm::vec2>>::ok(std::move(out));
}

[[nodiscard]] core::Result<std::vector<glm::vec3>> parseVec3Array(const Json& arr,
                                                                  std::string_view context) {
    if (!arr.is_array()) {
        return core::Result<std::vector<glm::vec3>>::err(std::string(context) +
                                                         ": expected a JSON array");
    }
    std::vector<glm::vec3> out;
    if (arr.empty()) {
        return core::Result<std::vector<glm::vec3>>::ok(std::move(out));
    }

    if (arr.at(0).is_number()) {
        if (arr.size() % 3 != 0) {
            return core::Result<std::vector<glm::vec3>>::err(
                std::string(context) + ": flat vec3 array length must be a multiple of 3");
        }
        out.reserve(arr.size() / 3u);
        for (size_t i = 0; i < arr.size(); i += 3u) {
            auto xRes = parseFiniteFloat(arr.at(i + 0u), indexedContext(context, i + 0u));
            if (!xRes) {
                return core::Result<std::vector<glm::vec3>>::err(xRes.error());
            }
            auto yRes = parseFiniteFloat(arr.at(i + 1u), indexedContext(context, i + 1u));
            if (!yRes) {
                return core::Result<std::vector<glm::vec3>>::err(yRes.error());
            }
            auto zRes = parseFiniteFloat(arr.at(i + 2u), indexedContext(context, i + 2u));
            if (!zRes) {
                return core::Result<std::vector<glm::vec3>>::err(zRes.error());
            }
            out.emplace_back(xRes.value(), yRes.value(), zRes.value());
        }
        return core::Result<std::vector<glm::vec3>>::ok(std::move(out));
    }

    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        auto vRes = parseVec3(arr.at(i), indexedContext(context, i));
        if (!vRes) {
            return core::Result<std::vector<glm::vec3>>::err(vRes.error());
        }
        out.push_back(vRes.value());
    }
    return core::Result<std::vector<glm::vec3>>::ok(std::move(out));
}

[[nodiscard]] core::Result<std::vector<glm::vec4>> parseVec4Array(const Json& arr,
                                                                  std::string_view context) {
    if (!arr.is_array()) {
        return core::Result<std::vector<glm::vec4>>::err(std::string(context) +
                                                         ": expected a JSON array");
    }
    std::vector<glm::vec4> out;
    if (arr.empty()) {
        return core::Result<std::vector<glm::vec4>>::ok(std::move(out));
    }

    if (arr.at(0).is_number()) {
        if (arr.size() % 4 != 0) {
            return core::Result<std::vector<glm::vec4>>::err(
                std::string(context) + ": flat vec4 array length must be a multiple of 4");
        }
        out.reserve(arr.size() / 4u);
        for (size_t i = 0; i < arr.size(); i += 4u) {
            auto xRes = parseFiniteFloat(arr.at(i + 0u), indexedContext(context, i + 0u));
            if (!xRes) {
                return core::Result<std::vector<glm::vec4>>::err(xRes.error());
            }
            auto yRes = parseFiniteFloat(arr.at(i + 1u), indexedContext(context, i + 1u));
            if (!yRes) {
                return core::Result<std::vector<glm::vec4>>::err(yRes.error());
            }
            auto zRes = parseFiniteFloat(arr.at(i + 2u), indexedContext(context, i + 2u));
            if (!zRes) {
                return core::Result<std::vector<glm::vec4>>::err(zRes.error());
            }
            auto wRes = parseFiniteFloat(arr.at(i + 3u), indexedContext(context, i + 3u));
            if (!wRes) {
                return core::Result<std::vector<glm::vec4>>::err(wRes.error());
            }
            out.emplace_back(xRes.value(), yRes.value(), zRes.value(), wRes.value());
        }
        return core::Result<std::vector<glm::vec4>>::ok(std::move(out));
    }

    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        auto vRes = parseVec4(arr.at(i), indexedContext(context, i));
        if (!vRes) {
            return core::Result<std::vector<glm::vec4>>::err(vRes.error());
        }
        out.push_back(vRes.value());
    }
    return core::Result<std::vector<glm::vec4>>::ok(std::move(out));
}

[[nodiscard]] core::Result<uint32_t> parseUInt32(const Json& value, std::string_view context) {
    if (!value.is_number_integer()) {
        return core::Result<uint32_t>::err(std::string(context) +
                                           ": expected a non-negative integer");
    }
    if (value.is_number_unsigned()) {
        const uint64_t raw = value.get<uint64_t>();
        if (raw > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return core::Result<uint32_t>::err(std::string(context) +
                                               ": integer exceeds uint32 range");
        }
        return core::Result<uint32_t>::ok(static_cast<uint32_t>(raw));
    }
    const int64_t raw = value.get<int64_t>();
    if (raw < 0 || raw > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return core::Result<uint32_t>::err(std::string(context) + ": integer out of uint32 range");
    }
    return core::Result<uint32_t>::ok(static_cast<uint32_t>(raw));
}

[[nodiscard]] core::Result<int32_t> parseInt32(const Json& value, std::string_view context) {
    if (!value.is_number_integer()) {
        return core::Result<int32_t>::err(std::string(context) + ": expected an integer");
    }
    if (value.is_number_unsigned()) {
        const uint64_t raw = value.get<uint64_t>();
        if (raw > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return core::Result<int32_t>::err(std::string(context) +
                                              ": integer exceeds int32 range");
        }
        return core::Result<int32_t>::ok(static_cast<int32_t>(raw));
    }
    const int64_t raw = value.get<int64_t>();
    if (raw < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        raw > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return core::Result<int32_t>::err(std::string(context) + ": integer out of int32 range");
    }
    return core::Result<int32_t>::ok(static_cast<int32_t>(raw));
}

[[nodiscard]] core::Result<uint64_t> parseUInt64(const Json& value, std::string_view context) {
    if (!value.is_number_integer()) {
        return core::Result<uint64_t>::err(std::string(context) +
                                           ": expected a non-negative integer");
    }
    if (value.is_number_unsigned()) {
        return core::Result<uint64_t>::ok(value.get<uint64_t>());
    }
    const int64_t raw = value.get<int64_t>();
    if (raw < 0) {
        return core::Result<uint64_t>::err(std::string(context) + ": integer must be non-negative");
    }
    return core::Result<uint64_t>::ok(static_cast<uint64_t>(raw));
}

[[nodiscard]] core::Result<uint64_t> parseEntityId(const Json& value, std::string_view context) {
    auto idRes = parseUInt64(value, context);
    if (!idRes) {
        return idRes;
    }
    if (idRes.value() == std::numeric_limits<uint64_t>::max()) {
        return core::Result<uint64_t>::err(std::string(context) +
                                           ": entity ID cannot be UINT64_MAX (reserved sentinel)");
    }
    return idRes;
}

[[nodiscard]] core::Result<bool> parseBool(const Json& value, std::string_view context) {
    if (!value.is_boolean()) {
        return core::Result<bool>::err(std::string(context) + ": expected a boolean");
    }
    return core::Result<bool>::ok(value.get<bool>());
}

[[nodiscard]] core::Result<std::string> parseString(const Json& value, std::string_view context) {
    if (!value.is_string()) {
        return core::Result<std::string>::err(std::string(context) + ": expected a string");
    }
    return core::Result<std::string>::ok(sanitizeUtf8(value.get<std::string>()));
}

[[nodiscard]] core::Result<void> readOptionalFloat(const Json& obj, const char* key, float& out,
                                                   std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseFiniteFloat(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = res.value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalVec3(const Json& obj, const char* key, glm::vec3& out,
                                                  std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseVec3(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = res.value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalUInt32(const Json& obj, const char* key, uint32_t& out,
                                                    std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseUInt32(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = res.value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalInt32(const Json& obj, const char* key, int32_t& out,
                                                   std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseInt32(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = res.value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalBool(const Json& obj, const char* key, bool& out,
                                                  std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseBool(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = res.value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalString(const Json& obj, const char* key,
                                                    std::string& out, std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseString(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = std::move(res).value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalTextureId(const Json& obj, const char* key,
                                                       core::TextureId& out,
                                                       std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseEntityId(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = core::TextureId{res.value()};
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> validateVersionField(const Json& versionNode,
                                                      std::string_view fieldName) {
    if (!versionNode.is_number_integer()) {
        return core::Result<void>::err("Field '" + std::string(fieldName) + "' must be an integer");
    }

    if (versionNode.is_number_unsigned()) {
        const uint64_t version = versionNode.get<uint64_t>();
        if (version != static_cast<uint64_t>(kSceneSchemaVersion)) {
            return core::Result<void>::err("Unsupported " + std::string(fieldName) + " " +
                                           std::to_string(version) + " (supported version is " +
                                           std::to_string(kSceneSchemaVersion) + ")");
        }
        return core::Result<void>::ok();
    }

    const int64_t version = versionNode.get<int64_t>();
    if (version != static_cast<int64_t>(kSceneSchemaVersion)) {
        return core::Result<void>::err("Unsupported " + std::string(fieldName) + " " +
                                       std::to_string(version) + " (supported version is " +
                                       std::to_string(kSceneSchemaVersion) + ")");
    }
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> validateSchemaVersion(const Json& root) {
    if (!root.contains("schemaVersion")) {
        return core::Result<void>::err("Missing required field 'schemaVersion'");
    }
    if (auto res = validateVersionField(root.at("schemaVersion"), "schemaVersion"); !res) {
        return res;
    }
    if (root.contains("version")) {
        if (auto res = validateVersionField(root.at("version"), "version"); !res) {
            return res;
        }
    }
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<core::Transform> parseTransform(const Json& obj,
                                                           std::string_view context) {
    if (!obj.is_object()) {
        return core::Result<core::Transform>::err(std::string(context) +
                                                  ": expected a JSON object");
    }

    core::Transform transform{};
    if (auto res = readOptionalVec3(obj, "position", transform.position, context); !res) {
        return core::Result<core::Transform>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "rotationDeg", transform.rotationDeg, context); !res) {
        return core::Result<core::Transform>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "scale", transform.scale, context); !res) {
        return core::Result<core::Transform>::err(res.error());
    }

    // Sanitize scale away from zero so singular transforms cannot poison matrix inversions.
    transform.scale = transform.safeScale();
    return core::Result<core::Transform>::ok(transform);
}

[[nodiscard]] core::Result<void>
parseWhittedSettings(const Json& obj, scene::WhittedSettings& whitted, std::string_view ctx) {
    if (auto res = readOptionalUInt32(obj, "samplesPerPixel", whitted.samplesPerPixel, ctx); !res) {
        return res;
    }
    if (auto res = readOptionalUInt32(obj, "maxDepth", whitted.maxDepth, ctx); !res) {
        return res;
    }
    if (obj.contains("samplePattern")) {
        const std::string fieldCtx = joinContext(ctx, "samplePattern");
        auto strRes = parseString(obj.at("samplePattern"), fieldCtx);
        if (!strRes) {
            return core::Result<void>::err(strRes.error());
        }
        auto patternRes = samplePatternFromString(strRes.value(), fieldCtx);
        if (!patternRes) {
            return core::Result<void>::err(patternRes.error());
        }
        whitted.samplePattern = patternRes.value();
    }
    if (obj.contains("reconstructionFilter")) {
        const std::string fieldCtx = joinContext(ctx, "reconstructionFilter");
        auto strRes = parseString(obj.at("reconstructionFilter"), fieldCtx);
        if (!strRes) {
            return core::Result<void>::err(strRes.error());
        }
        auto filterRes = reconstructionFilterFromString(strRes.value(), fieldCtx);
        if (!filterRes) {
            return core::Result<void>::err(filterRes.error());
        }
        whitted.reconstructionFilter = filterRes.value();
    }
    if (auto res = readOptionalFloat(obj, "filterRadius", whitted.filterRadius, ctx); !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "adaptiveSampling", whitted.adaptiveSampling, ctx); !res) {
        return res;
    }
    if (auto res = readOptionalUInt32(obj, "minAdaptiveSamples", whitted.minAdaptiveSamples, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalFloat(obj, "adaptiveThreshold", whitted.adaptiveThreshold, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "showSampleHeatmap", whitted.showSampleHeatmap, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalFloat(obj, "ambientStrength", whitted.ambientStrength, ctx); !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableShadows", whitted.enableShadows, ctx); !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableReflections", whitted.enableReflections, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableRefractions", whitted.enableRefractions, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableSoftShadows", whitted.enableSoftShadows, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableGlossyReflRefr", whitted.enableGlossyReflRefr, ctx);
        !res) {
        return res;
    }
    if (auto res =
            readOptionalBool(obj, "enableAmbientOcclusion", whitted.enableAmbientOcclusion, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalFloat(obj, "aoRadius", whitted.aoRadius, ctx); !res) {
        return res;
    }
    whitted.aoRadius = std::clamp(whitted.aoRadius, 0.05f, 50.0f);
    if (auto res = readOptionalFloat(obj, "aoStrength", whitted.aoStrength, ctx); !res) {
        return res;
    }
    whitted.aoStrength = std::clamp(whitted.aoStrength, 0.0f, 1.0f);
    if (auto res = readOptionalUInt32(obj, "aoSamples", whitted.aoSamples, ctx); !res) {
        return res;
    }
    whitted.aoSamples = std::clamp(whitted.aoSamples, 1u, 16u);
    if (auto res = readOptionalBool(obj, "enableVolumetricFog", whitted.enableVolumetricFog, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalFloat(obj, "fogAnisotropy", whitted.fogAnisotropy, ctx); !res) {
        return res;
    }
    whitted.fogAnisotropy = std::clamp(whitted.fogAnisotropy, -0.9f, 0.9f);
    if (auto res = readOptionalFloat(obj, "fogScatterStrength", whitted.fogScatterStrength, ctx);
        !res) {
        return res;
    }
    whitted.fogScatterStrength = std::clamp(whitted.fogScatterStrength, 0.0f, 10.0f);
    if (auto res = readOptionalUInt32(obj, "fogSteps", whitted.fogSteps, ctx); !res) {
        return res;
    }
    whitted.fogSteps = std::clamp(whitted.fogSteps, 4u, 128u);
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> parsePathTracerSettings(const Json& obj,
                                                         scene::PathTracerSettings& pathTracer,
                                                         std::string_view ctx, bool isNested) {
    if (auto res = readOptionalUInt32(obj, "samplesPerPixel", pathTracer.samplesPerPixel, ctx);
        !res) {
        return res;
    }
    if (obj.contains("samplePattern")) {
        const std::string fieldCtx = joinContext(ctx, "samplePattern");
        auto strRes = parseString(obj.at("samplePattern"), fieldCtx);
        if (!strRes) {
            return core::Result<void>::err(strRes.error());
        }
        auto patternRes = samplePatternFromString(strRes.value(), fieldCtx);
        if (!patternRes) {
            return core::Result<void>::err(patternRes.error());
        }
        pathTracer.samplePattern = patternRes.value();
    }
    if (auto res = readOptionalUInt32(obj, "pathTracerBounces", pathTracer.maxBounces, ctx); !res) {
        return res;
    }
    if (isNested) {
        if (auto res = readOptionalUInt32(obj, "maxBounces", pathTracer.maxBounces, ctx); !res) {
            return res;
        }
    }
    if (auto res =
            readOptionalUInt32(obj, "russianRouletteDepth", pathTracer.russianRouletteDepth, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalFloat(obj, "fireflyClamp", pathTracer.fireflyClamp, ctx); !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableShadows", pathTracer.enableShadows, ctx); !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableReflections", pathTracer.enableReflections, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableRefractions", pathTracer.enableRefractions, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableNextEventEstimation",
                                    pathTracer.enableNextEventEstimation, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableHdriImportanceSampling",
                                    pathTracer.enableHdriImportanceSampling, ctx);
        !res) {
        return res;
    }
    if (auto res = readOptionalBool(obj, "enableDenoise", pathTracer.enableDenoise, ctx); !res) {
        return res;
    }
    if (obj.contains("denoiserBackend")) {
        const Json& val = obj.at("denoiserBackend");
        if (!val.is_string()) {
            return core::Result<void>::err(joinContext(ctx, "denoiserBackend") +
                                           ": expected string");
        }
        auto parsed =
            denoiserBackendFromString(val.get<std::string>(), joinContext(ctx, "denoiserBackend"));
        if (!parsed) {
            return core::Result<void>::err(parsed.error());
        }
        pathTracer.denoiserBackend = parsed.value();
    }
    if (auto res = readOptionalFloat(obj, "denoiseStrength", pathTracer.denoiseStrength, ctx);
        !res) {
        return res;
    }
    pathTracer.denoiseStrength = std::clamp(pathTracer.denoiseStrength, 0.25f, 3.0f);
    if (auto res = readOptionalUInt32(obj, "denoisePasses", pathTracer.denoisePasses, ctx); !res) {
        return res;
    }
    pathTracer.denoisePasses = std::clamp(pathTracer.denoisePasses, 1u, 5u);
    if (isNested) {
        if (auto res =
                readOptionalBool(obj, "enableVolumetricFog", pathTracer.enableVolumetricFog, ctx);
            !res) {
            return res;
        }
        if (auto res =
                readOptionalVec3(obj, "volumeScatterAlbedo", pathTracer.volumeScatterAlbedo, ctx);
            !res) {
            return res;
        }
        pathTracer.volumeScatterAlbedo =
            glm::clamp(pathTracer.volumeScatterAlbedo, glm::vec3{0.0f}, glm::vec3{0.99f});
        if (auto res = readOptionalFloat(obj, "volumeAnisotropy", pathTracer.volumeAnisotropy, ctx);
            !res) {
            return res;
        }
        pathTracer.volumeAnisotropy = std::clamp(pathTracer.volumeAnisotropy, -0.9f, 0.9f);
        if (auto res =
                readOptionalFloat(obj, "volumeHeightFalloff", pathTracer.volumeHeightFalloff, ctx);
            !res) {
            return res;
        }
        pathTracer.volumeHeightFalloff = std::clamp(pathTracer.volumeHeightFalloff, 0.0f, 5.0f);
        if (auto res = readOptionalFloat(obj, "volumeBaseHeight", pathTracer.volumeBaseHeight, ctx);
            !res) {
            return res;
        }
        pathTracer.volumeBaseHeight = std::clamp(pathTracer.volumeBaseHeight, -1000.0f, 1000.0f);
        if (auto res =
                readOptionalFloat(obj, "volumeNoiseStrength", pathTracer.volumeNoiseStrength, ctx);
            !res) {
            return res;
        }
        pathTracer.volumeNoiseStrength = std::clamp(pathTracer.volumeNoiseStrength, 0.0f, 1.0f);
        if (auto res = readOptionalFloat(obj, "volumeNoiseScale", pathTracer.volumeNoiseScale, ctx);
            !res) {
            return res;
        }
        pathTracer.volumeNoiseScale = std::clamp(pathTracer.volumeNoiseScale, 0.01f, 50.0f);
        if (auto res =
                readOptionalUInt32(obj, "maxVolumeBounces", pathTracer.maxVolumeBounces, ctx);
            !res) {
            return res;
        }
        pathTracer.maxVolumeBounces = std::clamp(pathTracer.maxVolumeBounces, 1u, 16u);
        if (auto res = readOptionalBool(obj, "enableCaustics", pathTracer.enableCaustics, ctx);
            !res) {
            return res;
        }
        if (auto res =
                readOptionalUInt32(obj, "causticPhotonCount", pathTracer.causticPhotonCount, ctx);
            !res) {
            return res;
        }
        pathTracer.causticPhotonCount = std::clamp(pathTracer.causticPhotonCount, 1000u, 2000000u);
        if (auto res =
                readOptionalFloat(obj, "causticGatherRadius", pathTracer.causticGatherRadius, ctx);
            !res) {
            return res;
        }
        pathTracer.causticGatherRadius = std::clamp(pathTracer.causticGatherRadius, 0.005f, 2.0f);
        if (auto res = readOptionalFloat(obj, "causticIntensity", pathTracer.causticIntensity, ctx);
            !res) {
            return res;
        }
        pathTracer.causticIntensity = std::clamp(pathTracer.causticIntensity, 0.0f, 5.0f);
        if (auto res = readOptionalBool(obj, "enableRestirDi", pathTracer.enableRestirDi, ctx);
            !res) {
            return res;
        }
        if (auto res =
                readOptionalUInt32(obj, "restirCandidates", pathTracer.restirCandidates, ctx);
            !res) {
            return res;
        }
        pathTracer.restirCandidates = std::clamp(pathTracer.restirCandidates, 4u, 64u);
        if (auto res =
                readOptionalUInt32(obj, "restirSpatialPasses", pathTracer.restirSpatialPasses, ctx);
            !res) {
            return res;
        }
        pathTracer.restirSpatialPasses = std::clamp(pathTracer.restirSpatialPasses, 0u, 3u);
        if (auto res =
                readOptionalBool(obj, "enablePathGuiding", pathTracer.enablePathGuiding, ctx);
            !res) {
            return res;
        }
        if (auto res =
                readOptionalFloat(obj, "guidingProbability", pathTracer.guidingProbability, ctx);
            !res) {
            return res;
        }
        pathTracer.guidingProbability = std::clamp(pathTracer.guidingProbability, 0.1f, 0.85f);
        if (auto res =
                readOptionalUInt32(obj, "guidingTrainingSpp", pathTracer.guidingTrainingSpp, ctx);
            !res) {
            return res;
        }
        pathTracer.guidingTrainingSpp = std::clamp(pathTracer.guidingTrainingSpp, 1u, 16u);
    }
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<scene::RenderSettings> parseRenderSettings(const Json& obj) {
    constexpr std::string_view kCtx = "renderSettings";
    if (!obj.is_object()) {
        return core::Result<scene::RenderSettings>::err("renderSettings: expected a JSON object");
    }

    scene::RenderSettings settings{};

    // Shared output, lens DoF, environment, distance fog, tone mapping & CPU thread cap.
    if (auto res = readOptionalUInt32(obj, "width", settings.width, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "height", settings.height, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "backgroundColor", settings.backgroundColor, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableDof", settings.enableDof, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "aperture", settings.aperture, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "focusDistance", settings.focusDistance, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "useSkyGradient", settings.useSkyGradient, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res =
            readOptionalTextureId(obj, "environmentTextureId", settings.environmentTextureId, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res =
            readOptionalFloat(obj, "environmentIntensity", settings.environmentIntensity, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res =
            readOptionalFloat(obj, "environmentRotationDeg", settings.environmentRotationDeg, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableFog", settings.enableFog, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "fogDensity", settings.fogDensity, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "fogColor", settings.fogColor, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "exposure", settings.exposure, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "acesToneMap", settings.acesToneMap, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "threadCount", settings.threadCount, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    settings.threadCount = std::min(settings.threadCount, kMaxRenderThreadCount);

    // Backward-compatible legacy flat v1-v4 fallback (shared legacy keys apply to both engines).
    if (auto res = parseWhittedSettings(obj, settings.whitted, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = parsePathTracerSettings(obj, settings.pathTracer, kCtx, false); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }

    // Modular nested engine objects override any legacy top-level fallback.
    if (obj.contains("whitted")) {
        const Json& whittedObj = obj.at("whitted");
        if (!whittedObj.is_object()) {
            return core::Result<scene::RenderSettings>::err(
                "renderSettings.whitted: expected a JSON object");
        }
        if (auto res = parseWhittedSettings(whittedObj, settings.whitted, "renderSettings.whitted");
            !res) {
            return core::Result<scene::RenderSettings>::err(res.error());
        }
    }
    if (obj.contains("pathTracer")) {
        const Json& ptObj = obj.at("pathTracer");
        if (!ptObj.is_object()) {
            return core::Result<scene::RenderSettings>::err(
                "renderSettings.pathTracer: expected a JSON object");
        }
        if (auto res = parsePathTracerSettings(ptObj, settings.pathTracer,
                                               "renderSettings.pathTracer", true);
            !res) {
            return core::Result<scene::RenderSettings>::err(res.error());
        }
    }

    return core::Result<scene::RenderSettings>::ok(settings);
}

[[nodiscard]] core::Result<scene::Camera> parseCamera(const Json& obj) {
    constexpr std::string_view kCtx = "renderCamera";
    if (!obj.is_object()) {
        return core::Result<scene::Camera>::err("renderCamera: expected a JSON object");
    }

    scene::Camera camera{};
    if (obj.contains("projection")) {
        auto strRes = parseString(obj.at("projection"), "renderCamera.projection");
        if (!strRes) {
            return core::Result<scene::Camera>::err(strRes.error());
        }
        auto projRes = projectionFromString(strRes.value(), "renderCamera.projection");
        if (!projRes) {
            return core::Result<scene::Camera>::err(projRes.error());
        }
        camera.projection = projRes.value();
    }

    if (auto res = readOptionalVec3(obj, "position", camera.position, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "target", camera.target, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "up", camera.up, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "fovYDeg", camera.fovYDeg, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "nearPlane", camera.nearPlane, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "farPlane", camera.farPlane, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "orthoHalfHeight", camera.orthoHalfHeight, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "orthoNear", camera.orthoNear, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "orthoFar", camera.orthoFar, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    return core::Result<scene::Camera>::ok(camera);
}

[[nodiscard]] core::Result<scene::Material> parseMaterial(const Json& obj, size_t index) {
    const std::string ctx = indexedContext("materials", index);
    if (!obj.is_object()) {
        return core::Result<scene::Material>::err(ctx + ": expected a JSON object");
    }

    scene::Material material{};
    if (obj.contains("id")) {
        auto idRes = parseEntityId(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<scene::Material>::err(idRes.error());
        }
        material.id = core::MaterialId{idRes.value()};
    }
    if (auto res = readOptionalString(obj, "name", material.name, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "albedo", material.albedo, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "specular", material.specular, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "shininess", material.shininess, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "reflectivity", material.reflectivity, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "transmission", material.transmission, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "ior", material.ior, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "emission", material.emission, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "emissiveStrength", material.emissiveStrength, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "metallic", material.metallic, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "roughness", material.roughness, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "anisotropy", material.anisotropy, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res =
            readOptionalFloat(obj, "anisotropyRotationDeg", material.anisotropyRotationDeg, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "clearcoat", material.clearcoat, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "clearcoatRoughness", material.clearcoatRoughness, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res =
            readOptionalVec3(obj, "volumeAttenuationColor", material.volumeAttenuationColor, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "volumeAttenuationDistance",
                                     material.volumeAttenuationDistance, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (obj.contains("alphaMode")) {
        const std::string fieldCtx = joinContext(ctx, "alphaMode");
        auto strRes = parseString(obj.at("alphaMode"), fieldCtx);
        if (!strRes) {
            return core::Result<scene::Material>::err(strRes.error());
        }
        auto modeRes = alphaModeFromString(strRes.value(), fieldCtx);
        if (!modeRes) {
            return core::Result<scene::Material>::err(modeRes.error());
        }
        material.alphaMode = modeRes.value();
    }
    if (auto res = readOptionalFloat(obj, "alphaCutoff", material.alphaCutoff, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.alphaCutoff = std::clamp(material.alphaCutoff, 0.0f, 1.0f);
    if (auto res = readOptionalFloat(obj, "opacity", material.opacity, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.opacity = std::clamp(material.opacity, 0.0f, 1.0f);
    if (auto res = readOptionalVec3(obj, "sheenColor", material.sheenColor, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.sheenColor = glm::clamp(material.sheenColor, glm::vec3{0.0f}, glm::vec3{1.0f});
    if (auto res = readOptionalFloat(obj, "sheenRoughness", material.sheenRoughness, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.sheenRoughness = std::clamp(material.sheenRoughness, 0.01f, 1.0f);
    if (auto res = readOptionalFloat(obj, "iridescence", material.iridescence, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.iridescence = std::clamp(material.iridescence, 0.0f, 1.0f);
    if (auto res = readOptionalFloat(obj, "iridescenceIor", material.iridescenceIor, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.iridescenceIor = std::clamp(material.iridescenceIor, 1.0f, 3.0f);
    if (auto res = readOptionalFloat(obj, "iridescenceThicknessMin",
                                     material.iridescenceThicknessMin, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.iridescenceThicknessMin = std::clamp(material.iridescenceThicknessMin, 0.0f, 2000.0f);
    if (auto res = readOptionalFloat(obj, "iridescenceThicknessMax",
                                     material.iridescenceThicknessMax, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.iridescenceThicknessMax = std::clamp(material.iridescenceThicknessMax, 0.0f, 2000.0f);
    if (auto res = readOptionalFloat(obj, "dispersion", material.dispersion, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.dispersion = std::clamp(material.dispersion, 0.0f, 5.0f);
    if (auto res = readOptionalInt32(obj, "mediumPriority", material.mediumPriority, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.mediumPriority = std::clamp(material.mediumPriority, -100, 100);
    if (auto res = readOptionalFloat(obj, "subsurfaceWeight", material.subsurfaceWeight, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.subsurfaceWeight = std::clamp(material.subsurfaceWeight, 0.0f, 1.0f);
    if (auto res = readOptionalVec3(obj, "subsurfaceRadius", material.subsurfaceRadius, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.subsurfaceRadius =
        glm::clamp(material.subsurfaceRadius, glm::vec3{0.001f}, glm::vec3{100.0f});
    if (auto res =
            readOptionalFloat(obj, "subsurfaceAnisotropy", material.subsurfaceAnisotropy, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    material.subsurfaceAnisotropy = std::clamp(material.subsurfaceAnisotropy, -0.9f, 0.9f);
    if (auto res = readOptionalTextureId(obj, "albedoTextureId", material.albedoTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalTextureId(obj, "normalTextureId", material.normalTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalTextureId(obj, "metallicRoughnessTextureId",
                                         material.metallicRoughnessTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalTextureId(obj, "emissiveTextureId", material.emissiveTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res =
            readOptionalTextureId(obj, "sheenColorTextureId", material.sheenColorTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalTextureId(obj, "sheenRoughnessTextureId",
                                         material.sheenRoughnessTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res =
            readOptionalTextureId(obj, "iridescenceTextureId", material.iridescenceTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalTextureId(obj, "iridescenceThicknessTextureId",
                                         material.iridescenceThicknessTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "normalStrength", material.normalStrength, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    return core::Result<scene::Material>::ok(std::move(material));
}

struct TextureCacheKey {
    std::string pathKey;
    scene::TextureColorSpace colorSpace = scene::TextureColorSpace::Srgb;

    [[nodiscard]] bool operator==(const TextureCacheKey&) const noexcept = default;
};

struct TextureCacheKeyHash {
    [[nodiscard]] size_t operator()(const TextureCacheKey& k) const noexcept {
        const size_t h1 = std::hash<std::string>{}(k.pathKey);
        const size_t h2 = std::hash<int>{}(static_cast<int>(k.colorSpace));
        return static_cast<size_t>(h1 ^ (h2 + 0x9e3779b9u + (h1 << 6u) + (h1 >> 2u)));
    }
};

using TextureFileCache =
    std::unordered_map<TextureCacheKey, std::shared_ptr<const scene::Texture>, TextureCacheKeyHash>;

struct CachedMeshFile {
    bool attemptedBulkLoad = false;
    std::unordered_map<uint32_t, std::shared_ptr<const scene::TriangleMesh>> submeshes;
};

using MeshFileCache = std::unordered_map<std::string, CachedMeshFile>;
using MeshSubmeshCountMap = std::unordered_map<std::string, std::unordered_set<uint32_t>>;

[[nodiscard]] core::Result<std::optional<scene::Texture>>
tryDecodeEmbeddedTexture(const Json& obj, std::string_view ctx, core::TextureId parsedId,
                         const std::string& parsedName, scene::TextureColorSpace colorSpace) {
    if (obj.contains("embeddedBytesBase64")) {
        if (obj.contains("embeddedMimeType")) {
            auto mimeRes =
                parseString(obj.at("embeddedMimeType"), joinContext(ctx, "embeddedMimeType"));
            if (!mimeRes) {
                return core::Result<std::optional<scene::Texture>>::err(mimeRes.error());
            }
        }
        auto b64Res =
            parseString(obj.at("embeddedBytesBase64"), joinContext(ctx, "embeddedBytesBase64"));
        if (!b64Res) {
            return core::Result<std::optional<scene::Texture>>::err(b64Res.error());
        }
        auto bytesRes = decodeBase64(b64Res.value(), kMaxEmbeddedTextureBytes,
                                     joinContext(ctx, "embeddedBytesBase64"));
        if (!bytesRes) {
            return core::Result<std::optional<scene::Texture>>::err(bytesRes.error());
        }
        auto texRes = loadTextureFromMemory(bytesRes.value(), colorSpace, parsedName);
        if (!texRes) {
            return core::Result<std::optional<scene::Texture>>::err(std::string(ctx) + ": " +
                                                                    texRes.error());
        }
        scene::Texture texture = std::move(texRes).value();
        texture.id = parsedId;
        if (!parsedName.empty()) {
            texture.name = parsedName;
        }
        texture.sourcePath.clear();
        return core::Result<std::optional<scene::Texture>>::ok(std::move(texture));
    }

    if (obj.contains("embeddedHdrFloatBase64")) {
        if (colorSpace != scene::TextureColorSpace::HdrFloat) {
            return core::Result<std::optional<scene::Texture>>::err(
                std::string(ctx) + ": embeddedHdrFloatBase64 requires colorSpace 'hdr_float'");
        }
        if (!obj.contains("width") || !obj.contains("height")) {
            return core::Result<std::optional<scene::Texture>>::err(
                std::string(ctx) + ": embeddedHdrFloatBase64 requires 'width' and 'height'");
        }
        auto widthRes = parseUInt32(obj.at("width"), joinContext(ctx, "width"));
        if (!widthRes) {
            return core::Result<std::optional<scene::Texture>>::err(widthRes.error());
        }
        auto heightRes = parseUInt32(obj.at("height"), joinContext(ctx, "height"));
        if (!heightRes) {
            return core::Result<std::optional<scene::Texture>>::err(heightRes.error());
        }
        auto b64Res = parseString(obj.at("embeddedHdrFloatBase64"),
                                  joinContext(ctx, "embeddedHdrFloatBase64"));
        if (!b64Res) {
            return core::Result<std::optional<scene::Texture>>::err(b64Res.error());
        }
        auto bytesRes = decodeBase64(b64Res.value(), kMaxEmbeddedTextureBytes,
                                     joinContext(ctx, "embeddedHdrFloatBase64"));
        if (!bytesRes) {
            return core::Result<std::optional<scene::Texture>>::err(bytesRes.error());
        }
        auto floatsRes =
            decodeHdrFloatFromBytes(bytesRes.value(), widthRes.value(), heightRes.value(), ctx);
        if (!floatsRes) {
            return core::Result<std::optional<scene::Texture>>::err(floatsRes.error());
        }

        scene::Texture texture{};
        texture.id = parsedId;
        texture.name = parsedName.empty() ? std::string("Texture") : parsedName;
        texture.sourcePath.clear();
        texture.colorSpace = scene::TextureColorSpace::HdrFloat;
        texture.width = widthRes.value();
        texture.height = heightRes.value();
        texture.rgbFloat = std::move(floatsRes).value();
        return core::Result<std::optional<scene::Texture>>::ok(std::move(texture));
    }

    if (obj.contains("embeddedRgba8Base64")) {
        if (colorSpace == scene::TextureColorSpace::HdrFloat) {
            return core::Result<std::optional<scene::Texture>>::err(
                std::string(ctx) + ": embeddedRgba8Base64 cannot use colorSpace 'hdr_float'");
        }
        if (!obj.contains("width") || !obj.contains("height")) {
            return core::Result<std::optional<scene::Texture>>::err(
                std::string(ctx) + ": embeddedRgba8Base64 requires 'width' and 'height'");
        }
        auto widthRes = parseUInt32(obj.at("width"), joinContext(ctx, "width"));
        if (!widthRes) {
            return core::Result<std::optional<scene::Texture>>::err(widthRes.error());
        }
        auto heightRes = parseUInt32(obj.at("height"), joinContext(ctx, "height"));
        if (!heightRes) {
            return core::Result<std::optional<scene::Texture>>::err(heightRes.error());
        }
        const uint32_t width = widthRes.value();
        const uint32_t height = heightRes.value();
        if (width == 0u || height == 0u || width > kMaxImageDimension ||
            height > kMaxImageDimension) {
            return core::Result<std::optional<scene::Texture>>::err(
                std::string(ctx) + ": embeddedRgba8Base64 dimensions out of safe bounds");
        }
        const uint64_t pixelCount = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
        const uint64_t expectedBytes = pixelCount * static_cast<uint64_t>(kRgbaChannels);
        if (pixelCount > kMaxDecodedTexturePixels || expectedBytes > kMaxEmbeddedTextureBytes) {
            return core::Result<std::optional<scene::Texture>>::err(
                std::string(ctx) + ": embeddedRgba8Base64 exceeds safe payload limit");
        }
        auto b64Res =
            parseString(obj.at("embeddedRgba8Base64"), joinContext(ctx, "embeddedRgba8Base64"));
        if (!b64Res) {
            return core::Result<std::optional<scene::Texture>>::err(b64Res.error());
        }
        auto bytesRes = decodeBase64(b64Res.value(), kMaxEmbeddedTextureBytes,
                                     joinContext(ctx, "embeddedRgba8Base64"));
        if (!bytesRes) {
            return core::Result<std::optional<scene::Texture>>::err(bytesRes.error());
        }
        if (bytesRes.value().size() != static_cast<size_t>(expectedBytes)) {
            return core::Result<std::optional<scene::Texture>>::err(
                std::string(ctx) + ": embeddedRgba8Base64 byte length does not match dimensions");
        }

        scene::Texture texture{};
        texture.id = parsedId;
        texture.name = parsedName.empty() ? std::string("Texture") : parsedName;
        texture.sourcePath.clear();
        texture.colorSpace = colorSpace;
        texture.width = width;
        texture.height = height;
        texture.rgba8 = std::move(bytesRes).value();
        return core::Result<std::optional<scene::Texture>>::ok(std::move(texture));
    }

    return core::Result<std::optional<scene::Texture>>::ok(std::nullopt);
}

[[nodiscard]] core::Result<std::optional<scene::Texture>>
parseTexture(const Json& obj, size_t index, const std::filesystem::path& baseDir,
             TextureFileCache& texCache, std::optional<uint64_t>& outDeclaredId) {
    outDeclaredId.reset();
    const std::string ctx = indexedContext("textures", index);
    if (!obj.is_object()) {
        return core::Result<std::optional<scene::Texture>>::err(ctx + ": expected a JSON object");
    }

    core::TextureId parsedId{};
    if (obj.contains("id")) {
        auto idRes = parseEntityId(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<std::optional<scene::Texture>>::err(idRes.error());
        }
        parsedId = core::TextureId{idRes.value()};
        if (parsedId.valid()) {
            outDeclaredId = parsedId.value;
        }
    }

    std::string parsedName;
    if (auto res = readOptionalString(obj, "name", parsedName, ctx); !res) {
        return core::Result<std::optional<scene::Texture>>::err(res.error());
    }

    std::string sourcePath;
    if (auto res = readOptionalString(obj, "sourcePath", sourcePath, ctx); !res) {
        return core::Result<std::optional<scene::Texture>>::err(res.error());
    }
    if (sourcePath.find('\0') != std::string::npos) {
        return core::Result<std::optional<scene::Texture>>::err(joinContext(ctx, "sourcePath") +
                                                                ": path cannot contain NUL bytes");
    }

    scene::TextureColorSpace colorSpace = scene::TextureColorSpace::Srgb;
    if (obj.contains("colorSpace")) {
        auto strRes = parseString(obj.at("colorSpace"), joinContext(ctx, "colorSpace"));
        if (!strRes) {
            return core::Result<std::optional<scene::Texture>>::err(strRes.error());
        }
        auto csRes = textureColorSpaceFromString(strRes.value(), joinContext(ctx, "colorSpace"));
        if (!csRes) {
            return core::Result<std::optional<scene::Texture>>::err(csRes.error());
        }
        colorSpace = csRes.value();
    }

    // Embedded / procedural textures without a disk sourcePath: decode embedded payload if present,
    // or skip legacy payload-less entries gracefully (references are scrubbed below).
    if (sourcePath.empty()) {
        return tryDecodeEmbeddedTexture(obj, ctx, parsedId, parsedName, colorSpace);
    }

    const ResolvedAssetPath resolved = resolveSceneAssetPath(sourcePath, baseDir);
    std::error_code ec;
    const bool fileExists = std::filesystem::exists(resolved.diskPath, ec);
    if (!fileExists && !ec) {
        auto fallbackRes = tryDecodeEmbeddedTexture(obj, ctx, parsedId, parsedName, colorSpace);
        if (!fallbackRes) {
            return fallbackRes;
        }
        if (fallbackRes.value().has_value()) {
            return fallbackRes;
        }
        core::logWarn("scene_json", ctx + ": external texture file not found, skipping: '" +
                                        pathToUtf8Safe(resolved.diskPath) + "'");
        return core::Result<std::optional<scene::Texture>>::ok(std::nullopt);
    }

    const TextureCacheKey cacheKey{makePathCacheKey(resolved.diskPath), colorSpace};
    std::shared_ptr<const scene::Texture> loadedTex;
    if (const auto it = texCache.find(cacheKey); it != texCache.end()) {
        loadedTex = it->second;
    } else {
        auto texRes = loadTextureFromFile(resolved.diskPath, colorSpace);
        if (!texRes) {
            return core::Result<std::optional<scene::Texture>>::err(ctx + ": " + texRes.error());
        }
        loadedTex = std::make_shared<const scene::Texture>(std::move(texRes).value());
        texCache.emplace(cacheKey, loadedTex);
    }

    scene::Texture texture = *loadedTex;
    texture.id = parsedId;
    if (!parsedName.empty()) {
        texture.name = std::move(parsedName);
    }
    texture.sourcePath = resolved.storedSourcePath;
    return core::Result<std::optional<scene::Texture>>::ok(std::move(texture));
}

[[nodiscard]] core::Result<std::optional<scene::TriangleMesh>>
parseMesh(const Json& obj, size_t index, const std::filesystem::path& baseDir,
          MeshFileCache& meshCache, const MeshSubmeshCountMap& distinctSubmeshes,
          std::optional<uint64_t>& outDeclaredId) {
    outDeclaredId.reset();
    const std::string ctx = indexedContext("meshes", index);
    if (!obj.is_object()) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(ctx +
                                                                     ": expected a JSON object");
    }

    core::MeshId parsedId{};
    if (obj.contains("id")) {
        auto idRes = parseEntityId(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<std::optional<scene::TriangleMesh>>::err(idRes.error());
        }
        parsedId = core::MeshId{idRes.value()};
        if (parsedId.valid()) {
            outDeclaredId = parsedId.value;
        }
    }

    std::string parsedName;
    if (auto res = readOptionalString(obj, "name", parsedName, ctx); !res) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(res.error());
    }

    std::string sourcePath;
    if (auto res = readOptionalString(obj, "sourcePath", sourcePath, ctx); !res) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(res.error());
    }
    if (sourcePath.find('\0') != std::string::npos) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(
            joinContext(ctx, "sourcePath") + ": path cannot contain NUL bytes");
    }

    uint32_t sourceSubmeshIndex = 0;
    if (auto res = readOptionalUInt32(obj, "sourceSubmeshIndex", sourceSubmeshIndex, ctx); !res) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(res.error());
    }

    if (!sourcePath.empty()) {
        const ResolvedAssetPath resolved = resolveSceneAssetPath(sourcePath, baseDir);
        std::error_code ec;
        const bool fileExists = std::filesystem::exists(resolved.diskPath, ec);
        if (!fileExists && !ec) {
            core::logWarn("scene_json", ctx + ": external mesh file not found, skipping: '" +
                                            pathToUtf8Safe(resolved.diskPath) + "'");
            return core::Result<std::optional<scene::TriangleMesh>>::ok(std::nullopt);
        }

        const std::string cacheKey = makePathCacheKey(resolved.diskPath);
        CachedMeshFile& cacheEntry = meshCache[cacheKey];
        std::shared_ptr<const scene::TriangleMesh> loadedMesh;

        if (const auto it = cacheEntry.submeshes.find(sourceSubmeshIndex);
            it != cacheEntry.submeshes.end()) {
            loadedMesh = it->second;
        } else {
            const auto countIt = distinctSubmeshes.find(cacheKey);
            const bool multipleSubmeshesRequested =
                (countIt != distinctSubmeshes.end() && countIt->second.size() > 1u);
            if (multipleSubmeshesRequested && !cacheEntry.attemptedBulkLoad) {
                cacheEntry.attemptedBulkLoad = true;
                scene::Scene scratchScene;
                auto importRes =
                    importModelIntoScene(resolved.diskPath, scratchScene, MeshImportOptions{});
                if (importRes) {
                    for (const auto& meshPtr : scratchScene.meshes()) {
                        if (meshPtr) {
                            cacheEntry.submeshes.emplace(meshPtr->sourceSubmeshIndex, meshPtr);
                        }
                    }
                    if (const auto subIt = cacheEntry.submeshes.find(sourceSubmeshIndex);
                        subIt != cacheEntry.submeshes.end()) {
                        loadedMesh = subIt->second;
                    }
                }
            }

            if (!loadedMesh) {
                auto meshRes = loadSubmeshFromFile(resolved.diskPath, sourceSubmeshIndex);
                if (!meshRes) {
                    return core::Result<std::optional<scene::TriangleMesh>>::err(ctx + ": " +
                                                                                 meshRes.error());
                }
                loadedMesh =
                    std::make_shared<const scene::TriangleMesh>(std::move(meshRes).value());
                cacheEntry.submeshes.emplace(sourceSubmeshIndex, loadedMesh);
            }
        }

        scene::TriangleMesh mesh = *loadedMesh;
        mesh.id = parsedId;
        if (!parsedName.empty()) {
            mesh.name = std::move(parsedName);
        }
        mesh.sourcePath = resolved.storedSourcePath;
        mesh.sourceSubmeshIndex = sourceSubmeshIndex;
        return core::Result<std::optional<scene::TriangleMesh>>::ok(std::move(mesh));
    }

    // Inline / procedural TriangleMesh geometry
    if (!obj.contains("positions")) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(
            joinContext(ctx, "positions") +
            ": missing required field for inline mesh (no sourcePath)");
    }
    if (!obj.contains("indices")) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(
            joinContext(ctx, "indices") +
            ": missing required field for inline mesh (no sourcePath)");
    }

    auto posRes = parseVec3Array(obj.at("positions"), joinContext(ctx, "positions"));
    if (!posRes) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(posRes.error());
    }
    if (posRes.value().empty()) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(
            joinContext(ctx, "positions") + ": inline mesh must have at least 1 vertex");
    }

    const Json& idxNode = obj.at("indices");
    if (!idxNode.is_array()) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(joinContext(ctx, "indices") +
                                                                     ": expected a JSON array");
    }
    if (idxNode.size() < 3u || (idxNode.size() % 3u) != 0u) {
        return core::Result<std::optional<scene::TriangleMesh>>::err(
            joinContext(ctx, "indices") +
            ": inline mesh indices must contain a non-empty multiple of 3 entries");
    }

    const size_t vertexCount = posRes.value().size();
    std::vector<uint32_t> indices;
    indices.reserve(idxNode.size());
    for (size_t i = 0; i < idxNode.size(); ++i) {
        auto idxRes = parseUInt32(idxNode.at(i), indexedContext(joinContext(ctx, "indices"), i));
        if (!idxRes) {
            return core::Result<std::optional<scene::TriangleMesh>>::err(idxRes.error());
        }
        if (static_cast<size_t>(idxRes.value()) >= vertexCount) {
            return core::Result<std::optional<scene::TriangleMesh>>::err(
                indexedContext(joinContext(ctx, "indices"), i) + ": vertex index " +
                std::to_string(idxRes.value()) + " out of range (vertex count " +
                std::to_string(vertexCount) + ")");
        }
        indices.push_back(idxRes.value());
    }

    scene::TriangleMesh mesh{};
    mesh.id = parsedId;
    if (!parsedName.empty()) {
        mesh.name = std::move(parsedName);
    }
    mesh.positions = std::move(posRes).value();
    mesh.indices = std::move(indices);

    if (obj.contains("normals")) {
        auto normRes = parseVec3Array(obj.at("normals"), joinContext(ctx, "normals"));
        if (!normRes) {
            return core::Result<std::optional<scene::TriangleMesh>>::err(normRes.error());
        }
        if (!normRes.value().empty()) {
            if (normRes.value().size() != vertexCount) {
                return core::Result<std::optional<scene::TriangleMesh>>::err(
                    joinContext(ctx, "normals") + ": count (" +
                    std::to_string(normRes.value().size()) + ") must match positions (" +
                    std::to_string(vertexCount) + ")");
            }
            mesh.normals = std::move(normRes).value();
        }
    }

    if (obj.contains("texCoords")) {
        auto uvRes = parseVec2Array(obj.at("texCoords"), joinContext(ctx, "texCoords"));
        if (!uvRes) {
            return core::Result<std::optional<scene::TriangleMesh>>::err(uvRes.error());
        }
        if (!uvRes.value().empty()) {
            if (uvRes.value().size() != vertexCount) {
                return core::Result<std::optional<scene::TriangleMesh>>::err(
                    joinContext(ctx, "texCoords") + ": count (" +
                    std::to_string(uvRes.value().size()) + ") must match positions (" +
                    std::to_string(vertexCount) + ")");
            }
            mesh.texCoords = std::move(uvRes).value();
            mesh.hasTexCoords = true;
        }
    }

    if (obj.contains("tangents")) {
        auto tanRes = parseVec4Array(obj.at("tangents"), joinContext(ctx, "tangents"));
        if (!tanRes) {
            return core::Result<std::optional<scene::TriangleMesh>>::err(tanRes.error());
        }
        if (!tanRes.value().empty()) {
            if (tanRes.value().size() != vertexCount) {
                return core::Result<std::optional<scene::TriangleMesh>>::err(
                    joinContext(ctx, "tangents") + ": count (" +
                    std::to_string(tanRes.value().size()) + ") must match positions (" +
                    std::to_string(vertexCount) + ")");
            }
            mesh.tangents = std::move(tanRes).value();
            mesh.hasTangents = true;
        }
    }

    mesh.finalize();
    return core::Result<std::optional<scene::TriangleMesh>>::ok(std::move(mesh));
}

[[nodiscard]] core::Result<scene::SceneObject> parseObject(const Json& obj, size_t index,
                                                           core::MaterialId defaultMaterialId) {
    const std::string ctx = indexedContext("objects", index);
    if (!obj.is_object()) {
        return core::Result<scene::SceneObject>::err(ctx + ": expected a JSON object");
    }

    scene::SceneObject sceneObj{};
    if (obj.contains("id")) {
        auto idRes = parseEntityId(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<scene::SceneObject>::err(idRes.error());
        }
        sceneObj.id = core::ObjectId{idRes.value()};
    }
    if (auto res = readOptionalString(obj, "name", sceneObj.name, ctx); !res) {
        return core::Result<scene::SceneObject>::err(res.error());
    }
    if (auto res = readOptionalString(obj, "groupName", sceneObj.groupName, ctx); !res) {
        return core::Result<scene::SceneObject>::err(res.error());
    }

    if (!obj.contains("primitive")) {
        return core::Result<scene::SceneObject>::err(joinContext(ctx, "primitive") +
                                                     ": missing required field");
    }
    auto primStrRes = parseString(obj.at("primitive"), joinContext(ctx, "primitive"));
    if (!primStrRes) {
        return core::Result<scene::SceneObject>::err(primStrRes.error());
    }
    auto primRes = primitiveFromString(primStrRes.value(), joinContext(ctx, "primitive"));
    if (!primRes) {
        return core::Result<scene::SceneObject>::err(primRes.error());
    }
    sceneObj.primitive = primRes.value();

    if (obj.contains("meshId")) {
        auto meshIdRes = parseEntityId(obj.at("meshId"), joinContext(ctx, "meshId"));
        if (!meshIdRes) {
            return core::Result<scene::SceneObject>::err(meshIdRes.error());
        }
        sceneObj.meshId = core::MeshId{meshIdRes.value()};
    }

    if (auto res = readOptionalBool(obj, "visible", sceneObj.visible, ctx); !res) {
        return core::Result<scene::SceneObject>::err(res.error());
    }

    if (obj.contains("materialId")) {
        auto matIdRes = parseEntityId(obj.at("materialId"), joinContext(ctx, "materialId"));
        if (!matIdRes) {
            return core::Result<scene::SceneObject>::err(matIdRes.error());
        }
        sceneObj.materialId = core::MaterialId{matIdRes.value()};
    } else {
        sceneObj.materialId = defaultMaterialId;
    }

    if (obj.contains("transform")) {
        auto transformRes = parseTransform(obj.at("transform"), joinContext(ctx, "transform"));
        if (!transformRes) {
            return core::Result<scene::SceneObject>::err(transformRes.error());
        }
        sceneObj.transform = transformRes.value();
    } else {
        sceneObj.transform.scale = sceneObj.transform.safeScale();
    }

    return core::Result<scene::SceneObject>::ok(std::move(sceneObj));
}

[[nodiscard]] core::Result<scene::Light> parseLight(const Json& obj, size_t index) {
    const std::string ctx = indexedContext("lights", index);
    if (!obj.is_object()) {
        return core::Result<scene::Light>::err(ctx + ": expected a JSON object");
    }

    scene::Light light{};
    if (obj.contains("id")) {
        auto idRes = parseEntityId(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<scene::Light>::err(idRes.error());
        }
        light.id = core::LightId{idRes.value()};
    }
    if (auto res = readOptionalString(obj, "name", light.name, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }

    if (!obj.contains("type")) {
        return core::Result<scene::Light>::err(joinContext(ctx, "type") +
                                               ": missing required field");
    }
    auto typeStrRes = parseString(obj.at("type"), joinContext(ctx, "type"));
    if (!typeStrRes) {
        return core::Result<scene::Light>::err(typeStrRes.error());
    }
    auto typeRes = lightTypeFromString(typeStrRes.value(), joinContext(ctx, "type"));
    if (!typeRes) {
        return core::Result<scene::Light>::err(typeRes.error());
    }
    light.type = typeRes.value();

    if (auto res = readOptionalBool(obj, "enabled", light.enabled, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "color", light.color, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "intensity", light.intensity, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "radius", light.radius, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "angularRadiusDeg", light.angularRadiusDeg, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "width", light.width, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "height", light.height, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "doubleSided", light.doubleSided, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }

    if (obj.contains("transform")) {
        auto transformRes = parseTransform(obj.at("transform"), joinContext(ctx, "transform"));
        if (!transformRes) {
            return core::Result<scene::Light>::err(transformRes.error());
        }
        light.transform = transformRes.value();
    } else {
        light.transform.scale = light.transform.safeScale();
    }

    return core::Result<scene::Light>::ok(std::move(light));
}

template <typename Entity, typename IdType>
[[nodiscard]] core::Result<void>
validateAndAssignIds(std::vector<Entity>& entities, std::string_view kindName,
                     const std::unordered_set<uint64_t>& reservedIds = {}) {
    std::unordered_set<uint64_t> seenIds = reservedIds;
    seenIds.reserve(reservedIds.size() + entities.size());
    uint64_t maxId = 0;

    for (const uint64_t reservedId : reservedIds) {
        if (reservedId == std::numeric_limits<uint64_t>::max()) {
            return core::Result<void>::err("Invalid " + std::string(kindName) +
                                           " id: UINT64_MAX is reserved");
        }
        if (reservedId > maxId) {
            maxId = reservedId;
        }
    }

    for (const auto& entity : entities) {
        if (!entity.id.valid()) {
            continue;
        }
        if (entity.id.value == std::numeric_limits<uint64_t>::max()) {
            return core::Result<void>::err("Invalid " + std::string(kindName) +
                                           " id: UINT64_MAX is reserved");
        }
        if (!seenIds.insert(entity.id.value).second) {
            return core::Result<void>::err("Duplicate " + std::string(kindName) + " id " +
                                           std::to_string(entity.id.value));
        }
        if (entity.id.value > maxId) {
            maxId = entity.id.value;
        }
    }

    for (auto& entity : entities) {
        if (!entity.id.valid()) {
            if (maxId >= std::numeric_limits<uint64_t>::max() - 1u) {
                return core::Result<void>::err("Cannot allocate new " + std::string(kindName) +
                                               " id: uint64 overflow");
            }
            ++maxId;
            entity.id = IdType{maxId};
        }
    }
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<std::string>
serializeSceneToJsonImpl(const scene::Scene& scene, const std::filesystem::path& sceneDir) {
    try {
        std::unordered_set<uint64_t> validTextureIds;
        validTextureIds.reserve(scene.textures().size());
        for (const auto& texPtr : scene.textures()) {
            if (texPtr && texPtr->id.valid() && (!texPtr->sourcePath.empty() || texPtr->valid())) {
                validTextureIds.insert(texPtr->id.value);
            }
        }

        std::unordered_set<uint64_t> validMeshIds;
        validMeshIds.reserve(scene.meshes().size());
        for (const auto& meshPtr : scene.meshes()) {
            if (meshPtr && meshPtr->id.valid()) {
                validMeshIds.insert(meshPtr->id.value);
            }
        }

        auto settingsRes = renderSettingsToJson(scene.renderSettings(), validTextureIds);
        if (!settingsRes) {
            return core::Result<std::string>::err(settingsRes.error());
        }
        auto cameraRes = cameraToJson(scene.renderCamera());
        if (!cameraRes) {
            return core::Result<std::string>::err(cameraRes.error());
        }
        const std::string safeCamName = sanitizeUtf8(scene.renderCameraName());
        if (!safeCamName.empty() && safeCamName != "Render Camera") {
            cameraRes.value()["name"] = safeCamName;
        }

        Json texturesJson = Json::array();
        for (size_t i = 0; i < scene.textures().size(); ++i) {
            const auto& texPtr = scene.textures()[i];
            if (!texPtr) {
                continue;
            }
            auto texRes = textureToJson(*texPtr, i, sceneDir);
            if (!texRes) {
                return core::Result<std::string>::err(texRes.error());
            }
            texturesJson.push_back(std::move(texRes).value());
        }

        Json meshesJson = Json::array();
        for (size_t i = 0; i < scene.meshes().size(); ++i) {
            if (!scene.meshes()[i]) {
                continue;
            }
            auto meshRes = meshToJson(*scene.meshes()[i], i, sceneDir);
            if (!meshRes) {
                return core::Result<std::string>::err(meshRes.error());
            }
            meshesJson.push_back(std::move(meshRes).value());
        }

        Json materialsJson = Json::array();
        for (size_t i = 0; i < scene.materials().size(); ++i) {
            auto matRes = materialToJson(scene.materials()[i], i, validTextureIds);
            if (!matRes) {
                return core::Result<std::string>::err(matRes.error());
            }
            materialsJson.push_back(std::move(matRes).value());
        }

        Json objectsJson = Json::array();
        for (size_t i = 0; i < scene.objects().size(); ++i) {
            auto objRes = objectToJson(scene.objects()[i], i, validMeshIds);
            if (!objRes) {
                return core::Result<std::string>::err(objRes.error());
            }
            objectsJson.push_back(std::move(objRes).value());
        }

        Json lightsJson = Json::array();
        for (size_t i = 0; i < scene.lights().size(); ++i) {
            auto lightRes = lightToJson(scene.lights()[i], i);
            if (!lightRes) {
                return core::Result<std::string>::err(lightRes.error());
            }
            lightsJson.push_back(std::move(lightRes).value());
        }

        Json root = Json::object();
        root["schemaVersion"] = kSceneSchemaVersion;
        root["app"] = std::string(kAppName);
        root["renderSettings"] = std::move(settingsRes).value();
        root["renderCamera"] = std::move(cameraRes).value();
        root["textures"] = std::move(texturesJson);
        root["meshes"] = std::move(meshesJson);
        root["materials"] = std::move(materialsJson);
        root["objects"] = std::move(objectsJson);
        root["lights"] = std::move(lightsJson);

        return core::Result<std::string>::ok(dumpJsonSafe(root, 2));
    } catch (const std::exception& ex) {
        return core::Result<std::string>::err(std::string("Failed to serialize scene to JSON: ") +
                                              ex.what());
    } catch (...) {
        return core::Result<std::string>::err("Unknown error serializing scene to JSON");
    }
}

[[nodiscard]] core::Result<scene::Scene>
deserializeSceneFromJsonImpl(std::string_view jsonText, const std::filesystem::path& baseDir) {
    try {
        if (jsonText.size() > kMaxJsonFileBytes) {
            return core::Result<scene::Scene>::err(
                "Scene JSON input exceeds maximum supported size (" +
                std::to_string(jsonText.size()) + " bytes, limit " +
                std::to_string(kMaxJsonFileBytes) + " bytes)");
        }

        const Json root = Json::parse(jsonText.begin(), jsonText.end());
        if (!root.is_object()) {
            return core::Result<scene::Scene>::err("Scene JSON root must be a JSON object");
        }

        if (auto versionRes = validateSchemaVersion(root); !versionRes) {
            return core::Result<scene::Scene>::err(versionRes.error());
        }

        if (root.contains("app")) {
            auto appRes = parseString(root.at("app"), "app");
            if (!appRes) {
                return core::Result<scene::Scene>::err(appRes.error());
            }
        }

        scene::Scene scene;
        // Preserve any default material created by Scene() in case JSON omits or empties materials.
        const std::vector<scene::Material> initialMaterials = scene.materials();
        scene.objects().clear();
        scene.materials().clear();
        scene.lights().clear();

        if (root.contains("renderSettings")) {
            auto settingsRes = parseRenderSettings(root.at("renderSettings"));
            if (!settingsRes) {
                return core::Result<scene::Scene>::err(settingsRes.error());
            }
            scene.renderSettings() = settingsRes.value();
        }

        if (root.contains("renderCamera")) {
            const Json& camNode = root.at("renderCamera");
            auto cameraRes = parseCamera(camNode);
            if (!cameraRes) {
                return core::Result<scene::Scene>::err(cameraRes.error());
            }
            scene.renderCamera() = cameraRes.value();
            std::string camName = "Render Camera";
            if (auto nameRes = readOptionalString(camNode, "name", camName, "renderCamera");
                !nameRes) {
                return core::Result<scene::Scene>::err(nameRes.error());
            }
            if (!camName.empty()) {
                scene.renderCameraName() = std::move(camName);
            }
        }

        if (root.contains("textures")) {
            const Json& texturesNode = root.at("textures");
            if (!texturesNode.is_array()) {
                return core::Result<scene::Scene>::err("Field 'textures' must be a JSON array");
            }
            TextureFileCache texCache;
            std::vector<scene::Texture> parsedTextures;
            parsedTextures.reserve(texturesNode.size());
            std::unordered_set<uint64_t> reservedTextureIds;
            for (size_t i = 0; i < texturesNode.size(); ++i) {
                std::optional<uint64_t> declaredId;
                auto texRes = parseTexture(texturesNode.at(i), i, baseDir, texCache, declaredId);
                if (!texRes) {
                    return core::Result<scene::Scene>::err(texRes.error());
                }
                if (texRes.value().has_value()) {
                    parsedTextures.push_back(std::move(*texRes.value()));
                } else if (declaredId.has_value()) {
                    if (!reservedTextureIds.insert(*declaredId).second) {
                        return core::Result<scene::Scene>::err("Duplicate texture id " +
                                                               std::to_string(*declaredId));
                    }
                }
            }
            if (auto idRes = validateAndAssignIds<scene::Texture, core::TextureId>(
                    parsedTextures, "texture", reservedTextureIds);
                !idRes) {
                return core::Result<scene::Scene>::err(idRes.error());
            }
            for (auto& tex : parsedTextures) {
                scene.addTextureWithId(std::make_shared<const scene::Texture>(std::move(tex)));
            }
        }

        // Scrub dangling environment texture reference (C2-002 / C2-016).
        if (scene.renderSettings().environmentTextureId.valid() &&
            !scene.findTexture(scene.renderSettings().environmentTextureId)) {
            core::logWarn("scene_json",
                          "Scrubbing dangling renderSettings.environmentTextureId " +
                              std::to_string(scene.renderSettings().environmentTextureId.value));
            scene.renderSettings().environmentTextureId = core::TextureId{};
        }

        if (root.contains("meshes")) {
            const Json& meshesNode = root.at("meshes");
            if (!meshesNode.is_array()) {
                return core::Result<scene::Scene>::err("Field 'meshes' must be a JSON array");
            }

            // Pre-scan distinct submeshes per external sourcePath so multi-submesh .obj/.gltf/.glb
            // files are parsed ONCE per unique path instead of N times (C2-016).
            MeshSubmeshCountMap distinctSubmeshes;
            for (size_t i = 0; i < meshesNode.size(); ++i) {
                const Json& entry = meshesNode.at(i);
                if (!entry.is_object() || !entry.contains("sourcePath") ||
                    !entry.at("sourcePath").is_string()) {
                    continue;
                }
                const std::string rawPath = sanitizeUtf8(entry.at("sourcePath").get<std::string>());
                if (rawPath.empty() || rawPath.find('\0') != std::string::npos) {
                    continue;
                }
                uint32_t submeshIdx = 0;
                if (entry.contains("sourceSubmeshIndex")) {
                    auto subRes =
                        parseUInt32(entry.at("sourceSubmeshIndex"), indexedContext("meshes", i));
                    if (subRes) {
                        submeshIdx = subRes.value();
                    }
                }
                const ResolvedAssetPath resolved = resolveSceneAssetPath(rawPath, baseDir);
                distinctSubmeshes[makePathCacheKey(resolved.diskPath)].insert(submeshIdx);
            }

            MeshFileCache meshCache;
            std::vector<scene::TriangleMesh> parsedMeshes;
            parsedMeshes.reserve(meshesNode.size());
            std::unordered_set<uint64_t> reservedMeshIds;
            for (size_t i = 0; i < meshesNode.size(); ++i) {
                std::optional<uint64_t> declaredId;
                auto meshRes = parseMesh(meshesNode.at(i), i, baseDir, meshCache, distinctSubmeshes,
                                         declaredId);
                if (!meshRes) {
                    return core::Result<scene::Scene>::err(meshRes.error());
                }
                if (meshRes.value().has_value()) {
                    parsedMeshes.push_back(std::move(*meshRes.value()));
                } else if (declaredId.has_value()) {
                    if (!reservedMeshIds.insert(*declaredId).second) {
                        return core::Result<scene::Scene>::err("Duplicate mesh id " +
                                                               std::to_string(*declaredId));
                    }
                }
            }
            if (auto idRes = validateAndAssignIds<scene::TriangleMesh, core::MeshId>(
                    parsedMeshes, "mesh", reservedMeshIds);
                !idRes) {
                return core::Result<scene::Scene>::err(idRes.error());
            }
            for (auto& mesh : parsedMeshes) {
                scene.addMeshWithId(std::make_shared<const scene::TriangleMesh>(std::move(mesh)));
            }
        }

        std::vector<scene::Material> parsedMaterials;
        if (root.contains("materials")) {
            const Json& materialsNode = root.at("materials");
            if (!materialsNode.is_array()) {
                return core::Result<scene::Scene>::err("Field 'materials' must be a JSON array");
            }
            parsedMaterials.reserve(materialsNode.size());
            for (size_t i = 0; i < materialsNode.size(); ++i) {
                auto matRes = parseMaterial(materialsNode.at(i), i);
                if (!matRes) {
                    return core::Result<scene::Scene>::err(matRes.error());
                }
                parsedMaterials.push_back(std::move(matRes).value());
            }
            if (auto idRes = validateAndAssignIds<scene::Material, core::MaterialId>(
                    parsedMaterials, "material");
                !idRes) {
                return core::Result<scene::Scene>::err(idRes.error());
            }
        }

        if (parsedMaterials.empty()) {
            if (!initialMaterials.empty()) {
                parsedMaterials = initialMaterials;
            } else {
                scene::Material fallback{};
                fallback.id = core::MaterialId{1};
                fallback.name = "Default Matte";
                parsedMaterials.push_back(std::move(fallback));
            }
        }

        // Scrub dangling texture foreign-key references on all materials (C2-002).
        for (auto& mat : parsedMaterials) {
            const auto scrubTexSlot = [&](core::TextureId& slot, std::string_view slotName) {
                if (slot.valid() && !scene.findTexture(slot)) {
                    core::logWarn("scene_json", "Scrubbing dangling " + std::string(slotName) +
                                                    " " + std::to_string(slot.value) +
                                                    " on material '" + mat.name + "'");
                    slot = core::TextureId{};
                }
            };
            scrubTexSlot(mat.albedoTextureId, "albedoTextureId");
            scrubTexSlot(mat.normalTextureId, "normalTextureId");
            scrubTexSlot(mat.metallicRoughnessTextureId, "metallicRoughnessTextureId");
            scrubTexSlot(mat.emissiveTextureId, "emissiveTextureId");
            scrubTexSlot(mat.sheenColorTextureId, "sheenColorTextureId");
            scrubTexSlot(mat.sheenRoughnessTextureId, "sheenRoughnessTextureId");
            scrubTexSlot(mat.iridescenceTextureId, "iridescenceTextureId");
            scrubTexSlot(mat.iridescenceThicknessTextureId, "iridescenceThicknessTextureId");
            scene.addMaterialWithId(std::move(mat));
        }

        const core::MaterialId defaultMaterialId =
            scene.materials().empty() ? core::MaterialId{1} : scene.materials().front().id;

        if (root.contains("objects")) {
            const Json& objectsNode = root.at("objects");
            if (!objectsNode.is_array()) {
                return core::Result<scene::Scene>::err("Field 'objects' must be a JSON array");
            }
            std::vector<scene::SceneObject> parsedObjects;
            parsedObjects.reserve(objectsNode.size());
            for (size_t i = 0; i < objectsNode.size(); ++i) {
                auto objRes = parseObject(objectsNode.at(i), i, defaultMaterialId);
                if (!objRes) {
                    return core::Result<scene::Scene>::err(objRes.error());
                }
                parsedObjects.push_back(std::move(objRes).value());
            }
            if (auto idRes = validateAndAssignIds<scene::SceneObject, core::ObjectId>(parsedObjects,
                                                                                      "object");
                !idRes) {
                return core::Result<scene::Scene>::err(idRes.error());
            }
            for (auto& obj : parsedObjects) {
                // Scrub dangling materialId and meshId foreign-key references (C2-002 / C2-004).
                if (!obj.materialId.valid() || !scene.findMaterial(obj.materialId)) {
                    if (obj.materialId.valid()) {
                        core::logWarn("scene_json", "Scrubbing dangling materialId " +
                                                        std::to_string(obj.materialId.value) +
                                                        " on object '" + obj.name + "'");
                    }
                    obj.materialId = defaultMaterialId;
                }
                if (obj.primitive != scene::PrimitiveType::Mesh) {
                    obj.meshId = core::MeshId{};
                } else if (obj.meshId.valid() && !scene.findMesh(obj.meshId)) {
                    core::logWarn("scene_json", "Scrubbing dangling meshId " +
                                                    std::to_string(obj.meshId.value) +
                                                    " on object '" + obj.name + "'");
                    obj.meshId = core::MeshId{};
                }
                scene.addObjectWithId(std::move(obj));
            }
        }

        if (root.contains("lights")) {
            const Json& lightsNode = root.at("lights");
            if (!lightsNode.is_array()) {
                return core::Result<scene::Scene>::err("Field 'lights' must be a JSON array");
            }
            std::vector<scene::Light> parsedLights;
            parsedLights.reserve(lightsNode.size());
            for (size_t i = 0; i < lightsNode.size(); ++i) {
                auto lightRes = parseLight(lightsNode.at(i), i);
                if (!lightRes) {
                    return core::Result<scene::Scene>::err(lightRes.error());
                }
                parsedLights.push_back(std::move(lightRes).value());
            }
            if (auto idRes =
                    validateAndAssignIds<scene::Light, core::LightId>(parsedLights, "light");
                !idRes) {
                return core::Result<scene::Scene>::err(idRes.error());
            }
            for (auto& light : parsedLights) {
                scene.addLightWithId(std::move(light));
            }
        }

        scene.syncIdCounters();
        return core::Result<scene::Scene>::ok(std::move(scene));
    } catch (const std::exception& ex) {
        return core::Result<scene::Scene>::err(std::string("Failed to deserialize scene JSON: ") +
                                               ex.what());
    } catch (...) {
        return core::Result<scene::Scene>::err("Unknown error deserializing scene JSON");
    }
}

} // namespace

core::Result<std::string> serializeSceneToJson(const scene::Scene& scene) {
    return serializeSceneToJsonImpl(scene, {});
}

core::Result<scene::Scene> deserializeSceneFromJson(std::string_view jsonText) {
    return deserializeSceneFromJsonImpl(jsonText, {});
}

core::Result<void> saveSceneToFile(const scene::Scene& scene, const std::filesystem::path& path) {
    try {
        if (path.empty()) {
            return core::Result<void>::err("Scene file path cannot be empty");
        }

        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            return core::Result<void>::err("Target path is a directory, not a file: '" +
                                           pathToUtf8Safe(path) + "'");
        }
        if (!path.has_filename()) {
            return core::Result<void>::err("Target scene path must specify a file name: '" +
                                           pathToUtf8Safe(path) + "'");
        }

        std::filesystem::path sceneDir = path.parent_path();
        if (sceneDir.empty()) {
            ec.clear();
            sceneDir = std::filesystem::current_path(ec);
        }

        auto jsonRes = serializeSceneToJsonImpl(scene, sceneDir);
        if (!jsonRes) {
            return core::Result<void>::err(jsonRes.error());
        }

        return atomicWriteFile(path, jsonRes.value());
    } catch (const std::exception& ex) {
        return core::Result<void>::err(std::string("Failed to save scene file: ") + ex.what());
    } catch (...) {
        return core::Result<void>::err("Unknown error saving scene file");
    }
}

core::Result<scene::Scene> loadSceneFromFile(const std::filesystem::path& path) {
    try {
        if (path.empty()) {
            return core::Result<scene::Scene>::err("Scene file path cannot be empty");
        }

        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            return core::Result<scene::Scene>::err("Scene path is a directory, not a file: '" +
                                                   pathToUtf8Safe(path) + "'");
        }
        if (!path.has_filename()) {
            return core::Result<scene::Scene>::err("Scene path must specify a file name: '" +
                                                   pathToUtf8Safe(path) + "'");
        }

        ec.clear();
        if (!std::filesystem::exists(path, ec)) {
            if (ec) {
                return core::Result<scene::Scene>::err("Failed to check scene file '" +
                                                       pathToUtf8Safe(path) + "': " + ec.message());
            }
            return core::Result<scene::Scene>::err("Scene file does not exist: '" +
                                                   pathToUtf8Safe(path) + "'");
        }

        ec.clear();
        if (!std::filesystem::is_regular_file(path, ec) || ec) {
            if (ec) {
                return core::Result<scene::Scene>::err("Failed to inspect scene file '" +
                                                       pathToUtf8Safe(path) + "': " + ec.message());
            }
            return core::Result<scene::Scene>::err("Scene path is not a regular file: '" +
                                                   pathToUtf8Safe(path) + "'");
        }

        ec.clear();
        const auto fileSize = std::filesystem::file_size(path, ec);
        if (ec) {
            return core::Result<scene::Scene>::err("Failed to determine scene file size '" +
                                                   pathToUtf8Safe(path) + "': " + ec.message());
        }
        if (fileSize > static_cast<std::uintmax_t>(kMaxJsonFileBytes)) {
            return core::Result<scene::Scene>::err("Scene file exceeds maximum supported size (" +
                                                   std::to_string(fileSize) + " bytes, limit " +
                                                   std::to_string(kMaxJsonFileBytes) +
                                                   " bytes): '" + pathToUtf8Safe(path) + "'");
        }

        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) {
            return core::Result<scene::Scene>::err("Failed to open scene file for reading: '" +
                                                   pathToUtf8Safe(path) + "'");
        }

        std::string content;
        if (fileSize > 0u) {
            content.reserve(static_cast<std::size_t>(fileSize));
        }

        constexpr std::size_t kChunkBytes = 64u * 1024u;
        std::vector<char> chunk(kChunkBytes);
        while (in) {
            in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
            const std::streamsize got = in.gcount();
            if (got <= 0) {
                break;
            }
            const std::size_t chunkCount = static_cast<std::size_t>(got);
            if (content.size() > kMaxJsonFileBytes - chunkCount) {
                return core::Result<scene::Scene>::err(
                    "Scene file exceeds maximum supported size (limit " +
                    std::to_string(kMaxJsonFileBytes) + " bytes): '" + pathToUtf8Safe(path) + "'");
            }
            content.append(chunk.data(), chunkCount);
        }
        if (in.bad()) {
            return core::Result<scene::Scene>::err("I/O error while reading scene file: '" +
                                                   pathToUtf8Safe(path) + "'");
        }

        return deserializeSceneFromJsonImpl(content, path.parent_path());
    } catch (const std::exception& ex) {
        return core::Result<scene::Scene>::err(std::string("Failed to load scene file: ") +
                                               ex.what());
    } catch (...) {
        return core::Result<scene::Scene>::err("Unknown error loading scene file");
    }
}

} // namespace rs::io
