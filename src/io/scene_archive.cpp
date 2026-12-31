#include "io/scene_archive.hpp"

#include "core/math.hpp"
#include "io/gltf_export.hpp"
#include "io/recent_files.hpp"
#include "io/scene_json.hpp"
#include "io/texture_io.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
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
#include <miniz.h>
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

constexpr int kArchiveVersion = 1;
constexpr const char* kGlbEntryName = "scene.glb";
constexpr const char* kStudioJsonEntryName = "studio.json";
constexpr uint32_t kMaxPngDimension = 16384u;
constexpr uint32_t kRgbaChannels = 4u;

// -----------------------------------------------------------------------------
// RAII Guards for miniz & cgltf
// -----------------------------------------------------------------------------

struct MzFreeDeleter {
    void operator()(void* ptr) const noexcept {
        if (ptr != nullptr) {
            mz_free(ptr);
        }
    }
};

using MzHeapPtr = std::unique_ptr<void, MzFreeDeleter>;

class MzZipWriterGuard {
public:
    MzZipWriterGuard() noexcept { mz_zip_zero_struct(&m_archive); }

    ~MzZipWriterGuard() noexcept { end(); }

    MzZipWriterGuard(const MzZipWriterGuard&) = delete;
    MzZipWriterGuard& operator=(const MzZipWriterGuard&) = delete;

    [[nodiscard]] bool initHeap(size_t reserveAtBegin, size_t initialAlloc) noexcept {
        end();
        mz_zip_zero_struct(&m_archive);
        if (mz_zip_writer_init_heap(&m_archive, reserveAtBegin, initialAlloc) == MZ_FALSE) {
            return false;
        }
        m_active = true;
        return true;
    }

    bool end() noexcept {
        if (!m_active) {
            return true;
        }
        m_active = false;
        return mz_zip_writer_end(&m_archive) != MZ_FALSE;
    }

    [[nodiscard]] mz_zip_archive& archive() noexcept { return m_archive; }

private:
    mz_zip_archive m_archive{};
    bool m_active = false;
};

class MzZipReaderGuard {
public:
    MzZipReaderGuard() noexcept { mz_zip_zero_struct(&m_archive); }

    ~MzZipReaderGuard() noexcept { end(); }

    MzZipReaderGuard(const MzZipReaderGuard&) = delete;
    MzZipReaderGuard& operator=(const MzZipReaderGuard&) = delete;

    [[nodiscard]] bool initMem(const void* mem, size_t size) noexcept {
        end();
        mz_zip_zero_struct(&m_archive);
        if (mz_zip_reader_init_mem(&m_archive, mem, size, 0u) == MZ_FALSE) {
            return false;
        }
        m_active = true;
        return true;
    }

    void end() noexcept {
        if (!m_active) {
            return;
        }
        m_active = false;
        (void)mz_zip_reader_end(&m_archive);
    }

    [[nodiscard]] mz_zip_archive& archive() noexcept { return m_archive; }

private:
    mz_zip_archive m_archive{};
    bool m_active = false;
};

struct CgltfDeleter {
    void operator()(cgltf_data* data) const noexcept {
        if (data != nullptr) {
            cgltf_free(data);
        }
    }
};

using CgltfDataPtr = std::unique_ptr<cgltf_data, CgltfDeleter>;

// -----------------------------------------------------------------------------
// String, Math & Error Utilities
// -----------------------------------------------------------------------------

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
    out.reserve(parent.size() + 1u + child.size());
    out.append(parent);
    out.push_back('.');
    out.append(child);
    return out;
}

[[nodiscard]] std::string indexedContext(std::string_view arrayName, size_t index) {
    return std::string(arrayName) + "[" + std::to_string(index) + "]";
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

[[nodiscard]] std::string mzErrorMessage(mz_zip_archive& zip) {
    const mz_zip_error err = mz_zip_get_last_error(&zip);
    const char* msg = mz_zip_get_error_string(err);
    return (msg != nullptr && msg[0] != '\0') ? std::string(msg) : std::string("unknown ZIP error");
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

[[nodiscard]] glm::mat4 cgltfMatrixToGlm(const cgltf_float raw[16]) noexcept {
    glm::mat4 mat{1.0f};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            mat[col][row] = finiteOr(raw[col * 4 + row], (col == row) ? 1.0f : 0.0f);
        }
    }
    return mat;
}

[[nodiscard]] std::string detectImageMimeType(std::span<const uint8_t> bytes,
                                              std::string_view hintMime = {},
                                              std::string_view filenameHint = {}) {
    if (!hintMime.empty()) {
        const std::string lower = toLowerAscii(hintMime);
        if (lower == "image/vnd.radiance" || lower == "image/x-hdr" || lower == "image/radiance") {
            return "image/vnd.radiance";
        }
        if (lower == "image/jpeg" || lower == "image/jpg") {
            return "image/jpeg";
        }
        if (lower == "image/png") {
            return "image/png";
        }
        return lower;
    }

    if (bytes.size() >= 8u && bytes[0] == 0x89u && bytes[1] == 'P' && bytes[2] == 'N' &&
        bytes[3] == 'G' && bytes[4] == 0x0Du && bytes[5] == 0x0Au && bytes[6] == 0x1Au &&
        bytes[7] == 0x0Au) {
        return "image/png";
    }
    if (bytes.size() >= 3u && bytes[0] == 0xFFu && bytes[1] == 0xD8u && bytes[2] == 0xFFu) {
        return "image/jpeg";
    }
    if (bytes.size() >= 10u && std::memcmp(bytes.data(), "#?RADIANCE", 10u) == 0) {
        return "image/vnd.radiance";
    }
    if (bytes.size() >= 6u && std::memcmp(bytes.data(), "#?RGBE", 6u) == 0) {
        return "image/vnd.radiance";
    }

    const std::string lowerName = toLowerAscii(filenameHint);
    if (lowerName.ends_with(".hdr")) {
        return "image/vnd.radiance";
    }
    if (lowerName.ends_with(".jpg") || lowerName.ends_with(".jpeg")) {
        return "image/jpeg";
    }
    if (lowerName.ends_with(".png")) {
        return "image/png";
    }
    return {};
}

// -----------------------------------------------------------------------------
// Enum Serialization Helpers
// -----------------------------------------------------------------------------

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
        std::string(context) + ": unknown sample pattern '" + std::string(text) + "'");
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
        std::string(context) + ": unknown reconstruction filter '" + std::string(text) + "'");
}

// -----------------------------------------------------------------------------
// Environment Map Encoders (Radiance RGBE .hdr & In-Memory PNG)
// -----------------------------------------------------------------------------

void encodeRgbePixel(float r, float g, float b, uint8_t out[4]) noexcept {
    const float cr = (std::isfinite(r) && r > 0.0f) ? r : 0.0f;
    const float cg = (std::isfinite(g) && g > 0.0f) ? g : 0.0f;
    const float cb = (std::isfinite(b) && b > 0.0f) ? b : 0.0f;
    const float maxComp = std::max({cr, cg, cb});
    if (maxComp < 1e-32f) {
        out[0] = 0u;
        out[1] = 0u;
        out[2] = 0u;
        out[3] = 0u;
        return;
    }

    int exponent = 0;
    const float mantissa = std::frexp(maxComp, &exponent);
    if (exponent < -127) {
        out[0] = 0u;
        out[1] = 0u;
        out[2] = 0u;
        out[3] = 0u;
        return;
    }
    if (exponent > 127) {
        out[0] = 255u;
        out[1] = 255u;
        out[2] = 255u;
        out[3] = 255u;
        return;
    }

    // Divide each channel by maxComp first so the dominant channel evaluates (maxComp / maxComp)
    // == 1.0f exactly and maps to >= 128, guaranteeing stb_image recognizes flat RGBE for all
    // image widths (including width >= 8).
    const float mantissaScale = mantissa * 256.0f;
    out[0] = static_cast<uint8_t>(std::clamp((cr / maxComp) * mantissaScale, 0.0f, 255.0f));
    out[1] = static_cast<uint8_t>(std::clamp((cg / maxComp) * mantissaScale, 0.0f, 255.0f));
    out[2] = static_cast<uint8_t>(std::clamp((cb / maxComp) * mantissaScale, 0.0f, 255.0f));
    out[3] = static_cast<uint8_t>(exponent + 128);
}

[[nodiscard]] core::Result<std::vector<uint8_t>>
encodeHdrFloatToRadianceRgbe(const scene::Texture& texture) {
    if (texture.width == 0u || texture.height == 0u) {
        return core::Result<std::vector<uint8_t>>::err(
            "Cannot encode HDR environment texture with zero dimensions");
    }

    const uint64_t pixelCount =
        static_cast<uint64_t>(texture.width) * static_cast<uint64_t>(texture.height);
    if (pixelCount > (static_cast<uint64_t>(std::numeric_limits<size_t>::max()) - 128u) / 4u) {
        return core::Result<std::vector<uint8_t>>::err(
            "HDR environment texture dimensions overflow addressable memory");
    }

    const size_t requiredFloats = static_cast<size_t>(pixelCount * 3u);
    if (texture.rgbFloat.size() < requiredFloats) {
        return core::Result<std::vector<uint8_t>>::err(
            "HDR environment texture rgbFloat buffer is undersized");
    }

    const std::string header = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " +
                               std::to_string(texture.height) + " +X " +
                               std::to_string(texture.width) + "\n";

    std::vector<uint8_t> out;
    out.reserve(header.size() + static_cast<size_t>(pixelCount) * 4u);
    out.insert(out.end(), header.begin(), header.end());

    const float* src = texture.rgbFloat.data();
    for (uint64_t i = 0; i < pixelCount; ++i) {
        uint8_t rgbe[4] = {0u, 0u, 0u, 0u};
        const size_t base = static_cast<size_t>(i) * 3u;
        encodeRgbePixel(src[base + 0u], src[base + 1u], src[base + 2u], rgbe);
        out.push_back(rgbe[0]);
        out.push_back(rgbe[1]);
        out.push_back(rgbe[2]);
        out.push_back(rgbe[3]);
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(out));
}

struct MemoryPngWriteContext {
    std::vector<uint8_t>* buffer = nullptr;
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
    try {
        const auto* bytes = static_cast<const uint8_t*>(data);
        ctx->buffer->insert(ctx->buffer->end(), bytes, bytes + static_cast<size_t>(size));
    } catch (...) {
        ctx->failed = true;
    }
}

[[nodiscard]] core::Result<std::vector<uint8_t>>
encodeRgba8TextureToPng(const scene::Texture& texture) {
    if (texture.width == 0u || texture.height == 0u) {
        return core::Result<std::vector<uint8_t>>::err(
            "Cannot encode LDR environment texture with zero dimensions");
    }

    constexpr uint64_t kMaxFilteredBytes =
        static_cast<uint64_t>(std::numeric_limits<int>::max()) / 2u;
    const uint64_t stride64 =
        static_cast<uint64_t>(texture.width) * static_cast<uint64_t>(kRgbaChannels);
    const uint64_t filteredBytes = (stride64 + 1u) * static_cast<uint64_t>(texture.height);
    if (texture.width > kMaxPngDimension || texture.height > kMaxPngDimension ||
        filteredBytes > kMaxFilteredBytes) {
        return core::Result<std::vector<uint8_t>>::err(
            "Environment texture dimensions exceed safe PNG encoder limits");
    }

    const uint64_t pixelCount =
        static_cast<uint64_t>(texture.width) * static_cast<uint64_t>(texture.height);
    const size_t requiredBytes =
        static_cast<size_t>(pixelCount * static_cast<uint64_t>(kRgbaChannels));
    if (texture.rgba8.size() < requiredBytes) {
        return core::Result<std::vector<uint8_t>>::err(
            "Environment texture rgba8 buffer is undersized");
    }

    std::vector<uint8_t> pngBytes;
    MemoryPngWriteContext ctx{&pngBytes, false};
    const int encodedOk =
        stbi_write_png_to_func(&writePngToVectorCallback, &ctx, static_cast<int>(texture.width),
                               static_cast<int>(texture.height), static_cast<int>(kRgbaChannels),
                               texture.rgba8.data(), static_cast<int>(stride64));
    if (encodedOk == 0 || ctx.failed || pngBytes.empty()) {
        return core::Result<std::vector<uint8_t>>::err(
            "Failed to encode environment texture to PNG");
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(pngBytes));
}

struct PreparedEnvironmentEntry {
    std::string archiveFile;
    std::string displayName;
    std::vector<uint8_t> bytes;
    mz_uint compressionLevel = MZ_NO_COMPRESSION;
};

[[nodiscard]] core::Result<std::optional<PreparedEnvironmentEntry>>
prepareEnvironmentEntry(const scene::Scene& scene) {
    const core::TextureId envId = scene.renderSettings().environmentTextureId;
    if (!envId.valid()) {
        return core::Result<std::optional<PreparedEnvironmentEntry>>::ok(std::nullopt);
    }

    const auto envTex = scene.findTexture(envId);
    if (!envTex || !envTex->valid()) {
        return core::Result<std::optional<PreparedEnvironmentEntry>>::ok(std::nullopt);
    }

    PreparedEnvironmentEntry entry;
    entry.displayName = envTex->name;

    if (!envTex->encodedBytes.empty()) {
        const std::string mime = detectImageMimeType(envTex->encodedBytes, envTex->encodedMimeType);
        if (mime == "image/vnd.radiance") {
            entry.archiveFile = "environment.hdr";
            entry.bytes = envTex->encodedBytes;
            entry.compressionLevel = static_cast<mz_uint>(MZ_DEFAULT_LEVEL);
            return core::Result<std::optional<PreparedEnvironmentEntry>>::ok(std::move(entry));
        }
        if (mime == "image/jpeg") {
            entry.archiveFile = "environment.jpg";
            entry.bytes = envTex->encodedBytes;
            entry.compressionLevel = static_cast<mz_uint>(MZ_NO_COMPRESSION);
            return core::Result<std::optional<PreparedEnvironmentEntry>>::ok(std::move(entry));
        }
        if (!envTex->isHdr()) {
            entry.archiveFile = "environment.png";
            entry.bytes = envTex->encodedBytes;
            entry.compressionLevel = static_cast<mz_uint>(MZ_NO_COMPRESSION);
            return core::Result<std::optional<PreparedEnvironmentEntry>>::ok(std::move(entry));
        }
    }

    if (envTex->isHdr()) {
        auto hdrRes = encodeHdrFloatToRadianceRgbe(*envTex);
        if (!hdrRes) {
            return core::Result<std::optional<PreparedEnvironmentEntry>>::err(hdrRes.error());
        }
        entry.archiveFile = "environment.hdr";
        entry.bytes = std::move(hdrRes).value();
        entry.compressionLevel = static_cast<mz_uint>(MZ_DEFAULT_LEVEL);
        return core::Result<std::optional<PreparedEnvironmentEntry>>::ok(std::move(entry));
    }

    auto pngRes = encodeRgba8TextureToPng(*envTex);
    if (!pngRes) {
        return core::Result<std::optional<PreparedEnvironmentEntry>>::err(pngRes.error());
    }
    entry.archiveFile = "environment.png";
    entry.bytes = std::move(pngRes).value();
    entry.compressionLevel = static_cast<mz_uint>(MZ_NO_COMPRESSION);
    return core::Result<std::optional<PreparedEnvironmentEntry>>::ok(std::move(entry));
}

// -----------------------------------------------------------------------------
// JSON Serialization Helpers for studio.json
// -----------------------------------------------------------------------------

[[nodiscard]] core::Result<double> finiteFloatToJson(float value, std::string_view context) {
    if (!std::isfinite(value)) {
        return core::Result<double>::err(std::string(context) +
                                         ": cannot serialize non-finite floating-point value");
    }
    return core::Result<double>::ok(static_cast<double>(value));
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

[[nodiscard]] core::Result<Json> renderSettingsToStudioJson(const scene::RenderSettings& settings,
                                                            std::string_view environmentFile,
                                                            std::string_view environmentName) {
    auto bgRes = vec3ToJson(settings.backgroundColor, "renderSettings.backgroundColor");
    if (!bgRes) {
        return bgRes;
    }
    auto filterRadiusRes = finiteFloatToJson(settings.filterRadius, "renderSettings.filterRadius");
    if (!filterRadiusRes) {
        return core::Result<Json>::err(filterRadiusRes.error());
    }
    auto adaptiveThresholdRes =
        finiteFloatToJson(settings.adaptiveThreshold, "renderSettings.adaptiveThreshold");
    if (!adaptiveThresholdRes) {
        return core::Result<Json>::err(adaptiveThresholdRes.error());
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
    auto ambientRes = finiteFloatToJson(settings.ambientStrength, "renderSettings.ambientStrength");
    if (!ambientRes) {
        return core::Result<Json>::err(ambientRes.error());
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
    auto fireflyClampRes = finiteFloatToJson(settings.fireflyClamp, "renderSettings.fireflyClamp");
    if (!fireflyClampRes) {
        return core::Result<Json>::err(fireflyClampRes.error());
    }
    auto denoiseStrengthRes =
        finiteFloatToJson(settings.denoiseStrength, "renderSettings.denoiseStrength");
    if (!denoiseStrengthRes) {
        return core::Result<Json>::err(denoiseStrengthRes.error());
    }

    Json out = Json::object();
    out["width"] = settings.width;
    out["height"] = settings.height;
    out["samplesPerPixel"] = settings.samplesPerPixel;
    out["maxDepth"] = settings.maxDepth;
    out["backgroundColor"] = std::move(bgRes).value();
    out["samplePattern"] = samplePatternToString(settings.samplePattern);
    out["reconstructionFilter"] = reconstructionFilterToString(settings.reconstructionFilter);
    out["filterRadius"] = filterRadiusRes.value();
    out["adaptiveSampling"] = settings.adaptiveSampling;
    out["minAdaptiveSamples"] = settings.minAdaptiveSamples;
    out["adaptiveThreshold"] = adaptiveThresholdRes.value();
    out["showSampleHeatmap"] = settings.showSampleHeatmap;
    out["enableDof"] = settings.enableDof;
    out["aperture"] = apertureRes.value();
    out["focusDistance"] = focusDistanceRes.value();
    out["useSkyGradient"] = settings.useSkyGradient;
    out["environmentFile"] = std::string(environmentFile);
    out["environmentName"] = std::string(environmentName);
    out["environmentIntensity"] = envIntensityRes.value();
    out["environmentRotationDeg"] = envRotationRes.value();
    out["ambientStrength"] = ambientRes.value();
    out["enableShadows"] = settings.enableShadows;
    out["enableReflections"] = settings.enableReflections;
    out["enableRefractions"] = settings.enableRefractions;
    out["enableFog"] = settings.enableFog;
    out["fogDensity"] = fogDensityRes.value();
    out["fogColor"] = std::move(fogColorRes).value();
    out["exposure"] = exposureRes.value();
    out["acesToneMap"] = settings.acesToneMap;
    out["threadCount"] = settings.threadCount;
    out["pathTracerBounces"] = settings.pathTracerBounces;
    out["russianRouletteDepth"] = settings.russianRouletteDepth;
    out["fireflyClamp"] = fireflyClampRes.value();
    out["enableNextEventEstimation"] = settings.enableNextEventEstimation;
    out["enableHdriImportanceSampling"] = settings.enableHdriImportanceSampling;
    out["enableDenoise"] = settings.enableDenoise;
    out["denoiseStrength"] = denoiseStrengthRes.value();
    out["denoisePasses"] = settings.denoisePasses;
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> cameraToStudioJson(const scene::Camera& camera,
                                                    const std::string& cameraName) {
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
    out["name"] = cameraName;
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

[[nodiscard]] core::Result<std::string> buildStudioJson(const scene::Scene& scene,
                                                        const GlbExportResult& glbRes,
                                                        std::string_view environmentFile,
                                                        std::string_view environmentName) {
    auto settingsRes =
        renderSettingsToStudioJson(scene.renderSettings(), environmentFile, environmentName);
    if (!settingsRes) {
        return core::Result<std::string>::err(settingsRes.error());
    }

    auto cameraRes = cameraToStudioJson(scene.renderCamera(), scene.renderCameraName());
    if (!cameraRes) {
        return core::Result<std::string>::err(cameraRes.error());
    }

    Json materialsJson = Json::array();
    for (size_t i = 0; i < glbRes.materials.size(); ++i) {
        const GlbMaterialMapping& m = glbRes.materials[i];
        const std::string ctx = indexedContext("materials", i);
        auto specRes = vec3ToJson(m.specular, joinContext(ctx, "specular"));
        if (!specRes) {
            return core::Result<std::string>::err(specRes.error());
        }
        auto shininessRes = finiteFloatToJson(m.shininess, joinContext(ctx, "shininess"));
        if (!shininessRes) {
            return core::Result<std::string>::err(shininessRes.error());
        }
        auto reflRes = finiteFloatToJson(m.reflectivity, joinContext(ctx, "reflectivity"));
        if (!reflRes) {
            return core::Result<std::string>::err(reflRes.error());
        }

        Json item = Json::object();
        item["gltfMaterialIndex"] = m.gltfMaterialIndex;
        item["id"] = m.materialId.value;
        item["specular"] = std::move(specRes).value();
        item["shininess"] = shininessRes.value();
        item["reflectivity"] = reflRes.value();
        materialsJson.push_back(std::move(item));
    }

    Json objectsJson = Json::array();
    for (const GlbObjectMapping& o : glbRes.objects) {
        Json item = Json::object();
        item["gltfNodeIndex"] = o.gltfNodeIndex;
        item["id"] = o.objectId.value;
        item["primitive"] = primitiveToString(o.primitive);
        item["meshId"] = o.meshId.value;
        item["materialId"] = o.materialId.value;
        item["groupName"] = o.groupName;
        item["visible"] = o.visible;
        objectsJson.push_back(std::move(item));
    }

    Json lightsJson = Json::array();
    for (size_t i = 0; i < glbRes.lights.size(); ++i) {
        const GlbLightMapping& l = glbRes.lights[i];
        const std::string ctx = indexedContext("lights", i);

        auto radiusRes = finiteFloatToJson(l.radius, joinContext(ctx, "radius"));
        if (!radiusRes) {
            return core::Result<std::string>::err(radiusRes.error());
        }
        auto angRes = finiteFloatToJson(l.angularRadiusDeg, joinContext(ctx, "angularRadiusDeg"));
        if (!angRes) {
            return core::Result<std::string>::err(angRes.error());
        }
        auto widthRes = finiteFloatToJson(l.width, joinContext(ctx, "width"));
        if (!widthRes) {
            return core::Result<std::string>::err(widthRes.error());
        }
        auto heightRes = finiteFloatToJson(l.height, joinContext(ctx, "height"));
        if (!heightRes) {
            return core::Result<std::string>::err(heightRes.error());
        }

        core::Transform lightTransform{};
        if (const scene::Light* srcLight = scene.findLight(l.lightId)) {
            lightTransform = srcLight->transform;
        }
        auto transformRes = transformToJson(lightTransform, joinContext(ctx, "transform"));
        if (!transformRes) {
            return core::Result<std::string>::err(transformRes.error());
        }

        Json item = Json::object();
        item["gltfLightIndex"] = l.gltfLightIndex;
        item["id"] = l.lightId.value;
        item["type"] = lightTypeToString(l.type);
        item["radius"] = radiusRes.value();
        item["angularRadiusDeg"] = angRes.value();
        item["width"] = widthRes.value();
        item["height"] = heightRes.value();
        item["doubleSided"] = l.doubleSided;
        item["enabled"] = l.enabled;
        item["transform"] = std::move(transformRes).value();
        lightsJson.push_back(std::move(item));
    }

    Json root = Json::object();
    root["archiveVersion"] = kArchiveVersion;
    root["renderSettings"] = std::move(settingsRes).value();
    root["renderCamera"] = std::move(cameraRes).value();
    root["materials"] = std::move(materialsJson);
    root["objects"] = std::move(objectsJson);
    root["lights"] = std::move(lightsJson);

    return core::Result<std::string>::ok(root.dump(2));
}

// -----------------------------------------------------------------------------
// JSON Deserialization Helpers for studio.json
// -----------------------------------------------------------------------------

[[nodiscard]] core::Result<float> parseFiniteFloat(const Json& value, std::string_view context) {
    if (!value.is_number()) {
        return core::Result<float>::err(std::string(context) + ": expected a finite number");
    }
    const double asDouble = value.get<double>();
    const float asFloat = static_cast<float>(asDouble);
    if (!std::isfinite(asDouble) || !std::isfinite(asFloat)) {
        return core::Result<float>::err(std::string(context) +
                                        ": number must be finite (NaN/Inf rejected)");
    }
    return core::Result<float>::ok(asFloat);
}

[[nodiscard]] core::Result<glm::vec3> parseVec3(const Json& value, std::string_view context) {
    if (!value.is_array() || value.size() != 3u) {
        return core::Result<glm::vec3>::err(std::string(context) +
                                            ": expected a 3-element numeric array");
    }
    glm::vec3 out{0.0f};
    for (size_t i = 0; i < 3u; ++i) {
        auto compRes =
            parseFiniteFloat(value.at(i), std::string(context) + "[" + std::to_string(i) + "]");
        if (!compRes) {
            return core::Result<glm::vec3>::err(compRes.error());
        }
        out[static_cast<glm::length_t>(i)] = compRes.value();
    }
    return core::Result<glm::vec3>::ok(out);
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
    return core::Result<std::string>::ok(value.get<std::string>());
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

[[nodiscard]] core::Result<void> validateArchiveVersion(const Json& root) {
    if (!root.contains("archiveVersion")) {
        return core::Result<void>::err("studio.json: missing required field 'archiveVersion'");
    }
    const Json& versionNode = root.at("archiveVersion");
    if (!versionNode.is_number_integer()) {
        return core::Result<void>::err("studio.json: field 'archiveVersion' must be an integer");
    }
    if (versionNode.is_number_unsigned()) {
        const uint64_t version = versionNode.get<uint64_t>();
        if (version != static_cast<uint64_t>(kArchiveVersion)) {
            return core::Result<void>::err("studio.json: unsupported archiveVersion " +
                                           std::to_string(version) + " (supported version is " +
                                           std::to_string(kArchiveVersion) + ")");
        }
        return core::Result<void>::ok();
    }
    const int64_t version = versionNode.get<int64_t>();
    if (version != static_cast<int64_t>(kArchiveVersion)) {
        return core::Result<void>::err("studio.json: unsupported archiveVersion " +
                                       std::to_string(version) + " (supported version is " +
                                       std::to_string(kArchiveVersion) + ")");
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
    transform.scale = transform.safeScale();
    return core::Result<core::Transform>::ok(transform);
}

struct ParsedStudioRenderSettings {
    scene::RenderSettings settings{};
    std::string environmentFile;
    std::string environmentName;
};

[[nodiscard]] core::Result<ParsedStudioRenderSettings> parseStudioRenderSettings(const Json& obj) {
    constexpr std::string_view kCtx = "renderSettings";
    if (!obj.is_object()) {
        return core::Result<ParsedStudioRenderSettings>::err(
            "renderSettings: expected a JSON object");
    }

    ParsedStudioRenderSettings parsed{};
    scene::RenderSettings& s = parsed.settings;

    if (auto res = readOptionalUInt32(obj, "width", s.width, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "height", s.height, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "samplesPerPixel", s.samplesPerPixel, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "maxDepth", s.maxDepth, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "backgroundColor", s.backgroundColor, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (obj.contains("samplePattern")) {
        auto strRes = parseString(obj.at("samplePattern"), "renderSettings.samplePattern");
        if (!strRes) {
            return core::Result<ParsedStudioRenderSettings>::err(strRes.error());
        }
        auto patternRes = samplePatternFromString(strRes.value(), "renderSettings.samplePattern");
        if (!patternRes) {
            return core::Result<ParsedStudioRenderSettings>::err(patternRes.error());
        }
        s.samplePattern = patternRes.value();
    }
    if (obj.contains("reconstructionFilter")) {
        auto strRes =
            parseString(obj.at("reconstructionFilter"), "renderSettings.reconstructionFilter");
        if (!strRes) {
            return core::Result<ParsedStudioRenderSettings>::err(strRes.error());
        }
        auto filterRes =
            reconstructionFilterFromString(strRes.value(), "renderSettings.reconstructionFilter");
        if (!filterRes) {
            return core::Result<ParsedStudioRenderSettings>::err(filterRes.error());
        }
        s.reconstructionFilter = filterRes.value();
    }
    if (auto res = readOptionalFloat(obj, "filterRadius", s.filterRadius, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "adaptiveSampling", s.adaptiveSampling, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "minAdaptiveSamples", s.minAdaptiveSamples, kCtx);
        !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "adaptiveThreshold", s.adaptiveThreshold, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "showSampleHeatmap", s.showSampleHeatmap, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableDof", s.enableDof, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "aperture", s.aperture, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "focusDistance", s.focusDistance, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "useSkyGradient", s.useSkyGradient, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalString(obj, "environmentFile", parsed.environmentFile, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalString(obj, "environmentName", parsed.environmentName, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "environmentIntensity", s.environmentIntensity, kCtx);
        !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "environmentRotationDeg", s.environmentRotationDeg, kCtx);
        !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "ambientStrength", s.ambientStrength, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableShadows", s.enableShadows, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableReflections", s.enableReflections, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableRefractions", s.enableRefractions, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableFog", s.enableFog, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "fogDensity", s.fogDensity, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "fogColor", s.fogColor, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "exposure", s.exposure, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "acesToneMap", s.acesToneMap, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "threadCount", s.threadCount, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "pathTracerBounces", s.pathTracerBounces, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "russianRouletteDepth", s.russianRouletteDepth, kCtx);
        !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "fireflyClamp", s.fireflyClamp, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res =
            readOptionalBool(obj, "enableNextEventEstimation", s.enableNextEventEstimation, kCtx);
        !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableHdriImportanceSampling",
                                    s.enableHdriImportanceSampling, kCtx);
        !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableDenoise", s.enableDenoise, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "denoiseStrength", s.denoiseStrength, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    s.denoiseStrength = std::clamp(s.denoiseStrength, 0.25f, 3.0f);
    if (auto res = readOptionalUInt32(obj, "denoisePasses", s.denoisePasses, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    s.denoisePasses = std::clamp(s.denoisePasses, 1u, 5u);
    s.environmentTextureId = core::TextureId{};
    return core::Result<ParsedStudioRenderSettings>::ok(std::move(parsed));
}

struct ParsedStudioCamera {
    scene::Camera camera{};
    std::string name = "Render Camera";
};

[[nodiscard]] core::Result<ParsedStudioCamera> parseStudioCamera(const Json& obj) {
    constexpr std::string_view kCtx = "renderCamera";
    if (!obj.is_object()) {
        return core::Result<ParsedStudioCamera>::err("renderCamera: expected a JSON object");
    }

    ParsedStudioCamera parsed{};
    scene::Camera& cam = parsed.camera;

    if (auto res = readOptionalString(obj, "name", parsed.name, kCtx); !res) {
        return core::Result<ParsedStudioCamera>::err(res.error());
    }
    if (parsed.name.empty()) {
        parsed.name = "Render Camera";
    }

    if (obj.contains("projection")) {
        auto strRes = parseString(obj.at("projection"), "renderCamera.projection");
        if (!strRes) {
            return core::Result<ParsedStudioCamera>::err(strRes.error());
        }
        auto projRes = projectionFromString(strRes.value(), "renderCamera.projection");
        if (!projRes) {
            return core::Result<ParsedStudioCamera>::err(projRes.error());
        }
        cam.projection = projRes.value();
    }
    if (auto res = readOptionalVec3(obj, "position", cam.position, kCtx); !res) {
        return core::Result<ParsedStudioCamera>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "target", cam.target, kCtx); !res) {
        return core::Result<ParsedStudioCamera>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "up", cam.up, kCtx); !res) {
        return core::Result<ParsedStudioCamera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "fovYDeg", cam.fovYDeg, kCtx); !res) {
        return core::Result<ParsedStudioCamera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "nearPlane", cam.nearPlane, kCtx); !res) {
        return core::Result<ParsedStudioCamera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "farPlane", cam.farPlane, kCtx); !res) {
        return core::Result<ParsedStudioCamera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "orthoHalfHeight", cam.orthoHalfHeight, kCtx); !res) {
        return core::Result<ParsedStudioCamera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "orthoNear", cam.orthoNear, kCtx); !res) {
        return core::Result<ParsedStudioCamera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "orthoFar", cam.orthoFar, kCtx); !res) {
        return core::Result<ParsedStudioCamera>::err(res.error());
    }
    return core::Result<ParsedStudioCamera>::ok(std::move(parsed));
}

struct MaterialOverride {
    uint32_t gltfMaterialIndex = 0u;
    core::MaterialId id{};
    glm::vec3 specular{1.0f, 1.0f, 1.0f};
    float shininess = 32.0f;
    float reflectivity = 0.0f;
};

struct ObjectOverride {
    uint32_t gltfNodeIndex = 0u;
    core::ObjectId id{};
    scene::PrimitiveType primitive = scene::PrimitiveType::Sphere;
    core::MeshId meshId{};
    core::MaterialId materialId{};
    std::string groupName;
    bool visible = true;
};

struct LightOverride {
    uint32_t gltfLightIndex = 0u;
    core::LightId id{};
    scene::LightType type = scene::LightType::Point;
    float radius = 0.0f;
    float angularRadiusDeg = 0.0f;
    float width = 2.0f;
    float height = 2.0f;
    bool doubleSided = false;
    bool enabled = true;
    core::Transform transform{};
};

[[nodiscard]] core::Result<MaterialOverride> parseMaterialOverride(const Json& obj, size_t index) {
    const std::string ctx = indexedContext("materials", index);
    if (!obj.is_object()) {
        return core::Result<MaterialOverride>::err(ctx + ": expected a JSON object");
    }
    if (!obj.contains("gltfMaterialIndex")) {
        return core::Result<MaterialOverride>::err(joinContext(ctx, "gltfMaterialIndex") +
                                                   ": missing required field");
    }

    MaterialOverride ov{};
    auto gltfIdxRes =
        parseUInt32(obj.at("gltfMaterialIndex"), joinContext(ctx, "gltfMaterialIndex"));
    if (!gltfIdxRes) {
        return core::Result<MaterialOverride>::err(gltfIdxRes.error());
    }
    ov.gltfMaterialIndex = gltfIdxRes.value();

    if (obj.contains("id")) {
        auto idRes = parseUInt64(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<MaterialOverride>::err(idRes.error());
        }
        ov.id = core::MaterialId{idRes.value()};
    }
    if (auto res = readOptionalVec3(obj, "specular", ov.specular, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "shininess", ov.shininess, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "reflectivity", ov.reflectivity, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    return core::Result<MaterialOverride>::ok(ov);
}

[[nodiscard]] core::Result<ObjectOverride> parseObjectOverride(const Json& obj, size_t index) {
    const std::string ctx = indexedContext("objects", index);
    if (!obj.is_object()) {
        return core::Result<ObjectOverride>::err(ctx + ": expected a JSON object");
    }
    if (!obj.contains("gltfNodeIndex")) {
        return core::Result<ObjectOverride>::err(joinContext(ctx, "gltfNodeIndex") +
                                                 ": missing required field");
    }
    if (!obj.contains("primitive")) {
        return core::Result<ObjectOverride>::err(joinContext(ctx, "primitive") +
                                                 ": missing required field");
    }

    ObjectOverride ov{};
    auto nodeIdxRes = parseUInt32(obj.at("gltfNodeIndex"), joinContext(ctx, "gltfNodeIndex"));
    if (!nodeIdxRes) {
        return core::Result<ObjectOverride>::err(nodeIdxRes.error());
    }
    ov.gltfNodeIndex = nodeIdxRes.value();

    if (obj.contains("id")) {
        auto idRes = parseUInt64(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<ObjectOverride>::err(idRes.error());
        }
        ov.id = core::ObjectId{idRes.value()};
    }

    auto primStrRes = parseString(obj.at("primitive"), joinContext(ctx, "primitive"));
    if (!primStrRes) {
        return core::Result<ObjectOverride>::err(primStrRes.error());
    }
    auto primRes = primitiveFromString(primStrRes.value(), joinContext(ctx, "primitive"));
    if (!primRes) {
        return core::Result<ObjectOverride>::err(primRes.error());
    }
    ov.primitive = primRes.value();

    if (obj.contains("meshId")) {
        auto meshIdRes = parseUInt64(obj.at("meshId"), joinContext(ctx, "meshId"));
        if (!meshIdRes) {
            return core::Result<ObjectOverride>::err(meshIdRes.error());
        }
        ov.meshId = core::MeshId{meshIdRes.value()};
    }
    if (obj.contains("materialId")) {
        auto matIdRes = parseUInt64(obj.at("materialId"), joinContext(ctx, "materialId"));
        if (!matIdRes) {
            return core::Result<ObjectOverride>::err(matIdRes.error());
        }
        ov.materialId = core::MaterialId{matIdRes.value()};
    }
    if (auto res = readOptionalString(obj, "groupName", ov.groupName, ctx); !res) {
        return core::Result<ObjectOverride>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "visible", ov.visible, ctx); !res) {
        return core::Result<ObjectOverride>::err(res.error());
    }
    return core::Result<ObjectOverride>::ok(std::move(ov));
}

[[nodiscard]] core::Result<LightOverride> parseLightOverride(const Json& obj, size_t index) {
    const std::string ctx = indexedContext("lights", index);
    if (!obj.is_object()) {
        return core::Result<LightOverride>::err(ctx + ": expected a JSON object");
    }
    if (!obj.contains("gltfLightIndex")) {
        return core::Result<LightOverride>::err(joinContext(ctx, "gltfLightIndex") +
                                                ": missing required field");
    }
    if (!obj.contains("type")) {
        return core::Result<LightOverride>::err(joinContext(ctx, "type") +
                                                ": missing required field");
    }

    LightOverride ov{};
    auto lightIdxRes = parseUInt32(obj.at("gltfLightIndex"), joinContext(ctx, "gltfLightIndex"));
    if (!lightIdxRes) {
        return core::Result<LightOverride>::err(lightIdxRes.error());
    }
    ov.gltfLightIndex = lightIdxRes.value();

    if (obj.contains("id")) {
        auto idRes = parseUInt64(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<LightOverride>::err(idRes.error());
        }
        ov.id = core::LightId{idRes.value()};
    }

    auto typeStrRes = parseString(obj.at("type"), joinContext(ctx, "type"));
    if (!typeStrRes) {
        return core::Result<LightOverride>::err(typeStrRes.error());
    }
    auto typeRes = lightTypeFromString(typeStrRes.value(), joinContext(ctx, "type"));
    if (!typeRes) {
        return core::Result<LightOverride>::err(typeRes.error());
    }
    ov.type = typeRes.value();

    if (auto res = readOptionalFloat(obj, "radius", ov.radius, ctx); !res) {
        return core::Result<LightOverride>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "angularRadiusDeg", ov.angularRadiusDeg, ctx); !res) {
        return core::Result<LightOverride>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "width", ov.width, ctx); !res) {
        return core::Result<LightOverride>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "height", ov.height, ctx); !res) {
        return core::Result<LightOverride>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "doubleSided", ov.doubleSided, ctx); !res) {
        return core::Result<LightOverride>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enabled", ov.enabled, ctx); !res) {
        return core::Result<LightOverride>::err(res.error());
    }
    if (obj.contains("transform")) {
        auto tRes = parseTransform(obj.at("transform"), joinContext(ctx, "transform"));
        if (!tRes) {
            return core::Result<LightOverride>::err(tRes.error());
        }
        ov.transform = tRes.value();
    } else {
        ov.transform.scale = ov.transform.safeScale();
    }
    return core::Result<LightOverride>::ok(ov);
}

template <typename Entity, typename IdType>
[[nodiscard]] core::Result<void> validateAndAssignIds(std::vector<Entity>& entities,
                                                      std::string_view kindName) {
    std::unordered_set<uint64_t> seenIds;
    seenIds.reserve(entities.size());
    uint64_t maxId = 0u;

    for (const auto& entity : entities) {
        if (!entity.id.valid()) {
            continue;
        }
        if (!seenIds.insert(entity.id.value).second) {
            return core::Result<void>::err("studio.json: duplicate " + std::string(kindName) +
                                           " id " + std::to_string(entity.id.value));
        }
        if (entity.id.value > maxId) {
            maxId = entity.id.value;
        }
    }

    for (auto& entity : entities) {
        if (!entity.id.valid()) {
            if (maxId == std::numeric_limits<uint64_t>::max()) {
                return core::Result<void>::err("studio.json: cannot allocate new " +
                                               std::string(kindName) + " id: uint64 overflow");
            }
            ++maxId;
            entity.id = IdType{maxId};
        }
    }
    return core::Result<void>::ok();
}

// -----------------------------------------------------------------------------
// In-Memory GLB Geometry & Texture Reconstruction Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] bool readAccessorElementFloats(const cgltf_accessor* accessor,
                                             std::vector<float>& out, size_t expectedComps) {
    if (accessor == nullptr || accessor->count == 0u) {
        return false;
    }
    const cgltf_size compCount = cgltf_num_components(accessor->type);
    if (compCount < expectedComps || compCount > 4u) {
        return false;
    }

    if (accessor->is_sparse != 0) {
        const cgltf_size totalFloats = accessor->count * compCount;
        std::vector<float> unpacked(static_cast<size_t>(totalFloats), 0.0f);
        if (cgltf_accessor_unpack_floats(accessor, unpacked.data(), totalFloats) != totalFloats) {
            return false;
        }
        out.resize(static_cast<size_t>(accessor->count) * expectedComps);
        for (cgltf_size i = 0; i < accessor->count; ++i) {
            for (size_t c = 0; c < expectedComps; ++c) {
                out[static_cast<size_t>(i) * expectedComps + c] =
                    unpacked[static_cast<size_t>(i * compCount) + c];
            }
        }
        return true;
    }

    out.resize(static_cast<size_t>(accessor->count) * expectedComps);
    float elem[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (cgltf_size i = 0; i < accessor->count; ++i) {
        if (cgltf_accessor_read_float(accessor, i, elem, compCount) == 0) {
            return false;
        }
        for (size_t c = 0; c < expectedComps; ++c) {
            out[static_cast<size_t>(i) * expectedComps + c] = elem[c];
        }
    }
    return true;
}

[[nodiscard]] core::Result<scene::TriangleMesh>
extractArchiveGltfPrimitive(const cgltf_mesh& gltfMesh, size_t primIdx,
                            std::string_view fallbackName) {
    if (primIdx >= gltfMesh.primitives_count) {
        return core::Result<scene::TriangleMesh>::err(
            "scene.glb: glTF mesh has no primitive at index " + std::to_string(primIdx));
    }

    const cgltf_primitive& prim = gltfMesh.primitives[primIdx];
    if (prim.type != cgltf_primitive_type_triangles) {
        return core::Result<scene::TriangleMesh>::err(
            "scene.glb: expected triangle primitive for mesh object");
    }

    const cgltf_accessor* posAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
    if (posAcc == nullptr || posAcc->count == 0u) {
        return core::Result<scene::TriangleMesh>::err(
            "scene.glb: mesh primitive is missing POSITION attribute");
    }
    if (posAcc->count > static_cast<cgltf_size>(std::numeric_limits<uint32_t>::max())) {
        return core::Result<scene::TriangleMesh>::err(
            "scene.glb: mesh primitive exceeds uint32 vertex limit");
    }

    const size_t vertexCount = static_cast<size_t>(posAcc->count);
    std::vector<float> posFloats;
    if (!readAccessorElementFloats(posAcc, posFloats, 3u)) {
        return core::Result<scene::TriangleMesh>::err(
            "scene.glb: failed to read POSITION accessor");
    }

    scene::TriangleMesh mesh{};
    if (gltfMesh.name != nullptr && gltfMesh.name[0] != '\0') {
        mesh.name = gltfMesh.name;
    } else if (!fallbackName.empty()) {
        mesh.name = std::string(fallbackName);
    } else {
        mesh.name = "Mesh";
    }
    mesh.sourcePath.clear();
    mesh.sourceSubmeshIndex = 0u;

    mesh.positions.reserve(vertexCount);
    for (size_t v = 0; v < vertexCount; ++v) {
        mesh.positions.emplace_back(finiteOr(posFloats[v * 3u + 0u], 0.0f),
                                    finiteOr(posFloats[v * 3u + 1u], 0.0f),
                                    finiteOr(posFloats[v * 3u + 2u], 0.0f));
    }

    if (const cgltf_accessor* normAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_normal, 0);
        normAcc != nullptr && normAcc->count == posAcc->count) {
        std::vector<float> normFloats;
        if (readAccessorElementFloats(normAcc, normFloats, 3u)) {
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
        if (readAccessorElementFloats(uvAcc, uvFloats, 2u)) {
            mesh.texCoords.reserve(vertexCount);
            for (size_t v = 0; v < vertexCount; ++v) {
                mesh.texCoords.emplace_back(finiteOr(uvFloats[v * 2u + 0u], 0.0f),
                                            finiteOr(uvFloats[v * 2u + 1u], 0.0f));
            }
            mesh.hasTexCoords = true;
        }
    }

    if (const cgltf_accessor* tanAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_tangent, 0);
        tanAcc != nullptr && tanAcc->count == posAcc->count) {
        std::vector<float> tanFloats;
        if (readAccessorElementFloats(tanAcc, tanFloats, 4u)) {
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
        return core::Result<scene::TriangleMesh>::err(
            "scene.glb: mesh primitive contains zero valid triangles");
    }

    mesh.finalize();
    return core::Result<scene::TriangleMesh>::ok(std::move(mesh));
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
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6u) + (h1 >> 2u));
    }
};

using GltfImageCache =
    std::unordered_map<GltfImageCacheKey, core::TextureId, GltfImageCacheKeyHash>;

[[nodiscard]] core::Result<core::TextureId>
decodeEmbeddedGltfTexture(const cgltf_data* data, const cgltf_texture* gltfTex,
                          scene::TextureColorSpace colorSpace, scene::Scene& scene,
                          GltfImageCache& imageCache) {
    if (gltfTex == nullptr || gltfTex->image == nullptr) {
        return core::Result<core::TextureId>::ok(core::TextureId{});
    }

    const cgltf_image* image = gltfTex->image;
    const GltfImageCacheKey cacheKey{image, colorSpace};
    if (const auto it = imageCache.find(cacheKey); it != imageCache.end()) {
        return core::Result<core::TextureId>::ok(it->second);
    }

    std::string texName;
    if (gltfTex->name != nullptr && gltfTex->name[0] != '\0') {
        texName = gltfTex->name;
    } else if (image->name != nullptr && image->name[0] != '\0') {
        texName = image->name;
    } else {
        const size_t imgIdx = static_cast<size_t>(cgltf_image_index(data, image));
        texName = "Texture " + std::to_string(imgIdx);
    }

    if (image->buffer_view == nullptr) {
        return core::Result<core::TextureId>::err("scene.glb: embedded texture '" + texName +
                                                  "' is missing a buffer_view");
    }

    const uint8_t* ptr = cgltf_buffer_view_data(image->buffer_view);
    const size_t byteLen = static_cast<size_t>(image->buffer_view->size);
    const bool boundsOk = ptr != nullptr && byteLen > 0u &&
                          (image->buffer_view->data != nullptr ||
                           (image->buffer_view->buffer != nullptr &&
                            image->buffer_view->offset <= image->buffer_view->buffer->size &&
                            image->buffer_view->size <=
                                image->buffer_view->buffer->size - image->buffer_view->offset));
    if (!boundsOk) {
        return core::Result<core::TextureId>::err("scene.glb: invalid buffer_view for texture '" +
                                                  texName + "'");
    }

    const std::span<const uint8_t> encodedSpan(ptr, byteLen);
    auto texRes = loadTextureFromMemory(encodedSpan, colorSpace, texName);
    if (!texRes) {
        return core::Result<core::TextureId>::err("scene.glb: failed to decode embedded texture '" +
                                                  texName + "': " + texRes.error());
    }

    scene::Texture texture = std::move(texRes).value();
    texture.sourcePath.clear();
    if (texture.encodedBytes.empty()) {
        const std::string_view hintMime =
            (image->mime_type != nullptr) ? std::string_view(image->mime_type) : std::string_view{};
        const std::string mime = detectImageMimeType(encodedSpan, hintMime);
        if (!mime.empty()) {
            texture.encodedBytes.assign(ptr, ptr + byteLen);
            texture.encodedMimeType = mime;
        }
    }

    const core::TextureId texId = scene.addTexture(std::move(texture));
    imageCache.emplace(cacheKey, texId);
    return core::Result<core::TextureId>::ok(texId);
}

// -----------------------------------------------------------------------------
// Binary File & ZIP Extraction Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] core::Result<std::vector<uint8_t>>
readArchiveFileBytes(const std::filesystem::path& path) {
    if (path.empty()) {
        return core::Result<std::vector<uint8_t>>::err("Archive file path cannot be empty");
    }

    const std::string utf8Path = RecentFiles::pathToUtf8(path);
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        if (ec) {
            return core::Result<std::vector<uint8_t>>::err("Failed to inspect archive file '" +
                                                           utf8Path + "': " + ec.message());
        }
        return core::Result<std::vector<uint8_t>>::err("Archive file does not exist: '" + utf8Path +
                                                       "'");
    }
    if (std::filesystem::is_directory(path, ec)) {
        return core::Result<std::vector<uint8_t>>::err(
            "Archive path is a directory, not a file: '" + utf8Path + "'");
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return core::Result<std::vector<uint8_t>>::err(
            "Failed to open archive file for reading: '" + utf8Path + "'");
    }

    const std::streampos endPos = in.tellg();
    if (endPos < 0) {
        return core::Result<std::vector<uint8_t>>::err("Failed to determine archive file size: '" +
                                                       utf8Path + "'");
    }

    const auto byteCount = static_cast<size_t>(endPos);
    if (byteCount == 0u) {
        return core::Result<std::vector<uint8_t>>::err("Archive file is empty: '" + utf8Path + "'");
    }

    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(byteCount);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in || in.gcount() != static_cast<std::streamsize>(bytes.size())) {
        return core::Result<std::vector<uint8_t>>::err("I/O error reading archive file: '" +
                                                       utf8Path + "'");
    }
    return core::Result<std::vector<uint8_t>>::ok(std::move(bytes));
}

[[nodiscard]] core::Result<std::vector<uint8_t>> extractZipEntry(mz_zip_archive& zip,
                                                                 const char* entryName) {
    mz_uint32 fileIndex = 0u;
    if (mz_zip_reader_locate_file_v2(&zip, entryName, nullptr, 0u, &fileIndex) == MZ_FALSE) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string("Archive is missing required entry '") + entryName + "'");
    }
    if (mz_zip_reader_is_file_a_directory(&zip, fileIndex) != MZ_FALSE) {
        return core::Result<std::vector<uint8_t>>::err(std::string("Archive entry '") + entryName +
                                                       "' is a directory, not a file");
    }

    size_t extractedSize = 0u;
    MzHeapPtr heapData(mz_zip_reader_extract_to_heap(&zip, fileIndex, &extractedSize, 0u));
    if (!heapData) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string("Failed to extract archive entry '") + entryName +
            "': " + mzErrorMessage(zip));
    }
    if (extractedSize == 0u) {
        return core::Result<std::vector<uint8_t>>::err(std::string("Archive entry '") + entryName +
                                                       "' is empty");
    }

    const auto* src = static_cast<const uint8_t*>(heapData.get());
    return core::Result<std::vector<uint8_t>>::ok(std::vector<uint8_t>(src, src + extractedSize));
}

[[nodiscard]] core::Result<void> writeBytesAtomically(const std::filesystem::path& path,
                                                      const void* data, size_t size) {
    if (path.empty()) {
        return core::Result<void>::err("Archive file path cannot be empty");
    }

    const std::string utf8Path = RecentFiles::pathToUtf8(path);
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec) || !path.has_filename()) {
        return core::Result<void>::err("Target archive path is a directory, not a file: '" +
                                       utf8Path + "'");
    }

    // Write to a sibling temporary file in the same directory so rename stays on one volume.
    std::filesystem::path tempPath = path;
    tempPath += ".tmp";

    {
        errno = 0;
        std::ofstream out(tempPath, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            const int errCode = errno;
            const std::string osReason =
                (errCode != 0) ? (": " + std::generic_category().message(errCode)) : std::string{};
            return core::Result<void>::err("Failed to open temporary archive file for writing: '" +
                                           RecentFiles::pathToUtf8(tempPath) + "'" + osReason);
        }

        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        out.flush();
        const bool writeOk = static_cast<bool>(out);
        out.close();

        if (!writeOk || out.fail()) {
            std::error_code removeEc;
            std::filesystem::remove(tempPath, removeEc);
            return core::Result<void>::err("Failed to write archive bytes to temporary file: '" +
                                           RecentFiles::pathToUtf8(tempPath) + "'");
        }
    }

    std::error_code renameEc;
    std::filesystem::rename(tempPath, path, renameEc);

#if defined(_WIN32)
    if (renameEc) {
        // Fallback for Windows filesystems where rename rejects an existing destination.
        // Use a RaySplitter-specific backup suffix so unrelated user .bak files are untouched.
        std::filesystem::path backupPath = path;
        backupPath += ".raysplitter.bak";
        std::error_code cleanupEc;
        std::filesystem::remove(backupPath, cleanupEc);

        std::error_code existsEc;
        const bool targetExisted = std::filesystem::exists(path, existsEc);
        bool movedToBackup = false;
        if (targetExisted && !existsEc) {
            std::error_code backupEc;
            std::filesystem::rename(path, backupPath, backupEc);
            if (!backupEc) {
                movedToBackup = true;
            }
        }

        renameEc.clear();
        std::filesystem::rename(tempPath, path, renameEc);
        if (!renameEc) {
            if (movedToBackup) {
                std::filesystem::remove(backupPath, cleanupEc);
            }
        } else if (movedToBackup) {
            std::filesystem::rename(backupPath, path, cleanupEc);
        }
    }
#endif

    if (renameEc) {
        std::error_code removeEc;
        std::filesystem::remove(tempPath, removeEc);
        return core::Result<void>::err("Failed to replace target archive file '" + utf8Path +
                                       "': " + renameEc.message());
    }

    return core::Result<void>::ok();
}

} // namespace

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------

core::Result<void> saveSceneArchiveToFile(const scene::Scene& scene,
                                          const std::filesystem::path& path) {
    try {
        if (path.empty()) {
            return core::Result<void>::err("Archive file path cannot be empty");
        }

        std::error_code ec;
        if (std::filesystem::is_directory(path, ec) || !path.has_filename()) {
            return core::Result<void>::err("Target archive path is a directory, not a file: '" +
                                           RecentFiles::pathToUtf8(path) + "'");
        }

        // 1. Serialize full scene geometry, PBR materials, embedded surface textures, lights, and
        //    camera into a standards-compliant glTF 2.0 binary payload (including hidden objects).
        auto glbRes = serializeSceneToGlb(scene, GlbExportOptions{.skipHiddenObjects = false});
        if (!glbRes) {
            return core::Result<void>::err("Failed to serialize scene.glb for archive: " +
                                           glbRes.error());
        }
        const GlbExportResult& glb = glbRes.value();
        if (glb.glbBytes.empty()) {
            return core::Result<void>::err("Failed to serialize scene.glb: empty GLB output");
        }

        // 2. Prepare optional environment map payload (original bytes, RGBE .hdr, or PNG).
        auto envRes = prepareEnvironmentEntry(scene);
        if (!envRes) {
            return core::Result<void>::err(envRes.error());
        }
        const std::optional<PreparedEnvironmentEntry>& envEntry = envRes.value();

        const std::string_view envFile =
            envEntry.has_value() ? std::string_view(envEntry->archiveFile) : std::string_view{};
        const std::string_view envName =
            envEntry.has_value() ? std::string_view(envEntry->displayName) : std::string_view{};

        // 3. Build compact versioned studio.json companion metadata.
        auto studioJsonRes = buildStudioJson(scene, glb, envFile, envName);
        if (!studioJsonRes) {
            return core::Result<void>::err(studioJsonRes.error());
        }
        const std::string& studioJson = studioJsonRes.value();

        // 4. Assemble the ZIP archive completely in memory (100% UTF-8 path safe on all OSes).
        const size_t estimatedSize = glb.glbBytes.size() +
                                     (envEntry.has_value() ? envEntry->bytes.size() : 0u) +
                                     studioJson.size() + 4096u;
        MzZipWriterGuard zipWriter;
        if (!zipWriter.initHeap(0u, estimatedSize)) {
            return core::Result<void>::err("Failed to initialize in-memory ZIP writer: " +
                                           mzErrorMessage(zipWriter.archive()));
        }

        if (mz_zip_writer_add_mem(&zipWriter.archive(), kGlbEntryName, glb.glbBytes.data(),
                                  glb.glbBytes.size(),
                                  static_cast<mz_uint>(MZ_NO_COMPRESSION)) == MZ_FALSE) {
            return core::Result<void>::err("Failed to add scene.glb to archive: " +
                                           mzErrorMessage(zipWriter.archive()));
        }

        if (envEntry.has_value()) {
            if (mz_zip_writer_add_mem(&zipWriter.archive(), envEntry->archiveFile.c_str(),
                                      envEntry->bytes.data(), envEntry->bytes.size(),
                                      envEntry->compressionLevel) == MZ_FALSE) {
                return core::Result<void>::err(
                    "Failed to add '" + envEntry->archiveFile +
                    "' to archive: " + mzErrorMessage(zipWriter.archive()));
            }
        }

        if (mz_zip_writer_add_mem(&zipWriter.archive(), kStudioJsonEntryName, studioJson.data(),
                                  studioJson.size(),
                                  static_cast<mz_uint>(MZ_DEFAULT_LEVEL)) == MZ_FALSE) {
            return core::Result<void>::err("Failed to add studio.json to archive: " +
                                           mzErrorMessage(zipWriter.archive()));
        }

        void* rawZipMem = nullptr;
        size_t zipByteSize = 0u;
        const mz_bool finalized =
            mz_zip_writer_finalize_heap_archive(&zipWriter.archive(), &rawZipMem, &zipByteSize);
        MzHeapPtr zipMem(rawZipMem);
        if (finalized == MZ_FALSE || !zipMem || zipByteSize == 0u) {
            return core::Result<void>::err("Failed to finalize ZIP archive: " +
                                           mzErrorMessage(zipWriter.archive()));
        }
        if (!zipWriter.end()) {
            return core::Result<void>::err("Failed to close ZIP writer cleanly");
        }

        return writeBytesAtomically(path, zipMem.get(), zipByteSize);
    } catch (const std::exception& ex) {
        return core::Result<void>::err(std::string("Failed to save scene archive: ") + ex.what());
    } catch (...) {
        return core::Result<void>::err("Unknown error saving scene archive");
    }
}

core::Result<scene::Scene> loadSceneArchiveFromFile(const std::filesystem::path& path) {
    try {
        // 1. Read archive file bytes and open in-memory ZIP reader.
        auto archiveBytesRes = readArchiveFileBytes(path);
        if (!archiveBytesRes) {
            return core::Result<scene::Scene>::err(archiveBytesRes.error());
        }
        const std::vector<uint8_t>& archiveBytes = archiveBytesRes.value();

        MzZipReaderGuard zipReader;
        if (!zipReader.initMem(archiveBytes.data(), archiveBytes.size())) {
            return core::Result<scene::Scene>::err("Failed to open RaySplitter archive '" +
                                                   RecentFiles::pathToUtf8(path) +
                                                   "': " + mzErrorMessage(zipReader.archive()));
        }

        // 2. Extract mandatory studio.json and scene.glb entries.
        auto studioBytesRes = extractZipEntry(zipReader.archive(), kStudioJsonEntryName);
        if (!studioBytesRes) {
            return core::Result<scene::Scene>::err(studioBytesRes.error());
        }
        auto glbBytesRes = extractZipEntry(zipReader.archive(), kGlbEntryName);
        if (!glbBytesRes) {
            return core::Result<scene::Scene>::err(glbBytesRes.error());
        }
        const std::vector<uint8_t>& studioBytes = studioBytesRes.value();
        // `glbBytes` must outlive `gltfData` because cgltf_load_buffers points into its BIN chunk.
        const std::vector<uint8_t>& glbBytes = glbBytesRes.value();

        // 3. Parse and validate studio.json.
        const Json root = Json::parse(studioBytes.begin(), studioBytes.end());
        if (!root.is_object()) {
            return core::Result<scene::Scene>::err("studio.json: root must be a JSON object");
        }
        if (auto verRes = validateArchiveVersion(root); !verRes) {
            return core::Result<scene::Scene>::err(verRes.error());
        }

        ParsedStudioRenderSettings studioSettings{};
        if (root.contains("renderSettings")) {
            auto settingsRes = parseStudioRenderSettings(root.at("renderSettings"));
            if (!settingsRes) {
                return core::Result<scene::Scene>::err(settingsRes.error());
            }
            studioSettings = std::move(settingsRes).value();
        }

        ParsedStudioCamera studioCamera{};
        if (root.contains("renderCamera")) {
            auto camRes = parseStudioCamera(root.at("renderCamera"));
            if (!camRes) {
                return core::Result<scene::Scene>::err(camRes.error());
            }
            studioCamera = std::move(camRes).value();
        }

        std::unordered_map<uint32_t, MaterialOverride> materialOverrides;
        if (root.contains("materials")) {
            const Json& matArray = root.at("materials");
            if (!matArray.is_array()) {
                return core::Result<scene::Scene>::err(
                    "studio.json: field 'materials' must be a JSON array");
            }
            materialOverrides.reserve(matArray.size());
            for (size_t i = 0; i < matArray.size(); ++i) {
                auto ovRes = parseMaterialOverride(matArray.at(i), i);
                if (!ovRes) {
                    return core::Result<scene::Scene>::err(ovRes.error());
                }
                const MaterialOverride ov = ovRes.value();
                if (!materialOverrides.emplace(ov.gltfMaterialIndex, ov).second) {
                    return core::Result<scene::Scene>::err(
                        "studio.json: duplicate gltfMaterialIndex " +
                        std::to_string(ov.gltfMaterialIndex));
                }
            }
        }

        std::vector<ObjectOverride> objectOverrides;
        if (root.contains("objects")) {
            const Json& objArray = root.at("objects");
            if (!objArray.is_array()) {
                return core::Result<scene::Scene>::err(
                    "studio.json: field 'objects' must be a JSON array");
            }
            objectOverrides.reserve(objArray.size());
            for (size_t i = 0; i < objArray.size(); ++i) {
                auto ovRes = parseObjectOverride(objArray.at(i), i);
                if (!ovRes) {
                    return core::Result<scene::Scene>::err(ovRes.error());
                }
                objectOverrides.push_back(std::move(ovRes).value());
            }
        }

        std::vector<LightOverride> lightOverrides;
        if (root.contains("lights")) {
            const Json& lightArray = root.at("lights");
            if (!lightArray.is_array()) {
                return core::Result<scene::Scene>::err(
                    "studio.json: field 'lights' must be a JSON array");
            }
            lightOverrides.reserve(lightArray.size());
            for (size_t i = 0; i < lightArray.size(); ++i) {
                auto ovRes = parseLightOverride(lightArray.at(i), i);
                if (!ovRes) {
                    return core::Result<scene::Scene>::err(ovRes.error());
                }
                lightOverrides.push_back(std::move(ovRes).value());
            }
        }

        // 4. Parse and validate scene.glb completely in memory via cgltf.
        cgltf_options gltfOptions{};
        cgltf_data* rawGltfData = nullptr;
        const cgltf_result parseRes =
            cgltf_parse(&gltfOptions, glbBytes.data(), glbBytes.size(), &rawGltfData);
        if (parseRes != cgltf_result_success || rawGltfData == nullptr) {
            return core::Result<scene::Scene>::err("Failed to parse scene.glb: " +
                                                   std::string(cgltfResultToString(parseRes)));
        }
        CgltfDataPtr gltfData(rawGltfData);

        const cgltf_result bufRes = cgltf_load_buffers(&gltfOptions, gltfData.get(), nullptr);
        if (bufRes != cgltf_result_success) {
            return core::Result<scene::Scene>::err("Failed to load scene.glb buffers: " +
                                                   std::string(cgltfResultToString(bufRes)));
        }

        const cgltf_result valRes = cgltf_validate(gltfData.get());
        if (valRes != cgltf_result_success) {
            return core::Result<scene::Scene>::err("Invalid scene.glb payload: " +
                                                   std::string(cgltfResultToString(valRes)));
        }

        for (const auto& entry : materialOverrides) {
            const uint32_t gltfMatIdx = entry.first;
            if (static_cast<size_t>(gltfMatIdx) >= gltfData->materials_count) {
                return core::Result<scene::Scene>::err(
                    "studio.json: gltfMaterialIndex " + std::to_string(gltfMatIdx) +
                    " out of range (scene.glb has " + std::to_string(gltfData->materials_count) +
                    " materials)");
            }
        }

        // 5. Reconstruct Scene.
        scene::Scene scene;
        const std::vector<scene::Material> initialMaterials = scene.materials();
        scene.objects().clear();
        scene.materials().clear();
        scene.lights().clear();

        // 5a. Reconstruct materials & embedded surface textures (deduplicated per
        // image+colorSpace).
        GltfImageCache imageCache;
        std::vector<scene::Material> parsedMaterials;
        parsedMaterials.reserve(static_cast<size_t>(gltfData->materials_count));

        for (size_t matIdx = 0; matIdx < gltfData->materials_count; ++matIdx) {
            const cgltf_material& gltfMat = gltfData->materials[matIdx];
            scene::Material mat{};
            mat.name = (gltfMat.name != nullptr && gltfMat.name[0] != '\0')
                           ? std::string(gltfMat.name)
                           : ("Material " + std::to_string(matIdx));

            if (gltfMat.has_pbr_metallic_roughness != 0) {
                const cgltf_pbr_metallic_roughness& pbr = gltfMat.pbr_metallic_roughness;
                mat.albedo = clampFiniteVec3(pbr.base_color_factor, 0.0f, 1.0f, glm::vec3{1.0f});
                mat.metallic = clampFinite(pbr.metallic_factor, 0.0f, 1.0f, 0.0f);
                mat.roughness = clampFinite(pbr.roughness_factor, 0.0f, 1.0f, 0.5f);

                if (pbr.base_color_texture.texture != nullptr) {
                    auto texRes = decodeEmbeddedGltfTexture(
                        gltfData.get(), pbr.base_color_texture.texture,
                        scene::TextureColorSpace::Srgb, scene, imageCache);
                    if (!texRes) {
                        return core::Result<scene::Scene>::err(texRes.error());
                    }
                    mat.albedoTextureId = texRes.value();
                }
                if (pbr.metallic_roughness_texture.texture != nullptr) {
                    auto texRes = decodeEmbeddedGltfTexture(
                        gltfData.get(), pbr.metallic_roughness_texture.texture,
                        scene::TextureColorSpace::Linear, scene, imageCache);
                    if (!texRes) {
                        return core::Result<scene::Scene>::err(texRes.error());
                    }
                    mat.metallicRoughnessTextureId = texRes.value();
                }
            }

            if (gltfMat.normal_texture.texture != nullptr) {
                auto texRes =
                    decodeEmbeddedGltfTexture(gltfData.get(), gltfMat.normal_texture.texture,
                                              scene::TextureColorSpace::Linear, scene, imageCache);
                if (!texRes) {
                    return core::Result<scene::Scene>::err(texRes.error());
                }
                mat.normalTextureId = texRes.value();
                mat.normalStrength = clampFinite(gltfMat.normal_texture.scale, 0.0f, 4.0f, 1.0f);
            }

            mat.emission = glm::vec3{
                std::max(0.0f, finiteOr(gltfMat.emissive_factor[0], 0.0f)),
                std::max(0.0f, finiteOr(gltfMat.emissive_factor[1], 0.0f)),
                std::max(0.0f, finiteOr(gltfMat.emissive_factor[2], 0.0f)),
            };
            if (gltfMat.has_emissive_strength != 0) {
                mat.emissiveStrength =
                    std::max(0.0f, finiteOr(gltfMat.emissive_strength.emissive_strength, 1.0f));
            }
            if (gltfMat.emissive_texture.texture != nullptr) {
                auto texRes =
                    decodeEmbeddedGltfTexture(gltfData.get(), gltfMat.emissive_texture.texture,
                                              scene::TextureColorSpace::Srgb, scene, imageCache);
                if (!texRes) {
                    return core::Result<scene::Scene>::err(texRes.error());
                }
                mat.emissiveTextureId = texRes.value();
            }

            if (gltfMat.has_transmission != 0) {
                mat.transmission =
                    clampFinite(gltfMat.transmission.transmission_factor, 0.0f, 1.0f, 0.0f);
            }
            if (gltfMat.has_ior != 0 && std::isfinite(gltfMat.ior.ior) && gltfMat.ior.ior >= 1.0f) {
                mat.ior = std::clamp(gltfMat.ior.ior, 1.0f, 3.0f);
            }
            if (gltfMat.has_anisotropy != 0) {
                mat.anisotropy =
                    clampFinite(gltfMat.anisotropy.anisotropy_strength, 0.0f, 1.0f, 0.0f);
                float rotDeg =
                    finiteOr(gltfMat.anisotropy.anisotropy_rotation, 0.0f) * core::kRadToDeg;
                if (rotDeg < 0.0f) {
                    rotDeg = std::fmod(rotDeg, 360.0f);
                    if (rotDeg < 0.0f) {
                        rotDeg += 360.0f;
                    }
                }
                mat.anisotropyRotationDeg = rotDeg;
            }
            if (gltfMat.has_clearcoat != 0) {
                mat.clearcoat = clampFinite(gltfMat.clearcoat.clearcoat_factor, 0.0f, 1.0f, 0.0f);
                mat.clearcoatRoughness =
                    clampFinite(gltfMat.clearcoat.clearcoat_roughness_factor, 0.01f, 1.0f, 0.05f);
            }
            if (gltfMat.has_volume != 0) {
                mat.volumeAttenuationColor =
                    clampFiniteVec3(gltfMat.volume.attenuation_color, 0.0f, 1.0f, glm::vec3{1.0f});
                const float attDist = gltfMat.volume.attenuation_distance;
                mat.volumeAttenuationDistance = (std::isfinite(attDist) && attDist > 0.0f &&
                                                 attDist < 0.5f * std::numeric_limits<float>::max())
                                                    ? attDist
                                                    : 0.0f;
            }

            if (const auto ovIt = materialOverrides.find(static_cast<uint32_t>(matIdx));
                ovIt != materialOverrides.end()) {
                mat.id = ovIt->second.id;
                mat.specular = ovIt->second.specular;
                mat.shininess = ovIt->second.shininess;
                mat.reflectivity = ovIt->second.reflectivity;
            } else {
                // Fallback Whitted parameters if studio.json omitted an override entry.
                const float r = std::clamp(mat.roughness, 0.04f, 1.0f);
                const float r4 = r * r * r * r;
                mat.shininess = std::clamp(2.0f / std::max(r4, 0.004f) - 2.0f, 4.0f, 512.0f);
                mat.specular = glm::mix(glm::vec3{0.35f}, mat.albedo, mat.metallic);
                const float metalRefl = mat.metallic * (1.0f - mat.roughness);
                const float dielectricRefl =
                    (1.0f - mat.metallic) * 0.08f * (1.0f - mat.roughness) * (1.0f - mat.roughness);
                mat.reflectivity = std::clamp(metalRefl + dielectricRefl, 0.0f, 0.95f);
            }

            parsedMaterials.push_back(std::move(mat));
        }

        if (auto idRes = validateAndAssignIds<scene::Material, core::MaterialId>(parsedMaterials,
                                                                                 "material");
            !idRes) {
            return core::Result<scene::Scene>::err(idRes.error());
        }

        std::unordered_map<const cgltf_material*, core::MaterialId> gltfMatPtrToId;
        gltfMatPtrToId.reserve(parsedMaterials.size());
        for (size_t matIdx = 0; matIdx < parsedMaterials.size(); ++matIdx) {
            const core::MaterialId assignedId =
                scene.addMaterialWithId(std::move(parsedMaterials[matIdx]));
            gltfMatPtrToId.emplace(&gltfData->materials[matIdx], assignedId);
        }

        if (scene.materials().empty()) {
            for (const auto& fallbackMat : initialMaterials) {
                scene.addMaterialWithId(fallbackMat);
            }
        }
        const core::MaterialId defaultMaterialId =
            scene.materials().empty() ? core::MaterialId{1} : scene.materials().front().id;

        // 5b. Reconstruct objects and deduplicated triangle meshes (analytic primitives stay
        // exact).
        std::unordered_set<core::MeshId> loadedMeshIds;
        std::unordered_map<const cgltf_mesh*, core::MeshId> fallbackMeshCache;
        std::vector<scene::SceneObject> parsedObjects;
        parsedObjects.reserve(objectOverrides.size());

        for (const ObjectOverride& ov : objectOverrides) {
            if (static_cast<size_t>(ov.gltfNodeIndex) >= gltfData->nodes_count) {
                return core::Result<scene::Scene>::err(
                    "studio.json: gltfNodeIndex " + std::to_string(ov.gltfNodeIndex) +
                    " out of range (scene.glb has " + std::to_string(gltfData->nodes_count) +
                    " nodes)");
            }

            const cgltf_node* node = &gltfData->nodes[ov.gltfNodeIndex];
            cgltf_float rawWorld[16];
            cgltf_node_transform_world(node, rawWorld);
            core::Transform worldTransform =
                core::Transform::fromMatrix(cgltfMatrixToGlm(rawWorld));
            worldTransform.scale = worldTransform.safeScale();

            scene::SceneObject obj{};
            obj.id = ov.id;
            obj.name = (node->name != nullptr && node->name[0] != '\0')
                           ? std::string(node->name)
                           : std::string(scene::primitiveTypeName(ov.primitive));
            obj.groupName = ov.groupName;
            obj.primitive = ov.primitive;
            obj.transform = worldTransform;
            obj.visible = ov.visible;

            if (ov.materialId.valid()) {
                obj.materialId = ov.materialId;
            } else if (node->mesh != nullptr && node->mesh->primitives_count > 0u &&
                       node->mesh->primitives[0].material != nullptr) {
                const auto it = gltfMatPtrToId.find(node->mesh->primitives[0].material);
                obj.materialId = (it != gltfMatPtrToId.end()) ? it->second : defaultMaterialId;
            } else {
                obj.materialId = defaultMaterialId;
            }

            if (ov.primitive == scene::PrimitiveType::Mesh) {
                if (node->mesh == nullptr || node->mesh->primitives_count == 0u) {
                    return core::Result<scene::Scene>::err("scene.glb: mesh object node " +
                                                           std::to_string(ov.gltfNodeIndex) +
                                                           " has no mesh geometry");
                }

                if (ov.meshId.valid()) {
                    if (loadedMeshIds.find(ov.meshId) == loadedMeshIds.end()) {
                        auto meshRes = extractArchiveGltfPrimitive(*node->mesh, 0u, obj.name);
                        if (!meshRes) {
                            return core::Result<scene::Scene>::err(meshRes.error());
                        }
                        scene::TriangleMesh mesh = std::move(meshRes).value();
                        mesh.id = ov.meshId;
                        mesh.sourcePath.clear();
                        scene.addMeshWithId(
                            std::make_shared<const scene::TriangleMesh>(std::move(mesh)));
                        loadedMeshIds.insert(ov.meshId);
                    }
                    obj.meshId = ov.meshId;
                } else {
                    if (const auto it = fallbackMeshCache.find(node->mesh);
                        it != fallbackMeshCache.end()) {
                        obj.meshId = it->second;
                    } else {
                        auto meshRes = extractArchiveGltfPrimitive(*node->mesh, 0u, obj.name);
                        if (!meshRes) {
                            return core::Result<scene::Scene>::err(meshRes.error());
                        }
                        const core::MeshId newMeshId = scene.addMesh(std::move(meshRes).value());
                        fallbackMeshCache.emplace(node->mesh, newMeshId);
                        obj.meshId = newMeshId;
                    }
                }
            } else {
                obj.meshId = core::MeshId{};
            }

            parsedObjects.push_back(std::move(obj));
        }

        if (auto idRes =
                validateAndAssignIds<scene::SceneObject, core::ObjectId>(parsedObjects, "object");
            !idRes) {
            return core::Result<scene::Scene>::err(idRes.error());
        }
        for (auto& obj : parsedObjects) {
            scene.addObjectWithId(std::move(obj));
        }

        // 5c. Reconstruct lights from KHR_lights_punctual + studio.json physical overrides.
        std::vector<scene::Light> parsedLights;
        parsedLights.reserve(lightOverrides.size());

        for (const LightOverride& ov : lightOverrides) {
            if (static_cast<size_t>(ov.gltfLightIndex) >= gltfData->lights_count) {
                return core::Result<scene::Scene>::err(
                    "studio.json: gltfLightIndex " + std::to_string(ov.gltfLightIndex) +
                    " out of range (scene.glb has " + std::to_string(gltfData->lights_count) +
                    " lights)");
            }

            const cgltf_light& gltfLight = gltfData->lights[ov.gltfLightIndex];
            scene::Light light{};
            light.id = ov.id;
            light.name = (gltfLight.name != nullptr && gltfLight.name[0] != '\0')
                             ? std::string(gltfLight.name)
                             : (std::string(scene::lightTypeName(ov.type)) + " Light");
            light.type = ov.type;
            light.color = glm::vec3{
                std::max(0.0f, finiteOr(gltfLight.color[0], 1.0f)),
                std::max(0.0f, finiteOr(gltfLight.color[1], 1.0f)),
                std::max(0.0f, finiteOr(gltfLight.color[2], 1.0f)),
            };
            light.intensity = std::max(0.0f, finiteOr(gltfLight.intensity, 1.0f));
            light.radius = ov.radius;
            light.angularRadiusDeg = ov.angularRadiusDeg;
            light.width = ov.width;
            light.height = ov.height;
            light.doubleSided = ov.doubleSided;
            light.enabled = ov.enabled;
            light.transform = ov.transform;
            parsedLights.push_back(std::move(light));
        }

        if (auto idRes = validateAndAssignIds<scene::Light, core::LightId>(parsedLights, "light");
            !idRes) {
            return core::Result<scene::Scene>::err(idRes.error());
        }
        for (auto& light : parsedLights) {
            scene.addLightWithId(std::move(light));
        }

        // 5d. Restore Render Camera, Render Settings, and optional embedded environment map.
        scene.renderCamera() = studioCamera.camera;
        scene.renderCameraName() = std::move(studioCamera.name);
        scene.renderSettings() = studioSettings.settings;

        if (!studioSettings.environmentFile.empty()) {
            auto envBytesRes =
                extractZipEntry(zipReader.archive(), studioSettings.environmentFile.c_str());
            if (!envBytesRes) {
                return core::Result<scene::Scene>::err(envBytesRes.error());
            }
            const std::vector<uint8_t>& envBytes = envBytesRes.value();

            const std::string detectedMime =
                detectImageMimeType(envBytes, {}, studioSettings.environmentFile);
            const bool isHdr = (detectedMime == "image/vnd.radiance") ||
                               toLowerAscii(studioSettings.environmentFile).ends_with(".hdr");
            const scene::TextureColorSpace envCs =
                isHdr ? scene::TextureColorSpace::HdrFloat : scene::TextureColorSpace::Srgb;
            const std::string envDisplayName = !studioSettings.environmentName.empty()
                                                   ? studioSettings.environmentName
                                                   : studioSettings.environmentFile;

            auto envTexRes = loadTextureFromMemory(envBytes, envCs, envDisplayName);
            if (!envTexRes) {
                return core::Result<scene::Scene>::err(
                    "Failed to decode embedded environment map '" + studioSettings.environmentFile +
                    "': " + envTexRes.error());
            }

            scene::Texture envTex = std::move(envTexRes).value();
            envTex.sourcePath.clear();
            if (envTex.encodedBytes.empty() && !detectedMime.empty()) {
                envTex.encodedBytes = envBytes;
                envTex.encodedMimeType = detectedMime;
            }
            scene.renderSettings().environmentTextureId = scene.addTexture(std::move(envTex));
        }

        scene.syncIdCounters();
        return core::Result<scene::Scene>::ok(std::move(scene));
    } catch (const std::exception& ex) {
        return core::Result<scene::Scene>::err(std::string("Failed to load scene archive: ") +
                                               ex.what());
    } catch (...) {
        return core::Result<scene::Scene>::err("Unknown error loading scene archive");
    }
}

bool hasRaySplitterArchiveExtension(const std::filesystem::path& path) {
    const std::string ext = toLowerAscii(RecentFiles::pathToUtf8(path.extension()));
    return ext == ".raysplitter";
}

core::Result<void> saveProjectToFile(const scene::Scene& scene, const std::filesystem::path& path) {
    if (hasRaySplitterArchiveExtension(path)) {
        return saveSceneArchiveToFile(scene, path);
    }
    return saveSceneToFile(scene, path);
}

core::Result<scene::Scene> loadProjectFromFile(const std::filesystem::path& path) {
    if (hasRaySplitterArchiveExtension(path)) {
        return loadSceneArchiveFromFile(path);
    }
    return loadSceneFromFile(path);
}

} // namespace rs::io
