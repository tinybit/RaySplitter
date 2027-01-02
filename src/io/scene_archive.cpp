#include "io/scene_archive.hpp"

#include "core/math.hpp"
#include "io/gltf_export.hpp"
#include "io/io_utils.hpp"
#include "io/scene_json.hpp"
#include "io/texture_io.hpp"

#include <algorithm>
#include <array>
#include <bit>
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

#ifndef STBI_NO_STDIO
#define STBI_NO_STDIO
#endif
#ifndef STBI_WRITE_NO_STDIO
#define STBI_WRITE_NO_STDIO
#endif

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
#include <stb_image.h>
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

static_assert(sizeof(float) == sizeof(uint32_t), "IEEE-754 32-bit float required for .rsf32");

constexpr int kArchiveVersion = 1;
constexpr const char* kGlbEntryName = "scene.glb";
constexpr const char* kStudioJsonEntryName = "studio.json";
constexpr uint32_t kRgbaChannels = 4u;
constexpr uint32_t kMaxThreadCount = 256u;
constexpr std::array<uint8_t, 8> kRsf32Magic = {'R', 'S', 'F', '3', '2', 'R', 'G', 'B'};
constexpr size_t kRsf32HeaderBytes = 16u;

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

/// Validates `tex.encodedBytes` strictly from magic bytes and image header dimensions matching
/// `tex.width x tex.height` and `tex.isHdr()`, ignoring caller MIME hints when inconsistent.
[[nodiscard]] std::string_view validateConsistentEncodedBytes(const scene::Texture& tex) noexcept {
    if (tex.encodedBytes.empty() ||
        tex.encodedBytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return {};
    }
    const std::string_view magicMime = detectImageMimeFromMagic(tex.encodedBytes);
    if (magicMime.empty()) {
        return {};
    }
    const bool isRadiance = (magicMime == "image/vnd.radiance");
    if (tex.isHdr() != isRadiance) {
        return {};
    }
    int probeW = 0;
    int probeH = 0;
    int probeComp = 0;
    if (stbi_info_from_memory(tex.encodedBytes.data(), static_cast<int>(tex.encodedBytes.size()),
                              &probeW, &probeH, &probeComp) == 0) {
        return {};
    }
    if (probeW <= 0 || probeH <= 0 || static_cast<uint32_t>(probeW) != tex.width ||
        static_cast<uint32_t>(probeH) != tex.height) {
        return {};
    }
    return magicMime;
}

[[nodiscard]] std::string_view textureColorSpaceToString(scene::TextureColorSpace cs) noexcept {
    switch (cs) {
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
    if (lower == "hdr_float") {
        return core::Result<scene::TextureColorSpace>::ok(scene::TextureColorSpace::HdrFloat);
    }
    return core::Result<scene::TextureColorSpace>::err(
        std::string(context) + ": unknown texture color space '" + sanitizeUtf8(text) + "'");
}

void appendU32Le(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24u) & 0xFFu));
}

[[nodiscard]] uint32_t readU32Le(const uint8_t* ptr) noexcept {
    return static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8u) |
           (static_cast<uint32_t>(ptr[2]) << 16u) | (static_cast<uint32_t>(ptr[3]) << 24u);
}

[[nodiscard]] core::Result<std::vector<uint8_t>>
encodeHdrFloatToRsf32(const scene::Texture& texture) {
    if (texture.width == 0u || texture.height == 0u || texture.width > kMaxImageDimension ||
        texture.height > kMaxImageDimension) {
        return core::Result<std::vector<uint8_t>>::err(
            "HDR float32 texture dimensions out of range");
    }

    const uint64_t pixelCount =
        static_cast<uint64_t>(texture.width) * static_cast<uint64_t>(texture.height);
    const uint64_t floatCount = pixelCount * 3u;
    const uint64_t payloadBytes = floatCount * sizeof(float);
    const uint64_t totalBytes = static_cast<uint64_t>(kRsf32HeaderBytes) + payloadBytes;
    if (totalBytes > static_cast<uint64_t>(kMaxZipEntryBytes) ||
        totalBytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return core::Result<std::vector<uint8_t>>::err(
            "HDR float32 raw payload exceeds archive entry size limit");
    }
    if (texture.rgbFloat.size() < static_cast<size_t>(floatCount)) {
        return core::Result<std::vector<uint8_t>>::err(
            "HDR float32 texture rgbFloat buffer is undersized");
    }

    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(totalBytes));
    out.insert(out.end(), kRsf32Magic.begin(), kRsf32Magic.end());
    appendU32Le(out, texture.width);
    appendU32Le(out, texture.height);

    const float* src = texture.rgbFloat.data();
    for (uint64_t i = 0; i < floatCount; ++i) {
        const float v = std::isfinite(src[i]) ? std::max(0.0f, src[i]) : 0.0f;
        appendU32Le(out, std::bit_cast<uint32_t>(v));
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(out));
}

[[nodiscard]] core::Result<scene::Texture> decodeRsf32Texture(std::span<const uint8_t> bytes,
                                                              std::string_view displayName) {
    if (bytes.size() < kRsf32HeaderBytes ||
        std::memcmp(bytes.data(), kRsf32Magic.data(), kRsf32Magic.size()) != 0) {
        return core::Result<scene::Texture>::err("Invalid .rsf32 float32 HDR texture header");
    }

    const uint32_t width = readU32Le(bytes.data() + 8u);
    const uint32_t height = readU32Le(bytes.data() + 12u);
    if (width == 0u || height == 0u || width > kMaxImageDimension || height > kMaxImageDimension) {
        return core::Result<scene::Texture>::err("Invalid .rsf32 float32 HDR texture dimensions (" +
                                                 std::to_string(width) + "x" +
                                                 std::to_string(height) + ")");
    }

    const uint64_t pixelCount = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    const uint64_t floatCount = pixelCount * 3u;
    const uint64_t expectedBytes =
        static_cast<uint64_t>(kRsf32HeaderBytes) + floatCount * sizeof(float);
    if (static_cast<uint64_t>(bytes.size()) != expectedBytes) {
        return core::Result<scene::Texture>::err(
            "Truncated or oversized .rsf32 float32 HDR texture payload");
    }

    scene::Texture tex{};
    tex.name = displayName.empty() ? std::string("Texture") : sanitizeUtf8(displayName);
    tex.sourcePath.clear();
    tex.colorSpace = scene::TextureColorSpace::HdrFloat;
    tex.width = width;
    tex.height = height;
    tex.rgbFloat.resize(static_cast<size_t>(floatCount));

    const uint8_t* ptr = bytes.data() + kRsf32HeaderBytes;
    for (uint64_t i = 0; i < floatCount; ++i) {
        const float v = std::bit_cast<float>(readU32Le(ptr + static_cast<size_t>(i) * 4u));
        tex.rgbFloat[static_cast<size_t>(i)] = std::isfinite(v) ? std::max(0.0f, v) : 0.0f;
    }

    return core::Result<scene::Texture>::ok(std::move(tex));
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
        std::string(context) + ": unknown reconstruction filter '" + std::string(text) + "'");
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
            "Cannot encode LDR texture with zero dimensions");
    }

    const uint64_t stride64 =
        static_cast<uint64_t>(texture.width) * static_cast<uint64_t>(kRgbaChannels);
    const uint64_t filteredBytes = (stride64 + 1u) * static_cast<uint64_t>(texture.height);
    if (texture.width > kMaxImageDimension || texture.height > kMaxImageDimension ||
        filteredBytes > kMaxPngFilteredBytes) {
        return core::Result<std::vector<uint8_t>>::err(
            "Texture dimensions exceed safe PNG encoder limits");
    }

    const uint64_t pixelCount =
        static_cast<uint64_t>(texture.width) * static_cast<uint64_t>(texture.height);
    const uint64_t requiredBytes64 = pixelCount * static_cast<uint64_t>(kRgbaChannels);
    if (requiredBytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        texture.rgba8.size() < static_cast<size_t>(requiredBytes64)) {
        return core::Result<std::vector<uint8_t>>::err("Texture rgba8 buffer is undersized");
    }

    std::vector<uint8_t> pngBytes;
    MemoryPngWriteContext ctx{&pngBytes, false};
    const int encodedOk =
        stbi_write_png_to_func(&writePngToVectorCallback, &ctx, static_cast<int>(texture.width),
                               static_cast<int>(texture.height), static_cast<int>(kRgbaChannels),
                               texture.rgba8.data(), static_cast<int>(stride64));
    if (encodedOk == 0 || ctx.failed || pngBytes.empty()) {
        return core::Result<std::vector<uint8_t>>::err("Failed to encode texture to PNG");
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(pngBytes));
}

struct PreparedZipPayload {
    std::string archiveFile;
    std::vector<uint8_t> bytes;
    mz_uint compressionLevel = MZ_NO_COMPRESSION;
};

struct PreparedEnvironmentEntry {
    core::TextureId textureId{};
    std::string archiveFile;
    std::string rawFile;
    std::string displayName;
    std::vector<uint8_t> bytes;
    mz_uint compressionLevel = MZ_NO_COMPRESSION;
    std::vector<uint8_t> rawBytes;
};

struct PreparedTextureCatalogItem {
    core::TextureId id{};
    std::string name;
    scene::TextureColorSpace colorSpace = scene::TextureColorSpace::Srgb;
    std::optional<uint32_t> gltfImageIndex;
    std::string archiveFile;
    std::string rawFile;
};

struct PreparedTextureAssets {
    std::vector<PreparedTextureCatalogItem> catalog;
    std::vector<PreparedZipPayload> extraEntries;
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
    entry.textureId = envTex->id;
    entry.displayName = sanitizeUtf8(envTex->name);

    // Strictly validate original encoded bytes via magic header + matching dimensions before reuse.
    const std::string_view validMime = validateConsistentEncodedBytes(*envTex);
    if (!validMime.empty()) {
        if (validMime == "image/vnd.radiance") {
            entry.archiveFile = "environment.hdr";
            entry.bytes = envTex->encodedBytes;
            entry.compressionLevel = static_cast<mz_uint>(MZ_DEFAULT_LEVEL);
            return core::Result<std::optional<PreparedEnvironmentEntry>>::ok(std::move(entry));
        }
        if (validMime == "image/jpeg") {
            entry.archiveFile = "environment.jpg";
            entry.bytes = envTex->encodedBytes;
            entry.compressionLevel = static_cast<mz_uint>(MZ_NO_COMPRESSION);
            return core::Result<std::optional<PreparedEnvironmentEntry>>::ok(std::move(entry));
        }
        if (validMime == "image/png") {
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

        // Also store lossless float32 raw payload alongside environment.hdr so procedural HDRIs
        // with small channels (< 1e-5) round-trip bit-exact while keeping .hdr compatibility.
        auto rsfRes = encodeHdrFloatToRsf32(*envTex);
        if (rsfRes) {
            entry.rawFile = "environment.rsf32";
            entry.rawBytes = std::move(rsfRes).value();
        }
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

[[nodiscard]] core::Result<PreparedTextureAssets>
prepareTextureAssets(const scene::Scene& scene, const GlbExportResult& glbRes,
                     const std::optional<PreparedEnvironmentEntry>& envEntry) {
    PreparedTextureAssets assets;
    std::unordered_map<core::TextureId, uint32_t> gltfImageByTexId;
    gltfImageByTexId.reserve(glbRes.textures.size());
    for (const GlbTextureMapping& tm : glbRes.textures) {
        gltfImageByTexId.emplace(tm.textureId, tm.gltfImageIndex);
    }

    std::unordered_set<uint64_t> seenIds;
    seenIds.reserve(scene.textures().size());

    for (const auto& tex : scene.textures()) {
        if (!tex || !tex->id.valid() || !tex->valid()) {
            continue;
        }
        if (!seenIds.insert(tex->id.value).second) {
            continue;
        }

        PreparedTextureCatalogItem item{};
        item.id = tex->id;
        item.name = sanitizeUtf8(tex->name);
        item.colorSpace = tex->colorSpace;

        // 1. Reuse environment entry when this texture IS the embedded environment map.
        if (envEntry.has_value() && envEntry->textureId == tex->id) {
            item.archiveFile = envEntry->archiveFile;
            item.rawFile = envEntry->rawFile;
            assets.catalog.push_back(std::move(item));
            continue;
        }

        // 2. Reuse embedded GLB image when already serialized inside scene.glb (zero duplication).
        if (const auto it = gltfImageByTexId.find(tex->id); it != gltfImageByTexId.end()) {
            item.gltfImageIndex = it->second;
            assets.catalog.push_back(std::move(item));
            continue;
        }

        // 3. HDR surface texture or unreferenced HDR texture -> store as ZIP entry.
        if (tex->isHdr()) {
            const std::string_view validMime = validateConsistentEncodedBytes(*tex);
            if (validMime == "image/vnd.radiance") {
                const std::string entryName =
                    "textures/hdr_" + std::to_string(tex->id.value) + ".hdr";
                item.archiveFile = entryName;
                assets.extraEntries.push_back(PreparedZipPayload{
                    .archiveFile = entryName,
                    .bytes = tex->encodedBytes,
                    .compressionLevel = static_cast<mz_uint>(MZ_DEFAULT_LEVEL),
                });
            } else {
                auto rsfRes = encodeHdrFloatToRsf32(*tex);
                if (rsfRes) {
                    const std::string rawName =
                        "textures/hdr_" + std::to_string(tex->id.value) + ".rsf32";
                    item.rawFile = rawName;
                    assets.extraEntries.push_back(PreparedZipPayload{
                        .archiveFile = rawName,
                        .bytes = std::move(rsfRes).value(),
                        .compressionLevel = static_cast<mz_uint>(MZ_DEFAULT_LEVEL),
                    });
                } else {
                    auto hdrRes = encodeHdrFloatToRadianceRgbe(*tex);
                    if (!hdrRes) {
                        return core::Result<PreparedTextureAssets>::err(hdrRes.error());
                    }
                    const std::string entryName =
                        "textures/hdr_" + std::to_string(tex->id.value) + ".hdr";
                    item.archiveFile = entryName;
                    assets.extraEntries.push_back(PreparedZipPayload{
                        .archiveFile = entryName,
                        .bytes = std::move(hdrRes).value(),
                        .compressionLevel = static_cast<mz_uint>(MZ_DEFAULT_LEVEL),
                    });
                }
            }
            assets.catalog.push_back(std::move(item));
            continue;
        }

        // 4. Unreferenced LDR texture -> preserve in ZIP so scene texture library stays intact.
        const std::string_view validMime = validateConsistentEncodedBytes(*tex);
        if (validMime == "image/jpeg") {
            const std::string entryName = "textures/tex_" + std::to_string(tex->id.value) + ".jpg";
            item.archiveFile = entryName;
            assets.extraEntries.push_back(PreparedZipPayload{
                .archiveFile = entryName,
                .bytes = tex->encodedBytes,
                .compressionLevel = static_cast<mz_uint>(MZ_NO_COMPRESSION),
            });
        } else if (validMime == "image/png") {
            const std::string entryName = "textures/tex_" + std::to_string(tex->id.value) + ".png";
            item.archiveFile = entryName;
            assets.extraEntries.push_back(PreparedZipPayload{
                .archiveFile = entryName,
                .bytes = tex->encodedBytes,
                .compressionLevel = static_cast<mz_uint>(MZ_NO_COMPRESSION),
            });
        } else {
            auto pngRes = encodeRgba8TextureToPng(*tex);
            if (!pngRes) {
                return core::Result<PreparedTextureAssets>::err(pngRes.error());
            }
            const std::string entryName = "textures/tex_" + std::to_string(tex->id.value) + ".png";
            item.archiveFile = entryName;
            assets.extraEntries.push_back(PreparedZipPayload{
                .archiveFile = entryName,
                .bytes = std::move(pngRes).value(),
                .compressionLevel = static_cast<mz_uint>(MZ_NO_COMPRESSION),
            });
        }
        assets.catalog.push_back(std::move(item));
    }

    return core::Result<PreparedTextureAssets>::ok(std::move(assets));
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

[[nodiscard]] core::Result<Json> whittedSettingsToStudioJson(const scene::WhittedSettings& whitted,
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
pathTracerSettingsToStudioJson(const scene::PathTracerSettings& pathTracer, std::string_view ctx) {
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

[[nodiscard]] core::Result<Json> renderSettingsToStudioJson(const scene::RenderSettings& settings,
                                                            std::string_view environmentFile,
                                                            std::string_view environmentRawFile,
                                                            std::string_view environmentName,
                                                            core::TextureId environmentTextureId) {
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
    auto whittedRes = whittedSettingsToStudioJson(settings.whitted, "renderSettings.whitted");
    if (!whittedRes) {
        return whittedRes;
    }
    auto pathTracerRes =
        pathTracerSettingsToStudioJson(settings.pathTracer, "renderSettings.pathTracer");
    if (!pathTracerRes) {
        return pathTracerRes;
    }

    Json out = Json::object();
    out["width"] = settings.width;
    out["height"] = settings.height;
    out["backgroundColor"] = std::move(bgRes).value();
    out["enableDof"] = settings.enableDof;
    out["aperture"] = apertureRes.value();
    out["focusDistance"] = focusDistanceRes.value();
    out["useSkyGradient"] = settings.useSkyGradient;
    out["environmentFile"] = sanitizeUtf8(environmentFile);
    if (!environmentRawFile.empty()) {
        out["environmentRawFile"] = sanitizeUtf8(environmentRawFile);
    }
    out["environmentName"] = sanitizeUtf8(environmentName);
    if (environmentTextureId.valid()) {
        out["environmentTextureId"] = environmentTextureId.value;
    }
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
    out["name"] = sanitizeUtf8(cameraName);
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

[[nodiscard]] core::Result<std::string>
buildStudioJson(const scene::Scene& scene, const GlbExportResult& glbRes,
                const std::optional<PreparedEnvironmentEntry>& envEntry,
                const PreparedTextureAssets& texAssets) {
    const std::string_view envFile =
        envEntry.has_value() ? std::string_view(envEntry->archiveFile) : std::string_view{};
    const std::string_view envRawFile =
        envEntry.has_value() ? std::string_view(envEntry->rawFile) : std::string_view{};
    const std::string_view envName =
        envEntry.has_value() ? std::string_view(envEntry->displayName) : std::string_view{};
    const core::TextureId envTexId = envEntry.has_value() ? envEntry->textureId : core::TextureId{};

    auto settingsRes =
        renderSettingsToStudioJson(scene.renderSettings(), envFile, envRawFile, envName, envTexId);
    if (!settingsRes) {
        return core::Result<std::string>::err(settingsRes.error());
    }

    auto cameraRes = cameraToStudioJson(scene.renderCamera(), scene.renderCameraName());
    if (!cameraRes) {
        return core::Result<std::string>::err(cameraRes.error());
    }

    std::unordered_set<uint64_t> catalogTexIds;
    catalogTexIds.reserve(texAssets.catalog.size());
    Json texturesJson = Json::array();
    for (const PreparedTextureCatalogItem& t : texAssets.catalog) {
        catalogTexIds.insert(t.id.value);
        Json item = Json::object();
        item["id"] = t.id.value;
        item["name"] = sanitizeUtf8(t.name);
        item["colorSpace"] = textureColorSpaceToString(t.colorSpace);
        if (t.gltfImageIndex.has_value()) {
            item["gltfImageIndex"] = *t.gltfImageIndex;
        }
        if (!t.archiveFile.empty()) {
            item["archiveFile"] = t.archiveFile;
        }
        if (!t.rawFile.empty()) {
            item["rawFile"] = t.rawFile;
        }
        texturesJson.push_back(std::move(item));
    }

    const auto resolveValidCatalogTexId = [&](core::TextureId id) -> uint64_t {
        return (id.valid() && catalogTexIds.contains(id.value)) ? id.value : 0u;
    };

    Json materialsJson = Json::array();
    for (size_t i = 0; i < glbRes.materials.size(); ++i) {
        const GlbMaterialMapping& m = glbRes.materials[i];
        const std::string ctx = indexedContext("materials", i);
        const scene::Material* srcMat = scene.findMaterial(m.materialId);

        const glm::vec3 albedo = srcMat ? srcMat->albedo : glm::vec3{0.78f, 0.78f, 0.80f};
        const glm::vec3 specular = srcMat ? srcMat->specular : m.specular;
        const float shininess = srcMat ? srcMat->shininess : m.shininess;
        const float reflectivity = srcMat ? srcMat->reflectivity : m.reflectivity;
        const float transmission = srcMat ? srcMat->transmission : 0.0f;
        const float ior = srcMat ? srcMat->ior : 1.5f;
        const glm::vec3 emission = srcMat ? srcMat->emission : glm::vec3{0.0f};
        const float emissiveStrength = srcMat ? srcMat->emissiveStrength : 1.0f;
        const float metallic = srcMat ? srcMat->metallic : 0.0f;
        const float roughness = srcMat ? srcMat->roughness : 0.5f;
        const float anisotropy = srcMat ? srcMat->anisotropy : 0.0f;
        const float anisotropyRotationDeg = srcMat ? srcMat->anisotropyRotationDeg : 0.0f;
        const float clearcoat = srcMat ? srcMat->clearcoat : 0.0f;
        const float clearcoatRoughness = srcMat ? srcMat->clearcoatRoughness : 0.05f;
        const glm::vec3 volumeAttColor =
            srcMat ? srcMat->volumeAttenuationColor : glm::vec3{1.0f, 1.0f, 1.0f};
        const float volumeAttDist = srcMat ? srcMat->volumeAttenuationDistance : 0.0f;
        const scene::AlphaMode alphaMode = srcMat ? srcMat->alphaMode : scene::AlphaMode::Opaque;
        const float alphaCutoff = srcMat ? srcMat->alphaCutoff : 0.5f;
        const float opacity = srcMat ? srcMat->opacity : 1.0f;
        const glm::vec3 sheenColor = srcMat ? srcMat->sheenColor : glm::vec3{0.0f, 0.0f, 0.0f};
        const float sheenRoughness = srcMat ? srcMat->sheenRoughness : 0.5f;
        const float iridescence = srcMat ? srcMat->iridescence : 0.0f;
        const float iridescenceIor = srcMat ? srcMat->iridescenceIor : 1.3f;
        const float iridescenceThicknessMin = srcMat ? srcMat->iridescenceThicknessMin : 100.0f;
        const float iridescenceThicknessMax = srcMat ? srcMat->iridescenceThicknessMax : 400.0f;
        const float dispersion = srcMat ? srcMat->dispersion : 0.0f;
        const int32_t mediumPriority = srcMat ? srcMat->mediumPriority : 0;
        const float subsurfaceWeight = srcMat ? srcMat->subsurfaceWeight : 0.0f;
        const glm::vec3 subsurfaceRadius =
            srcMat ? srcMat->subsurfaceRadius : glm::vec3{1.0f, 0.2f, 0.1f};
        const float subsurfaceAnisotropy = srcMat ? srcMat->subsurfaceAnisotropy : 0.0f;
        const float normalStrength = srcMat ? srcMat->normalStrength : 1.0f;

        auto albedoRes = vec3ToJson(albedo, joinContext(ctx, "albedo"));
        if (!albedoRes) {
            return core::Result<std::string>::err(albedoRes.error());
        }
        auto specRes = vec3ToJson(specular, joinContext(ctx, "specular"));
        if (!specRes) {
            return core::Result<std::string>::err(specRes.error());
        }
        auto shininessRes = finiteFloatToJson(shininess, joinContext(ctx, "shininess"));
        if (!shininessRes) {
            return core::Result<std::string>::err(shininessRes.error());
        }
        auto reflRes = finiteFloatToJson(reflectivity, joinContext(ctx, "reflectivity"));
        if (!reflRes) {
            return core::Result<std::string>::err(reflRes.error());
        }
        auto transRes = finiteFloatToJson(transmission, joinContext(ctx, "transmission"));
        if (!transRes) {
            return core::Result<std::string>::err(transRes.error());
        }
        auto iorRes = finiteFloatToJson(ior, joinContext(ctx, "ior"));
        if (!iorRes) {
            return core::Result<std::string>::err(iorRes.error());
        }
        auto emissionRes = vec3ToJson(emission, joinContext(ctx, "emission"));
        if (!emissionRes) {
            return core::Result<std::string>::err(emissionRes.error());
        }
        auto emissiveStrRes =
            finiteFloatToJson(emissiveStrength, joinContext(ctx, "emissiveStrength"));
        if (!emissiveStrRes) {
            return core::Result<std::string>::err(emissiveStrRes.error());
        }
        auto metallicRes = finiteFloatToJson(metallic, joinContext(ctx, "metallic"));
        if (!metallicRes) {
            return core::Result<std::string>::err(metallicRes.error());
        }
        auto roughnessRes = finiteFloatToJson(roughness, joinContext(ctx, "roughness"));
        if (!roughnessRes) {
            return core::Result<std::string>::err(roughnessRes.error());
        }
        auto anisoRes = finiteFloatToJson(anisotropy, joinContext(ctx, "anisotropy"));
        if (!anisoRes) {
            return core::Result<std::string>::err(anisoRes.error());
        }
        auto anisoRotRes =
            finiteFloatToJson(anisotropyRotationDeg, joinContext(ctx, "anisotropyRotationDeg"));
        if (!anisoRotRes) {
            return core::Result<std::string>::err(anisoRotRes.error());
        }
        auto clearcoatRes = finiteFloatToJson(clearcoat, joinContext(ctx, "clearcoat"));
        if (!clearcoatRes) {
            return core::Result<std::string>::err(clearcoatRes.error());
        }
        auto clearcoatRoughRes =
            finiteFloatToJson(clearcoatRoughness, joinContext(ctx, "clearcoatRoughness"));
        if (!clearcoatRoughRes) {
            return core::Result<std::string>::err(clearcoatRoughRes.error());
        }
        auto volColorRes = vec3ToJson(volumeAttColor, joinContext(ctx, "volumeAttenuationColor"));
        if (!volColorRes) {
            return core::Result<std::string>::err(volColorRes.error());
        }
        auto volDistRes =
            finiteFloatToJson(volumeAttDist, joinContext(ctx, "volumeAttenuationDistance"));
        if (!volDistRes) {
            return core::Result<std::string>::err(volDistRes.error());
        }
        auto alphaCutoffRes = finiteFloatToJson(alphaCutoff, joinContext(ctx, "alphaCutoff"));
        if (!alphaCutoffRes) {
            return core::Result<std::string>::err(alphaCutoffRes.error());
        }
        auto opacityRes = finiteFloatToJson(opacity, joinContext(ctx, "opacity"));
        if (!opacityRes) {
            return core::Result<std::string>::err(opacityRes.error());
        }
        auto sheenColorRes = vec3ToJson(sheenColor, joinContext(ctx, "sheenColor"));
        if (!sheenColorRes) {
            return core::Result<std::string>::err(sheenColorRes.error());
        }
        auto sheenRoughRes = finiteFloatToJson(sheenRoughness, joinContext(ctx, "sheenRoughness"));
        if (!sheenRoughRes) {
            return core::Result<std::string>::err(sheenRoughRes.error());
        }
        auto iridescenceRes = finiteFloatToJson(iridescence, joinContext(ctx, "iridescence"));
        if (!iridescenceRes) {
            return core::Result<std::string>::err(iridescenceRes.error());
        }
        auto iridescenceIorRes =
            finiteFloatToJson(iridescenceIor, joinContext(ctx, "iridescenceIor"));
        if (!iridescenceIorRes) {
            return core::Result<std::string>::err(iridescenceIorRes.error());
        }
        auto iridescenceThickMinRes =
            finiteFloatToJson(iridescenceThicknessMin, joinContext(ctx, "iridescenceThicknessMin"));
        if (!iridescenceThickMinRes) {
            return core::Result<std::string>::err(iridescenceThickMinRes.error());
        }
        auto iridescenceThickMaxRes =
            finiteFloatToJson(iridescenceThicknessMax, joinContext(ctx, "iridescenceThicknessMax"));
        if (!iridescenceThickMaxRes) {
            return core::Result<std::string>::err(iridescenceThickMaxRes.error());
        }
        auto dispersionRes = finiteFloatToJson(dispersion, joinContext(ctx, "dispersion"));
        if (!dispersionRes) {
            return core::Result<std::string>::err(dispersionRes.error());
        }
        auto subsurfaceWeightRes =
            finiteFloatToJson(subsurfaceWeight, joinContext(ctx, "subsurfaceWeight"));
        if (!subsurfaceWeightRes) {
            return core::Result<std::string>::err(subsurfaceWeightRes.error());
        }
        auto subsurfaceRadiusRes =
            vec3ToJson(subsurfaceRadius, joinContext(ctx, "subsurfaceRadius"));
        if (!subsurfaceRadiusRes) {
            return core::Result<std::string>::err(subsurfaceRadiusRes.error());
        }
        auto subsurfaceAnisotropyRes =
            finiteFloatToJson(subsurfaceAnisotropy, joinContext(ctx, "subsurfaceAnisotropy"));
        if (!subsurfaceAnisotropyRes) {
            return core::Result<std::string>::err(subsurfaceAnisotropyRes.error());
        }
        auto normStrRes = finiteFloatToJson(normalStrength, joinContext(ctx, "normalStrength"));
        if (!normStrRes) {
            return core::Result<std::string>::err(normStrRes.error());
        }

        Json item = Json::object();
        item["gltfMaterialIndex"] = m.gltfMaterialIndex;
        item["id"] = m.materialId.value;
        item["albedo"] = std::move(albedoRes).value();
        item["specular"] = std::move(specRes).value();
        item["shininess"] = shininessRes.value();
        item["reflectivity"] = reflRes.value();
        item["transmission"] = transRes.value();
        item["ior"] = iorRes.value();
        item["emission"] = std::move(emissionRes).value();
        item["emissiveStrength"] = emissiveStrRes.value();
        item["metallic"] = metallicRes.value();
        item["roughness"] = roughnessRes.value();
        item["anisotropy"] = anisoRes.value();
        item["anisotropyRotationDeg"] = anisoRotRes.value();
        item["clearcoat"] = clearcoatRes.value();
        item["clearcoatRoughness"] = clearcoatRoughRes.value();
        item["volumeAttenuationColor"] = std::move(volColorRes).value();
        item["volumeAttenuationDistance"] = volDistRes.value();
        item["alphaMode"] = alphaModeToString(alphaMode);
        item["alphaCutoff"] = alphaCutoffRes.value();
        item["opacity"] = opacityRes.value();
        item["sheenColor"] = std::move(sheenColorRes).value();
        item["sheenRoughness"] = sheenRoughRes.value();
        item["iridescence"] = iridescenceRes.value();
        item["iridescenceIor"] = iridescenceIorRes.value();
        item["iridescenceThicknessMin"] = iridescenceThickMinRes.value();
        item["iridescenceThicknessMax"] = iridescenceThickMaxRes.value();
        item["dispersion"] = dispersionRes.value();
        item["mediumPriority"] = mediumPriority;
        item["subsurfaceWeight"] = subsurfaceWeightRes.value();
        item["subsurfaceRadius"] = std::move(subsurfaceRadiusRes).value();
        item["subsurfaceAnisotropy"] = subsurfaceAnisotropyRes.value();
        item["normalStrength"] = normStrRes.value();
        if (srcMat != nullptr) {
            item["albedoTextureId"] = resolveValidCatalogTexId(srcMat->albedoTextureId);
            item["normalTextureId"] = resolveValidCatalogTexId(srcMat->normalTextureId);
            item["metallicRoughnessTextureId"] =
                resolveValidCatalogTexId(srcMat->metallicRoughnessTextureId);
            item["emissiveTextureId"] = resolveValidCatalogTexId(srcMat->emissiveTextureId);
            item["sheenColorTextureId"] = resolveValidCatalogTexId(srcMat->sheenColorTextureId);
            item["sheenRoughnessTextureId"] =
                resolveValidCatalogTexId(srcMat->sheenRoughnessTextureId);
            item["iridescenceTextureId"] = resolveValidCatalogTexId(srcMat->iridescenceTextureId);
            item["iridescenceThicknessTextureId"] =
                resolveValidCatalogTexId(srcMat->iridescenceThicknessTextureId);
        }
        materialsJson.push_back(std::move(item));
    }

    Json objectsJson = Json::array();
    for (size_t i = 0; i < glbRes.objects.size(); ++i) {
        const GlbObjectMapping& o = glbRes.objects[i];
        const std::string ctx = indexedContext("objects", i);
        const scene::SceneObject* srcObj = scene.findObject(o.objectId);

        Json item = Json::object();
        item["gltfNodeIndex"] = o.gltfNodeIndex;
        item["id"] = o.objectId.value;
        item["primitive"] = primitiveToString(o.primitive);
        if (o.primitive == scene::PrimitiveType::Mesh && !o.hasMeshGeometry) {
            item["meshId"] = 0u;
            item["hasMeshGeometry"] = false;
        } else {
            item["meshId"] = o.meshId.value;
        }
        item["materialId"] = o.materialId.value;
        item["groupName"] = sanitizeUtf8(o.groupName);
        item["visible"] = o.visible;
        if (srcObj != nullptr) {
            auto transformRes = transformToJson(srcObj->transform, joinContext(ctx, "transform"));
            if (!transformRes) {
                return core::Result<std::string>::err(transformRes.error());
            }
            item["transform"] = std::move(transformRes).value();
        }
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

        const scene::Light* srcLight = scene.findLight(l.lightId);
        const core::Transform lightTransform = srcLight ? srcLight->transform : core::Transform{};
        auto transformRes = transformToJson(lightTransform, joinContext(ctx, "transform"));
        if (!transformRes) {
            return core::Result<std::string>::err(transformRes.error());
        }

        Json item = Json::object();
        item["gltfLightIndex"] = l.gltfLightIndex;
        item["id"] = l.lightId.value;
        item["type"] = lightTypeToString(l.type);
        if (srcLight != nullptr) {
            auto colorRes = vec3ToJson(srcLight->color, joinContext(ctx, "color"));
            if (!colorRes) {
                return core::Result<std::string>::err(colorRes.error());
            }
            auto intensityRes =
                finiteFloatToJson(srcLight->intensity, joinContext(ctx, "intensity"));
            if (!intensityRes) {
                return core::Result<std::string>::err(intensityRes.error());
            }
            item["color"] = std::move(colorRes).value();
            item["intensity"] = intensityRes.value();
        }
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
    root["textures"] = std::move(texturesJson);
    if (!glbRes.unreferencedMeshes.empty()) {
        Json meshesJson = Json::array();
        for (const GlbMeshMapping& um : glbRes.unreferencedMeshes) {
            Json item = Json::object();
            item["id"] = um.meshId.value;
            item["gltfMeshIndex"] = um.gltfMeshIndex;
            meshesJson.push_back(std::move(item));
        }
        root["meshes"] = std::move(meshesJson);
    }
    root["materials"] = std::move(materialsJson);
    root["objects"] = std::move(objectsJson);
    root["lights"] = std::move(lightsJson);

    return core::Result<std::string>::ok(dumpJsonSafe(root, 2));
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
    auto res = parseUInt64(value, context);
    if (!res) {
        return res;
    }
    if (res.value() == std::numeric_limits<uint64_t>::max()) {
        return core::Result<uint64_t>::err(std::string(context) +
                                           ": entity id UINT64_MAX is reserved and cannot be used");
    }
    return res;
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

[[nodiscard]] core::Result<void> readOptionalOptFloat(const Json& obj, const char* key,
                                                      std::optional<float>& out,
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

[[nodiscard]] core::Result<void> readOptionalOptInt32(const Json& obj, const char* key,
                                                      std::optional<int32_t>& out,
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

[[nodiscard]] core::Result<void> readOptionalOptVec3(const Json& obj, const char* key,
                                                     std::optional<glm::vec3>& out,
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

[[nodiscard]] core::Result<void> readOptionalOptTexId(const Json& obj, const char* key,
                                                      std::optional<core::TextureId>& out,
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
    std::string environmentRawFile;
    std::string environmentName;
    core::TextureId environmentTextureId{};
};

[[nodiscard]] core::Result<void>
parseStudioWhittedSettings(const Json& obj, scene::WhittedSettings& whitted, std::string_view ctx) {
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

[[nodiscard]] core::Result<void>
parseStudioPathTracerSettings(const Json& obj, scene::PathTracerSettings& pathTracer,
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

[[nodiscard]] core::Result<ParsedStudioRenderSettings> parseStudioRenderSettings(const Json& obj) {
    constexpr std::string_view kCtx = "renderSettings";
    if (!obj.is_object()) {
        return core::Result<ParsedStudioRenderSettings>::err(
            "renderSettings: expected a JSON object");
    }

    ParsedStudioRenderSettings parsed{};
    scene::RenderSettings& s = parsed.settings;

    // Shared output, lens DoF, environment, distance fog, tone mapping & CPU thread cap.
    if (auto res = readOptionalUInt32(obj, "width", s.width, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "height", s.height, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "backgroundColor", s.backgroundColor, kCtx); !res) {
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
    if (auto res = readOptionalString(obj, "environmentRawFile", parsed.environmentRawFile, kCtx);
        !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalString(obj, "environmentName", parsed.environmentName, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (obj.contains("environmentTextureId")) {
        auto idRes =
            parseEntityId(obj.at("environmentTextureId"), "renderSettings.environmentTextureId");
        if (!idRes) {
            return core::Result<ParsedStudioRenderSettings>::err(idRes.error());
        }
        parsed.environmentTextureId = core::TextureId{idRes.value()};
    }
    if (auto res = readOptionalFloat(obj, "environmentIntensity", s.environmentIntensity, kCtx);
        !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "environmentRotationDeg", s.environmentRotationDeg, kCtx);
        !res) {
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
    s.threadCount = std::min(s.threadCount, kMaxThreadCount);

    // Backward-compatible legacy flat v1-v4 fallback (shared legacy keys apply to both engines).
    if (auto res = parseStudioWhittedSettings(obj, s.whitted, kCtx); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }
    if (auto res = parseStudioPathTracerSettings(obj, s.pathTracer, kCtx, false); !res) {
        return core::Result<ParsedStudioRenderSettings>::err(res.error());
    }

    // Modular nested engine objects override any legacy top-level fallback.
    if (obj.contains("whitted")) {
        const Json& whittedObj = obj.at("whitted");
        if (!whittedObj.is_object()) {
            return core::Result<ParsedStudioRenderSettings>::err(
                "renderSettings.whitted: expected a JSON object");
        }
        if (auto res = parseStudioWhittedSettings(whittedObj, s.whitted, "renderSettings.whitted");
            !res) {
            return core::Result<ParsedStudioRenderSettings>::err(res.error());
        }
    }
    if (obj.contains("pathTracer")) {
        const Json& ptObj = obj.at("pathTracer");
        if (!ptObj.is_object()) {
            return core::Result<ParsedStudioRenderSettings>::err(
                "renderSettings.pathTracer: expected a JSON object");
        }
        if (auto res = parseStudioPathTracerSettings(ptObj, s.pathTracer,
                                                     "renderSettings.pathTracer", true);
            !res) {
            return core::Result<ParsedStudioRenderSettings>::err(res.error());
        }
    }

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

struct TextureCatalogOverride {
    core::TextureId id{};
    std::string name;
    scene::TextureColorSpace colorSpace = scene::TextureColorSpace::Srgb;
    std::optional<uint32_t> gltfImageIndex;
    std::string archiveFile;
    std::string rawFile;
};

struct UnreferencedMeshOverride {
    core::MeshId id{};
    uint32_t gltfMeshIndex = 0u;
};

struct MaterialOverride {
    uint32_t gltfMaterialIndex = 0u;
    core::MaterialId id{};
    glm::vec3 specular{1.0f, 1.0f, 1.0f};
    float shininess = 32.0f;
    float reflectivity = 0.0f;

    std::optional<glm::vec3> albedo;
    std::optional<float> transmission;
    std::optional<float> ior;
    std::optional<glm::vec3> emission;
    std::optional<float> emissiveStrength;
    std::optional<float> metallic;
    std::optional<float> roughness;
    std::optional<float> anisotropy;
    std::optional<float> anisotropyRotationDeg;
    std::optional<float> clearcoat;
    std::optional<float> clearcoatRoughness;
    std::optional<glm::vec3> volumeAttenuationColor;
    std::optional<float> volumeAttenuationDistance;
    std::optional<scene::AlphaMode> alphaMode;
    std::optional<float> alphaCutoff;
    std::optional<float> opacity;
    std::optional<glm::vec3> sheenColor;
    std::optional<float> sheenRoughness;
    std::optional<float> iridescence;
    std::optional<float> iridescenceIor;
    std::optional<float> iridescenceThicknessMin;
    std::optional<float> iridescenceThicknessMax;
    std::optional<float> dispersion;
    std::optional<int32_t> mediumPriority;
    std::optional<float> subsurfaceWeight;
    std::optional<glm::vec3> subsurfaceRadius;
    std::optional<float> subsurfaceAnisotropy;
    std::optional<float> normalStrength;
    std::optional<core::TextureId> albedoTextureId;
    std::optional<core::TextureId> normalTextureId;
    std::optional<core::TextureId> metallicRoughnessTextureId;
    std::optional<core::TextureId> emissiveTextureId;
    std::optional<core::TextureId> sheenColorTextureId;
    std::optional<core::TextureId> sheenRoughnessTextureId;
    std::optional<core::TextureId> iridescenceTextureId;
    std::optional<core::TextureId> iridescenceThicknessTextureId;
};

struct ObjectOverride {
    uint32_t gltfNodeIndex = 0u;
    core::ObjectId id{};
    scene::PrimitiveType primitive = scene::PrimitiveType::Sphere;
    core::MeshId meshId{};
    core::MaterialId materialId{};
    std::string groupName;
    bool visible = true;
    bool hasMeshGeometry = true;
    std::optional<core::Transform> transform;
};

struct LightOverride {
    uint32_t gltfLightIndex = 0u;
    core::LightId id{};
    scene::LightType type = scene::LightType::Point;
    std::optional<glm::vec3> color;
    std::optional<float> intensity;
    float radius = 0.0f;
    float angularRadiusDeg = 0.0f;
    float width = 2.0f;
    float height = 2.0f;
    bool doubleSided = false;
    bool enabled = true;
    core::Transform transform{};
};

[[nodiscard]] core::Result<TextureCatalogOverride> parseTextureCatalogOverride(const Json& obj,
                                                                               size_t index) {
    const std::string ctx = indexedContext("textures", index);
    if (!obj.is_object()) {
        return core::Result<TextureCatalogOverride>::err(ctx + ": expected a JSON object");
    }
    if (!obj.contains("id")) {
        return core::Result<TextureCatalogOverride>::err(joinContext(ctx, "id") +
                                                         ": missing required field");
    }
    if (!obj.contains("colorSpace")) {
        return core::Result<TextureCatalogOverride>::err(joinContext(ctx, "colorSpace") +
                                                         ": missing required field");
    }

    TextureCatalogOverride ov{};
    auto idRes = parseEntityId(obj.at("id"), joinContext(ctx, "id"));
    if (!idRes) {
        return core::Result<TextureCatalogOverride>::err(idRes.error());
    }
    if (idRes.value() == 0u) {
        return core::Result<TextureCatalogOverride>::err(joinContext(ctx, "id") +
                                                         ": texture id must be non-zero");
    }
    ov.id = core::TextureId{idRes.value()};

    if (auto res = readOptionalString(obj, "name", ov.name, ctx); !res) {
        return core::Result<TextureCatalogOverride>::err(res.error());
    }

    auto csStrRes = parseString(obj.at("colorSpace"), joinContext(ctx, "colorSpace"));
    if (!csStrRes) {
        return core::Result<TextureCatalogOverride>::err(csStrRes.error());
    }
    auto csRes = textureColorSpaceFromString(csStrRes.value(), joinContext(ctx, "colorSpace"));
    if (!csRes) {
        return core::Result<TextureCatalogOverride>::err(csRes.error());
    }
    ov.colorSpace = csRes.value();

    if (obj.contains("gltfImageIndex")) {
        auto imgIdxRes = parseUInt32(obj.at("gltfImageIndex"), joinContext(ctx, "gltfImageIndex"));
        if (!imgIdxRes) {
            return core::Result<TextureCatalogOverride>::err(imgIdxRes.error());
        }
        ov.gltfImageIndex = imgIdxRes.value();
    }
    if (auto res = readOptionalString(obj, "archiveFile", ov.archiveFile, ctx); !res) {
        return core::Result<TextureCatalogOverride>::err(res.error());
    }
    if (auto res = readOptionalString(obj, "rawFile", ov.rawFile, ctx); !res) {
        return core::Result<TextureCatalogOverride>::err(res.error());
    }
    if (!ov.gltfImageIndex.has_value() && ov.archiveFile.empty() && ov.rawFile.empty()) {
        return core::Result<TextureCatalogOverride>::err(
            ctx + ": texture entry must specify gltfImageIndex, archiveFile, or rawFile");
    }
    return core::Result<TextureCatalogOverride>::ok(std::move(ov));
}

[[nodiscard]] core::Result<UnreferencedMeshOverride> parseUnreferencedMeshOverride(const Json& obj,
                                                                                   size_t index) {
    const std::string ctx = indexedContext("meshes", index);
    if (!obj.is_object()) {
        return core::Result<UnreferencedMeshOverride>::err(ctx + ": expected a JSON object");
    }
    if (!obj.contains("id")) {
        return core::Result<UnreferencedMeshOverride>::err(joinContext(ctx, "id") +
                                                           ": missing required field");
    }
    if (!obj.contains("gltfMeshIndex")) {
        return core::Result<UnreferencedMeshOverride>::err(joinContext(ctx, "gltfMeshIndex") +
                                                           ": missing required field");
    }

    UnreferencedMeshOverride ov{};
    auto idRes = parseEntityId(obj.at("id"), joinContext(ctx, "id"));
    if (!idRes) {
        return core::Result<UnreferencedMeshOverride>::err(idRes.error());
    }
    if (idRes.value() == 0u) {
        return core::Result<UnreferencedMeshOverride>::err(joinContext(ctx, "id") +
                                                           ": mesh id must be non-zero");
    }
    ov.id = core::MeshId{idRes.value()};

    auto meshIdxRes = parseUInt32(obj.at("gltfMeshIndex"), joinContext(ctx, "gltfMeshIndex"));
    if (!meshIdxRes) {
        return core::Result<UnreferencedMeshOverride>::err(meshIdxRes.error());
    }
    ov.gltfMeshIndex = meshIdxRes.value();
    return core::Result<UnreferencedMeshOverride>::ok(ov);
}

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
        auto idRes = parseEntityId(obj.at("id"), joinContext(ctx, "id"));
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
    if (auto res = readOptionalOptVec3(obj, "albedo", ov.albedo, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptFloat(obj, "transmission", ov.transmission, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptFloat(obj, "ior", ov.ior, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptVec3(obj, "emission", ov.emission, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptFloat(obj, "emissiveStrength", ov.emissiveStrength, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptFloat(obj, "metallic", ov.metallic, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptFloat(obj, "roughness", ov.roughness, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptFloat(obj, "anisotropy", ov.anisotropy, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res =
            readOptionalOptFloat(obj, "anisotropyRotationDeg", ov.anisotropyRotationDeg, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptFloat(obj, "clearcoat", ov.clearcoat, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptFloat(obj, "clearcoatRoughness", ov.clearcoatRoughness, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res =
            readOptionalOptVec3(obj, "volumeAttenuationColor", ov.volumeAttenuationColor, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptFloat(obj, "volumeAttenuationDistance",
                                        ov.volumeAttenuationDistance, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (obj.contains("alphaMode")) {
        const std::string fieldCtx = joinContext(ctx, "alphaMode");
        auto strRes = parseString(obj.at("alphaMode"), fieldCtx);
        if (!strRes) {
            return core::Result<MaterialOverride>::err(strRes.error());
        }
        auto modeRes = alphaModeFromString(strRes.value(), fieldCtx);
        if (!modeRes) {
            return core::Result<MaterialOverride>::err(modeRes.error());
        }
        ov.alphaMode = modeRes.value();
    }
    if (auto res = readOptionalOptFloat(obj, "alphaCutoff", ov.alphaCutoff, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.alphaCutoff.has_value()) {
        ov.alphaCutoff = std::clamp(*ov.alphaCutoff, 0.0f, 1.0f);
    }
    if (auto res = readOptionalOptFloat(obj, "opacity", ov.opacity, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.opacity.has_value()) {
        ov.opacity = std::clamp(*ov.opacity, 0.0f, 1.0f);
    }
    if (auto res = readOptionalOptVec3(obj, "sheenColor", ov.sheenColor, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.sheenColor.has_value()) {
        ov.sheenColor = glm::clamp(*ov.sheenColor, glm::vec3{0.0f}, glm::vec3{1.0f});
    }
    if (auto res = readOptionalOptFloat(obj, "sheenRoughness", ov.sheenRoughness, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.sheenRoughness.has_value()) {
        ov.sheenRoughness = std::clamp(*ov.sheenRoughness, 0.01f, 1.0f);
    }
    if (auto res = readOptionalOptFloat(obj, "iridescence", ov.iridescence, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.iridescence.has_value()) {
        ov.iridescence = std::clamp(*ov.iridescence, 0.0f, 1.0f);
    }
    if (auto res = readOptionalOptFloat(obj, "iridescenceIor", ov.iridescenceIor, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.iridescenceIor.has_value()) {
        ov.iridescenceIor = std::clamp(*ov.iridescenceIor, 1.0f, 3.0f);
    }
    if (auto res =
            readOptionalOptFloat(obj, "iridescenceThicknessMin", ov.iridescenceThicknessMin, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.iridescenceThicknessMin.has_value()) {
        ov.iridescenceThicknessMin = std::clamp(*ov.iridescenceThicknessMin, 0.0f, 2000.0f);
    }
    if (auto res =
            readOptionalOptFloat(obj, "iridescenceThicknessMax", ov.iridescenceThicknessMax, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.iridescenceThicknessMax.has_value()) {
        ov.iridescenceThicknessMax = std::clamp(*ov.iridescenceThicknessMax, 0.0f, 2000.0f);
    }
    if (auto res = readOptionalOptFloat(obj, "dispersion", ov.dispersion, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.dispersion.has_value()) {
        ov.dispersion = std::clamp(*ov.dispersion, 0.0f, 5.0f);
    }
    if (auto res = readOptionalOptInt32(obj, "mediumPriority", ov.mediumPriority, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.mediumPriority.has_value()) {
        ov.mediumPriority = std::clamp(*ov.mediumPriority, -100, 100);
    }
    if (auto res = readOptionalOptFloat(obj, "subsurfaceWeight", ov.subsurfaceWeight, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.subsurfaceWeight.has_value()) {
        ov.subsurfaceWeight = std::clamp(*ov.subsurfaceWeight, 0.0f, 1.0f);
    }
    if (auto res = readOptionalOptVec3(obj, "subsurfaceRadius", ov.subsurfaceRadius, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.subsurfaceRadius.has_value()) {
        ov.subsurfaceRadius =
            glm::clamp(*ov.subsurfaceRadius, glm::vec3{0.001f}, glm::vec3{100.0f});
    }
    if (auto res = readOptionalOptFloat(obj, "subsurfaceAnisotropy", ov.subsurfaceAnisotropy, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (ov.subsurfaceAnisotropy.has_value()) {
        ov.subsurfaceAnisotropy = std::clamp(*ov.subsurfaceAnisotropy, -0.9f, 0.9f);
    }
    if (auto res = readOptionalOptFloat(obj, "normalStrength", ov.normalStrength, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptTexId(obj, "albedoTextureId", ov.albedoTextureId, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptTexId(obj, "normalTextureId", ov.normalTextureId, ctx); !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptTexId(obj, "metallicRoughnessTextureId",
                                        ov.metallicRoughnessTextureId, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptTexId(obj, "emissiveTextureId", ov.emissiveTextureId, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptTexId(obj, "sheenColorTextureId", ov.sheenColorTextureId, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res =
            readOptionalOptTexId(obj, "sheenRoughnessTextureId", ov.sheenRoughnessTextureId, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptTexId(obj, "iridescenceTextureId", ov.iridescenceTextureId, ctx);
        !res) {
        return core::Result<MaterialOverride>::err(res.error());
    }
    if (auto res = readOptionalOptTexId(obj, "iridescenceThicknessTextureId",
                                        ov.iridescenceThicknessTextureId, ctx);
        !res) {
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
        auto idRes = parseEntityId(obj.at("id"), joinContext(ctx, "id"));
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
        auto meshIdRes = parseEntityId(obj.at("meshId"), joinContext(ctx, "meshId"));
        if (!meshIdRes) {
            return core::Result<ObjectOverride>::err(meshIdRes.error());
        }
        ov.meshId = core::MeshId{meshIdRes.value()};
    }
    if (obj.contains("materialId")) {
        auto matIdRes = parseEntityId(obj.at("materialId"), joinContext(ctx, "materialId"));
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
    if (auto res = readOptionalBool(obj, "hasMeshGeometry", ov.hasMeshGeometry, ctx); !res) {
        return core::Result<ObjectOverride>::err(res.error());
    }
    if (obj.contains("transform")) {
        auto tRes = parseTransform(obj.at("transform"), joinContext(ctx, "transform"));
        if (!tRes) {
            return core::Result<ObjectOverride>::err(tRes.error());
        }
        ov.transform = tRes.value();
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
        auto idRes = parseEntityId(obj.at("id"), joinContext(ctx, "id"));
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

    if (auto res = readOptionalOptVec3(obj, "color", ov.color, ctx); !res) {
        return core::Result<LightOverride>::err(res.error());
    }
    if (auto res = readOptionalOptFloat(obj, "intensity", ov.intensity, ctx); !res) {
        return core::Result<LightOverride>::err(res.error());
    }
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
        if (entity.id.value == std::numeric_limits<uint64_t>::max()) {
            return core::Result<void>::err("studio.json: " + std::string(kindName) +
                                           " id UINT64_MAX is reserved and cannot be used");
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
            if (maxId >= std::numeric_limits<uint64_t>::max() - 1u) {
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
    const std::string decodedMeshName = decodeGltfJsonString(gltfMesh.name);
    if (!decodedMeshName.empty()) {
        mesh.name = decodedMeshName;
    } else if (!fallbackName.empty()) {
        mesh.name = sanitizeUtf8(fallbackName);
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

[[nodiscard]] core::Result<scene::Texture>
decodeEmbeddedGltfImage(const cgltf_data* data, const cgltf_image* image,
                        scene::TextureColorSpace colorSpace, std::string_view preferredName) {
    if (image == nullptr) {
        return core::Result<scene::Texture>::err("scene.glb: embedded image pointer is null");
    }

    std::string texName;
    if (!preferredName.empty()) {
        texName = sanitizeUtf8(preferredName);
    } else if (const std::string decodedImg = decodeGltfJsonString(image->name);
               !decodedImg.empty()) {
        texName = decodedImg;
    } else {
        const size_t imgIdx = static_cast<size_t>(cgltf_image_index(data, image));
        texName = "Texture " + std::to_string(imgIdx);
    }

    if (image->buffer_view == nullptr) {
        return core::Result<scene::Texture>::err("scene.glb: embedded texture '" + texName +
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
        return core::Result<scene::Texture>::err("scene.glb: invalid buffer_view for texture '" +
                                                 texName + "'");
    }

    const std::span<const uint8_t> encodedSpan(ptr, byteLen);
    auto texRes = loadTextureFromMemory(encodedSpan, colorSpace, texName);
    if (!texRes) {
        return core::Result<scene::Texture>::err("scene.glb: failed to decode embedded texture '" +
                                                 texName + "': " + texRes.error());
    }

    scene::Texture texture = std::move(texRes).value();
    texture.sourcePath.clear();
    return core::Result<scene::Texture>::ok(std::move(texture));
}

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

    const std::string preferredName = decodeGltfJsonString(gltfTex->name);
    auto texRes = decodeEmbeddedGltfImage(data, image, colorSpace, preferredName);
    if (!texRes) {
        return core::Result<core::TextureId>::err(texRes.error());
    }

    const core::TextureId texId = scene.addTexture(std::move(texRes).value());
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

    const std::string utf8Path = pathToUtf8Safe(path);
    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::status(path, ec);
    if (ec || !std::filesystem::exists(st)) {
        if (ec) {
            return core::Result<std::vector<uint8_t>>::err("Failed to inspect archive file '" +
                                                           utf8Path + "': " + ec.message());
        }
        return core::Result<std::vector<uint8_t>>::err("Archive file does not exist: '" + utf8Path +
                                                       "'");
    }
    if (std::filesystem::is_directory(st)) {
        return core::Result<std::vector<uint8_t>>::err(
            "Archive path is a directory, not a file: '" + utf8Path + "'");
    }
    if (!std::filesystem::is_regular_file(st)) {
        return core::Result<std::vector<uint8_t>>::err("Archive path is not a regular file: '" +
                                                       utf8Path + "'");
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

[[nodiscard]] core::Result<std::vector<uint8_t>>
extractZipEntry(mz_zip_archive& zip, const char* entryName,
                size_t maxEntryBytes = kMaxZipEntryBytes) {
    if (entryName == nullptr || entryName[0] == '\0') {
        return core::Result<std::vector<uint8_t>>::err("Archive entry name cannot be empty");
    }

    mz_uint32 fileIndex = 0u;
    if (mz_zip_reader_locate_file_v2(&zip, entryName, nullptr, 0u, &fileIndex) == MZ_FALSE) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string("Archive is missing required entry '") + sanitizeUtf8(entryName) + "'");
    }

    // Inspect central-directory metadata BEFORE allocating or decompressing (ZIP bomb / ZIP64
    // hardening).
    mz_zip_archive_file_stat stat{};
    if (mz_zip_reader_file_stat(&zip, fileIndex, &stat) == MZ_FALSE) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string("Failed to stat archive entry '") + sanitizeUtf8(entryName) +
            "': " + mzErrorMessage(zip));
    }

    if (stat.m_is_directory != MZ_FALSE ||
        mz_zip_reader_is_file_a_directory(&zip, fileIndex) != MZ_FALSE) {
        return core::Result<std::vector<uint8_t>>::err(std::string("Archive entry '") +
                                                       sanitizeUtf8(entryName) +
                                                       "' is a directory, not a file");
    }
    if (stat.m_is_encrypted != MZ_FALSE || stat.m_is_supported == MZ_FALSE) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string("Archive entry '") + sanitizeUtf8(entryName) +
            "' uses unsupported encryption or compression method");
    }
    if (stat.m_uncomp_size == 0u) {
        return core::Result<std::vector<uint8_t>>::err(std::string("Archive entry '") +
                                                       sanitizeUtf8(entryName) + "' is empty");
    }

    const uint64_t effectiveMax = std::min<uint64_t>(static_cast<uint64_t>(maxEntryBytes),
                                                     static_cast<uint64_t>(kMaxZipEntryBytes));
    if (stat.m_uncomp_size > effectiveMax ||
        stat.m_uncomp_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string("Archive entry '") + sanitizeUtf8(entryName) +
            "' exceeds safe size limit (" + std::to_string(stat.m_uncomp_size) + " bytes)");
    }

    // Reject malformed ZIP64 / stored headers before extraction.
    if (stat.m_uncomp_size > 0u && stat.m_comp_size == 0u) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string("Archive entry '") + sanitizeUtf8(entryName) +
            "' has malformed ZIP header (zero compressed size for non-empty payload)");
    }
    if (stat.m_method == 0u && stat.m_comp_size != stat.m_uncomp_size) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string("Archive entry '") + sanitizeUtf8(entryName) +
            "' has malformed stored ZIP header (compressed size != uncompressed size)");
    }

    // Extract directly into a single output buffer without intermediate heap copy.
    std::vector<uint8_t> out(static_cast<size_t>(stat.m_uncomp_size));
    if (mz_zip_reader_extract_to_mem(&zip, fileIndex, out.data(), out.size(), 0u) == MZ_FALSE) {
        return core::Result<std::vector<uint8_t>>::err(
            std::string("Failed to extract archive entry '") + sanitizeUtf8(entryName) +
            "': " + mzErrorMessage(zip));
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(out));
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
                                           pathToUtf8Safe(path) + "'");
        }

        // 1. Serialize full scene geometry, PBR materials, embedded surface textures, lights, and
        //    camera into a standards-compliant glTF 2.0 binary payload (including hidden objects,
        //    disabled lights, and unreferenced meshes for lossless archive round-trip).
        auto glbRes = serializeSceneToGlb(scene, GlbExportOptions{
                                                     .skipHiddenObjects = false,
                                                     .skipDisabledLights = false,
                                                     .archiveMode = true,
                                                 });
        if (!glbRes) {
            return core::Result<void>::err("Failed to serialize scene.glb for archive: " +
                                           glbRes.error());
        }
        const GlbExportResult& glb = glbRes.value();
        if (glb.glbBytes.empty()) {
            return core::Result<void>::err("Failed to serialize scene.glb: empty GLB output");
        }

        // 2. Prepare optional environment map payload (original bytes, RGBE .hdr + lossless
        //    .rsf32 for procedural HDR, or PNG) and full texture catalog (including HDR surface
        //    maps and unreferenced textures).
        auto envRes = prepareEnvironmentEntry(scene);
        if (!envRes) {
            return core::Result<void>::err(envRes.error());
        }
        const std::optional<PreparedEnvironmentEntry>& envEntry = envRes.value();

        auto texAssetsRes = prepareTextureAssets(scene, glb, envEntry);
        if (!texAssetsRes) {
            return core::Result<void>::err(texAssetsRes.error());
        }
        const PreparedTextureAssets& texAssets = texAssetsRes.value();

        // 3. Build compact versioned studio.json companion metadata.
        auto studioJsonRes = buildStudioJson(scene, glb, envEntry, texAssets);
        if (!studioJsonRes) {
            return core::Result<void>::err(studioJsonRes.error());
        }
        const std::string& studioJson = studioJsonRes.value();

        // 4. Assemble the ZIP archive completely in memory (100% UTF-8 path safe on all OSes).
        size_t estimatedSize = glb.glbBytes.size() + studioJson.size() + 4096u;
        if (envEntry.has_value()) {
            estimatedSize += envEntry->bytes.size() + envEntry->rawBytes.size();
        }
        for (const PreparedZipPayload& extra : texAssets.extraEntries) {
            estimatedSize += extra.bytes.size();
        }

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
            if (!envEntry->rawFile.empty() && !envEntry->rawBytes.empty()) {
                if (mz_zip_writer_add_mem(&zipWriter.archive(), envEntry->rawFile.c_str(),
                                          envEntry->rawBytes.data(), envEntry->rawBytes.size(),
                                          static_cast<mz_uint>(MZ_DEFAULT_LEVEL)) == MZ_FALSE) {
                    return core::Result<void>::err(
                        "Failed to add '" + envEntry->rawFile +
                        "' to archive: " + mzErrorMessage(zipWriter.archive()));
                }
            }
        }

        for (const PreparedZipPayload& extra : texAssets.extraEntries) {
            if (mz_zip_writer_add_mem(&zipWriter.archive(), extra.archiveFile.c_str(),
                                      extra.bytes.data(), extra.bytes.size(),
                                      extra.compressionLevel) == MZ_FALSE) {
                return core::Result<void>::err(
                    "Failed to add '" + extra.archiveFile +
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

        return atomicWriteFile(
            path, std::span<const uint8_t>{static_cast<const uint8_t*>(zipMem.get()), zipByteSize});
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
                                                   pathToUtf8Safe(path) +
                                                   "': " + mzErrorMessage(zipReader.archive()));
        }

        // 2. Extract mandatory studio.json and scene.glb entries (with size/ZIP64 pre-checks).
        auto studioBytesRes =
            extractZipEntry(zipReader.archive(), kStudioJsonEntryName, kMaxJsonFileBytes);
        if (!studioBytesRes) {
            return core::Result<scene::Scene>::err(studioBytesRes.error());
        }
        auto glbBytesRes = extractZipEntry(zipReader.archive(), kGlbEntryName, kMaxZipEntryBytes);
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

        std::vector<TextureCatalogOverride> textureCatalogOverrides;
        if (root.contains("textures")) {
            const Json& texArray = root.at("textures");
            if (!texArray.is_array()) {
                return core::Result<scene::Scene>::err(
                    "studio.json: field 'textures' must be a JSON array");
            }
            textureCatalogOverrides.reserve(texArray.size());
            std::unordered_set<uint64_t> seenTexIds;
            seenTexIds.reserve(texArray.size());
            for (size_t i = 0; i < texArray.size(); ++i) {
                auto ovRes = parseTextureCatalogOverride(texArray.at(i), i);
                if (!ovRes) {
                    return core::Result<scene::Scene>::err(ovRes.error());
                }
                if (!seenTexIds.insert(ovRes.value().id.value).second) {
                    return core::Result<scene::Scene>::err("studio.json: duplicate texture id " +
                                                           std::to_string(ovRes.value().id.value));
                }
                textureCatalogOverrides.push_back(std::move(ovRes).value());
            }
        }

        std::vector<UnreferencedMeshOverride> unreferencedMeshOverrides;
        if (root.contains("meshes")) {
            const Json& meshArray = root.at("meshes");
            if (!meshArray.is_array()) {
                return core::Result<scene::Scene>::err(
                    "studio.json: field 'meshes' must be a JSON array");
            }
            unreferencedMeshOverrides.reserve(meshArray.size());
            std::unordered_set<uint64_t> seenMeshIds;
            seenMeshIds.reserve(meshArray.size());
            for (size_t i = 0; i < meshArray.size(); ++i) {
                auto ovRes = parseUnreferencedMeshOverride(meshArray.at(i), i);
                if (!ovRes) {
                    return core::Result<scene::Scene>::err(ovRes.error());
                }
                if (!seenMeshIds.insert(ovRes.value().id.value).second) {
                    return core::Result<scene::Scene>::err("studio.json: duplicate mesh id " +
                                                           std::to_string(ovRes.value().id.value));
                }
                unreferencedMeshOverrides.push_back(ovRes.value());
            }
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

        if (!root.contains("objects") || !root.at("objects").is_array()) {
            return core::Result<scene::Scene>::err(
                "studio.json: missing required array field 'objects'");
        }
        const Json& objArray = root.at("objects");
        std::vector<ObjectOverride> objectOverrides;
        objectOverrides.reserve(objArray.size());
        for (size_t i = 0; i < objArray.size(); ++i) {
            auto ovRes = parseObjectOverride(objArray.at(i), i);
            if (!ovRes) {
                return core::Result<scene::Scene>::err(ovRes.error());
            }
            objectOverrides.push_back(std::move(ovRes).value());
        }

        if (!root.contains("lights") || !root.at("lights").is_array()) {
            return core::Result<scene::Scene>::err(
                "studio.json: missing required array field 'lights'");
        }
        const Json& lightArray = root.at("lights");
        std::vector<LightOverride> lightOverrides;
        lightOverrides.reserve(lightArray.size());
        for (size_t i = 0; i < lightArray.size(); ++i) {
            auto ovRes = parseLightOverride(lightArray.at(i), i);
            if (!ovRes) {
                return core::Result<scene::Scene>::err(ovRes.error());
            }
            lightOverrides.push_back(std::move(ovRes).value());
        }

        // 4. Parse and validate scene.glb completely in memory via cgltf.
        //    CRITICAL: run overflow-safe bounds pre-validation BEFORE buffer loading and
        //    cgltf_validate() to block sparse/bufferView integer-wraparound OOB reads.
        cgltf_options gltfOptions{};
        cgltf_data* rawGltfData = nullptr;
        const cgltf_result parseRes =
            cgltf_parse(&gltfOptions, glbBytes.data(), glbBytes.size(), &rawGltfData);
        if (parseRes != cgltf_result_success || rawGltfData == nullptr) {
            return core::Result<scene::Scene>::err("Failed to parse scene.glb: " +
                                                   std::string(cgltfResultToString(parseRes)));
        }
        CgltfDataPtr gltfData(rawGltfData);

        if (auto boundsRes = validateGltfDataBounds(gltfData.get()); !boundsRes) {
            return core::Result<scene::Scene>::err("Invalid scene.glb bounds: " +
                                                   boundsRes.error());
        }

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

        // 5a-0. Reconstruct texture catalog from studio.json when present (preserves exact
        // TextureIds across shared slots, HDR surface maps, lossless .rsf32 HDRIs, and
        // unreferenced textures without duplicating shared assets).
        std::unordered_set<core::TextureId> loadedCatalogTextureIds;
        loadedCatalogTextureIds.reserve(textureCatalogOverrides.size());
        for (const TextureCatalogOverride& ov : textureCatalogOverrides) {
            scene::Texture tex{};
            if (!ov.rawFile.empty()) {
                if (ov.rawFile.find('\0') != std::string::npos) {
                    return core::Result<scene::Scene>::err(
                        "studio.json: texture rawFile contains NUL byte");
                }
                auto rawBytesRes =
                    extractZipEntry(zipReader.archive(), ov.rawFile.c_str(), kMaxZipEntryBytes);
                if (!rawBytesRes) {
                    return core::Result<scene::Scene>::err(rawBytesRes.error());
                }
                auto decRes = decodeRsf32Texture(rawBytesRes.value(), ov.name);
                if (!decRes) {
                    return core::Result<scene::Scene>::err(
                        "Failed to decode raw float32 texture '" + ov.rawFile +
                        "': " + decRes.error());
                }
                tex = std::move(decRes).value();
            } else if (!ov.archiveFile.empty()) {
                if (ov.archiveFile.find('\0') != std::string::npos) {
                    return core::Result<scene::Scene>::err(
                        "studio.json: texture archiveFile contains NUL byte");
                }
                auto fileBytesRes =
                    extractZipEntry(zipReader.archive(), ov.archiveFile.c_str(), kMaxZipEntryBytes);
                if (!fileBytesRes) {
                    return core::Result<scene::Scene>::err(fileBytesRes.error());
                }
                const std::string displayName = !ov.name.empty() ? ov.name : ov.archiveFile;
                auto decRes =
                    loadTextureFromMemory(fileBytesRes.value(), ov.colorSpace, displayName);
                if (!decRes) {
                    return core::Result<scene::Scene>::err("Failed to decode embedded texture '" +
                                                           ov.archiveFile + "': " + decRes.error());
                }
                tex = std::move(decRes).value();
            } else if (ov.gltfImageIndex.has_value()) {
                if (static_cast<size_t>(*ov.gltfImageIndex) >= gltfData->images_count) {
                    return core::Result<scene::Scene>::err(
                        "studio.json: texture gltfImageIndex " +
                        std::to_string(*ov.gltfImageIndex) + " out of range (scene.glb has " +
                        std::to_string(gltfData->images_count) + " images)");
                }
                auto decRes = decodeEmbeddedGltfImage(
                    gltfData.get(), &gltfData->images[*ov.gltfImageIndex], ov.colorSpace, ov.name);
                if (!decRes) {
                    return core::Result<scene::Scene>::err(decRes.error());
                }
                tex = std::move(decRes).value();
            }

            tex.id = ov.id;
            tex.sourcePath.clear();
            scene.addTextureWithId(std::make_shared<const scene::Texture>(std::move(tex)));
            loadedCatalogTextureIds.insert(ov.id);
        }
        if (!loadedCatalogTextureIds.empty()) {
            scene.syncIdCounters();
        }

        // 5a. Reconstruct materials & fallback embedded surface textures (deduplicated per
        // image+colorSpace for older v1 archives without a texture catalog).
        GltfImageCache imageCache;
        std::vector<scene::Material> parsedMaterials;
        parsedMaterials.reserve(static_cast<size_t>(gltfData->materials_count));

        auto resolveMaterialTextureSlot =
            [&](const std::optional<core::TextureId>& explicitSlot, const cgltf_texture* gltfTex,
                scene::TextureColorSpace fallbackCs, core::TextureId& outSlot,
                std::string_view slotName) -> core::Result<void> {
            if (explicitSlot.has_value()) {
                if (!explicitSlot->valid()) {
                    outSlot = core::TextureId{};
                    return core::Result<void>::ok();
                }
                if (scene.findTexture(*explicitSlot) == nullptr) {
                    return core::Result<void>::err(
                        "studio.json: material " + std::string(slotName) +
                        " references unknown texture id " + std::to_string(explicitSlot->value));
                }
                outSlot = *explicitSlot;
                return core::Result<void>::ok();
            }
            if (gltfTex != nullptr) {
                auto texRes = decodeEmbeddedGltfTexture(gltfData.get(), gltfTex, fallbackCs, scene,
                                                        imageCache);
                if (!texRes) {
                    return core::Result<void>::err(texRes.error());
                }
                outSlot = texRes.value();
            }
            return core::Result<void>::ok();
        };

        for (size_t matIdx = 0; matIdx < gltfData->materials_count; ++matIdx) {
            const cgltf_material& gltfMat = gltfData->materials[matIdx];
            const auto ovIt = materialOverrides.find(static_cast<uint32_t>(matIdx));
            const MaterialOverride* ov =
                (ovIt != materialOverrides.end()) ? &ovIt->second : nullptr;

            scene::Material mat{};
            const std::string decodedMatName = decodeGltfJsonString(gltfMat.name);
            mat.name =
                !decodedMatName.empty() ? decodedMatName : ("Material " + std::to_string(matIdx));

            const cgltf_texture* gltfBaseColorTex = nullptr;
            const cgltf_texture* gltfMrTex = nullptr;
            if (gltfMat.has_pbr_metallic_roughness != 0) {
                const cgltf_pbr_metallic_roughness& pbr = gltfMat.pbr_metallic_roughness;
                mat.albedo = clampFiniteVec3(pbr.base_color_factor, 0.0f, 1.0f, glm::vec3{1.0f});
                mat.opacity = clampFinite(pbr.base_color_factor[3], 0.0f, 1.0f, 1.0f);
                mat.metallic = clampFinite(pbr.metallic_factor, 0.0f, 1.0f, 0.0f);
                mat.roughness = clampFinite(pbr.roughness_factor, 0.0f, 1.0f, 0.5f);
                gltfBaseColorTex = pbr.base_color_texture.texture;
                gltfMrTex = pbr.metallic_roughness_texture.texture;
            }

            switch (gltfMat.alpha_mode) {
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
            mat.alphaCutoff = clampFinite(gltfMat.alpha_cutoff, 0.0f, 1.0f, 0.5f);

            if (auto res = resolveMaterialTextureSlot(
                    ov ? ov->albedoTextureId : std::nullopt, gltfBaseColorTex,
                    scene::TextureColorSpace::Srgb, mat.albedoTextureId, "albedoTextureId");
                !res) {
                return core::Result<scene::Scene>::err(res.error());
            }
            if (auto res = resolveMaterialTextureSlot(
                    ov ? ov->metallicRoughnessTextureId : std::nullopt, gltfMrTex,
                    scene::TextureColorSpace::Linear, mat.metallicRoughnessTextureId,
                    "metallicRoughnessTextureId");
                !res) {
                return core::Result<scene::Scene>::err(res.error());
            }
            if (auto res = resolveMaterialTextureSlot(
                    ov ? ov->normalTextureId : std::nullopt, gltfMat.normal_texture.texture,
                    scene::TextureColorSpace::Linear, mat.normalTextureId, "normalTextureId");
                !res) {
                return core::Result<scene::Scene>::err(res.error());
            }
            if (gltfMat.normal_texture.texture != nullptr) {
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
            if (auto res = resolveMaterialTextureSlot(
                    ov ? ov->emissiveTextureId : std::nullopt, gltfMat.emissive_texture.texture,
                    scene::TextureColorSpace::Srgb, mat.emissiveTextureId, "emissiveTextureId");
                !res) {
                return core::Result<scene::Scene>::err(res.error());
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
            const cgltf_texture* gltfSheenColorTex = nullptr;
            const cgltf_texture* gltfSheenRoughTex = nullptr;
            if (gltfMat.has_sheen != 0) {
                mat.sheenColor =
                    clampFiniteVec3(gltfMat.sheen.sheen_color_factor, 0.0f, 1.0f, glm::vec3{0.0f});
                mat.sheenRoughness =
                    clampFinite(gltfMat.sheen.sheen_roughness_factor, 0.01f, 1.0f, 0.5f);
                gltfSheenColorTex = gltfMat.sheen.sheen_color_texture.texture;
                gltfSheenRoughTex = gltfMat.sheen.sheen_roughness_texture.texture;
            }
            if (auto res = resolveMaterialTextureSlot(
                    ov ? ov->sheenColorTextureId : std::nullopt, gltfSheenColorTex,
                    scene::TextureColorSpace::Srgb, mat.sheenColorTextureId, "sheenColorTextureId");
                !res) {
                return core::Result<scene::Scene>::err(res.error());
            }
            if (auto res = resolveMaterialTextureSlot(
                    ov ? ov->sheenRoughnessTextureId : std::nullopt, gltfSheenRoughTex,
                    scene::TextureColorSpace::Linear, mat.sheenRoughnessTextureId,
                    "sheenRoughnessTextureId");
                !res) {
                return core::Result<scene::Scene>::err(res.error());
            }

            const cgltf_texture* gltfIridTex = nullptr;
            const cgltf_texture* gltfIridThickTex = nullptr;
            if (gltfMat.has_iridescence != 0) {
                mat.iridescence =
                    clampFinite(gltfMat.iridescence.iridescence_factor, 0.0f, 1.0f, 0.0f);
                mat.iridescenceIor =
                    clampFinite(gltfMat.iridescence.iridescence_ior, 1.0f, 3.0f, 1.3f);
                mat.iridescenceThicknessMin = clampFinite(
                    gltfMat.iridescence.iridescence_thickness_min, 0.0f, 2000.0f, 100.0f);
                mat.iridescenceThicknessMax = clampFinite(
                    gltfMat.iridescence.iridescence_thickness_max, 0.0f, 2000.0f, 400.0f);
                gltfIridTex = gltfMat.iridescence.iridescence_texture.texture;
                gltfIridThickTex = gltfMat.iridescence.iridescence_thickness_texture.texture;
            }
            if (auto res =
                    resolveMaterialTextureSlot(ov ? ov->iridescenceTextureId : std::nullopt,
                                               gltfIridTex, scene::TextureColorSpace::Linear,
                                               mat.iridescenceTextureId, "iridescenceTextureId");
                !res) {
                return core::Result<scene::Scene>::err(res.error());
            }
            if (auto res = resolveMaterialTextureSlot(
                    ov ? ov->iridescenceThicknessTextureId : std::nullopt, gltfIridThickTex,
                    scene::TextureColorSpace::Linear, mat.iridescenceThicknessTextureId,
                    "iridescenceThicknessTextureId");
                !res) {
                return core::Result<scene::Scene>::err(res.error());
            }

            if (gltfMat.has_dispersion != 0) {
                mat.dispersion = clampFinite(gltfMat.dispersion.dispersion, 0.0f, 5.0f, 0.0f);
            }

            if (ov != nullptr) {
                mat.id = ov->id;
                mat.specular = ov->specular;
                mat.shininess = ov->shininess;
                mat.reflectivity = ov->reflectivity;
                if (ov->albedo.has_value()) {
                    mat.albedo = *ov->albedo;
                }
                if (ov->transmission.has_value()) {
                    mat.transmission = *ov->transmission;
                }
                if (ov->ior.has_value()) {
                    mat.ior = *ov->ior;
                }
                if (ov->emission.has_value()) {
                    mat.emission = *ov->emission;
                }
                if (ov->emissiveStrength.has_value()) {
                    mat.emissiveStrength = *ov->emissiveStrength;
                }
                if (ov->metallic.has_value()) {
                    mat.metallic = *ov->metallic;
                }
                if (ov->roughness.has_value()) {
                    mat.roughness = *ov->roughness;
                }
                if (ov->anisotropy.has_value()) {
                    mat.anisotropy = *ov->anisotropy;
                }
                if (ov->anisotropyRotationDeg.has_value()) {
                    mat.anisotropyRotationDeg = *ov->anisotropyRotationDeg;
                }
                if (ov->clearcoat.has_value()) {
                    mat.clearcoat = *ov->clearcoat;
                }
                if (ov->clearcoatRoughness.has_value()) {
                    mat.clearcoatRoughness = *ov->clearcoatRoughness;
                }
                if (ov->volumeAttenuationColor.has_value()) {
                    mat.volumeAttenuationColor = *ov->volumeAttenuationColor;
                }
                if (ov->volumeAttenuationDistance.has_value()) {
                    mat.volumeAttenuationDistance = *ov->volumeAttenuationDistance;
                }
                if (ov->alphaMode.has_value()) {
                    mat.alphaMode = *ov->alphaMode;
                }
                if (ov->alphaCutoff.has_value()) {
                    mat.alphaCutoff = *ov->alphaCutoff;
                }
                if (ov->opacity.has_value()) {
                    mat.opacity = *ov->opacity;
                }
                if (ov->sheenColor.has_value()) {
                    mat.sheenColor = *ov->sheenColor;
                }
                if (ov->sheenRoughness.has_value()) {
                    mat.sheenRoughness = *ov->sheenRoughness;
                }
                if (ov->iridescence.has_value()) {
                    mat.iridescence = *ov->iridescence;
                }
                if (ov->iridescenceIor.has_value()) {
                    mat.iridescenceIor = *ov->iridescenceIor;
                }
                if (ov->iridescenceThicknessMin.has_value()) {
                    mat.iridescenceThicknessMin = *ov->iridescenceThicknessMin;
                }
                if (ov->iridescenceThicknessMax.has_value()) {
                    mat.iridescenceThicknessMax = *ov->iridescenceThicknessMax;
                }
                if (ov->dispersion.has_value()) {
                    mat.dispersion = *ov->dispersion;
                }
                if (ov->mediumPriority.has_value()) {
                    mat.mediumPriority = *ov->mediumPriority;
                }
                if (ov->subsurfaceWeight.has_value()) {
                    mat.subsurfaceWeight = *ov->subsurfaceWeight;
                }
                if (ov->subsurfaceRadius.has_value()) {
                    mat.subsurfaceRadius = *ov->subsurfaceRadius;
                }
                if (ov->subsurfaceAnisotropy.has_value()) {
                    mat.subsurfaceAnisotropy = *ov->subsurfaceAnisotropy;
                }
                if (ov->normalStrength.has_value()) {
                    mat.normalStrength = *ov->normalStrength;
                }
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
        // Pass 1: Validate all node indices and register ALL explicit MeshIds (both referenced and
        // unreferenced) FIRST so fallback `meshId: 0` allocations can NEVER collide with or be
        // overwritten by a later object's explicit MeshId.
        std::unordered_set<core::MeshId> loadedMeshIds;
        for (const ObjectOverride& ov : objectOverrides) {
            if (static_cast<size_t>(ov.gltfNodeIndex) >= gltfData->nodes_count) {
                return core::Result<scene::Scene>::err(
                    "studio.json: gltfNodeIndex " + std::to_string(ov.gltfNodeIndex) +
                    " out of range (scene.glb has " + std::to_string(gltfData->nodes_count) +
                    " nodes)");
            }
            if (ov.primitive != scene::PrimitiveType::Mesh || !ov.hasMeshGeometry) {
                continue;
            }
            const cgltf_node* node = &gltfData->nodes[ov.gltfNodeIndex];
            if (node->mesh == nullptr || node->mesh->primitives_count == 0u) {
                return core::Result<scene::Scene>::err("scene.glb: mesh object node " +
                                                       std::to_string(ov.gltfNodeIndex) +
                                                       " has no mesh geometry");
            }
            if (ov.meshId.valid() && loadedMeshIds.find(ov.meshId) == loadedMeshIds.end()) {
                const std::string decodedNodeName = decodeGltfJsonString(node->name);
                const std::string fallbackName =
                    !decodedNodeName.empty() ? decodedNodeName
                                             : std::string(scene::primitiveTypeName(ov.primitive));
                auto meshRes = extractArchiveGltfPrimitive(*node->mesh, 0u, fallbackName);
                if (!meshRes) {
                    return core::Result<scene::Scene>::err(meshRes.error());
                }
                scene::TriangleMesh mesh = std::move(meshRes).value();
                mesh.id = ov.meshId;
                mesh.sourcePath.clear();
                scene.addMeshWithId(std::make_shared<const scene::TriangleMesh>(std::move(mesh)));
                loadedMeshIds.insert(ov.meshId);
            }
        }

        for (const UnreferencedMeshOverride& um : unreferencedMeshOverrides) {
            if (static_cast<size_t>(um.gltfMeshIndex) >= gltfData->meshes_count) {
                return core::Result<scene::Scene>::err(
                    "studio.json: mesh gltfMeshIndex " + std::to_string(um.gltfMeshIndex) +
                    " out of range (scene.glb has " + std::to_string(gltfData->meshes_count) +
                    " meshes)");
            }
            if (loadedMeshIds.find(um.id) != loadedMeshIds.end()) {
                continue;
            }
            auto meshRes = extractArchiveGltfPrimitive(gltfData->meshes[um.gltfMeshIndex], 0u,
                                                       "Mesh " + std::to_string(um.id.value));
            if (!meshRes) {
                return core::Result<scene::Scene>::err(meshRes.error());
            }
            scene::TriangleMesh mesh = std::move(meshRes).value();
            mesh.id = um.id;
            mesh.sourcePath.clear();
            scene.addMeshWithId(std::make_shared<const scene::TriangleMesh>(std::move(mesh)));
            loadedMeshIds.insert(um.id);
        }

        // Advance m_nextMeshId strictly above every explicit MeshId before allocating fallbacks.
        scene.syncIdCounters();

        // Pass 2: Build SceneObjects and allocate fallback IDs only for `meshId == 0` meshes.
        std::unordered_map<const cgltf_mesh*, core::MeshId> fallbackMeshCache;
        std::vector<scene::SceneObject> parsedObjects;
        parsedObjects.reserve(objectOverrides.size());

        for (const ObjectOverride& ov : objectOverrides) {
            const cgltf_node* node = &gltfData->nodes[ov.gltfNodeIndex];

            core::Transform worldTransform{};
            if (ov.transform.has_value()) {
                worldTransform = *ov.transform;
            } else {
                cgltf_float rawWorld[16];
                cgltf_node_transform_world(node, rawWorld);
                worldTransform = core::Transform::fromMatrix(cgltfMatrixToGlm(rawWorld));
                worldTransform.scale = worldTransform.safeScale();
            }

            const std::string decodedNodeName = decodeGltfJsonString(node->name);

            scene::SceneObject obj{};
            obj.id = ov.id;
            obj.name = !decodedNodeName.empty()
                           ? decodedNodeName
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
                if (!ov.hasMeshGeometry) {
                    obj.meshId = core::MeshId{};
                } else if (ov.meshId.valid()) {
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
            const std::string decodedLightName = decodeGltfJsonString(gltfLight.name);
            scene::Light light{};
            light.id = ov.id;
            light.name = !decodedLightName.empty()
                             ? decodedLightName
                             : (std::string(scene::lightTypeName(ov.type)) + " Light");
            light.type = ov.type;
            if (ov.color.has_value()) {
                light.color = *ov.color;
            } else {
                light.color = glm::vec3{
                    std::max(0.0f, finiteOr(gltfLight.color[0], 1.0f)),
                    std::max(0.0f, finiteOr(gltfLight.color[1], 1.0f)),
                    std::max(0.0f, finiteOr(gltfLight.color[2], 1.0f)),
                };
            }
            if (ov.intensity.has_value()) {
                light.intensity = *ov.intensity;
            } else {
                light.intensity = std::max(0.0f, finiteOr(gltfLight.intensity, 1.0f));
            }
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

        if (studioSettings.environmentTextureId.valid() &&
            loadedCatalogTextureIds.contains(studioSettings.environmentTextureId)) {
            scene.renderSettings().environmentTextureId = studioSettings.environmentTextureId;
        } else if (!studioSettings.environmentRawFile.empty()) {
            if (studioSettings.environmentRawFile.find('\0') != std::string::npos) {
                return core::Result<scene::Scene>::err(
                    "studio.json: environmentRawFile contains NUL byte");
            }
            auto rawBytesRes = extractZipEntry(
                zipReader.archive(), studioSettings.environmentRawFile.c_str(), kMaxZipEntryBytes);
            if (!rawBytesRes) {
                return core::Result<scene::Scene>::err(rawBytesRes.error());
            }
            const std::string envDisplayName = !studioSettings.environmentName.empty()
                                                   ? studioSettings.environmentName
                                                   : studioSettings.environmentRawFile;
            auto envTexRes = decodeRsf32Texture(rawBytesRes.value(), envDisplayName);
            if (!envTexRes) {
                return core::Result<scene::Scene>::err(
                    "Failed to decode raw float32 environment map '" +
                    studioSettings.environmentRawFile + "': " + envTexRes.error());
            }
            scene.renderSettings().environmentTextureId =
                scene.addTexture(std::move(envTexRes).value());
        } else if (!studioSettings.environmentFile.empty()) {
            if (studioSettings.environmentFile.find('\0') != std::string::npos) {
                return core::Result<scene::Scene>::err(
                    "studio.json: environmentFile contains NUL byte");
            }
            auto envBytesRes = extractZipEntry(
                zipReader.archive(), studioSettings.environmentFile.c_str(), kMaxZipEntryBytes);
            if (!envBytesRes) {
                return core::Result<scene::Scene>::err(envBytesRes.error());
            }
            const std::vector<uint8_t>& envBytes = envBytesRes.value();

            // Sniff magic bytes FIRST; only consult file extension when magic is unrecognized.
            const std::string_view magicMime = detectImageMimeFromMagic(envBytes);
            const bool isHdr = (magicMime == "image/vnd.radiance") ||
                               (magicMime.empty() &&
                                toLowerAscii(studioSettings.environmentFile).ends_with(".hdr"));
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
    try {
        const std::string ext = toLowerAscii(pathToUtf8Safe(path.extension()));
        return ext == ".raysplitter";
    } catch (...) {
        return false;
    }
}

core::Result<void> saveProjectToFile(const scene::Scene& scene, const std::filesystem::path& path) {
    try {
        if (hasRaySplitterArchiveExtension(path)) {
            return saveSceneArchiveToFile(scene, path);
        }
        return saveSceneToFile(scene, path);
    } catch (const std::exception& ex) {
        return core::Result<void>::err(std::string("Failed to save project file: ") + ex.what());
    } catch (...) {
        return core::Result<void>::err("Unknown error saving project file");
    }
}

core::Result<scene::Scene> loadProjectFromFile(const std::filesystem::path& path) {
    try {
        if (hasRaySplitterArchiveExtension(path)) {
            return loadSceneArchiveFromFile(path);
        }
        return loadSceneFromFile(path);
    } catch (const std::exception& ex) {
        return core::Result<scene::Scene>::err(std::string("Failed to load project file: ") +
                                               ex.what());
    } catch (...) {
        return core::Result<scene::Scene>::err("Unknown error loading project file");
    }
}

} // namespace rs::io
