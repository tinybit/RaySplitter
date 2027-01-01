#include "io/texture_io.hpp"

#include "io/io_utils.hpp"
#include "io/recent_files.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 16384
#define STBI_THREAD_LOCAL thread_local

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

#include <stb_image.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace rs::io {
namespace {

constexpr uint32_t kLdrChannels = 4;
constexpr uint32_t kHdrChannels = 3;
constexpr uint64_t kMaxDecodedTexturePixels =
    static_cast<uint64_t>(kMaxImageDimension) * static_cast<uint64_t>(kMaxImageDimension);
constexpr uint64_t kMaxTextureFileBytes = 512ull * 1024ull * 1024ull; // 512 MiB

struct StbiDeleter {
    void operator()(void* ptr) const noexcept {
        if (ptr != nullptr) {
            stbi_image_free(ptr);
        }
    }
};

using StbiU8Ptr = std::unique_ptr<stbi_uc, StbiDeleter>;
using StbiFloatPtr = std::unique_ptr<float, StbiDeleter>;

void ensureTopLeftOrigin() noexcept {
    // glTF and Texture::sampleBilinear share top-left UV origin; OBJ V-flip is applied on import.
    static std::once_flag s_initFlag;
    std::call_once(s_initFlag, []() noexcept { stbi_set_flip_vertically_on_load(0); });
}

[[nodiscard]] std::string stbiFailureMessage() {
    const char* reason = stbi_failure_reason();
    return (reason != nullptr && reason[0] != '\0') ? std::string(reason)
                                                    : std::string("unknown image decode error");
}

void preserveEncodedBytesIfSupported(scene::Texture& texture, std::span<const uint8_t> bytes) {
    // Sniff strictly from magic bytes and preserve only when the container format matches the
    // decoded color space (e.g. never attach image/jpeg bytes to an HdrFloat texture).
    const std::string_view mimeType = detectImageMimeFromMagic(bytes);
    if (mimeType.empty()) {
        return;
    }
    const bool isRadiance = (mimeType == "image/vnd.radiance");
    if (texture.isHdr() != isRadiance) {
        return;
    }
    texture.encodedBytes.assign(bytes.begin(), bytes.end());
    texture.encodedMimeType = std::string(mimeType);
}

[[nodiscard]] core::Result<std::vector<uint8_t>> readFileBytes(const std::filesystem::path& path) {
    if (path.empty()) {
        return core::Result<std::vector<uint8_t>>::err("Texture file path cannot be empty");
    }

    const std::string utf8Path = pathToUtf8Safe(path);

    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::status(path, ec);
    if (ec || !std::filesystem::exists(st)) {
        if (ec) {
            return core::Result<std::vector<uint8_t>>::err("Failed to check texture file '" +
                                                           utf8Path + "': " + ec.message());
        }
        return core::Result<std::vector<uint8_t>>::err("Texture file does not exist: '" + utf8Path +
                                                       "'");
    }

    if (std::filesystem::is_directory(st)) {
        return core::Result<std::vector<uint8_t>>::err(
            "Texture path is a directory, not a file: '" + utf8Path + "'");
    }
    if (!std::filesystem::is_regular_file(st)) {
        return core::Result<std::vector<uint8_t>>::err("Texture path is not a regular file: '" +
                                                       utf8Path + "'");
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return core::Result<std::vector<uint8_t>>::err(
            "Failed to open texture file for reading: '" + utf8Path + "'");
    }

    const std::streampos endPos = in.tellg();
    if (endPos < 0) {
        return core::Result<std::vector<uint8_t>>::err("Failed to determine texture file size: '" +
                                                       utf8Path + "'");
    }

    const auto byteCount = static_cast<uint64_t>(endPos);
    if (byteCount == 0) {
        return core::Result<std::vector<uint8_t>>::err("Texture file is empty: '" + utf8Path + "'");
    }
    if (byteCount > kMaxTextureFileBytes ||
        byteCount > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        return core::Result<std::vector<uint8_t>>::err(
            "Texture file exceeds maximum supported decode size: '" + utf8Path + "'");
    }

    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(byteCount));
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in || in.gcount() != static_cast<std::streamsize>(bytes.size())) {
        return core::Result<std::vector<uint8_t>>::err("I/O error reading texture file: '" +
                                                       utf8Path + "'");
    }

    return core::Result<std::vector<uint8_t>>::ok(std::move(bytes));
}

} // namespace

core::Result<scene::Texture> loadTextureFromMemory(std::span<const uint8_t> bytes,
                                                   scene::TextureColorSpace colorSpace,
                                                   std::string name) {
    try {
        if (bytes.empty()) {
            return core::Result<scene::Texture>::err(
                "Cannot decode texture from empty memory buffer");
        }
        if (bytes.size() > kMaxTextureFileBytes ||
            bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return core::Result<scene::Texture>::err(
                "Texture memory buffer exceeds safe decode size limit");
        }

        ensureTopLeftOrigin();

        const int byteLen = static_cast<int>(bytes.size());

        // Pre-validate image header dimensions before full pixel allocation (blocks PNG/HDR bombs).
        int probeW = 0;
        int probeH = 0;
        int probeComp = 0;
        if (stbi_info_from_memory(bytes.data(), byteLen, &probeW, &probeH, &probeComp) != 0) {
            if (probeW <= 0 || probeH <= 0 || static_cast<uint32_t>(probeW) > kMaxImageDimension ||
                static_cast<uint32_t>(probeH) > kMaxImageDimension ||
                static_cast<uint64_t>(probeW) * static_cast<uint64_t>(probeH) >
                    kMaxDecodedTexturePixels) {
                return core::Result<scene::Texture>::err(
                    "Texture dimensions exceed safe limit (" + std::to_string(probeW) + "x" +
                    std::to_string(probeH) + ", max " + std::to_string(kMaxImageDimension) + "px)");
            }
        }

        const bool isHdrFile = stbi_is_hdr_from_memory(bytes.data(), byteLen) != 0;
        const bool decodeAsHdr = (colorSpace == scene::TextureColorSpace::HdrFloat) || isHdrFile;

        scene::Texture texture;
        texture.name = name.empty() ? std::string("Texture") : sanitizeUtf8(name);

        if (decodeAsHdr) {
            int width = 0;
            int height = 0;
            int channelsInFile = 0;
            StbiFloatPtr pixels{stbi_loadf_from_memory(bytes.data(), byteLen, &width, &height,
                                                       &channelsInFile,
                                                       static_cast<int>(kHdrChannels))};
            if (!pixels || width <= 0 || height <= 0) {
                return core::Result<scene::Texture>::err(
                    "Failed to decode HDR texture '" + texture.name + "': " + stbiFailureMessage());
            }

            const uint64_t pixelCount =
                static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
            if (static_cast<uint32_t>(width) > kMaxImageDimension ||
                static_cast<uint32_t>(height) > kMaxImageDimension ||
                pixelCount > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) /
                                 static_cast<uint64_t>(kHdrChannels)) {
                return core::Result<scene::Texture>::err(
                    "HDR texture dimensions exceed safe limit: '" + texture.name + "'");
            }

            const size_t valueCount =
                static_cast<size_t>(pixelCount * static_cast<uint64_t>(kHdrChannels));
            texture.colorSpace = scene::TextureColorSpace::HdrFloat;
            texture.width = static_cast<uint32_t>(width);
            texture.height = static_cast<uint32_t>(height);
            texture.rgbFloat.resize(valueCount);

            const float* src = pixels.get();
            for (size_t i = 0; i < valueCount; ++i) {
                const float v = src[i];
                texture.rgbFloat[i] = std::isfinite(v) ? std::max(0.0f, v) : 0.0f;
            }
            preserveEncodedBytesIfSupported(texture, bytes);
            return core::Result<scene::Texture>::ok(std::move(texture));
        }

        int width = 0;
        int height = 0;
        int channelsInFile = 0;
        StbiU8Ptr pixels{stbi_load_from_memory(bytes.data(), byteLen, &width, &height,
                                               &channelsInFile, static_cast<int>(kLdrChannels))};
        if (!pixels || width <= 0 || height <= 0) {
            return core::Result<scene::Texture>::err("Failed to decode texture '" + texture.name +
                                                     "': " + stbiFailureMessage());
        }

        const uint64_t pixelCount = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
        if (static_cast<uint32_t>(width) > kMaxImageDimension ||
            static_cast<uint32_t>(height) > kMaxImageDimension ||
            pixelCount > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) /
                             static_cast<uint64_t>(kLdrChannels)) {
            return core::Result<scene::Texture>::err("Texture dimensions exceed safe limit: '" +
                                                     texture.name + "'");
        }

        const size_t byteCount =
            static_cast<size_t>(pixelCount * static_cast<uint64_t>(kLdrChannels));
        texture.colorSpace = colorSpace;
        texture.width = static_cast<uint32_t>(width);
        texture.height = static_cast<uint32_t>(height);
        texture.rgba8.assign(pixels.get(), pixels.get() + byteCount);
        preserveEncodedBytesIfSupported(texture, bytes);
        return core::Result<scene::Texture>::ok(std::move(texture));
    } catch (const std::exception& ex) {
        return core::Result<scene::Texture>::err(std::string("Failed to decode texture: ") +
                                                 ex.what());
    } catch (...) {
        return core::Result<scene::Texture>::err("Unknown error decoding texture from memory");
    }
}

core::Result<scene::Texture> loadTextureFromFile(const std::filesystem::path& path,
                                                 scene::TextureColorSpace colorSpace) {
    try {
        auto bytesRes = readFileBytes(path);
        if (!bytesRes) {
            return core::Result<scene::Texture>::err(bytesRes.error());
        }

        const std::string utf8Path = pathToUtf8Safe(path);
        std::string texName = pathToUtf8Safe(path.filename());
        if (texName.empty()) {
            texName = utf8Path;
        }

        auto texRes = loadTextureFromMemory(bytesRes.value(), colorSpace, std::move(texName));
        if (!texRes) {
            return core::Result<scene::Texture>::err("Failed to load texture '" + utf8Path +
                                                     "': " + texRes.error());
        }

        scene::Texture texture = std::move(texRes).value();
        texture.sourcePath = utf8Path;
        return core::Result<scene::Texture>::ok(std::move(texture));
    } catch (const std::exception& ex) {
        return core::Result<scene::Texture>::err(std::string("Failed to load texture file: ") +
                                                 ex.what());
    } catch (...) {
        return core::Result<scene::Texture>::err("Unknown error loading texture file");
    }
}

core::Result<scene::Texture> loadEnvironmentMapFromFile(const std::filesystem::path& path) {
    try {
        auto bytesRes = readFileBytes(path);
        if (!bytesRes) {
            return core::Result<scene::Texture>::err(bytesRes.error());
        }

        ensureTopLeftOrigin();
        const auto& bytes = bytesRes.value();
        const bool isHdr =
            stbi_is_hdr_from_memory(bytes.data(), static_cast<int>(bytes.size())) != 0;
        const scene::TextureColorSpace colorSpace =
            isHdr ? scene::TextureColorSpace::HdrFloat : scene::TextureColorSpace::Srgb;

        const std::string utf8Path = pathToUtf8Safe(path);
        std::string texName = pathToUtf8Safe(path.filename());
        if (texName.empty()) {
            texName = utf8Path;
        }

        auto texRes = loadTextureFromMemory(bytes, colorSpace, std::move(texName));
        if (!texRes) {
            return core::Result<scene::Texture>::err("Failed to load environment map '" + utf8Path +
                                                     "': " + texRes.error());
        }

        scene::Texture texture = std::move(texRes).value();
        texture.sourcePath = utf8Path;
        return core::Result<scene::Texture>::ok(std::move(texture));
    } catch (const std::exception& ex) {
        return core::Result<scene::Texture>::err(std::string("Failed to load environment map: ") +
                                                 ex.what());
    } catch (...) {
        return core::Result<scene::Texture>::err("Unknown error loading environment map");
    }
}

} // namespace rs::io
