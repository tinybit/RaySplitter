#include "io/image_io.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

#define STB_IMAGE_WRITE_IMPLEMENTATION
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

constexpr uint32_t kRgbaChannels = 4;

struct StreamWriteContext {
    std::ofstream* stream = nullptr;
    bool writeFailed = false;
};

[[nodiscard]] std::string pathToUtf8(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

void writePngChunkCallback(void* context, void* data, int size) {
    auto* ctx = static_cast<StreamWriteContext*>(context);
    if (ctx == nullptr || ctx->stream == nullptr || ctx->writeFailed) {
        return;
    }
    if (size < 0 || (size > 0 && data == nullptr)) {
        ctx->writeFailed = true;
        return;
    }
    if (size == 0) {
        return;
    }

    try {
        ctx->stream->write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        if (!(*ctx->stream)) {
            ctx->writeFailed = true;
        }
    } catch (...) {
        ctx->writeFailed = true;
    }
}

} // namespace

core::Result<void> saveRgba8ToPng(uint32_t width, uint32_t height, std::span<const uint8_t> rgba8,
                                  const std::filesystem::path& path) {
    try {
        if (width == 0 || height == 0) {
            return core::Result<void>::err("PNG image dimensions must be greater than zero (got " +
                                           std::to_string(width) + "x" + std::to_string(height) +
                                           ")");
        }

        // stb_image_write internally indexes and allocates filtered scanlines with signed 32-bit
        // int: (width * 4 + 1) * height plus zlib/PNG framing headroom must stay well below
        // INT_MAX.
        constexpr uint32_t kMaxPngDimension = 16384u;
        constexpr uint64_t kMaxFilteredBytes =
            static_cast<uint64_t>(std::numeric_limits<int>::max()) / 2u;
        const uint64_t stride64 =
            static_cast<uint64_t>(width) * static_cast<uint64_t>(kRgbaChannels);
        const uint64_t filteredBytes = (stride64 + 1u) * static_cast<uint64_t>(height);
        if (width > kMaxPngDimension || height > kMaxPngDimension ||
            filteredBytes > kMaxFilteredBytes) {
            return core::Result<void>::err("PNG image dimensions exceed safe encoder limits (" +
                                           std::to_string(width) + "x" + std::to_string(height) +
                                           ", max " + std::to_string(kMaxPngDimension) + "px)");
        }

        const uint64_t pixelCount = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
        if (pixelCount > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) /
                             static_cast<uint64_t>(kRgbaChannels)) {
            return core::Result<void>::err("PNG image byte size overflows addressable memory");
        }

        const size_t requiredBytes =
            static_cast<size_t>(pixelCount * static_cast<uint64_t>(kRgbaChannels));
        if (rgba8.size() < requiredBytes) {
            return core::Result<void>::err("RGBA8 buffer too small for " + std::to_string(width) +
                                           "x" + std::to_string(height) +
                                           " image (expected at least " +
                                           std::to_string(requiredBytes) + " bytes, got " +
                                           std::to_string(rgba8.size()) + ")");
        }

        if (path.empty()) {
            return core::Result<void>::err("PNG output path cannot be empty");
        }

        std::error_code ec;
        if (std::filesystem::is_directory(path, ec) || !path.has_filename()) {
            return core::Result<void>::err("Target PNG path is a directory, not a file: '" +
                                           pathToUtf8(path) + "'");
        }

        // Write to a sibling temporary file in the same directory so rename stays on one volume.
        std::filesystem::path tempPath = path;
        tempPath += ".tmp";

        {
            errno = 0;
            std::ofstream out(tempPath, std::ios::binary | std::ios::trunc);
            if (!out.is_open()) {
                const int errCode = errno;
                const std::string osReason = (errCode != 0)
                                                 ? (": " + std::generic_category().message(errCode))
                                                 : std::string{};
                return core::Result<void>::err("Failed to open temporary PNG file for writing: '" +
                                               pathToUtf8(tempPath) + "'" + osReason);
            }

            StreamWriteContext ctx{&out, false};
            const int encodedOk = stbi_write_png_to_func(
                &writePngChunkCallback, &ctx, static_cast<int>(width), static_cast<int>(height),
                static_cast<int>(kRgbaChannels), rgba8.data(), static_cast<int>(stride64));

            out.flush();
            const bool streamOk = static_cast<bool>(out);
            out.close();

            if (encodedOk == 0 || ctx.writeFailed || !streamOk || out.fail()) {
                std::error_code removeEc;
                std::filesystem::remove(tempPath, removeEc);
                if (encodedOk == 0) {
                    return core::Result<void>::err("PNG encoder failed while writing '" +
                                                   pathToUtf8(path) + "'");
                }
                return core::Result<void>::err("Failed to write PNG data to temporary file: '" +
                                               pathToUtf8(tempPath) + "'");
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
            return core::Result<void>::err("Failed to replace target PNG file '" +
                                           pathToUtf8(path) + "': " + renameEc.message());
        }

        return core::Result<void>::ok();
    } catch (const std::exception& ex) {
        return core::Result<void>::err(std::string("Failed to save PNG file: ") + ex.what());
    } catch (...) {
        return core::Result<void>::err("Unknown error saving PNG file");
    }
}

core::Result<void> saveFramebufferToPng(const scene::Framebuffer& framebuffer,
                                        const std::filesystem::path& path) {
    try {
        std::vector<uint8_t> rgba8;
        uint32_t width = 0;
        uint32_t height = 0;
        if (!framebuffer.copyRgba8(rgba8, width, height) || width == 0 || height == 0) {
            return core::Result<void>::err("Cannot save PNG: framebuffer is empty");
        }
        return saveRgba8ToPng(width, height, rgba8, path);
    } catch (const std::exception& ex) {
        return core::Result<void>::err(std::string("Failed to save framebuffer PNG: ") + ex.what());
    } catch (...) {
        return core::Result<void>::err("Unknown error saving framebuffer PNG");
    }
}

} // namespace rs::io
