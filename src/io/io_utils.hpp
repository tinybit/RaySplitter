#pragma once

#include "core/result.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>

struct cgltf_data;

namespace rs::io {

/// Shared safety ceilings against untrusted memory bombs across all RaySplitter I/O loaders.
inline constexpr uint32_t kMaxImageDimension = 16384u;
inline constexpr uint64_t kMaxPngFilteredBytes =
    (static_cast<uint64_t>(kMaxImageDimension) * 4u + 1u) *
    static_cast<uint64_t>(kMaxImageDimension);
inline constexpr size_t kMaxJsonFileBytes = 256ull * 1024ull * 1024ull;   // 256 MiB
inline constexpr size_t kMaxZipEntryBytes = 512ull * 1024ull * 1024ull;   // 512 MiB
inline constexpr size_t kMaxGltfBufferBytes = 512ull * 1024ull * 1024ull; // 512 MiB
inline constexpr uint64_t kMaxGltfAccessorElements = 100'000'000ull;      // 100M vertices/indices

/// Exception-safe UTF-8 path conversions without strict-aliasing UB (`reinterpret_cast<char8_t*>`).
[[nodiscard]] std::string pathToUtf8Safe(const std::filesystem::path& path);
[[nodiscard]] std::filesystem::path utf8ToPathSafe(std::string_view utf8);

/// Sanitizes an arbitrary byte string into strictly valid UTF-8, replacing malformed byte
/// sequences with U+FFFD so `nlohmann::json::dump()` and macOS `NSString` never fail or throw.
[[nodiscard]] std::string sanitizeUtf8(std::string_view input);

/// Serializes JSON with `error_handler_t::replace` so invalid UTF-8 never throws `type_error.316`.
[[nodiscard]] std::string dumpJsonSafe(const nlohmann::json& value, int indent = -1);

/// Decodes a raw JSON-escaped string emitted by `cgltf` (handles `\"`, `\\`, `\/`, `\b`, `\f`,
/// `\n`, `\r`, `\t`, and `\uXXXX` including UTF-16 surrogate pairs) and returns valid UTF-8.
[[nodiscard]] std::string decodeGltfJsonString(const char* raw);

/// Detects canonical image MIME type strictly from file magic bytes (never trusts a caller hint
/// over actual payload headers). Returns `"image/png"`, `"image/jpeg"`, `"image/vnd.radiance"`,
/// or empty string if unrecognized.
[[nodiscard]] std::string_view detectImageMimeFromMagic(std::span<const uint8_t> bytes) noexcept;

/// Safely resolves a relative external asset URI (e.g. from `.gltf`, `.obj`, `.mtl`) strictly
/// inside `baseDir`. Rejects NUL bytes, percent-encoded NULs (`%00`), absolute paths, Windows
/// drive/UNC paths, `..` traversal escaping `baseDir`, and non-regular files (e.g. `/dev/zero`).
[[nodiscard]] core::Result<std::filesystem::path>
resolveSafeRelativeAssetPath(const std::filesystem::path& baseDir, std::string_view rawUri,
                             bool percentDecode = false);

/// Overflow-safe pre-validation for `cgltf_data` executed BEFORE `cgltf_validate()` and buffer
/// loading: checks 64-bit buffer/bufferView/accessor/sparse bounds without wraparound, caps
/// `data:` base64 and bufferView-less accessor allocations, and rejects unsupported
/// `extensionsRequired` (such as `KHR_draco_mesh_compression`).
[[nodiscard]] core::Result<void> validateGltfDataBounds(const cgltf_data* data);

/// Atomically writes `bytes` to `targetPath` using a unique per-process/per-call temporary file in
/// the same directory, OS file-buffer flush (`fsync` / `_commit`), and atomic replacement
/// (`MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)` on Windows, `rename` on
/// POSIX). Preserves symlink target resolution when `targetPath` is a symlink.
[[nodiscard]] core::Result<void> atomicWriteFile(const std::filesystem::path& targetPath,
                                                 std::span<const uint8_t> bytes);

[[nodiscard]] core::Result<void> atomicWriteFile(const std::filesystem::path& targetPath,
                                                 std::string_view text);

/// Atomically writes via a streaming writer callback writing to a unique temp file path.
/// The callback receives the unique temp `std::filesystem::path` and returns `Result<void>`.
[[nodiscard]] core::Result<void> atomicWriteWithTempFile(
    const std::filesystem::path& targetPath,
    const std::function<core::Result<void>(const std::filesystem::path&)>& writeTempFn);

/// Best-effort OS-level file flush (`fsync` on POSIX, `FlushFileBuffers` on Windows).
void flushFileDescriptor(const std::filesystem::path& path) noexcept;

} // namespace rs::io
