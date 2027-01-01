#include "io/io_utils.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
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
#pragma GCC diagnostic ignored "-Wpedantic"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#endif

#include <cgltf.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace rs::io {

namespace {

[[nodiscard]] uint64_t currentProcessId() noexcept {
#if defined(_WIN32)
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

[[nodiscard]] bool hasMagicPrefix(std::span<const uint8_t> bytes,
                                  std::span<const uint8_t> magic) noexcept {
    return bytes.size() >= magic.size() &&
           std::memcmp(bytes.data(), magic.data(), magic.size()) == 0;
}

[[nodiscard]] bool hasAsciiPrefix(std::span<const uint8_t> bytes,
                                  std::string_view prefix) noexcept {
    return bytes.size() >= prefix.size() &&
           std::memcmp(bytes.data(), prefix.data(), prefix.size()) == 0;
}

[[nodiscard]] int hexDigitValue(char ch) noexcept {
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
        return 10 + (ch - 'a');
    }
    if (ch >= 'A' && ch <= 'F') {
        return 10 + (ch - 'A');
    }
    return -1;
}

void appendUtf8Codepoint(std::string& out, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        cp = 0xFFFDu;
    }
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

[[nodiscard]] bool checkedAddU64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] bool checkedMulU64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] bool isSupportedGltfRequiredExtension(std::string_view ext) noexcept {
    return ext == "KHR_materials_ior" || ext == "KHR_materials_specular" ||
           ext == "KHR_materials_transmission" || ext == "KHR_materials_emissive_strength" ||
           ext == "KHR_materials_clearcoat" || ext == "KHR_materials_anisotropy" ||
           ext == "KHR_materials_volume" || ext == "KHR_materials_unlit" ||
           ext == "KHR_lights_punctual";
}

[[nodiscard]] bool isAsciiCaseInsensitivePrefix(std::string_view s,
                                                std::string_view prefix) noexcept {
    if (s.size() < prefix.size()) {
        return false;
    }
    for (size_t i = 0; i < prefix.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(s[i]);
        const unsigned char b = static_cast<unsigned char>(prefix[i]);
        if (std::tolower(a) != std::tolower(b)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::filesystem::path resolveWriteTarget(const std::filesystem::path& targetPath) {
    // If targetPath is an existing symlink, replace the resolved destination rather than
    // clobbering the symlink itself.
    std::error_code ec;
    if (std::filesystem::is_symlink(targetPath, ec) && !ec) {
        const std::filesystem::path resolved = std::filesystem::weakly_canonical(targetPath, ec);
        if (!ec && !resolved.empty()) {
            return resolved;
        }
    }
    return targetPath;
}

[[nodiscard]] std::filesystem::path makeUniqueTempPath(const std::filesystem::path& targetPath) {
    static std::atomic<uint64_t> s_seq{0};
    const uint64_t pid = currentProcessId();
    const uint64_t seq = s_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::filesystem::path dir = targetPath.parent_path();
    const std::string stem = pathToUtf8Safe(targetPath.filename());
    const std::string tempName = "." + (stem.empty() ? std::string("raysplitter") : stem) +
                                 ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    return dir.empty() ? utf8ToPathSafe(tempName) : (dir / utf8ToPathSafe(tempName));
}

} // namespace

std::string pathToUtf8Safe(const std::filesystem::path& path) {
    try {
        if (path.empty()) {
            return {};
        }
        const std::u8string u8 = path.u8string();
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

std::filesystem::path utf8ToPathSafe(std::string_view utf8) {
    try {
        std::u8string u8;
        u8.reserve(utf8.size());
        for (const char ch : utf8) {
            u8.push_back(static_cast<char8_t>(static_cast<unsigned char>(ch)));
        }
        return std::filesystem::path(u8);
    } catch (...) {
        return {};
    }
}

std::string sanitizeUtf8(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    const size_t n = input.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(input[i]);
        if (b0 <= 0x7Fu) {
            out.push_back(static_cast<char>(b0));
            ++i;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1u < n) {
                const uint8_t b1 = static_cast<uint8_t>(input[i + 1u]);
                const uint32_t cp = ((uint32_t{b0} & 0x1Fu) << 6u) | (uint32_t{b1} & 0x3Fu);
                if ((b1 & 0xC0u) == 0x80u && cp >= 0x80u) {
                    out.push_back(static_cast<char>(b0));
                    out.push_back(static_cast<char>(b1));
                    i += 2u;
                    continue;
                }
            }
            appendUtf8Codepoint(out, 0xFFFDu);
            ++i;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2u < n) {
                const uint8_t b1 = static_cast<uint8_t>(input[i + 1u]);
                const uint8_t b2 = static_cast<uint8_t>(input[i + 2u]);
                const uint32_t cp = ((uint32_t{b0} & 0x0Fu) << 12u) |
                                    ((uint32_t{b1} & 0x3Fu) << 6u) | (uint32_t{b2} & 0x3Fu);
                if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && cp >= 0x800u &&
                    !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                    out.push_back(static_cast<char>(b0));
                    out.push_back(static_cast<char>(b1));
                    out.push_back(static_cast<char>(b2));
                    i += 3u;
                    continue;
                }
            }
            appendUtf8Codepoint(out, 0xFFFDu);
            ++i;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3u < n) {
                const uint8_t b1 = static_cast<uint8_t>(input[i + 1u]);
                const uint8_t b2 = static_cast<uint8_t>(input[i + 2u]);
                const uint8_t b3 = static_cast<uint8_t>(input[i + 3u]);
                const uint32_t cp = ((uint32_t{b0} & 0x07u) << 18u) |
                                    ((uint32_t{b1} & 0x3Fu) << 12u) |
                                    ((uint32_t{b2} & 0x3Fu) << 6u) | (uint32_t{b3} & 0x3Fu);
                if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u &&
                    cp >= 0x10000u && cp <= 0x10FFFFu) {
                    out.push_back(static_cast<char>(b0));
                    out.push_back(static_cast<char>(b1));
                    out.push_back(static_cast<char>(b2));
                    out.push_back(static_cast<char>(b3));
                    i += 4u;
                    continue;
                }
            }
            appendUtf8Codepoint(out, 0xFFFDu);
            ++i;
        } else {
            appendUtf8Codepoint(out, 0xFFFDu);
            ++i;
        }
    }
    return out;
}

std::string dumpJsonSafe(const nlohmann::json& value, int indent) {
    return value.dump(indent, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string decodeGltfJsonString(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') {
        return {};
    }
    const std::string_view sv(raw);
    std::string out;
    out.reserve(sv.size());

    const auto parseHex4 = [&](size_t pos, uint32_t& codeUnit) noexcept -> bool {
        if (pos + 4u > sv.size()) {
            return false;
        }
        uint32_t acc = 0u;
        for (size_t k = 0; k < 4u; ++k) {
            const int d = hexDigitValue(sv[pos + k]);
            if (d < 0) {
                return false;
            }
            acc = (acc << 4u) | static_cast<uint32_t>(d);
        }
        codeUnit = acc;
        return true;
    };

    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] != '\\' || i + 1u >= sv.size()) {
            out.push_back(sv[i]);
            continue;
        }
        const char esc = sv[++i];
        switch (esc) {
        case '"':
            out.push_back('"');
            break;
        case '\\':
            out.push_back('\\');
            break;
        case '/':
            out.push_back('/');
            break;
        case 'b':
            out.push_back('\b');
            break;
        case 'f':
            out.push_back('\f');
            break;
        case 'n':
            out.push_back('\n');
            break;
        case 'r':
            out.push_back('\r');
            break;
        case 't':
            out.push_back('\t');
            break;
        case 'u': {
            uint32_t cp = 0u;
            if (!parseHex4(i + 1u, cp)) {
                out.push_back('\\');
                out.push_back('u');
                break;
            }
            i += 4u;
            // Combine UTF-16 surrogate pair when present.
            if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6u < sv.size() && sv[i + 1u] == '\\' &&
                sv[i + 2u] == 'u') {
                uint32_t low = 0u;
                if (parseHex4(i + 3u, low) && low >= 0xDC00u && low <= 0xDFFFu) {
                    cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                    i += 6u;
                }
            }
            appendUtf8Codepoint(out, cp);
            break;
        }
        default:
            out.push_back(esc);
            break;
        }
    }
    return sanitizeUtf8(out);
}

std::string_view detectImageMimeFromMagic(std::span<const uint8_t> bytes) noexcept {
    static constexpr std::array<uint8_t, 8> kPngMagic = {
        0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
    };
    static constexpr std::array<uint8_t, 3> kJpegMagic = {0xFFu, 0xD8u, 0xFFu};

    if (hasMagicPrefix(bytes, kPngMagic)) {
        return "image/png";
    }
    if (hasMagicPrefix(bytes, kJpegMagic)) {
        return "image/jpeg";
    }
    if (hasAsciiPrefix(bytes, "#?RADIANCE") || hasAsciiPrefix(bytes, "#?RGBE")) {
        return "image/vnd.radiance";
    }
    return {};
}

core::Result<std::filesystem::path>
resolveSafeRelativeAssetPath(const std::filesystem::path& baseDir, std::string_view rawUri,
                             bool percentDecode) {
    try {
        if (rawUri.empty()) {
            return core::Result<std::filesystem::path>::err("Asset URI cannot be empty");
        }
        if (rawUri.find('\0') != std::string_view::npos) {
            return core::Result<std::filesystem::path>::err("Asset URI contains NUL byte");
        }

        std::string decoded;
        decoded.reserve(rawUri.size());
        if (percentDecode) {
            for (size_t i = 0; i < rawUri.size(); ++i) {
                if (rawUri[i] == '%') {
                    if (i + 2u >= rawUri.size()) {
                        return core::Result<std::filesystem::path>::err(
                            "Malformed percent-encoding in asset URI");
                    }
                    const int hi = hexDigitValue(rawUri[i + 1u]);
                    const int lo = hexDigitValue(rawUri[i + 2u]);
                    if (hi < 0 || lo < 0) {
                        return core::Result<std::filesystem::path>::err(
                            "Invalid hex escape in asset URI");
                    }
                    const unsigned char byte = static_cast<unsigned char>((hi << 4) | lo);
                    if (byte == 0u) {
                        return core::Result<std::filesystem::path>::err(
                            "Asset URI contains encoded NUL byte (%00)");
                    }
                    decoded.push_back(static_cast<char>(byte));
                    i += 2u;
                } else {
                    decoded.push_back(rawUri[i]);
                }
            }
        } else {
            decoded.assign(rawUri.begin(), rawUri.end());
        }

        // Reject URI schemes (file://, http://, etc.) and Windows UNC / drive paths.
        if (decoded.find("://") != std::string::npos || decoded.starts_with("//") ||
            decoded.starts_with("\\\\") || decoded.starts_with('/') || decoded.starts_with('\\')) {
            return core::Result<std::filesystem::path>::err(
                "External asset URI must be a relative path (rejected: '" + sanitizeUtf8(decoded) +
                "')");
        }
        if (decoded.size() >= 2u && std::isalpha(static_cast<unsigned char>(decoded[0])) != 0 &&
            decoded[1] == ':') {
            return core::Result<std::filesystem::path>::err(
                "External asset URI cannot use drive-letter paths (rejected: '" +
                sanitizeUtf8(decoded) + "')");
        }

        // Normalize Windows backslashes so relative paths work consistently on POSIX too.
        std::replace(decoded.begin(), decoded.end(), '\\', '/');
        const std::filesystem::path relPath = utf8ToPathSafe(decoded).lexically_normal();
        if (relPath.empty() || relPath.is_absolute() || relPath.has_root_name() ||
            relPath.has_root_directory()) {
            return core::Result<std::filesystem::path>::err(
                "External asset URI resolves outside base directory");
        }
        for (const auto& part : relPath) {
            if (part == "..") {
                return core::Result<std::filesystem::path>::err(
                    "External asset URI cannot traverse above parent directory ('..')");
            }
        }

        std::error_code ec;
        const std::filesystem::path canonBase = std::filesystem::weakly_canonical(
            baseDir.empty() ? std::filesystem::current_path(ec) : baseDir, ec);
        if (ec || canonBase.empty()) {
            return core::Result<std::filesystem::path>::err(
                "Failed to resolve asset base directory");
        }

        const std::filesystem::path candidate = canonBase / relPath;
        const std::filesystem::path canonCandidate =
            std::filesystem::weakly_canonical(candidate, ec);
        if (ec || canonCandidate.empty()) {
            return core::Result<std::filesystem::path>::err("Failed to resolve asset path");
        }

        // Verify resolved path stays strictly inside canonBase (guards symlinks escaping baseDir).
        const auto [baseIt, candIt] = std::mismatch(canonBase.begin(), canonBase.end(),
                                                    canonCandidate.begin(), canonCandidate.end());
        if (baseIt != canonBase.end()) {
            return core::Result<std::filesystem::path>::err(
                "External asset path escapes parent directory: '" + sanitizeUtf8(decoded) + "'");
        }

        const std::filesystem::file_status st = std::filesystem::status(canonCandidate, ec);
        if (ec || !std::filesystem::exists(st)) {
            return core::Result<std::filesystem::path>::err("Referenced asset does not exist: '" +
                                                            sanitizeUtf8(decoded) + "'");
        }
        if (!std::filesystem::is_regular_file(st)) {
            return core::Result<std::filesystem::path>::err(
                "Referenced asset is not a regular file: '" + sanitizeUtf8(decoded) + "'");
        }

        return core::Result<std::filesystem::path>::ok(canonCandidate);
    } catch (const std::exception& ex) {
        return core::Result<std::filesystem::path>::err(
            std::string("Failed to resolve external asset path: ") + ex.what());
    } catch (...) {
        return core::Result<std::filesystem::path>::err("Unknown error resolving external asset");
    }
}

core::Result<void> validateGltfDataBounds(const cgltf_data* data) {
    if (data == nullptr) {
        return core::Result<void>::err("glTF data is null");
    }

    // 1. Reject unsupported required extensions (e.g., Draco compression, GPU instancing).
    for (cgltf_size i = 0; i < data->extensions_required_count; ++i) {
        const char* ext = data->extensions_required[i];
        if (ext != nullptr && !isSupportedGltfRequiredExtension(ext)) {
            return core::Result<void>::err(std::string("glTF requires unsupported extension '") +
                                           sanitizeUtf8(ext) + "'");
        }
    }

    // 2. Cap buffer sizes & reject huge data: URI base64 payloads before decoding.
    for (cgltf_size i = 0; i < data->buffers_count; ++i) {
        const cgltf_buffer& buf = data->buffers[i];
        if (buf.size > kMaxGltfBufferBytes) {
            return core::Result<void>::err("glTF buffer exceeds safe size limit (" +
                                           std::to_string(buf.size) + " bytes)");
        }
        if (buf.uri != nullptr && isAsciiCaseInsensitivePrefix(buf.uri, "data:")) {
            const size_t uriLen = std::strlen(buf.uri);
            if (uriLen > (kMaxGltfBufferBytes / 3u) * 4u + 256u) {
                return core::Result<void>::err("glTF embedded data URI exceeds safe size limit");
            }
        }
    }

    // 3. Overflow-safe bufferView bounds checks (must run BEFORE sparse index scans!).
    for (cgltf_size i = 0; i < data->buffer_views_count; ++i) {
        const cgltf_buffer_view& bv = data->buffer_views[i];
        if (bv.buffer == nullptr) {
            return core::Result<void>::err("glTF bufferView has null buffer");
        }
        uint64_t endOffset = 0u;
        if (!checkedAddU64(static_cast<uint64_t>(bv.offset), static_cast<uint64_t>(bv.size),
                           endOffset) ||
            endOffset > static_cast<uint64_t>(bv.buffer->size)) {
            return core::Result<void>::err("glTF bufferView range overflows parent buffer");
        }
    }

    // 4. Overflow-safe accessor + sparse accessor bounds checks & memory-bomb caps.
    for (cgltf_size i = 0; i < data->accessors_count; ++i) {
        const cgltf_accessor& acc = data->accessors[i];
        if (static_cast<uint64_t>(acc.count) > kMaxGltfAccessorElements) {
            return core::Result<void>::err("glTF accessor element count exceeds safe limit (" +
                                           std::to_string(acc.count) + ")");
        }

        const uint64_t elemSize =
            static_cast<uint64_t>(cgltf_calc_size(acc.type, acc.component_type));
        if (elemSize == 0u) {
            return core::Result<void>::err("glTF accessor has invalid type/component_type");
        }

        if (acc.buffer_view != nullptr && acc.count > 0u) {
            const uint64_t stride =
                (acc.stride > 0u) ? static_cast<uint64_t>(acc.stride) : elemSize;
            if (stride < elemSize) {
                return core::Result<void>::err("glTF accessor stride smaller than element size");
            }
            uint64_t span = 0u;
            uint64_t endWithSpan = 0u;
            uint64_t reqSize = 0u;
            if (!checkedMulU64(stride, static_cast<uint64_t>(acc.count - 1u), span) ||
                !checkedAddU64(static_cast<uint64_t>(acc.offset), span, endWithSpan) ||
                !checkedAddU64(endWithSpan, elemSize, reqSize) ||
                reqSize > static_cast<uint64_t>(acc.buffer_view->size)) {
                return core::Result<void>::err(
                    "glTF accessor byte range overflows parent bufferView");
            }
        }

        if (acc.is_sparse) {
            const cgltf_accessor_sparse& sp = acc.sparse;
            if (sp.indices_buffer_view == nullptr || sp.values_buffer_view == nullptr) {
                return core::Result<void>::err("glTF sparse accessor missing bufferView");
            }
            if (sp.count > acc.count) {
                return core::Result<void>::err("glTF sparse count exceeds accessor count");
            }
            if (sp.indices_component_type != cgltf_component_type_r_8u &&
                sp.indices_component_type != cgltf_component_type_r_16u &&
                sp.indices_component_type != cgltf_component_type_r_32u) {
                return core::Result<void>::err("glTF sparse indices have invalid component type");
            }
            const uint64_t idxCompSize =
                static_cast<uint64_t>(cgltf_component_size(sp.indices_component_type));
            uint64_t idxBytes = 0u;
            uint64_t idxReq = 0u;
            uint64_t valBytes = 0u;
            uint64_t valReq = 0u;
            if (!checkedMulU64(idxCompSize, static_cast<uint64_t>(sp.count), idxBytes) ||
                !checkedAddU64(static_cast<uint64_t>(sp.indices_byte_offset), idxBytes, idxReq) ||
                idxReq > static_cast<uint64_t>(sp.indices_buffer_view->size)) {
                return core::Result<void>::err(
                    "glTF sparse indices byte range overflows bufferView");
            }
            if (!checkedMulU64(elemSize, static_cast<uint64_t>(sp.count), valBytes) ||
                !checkedAddU64(static_cast<uint64_t>(sp.values_byte_offset), valBytes, valReq) ||
                valReq > static_cast<uint64_t>(sp.values_buffer_view->size)) {
                return core::Result<void>::err(
                    "glTF sparse values byte range overflows bufferView");
            }
        }
    }

    return core::Result<void>::ok();
}

void flushFileDescriptor(const std::filesystem::path& path) noexcept {
#if defined(_WIN32)
    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        FlushFileBuffers(h);
        CloseHandle(h);
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void)::fsync(fd);
        (void)::close(fd);
    }
#endif
}

core::Result<void> atomicWriteWithTempFile(
    const std::filesystem::path& targetPath,
    const std::function<core::Result<void>(const std::filesystem::path&)>& writeTempFn) {
    try {
        if (targetPath.empty()) {
            return core::Result<void>::err("Output file path cannot be empty");
        }
        std::error_code ec;
        if (std::filesystem::is_directory(targetPath, ec) || !targetPath.has_filename()) {
            return core::Result<void>::err("Output path is a directory, not a file: '" +
                                           pathToUtf8Safe(targetPath) + "'");
        }

        const std::filesystem::path resolvedTarget = resolveWriteTarget(targetPath);
        const std::filesystem::path parentDir = resolvedTarget.parent_path();
        if (!parentDir.empty()) {
            std::error_code dirEc;
            if (!std::filesystem::exists(parentDir, dirEc)) {
                std::filesystem::create_directories(parentDir, dirEc);
                if (dirEc) {
                    return core::Result<void>::err("Failed to create output directory '" +
                                                   pathToUtf8Safe(parentDir) +
                                                   "': " + dirEc.message());
                }
            }
        }

        const std::filesystem::path tempPath = makeUniqueTempPath(resolvedTarget);
        const auto writeRes = writeTempFn(tempPath);
        if (!writeRes) {
            std::error_code cleanupEc;
            std::filesystem::remove(tempPath, cleanupEc);
            return writeRes;
        }

        flushFileDescriptor(tempPath);

#if defined(_WIN32)
        if (!MoveFileExW(tempPath.c_str(), resolvedTarget.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            const DWORD winErr = GetLastError();
            std::error_code cleanupEc;
            std::filesystem::remove(tempPath, cleanupEc);
            return core::Result<void>::err("Failed to atomically replace '" +
                                           pathToUtf8Safe(resolvedTarget) + "' (Win32 error " +
                                           std::to_string(winErr) + ")");
        }
#else
        std::error_code renameEc;
        std::filesystem::rename(tempPath, resolvedTarget, renameEc);
        if (renameEc) {
            std::error_code cleanupEc;
            std::filesystem::remove(tempPath, cleanupEc);
            return core::Result<void>::err("Failed to atomically replace '" +
                                           pathToUtf8Safe(resolvedTarget) +
                                           "': " + renameEc.message());
        }
#endif

        return core::Result<void>::ok();
    } catch (const std::exception& ex) {
        return core::Result<void>::err(std::string("Atomic file write failed: ") + ex.what());
    } catch (...) {
        return core::Result<void>::err("Unknown error during atomic file write");
    }
}

core::Result<void> atomicWriteFile(const std::filesystem::path& targetPath,
                                   std::span<const uint8_t> bytes) {
    return atomicWriteWithTempFile(
        targetPath, [&](const std::filesystem::path& tempPath) -> core::Result<void> {
            errno = 0;
            std::ofstream out(tempPath, std::ios::binary | std::ios::trunc);
            if (!out.is_open()) {
                const int errCode = errno;
                const std::string osReason = (errCode != 0)
                                                 ? (": " + std::generic_category().message(errCode))
                                                 : std::string{};
                return core::Result<void>::err("Failed to open temporary file for writing: '" +
                                               pathToUtf8Safe(tempPath) + "'" + osReason);
            }
            if (!bytes.empty()) {
                out.write(reinterpret_cast<const char*>(bytes.data()),
                          static_cast<std::streamsize>(bytes.size()));
            }
            out.flush();
            const bool writeOk = static_cast<bool>(out);
            out.close();
            if (!writeOk || out.fail()) {
                return core::Result<void>::err("Failed to write temporary file: '" +
                                               pathToUtf8Safe(tempPath) + "'");
            }
            return core::Result<void>::ok();
        });
}

core::Result<void> atomicWriteFile(const std::filesystem::path& targetPath, std::string_view text) {
    return atomicWriteFile(
        targetPath,
        std::span<const uint8_t>{reinterpret_cast<const uint8_t*>(text.data()), text.size()});
}

} // namespace rs::io
