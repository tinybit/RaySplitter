#include "io/recent_files.hpp"

#include "io/io_utils.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <string_view>

namespace rs::io {

namespace {

using Json = nlohmann::json;

constexpr uint32_t kRecentFilesSchemaVersion = 1;
constexpr uint64_t kMaxRecentFilesBytes = 2ull * 1024ull * 1024ull; // 2 MiB

[[nodiscard]] std::filesystem::path lexicalNormalize(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }
    return path.lexically_normal();
}

} // namespace

RecentFiles::RecentFiles(size_t maxEntries) noexcept
    : m_maxEntries(std::max<size_t>(1, maxEntries)) {}

std::string RecentFiles::pathToUtf8(const std::filesystem::path& path) {
    return pathToUtf8Safe(path);
}

std::filesystem::path RecentFiles::utf8ToPath(std::string_view utf8) {
    return utf8ToPathSafe(utf8);
}

std::filesystem::path RecentFiles::normalizePath(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }
    std::error_code ec;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(path, ec);
    if (!ec && !canonical.empty()) {
        return canonical;
    }
    return path.lexically_normal();
}

void RecentFiles::add(const std::filesystem::path& path) {
    const std::filesystem::path normalized = normalizePath(path);
    if (normalized.empty()) {
        return;
    }

    m_entries.erase(std::remove(m_entries.begin(), m_entries.end(), normalized), m_entries.end());
    m_entries.insert(m_entries.begin(), normalized);
    if (m_entries.size() > m_maxEntries) {
        m_entries.resize(m_maxEntries);
    }
}

bool RecentFiles::remove(const std::filesystem::path& path) {
    if (path.empty()) {
        return false;
    }
    const std::filesystem::path normalized = normalizePath(path);
    const std::filesystem::path lexical = lexicalNormalize(path);
    const size_t before = m_entries.size();
    m_entries.erase(std::remove_if(m_entries.begin(), m_entries.end(),
                                   [&](const std::filesystem::path& entry) {
                                       return entry == path || entry == normalized ||
                                              entry == lexical;
                                   }),
                    m_entries.end());
    return m_entries.size() != before;
}

core::Result<void> RecentFiles::saveToFile(const std::filesystem::path& storagePath) const {
    try {
        if (storagePath.empty()) {
            return core::Result<void>::err("Recent files storage path cannot be empty");
        }
        std::error_code ec;
        if (std::filesystem::is_directory(storagePath, ec) || !storagePath.has_filename()) {
            return core::Result<void>::err("Recent files path is a directory, not a file: '" +
                                           pathToUtf8(storagePath) + "'");
        }

        // Preserve any concurrent entries written by another RaySplitter instance while keeping
        // this instance's MRU ordering at the front (if m_entries is empty, honor Clear Menu).
        std::vector<std::filesystem::path> merged = m_entries;
        if (!merged.empty() && merged.size() < m_maxEntries &&
            std::filesystem::is_regular_file(storagePath, ec) && !ec) {
            RecentFiles onDisk(m_maxEntries);
            if (onDisk.loadFromFile(storagePath).isOk()) {
                for (const auto& diskEntry : onDisk.entries()) {
                    if (merged.size() >= m_maxEntries) {
                        break;
                    }
                    if (std::find(merged.begin(), merged.end(), diskEntry) == merged.end()) {
                        merged.push_back(diskEntry);
                    }
                }
            }
        }

        Json root = Json::object();
        root["version"] = kRecentFilesSchemaVersion;
        Json arr = Json::array();
        for (const auto& entry : merged) {
            arr.push_back(sanitizeUtf8(pathToUtf8(entry)));
        }
        root["recentFiles"] = std::move(arr);

        const std::string payload = dumpJsonSafe(root, 2) + "\n";
        return atomicWriteFile(storagePath, payload);
    } catch (const std::exception& ex) {
        return core::Result<void>::err(std::string("Failed to save recent files: ") + ex.what());
    } catch (...) {
        return core::Result<void>::err("Unknown error saving recent files");
    }
}

core::Result<void> RecentFiles::loadFromFile(const std::filesystem::path& storagePath) {
    try {
        m_entries.clear();
        if (storagePath.empty()) {
            return core::Result<void>::ok();
        }

        std::error_code ec;
        const std::filesystem::file_status st = std::filesystem::status(storagePath, ec);
        if (!std::filesystem::exists(st)) {
            if (ec && ec != std::errc::no_such_file_or_directory) {
                return core::Result<void>::err("Failed to inspect recent files store '" +
                                               pathToUtf8(storagePath) + "': " + ec.message());
            }
            return core::Result<void>::ok();
        }
        if (std::filesystem::is_directory(st) || !storagePath.has_filename()) {
            return core::Result<void>::err("Recent files path is a directory, not a file: '" +
                                           pathToUtf8(storagePath) + "'");
        }
        if (!std::filesystem::is_regular_file(st)) {
            return core::Result<void>::err("Recent files path is not a regular file: '" +
                                           pathToUtf8(storagePath) + "'");
        }

        const uintmax_t fileSize = std::filesystem::file_size(storagePath, ec);
        if (!ec && fileSize > kMaxRecentFilesBytes) {
            return core::Result<void>::err("Recent files store exceeds safe size limit: '" +
                                           pathToUtf8(storagePath) + "'");
        }

        std::ifstream in(storagePath, std::ios::binary);
        if (!in.is_open()) {
            return core::Result<void>::err("Failed to open recent files store '" +
                                           pathToUtf8(storagePath) + "'");
        }

        std::string content{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        if (in.bad()) {
            return core::Result<void>::err("Failed to read recent files store '" +
                                           pathToUtf8(storagePath) + "'");
        }

        const Json root = Json::parse(content);
        if (!root.is_object() || !root.contains("recentFiles") || !root["recentFiles"].is_array()) {
            return core::Result<void>::err("Invalid recent files JSON structure");
        }
        if (root.contains("version")) {
            if (!root["version"].is_number_unsigned()) {
                return core::Result<void>::err("Invalid recent files schema version");
            }
            const uint32_t version = root["version"].get<uint32_t>();
            if (version == 0u || version > kRecentFilesSchemaVersion) {
                return core::Result<void>::err("Unsupported recent files schema version: " +
                                               std::to_string(version));
            }
        }

        // Normalize lexically at startup so unreachable network mounts never stall application
        // boot.
        for (const auto& item : root["recentFiles"]) {
            if (!item.is_string()) {
                continue;
            }
            const std::string utf8 = item.get<std::string>();
            if (utf8.empty()) {
                continue;
            }
            const std::filesystem::path normalized = lexicalNormalize(utf8ToPath(utf8));
            if (normalized.empty()) {
                continue;
            }
            if (std::find(m_entries.begin(), m_entries.end(), normalized) == m_entries.end()) {
                m_entries.push_back(normalized);
                if (m_entries.size() >= m_maxEntries) {
                    break;
                }
            }
        }

        return core::Result<void>::ok();
    } catch (const std::exception& ex) {
        m_entries.clear();
        return core::Result<void>::err(std::string("Failed to load recent files: ") + ex.what());
    } catch (...) {
        m_entries.clear();
        return core::Result<void>::err("Unknown error loading recent files");
    }
}

std::string RecentFiles::displayLabel(const std::filesystem::path& path,
                                      const std::vector<std::filesystem::path>& allEntries) {
    const std::string name = pathToUtf8(path.filename());
    if (name.empty()) {
        return pathToUtf8(path);
    }

    size_t sameNameCount = 0;
    for (const auto& other : allEntries) {
        if (pathToUtf8(other.filename()) == name) {
            ++sameNameCount;
            if (sameNameCount > 1) {
                break;
            }
        }
    }

    if (sameNameCount > 1) {
        // Walk up parent directories until the disambiguating suffix is unique across same-named
        // entries (avoids colliding "demo.scene.json  (scenes)" when two projects share a folder
        // name).
        const auto suffixForDepth = [](const std::filesystem::path& p,
                                       size_t depth) -> std::string {
            std::vector<std::string> parts;
            std::filesystem::path cur = p.parent_path();
            for (size_t d = 0; d < depth && !cur.empty(); ++d) {
                const std::string part = pathToUtf8(cur.filename());
                if (part.empty()) {
                    break;
                }
                parts.push_back(part);
                const std::filesystem::path next = cur.parent_path();
                if (next == cur) {
                    break;
                }
                cur = next;
            }
            if (parts.empty()) {
                return {};
            }
            std::reverse(parts.begin(), parts.end());
            std::string joined = parts[0];
            for (size_t i = 1; i < parts.size(); ++i) {
                joined += "/" + parts[i];
            }
            return joined;
        };

        for (size_t depth = 1; depth <= 4; ++depth) {
            const std::string candidate = suffixForDepth(path, depth);
            if (candidate.empty()) {
                break;
            }
            bool collides = false;
            for (const auto& other : allEntries) {
                if (other == path || pathToUtf8(other.filename()) != name) {
                    continue;
                }
                if (suffixForDepth(other, depth) == candidate) {
                    collides = true;
                    break;
                }
            }
            if (!collides || depth == 4) {
                return name + "  (" + candidate + ")";
            }
        }
    }
    return name;
}

} // namespace rs::io
