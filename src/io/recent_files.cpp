#include "io/recent_files.hpp"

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

} // namespace

RecentFiles::RecentFiles(size_t maxEntries) noexcept
    : m_maxEntries(std::max<size_t>(1, maxEntries)) {}

std::string RecentFiles::pathToUtf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path RecentFiles::utf8ToPath(std::string_view utf8) {
    std::u8string u8;
    u8.reserve(utf8.size());
    for (const char ch : utf8) {
        u8.push_back(static_cast<char8_t>(static_cast<unsigned char>(ch)));
    }
    return std::filesystem::path(u8);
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
    const size_t before = m_entries.size();
    m_entries.erase(std::remove_if(m_entries.begin(), m_entries.end(),
                                   [&](const std::filesystem::path& entry) {
                                       return entry == path || entry == normalized;
                                   }),
                    m_entries.end());
    return m_entries.size() != before;
}

core::Result<void> RecentFiles::saveToFile(const std::filesystem::path& storagePath) const {
    try {
        if (storagePath.empty()) {
            return core::Result<void>::err("Recent files storage path cannot be empty");
        }

        const std::filesystem::path parentDir = storagePath.parent_path();
        if (!parentDir.empty()) {
            std::error_code dirEc;
            std::filesystem::create_directories(parentDir, dirEc);
            if (dirEc) {
                return core::Result<void>::err("Failed to create preferences directory '" +
                                               pathToUtf8(parentDir) + "': " + dirEc.message());
            }
        }

        Json root = Json::object();
        root["version"] = kRecentFilesSchemaVersion;
        Json arr = Json::array();
        for (const auto& entry : m_entries) {
            arr.push_back(pathToUtf8(entry));
        }
        root["recentFiles"] = std::move(arr);

        const std::string payload = root.dump(2) + "\n";
        std::filesystem::path tempPath = storagePath;
        tempPath += ".tmp";

        {
            std::ofstream out(tempPath, std::ios::binary | std::ios::trunc);
            if (!out.is_open()) {
                return core::Result<void>::err("Failed to open temporary recent files store '" +
                                               pathToUtf8(tempPath) + "'");
            }
            out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            out.flush();
            const bool writeOk = static_cast<bool>(out);
            out.close();
            if (!writeOk || out.fail()) {
                std::error_code cleanupEc;
                std::filesystem::remove(tempPath, cleanupEc);
                return core::Result<void>::err("Failed to write temporary recent files store '" +
                                               pathToUtf8(tempPath) + "'");
            }
        }

        std::error_code renameEc;
        std::filesystem::rename(tempPath, storagePath, renameEc);

#if defined(_WIN32)
        if (renameEc) {
            std::filesystem::path backupPath = storagePath;
            backupPath += ".raysplitter.bak";
            std::error_code cleanupEc;
            std::filesystem::remove(backupPath, cleanupEc);

            std::error_code existsEc;
            bool movedToBackup = false;
            if (std::filesystem::exists(storagePath, existsEc) && !existsEc) {
                std::error_code backupEc;
                std::filesystem::rename(storagePath, backupPath, backupEc);
                movedToBackup = !backupEc;
            }

            renameEc.clear();
            std::filesystem::rename(tempPath, storagePath, renameEc);
            if (!renameEc) {
                if (movedToBackup) {
                    std::filesystem::remove(backupPath, cleanupEc);
                }
            } else if (movedToBackup) {
                std::filesystem::rename(backupPath, storagePath, cleanupEc);
            }
        }
#endif

        if (renameEc) {
            std::error_code cleanupEc;
            std::filesystem::remove(tempPath, cleanupEc);
            return core::Result<void>::err("Failed to replace recent files store '" +
                                           pathToUtf8(storagePath) + "': " + renameEc.message());
        }

        return core::Result<void>::ok();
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
        if (!std::filesystem::exists(storagePath, ec)) {
            if (ec) {
                return core::Result<void>::err("Failed to inspect recent files store '" +
                                               pathToUtf8(storagePath) + "': " + ec.message());
            }
            return core::Result<void>::ok();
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

        for (const auto& item : root["recentFiles"]) {
            if (!item.is_string()) {
                continue;
            }
            const std::string utf8 = item.get<std::string>();
            if (utf8.empty()) {
                continue;
            }
            const std::filesystem::path normalized = normalizePath(utf8ToPath(utf8));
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
        const std::string parentName = pathToUtf8(path.parent_path().filename());
        if (!parentName.empty()) {
            return name + "  (" + parentName + ")";
        }
    }
    return name;
}

} // namespace rs::io
