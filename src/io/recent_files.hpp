#pragma once

#include "core/result.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace rs::io {

/// Persistent most-recently-used (MRU) scene file list (headless, zero UI/OS deps).
class RecentFiles {
public:
    static constexpr size_t kDefaultMaxEntries = 10;

    explicit RecentFiles(size_t maxEntries = kDefaultMaxEntries) noexcept;

    /// Inserts or promotes `path` to the front of the MRU list (normalized & deduplicated).
    void add(const std::filesystem::path& path);

    /// Removes `path` from the list if present. Returns true if an entry was removed.
    bool remove(const std::filesystem::path& path);

    /// Clears all entries.
    void clear() noexcept { m_entries.clear(); }

    [[nodiscard]] const std::vector<std::filesystem::path>& entries() const noexcept {
        return m_entries;
    }
    [[nodiscard]] bool empty() const noexcept { return m_entries.empty(); }
    [[nodiscard]] size_t size() const noexcept { return m_entries.size(); }
    [[nodiscard]] size_t maxEntries() const noexcept { return m_maxEntries; }

    /// Atomically persists the MRU list to a JSON file on disk (creating parent directories).
    [[nodiscard]] core::Result<void> saveToFile(const std::filesystem::path& storagePath) const;

    /// Loads the MRU list from JSON on disk. Missing file is treated as an empty list (returns ok).
    [[nodiscard]] core::Result<void> loadFromFile(const std::filesystem::path& storagePath);

    /// Returns a clean menu display label (filename, disambiguated with parent folder when
    /// multiple recent entries share the same filename).
    [[nodiscard]] static std::string
    displayLabel(const std::filesystem::path& path,
                 const std::vector<std::filesystem::path>& allEntries);

    /// Portable C++20 UTF-8 conversion helpers for std::filesystem::path.
    [[nodiscard]] static std::string pathToUtf8(const std::filesystem::path& path);
    [[nodiscard]] static std::filesystem::path utf8ToPath(std::string_view utf8);

private:
    [[nodiscard]] static std::filesystem::path normalizePath(const std::filesystem::path& path);

    size_t m_maxEntries = kDefaultMaxEntries;
    std::vector<std::filesystem::path> m_entries;
};

} // namespace rs::io
