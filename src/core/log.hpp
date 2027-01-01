#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace rs::core {

enum class LogLevel {
    Debug,
    Info,
    Warn,
    Error,
};

struct LogEntry {
    int64_t timestampMs = 0;
    LogLevel level = LogLevel::Info;
    std::string category;
    std::string message;
};

[[nodiscard]] std::string_view logLevelName(LogLevel level) noexcept;
[[nodiscard]] bool parseLogLevel(std::string_view text, LogLevel& outLevel) noexcept;

void setMinLogLevel(LogLevel level) noexcept;
[[nodiscard]] LogLevel minLogLevel() noexcept;

/// Optional structured JSON-Lines log sink (`--log-json <path>`). Returns false if path cannot be
/// opened for writing. Zero overhead when unset.
[[nodiscard]] bool setJsonLogFile(const std::filesystem::path& path);
void clearJsonLogFile() noexcept;

/// Optional bounded in-memory log ring buffer for Lua `rs.log.entries()` & test assertions.
void setLogCaptureEnabled(bool enabled) noexcept;
[[nodiscard]] std::vector<LogEntry> capturedLogEntries();
[[nodiscard]] uint64_t capturedErrorCount() noexcept;
void clearCapturedLogs() noexcept;

void logMessage(LogLevel level, std::string_view category, std::string_view message);

inline void logDebug(std::string_view category, std::string_view message) {
    logMessage(LogLevel::Debug, category, message);
}

inline void logInfo(std::string_view category, std::string_view message) {
    logMessage(LogLevel::Info, category, message);
}

inline void logWarn(std::string_view category, std::string_view message) {
    logMessage(LogLevel::Warn, category, message);
}

inline void logError(std::string_view category, std::string_view message) {
    logMessage(LogLevel::Error, category, message);
}

} // namespace rs::core
