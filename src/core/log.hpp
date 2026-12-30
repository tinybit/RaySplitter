#pragma once

#include <string>
#include <string_view>

namespace rs::core {

enum class LogLevel {
    Info,
    Warn,
    Error,
};

void logMessage(LogLevel level, std::string_view category, std::string_view message);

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
