#include "core/log.hpp"

#include <iostream>
#include <mutex>

namespace rs::core {

namespace {

[[nodiscard]] constexpr std::string_view levelPrefix(LogLevel level) noexcept {
    switch (level) {
    case LogLevel::Info:
        return "[INFO]";
    case LogLevel::Warn:
        return "[WARN]";
    case LogLevel::Error:
        return "[ERROR]";
    }
    return "[INFO]";
}

} // namespace

void logMessage(LogLevel level, std::string_view category, std::string_view message) {
    static std::mutex s_logMutex;
    std::scoped_lock lock{s_logMutex};

    std::ostream& out = (level == LogLevel::Info) ? std::cout : std::cerr;
    out << levelPrefix(level);
    if (!category.empty()) {
        out << " [" << category << ']';
    }
    out << ' ' << message << '\n';

    if (level == LogLevel::Error) {
        out.flush();
    }
}

} // namespace rs::core
