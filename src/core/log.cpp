#include "core/log.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>

namespace rs::core {

namespace {

constexpr size_t kMaxCapturedEntries = 4096u;

struct LogState {
    std::mutex mutex;
    std::atomic<int> minLevel{static_cast<int>(LogLevel::Info)};
    std::atomic<bool> captureEnabled{false};
    std::atomic<uint64_t> errorCount{0};
    std::ofstream jsonStream;
    bool jsonOpen = false;
    std::deque<LogEntry> captured;
    std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now();
};

LogState& logState() {
    static LogState state;
    return state;
}

[[nodiscard]] constexpr std::string_view levelPrefix(LogLevel level) noexcept {
    switch (level) {
    case LogLevel::Debug:
        return "[DEBUG]";
    case LogLevel::Info:
        return "[INFO]";
    case LogLevel::Warn:
        return "[WARN]";
    case LogLevel::Error:
        return "[ERROR]";
    }
    return "[INFO]";
}

void writeJsonEscaped(std::ostream& os, std::string_view s) {
    os.put('"');
    for (const unsigned char ch : s) {
        switch (ch) {
        case '"':
            os << "\\\"";
            break;
        case '\\':
            os << "\\\\";
            break;
        case '\b':
            os << "\\b";
            break;
        case '\f':
            os << "\\f";
            break;
        case '\n':
            os << "\\n";
            break;
        case '\r':
            os << "\\r";
            break;
        case '\t':
            os << "\\t";
            break;
        default:
            if (ch < 0x20u) {
                char buf[8]{};
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                os << buf;
            } else {
                os.put(static_cast<char>(ch));
            }
            break;
        }
    }
    os.put('"');
}

} // namespace

std::string_view logLevelName(LogLevel level) noexcept {
    switch (level) {
    case LogLevel::Debug:
        return "debug";
    case LogLevel::Info:
        return "info";
    case LogLevel::Warn:
        return "warn";
    case LogLevel::Error:
        return "error";
    }
    return "info";
}

bool parseLogLevel(std::string_view text, LogLevel& outLevel) noexcept {
    std::string lower(text);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "debug") {
        outLevel = LogLevel::Debug;
        return true;
    }
    if (lower == "info") {
        outLevel = LogLevel::Info;
        return true;
    }
    if (lower == "warn" || lower == "warning") {
        outLevel = LogLevel::Warn;
        return true;
    }
    if (lower == "error") {
        outLevel = LogLevel::Error;
        return true;
    }
    return false;
}

void setMinLogLevel(LogLevel level) noexcept {
    logState().minLevel.store(static_cast<int>(level), std::memory_order_relaxed);
}

LogLevel minLogLevel() noexcept {
    return static_cast<LogLevel>(logState().minLevel.load(std::memory_order_relaxed));
}

bool setJsonLogFile(const std::filesystem::path& path) {
    auto& st = logState();
    std::scoped_lock lock{st.mutex};
    if (st.jsonStream.is_open()) {
        st.jsonStream.close();
    }
    st.jsonOpen = false;
    if (path.empty()) {
        return false;
    }
    std::error_code ec;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    st.jsonStream.open(path, std::ios::out | std::ios::trunc | std::ios::binary);
    st.jsonOpen = st.jsonStream.is_open();
    return st.jsonOpen;
}

void clearJsonLogFile() noexcept {
    auto& st = logState();
    std::scoped_lock lock{st.mutex};
    if (st.jsonStream.is_open()) {
        st.jsonStream.flush();
        st.jsonStream.close();
    }
    st.jsonOpen = false;
}

void setLogCaptureEnabled(bool enabled) noexcept {
    logState().captureEnabled.store(enabled, std::memory_order_release);
}

std::vector<LogEntry> capturedLogEntries() {
    auto& st = logState();
    std::scoped_lock lock{st.mutex};
    return std::vector<LogEntry>(st.captured.begin(), st.captured.end());
}

uint64_t capturedErrorCount() noexcept {
    return logState().errorCount.load(std::memory_order_acquire);
}

void clearCapturedLogs() noexcept {
    auto& st = logState();
    std::scoped_lock lock{st.mutex};
    st.captured.clear();
    st.errorCount.store(0u, std::memory_order_release);
}

void logMessage(LogLevel level, std::string_view category, std::string_view message) {
    auto& st = logState();
    if (static_cast<int>(level) < st.minLevel.load(std::memory_order_relaxed)) {
        return;
    }

    if (level == LogLevel::Error) {
        st.errorCount.fetch_add(1u, std::memory_order_relaxed);
    }

    std::scoped_lock lock{st.mutex};

    std::ostream& out =
        (level == LogLevel::Info || level == LogLevel::Debug) ? std::cout : std::cerr;
    out << levelPrefix(level);
    if (!category.empty()) {
        out << " [" << category << ']';
    }
    out << ' ' << message << '\n';
    if (level == LogLevel::Error) {
        out.flush();
    }

    const bool needTs = st.jsonOpen || st.captureEnabled.load(std::memory_order_relaxed);
    if (!needTs) {
        return;
    }

    const int64_t tsMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - st.startTime)
                             .count();

    if (st.jsonOpen && st.jsonStream.good()) {
        st.jsonStream << "{\"ts_ms\":" << tsMs << ",\"level\":";
        writeJsonEscaped(st.jsonStream, logLevelName(level));
        st.jsonStream << ",\"category\":";
        writeJsonEscaped(st.jsonStream, category);
        st.jsonStream << ",\"message\":";
        writeJsonEscaped(st.jsonStream, message);
        st.jsonStream << "}\n";
        st.jsonStream.flush();
    }

    if (st.captureEnabled.load(std::memory_order_relaxed)) {
        if (st.captured.size() >= kMaxCapturedEntries) {
            st.captured.pop_front();
        }
        st.captured.push_back(LogEntry{
            tsMs,
            level,
            std::string(category),
            std::string(message),
        });
    }
}

} // namespace rs::core
