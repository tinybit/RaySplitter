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
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char ch = static_cast<unsigned char>(s[i]);
        switch (ch) {
        case '"':
            os << "\\\"";
            ++i;
            break;
        case '\\':
            os << "\\\\";
            ++i;
            break;
        case '\b':
            os << "\\b";
            ++i;
            break;
        case '\f':
            os << "\\f";
            ++i;
            break;
        case '\n':
            os << "\\n";
            ++i;
            break;
        case '\r':
            os << "\\r";
            ++i;
            break;
        case '\t':
            os << "\\t";
            ++i;
            break;
        default:
            if (ch < 0x20u) {
                char buf[8]{};
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                os << buf;
                ++i;
            } else if (ch < 0x80u) {
                os.put(static_cast<char>(ch));
                ++i;
            } else {
                // Validate UTF-8 multi-byte sequence; replace malformed bytes with \ufffd
                auto isCont = [&](size_t idx) noexcept {
                    return idx < n && (static_cast<unsigned char>(s[idx]) & 0xC0u) == 0x80u;
                };
                size_t seqLen = 0;
                uint32_t cp = 0;
                if ((ch & 0xE0u) == 0xC0u && isCont(i + 1u)) {
                    cp = ((ch & 0x1Fu) << 6u) | (static_cast<unsigned char>(s[i + 1u]) & 0x3Fu);
                    if (cp >= 0x80u) {
                        seqLen = 2u;
                    }
                } else if ((ch & 0xF0u) == 0xE0u && isCont(i + 1u) && isCont(i + 2u)) {
                    cp = ((ch & 0x0Fu) << 12u) |
                         ((static_cast<unsigned char>(s[i + 1u]) & 0x3Fu) << 6u) |
                         (static_cast<unsigned char>(s[i + 2u]) & 0x3Fu);
                    if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                        seqLen = 3u;
                    }
                } else if ((ch & 0xF8u) == 0xF0u && isCont(i + 1u) && isCont(i + 2u) &&
                           isCont(i + 3u)) {
                    cp = ((ch & 0x07u) << 18u) |
                         ((static_cast<unsigned char>(s[i + 1u]) & 0x3Fu) << 12u) |
                         ((static_cast<unsigned char>(s[i + 2u]) & 0x3Fu) << 6u) |
                         (static_cast<unsigned char>(s[i + 3u]) & 0x3Fu);
                    if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                        seqLen = 4u;
                    }
                }
                if (seqLen > 0u) {
                    os.write(s.data() + i, static_cast<std::streamsize>(seqLen));
                    i += seqLen;
                } else {
                    os << "\\ufffd";
                    ++i;
                }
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
    if (text.empty() || text.size() > 7u) {
        return false;
    }
    char buf[8]{};
    for (size_t i = 0; i < text.size(); ++i) {
        buf[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i])));
    }
    const std::string_view lower(buf, text.size());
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

    std::scoped_lock lock{st.mutex};

    if (level == LogLevel::Error) {
        st.errorCount.fetch_add(1u, std::memory_order_release);
    }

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

    if (st.jsonOpen) {
        if (st.jsonStream.good()) {
            st.jsonStream << "{\"ts_ms\":" << tsMs << ",\"level\":";
            writeJsonEscaped(st.jsonStream, logLevelName(level));
            st.jsonStream << ",\"category\":";
            writeJsonEscaped(st.jsonStream, category);
            st.jsonStream << ",\"message\":";
            writeJsonEscaped(st.jsonStream, message);
            st.jsonStream << "}\n";
            st.jsonStream.flush();
        }
        if (!st.jsonStream.good()) {
            st.jsonStream.close();
            st.jsonOpen = false;
            std::cerr << "[ERROR] [Log] JSON log sink write failed; disabling JSON log output\n";
        }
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
