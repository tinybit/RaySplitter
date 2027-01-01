#include "core/log.hpp"
#include "editor/editor_app.hpp"
#include "gfx/viewport_backend.hpp"
#include "io/io_utils.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
// clang-format off
#include <windows.h>
#include <shellapi.h>
// clang-format on
#endif

namespace {

constexpr int kMinWindowWidth = 320;
constexpr int kMinWindowHeight = 240;
constexpr int kMaxWindowWidth = 7680;
constexpr int kMaxWindowHeight = 4320;

struct JsonLogGuard {
    ~JsonLogGuard() noexcept { rs::core::clearJsonLogFile(); }
};

void printUsage(std::string_view programName) {
    std::cout << "RaySplitter - 3D Scene Editor & Ray Tracer\n"
              << "Usage:\n"
              << "  " << programName
              << " [options] [project.raysplitter | scene.scene.json | model]\n\n"
              << "Options:\n"
              << "  --gfx=<backend>             Viewport graphics backend: "
#if defined(__APPLE__)
              << "metal (default), opengl\n"
#else
              << "opengl (default)\n"
#endif
              << "  --lua <script.lua>          Run an embedded Lua 5.4 GUI automation script\n"
              << "  --window-size <WxH>         Initial window size in points (e.g. 1280x720,\n"
              << "                              range 320x240..7680x4320)\n"
              << "  --log-json <file.jsonl>     Write structured JSON-Lines logs to file\n"
              << "  --log-level <level>         Minimum log level: debug, info, warn, error\n"
              << "  -h, --help                  Show this help message and exit\n";
}

[[nodiscard]] std::string toLowerCopy(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return out;
}

[[nodiscard]] std::optional<rs::gfx::BackendType> parseBackendType(std::string_view value) {
    const std::string lower = toLowerCopy(value);
    if (lower == "opengl" || lower == "gl") {
        return rs::gfx::BackendType::OpenGL;
    }
#if defined(__APPLE__)
    if (lower == "metal") {
        return rs::gfx::BackendType::Metal;
    }
#endif
    return std::nullopt;
}

[[nodiscard]] const char* supportedBackendsList() noexcept {
#if defined(__APPLE__)
    return "metal, opengl";
#else
    return "opengl";
#endif
}

[[nodiscard]] bool parsePositiveInt(std::string_view text, int& outValue) noexcept {
    if (text.empty()) {
        return false;
    }
    int parsed = 0;
    const char* begin = text.data();
    const char* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed);
    if (ec != std::errc{} || ptr != end || parsed <= 0) {
        return false;
    }
    outValue = parsed;
    return true;
}

[[nodiscard]] bool parseWindowSize(std::string_view value, int& outWidth, int& outHeight,
                                   std::string& outError) {
    const size_t sep = value.find_first_of("xX");
    if (sep == std::string_view::npos || sep == 0u || sep + 1u >= value.size()) {
        outError =
            "Invalid --window-size '" + std::string(value) + "' (expected WxH, e.g. 1280x720)";
        return false;
    }
    int w = 0;
    int h = 0;
    if (!parsePositiveInt(value.substr(0, sep), w) ||
        !parsePositiveInt(value.substr(sep + 1u), h)) {
        outError = "Invalid --window-size '" + std::string(value) + "' (expected integer WxH)";
        return false;
    }
    if (w < kMinWindowWidth || w > kMaxWindowWidth || h < kMinWindowHeight ||
        h > kMaxWindowHeight) {
        outError =
            "Window size '" + std::string(value) + "' out of supported range (320x240..7680x4320)";
        return false;
    }
    outWidth = w;
    outHeight = h;
    return true;
}

[[nodiscard]] std::filesystem::path normalizeStartupPath(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::path resolved = std::filesystem::absolute(path, ec);
    return (!ec && !resolved.empty()) ? resolved.lexically_normal() : path.lexically_normal();
}

[[nodiscard]] bool pathsAliasSameFile(const std::filesystem::path& lhs,
                                      const std::filesystem::path& rhs) {
    if (lhs.empty() || rhs.empty()) {
        return false;
    }
    std::error_code ec;
    if (std::filesystem::equivalent(lhs, rhs, ec) && !ec) {
        return true;
    }
    return normalizeStartupPath(lhs) == normalizeStartupPath(rhs);
}

#if defined(_WIN32)
[[nodiscard]] std::string wideToUtf8(const wchar_t* wideStr) {
    if (wideStr == nullptr || wideStr[0] == L'\0') {
        return {};
    }
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wideStr, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) {
        return {};
    }
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wideStr, -1, out.data(), needed, nullptr, nullptr);
    return out;
}
#endif

} // namespace

int main(int argc, char* argv[]) {
    JsonLogGuard jsonLogGuard{};

    std::vector<std::string> utf8Args;
    std::vector<std::filesystem::path> rawPaths;

#if defined(_WIN32)
    // Use wide UTF-16 Windows command-line arguments so non-ANSI Unicode file paths work via
    // Explorer file associations and CLI invocations (C7-020).
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv != nullptr && wargc > 0) {
        utf8Args.reserve(static_cast<size_t>(wargc));
        rawPaths.reserve(static_cast<size_t>(wargc));
        for (int i = 0; i < wargc; ++i) {
            utf8Args.push_back(wideToUtf8(wargv[i]));
            rawPaths.emplace_back(wargv[i]);
        }
        LocalFree(wargv);
    } else
#endif
    {
        utf8Args.reserve(static_cast<size_t>(std::max(0, argc)));
        rawPaths.reserve(static_cast<size_t>(std::max(0, argc)));
        for (int i = 0; i < argc; ++i) {
            const char* raw = (argv[i] != nullptr) ? argv[i] : "";
            utf8Args.emplace_back(raw);
            rawPaths.push_back(rs::io::utf8ToPathSafe(utf8Args.back()));
        }
    }

    rs::editor::AppLaunchOptions options{};
    std::optional<std::filesystem::path> logJsonPath;
    std::optional<rs::core::LogLevel> logLevel;

    const std::string_view programName =
        (!utf8Args.empty() && !utf8Args[0].empty()) ? std::string_view(utf8Args[0]) : "raysplitter";

    bool positionalOnly = false;
    for (size_t i = 1; i < utf8Args.size(); ++i) {
        const std::string_view arg(utf8Args[i]);

        if (!positionalOnly && arg == "--") {
            positionalOnly = true;
            continue;
        }

#if defined(__APPLE__)
        // macOS LaunchServices / Finder passes legacy -psn_0_xxxxxxx arguments to .app bundles.
        if (!positionalOnly && arg.starts_with("-psn_")) {
            continue;
        }
#endif

        if (!positionalOnly && (arg == "-h" || arg == "--help")) {
            printUsage(programName);
            return 0;
        }

        std::string_view flag = arg;
        std::optional<std::string_view> inlineValue;
        if (!positionalOnly && arg.size() > 2u && arg.starts_with("--")) {
            const size_t eqPos = arg.find('=');
            if (eqPos != std::string_view::npos) {
                flag = arg.substr(0, eqPos);
                inlineValue = arg.substr(eqPos + 1u);
            }
        }

        auto requireValue = [&](std::string_view flagName) -> std::optional<std::string_view> {
            if (inlineValue.has_value()) {
                return *inlineValue;
            }
            if (i + 1u >= utf8Args.size()) {
                rs::core::logError("CLI", "Missing value for " + std::string(flagName));
                return std::nullopt;
            }
            const std::string_view next(utf8Args[i + 1u]);
            if (next.starts_with('-')) {
                rs::core::logError("CLI", "Missing value for " + std::string(flagName) +
                                              " (found option-like token '" + std::string(next) +
                                              "'; use '" + std::string(flagName) +
                                              "=...' if the value intentionally starts with '-')");
                return std::nullopt;
            }
            ++i;
            return next;
        };

        if (!positionalOnly && flag == "--gfx") {
            const auto value = requireValue("--gfx");
            if (!value.has_value()) {
                return 1;
            }
            const auto parsed = parseBackendType(*value);
            if (!parsed.has_value()) {
                rs::core::logError("CLI", "Unknown or unavailable graphics backend '" +
                                              std::string(*value) +
                                              "' (expected: " + supportedBackendsList() + ")");
                return 1;
            }
            options.gfxBackend = *parsed;
            continue;
        }

        if (!positionalOnly && flag == "--lua") {
            const auto value = requireValue("--lua");
            if (!value.has_value()) {
                return 1;
            }
            if (value->empty()) {
                rs::core::logError("CLI", "Option --lua requires a non-empty script path");
                return 1;
            }
            const std::filesystem::path rawLuaPath =
                inlineValue.has_value() ? rs::io::utf8ToPathSafe(*value) : rawPaths[i];
            options.luaScriptPath = normalizeStartupPath(rawLuaPath);
            continue;
        }

        if (!positionalOnly && flag == "--window-size") {
            const auto value = requireValue("--window-size");
            if (!value.has_value()) {
                return 1;
            }
            int w = 0;
            int h = 0;
            std::string parseErr;
            if (!parseWindowSize(*value, w, h, parseErr)) {
                rs::core::logError("CLI", parseErr);
                return 1;
            }
            options.initialWindowWidth = w;
            options.initialWindowHeight = h;
            continue;
        }

        if (!positionalOnly && flag == "--log-json") {
            const auto value = requireValue("--log-json");
            if (!value.has_value()) {
                return 1;
            }
            if (value->empty()) {
                rs::core::logError("CLI", "Option --log-json requires a non-empty file path");
                return 1;
            }
            logJsonPath = inlineValue.has_value() ? rs::io::utf8ToPathSafe(*value) : rawPaths[i];
            continue;
        }

        if (!positionalOnly && flag == "--log-level") {
            const auto value = requireValue("--log-level");
            if (!value.has_value()) {
                return 1;
            }
            rs::core::LogLevel parsedLevel = rs::core::LogLevel::Info;
            if (!rs::core::parseLogLevel(*value, parsedLevel)) {
                rs::core::logError("CLI", "Invalid --log-level '" + std::string(*value) +
                                              "' (expected: debug, info, warn, error)");
                return 1;
            }
            logLevel = parsedLevel;
            continue;
        }

        if (!positionalOnly && arg.starts_with('-')) {
            rs::core::logError("CLI", "Unknown option: " + std::string(arg));
            return 1;
        }

        if (options.initialScenePath.has_value()) {
            rs::core::logError("CLI", "Unexpected extra positional argument: " + std::string(arg));
            return 1;
        }

        // Normalize relative startup paths so parent_path() is never empty for Save/Open defaults
        // (C7-032b).
        options.initialScenePath = normalizeStartupPath(rawPaths[i]);
    }

    if (logLevel.has_value()) {
        rs::core::setMinLogLevel(*logLevel);
    }
    if (logJsonPath.has_value()) {
        std::error_code dirEc;
        if (std::filesystem::is_directory(*logJsonPath, dirEc)) {
            rs::core::logError("CLI", "Option --log-json points to a directory: '" +
                                          rs::io::pathToUtf8Safe(*logJsonPath) + "'");
            return 1;
        }
        if ((options.luaScriptPath.has_value() &&
             pathsAliasSameFile(*logJsonPath, *options.luaScriptPath)) ||
            (options.initialScenePath.has_value() &&
             pathsAliasSameFile(*logJsonPath, *options.initialScenePath))) {
            rs::core::logError("CLI", "Refusing to open --log-json path '" +
                                          rs::io::pathToUtf8Safe(*logJsonPath) +
                                          "' because it aliases an input file");
            return 1;
        }
        if (!rs::core::setJsonLogFile(*logJsonPath)) {
            rs::core::logError("CLI", "Failed to open JSON log file for writing: '" +
                                          rs::io::pathToUtf8Safe(*logJsonPath) + "'");
            return 1;
        }
    }

    try {
        rs::editor::EditorApp app;
        const auto initResult = app.init(options);
        if (initResult.isErr()) {
            rs::core::logError("App", initResult.error());
            return 1;
        }

        const int exitCode = app.run();
        app.shutdown();
        return exitCode;
    } catch (const std::exception& ex) {
        rs::core::logError("App", std::string("Unhandled fatal exception: ") + ex.what());
        return 1;
    } catch (...) {
        rs::core::logError("App", "Unhandled unknown fatal exception");
        return 1;
    }
}
