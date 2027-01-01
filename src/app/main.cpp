#include "core/log.hpp"
#include "editor/editor_app.hpp"
#include "gfx/viewport_backend.hpp"

#include <algorithm>
#include <cctype>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
// clang-format off
#include <windows.h>
#include <shellapi.h>
// clang-format on
#endif

namespace {

void printUsage(std::string_view programName) {
    std::cout << "RaySplitter - 3D Scene Editor & Ray Tracer\n"
              << "Usage:\n"
              << "  " << programName
              << " [options] [project.raysplitter | scene.scene.json | model]\n\n"
              << "Options:\n"
              << "  --gfx=<backend>   Viewport graphics backend: "
#if defined(__APPLE__)
              << "metal (default), opengl\n"
#else
              << "opengl (default)\n"
#endif
              << "  -h, --help        Show this help message and exit\n";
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
            const auto* u8 = reinterpret_cast<const char8_t*>(raw);
            rawPaths.emplace_back(std::u8string_view(u8));
        }
    }

    rs::editor::AppLaunchOptions options{};
    const std::string_view programName =
        (!utf8Args.empty() && !utf8Args[0].empty()) ? std::string_view(utf8Args[0]) : "raysplitter";

    for (size_t i = 1; i < utf8Args.size(); ++i) {
        const std::string_view arg(utf8Args[i]);

        if (arg == "-h" || arg == "--help") {
            printUsage(programName);
            return 0;
        }

        constexpr std::string_view kGfxPrefix = "--gfx=";
        if (arg.starts_with(kGfxPrefix)) {
            const std::string_view value = arg.substr(kGfxPrefix.size());
            const auto parsed = parseBackendType(value);
            if (!parsed.has_value()) {
                rs::core::logError("CLI", "Unknown or unavailable graphics backend '" +
                                              std::string(value) +
                                              "' (expected: " + supportedBackendsList() + ")");
                return 1;
            }
            options.gfxBackend = *parsed;
            continue;
        }

        if (arg == "--gfx") {
            if (i + 1 >= utf8Args.size()) {
                rs::core::logError("CLI", std::string("Missing value for --gfx (expected: ") +
                                              supportedBackendsList() + ")");
                return 1;
            }
            const std::string_view value(utf8Args[++i]);
            const auto parsed = parseBackendType(value);
            if (!parsed.has_value()) {
                rs::core::logError("CLI", "Unknown or unavailable graphics backend '" +
                                              std::string(value) +
                                              "' (expected: " + supportedBackendsList() + ")");
                return 1;
            }
            options.gfxBackend = *parsed;
            continue;
        }

        if (arg.starts_with('-')) {
            rs::core::logError("CLI", "Unknown option: " + std::string(arg));
            return 1;
        }

        if (options.initialScenePath.has_value()) {
            rs::core::logError("CLI", "Unexpected extra positional argument: " + std::string(arg));
            return 1;
        }

        // Normalize relative startup paths so parent_path() is never empty for Save/Open defaults
        // (C7-032b).
        std::error_code ec;
        std::filesystem::path resolved = std::filesystem::absolute(rawPaths[i], ec);
        options.initialScenePath = (!ec && !resolved.empty()) ? std::move(resolved) : rawPaths[i];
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
