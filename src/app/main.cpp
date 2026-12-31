#include "core/log.hpp"
#include "editor/editor_app.hpp"
#include "gfx/viewport_backend.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace {

void printUsage(std::string_view programName) {
    std::cout << "RaySplitter - 3D Scene Editor & Ray Tracer\n"
              << "Usage:\n"
              << "  " << programName
              << " [options] [project.raysplitter | scene.scene.json | model]\n\n"
              << "Options:\n"
              << "  --gfx=<backend>   Viewport graphics backend: metal"
#if defined(__APPLE__)
              << " (default on macOS)"
#endif
              << ", opengl"
#if !defined(__APPLE__)
              << " (default)"
#endif
              << ", vulkan\n"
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
    if (lower == "metal") {
        return rs::gfx::BackendType::Metal;
    }
    if (lower == "vulkan" || lower == "vk") {
        return rs::gfx::BackendType::Vulkan;
    }
    return std::nullopt;
}

} // namespace

int main(int argc, char* argv[]) {
    rs::editor::AppLaunchOptions options{};
    const std::string_view programName =
        (argc > 0 && argv[0] != nullptr) ? std::string_view(argv[0]) : "raysplitter";

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);

        if (arg == "-h" || arg == "--help") {
            printUsage(programName);
            return 0;
        }

        constexpr std::string_view kGfxPrefix = "--gfx=";
        if (arg.starts_with(kGfxPrefix)) {
            const std::string_view value = arg.substr(kGfxPrefix.size());
            const auto parsed = parseBackendType(value);
            if (!parsed.has_value()) {
                rs::core::logError("CLI", "Unknown graphics backend '" + std::string(value) +
                                              "' (expected: opengl, metal, vulkan)");
                return 1;
            }
            options.gfxBackend = *parsed;
            continue;
        }

        if (arg == "--gfx") {
            if (i + 1 >= argc) {
                rs::core::logError("CLI",
                                   "Missing value for --gfx (expected: opengl, metal, vulkan)");
                return 1;
            }
            const std::string_view value(argv[++i]);
            const auto parsed = parseBackendType(value);
            if (!parsed.has_value()) {
                rs::core::logError("CLI", "Unknown graphics backend '" + std::string(value) +
                                              "' (expected: opengl, metal, vulkan)");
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

        options.initialScenePath = std::filesystem::path(arg);
    }

    rs::editor::EditorApp app;
    const auto initResult = app.init(options);
    if (initResult.isErr()) {
        rs::core::logError("App", initResult.error());
        return 1;
    }

    const int exitCode = app.run();
    app.shutdown();
    return exitCode;
}
