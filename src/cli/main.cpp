#include "core/log.hpp"
#include "core/result.hpp"
#include "io/image_io.hpp"
#include "io/mesh_import.hpp"
#include "io/scene_archive.hpp"
#include "io/texture_io.hpp"
#include "render/registry.hpp"
#include "render/render_engine.hpp"
#include "scene/framebuffer.hpp"
#include "scene/scene.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct CliOptions {
    std::optional<std::filesystem::path> scenePath;
    std::vector<std::filesystem::path> importPaths;
    std::optional<std::filesystem::path> hdriPath;
    std::optional<float> envIntensity;
    std::optional<float> envRotationDeg;
    std::filesystem::path outputPath{"render.png"};
    std::string engineId = "whitted_cpu";

    std::optional<uint32_t> width;
    std::optional<uint32_t> height;
    std::optional<uint32_t> samplesPerPixel;
    std::optional<uint32_t> maxDepth;
    std::optional<uint32_t> threadCount;

    std::optional<rs::scene::SamplePattern> samplePattern;
    std::optional<rs::scene::ReconstructionFilter> reconstructionFilter;
    std::optional<float> filterRadius;
    std::optional<bool> adaptiveSampling;
    std::optional<uint32_t> minAdaptiveSamples;
    std::optional<float> adaptiveThreshold;
    bool showSampleHeatmap = false;
    bool enableDof = false;
    std::optional<float> aperture;
    std::optional<float> focusDistance;

    bool enableFog = false;
    bool disableSky = false;
    bool disableBvh = false;
    std::optional<uint32_t> benchmarkObjects;

    std::optional<uint32_t> pathTracerBounces;
    std::optional<float> fireflyClamp;
    bool enableDenoise = false;
    bool disableNee = false;
    bool addAreaLight = false;

    bool showHelp = false;
};

[[nodiscard]] std::string toLowerAscii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char ch : text) {
        if (ch >= 'A' && ch <= 'Z') {
            out.push_back(static_cast<char>(ch - 'A' + 'a'));
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

[[nodiscard]] std::string_view samplePatternName(rs::scene::SamplePattern pattern) noexcept {
    switch (pattern) {
    case rs::scene::SamplePattern::R2QuasiRandom:
        return "r2";
    case rs::scene::SamplePattern::Stratified:
        return "stratified";
    case rs::scene::SamplePattern::UniformGrid:
        return "uniform_grid";
    case rs::scene::SamplePattern::Random:
        return "random";
    }
    return "r2";
}

[[nodiscard]] rs::core::Result<rs::scene::SamplePattern>
parseSamplePatternArg(std::string_view value) {
    const std::string lower = toLowerAscii(value);
    if (lower == "r2") {
        return rs::core::Result<rs::scene::SamplePattern>::ok(
            rs::scene::SamplePattern::R2QuasiRandom);
    }
    if (lower == "stratified") {
        return rs::core::Result<rs::scene::SamplePattern>::ok(rs::scene::SamplePattern::Stratified);
    }
    if (lower == "uniform_grid") {
        return rs::core::Result<rs::scene::SamplePattern>::ok(
            rs::scene::SamplePattern::UniformGrid);
    }
    if (lower == "random") {
        return rs::core::Result<rs::scene::SamplePattern>::ok(rs::scene::SamplePattern::Random);
    }
    return rs::core::Result<rs::scene::SamplePattern>::err(
        "Invalid value for '--pattern': '" + std::string(value) +
        "' (expected r2, stratified, uniform_grid, or random)");
}

[[nodiscard]] std::string_view
reconstructionFilterName(rs::scene::ReconstructionFilter filter) noexcept {
    switch (filter) {
    case rs::scene::ReconstructionFilter::Mitchell:
        return "mitchell";
    case rs::scene::ReconstructionFilter::BlackmanHarris:
        return "blackman_harris";
    case rs::scene::ReconstructionFilter::Gaussian:
        return "gaussian";
    case rs::scene::ReconstructionFilter::Tent:
        return "tent";
    case rs::scene::ReconstructionFilter::Box:
        return "box";
    }
    return "mitchell";
}

[[nodiscard]] rs::core::Result<rs::scene::ReconstructionFilter>
parseReconstructionFilterArg(std::string_view value) {
    const std::string lower = toLowerAscii(value);
    if (lower == "mitchell") {
        return rs::core::Result<rs::scene::ReconstructionFilter>::ok(
            rs::scene::ReconstructionFilter::Mitchell);
    }
    if (lower == "blackman_harris") {
        return rs::core::Result<rs::scene::ReconstructionFilter>::ok(
            rs::scene::ReconstructionFilter::BlackmanHarris);
    }
    if (lower == "gaussian") {
        return rs::core::Result<rs::scene::ReconstructionFilter>::ok(
            rs::scene::ReconstructionFilter::Gaussian);
    }
    if (lower == "tent") {
        return rs::core::Result<rs::scene::ReconstructionFilter>::ok(
            rs::scene::ReconstructionFilter::Tent);
    }
    if (lower == "box") {
        return rs::core::Result<rs::scene::ReconstructionFilter>::ok(
            rs::scene::ReconstructionFilter::Box);
    }
    return rs::core::Result<rs::scene::ReconstructionFilter>::err(
        "Invalid value for '--filter': '" + std::string(value) +
        "' (expected mitchell, blackman_harris, gaussian, tent, or box)");
}

[[nodiscard]] std::string pathToUtf8(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

[[nodiscard]] std::filesystem::path utf8ToPath(std::string_view utf8) {
    if (utf8.empty()) {
        return {};
    }
    const auto* u8 = reinterpret_cast<const char8_t*>(utf8.data());
    return std::filesystem::path(std::u8string_view(u8, utf8.size()));
}

void printUsage(std::string_view programName) {
    std::cout
        << "RaySplitter Headless CLI Renderer\n\n"
        << "Usage:\n"
        << "  " << programName << " [scene.raysplitter|scene.scene.json] [options]\n\n"
        << "If [scene.raysplitter|scene.scene.json] is omitted, renders the built-in default "
           "starter scene.\n\n"
        << "Options:\n"
        << "  -o, --output <file.png>      Output PNG file path (default: render.png)\n"
        << "      --engine <id>            Ray-tracing engine ID (default: whitted_cpu)\n"
        << "      --import <model>         Import .obj/.gltf/.glb model (repeatable)\n"
        << "      --hdri <file>            Load equirectangular .hdr/.png/.jpg environment map\n"
        << "      --env-intensity <float>  Environment map radiance multiplier (>= 0)\n"
        << "      --env-rotation <deg>     Environment map horizontal yaw rotation in degrees\n"
        << "      --width <N>              Override output image width in pixels\n"
        << "      --height <N>             Override output image height in pixels\n"
        << "      --spp <N>                Override samples per pixel\n"
        << "      --depth <N>              Override maximum ray recursion depth\n"
        << "      --bounces <N>            Override path tracer max indirect bounces (>= 0)\n"
        << "      --firefly-clamp <float>  Indirect bounce luminance clamp (0 = unclamped)\n"
        << "      --denoise                Apply edge-preserving denoiser on completion\n"
        << "      --no-nee                 Disable Next-Event Estimation (pure BSDF paths)\n"
        << "      --area-light             Add a warm studio overhead Area softbox light\n"
        << "      --threads <N>            Override worker thread count (0 = auto)\n"
        << "      --pattern <name>         Sample pattern: r2|stratified|uniform_grid|random\n"
        << "      --filter <name>          Reconstruction filter:\n"
        << "                               mitchell|blackman_harris|gaussian|tent|box\n"
        << "      --filter-radius <float>  Reconstruction filter radius in pixels (> 0)\n"
        << "      --adaptive               Enable adaptive variance-based sampling\n"
        << "      --no-adaptive            Disable adaptive sampling (fixed --spp)\n"
        << "      --min-spp <N>            Minimum samples per pixel before adaptive stop\n"
        << "      --threshold <float>      Adaptive noise convergence threshold (>= 0)\n"
        << "      --heatmap                Output per-pixel adaptive sample count heatmap\n"
        << "      --dof                    Enable thin-lens Depth of Field\n"
        << "      --aperture <float>       Thin-lens aperture radius (>= 0)\n"
        << "      --focus <float>          Thin-lens focus distance (> 0)\n"
        << "      --fog                    Enable exponential distance fog\n"
        << "      --no-sky                 Disable sky gradient background\n"
        << "      --no-bvh                 Disable SAH BVH (use O(N) linear scan for A/B "
           "benchmarks)\n"
        << "      --benchmark-objects <N>  Render a deterministic procedural N-object stress "
           "scene\n"
        << "  -h, --help                   Show this help message and available engines\n\n"
        << "Available engines:\n";

    const auto engines = rs::render::availableRenderEngines();
    if (engines.empty()) {
        std::cout << "  (none)\n";
    } else {
        for (const auto& info : engines) {
            std::cout << "  - " << info.id << " (" << info.displayName << ")\n";
        }
    }
}

[[nodiscard]] rs::core::Result<uint32_t> parseUInt32Arg(std::string_view flag,
                                                        std::string_view value, uint32_t minValue) {
    if (value.empty()) {
        return rs::core::Result<uint32_t>::err("Option '" + std::string(flag) +
                                               "' requires a non-negative integer value");
    }

    uint32_t parsed = 0;
    const char* begin = value.data();
    const char* end = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed);
    if (ec != std::errc{} || ptr != end) {
        return rs::core::Result<uint32_t>::err("Invalid integer for '" + std::string(flag) +
                                               "': '" + std::string(value) + "'");
    }
    if (parsed < minValue) {
        return rs::core::Result<uint32_t>::err("Option '" + std::string(flag) +
                                               "' must be at least " + std::to_string(minValue) +
                                               " (got " + std::to_string(parsed) + ")");
    }
    return rs::core::Result<uint32_t>::ok(parsed);
}

[[nodiscard]] rs::core::Result<float> parseAnyFloatArg(std::string_view flag,
                                                       std::string_view value) {
    if (value.empty()) {
        return rs::core::Result<float>::err("Option '" + std::string(flag) +
                                            "' requires a numeric value");
    }
    if (value.front() == ' ' || value.front() == '\t' || value.back() == ' ' ||
        value.back() == '\t') {
        return rs::core::Result<float>::err("Invalid number for '" + std::string(flag) + "': '" +
                                            std::string(value) + "'");
    }

    std::istringstream iss{std::string(value)};
    iss.imbue(std::locale::classic());
    double parsedDouble = 0.0;
    char trailing = '\0';
    if (!(iss >> parsedDouble) || (iss >> trailing) || !std::isfinite(parsedDouble)) {
        return rs::core::Result<float>::err("Invalid number for '" + std::string(flag) + "': '" +
                                            std::string(value) + "'");
    }

    const float parsed = static_cast<float>(parsedDouble);
    if (!std::isfinite(parsed)) {
        return rs::core::Result<float>::err("Number out of range for '" + std::string(flag) +
                                            "': '" + std::string(value) + "'");
    }
    return rs::core::Result<float>::ok(parsed);
}

[[nodiscard]] rs::core::Result<float> parseFloatArg(std::string_view flag, std::string_view value,
                                                    float minValue, bool inclusiveMin) {
    auto parsedRes = parseAnyFloatArg(flag, value);
    if (!parsedRes) {
        return parsedRes;
    }
    const float parsed = parsedRes.value();
    if (inclusiveMin ? (parsed < minValue) : (parsed <= minValue)) {
        return rs::core::Result<float>::err("Option '" + std::string(flag) + "' must be " +
                                            (inclusiveMin ? "at least " : "greater than ") +
                                            std::to_string(minValue) + " (got '" +
                                            std::string(value) + "')");
    }
    return rs::core::Result<float>::ok(parsed);
}

[[nodiscard]] rs::core::Result<CliOptions> parseArgs(const std::vector<std::string>& args) {
    CliOptions opts{};
    bool positionalOnly = false;

    for (size_t i = 1; i < args.size(); ++i) {
        const std::string_view arg(args[i]);

        if (!positionalOnly && arg == "--") {
            positionalOnly = true;
            continue;
        }

        if (!positionalOnly && (arg == "-h" || arg == "--help")) {
            opts.showHelp = true;
            return rs::core::Result<CliOptions>::ok(std::move(opts));
        }

        if (!positionalOnly && arg == "--fog") {
            opts.enableFog = true;
            continue;
        }

        if (!positionalOnly && arg == "--no-sky") {
            opts.disableSky = true;
            continue;
        }

        if (!positionalOnly && arg == "--no-bvh") {
            opts.disableBvh = true;
            continue;
        }

        if (!positionalOnly && arg == "--adaptive") {
            opts.adaptiveSampling = true;
            continue;
        }

        if (!positionalOnly && arg == "--no-adaptive") {
            opts.adaptiveSampling = false;
            continue;
        }

        if (!positionalOnly && arg == "--heatmap") {
            opts.showSampleHeatmap = true;
            continue;
        }

        if (!positionalOnly && arg == "--dof") {
            opts.enableDof = true;
            continue;
        }

        if (!positionalOnly && arg == "--denoise") {
            opts.enableDenoise = true;
            continue;
        }

        if (!positionalOnly && arg == "--no-nee") {
            opts.disableNee = true;
            continue;
        }

        if (!positionalOnly && arg == "--area-light") {
            opts.addAreaLight = true;
            continue;
        }

        auto readValue =
            [&](std::string_view flag,
                std::optional<std::string_view> inlineValue) -> rs::core::Result<std::string_view> {
            if (inlineValue.has_value()) {
                return rs::core::Result<std::string_view>::ok(*inlineValue);
            }
            if (i + 1 >= args.size()) {
                return rs::core::Result<std::string_view>::err("Missing value for option '" +
                                                               std::string(flag) + "'");
            }
            ++i;
            return rs::core::Result<std::string_view>::ok(std::string_view(args[i]));
        };

        std::string_view flag = arg;
        std::optional<std::string_view> inlineValue;
        if (!positionalOnly && arg.size() > 2 && arg.starts_with("--")) {
            const size_t eqPos = arg.find('=');
            if (eqPos != std::string_view::npos) {
                flag = arg.substr(0, eqPos);
                inlineValue = arg.substr(eqPos + 1);
            }
        }

        if (!positionalOnly && (flag == "-o" || flag == "--output")) {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            if (valRes.value().empty()) {
                return rs::core::Result<CliOptions>::err("Output path cannot be empty");
            }
            opts.outputPath = utf8ToPath(valRes.value());
            continue;
        }

        if (!positionalOnly && flag == "--engine") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            if (valRes.value().empty()) {
                return rs::core::Result<CliOptions>::err("Engine ID cannot be empty");
            }
            opts.engineId = std::string(valRes.value());
            continue;
        }

        if (!positionalOnly && flag == "--import") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            if (valRes.value().empty()) {
                return rs::core::Result<CliOptions>::err("Import model path cannot be empty");
            }
            opts.importPaths.push_back(utf8ToPath(valRes.value()));
            continue;
        }

        if (!positionalOnly && flag == "--hdri") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            if (valRes.value().empty()) {
                return rs::core::Result<CliOptions>::err("HDRI path cannot be empty");
            }
            opts.hdriPath = utf8ToPath(valRes.value());
            continue;
        }

        if (!positionalOnly && flag == "--env-intensity") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseFloatArg(flag, valRes.value(), 0.0f, true);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.envIntensity = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--env-rotation") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseAnyFloatArg(flag, valRes.value());
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.envRotationDeg = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--width") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.width = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--height") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.height = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--spp") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.samplesPerPixel = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--depth") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 0);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.maxDepth = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--bounces") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 0);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.pathTracerBounces = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--firefly-clamp") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseFloatArg(flag, valRes.value(), 0.0f, true);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.fireflyClamp = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--threads") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 0);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.threadCount = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--pattern") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseSamplePatternArg(valRes.value());
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.samplePattern = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--filter") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseReconstructionFilterArg(valRes.value());
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.reconstructionFilter = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--filter-radius") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseFloatArg(flag, valRes.value(), 0.0f, false);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.filterRadius = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--min-spp") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.minAdaptiveSamples = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--threshold") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseFloatArg(flag, valRes.value(), 0.0f, true);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.adaptiveThreshold = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--aperture") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseFloatArg(flag, valRes.value(), 0.0f, true);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.aperture = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--focus") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseFloatArg(flag, valRes.value(), 0.0f, false);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.focusDistance = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--benchmark-objects") {
            auto valRes = readValue(flag, inlineValue);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.benchmarkObjects = parsed.value();
            continue;
        }

        if (!positionalOnly && arg.starts_with('-')) {
            return rs::core::Result<CliOptions>::err("Unknown option '" + std::string(arg) +
                                                     "' (use --help for usage)");
        }

        if (opts.scenePath.has_value()) {
            return rs::core::Result<CliOptions>::err("Unexpected extra positional argument '" +
                                                     std::string(arg) + "'");
        }
        opts.scenePath = utf8ToPath(arg);
    }

    return rs::core::Result<CliOptions>::ok(std::move(opts));
}

[[nodiscard]] rs::scene::Scene buildProceduralBenchmarkScene(uint32_t objectCount) {
    rs::scene::Scene scene;

    // Ground plane with subtle mirror reflection
    rs::scene::Material floorMat;
    floorMat.name = "Bench Floor";
    floorMat.albedo = glm::vec3{0.55f, 0.58f, 0.62f};
    floorMat.specular = glm::vec3{0.35f};
    floorMat.shininess = 64.0f;
    floorMat.reflectivity = 0.22f;
    const auto floorMatId = scene.addMaterial(floorMat);

    // Palette of matte, glossy metal, and dielectric glass materials
    std::vector<rs::core::MaterialId> palette;
    const std::array<glm::vec3, 6> kColors = {{
        {0.82f, 0.24f, 0.22f},
        {0.22f, 0.62f, 0.85f},
        {0.26f, 0.72f, 0.42f},
        {0.88f, 0.68f, 0.20f},
        {0.68f, 0.36f, 0.82f},
        {0.85f, 0.86f, 0.88f},
    }};
    for (size_t i = 0; i < kColors.size(); ++i) {
        rs::scene::Material m;
        m.name = "Bench Mat " + std::to_string(i);
        m.albedo = kColors[i];
        m.specular = glm::vec3{0.5f};
        m.shininess = 96.0f;
        m.reflectivity = (i == 5) ? 0.65f : ((i % 2 == 0) ? 0.15f : 0.05f);
        palette.push_back(scene.addMaterial(m));
    }

    rs::scene::Material glassMat;
    glassMat.name = "Bench Glass";
    glassMat.albedo = glm::vec3{0.92f, 0.96f, 1.0f};
    glassMat.specular = glm::vec3{0.9f};
    glassMat.shininess = 180.0f;
    glassMat.transmission = 0.92f;
    glassMat.ior = 1.5f;
    palette.push_back(scene.addMaterial(glassMat));

    const uint32_t gridSide =
        std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(objectCount)))));
    constexpr float kSpacing = 1.15f;
    const float halfSpan = 0.5f * static_cast<float>(gridSide - 1u) * kSpacing;

    rs::core::Transform floorTf;
    floorTf.position = glm::vec3{0.0f, 0.0f, 0.0f};
    floorTf.scale = glm::vec3{halfSpan * 2.8f + 12.0f, 1.0f, halfSpan * 2.8f + 12.0f};
    scene.addObject(rs::scene::PrimitiveType::Plane, "Ground", floorTf, floorMatId);

    constexpr std::array<rs::scene::PrimitiveType, 4> kPrims = {
        rs::scene::PrimitiveType::Sphere,
        rs::scene::PrimitiveType::Box,
        rs::scene::PrimitiveType::Cylinder,
        rs::scene::PrimitiveType::Cone,
    };

    uint32_t rng = 0x12345678u;
    auto nextFloat = [&rng]() noexcept -> float {
        rng = rng * 747796405u + 2891336453u;
        const uint32_t word = ((rng >> ((rng >> 28u) + 4u)) ^ rng) * 277803737u;
        const uint32_t h = (word >> 22u) ^ word;
        return static_cast<float>(h >> 8u) * (1.0f / 16777216.0f);
    };

    for (uint32_t idx = 0; idx < objectCount; ++idx) {
        const uint32_t gx = idx % gridSide;
        const uint32_t gz = idx / gridSide;
        const float jx = (nextFloat() - 0.5f) * 0.45f;
        const float jz = (nextFloat() - 0.5f) * 0.45f;
        const float s = 0.35f + nextFloat() * 0.45f;
        const float y = s * 0.5f + ((idx % 7 == 0) ? (0.4f + nextFloat() * 1.6f) : 0.0f);

        rs::core::Transform tf;
        tf.position = glm::vec3{static_cast<float>(gx) * kSpacing - halfSpan + jx, y,
                                static_cast<float>(gz) * kSpacing - halfSpan + jz};
        tf.rotationDeg = glm::vec3{0.0f, nextFloat() * 360.0f, 0.0f};
        tf.scale = glm::vec3{s, s * (0.85f + nextFloat() * 0.5f), s};

        const auto prim = kPrims[idx % kPrims.size()];
        const auto matId = palette[idx % palette.size()];
        scene.addObject(prim, "Obj " + std::to_string(idx), tf, matId);
    }

    rs::core::Transform sunTf;
    sunTf.position = glm::vec3{10.0f, 18.0f, 10.0f};
    sunTf.rotationDeg = glm::vec3{-48.0f, 38.0f, 0.0f};
    const auto sunId = scene.addLight(rs::scene::LightType::Directional, "Sun", sunTf);
    if (auto* sun = scene.findLight(sunId)) {
        sun->color = glm::vec3{1.0f, 0.96f, 0.90f};
        sun->intensity = 1.6f;
    }

    rs::core::Transform fillTf;
    fillTf.position = glm::vec3{-halfSpan * 0.7f, 6.0f + halfSpan * 0.35f, halfSpan * 0.9f};
    const auto fillId = scene.addLight(rs::scene::LightType::Point, "Fill", fillTf);
    if (auto* fill = scene.findLight(fillId)) {
        fill->color = glm::vec3{0.65f, 0.80f, 1.0f};
        fill->intensity = 18.0f;
    }

    auto& cam = scene.renderCamera();
    cam.position =
        glm::vec3{halfSpan * 1.15f + 4.5f, halfSpan * 0.65f + 3.5f, halfSpan * 1.25f + 4.5f};
    cam.target = glm::vec3{0.0f, 0.6f, 0.0f};
    cam.fovYDeg = 42.0f;

    return scene;
}

[[nodiscard]] rs::scene::Scene buildStudioImportScene() {
    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    std::erase_if(scene.objects(), [](const rs::scene::SceneObject& obj) noexcept {
        return obj.primitive != rs::scene::PrimitiveType::Plane;
    });
    auto& cam = scene.renderCamera();
    cam.position = glm::vec3{4.0f, 2.5f, 5.2f};
    cam.target = glm::vec3{0.0f, 0.9f, 0.0f};
    cam.fovYDeg = 40.0f;
    return scene;
}

int runCli(const std::vector<std::string>& args) {
    try {
        const std::string_view programName = (!args.empty() && !args[0].empty())
                                                 ? std::string_view(args[0])
                                                 : std::string_view("raysplitter-cli");

        auto parsedArgs = parseArgs(args);
        if (!parsedArgs) {
            rs::core::logError("cli", parsedArgs.error());
            return 1;
        }

        const CliOptions opts = std::move(parsedArgs).value();
        if (opts.showHelp) {
            printUsage(programName);
            return 0;
        }

        std::error_code dirEc;
        if (std::filesystem::is_directory(opts.outputPath, dirEc) ||
            !opts.outputPath.has_filename()) {
            rs::core::logError("cli", "Output PNG path is a directory, not a file: '" +
                                          pathToUtf8(opts.outputPath) + "'");
            return 1;
        }
        if (opts.outputPath.has_parent_path()) {
            const std::filesystem::path parentDir = opts.outputPath.parent_path();
            std::error_code parentEc;
            if (!std::filesystem::exists(parentDir, parentEc)) {
                rs::core::logError("cli", "Output directory does not exist: '" +
                                              pathToUtf8(parentDir) + "'");
                return 1;
            }
            if (!std::filesystem::is_directory(parentDir, parentEc)) {
                rs::core::logError("cli", "Output parent path is not a directory: '" +
                                              pathToUtf8(parentDir) + "'");
                return 1;
            }
        }

        rs::scene::Scene scene;
        if (opts.benchmarkObjects.has_value()) {
            scene = buildProceduralBenchmarkScene(*opts.benchmarkObjects);
            rs::core::logInfo("cli", "Generated procedural benchmark scene (" +
                                         std::to_string(scene.objects().size()) + " objects, " +
                                         std::to_string(scene.lights().size()) + " lights)");
        } else if (opts.scenePath.has_value()) {
            auto loaded = rs::io::loadProjectFromFile(*opts.scenePath);
            if (!loaded) {
                rs::core::logError("cli", loaded.error());
                return 1;
            }
            scene = std::move(loaded).value();
            rs::core::logInfo("cli", "Loaded scene '" + pathToUtf8(*opts.scenePath) + "' (" +
                                         std::to_string(scene.objects().size()) + " objects, " +
                                         std::to_string(scene.lights().size()) + " lights)");
        } else if (!opts.importPaths.empty()) {
            scene = buildStudioImportScene();
            rs::core::logInfo("cli", "Created clean studio scene for imported model(s)");
        } else {
            scene = rs::scene::Scene::createDefaultScene();
            rs::core::logInfo("cli", "Using built-in default starter scene (" +
                                         std::to_string(scene.objects().size()) + " objects, " +
                                         std::to_string(scene.lights().size()) + " lights)");
        }

        for (const std::filesystem::path& importPath : opts.importPaths) {
            rs::io::MeshImportOptions importOpts{};
            importOpts.normalizeScale = true;
            importOpts.targetMaxExtent = 2.5f;
            importOpts.placeOnGroundPlane = true;
            importOpts.centerXZ = true;

            auto importRes = rs::io::importModelIntoScene(importPath, scene, importOpts);
            if (!importRes) {
                rs::core::logError("cli", importRes.error());
                return 1;
            }
            const auto& summary = importRes.value();
            for (const std::string& warning : summary.warnings) {
                rs::core::logWarn("cli", warning);
            }
            rs::core::logInfo("cli",
                              "Imported model '" + pathToUtf8(importPath) + "' (" +
                                  std::to_string(summary.addedObjects.size()) + " objects, " +
                                  std::to_string(summary.addedMeshes.size()) + " meshes, " +
                                  std::to_string(summary.totalTriangles) + " triangles, " +
                                  std::to_string(summary.addedTextures.size()) + " textures)");
        }

        if (opts.hdriPath.has_value()) {
            auto envRes = rs::io::loadEnvironmentMapFromFile(*opts.hdriPath);
            if (!envRes) {
                rs::core::logError("cli", envRes.error());
                return 1;
            }
            const uint32_t envW = envRes.value().width;
            const uint32_t envH = envRes.value().height;
            const bool envHdr = envRes.value().isHdr();
            const auto envTexId = scene.addTexture(std::move(envRes).value());
            scene.renderSettings().environmentTextureId = envTexId;
            rs::core::logInfo("cli", "Loaded environment map '" + pathToUtf8(*opts.hdriPath) +
                                         "' (" + std::to_string(envW) + "x" + std::to_string(envH) +
                                         (envHdr ? ", HDR float" : ", LDR sRGB") + ")");
        }

        if (opts.addAreaLight) {
            rs::core::Transform softboxTf;
            softboxTf.position = glm::vec3{0.0f, 5.0f, 1.2f};
            softboxTf.rotationDeg = glm::vec3{12.0f, 0.0f, 0.0f};
            const auto softboxId =
                scene.addLight(rs::scene::LightType::Area, "Studio Overhead Softbox", softboxTf);
            if (auto* softbox = scene.findLight(softboxId)) {
                softbox->color = glm::vec3{1.0f, 0.94f, 0.86f};
                softbox->intensity = 12.0f;
                softbox->width = 3.2f;
                softbox->height = 2.4f;
                softbox->doubleSided = false;
            }
            rs::core::logInfo("cli", "Added warm studio overhead Area softbox light (3.2m x 2.4m)");
        }

        rs::render::RenderConfig config =
            rs::render::RenderConfig::fromSceneSettings(scene.renderSettings());
        if (opts.width.has_value()) {
            config.width = *opts.width;
        }
        if (opts.height.has_value()) {
            config.height = *opts.height;
        }
        if (opts.samplesPerPixel.has_value()) {
            config.samplesPerPixel = *opts.samplesPerPixel;
        }
        if (opts.maxDepth.has_value()) {
            config.maxDepth = *opts.maxDepth;
        }
        if (opts.threadCount.has_value()) {
            config.threadCount = *opts.threadCount;
        }
        if (opts.samplePattern.has_value()) {
            config.samplePattern = *opts.samplePattern;
        }
        if (opts.reconstructionFilter.has_value()) {
            config.reconstructionFilter = *opts.reconstructionFilter;
        }
        if (opts.filterRadius.has_value()) {
            config.filterRadius = *opts.filterRadius;
        }
        if (opts.adaptiveSampling.has_value()) {
            config.adaptiveSampling = *opts.adaptiveSampling;
        }
        if (opts.minAdaptiveSamples.has_value()) {
            config.minAdaptiveSamples = *opts.minAdaptiveSamples;
        }
        if (opts.adaptiveThreshold.has_value()) {
            config.adaptiveThreshold = *opts.adaptiveThreshold;
        }
        if (opts.showSampleHeatmap) {
            config.showSampleHeatmap = true;
        }
        if (opts.enableDof) {
            config.enableDof = true;
        }
        if (opts.aperture.has_value()) {
            config.aperture = *opts.aperture;
        }
        if (opts.focusDistance.has_value()) {
            config.focusDistance = *opts.focusDistance;
        }
        if (opts.enableFog) {
            config.enableFog = true;
        }
        if (opts.disableSky) {
            config.useSkyGradient = false;
        }
        if (opts.disableBvh) {
            config.useBvh = false;
        }
        if (opts.envIntensity.has_value()) {
            config.environmentIntensity = *opts.envIntensity;
        }
        if (opts.envRotationDeg.has_value()) {
            config.environmentRotationDeg = *opts.envRotationDeg;
        }
        if (opts.pathTracerBounces.has_value()) {
            config.pathTracerBounces = *opts.pathTracerBounces;
        }
        if (opts.fireflyClamp.has_value()) {
            config.fireflyClamp = *opts.fireflyClamp;
        }
        if (opts.enableDenoise) {
            config.enableDenoise = true;
        }
        if (opts.disableNee) {
            config.enableNextEventEstimation = false;
        }

        if (config.width == 0 || config.height == 0 || config.width > 16384u ||
            config.height > 16384u) {
            rs::core::logError("cli", "Render resolution must be in 1..16384 (got " +
                                          std::to_string(config.width) + "x" +
                                          std::to_string(config.height) + ")");
            return 1;
        }
        if (config.samplesPerPixel == 0) {
            rs::core::logError("cli", "Samples per pixel (--spp) must be at least 1");
            return 1;
        }

        // Declare framebuffer BEFORE engine so C++ reverse destruction guarantees worker threads
        // always join before framebuffer memory is released even on exception unwinding.
        rs::scene::Framebuffer framebuffer;

        auto engineRes = rs::render::createRenderEngine(opts.engineId);
        if (!engineRes) {
            rs::core::logError("cli", engineRes.error());
            return 1;
        }
        auto engine = std::move(engineRes).value();

        const auto snapshot = rs::render::SceneSnapshot::buildFromScene(scene);
        if (!snapshot) {
            rs::core::logError("cli", "Failed to build immutable scene snapshot");
            return 1;
        }

        if (config.useBvh && !snapshot->bvh4.empty() && snapshot->objects.size() >= 8u) {
            const auto& bs = snapshot->bvh4.stats();
            std::ostringstream bvhMsg;
            bvhMsg << std::fixed << std::setprecision(2) << "Using 4-wide SIMD SAH BVH4 ("
                   << bs.primitiveCount << " primitives, " << bs.nodeCount << " wide nodes, "
                   << bs.leafCount << " leaves, depth=" << bs.maxDepth << ") built in "
                   << std::setprecision(3) << bs.buildTimeMs << " ms";
            rs::core::logInfo("cli", bvhMsg.str());
        } else if (!config.useBvh) {
            rs::core::logInfo("cli", "BVH disabled via --no-bvh (using 4-wide SIMD linear scan)");
        } else {
            rs::core::logInfo("cli", "Small scene (" + std::to_string(snapshot->objects.size()) +
                                         " objects): using 4-wide SIMD SoA AABB scan");
        }

        {
            std::ostringstream startMsg;
            startMsg << "Rendering " << config.width << "x" << config.height << " @ "
                     << (config.adaptiveSampling ? "up to " : "") << config.samplesPerPixel
                     << " spp (pattern=" << samplePatternName(config.samplePattern)
                     << ", filter=" << reconstructionFilterName(config.reconstructionFilter)
                     << ", depth=" << config.maxDepth << ", threads="
                     << (config.threadCount == 0 ? std::string("auto")
                                                 : std::to_string(config.threadCount))
                     << ", engine=" << engine->id();
            if (config.enableDof) {
                startMsg << ", dof=on";
            }
            if (config.showSampleHeatmap) {
                startMsg << ", heatmap=on";
            }
            if (std::string_view(engine->id()).starts_with("pathtracer")) {
                startMsg << ", bounces=" << config.pathTracerBounces;
                if (!config.enableNextEventEstimation) {
                    startMsg << ", nee=off";
                }
                if (config.enableDenoise) {
                    startMsg << ", denoise=on";
                }
            }
            startMsg << ")";
            rs::core::logInfo("cli", startMsg.str());
        }

        auto startRes = engine->startRender(snapshot, config, framebuffer);
        if (!startRes) {
            rs::core::logError("cli", startRes.error());
            return 1;
        }

        engine->wait();

        const rs::render::RenderProgress progress = engine->progress();
        if (progress.state == rs::render::RenderState::Failed) {
            rs::core::logError("cli", progress.errorMessage.empty() ? "Render failed"
                                                                    : progress.errorMessage);
            return 1;
        }
        if (progress.state == rs::render::RenderState::Cancelled) {
            rs::core::logError("cli", "Render was cancelled before completion");
            return 1;
        }
        if (progress.state != rs::render::RenderState::Completed) {
            rs::core::logError("cli", "Render did not complete cleanly");
            return 1;
        }

        const double elapsedSec = progress.elapsedMs / 1000.0;
        const double mRaysPerSec =
            (elapsedSec > 0.0) ? (static_cast<double>(progress.raysCast) / (elapsedSec * 1.0e6))
                               : 0.0;

        {
            std::ostringstream summary;
            summary << std::fixed << "Completed " << config.width << "x" << config.height << " @ "
                    << config.samplesPerPixel << " spp";
            if (config.adaptiveSampling) {
                const float avgSpp = progress.pixelsCompleted > 0
                                         ? progress.avgSamplesPerPixel()
                                         : static_cast<float>(config.samplesPerPixel);
                summary << " (avg " << std::setprecision(1) << avgSpp << " spp)";
            }
            summary << std::setprecision(2) << " in " << progress.elapsedMs << " ms | "
                    << progress.raysCast << " rays (" << mRaysPerSec << " MRays/s)";
            rs::core::logInfo("cli", summary.str());
        }

        auto saveRes = rs::io::saveFramebufferToPng(framebuffer, opts.outputPath);
        if (!saveRes) {
            rs::core::logError("cli", saveRes.error());
            return 1;
        }

        rs::core::logInfo("cli", "Saved PNG to '" + pathToUtf8(opts.outputPath) + "'");
        return 0;
    } catch (const std::exception& ex) {
        rs::core::logError("cli", std::string("Unhandled error: ") + ex.what());
        return 1;
    } catch (...) {
        rs::core::logError("cli", "Unhandled unknown error");
        return 1;
    }
}

} // namespace

#if defined(_WIN32)
int wmain(int argc, wchar_t** argv) {
    std::vector<std::string> args;
    args.reserve(argc > 0 ? static_cast<size_t>(argc) : 0u);
    for (int i = 0; i < argc; ++i) {
        args.push_back(argv[i] != nullptr ? pathToUtf8(std::filesystem::path(argv[i]))
                                          : std::string{});
    }
    return runCli(args);
}
#else
int main(int argc, char** argv) {
    std::vector<std::string> args;
    args.reserve(argc > 0 ? static_cast<size_t>(argc) : 0u);
    for (int i = 0; i < argc; ++i) {
        args.push_back(argv[i] != nullptr ? std::string(argv[i]) : std::string{});
    }
    return runCli(args);
}
#endif
