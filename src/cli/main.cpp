#include "core/log.hpp"
#include "core/result.hpp"
#include "io/image_io.hpp"
#include "io/io_utils.hpp"
#include "io/mesh_import.hpp"
#include "io/scene_archive.hpp"
#include "io/texture_io.hpp"
#include "render/denoiser.hpp"
#include "render/registry.hpp"
#include "render/render_engine.hpp"
#include "scene/framebuffer.hpp"
#include "scene/scene.hpp"
#include "script/lua_engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kMinBenchmarkObjects = 1u;
constexpr uint32_t kMaxBenchmarkObjects = 100'000u;
constexpr uint32_t kMaxThreads = 256u;
constexpr uint64_t kPngRgbaChannels = 4u;
constexpr float kImportTargetExtent = 2.5f;
constexpr float kMultiImportSpacing = 3.0f;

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

    // Whitted-only Distributed Ray Tracing (Cook-Porter-Carpenter 1984)
    std::optional<bool> enableSoftShadows;
    std::optional<bool> enableGlossyReflRefr;
    bool enableAmbientOcclusion = false;
    std::optional<float> aoRadius;
    std::optional<float> aoStrength;
    std::optional<uint32_t> aoSamples;
    bool enableVolumetricFog = false;
    std::optional<float> fogAnisotropy;
    std::optional<float> fogScatterStrength;
    std::optional<uint32_t> fogSteps;

    std::optional<uint32_t> pathTracerBounces;
    std::optional<float> fireflyClamp;
    bool enableDenoise = false;
    std::optional<rs::scene::DenoiserBackend> denoiserBackend;
    bool disableNee = false;
    bool addAreaLight = false;

    std::optional<std::filesystem::path> luaScriptPath;
    std::optional<std::string> luaEvalCode;
    std::optional<std::filesystem::path> logJsonPath;
    std::optional<rs::core::LogLevel> logLevel;

    bool showHelp = false;
};

struct JsonLogGuard {
    ~JsonLogGuard() noexcept { rs::core::clearJsonLogFile(); }
};

struct EngineLimits {
    bool isPathTracer = false;
    bool isMetalGpu = false;
    uint32_t maxSpp = 1024u;
    uint32_t maxDepth = 32u;
    uint32_t minBounces = 0u;
    uint32_t maxBounces = 64u;
};

struct EffectiveRenderParams {
    uint32_t spp = 1u;
    uint32_t maxDepth = 0u;
    uint32_t bounces = 0u;
    bool adaptiveActive = false;
    uint32_t minAdaptiveSamples = 1u;
    float filterRadius = 1.5f;
};

[[nodiscard]] EngineLimits resolveEngineLimits(std::string_view engineId) noexcept {
    EngineLimits limits{};
    if (engineId == "whitted_cpu") {
        limits.isPathTracer = false;
        limits.isMetalGpu = false;
        limits.maxSpp = 1024u;
        limits.maxDepth = 32u;
    } else if (engineId == "whitted_metal_gpu") {
        limits.isPathTracer = false;
        limits.isMetalGpu = true;
        limits.maxSpp = 1024u;
        limits.maxDepth = 16u;
    } else if (engineId == "pathtracer_cpu") {
        limits.isPathTracer = true;
        limits.isMetalGpu = false;
        limits.maxSpp = 16384u;
        limits.minBounces = 0u;
        limits.maxBounces = 64u;
    } else if (engineId == "pathtracer_metal_gpu") {
        limits.isPathTracer = true;
        limits.isMetalGpu = true;
        limits.maxSpp = 65536u;
        limits.minBounces = 1u;
        limits.maxBounces = 32u;
    } else {
        limits.isPathTracer = engineId.starts_with("pathtracer");
        limits.isMetalGpu = (engineId.find("metal") != std::string_view::npos);
        limits.maxSpp = limits.isPathTracer ? 16384u : 1024u;
        limits.maxDepth = limits.isMetalGpu ? 16u : 32u;
        limits.minBounces = limits.isMetalGpu ? 1u : 0u;
        limits.maxBounces = limits.isMetalGpu ? 32u : 64u;
    }
    return limits;
}

[[nodiscard]] float computeEffectiveFilterRadius(rs::scene::ReconstructionFilter filter,
                                                 float requestedRadius) noexcept {
    constexpr float kMinFilterRadius = 0.5f;
    constexpr float kMinMitchellRadius = 1.0f;
    constexpr float kMaxFilterRadius = 3.0f;

    if (filter == rs::scene::ReconstructionFilter::Box) {
        return kMinFilterRadius;
    }
    const float safeRadius = std::isfinite(requestedRadius) ? requestedRadius : 1.5f;
    const float minRadius = (filter == rs::scene::ReconstructionFilter::Mitchell)
                                ? kMinMitchellRadius
                                : kMinFilterRadius;
    return std::clamp(safeRadius, minRadius, kMaxFilterRadius);
}

[[nodiscard]] EffectiveRenderParams computeEffectiveParams(const rs::render::RenderConfig& config,
                                                           const EngineLimits& limits) noexcept {
    EffectiveRenderParams eff{};
    eff.spp = std::clamp(config.samplesPerPixel, 1u, limits.maxSpp);
    eff.maxDepth = std::min(config.maxDepth, limits.maxDepth);
    eff.bounces = std::clamp(config.pathTracerBounces, limits.minBounces, limits.maxBounces);
    eff.adaptiveActive = !limits.isPathTracer && config.adaptiveSampling && (eff.spp > 1u);
    eff.minAdaptiveSamples =
        eff.adaptiveActive ? std::clamp(config.minAdaptiveSamples, 2u, eff.spp) : eff.spp;
    eff.filterRadius =
        computeEffectiveFilterRadius(config.reconstructionFilter, config.filterRadius);
    return eff;
}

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

[[nodiscard]] bool isNegativeNumericToken(std::string_view token) noexcept {
    if (token.size() < 2u || token[0] != '-') {
        return false;
    }
    const char next = token[1];
    return (next >= '0' && next <= '9') || next == '.';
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

void printUsage(std::string_view programName) {
    std::cout
        << "RaySplitter Headless CLI Renderer\n\n"
        << "Usage:\n"
        << "  " << programName << " [scene.raysplitter|scene.scene.json] [options]\n\n"
        << "If [scene.raysplitter|scene.scene.json] is omitted, renders the built-in default "
           "starter scene.\n\n"
        << "General & Scene Options (all engines):\n"
        << "  -o, --output <file.png>      Output PNG file path (default: render.png; must not\n"
        << "                               collide with any input scene/model/HDRI file)\n"
        << "      --engine <id>            Ray-tracing engine ID (default: whitted_cpu)\n"
        << "      --import <model>         Import .obj/.gltf/.glb model (repeatable; multiple\n"
        << "                               imports are laid out side-by-side automatically)\n"
        << "      --hdri <file>            Load equirectangular .hdr/.png/.jpg environment map\n"
        << "      --env-intensity <float>  Environment map radiance multiplier (>= 0)\n"
        << "      --env-rotation <deg>     Environment map horizontal yaw rotation in degrees\n"
        << "      --area-light             Add a warm studio overhead Area softbox light\n"
        << "      --benchmark-objects <N>  Render a deterministic procedural N-object stress\n"
        << "                               scene (1.." << kMaxBenchmarkObjects
        << "; cannot be combined with a scene file)\n"
        << "  -h, --help                   Show this help message and available engines\n\n"
        << "Common Render & Camera Options (all engines):\n"
        << "      --width <N>              Override output image width in pixels (1.."
        << rs::io::kMaxImageDimension << ")\n"
        << "      --height <N>             Override output image height in pixels (1.."
        << rs::io::kMaxImageDimension << ")\n"
        << "      --spp <N>                Override samples per pixel (>= 1; clamped per engine:\n"
        << "                               Whitted <= 1024, PT CPU <= 16384, PT Metal <= 65536)\n"
        << "      --pattern <name>         Sample pattern: r2|stratified|uniform_grid|random\n"
        << "      --dof                    Enable thin-lens Depth of Field\n"
        << "      --aperture <float>       Thin-lens aperture radius (>= 0)\n"
        << "      --focus <float>          Thin-lens focus distance (> 0)\n"
        << "      --fog                    Enable exponential distance fog\n"
        << "      --no-sky                 Disable sky gradient background\n"
        << "      --no-bvh                 Disable SAH BVH / HW RT (use linear scan for A/B "
           "benchmarks)\n"
        << "      --threads <N>            CPU engines only: worker thread count (0 = auto, max "
        << kMaxThreads << ")\n\n"
        << "Whitted-Only Options (whitted_cpu, whitted_metal_gpu):\n"
        << "      --depth <N>              Override maximum ray recursion depth\n"
        << "                               (clamped to 32 on CPU, 16 on Metal GPU)\n"
        << "      --filter <name>          Reconstruction filter:\n"
        << "                               mitchell|blackman_harris|gaussian|tent|box\n"
        << "      --filter-radius <float>  Reconstruction filter radius in pixels (> 0)\n"
        << "      --adaptive               Enable adaptive variance-based sampling\n"
        << "      --no-adaptive            Disable adaptive sampling (fixed --spp)\n"
        << "      --min-spp <N>            Minimum samples per pixel before adaptive stop\n"
        << "      --threshold <float>      Adaptive noise convergence threshold (>= 0)\n"
        << "      --heatmap                Output per-pixel adaptive sample count heatmap\n"
        << "      --soft-shadows           Enable distributed soft shadows (default: on)\n"
        << "      --no-soft-shadows        Disable soft shadows (classic hard shadows)\n"
        << "      --glossy                 Enable glossy reflections & frosted glass cones\n"
        << "      --no-glossy              Disable glossy reflections & frosted glass (default)\n"
        << "      --ao                     Enable ray-traced ambient occlusion (RTAO)\n"
        << "      --ao-radius <float>      RTAO hemisphere radius in meters (clamped 0.05..50)\n"
        << "      --ao-strength <float>    RTAO darkening strength (clamped 0..1)\n"
        << "      --ao-samples <N>         RTAO hemisphere rays per primary hit (clamped 1..16)\n"
        << "      --volumetric-fog         Enable volumetric god-rays single-scattering fog\n"
        << "                               (implies --fog)\n"
        << "      --fog-anisotropy <float> Volumetric fog Henyey-Greenstein g (clamped -0.9..0.9)\n"
        << "      --fog-scatter <float>    Volumetric fog scatter multiplier (clamped 0..10)\n"
        << "      --fog-steps <N>          Volumetric fog ray-march steps (clamped 4..128)\n\n"
        << "Path Tracer-Only Options (pathtracer_cpu, pathtracer_metal_gpu):\n"
        << "      --bounces <N>            Override path tracer max indirect bounces\n"
        << "                               (clamped to 0..64 on CPU, 1..32 on Metal GPU)\n"
        << "      --firefly-clamp <float>  Indirect bounce luminance clamp (0 = unclamped)\n"
        << "      --denoise                Apply denoiser on completion (default backend: svgf)\n"
        << "      --denoiser <backend>     Select denoiser backend: svgf | metalfx | oidn\n"
        << "                               (implies --denoise; unavailable backends fall back to "
           "svgf)\n"
        << "      --no-nee                 Disable Next-Event Estimation (pure BSDF paths)\n\n"
        << "Scripting & Observability Options:\n"
        << "      --scene <file>           Load input .raysplitter or .scene.json scene\n"
        << "      --lua <script.lua>       Execute embedded Lua 5.4 script headlessly\n"
        << "      --lua-eval <code>        Execute inline Lua 5.4 snippet headlessly\n"
        << "      --log-json <file.jsonl>  Write structured JSON-Lines logs to file\n"
        << "      --log-level <level>      Minimum log level: debug|info|warn|error\n\n"
        << "Available engines:\n";

    const auto engines = rs::render::availableRenderEngines();
    if (engines.empty()) {
        std::cout << "  (none)\n";
    } else {
        for (const auto& info : engines) {
            std::cout << "  - " << info.id << " (" << info.displayName << ")";
            if (!info.details.empty()) {
                std::cout << " - " << info.details;
            }
            std::cout << '\n';
        }
    }
}

[[nodiscard]] rs::core::Result<uint32_t>
parseUInt32Arg(std::string_view flag, std::string_view value, uint32_t minValue,
               uint32_t maxValue = std::numeric_limits<uint32_t>::max()) {
    if (value.empty()) {
        return rs::core::Result<uint32_t>::err("Option '" + std::string(flag) +
                                               "' requires a non-negative integer value");
    }

    uint32_t parsed = 0;
    const char* begin = value.data();
    const char* end = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed);
    if (ec == std::errc::result_out_of_range) {
        if (maxValue != std::numeric_limits<uint32_t>::max()) {
            return rs::core::Result<uint32_t>::err(
                "Option '" + std::string(flag) + "' must be in range " + std::to_string(minValue) +
                ".." + std::to_string(maxValue) + " (got '" + std::string(value) + "')");
        }
        return rs::core::Result<uint32_t>::err("Integer out of range for '" + std::string(flag) +
                                               "': '" + std::string(value) + "'");
    }
    if (ec != std::errc{} || ptr != end) {
        return rs::core::Result<uint32_t>::err("Invalid integer for '" + std::string(flag) +
                                               "': '" + std::string(value) + "'");
    }
    if (parsed < minValue || parsed > maxValue) {
        if (maxValue != std::numeric_limits<uint32_t>::max()) {
            return rs::core::Result<uint32_t>::err(
                "Option '" + std::string(flag) + "' must be in range " + std::to_string(minValue) +
                ".." + std::to_string(maxValue) + " (got " + std::to_string(parsed) + ")");
        }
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

        if (!positionalOnly && arg == "--denoiser") {
            if (i + 1 >= args.size()) {
                return rs::core::Result<CliOptions>::err("Option '--denoiser' requires a value "
                                                         "(svgf, metalfx, or oidn)");
            }
            const std::string_view rawVal{args[++i]};
            const auto parsed = rs::render::parseDenoiserBackend(rawVal);
            if (!parsed.has_value()) {
                return rs::core::Result<CliOptions>::err("Invalid --denoiser backend '" +
                                                         std::string(rawVal) +
                                                         "' (expected svgf, metalfx, or oidn)");
            }
            opts.denoiserBackend = *parsed;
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

        if (!positionalOnly && arg == "--soft-shadows") {
            opts.enableSoftShadows = true;
            continue;
        }

        if (!positionalOnly && arg == "--no-soft-shadows") {
            opts.enableSoftShadows = false;
            continue;
        }

        if (!positionalOnly && arg == "--glossy") {
            opts.enableGlossyReflRefr = true;
            continue;
        }

        if (!positionalOnly && arg == "--no-glossy") {
            opts.enableGlossyReflRefr = false;
            continue;
        }

        if (!positionalOnly && arg == "--ao") {
            opts.enableAmbientOcclusion = true;
            continue;
        }

        if (!positionalOnly && arg == "--volumetric-fog") {
            opts.enableVolumetricFog = true;
            continue;
        }

        auto readValue = [&](std::string_view flag, std::optional<std::string_view> inlineValue,
                             bool allowNegativeNumber) -> rs::core::Result<std::string_view> {
            if (inlineValue.has_value()) {
                return rs::core::Result<std::string_view>::ok(*inlineValue);
            }
            if (i + 1 >= args.size()) {
                return rs::core::Result<std::string_view>::err("Missing value for option '" +
                                                               std::string(flag) + "'");
            }
            const std::string_view next(args[i + 1]);
            if (next.starts_with('-') && !(allowNegativeNumber && isNegativeNumericToken(next))) {
                const std::string hintFlag =
                    (flag == "-o") ? std::string("--output") : std::string(flag);
                std::string msg = "Missing value for option '" + std::string(flag) +
                                  "' (found option-like token '" + std::string(next) + "')";
                if (!allowNegativeNumber) {
                    msg +=
                        "; use '" + hintFlag + "=...' if the value intentionally starts with '-'";
                }
                return rs::core::Result<std::string_view>::err(std::move(msg));
            }
            ++i;
            return rs::core::Result<std::string_view>::ok(next);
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
            auto valRes = readValue(flag, inlineValue, false);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            if (valRes.value().empty()) {
                return rs::core::Result<CliOptions>::err("Output path cannot be empty");
            }
            opts.outputPath = rs::io::utf8ToPathSafe(valRes.value());
            continue;
        }

        if (!positionalOnly && flag == "--engine") {
            auto valRes = readValue(flag, inlineValue, false);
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
            auto valRes = readValue(flag, inlineValue, false);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            if (valRes.value().empty()) {
                return rs::core::Result<CliOptions>::err("Import model path cannot be empty");
            }
            opts.importPaths.push_back(rs::io::utf8ToPathSafe(valRes.value()));
            continue;
        }

        if (!positionalOnly && flag == "--hdri") {
            auto valRes = readValue(flag, inlineValue, false);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            if (valRes.value().empty()) {
                return rs::core::Result<CliOptions>::err("HDRI path cannot be empty");
            }
            opts.hdriPath = rs::io::utf8ToPathSafe(valRes.value());
            continue;
        }

        if (!positionalOnly && flag == "--env-intensity") {
            auto valRes = readValue(flag, inlineValue, true);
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
            auto valRes = readValue(flag, inlineValue, true);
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
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1u, rs::io::kMaxImageDimension);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.width = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--height") {
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1u, rs::io::kMaxImageDimension);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.height = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--spp") {
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1u);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.samplesPerPixel = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--depth") {
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 0u);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.maxDepth = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--bounces") {
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 0u);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.pathTracerBounces = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--firefly-clamp") {
            auto valRes = readValue(flag, inlineValue, true);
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
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 0u, kMaxThreads);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.threadCount = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--pattern") {
            auto valRes = readValue(flag, inlineValue, false);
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
            auto valRes = readValue(flag, inlineValue, false);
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
            auto valRes = readValue(flag, inlineValue, true);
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
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1u);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.minAdaptiveSamples = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--threshold") {
            auto valRes = readValue(flag, inlineValue, true);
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
            auto valRes = readValue(flag, inlineValue, true);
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
            auto valRes = readValue(flag, inlineValue, true);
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
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed =
                parseUInt32Arg(flag, valRes.value(), kMinBenchmarkObjects, kMaxBenchmarkObjects);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.benchmarkObjects = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--ao-radius") {
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseFloatArg(flag, valRes.value(), 0.0f, false);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.aoRadius = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--ao-strength") {
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseFloatArg(flag, valRes.value(), 0.0f, true);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.aoStrength = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--ao-samples") {
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1u);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.aoSamples = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--fog-anisotropy") {
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseAnyFloatArg(flag, valRes.value());
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.fogAnisotropy = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--fog-scatter") {
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseFloatArg(flag, valRes.value(), 0.0f, true);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.fogScatterStrength = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--fog-steps") {
            auto valRes = readValue(flag, inlineValue, true);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            auto parsed = parseUInt32Arg(flag, valRes.value(), 1u);
            if (!parsed) {
                return rs::core::Result<CliOptions>::err(parsed.error());
            }
            opts.fogSteps = parsed.value();
            continue;
        }

        if (!positionalOnly && flag == "--scene") {
            auto valRes = readValue(flag, inlineValue, false);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            if (valRes.value().empty()) {
                return rs::core::Result<CliOptions>::err("Scene path cannot be empty");
            }
            if (opts.scenePath.has_value()) {
                return rs::core::Result<CliOptions>::err(
                    "Multiple scene files provided (already set to '" +
                    rs::io::pathToUtf8Safe(*opts.scenePath) + "')");
            }
            opts.scenePath = rs::io::utf8ToPathSafe(valRes.value());
            continue;
        }

        if (!positionalOnly && flag == "--lua") {
            auto valRes = readValue(flag, inlineValue, false);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            if (valRes.value().empty()) {
                return rs::core::Result<CliOptions>::err("Lua script path cannot be empty");
            }
            opts.luaScriptPath = rs::io::utf8ToPathSafe(valRes.value());
            continue;
        }

        if (!positionalOnly && flag == "--lua-eval") {
            std::string_view code;
            if (inlineValue.has_value()) {
                code = *inlineValue;
            } else {
                if (i + 1 >= args.size()) {
                    return rs::core::Result<CliOptions>::err(
                        "Missing value for option '--lua-eval'");
                }
                const std::string_view next = args[i + 1];
                const std::string_view nextFlag = next.substr(0, next.find('='));
                const bool looksLikeCliFlag =
                    nextFlag == "-h" || nextFlag == "--help" || nextFlag == "--scene" ||
                    nextFlag == "--lua" || nextFlag == "--lua-eval" || nextFlag == "--log-json" ||
                    nextFlag == "--log-level" || nextFlag == "-o" || nextFlag == "--output" ||
                    nextFlag == "--engine" || nextFlag == "--import" || nextFlag == "--hdri" ||
                    nextFlag == "--width" || nextFlag == "--height" || nextFlag == "--samples";
                if (looksLikeCliFlag) {
                    return rs::core::Result<CliOptions>::err(
                        "Missing value for option '--lua-eval' (got CLI flag '" +
                        std::string(next) + "'; use --lua-eval=... if code starts with a flag)");
                }
                code = args[++i];
            }
            if (code.empty()) {
                return rs::core::Result<CliOptions>::err(
                    "Option '--lua-eval' requires non-empty Lua code");
            }
            opts.luaEvalCode = std::string(code);
            continue;
        }

        if (!positionalOnly && flag == "--log-json") {
            auto valRes = readValue(flag, inlineValue, false);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            if (valRes.value().empty()) {
                return rs::core::Result<CliOptions>::err("JSON log file path cannot be empty");
            }
            opts.logJsonPath = rs::io::utf8ToPathSafe(valRes.value());
            continue;
        }

        if (!positionalOnly && flag == "--log-level") {
            auto valRes = readValue(flag, inlineValue, false);
            if (!valRes) {
                return rs::core::Result<CliOptions>::err(valRes.error());
            }
            rs::core::LogLevel parsedLevel = rs::core::LogLevel::Info;
            if (!rs::core::parseLogLevel(valRes.value(), parsedLevel)) {
                return rs::core::Result<CliOptions>::err(
                    "Invalid value for '--log-level': '" + std::string(valRes.value()) +
                    "' (expected debug, info, warn, or error)");
            }
            opts.logLevel = parsedLevel;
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
        opts.scenePath = rs::io::utf8ToPathSafe(arg);
    }

    if (opts.luaScriptPath.has_value() && opts.luaEvalCode.has_value()) {
        return rs::core::Result<CliOptions>::err(
            "Cannot combine '--lua' and '--lua-eval' in the same invocation");
    }

    if (opts.benchmarkObjects.has_value() && opts.scenePath.has_value()) {
        return rs::core::Result<CliOptions>::err(
            "Cannot combine '--benchmark-objects' with a positional scene file ('" +
            rs::io::pathToUtf8Safe(*opts.scenePath) + "')");
    }

    return rs::core::Result<CliOptions>::ok(std::move(opts));
}

[[nodiscard]] std::filesystem::path normalizePathForCollision(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }

    // Resolve symlink chains explicitly (bounded to avoid loops) so even dangling symlinks
    // pointing to an input path are caught before any render starts.
    std::filesystem::path current = path;
    for (int depth = 0; depth < 16; ++depth) {
        std::error_code symEc;
        if (!std::filesystem::is_symlink(current, symEc) || symEc) {
            break;
        }
        const std::filesystem::path target = std::filesystem::read_symlink(current, symEc);
        if (symEc || target.empty()) {
            break;
        }
        current = target.is_relative() ? (current.parent_path() / target) : target;
    }

    std::error_code ec;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(current, ec);
    if (!ec && !canonical.empty()) {
        return canonical.lexically_normal();
    }
    ec.clear();
    const std::filesystem::path absolute = std::filesystem::absolute(current, ec);
    if (!ec && !absolute.empty()) {
        return absolute.lexically_normal();
    }
    return current.lexically_normal();
}

[[nodiscard]] bool pathsReferToSameFile(const std::filesystem::path& lhs,
                                        const std::filesystem::path& rhs) {
    if (lhs.empty() || rhs.empty()) {
        return false;
    }
    std::error_code ec;
    if (std::filesystem::equivalent(lhs, rhs, ec) && !ec) {
        return true;
    }
    const std::filesystem::path normLhs = normalizePathForCollision(lhs);
    const std::filesystem::path normRhs = normalizePathForCollision(rhs);
    return !normLhs.empty() && !normRhs.empty() && normLhs == normRhs;
}

[[nodiscard]] rs::core::Result<void> validateOutputPath(const CliOptions& opts) {
    const std::filesystem::path& outputPath = opts.outputPath;
    if (outputPath.empty()) {
        return rs::core::Result<void>::err("Output PNG path cannot be empty");
    }

    const std::string filenameUtf8 = rs::io::pathToUtf8Safe(outputPath.filename());
    std::error_code dirEc;
    if (std::filesystem::is_directory(outputPath, dirEc) || !outputPath.has_filename() ||
        filenameUtf8 == "." || filenameUtf8 == "..") {
        return rs::core::Result<void>::err("Output PNG path is a directory, not a file: '" +
                                           rs::io::pathToUtf8Safe(outputPath) + "'");
    }

    const auto checkParentDir = [](const std::filesystem::path& target) -> rs::core::Result<void> {
        if (!target.has_parent_path()) {
            return rs::core::Result<void>::ok();
        }
        const std::filesystem::path parentDir = target.parent_path();
        if (parentDir.empty()) {
            return rs::core::Result<void>::ok();
        }
        std::error_code parentEc;
        if (!std::filesystem::exists(parentDir, parentEc) || parentEc) {
            return rs::core::Result<void>::err("Output directory does not exist: '" +
                                               rs::io::pathToUtf8Safe(parentDir) + "'");
        }
        if (!std::filesystem::is_directory(parentDir, parentEc) || parentEc) {
            return rs::core::Result<void>::err("Output parent path is not a directory: '" +
                                               rs::io::pathToUtf8Safe(parentDir) + "'");
        }
        return rs::core::Result<void>::ok();
    };

    if (auto parentRes = checkParentDir(outputPath); !parentRes) {
        return parentRes;
    }

    // If outputPath is a symlink, verify its resolved write target is also a valid file
    // destination.
    std::error_code symEc;
    if (std::filesystem::is_symlink(outputPath, symEc) && !symEc) {
        const std::filesystem::path resolved = normalizePathForCollision(outputPath);
        if (!resolved.empty()) {
            std::error_code resolvedDirEc;
            if (std::filesystem::is_directory(resolved, resolvedDirEc) ||
                !resolved.has_filename()) {
                return rs::core::Result<void>::err(
                    "Output PNG symlink target is a directory, not a file: '" +
                    rs::io::pathToUtf8Safe(resolved) + "'");
            }
            if (auto resolvedParentRes = checkParentDir(resolved); !resolvedParentRes) {
                return resolvedParentRes;
            }
        }
    }

    const auto checkInputCollision = [&](const std::filesystem::path& inputPath,
                                         std::string_view inputKind) -> rs::core::Result<void> {
        if (pathsReferToSameFile(outputPath, inputPath)) {
            return rs::core::Result<void>::err(
                "Refusing to overwrite input " + std::string(inputKind) + " '" +
                rs::io::pathToUtf8Safe(inputPath) + "': --output resolves to the same file ('" +
                rs::io::pathToUtf8Safe(outputPath) + "')");
        }
        return rs::core::Result<void>::ok();
    };

    if (opts.scenePath.has_value()) {
        if (auto res = checkInputCollision(*opts.scenePath, "scene file"); !res) {
            return res;
        }
    }
    for (const std::filesystem::path& importPath : opts.importPaths) {
        if (auto res = checkInputCollision(importPath, "model file"); !res) {
            return res;
        }
    }
    if (opts.hdriPath.has_value()) {
        if (auto res = checkInputCollision(*opts.hdriPath, "HDRI environment map"); !res) {
            return res;
        }
    }

    return rs::core::Result<void>::ok();
}

void warnIncompatibleEngineOptions(const CliOptions& opts, std::string_view engineId,
                                   const EngineLimits& limits) {
    if (limits.isPathTracer) {
        if (opts.adaptiveSampling.has_value()) {
            const std::string_view flagName =
                *opts.adaptiveSampling ? "--adaptive" : "--no-adaptive";
            rs::core::logWarn("cli", "Option '" + std::string(flagName) +
                                         "' is only supported by Whitted engines and will be "
                                         "ignored by '" +
                                         std::string(engineId) + "'");
        }
        if (opts.minAdaptiveSamples.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--min-spp' is only supported by Whitted engines and will "
                              "be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.adaptiveThreshold.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--threshold' is only supported by Whitted engines and will "
                              "be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.reconstructionFilter.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--filter' is only supported by Whitted engines and will be "
                              "ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.filterRadius.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--filter-radius' is only supported by Whitted engines and "
                              "will be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.showSampleHeatmap) {
            rs::core::logWarn("cli",
                              "Option '--heatmap' is only supported by Whitted engines and will "
                              "be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.maxDepth.has_value()) {
            rs::core::logWarn("cli", "Option '--depth' is only used by Whitted engines and will be "
                                     "ignored by '" +
                                         std::string(engineId) + "' (use '--bounces' instead)");
        }
        if (opts.enableSoftShadows.has_value()) {
            const std::string_view flagName =
                *opts.enableSoftShadows ? "--soft-shadows" : "--no-soft-shadows";
            rs::core::logWarn("cli", "Option '" + std::string(flagName) +
                                         "' is only supported by Whitted engines and will be "
                                         "ignored by '" +
                                         std::string(engineId) + "'");
        }
        if (opts.enableGlossyReflRefr.has_value()) {
            const std::string_view flagName =
                *opts.enableGlossyReflRefr ? "--glossy" : "--no-glossy";
            rs::core::logWarn("cli", "Option '" + std::string(flagName) +
                                         "' is only supported by Whitted engines and will be "
                                         "ignored by '" +
                                         std::string(engineId) + "'");
        }
        if (opts.enableAmbientOcclusion) {
            rs::core::logWarn("cli",
                              "Option '--ao' is only supported by Whitted engines and will be "
                              "ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.aoRadius.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--ao-radius' is only supported by Whitted engines and will "
                              "be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.aoStrength.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--ao-strength' is only supported by Whitted engines and "
                              "will be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.aoSamples.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--ao-samples' is only supported by Whitted engines and will "
                              "be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.enableVolumetricFog) {
            rs::core::logWarn("cli",
                              "Option '--volumetric-fog' is only supported by Whitted engines and "
                              "will be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.fogAnisotropy.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--fog-anisotropy' is only supported by Whitted engines and "
                              "will be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.fogScatterStrength.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--fog-scatter' is only supported by Whitted engines and "
                              "will be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.fogSteps.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--fog-steps' is only supported by Whitted engines and will "
                              "be ignored by '" +
                                  std::string(engineId) + "'");
        }
    } else {
        if (opts.pathTracerBounces.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--bounces' is only used by Path Tracer engines and will be "
                              "ignored by '" +
                                  std::string(engineId) + "' (use '--depth' instead)");
        }
        if (opts.fireflyClamp.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--firefly-clamp' is only used by Path Tracer engines and "
                              "will be ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.enableDenoise) {
            rs::core::logWarn("cli",
                              "Option '--denoise' is only used by Path Tracer engines and will be "
                              "ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.denoiserBackend.has_value()) {
            rs::core::logWarn("cli",
                              "Option '--denoiser' is only used by Path Tracer engines and will be "
                              "ignored by '" +
                                  std::string(engineId) + "'");
        }
        if (opts.disableNee) {
            rs::core::logWarn("cli",
                              "Option '--no-nee' is only used by Path Tracer engines and will be "
                              "ignored by '" +
                                  std::string(engineId) + "'");
        }
    }

    if (limits.isMetalGpu && opts.threadCount.has_value()) {
        rs::core::logWarn("cli",
                          "Option '--threads' applies only to CPU engines and will be ignored by "
                          "Metal GPU engine '" +
                              std::string(engineId) + "'");
    }
}

[[nodiscard]] rs::scene::Scene buildProceduralBenchmarkScene(uint32_t objectCount) {
    rs::scene::Scene scene;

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

    // Include a ground plane when objectCount >= 2 so the total scene object count equals
    // `objectCount` exactly (1 ground plane + (objectCount - 1) grid primitives; for N == 1,
    // a single hero primitive).
    const bool includeFloor = (objectCount >= 2u);
    const uint32_t primitiveCount = includeFloor ? (objectCount - 1u) : objectCount;
    const uint32_t gridSide = std::max(
        1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(primitiveCount)))));
    constexpr float kSpacing = 1.15f;
    const float halfSpan = 0.5f * static_cast<float>(gridSide - 1u) * kSpacing;

    if (includeFloor) {
        rs::scene::Material floorMat;
        floorMat.name = "Bench Floor";
        floorMat.albedo = glm::vec3{0.55f, 0.58f, 0.62f};
        floorMat.specular = glm::vec3{0.35f};
        floorMat.shininess = 64.0f;
        floorMat.reflectivity = 0.22f;
        const auto floorMatId = scene.addMaterial(floorMat);

        rs::core::Transform floorTf;
        floorTf.position = glm::vec3{0.0f, 0.0f, 0.0f};
        floorTf.scale = glm::vec3{halfSpan * 2.8f + 12.0f, 1.0f, halfSpan * 2.8f + 12.0f};
        scene.addObject(rs::scene::PrimitiveType::Plane, "Ground", floorTf, floorMatId);
    }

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

    for (uint32_t idx = 0; idx < primitiveCount; ++idx) {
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

[[nodiscard]] rs::scene::Scene buildStudioImportScene(size_t importCount) {
    rs::scene::Scene scene = rs::scene::Scene::createDefaultScene();
    std::erase_if(scene.objects(), [](const rs::scene::SceneObject& obj) noexcept {
        return obj.primitive != rs::scene::PrimitiveType::Plane;
    });
    auto& cam = scene.renderCamera();
    if (importCount <= 1u) {
        cam.position = glm::vec3{4.0f, 2.5f, 5.2f};
        cam.target = glm::vec3{0.0f, 0.9f, 0.0f};
        cam.fovYDeg = 40.0f;
    } else {
        const size_t gridCols =
            static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(importCount))));
        const float halfSpan = 0.5f * static_cast<float>(gridCols - 1u) * kMultiImportSpacing;
        for (auto& obj : scene.objects()) {
            if (obj.primitive == rs::scene::PrimitiveType::Plane) {
                const float planeSpan = std::max(14.0f, halfSpan * 3.0f + 12.0f);
                obj.transform.scale = glm::vec3{planeSpan, 1.0f, planeSpan};
            }
        }
        cam.position =
            glm::vec3{4.0f + halfSpan * 1.15f, 2.5f + halfSpan * 0.55f, 5.2f + halfSpan * 1.25f};
        cam.target = glm::vec3{0.0f, 0.9f, 0.0f};
        cam.fovYDeg = 40.0f;
    }
    return scene;
}

void logEngineAndAccelerationInfo(const rs::render::IRenderEngine& engine,
                                  const EngineLimits& limits,
                                  const rs::render::SceneSnapshot& snapshot,
                                  const rs::render::RenderConfig& config) {
    const std::string_view engineId(engine.id());
    std::string engineDetails;
    for (const auto& info : rs::render::availableRenderEngines()) {
        if (info.id == engineId) {
            engineDetails = info.details;
            break;
        }
    }

    if (!engineDetails.empty()) {
        rs::core::logInfo("cli", std::string("Engine: ") + engine.displayName() + " [" +
                                     std::string(engineId) + "] - " + engineDetails);
    } else {
        rs::core::logInfo("cli", std::string("Engine: ") + engine.displayName() + " [" +
                                     std::string(engineId) + "]");
    }

    if (limits.isMetalGpu) {
        bool hasMeshObjects = false;
        for (const auto& obj : snapshot.objects) {
            if (obj.primitive == rs::scene::PrimitiveType::Mesh && obj.meshIndex >= 0) {
                hasMeshObjects = true;
                break;
            }
        }

        if (!config.useBvh) {
            rs::core::logInfo("cli", limits.isPathTracer
                                         ? "Acceleration: BVH/HW-RT disabled via --no-bvh (Metal "
                                           "GPU linear scan)"
                                         : "Acceleration: BVH disabled via --no-bvh (Metal GPU "
                                           "linear scan)");
        } else if (limits.isPathTracer && hasMeshObjects) {
            rs::core::logInfo("cli",
                              "Acceleration: Metal GPU (Hardware RT TLAS/BLAS for triangle meshes "
                              "when supported, GPU SAH BVH for analytic primitives)");
        } else if (!snapshot.bvh.empty() && snapshot.objects.size() >= 8u) {
            const auto& bs = snapshot.bvh.stats();
            std::ostringstream bvhMsg;
            bvhMsg << std::fixed << std::setprecision(2) << "Acceleration: Metal GPU SAH BVH ("
                   << bs.primitiveCount << " primitives, " << bs.nodeCount << " nodes, "
                   << bs.leafCount << " leaves, depth=" << bs.maxDepth << ") built in "
                   << std::setprecision(3) << bs.buildTimeMs << " ms";
            rs::core::logInfo("cli", bvhMsg.str());
        } else {
            rs::core::logInfo("cli", "Acceleration: small scene (" +
                                         std::to_string(snapshot.objects.size()) +
                                         " objects), using Metal GPU linear AABB scan");
        }
    } else {
        if (config.useBvh && !snapshot.bvh4.empty() && snapshot.objects.size() >= 8u) {
            const auto& bs = snapshot.bvh4.stats();
            std::ostringstream bvhMsg;
            bvhMsg << std::fixed << std::setprecision(2)
                   << "Acceleration: CPU 4-wide SIMD SAH BVH4 (" << bs.primitiveCount
                   << " primitives, " << bs.nodeCount << " wide nodes, " << bs.leafCount
                   << " leaves, depth=" << bs.maxDepth << ") built in " << std::setprecision(3)
                   << bs.buildTimeMs << " ms";
            rs::core::logInfo("cli", bvhMsg.str());
        } else if (!config.useBvh) {
            rs::core::logInfo("cli",
                              "Acceleration: BVH disabled via --no-bvh (CPU 4-wide SIMD linear "
                              "scan)");
        } else {
            rs::core::logInfo("cli", "Acceleration: small scene (" +
                                         std::to_string(snapshot.objects.size()) +
                                         " objects), using CPU 4-wide SIMD SoA AABB scan");
        }
    }
}

int runCli(const std::vector<std::string>& args) {
    JsonLogGuard jsonLogGuard{};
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

        if (opts.logLevel.has_value()) {
            rs::core::setMinLogLevel(*opts.logLevel);
        }
        if (opts.logJsonPath.has_value()) {
            const std::filesystem::path& logPath = *opts.logJsonPath;
            std::error_code dirEc;
            if (std::filesystem::is_directory(logPath, dirEc)) {
                rs::core::logError("cli", "Option --log-json points to a directory: '" +
                                              rs::io::pathToUtf8Safe(logPath) + "'");
                return 1;
            }
            auto checkLogCollision = [&](const std::filesystem::path& other,
                                         std::string_view label) -> bool {
                if (!other.empty() && pathsReferToSameFile(logPath, other)) {
                    rs::core::logError("cli", "Refusing to open --log-json path '" +
                                                  rs::io::pathToUtf8Safe(logPath) +
                                                  "' because it aliases " + std::string(label) +
                                                  " '" + rs::io::pathToUtf8Safe(other) + "'");
                    return true;
                }
                return false;
            };
            if ((opts.luaScriptPath.has_value() &&
                 checkLogCollision(*opts.luaScriptPath, "Lua script")) ||
                (opts.scenePath.has_value() && checkLogCollision(*opts.scenePath, "input scene")) ||
                (opts.hdriPath.has_value() && checkLogCollision(*opts.hdriPath, "HDRI file")) ||
                (!opts.luaScriptPath.has_value() && !opts.luaEvalCode.has_value() &&
                 checkLogCollision(opts.outputPath, "output PNG"))) {
                return 1;
            }
            for (const auto& imp : opts.importPaths) {
                if (checkLogCollision(imp, "imported model")) {
                    return 1;
                }
            }
            if (!rs::core::setJsonLogFile(logPath)) {
                rs::core::logError("cli", "Failed to open JSON log file for writing: '" +
                                              rs::io::pathToUtf8Safe(logPath) + "'");
                return 1;
            }
        }

        if (opts.luaScriptPath.has_value() || opts.luaEvalCode.has_value()) {
            rs::core::setLogCaptureEnabled(true);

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
                rs::core::logInfo("cli", "Loaded scene '" +
                                             rs::io::pathToUtf8Safe(*opts.scenePath) + "' (" +
                                             std::to_string(scene.objects().size()) + " objects, " +
                                             std::to_string(scene.lights().size()) + " lights)");
            } else if (!opts.importPaths.empty()) {
                scene = buildStudioImportScene(opts.importPaths.size());
            } else {
                scene = rs::scene::Scene::createDefaultScene();
            }

            for (const auto& importPath : opts.importPaths) {
                rs::io::MeshImportOptions importOpts{};
                importOpts.normalizeScale = true;
                importOpts.targetMaxExtent = kImportTargetExtent;
                importOpts.placeOnGroundPlane = true;
                importOpts.centerXZ = true;
                auto importRes = rs::io::importModelIntoScene(importPath, scene, importOpts);
                if (!importRes) {
                    rs::core::logError("cli", importRes.error());
                    return 1;
                }
            }

            if (opts.hdriPath.has_value()) {
                auto envRes = rs::io::loadEnvironmentMapFromFile(*opts.hdriPath);
                if (!envRes) {
                    rs::core::logError("cli", envRes.error());
                    return 1;
                }
                const auto envTexId = scene.addTexture(std::move(envRes).value());
                scene.renderSettings().environmentTextureId = envTexId;
            }

            rs::script::LuaEngine lua(scene);
            const auto luaRes = opts.luaScriptPath.has_value()
                                    ? lua.runFile(*opts.luaScriptPath)
                                    : lua.runString(*opts.luaEvalCode, "=(cli-eval)");
            if (!luaRes) {
                rs::core::logError("lua", luaRes.error());
                return 1;
            }
            return 0;
        }

        // Fail fast BEFORE loading heavy assets or running a multi-minute render:
        // 1. Validate output destination (directory, parent directory, input-file collisions).
        if (auto outRes = validateOutputPath(opts); !outRes) {
            rs::core::logError("cli", outRes.error());
            return 1;
        }

        // 2. Declare framebuffer BEFORE engine so C++ reverse destruction guarantees worker threads
        //    always join before framebuffer memory is released even on exception unwinding.
        //    Validate & instantiate the requested engine before loading scenes/models/HDRIs.
        rs::scene::Framebuffer framebuffer;

        auto engineRes = rs::render::createRenderEngine(opts.engineId);
        if (!engineRes) {
            rs::core::logError("cli", engineRes.error());
            return 1;
        }
        auto engine = std::move(engineRes).value();
        const std::string_view engineId(engine->id());
        const EngineLimits limits = resolveEngineLimits(engineId);

        warnIncompatibleEngineOptions(opts, engineId, limits);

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
            rs::core::logInfo("cli", "Loaded scene '" + rs::io::pathToUtf8Safe(*opts.scenePath) +
                                         "' (" + std::to_string(scene.objects().size()) +
                                         " objects, " + std::to_string(scene.lights().size()) +
                                         " lights)");
        } else if (!opts.importPaths.empty()) {
            scene = buildStudioImportScene(opts.importPaths.size());
            rs::core::logInfo("cli", "Created clean studio scene for imported model(s)");
        } else {
            scene = rs::scene::Scene::createDefaultScene();
            rs::core::logInfo("cli", "Using built-in default starter scene (" +
                                         std::to_string(scene.objects().size()) + " objects, " +
                                         std::to_string(scene.lights().size()) + " lights)");
        }

        const size_t totalImports = opts.importPaths.size();
        const size_t importGridCols =
            (totalImports > 1u)
                ? static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(totalImports))))
                : 1u;
        const size_t importGridRows =
            (totalImports > 1u) ? ((totalImports + importGridCols - 1u) / importGridCols) : 1u;

        for (size_t importIdx = 0; importIdx < totalImports; ++importIdx) {
            const std::filesystem::path& importPath = opts.importPaths[importIdx];
            rs::io::MeshImportOptions importOpts{};
            importOpts.normalizeScale = true;
            importOpts.targetMaxExtent = kImportTargetExtent;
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

            // Preserve single --import centered placement; distribute multiple --import models
            // across a centered non-overlapping XZ grid instead of stacking them at (0, 0, 0).
            if (totalImports > 1u && !summary.addedObjects.empty()) {
                const size_t row = importIdx / importGridCols;
                const size_t col = importIdx % importGridCols;
                const size_t colsInRow =
                    std::min(importGridCols, totalImports - row * importGridCols);
                const float offsetX =
                    (static_cast<float>(col) - 0.5f * static_cast<float>(colsInRow - 1u)) *
                    kMultiImportSpacing;
                const float offsetZ =
                    (static_cast<float>(row) - 0.5f * static_cast<float>(importGridRows - 1u)) *
                    kMultiImportSpacing;
                for (const rs::core::ObjectId objId : summary.addedObjects) {
                    if (auto* obj = scene.findObject(objId)) {
                        obj->transform.position.x += offsetX;
                        obj->transform.position.z += offsetZ;
                    }
                }
            }

            rs::core::logInfo("cli",
                              "Imported model '" + rs::io::pathToUtf8Safe(importPath) + "' (" +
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
            rs::core::logInfo("cli", "Loaded environment map '" +
                                         rs::io::pathToUtf8Safe(*opts.hdriPath) + "' (" +
                                         std::to_string(envW) + "x" + std::to_string(envH) +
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
            rs::render::RenderConfig::fromSceneSettings(scene.renderSettings(), opts.engineId);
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
        if (opts.enableSoftShadows.has_value()) {
            config.enableSoftShadows = *opts.enableSoftShadows;
        }
        if (opts.enableGlossyReflRefr.has_value()) {
            config.enableGlossyReflRefr = *opts.enableGlossyReflRefr;
        }
        if (opts.enableAmbientOcclusion) {
            config.enableAmbientOcclusion = true;
        }
        if (opts.aoRadius.has_value()) {
            const float clamped = std::clamp(*opts.aoRadius, 0.05f, 50.0f);
            if (!limits.isPathTracer && std::fabs(clamped - *opts.aoRadius) > 1e-5f) {
                std::ostringstream warn;
                warn << std::fixed << std::setprecision(2) << "Clamping --ao-radius from "
                     << *opts.aoRadius << " to " << clamped;
                rs::core::logWarn("cli", warn.str());
            }
            config.aoRadius = clamped;
        }
        if (opts.aoStrength.has_value()) {
            const float clamped = std::clamp(*opts.aoStrength, 0.0f, 1.0f);
            if (!limits.isPathTracer && std::fabs(clamped - *opts.aoStrength) > 1e-5f) {
                std::ostringstream warn;
                warn << std::fixed << std::setprecision(2) << "Clamping --ao-strength from "
                     << *opts.aoStrength << " to " << clamped;
                rs::core::logWarn("cli", warn.str());
            }
            config.aoStrength = clamped;
        }
        if (opts.aoSamples.has_value()) {
            const uint32_t clamped = std::clamp(*opts.aoSamples, 1u, 16u);
            if (!limits.isPathTracer && clamped != *opts.aoSamples) {
                rs::core::logWarn("cli", "Clamping --ao-samples from " +
                                             std::to_string(*opts.aoSamples) + " to " +
                                             std::to_string(clamped));
            }
            config.aoSamples = clamped;
        }
        if (opts.enableVolumetricFog) {
            config.enableVolumetricFog = true;
            if (!limits.isPathTracer) {
                config.enableFog = true;
            }
        }
        if (opts.fogAnisotropy.has_value()) {
            const float clamped = std::clamp(*opts.fogAnisotropy, -0.9f, 0.9f);
            if (!limits.isPathTracer && std::fabs(clamped - *opts.fogAnisotropy) > 1e-5f) {
                std::ostringstream warn;
                warn << std::fixed << std::setprecision(2) << "Clamping --fog-anisotropy from "
                     << *opts.fogAnisotropy << " to " << clamped;
                rs::core::logWarn("cli", warn.str());
            }
            config.fogAnisotropy = clamped;
        }
        if (opts.fogScatterStrength.has_value()) {
            const float clamped = std::clamp(*opts.fogScatterStrength, 0.0f, 10.0f);
            if (!limits.isPathTracer && std::fabs(clamped - *opts.fogScatterStrength) > 1e-5f) {
                std::ostringstream warn;
                warn << std::fixed << std::setprecision(2) << "Clamping --fog-scatter from "
                     << *opts.fogScatterStrength << " to " << clamped;
                rs::core::logWarn("cli", warn.str());
            }
            config.fogScatterStrength = clamped;
        }
        if (opts.fogSteps.has_value()) {
            const uint32_t clamped = std::clamp(*opts.fogSteps, 4u, 128u);
            if (!limits.isPathTracer && clamped != *opts.fogSteps) {
                rs::core::logWarn("cli", "Clamping --fog-steps from " +
                                             std::to_string(*opts.fogSteps) + " to " +
                                             std::to_string(clamped));
            }
            config.fogSteps = clamped;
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
        if (opts.denoiserBackend.has_value()) {
            config.denoiserBackend = *opts.denoiserBackend;
            config.enableDenoise = true;
        }
        if (opts.disableNee) {
            config.enableNextEventEstimation = false;
        }

        // Align resolution & PNG filtered byte limits directly with rs::io encoder limits
        // (supports full 16384x16384 without spurious rejection).
        const bool dimOutOfRange = config.width == 0u || config.height == 0u ||
                                   config.width > rs::io::kMaxImageDimension ||
                                   config.height > rs::io::kMaxImageDimension;
        const uint64_t stride64 =
            dimOutOfRange ? 0u : (static_cast<uint64_t>(config.width) * kPngRgbaChannels);
        const uint64_t filteredBytes =
            dimOutOfRange ? 0u : ((stride64 + 1u) * static_cast<uint64_t>(config.height));
        if (dimOutOfRange || filteredBytes > rs::io::kMaxPngFilteredBytes) {
            rs::core::logError("cli", "Render resolution must be in 1.." +
                                          std::to_string(rs::io::kMaxImageDimension) +
                                          " and within PNG encoder limits (got " +
                                          std::to_string(config.width) + "x" +
                                          std::to_string(config.height) + ")");
            return 1;
        }
        if (config.samplesPerPixel == 0u) {
            rs::core::logError("cli", "Samples per pixel (--spp) must be at least 1");
            return 1;
        }
        if (config.threadCount > kMaxThreads) {
            rs::core::logWarn("cli", "Scene thread count " + std::to_string(config.threadCount) +
                                         " exceeds safe limit " + std::to_string(kMaxThreads) +
                                         "; clamping to " + std::to_string(kMaxThreads));
            config.threadCount = kMaxThreads;
        }

        const EffectiveRenderParams eff = computeEffectiveParams(config, limits);
        if (eff.spp != config.samplesPerPixel) {
            rs::core::logWarn("cli", "Engine '" + std::string(engineId) +
                                         "' clamps samples per pixel from " +
                                         std::to_string(config.samplesPerPixel) + " to " +
                                         std::to_string(eff.spp));
            config.samplesPerPixel = eff.spp;
        }
        if (!limits.isPathTracer) {
            if (eff.maxDepth != config.maxDepth) {
                rs::core::logWarn("cli", "Engine '" + std::string(engineId) +
                                             "' clamps max ray depth from " +
                                             std::to_string(config.maxDepth) + " to " +
                                             std::to_string(eff.maxDepth));
                config.maxDepth = eff.maxDepth;
            }
            if (opts.adaptiveSampling.value_or(false) && !eff.adaptiveActive) {
                rs::core::logWarn("cli",
                                  "Option '--adaptive' requires --spp >= 2 (disabling adaptive "
                                  "sampling at " +
                                      std::to_string(eff.spp) + " spp)");
            }
            if (eff.adaptiveActive && opts.minAdaptiveSamples.has_value() &&
                eff.minAdaptiveSamples != config.minAdaptiveSamples) {
                rs::core::logWarn("cli", "Engine '" + std::string(engineId) +
                                             "' clamps --min-spp from " +
                                             std::to_string(config.minAdaptiveSamples) + " to " +
                                             std::to_string(eff.minAdaptiveSamples));
            }
            if (opts.filterRadius.has_value() &&
                std::fabs(eff.filterRadius - config.filterRadius) > 1e-4f) {
                std::ostringstream radWarn;
                radWarn << std::fixed << std::setprecision(2) << "Engine '" << engineId
                        << "' clamps --filter-radius from " << config.filterRadius << " to "
                        << eff.filterRadius;
                rs::core::logWarn("cli", radWarn.str());
            }
            config.adaptiveSampling = eff.adaptiveActive;
            config.minAdaptiveSamples = eff.minAdaptiveSamples;
            config.filterRadius = eff.filterRadius;
        } else {
            if (eff.bounces != config.pathTracerBounces) {
                rs::core::logWarn("cli", "Engine '" + std::string(engineId) +
                                             "' clamps path tracer bounces from " +
                                             std::to_string(config.pathTracerBounces) + " to " +
                                             std::to_string(eff.bounces));
                config.pathTracerBounces = eff.bounces;
            }
        }

        const auto snapshot = rs::render::SceneSnapshot::buildFromScene(scene);
        if (!snapshot) {
            rs::core::logError("cli", "Failed to build immutable scene snapshot");
            return 1;
        }

        logEngineAndAccelerationInfo(*engine, limits, *snapshot, config);

        {
            std::ostringstream startMsg;
            startMsg << "Rendering " << config.width << "x" << config.height << " @ "
                     << (eff.adaptiveActive ? "up to " : "") << eff.spp
                     << " spp (pattern=" << samplePatternName(config.samplePattern);
            if (!limits.isPathTracer) {
                startMsg << ", filter=" << reconstructionFilterName(config.reconstructionFilter)
                         << ", depth=" << eff.maxDepth;
                if (!config.enableSoftShadows) {
                    startMsg << ", soft-shadows=off";
                }
                if (config.enableGlossyReflRefr) {
                    startMsg << ", glossy=on";
                }
                if (config.enableAmbientOcclusion) {
                    startMsg << ", ao=on";
                }
                if (config.enableFog && config.enableVolumetricFog) {
                    startMsg << ", vol-fog=on";
                }
            } else {
                startMsg << ", bounces=" << eff.bounces;
                if (!config.enableNextEventEstimation) {
                    startMsg << ", nee=off";
                }
                if (config.enableDenoise) {
                    startMsg << ", denoise="
                             << rs::render::denoiserBackendToString(config.denoiserBackend);
                }
            }
            if (!limits.isMetalGpu) {
                startMsg << ", threads="
                         << (config.threadCount == 0u ? std::string("auto")
                                                      : std::to_string(config.threadCount));
            }
            startMsg << ", engine=" << engineId;
            if (config.enableDof) {
                startMsg << ", dof=on";
            }
            if (!limits.isPathTracer && config.showSampleHeatmap) {
                startMsg << ", heatmap=on";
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
                    << eff.spp << " spp";
            if (eff.adaptiveActive) {
                const float avgSpp = progress.pixelsCompleted > 0u ? progress.avgSamplesPerPixel()
                                                                   : static_cast<float>(eff.spp);
                summary << " (avg " << std::setprecision(1) << avgSpp << " spp)";
            }
            if (limits.isPathTracer) {
                summary << " [bounces=" << eff.bounces << "]";
            } else {
                summary << " [depth=" << eff.maxDepth << "]";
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

        rs::core::logInfo("cli", "Saved PNG to '" + rs::io::pathToUtf8Safe(opts.outputPath) + "'");
        return 0;
    } catch (const std::exception& ex) {
        try {
            rs::core::logError("cli", std::string("Unhandled error: ") + ex.what());
        } catch (...) {
            std::fputs("[ERROR] [cli] Unhandled error\n", stderr);
        }
        return 1;
    } catch (...) {
        try {
            rs::core::logError("cli", "Unhandled unknown error");
        } catch (...) {
            std::fputs("[ERROR] [cli] Unhandled unknown error\n", stderr);
        }
        return 1;
    }
}

} // namespace

#if defined(_WIN32)
int wmain(int argc, wchar_t** argv) {
    try {
        std::vector<std::string> args;
        if (argc > 0 && argv != nullptr) {
            args.reserve(static_cast<size_t>(argc));
            for (int i = 0; i < argc; ++i) {
                args.push_back(argv[i] != nullptr
                                   ? rs::io::pathToUtf8Safe(std::filesystem::path(argv[i]))
                                   : std::string{});
            }
        }
        return runCli(args);
    } catch (const std::exception& ex) {
        try {
            rs::core::logError("cli", std::string("Unhandled startup error: ") + ex.what());
        } catch (...) {
            std::fputs("[ERROR] [cli] Unhandled startup error\n", stderr);
        }
        return 1;
    } catch (...) {
        try {
            rs::core::logError("cli", "Unhandled unknown startup error");
        } catch (...) {
            std::fputs("[ERROR] [cli] Unhandled unknown startup error\n", stderr);
        }
        return 1;
    }
}
#else
int main(int argc, char** argv) {
    try {
        std::vector<std::string> args;
        if (argc > 0 && argv != nullptr) {
            args.reserve(static_cast<size_t>(argc));
            for (int i = 0; i < argc; ++i) {
                args.push_back(argv[i] != nullptr ? std::string(argv[i]) : std::string{});
            }
        }
        return runCli(args);
    } catch (const std::exception& ex) {
        try {
            rs::core::logError("cli", std::string("Unhandled startup error: ") + ex.what());
        } catch (...) {
            std::fputs("[ERROR] [cli] Unhandled startup error\n", stderr);
        }
        return 1;
    } catch (...) {
        try {
            rs::core::logError("cli", "Unhandled unknown startup error");
        } catch (...) {
            std::fputs("[ERROR] [cli] Unhandled unknown startup error\n", stderr);
        }
        return 1;
    }
}
#endif
