#include "render/registry.hpp"

#include "render/engines/pathtracer_cpu/pathtracer_cpu_engine.hpp"
#include "render/engines/whitted_cpu/whitted_cpu_engine.hpp"
#if defined(RS_HAS_METAL_ENGINE)
#include "render/engines/pathtracer_metal/pathtracer_metal_engine.hpp"
#include "render/engines/whitted_metal/whitted_metal_engine.hpp"
#endif

#include <cstddef>
#include <memory>
#include <string>

namespace rs::render {

namespace {

[[nodiscard]] char asciiToLower(char ch) noexcept {
    if (ch >= 'A' && ch <= 'Z') {
        return static_cast<char>(ch - 'A' + 'a');
    }
    return ch;
}

[[nodiscard]] bool equalsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (asciiToLower(lhs[i]) != asciiToLower(rhs[i])) {
            return false;
        }
    }
    return true;
}

} // namespace

std::vector<RenderEngineInfo> availableRenderEngines() {
    std::vector<RenderEngineInfo> engines;
    engines.push_back(RenderEngineInfo{"whitted_cpu", "Whitted (CPU)",
                                       "Blinn-Phong ray tracer on CPU (4-wide SIMD BVH4)"});
#if defined(RS_HAS_METAL_ENGINE)
    if (whitted_metal::WhittedMetalEngine::isAvailable()) {
        const std::string gpuName = whitted_metal::WhittedMetalEngine::deviceName();
        const std::string details =
            gpuName.empty() ? std::string{"Blinn-Phong ray tracer on Metal GPU"}
                            : ("Blinn-Phong ray tracer on " + gpuName + " (Metal Compute)");
        engines.push_back(RenderEngineInfo{"whitted_metal_gpu", "Whitted (Metal GPU)", details});
    }
#endif
    engines.push_back(
        RenderEngineInfo{"pathtracer_cpu", "Path Tracer (CPU)",
                         "Monte Carlo PBR path tracer on CPU (GGX, GI, soft shadows, SIMD BVH4)"});
#if defined(RS_HAS_METAL_ENGINE)
    if (pathtracer_metal::PathTracerMetalEngine::isAvailable()) {
        const std::string gpuName = pathtracer_metal::PathTracerMetalEngine::deviceName();
        const std::string details =
            gpuName.empty() ? std::string{"Monte Carlo PBR path tracer on Metal GPU"}
                            : ("Monte Carlo PBR path tracer on " + gpuName + " (Metal Compute)");
        engines.push_back(
            RenderEngineInfo{"pathtracer_metal_gpu", "Path Tracer (Metal GPU)", details});
    }
#endif
    return engines;
}

core::Result<std::unique_ptr<IRenderEngine>> createRenderEngine(std::string_view engineId) {
    try {
        if (equalsIgnoreCaseAscii(engineId, "whitted_cpu")) {
            return core::Result<std::unique_ptr<IRenderEngine>>::ok(
                std::make_unique<whitted::WhittedCpuEngine>());
        }
        if (equalsIgnoreCaseAscii(engineId, "pathtracer_cpu")) {
            return core::Result<std::unique_ptr<IRenderEngine>>::ok(
                std::make_unique<pathtracer::PathTracerCpuEngine>());
        }
#if defined(RS_HAS_METAL_ENGINE)
        if (equalsIgnoreCaseAscii(engineId, "whitted_metal_gpu")) {
            if (!whitted_metal::WhittedMetalEngine::isAvailable()) {
                return core::Result<std::unique_ptr<IRenderEngine>>::err(
                    "Metal GPU engine requested, but no Metal device is available on this system");
            }
            return core::Result<std::unique_ptr<IRenderEngine>>::ok(
                std::make_unique<whitted_metal::WhittedMetalEngine>());
        }
        if (equalsIgnoreCaseAscii(engineId, "pathtracer_metal_gpu")) {
            if (!pathtracer_metal::PathTracerMetalEngine::isAvailable()) {
                return core::Result<std::unique_ptr<IRenderEngine>>::err(
                    "Metal GPU path tracer requested, but no Metal device is available on this "
                    "system");
            }
            return core::Result<std::unique_ptr<IRenderEngine>>::ok(
                std::make_unique<pathtracer_metal::PathTracerMetalEngine>());
        }
#endif
        std::string availableList;
        const auto engines = availableRenderEngines();
        for (size_t i = 0; i < engines.size(); ++i) {
            if (i > 0) {
                availableList += ", ";
            }
            availableList += engines[i].id;
        }
        return core::Result<std::unique_ptr<IRenderEngine>>::err(
            "Unknown render engine '" + std::string{engineId} +
            "'. Available engines: " + availableList);
    } catch (const std::exception& ex) {
        return core::Result<std::unique_ptr<IRenderEngine>>::err(
            std::string("Failed to create render engine: ") + ex.what());
    } catch (...) {
        return core::Result<std::unique_ptr<IRenderEngine>>::err(
            "Unknown error creating render engine");
    }
}

} // namespace rs::render
