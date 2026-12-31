#include "render/registry.hpp"

#include "render/engines/whitted_cpu/whitted_cpu_engine.hpp"
#if defined(RS_HAS_METAL_ENGINE)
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
    return engines;
}

core::Result<std::unique_ptr<IRenderEngine>> createRenderEngine(std::string_view engineId) {
    if (equalsIgnoreCaseAscii(engineId, "whitted_cpu")) {
        return core::Result<std::unique_ptr<IRenderEngine>>::ok(
            std::make_unique<whitted::WhittedCpuEngine>());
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
    return core::Result<std::unique_ptr<IRenderEngine>>::err(
        "Unknown render engine '" + std::string{engineId} +
        "'. Available engines: whitted_cpu, whitted_metal_gpu");
#else
    return core::Result<std::unique_ptr<IRenderEngine>>::err(
        "Unknown render engine '" + std::string{engineId} + "'. Available engines: whitted_cpu");
#endif
}

} // namespace rs::render
