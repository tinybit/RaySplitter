#include "render/registry.hpp"

#include "render/engines/whitted_cpu/whitted_cpu_engine.hpp"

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
    return {
        RenderEngineInfo{"whitted_cpu", "Whitted CPU (Blinn-Phong)"},
    };
}

core::Result<std::unique_ptr<IRenderEngine>> createRenderEngine(std::string_view engineId) {
    if (equalsIgnoreCaseAscii(engineId, "whitted_cpu")) {
        return core::Result<std::unique_ptr<IRenderEngine>>::ok(
            std::make_unique<whitted::WhittedCpuEngine>());
    }
    return core::Result<std::unique_ptr<IRenderEngine>>::err(
        "Unknown render engine '" + std::string{engineId} + "'. Available engines: whitted_cpu");
}

} // namespace rs::render
