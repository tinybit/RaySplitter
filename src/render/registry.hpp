#pragma once

#include "core/result.hpp"
#include "render/render_engine.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rs::render {

struct RenderEngineInfo {
    std::string id;
    std::string displayName;
    std::string details;
};

/// Lists all compiled ray-tracing engines available for selection in the UI and CLI.
[[nodiscard]] std::vector<RenderEngineInfo> availableRenderEngines();

/// Instantiates a concrete ray-tracing engine by ID (e.g. "whitted_cpu").
[[nodiscard]] core::Result<std::unique_ptr<IRenderEngine>>
createRenderEngine(std::string_view engineId);

} // namespace rs::render
