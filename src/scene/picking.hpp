#pragma once

#include "core/math.hpp"
#include "scene/scene.hpp"

#include <cstdint>

namespace rs::scene {

enum class SelectionKind {
    None,
    Object,
    Light,
    RenderCamera,
};

struct Selection {
    SelectionKind kind = SelectionKind::None;
    uint64_t id = 0; // ObjectId::value or LightId::value; unused for None / RenderCamera

    [[nodiscard]] bool isEmpty() const noexcept { return kind == SelectionKind::None; }
    [[nodiscard]] bool operator==(const Selection&) const noexcept = default;
};

struct PickResult {
    Selection selection{};
    float distance = 0.0f;
    glm::vec3 hitPoint{0.0f};
    glm::vec3 hitNormal{0.0f, 1.0f, 0.0f};

    [[nodiscard]] bool hit() const noexcept { return !selection.isEmpty(); }
};

struct PickOptions {
    bool includeLights = true;
    bool includeRenderCamera = true;
    float lightProxyRadius = 0.28f;
    float cameraProxyRadius = 0.35f;
};

/// Performs exact CPU ray picking across all visible objects, light proxies, and render camera
/// proxy. Works identically across all graphics backends and both orthographic and perspective
/// viewports.
[[nodiscard]] PickResult pickScene(const Scene& scene, const core::Ray& worldRay,
                                   const PickOptions& options = {}) noexcept;

} // namespace rs::scene
