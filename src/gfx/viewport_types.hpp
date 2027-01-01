#pragma once

#include "scene/camera.hpp"
#include "scene/picking.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <string_view>

namespace rs::gfx {

enum class BackendType {
    OpenGL,
    Metal,
    Vulkan,
};

[[nodiscard]] constexpr std::string_view backendTypeName(BackendType type) noexcept {
    switch (type) {
    case BackendType::OpenGL:
        return "OpenGL";
    case BackendType::Metal:
        return "Metal";
    case BackendType::Vulkan:
        return "Vulkan";
    }
    return "OpenGL";
}

/// Platform-preferred interactive viewport backend (native Apple Metal on macOS, OpenGL 4.1 Core
/// on Linux and Windows until Vulkan lands).
[[nodiscard]] constexpr BackendType defaultViewportBackend() noexcept {
#if defined(__APPLE__)
    return BackendType::Metal;
#else
    return BackendType::OpenGL;
#endif
}

enum class ShadingMode {
    Shaded,
    Wireframe,
    ShadedWireframe,
};

enum class GridPlane {
    XZ, // Top & Perspective views (ground plane y = 0)
    XY, // Front view (z = 0)
    YZ, // Right / Side view (x = 0)
};

struct ViewportRenderRequest {
    uint32_t viewportSlot = 0; // 0..3 for quad viewports
    uint32_t pixelWidth = 1;   // Physical pixel width (Retina / HiDPI aware)
    uint32_t pixelHeight = 1;  // Physical pixel height
    scene::Camera camera{};
    ShadingMode shadingMode = ShadingMode::Shaded;
    bool showGrid = true;
    GridPlane gridPlane = GridPlane::XZ;
    bool showRenderCameraFrustum = true;
    bool showLightGizmos = true;
    float renderCameraAspect = 16.0f / 9.0f;
    scene::Selection selection{};
    glm::vec3 clearColor{0.13f, 0.14f, 0.16f};
};

} // namespace rs::gfx
