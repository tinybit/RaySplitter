#pragma once

#include "core/result.hpp"
#include "scene/camera.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <imgui.h>
#include <memory>
#include <SDL3/SDL.h>
#include <span>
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

/// Opaque viewport image descriptor returned by IViewportBackend for ImGui::Image().
/// uv0/uv1 hide OpenGL bottom-left vs Metal/Vulkan top-left framebuffer origin differences.
struct ViewportTexture {
    ImTextureID textureId = 0;
    glm::vec2 uv0{0.0f, 0.0f};
    glm::vec2 uv1{1.0f, 1.0f};

    [[nodiscard]] bool valid() const noexcept { return textureId != 0; }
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

/// Pluggable interactive viewport & display backend boundary (Render-Delegate seam).
/// Owns GPU context creation, ImGui renderer integration, offscreen 3D viewports, and RGBA texture
/// display.
class IViewportBackend {
public:
    virtual ~IViewportBackend() = default;

    [[nodiscard]] virtual BackendType type() const noexcept = 0;
    [[nodiscard]] virtual const char* name() const noexcept = 0;

    /// SDL window flags required before SDL_CreateWindow (e.g., SDL_WINDOW_OPENGL / METAL /
    /// VULKAN).
    [[nodiscard]] virtual SDL_WindowFlags requiredWindowFlags() const noexcept = 0;

    /// Optional pre-window-creation hints (e.g., SDL_GL_SetAttribute for OpenGL 4.1 Core).
    virtual void configureWindowHints() const {}

    [[nodiscard]] virtual core::Result<void> init(SDL_Window* window) = 0;
    virtual void shutdown() = 0;

    virtual void processEvent(const SDL_Event& event) = 0;
    virtual void beginFrame() = 0;

    /// Finalizes Dear ImGui draw data, renders it to the main swapchain, and presents the frame.
    virtual void endFrame() = 0;

    /// Renders a single editor viewport into an offscreen target and returns its ImGui texture
    /// handle.
    [[nodiscard]] virtual ViewportTexture renderViewport(const scene::Scene& scene,
                                                         const ViewportRenderRequest& request) = 0;

    /// Uploads a CPU RGBA8 image buffer into a GPU texture slot (for Epic 2+ live ray-traced
    /// output).
    [[nodiscard]] virtual ViewportTexture updateImageTexture(uint32_t imageSlot, uint32_t width,
                                                             uint32_t height,
                                                             std::span<const uint8_t> rgba8) = 0;

    /// Uploads only a dirty sub-rectangle of an existing full-frame RGBA8 buffer into the GPU
    /// texture slot (falls back to full upload if the slot size changed or downsampling is needed).
    [[nodiscard]] virtual ViewportTexture
    updateImageTextureRegion(uint32_t imageSlot, uint32_t fullWidth, uint32_t fullHeight,
                             uint32_t dirtyX, uint32_t dirtyY, uint32_t dirtyW, uint32_t dirtyH,
                             std::span<const uint8_t> fullRgba8) {
        (void)dirtyX;
        (void)dirtyY;
        (void)dirtyW;
        (void)dirtyH;
        return updateImageTexture(imageSlot, fullWidth, fullHeight, fullRgba8);
    }
};

/// Factory creating a concrete viewport backend (returns error if backend is not
/// compiled/supported).
[[nodiscard]] core::Result<std::unique_ptr<IViewportBackend>>
createViewportBackend(BackendType type);

} // namespace rs::gfx
