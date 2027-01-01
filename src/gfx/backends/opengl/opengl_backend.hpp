#pragma once

#include "gfx/backends/opengl/gl_resources.hpp"
#include "gfx/backends/opengl/primitive_meshes.hpp"
#include "gfx/viewport_backend.hpp"
#include "gfx/viewport_draw_list.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace rs::gfx::opengl {

/// OpenGL 4.1 Core implementation of IViewportBackend (macOS, Windows, Linux).
class OpenGLBackend final : public IViewportBackend {
public:
    OpenGLBackend() = default;
    ~OpenGLBackend() override;

    OpenGLBackend(const OpenGLBackend&) = delete;
    OpenGLBackend& operator=(const OpenGLBackend&) = delete;

    [[nodiscard]] BackendType type() const noexcept override { return BackendType::OpenGL; }
    [[nodiscard]] const char* name() const noexcept override { return "OpenGL 4.1 Core"; }

    [[nodiscard]] SDL_WindowFlags requiredWindowFlags() const noexcept override;
    void configureWindowHints() const override;

    [[nodiscard]] core::Result<void> init(SDL_Window* window) override;
    void shutdown() override;

    void processEvent(const SDL_Event& event) override;
    void beginFrame() override;
    void endFrame() override;

    [[nodiscard]] ViewportTexture renderViewport(const scene::Scene& scene,
                                                 const ViewportRenderRequest& request) override;

    [[nodiscard]] ViewportTexture updateImageTexture(uint32_t imageSlot, uint32_t width,
                                                     uint32_t height,
                                                     std::span<const uint8_t> rgba8) override;

    [[nodiscard]] ViewportTexture
    updateImageTextureRegion(uint32_t imageSlot, uint32_t fullWidth, uint32_t fullHeight,
                             uint32_t dirtyX, uint32_t dirtyY, uint32_t dirtyW, uint32_t dirtyH,
                             std::span<const uint8_t> fullRgba8) override;

    void requestScreenshotCapture() override;
    void cancelScreenshotCapture() override;
    [[nodiscard]] bool consumeCapturedScreenshot(std::vector<uint8_t>& outRgba8, uint32_t& outWidth,
                                                 uint32_t& outHeight) override;

private:
    struct CpuImageSlot {
        GlTexture2D texture;
        uint32_t width = 0;
        uint32_t height = 0;
    };

    struct CachedGlMesh {
        GlVertexArray vao;
        GlBuffer vbo;
        GlBuffer ebo;
        GLsizei indexCount = 0;
        const scene::TriangleMesh* sourcePtr = nullptr;
        std::weak_ptr<const scene::TriangleMesh> sourceWeak;
        bool uploadFailed = false;
    };

    struct CachedGlTexture {
        GlTexture2D texture;
        const scene::Texture* sourcePtr = nullptr;
        std::weak_ptr<const scene::Texture> sourceWeak;
        bool isSrgb = false;
        bool uploadFailed = false;
    };

    [[nodiscard]] const CachedGlMesh*
    getOrUploadMesh(const std::shared_ptr<const scene::TriangleMesh>& mesh);
    [[nodiscard]] const CachedGlTexture*
    getOrUploadTexture(const std::shared_ptr<const scene::Texture>& texture);
    void pruneMeshCache(const scene::Scene& scene);
    void pruneTextureCache(const scene::Scene& scene);

    [[nodiscard]] bool uploadLineVertices(const std::vector<LineVertex>& lines,
                                          GLsizei& outVertexCount);
    void drawLines(const glm::mat4& viewProj, const std::vector<LineVertex>& lines);
    void drawThickLines(const glm::mat4& viewProj, const std::vector<LineVertex>& lines,
                        uint32_t viewportWidth, uint32_t viewportHeight, float lineWidthPx);
    void captureDefaultFramebuffer(int pixelWidth, int pixelHeight);

    SDL_Window* m_window = nullptr;
    SDL_GLContext m_glContext = nullptr;
    ImGuiContext* m_imguiContext = nullptr;
    bool m_initialized = false;
    bool m_ownsImGuiContext = false;
    bool m_imguiSdlInitialized = false;
    bool m_imguiGl3Initialized = false;
    bool m_platformHooksInstalled = false;
    bool m_vsyncActive = false;
    std::chrono::steady_clock::time_point m_lastFrameTime{};
    GLint m_maxTextureSize = 8192;
    GLint m_maxRenderbufferSize = 8192;

    GlShaderProgram m_meshShader;
    GlShaderProgram m_lineShader;
    GlShaderProgram m_thickLineShader;

    std::array<GlMesh, 5> m_primitiveMeshes; // Indexed by static_cast<size_t>(PrimitiveType)
    std::array<GlOffscreenTarget, 4> m_viewportTargets;

    GlVertexArray m_lineVao;
    GlBuffer m_lineVbo;
    size_t m_lineBufferCapacity = 0;

    std::unordered_map<uint32_t, CpuImageSlot> m_imageSlots;
    std::unordered_map<uint64_t, CachedGlMesh> m_meshCache;
    std::unordered_map<uint64_t, CachedGlTexture> m_textureCache;
    ViewportDrawList m_drawList;

    bool m_screenshotRequested = false;
    bool m_hasCapturedScreenshot = false;
    uint32_t m_capturedWidth = 0;
    uint32_t m_capturedHeight = 0;
    std::vector<uint8_t> m_capturedRgba8;
};

} // namespace rs::gfx::opengl
