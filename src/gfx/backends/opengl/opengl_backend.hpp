#pragma once

#include "gfx/backends/opengl/gl_resources.hpp"
#include "gfx/backends/opengl/primitive_meshes.hpp"
#include "gfx/viewport_backend.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace rs::gfx::opengl {

struct LineVertex {
    glm::vec3 position;
    glm::vec3 color;
};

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
    };

    struct CachedGlTexture {
        GlTexture2D texture;
        const scene::Texture* sourcePtr = nullptr;
        std::weak_ptr<const scene::Texture> sourceWeak;
    };

    [[nodiscard]] const CachedGlMesh*
    getOrUploadMesh(const std::shared_ptr<const scene::TriangleMesh>& mesh);
    [[nodiscard]] const CachedGlTexture*
    getOrUploadTexture(const std::shared_ptr<const scene::Texture>& texture);
    void pruneMeshCache(const scene::Scene& scene);
    void pruneTextureCache(const scene::Scene& scene);

    void appendGridLines(std::vector<LineVertex>& lines, GridPlane plane,
                         const scene::Camera& camera) const;
    void appendLightGizmoLines(std::vector<LineVertex>& lines, const scene::Light& light,
                               bool selected) const;
    void appendCameraFrustumLines(std::vector<LineVertex>& lines, const scene::Camera& renderCamera,
                                  float aspect, bool selected) const;
    void appendSelectedObjectCageLines(std::vector<LineVertex>& lines, const scene::Scene& scene,
                                       const scene::SceneObject& obj, const scene::Material& mat,
                                       const scene::Camera& camera) const;
    void drawLines(const glm::mat4& viewProj, const std::vector<LineVertex>& lines);
    void drawThickLines(const glm::mat4& viewProj, const std::vector<LineVertex>& lines,
                        uint32_t viewportWidth, uint32_t viewportHeight, float lineWidthPx);

    SDL_Window* m_window = nullptr;
    SDL_GLContext m_glContext = nullptr;
    bool m_initialized = false;
    GLint m_maxTextureSize = 8192;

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
    std::vector<LineVertex> m_lineScratch;
    std::vector<LineVertex> m_cageLineScratch;
};

} // namespace rs::gfx::opengl
