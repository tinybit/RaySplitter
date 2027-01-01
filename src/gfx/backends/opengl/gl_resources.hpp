#pragma once

#include "core/result.hpp"

#include <cstdint>
#include <glad/gl.h>
#include <string_view>

namespace rs::gfx::opengl {

/// Move-only RAII wrapper for OpenGL Buffer objects (VBO / EBO).
class GlBuffer {
public:
    GlBuffer() = default;
    ~GlBuffer();

    GlBuffer(const GlBuffer&) = delete;
    GlBuffer& operator=(const GlBuffer&) = delete;
    GlBuffer(GlBuffer&& other) noexcept;
    GlBuffer& operator=(GlBuffer&& other) noexcept;

    void create();
    void reset() noexcept;
    void abandon() noexcept { m_id = 0; }

    [[nodiscard]] GLuint id() const noexcept { return m_id; }
    [[nodiscard]] bool valid() const noexcept { return m_id != 0; }

private:
    GLuint m_id = 0;
};

/// Move-only RAII wrapper for OpenGL Vertex Array Objects (VAO).
class GlVertexArray {
public:
    GlVertexArray() = default;
    ~GlVertexArray();

    GlVertexArray(const GlVertexArray&) = delete;
    GlVertexArray& operator=(const GlVertexArray&) = delete;
    GlVertexArray(GlVertexArray&& other) noexcept;
    GlVertexArray& operator=(GlVertexArray&& other) noexcept;

    void create();
    void reset() noexcept;
    void abandon() noexcept { m_id = 0; }

    [[nodiscard]] GLuint id() const noexcept { return m_id; }
    [[nodiscard]] bool valid() const noexcept { return m_id != 0; }

private:
    GLuint m_id = 0;
};

/// Move-only RAII wrapper for OpenGL 2D Textures.
class GlTexture2D {
public:
    GlTexture2D() = default;
    ~GlTexture2D();

    GlTexture2D(const GlTexture2D&) = delete;
    GlTexture2D& operator=(const GlTexture2D&) = delete;
    GlTexture2D(GlTexture2D&& other) noexcept;
    GlTexture2D& operator=(GlTexture2D&& other) noexcept;

    void create();
    void reset() noexcept;
    void abandon() noexcept { m_id = 0; }

    [[nodiscard]] GLuint id() const noexcept { return m_id; }
    [[nodiscard]] bool valid() const noexcept { return m_id != 0; }

private:
    GLuint m_id = 0;
};

/// Move-only RAII wrapper for OpenGL Shader Programs.
class GlShaderProgram {
public:
    GlShaderProgram() = default;
    ~GlShaderProgram();

    GlShaderProgram(const GlShaderProgram&) = delete;
    GlShaderProgram& operator=(const GlShaderProgram&) = delete;
    GlShaderProgram(GlShaderProgram&& other) noexcept;
    GlShaderProgram& operator=(GlShaderProgram&& other) noexcept;

    [[nodiscard]] static core::Result<GlShaderProgram>
    compile(std::string_view vertexSource, std::string_view fragmentSource,
            std::string_view geometrySource = {});

    void reset() noexcept;
    void abandon() noexcept { m_id = 0; }

    [[nodiscard]] GLuint id() const noexcept { return m_id; }
    [[nodiscard]] bool valid() const noexcept { return m_id != 0; }

private:
    explicit GlShaderProgram(GLuint id) noexcept : m_id(id) {}
    GLuint m_id = 0;
};

/// RAII scope guard that isolates GL_TEXTURE0 binding and pixel unpack state
/// (GL_UNPACK_ALIGNMENT = 1, GL_UNPACK_ROW_LENGTH = `rowLength`) and restores all prior state on
/// exit.
class ScopedTextureUploadState {
public:
    explicit ScopedTextureUploadState(GLint rowLength = 0) noexcept;
    ~ScopedTextureUploadState();

    ScopedTextureUploadState(const ScopedTextureUploadState&) = delete;
    ScopedTextureUploadState& operator=(const ScopedTextureUploadState&) = delete;
    ScopedTextureUploadState(ScopedTextureUploadState&&) = delete;
    ScopedTextureUploadState& operator=(ScopedTextureUploadState&&) = delete;

private:
    GLint m_prevActiveTexture = GL_TEXTURE0;
    GLint m_prevTexture2D = 0;
    GLint m_prevUnpackAlignment = 4;
    GLint m_prevUnpackRowLength = 0;
};

/// Move-only RAII offscreen framebuffer (RGBA8 color texture + DEPTH24_STENCIL8 renderbuffer).
class GlOffscreenTarget {
public:
    GlOffscreenTarget() = default;
    ~GlOffscreenTarget();

    GlOffscreenTarget(const GlOffscreenTarget&) = delete;
    GlOffscreenTarget& operator=(const GlOffscreenTarget&) = delete;
    GlOffscreenTarget(GlOffscreenTarget&& other) noexcept;
    GlOffscreenTarget& operator=(GlOffscreenTarget&& other) noexcept;

    [[nodiscard]] core::Result<void> ensureSize(uint32_t pixelWidth, uint32_t pixelHeight);
    void reset() noexcept;
    void abandon() noexcept;

    [[nodiscard]] GLuint fboId() const noexcept { return m_fbo; }
    [[nodiscard]] GLuint colorTextureId() const noexcept { return m_colorTexture.id(); }
    [[nodiscard]] uint32_t width() const noexcept { return m_width; }
    [[nodiscard]] uint32_t height() const noexcept { return m_height; }

private:
    GLuint m_fbo = 0;
    GLuint m_depthRbo = 0;
    GlTexture2D m_colorTexture;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
};

/// Returns a human-readable string name for an OpenGL error enum.
[[nodiscard]] const char* glErrorToString(GLenum error) noexcept;

/// Drains pending OpenGL error flags prior to a guarded GPU allocation/upload.
void drainGlErrors() noexcept;

/// Consumes pending OpenGL errors and returns GL_NO_ERROR if none occurred, prioritizing
/// GL_OUT_OF_MEMORY when present.
[[nodiscard]] GLenum consumeGlError() noexcept;

/// Debug-only GL error check helper (no-op in Release builds).
void checkGlErrors(const char* file, int line) noexcept;

} // namespace rs::gfx::opengl

#ifndef NDEBUG
#define RS_GL_CHECK() ::rs::gfx::opengl::checkGlErrors(__FILE__, __LINE__)
#else
#define RS_GL_CHECK() ((void)0)
#endif
