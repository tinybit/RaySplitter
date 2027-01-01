#include "gfx/backends/opengl/gl_resources.hpp"

#include "core/log.hpp"

#include <algorithm>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

namespace rs::gfx::opengl {

namespace {

class GlShaderStage {
public:
    GlShaderStage() = default;
    explicit GlShaderStage(GLenum type) noexcept : m_id(glCreateShader(type)) {}
    ~GlShaderStage() { reset(); }

    GlShaderStage(const GlShaderStage&) = delete;
    GlShaderStage& operator=(const GlShaderStage&) = delete;

    GlShaderStage(GlShaderStage&& other) noexcept : m_id(std::exchange(other.m_id, 0)) {}
    GlShaderStage& operator=(GlShaderStage&& other) noexcept {
        if (this != &other) {
            reset();
            m_id = std::exchange(other.m_id, 0);
        }
        return *this;
    }

    void reset() noexcept {
        if (m_id != 0) {
            glDeleteShader(m_id);
            m_id = 0;
        }
    }

    [[nodiscard]] GLuint id() const noexcept { return m_id; }
    [[nodiscard]] bool valid() const noexcept { return m_id != 0; }

private:
    GLuint m_id = 0;
};

[[nodiscard]] core::Result<GlShaderStage> compileStage(GLenum stageType, std::string_view stageName,
                                                       std::string_view source) {
    GlShaderStage stage(stageType);
    if (!stage.valid()) {
        return core::Result<GlShaderStage>::err("Failed to allocate OpenGL shader object for " +
                                                std::string(stageName));
    }

    const char* srcPtr = source.data();
    const auto srcLength = static_cast<GLint>(source.size());
    glShaderSource(stage.id(), 1, &srcPtr, &srcLength);
    glCompileShader(stage.id());

    GLint compiled = GL_FALSE;
    glGetShaderiv(stage.id(), GL_COMPILE_STATUS, &compiled);
    if (compiled == GL_TRUE) {
        return core::Result<GlShaderStage>::ok(std::move(stage));
    }

    GLint logLength = 0;
    glGetShaderiv(stage.id(), GL_INFO_LOG_LENGTH, &logLength);
    std::string infoLog;
    if (logLength > 1) {
        infoLog.resize(static_cast<size_t>(logLength));
        GLsizei written = 0;
        glGetShaderInfoLog(stage.id(), logLength, &written, infoLog.data());
        infoLog.resize(static_cast<size_t>(std::max<GLsizei>(written, 0)));
    }

    return core::Result<GlShaderStage>::err(std::string(stageName) +
                                            " shader compilation failed: " + infoLog);
}

} // namespace

const char* glErrorToString(GLenum error) noexcept {
    switch (error) {
    case GL_INVALID_ENUM:
        return "GL_INVALID_ENUM";
    case GL_INVALID_VALUE:
        return "GL_INVALID_VALUE";
    case GL_INVALID_OPERATION:
        return "GL_INVALID_OPERATION";
    case GL_OUT_OF_MEMORY:
        return "GL_OUT_OF_MEMORY";
    case GL_INVALID_FRAMEBUFFER_OPERATION:
        return "GL_INVALID_FRAMEBUFFER_OPERATION";
    default:
        return "GL_UNKNOWN_ERROR";
    }
}

void drainGlErrors() noexcept {
    if (glad_glGetError == nullptr) {
        return;
    }
    for (int i = 0; i < 64; ++i) {
        if (glGetError() == GL_NO_ERROR) {
            break;
        }
    }
}

GLenum consumeGlError() noexcept {
    if (glad_glGetError == nullptr) {
        return GL_NO_ERROR;
    }
    GLenum result = GL_NO_ERROR;
    for (int i = 0; i < 64; ++i) {
        const GLenum err = glGetError();
        if (err == GL_NO_ERROR) {
            break;
        }
        if (err == GL_OUT_OF_MEMORY) {
            result = GL_OUT_OF_MEMORY;
        } else if (result == GL_NO_ERROR) {
            result = err;
        }
    }
    return result;
}

// -----------------------------------------------------------------------------
// GlBuffer
// -----------------------------------------------------------------------------

GlBuffer::~GlBuffer() {
    reset();
}

GlBuffer::GlBuffer(GlBuffer&& other) noexcept : m_id(std::exchange(other.m_id, 0)) {}

GlBuffer& GlBuffer::operator=(GlBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        m_id = std::exchange(other.m_id, 0);
    }
    return *this;
}

void GlBuffer::create() {
    reset();
    glGenBuffers(1, &m_id);
}

void GlBuffer::reset() noexcept {
    if (m_id != 0) {
        glDeleteBuffers(1, &m_id);
        m_id = 0;
    }
}

// -----------------------------------------------------------------------------
// GlVertexArray
// -----------------------------------------------------------------------------

GlVertexArray::~GlVertexArray() {
    reset();
}

GlVertexArray::GlVertexArray(GlVertexArray&& other) noexcept : m_id(std::exchange(other.m_id, 0)) {}

GlVertexArray& GlVertexArray::operator=(GlVertexArray&& other) noexcept {
    if (this != &other) {
        reset();
        m_id = std::exchange(other.m_id, 0);
    }
    return *this;
}

void GlVertexArray::create() {
    reset();
    glGenVertexArrays(1, &m_id);
}

void GlVertexArray::reset() noexcept {
    if (m_id != 0) {
        glDeleteVertexArrays(1, &m_id);
        m_id = 0;
    }
}

// -----------------------------------------------------------------------------
// GlTexture2D
// -----------------------------------------------------------------------------

GlTexture2D::~GlTexture2D() {
    reset();
}

GlTexture2D::GlTexture2D(GlTexture2D&& other) noexcept : m_id(std::exchange(other.m_id, 0)) {}

GlTexture2D& GlTexture2D::operator=(GlTexture2D&& other) noexcept {
    if (this != &other) {
        reset();
        m_id = std::exchange(other.m_id, 0);
    }
    return *this;
}

void GlTexture2D::create() {
    reset();
    glGenTextures(1, &m_id);
}

void GlTexture2D::reset() noexcept {
    if (m_id != 0) {
        glDeleteTextures(1, &m_id);
        m_id = 0;
    }
}

// -----------------------------------------------------------------------------
// GlShaderProgram
// -----------------------------------------------------------------------------

GlShaderProgram::~GlShaderProgram() {
    reset();
}

GlShaderProgram::GlShaderProgram(GlShaderProgram&& other) noexcept
    : m_id(std::exchange(other.m_id, 0)) {}

GlShaderProgram& GlShaderProgram::operator=(GlShaderProgram&& other) noexcept {
    if (this != &other) {
        reset();
        m_id = std::exchange(other.m_id, 0);
    }
    return *this;
}

core::Result<GlShaderProgram> GlShaderProgram::compile(std::string_view vertexSource,
                                                       std::string_view fragmentSource,
                                                       std::string_view geometrySource) {
    auto vertexStage = compileStage(GL_VERTEX_SHADER, "Vertex", vertexSource);
    if (vertexStage.isErr()) {
        return core::Result<GlShaderProgram>::err(vertexStage.error());
    }

    GlShaderStage geometryStage;
    const bool hasGeometry = !geometrySource.empty();
    if (hasGeometry) {
        auto geomRes = compileStage(GL_GEOMETRY_SHADER, "Geometry", geometrySource);
        if (geomRes.isErr()) {
            return core::Result<GlShaderProgram>::err(geomRes.error());
        }
        geometryStage = std::move(geomRes).value();
    }

    auto fragmentStage = compileStage(GL_FRAGMENT_SHADER, "Fragment", fragmentSource);
    if (fragmentStage.isErr()) {
        return core::Result<GlShaderProgram>::err(fragmentStage.error());
    }

    const GLuint programId = glCreateProgram();
    if (programId == 0) {
        return core::Result<GlShaderProgram>::err("Failed to allocate OpenGL shader program");
    }

    GlShaderProgram program(programId);
    glAttachShader(program.id(), vertexStage.value().id());
    if (hasGeometry) {
        glAttachShader(program.id(), geometryStage.id());
    }
    glAttachShader(program.id(), fragmentStage.value().id());
    glLinkProgram(program.id());
    glDetachShader(program.id(), vertexStage.value().id());
    if (hasGeometry) {
        glDetachShader(program.id(), geometryStage.id());
    }
    glDetachShader(program.id(), fragmentStage.value().id());

    GLint linked = GL_FALSE;
    glGetProgramiv(program.id(), GL_LINK_STATUS, &linked);
    if (linked == GL_TRUE) {
        RS_GL_CHECK();
        return core::Result<GlShaderProgram>::ok(std::move(program));
    }

    GLint logLength = 0;
    glGetProgramiv(program.id(), GL_INFO_LOG_LENGTH, &logLength);
    std::string infoLog;
    if (logLength > 1) {
        infoLog.resize(static_cast<size_t>(logLength));
        GLsizei written = 0;
        glGetProgramInfoLog(program.id(), logLength, &written, infoLog.data());
        infoLog.resize(static_cast<size_t>(std::max<GLsizei>(written, 0)));
    }

    return core::Result<GlShaderProgram>::err("Shader program link failed: " + infoLog);
}

void GlShaderProgram::reset() noexcept {
    if (m_id != 0) {
        glDeleteProgram(m_id);
        m_id = 0;
    }
}

// -----------------------------------------------------------------------------
// ScopedTextureUploadState
// -----------------------------------------------------------------------------

ScopedTextureUploadState::ScopedTextureUploadState(GLint rowLength) noexcept {
    glGetIntegerv(GL_ACTIVE_TEXTURE, &m_prevActiveTexture);
    glActiveTexture(GL_TEXTURE0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &m_prevTexture2D);
    glGetIntegerv(GL_UNPACK_ALIGNMENT, &m_prevUnpackAlignment);
    glGetIntegerv(GL_UNPACK_ROW_LENGTH, &m_prevUnpackRowLength);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, rowLength);
}

ScopedTextureUploadState::~ScopedTextureUploadState() {
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(m_prevTexture2D));
    glPixelStorei(GL_UNPACK_ROW_LENGTH, m_prevUnpackRowLength);
    glPixelStorei(GL_UNPACK_ALIGNMENT, m_prevUnpackAlignment);
    glActiveTexture(static_cast<GLenum>(m_prevActiveTexture));
}

// -----------------------------------------------------------------------------
// GlOffscreenTarget
// -----------------------------------------------------------------------------

GlOffscreenTarget::~GlOffscreenTarget() {
    reset();
}

GlOffscreenTarget::GlOffscreenTarget(GlOffscreenTarget&& other) noexcept
    : m_fbo(std::exchange(other.m_fbo, 0)), m_depthRbo(std::exchange(other.m_depthRbo, 0)),
      m_colorTexture(std::move(other.m_colorTexture)), m_width(std::exchange(other.m_width, 0)),
      m_height(std::exchange(other.m_height, 0)) {}

GlOffscreenTarget& GlOffscreenTarget::operator=(GlOffscreenTarget&& other) noexcept {
    if (this != &other) {
        reset();
        m_fbo = std::exchange(other.m_fbo, 0);
        m_depthRbo = std::exchange(other.m_depthRbo, 0);
        m_colorTexture = std::move(other.m_colorTexture);
        m_width = std::exchange(other.m_width, 0);
        m_height = std::exchange(other.m_height, 0);
    }
    return *this;
}

core::Result<void> GlOffscreenTarget::ensureSize(uint32_t pixelWidth, uint32_t pixelHeight) {
    pixelWidth = std::max<uint32_t>(pixelWidth, 1);
    pixelHeight = std::max<uint32_t>(pixelHeight, 1);

    if (pixelWidth > static_cast<uint32_t>(std::numeric_limits<GLsizei>::max()) ||
        pixelHeight > static_cast<uint32_t>(std::numeric_limits<GLsizei>::max())) {
        return core::Result<void>::err("Offscreen target dimensions exceed GLsizei limit");
    }

    if (m_fbo != 0 && m_depthRbo != 0 && m_colorTexture.valid() && m_width == pixelWidth &&
        m_height == pixelHeight) {
        return core::Result<void>::ok();
    }

    // Release prior attachments first so m_width/m_height remain 0 until reallocation and
    // framebuffer completeness both succeed (and resizing up does not spike 2x VRAM).
    reset();
    drainGlErrors();

    glGenFramebuffers(1, &m_fbo);
    m_colorTexture.create();
    glGenRenderbuffers(1, &m_depthRbo);
    if (m_fbo == 0 || !m_colorTexture.valid() || m_depthRbo == 0) {
        reset();
        return core::Result<void>::err("Failed to allocate OpenGL offscreen framebuffer objects");
    }

    {
        ScopedTextureUploadState uploadState(0);
        glBindTexture(GL_TEXTURE_2D, m_colorTexture.id());
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(pixelWidth),
                     static_cast<GLsizei>(pixelHeight), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    if (const GLenum texErr = consumeGlError(); texErr != GL_NO_ERROR) {
        reset();
        return core::Result<void>::err(std::string("Offscreen color texture allocation failed: ") +
                                       glErrorToString(texErr));
    }

    glBindRenderbuffer(GL_RENDERBUFFER, m_depthRbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, static_cast<GLsizei>(pixelWidth),
                          static_cast<GLsizei>(pixelHeight));
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    if (const GLenum rboErr = consumeGlError(); rboErr != GL_NO_ERROR) {
        reset();
        return core::Result<void>::err(
            std::string("Offscreen depth-stencil renderbuffer allocation failed: ") +
            glErrorToString(rboErr));
    }

    glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_colorTexture.id(),
                           0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER,
                              m_depthRbo);

    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    const GLenum fboErr = consumeGlError();
    if (status != GL_FRAMEBUFFER_COMPLETE || fboErr != GL_NO_ERROR) {
        reset();
        std::ostringstream oss;
        oss << "Offscreen framebuffer incomplete (status 0x" << std::hex << status << ", glError "
            << glErrorToString(fboErr) << ")";
        return core::Result<void>::err(oss.str());
    }

    m_width = pixelWidth;
    m_height = pixelHeight;
    RS_GL_CHECK();
    return core::Result<void>::ok();
}

void GlOffscreenTarget::reset() noexcept {
    if (m_fbo != 0) {
        glDeleteFramebuffers(1, &m_fbo);
        m_fbo = 0;
    }
    if (m_depthRbo != 0) {
        glDeleteRenderbuffers(1, &m_depthRbo);
        m_depthRbo = 0;
    }
    m_colorTexture.reset();
    m_width = 0;
    m_height = 0;
}

void GlOffscreenTarget::abandon() noexcept {
    m_fbo = 0;
    m_depthRbo = 0;
    m_colorTexture.abandon();
    m_width = 0;
    m_height = 0;
}

// -----------------------------------------------------------------------------
// Debug Error Checker
// -----------------------------------------------------------------------------

void checkGlErrors(const char* file, int line) noexcept {
    if (glad_glGetError == nullptr) {
        return;
    }

    // Cap iterations to guard against drivers that repeat errors when no context is current.
    for (int i = 0; i < 16; ++i) {
        const GLenum err = glGetError();
        if (err == GL_NO_ERROR) {
            break;
        }
        try {
            std::ostringstream oss;
            oss << glErrorToString(err) << " (0x" << std::hex << err << ") at "
                << (file != nullptr ? file : "<unknown>") << ":" << std::dec << line;
            core::logError("OpenGL", oss.str());
        } catch (...) {
            // Preserve noexcept guarantee even if logging fails under memory pressure.
        }
    }
}

} // namespace rs::gfx::opengl
