#include "gfx/backends/opengl/opengl_backend.hpp"

#include "core/log.hpp"
#include "gfx/backends/opengl/gl_live_resize.hpp"
#include "gfx/image_utils.hpp"
#include "gfx/imgui_setup.hpp"
#include "gfx/primitive_geometry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <glad/gl.h>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <imgui_impl_opengl3.h>
#include <imgui_impl_sdl3.h>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rs::gfx::opengl {

namespace {

static_assert(kMaxPreviewLights == 8, "OpenGL mesh shader assumes 8 preview lights");

constexpr size_t kInitialLineBufferCapacity = 4096;
constexpr size_t kCachePruneSlack = 16;

struct TexturedMeshVertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 uv;
};

[[nodiscard]] bool computeRgba8ByteSize(uint32_t width, uint32_t height,
                                        size_t& outBytes) noexcept {
    if (width == 0u || height == 0u) {
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixels > std::numeric_limits<uint64_t>::max() / 4u) {
        return false;
    }
    const uint64_t bytes = pixels * 4u;
    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
        if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return false;
        }
    }
    outBytes = static_cast<size_t>(bytes);
    return true;
}

/// Instructs imgui_impl_opengl3 to unbind its internal GL_LINEAR sampler object on unit 0 so each
/// texture uses its own glTexParameteri filter (preserving GL_LINEAR on font/FBO textures while
/// letting mipmapped CPU image slots sample trilinearly with GL_LINEAR_MIPMAP_LINEAR).
void enablePerTextureSampling(ImDrawData* drawData) {
    if (drawData == nullptr || !drawData->Valid || drawData->CmdLists.empty()) {
        return;
    }
    const ImGuiPlatformIO& platformIo = ImGui::GetPlatformIO();
    if (platformIo.DrawCallback_SetSamplerFromTex == nullptr) {
        return;
    }
    ImDrawList* firstList = drawData->CmdLists[0];
    if (firstList == nullptr) {
        return;
    }
    if (!firstList->CmdBuffer.empty() &&
        firstList->CmdBuffer[0].UserCallback == platformIo.DrawCallback_SetSamplerFromTex) {
        return;
    }
    ImDrawCmd samplerCmd{};
    samplerCmd.UserCallback = platformIo.DrawCallback_SetSamplerFromTex;
    firstList->CmdBuffer.push_front(samplerCmd);
}

using PlatformCreateWindowFn = void (*)(ImGuiViewport*);
using PlatformRenderWindowFn = void (*)(ImGuiViewport*, void*);

PlatformCreateWindowFn sOrigPlatformCreateWindow = nullptr;
PlatformRenderWindowFn sOrigPlatformRenderWindow = nullptr;

void wrappedPlatformCreateWindow(ImGuiViewport* viewport) {
    if (sOrigPlatformCreateWindow != nullptr &&
        sOrigPlatformCreateWindow != wrappedPlatformCreateWindow) {
        sOrigPlatformCreateWindow(viewport);
    }
    if (viewport != nullptr && viewport->PlatformHandle != nullptr) {
        const auto windowId =
            static_cast<SDL_WindowID>(reinterpret_cast<intptr_t>(viewport->PlatformHandle));
        if (SDL_Window* sdlWindow = SDL_GetWindowFromID(windowId)) {
            configureWindowForLiveResize(sdlWindow);
        }
    }
}

void wrappedPlatformRenderWindow(ImGuiViewport* viewport, void* renderArg) {
    if (sOrigPlatformRenderWindow != nullptr &&
        sOrigPlatformRenderWindow != wrappedPlatformRenderWindow) {
        sOrigPlatformRenderWindow(viewport, renderArg);
    }
    flushCurrentGlContextUpdate();
}

constexpr std::string_view kMeshVertexShader = R"GLSL(
#version 410 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexCoord;

uniform mat4 uModel;
uniform mat4 uViewProj;
uniform mat3 uNormalMatrix;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec2 vTexCoord;

vec3 safeNormalize(vec3 v, vec3 fallback) {
    if (any(isnan(v)) || any(isinf(v))) {
        return fallback;
    }
    vec3 av = abs(v);
    float maxComp = max(av.x, max(av.y, av.z));
    if (!(maxComp > 1e-30)) {
        return fallback;
    }
    vec3 scaled = v / maxComp;
    float len = length(scaled);
    return (len > 0.0) ? (scaled / len) : fallback;
}

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vec3 worldNormal = uNormalMatrix * aNormal;
    vWorldNormal = safeNormalize(worldNormal, vec3(0.0, 1.0, 0.0));
    vTexCoord = aTexCoord;
    gl_Position = uViewProj * worldPos;
}
)GLSL";

constexpr std::string_view kMeshFragmentShader = R"GLSL(
#version 410 core

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec2 vTexCoord;

uniform vec3 uCameraPos;
uniform vec3 uCameraForward;
uniform int uIsOrtho;

uniform vec3 uAlbedo;
uniform sampler2D uAlbedoTex;
uniform int uHasAlbedoTex;
uniform int uAlbedoTexIsSrgb;
uniform vec3 uSpecular;
uniform float uShininess;
uniform vec3 uEmission;
uniform int uSelected;
uniform int uWireframeOverlay;
uniform vec3 uWireframeColor;
uniform int uAlphaMode;
uniform float uAlphaCutoff;
uniform float uOpacity;

uniform int uLightCount;
uniform int uLightType[8];
uniform vec3 uLightPosDir[8];
uniform vec3 uLightColorIntensity[8];

out vec4 FragColor;

vec3 safeNormalize(vec3 v, vec3 fallback) {
    if (any(isnan(v)) || any(isinf(v))) {
        return fallback;
    }
    vec3 av = abs(v);
    float maxComp = max(av.x, max(av.y, av.z));
    if (!(maxComp > 1e-30)) {
        return fallback;
    }
    vec3 scaled = v / maxComp;
    float len = length(scaled);
    return (len > 0.0) ? (scaled / len) : fallback;
}

vec3 srgbToLinear(vec3 c) {
    vec3 clamped = max(c, vec3(0.0));
    vec3 lo = clamped / 12.92;
    vec3 hi = pow((clamped + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), clamped));
}

vec3 acesFilmic(vec3 x) {
    vec3 safe = min(max(x, vec3(0.0)), vec3(1e6));
    vec3 num = safe * (2.51 * safe + 0.03);
    vec3 den = safe * (2.43 * safe + 0.59) + 0.14;
    return clamp(num / den, vec3(0.0), vec3(1.0));
}

vec3 linearToSrgb(vec3 c) {
    vec3 clamped = clamp(c, 0.0, 1.0);
    vec3 lo = clamped * 12.92;
    vec3 hi = 1.055 * pow(max(clamped, vec3(0.0031308)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), clamped));
}

void main() {
    if (uWireframeOverlay != 0) {
        FragColor = vec4(uWireframeColor, 1.0);
        return;
    }

    vec3 baseAlbedo = uAlbedo;
    float texAlpha = 1.0;
    if (uHasAlbedoTex != 0) {
        vec4 texSample = texture(uAlbedoTex, vTexCoord);
        // sRGB textures uploaded with GL_SRGB8_ALPHA8 are hardware-decoded to linear RGB
        // before filtering/mipmapping; uAlbedoTexIsSrgb stays 0 unless a linear fallback is used.
        vec3 texRgb = (uAlbedoTexIsSrgb != 0) ? srgbToLinear(texSample.rgb) : texSample.rgb;
        baseAlbedo *= texRgb;
        texAlpha = texSample.a;
    }

    float effAlpha = clamp(uOpacity * texAlpha, 0.0, 1.0);
    if (uAlphaMode == 1 && effAlpha < uAlphaCutoff) {
        discard;
    }

    vec3 N = safeNormalize(vWorldNormal, vec3(0.0, 1.0, 0.0));
    if (!gl_FrontFacing) {
        N = -N;
    }

    vec3 V = (uIsOrtho != 0)
        ? safeNormalize(-uCameraForward, vec3(0.0, 0.0, 1.0))
        : safeNormalize(uCameraPos - vWorldPos, vec3(0.0, 0.0, 1.0));

    // Hemisphere sky-tinted ambient + subtle camera headlight keeps geometry legible even with
    // zero lights, while matching the physical photometric scale (1/d^2, 1/pi, ACES) of Whitted
    // and Path Tracer renders.
    const float kInvPi = 1.0 / 3.14159265358979323846;
    float hemi = 0.5 * N.y + 0.5;
    vec3 ambient = baseAlbedo * mix(vec3(0.08, 0.10, 0.13), vec3(0.16, 0.21, 0.30), hemi);
    float headlightStrength = uLightCount > 0 ? 0.12 : 0.45;
    vec3 lit = ambient + baseAlbedo * (headlightStrength * max(dot(N, V), 0.0));

    int count = clamp(uLightCount, 0, 8);
    float specExp = clamp(uShininess, 2.0, 256.0);
    float specNorm = (specExp + 8.0) * (kInvPi * 0.125);
    for (int i = 0; i < count; ++i) {
        vec3 L;
        float atten = 1.0;
        if (uLightType[i] == 0) {
            vec3 toLight = uLightPosDir[i] - vWorldPos;
            float distSq = dot(toLight, toLight);
            if (!(distSq > 1e-10)) {
                continue;
            }
            float dist = sqrt(distSq);
            L = toLight / dist;
            // Physical inverse-square attenuation matching Whitted & Path Tracer.
            atten = 1.0 / max(distSq, 1e-4);
        } else {
            L = safeNormalize(-uLightPosDir[i], vec3(0.0, 1.0, 0.0));
        }

        float ndotl = max(dot(N, L), 0.0);
        if (ndotl > 0.0) {
            vec3 irradiance = uLightColorIntensity[i] * (atten * ndotl);
            vec3 diffuse = baseAlbedo * kInvPi;
            vec3 specular = vec3(0.0);
            vec3 hv = L + V;
            float hvMax = max(abs(hv.x), max(abs(hv.y), abs(hv.z)));
            if (hvMax > 1e-5) {
                vec3 H = safeNormalize(hv, N);
                float ndoth = max(dot(N, H), 0.0);
                if (ndoth > 0.0) {
                    float vDotH = clamp(dot(V, H), 0.0, 1.0);
                    float omv = 1.0 - vDotH;
                    float omv2 = omv * omv;
                    float omv5 = omv2 * omv2 * omv;
                    vec3 f0 = 0.04 * uSpecular;
                    vec3 fresnel = f0 + (vec3(1.0) - f0) * omv5;
                    specular = fresnel * (specNorm * pow(ndoth, specExp));
                }
            }
            lit += (diffuse + specular) * irradiance;
        }
    }

    lit += uEmission;

    vec3 displayLinear = acesFilmic(lit);
    if (uSelected != 0) {
        float oneMinusNdotV = max(1.0 - clamp(dot(N, V), 0.0, 1.0), 0.0);
        float fresnel = (oneMinusNdotV > 1e-6) ? pow(oneMinusNdotV, 2.5) : 0.0;
        vec3 selTint = vec3(1.0, 0.56, 0.14);
        displayLinear = mix(displayLinear, selTint, 0.16) + selTint * (0.55 * fresnel);
    }

    float outAlpha = (uAlphaMode == 2) ? effAlpha : 1.0;
    FragColor = vec4(linearToSrgb(displayLinear), outAlpha);
}
)GLSL";

constexpr std::string_view kLineVertexShader = R"GLSL(
#version 410 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

uniform mat4 uViewProj;

out vec3 vColor;

void main() {
    vColor = aColor;
    gl_Position = uViewProj * vec4(aPos, 1.0);
}
)GLSL";

constexpr std::string_view kLineFragmentShader = R"GLSL(
#version 410 core

in vec3 vColor;
out vec4 FragColor;

void main() {
    FragColor = vec4(vColor, 1.0);
}
)GLSL";

// Screen-space quad expansion geometry shader for true multi-pixel selection cage lines on
// OpenGL 4.1 Core (where macOS clamps glLineWidth strictly to 1.0).
constexpr std::string_view kThickLineGeomShader = R"GLSL(
#version 410 core

layout(lines) in;
layout(triangle_strip, max_vertices = 4) out;

in vec3 vColor[];
out vec3 gColor;

uniform vec2 uViewportSize;
uniform float uLineWidthPx;

void main() {
    vec4 p0 = gl_in[0].gl_Position;
    vec4 p1 = gl_in[1].gl_Position;

    if (any(isnan(p0)) || any(isnan(p1)) || any(isinf(p0)) || any(isinf(p1))) {
        return;
    }

    const float kEps = 1e-4;
    if (p0.w <= kEps && p1.w <= kEps) {
        return;
    }

    vec3 c0 = vColor[0];
    vec3 c1 = vColor[1];
    if (p0.w <= kEps) {
        // Halve numerator/denominator so extreme +-w never overflows float32, and clamp clipped w
        // to kEps to eliminate catastrophic cancellation / divide-by-zero.
        float num = 0.5 * kEps - 0.5 * p0.w;
        float den = 0.5 * p1.w - 0.5 * p0.w;
        if (!(den > 0.0)) {
            return;
        }
        float t = clamp(num / den, 0.0, 1.0);
        p0 = (1.0 - t) * p0 + t * p1;
        p0.w = max(p0.w, kEps);
        c0 = mix(c0, c1, t);
    } else if (p1.w <= kEps) {
        float num = 0.5 * kEps - 0.5 * p1.w;
        float den = 0.5 * p0.w - 0.5 * p1.w;
        if (!(den > 0.0)) {
            return;
        }
        float t = clamp(num / den, 0.0, 1.0);
        p1 = (1.0 - t) * p1 + t * p0;
        p1.w = max(p1.w, kEps);
        c1 = mix(c1, c0, t);
    }

    if (any(isnan(p0)) || any(isnan(p1)) || any(isinf(p0)) || any(isinf(p1))) {
        return;
    }

    vec2 ndc0 = p0.xy / p0.w;
    vec2 ndc1 = p1.xy / p1.w;
    if (any(isnan(ndc0)) || any(isnan(ndc1)) || any(isinf(ndc0)) || any(isinf(ndc1))) {
        return;
    }

    vec2 safeViewport = max(uViewportSize, vec2(1.0));
    vec2 screenDir = (ndc1 - ndc0) * safeViewport;
    float maxComp = max(abs(screenDir.x), abs(screenDir.y));
    if (!(maxComp > 1e-4) || isinf(maxComp)) {
        return;
    }
    vec2 scaledDir = screenDir / maxComp;
    float scaledLen = length(scaledDir);
    if (!(scaledLen > 0.0)) {
        return;
    }
    vec2 dirUnit = scaledDir / scaledLen;
    vec2 perpPx = vec2(-dirUnit.y, dirUnit.x);
    vec2 offsetNdc = (perpPx * uLineWidthPx) / safeViewport;

    // Assign gColor before EVERY EmitVertex() (GLSL outputs are undefined after EmitVertex()).
    gColor = c0;
    gl_Position = vec4(p0.xy + offsetNdc * p0.w, p0.z, p0.w);
    EmitVertex();

    gColor = c0;
    gl_Position = vec4(p0.xy - offsetNdc * p0.w, p0.z, p0.w);
    EmitVertex();

    gColor = c1;
    gl_Position = vec4(p1.xy + offsetNdc * p1.w, p1.z, p1.w);
    EmitVertex();

    gColor = c1;
    gl_Position = vec4(p1.xy - offsetNdc * p1.w, p1.z, p1.w);
    EmitVertex();

    EndPrimitive();
}
)GLSL";

constexpr std::string_view kThickLineFragmentShader = R"GLSL(
#version 410 core

in vec3 gColor;
out vec4 FragColor;

void main() {
    FragColor = vec4(gColor, 1.0);
}
)GLSL";

} // namespace

OpenGLBackend::~OpenGLBackend() {
    shutdown();
}

SDL_WindowFlags OpenGLBackend::requiredWindowFlags() const noexcept {
    return SDL_WINDOW_OPENGL;
}

void OpenGLBackend::configureWindowHints() const {
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 8);
}

core::Result<void> OpenGLBackend::init(SDL_Window* window) {
    if (window == nullptr) {
        return core::Result<void>::err("OpenGLBackend::init received null SDL_Window");
    }
    if (m_initialized) {
        shutdown();
    }

    m_window = window;
    m_glContext = SDL_GL_CreateContext(window);
    if (m_glContext == nullptr) {
        m_window = nullptr;
        return core::Result<void>::err(std::string("SDL_GL_CreateContext failed: ") +
                                       SDL_GetError());
    }

    if (!SDL_GL_MakeCurrent(window, m_glContext)) {
        const std::string err = std::string("SDL_GL_MakeCurrent failed: ") + SDL_GetError();
        SDL_GL_DestroyContext(m_glContext);
        m_glContext = nullptr;
        m_window = nullptr;
        return core::Result<void>::err(err);
    }

    m_vsyncActive = SDL_GL_SetSwapInterval(1);
    if (!m_vsyncActive) {
        core::logWarn("OpenGL", std::string("Could not enable VSync: ") + SDL_GetError());
    }

    const int glVersion = gladLoadGL(reinterpret_cast<GLADloadfunc>(SDL_GL_GetProcAddress));
    if (glVersion == 0) {
        shutdown();
        return core::Result<void>::err("Failed to load OpenGL 4.1 functions via gladLoadGL");
    }

    m_maxTextureSize = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &m_maxTextureSize);
    m_maxTextureSize = std::max<GLint>(m_maxTextureSize, 1024);

    m_maxRenderbufferSize = 0;
    glGetIntegerv(GL_MAX_RENDERBUFFER_SIZE, &m_maxRenderbufferSize);
    m_maxRenderbufferSize = std::max<GLint>(m_maxRenderbufferSize, 1024);

    const auto* rendererStr = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const auto* versionStr = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    core::logInfo("OpenGL",
                  std::string("Initialized ") +
                      (versionStr != nullptr ? versionStr : "OpenGL 4.1") + " on " +
                      (rendererStr != nullptr ? rendererStr : "unknown GPU") +
                      " (GL_MAX_TEXTURE_SIZE=" + std::to_string(m_maxTextureSize) +
                      ", GL_MAX_RENDERBUFFER_SIZE=" + std::to_string(m_maxRenderbufferSize) + ")");

    rs::gfx::initStudioImGuiContext(window);
    m_imguiContext = ImGui::GetCurrentContext();
    m_ownsImGuiContext = (m_imguiContext != nullptr);

    if (!ImGui_ImplSDL3_InitForOpenGL(window, m_glContext)) {
        shutdown();
        return core::Result<void>::err("ImGui_ImplSDL3_InitForOpenGL failed");
    }
    m_imguiSdlInitialized = true;

    configureWindowForLiveResize(m_window);
    if ((ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
        ImGuiPlatformIO& platformIo = ImGui::GetPlatformIO();
        if (platformIo.Platform_CreateWindow != wrappedPlatformCreateWindow) {
            sOrigPlatformCreateWindow = platformIo.Platform_CreateWindow;
            platformIo.Platform_CreateWindow = wrappedPlatformCreateWindow;
        }
        if (platformIo.Platform_RenderWindow != wrappedPlatformRenderWindow) {
            sOrigPlatformRenderWindow = platformIo.Platform_RenderWindow;
            platformIo.Platform_RenderWindow = wrappedPlatformRenderWindow;
        }
        m_platformHooksInstalled = true;
    }
    if (!ImGui_ImplOpenGL3_Init("#version 410 core")) {
        shutdown();
        return core::Result<void>::err("ImGui_ImplOpenGL3_Init failed");
    }
    m_imguiGl3Initialized = true;

    auto meshShader = GlShaderProgram::compile(kMeshVertexShader, kMeshFragmentShader);
    if (meshShader.isErr()) {
        const std::string err = meshShader.error();
        shutdown();
        return core::Result<void>::err(err);
    }
    m_meshShader = std::move(meshShader).value();

    auto lineShader = GlShaderProgram::compile(kLineVertexShader, kLineFragmentShader);
    if (lineShader.isErr()) {
        const std::string err = lineShader.error();
        shutdown();
        return core::Result<void>::err(err);
    }
    m_lineShader = std::move(lineShader).value();

    auto thickLineShader =
        GlShaderProgram::compile(kLineVertexShader, kThickLineFragmentShader, kThickLineGeomShader);
    if (thickLineShader.isErr()) {
        const std::string err = thickLineShader.error();
        shutdown();
        return core::Result<void>::err(err);
    }
    m_thickLineShader = std::move(thickLineShader).value();

    constexpr std::array<scene::PrimitiveType, 5> kPrimitives = {
        scene::PrimitiveType::Sphere, scene::PrimitiveType::Box,   scene::PrimitiveType::Cylinder,
        scene::PrimitiveType::Cone,   scene::PrimitiveType::Plane,
    };
    for (const scene::PrimitiveType primitive : kPrimitives) {
        const auto index = static_cast<size_t>(primitive);
        m_primitiveMeshes[index].upload(rs::gfx::generateUnitPrimitiveMesh(primitive));
        if (!m_primitiveMeshes[index].valid()) {
            shutdown();
            return core::Result<void>::err(
                "Failed to upload canonical unit primitive mesh to OpenGL");
        }
    }

    drainGlErrors();
    m_lineVao.create();
    m_lineVbo.create();
    if (!m_lineVao.valid() || !m_lineVbo.valid()) {
        shutdown();
        return core::Result<void>::err("Failed to create OpenGL dynamic line VAO/VBO");
    }
    m_lineBufferCapacity = kInitialLineBufferCapacity;

    glBindVertexArray(m_lineVao.id());
    glBindBuffer(GL_ARRAY_BUFFER, m_lineVbo.id());
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(m_lineBufferCapacity * sizeof(LineVertex)), nullptr,
                 GL_STREAM_DRAW);

    const auto lineStride = static_cast<GLsizei>(sizeof(LineVertex));
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, lineStride,
                          reinterpret_cast<const void*>(offsetof(LineVertex, position)));

    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, lineStride,
                          reinterpret_cast<const void*>(offsetof(LineVertex, color)));

    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    if (const GLenum lineErr = consumeGlError(); lineErr != GL_NO_ERROR) {
        shutdown();
        return core::Result<void>::err(
            std::string("Failed to initialize OpenGL dynamic line buffer: ") +
            glErrorToString(lineErr));
    }

    RS_GL_CHECK();
    m_lastFrameTime = std::chrono::steady_clock::now();
    m_initialized = true;
    return core::Result<void>::ok();
}

void OpenGLBackend::shutdown() {
    bool glContextCurrent = false;
    if (m_glContext != nullptr && m_window != nullptr) {
        glContextCurrent = SDL_GL_MakeCurrent(m_window, m_glContext);
        if (!glContextCurrent) {
            core::logWarn("OpenGL",
                          std::string("SDL_GL_MakeCurrent failed in shutdown: ") + SDL_GetError());
        }
    }

    // Release all OpenGL objects while the context is still current and alive; if re-activation
    // failed, abandon handles so destructors never invoke glDelete* without a valid context.
    if (glContextCurrent) {
        m_meshShader.reset();
        m_lineShader.reset();
        m_thickLineShader.reset();
        for (auto& mesh : m_primitiveMeshes) {
            mesh.reset();
        }
        m_meshCache.clear();
        m_textureCache.clear();
        for (auto& target : m_viewportTargets) {
            target.reset();
        }
        m_lineVao.reset();
        m_lineVbo.reset();
        m_imageSlots.clear();
    } else {
        m_meshShader.abandon();
        m_lineShader.abandon();
        m_thickLineShader.abandon();
        for (auto& mesh : m_primitiveMeshes) {
            mesh.abandon();
        }
        for (auto& [key, cached] : m_meshCache) {
            (void)key;
            cached.vao.abandon();
            cached.vbo.abandon();
            cached.ebo.abandon();
            cached.indexCount = 0;
        }
        m_meshCache.clear();
        for (auto& [key, cached] : m_textureCache) {
            (void)key;
            cached.texture.abandon();
        }
        m_textureCache.clear();
        for (auto& target : m_viewportTargets) {
            target.abandon();
        }
        m_lineVao.abandon();
        m_lineVbo.abandon();
        for (auto& [key, slot] : m_imageSlots) {
            (void)key;
            slot.texture.abandon();
        }
        m_imageSlots.clear();
    }
    m_lineBufferCapacity = 0;
    m_drawList.clear();

    // Only tear down Dear ImGui if this OpenGLBackend instance owns the context.
    if (m_ownsImGuiContext) {
        if (m_imguiContext != nullptr && ImGui::GetCurrentContext() == m_imguiContext) {
            ImGuiIO& io = ImGui::GetIO();
            if (m_platformHooksInstalled) {
                ImGuiPlatformIO& platformIo = ImGui::GetPlatformIO();
                if (platformIo.Platform_CreateWindow == wrappedPlatformCreateWindow) {
                    platformIo.Platform_CreateWindow = sOrigPlatformCreateWindow;
                }
                if (platformIo.Platform_RenderWindow == wrappedPlatformRenderWindow) {
                    platformIo.Platform_RenderWindow = sOrigPlatformRenderWindow;
                }
            }
            if ((io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
                ImGui::DestroyPlatformWindows();
                if (m_glContext != nullptr && m_window != nullptr) {
                    glContextCurrent = SDL_GL_MakeCurrent(m_window, m_glContext);
                    if (!glContextCurrent) {
                        core::logWarn("OpenGL",
                                      std::string("SDL_GL_MakeCurrent failed after destroying "
                                                  "platform windows: ") +
                                          SDL_GetError());
                    }
                }
            }
            if (m_imguiGl3Initialized && glContextCurrent &&
                io.BackendRendererUserData != nullptr) {
                ImGui_ImplOpenGL3_Shutdown();
            }
            if (m_imguiSdlInitialized && io.BackendPlatformUserData != nullptr) {
                ImGui_ImplSDL3_Shutdown();
            }
            ImGui::DestroyContext(m_imguiContext);
        }
        m_imguiContext = nullptr;
        m_ownsImGuiContext = false;
        m_imguiGl3Initialized = false;
        m_imguiSdlInitialized = false;
    }

    // Always clear static platform hook state installed by this backend even if the ImGui context
    // is already null.
    if (m_platformHooksInstalled) {
        sOrigPlatformCreateWindow = nullptr;
        sOrigPlatformRenderWindow = nullptr;
        m_platformHooksInstalled = false;
    }

    if (m_glContext != nullptr) {
        SDL_GL_DestroyContext(m_glContext);
        m_glContext = nullptr;
    }

    m_window = nullptr;
    m_vsyncActive = false;
    m_lastFrameTime = {};
    m_screenshotRequested = false;
    m_hasCapturedScreenshot = false;
    m_capturedWidth = 0;
    m_capturedHeight = 0;
    m_capturedRgba8.clear();
    m_initialized = false;
}

void OpenGLBackend::processEvent(const SDL_Event& event) {
    if (!m_initialized) {
        return;
    }
    ImGui_ImplSDL3_ProcessEvent(&event);
}

void OpenGLBackend::beginFrame() {
    if (!m_initialized) {
        return;
    }
    if (!SDL_GL_MakeCurrent(m_window, m_glContext)) {
        core::logWarn("OpenGL",
                      std::string("SDL_GL_MakeCurrent failed in beginFrame: ") + SDL_GetError());
    }
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
}

void OpenGLBackend::endFrame() {
    if (!m_initialized) {
        return;
    }

    try {
        ImGui::Render();

        int pixelWidth = 0;
        int pixelHeight = 0;
        SDL_GetWindowSizeInPixels(m_window, &pixelWidth, &pixelHeight);
        const bool mainVisible = pixelWidth > 0 && pixelHeight > 0 &&
                                 (SDL_GetWindowFlags(m_window) & SDL_WINDOW_MINIMIZED) == 0;

        bool mainContextCurrent = false;
        if (mainVisible) {
            mainContextCurrent = SDL_GL_MakeCurrent(m_window, m_glContext);
            if (!mainContextCurrent) {
                core::logWarn("OpenGL", std::string("SDL_GL_MakeCurrent failed in endFrame: ") +
                                            SDL_GetError());
            } else {
                flushCurrentGlContextUpdate();
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
                glDisable(GL_SCISSOR_TEST);
                glViewport(0, 0, pixelWidth, pixelHeight);
                glClearColor(0.09f, 0.10f, 0.12f, 1.0f);
                glClear(GL_COLOR_BUFFER_BIT);

                ImDrawData* mainDrawData = ImGui::GetDrawData();
                enablePerTextureSampling(mainDrawData);
                ImGui_ImplOpenGL3_RenderDrawData(mainDrawData);

                if (m_screenshotRequested) {
                    m_screenshotRequested = false;
                    captureDefaultFramebuffer(pixelWidth, pixelHeight);
                }
            }
        }

        // Render independent native OS platform windows (e.g., separate Render Output window).
        const ImGuiIO& io = ImGui::GetIO();
        if ((io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
            ImGui::UpdatePlatformWindows();

            // Flush all offscreen FBO writes and uploaded textures on the main GL context before
            // secondary shared contexts sample them (OpenGL 4.1 Core Appendix D.3.3).
            if (SDL_GL_MakeCurrent(m_window, m_glContext)) {
                glFlush();
            } else {
                core::logWarn(
                    "OpenGL",
                    std::string("SDL_GL_MakeCurrent failed before platform window render: ") +
                        SDL_GetError());
            }

            ImGuiPlatformIO& platformIo = ImGui::GetPlatformIO();
            for (int i = 1; i < platformIo.Viewports.Size; ++i) {
                ImGuiViewport* vp = platformIo.Viewports[i];
                if (vp != nullptr && (vp->Flags & ImGuiViewportFlags_IsMinimized) == 0) {
                    enablePerTextureSampling(vp->DrawData);
                }
            }

            ImGui::RenderPlatformWindowsDefault();

            // Explicitly restore the main context rather than relying on fragile
            // SDL_GL_GetCurrentWindow/Context backups.
            mainContextCurrent = SDL_GL_MakeCurrent(m_window, m_glContext);
            if (!mainContextCurrent) {
                core::logWarn("OpenGL",
                              std::string("SDL_GL_MakeCurrent failed restoring main context: ") +
                                  SDL_GetError());
            }
        }

        const bool swappedMain = mainVisible && mainContextCurrent;
        if (swappedMain) {
            SDL_GL_SwapWindow(m_window);
        }

        // Pace the loop when the main window is minimized/not visible (secondary platform windows
        // use swap interval 0) or when VSync is unavailable so OpenGL never busy-spins.
        if (!swappedMain) {
            SDL_Delay(16);
            m_lastFrameTime = std::chrono::steady_clock::now();
        } else if (!m_vsyncActive) {
            constexpr auto kFallbackFrameDuration = std::chrono::milliseconds(16);
            const auto now = std::chrono::steady_clock::now();
            if (m_lastFrameTime != std::chrono::steady_clock::time_point{}) {
                const auto elapsed = now - m_lastFrameTime;
                if (elapsed < kFallbackFrameDuration) {
                    const auto remainingMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                                 kFallbackFrameDuration - elapsed)
                                                 .count();
                    if (remainingMs > 0) {
                        SDL_Delay(static_cast<Uint32>(remainingMs));
                    }
                }
            }
            m_lastFrameTime = std::chrono::steady_clock::now();
        }
    } catch (const std::bad_alloc&) {
        core::logError("OpenGL", "Out of memory during OpenGLBackend::endFrame");
    }
}

ViewportTexture OpenGLBackend::renderViewport(const scene::Scene& scene,
                                              const ViewportRenderRequest& request) {
    if (!m_initialized) {
        return {};
    }

    try {
        const size_t slot = std::min<size_t>(request.viewportSlot, m_viewportTargets.size() - 1);
        const uint32_t maxOffscreenDim = static_cast<uint32_t>(
            std::max<GLint>(std::min(m_maxTextureSize, m_maxRenderbufferSize), 1024));
        const TextureDimensions clampedDims = rs::gfx::computeClampedTextureSize(
            std::max<uint32_t>(request.pixelWidth, 1u), std::max<uint32_t>(request.pixelHeight, 1u),
            maxOffscreenDim);
        const uint32_t pixelWidth = std::max<uint32_t>(clampedDims.width, 1u);
        const uint32_t pixelHeight = std::max<uint32_t>(clampedDims.height, 1u);

        GlOffscreenTarget& target = m_viewportTargets[slot];
        if (const auto res = target.ensureSize(pixelWidth, pixelHeight); res.isErr()) {
            core::logError("OpenGL", res.error());
            m_drawList.clear();
            return {};
        }

        ViewportRenderRequest clampedRequest = request;
        clampedRequest.pixelWidth = target.width();
        clampedRequest.pixelHeight = target.height();
        buildViewportDrawList(scene, clampedRequest, m_drawList);

        pruneMeshCache(scene);
        pruneTextureCache(scene);

        // Explicitly reset all relevant GL pipeline state so ImGui or another viewport cannot leak
        // in.
        glBindFramebuffer(GL_FRAMEBUFFER, target.fboId());
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_BLEND);
        glDisable(GL_CULL_FACE);
        glDisable(GL_FRAMEBUFFER_SRGB);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        glDepthMask(GL_TRUE);
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        glDisable(GL_POLYGON_OFFSET_FILL);
        glBindSampler(0, 0);
        glViewport(0, 0, static_cast<GLsizei>(target.width()),
                   static_cast<GLsizei>(target.height()));
        glClearColor(m_drawList.clearColor.r, m_drawList.clearColor.g, m_drawList.clearColor.b,
                     1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        const glm::mat4 viewProj = clampedRequest.camera.projectionMatrixGL(m_drawList.aspect) *
                                   clampedRequest.camera.viewMatrix();

        // Draw background lines (orthographic reference grid) behind all 3D geometry.
        if (!m_drawList.backgroundLines.empty()) {
            glDisable(GL_DEPTH_TEST);
            glDepthMask(GL_FALSE);
            drawLines(viewProj, m_drawList.backgroundLines);
            glDepthMask(GL_TRUE);
            glEnable(GL_DEPTH_TEST);
        }

        const size_t lightCount = std::min<size_t>(m_drawList.lightCount, kMaxPreviewLights);
        std::array<GLint, kMaxPreviewLights> lightTypes{};
        std::array<glm::vec3, kMaxPreviewLights> lightPosDirs{};
        std::array<glm::vec3, kMaxPreviewLights> lightColors{};
        for (size_t i = 0; i < lightCount; ++i) {
            const PreviewLight& light = m_drawList.lights[i];
            lightTypes[i] = light.isDirectional ? 1 : 0;
            lightPosDirs[i] = light.positionOrDirection;
            lightColors[i] = light.colorIntensity;
        }

        const GLuint prog = m_meshShader.id();
        glUseProgram(prog);

        const GLint locModel = glGetUniformLocation(prog, "uModel");
        const GLint locViewProj = glGetUniformLocation(prog, "uViewProj");
        const GLint locNormalMatrix = glGetUniformLocation(prog, "uNormalMatrix");
        const GLint locCameraPos = glGetUniformLocation(prog, "uCameraPos");
        const GLint locCameraForward = glGetUniformLocation(prog, "uCameraForward");
        const GLint locIsOrtho = glGetUniformLocation(prog, "uIsOrtho");
        const GLint locAlbedo = glGetUniformLocation(prog, "uAlbedo");
        const GLint locAlbedoTex = glGetUniformLocation(prog, "uAlbedoTex");
        const GLint locHasAlbedoTex = glGetUniformLocation(prog, "uHasAlbedoTex");
        const GLint locAlbedoTexIsSrgb = glGetUniformLocation(prog, "uAlbedoTexIsSrgb");
        const GLint locSpecular = glGetUniformLocation(prog, "uSpecular");
        const GLint locShininess = glGetUniformLocation(prog, "uShininess");
        const GLint locEmission = glGetUniformLocation(prog, "uEmission");
        const GLint locSelected = glGetUniformLocation(prog, "uSelected");
        const GLint locWireOverlay = glGetUniformLocation(prog, "uWireframeOverlay");
        const GLint locWireColor = glGetUniformLocation(prog, "uWireframeColor");
        const GLint locAlphaMode = glGetUniformLocation(prog, "uAlphaMode");
        const GLint locAlphaCutoff = glGetUniformLocation(prog, "uAlphaCutoff");
        const GLint locOpacity = glGetUniformLocation(prog, "uOpacity");

        glUniformMatrix4fv(locViewProj, 1, GL_FALSE, glm::value_ptr(viewProj));
        glUniform3fv(locCameraPos, 1, glm::value_ptr(m_drawList.cameraPos));
        glUniform3fv(locCameraForward, 1, glm::value_ptr(m_drawList.cameraForward));
        glUniform1i(locIsOrtho, m_drawList.isOrtho ? 1 : 0);
        glUniform1i(locAlbedoTex, 0);
        glUniform1i(locHasAlbedoTex, 0);
        glUniform1i(locAlbedoTexIsSrgb, 0);
        glUniform1i(locAlphaMode, 0);
        glUniform1f(locAlphaCutoff, 0.5f);
        glUniform1f(locOpacity, 1.0f);

        const auto lightCountGl = static_cast<GLsizei>(lightCount);
        glUniform1i(glGetUniformLocation(prog, "uLightCount"), lightCountGl);
        if (lightCount > 0) {
            glUniform1iv(glGetUniformLocation(prog, "uLightType[0]"), lightCountGl,
                         lightTypes.data());
            glUniform3fv(glGetUniformLocation(prog, "uLightPosDir[0]"), lightCountGl,
                         glm::value_ptr(lightPosDirs[0]));
            glUniform3fv(glGetUniformLocation(prog, "uLightColorIntensity[0]"), lightCountGl,
                         glm::value_ptr(lightColors[0]));
        }

        const auto drawSingleMeshItem = [&](const MeshDrawItem& item, bool wireframePass,
                                            bool overlayOnShaded) {
            const CachedGlMesh* cachedMesh = nullptr;
            size_t primIdx = 0;

            if (item.primitive == scene::PrimitiveType::Mesh) {
                if (!item.mesh || item.mesh->empty()) {
                    return;
                }
                cachedMesh = getOrUploadMesh(item.mesh);
                if (cachedMesh == nullptr || !cachedMesh->vao.valid() ||
                    cachedMesh->indexCount <= 0) {
                    return;
                }
            } else {
                primIdx = static_cast<size_t>(item.primitive);
                if (primIdx >= m_primitiveMeshes.size()) {
                    return;
                }
            }

            // Odd negative scale flips triangle winding in screen space; match glFrontFace so
            // gl_FrontFacing agrees with outward normalMatrix directions.
            glFrontFace(item.negativeDeterminant ? GL_CW : GL_CCW);

            glUniformMatrix4fv(locModel, 1, GL_FALSE, glm::value_ptr(item.modelMatrix));
            glUniformMatrix3fv(locNormalMatrix, 1, GL_FALSE, glm::value_ptr(item.normalMatrix));
            glUniform3fv(locAlbedo, 1, glm::value_ptr(item.albedo));
            glUniform3fv(locSpecular, 1, glm::value_ptr(item.specular));
            glUniform1f(locShininess, item.shininess);
            glUniform3fv(locEmission, 1, glm::value_ptr(item.emission));
            glUniform1i(locSelected, item.selected ? 1 : 0);
            glUniform1i(locAlphaMode, static_cast<GLint>(static_cast<uint8_t>(item.alphaMode)));
            glUniform1f(locAlphaCutoff, item.alphaCutoff);
            glUniform1f(locOpacity, item.opacity);

            if (wireframePass) {
                const glm::vec3& wireColor =
                    overlayOnShaded ? item.wireframeOverlayColor : item.wireframeColor;
                glUniform3fv(locWireColor, 1, glm::value_ptr(wireColor));
            } else {
                GLuint boundTexId = 0;
                int hasAlbedoTex = 0;
                int albedoTexIsSrgb = 0;
                if (cachedMesh != nullptr && item.mesh->hasTexCoords && item.albedoTexture) {
                    if (const CachedGlTexture* cachedTex = getOrUploadTexture(item.albedoTexture);
                        cachedTex != nullptr && cachedTex->texture.valid()) {
                        boundTexId = cachedTex->texture.id();
                        hasAlbedoTex = 1;
                        // sRGB textures use GL_SRGB8_ALPHA8 (hardware sRGB decode); only ask
                        // the fragment shader to decode if the texture was stored linearly.
                        albedoTexIsSrgb = (item.albedoTextureIsSrgb && !cachedTex->isSrgb) ? 1 : 0;
                    }
                }
                glActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, boundTexId);
                glUniform1i(locHasAlbedoTex, hasAlbedoTex);
                glUniform1i(locAlbedoTexIsSrgb, albedoTexIsSrgb);
            }

            if (cachedMesh != nullptr) {
                glBindVertexArray(cachedMesh->vao.id());
                glDrawElements(GL_TRIANGLES, cachedMesh->indexCount, GL_UNSIGNED_INT, nullptr);
                glBindVertexArray(0);
            } else {
                m_primitiveMeshes[primIdx].draw();
            }
        };

        const auto drawMeshItems = [&](bool wireframePass, bool overlayOnShaded) {
            glUniform1i(locWireOverlay, wireframePass ? 1 : 0);
            glActiveTexture(GL_TEXTURE0);
            if (wireframePass) {
                glBindTexture(GL_TEXTURE_2D, 0);
                glUniform1i(locHasAlbedoTex, 0);
                glUniform1i(locAlbedoTexIsSrgb, 0);
                for (const MeshDrawItem& item : m_drawList.meshItems) {
                    drawSingleMeshItem(item, true, overlayOnShaded);
                }
            } else {
                struct BlendDrawEntry {
                    float depth = 0.0f;
                    size_t index = 0u;
                };
                std::vector<BlendDrawEntry> blendItems;

                for (size_t idx = 0; idx < m_drawList.meshItems.size(); ++idx) {
                    const MeshDrawItem& item = m_drawList.meshItems[idx];
                    if (item.alphaMode == scene::AlphaMode::Blend) {
                        const glm::vec3 localCenter =
                            (item.primitive == scene::PrimitiveType::Mesh && item.mesh &&
                             item.mesh->localBounds.valid())
                                ? item.mesh->localBounds.center()
                                : glm::vec3{0.0f};
                        const glm::vec3 worldCenter =
                            glm::vec3{item.modelMatrix * glm::vec4{localCenter, 1.0f}};
                        const float rawDepth =
                            glm::dot(worldCenter - m_drawList.cameraPos, m_drawList.cameraForward);
                        const float safeDepth = std::isfinite(rawDepth) ? rawDepth : 0.0f;
                        blendItems.push_back(BlendDrawEntry{safeDepth, idx});
                        continue;
                    }
                    drawSingleMeshItem(item, false, false);
                }

                if (!blendItems.empty()) {
                    if (blendItems.size() > 1u) {
                        std::stable_sort(blendItems.begin(), blendItems.end(),
                                         [](const BlendDrawEntry& a, const BlendDrawEntry& b) {
                                             return a.depth > b.depth;
                                         });
                    }
                    glEnable(GL_BLEND);
                    glBlendEquation(GL_FUNC_ADD);
                    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
                    glDepthMask(GL_FALSE);
                    for (const BlendDrawEntry& entry : blendItems) {
                        drawSingleMeshItem(m_drawList.meshItems[entry.index], false, false);
                    }
                    glDepthMask(GL_TRUE);
                    glDisable(GL_BLEND);
                }
            }

            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, 0);
        };

        switch (m_drawList.shadingMode) {
        case ShadingMode::Shaded:
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
            glEnable(GL_POLYGON_OFFSET_FILL);
            glPolygonOffset(1.0f, 1.0f);
            drawMeshItems(false, false);
            glDisable(GL_POLYGON_OFFSET_FILL);
            break;

        case ShadingMode::Wireframe:
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
            drawMeshItems(true, false);
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
            break;

        case ShadingMode::ShadedWireframe:
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
            glEnable(GL_POLYGON_OFFSET_FILL);
            glPolygonOffset(1.0f, 1.0f);
            drawMeshItems(false, false);
            glDisable(GL_POLYGON_OFFSET_FILL);

            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
            drawMeshItems(true, true);
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
            break;
        }

        glFrontFace(GL_CCW);
        glUseProgram(0);

        // Render editor overlay lines (Perspective 3D grid, light gizmos, camera frustum).
        drawLines(viewProj, m_drawList.overlayLines);

        // Draw crisp Maya-style accent parametric selection cages on selected objects.
        if (!m_drawList.selectionCageLines.empty()) {
            const ImGuiIO& io = ImGui::GetIO();
            const float fbScale =
                (io.DisplayFramebufferScale.x > 0.0f) ? io.DisplayFramebufferScale.x : 1.0f;
            drawThickLines(viewProj, m_drawList.selectionCageLines, target.width(), target.height(),
                           1.45f * fbScale);
        }

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        m_drawList.clear();
        RS_GL_CHECK();

        // OpenGL FBO textures have bottom-left origin; flip V to match ImGui's top-left UVs.
        return ViewportTexture{
            static_cast<ImTextureID>(static_cast<uintptr_t>(target.colorTextureId())),
            glm::vec2{0.0f, 1.0f},
            glm::vec2{1.0f, 0.0f},
        };
    } catch (const std::bad_alloc&) {
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        glDisable(GL_POLYGON_OFFSET_FILL);
        glFrontFace(GL_CCW);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, 0);
        glUseProgram(0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        m_drawList.clear();
        core::logError("OpenGL", "Out of memory during OpenGLBackend::renderViewport");
        return {};
    }
}

ViewportTexture OpenGLBackend::updateImageTexture(uint32_t imageSlot, uint32_t width,
                                                  uint32_t height, std::span<const uint8_t> rgba8) {
    if (!m_initialized || width == 0u || height == 0u) {
        return {};
    }

    size_t expectedBytes = 0;
    if (!computeRgba8ByteSize(width, height, expectedBytes) || rgba8.size() < expectedBytes) {
        core::logWarn("OpenGL", "updateImageTexture received invalid or undersized RGBA8 buffer");
        return {};
    }

    const uint32_t maxTex = static_cast<uint32_t>(std::max<GLint>(m_maxTextureSize, 1024));
    const TextureDimensions targetDims = rs::gfx::computeClampedTextureSize(width, height, maxTex);
    const uint32_t uploadWidth = targetDims.width;
    const uint32_t uploadHeight = targetDims.height;
    if (uploadWidth == 0u || uploadHeight == 0u) {
        return {};
    }

    std::vector<uint8_t> previewBuf;
    const uint8_t* uploadData = rgba8.data();
    CpuImageSlot* slotPtr = nullptr;
    try {
        if (uploadWidth != width || uploadHeight != height) {
            previewBuf =
                rs::gfx::downsampleRgba8Area(rgba8, width, height, uploadWidth, uploadHeight);
            size_t previewBytes = 0;
            if (previewBuf.empty() ||
                !computeRgba8ByteSize(uploadWidth, uploadHeight, previewBytes) ||
                previewBuf.size() < previewBytes) {
                core::logWarn("OpenGL",
                              "updateImageTexture failed to downsample oversized RGBA8 buffer");
                return {};
            }
            uploadData = previewBuf.data();
        }
        slotPtr = &m_imageSlots[imageSlot];
    } catch (const std::bad_alloc&) {
        core::logError("OpenGL", "Out of memory preparing image texture for OpenGL upload");
        return {};
    }

    CpuImageSlot& slot = *slotPtr;
    drainGlErrors();

    const bool needsRealloc =
        !slot.texture.valid() || slot.width != uploadWidth || slot.height != uploadHeight;
    if (!slot.texture.valid()) {
        slot.texture.create();
        if (!slot.texture.valid()) {
            core::logError("OpenGL", "Failed to create OpenGL image display texture handle");
            slot.width = 0;
            slot.height = 0;
            return {};
        }
    }

    GLenum uploadErr = GL_NO_ERROR;
    {
        ScopedTextureUploadState uploadState(0);
        glBindTexture(GL_TEXTURE_2D, slot.texture.id());
        if (needsRealloc) {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(uploadWidth),
                         static_cast<GLsizei>(uploadHeight), 0, GL_RGBA, GL_UNSIGNED_BYTE,
                         uploadData);
            uploadErr = consumeGlError();
            if (uploadErr == GL_NO_ERROR) {
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            }
        } else {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, static_cast<GLsizei>(uploadWidth),
                            static_cast<GLsizei>(uploadHeight), GL_RGBA, GL_UNSIGNED_BYTE,
                            uploadData);
            uploadErr = consumeGlError();
        }

        if (uploadErr == GL_NO_ERROR) {
            glGenerateMipmap(GL_TEXTURE_2D);
            uploadErr = consumeGlError();
        }
    }

    if (uploadErr != GL_NO_ERROR) {
        core::logError("OpenGL", std::string("updateImageTexture GPU upload failed: ") +
                                     glErrorToString(uploadErr));
        slot.texture.reset();
        slot.width = 0;
        slot.height = 0;
        return {};
    }

    slot.width = uploadWidth;
    slot.height = uploadHeight;
    RS_GL_CHECK();

    // CPU RGBA8 framebuffers are already top-down, so no vertical UV flip is needed.
    return ViewportTexture{
        static_cast<ImTextureID>(static_cast<uintptr_t>(slot.texture.id())),
        glm::vec2{0.0f, 0.0f},
        glm::vec2{1.0f, 1.0f},
    };
}

ViewportTexture OpenGLBackend::updateImageTextureRegion(uint32_t imageSlot, uint32_t fullWidth,
                                                        uint32_t fullHeight, uint32_t dirtyX,
                                                        uint32_t dirtyY, uint32_t dirtyW,
                                                        uint32_t dirtyH,
                                                        std::span<const uint8_t> fullRgba8) {
    if (!m_initialized || fullWidth == 0u || fullHeight == 0u) {
        return {};
    }

    size_t expectedBytes = 0;
    if (!computeRgba8ByteSize(fullWidth, fullHeight, expectedBytes) ||
        fullRgba8.size() < expectedBytes) {
        core::logWarn("OpenGL",
                      "updateImageTextureRegion received invalid or undersized RGBA8 buffer");
        return {};
    }

    const uint32_t maxTex = static_cast<uint32_t>(std::max<GLint>(m_maxTextureSize, 1024));
    auto it = m_imageSlots.find(imageSlot);
    if (it == m_imageSlots.end() || !it->second.texture.valid() || it->second.width != fullWidth ||
        it->second.height != fullHeight || fullWidth > maxTex || fullHeight > maxTex ||
        dirtyW == 0u || dirtyH == 0u || dirtyX >= fullWidth || dirtyY >= fullHeight ||
        (dirtyX == 0u && dirtyY == 0u && dirtyW >= fullWidth && dirtyH >= fullHeight)) {
        return updateImageTexture(imageSlot, fullWidth, fullHeight, fullRgba8);
    }

    const uint32_t clampedW = std::min(dirtyW, fullWidth - dirtyX);
    const uint32_t clampedH = std::min(dirtyH, fullHeight - dirtyY);

    const uint8_t* subPtr =
        fullRgba8.data() + (static_cast<size_t>(dirtyY) * static_cast<size_t>(fullWidth) +
                            static_cast<size_t>(dirtyX)) *
                               4u;

    CpuImageSlot& slot = it->second;
    drainGlErrors();

    GLenum uploadErr = GL_NO_ERROR;
    {
        ScopedTextureUploadState uploadState(static_cast<GLint>(fullWidth));
        glBindTexture(GL_TEXTURE_2D, slot.texture.id());
        glTexSubImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(dirtyX), static_cast<GLint>(dirtyY),
                        static_cast<GLsizei>(clampedW), static_cast<GLsizei>(clampedH), GL_RGBA,
                        GL_UNSIGNED_BYTE, subPtr);
        uploadErr = consumeGlError();
        if (uploadErr == GL_NO_ERROR) {
            glGenerateMipmap(GL_TEXTURE_2D);
            uploadErr = consumeGlError();
        }
    }

    if (uploadErr != GL_NO_ERROR) {
        core::logError("OpenGL", std::string("updateImageTextureRegion GPU upload failed: ") +
                                     glErrorToString(uploadErr));
        if (uploadErr == GL_OUT_OF_MEMORY) {
            slot.texture.reset();
            slot.width = 0;
            slot.height = 0;
        }
        return {};
    }

    RS_GL_CHECK();

    return ViewportTexture{
        static_cast<ImTextureID>(static_cast<uintptr_t>(slot.texture.id())),
        glm::vec2{0.0f, 0.0f},
        glm::vec2{1.0f, 1.0f},
    };
}

void OpenGLBackend::requestScreenshotCapture() {
    m_hasCapturedScreenshot = false;
    m_capturedWidth = 0;
    m_capturedHeight = 0;
    m_capturedRgba8.clear();
    m_screenshotRequested = true;
}

void OpenGLBackend::cancelScreenshotCapture() {
    m_screenshotRequested = false;
    m_hasCapturedScreenshot = false;
    m_capturedWidth = 0;
    m_capturedHeight = 0;
    m_capturedRgba8.clear();
}

bool OpenGLBackend::consumeCapturedScreenshot(std::vector<uint8_t>& outRgba8, uint32_t& outWidth,
                                              uint32_t& outHeight) {
    if (!m_hasCapturedScreenshot) {
        return false;
    }
    outRgba8 = std::move(m_capturedRgba8);
    m_capturedRgba8.clear();
    outWidth = m_capturedWidth;
    outHeight = m_capturedHeight;
    m_capturedWidth = 0;
    m_capturedHeight = 0;
    m_hasCapturedScreenshot = false;
    return true;
}

const OpenGLBackend::CachedGlMesh*
OpenGLBackend::getOrUploadMesh(const std::shared_ptr<const scene::TriangleMesh>& mesh) {
    if (!mesh || !mesh->id.valid() || mesh->empty()) {
        return nullptr;
    }

    const uint64_t key = mesh->id.value;
    if (const auto it = m_meshCache.find(key); it != m_meshCache.end() &&
                                               it->second.sourcePtr == mesh.get() &&
                                               !it->second.sourceWeak.expired()) {
        return it->second.uploadFailed ? nullptr : &it->second;
    }

    const auto recordFailedUpload = [&]() noexcept {
        try {
            CachedGlMesh& entry = m_meshCache[key];
            entry.vao.reset();
            entry.vbo.reset();
            entry.ebo.reset();
            entry.indexCount = 0;
            entry.sourcePtr = mesh.get();
            entry.sourceWeak = mesh;
            entry.uploadFailed = true;
        } catch (const std::bad_alloc&) {
            // Avoid escaping exceptions even if recording the failure sentinel runs out of RAM.
        }
    };

    const size_t vertexCount = mesh->positions.size();
    const size_t rawIndexCount = (mesh->indices.size() / 3u) * 3u;
    if (vertexCount == 0 || rawIndexCount == 0) {
        return nullptr;
    }

    std::vector<uint32_t> sanitizedIndices;
    std::vector<TexturedMeshVertex> vertices;
    const uint32_t* indexData = mesh->indices.data();
    size_t indexCount = rawIndexCount;

    try {
        bool indicesInRange = true;
        for (size_t i = 0; i < rawIndexCount; ++i) {
            if (mesh->indices[i] >= vertexCount) {
                indicesInRange = false;
                break;
            }
        }

        if (!indicesInRange) {
            sanitizedIndices.reserve(rawIndexCount);
            for (size_t i = 0; i < rawIndexCount; i += 3u) {
                const uint32_t i0 = mesh->indices[i];
                const uint32_t i1 = mesh->indices[i + 1u];
                const uint32_t i2 = mesh->indices[i + 2u];
                if (i0 < vertexCount && i1 < vertexCount && i2 < vertexCount) {
                    sanitizedIndices.push_back(i0);
                    sanitizedIndices.push_back(i1);
                    sanitizedIndices.push_back(i2);
                }
            }
            if (sanitizedIndices.empty()) {
                return nullptr;
            }
            indexData = sanitizedIndices.data();
            indexCount = sanitizedIndices.size();
        }

        const size_t maxBufBytes = static_cast<size_t>(std::numeric_limits<GLsizeiptr>::max());
        if (indexCount > static_cast<size_t>(std::numeric_limits<GLsizei>::max()) ||
            vertexCount > maxBufBytes / sizeof(TexturedMeshVertex) ||
            indexCount > maxBufBytes / sizeof(uint32_t)) {
            core::logWarn("OpenGL", "Skipping TriangleMesh exceeding GL buffer/index limits");
            recordFailedUpload();
            return nullptr;
        }

        const bool hasNormals = (mesh->normals.size() == vertexCount);
        const bool hasUvs = (mesh->texCoords.size() == vertexCount);
        vertices.resize(vertexCount);
        for (size_t i = 0; i < vertexCount; ++i) {
            vertices[i] = TexturedMeshVertex{
                mesh->positions[i],
                hasNormals ? mesh->normals[i] : glm::vec3{0.0f, 1.0f, 0.0f},
                hasUvs ? mesh->texCoords[i] : glm::vec2{0.0f, 0.0f},
            };
        }
    } catch (const std::bad_alloc&) {
        core::logError("OpenGL", "Out of host memory preparing TriangleMesh for OpenGL upload");
        recordFailedUpload();
        return nullptr;
    }

    drainGlErrors();

    GlVertexArray vao;
    GlBuffer vbo;
    GlBuffer ebo;
    vao.create();
    vbo.create();
    ebo.create();
    if (!vao.valid() || !vbo.valid() || !ebo.valid()) {
        core::logError("OpenGL", "Failed to create OpenGL mesh handles");
        recordFailedUpload();
        return nullptr;
    }

    glBindVertexArray(vao.id());

    glBindBuffer(GL_ARRAY_BUFFER, vbo.id());
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(vertices.size() * sizeof(TexturedMeshVertex)),
                 vertices.data(), GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo.id());
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indexCount * sizeof(uint32_t)),
                 indexData, GL_STATIC_DRAW);

    const auto stride = static_cast<GLsizei>(sizeof(TexturedMeshVertex));
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride,
                          reinterpret_cast<const void*>(offsetof(TexturedMeshVertex, pos)));

    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                          reinterpret_cast<const void*>(offsetof(TexturedMeshVertex, normal)));

    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride,
                          reinterpret_cast<const void*>(offsetof(TexturedMeshVertex, uv)));

    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    if (const GLenum uploadErr = consumeGlError(); uploadErr != GL_NO_ERROR) {
        core::logError("OpenGL", std::string("TriangleMesh GPU upload failed: ") +
                                     glErrorToString(uploadErr));
        recordFailedUpload();
        return nullptr;
    }

    try {
        CachedGlMesh& cached = m_meshCache[key];
        cached.vao = std::move(vao);
        cached.vbo = std::move(vbo);
        cached.ebo = std::move(ebo);
        cached.indexCount = static_cast<GLsizei>(indexCount);
        cached.sourcePtr = mesh.get();
        cached.sourceWeak = mesh;
        cached.uploadFailed = false;
        RS_GL_CHECK();
        return &cached;
    } catch (const std::bad_alloc&) {
        core::logError("OpenGL", "Out of host memory caching uploaded TriangleMesh");
        return nullptr;
    }
}

const OpenGLBackend::CachedGlTexture*
OpenGLBackend::getOrUploadTexture(const std::shared_ptr<const scene::Texture>& texture) {
    if (!texture || !texture->id.valid() || !texture->valid() || texture->isHdr()) {
        return nullptr;
    }

    const uint64_t key = texture->id.value;
    if (const auto it = m_textureCache.find(key); it != m_textureCache.end() &&
                                                  it->second.sourcePtr == texture.get() &&
                                                  !it->second.sourceWeak.expired()) {
        return it->second.uploadFailed ? nullptr : &it->second;
    }

    const auto recordFailedUpload = [&]() noexcept {
        try {
            CachedGlTexture& entry = m_textureCache[key];
            entry.texture.reset();
            entry.sourcePtr = texture.get();
            entry.sourceWeak = texture;
            entry.isSrgb = false;
            entry.uploadFailed = true;
        } catch (const std::bad_alloc&) {
            // Avoid escaping exceptions even if recording the failure sentinel runs out of RAM.
        }
    };

    const uint32_t width = texture->width;
    const uint32_t height = texture->height;
    size_t expectedBytes = 0;
    if (!computeRgba8ByteSize(width, height, expectedBytes) ||
        texture->rgba8.size() < expectedBytes) {
        recordFailedUpload();
        return nullptr;
    }

    const uint32_t maxTex = static_cast<uint32_t>(std::max<GLint>(m_maxTextureSize, 1024));
    const TextureDimensions targetDims = rs::gfx::computeClampedTextureSize(width, height, maxTex);
    const uint32_t uploadWidth = targetDims.width;
    const uint32_t uploadHeight = targetDims.height;
    if (uploadWidth == 0u || uploadHeight == 0u) {
        recordFailedUpload();
        return nullptr;
    }

    std::vector<uint8_t> previewBuf;
    const uint8_t* uploadData = texture->rgba8.data();
    if (uploadWidth != width || uploadHeight != height) {
        try {
            previewBuf = rs::gfx::downsampleRgba8Area(texture->rgba8, width, height, uploadWidth,
                                                      uploadHeight);
        } catch (const std::bad_alloc&) {
            core::logError("OpenGL", "Out of host memory downsampling albedo texture");
            recordFailedUpload();
            return nullptr;
        }
        size_t previewBytes = 0;
        if (previewBuf.empty() || !computeRgba8ByteSize(uploadWidth, uploadHeight, previewBytes) ||
            previewBuf.size() < previewBytes) {
            core::logWarn("OpenGL", "Failed to downsample oversized albedo texture");
            recordFailedUpload();
            return nullptr;
        }
        uploadData = previewBuf.data();
    }

    drainGlErrors();

    GlTexture2D glTex;
    glTex.create();
    if (!glTex.valid()) {
        core::logError("OpenGL", "Failed to create OpenGL albedo texture handle");
        recordFailedUpload();
        return nullptr;
    }

    const bool isSrgb = (texture->colorSpace == scene::TextureColorSpace::Srgb);
    const GLint internalFormat = isSrgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;

    GLenum uploadErr = GL_NO_ERROR;
    {
        ScopedTextureUploadState uploadState(0);
        glBindTexture(GL_TEXTURE_2D, glTex.id());
        glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, static_cast<GLsizei>(uploadWidth),
                     static_cast<GLsizei>(uploadHeight), 0, GL_RGBA, GL_UNSIGNED_BYTE, uploadData);
        uploadErr = consumeGlError();
        if (uploadErr == GL_NO_ERROR) {
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
            glGenerateMipmap(GL_TEXTURE_2D);
            uploadErr = consumeGlError();
        }
    }

    if (uploadErr != GL_NO_ERROR) {
        core::logError("OpenGL", std::string("Albedo texture GPU upload failed: ") +
                                     glErrorToString(uploadErr));
        recordFailedUpload();
        return nullptr;
    }

    try {
        CachedGlTexture& cached = m_textureCache[key];
        cached.texture = std::move(glTex);
        cached.sourcePtr = texture.get();
        cached.sourceWeak = texture;
        cached.isSrgb = isSrgb;
        cached.uploadFailed = false;
        RS_GL_CHECK();
        return &cached;
    } catch (const std::bad_alloc&) {
        core::logError("OpenGL", "Out of host memory caching uploaded albedo texture");
        return nullptr;
    }
}

void OpenGLBackend::pruneMeshCache(const scene::Scene& scene) {
    // Always reclaim expired VRAM entries immediately before checking the soft cap.
    for (auto it = m_meshCache.begin(); it != m_meshCache.end();) {
        if (it->second.sourceWeak.expired()) {
            it = m_meshCache.erase(it);
        } else {
            ++it;
        }
    }

    const auto& meshes = scene.meshes();
    if (m_meshCache.size() <= meshes.size() + kCachePruneSlack) {
        return;
    }

    std::unordered_map<uint64_t, const scene::TriangleMesh*> liveMeshes;
    liveMeshes.reserve(meshes.size());
    for (const auto& mesh : meshes) {
        if (mesh) {
            liveMeshes.emplace(mesh->id.value, mesh.get());
        }
    }

    for (auto it = m_meshCache.begin(); it != m_meshCache.end();) {
        const auto liveIt = liveMeshes.find(it->first);
        if (liveIt == liveMeshes.end() || liveIt->second != it->second.sourcePtr) {
            it = m_meshCache.erase(it);
        } else {
            ++it;
        }
    }
}

void OpenGLBackend::pruneTextureCache(const scene::Scene& scene) {
    // Always reclaim expired VRAM textures immediately before checking the soft cap.
    for (auto it = m_textureCache.begin(); it != m_textureCache.end();) {
        if (it->second.sourceWeak.expired()) {
            it = m_textureCache.erase(it);
        } else {
            ++it;
        }
    }

    const auto& textures = scene.textures();
    if (m_textureCache.size() <= textures.size() + kCachePruneSlack) {
        return;
    }

    std::unordered_map<uint64_t, const scene::Texture*> liveTextures;
    liveTextures.reserve(textures.size());
    for (const auto& texture : textures) {
        if (texture) {
            liveTextures.emplace(texture->id.value, texture.get());
        }
    }

    for (auto it = m_textureCache.begin(); it != m_textureCache.end();) {
        const auto liveIt = liveTextures.find(it->first);
        if (liveIt == liveTextures.end() || liveIt->second != it->second.sourcePtr) {
            it = m_textureCache.erase(it);
        } else {
            ++it;
        }
    }
}

bool OpenGLBackend::uploadLineVertices(const std::vector<LineVertex>& lines,
                                       GLsizei& outVertexCount) {
    outVertexCount = 0;
    size_t vertexCount = lines.size() & ~size_t{1};
    if (vertexCount == 0u || !m_lineVao.valid() || !m_lineVbo.valid()) {
        return false;
    }

    const size_t maxByCount = static_cast<size_t>(std::numeric_limits<GLsizei>::max()) & ~size_t{1};
    const size_t maxByBytes =
        (static_cast<size_t>(std::numeric_limits<GLsizeiptr>::max()) / sizeof(LineVertex)) &
        ~size_t{1};
    const size_t maxVertices = std::min(maxByCount, maxByBytes);
    if (vertexCount > maxVertices) {
        core::logWarn("OpenGL", "Clamping line vertex count to GLsizei / buffer size limit");
        vertexCount = maxVertices;
    }
    if (vertexCount == 0u) {
        return false;
    }

    drainGlErrors();
    glBindBuffer(GL_ARRAY_BUFFER, m_lineVbo.id());
    // Orphan the dynamic VBO before uploading to avoid implicit GPU pipeline stalls across
    // sequential line passes and quad-view viewports.
    const auto uploadBytes = static_cast<GLsizeiptr>(vertexCount * sizeof(LineVertex));
    glBufferData(GL_ARRAY_BUFFER, uploadBytes, nullptr, GL_STREAM_DRAW);
    GLenum err = consumeGlError();
    if (err == GL_NO_ERROR) {
        glBufferSubData(GL_ARRAY_BUFFER, 0, uploadBytes, lines.data());
        err = consumeGlError();
    }
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    if (err != GL_NO_ERROR) {
        core::logWarn("OpenGL",
                      std::string("Line vertex buffer upload failed: ") + glErrorToString(err));
        m_lineBufferCapacity = 0;
        return false;
    }

    m_lineBufferCapacity = vertexCount;
    outVertexCount = static_cast<GLsizei>(vertexCount);
    return true;
}

void OpenGLBackend::drawLines(const glm::mat4& viewProj, const std::vector<LineVertex>& lines) {
    if (!m_lineShader.valid()) {
        return;
    }

    GLsizei vertexCount = 0;
    if (!uploadLineVertices(lines, vertexCount)) {
        return;
    }

    glUseProgram(m_lineShader.id());
    const GLint locViewProj = glGetUniformLocation(m_lineShader.id(), "uViewProj");
    glUniformMatrix4fv(locViewProj, 1, GL_FALSE, glm::value_ptr(viewProj));

    glBindVertexArray(m_lineVao.id());
    glDrawArrays(GL_LINES, 0, vertexCount);
    glBindVertexArray(0);
    glUseProgram(0);
}

void OpenGLBackend::drawThickLines(const glm::mat4& viewProj, const std::vector<LineVertex>& lines,
                                   uint32_t viewportWidth, uint32_t viewportHeight,
                                   float lineWidthPx) {
    if (!m_thickLineShader.valid() || viewportWidth == 0u || viewportHeight == 0u) {
        return;
    }

    GLsizei vertexCount = 0;
    if (!uploadLineVertices(lines, vertexCount)) {
        return;
    }

    glDisable(GL_CULL_FACE);
    glDepthFunc(GL_LEQUAL);
    glUseProgram(m_thickLineShader.id());
    glUniformMatrix4fv(glGetUniformLocation(m_thickLineShader.id(), "uViewProj"), 1, GL_FALSE,
                       glm::value_ptr(viewProj));
    glUniform2f(glGetUniformLocation(m_thickLineShader.id(), "uViewportSize"),
                static_cast<float>(viewportWidth), static_cast<float>(viewportHeight));
    glUniform1f(glGetUniformLocation(m_thickLineShader.id(), "uLineWidthPx"), lineWidthPx);

    glBindVertexArray(m_lineVao.id());
    glDrawArrays(GL_LINES, 0, vertexCount);
    glBindVertexArray(0);
    glUseProgram(0);
    glDepthFunc(GL_LESS);
}

void OpenGLBackend::captureDefaultFramebuffer(int pixelWidth, int pixelHeight) {
    if (pixelWidth <= 0 || pixelHeight <= 0) {
        return;
    }

    const auto width = static_cast<uint32_t>(pixelWidth);
    const auto height = static_cast<uint32_t>(pixelHeight);
    size_t totalBytes = 0u;
    if (!computeRgba8ByteSize(width, height, totalBytes)) {
        core::logWarn("OpenGL", "Screenshot capture skipped: framebuffer byte size overflow");
        return;
    }

    std::vector<uint8_t> rawBuf(totalBytes);

    GLint prevPackAlignment = 4;
    GLint prevPackRowLength = 0;
    GLint prevPackSkipRows = 0;
    GLint prevPackSkipPixels = 0;
    GLint prevPackBuffer = 0;
    GLint prevReadBuffer = GL_BACK;
    glGetIntegerv(GL_PACK_ALIGNMENT, &prevPackAlignment);
    glGetIntegerv(GL_PACK_ROW_LENGTH, &prevPackRowLength);
    glGetIntegerv(GL_PACK_SKIP_ROWS, &prevPackSkipRows);
    glGetIntegerv(GL_PACK_SKIP_PIXELS, &prevPackSkipPixels);
    glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &prevPackBuffer);

    drainGlErrors();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glGetIntegerv(GL_READ_BUFFER, &prevReadBuffer);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    glPixelStorei(GL_PACK_SKIP_ROWS, 0);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
    glReadBuffer(GL_BACK);
    if (consumeGlError() != GL_NO_ERROR) {
        // Fallback for single-buffered headless contexts without a GL_BACK buffer.
        glReadBuffer(GL_FRONT);
        (void)consumeGlError();
    }

    glFinish();
    glReadPixels(0, 0, pixelWidth, pixelHeight, GL_RGBA, GL_UNSIGNED_BYTE, rawBuf.data());
    const GLenum readErr = consumeGlError();

    glReadBuffer(static_cast<GLenum>(prevReadBuffer));
    (void)consumeGlError();
    glPixelStorei(GL_PACK_ALIGNMENT, prevPackAlignment);
    glPixelStorei(GL_PACK_ROW_LENGTH, prevPackRowLength);
    glPixelStorei(GL_PACK_SKIP_ROWS, prevPackSkipRows);
    glPixelStorei(GL_PACK_SKIP_PIXELS, prevPackSkipPixels);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, static_cast<GLuint>(prevPackBuffer));

    if (readErr != GL_NO_ERROR) {
        core::logWarn("OpenGL",
                      std::string("Screenshot glReadPixels failed: ") + glErrorToString(readErr));
        return;
    }

    // Flip rows vertically in-place from OpenGL bottom-up to top-down RGBA8 and force alpha = 255
    // so exported PNG screenshots are crisp and opaque.
    const size_t rowBytes = static_cast<size_t>(width) * 4u;
    const uint32_t halfHeight = height / 2u;
    for (uint32_t y = 0; y < halfHeight; ++y) {
        uint8_t* topRow = rawBuf.data() + static_cast<size_t>(y) * rowBytes;
        uint8_t* botRow = rawBuf.data() + static_cast<size_t>(height - 1u - y) * rowBytes;
        for (uint32_t x = 0; x < width; ++x) {
            const size_t px = static_cast<size_t>(x) * 4u;
            const uint8_t tr = topRow[px + 0u];
            const uint8_t tg = topRow[px + 1u];
            const uint8_t tb = topRow[px + 2u];
            topRow[px + 0u] = botRow[px + 0u];
            topRow[px + 1u] = botRow[px + 1u];
            topRow[px + 2u] = botRow[px + 2u];
            topRow[px + 3u] = 255u;
            botRow[px + 0u] = tr;
            botRow[px + 1u] = tg;
            botRow[px + 2u] = tb;
            botRow[px + 3u] = 255u;
        }
    }
    if ((height & 1u) != 0u) {
        uint8_t* midRow = rawBuf.data() + static_cast<size_t>(halfHeight) * rowBytes;
        for (uint32_t x = 0; x < width; ++x) {
            midRow[static_cast<size_t>(x) * 4u + 3u] = 255u;
        }
    }

    m_capturedRgba8 = std::move(rawBuf);
    m_capturedWidth = width;
    m_capturedHeight = height;
    m_hasCapturedScreenshot = true;
}

std::unique_ptr<IViewportBackend> createOpenGLBackend() {
    return std::make_unique<OpenGLBackend>();
}

} // namespace rs::gfx::opengl
