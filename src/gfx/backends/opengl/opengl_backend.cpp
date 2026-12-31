#include "gfx/backends/opengl/opengl_backend.hpp"

#include "core/log.hpp"
#include "gfx/backends/opengl/gl_live_resize.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <glad/gl.h>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <imgui_impl_opengl3.h>
#include <imgui_impl_sdl3.h>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace rs::gfx::opengl {

namespace {

constexpr size_t kMaxPreviewLights = 8;
constexpr size_t kInitialLineBufferCapacity = 4096;
constexpr size_t kCachePruneSlack = 16;

struct TexturedMeshVertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 uv;
};

using PlatformCreateWindowFn = void (*)(ImGuiViewport*);
using PlatformRenderWindowFn = void (*)(ImGuiViewport*, void*);

PlatformCreateWindowFn sOrigPlatformCreateWindow = nullptr;
PlatformRenderWindowFn sOrigPlatformRenderWindow = nullptr;

void wrappedPlatformCreateWindow(ImGuiViewport* viewport) {
    if (sOrigPlatformCreateWindow != nullptr) {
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
    if (sOrigPlatformRenderWindow != nullptr) {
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

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vec3 worldNormal = uNormalMatrix * aNormal;
    float normalLen = length(worldNormal);
    vWorldNormal = normalLen > 1e-5 ? worldNormal / normalLen : vec3(0.0, 1.0, 0.0);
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

uniform int uLightCount;
uniform int uLightType[8];
uniform vec3 uLightPosDir[8];
uniform vec3 uLightColorIntensity[8];

out vec4 FragColor;

void main() {
    if (uWireframeOverlay != 0) {
        FragColor = vec4(uWireframeColor, 1.0);
        return;
    }

    vec3 baseAlbedo = uAlbedo;
    if (uHasAlbedoTex != 0) {
        vec4 texSample = texture(uAlbedoTex, vTexCoord);
        vec3 texRgb = uAlbedoTexIsSrgb != 0
            ? pow(max(texSample.rgb, vec3(0.0)), vec3(2.2))
            : texSample.rgb;
        baseAlbedo *= texRgb;
    }

    float nLen = length(vWorldNormal);
    vec3 N = nLen > 1e-5 ? vWorldNormal / nLen : vec3(0.0, 1.0, 0.0);
    if (!gl_FrontFacing) {
        N = -N;
    }

    vec3 toEye = uCameraPos - vWorldPos;
    float eyeLen = length(toEye);
    vec3 V = uIsOrtho != 0
        ? normalize(-uCameraForward)
        : (eyeLen > 1e-4 ? toEye / eyeLen : vec3(0.0, 0.0, 1.0));

    // Hemisphere ambient + subtle camera headlight keeps geometry legible even with zero lights.
    float hemi = 0.5 * N.y + 0.5;
    vec3 ambient = baseAlbedo * mix(vec3(0.08, 0.09, 0.11), vec3(0.18, 0.20, 0.24), hemi);
    float headlightStrength = uLightCount > 0 ? 0.22 : 0.58;
    vec3 lit = ambient + baseAlbedo * (headlightStrength * max(dot(N, V), 0.0));

    int count = min(uLightCount, 8);
    float specExp = clamp(uShininess, 2.0, 256.0);
    for (int i = 0; i < count; ++i) {
        vec3 L;
        float atten = 1.0;
        if (uLightType[i] == 0) {
            vec3 toLight = uLightPosDir[i] - vWorldPos;
            float dist = length(toLight);
            L = toLight / max(dist, 1e-4);
            atten = 1.0 / (1.0 + 0.09 * dist + 0.032 * dist * dist);
        } else {
            L = normalize(-uLightPosDir[i]);
        }

        float ndotl = max(dot(N, L), 0.0);
        if (ndotl > 0.0) {
            vec3 hv = L + V;
            float hvLen = length(hv);
            float spec = hvLen > 1e-5 ? pow(max(dot(N, hv / hvLen), 0.0), specExp) * 0.25 : 0.0;
            lit += (baseAlbedo * ndotl + uSpecular * spec) * uLightColorIntensity[i] * atten;
        }
    }

    lit += uEmission;

    if (uSelected != 0) {
        float fresnel = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.5);
        vec3 selTint = vec3(1.0, 0.56, 0.14);
        lit = mix(lit, selTint, 0.16) + selTint * (0.55 * fresnel);
    }

    vec3 color = clamp(lit, 0.0, 1.0);
    FragColor = vec4(pow(color, vec3(1.0 / 2.2)), 1.0);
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

    const float kEps = 1e-4;
    if (p0.w <= kEps && p1.w <= kEps) {
        return;
    }
    vec3 c0 = vColor[0];
    vec3 c1 = vColor[1];
    if (p0.w <= kEps) {
        float t = (kEps - p0.w) / (p1.w - p0.w);
        p0 = mix(p0, p1, t);
        c0 = mix(c0, c1, t);
    } else if (p1.w <= kEps) {
        float t = (kEps - p1.w) / (p0.w - p1.w);
        p1 = mix(p1, p0, t);
        c1 = mix(c1, c0, t);
    }

    vec2 ndc0 = p0.xy / p0.w;
    vec2 ndc1 = p1.xy / p1.w;
    vec2 screenDir = (ndc1 - ndc0) * uViewportSize;
    float segLen = length(screenDir);
    if (segLen < 1e-4) {
        return;
    }
    vec2 perpPx = vec2(-screenDir.y, screenDir.x) / segLen;
    vec2 offsetNdc = (perpPx * uLineWidthPx) / uViewportSize;

    gColor = c0;
    gl_Position = vec4(p0.xy + offsetNdc * p0.w, p0.z, p0.w);
    EmitVertex();
    gl_Position = vec4(p0.xy - offsetNdc * p0.w, p0.z, p0.w);
    EmitVertex();
    gColor = c1;
    gl_Position = vec4(p1.xy + offsetNdc * p1.w, p1.z, p1.w);
    EmitVertex();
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

void applyStudioTheme(float uiScale) {
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();

    style.WindowRounding = 4.0f;
    style.ChildRounding = 3.0f;
    style.FrameRounding = 3.0f;
    style.PopupRounding = 4.0f;
    style.ScrollbarRounding = 4.0f;
    style.GrabRounding = 3.0f;
    style.TabRounding = 4.0f;

    style.WindowBorderSize = 1.0f;
    style.ChildBorderSize = 1.0f;
    style.FrameBorderSize = 1.0f;
    style.PopupBorderSize = 1.0f;
    style.TabBorderSize = 0.0f;

    style.WindowPadding = ImVec2(8.0f, 8.0f);
    style.FramePadding = ImVec2(7.0f, 4.0f);
    style.ItemSpacing = ImVec2(7.0f, 5.0f);
    style.ItemInnerSpacing = ImVec2(5.0f, 4.0f);
    style.ScrollbarSize = 12.0f;
    style.GrabMinSize = 10.0f;
    style.WindowMenuButtonPosition = ImGuiDir_None;

    ImVec4* colors = style.Colors;
    colors[ImGuiCol_Text] = ImVec4(0.91f, 0.93f, 0.96f, 1.00f);
    colors[ImGuiCol_TextDisabled] = ImVec4(0.50f, 0.54f, 0.60f, 1.00f);
    colors[ImGuiCol_WindowBg] = ImVec4(0.11f, 0.12f, 0.14f, 1.00f);
    colors[ImGuiCol_ChildBg] = ImVec4(0.09f, 0.10f, 0.12f, 1.00f);
    colors[ImGuiCol_PopupBg] = ImVec4(0.13f, 0.14f, 0.17f, 0.98f);
    colors[ImGuiCol_Border] = ImVec4(0.22f, 0.25f, 0.30f, 0.90f);
    colors[ImGuiCol_BorderShadow] = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);

    colors[ImGuiCol_FrameBg] = ImVec4(0.16f, 0.18f, 0.21f, 1.00f);
    colors[ImGuiCol_FrameBgHovered] = ImVec4(0.21f, 0.24f, 0.29f, 1.00f);
    colors[ImGuiCol_FrameBgActive] = ImVec4(0.24f, 0.28f, 0.34f, 1.00f);

    colors[ImGuiCol_TitleBg] = ImVec4(0.09f, 0.10f, 0.12f, 1.00f);
    colors[ImGuiCol_TitleBgActive] = ImVec4(0.13f, 0.15f, 0.18f, 1.00f);
    colors[ImGuiCol_TitleBgCollapsed] = ImVec4(0.08f, 0.09f, 0.11f, 0.85f);
    colors[ImGuiCol_MenuBarBg] = ImVec4(0.12f, 0.13f, 0.16f, 1.00f);

    colors[ImGuiCol_ScrollbarBg] = ImVec4(0.09f, 0.10f, 0.12f, 0.70f);
    colors[ImGuiCol_ScrollbarGrab] = ImVec4(0.26f, 0.29f, 0.35f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.34f, 0.38f, 0.45f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.42f, 0.47f, 0.55f, 1.00f);

    colors[ImGuiCol_CheckMark] = ImVec4(0.95f, 0.64f, 0.24f, 1.00f);
    colors[ImGuiCol_SliderGrab] = ImVec4(0.34f, 0.58f, 0.90f, 1.00f);
    colors[ImGuiCol_SliderGrabActive] = ImVec4(0.95f, 0.64f, 0.24f, 1.00f);

    colors[ImGuiCol_Button] = ImVec4(0.19f, 0.22f, 0.27f, 1.00f);
    colors[ImGuiCol_ButtonHovered] = ImVec4(0.26f, 0.31f, 0.38f, 1.00f);
    colors[ImGuiCol_ButtonActive] = ImVec4(0.30f, 0.50f, 0.78f, 1.00f);

    colors[ImGuiCol_Header] = ImVec4(0.20f, 0.26f, 0.35f, 0.85f);
    colors[ImGuiCol_HeaderHovered] = ImVec4(0.27f, 0.36f, 0.49f, 0.90f);
    colors[ImGuiCol_HeaderActive] = ImVec4(0.31f, 0.47f, 0.70f, 1.00f);

    colors[ImGuiCol_Separator] = ImVec4(0.22f, 0.25f, 0.30f, 1.00f);
    colors[ImGuiCol_SeparatorHovered] = ImVec4(0.36f, 0.58f, 0.86f, 0.80f);
    colors[ImGuiCol_SeparatorActive] = ImVec4(0.95f, 0.64f, 0.24f, 1.00f);

    colors[ImGuiCol_ResizeGrip] = ImVec4(0.26f, 0.30f, 0.36f, 0.35f);
    colors[ImGuiCol_ResizeGripHovered] = ImVec4(0.36f, 0.58f, 0.86f, 0.75f);
    colors[ImGuiCol_ResizeGripActive] = ImVec4(0.95f, 0.64f, 0.24f, 0.95f);

    colors[ImGuiCol_Tab] = ImVec4(0.13f, 0.15f, 0.18f, 1.00f);
    colors[ImGuiCol_TabHovered] = ImVec4(0.24f, 0.32f, 0.44f, 1.00f);
    colors[ImGuiCol_TabSelected] = ImVec4(0.21f, 0.30f, 0.44f, 1.00f);
    colors[ImGuiCol_TabDimmed] = ImVec4(0.10f, 0.11f, 0.14f, 1.00f);
    colors[ImGuiCol_TabDimmedSelected] = ImVec4(0.16f, 0.20f, 0.26f, 1.00f);

    colors[ImGuiCol_DockingPreview] = ImVec4(0.34f, 0.58f, 0.90f, 0.55f);
    colors[ImGuiCol_DockingEmptyBg] = ImVec4(0.08f, 0.09f, 0.11f, 1.00f);
    colors[ImGuiCol_TextSelectedBg] = ImVec4(0.28f, 0.48f, 0.76f, 0.45f);

    if (uiScale > 1.01f) {
        style.ScaleAllSizes(uiScale);
    }
}

void pushLine(std::vector<LineVertex>& lines, const glm::vec3& a, const glm::vec3& b,
              const glm::vec3& color) {
    lines.push_back(LineVertex{a, color});
    lines.push_back(LineVertex{b, color});
}

void pushOctahedron(std::vector<LineVertex>& lines, const glm::vec3& center, float radius,
                    const glm::vec3& color) {
    const glm::vec3 px = center + glm::vec3{radius, 0.0f, 0.0f};
    const glm::vec3 nx = center + glm::vec3{-radius, 0.0f, 0.0f};
    const glm::vec3 py = center + glm::vec3{0.0f, radius, 0.0f};
    const glm::vec3 ny = center + glm::vec3{0.0f, -radius, 0.0f};
    const glm::vec3 pz = center + glm::vec3{0.0f, 0.0f, radius};
    const glm::vec3 nz = center + glm::vec3{0.0f, 0.0f, -radius};

    // Equator
    pushLine(lines, px, pz, color);
    pushLine(lines, pz, nx, color);
    pushLine(lines, nx, nz, color);
    pushLine(lines, nz, px, color);
    // Upper pyramid
    pushLine(lines, py, px, color);
    pushLine(lines, py, pz, color);
    pushLine(lines, py, nx, color);
    pushLine(lines, py, nz, color);
    // Lower pyramid
    pushLine(lines, ny, px, color);
    pushLine(lines, ny, pz, color);
    pushLine(lines, ny, nx, color);
    pushLine(lines, ny, nz, color);
}

[[nodiscard]] glm::vec3 mapGridPoint(GridPlane plane, float u, float v) noexcept {
    switch (plane) {
    case GridPlane::XZ:
        return glm::vec3{u, 0.0f, v};
    case GridPlane::XY:
        return glm::vec3{u, v, 0.0f};
    case GridPlane::YZ:
        return glm::vec3{0.0f, v, u};
    }
    return glm::vec3{u, 0.0f, v};
}

struct AxisBoxSpan {
    uint32_t first = 0;
    uint32_t last = 0;
    float firstWeight = 1.0f;
    float lastWeight = 1.0f;
    float invTotalWeight = 1.0f;
};

[[nodiscard]] std::vector<AxisBoxSpan> buildAxisBoxSpans(uint32_t srcLen, uint32_t dstLen) {
    std::vector<AxisBoxSpan> spans(dstLen);
    const double srcD = static_cast<double>(srcLen);
    const double dstD = static_cast<double>(dstLen);

    for (uint32_t i = 0; i < dstLen; ++i) {
        const double s0 = (static_cast<double>(i) * srcD) / dstD;
        const double s1 = (i + 1u == dstLen) ? srcD : (static_cast<double>(i + 1u) * srcD) / dstD;
        const uint32_t first = std::min(srcLen - 1u, static_cast<uint32_t>(std::floor(s0)));
        const uint32_t end = std::min(srcLen, static_cast<uint32_t>(std::ceil(s1)));
        const uint32_t last = (end > first) ? (end - 1u) : first;

        AxisBoxSpan span{};
        span.first = first;
        span.last = last;
        if (first == last) {
            span.firstWeight = 1.0f;
            span.lastWeight = 1.0f;
            span.invTotalWeight = 1.0f;
        } else {
            span.firstWeight =
                std::clamp(static_cast<float>(static_cast<double>(first + 1u) - s0), 0.0f, 1.0f);
            span.lastWeight =
                std::clamp(static_cast<float>(s1 - static_cast<double>(last)), 0.0f, 1.0f);
            const float interiorCount =
                (last > first + 1u) ? static_cast<float>(last - first - 1u) : 0.0f;
            const float totalWeight = span.firstWeight + interiorCount + span.lastWeight;
            span.invTotalWeight = (totalWeight > 0.0f) ? (1.0f / totalWeight) : 0.0f;
        }
        spans[i] = span;
    }

    return spans;
}

/// Area-weighted box downsampler for previewing oversized (e.g. 8K/16K) CPU framebuffers on GPUs
/// with smaller GL_MAX_TEXTURE_SIZE limits while leaving the native export buffer untouched.
[[nodiscard]] std::vector<uint8_t> downsampleRgba8Area(std::span<const uint8_t> src, uint32_t srcW,
                                                       uint32_t srcH, uint32_t dstW,
                                                       uint32_t dstH) {
    std::vector<uint8_t> dst(static_cast<size_t>(dstW) * static_cast<size_t>(dstH) * 4u);
    const std::vector<AxisBoxSpan> xSpans = buildAxisBoxSpans(srcW, dstW);
    const std::vector<AxisBoxSpan> ySpans = buildAxisBoxSpans(srcH, dstH);
    const size_t srcStride = static_cast<size_t>(srcW) * 4u;
    const uint8_t* srcPtr = src.data();

    for (uint32_t dy = 0; dy < dstH; ++dy) {
        const AxisBoxSpan& ys = ySpans[dy];
        uint8_t* dstRow = dst.data() + static_cast<size_t>(dy) * static_cast<size_t>(dstW) * 4u;

        for (uint32_t dx = 0; dx < dstW; ++dx) {
            const AxisBoxSpan& xs = xSpans[dx];
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            float a = 0.0f;

            for (uint32_t sy = ys.first; sy <= ys.last; ++sy) {
                const float wy =
                    (sy == ys.first) ? ys.firstWeight : ((sy == ys.last) ? ys.lastWeight : 1.0f);
                const uint8_t* srcRow = srcPtr + static_cast<size_t>(sy) * srcStride;

                float rowR = 0.0f;
                float rowG = 0.0f;
                float rowB = 0.0f;
                float rowA = 0.0f;
                for (uint32_t sx = xs.first; sx <= xs.last; ++sx) {
                    const float wx = (sx == xs.first) ? xs.firstWeight
                                                      : ((sx == xs.last) ? xs.lastWeight : 1.0f);
                    const uint8_t* px = srcRow + static_cast<size_t>(sx) * 4u;
                    rowR += static_cast<float>(px[0]) * wx;
                    rowG += static_cast<float>(px[1]) * wx;
                    rowB += static_cast<float>(px[2]) * wx;
                    rowA += static_cast<float>(px[3]) * wx;
                }

                r += rowR * wy;
                g += rowG * wy;
                b += rowB * wy;
                a += rowA * wy;
            }

            const float invArea = xs.invTotalWeight * ys.invTotalWeight;
            uint8_t* outPx = dstRow + static_cast<size_t>(dx) * 4u;
            outPx[0] = static_cast<uint8_t>(std::clamp(r * invArea + 0.5f, 0.0f, 255.0f));
            outPx[1] = static_cast<uint8_t>(std::clamp(g * invArea + 0.5f, 0.0f, 255.0f));
            outPx[2] = static_cast<uint8_t>(std::clamp(b * invArea + 0.5f, 0.0f, 255.0f));
            outPx[3] = static_cast<uint8_t>(std::clamp(a * invArea + 0.5f, 0.0f, 255.0f));
        }
    }

    return dst;
}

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
        shutdown();
        return core::Result<void>::err(err);
    }

    if (!SDL_GL_SetSwapInterval(1)) {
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

    const auto* rendererStr = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const auto* versionStr = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    core::logInfo("OpenGL", std::string("Initialized ") +
                                (versionStr != nullptr ? versionStr : "OpenGL 4.1") + " on " +
                                (rendererStr != nullptr ? rendererStr : "unknown GPU") +
                                " (GL_MAX_TEXTURE_SIZE=" + std::to_string(m_maxTextureSize) + ")");

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();

    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    // Only allow dragging windows from their title bar / tab so dragging gizmos or panning inside
    // 3D viewports never grabs or undocks the Viewports panel.
    io.ConfigWindowsMoveFromTitleBarOnly = true;

    // On macOS Retina, DisplaySize is in logical points while DisplayFramebufferScale is 2.0,
    // so displayScale / pixelDensity stays 1.0 (avoiding 2x overscaling). On Windows HiDPI,
    // pixelDensity is 1.0 and displayScale is e.g. 1.5, scaling UI widgets cleanly.
    const float displayScale = SDL_GetWindowDisplayScale(window);
    const float pixelDensity = SDL_GetWindowPixelDensity(window);
    float uiScale = 1.0f;
    if (displayScale > 0.0f && pixelDensity > 0.0f) {
        uiScale = std::clamp(displayScale / pixelDensity, 1.0f, 3.0f);
    }

    ImFontConfig fontConfig{};
    fontConfig.SizePixels = std::round(15.0f * uiScale);
    // Explicitly select the embedded vector font so ImGui v1.93+ never trips its bitmap-vs-vector
    // heuristic assert on Frame 2 under Windows/Linux when SizePixels >= 15.
    io.Fonts->AddFontDefaultVector(&fontConfig);
    applyStudioTheme(uiScale);

    // Match official Dear ImGui multi-viewport style guidance for clean OS platform windows.
    if ((io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
        ImGuiStyle& style = ImGui::GetStyle();
        style.WindowRounding = 0.0f;
        style.Colors[ImGuiCol_WindowBg].w = 1.0f;
    }

    if (!ImGui_ImplSDL3_InitForOpenGL(window, m_glContext)) {
        shutdown();
        return core::Result<void>::err("ImGui_ImplSDL3_InitForOpenGL failed");
    }
    configureWindowForLiveResize(m_window);
    if ((io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
        ImGuiPlatformIO& platformIo = ImGui::GetPlatformIO();
        sOrigPlatformCreateWindow = platformIo.Platform_CreateWindow;
        sOrigPlatformRenderWindow = platformIo.Platform_RenderWindow;
        platformIo.Platform_CreateWindow = wrappedPlatformCreateWindow;
        platformIo.Platform_RenderWindow = wrappedPlatformRenderWindow;
    }
    if (!ImGui_ImplOpenGL3_Init("#version 410 core")) {
        shutdown();
        return core::Result<void>::err("ImGui_ImplOpenGL3_Init failed");
    }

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
        m_primitiveMeshes[index].upload(generateUnitPrimitiveMesh(primitive));
    }

    m_lineVao.create();
    m_lineVbo.create();
    m_lineBufferCapacity = kInitialLineBufferCapacity;

    glBindVertexArray(m_lineVao.id());
    glBindBuffer(GL_ARRAY_BUFFER, m_lineVbo.id());
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(m_lineBufferCapacity * sizeof(LineVertex)), nullptr,
                 GL_DYNAMIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(LineVertex),
                          reinterpret_cast<const void*>(offsetof(LineVertex, position)));

    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(LineVertex),
                          reinterpret_cast<const void*>(offsetof(LineVertex, color)));

    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    RS_GL_CHECK();
    m_initialized = true;
    return core::Result<void>::ok();
}

void OpenGLBackend::shutdown() {
    // Release all OpenGL objects while the context is still current and alive.
    if (m_glContext != nullptr && m_window != nullptr) {
        SDL_GL_MakeCurrent(m_window, m_glContext);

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
        m_lineBufferCapacity = 0;
        m_imageSlots.clear();
        m_lineScratch.clear();
        m_cageLineScratch.clear();
    }

    if (ImGui::GetCurrentContext() != nullptr) {
        const ImGuiIO& io = ImGui::GetIO();
        if ((io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
            ImGui::DestroyPlatformWindows();
        }
        if (io.BackendRendererUserData != nullptr) {
            ImGui_ImplOpenGL3_Shutdown();
        }
        if (io.BackendPlatformUserData != nullptr) {
            ImGui_ImplSDL3_Shutdown();
        }
        sOrigPlatformCreateWindow = nullptr;
        sOrigPlatformRenderWindow = nullptr;
        ImGui::DestroyContext();
    }

    if (m_glContext != nullptr) {
        SDL_GL_DestroyContext(m_glContext);
        m_glContext = nullptr;
    }

    m_window = nullptr;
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
    SDL_GL_MakeCurrent(m_window, m_glContext);
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
}

void OpenGLBackend::endFrame() {
    if (!m_initialized) {
        return;
    }

    ImGui::Render();

    int pixelWidth = 0;
    int pixelHeight = 0;
    SDL_GetWindowSizeInPixels(m_window, &pixelWidth, &pixelHeight);
    const bool mainVisible = pixelWidth > 0 && pixelHeight > 0 &&
                             (SDL_GetWindowFlags(m_window) & SDL_WINDOW_MINIMIZED) == 0;

    if (mainVisible) {
        SDL_GL_MakeCurrent(m_window, m_glContext);
        flushCurrentGlContextUpdate();
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDisable(GL_SCISSOR_TEST);
        glViewport(0, 0, pixelWidth, pixelHeight);
        glClearColor(0.09f, 0.10f, 0.12f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    }

    // Render independent native OS platform windows (e.g., separate Render Output window).
    const ImGuiIO& io = ImGui::GetIO();
    if ((io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
        SDL_Window* backupWindow = SDL_GL_GetCurrentWindow();
        SDL_GLContext backupContext = SDL_GL_GetCurrentContext();
        ImGui::UpdatePlatformWindows();
        ImGui::RenderPlatformWindowsDefault();
        SDL_GL_MakeCurrent(backupWindow, backupContext);
    }

    if (mainVisible) {
        SDL_GL_SwapWindow(m_window);
    }
}

ViewportTexture OpenGLBackend::renderViewport(const scene::Scene& scene,
                                              const ViewportRenderRequest& request) {
    if (!m_initialized) {
        return {};
    }

    const size_t slot = std::min<size_t>(request.viewportSlot, m_viewportTargets.size() - 1);
    const uint32_t pixelWidth = std::max<uint32_t>(request.pixelWidth, 1);
    const uint32_t pixelHeight = std::max<uint32_t>(request.pixelHeight, 1);

    GlOffscreenTarget& target = m_viewportTargets[slot];
    if (const auto res = target.ensureSize(pixelWidth, pixelHeight); res.isErr()) {
        core::logError("OpenGL", res.error());
        return {};
    }

    pruneMeshCache(scene);
    pruneTextureCache(scene);

    // Explicitly reset all relevant GL pipeline state so ImGui or another viewport cannot leak in.
    glBindFramebuffer(GL_FRAMEBUFFER, target.fboId());
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glViewport(0, 0, static_cast<GLsizei>(pixelWidth), static_cast<GLsizei>(pixelHeight));
    glClearColor(request.clearColor.r, request.clearColor.g, request.clearColor.b, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    const float aspect = static_cast<float>(pixelWidth) / static_cast<float>(pixelHeight);
    const glm::mat4 view = request.camera.viewMatrix();
    const glm::mat4 proj = request.camera.projectionMatrixGL(aspect);
    const glm::mat4 viewProj = proj * view;

    const bool isOrtho = (request.camera.projection == scene::ProjectionType::Orthographic);

    // In Orthographic views (Top, Front, Right), draw the reference grid behind all 3D geometry
    // (like Blender / Maya / Cinema 4D) so grid lines never slice through shaded objects.
    if (request.showGrid && isOrtho) {
        m_lineScratch.clear();
        appendGridLines(m_lineScratch, request.gridPlane, request.camera);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        drawLines(viewProj, m_lineScratch);
        glDepthMask(GL_TRUE);
        glEnable(GL_DEPTH_TEST);
    }

    // Collect up to 8 active scene lights for viewport preview shading.
    std::array<GLint, kMaxPreviewLights> lightTypes{};
    std::array<glm::vec3, kMaxPreviewLights> lightPosDirs{};
    std::array<glm::vec3, kMaxPreviewLights> lightColors{};
    size_t lightCount = 0;
    for (const scene::Light& light : scene.lights()) {
        if (!light.enabled || lightCount >= kMaxPreviewLights) {
            continue;
        }
        if (light.type == scene::LightType::Directional) {
            lightTypes[lightCount] = 1;
            lightPosDirs[lightCount] = light.worldDirection();
        } else {
            lightTypes[lightCount] = 0;
            lightPosDirs[lightCount] = light.transform.position;
        }
        lightColors[lightCount] = light.color * std::max(light.intensity, 0.0f);
        ++lightCount;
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

    glUniformMatrix4fv(locViewProj, 1, GL_FALSE, glm::value_ptr(viewProj));
    glUniform3fv(locCameraPos, 1, glm::value_ptr(request.camera.position));
    const glm::vec3 camForward = request.camera.forward();
    glUniform3fv(locCameraForward, 1, glm::value_ptr(camForward));
    glUniform1i(locIsOrtho,
                request.camera.projection == scene::ProjectionType::Orthographic ? 1 : 0);
    glUniform1i(locAlbedoTex, 0);
    glUniform1i(locHasAlbedoTex, 0);
    glUniform1i(locAlbedoTexIsSrgb, 0);

    const auto lightCountGl = static_cast<GLsizei>(lightCount);
    glUniform1i(glGetUniformLocation(prog, "uLightCount"), lightCountGl);
    if (lightCount > 0) {
        glUniform1iv(glGetUniformLocation(prog, "uLightType[0]"), lightCountGl, lightTypes.data());
        glUniform3fv(glGetUniformLocation(prog, "uLightPosDir[0]"), lightCountGl,
                     glm::value_ptr(lightPosDirs[0]));
        glUniform3fv(glGetUniformLocation(prog, "uLightColorIntensity[0]"), lightCountGl,
                     glm::value_ptr(lightColors[0]));
    }

    const auto drawSceneObjects = [&](bool wireframePass, bool overlayOnShaded) {
        glUniform1i(locWireOverlay, wireframePass ? 1 : 0);
        glActiveTexture(GL_TEXTURE0);
        if (wireframePass) {
            glBindTexture(GL_TEXTURE_2D, 0);
            glUniform1i(locHasAlbedoTex, 0);
            glUniform1i(locAlbedoTexIsSrgb, 0);
        }

        for (const scene::SceneObject& obj : scene.objects()) {
            if (!obj.visible) {
                continue;
            }

            const CachedGlMesh* cachedMesh = nullptr;
            std::shared_ptr<const scene::TriangleMesh> meshAsset;
            size_t primIdx = 0;

            if (obj.primitive == scene::PrimitiveType::Mesh) {
                meshAsset = scene.findMesh(obj.meshId);
                if (!meshAsset || meshAsset->empty()) {
                    continue;
                }
                cachedMesh = getOrUploadMesh(meshAsset);
                if (cachedMesh == nullptr || !cachedMesh->vao.valid() ||
                    cachedMesh->indexCount <= 0) {
                    continue;
                }
            } else {
                primIdx = static_cast<size_t>(obj.primitive);
                if (primIdx >= m_primitiveMeshes.size()) {
                    continue;
                }
            }

            const glm::mat4 model = obj.transform.modelMatrix();
            const glm::mat3 normalMat = obj.transform.normalMatrix();
            const scene::Material& mat = scene.resolveMaterial(obj.materialId);
            const bool selected = request.selection.isObjectSelected(obj.id);

            // Odd negative scale flips triangle winding in screen space; match glFrontFace so
            // gl_FrontFacing agrees with outward normalMatrix directions.
            glFrontFace(glm::determinant(glm::mat3{model}) < 0.0f ? GL_CW : GL_CCW);

            glUniformMatrix4fv(locModel, 1, GL_FALSE, glm::value_ptr(model));
            glUniformMatrix3fv(locNormalMatrix, 1, GL_FALSE, glm::value_ptr(normalMat));
            glUniform3fv(locAlbedo, 1, glm::value_ptr(mat.albedo));
            glUniform3fv(locSpecular, 1, glm::value_ptr(mat.specular));
            glUniform1f(locShininess, mat.shininess);
            const float emissiveStrength =
                std::isfinite(mat.emissiveStrength) ? std::max(mat.emissiveStrength, 0.0f) : 1.0f;
            const glm::vec3 effectiveEmission = mat.emission * emissiveStrength;
            glUniform3fv(locEmission, 1, glm::value_ptr(effectiveEmission));
            glUniform1i(locSelected, selected ? 1 : 0);

            if (wireframePass) {
                glm::vec3 wireColor{0.10f, 0.12f, 0.15f};
                if (selected) {
                    wireColor = glm::vec3{1.0f, 0.64f, 0.18f};
                } else if (!overlayOnShaded) {
                    const glm::vec3 srgbAlbedo =
                        glm::pow(glm::clamp(mat.albedo, 0.0f, 1.0f), glm::vec3{1.0f / 2.2f});
                    wireColor = glm::mix(glm::vec3{0.58f, 0.63f, 0.72f}, srgbAlbedo, 0.45f);
                }
                glUniform3fv(locWireColor, 1, glm::value_ptr(wireColor));
            } else {
                GLuint boundTexId = 0;
                int hasAlbedoTex = 0;
                int albedoTexIsSrgb = 0;
                if (cachedMesh != nullptr && meshAsset->hasTexCoords &&
                    mat.albedoTextureId.valid()) {
                    if (const auto texAsset = scene.findTexture(mat.albedoTextureId);
                        texAsset && texAsset->valid() && !texAsset->isHdr()) {
                        if (const CachedGlTexture* cachedTex = getOrUploadTexture(texAsset);
                            cachedTex != nullptr && cachedTex->texture.valid()) {
                            boundTexId = cachedTex->texture.id();
                            hasAlbedoTex = 1;
                            albedoTexIsSrgb =
                                (texAsset->colorSpace == scene::TextureColorSpace::Srgb) ? 1 : 0;
                        }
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
        }

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, 0);
    };

    switch (request.shadingMode) {
    case ShadingMode::Shaded:
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(1.0f, 1.0f);
        drawSceneObjects(false, false);
        glDisable(GL_POLYGON_OFFSET_FILL);
        break;

    case ShadingMode::Wireframe:
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
        drawSceneObjects(true, false);
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        break;

    case ShadingMode::ShadedWireframe:
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(1.0f, 1.0f);
        drawSceneObjects(false, false);
        glDisable(GL_POLYGON_OFFSET_FILL);

        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
        drawSceneObjects(true, true);
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        break;
    }

    glFrontFace(GL_CCW);
    glUseProgram(0);

    // Build and render editor overlay lines (Perspective 3D grid, light gizmos, camera frustum).
    m_lineScratch.clear();
    m_cageLineScratch.clear();
    if (request.showGrid && !isOrtho) {
        appendGridLines(m_lineScratch, request.gridPlane, request.camera);
    }
    if (request.showLightGizmos) {
        for (const scene::Light& light : scene.lights()) {
            const bool selected = (request.selection.kind == scene::SelectionKind::Light &&
                                   request.selection.id == light.id.value);
            appendLightGizmoLines(m_lineScratch, light, selected);
        }
    }
    if (request.showRenderCameraFrustum) {
        const bool selected = (request.selection.kind == scene::SelectionKind::RenderCamera);
        appendCameraFrustumLines(m_lineScratch, scene.renderCamera(), request.renderCameraAspect,
                                 selected);
    }
    drawLines(viewProj, m_lineScratch);

    // Draw crisp Maya-style accent parametric selection cages on all selected objects in Shaded
    // mode.
    if (request.shadingMode == ShadingMode::Shaded &&
        request.selection.kind == scene::SelectionKind::Object) {
        m_cageLineScratch.clear();
        for (const core::ObjectId oid : request.selection.selectedObjectIds()) {
            if (const auto* selectedObj = scene.findObject(oid);
                selectedObj != nullptr && selectedObj->visible) {
                const scene::Material& mat = scene.resolveMaterial(selectedObj->materialId);
                appendSelectedObjectCageLines(m_cageLineScratch, scene, *selectedObj, mat,
                                              request.camera);
            }
        }
        if (!m_cageLineScratch.empty()) {
            const ImGuiIO& io = ImGui::GetIO();
            const float fbScale =
                (io.DisplayFramebufferScale.x > 0.0f) ? io.DisplayFramebufferScale.x : 1.0f;
            drawThickLines(viewProj, m_cageLineScratch, target.width(), target.height(),
                           1.45f * fbScale);
        }
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    RS_GL_CHECK();

    // OpenGL FBO textures have bottom-left origin; flip V to match ImGui's top-left UVs.
    return ViewportTexture{
        static_cast<ImTextureID>(static_cast<uintptr_t>(target.colorTextureId())),
        glm::vec2{0.0f, 1.0f},
        glm::vec2{1.0f, 0.0f},
    };
}

ViewportTexture OpenGLBackend::updateImageTexture(uint32_t imageSlot, uint32_t width,
                                                  uint32_t height, std::span<const uint8_t> rgba8) {
    if (!m_initialized || width == 0 || height == 0) {
        return {};
    }

    const size_t expectedBytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    if (rgba8.size() < expectedBytes) {
        core::logWarn("OpenGL", "updateImageTexture received undersized RGBA8 buffer");
        return {};
    }

    uint32_t uploadWidth = width;
    uint32_t uploadHeight = height;
    std::vector<uint8_t> previewBuf;
    const uint8_t* uploadData = rgba8.data();

    const uint32_t maxTex = static_cast<uint32_t>(std::max<GLint>(m_maxTextureSize, 1024));
    if (width > maxTex || height > maxTex) {
        const double scale = std::min(static_cast<double>(maxTex) / static_cast<double>(width),
                                      static_cast<double>(maxTex) / static_cast<double>(height));
        uploadWidth = std::clamp<uint32_t>(
            static_cast<uint32_t>(std::floor(static_cast<double>(width) * scale + 0.5)), 1u,
            maxTex);
        uploadHeight = std::clamp<uint32_t>(
            static_cast<uint32_t>(std::floor(static_cast<double>(height) * scale + 0.5)), 1u,
            maxTex);
        previewBuf = downsampleRgba8Area(rgba8, width, height, uploadWidth, uploadHeight);
        uploadData = previewBuf.data();
    }

    CpuImageSlot& slot = m_imageSlots[imageSlot];
    if (!slot.texture.valid()) {
        slot.texture.create();
    }

    GLint prevAlignment = 4;
    glGetIntegerv(GL_UNPACK_ALIGNMENT, &prevAlignment);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    glBindTexture(GL_TEXTURE_2D, slot.texture.id());
    if (slot.width != uploadWidth || slot.height != uploadHeight) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(uploadWidth),
                     static_cast<GLsizei>(uploadHeight), 0, GL_RGBA, GL_UNSIGNED_BYTE, uploadData);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        slot.width = uploadWidth;
        slot.height = uploadHeight;
    } else {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, static_cast<GLsizei>(uploadWidth),
                        static_cast<GLsizei>(uploadHeight), GL_RGBA, GL_UNSIGNED_BYTE, uploadData);
    }
    glGenerateMipmap(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
    glPixelStorei(GL_UNPACK_ALIGNMENT, prevAlignment);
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
    if (!m_initialized || fullWidth == 0 || fullHeight == 0) {
        return {};
    }

    const uint32_t maxTex = static_cast<uint32_t>(std::max<GLint>(m_maxTextureSize, 1024));
    auto it = m_imageSlots.find(imageSlot);
    if (it == m_imageSlots.end() || !it->second.texture.valid() || it->second.width != fullWidth ||
        it->second.height != fullHeight || fullWidth > maxTex || fullHeight > maxTex ||
        dirtyW == 0 || dirtyH == 0 ||
        (dirtyX == 0 && dirtyY == 0 && dirtyW >= fullWidth && dirtyH >= fullHeight)) {
        return updateImageTexture(imageSlot, fullWidth, fullHeight, fullRgba8);
    }

    const size_t expectedBytes =
        static_cast<size_t>(fullWidth) * static_cast<size_t>(fullHeight) * 4u;
    if (fullRgba8.size() < expectedBytes || dirtyX >= fullWidth || dirtyY >= fullHeight) {
        return updateImageTexture(imageSlot, fullWidth, fullHeight, fullRgba8);
    }

    const uint32_t clampedW = std::min(dirtyW, fullWidth - dirtyX);
    const uint32_t clampedH = std::min(dirtyH, fullHeight - dirtyY);

    GLint prevAlignment = 4;
    GLint prevRowLength = 0;
    glGetIntegerv(GL_UNPACK_ALIGNMENT, &prevAlignment);
    glGetIntegerv(GL_UNPACK_ROW_LENGTH, &prevRowLength);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, static_cast<GLint>(fullWidth));

    const uint8_t* subPtr =
        fullRgba8.data() + (static_cast<size_t>(dirtyY) * static_cast<size_t>(fullWidth) +
                            static_cast<size_t>(dirtyX)) *
                               4u;

    CpuImageSlot& slot = it->second;
    glBindTexture(GL_TEXTURE_2D, slot.texture.id());
    glTexSubImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(dirtyX), static_cast<GLint>(dirtyY),
                    static_cast<GLsizei>(clampedW), static_cast<GLsizei>(clampedH), GL_RGBA,
                    GL_UNSIGNED_BYTE, subPtr);
    glGenerateMipmap(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);

    glPixelStorei(GL_UNPACK_ROW_LENGTH, prevRowLength);
    glPixelStorei(GL_UNPACK_ALIGNMENT, prevAlignment);
    RS_GL_CHECK();

    return ViewportTexture{
        static_cast<ImTextureID>(static_cast<uintptr_t>(slot.texture.id())),
        glm::vec2{0.0f, 0.0f},
        glm::vec2{1.0f, 1.0f},
    };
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
        return &it->second;
    }

    const size_t vertexCount = mesh->positions.size();
    const size_t rawIndexCount = (mesh->indices.size() / 3u) * 3u;
    if (vertexCount == 0 || rawIndexCount == 0) {
        return nullptr;
    }

    bool indicesInRange = true;
    for (size_t i = 0; i < rawIndexCount; ++i) {
        if (mesh->indices[i] >= vertexCount) {
            indicesInRange = false;
            break;
        }
    }

    std::vector<uint32_t> sanitizedIndices;
    const uint32_t* indexData = mesh->indices.data();
    size_t indexCount = rawIndexCount;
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

    if (indexCount > static_cast<size_t>(std::numeric_limits<GLsizei>::max())) {
        core::logWarn("OpenGL", "Skipping TriangleMesh exceeding GLsizei index limit");
        return nullptr;
    }

    const bool hasNormals = (mesh->normals.size() == vertexCount);
    const bool hasUvs = (mesh->texCoords.size() == vertexCount);
    std::vector<TexturedMeshVertex> vertices(vertexCount);
    for (size_t i = 0; i < vertexCount; ++i) {
        vertices[i] = TexturedMeshVertex{
            mesh->positions[i],
            hasNormals ? mesh->normals[i] : glm::vec3{0.0f, 1.0f, 0.0f},
            hasUvs ? mesh->texCoords[i] : glm::vec2{0.0f, 0.0f},
        };
    }

    CachedGlMesh& cached = m_meshCache[key];
    cached.vao.create();
    cached.vbo.create();
    cached.ebo.create();
    if (!cached.vao.valid() || !cached.vbo.valid() || !cached.ebo.valid()) {
        cached.vao.reset();
        cached.vbo.reset();
        cached.ebo.reset();
        cached.indexCount = 0;
        cached.sourcePtr = nullptr;
        cached.sourceWeak.reset();
        return nullptr;
    }

    glBindVertexArray(cached.vao.id());

    glBindBuffer(GL_ARRAY_BUFFER, cached.vbo.id());
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(vertices.size() * sizeof(TexturedMeshVertex)),
                 vertices.data(), GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, cached.ebo.id());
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
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);

    cached.indexCount = static_cast<GLsizei>(indexCount);
    cached.sourcePtr = mesh.get();
    cached.sourceWeak = mesh;

    RS_GL_CHECK();
    return &cached;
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
        return &it->second;
    }

    const uint32_t width = texture->width;
    const uint32_t height = texture->height;
    const size_t expectedBytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    if (width == 0 || height == 0 || texture->rgba8.size() < expectedBytes) {
        return nullptr;
    }

    uint32_t uploadWidth = width;
    uint32_t uploadHeight = height;
    std::vector<uint8_t> previewBuf;
    const uint8_t* uploadData = texture->rgba8.data();

    const uint32_t maxTex = static_cast<uint32_t>(std::max<GLint>(m_maxTextureSize, 1024));
    if (width > maxTex || height > maxTex) {
        const double scale = std::min(static_cast<double>(maxTex) / static_cast<double>(width),
                                      static_cast<double>(maxTex) / static_cast<double>(height));
        uploadWidth = std::clamp<uint32_t>(
            static_cast<uint32_t>(std::floor(static_cast<double>(width) * scale + 0.5)), 1u,
            maxTex);
        uploadHeight = std::clamp<uint32_t>(
            static_cast<uint32_t>(std::floor(static_cast<double>(height) * scale + 0.5)), 1u,
            maxTex);
        previewBuf = downsampleRgba8Area(texture->rgba8, width, height, uploadWidth, uploadHeight);
        uploadData = previewBuf.data();
    }

    CachedGlTexture& cached = m_textureCache[key];
    cached.texture.create();
    if (!cached.texture.valid()) {
        cached.sourcePtr = nullptr;
        cached.sourceWeak.reset();
        return nullptr;
    }

    GLint prevAlignment = 4;
    GLint prevRowLength = 0;
    glGetIntegerv(GL_UNPACK_ALIGNMENT, &prevAlignment);
    glGetIntegerv(GL_UNPACK_ROW_LENGTH, &prevRowLength);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, cached.texture.id());
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(uploadWidth),
                 static_cast<GLsizei>(uploadHeight), 0, GL_RGBA, GL_UNSIGNED_BYTE, uploadData);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glGenerateMipmap(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);

    glPixelStorei(GL_UNPACK_ROW_LENGTH, prevRowLength);
    glPixelStorei(GL_UNPACK_ALIGNMENT, prevAlignment);

    cached.sourcePtr = texture.get();
    cached.sourceWeak = texture;

    RS_GL_CHECK();
    return &cached;
}

void OpenGLBackend::pruneMeshCache(const scene::Scene& scene) {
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
        if (liveIt == liveMeshes.end() || liveIt->second != it->second.sourcePtr ||
            it->second.sourceWeak.expired()) {
            it = m_meshCache.erase(it);
        } else {
            ++it;
        }
    }
}

void OpenGLBackend::pruneTextureCache(const scene::Scene& scene) {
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
        if (liveIt == liveTextures.end() || liveIt->second != it->second.sourcePtr ||
            it->second.sourceWeak.expired()) {
            it = m_textureCache.erase(it);
        } else {
            ++it;
        }
    }
}

void OpenGLBackend::appendGridLines(std::vector<LineVertex>& lines, GridPlane plane,
                                    const scene::Camera& camera) const {
    const float viewScale =
        camera.projection == scene::ProjectionType::Orthographic
            ? std::max(camera.orthoHalfHeight, 0.25f)
            : std::clamp(glm::length(camera.position - camera.target), 1.0f, 500.0f);

    float minorStep = 1.0f;
    int halfCells = 40;
    if (viewScale > 160.0f) {
        minorStep = 10.0f;
        halfCells = 50;
    } else if (viewScale > 55.0f) {
        minorStep = 5.0f;
        halfCells = 45;
    } else if (viewScale > 18.0f) {
        minorStep = 2.0f;
        halfCells = 45;
    }
    constexpr int kMajorEvery = 5;

    // Anchor orthographic grids around the panned target (snapped to major lines) so panning
    // never leaves the grid behind; keep perspective grounded near the target too.
    float targetU = 0.0f;
    float targetV = 0.0f;
    switch (plane) {
    case GridPlane::XZ:
        targetU = camera.target.x;
        targetV = camera.target.z;
        break;
    case GridPlane::XY:
        targetU = camera.target.x;
        targetV = camera.target.y;
        break;
    case GridPlane::YZ:
        targetU = camera.target.z;
        targetV = camera.target.y;
        break;
    }

    const float majorStep = minorStep * static_cast<float>(kMajorEvery);
    const int centerUCell =
        static_cast<int>(std::clamp(std::round(targetU / majorStep), -100000.0f, 100000.0f)) *
        kMajorEvery;
    const int centerVCell =
        static_cast<int>(std::clamp(std::round(targetV / majorStep), -100000.0f, 100000.0f)) *
        kMajorEvery;

    const int minU = centerUCell - halfCells;
    const int maxU = centerUCell + halfCells;
    const int minV = centerVCell - halfCells;
    const int maxV = centerVCell + halfCells;

    const float uMinWorld = static_cast<float>(minU) * minorStep;
    const float uMaxWorld = static_cast<float>(maxU) * minorStep;
    const float vMinWorld = static_cast<float>(minV) * minorStep;
    const float vMaxWorld = static_cast<float>(maxV) * minorStep;

    const glm::vec3 minorColor{0.20f, 0.22f, 0.26f};
    const glm::vec3 majorColor{0.30f, 0.33f, 0.40f};
    const glm::vec3 axisXColor{0.82f, 0.26f, 0.28f};
    const glm::vec3 axisYColor{0.28f, 0.78f, 0.35f};
    const glm::vec3 axisZColor{0.28f, 0.54f, 0.92f};

    glm::vec3 axisUColor = axisXColor;
    glm::vec3 axisVColor = axisZColor;
    switch (plane) {
    case GridPlane::XZ:
        axisUColor = axisXColor;
        axisVColor = axisZColor;
        break;
    case GridPlane::XY:
        axisUColor = axisXColor;
        axisVColor = axisYColor;
        break;
    case GridPlane::YZ:
        axisUColor = axisZColor;
        axisVColor = axisYColor;
        break;
    }

    // Lines parallel to V axis (constant U)
    for (int iu = minU; iu <= maxU; ++iu) {
        if (iu == 0) {
            continue;
        }
        const float u = static_cast<float>(iu) * minorStep;
        const glm::vec3 color = (iu % kMajorEvery == 0) ? majorColor : minorColor;
        pushLine(lines, mapGridPoint(plane, u, vMinWorld), mapGridPoint(plane, u, vMaxWorld),
                 color);
    }

    // Lines parallel to U axis (constant V)
    for (int iv = minV; iv <= maxV; ++iv) {
        if (iv == 0) {
            continue;
        }
        const float v = static_cast<float>(iv) * minorStep;
        const glm::vec3 color = (iv % kMajorEvery == 0) ? majorColor : minorColor;
        pushLine(lines, mapGridPoint(plane, uMinWorld, v), mapGridPoint(plane, uMaxWorld, v),
                 color);
    }

    // Crisp colored world axes whenever they intersect the visible grid span.
    if (minV <= 0 && maxV >= 0) {
        pushLine(lines, mapGridPoint(plane, uMinWorld, 0.0f), mapGridPoint(plane, uMaxWorld, 0.0f),
                 axisUColor);
    }
    if (minU <= 0 && maxU >= 0) {
        pushLine(lines, mapGridPoint(plane, 0.0f, vMinWorld), mapGridPoint(plane, 0.0f, vMaxWorld),
                 axisVColor);
    }
}

void OpenGLBackend::appendLightGizmoLines(std::vector<LineVertex>& lines, const scene::Light& light,
                                          bool selected) const {
    glm::vec3 color{0.42f, 0.44f, 0.48f};
    if (selected) {
        color = glm::vec3{1.0f, 0.80f, 0.20f};
    } else if (light.enabled) {
        const glm::vec3 srgbLight =
            glm::pow(glm::clamp(light.color, 0.0f, 1.0f), glm::vec3{1.0f / 2.2f});
        color = glm::mix(glm::vec3{0.35f}, srgbLight, 0.85f);
    }

    const glm::vec3 p = light.transform.position;
    constexpr float kRadius = 0.22f;

    switch (light.type) {
    case scene::LightType::Point: {
        pushOctahedron(lines, p, kRadius, color);
        constexpr float kRayInner = kRadius * 1.15f;
        constexpr float kRayOuter = kRadius * 1.75f;
        const std::array<glm::vec3, 6> axes = {{
            {1.0f, 0.0f, 0.0f},
            {-1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, -1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
            {0.0f, 0.0f, -1.0f},
        }};
        for (const glm::vec3& axis : axes) {
            pushLine(lines, p + axis * kRayInner, p + axis * kRayOuter, color);
        }
        break;
    }

    case scene::LightType::Directional: {
        pushOctahedron(lines, p, kRadius, color);
        const glm::vec3 dir = light.worldDirection();
        const glm::vec3 ref =
            std::abs(dir.y) < 0.95f ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{1.0f, 0.0f, 0.0f};
        const glm::vec3 tangent = glm::normalize(glm::cross(dir, ref));
        const glm::vec3 bitangent = glm::normalize(glm::cross(dir, tangent));

        const glm::vec3 tip = p + dir * 1.25f;
        const glm::vec3 headBase = tip - dir * 0.24f;
        pushLine(lines, p, tip, color);
        pushLine(lines, tip, headBase + tangent * 0.10f, color);
        pushLine(lines, tip, headBase - tangent * 0.10f, color);
        pushLine(lines, tip, headBase + bitangent * 0.10f, color);
        pushLine(lines, tip, headBase - bitangent * 0.10f, color);

        // Two subtle parallel rays reinforce that directional lights cast parallel illumination.
        const glm::vec3 rayColor = color * 0.75f;
        for (const float sign : {-1.0f, 1.0f}) {
            const glm::vec3 offset = tangent * (0.22f * sign);
            pushLine(lines, p + offset + dir * 0.25f, p + offset + dir * 0.90f, rayColor);
        }
        break;
    }

    case scene::LightType::Area: {
        const glm::vec3 dir = light.worldDirection();
        const glm::vec3 right = light.worldRight();
        const glm::vec3 up = light.worldUp();
        const float halfW =
            0.5f * (std::isfinite(light.width) ? std::max(0.01f, light.width) : 2.0f);
        const float halfH =
            0.5f * (std::isfinite(light.height) ? std::max(0.01f, light.height) : 2.0f);

        const glm::vec3 c0 = p - right * halfW - up * halfH;
        const glm::vec3 c1 = p + right * halfW - up * halfH;
        const glm::vec3 c2 = p + right * halfW + up * halfH;
        const glm::vec3 c3 = p - right * halfW + up * halfH;

        // Exact width x height rectangular softbox frame
        pushLine(lines, c0, c1, color);
        pushLine(lines, c1, c2, color);
        pushLine(lines, c2, c3, color);
        pushLine(lines, c3, c0, color);

        // Subtle diagonal crossbars inside the softbox
        const glm::vec3 crossbarColor = color * 0.65f;
        pushLine(lines, c0, c2, crossbarColor);
        pushLine(lines, c1, c3, crossbarColor);

        // Compact center marker so small softboxes stay clearly legible from any view
        const float centerMark = std::clamp(std::min(halfW, halfH) * 0.16f, 0.04f, 0.12f);
        pushOctahedron(lines, p, centerMark, color);

        // Crisp emission normal arrow along worldDirection()
        const float arrowLen = std::clamp(std::max(halfW, halfH) * 0.75f, 0.65f, 1.50f);
        const float headLen = arrowLen * 0.22f;
        const float headWidth = arrowLen * 0.09f;
        const glm::vec3 tip = p + dir * arrowLen;
        const glm::vec3 headBase = tip - dir * headLen;
        pushLine(lines, p, tip, color);
        pushLine(lines, tip, headBase + right * headWidth, color);
        pushLine(lines, tip, headBase - right * headWidth, color);
        pushLine(lines, tip, headBase + up * headWidth, color);
        pushLine(lines, tip, headBase - up * headWidth, color);

        // Shorter reverse normal arrow when double-sided emission is active
        if (light.doubleSided) {
            const glm::vec3 backColor = color * 0.80f;
            const float backLen = arrowLen * 0.62f;
            const float backHeadLen = backLen * 0.25f;
            const float backHeadWidth = backLen * 0.10f;
            const glm::vec3 backTip = p - dir * backLen;
            const glm::vec3 backHeadBase = backTip + dir * backHeadLen;
            pushLine(lines, p, backTip, backColor);
            pushLine(lines, backTip, backHeadBase + right * backHeadWidth, backColor);
            pushLine(lines, backTip, backHeadBase - right * backHeadWidth, backColor);
            pushLine(lines, backTip, backHeadBase + up * backHeadWidth, backColor);
            pushLine(lines, backTip, backHeadBase - up * backHeadWidth, backColor);
        }
        break;
    }
    }
}

void OpenGLBackend::appendCameraFrustumLines(std::vector<LineVertex>& lines,
                                             const scene::Camera& renderCamera, float aspect,
                                             bool selected) const {
    const glm::vec3 color =
        selected ? glm::vec3{1.0f, 0.82f, 0.22f} : glm::vec3{0.28f, 0.80f, 0.95f};
    const glm::vec3 rayColor = color * 0.75f;
    const float safeAspect = aspect > 1e-4f ? aspect : (16.0f / 9.0f);

    const auto corners = renderCamera.frustumCornersWorld(safeAspect, 0.25f, 2.2f);
    const glm::vec3 pos = renderCamera.position;

    // Small marker at the camera eye so it remains visible from every orthographic angle.
    pushOctahedron(lines, pos, 0.10f, color);

    // Near plane rectangle (BL, BR, TR, TL)
    pushLine(lines, corners[0], corners[1], color);
    pushLine(lines, corners[1], corners[2], color);
    pushLine(lines, corners[2], corners[3], color);
    pushLine(lines, corners[3], corners[0], color);

    // Far plane rectangle
    pushLine(lines, corners[4], corners[5], color);
    pushLine(lines, corners[5], corners[6], color);
    pushLine(lines, corners[6], corners[7], color);
    pushLine(lines, corners[7], corners[4], color);

    // Connecting frustum edges
    pushLine(lines, corners[0], corners[4], color);
    pushLine(lines, corners[1], corners[5], color);
    pushLine(lines, corners[2], corners[6], color);
    pushLine(lines, corners[3], corners[7], color);

    // Camera origin rays to the near plane corners
    for (size_t i = 0; i < 4; ++i) {
        pushLine(lines, pos, corners[i], rayColor);
    }

    // "Up" indicator triangle perched above the top near edge (TL=3, TR=2)
    const glm::vec3 topEdge = corners[2] - corners[3];
    const float topWidth = glm::length(topEdge);
    if (topWidth > 1e-4f) {
        const glm::vec3 topMid = 0.5f * (corners[2] + corners[3]);
        const glm::vec3 rightDir = topEdge / topWidth;
        const glm::vec3 upDir = renderCamera.orthoUp();

        const glm::vec3 baseOffset = upDir * (0.06f * topWidth);
        const glm::vec3 triLeft = topMid - rightDir * (0.25f * topWidth) + baseOffset;
        const glm::vec3 triRight = topMid + rightDir * (0.25f * topWidth) + baseOffset;
        const glm::vec3 triApex = topMid + upDir * (0.34f * topWidth) + baseOffset;

        pushLine(lines, triLeft, triRight, color);
        pushLine(lines, triRight, triApex, color);
        pushLine(lines, triApex, triLeft, color);
    }
}

void OpenGLBackend::appendSelectedObjectCageLines(std::vector<LineVertex>& lines,
                                                  const scene::Scene& scene,
                                                  const scene::SceneObject& obj,
                                                  const scene::Material& mat,
                                                  const scene::Camera& camera) const {
    const glm::mat4 model = obj.transform.modelMatrix();
    const auto toWorld = [&](float x, float y, float z) noexcept -> glm::vec3 {
        return glm::vec3{model * glm::vec4{x, y, z, 1.0f}};
    };

    // Classic Maya active-selection accent: crisp emerald green (switches cleanly to bright cyan
    // when the object's own albedo is greenish so every material has unmistakable contrast and
    // never clashes with the dark viewport grid).
    const glm::vec3 clampedAlbedo = glm::clamp(mat.albedo, 0.0f, 1.0f);
    const bool greenSurface =
        (clampedAlbedo.g > clampedAlbedo.r + 0.08f) && (clampedAlbedo.g > clampedAlbedo.b + 0.04f);
    const glm::vec3 kPrimary =
        greenSurface ? glm::vec3{0.08f, 0.72f, 1.00f} : glm::vec3{0.10f, 0.86f, 0.46f};
    const glm::vec3 kSecondary =
        greenSurface ? glm::vec3{0.06f, 0.56f, 0.86f} : glm::vec3{0.08f, 0.68f, 0.36f};

    const auto pushLocalLine = [&](const glm::vec3& a, const glm::vec3& b, const glm::vec3& color) {
        pushLine(lines, toWorld(a.x, a.y, a.z), toWorld(b.x, b.y, b.z), color);
    };

    const auto pushLocalCircle = [&](const glm::vec3& center, const glm::vec3& axisU,
                                     const glm::vec3& axisV, float radius, int segments,
                                     const glm::vec3& color) {
        glm::vec3 prev = center + axisU * radius;
        for (int s = 1; s <= segments; ++s) {
            const float ang =
                (2.0f * core::kPi * static_cast<float>(s)) / static_cast<float>(segments);
            const glm::vec3 cur = center + (axisU * std::cos(ang) + axisV * std::sin(ang)) * radius;
            pushLocalLine(prev, cur, color);
            prev = cur;
        }
    };

    switch (obj.primitive) {
    case scene::PrimitiveType::Box: {
        constexpr float h = 0.5015f;
        // Keep bottom y flush at -0.4995 so a box resting on y=0 never clips beneath Ground Plane.
        constexpr float yBot = -0.4995f;
        constexpr float yTop = 0.5010f;
        const std::array<glm::vec3, 8> c = {{
            {-h, yBot, -h},
            {h, yBot, -h},
            {h, yBot, h},
            {-h, yBot, h},
            {-h, yTop, -h},
            {h, yTop, -h},
            {h, yTop, h},
            {-h, yTop, h},
        }};
        // 12 crisp outer edges
        for (int i = 0; i < 4; ++i) {
            const int next = (i + 1) % 4;
            pushLocalLine(c[static_cast<size_t>(i)], c[static_cast<size_t>(next)], kPrimary);
            pushLocalLine(c[static_cast<size_t>(i + 4)], c[static_cast<size_t>(next + 4)],
                          kPrimary);
            pushLocalLine(c[static_cast<size_t>(i)], c[static_cast<size_t>(i + 4)], kPrimary);
        }
        // Clean 2x2 center crosshairs on all 6 faces (3 orthogonal loops: x=0, y=0, z=0) so Top,
        // Front, Right, and Perspective views clearly show interior structure and rotation.
        pushLocalLine({0, yBot, -h}, {0, yBot, h}, kSecondary);
        pushLocalLine({0, yTop, -h}, {0, yTop, h}, kSecondary);
        pushLocalLine({0, yBot, -h}, {0, yTop, -h}, kSecondary);
        pushLocalLine({0, yBot, h}, {0, yTop, h}, kSecondary);

        pushLocalLine({-h, 0, -h}, {h, 0, -h}, kSecondary);
        pushLocalLine({h, 0, -h}, {h, 0, h}, kSecondary);
        pushLocalLine({h, 0, h}, {-h, 0, h}, kSecondary);
        pushLocalLine({-h, 0, h}, {-h, 0, -h}, kSecondary);

        pushLocalLine({-h, yBot, 0}, {h, yBot, 0}, kSecondary);
        pushLocalLine({-h, yTop, 0}, {h, yTop, 0}, kSecondary);
        pushLocalLine({-h, yBot, 0}, {-h, yTop, 0}, kSecondary);
        pushLocalLine({h, yBot, 0}, {h, yTop, 0}, kSecondary);
        break;
    }

    case scene::PrimitiveType::Plane: {
        constexpr float h = 0.5f;
        // Offset a hair toward the camera along the plane's local Y normal so lines stay 100%
        // unbroken across large maximized ortho planes without z-fighting.
        const glm::vec3 planeNormalWorld = glm::normalize(glm::vec3{model[1]});
        const glm::vec3 toCam = (camera.projection == scene::ProjectionType::Orthographic)
                                    ? (-camera.forward())
                                    : (camera.position - glm::vec3{model[3]});
        const float yBias = (glm::dot(planeNormalWorld, toCam) >= 0.0f) ? 0.001f : -0.001f;

        // Dynamic subdivision density scaled independently to X and Z world dimensions (~1 cell per
        // 1.75 m, clamped to 2..16 divisions per axis) so small quads stay minimal, a 14m floor
        // gets a crisp ~8x8 square grid, and non-uniform rectangles keep clean square cells.
        const float worldSpanX = glm::length(glm::vec3{model[0]});
        const float worldSpanZ = glm::length(glm::vec3{model[2]});
        constexpr float kTargetCellMeters = 1.75f;
        const int divsX =
            std::clamp(static_cast<int>(std::lround(worldSpanX / kTargetCellMeters)), 2, 16);
        const int divsZ =
            std::clamp(static_cast<int>(std::lround(worldSpanZ / kTargetCellMeters)), 2, 16);

        // Crisp outer border
        pushLocalLine({-h, yBias, -h}, {h, yBias, -h}, kPrimary);
        pushLocalLine({h, yBias, -h}, {h, yBias, h}, kPrimary);
        pushLocalLine({h, yBias, h}, {-h, yBias, h}, kPrimary);
        pushLocalLine({-h, yBias, h}, {-h, yBias, -h}, kPrimary);

        // Dynamic interior quad lines
        for (int ix = 1; ix < divsX; ++ix) {
            const float x = -h + (static_cast<float>(ix) / static_cast<float>(divsX)) * (2.0f * h);
            pushLocalLine({x, yBias, -h}, {x, yBias, h}, kSecondary);
        }
        for (int iz = 1; iz < divsZ; ++iz) {
            const float z = -h + (static_cast<float>(iz) / static_cast<float>(divsZ)) * (2.0f * h);
            pushLocalLine({-h, yBias, z}, {h, yBias, z}, kSecondary);
        }
        break;
    }

    case scene::PrimitiveType::Sphere: {
        // Slight radial pad (0.502 vs 0.500) prevents 48-seg chords from dipping inside mesh.
        constexpr float r = 0.502f;
        constexpr int kSegs = 48;
        // 3 primary orthogonal great circles (XY, YZ, XZ equator)
        pushLocalCircle({0, 0, 0}, {1, 0, 0}, {0, 0, 1}, r, kSegs, kPrimary);
        pushLocalCircle({0, 0, 0}, {1, 0, 0}, {0, 1, 0}, r, kSegs, kPrimary);
        pushLocalCircle({0, 0, 0}, {0, 0, 1}, {0, 1, 0}, r, kSegs, kPrimary);
        // 2 diagonal meridians + 2 mid-latitude parallels so rotation is obvious from every view
        constexpr float kInvSqrt2 = 0.70710678f;
        pushLocalCircle({0, 0, 0}, {kInvSqrt2, 0, kInvSqrt2}, {0, 1, 0}, r, kSegs, kSecondary);
        pushLocalCircle({0, 0, 0}, {kInvSqrt2, 0, -kInvSqrt2}, {0, 1, 0}, r, kSegs, kSecondary);
        constexpr float latY = 0.251f;
        const float latR = std::sqrt(r * r - latY * latY);
        pushLocalCircle({0, latY, 0}, {1, 0, 0}, {0, 0, 1}, latR, kSegs, kSecondary);
        pushLocalCircle({0, -latY, 0}, {1, 0, 0}, {0, 0, 1}, latR, kSegs, kSecondary);
        break;
    }

    case scene::PrimitiveType::Cylinder: {
        constexpr float r = 0.503f;
        constexpr float yBot = -0.4995f;
        constexpr float yTop = 0.5010f;
        constexpr int kSegs = 48;
        // Top, bottom, and equator circles
        pushLocalCircle({0, yTop, 0}, {1, 0, 0}, {0, 0, 1}, r, kSegs, kPrimary);
        pushLocalCircle({0, yBot, 0}, {1, 0, 0}, {0, 0, 1}, r, kSegs, kPrimary);
        pushLocalCircle({0, 0, 0}, {1, 0, 0}, {0, 0, 1}, r, kSegs, kSecondary);
        // 8 clean vertical ribs
        for (int i = 0; i < 8; ++i) {
            const float ang = (2.0f * core::kPi * static_cast<float>(i)) / 8.0f;
            const float x = std::cos(ang) * r;
            const float z = std::sin(ang) * r;
            pushLocalLine({x, yBot, z}, {x, yTop, z}, (i % 2 == 0) ? kPrimary : kSecondary);
        }
        // Cap diameter crosshairs so Y-axis spin is unmistakable in Top orthographic view
        pushLocalLine({-r, yTop, 0}, {r, yTop, 0}, kSecondary);
        pushLocalLine({0, yTop, -r}, {0, yTop, r}, kSecondary);
        pushLocalLine({-r, yBot, 0}, {r, yBot, 0}, kSecondary);
        pushLocalLine({0, yBot, -r}, {0, yBot, r}, kSecondary);
        break;
    }

    case scene::PrimitiveType::Cone: {
        constexpr float r = 0.504f;
        // Keep base y slightly above -0.5 so a cone resting on Ground Plane (y=0) stays visible in
        // Top and Perspective views instead of being depth-occluded beneath the floor.
        constexpr float yBot = -0.499f;
        constexpr float yTop = 0.502f;
        constexpr int kSegs = 48;
        const glm::vec3 apex{0.0f, yTop, 0.0f};
        // Base circle + mid-height circle
        pushLocalCircle({0, yBot, 0}, {1, 0, 0}, {0, 0, 1}, r, kSegs, kPrimary);
        pushLocalCircle({0, 0.0f, 0}, {1, 0, 0}, {0, 0, 1}, r * 0.5f, kSegs, kSecondary);
        // 8 slant ribs from base to apex (clearly show spin in Top & side views)
        for (int i = 0; i < 8; ++i) {
            const float ang = (2.0f * core::kPi * static_cast<float>(i)) / 8.0f;
            const float x = std::cos(ang) * r;
            const float z = std::sin(ang) * r;
            pushLocalLine({x, yBot, z}, apex, (i % 2 == 0) ? kPrimary : kSecondary);
        }
        // Base crosshairs
        pushLocalLine({-r, yBot, 0}, {r, yBot, 0}, kSecondary);
        pushLocalLine({0, yBot, -r}, {0, yBot, r}, kSecondary);
        break;
    }

    case scene::PrimitiveType::Mesh: {
        const auto mesh = scene.findMesh(obj.meshId);
        if (!mesh || mesh->empty() || !mesh->localBounds.valid()) {
            break;
        }
        const glm::vec3 extents = mesh->localBounds.extents();
        const float maxExtent = std::max({extents.x, extents.y, extents.z});
        // Subtle outward extent padding keeps the 12-edge local AABB cage cleanly visible over
        // coplanar outer faces without z-fighting, while keeping bottom edges flush on non-flat
        // meshes so models resting on y=0 never clip beneath the Ground Plane.
        const float pad = std::max(maxExtent * 0.002f, 1e-4f);
        const float xMin = mesh->localBounds.min.x - pad;
        const float xMax = mesh->localBounds.max.x + pad;
        const float zMin = mesh->localBounds.min.z - pad;
        const float zMax = mesh->localBounds.max.z + pad;
        const float yBot = (extents.y > pad * 2.0f) ? (mesh->localBounds.min.y + pad * 0.25f)
                                                    : (mesh->localBounds.min.y - pad);
        const float yTop = mesh->localBounds.max.y + pad;

        const std::array<glm::vec3, 8> c = {{
            {xMin, yBot, zMin},
            {xMax, yBot, zMin},
            {xMax, yBot, zMax},
            {xMin, yBot, zMax},
            {xMin, yTop, zMin},
            {xMax, yTop, zMin},
            {xMax, yTop, zMax},
            {xMin, yTop, zMax},
        }};
        for (int i = 0; i < 4; ++i) {
            const int next = (i + 1) % 4;
            pushLocalLine(c[static_cast<size_t>(i)], c[static_cast<size_t>(next)], kPrimary);
            pushLocalLine(c[static_cast<size_t>(i + 4)], c[static_cast<size_t>(next + 4)],
                          kPrimary);
            pushLocalLine(c[static_cast<size_t>(i)], c[static_cast<size_t>(i + 4)], kPrimary);
        }
        break;
    }
    }
}

void OpenGLBackend::drawLines(const glm::mat4& viewProj, const std::vector<LineVertex>& lines) {
    if (lines.empty() || !m_lineShader.valid() || !m_lineVao.valid() || !m_lineVbo.valid()) {
        return;
    }

    glBindBuffer(GL_ARRAY_BUFFER, m_lineVbo.id());
    if (lines.size() > m_lineBufferCapacity) {
        m_lineBufferCapacity = std::max(lines.size(), m_lineBufferCapacity * 2);
        glBufferData(GL_ARRAY_BUFFER,
                     static_cast<GLsizeiptr>(m_lineBufferCapacity * sizeof(LineVertex)), nullptr,
                     GL_DYNAMIC_DRAW);
    }
    glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(lines.size() * sizeof(LineVertex)),
                    lines.data());
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glUseProgram(m_lineShader.id());
    const GLint locViewProj = glGetUniformLocation(m_lineShader.id(), "uViewProj");
    glUniformMatrix4fv(locViewProj, 1, GL_FALSE, glm::value_ptr(viewProj));

    glBindVertexArray(m_lineVao.id());
    glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(lines.size()));
    glBindVertexArray(0);
    glUseProgram(0);
}

void OpenGLBackend::drawThickLines(const glm::mat4& viewProj, const std::vector<LineVertex>& lines,
                                   uint32_t viewportWidth, uint32_t viewportHeight,
                                   float lineWidthPx) {
    if (lines.empty() || !m_thickLineShader.valid() || !m_lineVao.valid() || !m_lineVbo.valid() ||
        viewportWidth == 0u || viewportHeight == 0u) {
        return;
    }

    glBindBuffer(GL_ARRAY_BUFFER, m_lineVbo.id());
    if (lines.size() > m_lineBufferCapacity) {
        m_lineBufferCapacity = std::max(lines.size(), m_lineBufferCapacity * 2);
        glBufferData(GL_ARRAY_BUFFER,
                     static_cast<GLsizeiptr>(m_lineBufferCapacity * sizeof(LineVertex)), nullptr,
                     GL_DYNAMIC_DRAW);
    }
    glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(lines.size() * sizeof(LineVertex)),
                    lines.data());
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glDisable(GL_CULL_FACE);
    glDepthFunc(GL_LEQUAL);
    glUseProgram(m_thickLineShader.id());
    glUniformMatrix4fv(glGetUniformLocation(m_thickLineShader.id(), "uViewProj"), 1, GL_FALSE,
                       glm::value_ptr(viewProj));
    glUniform2f(glGetUniformLocation(m_thickLineShader.id(), "uViewportSize"),
                static_cast<float>(viewportWidth), static_cast<float>(viewportHeight));
    glUniform1f(glGetUniformLocation(m_thickLineShader.id(), "uLineWidthPx"), lineWidthPx);

    glBindVertexArray(m_lineVao.id());
    glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(lines.size()));
    glBindVertexArray(0);
    glUseProgram(0);
    glDepthFunc(GL_LESS);
}

} // namespace rs::gfx::opengl
