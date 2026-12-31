#include "gfx/backends/opengl/opengl_backend.hpp"

#include "core/log.hpp"
#include "gfx/backends/opengl/gl_live_resize.hpp"
#include "gfx/image_utils.hpp"
#include "gfx/imgui_setup.hpp"
#include "gfx/primitive_geometry.hpp"

#include <algorithm>
#include <array>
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

    rs::gfx::initStudioImGuiContext(window);

    if (!ImGui_ImplSDL3_InitForOpenGL(window, m_glContext)) {
        shutdown();
        return core::Result<void>::err("ImGui_ImplSDL3_InitForOpenGL failed");
    }
    configureWindowForLiveResize(m_window);
    if ((ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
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
        m_primitiveMeshes[index].upload(rs::gfx::generateUnitPrimitiveMesh(primitive));
    }

    m_lineVao.create();
    m_lineVbo.create();
    m_lineBufferCapacity = kInitialLineBufferCapacity;

    glBindVertexArray(m_lineVao.id());
    glBindBuffer(GL_ARRAY_BUFFER, m_lineVbo.id());
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(m_lineBufferCapacity * sizeof(LineVertex)), nullptr,
                 GL_DYNAMIC_DRAW);

    const auto lineStride = static_cast<GLsizei>(sizeof(LineVertex));
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, lineStride,
                          reinterpret_cast<const void*>(offsetof(LineVertex, position)));

    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, lineStride,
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
    }
    m_drawList.clear();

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

    buildViewportDrawList(scene, request, m_drawList);

    const size_t slot = std::min<size_t>(request.viewportSlot, m_viewportTargets.size() - 1);
    const uint32_t pixelWidth = std::max<uint32_t>(m_drawList.pixelWidth, 1);
    const uint32_t pixelHeight = std::max<uint32_t>(m_drawList.pixelHeight, 1);

    GlOffscreenTarget& target = m_viewportTargets[slot];
    if (const auto res = target.ensureSize(pixelWidth, pixelHeight); res.isErr()) {
        core::logError("OpenGL", res.error());
        m_drawList.clear();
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
    glClearColor(m_drawList.clearColor.r, m_drawList.clearColor.g, m_drawList.clearColor.b, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    const glm::mat4 viewProj =
        request.camera.projectionMatrixGL(m_drawList.aspect) * request.camera.viewMatrix();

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

    glUniformMatrix4fv(locViewProj, 1, GL_FALSE, glm::value_ptr(viewProj));
    glUniform3fv(locCameraPos, 1, glm::value_ptr(m_drawList.cameraPos));
    glUniform3fv(locCameraForward, 1, glm::value_ptr(m_drawList.cameraForward));
    glUniform1i(locIsOrtho, m_drawList.isOrtho ? 1 : 0);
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

    const auto drawMeshItems = [&](bool wireframePass, bool overlayOnShaded) {
        glUniform1i(locWireOverlay, wireframePass ? 1 : 0);
        glActiveTexture(GL_TEXTURE0);
        if (wireframePass) {
            glBindTexture(GL_TEXTURE_2D, 0);
            glUniform1i(locHasAlbedoTex, 0);
            glUniform1i(locAlbedoTexIsSrgb, 0);
        }

        for (const MeshDrawItem& item : m_drawList.meshItems) {
            const CachedGlMesh* cachedMesh = nullptr;
            size_t primIdx = 0;

            if (item.primitive == scene::PrimitiveType::Mesh) {
                if (!item.mesh || item.mesh->empty()) {
                    continue;
                }
                cachedMesh = getOrUploadMesh(item.mesh);
                if (cachedMesh == nullptr || !cachedMesh->vao.valid() ||
                    cachedMesh->indexCount <= 0) {
                    continue;
                }
            } else {
                primIdx = static_cast<size_t>(item.primitive);
                if (primIdx >= m_primitiveMeshes.size()) {
                    continue;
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
                        albedoTexIsSrgb = item.albedoTextureIsSrgb ? 1 : 0;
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

    const uint32_t maxTex = static_cast<uint32_t>(std::max<GLint>(m_maxTextureSize, 1024));
    const TextureDimensions targetDims = rs::gfx::computeClampedTextureSize(width, height, maxTex);
    const uint32_t uploadWidth = targetDims.width;
    const uint32_t uploadHeight = targetDims.height;

    std::vector<uint8_t> previewBuf;
    const uint8_t* uploadData = rgba8.data();
    if (uploadWidth != width || uploadHeight != height) {
        previewBuf = rs::gfx::downsampleRgba8Area(rgba8, width, height, uploadWidth, uploadHeight);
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

    const uint32_t maxTex = static_cast<uint32_t>(std::max<GLint>(m_maxTextureSize, 1024));
    const TextureDimensions targetDims = rs::gfx::computeClampedTextureSize(width, height, maxTex);
    const uint32_t uploadWidth = targetDims.width;
    const uint32_t uploadHeight = targetDims.height;

    std::vector<uint8_t> previewBuf;
    const uint8_t* uploadData = texture->rgba8.data();
    if (uploadWidth != width || uploadHeight != height) {
        previewBuf =
            rs::gfx::downsampleRgba8Area(texture->rgba8, width, height, uploadWidth, uploadHeight);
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

std::unique_ptr<IViewportBackend> createOpenGLBackend() {
    return std::make_unique<OpenGLBackend>();
}

} // namespace rs::gfx::opengl
