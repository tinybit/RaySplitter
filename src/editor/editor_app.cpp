#include "editor/editor_app.hpp"

#include "core/log.hpp"
#include "gfx/imgui_setup.hpp"
#include "io/gltf_export.hpp"
#include "io/mesh_import.hpp"
#include "io/scene_archive.hpp"
#include "io/texture_io.hpp"
#include "scene/light.hpp"
#include "scene/primitive.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <imgui.h>
#include <imgui_internal.h>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rs::editor {

namespace {

constexpr int kDefaultWindowWidth = 1440;
constexpr int kDefaultWindowHeight = 900;
constexpr int kMinWindowWidth = 960;
constexpr int kMinWindowHeight = 600;
constexpr float kTopToolbarHeight = 34.0f;

enum class ToolbarIcon {
    Select,
    Move,
    Rotate,
    Scale,
    SpaceWorld,
    SpaceLocal,
    Snap,
    Maximize,
    QuadView,
    ResetViews,
    SidebarLeft,
    SidebarRight,
};

bool drawToolbarIconButton(const char* id, ToolbarIcon icon, bool active, const char* tooltip) {
    constexpr ImVec2 kBtnSize(28.0f, 24.0f);
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.46f, 0.82f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.54f, 0.90f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.18f, 0.40f, 0.74f, 1.0f));
    }

    const bool clicked = ImGui::Button(id, kBtnSize);
    const ImVec2 rMin = ImGui::GetItemRectMin();
    const ImVec2 rMax = ImGui::GetItemRectMax();
    const float cx = std::floor((rMin.x + rMax.x) * 0.5f) + 0.5f;
    const float cy = std::floor((rMin.y + rMax.y) * 0.5f) + 0.5f;

    const ImU32 col = active ? IM_COL32(255, 255, 255, 255) : ImGui::GetColorU32(ImGuiCol_Text);
    ImDrawList* dl = ImGui::GetWindowDrawList();

    switch (icon) {
    case ToolbarIcon::Select: {
        // Classic crisp cursor pointer arrow
        const std::array<ImVec2, 7> pts = {{
            {cx - 4.0f, cy - 6.0f},
            {cx - 4.0f, cy + 5.0f},
            {cx - 1.2f, cy + 2.4f},
            {cx + 1.0f, cy + 6.2f},
            {cx + 2.8f, cy + 5.3f},
            {cx + 0.6f, cy + 1.6f},
            {cx + 4.2f, cy + 1.6f},
        }};
        dl->AddPolyline(pts.data(), static_cast<int>(pts.size()), col, ImDrawFlags_Closed, 1.5f);
        break;
    }
    case ToolbarIcon::Move: {
        // Crisp 4-way directional arrows
        constexpr float kArm = 5.5f;
        constexpr float kHead = 2.6f;
        dl->AddLine(ImVec2(cx - kArm, cy), ImVec2(cx + kArm, cy), col, 1.5f);
        dl->AddLine(ImVec2(cx, cy - kArm), ImVec2(cx, cy + kArm), col, 1.5f);
        // Up, Down, Left, Right arrowheads
        dl->AddTriangleFilled(ImVec2(cx, cy - kArm - 1.5f), ImVec2(cx - kHead, cy - kArm + 2.0f),
                              ImVec2(cx + kHead, cy - kArm + 2.0f), col);
        dl->AddTriangleFilled(ImVec2(cx, cy + kArm + 1.5f), ImVec2(cx - kHead, cy + kArm - 2.0f),
                              ImVec2(cx + kHead, cy + kArm - 2.0f), col);
        dl->AddTriangleFilled(ImVec2(cx - kArm - 1.5f, cy), ImVec2(cx - kArm + 2.0f, cy - kHead),
                              ImVec2(cx - kArm + 2.0f, cy + kHead), col);
        dl->AddTriangleFilled(ImVec2(cx + kArm + 1.5f, cy), ImVec2(cx + kArm - 2.0f, cy - kHead),
                              ImVec2(cx + kArm - 2.0f, cy + kHead), col);
        break;
    }
    case ToolbarIcon::Rotate: {
        // Crisp circular rotation arc (~275 deg) + curved arrowhead
        constexpr float kR = 5.5f;
        constexpr int kSegs = 20;
        constexpr float kStart = -0.35f;
        constexpr float kEnd = 4.45f;
        std::array<ImVec2, kSegs + 1> arc{};
        for (int i = 0; i <= kSegs; ++i) {
            const float a = kStart + (kEnd - kStart) * (static_cast<float>(i) / kSegs);
            arc[static_cast<size_t>(i)] = ImVec2(cx + std::cos(a) * kR, cy + std::sin(a) * kR);
        }
        dl->AddPolyline(arc.data(), kSegs + 1, col, ImDrawFlags_None, 1.6f);
        // Arrowhead at the top-right end (kStart)
        const ImVec2 tip(cx + std::cos(kStart) * kR, cy + std::sin(kStart) * kR);
        dl->AddTriangleFilled(ImVec2(tip.x + 1.0f, tip.y - 2.0f),
                              ImVec2(tip.x - 4.2f, tip.y - 1.8f),
                              ImVec2(tip.x + 0.5f, tip.y + 3.0f), col);
        break;
    }
    case ToolbarIcon::Scale: {
        // Classic scale icon: outer frame + inner origin square + diagonal expand arrow
        dl->AddRect(ImVec2(cx - 5.5f, cy - 5.5f), ImVec2(cx + 5.5f, cy + 5.5f), col, 1.0f, 0, 1.3f);
        dl->AddRectFilled(ImVec2(cx - 5.5f, cy + 0.5f), ImVec2(cx - 0.5f, cy + 5.5f), col, 0.5f);
        dl->AddLine(ImVec2(cx - 0.5f, cy + 0.5f), ImVec2(cx + 4.0f, cy - 4.0f), col, 1.5f);
        dl->AddTriangleFilled(ImVec2(cx + 4.8f, cy - 4.8f), ImVec2(cx + 1.0f, cy - 4.5f),
                              ImVec2(cx + 4.5f, cy - 1.0f), col);
        break;
    }
    case ToolbarIcon::SpaceWorld: {
        // Crisp globe: outer circle + equator + vertical axis + meridian ellipse
        constexpr float kR = 6.0f;
        dl->AddCircle(ImVec2(cx, cy), kR, col, 24, 1.4f);
        dl->AddLine(ImVec2(cx - kR, cy), ImVec2(cx + kR, cy), col, 1.2f);
        dl->AddLine(ImVec2(cx, cy - kR), ImVec2(cx, cy + kR), col, 1.2f);
        constexpr int kSegs = 16;
        std::array<ImVec2, kSegs + 1> meridian{};
        for (int i = 0; i <= kSegs; ++i) {
            const float a = (2.0f * core::kPi * static_cast<float>(i)) / kSegs;
            meridian[static_cast<size_t>(i)] =
                ImVec2(cx + std::cos(a) * (kR * 0.48f), cy + std::sin(a) * kR);
        }
        dl->AddPolyline(meridian.data(), kSegs + 1, col, ImDrawFlags_Closed, 1.1f);
        break;
    }
    case ToolbarIcon::SpaceLocal: {
        // Crisp 3D isometric cube (local object coordinates)
        const ImVec2 top(cx, cy - 6.0f);
        const ImVec2 rTop(cx + 5.2f, cy - 3.0f);
        const ImVec2 rBot(cx + 5.2f, cy + 3.0f);
        const ImVec2 bot(cx, cy + 6.0f);
        const ImVec2 lBot(cx - 5.2f, cy + 3.0f);
        const ImVec2 lTop(cx - 5.2f, cy - 3.0f);
        const ImVec2 mid(cx, cy);
        const std::array<ImVec2, 6> hex = {{top, rTop, rBot, bot, lBot, lTop}};
        dl->AddPolyline(hex.data(), 6, col, ImDrawFlags_Closed, 1.4f);
        dl->AddLine(mid, lTop, col, 1.2f);
        dl->AddLine(mid, rTop, col, 1.2f);
        dl->AddLine(mid, bot, col, 1.2f);
        break;
    }
    case ToolbarIcon::Snap: {
        // Classic horseshoe magnet (universal 3D Snap icon)
        constexpr float kR = 4.2f;
        constexpr int kSegs = 14;
        std::array<ImVec2, kSegs + 3> uShape{};
        uShape[0] = ImVec2(cx - kR, cy - 5.2f);
        for (int i = 0; i <= kSegs; ++i) {
            const float a = core::kPi - core::kPi * (static_cast<float>(i) / kSegs);
            uShape[static_cast<size_t>(i + 1)] =
                ImVec2(cx + std::cos(a) * kR, cy + 1.2f + std::sin(a) * kR);
        }
        uShape[kSegs + 2] = ImVec2(cx + kR, cy - 5.2f);
        dl->AddPolyline(uShape.data(), static_cast<int>(uShape.size()), col, ImDrawFlags_None,
                        2.1f);
        // Distinct pole caps at the magnet tips
        dl->AddLine(ImVec2(cx - kR - 1.2f, cy - 3.0f), ImVec2(cx - kR + 1.2f, cy - 3.0f), col,
                    1.4f);
        dl->AddLine(ImVec2(cx + kR - 1.2f, cy - 3.0f), ImVec2(cx + kR + 1.2f, cy - 3.0f), col,
                    1.4f);
        break;
    }
    case ToolbarIcon::Maximize: {
        // Single full-frame expand viewport icon
        dl->AddRect(ImVec2(cx - 5.8f, cy - 5.0f), ImVec2(cx + 5.8f, cy + 5.0f), col, 1.0f, 0, 1.5f);
        // Corner expand ticks inside
        dl->AddLine(ImVec2(cx - 3.2f, cy - 2.4f), ImVec2(cx - 3.2f, cy - 0.2f), col, 1.3f);
        dl->AddLine(ImVec2(cx - 3.2f, cy - 2.4f), ImVec2(cx - 1.0f, cy - 2.4f), col, 1.3f);
        dl->AddLine(ImVec2(cx + 3.2f, cy + 2.4f), ImVec2(cx + 3.2f, cy + 0.2f), col, 1.3f);
        dl->AddLine(ImVec2(cx + 3.2f, cy + 2.4f), ImVec2(cx + 1.0f, cy + 2.4f), col, 1.3f);
        break;
    }
    case ToolbarIcon::QuadView: {
        // Crisp 2x2 quad-view grid icon
        dl->AddRect(ImVec2(cx - 5.8f, cy - 5.0f), ImVec2(cx - 0.8f, cy - 0.7f), col, 0.5f, 0, 1.3f);
        dl->AddRect(ImVec2(cx + 0.8f, cy - 5.0f), ImVec2(cx + 5.8f, cy - 0.7f), col, 0.5f, 0, 1.3f);
        dl->AddRect(ImVec2(cx - 5.8f, cy + 0.7f), ImVec2(cx - 0.8f, cy + 5.0f), col, 0.5f, 0, 1.3f);
        dl->AddRect(ImVec2(cx + 0.8f, cy + 0.7f), ImVec2(cx + 5.8f, cy + 5.0f), col, 0.5f, 0, 1.3f);
        break;
    }
    case ToolbarIcon::ResetViews: {
        // Clean home/reset view icon (house silhouette — instantly reads "Reset Views")
        const std::array<ImVec2, 3> roof = {{
            {cx - 6.0f, cy - 0.2f},
            {cx, cy - 5.8f},
            {cx + 6.0f, cy - 0.2f},
        }};
        dl->AddPolyline(roof.data(), 3, col, ImDrawFlags_None, 1.6f);
        const std::array<ImVec2, 4> walls = {{
            {cx - 4.2f, cy - 1.2f},
            {cx - 4.2f, cy + 5.2f},
            {cx + 4.2f, cy + 5.2f},
            {cx + 4.2f, cy - 1.2f},
        }};
        dl->AddPolyline(walls.data(), 4, col, ImDrawFlags_None, 1.5f);
        dl->AddRect(ImVec2(cx - 1.4f, cy + 1.4f), ImVec2(cx + 1.4f, cy + 5.2f), col, 0.0f, 0, 1.2f);
        break;
    }
    case ToolbarIcon::SidebarLeft: {
        // Crisp macOS / Xcode / Grok Build style left-sidebar toggle icon
        const ImVec2 bMin(cx - 6.5f, cy - 5.0f);
        const ImVec2 bMax(cx + 6.5f, cy + 5.0f);
        const float divX = cx - 2.0f;
        if (active) {
            dl->AddRectFilled(bMin, ImVec2(divX, bMax.y), IM_COL32(255, 255, 255, 115), 1.5f,
                              ImDrawFlags_RoundCornersLeft);
        }
        dl->AddRect(bMin, bMax, col, 1.5f, 0, 1.4f);
        dl->AddLine(ImVec2(divX, bMin.y), ImVec2(divX, bMax.y), col, 1.3f);
        break;
    }
    case ToolbarIcon::SidebarRight: {
        // Crisp macOS / Xcode / Grok Build style right-sidebar toggle icon
        const ImVec2 bMin(cx - 6.5f, cy - 5.0f);
        const ImVec2 bMax(cx + 6.5f, cy + 5.0f);
        const float divX = cx + 2.0f;
        if (active) {
            dl->AddRectFilled(ImVec2(divX, bMin.y), bMax, IM_COL32(255, 255, 255, 115), 1.5f,
                              ImDrawFlags_RoundCornersRight);
        }
        dl->AddRect(bMin, bMax, col, 1.5f, 0, 1.4f);
        dl->AddLine(ImVec2(divX, bMin.y), ImVec2(divX, bMax.y), col, 1.3f);
        break;
    }
    }

    if (active) {
        ImGui::PopStyleColor(3);
    }

    if (tooltip != nullptr && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    return clicked;
}

void drawToolbarDivider() {
    ImGui::SameLine(0.0f, 7.0f);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddLine(ImVec2(p.x, p.y + 3.0f), ImVec2(p.x, p.y + 21.0f),
                                        IM_COL32(72, 78, 88, 180), 1.0f);
    ImGui::Dummy(ImVec2(1.0f, 24.0f));
    ImGui::SameLine(0.0f, 7.0f);
}

[[nodiscard]] const char* gizmoToolName(GizmoTool tool) noexcept {
    switch (tool) {
    case GizmoTool::Select:
        return "Select [Q]";
    case GizmoTool::Translate:
        return "Move [W]";
    case GizmoTool::Rotate:
        return "Rotate [E]";
    case GizmoTool::Scale:
        return "Scale [R]";
    }
    return "Select [Q]";
}

[[nodiscard]] core::Transform defaultTransformForPrimitive(scene::PrimitiveType type) noexcept {
    core::Transform t{};
    if (type == scene::PrimitiveType::Plane) {
        t.position = glm::vec3{0.0f, 0.0f, 0.0f};
        t.scale = glm::vec3{4.0f, 1.0f, 4.0f};
    } else {
        t.position = glm::vec3{0.0f, 0.5f, 0.0f};
        t.scale = glm::vec3{1.0f, 1.0f, 1.0f};
    }
    return t;
}

[[nodiscard]] core::Transform defaultTransformForLight(scene::LightType type) noexcept {
    core::Transform t{};
    switch (type) {
    case scene::LightType::Directional:
        t.position = glm::vec3{0.0f, 4.0f, 0.0f};
        t.rotationDeg = glm::vec3{-45.0f, 35.0f, 0.0f};
        break;
    case scene::LightType::Area:
        t.position = glm::vec3{0.0f, 4.2f, 1.5f};
        t.rotationDeg = glm::vec3{20.0f, 0.0f, 0.0f};
        break;
    case scene::LightType::Point:
        t.position = glm::vec3{0.0f, 3.0f, 0.0f};
        break;
    }
    return t;
}

[[nodiscard]] std::string pathToUtf8String(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

[[nodiscard]] bool hasExtensionInsensitive(const std::filesystem::path& path,
                                           std::string_view expectedLowerExt) {
    std::string ext = pathToUtf8String(path.extension());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return ext == expectedLowerExt;
}

[[nodiscard]] bool hasJsonExtension(const std::filesystem::path& path) {
    return hasExtensionInsensitive(path, ".json");
}

[[nodiscard]] bool hasPngExtension(const std::filesystem::path& path) {
    return hasExtensionInsensitive(path, ".png");
}

[[nodiscard]] bool hasGlbExtension(const std::filesystem::path& path) {
    return hasExtensionInsensitive(path, ".glb");
}

[[nodiscard]] std::filesystem::path projectFileBaseStem(const std::filesystem::path& path) {
    std::filesystem::path stem = path.stem();
    // Strip the ".scene" suffix from "*.scene.json" so "demo.scene.json" -> "demo".
    if (hasJsonExtension(path) && hasExtensionInsensitive(stem, ".scene") && !stem.stem().empty()) {
        stem = stem.stem();
    }
    return stem;
}

[[nodiscard]] bool isSupportedModelExtension(const std::filesystem::path& path) {
    return hasExtensionInsensitive(path, ".obj") || hasExtensionInsensitive(path, ".gltf") ||
           hasExtensionInsensitive(path, ".glb");
}

[[nodiscard]] bool isErrorStatusMessage(std::string_view msg) noexcept {
    return msg.starts_with("Load failed") || msg.starts_with("Import failed") ||
           msg.starts_with("Save failed") || msg.starts_with("Dialog error") ||
           msg.starts_with("PNG export failed") || msg.starts_with("glTF export failed") ||
           msg.starts_with("Texture load failed") || msg.starts_with("Environment map load failed");
}

[[nodiscard]] std::string makeUniqueGroupCopyName(const scene::Scene& scene,
                                                  const std::string& baseGroupName) {
    auto groupExists = [&](const std::string& candidate) {
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == candidate) {
                return true;
            }
        }
        return false;
    };

    std::string candidate = baseGroupName + " Copy";
    if (!groupExists(candidate)) {
        return candidate;
    }

    uint32_t suffix = 2u;
    while (groupExists(baseGroupName + " Copy " + std::to_string(suffix))) {
        ++suffix;
    }
    return baseGroupName + " Copy " + std::to_string(suffix);
}

[[nodiscard]] std::string generateNextGroupName(const scene::Scene& scene) {
    auto groupExists = [&](const std::string& candidate) {
        for (const auto& obj : scene.objects()) {
            if (obj.groupName == candidate) {
                return true;
            }
        }
        return false;
    };

    uint32_t idx = 1u;
    while (groupExists("Group " + std::to_string(idx))) {
        ++idx;
    }
    return "Group " + std::to_string(idx);
}

[[nodiscard]] core::Aabb computeObjectsWorldBounds(const scene::Scene& scene,
                                                   const std::vector<core::ObjectId>& objectIds) {
    constexpr size_t kExactBoundsVertexLimit = 100000u;
    core::Aabb bounds{};
    for (const core::ObjectId oid : objectIds) {
        const scene::SceneObject* obj = scene.findObject(oid);
        if (obj == nullptr) {
            continue;
        }
        if (obj->primitive == scene::PrimitiveType::Mesh) {
            if (const auto mesh = scene.findMesh(obj->meshId);
                mesh && !mesh->positions.empty() &&
                mesh->positions.size() <= kExactBoundsVertexLimit) {
                const glm::mat4 model = obj->transform.modelMatrix();
                for (const glm::vec3& p : mesh->positions) {
                    bounds.expand(glm::vec3{model * glm::vec4{p, 1.0f}});
                }
                continue;
            }
        }
        const core::Aabb wb = scene::computeObjectWorldBounds(scene, *obj);
        if (wb.valid()) {
            bounds.expand(wb);
        }
    }
    return bounds;
}

} // namespace

EditorApp::~EditorApp() {
    shutdown();
}

core::Result<void> EditorApp::init(const AppLaunchOptions& options) {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        return core::Result<void>::err(std::string("SDL_Init(SDL_INIT_VIDEO) failed: ") +
                                       SDL_GetError());
    }
    m_sdlInitialized = true;

    auto backendResult = gfx::createViewportBackend(options.gfxBackend);
    if (backendResult.isErr()) {
        const std::string err = backendResult.error();
        shutdown();
        return core::Result<void>::err(err);
    }
    m_backend = std::move(backendResult.value());

    // Apply backend window hints (e.g., OpenGL 4.1 Core attributes) before creating the window.
    m_backend->configureWindowHints();

    const SDL_WindowFlags windowFlags =
        SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | m_backend->requiredWindowFlags();
    m_window =
        SDL_CreateWindow("RaySplitter", kDefaultWindowWidth, kDefaultWindowHeight, windowFlags);
    if (m_window == nullptr) {
        const std::string err = std::string("SDL_CreateWindow failed: ") + SDL_GetError();
        shutdown();
        return core::Result<void>::err(err);
    }
    SDL_SetWindowMinimumSize(m_window, kMinWindowWidth, kMinWindowHeight);

    const glm::uvec2 nativeRes = queryNativeDisplayResolution();
    m_renderPanel.setNativeDisplaySize(nativeRes.x, nativeRes.y);

    auto initResult = m_backend->init(m_window);
    if (initResult.isErr()) {
        const std::string err = initResult.error();
        shutdown();
        return core::Result<void>::err(err);
    }

    if (ImGui::GetCurrentContext() != nullptr) {
        ImGuiIO& io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    }

    m_quadViewport.resetCameras();
    initRecentFiles();

    if (options.initialScenePath.has_value()) {
        const bool opened = isSupportedModelExtension(*options.initialScenePath)
                                ? openModelAsNewScene(*options.initialScenePath)
                                : loadSceneFromDisk(*options.initialScenePath);
        if (!opened) {
            m_scene = scene::Scene::createDefaultScene();
            m_scene.renderSettings().width = nativeRes.x;
            m_scene.renderSettings().height = nativeRes.y;
        }
    } else {
        m_scene = scene::Scene::createDefaultScene();
        m_scene.renderSettings().width = nativeRes.x;
        m_scene.renderSettings().height = nativeRes.y;
        m_dirty = false;
        m_statusMessage = "Loaded default scene";
    }

    updateWindowTitle();

    // Install native OS top menu bar after SDL_Init / SDL_CreateWindow (active on macOS).
    if (m_nativeMenu.init()) {
        syncNativeMenuState();
    }

    // Ensure Final Render Output synchronously pauses & joins Live Preview before starting,
    // regardless of whether the user clicks F9, menu, or Render Settings' Start button (C6-010).
    m_renderPanel.setBeforeRenderCallback(
        [this]() { m_quadViewport.pausePreviewForFinalRender(); });

    m_running = true;

    // Install synchronous event watch so live OS window resizing on macOS/Windows renders frames
    // continuously while SDL_PollEvent() is blocked in AppKit/Win32's modal resize loop.
    m_eventWatchRegistered = SDL_AddEventWatch(&EditorApp::onSdlEventWatch, this);

    core::logInfo("Editor",
                  std::string("Initialized RaySplitter with backend: ") + m_backend->name());
    return core::Result<void>::ok();
}

bool SDLCALL EditorApp::onSdlEventWatch(void* userdata, SDL_Event* event) {
    // Check SDL_IsMainThread() BEFORE touching any non-atomic member of EditorApp (C5-007).
    if (userdata == nullptr || event == nullptr || !SDL_IsMainThread()) {
        return true;
    }
    auto* self = static_cast<EditorApp*>(userdata);
    if (!self->m_running || self->m_inFrame) {
        return true;
    }

    switch (event->type) {
    case SDL_EVENT_WINDOW_MOVED:
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
        if (self->m_backend) {
            self->m_backend->processEvent(*event);
        }
        break;

    case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED:
        if (self->m_backend) {
            self->m_backend->processEvent(*event);
        }
        if (self->m_window != nullptr &&
            event->window.windowID == SDL_GetWindowID(self->m_window)) {
            gfx::updateStudioImGuiScale(self->m_window);
        }
        break;

    case SDL_EVENT_WINDOW_RESIZED:
        if (self->m_backend) {
            self->m_backend->processEvent(*event);
        }
        self->renderFrame(true);
        break;

    case SDL_EVENT_WINDOW_EXPOSED:
        // SDL3 emits EXPOSED with data1 == 1 at 60 Hz during modal OS live resize / drag loops
        // on macOS and Windows while SDL_PollEvent() is blocked.
        if (event->window.data1 == 1) {
            self->renderFrame(true);
        }
        break;

    default:
        break;
    }

    return true;
}

void EditorApp::renderFrame(bool isLiveResize) {
    if (!m_running || !m_backend || m_window == nullptr || m_inFrame) {
        return;
    }

    // Pause rendering only when the main window is minimized AND no detached ImGui secondary
    // platform windows (Render Output, Render Settings, undocked Inspector/Hierarchy, etc.) exist
    // (C5-029b).
    bool hasDetachedPlatformWindow = m_renderPanel.hasOpenWindow();
    if (!hasDetachedPlatformWindow && ImGui::GetCurrentContext() != nullptr) {
        const ImGuiPlatformIO& platformIo = ImGui::GetPlatformIO();
        hasDetachedPlatformWindow = (platformIo.Viewports.Size > 1);
    }
    if ((SDL_GetWindowFlags(m_window) & SDL_WINDOW_MINIMIZED) != 0 && !hasDetachedPlatformWindow) {
        if (!isLiveResize) {
            SDL_Delay(16);
        }
        return;
    }

    m_inFrame = true;
    m_backend->beginFrame();

    if (!isLiveResize) {
        processNativeMenuCommands();
        handleGlobalShortcuts();
    }
    drawMainMenuBar();
    drawTopToolbar();
    drawDockspaceAndPanels();
    syncFlyMouseCapture();
    drawStatusBar();
    if (!isLiveResize) {
        syncNativeMenuState();
    }

    m_backend->endFrame();
    m_inFrame = false;
}

int EditorApp::run() {
    if (!m_running || !m_backend || m_window == nullptr) {
        return 1;
    }

    while (m_running) {
        SDL_Event event{};
        while (SDL_PollEvent(&event)) {
            handleSdlEvent(event);
        }

        processCompletedFileDialogs();
        renderFrame(false);
    }

    return 0;
}

void EditorApp::shutdown() {
    m_running = false;
    m_quadViewport.cancelActiveInteractions();
    syncFlyMouseCapture();
    if (m_eventWatchRegistered) {
        SDL_RemoveEventWatch(&EditorApp::onSdlEventWatch, this);
        m_eventWatchRegistered = false;
    }
    m_nativeMenu.shutdown();
    // Stop and join ray-tracer worker threads before tearing down the viewport backend / GPU.
    m_quadViewport.shutdown();
    m_renderPanel.shutdown();
    if (m_backend) {
        m_backend->shutdown();
        m_backend.reset();
    }
    if (m_window != nullptr) {
        SDL_DestroyWindow(m_window);
        m_window = nullptr;
    }
    if (m_sdlInitialized) {
        SDL_Quit();
        m_sdlInitialized = false;
    }
    m_dockLayoutInitialized = false;
}

void EditorApp::syncFlyMouseCapture() noexcept {
    SDL_Window* targetWindow = m_quadViewport.flyModeWindow();
    if (targetWindow == nullptr) {
        targetWindow = m_window;
    }
    const bool wantCapture = m_quadViewport.isFlyModeActive() && targetWindow != nullptr;
    if (wantCapture == m_relativeMouseCaptured &&
        (!wantCapture || m_flyCapturedWindow == targetWindow)) {
        return;
    }

    if (!wantCapture) {
        SDL_Window* releaseWindow =
            (m_flyCapturedWindow != nullptr) ? m_flyCapturedWindow : m_window;
        if (releaseWindow != nullptr) {
            SDL_SetWindowRelativeMouseMode(releaseWindow, false);
        }
        if (ImGui::GetCurrentContext() != nullptr) {
            ImGuiIO& io = ImGui::GetIO();
            io.ConfigFlags &= ~(ImGuiConfigFlags_NoMouse | ImGuiConfigFlags_NoMouseCursorChange);
            if (m_savedNavEnableKeyboard) {
                io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
            }
        }
        m_savedNavEnableKeyboard = false;
        m_flyCapturedWindow = nullptr;
        m_relativeMouseCaptured = false;
        return;
    }

    // Release prior capture if the Viewports window migrated to another OS platform window.
    if (m_relativeMouseCaptured && m_flyCapturedWindow != nullptr &&
        m_flyCapturedWindow != targetWindow) {
        SDL_SetWindowRelativeMouseMode(m_flyCapturedWindow, false);
        m_flyCapturedWindow = nullptr;
    }

    // Only trap mouse & keyboard navigation if SDL actually grants relative mouse mode (C6-013b).
    if (!SDL_SetWindowRelativeMouseMode(targetWindow, true)) {
        core::logWarn("Editor", std::string("Could not enable Fly Mode relative mouse capture: ") +
                                    SDL_GetError());
        try {
            m_quadViewport.exitFlyMode(m_scene, m_undoStack);
        } catch (...) {
            m_quadViewport.cancelActiveInteractions();
        }
        if (ImGui::GetCurrentContext() != nullptr) {
            ImGuiIO& io = ImGui::GetIO();
            io.ConfigFlags &= ~(ImGuiConfigFlags_NoMouse | ImGuiConfigFlags_NoMouseCursorChange);
            if (m_savedNavEnableKeyboard) {
                io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
            }
        }
        m_savedNavEnableKeyboard = false;
        m_flyCapturedWindow = nullptr;
        m_relativeMouseCaptured = false;
        return;
    }

    if (ImGui::GetCurrentContext() != nullptr) {
        ImGuiIO& io = ImGui::GetIO();
        if (!m_relativeMouseCaptured) {
            m_savedNavEnableKeyboard = (io.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard) != 0;
        }
        // Disable ImGui keyboard nav while flying so Arrow + Space cannot click header buttons
        // or exit Fly Mode unexpectedly (C6-013a).
        io.ConfigFlags &= ~ImGuiConfigFlags_NavEnableKeyboard;
        io.ConfigFlags |= (ImGuiConfigFlags_NoMouse | ImGuiConfigFlags_NoMouseCursorChange);
    }
    m_flyCapturedWindow = targetWindow;
    m_relativeMouseCaptured = true;
}

void EditorApp::handleSdlEvent(const SDL_Event& event) {
    const SDL_WindowID mainWindowId = (m_window != nullptr) ? SDL_GetWindowID(m_window) : 0;

    if (m_quadViewport.isFlyModeActive()) {
        SDL_Window* flyWin =
            (m_flyCapturedWindow != nullptr) ? m_flyCapturedWindow : m_quadViewport.flyModeWindow();
        if (flyWin == nullptr) {
            flyWin = m_window;
        }
        const SDL_WindowID flyWindowId =
            (flyWin != nullptr) ? SDL_GetWindowID(flyWin) : mainWindowId;

        if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE && !event.key.repeat) {
            m_quadViewport.exitFlyMode(m_scene, m_undoStack);
            syncFlyMouseCapture();
            return;
        }
        if ((event.type == SDL_EVENT_WINDOW_FOCUS_LOST ||
             event.type == SDL_EVENT_WINDOW_MINIMIZED || event.type == SDL_EVENT_WINDOW_HIDDEN) &&
            (event.window.windowID == flyWindowId || event.window.windowID == mainWindowId)) {
            m_quadViewport.exitFlyMode(m_scene, m_undoStack);
            syncFlyMouseCapture();
        } else if (event.type == SDL_EVENT_MOUSE_MOTION && event.motion.windowID == flyWindowId) {
            m_quadViewport.onFlyMouseMotion(event.motion.xrel, event.motion.yrel);
            return;
        } else if (event.type == SDL_EVENT_MOUSE_WHEEL && event.wheel.windowID == flyWindowId) {
            m_quadViewport.onFlyScroll(event.wheel.y);
            return;
        } else if ((event.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
                    event.type == SDL_EVENT_MOUSE_BUTTON_UP) &&
                   event.button.windowID == flyWindowId) {
            return;
        }
    }

    if (m_backend) {
        m_backend->processEvent(event);
    }

    if (event.type == SDL_EVENT_QUIT) {
        m_running = false;
    } else if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && m_window != nullptr &&
               event.window.windowID == mainWindowId) {
        m_running = false;
    } else if (event.type == SDL_EVENT_DROP_FILE) {
        if (event.drop.data != nullptr && event.drop.data[0] != '\0') {
            if (m_quadViewport.isFlyModeActive()) {
                m_quadViewport.exitFlyMode(m_scene, m_undoStack);
                syncFlyMouseCapture();
            }
            const std::filesystem::path droppedPath = io::RecentFiles::utf8ToPath(event.drop.data);
            if (io::hasRaySplitterArchiveExtension(droppedPath) || hasJsonExtension(droppedPath)) {
                loadSceneFromDisk(droppedPath);
            } else if (isSupportedModelExtension(droppedPath)) {
                importModelFromDisk(droppedPath);
            } else if (hasExtensionInsensitive(droppedPath, ".hdr")) {
                loadEnvironmentMapFromDisk(droppedPath);
            }
        }
    } else if (event.type == SDL_EVENT_PINCH_BEGIN) {
        m_quadViewport.onPinchBegin();
    } else if (event.type == SDL_EVENT_PINCH_UPDATE) {
        m_quadViewport.onPinchUpdate(event.pinch.scale);
    } else if (event.type == SDL_EVENT_PINCH_END) {
        m_quadViewport.onPinchEnd();
    }
}

void EditorApp::processNativeMenuCommands() {
    if (!m_nativeMenu.isActive()) {
        return;
    }

    const ImGuiIO& io = ImGui::GetIO();
    while (const auto menuEvent = m_nativeMenu.pollCommand()) {
        if (m_quadViewport.isFlyModeActive()) {
            m_quadViewport.exitFlyMode(m_scene, m_undoStack);
            syncFlyMouseCapture();
        }
        // Finalize any active gizmo or Render Camera drag before processing menu commands so
        // native Cmd+D / Cmd+Z / Delete mid-drag never corrupts the drag target or undo order
        // (C6-003).
        if (menuEvent->command != MenuCommand::FileNew &&
            menuEvent->command != MenuCommand::FileOpen &&
            menuEvent->command != MenuCommand::FileOpenRecent &&
            menuEvent->command != MenuCommand::FileQuit) {
            m_quadViewport.commitActiveInteractions(m_scene, m_undoStack);
        }
        switch (menuEvent->command) {
        case MenuCommand::FileNew:
            actionNewScene();
            break;
        case MenuCommand::FileOpen:
            actionOpenSceneDialog();
            break;
        case MenuCommand::FileOpenRecent:
            if (!menuEvent->payload.empty()) {
                actionOpenRecentFile(io::RecentFiles::utf8ToPath(menuEvent->payload));
            }
            break;
        case MenuCommand::FileClearRecent:
            actionClearRecentFiles();
            break;
        case MenuCommand::FileImportModel:
            actionImportModelDialog();
            break;
        case MenuCommand::FileSave:
            actionSaveScene();
            break;
        case MenuCommand::FileSaveAs:
            actionSaveSceneAsDialog();
            break;
        case MenuCommand::FileExportGlb:
            actionExportGlbDialog();
            break;
        case MenuCommand::FileQuit:
            m_running = false;
            break;
        case MenuCommand::EditUndo:
            if (!io.WantTextInput) {
                actionUndo();
            }
            break;
        case MenuCommand::EditRedo:
            if (!io.WantTextInput) {
                actionRedo();
            }
            break;
        case MenuCommand::EditDuplicate:
            if (!io.WantTextInput) {
                actionDuplicateSelected();
            }
            break;
        case MenuCommand::EditDelete:
            if (!io.WantTextInput) {
                actionDeleteSelected();
            }
            break;
        case MenuCommand::AddSphere:
            actionAddPrimitive(scene::PrimitiveType::Sphere);
            break;
        case MenuCommand::AddBox:
            actionAddPrimitive(scene::PrimitiveType::Box);
            break;
        case MenuCommand::AddCylinder:
            actionAddPrimitive(scene::PrimitiveType::Cylinder);
            break;
        case MenuCommand::AddCone:
            actionAddPrimitive(scene::PrimitiveType::Cone);
            break;
        case MenuCommand::AddPlane:
            actionAddPrimitive(scene::PrimitiveType::Plane);
            break;
        case MenuCommand::AddPointLight:
            actionAddLight(scene::LightType::Point);
            break;
        case MenuCommand::AddDirectionalLight:
            actionAddLight(scene::LightType::Directional);
            break;
        case MenuCommand::AddAreaLight:
            actionAddLight(scene::LightType::Area);
            break;
        case MenuCommand::ViewToggleMaximize:
            if (!io.WantTextInput && !m_quadViewport.isGizmoActive()) {
                m_quadViewport.toggleMaximizeActive();
            }
            break;
        case MenuCommand::ViewToggleGrids:
            m_quadViewport.toggleAllGrids();
            break;
        case MenuCommand::ViewFrameSelected:
            actionFrameSelection(false);
            break;
        case MenuCommand::ViewFrameAll:
            actionFrameSelection(true);
            break;
        case MenuCommand::ViewResetCameras:
            m_quadViewport.resetCameras();
            break;
        case MenuCommand::RenderOpenSettings:
            m_renderPanel.openSettingsWindow();
            break;
        case MenuCommand::RenderStart:
            actionRenderScene();
            break;
        case MenuCommand::RenderOpenWindow:
            m_renderPanel.open();
            break;
        case MenuCommand::RenderCancel:
            if (m_renderPanel.isRendering()) {
                m_renderPanel.cancelRender();
                m_statusMessage = "Cancelling render...";
            }
            break;
        case MenuCommand::RenderSavePng:
            if (m_renderPanel.hasImage()) {
                actionSavePngDialog();
            }
            break;
        }
    }
}

void EditorApp::syncNativeMenuState() {
    if (!m_nativeMenu.isActive()) {
        return;
    }

    NativeMenuState state{};
    state.canUndo = m_undoStack.canUndo();
    state.undoLabel = state.canUndo ? m_undoStack.nextUndoLabel() : std::string{};
    state.canRedo = m_undoStack.canRedo();
    state.redoLabel = state.canRedo ? m_undoStack.nextRedoLabel() : std::string{};
    state.canDuplicateOrDelete = ((m_selection.kind == scene::SelectionKind::Object &&
                                   m_selection.selectedObjectCount() > 0u) ||
                                  m_selection.kind == scene::SelectionKind::Light);
    state.isMaximized = m_quadViewport.isMaximized();
    state.isRendering = m_renderPanel.isRendering();
    state.hasRenderImage = m_renderPanel.hasImage();
    const auto& recentEntries = m_recentFiles.entries();
    state.recentFiles.reserve(recentEntries.size());
    for (const auto& entry : recentEntries) {
        state.recentFiles.push_back(RecentFileMenuItem{
            io::RecentFiles::displayLabel(entry, recentEntries),
            io::RecentFiles::pathToUtf8(entry),
        });
    }
    m_nativeMenu.syncState(state);
}

void EditorApp::handleGlobalShortcuts() {
    const ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput) {
        return;
    }

    // Allow Escape to cancel and cleanly revert an active TransformGizmo drag (C6-003c).
    if (m_quadViewport.isGizmoActive()) {
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            if (m_quadViewport.cancelActiveDragAndRevert(m_scene)) {
                ++m_sceneVersion;
                m_statusMessage = "Cancelled transform";
            }
        }
        return;
    }

    // ImGui already swaps Cmd <-> Ctrl when ConfigMacOSXBehaviors is enabled, so io.KeyCtrl is
    // Cmd on macOS and Ctrl on Windows/Linux (C6-001).
    const bool primaryMod = io.KeyCtrl;
    const bool noMods = !primaryMod && !io.KeyCtrl && !io.KeySuper && !io.KeyAlt && !io.KeyShift;
    const bool nativeOwnsMenuShortcuts = m_nativeMenu.isActive();

    if (m_quadViewport.isFlyModeActive()) {
        // Suppress all single-key editor shortcuts (WASD/QE/RFX/Delete/Esc) while walking/flying.
        if (!nativeOwnsMenuShortcuts && primaryMod && !io.KeyAlt) {
            if (!io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_S, false)) {
                m_quadViewport.exitFlyMode(m_scene, m_undoStack);
                syncFlyMouseCapture();
                actionSaveScene();
            } else if (ImGui::IsKeyPressed(ImGuiKey_Z, false)) {
                m_quadViewport.exitFlyMode(m_scene, m_undoStack);
                syncFlyMouseCapture();
                if (io.KeyShift) {
                    actionRedo();
                } else {
                    actionUndo();
                }
            }
        }
        return;
    }

    // Selection & grouping shortcuts (handled directly on all platforms; not owned by macOS NSMenu)
    if (primaryMod && !io.KeyAlt) {
        if (!io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_A, false)) {
            actionSelectAllObjects();
            return;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_G, false)) {
            if (io.KeyShift) {
                actionUngroupSelected();
            } else {
                actionGroupSelected();
            }
            return;
        }
    }

    // File, Edit & Render shortcuts (skipped when macOS NSMenu already handles Cmd+* directly)
    if (!nativeOwnsMenuShortcuts && primaryMod && !io.KeyAlt) {
        if (!io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_N, false)) {
            actionNewScene();
            return;
        }
        if (!io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_O, false)) {
            actionOpenSceneDialog();
            return;
        }
        if (!io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_I, false)) {
            actionImportModelDialog();
            return;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_S, false)) {
            if (io.KeyShift) {
                actionSaveSceneAsDialog();
            } else {
                actionSaveScene();
            }
            return;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Z, false)) {
            if (io.KeyShift) {
                actionRedo();
            } else {
                actionUndo();
            }
            return;
        }
        if (!io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_Y, false)) {
            actionRedo();
            return;
        }
        if (!io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_D, false)) {
            actionDuplicateSelected();
            return;
        }
        if (!io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_R, false)) {
            m_renderPanel.openSettingsWindow();
            return;
        }
    }

    // Viewport maximize / quad toggle: Alt+W (handled by NSMenu on macOS)
    if (!nativeOwnsMenuShortcuts && io.KeyAlt && !primaryMod && !io.KeyCtrl && !io.KeySuper &&
        !io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_W, false)) {
        m_quadViewport.toggleMaximizeActive();
        return;
    }

    // Frame selected: F (active pane) / Shift+F (all 4 panes)
    if (!primaryMod && !io.KeyCtrl && !io.KeySuper && !io.KeyAlt &&
        ImGui::IsKeyPressed(ImGuiKey_F, false)) {
        actionFrameSelection(io.KeyShift);
        return;
    }

    if (!noMods) {
        return;
    }

    if (ImGui::IsKeyPressed(ImGuiKey_F9, false)) {
        actionRenderScene();
    } else if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        // Do not also kill Live Preview or cancel a final render when Escape is closing an open
        // ImGui popup/menu such as the Live Preview settings popover (C6-026).
        if (!ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
            if (m_renderPanel.isRendering()) {
                m_renderPanel.cancelRender();
                m_statusMessage = "Cancelling render...";
            } else if (m_quadViewport.isPreviewRendering()) {
                m_quadViewport.stopAllPreviews();
                m_statusMessage = "Stopped live viewport preview";
            }
        }
    } else if (ImGui::IsKeyPressed(ImGuiKey_Delete, false) ||
               ImGui::IsKeyPressed(ImGuiKey_Backspace, false)) {
        actionDeleteSelected();
    } else if (ImGui::IsKeyPressed(ImGuiKey_Q, false)) {
        m_quadViewport.setTool(GizmoTool::Select);
    } else if (ImGui::IsKeyPressed(ImGuiKey_W, false)) {
        m_quadViewport.setTool(GizmoTool::Translate);
    } else if (ImGui::IsKeyPressed(ImGuiKey_E, false)) {
        m_quadViewport.setTool(GizmoTool::Rotate);
    } else if (ImGui::IsKeyPressed(ImGuiKey_R, false)) {
        m_quadViewport.setTool(GizmoTool::Scale);
    } else if (ImGui::IsKeyPressed(ImGuiKey_X, false)) {
        m_quadViewport.toggleSpace();
    }
}

void EditorApp::drawMainMenuBar() {
    // On macOS, the native top-of-screen AppKit NSMenu replaces the in-window ImGui menu bar.
    if (m_nativeMenu.isActive()) {
        return;
    }

    if (!ImGui::BeginMainMenuBar()) {
        return;
    }

    const bool mac = ImGui::GetIO().ConfigMacOSXBehaviors;

    if (ImGui::BeginMenu("File")) {
        if (ImGui::MenuItem("New", mac ? "Cmd+N" : "Ctrl+N")) {
            actionNewScene();
        }
        if (ImGui::MenuItem("Open...", mac ? "Cmd+O" : "Ctrl+O")) {
            actionOpenSceneDialog();
        }
        if (ImGui::BeginMenu("Open Recent")) {
            const auto& recentEntries = m_recentFiles.entries();
            if (recentEntries.empty()) {
                ImGui::MenuItem("No Recent Scenes", nullptr, false, false);
            } else {
                std::optional<std::filesystem::path> chosenRecent;
                for (size_t i = 0; i < recentEntries.size(); ++i) {
                    const auto& entry = recentEntries[i];
                    const std::string label = io::RecentFiles::displayLabel(entry, recentEntries);
                    const std::string fullUtf8 = io::RecentFiles::pathToUtf8(entry);
                    ImGui::PushID(static_cast<int>(i));
                    if (ImGui::MenuItem(label.c_str())) {
                        chosenRecent = entry;
                    }
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("%s", fullUtf8.c_str());
                    }
                    ImGui::PopID();
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Clear Recent")) {
                    actionClearRecentFiles();
                }
                if (chosenRecent.has_value()) {
                    actionOpenRecentFile(*chosenRecent);
                }
            }
            ImGui::EndMenu();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Import Model...", mac ? "Cmd+I" : "Ctrl+I")) {
            actionImportModelDialog();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Save", mac ? "Cmd+S" : "Ctrl+S")) {
            actionSaveScene();
        }
        if (ImGui::MenuItem("Save As...", mac ? "Shift+Cmd+S" : "Ctrl+Shift+S")) {
            actionSaveSceneAsDialog();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Export glTF (.glb)...")) {
            actionExportGlbDialog();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Quit", mac ? "Cmd+Q" : "Alt+F4")) {
            m_running = false;
        }
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Edit")) {
        const std::string undoText =
            m_undoStack.canUndo() ? ("Undo " + m_undoStack.nextUndoLabel()) : "Undo";
        if (ImGui::MenuItem(undoText.c_str(), mac ? "Cmd+Z" : "Ctrl+Z", false,
                            m_undoStack.canUndo())) {
            actionUndo();
        }

        const std::string redoText =
            m_undoStack.canRedo() ? ("Redo " + m_undoStack.nextRedoLabel()) : "Redo";
        if (ImGui::MenuItem(redoText.c_str(), mac ? "Shift+Cmd+Z" : "Ctrl+Y", false,
                            m_undoStack.canRedo())) {
            actionRedo();
        }

        ImGui::Separator();
        const bool canEditEntity = (m_selection.kind == scene::SelectionKind::Object &&
                                    m_selection.selectedObjectCount() > 0u) ||
                                   m_selection.kind == scene::SelectionKind::Light;
        if (ImGui::MenuItem("Select All Objects", mac ? "Cmd+A" : "Ctrl+A", false,
                            !m_scene.objects().empty())) {
            actionSelectAllObjects();
        }
        bool hasGroupedSelection = false;
        if (m_selection.kind == scene::SelectionKind::Object) {
            for (const core::ObjectId oid : m_selection.selectedObjectIds()) {
                if (const auto* obj = m_scene.findObject(oid);
                    obj != nullptr && !obj->groupName.empty()) {
                    hasGroupedSelection = true;
                    break;
                }
            }
        }
        if (ImGui::MenuItem("Group Selected", mac ? "Cmd+G" : "Ctrl+G", false,
                            m_selection.isMultiObject())) {
            actionGroupSelected();
        }
        if (ImGui::MenuItem("Ungroup", mac ? "Shift+Cmd+G" : "Ctrl+Shift+G", false,
                            hasGroupedSelection)) {
            actionUngroupSelected();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Duplicate", mac ? "Cmd+D" : "Ctrl+D", false, canEditEntity)) {
            actionDuplicateSelected();
        }
        if (ImGui::MenuItem("Delete", "Del", false, canEditEntity)) {
            actionDeleteSelected();
        }
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Add")) {
        constexpr std::array<scene::PrimitiveType, 5> kPrimitives = {
            scene::PrimitiveType::Sphere,   scene::PrimitiveType::Box,
            scene::PrimitiveType::Cylinder, scene::PrimitiveType::Cone,
            scene::PrimitiveType::Plane,
        };
        for (const auto prim : kPrimitives) {
            const std::string_view name = scene::primitiveTypeName(prim);
            if (ImGui::MenuItem(name.data())) {
                actionAddPrimitive(prim);
            }
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Point Light")) {
            actionAddLight(scene::LightType::Point);
        }
        if (ImGui::MenuItem("Directional Light")) {
            actionAddLight(scene::LightType::Directional);
        }
        if (ImGui::MenuItem("Area Light")) {
            actionAddLight(scene::LightType::Area);
        }
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("View")) {
        const char* layoutLabel =
            m_quadViewport.isMaximized() ? "Quad View" : "Maximize Active Viewport";
        if (ImGui::MenuItem(layoutLabel, "Alt+W")) {
            m_quadViewport.toggleMaximizeActive();
        }
        if (ImGui::MenuItem("Toggle Grids")) {
            m_quadViewport.toggleAllGrids();
        }
        if (ImGui::MenuItem("Reset Cameras")) {
            m_quadViewport.resetCameras();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Frame Selected (Active)", "F")) {
            actionFrameSelection(false);
        }
        if (ImGui::MenuItem("Frame Selected (All Views)", "Shift+F")) {
            actionFrameSelection(true);
        }
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Render")) {
        if (ImGui::MenuItem("Render Scene...", mac ? "Cmd+R" : "Ctrl+R")) {
            m_renderPanel.openSettingsWindow();
        }
        if (ImGui::MenuItem("Quick Render", "F9")) {
            actionRenderScene();
        }
        if (ImGui::MenuItem("Show Render Output")) {
            m_renderPanel.open();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Cancel Render", "Esc", false, m_renderPanel.isRendering())) {
            m_renderPanel.cancelRender();
            m_statusMessage = "Cancelling render...";
        }
        if (ImGui::MenuItem("Save Render as PNG...", nullptr, false, m_renderPanel.hasImage())) {
            actionSavePngDialog();
        }
        ImGui::EndMenu();
    }

    ImGui::EndMainMenuBar();
}

void EditorApp::drawTopToolbar() {
    const ImGuiViewport* mainViewport = ImGui::GetMainViewport();

    ImGui::SetNextWindowPos(mainViewport->WorkPos);
    ImGui::SetNextWindowSize(ImVec2(mainViewport->WorkSize.x, kTopToolbarHeight));
    ImGui::SetNextWindowViewport(mainViewport->ID);

    constexpr ImGuiWindowFlags barFlags =
        ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar |
        ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_NoBringToFrontOnFocus;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 5.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(4.0f, 0.0f));

    if (ImGui::Begin("##TopStudioToolbar", nullptr, barFlags)) {
        const GizmoTool tool = m_quadViewport.tool();
        if (drawToolbarIconButton("##ToolSelect", ToolbarIcon::Select, tool == GizmoTool::Select,
                                  "Select (Q)")) {
            m_quadViewport.setTool(GizmoTool::Select);
        }
        ImGui::SameLine();
        if (drawToolbarIconButton("##ToolMove", ToolbarIcon::Move, tool == GizmoTool::Translate,
                                  "Move (W)")) {
            m_quadViewport.setTool(GizmoTool::Translate);
        }
        ImGui::SameLine();
        if (drawToolbarIconButton("##ToolRotate", ToolbarIcon::Rotate, tool == GizmoTool::Rotate,
                                  "Rotate (E)")) {
            m_quadViewport.setTool(GizmoTool::Rotate);
        }
        ImGui::SameLine();
        if (drawToolbarIconButton("##ToolScale", ToolbarIcon::Scale, tool == GizmoTool::Scale,
                                  "Scale (R)")) {
            m_quadViewport.setTool(GizmoTool::Scale);
        }

        drawToolbarDivider();

        const bool isLocal = (m_quadViewport.space() == GizmoSpace::Local);
        if (drawToolbarIconButton(
                "##ToolSpace", isLocal ? ToolbarIcon::SpaceLocal : ToolbarIcon::SpaceWorld, isLocal,
                isLocal ? "Transform Space: Local (X) — click for World"
                        : "Transform Space: World (X) — click for Local")) {
            m_quadViewport.toggleSpace();
        }
        ImGui::SameLine();
        const bool snapOn = m_quadViewport.snapEnabled();
        if (drawToolbarIconButton("##ToolSnap", ToolbarIcon::Snap, snapOn,
                                  snapOn ? "Snap: ON — click to disable"
                                         : "Snap: OFF — click to enable")) {
            m_quadViewport.setSnapEnabled(!snapOn);
        }

        drawToolbarDivider();

        const bool maximized = m_quadViewport.isMaximized();
        if (drawToolbarIconButton(
                "##ToolLayout", maximized ? ToolbarIcon::QuadView : ToolbarIcon::Maximize,
                maximized,
                maximized ? "Return to Quad View (Alt+W)" : "Maximize Active Viewport (Alt+W)")) {
            m_quadViewport.toggleMaximizeActive();
        }
        ImGui::SameLine();
        if (drawToolbarIconButton("##ToolResetViews", ToolbarIcon::ResetViews, false,
                                  "Reset All Viewport Cameras")) {
            m_quadViewport.resetCameras();
        }

        // Right-aligned panel visibility toggles (Scene left sidebar + Inspector right sidebar)
        constexpr float kRightGroupW = 28.0f * 2.0f + 4.0f;
        const float rightX = ImGui::GetWindowContentRegionMax().x - kRightGroupW;
        if (rightX > ImGui::GetCursorPosX() + 12.0f) {
            ImGui::SameLine(rightX);
        } else {
            drawToolbarDivider();
        }
        if (drawToolbarIconButton("##ToggleScenePanel", ToolbarIcon::SidebarLeft, m_showScenePanel,
                                  m_showScenePanel ? "Hide Scene Panel" : "Show Scene Panel")) {
            m_showScenePanel = !m_showScenePanel;
        }
        ImGui::SameLine();
        if (drawToolbarIconButton(
                "##ToggleInspectorPanel", ToolbarIcon::SidebarRight, m_showInspectorPanel,
                m_showInspectorPanel ? "Hide Inspector Panel" : "Show Inspector Panel")) {
            m_showInspectorPanel = !m_showInspectorPanel;
        }
    }
    ImGui::End();
    ImGui::PopStyleVar(4);
}

void EditorApp::drawDockspaceAndPanels() {
    const ImGuiViewport* mainViewport = ImGui::GetMainViewport();
    const float statusBarHeight = ImGui::GetFrameHeight() + 6.0f;
    const ImVec2 dockPos(mainViewport->WorkPos.x, mainViewport->WorkPos.y + kTopToolbarHeight);
    const ImVec2 dockSize(
        std::max(1.0f, mainViewport->WorkSize.x),
        std::max(1.0f, mainViewport->WorkSize.y - kTopToolbarHeight - statusBarHeight));

    ImGui::SetNextWindowPos(dockPos);
    ImGui::SetNextWindowSize(dockSize);
    ImGui::SetNextWindowViewport(mainViewport->ID);

    constexpr ImGuiWindowFlags hostFlags =
        ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin("##RaySplitterDockHost", nullptr, hostFlags);
    ImGui::PopStyleVar(3);

    const ImGuiID dockspaceId = ImGui::GetID("RaySplitterDockSpace");

    // Initialize default 20% Left / 55% Center / 25% Right workspace layout on first run.
    if (!m_dockLayoutInitialized) {
        m_dockLayoutInitialized = true;
        if (ImGui::DockBuilderGetNode(dockspaceId) == nullptr) {
            ImGui::DockBuilderAddNode(dockspaceId, ImGuiDockNodeFlags_DockSpace);
            ImGui::DockBuilderSetNodeSize(dockspaceId, dockSize);

            ImGuiID dockMain = dockspaceId;
            const ImGuiID dockLeft =
                ImGui::DockBuilderSplitNode(dockMain, ImGuiDir_Left, 0.20f, nullptr, &dockMain);
            // Remaining width is 80%; 0.25 / 0.80 = 0.3125 gives 25% Right and 55% Center.
            const ImGuiID dockRight =
                ImGui::DockBuilderSplitNode(dockMain, ImGuiDir_Right, 0.3125f, nullptr, &dockMain);

            ImGui::DockBuilderDockWindow("Scene Hierarchy", dockLeft);
            ImGui::DockBuilderDockWindow("Inspector", dockRight);
            ImGui::DockBuilderDockWindow("Viewports", dockMain);
            ImGui::DockBuilderFinish(dockspaceId);
        }
    }

    ImGui::DockSpace(dockspaceId, ImVec2(0.0f, 0.0f), ImGuiDockNodeFlags_None);
    ImGui::End();

    // Refresh native display size each frame so moving the window across monitors immediately
    // updates the Native Display preset in Render Output.
    const glm::uvec2 nativeRes = queryNativeDisplayResolution();
    m_renderPanel.setNativeDisplaySize(nativeRes.x, nativeRes.y);

    bool sceneMutated = false;
    bool requestSavePng = false;
    bool requestImportModel = false;
    bool requestOpenHdri = false;
    std::optional<TextureBrowseRequest> textureBrowseRequest;

    if (m_showScenePanel &&
        m_hierarchyPanel.draw(m_scene, m_selection, m_undoStack, &requestImportModel)) {
        ++m_sceneVersion;
        sceneMutated = true;
    }
    if (m_quadViewport.draw(m_scene, m_selection, m_undoStack, *m_backend, m_sceneVersion,
                            m_renderPanel.selectedEngineId(), m_renderPanel.isRendering())) {
        sceneMutated = true;
    }
    if (m_showInspectorPanel &&
        m_inspectorPanel.draw(m_scene, m_selection, m_undoStack, &textureBrowseRequest)) {
        ++m_sceneVersion;
        sceneMutated = true;
    }
    if (m_renderPanel.draw(m_scene, m_selection, m_undoStack, *m_backend, requestSavePng,
                           &requestOpenHdri)) {
        ++m_sceneVersion;
        sceneMutated = true;
    }

    if (requestImportModel) {
        actionImportModelDialog();
    }
    if (textureBrowseRequest.has_value()) {
        actionOpenTextureDialog(*textureBrowseRequest);
    }
    if (requestOpenHdri) {
        actionOpenEnvironmentMapDialog();
    }
    if (requestSavePng) {
        actionSavePngDialog();
    }

    if (sceneMutated && !m_dirty) {
        m_dirty = true;
        updateWindowTitle();
    }
}

void EditorApp::drawStatusBar() {
    const ImGuiViewport* mainViewport = ImGui::GetMainViewport();
    const float statusBarHeight = ImGui::GetFrameHeight() + 6.0f;

    ImGui::SetNextWindowPos(
        ImVec2(mainViewport->WorkPos.x,
               mainViewport->WorkPos.y + mainViewport->WorkSize.y - statusBarHeight));
    ImGui::SetNextWindowSize(ImVec2(mainViewport->WorkSize.x, statusBarHeight));
    ImGui::SetNextWindowViewport(mainViewport->ID);

    constexpr ImGuiWindowFlags barFlags =
        ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_NoBringToFrontOnFocus;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 3.0f));

    if (ImGui::Begin("##StatusBar", nullptr, barFlags)) {
        const char* backendName = m_backend ? m_backend->name() : "None";
        const char* toolName = m_quadViewport.isFlyModeActive()
                                   ? "Fly Mode [Esc]"
                                   : gizmoToolName(m_quadViewport.tool());
        const char* spaceName = (m_quadViewport.space() == GizmoSpace::World) ? "World" : "Local";
        const char* snapText = m_quadViewport.snapEnabled() ? "ON" : "OFF";

        const std::string fileDisplay =
            m_currentFilePath.has_value() ? pathToUtf8String(*m_currentFilePath) : "Untitled";

        const bool isRendering = m_renderPanel.isRendering();
        if (!isRendering && (m_wasRendering || m_statusMessage == "Rendering scene..." ||
                             m_statusMessage == "Cancelling render...")) {
            m_statusMessage = m_renderPanel.statusSummary();
        }
        m_wasRendering = isRendering;
        const std::string statusDisplay =
            isRendering ? m_renderPanel.statusSummary() : m_statusMessage;

        ImGui::Text("%s  |  %s  |  %s  |  Snap: %s  |  %s%s  |  ", backendName, toolName, spaceName,
                    snapText, fileDisplay.c_str(), m_dirty ? "*" : "");
        ImGui::SameLine(0.0f, 0.0f);
        if (!isRendering && isErrorStatusMessage(statusDisplay)) {
            ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.42f, 1.0f), "%s", statusDisplay.c_str());
        } else {
            ImGui::TextUnformatted(statusDisplay.c_str());
        }

        char fpsBuf[32]{};
        std::snprintf(fpsBuf, sizeof(fpsBuf), "%.1f FPS", ImGui::GetIO().Framerate);
        const float fpsWidth = ImGui::CalcTextSize(fpsBuf).x;
        const float rightX = ImGui::GetWindowWidth() - fpsWidth - 10.0f;
        if (rightX > ImGui::GetCursorPosX()) {
            ImGui::SameLine(rightX);
            ImGui::TextUnformatted(fpsBuf);
        }
    }
    ImGui::End();

    ImGui::PopStyleVar(3);
}

void EditorApp::processCompletedFileDialogs() {
    while (auto dialogResult = m_fileDialogs.pollResult()) {
        if (!dialogResult->error.empty()) {
            core::logError("FileDialog", dialogResult->error);
            m_statusMessage = "Dialog error: " + dialogResult->error;
            continue;
        }
        if (!dialogResult->accepted) {
            m_statusMessage = "File dialog canceled";
            continue;
        }

        switch (dialogResult->action) {
        case FileDialogAction::OpenScene:
            if (isSupportedModelExtension(dialogResult->path)) {
                openModelAsNewScene(dialogResult->path);
            } else {
                loadSceneFromDisk(dialogResult->path);
            }
            break;
        case FileDialogAction::SaveScene: {
            std::filesystem::path savePath = dialogResult->path;
            if (!io::hasRaySplitterArchiveExtension(savePath) && !hasJsonExtension(savePath)) {
                savePath += ".raysplitter";
            }
            saveSceneToDisk(savePath);
            break;
        }
        case FileDialogAction::ExportGlb: {
            std::filesystem::path glbPath = dialogResult->path;
            if (!hasGlbExtension(glbPath)) {
                glbPath += ".glb";
            }
            exportGlbToDisk(glbPath);
            break;
        }
        case FileDialogAction::SavePng: {
            std::filesystem::path pngPath = dialogResult->path;
            if (!hasPngExtension(pngPath)) {
                pngPath += ".png";
            }
            const auto saveResult = m_renderPanel.savePngToDisk(pngPath);
            if (saveResult.isErr()) {
                core::logError("ImageIO", saveResult.error());
                const std::string msg = "PNG export failed: " + saveResult.error();
                m_statusMessage = msg;
                m_renderPanel.setExportFeedback(msg, true);
                showErrorDialog("Failed to Save PNG", saveResult.error());
            } else {
                if (!pngPath.parent_path().empty()) {
                    m_lastExportDir = pngPath.parent_path();
                }
                const std::string msg = "Saved PNG: " + pathToUtf8String(pngPath);
                m_statusMessage = "Saved PNG: " + pathToUtf8String(pngPath.filename());
                m_renderPanel.setExportFeedback(msg, false);
            }
            break;
        }
        case FileDialogAction::ImportModel:
            importModelFromDisk(dialogResult->path);
            break;
        case FileDialogAction::OpenTextureAlbedo:
        case FileDialogAction::OpenTextureNormal:
        case FileDialogAction::OpenTextureMetallicRoughness:
        case FileDialogAction::OpenTextureEmissive:
            assignMaterialTextureFromDisk(core::MaterialId{dialogResult->targetId},
                                          dialogResult->action, dialogResult->path);
            break;
        case FileDialogAction::OpenEnvironmentMap:
            loadEnvironmentMapFromDisk(dialogResult->path);
            break;
        }
    }
}

void EditorApp::updateWindowTitle() {
    if (m_window == nullptr) {
        return;
    }
    const std::string docName = m_currentFilePath.has_value()
                                    ? pathToUtf8String(m_currentFilePath->filename())
                                    : std::string("Untitled");
    const std::string title = "RaySplitter - " + docName + (m_dirty ? "*" : "");
    SDL_SetWindowTitle(m_window, title.c_str());
}

glm::uvec2 EditorApp::queryNativeDisplayResolution() const noexcept {
    constexpr glm::uvec2 kFallbackRes{3840u, 2160u};
    constexpr long kMinNativeDim = 320L;
    constexpr long kMaxNativeDim = 16384L;

    SDL_DisplayID displayId = (m_window != nullptr) ? SDL_GetDisplayForWindow(m_window) : 0;
    if (displayId == 0) {
        displayId = SDL_GetPrimaryDisplay();
    }
    if (displayId == 0) {
        return kFallbackRes;
    }

    const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(displayId);
    if (mode == nullptr || mode->w <= 0 || mode->h <= 0) {
        return kFallbackRes;
    }

    const float density = (std::isfinite(mode->pixel_density) && mode->pixel_density > 0.0f)
                              ? mode->pixel_density
                              : 1.0f;
    const double physW = static_cast<double>(mode->w) * static_cast<double>(density);
    const double physH = static_cast<double>(mode->h) * static_cast<double>(density);
    if (!std::isfinite(physW) || !std::isfinite(physH)) {
        return kFallbackRes;
    }

    const long w = std::clamp(std::lround(physW), kMinNativeDim, kMaxNativeDim);
    const long h = std::clamp(std::lround(physH), kMinNativeDim, kMaxNativeDim);
    return glm::uvec2{static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
}

void EditorApp::actionNewScene() {
    m_quadViewport.cancelActiveInteractions();
    m_quadViewport.invalidatePreview();
    m_inspectorPanel.resetPendingEdit(true);
    m_renderPanel.resetPendingEdit();
    m_scene = scene::Scene::createDefaultScene();
    const glm::uvec2 nativeRes = queryNativeDisplayResolution();
    m_scene.renderSettings().width = nativeRes.x;
    m_scene.renderSettings().height = nativeRes.y;
    m_renderPanel.setNativeDisplaySize(nativeRes.x, nativeRes.y);
    m_selection = {};
    m_undoStack.clear();
    m_currentFilePath.reset();
    ++m_sceneVersion;
    m_dirty = false;
    m_quadViewport.resetCameras();
    m_statusMessage = "Created new default scene";
    updateWindowTitle();
}

namespace {

[[nodiscard]] std::filesystem::path
resolveWritableUserFolder(std::initializer_list<SDL_Folder> candidates) {
    for (const SDL_Folder folder : candidates) {
        if (const char* raw = SDL_GetUserFolder(folder); raw != nullptr && raw[0] != '\0') {
            std::filesystem::path p = io::RecentFiles::utf8ToPath(raw);
            std::error_code ec;
            if (!p.empty() && std::filesystem::is_directory(p, ec) && !ec) {
                return p;
            }
        }
    }
    return {};
}

} // namespace

void EditorApp::showErrorDialog(const char* title, const std::string& message) const noexcept {
    if (title == nullptr || message.empty()) {
        return;
    }
    SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, title, message.c_str(), m_window);
}

std::filesystem::path EditorApp::defaultSceneDirectory() const {
    std::error_code ec;
    if (m_currentFilePath.has_value() && !m_currentFilePath->parent_path().empty() &&
        std::filesystem::is_directory(m_currentFilePath->parent_path(), ec) && !ec) {
        return m_currentFilePath->parent_path();
    }
    if (!m_lastSceneDir.empty() && std::filesystem::is_directory(m_lastSceneDir, ec) && !ec) {
        return m_lastSceneDir;
    }
    return resolveWritableUserFolder({SDL_FOLDER_DOCUMENTS, SDL_FOLDER_DESKTOP, SDL_FOLDER_HOME});
}

std::filesystem::path EditorApp::defaultExportDirectory() const {
    std::error_code ec;
    if (!m_lastExportDir.empty() && std::filesystem::is_directory(m_lastExportDir, ec) && !ec) {
        return m_lastExportDir;
    }
    if (m_currentFilePath.has_value() && !m_currentFilePath->parent_path().empty() &&
        std::filesystem::is_directory(m_currentFilePath->parent_path(), ec) && !ec) {
        return m_currentFilePath->parent_path();
    }
    return resolveWritableUserFolder(
        {SDL_FOLDER_DESKTOP, SDL_FOLDER_PICTURES, SDL_FOLDER_DOCUMENTS, SDL_FOLDER_HOME});
}

std::filesystem::path EditorApp::defaultAssetDirectory() const {
    std::error_code ec;
    if (!m_lastAssetDir.empty() && std::filesystem::is_directory(m_lastAssetDir, ec) && !ec) {
        return m_lastAssetDir;
    }
    if (m_currentFilePath.has_value() && !m_currentFilePath->parent_path().empty() &&
        std::filesystem::is_directory(m_currentFilePath->parent_path(), ec) && !ec) {
        return m_currentFilePath->parent_path();
    }
    return resolveWritableUserFolder(
        {SDL_FOLDER_DOCUMENTS, SDL_FOLDER_DOWNLOADS, SDL_FOLDER_DESKTOP, SDL_FOLDER_HOME});
}

void EditorApp::actionOpenSceneDialog() {
    m_fileDialogs.requestOpenScene(m_window, defaultSceneDirectory());
}

void EditorApp::actionImportModelDialog() {
    m_fileDialogs.requestImportModel(m_window, defaultAssetDirectory());
}

void EditorApp::actionOpenTextureDialog(const TextureBrowseRequest& request) {
    if (!request.materialId.valid()) {
        return;
    }
    m_fileDialogs.requestOpenTexture(m_window, request.slotAction, request.materialId,
                                     defaultAssetDirectory());
}

void EditorApp::actionOpenEnvironmentMapDialog() {
    m_fileDialogs.requestOpenEnvironmentMap(m_window, defaultAssetDirectory());
}

void EditorApp::actionSaveScene() {
    if (m_currentFilePath.has_value()) {
        saveSceneToDisk(*m_currentFilePath);
    } else {
        actionSaveSceneAsDialog();
    }
}

void EditorApp::actionSaveSceneAsDialog() {
    std::filesystem::path defaultPath;
    if (m_currentFilePath.has_value()) {
        defaultPath = *m_currentFilePath;
    } else {
        const std::filesystem::path dir = defaultSceneDirectory();
        defaultPath = dir.empty() ? std::filesystem::path("untitled.raysplitter")
                                  : (dir / "untitled.raysplitter");
    }
    m_fileDialogs.requestSaveScene(m_window, defaultPath);
}

void EditorApp::actionExportGlbDialog() {
    std::filesystem::path glbName("scene.glb");
    if (m_currentFilePath.has_value()) {
        const std::filesystem::path stem = projectFileBaseStem(*m_currentFilePath);
        if (!stem.empty()) {
            glbName = stem;
            glbName += ".glb";
        }
    }
    const std::filesystem::path exportDir = defaultExportDirectory();
    const std::filesystem::path defaultPath = exportDir.empty() ? glbName : (exportDir / glbName);
    m_fileDialogs.requestExportGlb(m_window, defaultPath);
}

void EditorApp::actionSavePngDialog() {
    std::filesystem::path pngName("render.png");
    if (m_currentFilePath.has_value()) {
        const std::filesystem::path stem = projectFileBaseStem(*m_currentFilePath);
        if (!stem.empty()) {
            pngName = stem;
            pngName += ".png";
        }
    }
    const std::filesystem::path exportDir = defaultExportDirectory();
    const std::filesystem::path defaultPath = exportDir.empty() ? pngName : (exportDir / pngName);
    m_fileDialogs.requestSavePng(m_window, defaultPath);
}

void EditorApp::actionRenderScene() {
    // Synchronously stop any running Live Preview worker before launching Render Output so two
    // ray-tracing engines never contend on CPU/Metal GPU resources (C6-010).
    m_quadViewport.pausePreviewForFinalRender();
    m_renderPanel.startRender(m_scene);
    if (m_renderPanel.isRendering()) {
        m_statusMessage = "Rendering scene...";
    } else {
        m_statusMessage = m_renderPanel.statusSummary();
    }
}

void EditorApp::actionFrameSelection(bool allPanes) {
    if (m_quadViewport.frameSelection(m_scene, m_selection, allPanes, &m_undoStack)) {
        ++m_sceneVersion;
        m_dirty = true;
        updateWindowTitle();
    }
}

void EditorApp::actionAddPrimitive(scene::PrimitiveType primitive) {
    const std::string_view name = scene::primitiveTypeName(primitive);
    m_undoStack.pushUndoState(m_scene, "Add " + std::string(name));
    const core::ObjectId id =
        m_scene.addObject(primitive, {}, defaultTransformForPrimitive(primitive));
    m_selection = scene::Selection{scene::SelectionKind::Object, id.value};
    ++m_sceneVersion;
    m_dirty = true;
    m_statusMessage = "Added " + std::string(name);
    updateWindowTitle();
}

void EditorApp::actionAddLight(scene::LightType type) {
    const std::string label = std::string(scene::lightTypeName(type)) + " Light";
    m_undoStack.pushUndoState(m_scene, "Add " + label);
    const core::LightId id = m_scene.addLight(type, {}, defaultTransformForLight(type));
    if (type == scene::LightType::Area) {
        if (auto* light = m_scene.findLight(id)) {
            light->intensity = 8.0f;
            light->width = 2.5f;
            light->height = 2.0f;
        }
    }
    m_selection = scene::Selection{scene::SelectionKind::Light, id.value};
    ++m_sceneVersion;
    m_dirty = true;
    m_statusMessage = "Added " + label;
    updateWindowTitle();
}

void EditorApp::actionDuplicateSelected() {
    m_quadViewport.commitActiveInteractions(m_scene, m_undoStack);
    if (m_selection.kind == scene::SelectionKind::Object) {
        // Collect selected IDs in scene order so duplicated groups preserve child ordering.
        std::vector<core::ObjectId> orderedIds;
        orderedIds.reserve(m_selection.selectedObjectCount());
        for (const auto& obj : m_scene.objects()) {
            if (m_selection.isObjectSelected(obj.id)) {
                orderedIds.push_back(obj.id);
            }
        }
        if (orderedIds.empty()) {
            return;
        }

        // If every member of a single non-empty group is duplicated together, assign a new
        // "<Group> Copy" group name; otherwise preserve each object's existing groupName.
        std::string copyGroupName;
        if (const scene::SceneObject* firstObj = m_scene.findObject(orderedIds.front());
            firstObj != nullptr && !firstObj->groupName.empty()) {
            const std::string& grp = firstObj->groupName;
            bool allSameGroup = true;
            for (const core::ObjectId oid : orderedIds) {
                const scene::SceneObject* o = m_scene.findObject(oid);
                if (o == nullptr || o->groupName != grp) {
                    allSameGroup = false;
                    break;
                }
            }
            if (allSameGroup) {
                size_t totalInGroup = 0;
                for (const auto& obj : m_scene.objects()) {
                    if (obj.groupName == grp) {
                        ++totalInGroup;
                    }
                }
                if (totalInGroup == orderedIds.size()) {
                    copyGroupName = makeUniqueGroupCopyName(m_scene, grp);
                }
            }
        }

        scene::Scene before = m_scene;
        std::vector<core::ObjectId> newIds;
        newIds.reserve(orderedIds.size());
        for (const core::ObjectId oid : orderedIds) {
            const core::ObjectId newId = m_scene.duplicateObject(oid);
            if (newId.valid()) {
                if (!copyGroupName.empty()) {
                    if (auto* dup = m_scene.findObject(newId)) {
                        dup->groupName = copyGroupName;
                    }
                }
                newIds.push_back(newId);
            }
        }
        if (!newIds.empty()) {
            const std::string undoLabel =
                (newIds.size() == 1u) ? "Duplicate Object"
                                      : ("Duplicate " + std::to_string(newIds.size()) + " Objects");
            m_undoStack.pushUndoState(std::move(before), undoLabel);
            m_selection.setObjects(newIds);
            ++m_sceneVersion;
            m_dirty = true;
            m_statusMessage = (newIds.size() == 1u)
                                  ? "Duplicated object"
                                  : ("Duplicated " + std::to_string(newIds.size()) + " objects");
            updateWindowTitle();
        }
    } else if (m_selection.kind == scene::SelectionKind::Light) {
        scene::Scene before = m_scene;
        const core::LightId newId = m_scene.duplicateLight(core::LightId{m_selection.id});
        if (newId.valid()) {
            m_undoStack.pushUndoState(std::move(before), "Duplicate Light");
            m_selection = scene::Selection{scene::SelectionKind::Light, newId.value};
            ++m_sceneVersion;
            m_dirty = true;
            m_statusMessage = "Duplicated light";
            updateWindowTitle();
        }
    }
}

void EditorApp::actionDeleteSelected() {
    m_quadViewport.commitActiveInteractions(m_scene, m_undoStack);
    m_inspectorPanel.resetPendingEdit(false);
    m_renderPanel.resetPendingEdit();
    if (m_selection.kind == scene::SelectionKind::Object) {
        const std::vector<core::ObjectId> selectedIds = m_selection.selectedObjectIds();
        if (selectedIds.empty()) {
            return;
        }
        scene::Scene before = m_scene;
        size_t removedCount = 0;
        for (const core::ObjectId oid : selectedIds) {
            if (m_scene.removeObject(oid)) {
                ++removedCount;
            }
        }
        if (removedCount > 0u) {
            const std::string undoLabel =
                (removedCount == 1u) ? "Delete Object"
                                     : ("Delete " + std::to_string(removedCount) + " Objects");
            m_undoStack.pushUndoState(std::move(before), undoLabel);
            m_selection.clear();
            ++m_sceneVersion;
            m_dirty = true;
            m_statusMessage = (removedCount == 1u)
                                  ? "Deleted object"
                                  : ("Deleted " + std::to_string(removedCount) + " objects");
            updateWindowTitle();
        }
    } else if (m_selection.kind == scene::SelectionKind::Light) {
        scene::Scene before = m_scene;
        if (m_scene.removeLight(core::LightId{m_selection.id})) {
            m_undoStack.pushUndoState(std::move(before), "Delete Light");
            m_selection.clear();
            ++m_sceneVersion;
            m_dirty = true;
            m_statusMessage = "Deleted light";
            updateWindowTitle();
        }
    }
}

void EditorApp::actionSelectAllObjects() {
    std::vector<core::ObjectId> visibleIds;
    visibleIds.reserve(m_scene.objects().size());
    for (const auto& obj : m_scene.objects()) {
        if (obj.visible) {
            visibleIds.push_back(obj.id);
        }
    }
    if (visibleIds.empty()) {
        m_selection.clear();
        m_statusMessage = "No visible objects to select";
        return;
    }
    m_selection.setObjects(visibleIds);
    m_statusMessage = (visibleIds.size() == 1u)
                          ? "Selected 1 object"
                          : ("Selected " + std::to_string(visibleIds.size()) + " objects");
}

void EditorApp::actionGroupSelected() {
    m_quadViewport.commitActiveInteractions(m_scene, m_undoStack);
    if (m_selection.kind != scene::SelectionKind::Object) {
        return;
    }
    std::vector<scene::SceneObject*> selectedObjs;
    for (const core::ObjectId oid : m_selection.selectedObjectIds()) {
        if (auto* obj = m_scene.findObject(oid)) {
            selectedObjs.push_back(obj);
        }
    }
    if (selectedObjs.size() < 2u) {
        m_statusMessage = "Select 2 or more objects to group";
        return;
    }

    m_inspectorPanel.resetPendingEdit(false);
    const std::string groupName = generateNextGroupName(m_scene);
    m_undoStack.pushUndoState(m_scene, "Group " + std::to_string(selectedObjs.size()) + " Objects");
    for (scene::SceneObject* obj : selectedObjs) {
        obj->groupName = groupName;
    }
    ++m_sceneVersion;
    m_dirty = true;
    m_statusMessage =
        "Grouped " + std::to_string(selectedObjs.size()) + " objects into '" + groupName + "'";
    updateWindowTitle();
}

void EditorApp::actionUngroupSelected() {
    m_quadViewport.commitActiveInteractions(m_scene, m_undoStack);
    if (m_selection.kind != scene::SelectionKind::Object) {
        return;
    }
    std::vector<scene::SceneObject*> groupedObjs;
    for (const core::ObjectId oid : m_selection.selectedObjectIds()) {
        if (auto* obj = m_scene.findObject(oid); obj != nullptr && !obj->groupName.empty()) {
            groupedObjs.push_back(obj);
        }
    }
    if (groupedObjs.empty()) {
        m_statusMessage = "Selected objects are not in a group";
        return;
    }

    m_inspectorPanel.resetPendingEdit(false);
    const std::string undoLabel =
        (groupedObjs.size() == 1u) ? "Ungroup Object"
                                   : ("Ungroup " + std::to_string(groupedObjs.size()) + " Objects");
    m_undoStack.pushUndoState(m_scene, undoLabel);
    for (scene::SceneObject* obj : groupedObjs) {
        obj->groupName.clear();
    }
    ++m_sceneVersion;
    m_dirty = true;
    m_statusMessage = (groupedObjs.size() == 1u)
                          ? "Ungrouped 1 object"
                          : ("Ungrouped " + std::to_string(groupedObjs.size()) + " objects");
    updateWindowTitle();
}

void EditorApp::actionUndo() {
    m_quadViewport.commitActiveInteractions(m_scene, m_undoStack);
    m_inspectorPanel.resetPendingEdit(false);
    m_renderPanel.resetPendingEdit();
    if (!m_undoStack.canUndo()) {
        return;
    }
    const std::string label = m_undoStack.nextUndoLabel();
    if (m_undoStack.undo(m_scene)) {
        m_selection.pruneInvalid(m_scene);
        ++m_sceneVersion;
        m_dirty = true;
        m_statusMessage = label.empty() ? "Undid change" : ("Undid " + label);
        updateWindowTitle();
    }
}

void EditorApp::actionRedo() {
    m_quadViewport.commitActiveInteractions(m_scene, m_undoStack);
    m_inspectorPanel.resetPendingEdit(false);
    m_renderPanel.resetPendingEdit();
    if (!m_undoStack.canRedo()) {
        return;
    }
    const std::string label = m_undoStack.nextRedoLabel();
    if (m_undoStack.redo(m_scene)) {
        m_selection.pruneInvalid(m_scene);
        ++m_sceneVersion;
        m_dirty = true;
        m_statusMessage = label.empty() ? "Redid change" : ("Redid " + label);
        updateWindowTitle();
    }
}

void EditorApp::initRecentFiles() {
    if (char* prefDir = SDL_GetPrefPath(nullptr, "RaySplitter")) {
        m_recentFilesStorePath = io::RecentFiles::utf8ToPath(prefDir) / "recent_files.json";
        SDL_free(prefDir);
        const auto loadRes = m_recentFiles.loadFromFile(m_recentFilesStorePath);
        if (loadRes.isErr()) {
            core::logWarn("Editor", "Ignoring unreadable recent files store: " + loadRes.error());
        }
    }
}

void EditorApp::recordRecentFile(const std::filesystem::path& path) {
    m_recentFiles.add(path);
    persistRecentFiles();
}

void EditorApp::persistRecentFiles() {
    if (m_recentFilesStorePath.empty()) {
        return;
    }
    const auto saveRes = m_recentFiles.saveToFile(m_recentFilesStorePath);
    if (saveRes.isErr()) {
        core::logWarn("Editor", "Could not persist recent files: " + saveRes.error());
    }
}

void EditorApp::actionOpenRecentFile(const std::filesystem::path& path) {
    if (loadSceneFromDisk(path)) {
        return;
    }
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) && !ec) {
        if (m_recentFiles.remove(path)) {
            persistRecentFiles();
            m_statusMessage =
                "Recent file not found (removed from list): " + pathToUtf8String(path.filename());
        }
    }
}

void EditorApp::actionClearRecentFiles() {
    m_recentFiles.clear();
    persistRecentFiles();
    m_statusMessage = "Cleared recent scenes";
}

bool EditorApp::loadSceneFromDisk(const std::filesystem::path& path) {
    auto loadResult = io::loadProjectFromFile(path);
    if (loadResult.isErr()) {
        core::logError("SceneIO", loadResult.error());
        m_statusMessage = "Load failed: " + loadResult.error();
        showErrorDialog("Failed to Load Scene", loadResult.error());
        return false;
    }

    m_quadViewport.cancelActiveInteractions();
    m_quadViewport.invalidatePreview();
    syncFlyMouseCapture();
    m_inspectorPanel.resetPendingEdit(true);
    m_renderPanel.resetPendingEdit();
    m_scene = std::move(loadResult.value());
    m_selection = {};
    ++m_sceneVersion;
    m_undoStack.clear();
    m_currentFilePath = path;
    if (!path.parent_path().empty()) {
        m_lastSceneDir = path.parent_path();
    }
    m_dirty = false;
    recordRecentFile(path);
    m_statusMessage = "Loaded " + pathToUtf8String(path.filename());
    updateWindowTitle();
    return true;
}

void EditorApp::saveSceneToDisk(const std::filesystem::path& path) {
    auto saveResult = io::saveProjectToFile(m_scene, path);
    if (saveResult.isErr()) {
        core::logError("SceneIO", saveResult.error());
        m_statusMessage = "Save failed: " + saveResult.error();
        showErrorDialog("Failed to Save Scene", saveResult.error());
        return;
    }

    m_currentFilePath = path;
    if (!path.parent_path().empty()) {
        m_lastSceneDir = path.parent_path();
    }
    m_dirty = false;
    recordRecentFile(path);
    m_statusMessage = "Saved " + pathToUtf8String(path.filename());
    updateWindowTitle();
}

void EditorApp::exportGlbToDisk(const std::filesystem::path& path) {
    auto exportResult =
        io::exportSceneToGlbFile(m_scene, path, io::GlbExportOptions{.skipHiddenObjects = true});
    if (exportResult.isErr()) {
        core::logError("GltfExport", exportResult.error());
        m_statusMessage = "glTF export failed: " + exportResult.error();
        showErrorDialog("Failed to Export glTF (.glb)", exportResult.error());
        return;
    }

    if (!path.parent_path().empty()) {
        m_lastExportDir = path.parent_path();
    }
    m_statusMessage = "Exported glTF: " + pathToUtf8String(path.filename());
}

bool EditorApp::openModelAsNewScene(const std::filesystem::path& path) {
    scene::Scene studio;
    const glm::uvec2 nativeRes = queryNativeDisplayResolution();
    studio.renderSettings().width = nativeRes.x;
    studio.renderSettings().height = nativeRes.y;

    // Clean studio floor + 2-point key/fill lighting so any opened .obj/.gltf/.glb looks great.
    scene::Material floorMat;
    floorMat.name = "Studio Floor";
    floorMat.albedo = glm::vec3{0.34f, 0.37f, 0.42f};
    floorMat.specular = glm::vec3{0.35f, 0.37f, 0.40f};
    floorMat.shininess = 32.0f;
    floorMat.reflectivity = 0.14f;
    floorMat.roughness = 0.72f;
    const core::MaterialId floorMatId = studio.addMaterial(std::move(floorMat));

    studio.addObject(scene::PrimitiveType::Plane, "Studio Floor",
                     core::Transform{glm::vec3{0.0f, 0.0f, 0.0f}, glm::vec3{0.0f},
                                     glm::vec3{16.0f, 1.0f, 16.0f}},
                     floorMatId);

    const core::LightId keyId = studio.addLight(
        scene::LightType::Point, "Key Light",
        core::Transform{glm::vec3{4.5f, 6.0f, 4.5f}, glm::vec3{0.0f}, glm::vec3{1.0f}});
    if (auto* key = studio.findLight(keyId)) {
        key->color = glm::vec3{1.0f, 0.96f, 0.90f};
        key->intensity = 28.0f;
        key->radius = 0.75f;
    }

    const core::LightId fillId =
        studio.addLight(scene::LightType::Directional, "Fill Light",
                        core::Transform{glm::vec3{-4.0f, 5.0f, -3.0f},
                                        glm::vec3{-35.0f, 145.0f, 0.0f}, glm::vec3{1.0f}});
    if (auto* fill = studio.findLight(fillId)) {
        fill->color = glm::vec3{0.78f, 0.86f, 1.0f};
        fill->intensity = 1.15f;
        fill->angularRadiusDeg = 6.0f;
    }

    io::MeshImportOptions opts{};
    opts.normalizeScale = true;
    opts.targetMaxExtent = 2.5f;
    opts.placeOnGroundPlane = true;
    opts.centerXZ = true;

    auto importResult = io::importModelIntoScene(path, studio, opts);
    if (importResult.isErr()) {
        core::logError("MeshImport", importResult.error());
        m_statusMessage = "Import failed: " + importResult.error();
        return false;
    }

    const io::MeshImportSummary& summary = importResult.value();
    for (const auto& warning : summary.warnings) {
        core::logWarn("MeshImport", warning);
    }

    const std::string fileName = pathToUtf8String(path.filename());
    if (summary.addedObjects.empty() && summary.addedMeshes.empty()) {
        m_statusMessage = "Import failed: No geometry found in " + fileName;
        return false;
    }

    // Frame Render Camera cleanly on the combined imported model bounds.
    const core::Aabb modelBounds = computeObjectsWorldBounds(studio, summary.addedObjects);
    const glm::vec3 center =
        modelBounds.valid() ? modelBounds.center() : glm::vec3{0.0f, 0.7f, 0.0f};
    const float radius =
        modelBounds.valid() ? std::max(0.5f, glm::length(modelBounds.extents()) * 0.65f) : 1.5f;
    studio.renderCamera().target = center;
    studio.renderCamera().position =
        center + glm::vec3{radius * 1.45f, radius * 0.95f, radius * 2.1f};
    studio.renderCamera().fovYDeg = 42.0f;

    m_quadViewport.cancelActiveInteractions();
    m_quadViewport.invalidatePreview();
    syncFlyMouseCapture();
    m_inspectorPanel.resetPendingEdit(true);
    m_renderPanel.resetPendingEdit();

    m_scene = std::move(studio);
    m_undoStack.clear();
    m_currentFilePath.reset();
    m_lastAssetDir = path.parent_path();
    m_selection.setObjects(summary.addedObjects);
    ++m_sceneVersion;
    m_dirty = true;
    m_quadViewport.resetCameras();
    m_quadViewport.frameSelection(m_scene, m_selection, true);

    char statusBuf[256]{};
    const size_t meshCount = summary.addedMeshes.size();
    std::snprintf(statusBuf, sizeof(statusBuf), "Opened %s (%zu %s, %u tris)", fileName.c_str(),
                  meshCount, (meshCount == 1u) ? "mesh" : "meshes",
                  static_cast<unsigned>(summary.totalTriangles));
    m_statusMessage = statusBuf;
    updateWindowTitle();
    return true;
}

bool EditorApp::importModelFromDisk(const std::filesystem::path& path) {
    m_quadViewport.commitActiveInteractions(m_scene, m_undoStack);
    syncFlyMouseCapture();
    m_inspectorPanel.resetPendingEdit(false);
    m_renderPanel.resetPendingEdit();

    scene::Scene before = m_scene;

    io::MeshImportOptions opts{};
    opts.normalizeScale = false;
    opts.placeOnGroundPlane = true;
    opts.centerXZ = false;

    auto importResult = io::importModelIntoScene(path, m_scene, opts);
    if (importResult.isErr()) {
        m_scene = std::move(before);
        core::logError("MeshImport", importResult.error());
        m_statusMessage = "Import failed: " + importResult.error();
        return false;
    }

    const io::MeshImportSummary& summary = importResult.value();
    for (const auto& warning : summary.warnings) {
        core::logWarn("MeshImport", warning);
    }

    const std::string fileName = pathToUtf8String(path.filename());
    if (summary.addedObjects.empty() && summary.addedMeshes.empty()) {
        m_scene = std::move(before);
        m_statusMessage = "No geometry found in " + fileName;
        return false;
    }

    // Smart auto-scale: rescale microscopic (< 0.35 m) or giant (> 20 m) models rigidly around
    // their combined center to 2.5 m max extent and rest cleanly on y = 0.
    bool autoScaled = false;
    const core::Aabb combinedBounds = computeObjectsWorldBounds(m_scene, summary.addedObjects);
    if (combinedBounds.valid()) {
        const glm::vec3 extents = combinedBounds.extents();
        const float maxExtent = std::max({extents.x, extents.y, extents.z});
        if (maxExtent > core::kEpsilon && (maxExtent < 0.35f || maxExtent > 20.0f)) {
            constexpr float kAutoScaleTargetExtent = 2.5f;
            const float scaleFactor = kAutoScaleTargetExtent / maxExtent;
            const glm::vec3 pivot = combinedBounds.center();
            const glm::vec3 scaledMin = pivot + (combinedBounds.min - pivot) * scaleFactor;
            const glm::vec3 offset =
                pivot * (1.0f - scaleFactor) + glm::vec3{0.0f, -scaledMin.y, 0.0f};
            for (const core::ObjectId oid : summary.addedObjects) {
                if (auto* obj = m_scene.findObject(oid)) {
                    obj->transform.position = obj->transform.position * scaleFactor + offset;
                    obj->transform.scale = obj->transform.scale * scaleFactor;
                    obj->transform.scale = obj->transform.safeScale();
                }
            }
            autoScaled = true;
        }
    }

    m_lastAssetDir = path.parent_path();
    m_undoStack.pushUndoState(std::move(before), "Import " + fileName);

    if (!summary.addedObjects.empty()) {
        m_selection.setObjects(summary.addedObjects);
    }

    ++m_sceneVersion;
    m_dirty = true;

    char statusBuf[256]{};
    const size_t meshCount = summary.addedMeshes.size();
    std::snprintf(statusBuf, sizeof(statusBuf), "Imported %s (%zu %s, %u tris%s)", fileName.c_str(),
                  meshCount, (meshCount == 1u) ? "mesh" : "meshes",
                  static_cast<unsigned>(summary.totalTriangles), autoScaled ? ", auto-scaled" : "");
    m_statusMessage = statusBuf;

    m_quadViewport.frameSelection(m_scene, m_selection, true);
    updateWindowTitle();
    return true;
}

void EditorApp::assignMaterialTextureFromDisk(core::MaterialId materialId,
                                              FileDialogAction slotAction,
                                              const std::filesystem::path& path) {
    if (m_scene.findMaterial(materialId) == nullptr) {
        m_statusMessage = "Texture assignment skipped: target material no longer exists";
        return;
    }

    scene::TextureColorSpace colorSpace = scene::TextureColorSpace::Srgb;
    const char* undoLabel = "Assign Texture";
    switch (slotAction) {
    case FileDialogAction::OpenTextureAlbedo:
        colorSpace = scene::TextureColorSpace::Srgb;
        undoLabel = "Assign Albedo Map";
        break;
    case FileDialogAction::OpenTextureNormal:
        colorSpace = scene::TextureColorSpace::Linear;
        undoLabel = "Assign Normal Map";
        break;
    case FileDialogAction::OpenTextureMetallicRoughness:
        colorSpace = scene::TextureColorSpace::Linear;
        undoLabel = "Assign Metal/Rough Map";
        break;
    case FileDialogAction::OpenTextureEmissive:
        colorSpace = scene::TextureColorSpace::Srgb;
        undoLabel = "Assign Emissive Map";
        break;
    case FileDialogAction::OpenScene:
    case FileDialogAction::SaveScene:
    case FileDialogAction::SavePng:
    case FileDialogAction::ExportGlb:
    case FileDialogAction::ImportModel:
    case FileDialogAction::OpenEnvironmentMap:
        return;
    }

    auto texResult = io::loadTextureFromFile(path, colorSpace);
    if (texResult.isErr()) {
        core::logError("TextureIO", texResult.error());
        m_statusMessage = "Texture load failed: " + texResult.error();
        return;
    }

    m_inspectorPanel.resetPendingEdit(false);
    m_renderPanel.resetPendingEdit();
    m_lastAssetDir = path.parent_path();

    m_undoStack.pushUndoState(m_scene, undoLabel);
    const core::TextureId texId = m_scene.addTexture(std::move(texResult.value()));

    if (scene::Material* mat = m_scene.findMaterial(materialId)) {
        switch (slotAction) {
        case FileDialogAction::OpenTextureAlbedo:
            mat->albedoTextureId = texId;
            break;
        case FileDialogAction::OpenTextureNormal:
            mat->normalTextureId = texId;
            break;
        case FileDialogAction::OpenTextureMetallicRoughness:
            mat->metallicRoughnessTextureId = texId;
            break;
        case FileDialogAction::OpenTextureEmissive:
            mat->emissiveTextureId = texId;
            break;
        case FileDialogAction::OpenScene:
        case FileDialogAction::SaveScene:
        case FileDialogAction::SavePng:
        case FileDialogAction::ExportGlb:
        case FileDialogAction::ImportModel:
        case FileDialogAction::OpenEnvironmentMap:
            break;
        }
    }

    ++m_sceneVersion;
    m_dirty = true;
    m_statusMessage = "Loaded texture: " + pathToUtf8String(path.filename());
    updateWindowTitle();
}

void EditorApp::loadEnvironmentMapFromDisk(const std::filesystem::path& path) {
    auto envResult = io::loadEnvironmentMapFromFile(path);
    if (envResult.isErr()) {
        core::logError("TextureIO", envResult.error());
        m_statusMessage = "Environment map load failed: " + envResult.error();
        return;
    }

    const uint32_t texW = envResult.value().width;
    const uint32_t texH = envResult.value().height;
    const bool isHdr = envResult.value().isHdr();

    m_inspectorPanel.resetPendingEdit(false);
    m_renderPanel.resetPendingEdit();
    m_lastAssetDir = path.parent_path();

    m_undoStack.pushUndoState(m_scene, "Set Environment Map");
    const core::TextureId texId = m_scene.addTexture(std::move(envResult.value()));
    m_scene.renderSettings().environmentTextureId = texId;

    ++m_sceneVersion;
    m_dirty = true;

    const std::string fileName = pathToUtf8String(path.filename());
    char statusBuf[256]{};
    std::snprintf(statusBuf, sizeof(statusBuf), "Loaded %s: %s (%ux%u)",
                  isHdr ? "HDRI" : "environment map", fileName.c_str(), static_cast<unsigned>(texW),
                  static_cast<unsigned>(texH));
    m_statusMessage = statusBuf;
    updateWindowTitle();
}

} // namespace rs::editor
