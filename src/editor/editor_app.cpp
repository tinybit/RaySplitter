#include "editor/editor_app.hpp"

#include "core/log.hpp"
#include "io/scene_json.hpp"
#include "scene/light.hpp"
#include "scene/primitive.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <imgui.h>
#include <imgui_internal.h>
#include <string>
#include <string_view>
#include <utility>

namespace rs::editor {

namespace {

constexpr int kDefaultWindowWidth = 1440;
constexpr int kDefaultWindowHeight = 900;
constexpr int kMinWindowWidth = 960;
constexpr int kMinWindowHeight = 600;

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
    if (type == scene::LightType::Directional) {
        t.position = glm::vec3{0.0f, 4.0f, 0.0f};
        t.rotationDeg = glm::vec3{-45.0f, 35.0f, 0.0f};
    } else {
        t.position = glm::vec3{0.0f, 3.0f, 0.0f};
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
    m_inspectorPanel.setNativeDisplaySize(nativeRes.x, nativeRes.y);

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

    if (options.initialScenePath.has_value()) {
        loadSceneFromDisk(*options.initialScenePath);
        if (!m_currentFilePath.has_value()) {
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
    m_running = true;

    core::logInfo("Editor",
                  std::string("Initialized RaySplitter with backend: ") + m_backend->name());
    return core::Result<void>::ok();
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

        // Pause rendering while minimized to avoid zero-sized swapchain work.
        if ((SDL_GetWindowFlags(m_window) & SDL_WINDOW_MINIMIZED) != 0) {
            SDL_Delay(16);
            continue;
        }

        m_backend->beginFrame();

        handleGlobalShortcuts();
        drawMainMenuBar();
        drawDockspaceAndPanels();
        drawStatusBar();

        m_backend->endFrame();
    }

    return 0;
}

void EditorApp::shutdown() {
    m_running = false;
    // Stop and join ray-tracer worker threads before tearing down the viewport backend / GPU.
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

void EditorApp::handleSdlEvent(const SDL_Event& event) {
    if (m_backend) {
        m_backend->processEvent(event);
    }

    if (event.type == SDL_EVENT_QUIT) {
        m_running = false;
    } else if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && m_window != nullptr &&
               event.window.windowID == SDL_GetWindowID(m_window)) {
        m_running = false;
    } else if (event.type == SDL_EVENT_PINCH_BEGIN) {
        m_quadViewport.onPinchBegin();
    } else if (event.type == SDL_EVENT_PINCH_UPDATE) {
        m_quadViewport.onPinchUpdate(event.pinch.scale);
    } else if (event.type == SDL_EVENT_PINCH_END) {
        m_quadViewport.onPinchEnd();
    }
}

void EditorApp::handleGlobalShortcuts() {
    const ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput || m_quadViewport.isGizmoActive()) {
        return;
    }

    const bool primaryMod = io.ConfigMacOSXBehaviors ? io.KeySuper : io.KeyCtrl;
    const bool noMods = !primaryMod && !io.KeyCtrl && !io.KeySuper && !io.KeyAlt && !io.KeyShift;

    // File, Edit & Render shortcuts (Cmd on macOS, Ctrl on Windows/Linux)
    if (primaryMod && !io.KeyAlt) {
        if (!io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_N, false)) {
            actionNewScene();
            return;
        }
        if (!io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_O, false)) {
            actionOpenSceneDialog();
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
            actionRenderScene();
            return;
        }
    }

    // Viewport maximize / quad toggle: Alt+W
    if (io.KeyAlt && !primaryMod && !io.KeyCtrl && !io.KeySuper && !io.KeyShift &&
        ImGui::IsKeyPressed(ImGuiKey_W, false)) {
        m_quadViewport.toggleMaximizeActive();
        return;
    }

    // Frame selected: F (active pane) / Shift+F (all 4 panes)
    if (!primaryMod && !io.KeyCtrl && !io.KeySuper && !io.KeyAlt &&
        ImGui::IsKeyPressed(ImGuiKey_F, false)) {
        m_quadViewport.frameSelection(m_scene, m_selection, io.KeyShift);
        return;
    }

    if (!noMods) {
        return;
    }

    if (ImGui::IsKeyPressed(ImGuiKey_F9, false)) {
        actionRenderScene();
    } else if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) && m_renderPanel.isRendering()) {
        m_renderPanel.cancelRender();
        m_statusMessage = "Cancelling render...";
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
        ImGui::Separator();
        if (ImGui::MenuItem("Save", mac ? "Cmd+S" : "Ctrl+S")) {
            actionSaveScene();
        }
        if (ImGui::MenuItem("Save As...", mac ? "Shift+Cmd+S" : "Ctrl+Shift+S")) {
            actionSaveSceneAsDialog();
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
        const bool canEditEntity = m_selection.kind == scene::SelectionKind::Object ||
                                   m_selection.kind == scene::SelectionKind::Light;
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
                m_undoStack.pushUndoState(m_scene, "Add " + std::string(name));
                const core::ObjectId id =
                    m_scene.addObject(prim, {}, defaultTransformForPrimitive(prim));
                m_selection = scene::Selection{scene::SelectionKind::Object, id.value};
                m_dirty = true;
                m_statusMessage = "Added " + std::string(name);
                updateWindowTitle();
            }
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Point Light")) {
            m_undoStack.pushUndoState(m_scene, "Add Point Light");
            const core::LightId id = m_scene.addLight(
                scene::LightType::Point, {}, defaultTransformForLight(scene::LightType::Point));
            m_selection = scene::Selection{scene::SelectionKind::Light, id.value};
            m_dirty = true;
            m_statusMessage = "Added Point Light";
            updateWindowTitle();
        }
        if (ImGui::MenuItem("Directional Light")) {
            m_undoStack.pushUndoState(m_scene, "Add Directional Light");
            const core::LightId id =
                m_scene.addLight(scene::LightType::Directional, {},
                                 defaultTransformForLight(scene::LightType::Directional));
            m_selection = scene::Selection{scene::SelectionKind::Light, id.value};
            m_dirty = true;
            m_statusMessage = "Added Directional Light";
            updateWindowTitle();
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
            m_quadViewport.frameSelection(m_scene, m_selection, false);
        }
        if (ImGui::MenuItem("Frame Selected (All Views)", "Shift+F")) {
            m_quadViewport.frameSelection(m_scene, m_selection, true);
        }
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Render")) {
        if (ImGui::MenuItem("Render Scene", mac ? "Cmd+R / F9" : "Ctrl+R / F9")) {
            actionRenderScene();
        }
        if (ImGui::MenuItem("Open Render Output")) {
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

void EditorApp::drawDockspaceAndPanels() {
    const ImGuiViewport* mainViewport = ImGui::GetMainViewport();
    const float statusBarHeight = ImGui::GetFrameHeight() + 6.0f;
    const ImVec2 dockPos = mainViewport->WorkPos;
    const ImVec2 dockSize(std::max(1.0f, mainViewport->WorkSize.x),
                          std::max(1.0f, mainViewport->WorkSize.y - statusBarHeight));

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
    // updates the Native Display preset in both Render Output and Inspector.
    const glm::uvec2 nativeRes = queryNativeDisplayResolution();
    m_renderPanel.setNativeDisplaySize(nativeRes.x, nativeRes.y);
    m_inspectorPanel.setNativeDisplaySize(nativeRes.x, nativeRes.y);

    bool sceneMutated = false;
    bool requestSavePng = false;
    sceneMutated |= m_hierarchyPanel.draw(m_scene, m_selection, m_undoStack);
    sceneMutated |= m_quadViewport.draw(m_scene, m_selection, m_undoStack, *m_backend);
    sceneMutated |= m_inspectorPanel.draw(m_scene, m_selection, m_undoStack);
    sceneMutated |= m_renderPanel.draw(m_scene, m_undoStack, *m_backend, requestSavePng);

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
        const char* toolName = gizmoToolName(m_quadViewport.tool());
        const char* spaceName = (m_quadViewport.space() == GizmoSpace::World) ? "World" : "Local";
        const char* snapText = m_quadViewport.snapEnabled() ? "ON" : "OFF";

        const std::string fileDisplay =
            m_currentFilePath.has_value() ? pathToUtf8String(*m_currentFilePath) : "Untitled";

        const bool isRendering = m_renderPanel.isRendering();
        if (!isRendering && (m_statusMessage == "Rendering scene..." ||
                             m_statusMessage == "Cancelling render...")) {
            m_statusMessage = m_renderPanel.statusSummary();
        }
        const std::string statusDisplay =
            isRendering ? m_renderPanel.statusSummary() : m_statusMessage;

        ImGui::Text("%s  |  %s  |  %s  |  Snap: %s  |  %s%s  |  %s", backendName, toolName,
                    spaceName, snapText, fileDisplay.c_str(), m_dirty ? "*" : "",
                    statusDisplay.c_str());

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

        if (dialogResult->action == FileDialogAction::OpenScene) {
            loadSceneFromDisk(dialogResult->path);
        } else if (dialogResult->action == FileDialogAction::SaveScene) {
            std::filesystem::path savePath = dialogResult->path;
            if (!hasJsonExtension(savePath)) {
                savePath += ".scene.json";
            }
            saveSceneToDisk(savePath);
        } else if (dialogResult->action == FileDialogAction::SavePng) {
            std::filesystem::path pngPath = dialogResult->path;
            if (!hasPngExtension(pngPath)) {
                pngPath += ".png";
            }
            const auto saveResult = m_renderPanel.savePngToDisk(pngPath);
            if (saveResult.isErr()) {
                core::logError("ImageIO", saveResult.error());
                m_statusMessage = "PNG export failed: " + saveResult.error();
            } else {
                m_statusMessage = "Saved PNG: " + pathToUtf8String(pngPath.filename());
            }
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
    m_inspectorPanel.resetPendingEdit(true);
    m_renderPanel.resetPendingEdit();
    m_scene = scene::Scene::createDefaultScene();
    const glm::uvec2 nativeRes = queryNativeDisplayResolution();
    m_scene.renderSettings().width = nativeRes.x;
    m_scene.renderSettings().height = nativeRes.y;
    m_renderPanel.setNativeDisplaySize(nativeRes.x, nativeRes.y);
    m_inspectorPanel.setNativeDisplaySize(nativeRes.x, nativeRes.y);
    m_selection = {};
    m_undoStack.clear();
    m_currentFilePath.reset();
    m_dirty = false;
    m_quadViewport.resetCameras();
    m_statusMessage = "Created new default scene";
    updateWindowTitle();
}

void EditorApp::actionOpenSceneDialog() {
    std::filesystem::path defaultDir;
    if (m_currentFilePath.has_value()) {
        defaultDir = m_currentFilePath->parent_path();
    }
    m_fileDialogs.requestOpenScene(m_window, defaultDir);
}

void EditorApp::actionSaveScene() {
    if (m_currentFilePath.has_value()) {
        saveSceneToDisk(*m_currentFilePath);
    } else {
        actionSaveSceneAsDialog();
    }
}

void EditorApp::actionSaveSceneAsDialog() {
    const std::filesystem::path defaultPath = m_currentFilePath.has_value()
                                                  ? *m_currentFilePath
                                                  : std::filesystem::path("untitled.scene.json");
    m_fileDialogs.requestSaveScene(m_window, defaultPath);
}

void EditorApp::actionSavePngDialog() {
    std::filesystem::path defaultPath("render.png");
    if (m_currentFilePath.has_value()) {
        std::filesystem::path stem = m_currentFilePath->stem();
        // Strip the ".scene" suffix from "*.scene.json" so "demo.scene.json" -> "demo.png".
        if (hasExtensionInsensitive(stem, ".scene") && !stem.stem().empty()) {
            stem = stem.stem();
        }
        if (!stem.empty()) {
            std::filesystem::path pngName = stem;
            pngName += ".png";
            defaultPath = m_currentFilePath->parent_path().empty()
                              ? pngName
                              : (m_currentFilePath->parent_path() / pngName);
        }
    }
    m_fileDialogs.requestSavePng(m_window, defaultPath);
}

void EditorApp::actionRenderScene() {
    m_renderPanel.startRender(m_scene);
    if (m_renderPanel.isRendering()) {
        m_statusMessage = "Rendering scene...";
    } else {
        m_statusMessage = m_renderPanel.statusSummary();
    }
}

void EditorApp::actionDuplicateSelected() {
    if (m_selection.kind == scene::SelectionKind::Object) {
        scene::Scene before = m_scene;
        const core::ObjectId newId = m_scene.duplicateObject(core::ObjectId{m_selection.id});
        if (newId.valid()) {
            m_undoStack.pushUndoState(std::move(before), "Duplicate Object");
            m_selection = scene::Selection{scene::SelectionKind::Object, newId.value};
            m_dirty = true;
            m_statusMessage = "Duplicated object";
            updateWindowTitle();
        }
    } else if (m_selection.kind == scene::SelectionKind::Light) {
        scene::Scene before = m_scene;
        const core::LightId newId = m_scene.duplicateLight(core::LightId{m_selection.id});
        if (newId.valid()) {
            m_undoStack.pushUndoState(std::move(before), "Duplicate Light");
            m_selection = scene::Selection{scene::SelectionKind::Light, newId.value};
            m_dirty = true;
            m_statusMessage = "Duplicated light";
            updateWindowTitle();
        }
    }
}

void EditorApp::actionDeleteSelected() {
    m_quadViewport.cancelActiveInteractions();
    m_inspectorPanel.resetPendingEdit(false);
    m_renderPanel.resetPendingEdit();
    if (m_selection.kind == scene::SelectionKind::Object) {
        scene::Scene before = m_scene;
        if (m_scene.removeObject(core::ObjectId{m_selection.id})) {
            m_undoStack.pushUndoState(std::move(before), "Delete Object");
            m_selection = {};
            m_dirty = true;
            m_statusMessage = "Deleted object";
            updateWindowTitle();
        }
    } else if (m_selection.kind == scene::SelectionKind::Light) {
        scene::Scene before = m_scene;
        if (m_scene.removeLight(core::LightId{m_selection.id})) {
            m_undoStack.pushUndoState(std::move(before), "Delete Light");
            m_selection = {};
            m_dirty = true;
            m_statusMessage = "Deleted light";
            updateWindowTitle();
        }
    }
}

void EditorApp::actionUndo() {
    m_quadViewport.cancelActiveInteractions();
    m_inspectorPanel.resetPendingEdit(false);
    m_renderPanel.resetPendingEdit();
    if (!m_undoStack.canUndo()) {
        return;
    }
    const std::string label = m_undoStack.nextUndoLabel();
    if (m_undoStack.undo(m_scene)) {
        if (m_selection.kind == scene::SelectionKind::Object &&
            m_scene.findObject(core::ObjectId{m_selection.id}) == nullptr) {
            m_selection = {};
        } else if (m_selection.kind == scene::SelectionKind::Light &&
                   m_scene.findLight(core::LightId{m_selection.id}) == nullptr) {
            m_selection = {};
        }
        m_dirty = true;
        m_statusMessage = label.empty() ? "Undid change" : ("Undid " + label);
        updateWindowTitle();
    }
}

void EditorApp::actionRedo() {
    m_quadViewport.cancelActiveInteractions();
    m_inspectorPanel.resetPendingEdit(false);
    m_renderPanel.resetPendingEdit();
    if (!m_undoStack.canRedo()) {
        return;
    }
    const std::string label = m_undoStack.nextRedoLabel();
    if (m_undoStack.redo(m_scene)) {
        if (m_selection.kind == scene::SelectionKind::Object &&
            m_scene.findObject(core::ObjectId{m_selection.id}) == nullptr) {
            m_selection = {};
        } else if (m_selection.kind == scene::SelectionKind::Light &&
                   m_scene.findLight(core::LightId{m_selection.id}) == nullptr) {
            m_selection = {};
        }
        m_dirty = true;
        m_statusMessage = label.empty() ? "Redid change" : ("Redid " + label);
        updateWindowTitle();
    }
}

void EditorApp::loadSceneFromDisk(const std::filesystem::path& path) {
    auto loadResult = io::loadSceneFromFile(path);
    if (loadResult.isErr()) {
        core::logError("SceneIO", loadResult.error());
        m_statusMessage = "Load failed: " + loadResult.error();
        return;
    }

    m_quadViewport.cancelActiveInteractions();
    m_inspectorPanel.resetPendingEdit(true);
    m_renderPanel.resetPendingEdit();
    m_scene = std::move(loadResult.value());
    m_selection = {};
    m_undoStack.clear();
    m_currentFilePath = path;
    m_dirty = false;
    m_statusMessage = "Loaded " + pathToUtf8String(path.filename());
    updateWindowTitle();
}

void EditorApp::saveSceneToDisk(const std::filesystem::path& path) {
    auto saveResult = io::saveSceneToFile(m_scene, path);
    if (saveResult.isErr()) {
        core::logError("SceneIO", saveResult.error());
        m_statusMessage = "Save failed: " + saveResult.error();
        return;
    }

    m_currentFilePath = path;
    m_dirty = false;
    m_statusMessage = "Saved " + pathToUtf8String(path.filename());
    updateWindowTitle();
}

} // namespace rs::editor
