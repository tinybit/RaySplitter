#pragma once

#include "core/result.hpp"
#include "editor/file_dialogs.hpp"
#include "editor/hierarchy_panel.hpp"
#include "editor/inspector_panel.hpp"
#include "editor/platform/native_menu.hpp"
#include "editor/quad_viewport.hpp"
#include "editor/render_panel.hpp"
#include "gfx/viewport_backend.hpp"
#include "io/recent_files.hpp"
#include "scene/picking.hpp"
#include "scene/scene.hpp"
#include "scene/undo_stack.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <SDL3/SDL.h>
#include <string>

namespace rs::editor {

struct AppLaunchOptions {
    gfx::BackendType gfxBackend = gfx::defaultViewportBackend();
    std::optional<std::filesystem::path> initialScenePath;
};

/// Top-level editor application shell: SDL3 window loop, docking workspace, shortcuts,
/// file operations, and orchestration of QuadViewport, HierarchyPanel, and InspectorPanel.
class EditorApp {
public:
    EditorApp() = default;
    ~EditorApp();

    EditorApp(const EditorApp&) = delete;
    EditorApp& operator=(const EditorApp&) = delete;

    [[nodiscard]] core::Result<void> init(const AppLaunchOptions& options);
    int run();
    void shutdown();

private:
    static bool SDLCALL onSdlEventWatch(void* userdata, SDL_Event* event);

    void renderFrame(bool isLiveResize);
    void handleSdlEvent(const SDL_Event& event);
    void handleGlobalShortcuts();
    void processNativeMenuCommands();
    void syncNativeMenuState();
    void drawMainMenuBar();
    void drawTopToolbar();
    void drawDockspaceAndPanels();
    void drawStatusBar();
    void processCompletedFileDialogs();
    void updateWindowTitle();
    void syncFlyMouseCapture() noexcept;
    [[nodiscard]] glm::uvec2 queryNativeDisplayResolution() const noexcept;
    [[nodiscard]] std::filesystem::path defaultAssetDirectory() const;
    [[nodiscard]] std::filesystem::path defaultSceneDirectory() const;
    [[nodiscard]] std::filesystem::path defaultExportDirectory() const;
    void showErrorDialog(const char* title, const std::string& message) const noexcept;

    void actionNewScene();
    void actionOpenSceneDialog();
    void actionOpenRecentFile(const std::filesystem::path& path);
    void actionClearRecentFiles();
    void actionImportModelDialog();
    void actionOpenTextureDialog(const TextureBrowseRequest& request);
    void actionOpenEnvironmentMapDialog();
    void actionSaveScene();
    void actionSaveSceneAsDialog();
    void actionExportGlbDialog();
    void actionSavePngDialog();
    void actionRenderScene();
    void actionFrameSelection(bool allPanes);
    void actionAddPrimitive(scene::PrimitiveType primitive);
    void actionAddLight(scene::LightType type);
    void actionDuplicateSelected();
    void actionDeleteSelected();
    void actionSelectAllObjects();
    void actionGroupSelected();
    void actionUngroupSelected();
    void actionUndo();
    void actionRedo();
    void initRecentFiles();
    void recordRecentFile(const std::filesystem::path& path);
    void persistRecentFiles();
    bool loadSceneFromDisk(const std::filesystem::path& path);
    bool openModelAsNewScene(const std::filesystem::path& path);
    void saveSceneToDisk(const std::filesystem::path& path);
    void exportGlbToDisk(const std::filesystem::path& path);
    bool importModelFromDisk(const std::filesystem::path& path);
    void assignMaterialTextureFromDisk(core::MaterialId materialId, FileDialogAction slotAction,
                                       const std::filesystem::path& path);
    void loadEnvironmentMapFromDisk(const std::filesystem::path& path);

    SDL_Window* m_window = nullptr;
    std::unique_ptr<gfx::IViewportBackend> m_backend;
    bool m_sdlInitialized = false;
    bool m_eventWatchRegistered = false;
    bool m_running = false;
    bool m_inFrame = false;
    bool m_dockLayoutInitialized = false;

    scene::Scene m_scene;
    scene::Selection m_selection{};
    scene::UndoStack m_undoStack{};
    uint64_t m_sceneVersion = 1;
    bool m_dirty = false;
    bool m_wasRendering = false;
    bool m_showScenePanel = true;
    bool m_showInspectorPanel = true;
    bool m_relativeMouseCaptured = false;
    bool m_savedNavEnableKeyboard = false;
    SDL_Window* m_flyCapturedWindow = nullptr;
    std::optional<std::filesystem::path> m_currentFilePath;
    std::filesystem::path m_lastSceneDir;
    std::filesystem::path m_lastExportDir;
    std::filesystem::path m_lastAssetDir;
    std::filesystem::path m_recentFilesStorePath;
    io::RecentFiles m_recentFiles;
    std::string m_statusMessage = "Ready";

    QuadViewport m_quadViewport;
    HierarchyPanel m_hierarchyPanel;
    InspectorPanel m_inspectorPanel;
    RenderPanel m_renderPanel;
    NativeMenuBar m_nativeMenu;
    FileDialogs m_fileDialogs;
};

} // namespace rs::editor
