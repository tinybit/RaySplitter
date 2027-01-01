#pragma once

#include "core/result.hpp"
#include "editor/editor_lua.hpp"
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

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <SDL3/SDL.h>
#include <string>
#include <thread>
#include <vector>

namespace rs::editor {

struct AppLaunchOptions {
    gfx::BackendType gfxBackend = gfx::defaultViewportBackend();
    std::optional<std::filesystem::path> initialScenePath;
    std::optional<std::filesystem::path> luaScriptPath;
    int initialWindowWidth = 0;  // 0 = default (1600)
    int initialWindowHeight = 0; // 0 = default (960)
};

/// Top-level editor application shell: SDL3 window loop, docking workspace, shortcuts,
/// file operations, and orchestration of QuadViewport, HierarchyPanel, and InspectorPanel.
class EditorApp {
    friend class EditorLuaRunner;

public:
    EditorApp() = default;
    ~EditorApp();

    EditorApp(const EditorApp&) = delete;
    EditorApp& operator=(const EditorApp&) = delete;

    [[nodiscard]] core::Result<void> init(const AppLaunchOptions& options);
    int run();
    void shutdown();

private:
    enum class WorkspaceMode {
        Edit,
        Render,
    };

    enum class PendingUnsavedAction {
        None,
        NewScene,
        OpenDialog,
        OpenRecent,
        DropScene,
        DropModel,
        Quit,
    };

    struct PendingErrorDialog {
        std::string title;
        std::string message;
    };

    struct PendingOverwritePrompt {
        FileDialogAction action = FileDialogAction::SaveScene;
        std::filesystem::path path;
        uint64_t documentGeneration = 0;
    };

    struct PendingPngSnapshot {
        std::vector<uint8_t> rgba8;
        uint32_t width = 0;
        uint32_t height = 0;
        uint64_t documentGeneration = 0;
    };

    struct AsyncPngExportResult {
        std::filesystem::path path;
        std::string error;
    };

    static bool SDLCALL onSdlEventWatch(void* userdata, SDL_Event* event);

    void renderFrame(bool isLiveResize);
    void handleSdlEvent(const SDL_Event& event);
    void handleGlobalShortcuts();
    void processNativeMenuCommands();
    void syncNativeMenuState();
    void drawMainMenuBar();
    void drawTopToolbar();
    void drawDockspaceAndPanels();
    void drawConfirmationModals();
    void drawStatusBar();
    void processCompletedFileDialogs();
    void processCompletedPngExports();
    void flushPendingErrorDialogs();
    void updateWindowTitle();
    void syncFlyMouseCapture() noexcept;
    void commitAllPendingEdits();
    [[nodiscard]] bool hasActiveConfirmationModal() const noexcept;
    void requestOrConfirmUnsaved(PendingUnsavedAction action,
                                 std::filesystem::path payloadPath = {});
    void executePendingUnsavedAction(PendingUnsavedAction action,
                                     const std::filesystem::path& payloadPath);
    void queueOverwriteCheckOrWrite(FileDialogAction action, const std::filesystem::path& path,
                                    bool extensionAppended, uint64_t generation);
    void performConfirmedWrite(FileDialogAction action, const std::filesystem::path& path,
                               uint64_t generation);
    void startAsyncPngWrite(const std::filesystem::path& path, PendingPngSnapshot snapshot);
    void joinPngExportWorker();
    void setNonRenderError(std::string message);
    [[nodiscard]] glm::uvec2 queryNativeDisplayResolution() const noexcept;
    [[nodiscard]] std::filesystem::path defaultAssetDirectory() const;
    [[nodiscard]] std::filesystem::path defaultSceneDirectory() const;
    [[nodiscard]] std::filesystem::path defaultExportDirectory() const;
    void showErrorDialog(const char* title, const std::string& message);

    void actionNewScene();
    void actionNewSceneConfirmed();
    void actionOpenSceneDialog();
    void actionOpenRecentFile(const std::filesystem::path& path);
    void actionOpenRecentFileConfirmed(const std::filesystem::path& path);
    void actionClearRecentFiles();
    void actionImportModelDialog();
    void actionOpenTextureDialog(const TextureBrowseRequest& request);
    void actionOpenEnvironmentMapDialog();
    bool actionSaveScene();
    void actionSaveSceneAsDialog();
    void actionExportGlbDialog();
    void actionSavePngDialog();
    void actionRenderScene();
    void enterRenderStudio(bool showFinalInPlace = false);
    void exitRenderStudio();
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
    bool saveSceneToDisk(const std::filesystem::path& path);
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
    uint64_t m_documentGeneration = 1;
    bool m_dirty = false;
    bool m_wasRendering = false;
    bool m_showScenePanel = true;
    bool m_showInspectorPanel = true;
    WorkspaceMode m_workspaceMode = WorkspaceMode::Edit;
    bool m_showingFinalRenderInPlace = false;
    bool m_focusRenderSettingsNextFrame = false;
    bool m_focusInspectorNextFrame = false;
    bool m_hasLastStudioSelection = false;
    scene::Selection m_lastStudioSelection{};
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
    std::string m_nonRenderErrorStatus;

    // Unsaved-changes confirmation, deferred post-Save-As continuation, and overwrite confirmation
    PendingUnsavedAction m_unsavedPromptAction = PendingUnsavedAction::None;
    std::filesystem::path m_unsavedPromptPath;
    bool m_openUnsavedModalNextFrame = false;
    PendingUnsavedAction m_afterSaveAction = PendingUnsavedAction::None;
    std::filesystem::path m_afterSavePath;
    std::optional<PendingOverwritePrompt> m_overwritePrompt;
    bool m_openOverwriteModalNextFrame = false;

    // Deferred OS error dialogs presented strictly outside beginFrame()/endFrame() (C7-010)
    std::queue<PendingErrorDialog> m_pendingErrorDialogs;

    // Async PNG export snapshot & worker thread (C7-017)
    std::optional<PendingPngSnapshot> m_pendingPngSnapshot;
    std::thread m_pngExportThread;
    std::atomic<bool> m_pngExportRunning{false};
    std::mutex m_pngExportMutex;
    std::optional<AsyncPngExportResult> m_completedPngExport;

    QuadViewport m_quadViewport;
    HierarchyPanel m_hierarchyPanel;
    InspectorPanel m_inspectorPanel;
    RenderPanel m_renderPanel;
    void onLuaSceneMutated();
    void onLuaSceneReplaced(const std::optional<std::filesystem::path>& newPath);

    NativeMenuBar m_nativeMenu;
    FileDialogs m_fileDialogs;
    std::unique_ptr<EditorLuaRunner> m_luaRunner;
    bool m_suppressModalDialogs = false;
    int m_exitCode = 0;
};

} // namespace rs::editor
