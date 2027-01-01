#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace rs::editor {

enum class MenuCommand {
    FileNew,
    FileOpen,
    FileOpenRecent,
    FileClearRecent,
    FileImportModel,
    FileSave,
    FileSaveAs,
    FileExportGlb,
    FileQuit,
    EditUndo,
    EditRedo,
    EditDuplicate,
    EditDelete,
    AddSphere,
    AddBox,
    AddCylinder,
    AddCone,
    AddPlane,
    AddPointLight,
    AddDirectionalLight,
    AddAreaLight,
    ViewToggleMaximize,
    ViewToggleGrids,
    ViewFrameSelected,
    ViewFrameAll,
    ViewResetCameras,
    RenderOpenSettings,
    RenderStart,
    RenderOpenWindow,
    RenderCancel,
    RenderSavePng,
};

struct MenuEvent {
    MenuCommand command = MenuCommand::FileNew;
    std::string payload;
};

struct RecentFileMenuItem {
    std::string label;
    std::string path;

    [[nodiscard]] bool operator==(const RecentFileMenuItem&) const noexcept = default;
};

struct NativeMenuState {
    bool canUndo = false;
    std::string undoLabel;
    bool canRedo = false;
    std::string redoLabel;
    bool canDuplicateOrDelete = false;
    bool isMaximized = false;
    bool isRendering = false;
    bool hasRenderImage = false;
    bool textInputActive = false;
    bool modalDialogOpen = false;
    bool flyModeActive = false;
    bool gizmoActive = false;
    std::vector<RecentFileMenuItem> recentFiles;
};

/// Cross-platform bridge for native OS top-of-screen menu bars.
/// Active on macOS (AppKit NSMenu); inactive stub on Windows/Linux (which use in-window menus).
class NativeMenuBar {
public:
    NativeMenuBar();
    ~NativeMenuBar();

    NativeMenuBar(const NativeMenuBar&) = delete;
    NativeMenuBar& operator=(const NativeMenuBar&) = delete;

    /// Installs the native menu bar (must be called after SDL_Init / SDL_CreateWindow).
    /// Returns true if a native OS menu bar is active and the in-window ImGui menu should be
    /// hidden.
    [[nodiscard]] bool init();
    void shutdown();

    [[nodiscard]] bool isActive() const noexcept;
    void syncState(const NativeMenuState& state);
    [[nodiscard]] std::optional<MenuEvent> pollCommand();

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace rs::editor
