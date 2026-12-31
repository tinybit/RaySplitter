#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <SDL3/SDL.h>
#include <string>

namespace rs::editor {

enum class FileDialogAction {
    OpenScene,
    SaveScene,
    SavePng,
};

struct FileDialogResult {
    FileDialogAction action = FileDialogAction::OpenScene;
    bool accepted = false;
    std::filesystem::path path;
    std::string error;
};

/// Thread-safe bridge over SDL3's async native Open/Save file dialogs.
/// SDL3 may invoke callbacks on detached OS threads; queue state is ref-counted via shared_ptr
/// so shutting down FileDialogs while a dialog is still open cannot cause a use-after-free.
class FileDialogs {
public:
    FileDialogs();

    void requestOpenScene(SDL_Window* window, const std::filesystem::path& defaultDir = {});
    void requestSaveScene(SDL_Window* window, const std::filesystem::path& defaultPath = {});
    void requestSavePng(SDL_Window* window, const std::filesystem::path& defaultPath = {});

    [[nodiscard]] std::optional<FileDialogResult> pollResult();

private:
    struct SharedState {
        std::mutex mutex;
        std::queue<FileDialogResult> results;
    };

    struct CallbackContext {
        std::shared_ptr<SharedState> state;
        FileDialogAction action = FileDialogAction::OpenScene;
    };

    static void SDLCALL onDialogComplete(void* userData, const char* const* fileList, int filter);

    std::shared_ptr<SharedState> m_state;
};

} // namespace rs::editor
