#pragma once

#include "core/ids.hpp"

#include <atomic>
#include <cstdint>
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
    ExportGlb,
    ImportModel,
    OpenTextureAlbedo,
    OpenTextureNormal,
    OpenTextureMetallicRoughness,
    OpenTextureEmissive,
    OpenEnvironmentMap,
};

struct FileDialogResult {
    FileDialogAction action = FileDialogAction::OpenScene;
    bool accepted = false;
    bool extensionAppended = false;
    std::filesystem::path path;
    std::string error;
    uint64_t targetId = 0;
    uint64_t documentGeneration = 0;
};

/// Thread-safe bridge over SDL3's async native Open/Save file dialogs.
/// SDL3 may invoke callbacks on detached OS threads; queue state is ref-counted via shared_ptr
/// so shutting down FileDialogs while a dialog is still open cannot cause a use-after-free.
/// Tracks in-flight dialogs to prevent overlapping OS sheets and tags requests with document
/// generations so callbacks arriving after a scene swap can never mutate the wrong document.
class FileDialogs {
public:
    FileDialogs();

    bool requestOpenScene(SDL_Window* window, const std::filesystem::path& defaultDir = {},
                          uint64_t documentGeneration = 0);
    bool requestSaveScene(SDL_Window* window, const std::filesystem::path& defaultPath = {},
                          uint64_t documentGeneration = 0);
    bool requestSavePng(SDL_Window* window, const std::filesystem::path& defaultPath = {},
                        uint64_t documentGeneration = 0);
    bool requestExportGlb(SDL_Window* window, const std::filesystem::path& defaultPath = {},
                          uint64_t documentGeneration = 0);
    bool requestImportModel(SDL_Window* window, const std::filesystem::path& defaultDir = {},
                            uint64_t documentGeneration = 0);
    bool requestOpenTexture(SDL_Window* window, FileDialogAction action,
                            core::MaterialId materialId,
                            const std::filesystem::path& defaultDir = {},
                            uint64_t documentGeneration = 0);
    bool requestOpenEnvironmentMap(SDL_Window* window, const std::filesystem::path& defaultDir = {},
                                   uint64_t documentGeneration = 0);

    [[nodiscard]] bool hasInFlightDialogs() const noexcept {
        return m_state && m_state->inFlightCount.load(std::memory_order_acquire) > 0u;
    }

    [[nodiscard]] std::optional<FileDialogResult> pollResult();

private:
    struct SharedState {
        std::mutex mutex;
        std::queue<FileDialogResult> results;
        std::atomic<uint32_t> inFlightCount{0};
    };

    struct CallbackContext {
        std::shared_ptr<SharedState> state;
        FileDialogAction action = FileDialogAction::OpenScene;
        uint64_t targetId = 0;
        uint64_t documentGeneration = 0;
    };

    [[nodiscard]] bool tryBeginDialog() noexcept;
    static void SDLCALL onDialogComplete(void* userData, const char* const* fileList, int filter);

    std::shared_ptr<SharedState> m_state;
};

} // namespace rs::editor
