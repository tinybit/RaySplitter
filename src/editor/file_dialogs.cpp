#include "editor/file_dialogs.hpp"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

namespace rs::editor {

namespace {

// Static storage keeps filter strings valid across asynchronous OS dialog execution.
constexpr SDL_DialogFileFilter kOpenFilters[] = {
    {"RaySplitter Projects & Models (*.raysplitter, *.json, *.obj, *.gltf, *.glb)",
     "raysplitter;json;obj;gltf;glb"},
    {"RaySplitter Project (*.raysplitter)", "raysplitter"},
    {"Legacy Scene JSON (*.json)", "json"},
    {"3D Models (*.obj, *.gltf, *.glb)", "obj;gltf;glb"},
    {"All Files", "*"},
};
constexpr int kOpenFilterCount = static_cast<int>(std::size(kOpenFilters));

constexpr SDL_DialogFileFilter kSceneFilters[] = {
    {"RaySplitter Project (*.raysplitter)", "raysplitter"},
    {"Legacy Scene JSON (*.scene.json)", "json"},
    {"All Files", "*"},
};
constexpr int kSceneFilterCount = static_cast<int>(std::size(kSceneFilters));

constexpr SDL_DialogFileFilter kPngFilters[] = {
    {"PNG Image", "png"},
    {"All Files", "*"},
};
constexpr int kPngFilterCount = static_cast<int>(std::size(kPngFilters));

constexpr SDL_DialogFileFilter kGlbFilters[] = {
    {"glTF 2.0 Binary (*.glb)", "glb"},
    {"All Files", "*"},
};
constexpr int kGlbFilterCount = static_cast<int>(std::size(kGlbFilters));

constexpr SDL_DialogFileFilter kModelFilters[] = {
    {"3D Models (*.obj, *.gltf, *.glb)", "obj;gltf;glb"},
    {"Wavefront OBJ (*.obj)", "obj"},
    {"glTF 2.0 (*.gltf, *.glb)", "gltf;glb"},
    {"All Files", "*"},
};
constexpr int kModelFilterCount = static_cast<int>(std::size(kModelFilters));

constexpr SDL_DialogFileFilter kTextureFilters[] = {
    {"Images (*.png, *.jpg, *.jpeg, *.tga, *.bmp)", "png;jpg;jpeg;tga;bmp"},
    {"All Files", "*"},
};
constexpr int kTextureFilterCount = static_cast<int>(std::size(kTextureFilters));

constexpr SDL_DialogFileFilter kEnvironmentFilters[] = {
    {"Environment Maps (*.hdr, *.png, *.jpg)", "hdr;png;jpg;jpeg"},
    {"Radiance HDR (*.hdr)", "hdr"},
    {"All Files", "*"},
};
constexpr int kEnvironmentFilterCount = static_cast<int>(std::size(kEnvironmentFilters));

[[nodiscard]] std::string pathToUtf8(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

[[nodiscard]] std::string formatDefaultDirectory(const std::filesystem::path& defaultDir) {
    // Per SDL_dialog.h, a default_location representing a directory MUST end with a separator;
    // otherwise SDL treats the final path component as a default filename in the parent folder.
    std::string defaultLocation = pathToUtf8(defaultDir);
    if (!defaultLocation.empty() && defaultLocation.back() != '/' &&
        defaultLocation.back() != '\\') {
        defaultLocation.push_back(static_cast<char>(std::filesystem::path::preferred_separator));
    }
    return defaultLocation;
}

[[nodiscard]] std::filesystem::path utf8ToPath(const char* utf8Str) {
    if (utf8Str == nullptr || utf8Str[0] == '\0') {
        return {};
    }
    const auto* u8 = reinterpret_cast<const char8_t*>(utf8Str);
    return std::filesystem::path(std::u8string_view(u8));
}

[[nodiscard]] bool hasExtensionInsensitive(const std::filesystem::path& path,
                                           std::string_view expectedLowerExt) {
    std::string ext = pathToUtf8(path.extension());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return ext == expectedLowerExt;
}

[[nodiscard]] bool hasRaySplitterExtension(const std::filesystem::path& path) {
    return hasExtensionInsensitive(path, ".raysplitter");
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

} // namespace

FileDialogs::FileDialogs() : m_state(std::make_shared<SharedState>()) {}

void FileDialogs::requestOpenScene(SDL_Window* window, const std::filesystem::path& defaultDir) {
    auto ctx = std::make_unique<CallbackContext>();
    ctx->state = m_state;
    ctx->action = FileDialogAction::OpenScene;

    const std::string defaultLocation = formatDefaultDirectory(defaultDir);
    const char* defaultLocationPtr = defaultLocation.empty() ? nullptr : defaultLocation.c_str();

    // Ownership transfers to onDialogComplete, which always reclaims CallbackContext via
    // unique_ptr.
    SDL_ShowOpenFileDialog(&FileDialogs::onDialogComplete, ctx.release(), window, kOpenFilters,
                           kOpenFilterCount, defaultLocationPtr, false);
}

void FileDialogs::requestSaveScene(SDL_Window* window, const std::filesystem::path& defaultPath) {
    auto ctx = std::make_unique<CallbackContext>();
    ctx->state = m_state;
    ctx->action = FileDialogAction::SaveScene;

    const std::string defaultLocation = pathToUtf8(defaultPath);
    const char* defaultLocationPtr = defaultLocation.empty() ? nullptr : defaultLocation.c_str();

    // Ownership transfers to onDialogComplete, which always reclaims CallbackContext via
    // unique_ptr.
    SDL_ShowSaveFileDialog(&FileDialogs::onDialogComplete, ctx.release(), window, kSceneFilters,
                           kSceneFilterCount, defaultLocationPtr);
}

void FileDialogs::requestSavePng(SDL_Window* window, const std::filesystem::path& defaultPath) {
    auto ctx = std::make_unique<CallbackContext>();
    ctx->state = m_state;
    ctx->action = FileDialogAction::SavePng;

    const std::string defaultLocation = pathToUtf8(defaultPath);
    const char* defaultLocationPtr = defaultLocation.empty() ? nullptr : defaultLocation.c_str();

    // Ownership transfers to onDialogComplete, which always reclaims CallbackContext via
    // unique_ptr.
    SDL_ShowSaveFileDialog(&FileDialogs::onDialogComplete, ctx.release(), window, kPngFilters,
                           kPngFilterCount, defaultLocationPtr);
}

void FileDialogs::requestExportGlb(SDL_Window* window, const std::filesystem::path& defaultPath) {
    auto ctx = std::make_unique<CallbackContext>();
    ctx->state = m_state;
    ctx->action = FileDialogAction::ExportGlb;

    const std::string defaultLocation = pathToUtf8(defaultPath);
    const char* defaultLocationPtr = defaultLocation.empty() ? nullptr : defaultLocation.c_str();

    // Ownership transfers to onDialogComplete, which always reclaims CallbackContext via
    // unique_ptr.
    SDL_ShowSaveFileDialog(&FileDialogs::onDialogComplete, ctx.release(), window, kGlbFilters,
                           kGlbFilterCount, defaultLocationPtr);
}

void FileDialogs::requestImportModel(SDL_Window* window, const std::filesystem::path& defaultDir) {
    auto ctx = std::make_unique<CallbackContext>();
    ctx->state = m_state;
    ctx->action = FileDialogAction::ImportModel;

    const std::string defaultLocation = formatDefaultDirectory(defaultDir);
    const char* defaultLocationPtr = defaultLocation.empty() ? nullptr : defaultLocation.c_str();

    // Ownership transfers to onDialogComplete, which always reclaims CallbackContext via
    // unique_ptr.
    SDL_ShowOpenFileDialog(&FileDialogs::onDialogComplete, ctx.release(), window, kModelFilters,
                           kModelFilterCount, defaultLocationPtr, false);
}

void FileDialogs::requestOpenTexture(SDL_Window* window, FileDialogAction action,
                                     core::MaterialId materialId,
                                     const std::filesystem::path& defaultDir) {
    auto ctx = std::make_unique<CallbackContext>();
    ctx->state = m_state;
    ctx->action = action;
    ctx->targetId = materialId.value;

    const std::string defaultLocation = formatDefaultDirectory(defaultDir);
    const char* defaultLocationPtr = defaultLocation.empty() ? nullptr : defaultLocation.c_str();

    // Ownership transfers to onDialogComplete, which always reclaims CallbackContext via
    // unique_ptr.
    SDL_ShowOpenFileDialog(&FileDialogs::onDialogComplete, ctx.release(), window, kTextureFilters,
                           kTextureFilterCount, defaultLocationPtr, false);
}

void FileDialogs::requestOpenEnvironmentMap(SDL_Window* window,
                                            const std::filesystem::path& defaultDir) {
    auto ctx = std::make_unique<CallbackContext>();
    ctx->state = m_state;
    ctx->action = FileDialogAction::OpenEnvironmentMap;

    const std::string defaultLocation = formatDefaultDirectory(defaultDir);
    const char* defaultLocationPtr = defaultLocation.empty() ? nullptr : defaultLocation.c_str();

    // Ownership transfers to onDialogComplete, which always reclaims CallbackContext via
    // unique_ptr.
    SDL_ShowOpenFileDialog(&FileDialogs::onDialogComplete, ctx.release(), window,
                           kEnvironmentFilters, kEnvironmentFilterCount, defaultLocationPtr, false);
}

std::optional<FileDialogResult> FileDialogs::pollResult() {
    std::scoped_lock lock(m_state->mutex);
    if (m_state->results.empty()) {
        return std::nullopt;
    }
    FileDialogResult result = std::move(m_state->results.front());
    m_state->results.pop();
    return result;
}

void SDLCALL FileDialogs::onDialogComplete(void* userData, const char* const* fileList,
                                           int filter) {
    // Reclaim heap context immediately so it never leaks on cancel or error paths.
    std::unique_ptr<CallbackContext> ctx(static_cast<CallbackContext*>(userData));
    if (!ctx || !ctx->state) {
        return;
    }

    FileDialogResult result{};
    result.action = ctx->action;
    result.targetId = ctx->targetId;

    if (fileList == nullptr) {
        const char* sdlErr = SDL_GetError();
        result.accepted = false;
        result.error = (sdlErr != nullptr && sdlErr[0] != '\0')
                           ? std::string(sdlErr)
                           : std::string("Native file dialog failed");
    } else if (fileList[0] == nullptr) {
        // User cancelled the dialog.
        result.accepted = false;
    } else {
        result.path = utf8ToPath(fileList[0]);
        if (result.action == FileDialogAction::SaveScene && !result.path.empty() &&
            !hasRaySplitterExtension(result.path) && !hasJsonExtension(result.path)) {
            result.path += (filter == 1) ? ".scene.json" : ".raysplitter";
        } else if (result.action == FileDialogAction::SavePng && !result.path.empty() &&
                   !hasPngExtension(result.path)) {
            result.path += ".png";
        } else if (result.action == FileDialogAction::ExportGlb && !result.path.empty() &&
                   !hasGlbExtension(result.path)) {
            result.path += ".glb";
        }
        result.accepted = !result.path.empty();
    }

    std::scoped_lock lock(ctx->state->mutex);
    ctx->state->results.push(std::move(result));
}

} // namespace rs::editor
