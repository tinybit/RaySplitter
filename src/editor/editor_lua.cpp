#include "editor/editor_lua.hpp"

#include "core/log.hpp"
#include "editor/editor_app.hpp"
#include "io/image_io.hpp"
#include "io/io_utils.hpp"
#include "render/registry.hpp"
#include "script/lua_engine.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <lauxlib.h>
#include <limits>
#include <lua.h>
#include <lualib.h>
#include <SDL3/SDL.h>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace rs::editor {

namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr int kMinLuaWindowWidth = 320;
constexpr int kMinLuaWindowHeight = 240;
constexpr int kMaxLuaWindowWidth = 7680;
constexpr int kMaxLuaWindowHeight = 4320;
constexpr int kDefaultMinWindowWidth = 960;
constexpr int kDefaultMinWindowHeight = 600;
constexpr lua_Integer kMaxWaitFrames = 1'000'000;
constexpr double kDefaultPreviewTimeoutMs = 15'000.0;
constexpr double kDefaultFinalRenderTimeoutMs = 60'000.0;
constexpr double kMaxTimeoutMs = 86'400'000.0; // 24h ceiling prevents chrono overflow
constexpr int kDefaultDragSteps = 8;
constexpr int kMaxDragSteps = 600;
constexpr uint32_t kMaxScreenshotWaitFrames = 60u;

enum class WaitKind {
    None,
    Frames,
    PreviewSettled,
    FinalRender,
    MouseDrag,
    Screenshot,
    Quit,
};

struct KeyMapping {
    SDL_Keycode key = SDLK_UNKNOWN;
    SDL_Scancode scancode = SDL_SCANCODE_UNKNOWN;
};

[[nodiscard]] std::string toLowerAscii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char ch : text) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] bool parseMouseButtonName(std::string_view raw, Uint8& outButton,
                                        SDL_MouseButtonFlags& outMask) noexcept {
    if (raw.empty()) {
        outButton = SDL_BUTTON_LEFT;
        outMask = SDL_BUTTON_LMASK;
        return true;
    }

    auto iequals = [](std::string_view a, std::string_view b) noexcept {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(a[i])) !=
                std::tolower(static_cast<unsigned char>(b[i]))) {
                return false;
            }
        }
        return true;
    };

    if (iequals(raw, "left")) {
        outButton = SDL_BUTTON_LEFT;
        outMask = SDL_BUTTON_LMASK;
        return true;
    }
    if (iequals(raw, "right")) {
        outButton = SDL_BUTTON_RIGHT;
        outMask = SDL_BUTTON_RMASK;
        return true;
    }
    if (iequals(raw, "middle")) {
        outButton = SDL_BUTTON_MIDDLE;
        outMask = SDL_BUTTON_MMASK;
        return true;
    }
    return false;
}

[[nodiscard]] bool parseKeyName(std::string_view raw, KeyMapping& outMapping) {
    const std::string lower = toLowerAscii(raw);
    if (lower.empty()) {
        return false;
    }

    if (lower.size() == 1u) {
        const char ch = lower[0];
        if (ch >= 'a' && ch <= 'z') {
            const int offset = ch - 'a';
            outMapping.key = static_cast<SDL_Keycode>(SDLK_A + static_cast<Uint32>(offset));
            outMapping.scancode = static_cast<SDL_Scancode>(SDL_SCANCODE_A + offset);
            return true;
        }
        if (ch == '0') {
            outMapping.key = SDLK_0;
            outMapping.scancode = SDL_SCANCODE_0;
            return true;
        }
        if (ch >= '1' && ch <= '9') {
            const int offset = ch - '1';
            outMapping.key = static_cast<SDL_Keycode>(SDLK_1 + static_cast<Uint32>(offset));
            outMapping.scancode = static_cast<SDL_Scancode>(SDL_SCANCODE_1 + offset);
            return true;
        }
    }

    if (lower == "escape" || lower == "esc") {
        outMapping = {SDLK_ESCAPE, SDL_SCANCODE_ESCAPE};
        return true;
    }
    if (lower == "enter" || lower == "return") {
        outMapping = {SDLK_RETURN, SDL_SCANCODE_RETURN};
        return true;
    }
    if (lower == "space") {
        outMapping = {SDLK_SPACE, SDL_SCANCODE_SPACE};
        return true;
    }
    if (lower == "tab") {
        outMapping = {SDLK_TAB, SDL_SCANCODE_TAB};
        return true;
    }
    if (lower == "delete" || lower == "del") {
        outMapping = {SDLK_DELETE, SDL_SCANCODE_DELETE};
        return true;
    }
    if (lower == "backspace") {
        outMapping = {SDLK_BACKSPACE, SDL_SCANCODE_BACKSPACE};
        return true;
    }
    if (lower == "up") {
        outMapping = {SDLK_UP, SDL_SCANCODE_UP};
        return true;
    }
    if (lower == "down") {
        outMapping = {SDLK_DOWN, SDL_SCANCODE_DOWN};
        return true;
    }
    if (lower == "left") {
        outMapping = {SDLK_LEFT, SDL_SCANCODE_LEFT};
        return true;
    }
    if (lower == "right") {
        outMapping = {SDLK_RIGHT, SDL_SCANCODE_RIGHT};
        return true;
    }

    if (lower.size() >= 2u && lower.size() <= 3u && lower[0] == 'f') {
        int fNum = 0;
        bool validDigits = true;
        for (size_t i = 1; i < lower.size(); ++i) {
            if (lower[i] < '0' || lower[i] > '9') {
                validDigits = false;
                break;
            }
            fNum = fNum * 10 + (lower[i] - '0');
        }
        if (validDigits && fNum >= 1 && fNum <= 12) {
            const int offset = fNum - 1;
            outMapping.key = static_cast<SDL_Keycode>(SDLK_F1 + static_cast<Uint32>(offset));
            outMapping.scancode = static_cast<SDL_Scancode>(SDL_SCANCODE_F1 + offset);
            return true;
        }
    }

    return false;
}

[[nodiscard]] const char* gfxBackendLowerName(gfx::BackendType type) noexcept {
    switch (type) {
    case gfx::BackendType::Metal:
        return "metal";
    case gfx::BackendType::OpenGL:
        return "opengl";
    case gfx::BackendType::Vulkan:
        return "vulkan";
    }
    return "opengl";
}

void setBoolField(lua_State* L, const char* key, bool value) {
    lua_pushboolean(L, value ? 1 : 0);
    lua_setfield(L, -2, key);
}

void setIntField(lua_State* L, const char* key, lua_Integer value) {
    lua_pushinteger(L, value);
    lua_setfield(L, -2, key);
}

void setNumberField(lua_State* L, const char* key, double value) {
    lua_pushnumber(L, static_cast<lua_Number>(value));
    lua_setfield(L, -2, key);
}

void setStringField(lua_State* L, const char* key, std::string_view value) {
    lua_pushlstring(L, value.data(), value.size());
    lua_setfield(L, -2, key);
}

[[nodiscard]] const char* renderStateLowerName(render::RenderState st) noexcept {
    switch (st) {
    case render::RenderState::Idle:
        return "idle";
    case render::RenderState::Running:
        return "running";
    case render::RenderState::Completed:
        return "completed";
    case render::RenderState::Cancelled:
        return "cancelled";
    case render::RenderState::Failed:
        return "failed";
    }
    return "idle";
}

[[nodiscard]] bool isFiniteUiNumber(double v, double maxAbs = 1e6) noexcept {
    return std::isfinite(v) && std::abs(v) <= maxAbs;
}

[[nodiscard]] bool readOptionalBoolFieldStrict(lua_State* L, int tableIdx, const char* key,
                                               bool& outValue) {
    const int absIdx = lua_absindex(L, tableIdx);
    lua_pushstring(L, key);
    lua_rawget(L, absIdx);
    if (lua_isnil(L, -1)) {
        lua_pop(L, 1);
        outValue = false;
        return true;
    }
    if (!lua_isboolean(L, -1)) {
        lua_pop(L, 1);
        return false;
    }
    outValue = lua_toboolean(L, -1) != 0;
    lua_pop(L, 1);
    return true;
}

} // namespace

struct EditorLuaRunner::Impl {
    EditorApp& app;

    uint64_t frameCount = 0;
    bool active = false;
    bool finished = false;
    bool shuttingDown = false;
    int exitCode = 0;
    std::string lastError;

    // Coroutine wait state machine
    WaitKind waitKind = WaitKind::None;
    uint64_t remainingFrames = 0;
    SteadyClock::time_point waitDeadline{};
    uint32_t settledConsecutiveFrames = 0;
    bool finalRenderSyncFramePending = false;
    bool waitBoolResult = false;

    // Interpolated multi-frame mouse drag state
    float dragX1 = 0.0f;
    float dragY1 = 0.0f;
    float dragX2 = 0.0f;
    float dragY2 = 0.0f;
    float dragPrevX = 0.0f;
    float dragPrevY = 0.0f;
    int dragCurrentStep = 0;
    int dragTotalSteps = 0;
    Uint8 dragButton = SDL_BUTTON_LEFT;
    SDL_MouseButtonFlags dragButtonMask = SDL_BUTTON_LMASK;
    bool dragReleased = false;

    // Track last synthetic mouse position to populate accurate xrel/yrel deltas
    float lastMouseX = 0.0f;
    float lastMouseY = 0.0f;
    bool hasLastMousePos = false;

    // Pending one-shot framebuffer screenshot state
    std::filesystem::path screenshotPath;
    std::string screenshotPathUtf8;
    std::string screenshotError;
    uint32_t screenshotWaitFrames = 0;

    // Declared LAST (and reset FIRST in ~Impl) so lua_close() finalizers can never touch
    // already-destroyed Impl members during teardown.
    std::unique_ptr<script::LuaEngine> lua;

    explicit Impl(EditorApp& editorApp)
        : app(editorApp), lua(std::make_unique<script::LuaEngine>(editorApp.m_scene)) {
        lua->setSceneCallbacks([this]() { app.onLuaSceneMutated(); },
                               [this](const std::optional<std::filesystem::path>& newPath) {
                                   app.onLuaSceneReplaced(newPath);
                               });
        lua->registerExtension([this](lua_State* L) { registerUiModule(L); });
    }

    ~Impl() {
        shuttingDown = true;
        lua.reset();
    }

    static Impl* fromUpvalue(lua_State* L) noexcept {
        auto* self = static_cast<Impl*>(lua_touserdata(L, lua_upvalueindex(1)));
        if (self == nullptr || self->shuttingDown) {
            return nullptr;
        }
        return self;
    }

    [[nodiscard]] bool isManagedCoroutine(lua_State* L) const noexcept {
        return lua && L != nullptr && L == lua->activeCoroutine() && lua_isyieldable(L) != 0;
    }

    void syncSceneMutation() {
        // Mutations are applied eagerly via LuaEngine::setSceneCallbacks; keep hook for safety.
    }

    void pushMouseMotion(float x, float y, SDL_MouseButtonFlags state,
                         bool useExplicitDelta = false, float explicitDx = 0.0f,
                         float explicitDy = 0.0f) {
        if (app.m_window == nullptr) {
            return;
        }
        // When the RaySplitter window has keyboard focus while the physical OS cursor sits outside
        // the window (common when launching `--lua` from a terminal),
        // ImGui_ImplSDL3_UpdateMouseData falls back to SDL_GetGlobalMouseState() whenever no
        // buttons are held and overwrites synthetic mouse motion. Aligning the focused window's
        // pointer prevents that overwrite without touching the cursor when another app has focus.
        if (state == 0 && SDL_GetKeyboardFocus() == app.m_window &&
            SDL_GetMouseFocus() == nullptr) {
            SDL_WarpMouseInWindow(app.m_window, x, y);
        }

        const float dx =
            useExplicitDelta ? explicitDx : (hasLastMousePos ? (x - lastMouseX) : 0.0f);
        const float dy =
            useExplicitDelta ? explicitDy : (hasLastMousePos ? (y - lastMouseY) : 0.0f);

        SDL_Event ev{};
        ev.type = SDL_EVENT_MOUSE_MOTION;
        ev.motion.timestamp = SDL_GetTicksNS();
        ev.motion.windowID = SDL_GetWindowID(app.m_window);
        ev.motion.which = 0;
        ev.motion.state = state;
        ev.motion.x = x;
        ev.motion.y = y;
        ev.motion.xrel = dx;
        ev.motion.yrel = dy;
        SDL_PushEvent(&ev);

        lastMouseX = x;
        lastMouseY = y;
        hasLastMousePos = true;
    }

    void pushMouseButton(float x, float y, Uint8 button, bool down) {
        if (app.m_window == nullptr) {
            return;
        }
        SDL_Event ev{};
        ev.type = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
        ev.button.timestamp = SDL_GetTicksNS();
        ev.button.windowID = SDL_GetWindowID(app.m_window);
        ev.button.which = 0;
        ev.button.button = button;
        ev.button.down = down;
        ev.button.clicks = 1;
        ev.button.x = x;
        ev.button.y = y;
        SDL_PushEvent(&ev);
    }

    void pushMouseWheel(float x, float y, float deltaY, float deltaX) {
        if (app.m_window == nullptr) {
            return;
        }
        SDL_Event ev{};
        ev.type = SDL_EVENT_MOUSE_WHEEL;
        ev.wheel.timestamp = SDL_GetTicksNS();
        ev.wheel.windowID = SDL_GetWindowID(app.m_window);
        ev.wheel.which = 0;
        ev.wheel.x = deltaX;
        ev.wheel.y = deltaY;
        ev.wheel.direction = SDL_MOUSEWHEEL_NORMAL;
        ev.wheel.mouse_x = x;
        ev.wheel.mouse_y = y;
        ev.wheel.integer_x = static_cast<Sint32>(std::lround(deltaX));
        ev.wheel.integer_y = static_cast<Sint32>(std::lround(deltaY));
        SDL_PushEvent(&ev);
    }

    void pushPinchGesture(float deltaScale) {
        if (app.m_window == nullptr) {
            return;
        }
        const SDL_WindowID winId = SDL_GetWindowID(app.m_window);

        SDL_Event beginEv{};
        beginEv.type = SDL_EVENT_PINCH_BEGIN;
        beginEv.pinch.timestamp = SDL_GetTicksNS();
        beginEv.pinch.windowID = winId;
        beginEv.pinch.scale = 1.0f;
        SDL_PushEvent(&beginEv);

        SDL_Event updateEv{};
        updateEv.type = SDL_EVENT_PINCH_UPDATE;
        updateEv.pinch.timestamp = SDL_GetTicksNS();
        updateEv.pinch.windowID = winId;
        updateEv.pinch.scale = deltaScale;
        SDL_PushEvent(&updateEv);

        SDL_Event endEv{};
        endEv.type = SDL_EVENT_PINCH_END;
        endEv.pinch.timestamp = SDL_GetTicksNS();
        endEv.pinch.windowID = winId;
        endEv.pinch.scale = 1.0f;
        SDL_PushEvent(&endEv);
    }

    void pushKeyTap(KeyMapping mapping, SDL_Keymod mods) {
        if (app.m_window == nullptr) {
            return;
        }
        const SDL_WindowID winId = SDL_GetWindowID(app.m_window);

        SDL_Event downEv{};
        downEv.type = SDL_EVENT_KEY_DOWN;
        downEv.key.timestamp = SDL_GetTicksNS();
        downEv.key.windowID = winId;
        downEv.key.which = 0;
        downEv.key.scancode = mapping.scancode;
        downEv.key.key = mapping.key;
        downEv.key.mod = mods;
        downEv.key.raw = 0;
        downEv.key.down = true;
        downEv.key.repeat = false;
        SDL_PushEvent(&downEv);

        SDL_Event upEv{};
        upEv.type = SDL_EVENT_KEY_UP;
        upEv.key.timestamp = SDL_GetTicksNS();
        upEv.key.windowID = winId;
        upEv.key.which = 0;
        upEv.key.scancode = mapping.scancode;
        upEv.key.key = mapping.key;
        upEv.key.mod = SDL_KMOD_NONE;
        upEv.key.raw = 0;
        upEv.key.down = false;
        upEv.key.repeat = false;
        SDL_PushEvent(&upEv);
    }

    // --- Coroutine Continuations (called by Lua 5.4 after lua_yieldk resumes) ---

    static int boolResultContinuation(lua_State* L, int /*status*/, lua_KContext ctx) {
        auto* self = reinterpret_cast<Impl*>(ctx);
        lua_pushboolean(L, (self != nullptr && self->waitBoolResult) ? 1 : 0);
        return 1;
    }

    static int screenshotContinuation(lua_State* L, int /*status*/, lua_KContext ctx) {
        auto* self = reinterpret_cast<Impl*>(ctx);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.screenshot: internal runner state unavailable");
        }
        if (!self->screenshotError.empty()) {
            lua_pushlstring(L, self->screenshotError.data(), self->screenshotError.size());
            return lua_error(L);
        }

        // Delegate to `rs.image.load(path)` so the returned userdata shares the exact `RsImage`
        // metatable defined in `rs_script` with zero cross-module struct duplication.
        lua_getglobal(L, "rs");
        if (!lua_istable(L, -1)) {
            lua_pop(L, 1);
            return luaL_error(L, "rs.ui.screenshot: global 'rs' namespace is unavailable");
        }
        lua_getfield(L, -1, "image");
        if (!lua_istable(L, -1)) {
            lua_pop(L, 2);
            return luaL_error(L, "rs.ui.screenshot: 'rs.image' namespace is unavailable");
        }
        lua_getfield(L, -1, "load");
        if (!lua_isfunction(L, -1)) {
            lua_pop(L, 3);
            return luaL_error(L, "rs.ui.screenshot: 'rs.image.load' function is unavailable");
        }

        lua_pushlstring(L, self->screenshotPathUtf8.data(), self->screenshotPathUtf8.size());
        if (lua_pcall(L, 1, 1, 0) != LUA_OK) {
            // Stack: [..., rs, image, errMsg]. Replace with error message before invoking
            // lua_error.
            lua_remove(L, -2); // remove image
            lua_remove(L, -2); // remove rs
            return lua_error(L);
        }

        // Stack: [..., rs, image, RsImage]. Leave only RsImage on top.
        lua_remove(L, -2); // remove image
        lua_remove(L, -2); // remove rs
        return 1;
    }

    // --- Lua `rs.ui.*` C Callbacks ---
    // Note: Lua 5.4 is compiled as C (longjmp errors/yields), so all luaL_check*/luaL_opt* calls
    // happen before constructing any non-trivial C++ locals, and all C++ locals are destroyed
    // before invoking lua_error / luaL_error / lua_yield / lua_yieldk.

    static int luaWaitFrames(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.waitFrames: internal runner state unavailable");
        }
        const lua_Integer count = luaL_optinteger(L, 1, 1);
        if (count < 1 || count > kMaxWaitFrames) {
            return luaL_argerror(L, 1, "frame count must be in range 1..1000000");
        }
        if (!self->isManagedCoroutine(L)) {
            return luaL_error(L, "rs.ui.waitFrames must be called on the main script coroutine");
        }

        self->waitKind = WaitKind::Frames;
        self->remainingFrames = static_cast<uint64_t>(count);
        return lua_yield(L, 0);
    }

    static int luaWaitPreviewSettled(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.waitPreviewSettled: internal runner state unavailable");
        }
        const double timeoutMs = static_cast<double>(
            luaL_optnumber(L, 1, static_cast<lua_Number>(kDefaultPreviewTimeoutMs)));
        if (!std::isfinite(timeoutMs) || timeoutMs < 0.0 || timeoutMs > kMaxTimeoutMs) {
            return luaL_argerror(L, 1, "timeoutMs must be finite and in range 0..86400000");
        }
        if (!self->isManagedCoroutine(L)) {
            return luaL_error(
                L, "rs.ui.waitPreviewSettled must be called on the main script coroutine");
        }

        bool failed = false;
        {
            std::string err;
            try {
                self->syncSceneMutation();
                self->waitKind = WaitKind::PreviewSettled;
                self->waitDeadline =
                    SteadyClock::now() + std::chrono::milliseconds(static_cast<int64_t>(timeoutMs));
                self->settledConsecutiveFrames = 0;
                self->waitBoolResult = false;
            } catch (const std::exception& ex) {
                err = ex.what();
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return lua_yieldk(L, 0, reinterpret_cast<lua_KContext>(self),
                          &Impl::boolResultContinuation);
    }

    static int luaWaitFinalRender(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.waitFinalRender: internal runner state unavailable");
        }
        const double timeoutMs = static_cast<double>(
            luaL_optnumber(L, 1, static_cast<lua_Number>(kDefaultFinalRenderTimeoutMs)));
        if (!std::isfinite(timeoutMs) || timeoutMs < 0.0 || timeoutMs > kMaxTimeoutMs) {
            return luaL_argerror(L, 1, "timeoutMs must be finite and in range 0..86400000");
        }
        if (!self->isManagedCoroutine(L)) {
            return luaL_error(L,
                              "rs.ui.waitFinalRender must be called on the main script coroutine");
        }

        self->waitKind = WaitKind::FinalRender;
        self->waitDeadline =
            SteadyClock::now() + std::chrono::milliseconds(static_cast<int64_t>(timeoutMs));
        self->finalRenderSyncFramePending = false;
        self->waitBoolResult = false;
        return lua_yieldk(L, 0, reinterpret_cast<lua_KContext>(self),
                          &Impl::boolResultContinuation);
    }

    static int luaSetWindowSize(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr || self->app.m_window == nullptr) {
            return luaL_error(L, "rs.ui.setWindowSize: editor window is unavailable");
        }
        const lua_Integer w = luaL_checkinteger(L, 1);
        const lua_Integer h = luaL_checkinteger(L, 2);
        if (w < kMinLuaWindowWidth || w > kMaxLuaWindowWidth) {
            return luaL_argerror(L, 1, "width must be in range 320..7680");
        }
        if (h < kMinLuaWindowHeight || h > kMaxLuaWindowHeight) {
            return luaL_argerror(L, 2, "height must be in range 240..4320");
        }

        const int iw = static_cast<int>(w);
        const int ih = static_cast<int>(h);
        SDL_SetWindowMinimumSize(self->app.m_window, std::min(iw, kDefaultMinWindowWidth),
                                 std::min(ih, kDefaultMinWindowHeight));
        if (!SDL_SetWindowSize(self->app.m_window, iw, ih)) {
            return luaL_error(L, "rs.ui.setWindowSize: SDL_SetWindowSize failed: %s",
                              SDL_GetError());
        }
        return 0;
    }

    static int luaSetWorkspace(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.setWorkspace: internal runner state unavailable");
        }
        size_t len = 0;
        const char* raw = luaL_checklstring(L, 1, &len);

        bool failed = false;
        {
            std::string err;
            try {
                const std::string mode = toLowerAscii(std::string_view{raw, len});
                if (mode == "edit") {
                    if (self->app.m_workspaceMode != EditorApp::WorkspaceMode::Edit) {
                        self->app.exitRenderStudio();
                    }
                } else if (mode == "render") {
                    if (self->app.m_workspaceMode != EditorApp::WorkspaceMode::Render) {
                        self->app.enterRenderStudio(false);
                    }
                } else {
                    err = "rs.ui.setWorkspace: invalid mode '" + std::string(raw, len) +
                          "' (expected 'edit' or 'render')";
                    failed = true;
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.ui.setWorkspace: ") + ex.what();
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaSetRenderView(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.setRenderView: internal runner state unavailable");
        }
        size_t len = 0;
        const char* raw = luaL_checklstring(L, 1, &len);

        bool failed = false;
        {
            std::string err;
            try {
                const std::string mode = toLowerAscii(std::string_view{raw, len});
                if (mode == "live") {
                    if (self->app.m_renderPanel.isDetached()) {
                        self->app.m_renderPanel.setDetached(false);
                    }
                    self->app.m_quadViewport.clearPendingGestures();
                    if (self->app.m_workspaceMode != EditorApp::WorkspaceMode::Render) {
                        self->app.enterRenderStudio(false);
                    } else {
                        self->app.m_showingFinalRenderInPlace = false;
                    }
                } else if (mode == "final") {
                    self->app.m_quadViewport.clearPendingGestures();
                    if (self->app.m_workspaceMode != EditorApp::WorkspaceMode::Render) {
                        self->app.enterRenderStudio(true);
                    } else if (self->app.m_renderPanel.isDetached()) {
                        self->app.m_renderPanel.open();
                    } else {
                        self->app.m_showingFinalRenderInPlace = true;
                        self->app.m_quadViewport.pausePreviewForFinalRender();
                    }
                } else {
                    err = "rs.ui.setRenderView: invalid mode '" + std::string(raw, len) +
                          "' (expected 'live' or 'final')";
                    failed = true;
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.ui.setRenderView: ") + ex.what();
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaSetEngine(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.setEngine: internal runner state unavailable");
        }
        size_t len = 0;
        const char* raw = luaL_checklstring(L, 1, &len);

        bool failed = false;
        {
            std::string err;
            try {
                const std::string_view requested{raw, len};
                const auto engines = render::availableRenderEngines();
                bool found = false;
                for (const auto& info : engines) {
                    if (info.id == requested) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    err = "rs.ui.setEngine: unknown or unavailable engine '" +
                          std::string(requested) + "' (available: ";
                    for (size_t i = 0; i < engines.size(); ++i) {
                        if (i > 0u) {
                            err += ", ";
                        }
                        err += engines[i].id;
                    }
                    err += ")";
                    failed = true;
                } else if (self->app.m_renderPanel.isRendering()) {
                    err = "rs.ui.setEngine: cannot switch render engine while a final render is "
                          "in progress";
                    failed = true;
                } else {
                    // RenderPanel is the single engine source of truth; QuadViewport syncs its
                    // Live Preview engine from `m_renderPanel.selectedEngineId()` each frame.
                    self->app.m_renderPanel.setSelectedEngineId(requested);
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.ui.setEngine: ") + ex.what();
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaSelectObject(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.selectObject: internal runner state unavailable");
        }

        const int argType = lua_type(L, 1);
        if (argType != LUA_TNUMBER && argType != LUA_TSTRING) {
            return luaL_argerror(L, 1, "expected object id (integer) or name (string)");
        }

        lua_Integer idArg = 0;
        const char* nameArg = nullptr;
        size_t nameLen = 0;
        if (argType == LUA_TNUMBER) {
            int isNum = 0;
            idArg = lua_tointegerx(L, 1, &isNum);
            if (isNum == 0 || idArg <= 0) {
                return luaL_argerror(L, 1, "object id must be a positive integer");
            }
        } else {
            nameArg = lua_tolstring(L, 1, &nameLen);
        }

        bool failed = false;
        {
            std::string err;
            try {
                self->syncSceneMutation();
                const scene::SceneObject* found = nullptr;
                if (argType == LUA_TNUMBER) {
                    found =
                        self->app.m_scene.findObject(core::ObjectId{static_cast<uint64_t>(idArg)});
                    if (found == nullptr) {
                        err =
                            "rs.ui.selectObject: no object found with id " + std::to_string(idArg);
                        failed = true;
                    }
                } else {
                    const std::string_view nameView{nameArg != nullptr ? nameArg : "", nameLen};
                    for (const auto& obj : self->app.m_scene.objects()) {
                        if (obj.name == nameView) {
                            found = &obj;
                            break;
                        }
                    }
                    if (found == nullptr) {
                        err = "rs.ui.selectObject: no object found with name '" +
                              std::string(nameView) + "'";
                        failed = true;
                    }
                }
                if (!failed && found != nullptr) {
                    self->app.m_selection.setSingleObject(found->id);
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.ui.selectObject: ") + ex.what();
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaClearSelection(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.clearSelection: internal runner state unavailable");
        }
        self->app.m_selection.clear();
        return 0;
    }

    static int luaTriggerFinalRender(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.triggerFinalRender: internal runner state unavailable");
        }
        bool failed = false;
        {
            std::string err;
            try {
                self->syncSceneMutation();
                self->app.actionRenderScene();
            } catch (const std::exception& ex) {
                err = std::string("rs.ui.triggerFinalRender: ") + ex.what();
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaCancelFinalRender(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.cancelFinalRender: internal runner state unavailable");
        }
        bool failed = false;
        {
            std::string err;
            try {
                self->app.m_renderPanel.cancelRender();
                self->app.m_statusMessage = "Cancelling render...";
            } catch (const std::exception& ex) {
                err = std::string("rs.ui.cancelFinalRender: ") + ex.what();
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaMouseMove(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr || self->app.m_window == nullptr) {
            return luaL_error(L, "rs.ui.mouseMove: editor window is unavailable");
        }
        const double x = static_cast<double>(luaL_checknumber(L, 1));
        const double y = static_cast<double>(luaL_checknumber(L, 2));
        if (!isFiniteUiNumber(x) || !isFiniteUiNumber(y)) {
            return luaL_error(L,
                              "rs.ui.mouseMove: coordinates must be finite numbers in [-1e6, 1e6]");
        }
        self->pushMouseMotion(static_cast<float>(x), static_cast<float>(y), 0);
        return 0;
    }

    static int luaMouseClick(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr || self->app.m_window == nullptr) {
            return luaL_error(L, "rs.ui.mouseClick: editor window is unavailable");
        }
        const double x = static_cast<double>(luaL_checknumber(L, 1));
        const double y = static_cast<double>(luaL_checknumber(L, 2));
        size_t btnLen = 0;
        const char* btnRaw = luaL_optlstring(L, 3, "left", &btnLen);
        if (!isFiniteUiNumber(x) || !isFiniteUiNumber(y)) {
            return luaL_error(
                L, "rs.ui.mouseClick: coordinates must be finite numbers in [-1e6, 1e6]");
        }

        Uint8 sdlBtn = SDL_BUTTON_LEFT;
        SDL_MouseButtonFlags sdlMask = SDL_BUTTON_LMASK;
        if (!parseMouseButtonName(std::string_view{btnRaw, btnLen}, sdlBtn, sdlMask)) {
            return luaL_argerror(L, 3, "expected button 'left', 'right', or 'middle'");
        }

        const float fx = static_cast<float>(x);
        const float fy = static_cast<float>(y);
        self->pushMouseMotion(fx, fy, 0);
        self->pushMouseButton(fx, fy, sdlBtn, true);
        self->pushMouseButton(fx, fy, sdlBtn, false);
        return 0;
    }

    static int luaMouseDrag(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr || self->app.m_window == nullptr) {
            return luaL_error(L, "rs.ui.mouseDrag: editor window is unavailable");
        }
        const double x1 = static_cast<double>(luaL_checknumber(L, 1));
        const double y1 = static_cast<double>(luaL_checknumber(L, 2));
        const double x2 = static_cast<double>(luaL_checknumber(L, 3));
        const double y2 = static_cast<double>(luaL_checknumber(L, 4));
        const lua_Integer steps = luaL_optinteger(L, 5, kDefaultDragSteps);
        size_t btnLen = 0;
        const char* btnRaw = luaL_optlstring(L, 6, "left", &btnLen);

        if (!isFiniteUiNumber(x1) || !isFiniteUiNumber(y1) || !isFiniteUiNumber(x2) ||
            !isFiniteUiNumber(y2)) {
            return luaL_error(L,
                              "rs.ui.mouseDrag: coordinates must be finite numbers in [-1e6, 1e6]");
        }
        if (steps < 1 || steps > kMaxDragSteps) {
            return luaL_argerror(L, 5, "steps must be in range 1..600");
        }
        Uint8 sdlBtn = SDL_BUTTON_LEFT;
        SDL_MouseButtonFlags sdlMask = SDL_BUTTON_LMASK;
        if (!parseMouseButtonName(std::string_view{btnRaw, btnLen}, sdlBtn, sdlMask)) {
            return luaL_argerror(L, 6, "expected button 'left', 'right', or 'middle'");
        }
        if (!self->isManagedCoroutine(L)) {
            return luaL_error(L, "rs.ui.mouseDrag must be called on the main script coroutine");
        }

        const float fx1 = static_cast<float>(x1);
        const float fy1 = static_cast<float>(y1);
        const float fx2 = static_cast<float>(x2);
        const float fy2 = static_cast<float>(y2);

        self->dragX1 = fx1;
        self->dragY1 = fy1;
        self->dragX2 = fx2;
        self->dragY2 = fy2;
        self->dragPrevX = fx1;
        self->dragPrevY = fy1;
        self->dragCurrentStep = 1;
        self->dragTotalSteps = static_cast<int>(steps);
        self->dragButton = sdlBtn;
        self->dragButtonMask = sdlMask;
        self->dragReleased = false;
        self->waitKind = WaitKind::MouseDrag;

        // Frame 1: move to start coordinate and press button down.
        self->pushMouseMotion(fx1, fy1, 0);
        self->pushMouseButton(fx1, fy1, sdlBtn, true);
        return lua_yield(L, 0);
    }

    static int luaMouseWheel(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr || self->app.m_window == nullptr) {
            return luaL_error(L, "rs.ui.mouseWheel: editor window is unavailable");
        }
        const double x = static_cast<double>(luaL_checknumber(L, 1));
        const double y = static_cast<double>(luaL_checknumber(L, 2));
        const double deltaY = static_cast<double>(luaL_checknumber(L, 3));
        const double deltaX = static_cast<double>(luaL_optnumber(L, 4, 0.0));
        if (!isFiniteUiNumber(x) || !isFiniteUiNumber(y) || !isFiniteUiNumber(deltaY) ||
            !isFiniteUiNumber(deltaX)) {
            return luaL_error(L,
                              "rs.ui.mouseWheel: arguments must be finite numbers in [-1e6, 1e6]");
        }

        const float fx = static_cast<float>(x);
        const float fy = static_cast<float>(y);
        self->pushMouseMotion(fx, fy, 0);
        self->pushMouseWheel(fx, fy, static_cast<float>(deltaY), static_cast<float>(deltaX));
        return 0;
    }

    static int luaPinch(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr || self->app.m_window == nullptr) {
            return luaL_error(L, "rs.ui.pinch: editor window is unavailable");
        }
        const double x = static_cast<double>(luaL_checknumber(L, 1));
        const double y = static_cast<double>(luaL_checknumber(L, 2));
        const double deltaScale = static_cast<double>(luaL_checknumber(L, 3));
        if (!isFiniteUiNumber(x) || !isFiniteUiNumber(y) || !isFiniteUiNumber(deltaScale, 1e4)) {
            return luaL_error(L, "rs.ui.pinch: arguments must be finite numbers");
        }
        if (deltaScale <= 0.0) {
            return luaL_argerror(L, 3, "deltaScale must be > 0 (e.g. 1.25 zoom in, 0.8 zoom out)");
        }

        self->pushMouseMotion(static_cast<float>(x), static_cast<float>(y), 0);
        self->pushPinchGesture(static_cast<float>(deltaScale));
        return 0;
    }

    static int luaKeyPress(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr || self->app.m_window == nullptr) {
            return luaL_error(L, "rs.ui.keyPress: editor window is unavailable");
        }
        size_t keyLen = 0;
        const char* keyRaw = luaL_checklstring(L, 1, &keyLen);

        SDL_Keymod mods = SDL_KMOD_NONE;
        if (!lua_isnoneornil(L, 2)) {
            luaL_checktype(L, 2, LUA_TTABLE);
            bool modCmd = false;
            bool modSuper = false;
            bool modGui = false;
            bool modCtrl = false;
            bool modShift = false;
            bool modAlt = false;
            if (!readOptionalBoolFieldStrict(L, 2, "cmd", modCmd) ||
                !readOptionalBoolFieldStrict(L, 2, "super", modSuper) ||
                !readOptionalBoolFieldStrict(L, 2, "gui", modGui) ||
                !readOptionalBoolFieldStrict(L, 2, "ctrl", modCtrl) ||
                !readOptionalBoolFieldStrict(L, 2, "shift", modShift) ||
                !readOptionalBoolFieldStrict(L, 2, "alt", modAlt)) {
                return luaL_argerror(L, 2, "modifier table fields must be booleans");
            }
            if (modCmd || modSuper || modGui) {
                mods = static_cast<SDL_Keymod>(mods | SDL_KMOD_LGUI);
            }
            if (modCtrl) {
                mods = static_cast<SDL_Keymod>(mods | SDL_KMOD_LCTRL);
            }
            if (modShift) {
                mods = static_cast<SDL_Keymod>(mods | SDL_KMOD_LSHIFT);
            }
            if (modAlt) {
                mods = static_cast<SDL_Keymod>(mods | SDL_KMOD_LALT);
            }
        }

        bool failed = false;
        {
            std::string err;
            try {
                KeyMapping mapping{};
                if (!parseKeyName(std::string_view{keyRaw, keyLen}, mapping)) {
                    err = "rs.ui.keyPress: unsupported key name '" + std::string(keyRaw, keyLen) +
                          "'";
                    failed = true;
                } else {
                    self->pushKeyTap(mapping, mods);
                }
            } catch (const std::exception& ex) {
                err = std::string("rs.ui.keyPress: ") + ex.what();
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 0;
    }

    static int luaScreenshot(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr || !self->app.m_backend) {
            return luaL_error(L, "rs.ui.screenshot: viewport backend is unavailable");
        }
        size_t pathLen = 0;
        const char* pathRaw = luaL_checklstring(L, 1, &pathLen);
        if (pathLen == 0u ||
            std::string_view{pathRaw, pathLen}.find('\0') != std::string_view::npos) {
            return luaL_argerror(L, 1,
                                 "screenshot output path must be non-empty without NUL bytes");
        }
        if (!self->isManagedCoroutine(L)) {
            return luaL_error(L, "rs.ui.screenshot must be called on the main script coroutine");
        }

        bool failed = false;
        {
            std::string err;
            try {
                self->screenshotPathUtf8.assign(pathRaw, pathLen);
                self->screenshotPath = io::utf8ToPathSafe(self->screenshotPathUtf8);
                self->screenshotError.clear();
                self->screenshotWaitFrames = 0;
                self->waitKind = WaitKind::Screenshot;
                self->app.m_backend->requestScreenshotCapture();
            } catch (const std::exception& ex) {
                err = std::string("rs.ui.screenshot: ") + ex.what();
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return lua_yieldk(L, 0, reinterpret_cast<lua_KContext>(self),
                          &Impl::screenshotContinuation);
    }

    static int luaState(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.state: internal runner state unavailable");
        }

        bool failed = false;
        {
            std::string err;
            try {
                self->syncSceneMutation();

                int winW = 0;
                int winH = 0;
                int drawW = 0;
                int drawH = 0;
                if (self->app.m_window != nullptr) {
                    SDL_GetWindowSize(self->app.m_window, &winW, &winH);
                    SDL_GetWindowSizeInPixels(self->app.m_window, &drawW, &drawH);
                }

                const char* backendStr =
                    self->app.m_backend ? gfxBackendLowerName(self->app.m_backend->type()) : "none";
                const char* workspaceStr =
                    (self->app.m_workspaceMode == EditorApp::WorkspaceMode::Render) ? "render"
                                                                                    : "edit";
                const bool showingFinal =
                    self->app.m_showingFinalRenderInPlace ||
                    (self->app.m_renderPanel.isDetached() && self->app.m_renderPanel.isOpen());
                const char* renderViewStr = showingFinal ? "final" : "live";

                lua_newtable(L);

                setIntField(L, "windowWidth", static_cast<lua_Integer>(winW));
                setIntField(L, "windowHeight", static_cast<lua_Integer>(winH));
                setIntField(L, "drawableWidth", static_cast<lua_Integer>(drawW));
                setIntField(L, "drawableHeight", static_cast<lua_Integer>(drawH));
                setStringField(L, "gfxBackend", backendStr);
                setIntField(L, "frameCount", static_cast<lua_Integer>(self->frameCount));

                setStringField(L, "workspace", workspaceStr);
                setStringField(L, "renderView", renderViewStr);
                setStringField(L, "activeEngine", self->app.m_renderPanel.selectedEngineId());

                setIntField(L, "sceneVersion", static_cast<lua_Integer>(self->app.m_sceneVersion));
                setIntField(L, "objectCount",
                            static_cast<lua_Integer>(self->app.m_scene.objects().size()));
                setIntField(L, "lightCount",
                            static_cast<lua_Integer>(self->app.m_scene.lights().size()));
                if (self->app.m_selection.kind == scene::SelectionKind::Object &&
                    self->app.m_selection.id != 0u) {
                    setIntField(L, "selectedObjectId",
                                static_cast<lua_Integer>(self->app.m_selection.id));
                } else {
                    lua_pushnil(L);
                    lua_setfield(L, -2, "selectedObjectId");
                }

                // Live Preview (IPR) status sub-table
                const ViewportPreviewStatus& preview = self->app.m_quadViewport.previewStatus();
                lua_newtable(L);
                setBoolField(L, "hasTexture", preview.hasTexture);
                setBoolField(L, "isRendering", preview.isRendering);
                setBoolField(L, "isDraft", preview.isDraft);
                setBoolField(L, "isPaused", preview.isPaused);
                setBoolField(L, "isUpToDate", preview.isUpToDate);
                setBoolField(L, "hasError", preview.hasError);
                setNumberField(L, "progress", static_cast<double>(preview.progress));
                setNumberField(L, "lastRenderMs", preview.lastRenderMs);
                setIntField(L, "launchCount", static_cast<lua_Integer>(preview.launchCount));
                setIntField(L, "cancelCount", static_cast<lua_Integer>(preview.cancelCount));
                setIntField(L, "completedCount", static_cast<lua_Integer>(preview.completedCount));
                setIntField(L, "failedCount", static_cast<lua_Integer>(preview.failedCount));
                setStringField(L, "engineShortName", preview.engineShortName);
                setStringField(L, "lastError", preview.lastError);
                lua_setfield(L, -2, "preview");

                // Final Render panel sub-table
                lua_newtable(L);
                setBoolField(L, "isRendering", self->app.m_renderPanel.isRendering());
                setBoolField(L, "hasImage", self->app.m_renderPanel.hasImage());
                setBoolField(L, "hasExportableImage", self->app.m_renderPanel.hasExportableImage());
                setStringField(L, "state",
                               renderStateLowerName(self->app.m_renderPanel.lastRenderState()));
                setStringField(L, "error", self->app.m_renderPanel.lastRenderError());
                setNumberField(L, "zoom",
                               static_cast<double>(self->app.m_renderPanel.currentZoom()));
                setBoolField(L, "fitToWindow", self->app.m_renderPanel.isFitToWindow());
                lua_setfield(L, -2, "finalRender");

                setIntField(L, "logErrorCount",
                            static_cast<lua_Integer>(core::capturedErrorCount()));
            } catch (const std::exception& ex) {
                err = std::string("rs.ui.state: ") + ex.what();
                failed = true;
            }
            if (failed) {
                lua_pushlstring(L, err.data(), err.size());
            }
        }
        if (failed) {
            return lua_error(L);
        }
        return 1;
    }

    static int luaQuit(lua_State* L) {
        auto* self = fromUpvalue(L);
        if (self == nullptr) {
            return luaL_error(L, "rs.ui.quit: internal runner state unavailable");
        }
        lua_Integer code = 0;
        if (lua_isboolean(L, 1)) {
            // Supports Lua `os.exit(true/false)` redirect cleanly
            code = lua_toboolean(L, 1) ? 0 : 1;
        } else {
            code = luaL_optinteger(L, 1, 0);
            if (code < 0 || code > 255) {
                return luaL_argerror(L, 1, "exit code must be in range 0..255");
            }
        }
        self->exitCode = static_cast<int>(code);
        self->active = false;
        self->finished = true;
        self->waitKind = WaitKind::Quit;
        self->app.m_running = false;
        if (self->isManagedCoroutine(L)) {
            return lua_yield(L, 0);
        }
        return 0;
    }

    void registerUiModule(lua_State* L) {
        if (L == nullptr) {
            return;
        }
        const int savedTop = lua_gettop(L);
        lua_getglobal(L, "rs");
        if (!lua_istable(L, -1)) {
            lua_pop(L, 1);
            lua_newtable(L);
            lua_pushvalue(L, -1);
            lua_setglobal(L, "rs");
        }

        lua_newtable(L);
        auto bindFn = [this, L](const char* name, lua_CFunction fn) {
            lua_pushlightuserdata(L, this);
            lua_pushcclosure(L, fn, 1);
            lua_setfield(L, -2, name);
        };

        bindFn("waitFrames", &Impl::luaWaitFrames);
        bindFn("waitPreviewSettled", &Impl::luaWaitPreviewSettled);
        bindFn("waitFinalRender", &Impl::luaWaitFinalRender);
        bindFn("setWindowSize", &Impl::luaSetWindowSize);
        bindFn("setWorkspace", &Impl::luaSetWorkspace);
        bindFn("setRenderView", &Impl::luaSetRenderView);
        bindFn("setEngine", &Impl::luaSetEngine);
        bindFn("selectObject", &Impl::luaSelectObject);
        bindFn("clearSelection", &Impl::luaClearSelection);
        bindFn("triggerFinalRender", &Impl::luaTriggerFinalRender);
        bindFn("cancelFinalRender", &Impl::luaCancelFinalRender);
        bindFn("mouseMove", &Impl::luaMouseMove);
        bindFn("mouseClick", &Impl::luaMouseClick);
        bindFn("mouseDrag", &Impl::luaMouseDrag);
        bindFn("mouseWheel", &Impl::luaMouseWheel);
        bindFn("pinch", &Impl::luaPinch);
        bindFn("keyPress", &Impl::luaKeyPress);
        bindFn("screenshot", &Impl::luaScreenshot);
        bindFn("state", &Impl::luaState);
        bindFn("quit", &Impl::luaQuit);

        lua_setfield(L, -2, "ui");

        // Route `os.exit` in GUI automation through `rs.ui.quit` so SDL3/GPU/workers shut down
        // cleanly instead of abrupt C `exit()` crashes.
        lua_getglobal(L, "os");
        if (lua_istable(L, -1)) {
            lua_pushlightuserdata(L, this);
            lua_pushcclosure(L, &Impl::luaQuit, 1);
            lua_setfield(L, -2, "exit");
        }

        lua_settop(L, savedTop);
    }

    void tickFrame() {
        ++frameCount;
        if (!active || finished) {
            return;
        }

        switch (waitKind) {
        case WaitKind::None:
            break;

        case WaitKind::Frames:
            if (remainingFrames > 0u) {
                --remainingFrames;
            }
            if (remainingFrames > 0u) {
                return;
            }
            waitKind = WaitKind::None;
            break;

        case WaitKind::PreviewSettled: {
            const ViewportPreviewStatus& st = app.m_quadViewport.previewStatus();
            const bool settledNow =
                !st.isPaused && !st.isRendering && (st.isUpToDate || st.hasError);
            if (settledNow) {
                ++settledConsecutiveFrames;
            } else {
                settledConsecutiveFrames = 0;
            }
            if (settledConsecutiveFrames >= 2u) {
                waitBoolResult = !st.hasError;
                waitKind = WaitKind::None;
                break;
            }
            if (SteadyClock::now() >= waitDeadline) {
                waitBoolResult = false;
                waitKind = WaitKind::None;
                break;
            }
            return;
        }

        case WaitKind::FinalRender:
            if (!app.m_renderPanel.isRendering()) {
                // Allow one extra UI frame after background completion so RenderPanel uploads the
                // final completed texture and updates `hasExportableImage()` before resuming Lua.
                if (!finalRenderSyncFramePending) {
                    finalRenderSyncFramePending = true;
                    return;
                }
                finalRenderSyncFramePending = false;
                waitBoolResult =
                    (app.m_renderPanel.lastRenderState() == render::RenderState::Completed);
                waitKind = WaitKind::None;
                break;
            }
            if (SteadyClock::now() >= waitDeadline) {
                finalRenderSyncFramePending = false;
                waitBoolResult = false;
                waitKind = WaitKind::None;
                break;
            }
            return;

        case WaitKind::MouseDrag:
            if (!dragReleased) {
                if (dragCurrentStep <= dragTotalSteps) {
                    const float t = static_cast<float>(dragCurrentStep) /
                                    static_cast<float>(std::max(1, dragTotalSteps));
                    const float nx = dragX1 + (dragX2 - dragX1) * t;
                    const float ny = dragY1 + (dragY2 - dragY1) * t;
                    pushMouseMotion(nx, ny, dragButtonMask, true, nx - dragPrevX, ny - dragPrevY);
                    dragPrevX = nx;
                    dragPrevY = ny;
                    ++dragCurrentStep;
                    return;
                }
                pushMouseButton(dragX2, dragY2, dragButton, false);
                dragReleased = true;
                return;
            }
            waitKind = WaitKind::None;
            break;

        case WaitKind::Screenshot: {
            ++screenshotWaitFrames;
            std::vector<uint8_t> rgba8;
            uint32_t width = 0;
            uint32_t height = 0;
            if (app.m_backend && app.m_backend->consumeCapturedScreenshot(rgba8, width, height)) {
                const uint64_t expectedBytes =
                    static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4u;
                if (width == 0u || height == 0u || rgba8.size() != expectedBytes) {
                    screenshotError = "Captured framebuffer screenshot had invalid dimensions";
                } else {
                    std::error_code dirEc;
                    if (screenshotPath.has_parent_path() && !screenshotPath.parent_path().empty()) {
                        std::filesystem::create_directories(screenshotPath.parent_path(), dirEc);
                    }
                    const auto saveRes = io::saveRgba8ToPng(width, height, rgba8, screenshotPath);
                    if (saveRes.isErr()) {
                        screenshotError = saveRes.error();
                    } else {
                        screenshotError.clear();
                    }
                }
                waitKind = WaitKind::None;
                break;
            }
            if (screenshotWaitFrames >= kMaxScreenshotWaitFrames) {
                if (app.m_backend) {
                    app.m_backend->cancelScreenshotCapture();
                }
                screenshotError = "Timed out waiting for viewport backend screenshot capture";
                waitKind = WaitKind::None;
                break;
            }
            if (app.m_backend) {
                app.m_backend->requestScreenshotCapture();
            }
            return;
        }

        case WaitKind::Quit:
            active = false;
            finished = true;
            app.m_running = false;
            return;
        }

        std::string err;
        const script::LuaEngine::CoroutineStepStatus stepStatus =
            lua ? lua->resumeCoroutine(err) : script::LuaEngine::CoroutineStepStatus::Idle;

        switch (stepStatus) {
        case script::LuaEngine::CoroutineStepStatus::Yielded:
            if (waitKind == WaitKind::Quit) {
                active = false;
                finished = true;
                app.m_running = false;
            }
            break;

        case script::LuaEngine::CoroutineStepStatus::Finished:
        case script::LuaEngine::CoroutineStepStatus::Idle:
            active = false;
            finished = true;
            app.m_running = false;
            break;

        case script::LuaEngine::CoroutineStepStatus::Error:
            lastError = err.empty() ? std::string("Unknown Lua runtime error") : std::move(err);
            core::logError("Lua", lastError);
            exitCode = 1;
            active = false;
            finished = true;
            app.m_running = false;
            break;
        }
    }
};

EditorLuaRunner::EditorLuaRunner(EditorApp& app) : m_impl(std::make_unique<Impl>(app)) {}

EditorLuaRunner::~EditorLuaRunner() = default;

core::Result<void> EditorLuaRunner::startFile(const std::filesystem::path& scriptPath) {
    m_impl->active = false;
    m_impl->finished = false;
    m_impl->exitCode = 0;
    m_impl->lastError.clear();
    m_impl->waitKind = WaitKind::None;
    m_impl->settledConsecutiveFrames = 0;

    auto res = m_impl->lua->startCoroutineFile(scriptPath);
    if (res.isErr()) {
        m_impl->lastError = res.error();
        m_impl->exitCode = 1;
        m_impl->finished = true;
        core::logError("Lua", "Failed to start script '" + io::pathToUtf8Safe(scriptPath) +
                                  "': " + res.error());
        return res;
    }

    m_impl->active = true;
    return core::Result<void>::ok();
}

void EditorLuaRunner::tickFrame() {
    if (m_impl) {
        m_impl->tickFrame();
    }
}

bool EditorLuaRunner::isActive() const noexcept {
    return m_impl && m_impl->active;
}

bool EditorLuaRunner::hasFinished() const noexcept {
    return m_impl && m_impl->finished;
}

int EditorLuaRunner::exitCode() const noexcept {
    return m_impl ? m_impl->exitCode : 0;
}

const std::string& EditorLuaRunner::lastError() const noexcept {
    return m_impl->lastError;
}

} // namespace rs::editor
