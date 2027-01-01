#pragma once

#include "core/result.hpp"
#include "scene/scene.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

struct lua_State;

namespace rs::script {

/// Clean headless Lua 5.4 scripting engine (`rs.scene`, `rs.camera`, `rs.render`, `rs.image`,
/// `rs.log`) with optional host-registered extension modules (e.g., `rs.ui` registered strictly
/// inside `rs_editor`) and native coroutine stepping for non-blocking GUI automation.
class LuaEngine {
public:
    using ExternalModuleFn = std::function<void(lua_State* L)>;
    using SceneMutatedFn = std::function<void()>;
    using SceneReplacedFn = std::function<void(const std::optional<std::filesystem::path>& path)>;

    /// Constructs a LuaEngine operating on `scene` (must outlive `LuaEngine`).
    explicit LuaEngine(scene::Scene& scene);
    ~LuaEngine();

    LuaEngine(const LuaEngine&) = delete;
    LuaEngine& operator=(const LuaEngine&) = delete;

    /// Registers an additional sub-table onto the global `rs` namespace (e.g. `rs.ui`).
    void registerExtension(ExternalModuleFn registrar);

    /// Registers optional host callbacks fired whenever Lua mutates or replaces `scene`.
    void setSceneCallbacks(SceneMutatedFn onMutated, SceneReplacedFn onReplaced);

    /// Synchronously executes a Lua file or code snippet to completion (for CLI & headless tests).
    [[nodiscard]] core::Result<void> runFile(const std::filesystem::path& path);
    [[nodiscard]] core::Result<void> runString(std::string_view code,
                                               std::string_view chunkName = "=(eval)");

    /// Loads a Lua file into a dedicated coroutine thread for frame-by-frame GUI execution
    /// (scripts may call `coroutine.yield` / `rs.ui.waitFrames()` without blocking SDL/Metal).
    [[nodiscard]] core::Result<void> startCoroutineFile(const std::filesystem::path& path);

    enum class CoroutineStepStatus {
        Idle,
        Yielded,
        Finished,
        Error,
    };

    /// Resumes an active coroutine by one tick. On `Error`, fills `outError`.
    [[nodiscard]] CoroutineStepStatus resumeCoroutine(std::string& outError);

    [[nodiscard]] bool isCoroutineActive() const noexcept;
    [[nodiscard]] lua_State* activeCoroutine() noexcept;
    [[nodiscard]] lua_State* rawState() noexcept;
    [[nodiscard]] scene::Scene& scene() noexcept { return m_scene; }

private:
    struct Impl;
    scene::Scene& m_scene;
    std::unique_ptr<Impl> m_impl;
};

} // namespace rs::script
