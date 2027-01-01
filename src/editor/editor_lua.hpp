#pragma once

#include "core/result.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace rs::editor {

class EditorApp;

/// Coroutine-driven Lua GUI automation controller (`RaySplitter.app --lua <script.lua>`).
/// Registers the `rs.ui` sub-table cleanly on top of headless `rs::script::LuaEngine` and steps
/// the coroutine once per frame without ever blocking SDL3/Metal/OpenGL event pumping.
class EditorLuaRunner {
public:
    explicit EditorLuaRunner(EditorApp& app);
    ~EditorLuaRunner();

    EditorLuaRunner(const EditorLuaRunner&) = delete;
    EditorLuaRunner& operator=(const EditorLuaRunner&) = delete;

    [[nodiscard]] core::Result<void> startFile(const std::filesystem::path& scriptPath);

    /// Advances the Lua coroutine for the current frame (called once per frame in `EditorApp`).
    void tickFrame();

    [[nodiscard]] bool isActive() const noexcept;
    [[nodiscard]] bool hasFinished() const noexcept;
    [[nodiscard]] int exitCode() const noexcept;
    [[nodiscard]] const std::string& lastError() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace rs::editor
