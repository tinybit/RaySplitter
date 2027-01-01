# RaySplitter — Agent Operating Guide

Read `docs/ARCHITECTURE.md` and `docs/ENGINEERING-STANDARDS.md` before making architectural or code changes.

## Role & Execution Model
- Act as **Team Lead**: own CMake layout, frozen public `.hpp` contracts, code review, integration, and merging.
- Parallelize non-trivial work across **sub-agents** with strictly disjoint file/module ownership (using git worktrees and feature branches for multi-module waves).

## Fast Local-First Dev Loop (Do Not Block on Remote CI)
1. Implement changes, format with `clang-format`, build locally (`macos-debug` / `macos-release`), and run `ctest --output-on-failure`.
2. **Hand the user the runnable macOS bundle (`open build/macos-release/RaySplitter.app`) immediately** once local build + tests pass—never sit waiting 3+ minutes on GitHub Actions before delivering the local binary.
3. Push the feature branch, open a GitHub PR, and let cross-platform CI (`macOS`, `Linux`, `Windows`) run **asynchronously in the background** (use `subscribe_github_ci` where available). Fix any Linux/Windows CI issues if they arise, and squash-merge into `main` autonomously once verified.

## Key Engineering Rules
- **C++20 strictly**, zero warnings under `-Wall -Wextra -Wpedantic` (Clang/GCC) and `/W4` (MSVC).
- **Naming:** `snake_case` files, `PascalCase` types, `camelCase` functions/vars, `m_` prefix on private class members, `kPascalCase` constants, 100-column `.clang-format`.
- **Boundaries:** `rs_core`, `rs_scene`, `rs_io`, and `rs_gfx_common` must never depend on SDL3, ImGui, OpenGL, Metal, or Vulkan. OpenGL/`glad` stays strictly inside `src/gfx/backends/opengl/`, and Metal/ObjC++ stays strictly inside `src/gfx/backends/metal/`, `src/render/engines/*_metal/`, and macOS `.mm` platform files (zero ObjC leaks in `.hpp`).
- **Safety:** Move-only RAII wrappers for GPU/OS handles, `rs::core::Result<T>` at fallible boundaries (no escaping exceptions), and headless `Catch2` tests for core math, scene, and I/O logic.
