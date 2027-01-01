# RaySplitter — Engineering Standards & Team Workflow

This document defines the C++20 coding standards, graphics-stack rules, testing requirements, and Team Lead / sub-agent workflow for **RaySplitter**. Every contributor and sub-agent must follow these rules before writing code.

---

## 1. Team Lead & Sub-Agent Execution Model

RaySplitter is built using a **Team Lead (orchestrator) + specialized sub-agents** workflow with a **fast local-first inner loop** and **asynchronous CI**:

1. **Wave 0 — Contracts & Skeleton (Team Lead):**
   - Owns `CMakeLists.txt`, `CMakePresets.json`, `.clang-format`, shared public `.hpp` interfaces, and cross-target wiring.
   - Commits foundation/contracts to `main` so feature branches/worktrees branch off clean, compiling interfaces.
2. **Wave 1 — Parallel Implementation (Sub-Agents in Disjoint Worktrees / Branches):**
   - Each sub-agent receives a bounded task spec, frozen public headers, and **strictly disjoint ownership** (in its own git worktree & feature branch when working against `main`).
   - Sub-agents do **not** invent conflicting public APIs or edit files outside their assigned ownership without Team Lead approval.
3. **Wave 2 — Fast Local macOS Build, Verification & Hand-Off (Team Lead — Never Block on Remote CI):**
   - Reviews every diff line-by-line for readability, RAII safety, mathematical correctness, and style conformance; runs `clang-format`.
   - Builds `macos-debug` / `macos-release` locally with zero warnings, runs the full `Catch2` (`ctest`) suite, and verifies the macOS `RaySplitter.app` launches cleanly.
   - **Hands the freshly compiled local `RaySplitter.app` to the user immediately** so hands-on testing starts within seconds—never block the user waiting for remote GitHub Actions runners before handing over the local binary.
4. **Wave 3 — Async PR, Background CI & Autonomous Merge (Team Lead):**
   - Pushes the feature branch and opens a GitHub PR right away, monitoring/subscribing to GitHub Actions CI (`macOS`, `Linux`, `Windows`) **asynchronously in the background** while the user tests locally.
   - If Linux or Windows CI flags a portability issue, fixes it on the branch immediately.
   - Once CI is green and any user feedback is addressed, squash-merges into `main` autonomously and fast-forwards local `main`.

---

## 2. Modern C++20 Standards

- **Standard:** Strict C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`).
- **Naming & Formatting:**
  - Files: `snake_case.hpp` / `snake_case.cpp`
  - Namespaces: lowercase nested (`rs::core`, `rs::scene`, `rs::io`, `rs::gfx`, `rs::editor`)
  - Types (`class`, `struct`, `enum class`): `PascalCase`
  - Functions, methods, local variables, struct fields: `camelCase`
  - Private class members: `m_` prefix (`m_camelCase`, e.g., `m_objects`, `m_window`)
  - Compile-time constants: `kPascalCase` (e.g., `kMinScale`, `kMaxUndoDepth`)
  - Formatting: enforced by root `.clang-format` (4-space indent, 100-column limit, `PointerAlignment: Left`).
- **Memory & Resource Safety (Strict RAII):**
  - **Zero** raw owning `new`/`delete` or manual `glDelete*`/`SDL_Destroy*` scattered across functions.
  - Every OpenGL object (`VAO`, `VBO`, `EBO`, `FBO`, `RBO`, `Texture`, `ShaderProgram`) and SDL object (`SDL_Window`, `SDL_GLContext`) is wrapped in a small, move-only RAII type (copy deleted, move constructor and self-safe move assignment implemented).
  - Prefer stack allocation and value semantics (`std::vector`, `std::array`, `std::unique_ptr`).
- **Type Safety & Modern Idioms:**
  - Strongly typed ID wrappers (`ObjectId`, `MaterialId`, `LightId`, `MeshId`, `TextureId`) — never pass raw `uint64_t` where a typed ID belongs.
  - Use `enum class`, `std::span<const T>`, `std::string_view`, `std::optional<T>`, `std::filesystem::path`, and `<numbers>` (`std::numbers::pi_v<float>` — never POSIX `M_PI`).
  - Mark pure math, intersection, and error-returning functions `[[nodiscard]]`.
  - Never put `using namespace` in header files.
- **Error Handling:**
  - Fallible operations (file I/O, JSON parsing, shader compile/link, SDL/GPU init) return `rs::core::Result<T>` (value or descriptive `std::string` error).
  - Never silently swallow errors or throw exceptions across subsystem boundaries.
- **Warnings as Hygiene:**
  - RaySplitter targets compile clean under `-Wall -Wextra -Wpedantic` (Clang/GCC) and `/W4 /permissive-` (MSVC).
  - Third-party include paths are marked `SYSTEM` in CMake so external warnings never mask ours.

---

## 3. Architectural & Stack-Specific Hygiene

- **Compiler-Enforced Module Boundaries:**
  - `rs_core`, `rs_scene`, `rs_io`, and `rs_gfx_common` must **never** include SDL, ImGui, OpenGL, Metal, or Vulkan headers.
  - OpenGL / `glad` headers live **exclusively** inside `src/gfx/backends/opengl/`.
  - Apple Metal / Cocoa Objective-C++ headers live **exclusively** inside `src/gfx/backends/metal/`, `src/render/engines/*_metal/`, `src/gfx/backends/opengl/macos_gl_resize.mm`, and `src/editor/platform/macos_menu.mm` — never leaked into public `.hpp` headers.
  - `SDL3` headers live **exclusively** inside `src/gfx/` (excluding `rs_gfx_common`), `src/editor/`, and `src/app/`.
- **HiDPI / Retina Discipline:**
  - Always distinguish `logicalWidth`/`logicalHeight` (UI points) from `pixelWidth`/`pixelHeight` (physical framebuffer pixels) in variable names and function signatures.
- **OpenGL State Discipline (`rs_gfx_opengl`):**
  - Every `renderViewport()` call explicitly sets its FBO, viewport rect, depth test, face culling, and polygon mode — never rely on leftover state from Dear ImGui or a previous viewport.
  - Use a debug-only `RS_GL_CHECK` helper during shader/FBO/draw setup.
- **Numerical Safety:**
  - Clamp scale component magnitudes via `Transform::safeScale()` (`>= 1e-4f`) before matrix inversion so singular transforms never inject `NaN`/`Inf`.
  - Always transform surface normals with `normalMatrix = transpose(inverse(mat3(model)))`.
  - Use `std::filesystem::path` for all file paths (never manual `"/"` concatenation) and `std::ios::binary` for binary I/O.

---

## 4. Readability & Commenting Guidelines

- **Keep functions small and focused** (~20–60 lines where natural). Split UI panels, mesh generators, shader setup, and gizmo helpers into cohesive files instead of god-classes.
- **Comment *why*, not *what*:**
  - Skip trivial comments that restate syntax.
  - Document public interfaces and data invariants with concise header comments.
  - Explain coordinate/API subtleties (e.g., OpenGL FBO UV Y-flip `(0,1) → (1,0)` for ImGui, Top ortho camera `up = (0, 0, -1)` to avoid `-Y` collinearity, SDL3 async dialog thread marshaling).
  - Include concise mathematical notes for analytic ray-primitive intersections (slab bounds, cylinder cap clamping, cone double-nappe rejection).

---

## 5. Testing & Verification Requirements

Every milestone must pass **all** applicable gates before closing:

1. **Headless Unit Tests (`rs_tests` via Catch2 / `ctest` — 108 test cases):**
   - `rs_core`: `Transform` composition/decomposition round-trips, `safeScale()` zero-guard, `normalMatrix` orthogonality under non-uniform scale, `Aabb` bounds, 4-wide SIMD `intersect4Aabbs` / `intersect4Triangles`.
   - `rs_scene`: Perspective & Orthographic `Camera::screenPointToRay` and `projectionMatrixZO`; all 5 analytic primitives + `TriangleMesh` BLAS4/`Tri4Block`; `Bvh` & `Bvh4` vs brute-force oracle; `pickScene` & `pickObjectsInScreenRect`; `Framebuffer` lock-free writes, dirty rects, G-Buffer AOVs & SVGF variance-guided denoiser; `UndoStack`.
   - `rs_io`: `.scene.json` round-trip, `.raysplitter` ZIP+GLB archive round-trip (surviving source deletion), `cgltf_validate` checks on exported `.glb`, `.obj`/`.mtl` + `.gltf`/`.glb` import, PNG export, and `RecentFiles`.
   - `rs_gfx_common`: `generateUnitPrimitiveMesh`, `computeClampedTextureSize`, `downsampleRgba8Area`, and `buildViewportDrawList` (zero SDL/ImGui/GPU dependency).
   - `rs_render_*`: `WhittedCpuEngine`, `WhittedMetalEngine`, `PathTracerCpuEngine`, and `PathTracerMetalEngine` (including Hardware RT instanced meshes + G-Buffer AOV parity vs CPU oracle).
2. **Clean Build Gate:** Zero warnings in all `rs_*` targets; clean headless build of `rs_core + rs_scene + rs_io + rs_gfx_common + rs_tests`.
3. **Interactive Verification:** Launch `RaySplitter.app` on macOS and confirm crisp Retina rendering on both native Apple Metal (`--gfx=metal`) and OpenGL (`--gfx=opengl`), zero runtime/Metal-validation errors, smooth 4-viewport navigation, accurate picking, gizmo manipulation, Live Preview, and `.raysplitter` save/load round-trip.
4. **Cross-Platform CI:** GitHub Actions green on `macos-latest`, `windows-latest`, and `ubuntu-latest` (Debug + Release LTO).
