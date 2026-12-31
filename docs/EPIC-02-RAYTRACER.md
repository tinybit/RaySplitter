# Epic 2 — Basic Multithreaded CPU Ray Tracer

> **Status: Completed & Heavily Extended** (core Epic 2 merged in PR #10; sampling, multi-window UX, SIMD BVH4, lock-free framebuffer, native Metal GPU engine, and live in-viewport IPR landed in PRs #11–#23 and #29; triangle meshes, BLAS, textures, and HDRI extended both engines in Epic 3).
> See [`docs/OPTIMIZATION.md`](OPTIMIZATION.md) for the complete technical breakdown and Apple M5 Max benchmarks covering Binned-SAH `Bvh` & 4-wide NEON/SSE2 `Bvh4`, PBRT-style film-tile splatting, R2/adaptive sampling + 5 reconstruction filters + thin-lens DoF, lock-free `StripedRwGate` framebuffer, fast math, and the native Apple Metal GPU compute engine (`whitted_metal_gpu`, up to `6.47 GRays/s`).

This document is the original implementation blueprint for **Epic 2** of **RaySplitter**. Building directly on Epic 1's modular layered architecture, we introduce the second swappable backend seam (**`rs::render::IRenderEngine`**), implement a fast, deterministic, multithreaded **Whitted / Blinn-Phong CPU ray tracer (`WhittedCpuEngine`)**, add atomic **PNG export (`rs_io`)**, wire a live progressive **Render Output** panel into the editor, and ship a zero-GPU headless CLI renderer (**`raysplitter-cli`**).

---

## 1. Goals & Explicit Non-Goals

### Goals (In Scope for Epic 2)
- **Swappable Rendering Engine Seam (`rs_render_api`):**
  - Clean `IRenderEngine` interface + immutable precompiled `SceneSnapshot` + engine registry (`availableRenderEngines()`, `createRenderEngine()`).
  - Strictly headless: zero `SDL3`, `Dear ImGui`, `OpenGL`, `Metal`, or `Vulkan` dependencies.
- **Multithreaded CPU Whitted Ray Tracer (`rs_render_whitted`):**
  - Dynamic lock-free work-stealing tile pool (`32×32` tiles ordered center-outward so hero objects resolve first).
  - Precomputed per-object `invModelMatrix`, `normalMatrix`, and world-space `Aabb` early-out inside `SceneSnapshot` (zero per-ray matrix inversions!).
  - Exact camera ray generation matching `scene::Camera::screenPointToRay` (WYSIWYG for both Perspective and Orthographic Render Cameras).
  - Deterministic stratified jittered supersampling (anti-aliasing) using per-pixel hash RNG (bit-exact across runs and thread counts).
  - **Blinn-Phong direct illumination** (ambient + diffuse + specular + emission) with point & directional lights and smooth distance attenuation.
  - **Hard shadows** with normal offset bias (`kRayBias`) and colored transmission attenuation through glass objects.
  - **Recursive mirror reflection** and **dielectric glass refraction** (Snell's Law + Schlick Fresnel splitting + Total Internal Reflection) up to `maxDepth`.
  - **Optional sky gradient** + **optional exponential distance fog** (`enableFog`, `fogDensity`, `fogColor`).
  - **Exposure + Narkowicz ACES filmic tone mapping** prior to IEC 61966-2-1 linear-to-sRGB conversion.
  - Prompt cooperative cancellation (`< 5 ms` latency) and leak-free destructor shutdown.
- **Thread-Safe Progressive `Framebuffer` Tile Updates (`rs_scene`):**
  - Data-race-free `writeTile()` and `copyRgba8()` methods (TSan-clean, L1-cache-friendly tile buffer writes, atomic `revision` counter).
- **Atomic PNG Export (`rs_io`):**
  - `saveFramebufferToPng()` backed by vendored single-header `third_party/stb/stb_image_write.h`, streaming via `stbi_write_png_to_func` into `std::ofstream` + atomic `.tmp` rename (100% Windows UTF-8 path safe).
- **Live Progressive `Render Output` Panel (`rs_editor`):**
  - Replaces Epic 1's placeholder modal with a full dockable/floating Render panel (`Render` menu, toolbar button, or `Cmd+R` / `Ctrl+R` / `F9`).
  - Engine dropdown, `Render` / `Cancel`, `Save PNG...` (native SDL3 dialog), Fit / `1:1` / `200%` / scroll-zoom + drag-pan image viewer, live progress bar, elapsed time, rays/sec (`MRays/s`), pixel RGB inspector under cursor, and synced render/fog/tonemapping controls.
- **Headless CLI Renderer (`raysplitter-cli`):**
  - Links ONLY `rs_io` + `rs_render_whitted` (physically proving zero UI/GPU leakage); renders any `.scene.json` (or default starter scene) directly to PNG from the terminal.
- **Headless Catch2 Unit Tests:**
  - `tests/test_whitted_render.cpp` (snapshot compilation, determinism, shadows, mirror reflection, glass refraction/Fresnel, distance fog, orthographic camera, cancellation) and `tests/test_image_io.cpp` (PNG signature, round-trip write/overwrite, error paths).

### Explicit Non-Goals (Deferred to Epics 3–4)
- Triangle meshes, `.obj`/`.gltf` import, texture mapping, and BVH acceleration (Epic 3).
- Monte Carlo path tracing, GGX PBR, area-light soft shadows, HDRI skyboxes, and Metal/Vulkan GPU engines (Epic 4).

---

## 2. Module & CMake Target Additions

```text
rs_core -> rs_scene (adds thread-safe Framebuffer::writeTile / copyRgba8 + extended RenderSettings)
             ├──> rs_io (adds image_io.hpp/.cpp + vendored third_party/stb/stb_image_write.h)
             └──> rs_render_api (IRenderEngine, RenderConfig, RenderProgress, SceneSnapshot)
                    └──> rs_render_whitted (WhittedCpuEngine + registry factory)
                           ├──> raysplitter-cli (headless CLI exe: rs_io + rs_render_whitted)
                           └──> raysplitter (GUI exe: rs_editor + rs_gfx_opengl + rs_render_whitted)
```

- `rs_editor` links **`rs_render_api`** ONLY (never concrete `rs_render_whitted`), keeping the exact same clean Render-Delegate boundary used for `rs_gfx_api` / `rs_gfx_opengl`.

---

## 3. Sub-Agent Wave Plan

- **Wave 0 (Team Lead):** Freeze all Epic 2 headers (`framebuffer.hpp`, `scene.hpp`, `image_io.hpp`, `render_engine.hpp`, `registry.hpp`, `whitted_cpu_engine.hpp`, `file_dialogs.hpp`, `render_panel.hpp`, `editor_app.hpp`) and update `CMakeLists.txt`.
- **Wave 1 (3 Parallel Sub-Agents — Disjoint Ownership):**
  - **Sub-Agent A (`rs_scene` Framebuffer/Settings + `rs_render_api` + `rs_render_whitted` + `tests/test_whitted_render.cpp`):** Thread-safe tile framebuffer, `SceneSnapshot` compilation + AABB early-out, full multithreaded `WhittedCpuEngine`, engine registry, and comprehensive ray-tracing unit tests.
  - **Sub-Agent B (`rs_io` PNG + JSON schema updates + `raysplitter-cli` + `tests/test_image_io.cpp`):** `image_io.cpp` (atomic UTF-8 PNG writer), optional new `RenderSettings` JSON fields (backward-compatible defaults!), headless CLI executable, and PNG/JSON tests.
  - **Sub-Agent C (`rs_editor` Render Panel + FileDialogs PNG + `EditorApp` + `InspectorPanel` + `src/app/main.cpp`):** Live progressive `RenderPanel` (zoom/pan, pixel inspector, controls, progress/MRays telemetry), `FileDialogs::requestSavePng`, replacing the Epic 1 stub modal, and wiring `rs_render_whitted` at the app boundary.
- **Wave 2 (Team Lead):** Integrate, `clang-format`, compile `macos-debug` + `macos-release` with zero warnings, run all `Catch2` tests, render the default scene via `raysplitter-cli` and inspect the PNG visually.
- **Wave 3 (Read-Only Auditor Sub-Agent + Team Lead Fixes):** Deep audit for threading/TSan races, ray-tracing math edge cases (TIR, shadow acne, self-intersection, negative scale), Windows/Linux portability, and UI lifecycle safety; fix all findings and rebuild local `RaySplitter.app`.
- **Wave 4 (Fast Local-First Hand-Off + Async CI):** Deliver local `RaySplitter.app` + rendered preview immediately to Rim while PR CI runs asynchronously across macOS, Linux, and Windows.
