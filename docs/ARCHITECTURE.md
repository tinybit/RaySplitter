# RaySplitter — System Architecture & Roadmap

**RaySplitter** is a cross-platform (macOS, Windows, and Linux) C++20 3D scene editor and ray-tracing studio built on a modular layered architecture with decoupled authoring scenes and pluggable viewport and ray-tracing backends (following the modern Scene / Render-Delegate separation pattern used by USD Hydra and Blender's `RenderEngine`).

## 1. Core Architectural Principle

Every major subsystem lives behind an explicit C++ interface and is built as a separate **CMake static library target**. Dependency direction is strictly top-down and enforced at compile/link time:

- Lower layers (`core`, `scene`, `io`, `gfx_common`, CPU `render_*`) have **zero dependency** on `SDL3`, `Dear ImGui`, `OpenGL`, `Metal`, or `Vulkan`.
- Higher layers never reach past an interface into a concrete graphics or rendering backend.
- Any headless tool (unit tests, batch CLI renderer, regression image diffing) can link `core + scene + io + gfx_common + render_*` without ever initializing a window or GPU context.

```text
+------------------------------------------------------------------------+
|  6. app & editor   (UI panels, 4-viewport orchestration, native        |
|                     TransformGizmo, multi-window Render Output/UX)     |
+-----------------------------------+------------------------------------+
                                    |
          +-------------------------+-------------------------+
          v                                                   v
+----------------------------------+    +------------------------------------+
| 4a. gfx  (Viewport Backends)     |    | 4b. render  (Ray Tracers)          |
|  - rs_gfx_common (ViewportDrawList)   |  - rs_render_api (IRenderEngine)   |
|  - rs_gfx_api (IViewportBackend) |    |  - whitted_cpu / whitted_metal_gpu |
|  - rs_gfx_metal  (macOS default) |    |  - pathtracer_cpu                  |
|  - rs_gfx_opengl (Win/Linux/Mac) |    |  - pathtracer_metal_gpu (HW RT)    |
|  - rs_gfx_vulkan (planned)       |    |  - render_vulkan_gpu (planned)     |
+----------------+-----------------+    +-----------------+------------------+
                 |                                        |
                 +-------------------+--------------------+
                                     v
+------------------------------------------------------------------------+
|  3. io   (.raysplitter ZIP+GLB archives, .glb export, .scene.json,     |
|           PNG/HDR image I/O, OBJ & glTF importers, RecentFiles)        |
+-----------------------------------+------------------------------------+
                                    v
+------------------------------------------------------------------------+
|  2. scene  (Scene graph, Primitives, Meshes, Materials, Lights,        |
|             Camera, Lock-Free Framebuffer + SVGF G-Buffer Denoiser,    |
|             Bvh & SIMD Bvh4, BLAS Picking, UndoStack)                  |
+-----------------------------------+------------------------------------+
                                    v
+------------------------------------------------------------------------+
|  1. core  (Math, Ray, AABB, 4-wide SIMD, Transform, IDs, Logging)      |
+------------------------------------------------------------------------+
```

---

## 2. The Two Swappable Backend Seams

RaySplitter separates **interactive viewport display** from **offline/progressive ray tracing** so each can evolve independently:

### Seam A — Interactive Viewport Backend (`rs::gfx::IViewportBackend`)
Owns window-context creation flags, GPU device/context lifecycle, Dear ImGui backend integration, offscreen 3D rendering for the 4 editor viewports, and presenting CPU-rendered pixel buffers as GPU textures.

- **Epic 1:** `gfx_opengl` — OpenGL 4.1 Core (macOS, Windows, and Linux). One GLSL 410 shader set, zero shader cross-compilation pipeline, fast iteration.
- **Epic 5B (`ViewportDrawList` + Native `gfx_metal`):**
  - Extracted backend-agnostic CPU viewport preparation (`ViewportDrawList`, canonical unit primitive geometry, area-weighted RGBA8 box downsampling) into headless `rs_gfx_common` and shared Dear ImGui studio setup into `rs_gfx_api` so concrete GPU backends duplicate zero editor logic.
  - `gfx_metal` *(macOS, default)* — Native Apple Metal interactive viewport (`CAMetalLayer`, embedded MSL shaders with GPU vertex-pulled thick selection cages, `imgui_impl_metal.mm` multi-viewport support, triple-buffered frame arenas, `[0, 1]` Metal depth projection).
- **Future:** `gfx_vulkan` — Native Vulkan backend for Windows and Linux.
- **Selection:** Pluggable factory (`rs_gfx_factory`) selected via CLI (`--gfx=metal|opengl|vulkan`; defaults to `metal` on macOS and `opengl` on Linux/Windows).

### Seam B — Ray-Tracing Engine (`rs::render::IRenderEngine`)
Consumes an immutable `SceneSnapshot` + `RenderConfig` and writes progressively into a `Framebuffer` (linear float RGB accumulation + tonemapped sRGB RGBA8 display buffer) with atomic progress reporting and cancellation.

- **Epic 2 (Shipped + Optimized):**
  - `whitted_cpu` — Multithreaded CPU Whitted/Blinn-Phong ray tracer with Binned-SAH 4-wide SIMD `Bvh4` (ARM64 NEON / x86-64 SSE2), PBRT-style film-tile splatting, R2/Stratified/UniformGrid/Random AA, 5 reconstruction filters, 2-pass adaptive sampling + heatmap, thin-lens DoF, hard & colored transmissive shadows, mirror reflections, dielectric refraction/TIR, sky LUT, distance fog, and ACES tone mapping.
  - `whitted_metal_gpu` *(macOS)* — Native Apple Metal compute engine behind `IRenderEngine` with full Whitted feature parity, unified shared-memory strip dispatch, and SIMD-group counter reduction (see `docs/OPTIMIZATION.md`).
- **Epic 4 & Epic 6A (Path Tracer v1 & v2 — Shipped):**
  - `pathtracer_cpu` — Cross-platform multithreaded Monte Carlo PBR path tracer (Heitz VNDF anisotropic GGX, clearcoat, smooth/rough dielectric glass + Beer-Lambert volume, Area/soft lights, 2D-CDF HDRI importance sampling + Power-Heuristic MIS, Russian Roulette, progressive accumulation, first-hit G-Buffer Albedo/Normal/Variance AOVs + SVGF joint-bilateral À-Trous denoising).
  - `pathtracer_metal_gpu` *(macOS)* — Native Apple Metal compute path tracer with full CPU feature parity, **Apple Silicon Hardware Ray Tracing (`MTLAccelerationStructure` + cached per-mesh BLASes + `metal::raytracing::intersector`, up to `2.11 GRays/s` on M5 Max)**, and first-hit G-Buffer AOVs + SVGF variance-guided denoising.
- **Future:** `render_vulkan_gpu` (Vulkan compute / `VK_KHR_ray_tracing_pipeline`) for Linux/Windows GPU path tracing.
- **Selection:** Runtime registry selectable in `Render Settings`, `Render Output`, the viewport **Live Preview** settings popover, and CLI (`--engine=whitted_cpu|whitted_metal_gpu|pathtracer_cpu|pathtracer_metal_gpu`).

---

## 3. Global Mathematical & Coordinate Invariants

Locking these conventions from Day 1 prevents mismatches between the 4 editor viewports, imported glTF scenes, and every ray-tracing backend:

1. **World Coordinate System:** Right-handed **Y-up** (`+X` right, `+Y` up, `-Z` forward for a default camera looking along `-Z`). Matches glTF 2.0, OpenGL, `glm`, and standard ray-tracing literature.
2. **Units:** 1.0 world unit = 1 meter (logical convention; grid spacing defaults to 1.0 unit major / 0.25 minor).
3. **Transform & Unit-Space Primitive Invariant:**
   - Every scene object stores `position` (`vec3`), `rotationDeg` (`vec3`, XYZ intrinsic/YXZ documented consistently via helper), and `scale` (`vec3`, clamped to `|s| >= 1e-4f` to guarantee invertibility), from which `modelMatrix`, `invModelMatrix`, and `normalMatrix = transpose(inverse(mat3(modelMatrix)))` are derived.
   - All analytic primitives have fixed canonical **unit local geometry** centered at the origin:
     - **Sphere:** radius `0.5` (diameter `1.0`)
     - **Box:** `[-0.5, +0.5]^3` (side length `1.0`)
     - **Cylinder:** radius `0.5`, height `1.0` along Y (`y ∈ [-0.5, +0.5]`, capped top/bottom)
     - **Cone:** base radius `0.5` at `y = -0.5`, apex at `y = +0.5` (capped base)
     - **Plane:** bounded finite quad `[-0.5, +0.5]` on XZ (`y = 0`, normal `+Y`) — or flagged infinite plane in ray tracing with finite visual grid extent in viewports.
   - **Why this matters:** Both GPU preview meshes and CPU ray intersections share the exact same canonical unit definitions. In the ray tracer (and editor ray-picking!), transforming a world ray by `invModelMatrix` into local unit space means *any* non-uniform scale, tilt, or rotation produces identical geometry across all 4 viewports and the ray-traced image.
4. **API-Agnostic Camera & Clip-Space Isolation:**
   - `rs::scene::Camera` stores only geometric parameters (position, target/yaw/pitch, vertical FOV or orthographic half-height, near, far, aspect).
   - Each `IViewportBackend` constructs its own GPU projection matrix for its native depth convention (`[-1, 1]` for OpenGL; `[0, 1]` for Metal/Vulkan) and returns UV bounds `(uv0, uv1)` alongside every `ImTextureID` so OpenGL's bottom-left origin vs Metal/Vulkan's top-left origin never leaks into `editor/`.
5. **Color Space:**
   - Scene colors and ray-tracing accumulation operate in **linear RGB** (`float3`).
   - Conversion to sRGB `RGBA8` happens once at the `Framebuffer` display/export boundary.

---

## 4. Multi-Epic Roadmap

| Epic | Scope | Status & Primary Deliverable |
| --- | --- | --- |
| **Epic 1** | Foundations, modular layered architecture, 4-View Scene Editor, Scene Persistence | **Completed** — Interactive quad-view macOS/Windows/Linux editor, unified native `TransformGizmo`, Maya-style selection cages, native macOS menu (`docs/EPIC-01-EDITOR.md`) |
| **Epic 2** | Ray Tracers (`IRenderEngine`), SIMD `Bvh4`, & Metal GPU Compute | **Completed** — `Whitted (CPU)` + `Whitted (Metal GPU)`, SAH `Bvh`/`Bvh4`, PBRT film-tile splatting, R2/Adaptive/DoF/5 filters, standalone Render windows, PNG export, `raysplitter-cli` (`docs/EPIC-02-RAYTRACER.md`, `docs/OPTIMIZATION.md`) |
| **Epic 3** | External Scene & Asset Loading + Two-Level Mesh BLAS | **Completed** (PR #33) — Shared `TriangleMesh` (SAH BLAS + 4-wide SIMD BLAS4 + 4-wide SIMD Möller–Trumbore `Tri4Block`), `.obj`/`.mtl` (`tinyobjloader`) & `.gltf`/`.glb` (`cgltf`), 2D textures, normal maps & `.hdr` HDRI (`stb_image`), OpenGL GPU caches, full CPU + Metal GPU parity (`docs/EPIC-03-MESHES-AND-ASSETS.md`) |
| **Epic 4** | Monte Carlo PBR Path Tracer (CPU + Apple Metal GPU) | **Completed** — `PathTracerCpuEngine` & `PathTracerMetalEngine` behind `IRenderEngine`: Heitz VNDF anisotropic GGX (`KHR_materials_anisotropy`), clearcoat (`KHR_materials_clearcoat`), dielectric glass/volume (`KHR_materials_transmission`/`ior`/`volume`), NEE + Power-Heuristic MIS, diffuse/glossy GI, Area Lights + soft Point/Sun emitters, 2D-CDF HDRI importance sampling, Russian Roulette, progressive accumulation, edge-preserving denoiser (`docs/EPIC-04-PATH-TRACER.md`) |
| **Epic 5A** | Self-Contained `.raysplitter` Archive Format & `.glb` Export | **Completed** — Native `.raysplitter` ZIP container (`scene.glb` + `environment.hdr` + `studio.json` via vendored MIT `miniz`), standards-compliant glTF 2.0 `.glb` export (`KHR_materials_*` + `KHR_lights_punctual`), zero-reencode 4K texture caching, drag-and-drop (`SDL_EVENT_DROP_FILE`), macOS `Info.plist` document association (`docs/EPIC-05-RAYSPLITTER-ARCHIVE.md`) |
| **Epic 5B** | `ViewportDrawList` & Native macOS Metal Viewport (`gfx_metal`) | **Completed** — Headless `rs_gfx_common` (`ViewportDrawList`, unit primitive geometry, RGBA8 downsampling), shared `imgui_setup`, refactored thin `rs_gfx_opengl`, native macOS `rs_gfx_metal` (`CAMetalLayer`, MSL shaders, instanced vertex-pulled thick cages, `imgui_impl_metal` multi-viewport, default on macOS via `--gfx=metal\|opengl`) (`docs/EPIC-05B-METAL-VIEWPORT.md`) |
| **Epic 6A** | Path Tracer v2: G-Buffer Albedo/Normal Denoiser & Apple Silicon Hardware RT | **Completed** — First-hit Albedo, World-Normal & Per-Pixel Variance (`Var(Y)/N`) AOVs in `Framebuffer` + SVGF Joint-Bilateral À-Trous denoiser (CPU & Metal parity, zero high-SPP blur), plus Apple Silicon Hardware Ray Tracing (`MTLAccelerationStructure` + cached mesh BLASes + `metal::raytracing::intersector`, up to **`2.11 GRays/s`** raw / **`1.68 GRays/s`** @ 256 SPP + SVGF denoise on 27k-tri 4K glTF camera on M5 Max) (`docs/EPIC-06A-PATHTRACER-V2.md`) |
| **Epic 6B** | Look-Dev Studio & Native Vulkan Viewport | **Next** — Physical Nishita sun/sky, studio material presets, Denoise A/B wipe & `.hdr` export, native `gfx_vulkan` (Windows/Linux) |

---

## 5. Repository Layout

```text
RaySplitter/
├── CMakeLists.txt
├── CMakePresets.json              # macOS (Clang), Windows (MSVC), Linux (GCC/Clang) presets
├── LICENSE                        # MIT
├── .github/workflows/ci.yml       # macOS + Windows + Linux build & Catch2 tests
├── docs/
│   ├── ARCHITECTURE.md            # System architecture & multi-epic roadmap
│   ├── ENGINEERING-STANDARDS.md   # C++20, RAII, commenting, testing, and workflow rules
│   ├── OPTIMIZATION.md            # CPU SIMD/BVH4, lock-free framebuffer, and Metal GPU optimization guide
│   ├── EPIC-01-EDITOR.md          # Epic 1 implementation blueprint
│   ├── EPIC-02-RAYTRACER.md       # Epic 2 implementation blueprint
│   ├── EPIC-03-MESHES-AND-ASSETS.md # Epic 3 triangle meshes, BLAS, OBJ/glTF, textures & HDRI
│   ├── EPIC-04-PATH-TRACER.md     # Epic 4 Monte Carlo PBR Path Tracer (CPU + Metal GPU)
│   ├── EPIC-05-RAYSPLITTER-ARCHIVE.md # Epic 5A .raysplitter ZIP+GLB archive & .glb export
│   ├── EPIC-05B-METAL-VIEWPORT.md # Epic 5B ViewportDrawList & native macOS Metal viewport
│   └── EPIC-06A-PATHTRACER-V2.md  # Epic 6A G-Buffer denoiser & Apple Silicon Hardware RT
├── third_party/
│   ├── glad/                      # Pre-generated OpenGL 4.1 Core C loader (no Python at build time)
│   ├── stb/                       # Single-header stb_image.h & stb_image_write.h
│   ├── tinyobjloader/             # Single-header Wavefront .obj/.mtl parser
│   ├── cgltf/                     # Single-header glTF 2.0 .gltf/.glb parser
│   └── miniz/                     # Vendored MIT ZIP compression library (v3.0.2)
├── src/
│   ├── core/                      # Target: rs_core
│   ├── scene/                     # Target: rs_scene
│   ├── io/                        # Target: rs_io
│   ├── render/                    # Targets: rs_render_api, rs_render_whitted (Whitted + Path Tracer, CPU & Metal GPU)
│   ├── gfx/                       # Targets: rs_gfx_common, rs_gfx_api, rs_gfx_opengl, rs_gfx_metal (macOS), rs_gfx_factory, (future: rs_gfx_vulkan)
│   ├── editor/                    # Target: rs_editor
│   ├── cli/                       # Target: raysplitter-cli (headless CLI renderer & benchmarker)
│   └── app/                       # Target: raysplitter (GUI executable / macOS .app bundle)
└── tests/                         # Target: rs_tests (108 Catch2 headless unit test cases)
```
