# RaySplitter — System Architecture & Roadmap

**RaySplitter** is a cross-platform (macOS, Windows, and Linux) C++20 3D scene editor and ray-tracing studio built on a modular layered architecture with decoupled authoring scenes and pluggable viewport and ray-tracing backends (following the modern Scene / Render-Delegate separation pattern used by USD Hydra and Blender's `RenderEngine`).

## 1. Core Architectural Principle

Every major subsystem lives behind an explicit C++ interface and is built as a separate **CMake static library target**. Dependency direction is strictly top-down and enforced at compile/link time:

- Lower layers (`core`, `scene`, `io`, CPU `render_*`) have **zero dependency** on `SDL3`, `Dear ImGui`, `OpenGL`, `Metal`, or `Vulkan`.
- Higher layers never reach past an interface into a concrete graphics or rendering backend.
- Any headless tool (unit tests, batch CLI renderer, regression image diffing) can link `core + scene + io + render_*` without ever initializing a window or GPU context.

```text
+------------------------------------------------------------------------+
|  6. app & editor   (UI panels, 4-viewport orchestration, gizmos, UX)   |
+-----------------------------------+------------------------------------+
                                    |
          +-------------------------+-------------------------+
          v                                                   v
+-----------------------------+               +------------------------------+
| 4a. gfx  (Viewport Backend) |               | 4b. render  (Ray Tracers)    |
|  - gfx_api (IViewportBackend)               |  - render_api (IRenderEngine)|
|  - gfx_opengl   (Epic 1)    |               |  - render_whitted  (Epic 2)  |
|  - gfx_metal    (Epic 4+)   |               |  - render_pathtrace (Epic 4) |
|  - gfx_vulkan   (Epic 4+)   |               |  - render_metal_gpu (Future) |
+--------------+--------------+               +---------------+--------------+
               |                                              |
               +----------------------+-----------------------+
                                      v
+------------------------------------------------------------------------+
|  3. io   (Native .scene.json, PNG/HDR image I/O, OBJ & glTF importers) |
+-----------------------------------+------------------------------------+
                                    v
+------------------------------------------------------------------------+
|  2. scene  (Scene graph, Primitives, Meshes, Materials, Lights,        |
|             Camera, Framebuffer, BVH, CPU ray-scene intersection)      |
+-----------------------------------+------------------------------------+
                                    v
+------------------------------------------------------------------------+
|  1. core  (Math, Ray, AABB, Transform, typed IDs, ThreadPool, Logging) |
+------------------------------------------------------------------------+
```

---

## 2. The Two Swappable Backend Seams

RaySplitter separates **interactive viewport display** from **offline/progressive ray tracing** so each can evolve independently:

### Seam A — Interactive Viewport Backend (`rs::gfx::IViewportBackend`)
Owns window-context creation flags, GPU device/context lifecycle, Dear ImGui backend integration, offscreen 3D rendering for the 4 editor viewports, and presenting CPU-rendered pixel buffers as GPU textures.

- **Epic 1:** `gfx_opengl` — OpenGL 4.1 Core (macOS, Windows, and Linux). One GLSL 410 shader set, zero shader cross-compilation pipeline, fast iteration.
- **Planned Multi-Backend Refinement (`ViewportDrawList` in `rs_gfx_api`):** Before implementing a second interactive GPU backend (`gfx_metal` or `gfx_vulkan`), extract CPU-side viewport scene preparation (adaptive grid lines, light gizmo lines, camera frustum lines, visible mesh draw items, and active preview lights) into a backend-agnostic `ViewportDrawList` builder inside `rs_gfx_api`. Each concrete GPU backend then duplicates zero editor logic and remains a thin, idiomatic native hardware executor.
- **Future (Epic 4+):**
  - `gfx_metal` — Native macOS Metal (`metal-cpp` + thin Objective-C++ glue for `CAMetalLayer` & `imgui_impl_metal.mm`) for direct Apple Silicon pipeline access.
  - `gfx_vulkan` — Native Vulkan backend for Windows and Linux.
- **Selection:** Pluggable factory selected via CLI/config (`--gfx=opengl|metal|vulkan`).

### Seam B — Ray-Tracing Engine (`rs::render::IRenderEngine`)
Consumes an immutable `SceneSnapshot` + `RenderConfig` and writes progressively into a `Framebuffer` (linear float RGB accumulation + tonemapped sRGB RGBA8 display buffer) with atomic progress reporting and cancellation.

- **Epic 2:** `render_whitted` — Multithreaded CPU Whitted-style ray tracer (Phong/Blinn-Phong, hard shadows, recursive mirror reflection, dielectric refraction, supersampled AA, optional distance fog).
- **Epic 4:** `render_pathtrace` — Multithreaded CPU Monte Carlo PBR path tracer (GGX metallic-roughness BSDF, global illumination, soft area-light shadows, HDRI environment sampling, depth of field, ACES tone mapping, progressive accumulation).
- **Future:** `render_metal_gpu` (Apple Silicon Metal compute / `MTLAccelerationStructure`), `render_vulkan_gpu` (Vulkan compute / `VK_KHR_ray_tracing_pipeline`), or experimental engines.
- **Selection:** Runtime registry selectable in the Render panel and CLI (`--engine=whitted_cpu|pathtracer_cpu|...`).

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

| Epic | Scope | Primary Deliverable |
| --- | --- | --- |
| **Epic 1** | Foundations, modular layered architecture, 4-View Scene Editor, Scene Persistence | Interactive quad-view macOS/Windows/Linux editor (`docs/EPIC-01-EDITOR.md`) |
| **Epic 2** | Basic CPU Ray Tracer (`IRenderEngine` + `render_whitted`) | Live tile-based CPU render output, Phong/Blinn-Phong, shadows, reflection/refraction, AA, PNG export |
| **Epic 3** | External Scene & Asset Loading + BVH | Triangle meshes, SAH/midpoint BVH, `.obj`/`.mtl` (`tinyobjloader`), `.gltf`/`.glb` (`fastgltf`), textures & `.hdr` (`stb_image`) |
| **Epic 4** | Proper PBR Path Tracer & Native GPU Backends | `render_pathtrace` (Monte Carlo GI, GGX PBR, area lights, HDRI, ACES), `ViewportDrawList` extraction, plus optional `gfx_metal` (macOS) & `gfx_vulkan` (Windows/Linux) |

---

## 5. Repository Layout

```text
RaySplitter/
├── CMakeLists.txt
├── CMakePresets.json              # macOS (Clang), Windows (MSVC), Linux (GCC/Clang) presets
├── LICENSE                        # MIT
├── .github/workflows/ci.yml       # macOS + Windows + Linux build & Catch2 tests
├── docs/
│   ├── ARCHITECTURE.md            # This document
│   ├── ENGINEERING-STANDARDS.md   # C++20, RAII, commenting, testing, and workflow rules
│   └── EPIC-01-EDITOR.md          # Detailed plan for Epic 1
├── third_party/
│   └── glad/                      # Pre-generated OpenGL 4.1 Core C loader (no Python at build time)
├── src/
│   ├── core/                      # Target: rs_core
│   ├── scene/                     # Target: rs_scene
│   ├── io/                        # Target: rs_io
│   ├── render/                    # Targets: rs_render_api, rs_render_*
│   ├── gfx/                       # Targets: rs_gfx_api, rs_gfx_opengl, (future: rs_gfx_metal, rs_gfx_vulkan)
│   ├── editor/                    # Target: rs_editor
│   └── app/                       # Target: raysplitter (executable)
└── tests/                         # Target: rs_tests (Catch2 headless unit tests)
```
