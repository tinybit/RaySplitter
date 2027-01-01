# Epic 5B — `ViewportDrawList` & Native macOS Metal Viewport (`gfx_metal`)

> **Status: Completed** (merged in [PR #43](https://github.com/tinybit/RaySplitter/pull/43))

## Overview
Proves RaySplitter's **Seam A (`rs::gfx::IViewportBackend`)** end-to-end by extracting all graphics-API-agnostic CPU viewport preparation into a pure headless `rs_gfx_common` library (`ViewportDrawList`, canonical unit primitive geometry, and area-weighted RGBA8 downsampling) and implementing a native Apple Silicon **Metal** interactive viewport backend (`rs_gfx_metal`) alongside the existing OpenGL 4.1 Core backend (`rs_gfx_opengl`).

## Architectural Layout
1. **`rs_gfx_common`** (Pure C++20 + `rs_scene` — **zero SDL3, ImGui, OpenGL, Metal, or Vulkan dependencies**):
   - `src/gfx/viewport_types.hpp` — `BackendType`, `defaultViewportBackend()`, `ShadingMode`, `GridPlane`, `ViewportRenderRequest`.
   - `src/gfx/primitive_geometry.{hpp,cpp}` — canonical unit-space `Sphere`, `Box`, `Cylinder`, `Cone`, `Plane` triangle meshes (`MeshVertex`, `CpuMeshData`, `generateUnitPrimitiveMesh`).
   - `src/gfx/image_utils.{hpp,cpp}` — `computeClampedTextureSize` and area-weighted box downsampler (`downsampleRgba8Area`) for oversized 8K/16K framebuffers/textures.
   - `src/gfx/viewport_draw_list.{hpp,cpp}` — `ViewportDrawList` + `buildViewportDrawList(scene, request, out)`:
     - Collects up to 8 active preview lights (`Point` / `Directional` / `Area`).
     - Resolves visible objects (`MeshDrawItem`) with transforms, `normalMatrix`, odd-negative-scale winding flag, resolved LDR albedo textures, clamped emissive strength, and shading/wireframe colors.
     - Generates orthographic background grids, perspective 3D grids, Point/Directional/Area light gizmos, Render Camera frustum + up-arrow, and Maya-style parametric selection cages for all 6 primitive types.
   - Headless Catch2 unit tests in `tests/test_viewport_draw_list.cpp` (`rs_tests` links `rs_gfx_common` while remaining 100% headless).

2. **`rs_gfx_api`** (`PUBLIC rs_gfx_common`, `rs_imgui`, `SDL3`):
   - `src/gfx/viewport_backend.hpp` — `IViewportBackend`, `ViewportTexture`, `createViewportBackend`.
   - `src/gfx/imgui_setup.{hpp,cpp}` — shared Dear ImGui context creation, HiDPI vector font scaling, and RaySplitter dark studio theme so OpenGL, Metal, and future Vulkan stay visually identical.

3. **`rs_gfx_opengl`** (Refactored Thin GPU Executor — macOS, Windows, Linux):
   - Consumes `ViewportDrawList`, `generateUnitPrimitiveMesh`, `downsampleRgba8Area`, and `initStudioImGuiContext` directly — eliminating ~600 lines of duplicated CPU scene-prep logic.

4. **`rs_gfx_metal`** (Native macOS Apple Metal Backend — `APPLE` only):
   - `src/gfx/backends/metal/metal_viewport_shaders.metal` (embedded via `cmake/embed_shader.cmake`):
     - `meshVertexMain` / `meshFragmentMain` — exact visual parity with OpenGL 4.1 (hemisphere ambient, headlight, 8 preview lights, Blinn-Phong specular, sRGB-aware mipmapped albedo texture sampling, emission, two-sided `[[front_facing]]` shading, selection Fresnel tint, wireframe override, gamma 2.2).
     - `lineVertexMain` / `lineFragmentMain` — thin grid, light gizmo, and camera frustum lines.
     - `thickLineVertexMain` / `lineFragmentMain` — GPU vertex-pulled (`vertex_id` + `instance_id`) screen-space quad expansion for crisp multi-pixel Maya selection cages without geometry shaders.
   - `src/gfx/backends/metal/metal_backend.{hpp,mm}`:
     - `SDL_WINDOW_METAL` + `SDL_Metal_CreateView` + `CAMetalLayer` (`MTLPixelFormatBGRA8Unorm`, triple buffering, VSync, occlusion-aware present, live-resize smooth presentation).
     - `Camera::projectionMatrixZO(aspect)` (`[0, 1]` Metal depth range), top-left UVs `(0,0) -> (1,1)` with zero Y-flip, `MTLStorageModeMemoryless` depth on Apple Silicon (`MTLGPUFamilyApple1`) with `MTLStorageModePrivate` fallback on Intel/AMD Macs.
     - 3-in-flight frame semaphore + per-frame dynamic line bump arena (zero aliasing across all 4 quad viewports and in-flight frames).
     - Weak-pointer-pruned `TriangleMesh` & mipmapped `Texture` GPU caches + `updateImageTexture` / `updateImageTextureRegion` (for `Render Output` & Live Preview IPR).
     - Full Dear ImGui multi-viewport (`ImGuiConfigFlags_ViewportsEnable`) support via isolated `rs_imgui_metal` (`imgui_impl_metal.mm`) with cross-queue synchronization for secondary OS windows.

5. **`rs_gfx_factory`** (`src/gfx/factory.cpp`):
   - Wires `OpenGLBackend` on all platforms and `MetalBackend` on macOS (`RS_HAS_METAL_VIEWPORT=1`).
   - Default backend: **Metal** on macOS (`--gfx=opengl` remains available as an override), **OpenGL** on Linux & Windows.
