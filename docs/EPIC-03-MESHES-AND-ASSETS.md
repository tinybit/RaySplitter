# Epic 3 — Triangle Meshes, Two-Level BVH, External Asset Importers & Textures / HDRI

> **Status: Completed** (merged in PR #33; multi-part import auto-grouping & smart auto-scaling refined in PR #34)

Building on Epic 1's 4-viewport editor and Epic 2's dual CPU/Metal GPU ray-tracing engines, **Epic 3** upgrades RaySplitter from analytic primitives to production 3D assets: **arbitrary triangle meshes** with a **two-level BVH (world TLAS + per-mesh SIMD BLAS)**, **`.obj`/`.mtl` and `.gltf`/`.glb` asset importers**, **2D PBR/surface textures (albedo, normal, metallic-roughness, emissive)**, and **`.hdr` equirectangular HDRI environment maps** — with full parity across OpenGL viewports, `Whitted (CPU)`, `Whitted (Metal GPU)`, live in-viewport Render Preview (IPR), and `raysplitter-cli`.

---

## 1. Architecture & Module Boundaries

- **Zero new external network downloads / zero CI container rebuilds:** Three pinned MIT/public-domain single-header libraries are vendored cleanly under `third_party/` with `SYSTEM` include CMake `INTERFACE` targets (`rs_stb`, `rs_tinyobj`, `rs_cgltf`):
  - `third_party/stb/stb_image.h` — PNG, JPG, TGA, BMP, and Radiance `.hdr` float decoding.
  - `third_party/tinyobjloader/tiny_obj_loader.h` — `.obj` + `.mtl` parsing.
  - `third_party/cgltf/cgltf.h` — glTF 2.0 `.gltf` + `.glb` binary/base64 parsing.
- **Strict one-way dependencies preserved:** `rs_core`, `rs_scene`, and `rs_io` keep zero SDL3, ImGui, OpenGL, or Metal dependencies.
- **O(1) Undo & Instancing via Immutable Shared Assets:** `Scene` stores `TriangleMesh` and `Texture` assets by `std::shared_ptr<const T>`. Copying `Scene` for `UndoStack`, `SceneSnapshot`, or live `ViewportPreview` copies pointers in nanoseconds, and duplicating a mesh object (`Cmd+D`) shares the same CPU BLAS, Metal GPU buffers, and OpenGL VAO/VBO across unlimited instances.

---

## 2. Core Components

### 2.1 `rs_core` (`src/core/ids.hpp`, `src/core/simd.hpp`)
- Added strongly typed `rs::core::TextureId` alongside `MeshId`.
- Added 4-wide SoA `Tri4Block` + portable ARM64 NEON / x86-64 SSE2 / scalar **`intersect4Triangles`** (watertight 4-wide SIMD Möller–Trumbore for unnormalized local rays).

### 2.2 `rs_scene` (`texture.{hpp,cpp}`, `triangle_mesh.{hpp,cpp}`, `bvh4.hpp`, `primitive.hpp`, `material.hpp`, `scene.{hpp,cpp}`, `picking.cpp`)
- **`Texture`:** Supports LDR `Srgb` / `Linear` RGBA8 and linear `HdrFloat` RGB32F with bilinear wrap sampling (`sampleBilinear`) and equirectangular environment lookup (`sampleEnvironment`).
- **`TriangleMesh`:** Stores positions, auto-generated/imported normals, UVs, Gram-Schmidt tangents + handedness, tight `localBounds`, binary SAH `Bvh blas` (for Metal GPU upload), 4-wide SIMD `Bvh4 blas4`, and leaf-contiguous `Tri4Block` packets for 4-wide NEON/SSE2 CPU triangle intersection.
- **`Bvh4`:** Added `traverseClosestLeafRange` and `traverseAnyHitLeafRange` so `TriangleMesh` intersects contiguous 4-wide `Tri4Block` packets directly in L1 cache.
- **`Scene` & `pickScene`:** Added `PrimitiveType::Mesh`, `SceneObject::meshId`, material texture IDs + `normalStrength`, `RenderSettings` HDRI environment map fields (`environmentTextureId`, `environmentIntensity`, `environmentRotationDeg`), mesh/texture registries, and sub-millisecond BLAS-accelerated CPU ray-picking for meshes.

### 2.3 `rs_io` (`texture_io.{hpp,cpp}`, `mesh_import.{hpp,cpp}`, `scene_json.cpp`)
- **`texture_io`:** Loads LDR textures and `.hdr` HDRIs from disk or embedded `.glb` memory buffers.
- **`mesh_import`:** Unified `.obj`/`.mtl` (`tinyobjloader`) and `.gltf`/`.glb` (`cgltf`) importers handling multi-material submesh splitting, full glTF 2.0 node TRS/matrix hierarchies, PBR-to-Whitted material mapping (preserving PBR metallic/roughness for Epic 4), embedded/external texture deduplication, auto-normals, tangents, and optional ground-plane placement.
- **`scene_json`:** Backward-compatible `.scene.json` persistence for meshes (external path + submesh index, or inline geometry for procedural/embedded meshes), textures, material texture slots, and HDRI environment settings.

### 2.4 Dual Ray Tracers (`rs_render_api`, `WhittedCpuEngine`, `WhittedMetalEngine`)
- **Two-Level BVH Traversal:** World `Bvh4` TLAS hits a `Mesh` object → transforms ray by `3×4` affine inverse into mesh local space → traverses per-mesh `Bvh4` BLAS (CPU: 4-wide SIMD `intersect4Triangles`; Metal GPU: flat shared-memory `blasNodes` + Möller–Trumbore).
- **Surface Shading & HDRI:** Smooth normal interpolation, tangent-space normal mapping, bilinear albedo/emissive/metallic-roughness texture sampling, and equirectangular `.hdr` skybox & reflection/refraction sampling on **both CPU and Metal GPU**.

### 2.5 Interactive Viewport & Editor UX (`rs_gfx_opengl`, `rs_editor`, `raysplitter-cli`)
- **OpenGL 4.1 Core:** On-demand per-`MeshId` VAO/VBO/EBO cache and per-`TextureId` GL texture cache, textured mesh shader, wireframe/shaded modes, and tight local-bounds Maya selection cage.
- **Editor UI:** `File → Import Model...` (`Cmd+I` / `Ctrl+I`) in native macOS `NSMenu` and ImGui menu, Scene Hierarchy Import button, Inspector mesh stats & material texture slot pickers, Render Settings HDRI Environment Map picker + intensity/rotation sliders.
- **CLI:** `--import <model.obj|gltf|glb>` and `--hdri <env.hdr>` flags on `raysplitter-cli`.
