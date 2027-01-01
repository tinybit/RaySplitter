# RaySplitter

A cross-platform (**macOS**, **Windows**, **Linux**) C++20 3D scene editor and ray-tracing studio built on a modular layered architecture with decoupled, pluggable viewport and rendering backends.

## Highlights

- **Interactive 4-Viewport 3D Editor (Native Apple Metal & OpenGL 4.1):** Dedicated top studio icon toolbar + collapsible `Scene` & `Inspector` sidebars (with Photoshop-style eye visibility icons, semantic vector entity glyphs, collapsible model groups, and double-click/`F2` inline rename), per-pane 8-mode view dropdowns (`Perspective`, `Render Camera`, `Top`, `Bottom`, `Front`, `Back`, `Right`, `Left`), Left-drag marquee box selection + multi-object rigid group **Move (`W`) / Rotate (`E`) / Scale (`R`)** gizmos, unified `Option+Left-drag` pan & `Right-drag` 3D orbit, Maya-style parametric selection cages, first-person **Fly Mode** (`WASD` + 1-finger trackpad/mouse free-look), live in-viewport ray-traced **Live Preview (IPR)** with independent Engine & quality popover, drag-and-drop file loading, persistent **`File → Open Recent`**, Undo/Redo, and native macOS AppKit menu bar.
- **Portable `.raysplitter` Archives, glTF `.glb` Export & External Asset Pipeline:** Native self-contained **`.raysplitter`** ZIP+GLB project archives (`scene.glb` + `environment.hdr` + `studio.json`) and standalone Khronos glTF 2.0 `.glb` export, plus `.obj`/`.mtl` and `.gltf`/`.glb` import (`Cmd+I` / `Ctrl+I`) with multi-material splitting, node hierarchy flattening, zero-copy instancing, per-mesh Binned-SAH `Bvh`/`Bvh4` BLAS + **4-wide SIMD Möller–Trumbore** (`NEON`/`SSE2`), 2D PBR surface textures (albedo, tangent-space normal maps, metallic-roughness, emissive), and **Radiance `.hdr` equirectangular HDRI environment maps** — rendered live in native Apple Metal (macOS) & OpenGL 4.1 (Windows/Linux) viewports and ray-traced on both CPU and Metal GPU.
- **Monte Carlo PBR Path Tracer v2 (`Path Tracer (CPU)` & `Path Tracer (Metal GPU)`):** Full physically-based Global Illumination behind `IRenderEngine` with progressive multi-pass accumulation, Heitz (2018) VNDF **anisotropic GGX** brushed metals (`KHR_materials_anisotropy`), **clearcoat** (`KHR_materials_clearcoat`), smooth & rough dielectric glass with **Beer-Lambert volume absorption** (`KHR_materials_volume`), **Area Lights** + soft spherical Point & solar-disk Directional lights, **2D-CDF HDRI importance sampling** with Power-Heuristic MIS, Russian Roulette, firefly clamping, **SVGF per-pixel variance-guided G-Buffer Albedo & World-Normal Joint-Bilateral À-Trous denoising** (zero blur on converged high-SPP lens glass & leather normal maps), and **Apple Silicon Hardware Ray Tracing (`MTLAccelerationStructure` + cached per-mesh BLASes)** — up to **`2.11 GRays/s`** (`512 SPP` in `604 ms`) and **`1.68 GRays/s`** (`256 SPP` + SVGF denoise in `380 ms`) on 27k-triangle 4K glTF camera at `1280×720` on Apple M5 Max.
- **High-Performance Whitted Engines (`Whitted (CPU)` & `Whitted (Metal GPU)`):** Multithreaded two-level TLAS + per-mesh BLAS **4-wide SIMD `Bvh4`** + `Tri4Block` Möller–Trumbore (`460.6 MRays/s` CPU) and native Apple Metal compute (`6.47 GRays/s` Metal GPU, **3–4 ms** interactive IPR/Fly Mode preview), PBRT-style film-tile splatting, `R2`/adaptive AA, 5 reconstruction filters, thin-lens DoF, distance fog, and ACES filmic tone mapping.
- **Standalone Multi-Window Render Workflow & Headless CLI:** `Cmd+R` / `Ctrl+R` opens standalone `Render Settings`, `F9` runs Quick Render into a dedicated native OS `Render Output` window (Retina `1:1` zoom, double-click to Fit, live pixel HDR/sRGB inspector, atomic PNG export), plus `raysplitter-cli` (`.raysplitter` / `.scene.json` / `--import` / `--hdri` / `--benchmark-objects`) for zero-GUI batch renders and benchmarks.

## Architecture

Every major subsystem is an isolated CMake static library with strict one-way dependencies:

- `rs_core` — Math, transforms, portable 4-wide SIMD (`NEON`/`SSE2`, `intersect4Aabbs`, `intersect4Triangles`), typed IDs (`ObjectId`, `MaterialId`, `LightId`, `MeshId`, `TextureId`), `Result<T>`, logging (`glm` + C++20 stdlib only)
- `rs_scene` — Scene graph, analytic primitives, immutable shared `TriangleMesh` (SAH BLAS + 4-wide SIMD BLAS4/`Tri4Block`) & `Texture` (LDR RGBA8 + HDR float32 + zero-reencode byte cache), camera math, BLAS-accelerated CPU ray picking, lock-free striped `Framebuffer` with lazy G-Buffer AOVs & SVGF variance-guided À-Trous denoiser, undo stack
- `rs_io` — Self-contained `.raysplitter` ZIP+GLB project archives (`miniz`), Khronos glTF 2.0 binary `.glb` export, `.scene.json` atomic persistence (`nlohmann/json`), `.obj`/`.mtl` (`tinyobjloader`) & `.gltf`/`.glb` (`cgltf`) model importers, image/HDRI decoding & atomic PNG export (`stb_image` / `stb_image_write`), persistent `RecentFiles` MRU store
- `rs_render_api` / `rs_render_whitted` — Swappable `IRenderEngine` seam + `WhittedCpuEngine` & `PathTracerCpuEngine` (all platforms) + `WhittedMetalEngine` & `PathTracerMetalEngine` with Apple Silicon Hardware RT `MTLAccelerationStructure` (macOS Metal compute)
- `rs_gfx_common` — Pure C++20 headless viewport prep (`ViewportDrawList`, canonical unit primitive geometry, area-weighted RGBA8 box downsampling; zero SDL/ImGui/GPU deps)
- `rs_gfx_api` / `rs_gfx_opengl` / `rs_gfx_metal` / `rs_gfx_factory` — Swappable `IViewportBackend` seam with native **Apple Metal** (`--gfx=metal`, default on macOS) and **OpenGL 4.1 Core** (`--gfx=opengl`, default on Linux/Windows) interactive viewport backends with dynamic Mesh & Texture GPU caches
- `rs_editor` — Dear ImGui multi-viewport docking workspace, top studio icon toolbar, 8-mode quad viewport, live `ViewportPreview` (IPR), first-person Fly Mode, unified native `TransformGizmo`, standalone `Render Settings` & `Render Output` windows, scene hierarchy, inspector, native OS file dialogs & macOS menu bar
- `raysplitter-cli` — Headless CLI batch renderer & stress benchmarker (zero SDL, ImGui, or OpenGL dependency)

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md), [`docs/ENGINEERING-STANDARDS.md`](docs/ENGINEERING-STANDARDS.md), [`docs/EPIC-01-EDITOR.md`](docs/EPIC-01-EDITOR.md), [`docs/EPIC-02-RAYTRACER.md`](docs/EPIC-02-RAYTRACER.md), [`docs/EPIC-03-MESHES-AND-ASSETS.md`](docs/EPIC-03-MESHES-AND-ASSETS.md), [`docs/EPIC-04-PATH-TRACER.md`](docs/EPIC-04-PATH-TRACER.md), [`docs/EPIC-05-RAYSPLITTER-ARCHIVE.md`](docs/EPIC-05-RAYSPLITTER-ARCHIVE.md), [`docs/EPIC-05B-METAL-VIEWPORT.md`](docs/EPIC-05B-METAL-VIEWPORT.md), and [`docs/EPIC-06A-PATHTRACER-V2.md`](docs/EPIC-06A-PATHTRACER-V2.md) for the full design, benchmarks, and roadmap.

## Building

Requires CMake 3.24+, Ninja, and a C++20 compiler (Clang, GCC, or MSVC). All third-party libraries (`SDL3`, `Dear ImGui`, `glm`, `nlohmann/json`, `Catch2`) are fetched automatically via CMake `FetchContent` (or resolved from `-DRS_DEPS_PREFIX`), and `glad`, `stb_image.h`, `stb_image_write.h`, `tiny_obj_loader.h`, `cgltf.h`, and `miniz` are vendored under `third_party/`.

### macOS
```bash
cmake --preset macos-release
cmake --build --preset macos-release --parallel
ctest --preset macos-release --output-on-failure
open build/macos-release/RaySplitter.app
# Or run directly from terminal (keeps stdout/stderr + native Dock icon):
./build/macos-release/RaySplitter.app/Contents/MacOS/RaySplitter
```

### Linux
Install X11/Wayland/OpenGL dev headers for SDL3 (e.g. Ubuntu/Debian):
```bash
sudo apt-get install ninja-build pkg-config libx11-dev libxext-dev libxrandr-dev \
  libxcursor-dev libxi-dev libxfixes-dev libxss-dev libxtst-dev libwayland-dev \
  libxkbcommon-dev libegl-dev libgl1-mesa-dev libdbus-1-dev
```
Then build and run:
```bash
cmake --preset linux-release
cmake --build --preset linux-release --parallel
ctest --preset linux-release --output-on-failure
./build/linux-release/raysplitter
```

### Windows (MSVC Developer Command Prompt)
```bat
cmake --preset windows-release
cmake --build --preset windows-release --parallel
ctest --preset windows-release --output-on-failure
build\windows-release\raysplitter.exe
```

## Editor Controls

| Action | Shortcut / Mouse |
| --- | --- |
| Select tool / Move / Rotate / Scale | `Q` / `W` / `E` / `R` |
| Toggle World / Local gizmo space | `X` |
| Maximize active viewport / Quad view | `Alt+W` |
| Frame selected object (active / all views) | `F` / `Shift+F` |
| Pick object / light / Render Camera | Left-click in any viewport (`Shift` adds, `Cmd`/`Ctrl` toggles) |
| Marquee box-select multiple objects | Left-click-drag in any viewport (`Shift` adds, `Cmd`/`Ctrl` toggles) |
| Pan / translate viewport (all views) | `Option` (`Alt`) + Left-drag (1-finger) or `Space` + Left-drag |
| Orbit / rotate 3D views (Perspective & Render Camera) | Right-drag (2-finger click-drag) or Middle-drag *(Ortho stays flat)* |
| Zoom (cursor-anchored in Ortho views) | 2-finger trackpad pinch or Scroll wheel |
| Select All / Group / Ungroup | `Cmd+A` / `Cmd+G` / `Shift+Cmd+G` (`Ctrl+A` / `Ctrl+G` / `Ctrl+Shift+G` on Win/Linux) |
| Inline rename (Object, Light, Camera, Group) | Double-click row in `Scene` or press `F2` (`Enter` confirms, `Esc` cancels) |
| Live in-viewport ray-traced preview (IPR) | Click green **`Render Preview`** beside `Render Camera` dropdown; click the gear icon to pick `Engine`, `Fast`/`Balanced`/`High`, `Samples`, `Max Bounces`, `Resolution`, and `Denoise` |
| Drag-and-drop project / model / HDRI | Drop `.raysplitter`, `.scene.json`, `.obj`/`.gltf`/`.glb`, or `.hdr` onto the RaySplitter window |
| Switch viewport backend (CLI) | `--gfx=metal` (default on macOS) or `--gfx=opengl` (default on Linux/Windows) |
| First-person **Fly Mode** (Render Camera & Perspective) | Click **`Fly Mode`** → `WASD` walk, `E`/`Space` up, `Q`/`C` down, `Shift` sprint, `Alt` slow, Scroll speed, 1-finger Trackpad/Mouse look, `Esc` exit |
| Fit rendered image in `Render Output` | Double-click image or click `Fit` |
| Undo / Redo | `Cmd+Z` / `Cmd+Shift+Z` (`Ctrl+Z` / `Ctrl+Y` on Windows/Linux) |
| Duplicate / Delete selected | `Cmd+D` / `Delete` or `Backspace` |
| New / Open / Import Model / Save / Save As / Export `.glb` | `Cmd+N` / `Cmd+O` / `Cmd+I` / `Cmd+S` / `Cmd+Shift+S` / `File → Export glTF (.glb)...` |
| Open Render Settings / Quick Render / Cancel | `Cmd+R` (`Ctrl+R`) / `F9` / `Esc` |

### Headless CLI Rendering & Benchmarking
```bash
# Render default starter scene or a saved .raysplitter / .scene.json on CPU or Metal GPU
./build/macos-release/raysplitter-cli [project.raysplitter] -o out.png \
  --engine pathtracer_metal_gpu --width 1920 --height 1080 --spp 64 --bounces 8 --denoise

# Import a .obj / .gltf / .glb model with a Radiance .hdr environment map (Hardware RT on Apple Silicon)
./build/macos-release/raysplitter-cli --import model.glb --hdri studio.hdr \
  --env-intensity 1.2 --env-rotation 25 --engine pathtracer_metal_gpu --spp 128 --denoise -o showcase.png

# Run deterministic procedural N-object BVH stress benchmark
./build/macos-release/raysplitter-cli --benchmark-objects 2500 --width 1920 --height 1080 --spp 4 -o bench.png

# Inspect all flags and registered engines
./build/macos-release/raysplitter-cli --help
```

## License

MIT — see [`LICENSE`](LICENSE).
