# RaySplitter

A cross-platform (**macOS**, **Windows**, **Linux**) C++20 3D scene editor and ray-tracing studio built on a modular layered architecture with decoupled, pluggable viewport and rendering backends.

## Highlights

- **Interactive 4-Viewport 3D Editor:** Top / Front / Right orthographic + Perspective / WYSIWYG Render Camera viewports with smooth live OS resizing, unified native sharp **Move (`W`) / Rotate (`E`) / Scale (`R`)** gizmos, Maya-style parametric selection cages, icon-driven Scene Hierarchy, Inspector, Undo/Redo, and native macOS AppKit menu bar.
- **High-Performance CPU Ray Tracer (`Whitted (CPU)`):** Multithreaded Binned-SAH **4-wide SIMD `Bvh4`** (ARM64 NEON / x86-64 SSE2), PBRT-style film-tile splatting (zero negative-lobe speckles), `R2` / `Stratified` / `UniformGrid` / `Random` AA, 5 reconstruction filters (`Mitchell-Netravali`, `Blackman-Harris`, `Gaussian`, `Tent`, `Box`), 2-pass adaptive sampling + sample heatmap, thin-lens Depth of Field, mirror reflections, dielectric Snell/Schlick refraction + TIR, colored glass shadows, exponential distance fog, and ACES filmic tone mapping — up to **`460.6 MRays/s`** on Apple M5 Max.
- **Native Apple Metal GPU Engine (`Whitted (Metal GPU)` on macOS):** Pluggable Metal compute engine behind `IRenderEngine` with full feature parity — up to **`6.47 GRays/s`** (`3456×2234` Retina in **~42–49 ms**, `8K` in **~173 ms**, `10,001` objects in **~85 ms** on Apple M5 Max).
- **Standalone Multi-Window Render Workflow & Headless CLI:** `Cmd+R` / `Ctrl+R` opens standalone `Render Settings`, `F9` runs Quick Render into a dedicated native OS `Render Output` window (Retina `1:1` zoom, double-click to Fit, live pixel HDR/sRGB inspector, atomic PNG export), plus `raysplitter-cli` for zero-GUI batch renders and benchmarks.

## Architecture

Every major subsystem is an isolated CMake static library with strict one-way dependencies:

- `rs_core` — Math, transforms, portable 4-wide SIMD (`NEON`/`SSE2`), typed IDs, `Result<T>`, logging (`glm` + C++20 stdlib only)
- `rs_scene` — Scene graph, analytic primitives, Binned-SAH `Bvh` & 4-wide `Bvh4`, camera math, CPU ray picking, lock-free striped `Framebuffer`, undo stack
- `rs_io` — Native `.scene.json` atomic persistence (`nlohmann/json`) and atomic PNG export (`stb_image_write`)
- `rs_render_api` / `rs_render_whitted` — Swappable `IRenderEngine` seam + `WhittedCpuEngine` (all platforms) + `WhittedMetalEngine` (macOS Metal compute)
- `rs_gfx_api` / `rs_gfx_opengl` — Swappable `IViewportBackend` seam (OpenGL 4.1 Core across macOS/Windows/Linux; designed for future native Metal and Vulkan viewport backends)
- `rs_editor` — Dear ImGui multi-viewport docking workspace, quad viewport, unified native `TransformGizmo`, standalone `Render Settings` & `Render Output` windows, scene hierarchy, inspector, native OS file dialogs & macOS menu bar
- `raysplitter-cli` — Headless CLI batch renderer & stress benchmarker (zero SDL, ImGui, or OpenGL dependency)

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md), [`docs/ENGINEERING-STANDARDS.md`](docs/ENGINEERING-STANDARDS.md), [`docs/EPIC-01-EDITOR.md`](docs/EPIC-01-EDITOR.md), and [`docs/EPIC-02-RAYTRACER.md`](docs/EPIC-02-RAYTRACER.md) for the full design, benchmarks, and roadmap.

## Building

Requires CMake 3.24+, Ninja, and a C++20 compiler (Clang, GCC, or MSVC). All third-party libraries (`SDL3`, `Dear ImGui`, `glm`, `nlohmann/json`, `Catch2`) are fetched automatically via CMake `FetchContent` (or resolved from `-DRS_DEPS_PREFIX`), and `glad` + `stb_image_write.h` are vendored under `third_party/`.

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
| Pick object / light / Render Camera | 1-finger click / Left-click in any viewport |
| Pan / translate viewport (all 4 views) | 1-finger click-drag (outside gizmo) or Middle-drag |
| Orbit Perspective / Render Camera (pan Ortho) | 2-finger click-drag / Right-drag (or `Alt+Left-drag` in Perspective) |
| Zoom (cursor-anchored in Ortho views) | 2-finger trackpad pinch or Scroll wheel |
| Fit rendered image in `Render Output` | Double-click image or click `Fit` |
| Undo / Redo | `Cmd+Z` / `Cmd+Shift+Z` (`Ctrl+Z` / `Ctrl+Y` on Windows/Linux) |
| Duplicate / Delete selected | `Cmd+D` / `Delete` or `Backspace` |
| New / Open / Save / Save As | `Cmd+N` / `Cmd+O` / `Cmd+S` / `Cmd+Shift+S` |
| Open Render Settings / Quick Render / Cancel | `Cmd+R` (`Ctrl+R`) / `F9` / `Esc` |

### Headless CLI Rendering & Benchmarking
```bash
# Render default starter scene or a saved .scene.json on CPU (or Metal GPU on macOS)
./build/macos-release/raysplitter-cli [scene.scene.json] -o out.png \
  --engine whitted_metal_gpu --width 3456 --height 2234 --spp 16 --adaptive --filter mitchell

# Run deterministic procedural N-object BVH stress benchmark
./build/macos-release/raysplitter-cli --benchmark-objects 2500 --width 1920 --height 1080 --spp 4 -o bench.png

# Inspect all flags and registered engines
./build/macos-release/raysplitter-cli --help
```

## License

MIT — see [`LICENSE`](LICENSE).
