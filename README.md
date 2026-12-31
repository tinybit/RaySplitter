# RaySplitter

A cross-platform (**macOS**, **Windows**, **Linux**) C++20 3D scene editor and ray-tracing studio built on a modular layered architecture with decoupled, pluggable viewport and rendering backends.

## Architecture

Every major subsystem is an isolated CMake static library with strict one-way dependencies:

- `rs_core` — Math, transforms, typed IDs, `Result<T>`, logging (`glm` + C++20 stdlib only)
- `rs_scene` — Scene graph, analytic primitives, camera math, CPU ray picking, framebuffer, undo stack
- `rs_io` — Native `.scene.json` atomic persistence (`nlohmann/json`) and atomic PNG export (`stb_image_write`)
- `rs_render_api` / `rs_render_whitted` — Swappable `IRenderEngine` interface + multithreaded CPU Whitted / Blinn-Phong ray tracer (shadows, mirror reflection, Snell + Fresnel glass refraction, deterministic stratified AA, optional distance fog, ACES tone mapping)
- `rs_gfx_api` / `rs_gfx_opengl` — Swappable `IViewportBackend` interface (starts with OpenGL 4.1 Core; designed for future native Metal on macOS and Vulkan on Windows/Linux)
- `rs_editor` — Dear ImGui docking workspace, 4-viewport editor (Top / Front / Right orthographic + Perspective / Render Camera), `ImGuizmo` transform handles, live progressive `Render Output` panel, scene hierarchy, inspector, native OS file dialogs
- `raysplitter-cli` — Headless CLI batch renderer (zero SDL, ImGui, or GPU dependency)

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/EPIC-01-EDITOR.md`](docs/EPIC-01-EDITOR.md), and [`docs/ENGINEERING-STANDARDS.md`](docs/ENGINEERING-STANDARDS.md) for the full design and roadmap.

## Building

Requires CMake 3.24+, Ninja, and a C++20 compiler (Clang, GCC, or MSVC). All third-party libraries (`SDL3`, `Dear ImGui`, `ImGuizmo`, `glm`, `nlohmann/json`, `Catch2`) are fetched automatically via CMake `FetchContent`, and the OpenGL 4.1 Core loader (`glad`) is vendored in `third_party/glad/`.

### macOS
```bash
cmake --preset macos-debug
cmake --build --preset macos-debug --parallel
ctest --preset macos-debug --output-on-failure
open build/macos-debug/RaySplitter.app
# Or run directly from terminal (keeps stdout/stderr + still shows native Dock icon):
./build/macos-debug/RaySplitter.app/Contents/MacOS/RaySplitter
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
cmake --preset linux-debug
cmake --build --preset linux-debug --parallel
ctest --preset linux-debug --output-on-failure
./build/linux-debug/raysplitter
```

### Windows (MSVC Developer Command Prompt)
```bat
cmake --preset windows-debug
cmake --build --preset windows-debug --parallel
ctest --preset windows-debug --output-on-failure
build\windows-debug\raysplitter.exe
```

## Editor Controls

| Action | Shortcut / Mouse |
| --- | --- |
| Select tool / Translate / Rotate / Scale | `Q` / `W` / `E` / `R` |
| Toggle World / Local gizmo space | `X` |
| Maximize active viewport / Quad view | `Alt+W` |
| Frame selected object (active / all views) | `F` / `Shift+F` |
| Pick object / light / Render Camera | 1-finger click / Left-click in any viewport |
| Pan / translate viewport (all 4 views) | 1-finger click-drag (outside gizmo) or Middle-drag |
| Orbit Perspective / Render Camera (pan Ortho) | 2-finger click-drag / Right-drag (or `Alt+Left-drag` in Perspective) |
| Zoom (cursor-anchored in Ortho views) | 2-finger trackpad pinch or Scroll wheel |
| Undo / Redo | `Cmd+Z` / `Cmd+Shift+Z` (`Ctrl+Z` / `Ctrl+Y` on Windows/Linux) |
| Duplicate / Delete selected | `Cmd+D` / `Delete` or `Backspace` |
| New / Open / Save / Save As | `Cmd+N` / `Cmd+O` / `Cmd+S` / `Cmd+Shift+S` |
| Render scene / Cancel active render | `Cmd+R` (or `F9`) / `Esc` |

### Headless CLI Rendering
```bash
./build/macos-release/raysplitter-cli [scene.scene.json] -o out.png --width 1280 --height 720 --spp 16
```

## License

MIT — see [`LICENSE`](LICENSE).
