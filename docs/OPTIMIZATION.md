# RaySplitter — Ray-Tracing & Systems Optimization Guide

This document records the architectural, algorithmic, SIMD, lock-free concurrency, Metal GPU compute, and Apple Silicon Hardware Ray Tracing optimizations implemented across **RaySplitter** (Epics 2–6A, PRs [#16](https://github.com/tinybit/RaySplitter/pull/16)–[#45](https://github.com/tinybit/RaySplitter/pull/45)). It serves both as a technical reference and as a performance guardrail so future work preserves these invariants.

---

## 1. Methodology & Verification Invariants

Every optimization follows three strict rules:

1. **Profile and A/B benchmark in Release + LTO before keeping a change.** Never assume an optimization wins on modern Apple Silicon or x86-64 without measuring.
2. **Verify determinism and numerical parity.**
   - Thread-count determinism: 1-thread vs N-thread CPU renders must stay **bit-for-bit identical**.
   - Acceleration-structure equivalence: `Bvh` / `Bvh4` must match brute-force `--no-bvh` linear scans **bit-for-bit** on mixed analytic scenes (`tests/test_bvh.cpp`).
   - Fast-math & GPU parity: approximate transcendental/hardware-intrinsic paths and `Whitted (Metal GPU)` are verified against the exact CPU reference via Catch2 tolerances and full-frame PNG MAE (`< 0.003 / 255` for CPU fast math, `< 1.5 / 255` across all 5 primitives + glass + mirrors for Metal GPU).
3. **Zero external dependencies in lower layers.** All SIMD, BVH, math, and framebuffer optimizations stay strictly inside `rs_core`, `rs_scene`, and `rs_render_*` with zero warnings under `-Wall -Wextra -Wpedantic` (Clang/GCC) and `/W4` (MSVC).

### Reference Hardware & Benchmark Suite
- **Host:** Apple M5 Max (**18 CPU cores**: 6 Super + 12 Performance, **40-core Metal GPU**, macOS ARM64, native Retina display `3456×2234` = `7.72 MP`).
- **Reproducible CLI commands** (`build/macos-release/raysplitter-cli`):
  ```bash
  # 1. Default 6-object starter scene — 7.72 MP @ 16 spp fixed Box (316.9M rays)
  raysplitter-cli --width 3456 --height 2234 --spp 16 --no-adaptive --filter box -o out.png

  # 2. Default scene — 7.72 MP @ up to 16 spp Adaptive Mitchell (R2 quasi-random)
  raysplitter-cli --width 3456 --height 2234 --spp 16 --adaptive --filter mitchell -o out.png

  # 3. Procedural stress scenes (1,000 / 2,500 / 10,000 mixed primitives + mirrors + glass)
  raysplitter-cli --benchmark-objects 2500 --width 1920 --height 1080 --spp 4 --no-adaptive -o out.png

  # 4. Metal GPU vs CPU A/B on any workload
  raysplitter-cli --engine whitted_metal_gpu --width 7680 --height 4320 --spp 16 --adaptive -o out_8k.png
  ```

---

## 2. Measured Performance Summary (Apple M5 Max, Release + LTO)

| Workload | Early CPU (`Whitted` + BVH2) | Tuned CPU (`NEON BVH4 + Fast Math`) | **`Whitted (Metal GPU)`** | Total GPU vs CPU Speedup |
|---|---:|---:|---:|---:|
| **Retina `3456×2234` @ 16 spp Fixed Box** (316.9M rays) | ~1,900 ms → 758.5 ms | **`688.0 ms` (`460.6 MRays/s`)** | **`48.94 ms` (`6,474.4 MRays/s`)** | **`14.1×` over tuned CPU** |
| **Retina `3456×2234` Adaptive Mitchell** (up to 16 spp) | 285.7 ms | **`238.0 ms` (`351.4 MRays/s`)** | **`42.63 ms` (`1,917.1 MRays/s`)** | **`5.6×` over tuned CPU** |
| **8K UHD `7680×4320` Adaptive Mitchell** (336.9M rays) | ~1,300 ms | ~1,050 ms | **`173.25 ms` (`1,944.8 MRays/s`)** | **~`6.1×` (8K in 0.17 s)** |
| **1,001 Objects `1920×1080` @ 4 spp Mitchell** | 269.9 ms (`19.2×` vs linear) | **`215.6 ms` (`161.2 MRays/s`)** | **`53.64 ms` (`647.7 MRays/s`)** | **`4.0×` over SIMD BVH4** |
| **2,501 Objects `1920×1080` @ 4 spp Mitchell** | 352.7 ms (`42.2×` vs linear) | **`281.0 ms` (`132.7 MRays/s`)** | **`61.26 ms` (`608.8 MRays/s`)** | **`4.6×` over SIMD BVH4** |
| **10,001 Objects `1920×1080` @ 4 spp Mitchell** | — | **`357.6 ms` (`106.1 MRays/s`)** | **`85.23 ms` (`445.1 MRays/s`)** | **`4.2×` over SIMD BVH4** |

### Key Milestone Progression
- **[PR #17](https://github.com/tinybit/RaySplitter/pull/17):** Added cache-compact 32-byte Binned-SAH binary `Bvh` (`19×` faster at 1,001 objects, `42×` faster at 2,501 objects vs linear scan).
- **[PR #18](https://github.com/tinybit/RaySplitter/pull/18):** Eliminated serial CPU hotspots (precomputed `RaySlabData`, contiguous `worldAabbs`, precompiled lights/materials, `SkyLut`, `FilterLut`, 4096-entry sRGB LUT, zero-atomic `TileSeamStorage`, Release LTO + `GLM_FORCE_INLINE`, zero per-frame UI `Scene` copies) — `2.7×` faster 1-spp renders, pushing CPU throughput past `322 MRays/s`.
- **[PR #19](https://github.com/tinybit/RaySplitter/pull/19):** Unnormalized local rays + 3×4 affine inverse, Cylinder/Cone shadow-only intersectors & far-origin precision, single-object TLAS leaves (`maxLeafPrimitives = 1, intersectionCost = 6.0`), streaming fixed-SPP splatting, dirty-rect OpenGL sub-texture uploads, single-pass `resizeAndClear`, and 2-pass neighbor-contrast adaptive refinement — reaching `440 MRays/s` CPU.
- **[PR #20](https://github.com/tinybit/RaySplitter/pull/20):** Portable 4-wide SIMD (`src/core/simd.hpp`), 4-wide SoA `Aabb4Block` small-scene scanning, 128-byte 4-wide `Bvh4` collapse (`+18–22%` on 1k–2.5k object scenes, `106 MRays/s` at 10,001 objects), and 4-wide `Float4::fma` splatting.
- **[PR #21](https://github.com/tinybit/RaySplitter/pull/21):** Native Apple Metal GPU compute engine (`whitted_metal_gpu`) — up to **`5.75–6.47 GRays/s`**, `3456×2234` in `42–49 ms`, `8K` in `173 ms`.
- **[PR #22](https://github.com/tinybit/RaySplitter/pull/22):** Lock-free 32-stripe `StripedRwGate` + single 64-bit packed `m_dirtyBox` in `Framebuffer`, hardware `fastInvSqrt`, zero-libm Blinn-Phong `powInt`/`fastPowUnit`, `fastExpNeg`, zero-`sqrt` canonical unit normals, and squared Welford adaptive SEM — reaching **`460.6 MRays/s` CPU** and **`6,474.4 MRays/s` Metal GPU**.

---

## 3. Spatial Acceleration: Binned-SAH `Bvh` & 4-Wide SIMD `Bvh4`

### Binary Binned-SAH BVH (`src/scene/bvh.{hpp,cpp}`)
- **Cache-compact 32-byte `BvhNode`:** Two nodes fit cleanly per 64-byte cache line (4 per 128-byte Apple Silicon cache line). DFS preorder layout places the left child immediately at `nodeIdx + 1`, requiring only one `firstOrRightChild` index.
- **Analytic TLAS tuning:** Analytic object intersection (`invLinear` transform + quadratic/slab solve) is ~6× heavier than a ray-AABB test, so `SceneSnapshot` builds with `maxLeafPrimitives = 1, intersectionCost = 6.0f`. Every leaf AABB equals that single object's tight world AABB, eliminating wasted sibling ray transforms.
- **Watertight slab tests:** Uses precomputed `Bvh::RaySlabData` (computing `1 / dir` once per ray rather than `3× fdiv` per box — eliminating a 35–43% CPU `fdiv` hotspot!) with PBRT v4's float32 exit padding (`kRobustExitPad = 1.00000024f`) and NaN-free cardinal axis-parallel handling.
- **Front-to-back closest-hit & single-pass shadows:** `traverseClosest` visits the nearer child first and prunes stacked subtrees against shrinking `bestT`; `traverseAnyHit` exits immediately on the first opaque blocker (and accumulates colored glass shadow transmittance in a single pass when transmissive objects exist).
- **Small-scene threshold (`kMinObjectsForBvh = 8`):** Scenes with `< 8` objects (such as the 6-object default starter scene) bypass tree traversal overhead and scan contiguous 4-wide SoA `Aabb4Block` packs directly (2 SIMD calls for 6 objects).

### 4-Wide SIMD `Bvh4` (`src/scene/bvh4.{hpp,cpp}`)
- **Linear-time collapse:** Collapses the Binned-SAH binary `Bvh` top-down by greedily expanding the largest-surface-area internal child until up to 4 children fill each node (`~0.05 ms` for 1,000 objects).
- **128-byte `Bvh4Node` (exactly 2× 64B / 1× 128B cache line):** Stores all 4 child AABBs in SoA layout (`minX[4], maxX[4], minY[4], maxY[4], minZ[4], maxZ[4]`, `child[4]`, `leafCount[4]`, `validMask`), cutting tree depth in half (`log_4 N`: depth 6 for 1,001 objects, depth 7 for 2,501, depth 8 for 10,001).
- **1-lane & 2-lane fast paths:** Deep in the tree most rays hit only 1 or 2 lanes; `traverseClosest` handles 1-hit directly with zero sort overhead and 2-hit with a single swap before falling back to a 3–4 element inline sort.

---

## 4. Portable 4-Wide SIMD (`src/core/simd.hpp`)

Zero-dependency header targeting **ARM64 NEON** (`<arm_neon.h>`), **x86-64 SSE2** (`<emmintrin.h>`), and a clean 16-byte aligned scalar fallback elsewhere:

- **`Float4`:** Unified `+`, `-`, `*`, `fma` (`vfmaq_f32` → single ARM64 `fmla.4s` instruction), `min`, `max`, and `movemaskLe`.
- **`intersect4Aabbs` + explicit `validMask` (avoiding an IEEE-754 sentinel trap):**
  - *Pitfall avoided:* Using inverted `min = +inf, max = -inf` for unused lanes breaks under symmetric `min(tx0, tx1) / max(tx0, tx1)` slab math because `[+inf, -inf]` swaps into `[-inf, +inf]` and hits *every* ray! Instead, empty lanes store finite `0.0f` and `hitMask` is masked by `validMask` in 1 integer `AND` cycle — zero `Inf`, zero `NaN`, identical across NEON, SSE2, and scalar.
- **4-wide SIMD film splatting:** `LocalSplatPixel` (`alignas(16) {r, g, b, w}`) accumulates filter taps with a single `Float4::fma(sampleRgba, Float4::splat(w), acc)`.

---

## 5. Ray, Primitive & Shading Math Optimizations

### Unnormalized Local Rays & 3×4 Affine Inverse (`src/scene/primitive.cpp`, `scene_snapshot.cpp`)
- Transforming `worldRay` into canonical unit local space using compact `invLinear * origin + invTranslation` and `invLinear * dir` **without** normalizing `localRay.dir` preserves exact world-space `t` directly — removing a `dot + sqrt + 3× div` from every candidate primitive test and deferring `normalMatrix * localNormal` strictly to the single winning closest hit.
- All 5 primitive tolerances (`Sphere`, `Box`, `Cylinder`, `Cone`, `Plane`) are written scale-invariantly in terms of `dirLenSq`, with dedicated shadow-only intersectors that skip normal computation.

### Far-Origin Numerical Precision & Zero-`sqrt` Unit Normals (`src/scene/primitive.cpp`)
- **Cancellation-free quadratics:** Hearn & Baker closest-approach discriminant for `Sphere` and 2D XZ closest-approach for `Cylinder` (eliminating float32 cancellation even at `z = 4096`), plus double-precision (CPU) / closest-approach origin-shifted FP32 (Metal GPU) for `Cone`.
- **Analytic zero-`sqrt` canonical normals:**
  - **Unit Sphere (`R = 0.5`):** outward normal is `p * 2.0f` (0 `dot`, 0 `sqrt`, 0 `div`).
  - **Unit Cylinder side (`R = 0.5`):** outward normal is `{2x, 0, 2z}` (0 `sqrt`, 0 `div`).
  - **Unit Cone side (`slope = 0.5`):** since \(r = 0.5(0.5 - y)\) and \(|(p_x, 0.5r, p_z)| = r\sqrt{5}/2\), outward normal is \(\{\frac{2}{\sqrt{5}\,r} p_x,\; \frac{1}{\sqrt{5}},\; \frac{2}{\sqrt{5}\,r} p_z\}\) — eliminating **both** `std::sqrt` calls.
- **Unit `reflect` / `refract`:** Skips redundant `glm::normalize()` on algebraically unit-length reflection and Snell refraction directions.

### Eliminating Hot-Path Transcendentals & Libm Calls
- **Hardware `fastInvSqrt` (`src/core/simd.hpp`):** Modern register-native successor to Quake III's `0x5f3759df` (which stalls modern FP↔Int pipelines): uses ARM64 `vrsqrtes_f32 + vrsqrtss_f32` and x86-64 `_mm_rsqrt_ss` + 1 Newton step (`< 5e-5` relative error, 100% in FP registers).
- **Zero-libm Blinn-Phong specular:** `SceneSnapshot` precomputes `uint16_t intShininess`; integer exponents (e.g., `32, 64, 96, 128, 256`) evaluate exact binary exponentiation `powInt` (`6 fmuls` for \(x^{64}\)), while fractional exponents use a C++20 `std::bit_cast` range-reduced IEEE-754 `log2`/`exp2` minimax polynomial (`fastPowUnit`, `< 2e-5` error) and `fastExpNeg` handles exponential distance fog.
- **L1-resident Lookup Tables (`whitted_cpu_engine.cpp`, `framebuffer.cpp`):**
  - `SkyLut` (512 entries): eliminates `pow(y, 0.55) + exp(-9|y|)` on tens of millions of sky-miss rays.
  - `FilterLut` (512 entries, 2 KB): eliminates Blackman-Harris `3× cos()` (`+61%` penalty previously) and Gaussian `exp()` per sample tap.
  - `linearToSrgb8` (4096-entry `sqrt`-indexed LUT): since \(x^{1/2.4} = (\sqrt{x})^{1/1.2}\) is nearly linear in \(\sqrt{x}\), linear interpolation error is `< 5e-7` (`< 0.00013` of 1 sRGB LSB) with zero `std::powf` calls.
- **Squared Welford SEM:** Adaptive convergence compares `variance < (threshold * max(meanLum, 0.05))² * lumCount` — zero `sqrt`, zero `fdiv`.
- **Precompiled scene state & compiler flags:** `CompiledLight` caches world directions/radiance (zero per-hit Euler/quaternion trig); Release enables CMake **IPO/LTO** + `GLM_FORCE_INLINE` so hot intersectors inline across `rs_scene` and `rs_render_whitted`.

---

## 6. Sampling Quality, Memory & Lock-Free Concurrency

- **PBRT-style Film-Tile Splatting ([PR #16](https://github.com/tinybit/RaySplitter/pull/16)):** Replaced naive per-pixel gather (which cancelled Mitchell-Netravali negative sharpening lobes to near-zero `weightSum` under adaptive sampling, creating random neon/black speckles) with true film-tile splatting — zero speckles across 7.72 MP while preserving genuine negative sharpening lobes.
- **Zero-Atomic `TileSeamStorage` + Streaming Fixed-SPP ([PR #18](https://github.com/tinybit/RaySplitter/pull/18)–[#19](https://github.com/tinybit/RaySplitter/pull/19)):** Replaced a 247 MB global atomic splat buffer with compact per-tile border/halo rings (~30 MB at 7.72 MP, freed on finish) and tight `ceil(r - 0.5)` padding (`pad = 1` for `r = 1.5`). Fixed-SPP renders stream directly into tile splat buffers with zero per-pixel sample-vector heap allocations.
- **2-Pass Neighbor-Contrast Adaptive Refinement ([PR #19](https://github.com/tinybit/RaySplitter/pull/19)):** Within each tile, Pass 1A runs Welford per-pixel convergence; Pass 1B detects high-contrast neighbor luminance jumps and forces refinement on thin sub-pixel silhouettes that might otherwise early-stop.
- **Lock-Free `Framebuffer` Worker Path ([PR #22](https://github.com/tinybit/RaySplitter/pull/22)):**
  - Replaced `std::shared_mutex` (which wraps an internal `std::mutex` + shared reader counter in LLVM `libc++`) with a **32-stripe `alignas(128)` `StripedRwGate`** (Dekker `seq_cst` pair) so all 18 workers commit tiles touching only their own core-local cache line.
  - Packed all 4 dirty bounding-box coordinates `(minX, minY, maxX, maxY)` into a **single 64-bit `std::atomic<uint64_t> m_dirtyBox`** for tear-free single-CAS expansion and atomic claim/reset.
  - *Important measurement lesson:* Testing per-pixel `std::atomic<float>[]` + `std::atomic<uint32_t>[]` backing caused a **`+19 ms` (+38%) regression on Metal GPU** because LLVM refuses to auto-vectorize `std::atomic` stores (turning two 400 GB/s NEON `std::memcpy` calls into 30.8M scalar stores). Keeping plain contiguous `std::vector` backing behind `StripedRwGate` + 64-bit `m_dirtyBox` preserved **both** zero `shared_mutex` contention and full SIMD `memcpy` bandwidth.
- **Dirty Sub-Rect GPU Uploads & Zero Per-Frame UI Copies ([PR #18](https://github.com/tinybit/RaySplitter/pull/18)–[#19](https://github.com/tinybit/RaySplitter/pull/19)):** `Framebuffer::copyDirtyRgba8` + `OpenGLBackend::updateImageTextureRegion` (`GL_UNPACK_ROW_LENGTH` + mipmapped `GL_LINEAR_MIPMAP_LINEAR`) upload only newly rendered tiles during live 4K/8K/16K progressive previews, `Framebuffer::resizeAndClear` eliminates double allocation fills, and `RenderPanel`/`InspectorPanel` eliminated 37 per-frame whole-`Scene` deep copies.

---

## 7. Native Apple Metal GPU Compute Engine (`whitted_metal_gpu`)

Implemented in `src/render/engines/whitted_metal/` behind the exact same `IRenderEngine` seam (compiled strictly on `APPLE`; Linux and Windows stay cleanly unaffected):

- **Iterative Whitted Shading Stack:** Metal forbids general recursion; `shadeRayIterative` uses a compact 16-entry register `RayWorkItem` stack carrying RGB `weight`, depth, and throughput. Per-segment exponential distance fog uses the exact linear recurrence \(W \cdot ((1 - f)\,\text{fogColor} + f \cdot \text{direct})\) with child branch weights scaled by \(f\) — algebraically identical to recursive `shadeRay`.
- **Standalone Embedded Shader (`cmake/embed_shader.cmake`):** Embeds `whitted_metal_shader.metal` at build time so `RaySplitter.app`, `raysplitter-cli`, and `rs_tests` run from any working directory without `.metallib` path fragility.
- **Process-Wide Cached Pipelines (`SharedMetalRuntime`):** Compiles `MTLComputePipelineState` once per process (`0 ms` recompile on subsequent renders).
- **Apple Silicon Unified Memory & Watchdog-Safe Strip Dispatch:** Packs 16-byte-aligned `GpuObject`, `GpuLight`, and `GpuBvhNode` directly into `MTLResourceStorageModeShared` buffers (zero PCIe copies) and dispatches horizontal strips sized to stay well under macOS's GPU watchdog even at 8K–16K, enabling live progressive updates and responsive cancellation.
- **SIMD-Group Atomic Reduction:** Each thread accumulates `localRays` / `localSamples` in registers and reduces across 32-thread SIMD-groups via hardware `simd_sum` before a single atomic add (`~512×` less atomic contention across 40 GPU cores).
- **Two-Pass Seam-Free Reconstruction & Zero-Conversion Commit:** `whittedTraceKernel` writes linear HDR to private GPU memory + direct strip resolve (final for `Box`/1 spp/heatmap, live preview otherwise); for `Mitchell`/`BlackmanHarris`/`Gaussian`/`Tent`, `whittedFilterResolveKernel` resolves the full frame with zero strip-boundary seams. `Framebuffer::writePreResolvedStrip` commits pre-tonemapped `packed_float3` + `uchar4` buffers via two contiguous `std::memcpy` calls (`< 1.5 ms` for 7.72 MP).

---

## 8. Shipped Mesh, Path Tracing & Apple Silicon Hardware RT Optimizations (Epics 3–6A)

Building directly on the analytic CPU/GPU foundation above, Epics 3, 4, and 6A shipped four major performance breakthroughs:

1. **Two-Level TLAS → Per-Mesh SIMD BLAS (`Epic 3`, PR [#33](https://github.com/tinybit/RaySplitter/pull/33)):**
   - Every unique `TriangleMesh` builds one shared binary SAH `Bvh blas` (Metal GPU) plus one 4-wide SIMD `Bvh4 blas4` with leaf-contiguous 4-wide SoA `Tri4Block` packets (`intersect4Triangles` in `src/core/simd.hpp` across ARM64 NEON / x86-64 SSE2). Duplicated instances share the exact same BLAS and GPU buffers at zero memory cost.
2. **Progressive Monte Carlo PBR Path Tracer (`Epic 4`, PR [#37](https://github.com/tinybit/RaySplitter/pull/37)):**
   - Watchdog-safe Metal GPU chunked strip dispatch (`kTargetPathsPerDispatch = 8M`, PR [#39](https://github.com/tinybit/RaySplitter/pull/39)), precomputed 2D-CDF HDRI importance sampling (`HdriImportanceTable`), Heitz VNDF GGX sampling, and path-space roughness regularization (`Filter Glossy`).
3. **Apple Silicon Hardware Ray Tracing (`Epic 6A`, PR [#45](https://github.com/tinybit/RaySplitter/pull/45)):**
   - `PathTracerMetalEngine` automatically engages **`MTLAccelerationStructure` + `metal::raytracing::intersector<triangle_data, instancing>`** whenever `[MTLDevice supportsRaytracing]` is true (with zero-error software BVH fallback on unsupported Macs/VMs).
   - **Cached per-mesh Hardware BLASes** keyed by `(MeshId, weak_ptr<TriangleMesh>)` inside `SharedPathTracerMetalRuntime` cut subsequent Live Preview / Fly Mode mesh BLAS rebuild time to **0 ms**.
   - **Hybrid Analytic + HW-RT Mesh TLAS:** Software BVH contains only non-mesh analytic primitives (`0` analytic traversal in pure-mesh scenes), while mesh instances run natively on dedicated Apple Silicon RT hardware.
   - **Measured Apple M5 Max Speedup (`Camera_01_4k.gltf`, 26,987 triangles, 9×4K PBR textures, `1280×720`, 6–10 bounces):**
     - `64 SPP` + SVGF denoise (cold CLI): `293.54 ms` (`542.7 MRays/s`, software BVH) → **`219.36 ms`** (**`726.2 MRays/s`**)
     - `256 SPP` + SVGF denoise (637.2M rays): **`380.34 ms`** (**`1.68 GRays/s`**)
     - `512 SPP` raw (1.275B rays, 10 bounces): **`604.16 ms`** (**`2.11 GRays/s`**)
     - `3456×2234` native Retina @ `2048 SPP` (65.3B rays, 16 bounces): **`72.88 s`** (`896.3 MRays/s` sustained)
4. **Zero-Overhead Lazy G-Buffer AOVs & SVGF Variance-Guided Denoiser (`Epic 6A`, PR [#45](https://github.com/tinybit/RaySplitter/pull/45)):**
   - First-hit Albedo, World-Normal, and Per-Pixel Perceptual Variance (`Var(Y) / N`) buffers allocate strictly when `enableDenoise == true` (`0` bytes and `if constexpr` zero branches when off).
   - `Framebuffer::applyEdgePreservingDenoise` uses 5-multiply `nDot^32` normal stopping (zero `std::pow`), 3×3 Gaussian variance prefiltering, exact per-pass variance propagation, and a fast zero-blur identity exit on converged pixels (`stdErr < 1e-4`).

---

## 9. Next Optimization Frontier

1. **Hardware RT for `WhittedMetalEngine`:** Reuse the cached `MTLAccelerationStructure` mesh BLAS pattern for multi-million-triangle Whitted renders.
2. **Metal Compute SVGF Denoiser Pass:** Move the multithreaded CPU 5×5 À-Trous filter directly onto Metal compute for sub-2 ms 4K/Retina live denoising without CPU round-trips.
3. **Wavefront Path Tracing & Stream Compaction:** Separate ray generation, intersection, material evaluation, and shadow rays into sorted GPU queues for mega-scene coherence.
4. **Optional x86-64 AVX2 / `Bvh8` & Vulkan GPU Ray Tracing (`VK_KHR_ray_tracing_pipeline`):** Hardware RT parity on Linux and Windows desktops.
