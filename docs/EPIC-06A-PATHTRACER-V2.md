# Epic 6A — Path Tracer v2: G-Buffer Albedo/Normal Denoiser & Apple Silicon Hardware RT

> **Status: Completed** (merged in [PR #45](https://github.com/tinybit/RaySplitter/pull/45))

## Overview
Upgrades both **`Path Tracer (CPU)`** and **`Path Tracer (Metal GPU)`** with two production ray-tracing breakthroughs:
1. **First-Hit G-Buffer Albedo & World-Normal Joint-Bilateral À-Trous Denoiser** (CPU + Metal GPU parity):
   - Captures anti-aliased per-pixel first-hit surface **Albedo**, perturbed **World-Space Shading Normal**, and **per-pixel perceptual luminance mean-variance (`Var(Y) / N`)** AOVs into optional striped `Framebuffer` auxiliary buffers (zero memory overhead when denoising is disabled).
   - Upgrades `Framebuffer::applyEdgePreservingDenoise(...)` to an **SVGF variance-guided joint-bilateral À-Trous filter** weighting every 5×5 tap by **`wSpatial × wColor(σ_pixel) × wNormal(nDot^32) × wAlbedo`** with 3×3 Gaussian variance prefiltering and exact per-pass variance propagation — aggressively cleaning 8–32 SPP Monte Carlo noise while automatically dialing down to zero blur on converged high-SPP (256–2048 SPP) lens glass, leather normal maps, and micro-detail.
2. **Apple Silicon Hardware Ray Tracing (`MTLAccelerationStructure` + `metal::raytracing::intersector`)** in `PathTracerMetalEngine`:
   - Automatically detects `[MTLDevice supportsRaytracing]` at runtime (enabled on Apple Silicon M1–M5 and hardware-RT GPUs, graceful zero-error software BVH fallback on unsupported Macs/VMs).
   - Builds and caches per-mesh **Hardware BLAS** (`MTLPrimitiveAccelerationStructureDescriptor` with opaque `MTLAccelerationStructureTriangleGeometryDescriptor`) keyed by `(MeshId, weak_ptr<TriangleMesh>)` inside `SharedPathTracerMetalRuntime` so Live Preview / Fly Mode reuses mesh BLASes in 0 ms across frames.
   - Builds a per-render **Hardware TLAS** (`MTLInstanceAccelerationStructureDescriptor`) for all `PrimitiveType::Mesh` instances while keeping mathematically exact analytic primitives (`Sphere`, `Box`, `Cylinder`, `Cone`, `Plane`) in a compact analytic-only BVH (skipped completely in pure-mesh scenes!).
   - Reconstructs exact local-space normals, tangents, front-face orientation, and UVs from hardware hit `(instance_id, primitive_id, triangle_barycentric_coord)` for 100% shading parity across positive and negative scaled mesh instances.
