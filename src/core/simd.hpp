#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <limits>

#if defined(__aarch64__) || defined(_M_ARM64)
#define RS_SIMD_NEON 1
#include <arm_neon.h>
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define RS_SIMD_SSE2 1
#include <emmintrin.h>
#else
#define RS_SIMD_SCALAR 1
#endif

namespace rs::core::simd {

/// Portable 4-wide single-precision SIMD vector backed by ARM64 NEON (`float32x4_t`), x86-64 SSE2
/// (`__m128`), or a clean 16-byte aligned scalar array fallback.
struct Float4 {
#if defined(RS_SIMD_NEON)
    float32x4_t v;

    [[nodiscard]] static inline Float4 splat(float x) noexcept { return Float4{vdupq_n_f32(x)}; }
    [[nodiscard]] static inline Float4 set(float x, float y, float z, float w) noexcept {
        alignas(16) const float arr[4] = {x, y, z, w};
        return Float4{vld1q_f32(arr)};
    }
    [[nodiscard]] static inline Float4 load(const float* ptr) noexcept {
        return Float4{vld1q_f32(ptr)};
    }
    inline void store(float* ptr) const noexcept { vst1q_f32(ptr, v); }

    [[nodiscard]] inline Float4 operator+(Float4 rhs) const noexcept {
        return Float4{vaddq_f32(v, rhs.v)};
    }
    [[nodiscard]] inline Float4 operator-(Float4 rhs) const noexcept {
        return Float4{vsubq_f32(v, rhs.v)};
    }
    [[nodiscard]] inline Float4 operator*(Float4 rhs) const noexcept {
        return Float4{vmulq_f32(v, rhs.v)};
    }
    [[nodiscard]] inline Float4 operator/(Float4 rhs) const noexcept {
        return Float4{vdivq_f32(v, rhs.v)};
    }
    [[nodiscard]] static inline Float4 abs(Float4 a) noexcept { return Float4{vabsq_f32(a.v)}; }
    [[nodiscard]] static inline Float4 fma(Float4 a, Float4 b, Float4 c) noexcept {
        return Float4{vfmaq_f32(c.v, a.v, b.v)};
    }
    [[nodiscard]] static inline Float4 min(Float4 a, Float4 b) noexcept {
        return Float4{vminq_f32(a.v, b.v)};
    }
    [[nodiscard]] static inline Float4 max(Float4 a, Float4 b) noexcept {
        return Float4{vmaxq_f32(a.v, b.v)};
    }
    [[nodiscard]] static inline uint32_t movemaskLe(Float4 a, Float4 b) noexcept {
        const uint32x4_t cmp = vcleq_f32(a.v, b.v);
        static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
        const uint32x4_t masked = vandq_u32(cmp, vld1q_u32(kBits));
        return vaddvq_u32(masked);
    }
    [[nodiscard]] static inline uint32_t movemaskGe(Float4 a, Float4 b) noexcept {
        const uint32x4_t cmp = vcgeq_f32(a.v, b.v);
        static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
        const uint32x4_t masked = vandq_u32(cmp, vld1q_u32(kBits));
        return vaddvq_u32(masked);
    }
    [[nodiscard]] static inline uint32_t movemaskGt(Float4 a, Float4 b) noexcept {
        const uint32x4_t cmp = vcgtq_f32(a.v, b.v);
        static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
        const uint32x4_t masked = vandq_u32(cmp, vld1q_u32(kBits));
        return vaddvq_u32(masked);
    }
    [[nodiscard]] static inline Float4 selectGt(Float4 a, Float4 b, Float4 ifTrue,
                                                Float4 ifFalse) noexcept {
        return Float4{vbslq_f32(vcgtq_f32(a.v, b.v), ifTrue.v, ifFalse.v)};
    }

#elif defined(RS_SIMD_SSE2)
    __m128 v;

    [[nodiscard]] static inline Float4 splat(float x) noexcept { return Float4{_mm_set1_ps(x)}; }
    [[nodiscard]] static inline Float4 set(float x, float y, float z, float w) noexcept {
        return Float4{_mm_set_ps(w, z, y, x)};
    }
    [[nodiscard]] static inline Float4 load(const float* ptr) noexcept {
        return Float4{_mm_loadu_ps(ptr)};
    }
    inline void store(float* ptr) const noexcept { _mm_storeu_ps(ptr, v); }

    [[nodiscard]] inline Float4 operator+(Float4 rhs) const noexcept {
        return Float4{_mm_add_ps(v, rhs.v)};
    }
    [[nodiscard]] inline Float4 operator-(Float4 rhs) const noexcept {
        return Float4{_mm_sub_ps(v, rhs.v)};
    }
    [[nodiscard]] inline Float4 operator*(Float4 rhs) const noexcept {
        return Float4{_mm_mul_ps(v, rhs.v)};
    }
    [[nodiscard]] inline Float4 operator/(Float4 rhs) const noexcept {
        return Float4{_mm_div_ps(v, rhs.v)};
    }
    [[nodiscard]] static inline Float4 abs(Float4 a) noexcept {
        const __m128 signMask = _mm_set1_ps(-0.0f);
        return Float4{_mm_andnot_ps(signMask, a.v)};
    }
    [[nodiscard]] static inline Float4 fma(Float4 a, Float4 b, Float4 c) noexcept {
        return Float4{_mm_add_ps(_mm_mul_ps(a.v, b.v), c.v)};
    }
    [[nodiscard]] static inline Float4 min(Float4 a, Float4 b) noexcept {
        return Float4{_mm_min_ps(a.v, b.v)};
    }
    [[nodiscard]] static inline Float4 max(Float4 a, Float4 b) noexcept {
        return Float4{_mm_max_ps(a.v, b.v)};
    }
    [[nodiscard]] static inline uint32_t movemaskLe(Float4 a, Float4 b) noexcept {
        return static_cast<uint32_t>(_mm_movemask_ps(_mm_cmple_ps(a.v, b.v)));
    }
    [[nodiscard]] static inline uint32_t movemaskGe(Float4 a, Float4 b) noexcept {
        return static_cast<uint32_t>(_mm_movemask_ps(_mm_cmpge_ps(a.v, b.v)));
    }
    [[nodiscard]] static inline uint32_t movemaskGt(Float4 a, Float4 b) noexcept {
        return static_cast<uint32_t>(_mm_movemask_ps(_mm_cmpgt_ps(a.v, b.v)));
    }
    [[nodiscard]] static inline Float4 selectGt(Float4 a, Float4 b, Float4 ifTrue,
                                                Float4 ifFalse) noexcept {
        const __m128 mask = _mm_cmpgt_ps(a.v, b.v);
        return Float4{_mm_or_ps(_mm_and_ps(mask, ifTrue.v), _mm_andnot_ps(mask, ifFalse.v))};
    }

#else
    alignas(16) float v[4];

    [[nodiscard]] static inline Float4 splat(float x) noexcept { return Float4{{x, x, x, x}}; }
    [[nodiscard]] static inline Float4 set(float x, float y, float z, float w) noexcept {
        return Float4{{x, y, z, w}};
    }
    [[nodiscard]] static inline Float4 load(const float* ptr) noexcept {
        return Float4{{ptr[0], ptr[1], ptr[2], ptr[3]}};
    }
    inline void store(float* ptr) const noexcept {
        ptr[0] = v[0];
        ptr[1] = v[1];
        ptr[2] = v[2];
        ptr[3] = v[3];
    }

    [[nodiscard]] inline Float4 operator+(Float4 rhs) const noexcept {
        return Float4{{v[0] + rhs.v[0], v[1] + rhs.v[1], v[2] + rhs.v[2], v[3] + rhs.v[3]}};
    }
    [[nodiscard]] inline Float4 operator-(Float4 rhs) const noexcept {
        return Float4{{v[0] - rhs.v[0], v[1] - rhs.v[1], v[2] - rhs.v[2], v[3] - rhs.v[3]}};
    }
    [[nodiscard]] inline Float4 operator*(Float4 rhs) const noexcept {
        return Float4{{v[0] * rhs.v[0], v[1] * rhs.v[1], v[2] * rhs.v[2], v[3] * rhs.v[3]}};
    }
    [[nodiscard]] inline Float4 operator/(Float4 rhs) const noexcept {
        return Float4{{v[0] / rhs.v[0], v[1] / rhs.v[1], v[2] / rhs.v[2], v[3] / rhs.v[3]}};
    }
    [[nodiscard]] static inline Float4 abs(Float4 a) noexcept {
        return Float4{{std::abs(a.v[0]), std::abs(a.v[1]), std::abs(a.v[2]), std::abs(a.v[3])}};
    }
    [[nodiscard]] static inline Float4 fma(Float4 a, Float4 b, Float4 c) noexcept {
        return Float4{{a.v[0] * b.v[0] + c.v[0], a.v[1] * b.v[1] + c.v[1], a.v[2] * b.v[2] + c.v[2],
                       a.v[3] * b.v[3] + c.v[3]}};
    }
    [[nodiscard]] static inline Float4 min(Float4 a, Float4 b) noexcept {
        return Float4{{std::min(a.v[0], b.v[0]), std::min(a.v[1], b.v[1]), std::min(a.v[2], b.v[2]),
                       std::min(a.v[3], b.v[3])}};
    }
    [[nodiscard]] static inline Float4 max(Float4 a, Float4 b) noexcept {
        return Float4{{std::max(a.v[0], b.v[0]), std::max(a.v[1], b.v[1]), std::max(a.v[2], b.v[2]),
                       std::max(a.v[3], b.v[3])}};
    }
    [[nodiscard]] static inline uint32_t movemaskLe(Float4 a, Float4 b) noexcept {
        uint32_t mask = 0u;
        for (int i = 0; i < 4; ++i) {
            if (a.v[i] <= b.v[i]) {
                mask |= (1u << i);
            }
        }
        return mask;
    }
    [[nodiscard]] static inline uint32_t movemaskGe(Float4 a, Float4 b) noexcept {
        uint32_t mask = 0u;
        for (int i = 0; i < 4; ++i) {
            if (a.v[i] >= b.v[i]) {
                mask |= (1u << i);
            }
        }
        return mask;
    }
    [[nodiscard]] static inline uint32_t movemaskGt(Float4 a, Float4 b) noexcept {
        uint32_t mask = 0u;
        for (int i = 0; i < 4; ++i) {
            if (a.v[i] > b.v[i]) {
                mask |= (1u << i);
            }
        }
        return mask;
    }
    [[nodiscard]] static inline Float4 selectGt(Float4 a, Float4 b, Float4 ifTrue,
                                                Float4 ifFalse) noexcept {
        return Float4{{a.v[0] > b.v[0] ? ifTrue.v[0] : ifFalse.v[0],
                       a.v[1] > b.v[1] ? ifTrue.v[1] : ifFalse.v[1],
                       a.v[2] > b.v[2] ? ifTrue.v[2] : ifFalse.v[2],
                       a.v[3] > b.v[3] ? ifTrue.v[3] : ifFalse.v[3]}};
    }
#endif
};

/// Structure-of-Arrays packet of 4 AABBs tested simultaneously via 4-wide SIMD.
/// `validMask` has bit `i` set for each populated lane (empty lanes hold finite `0.0f` bounds).
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct alignas(32) Aabb4Block {
    alignas(16) float minX[4];
    alignas(16) float maxX[4];
    alignas(16) float minY[4];
    alignas(16) float maxY[4];
    alignas(16) float minZ[4];
    alignas(16) float maxZ[4];
    uint32_t validMask = 0u;
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

/// PBRT v4 watertightness error margin for float32 slab arithmetic: >= 2 * gamma(3) (~3.58e-7f).
inline constexpr float kSlabExitPadEps = 4.8e-7f;

/// Intersects one ray against 4 SoA AABBs simultaneously using 4-wide SIMD (NEON/SSE2).
/// Returns a 4-bit hit mask masked by `validMask` (bit `i` = lane `i` hit) and writes entry
/// distances to `outTNear`.
[[nodiscard]] inline uint32_t intersect4Aabbs(const glm::vec3& origin, const glm::vec3& invDir,
                                              uint8_t zeroAxisMask, const float* minX,
                                              const float* maxX, const float* minY,
                                              const float* maxY, const float* minZ,
                                              const float* maxZ, uint32_t validMask, float tMin,
                                              float tMax, float outTNear[4]) noexcept {
    if ((zeroAxisMask & 0x80u) != 0u || validMask == 0u || !std::isfinite(origin.x) ||
        !std::isfinite(origin.y) || !std::isfinite(origin.z) || !std::isfinite(invDir.x) ||
        !std::isfinite(invDir.y) || !std::isfinite(invDir.z) || !std::isfinite(tMin) ||
        std::isnan(tMax) || tMin > tMax) {
        return 0u;
    }

    constexpr float kMaxFinite = std::numeric_limits<float>::max();

    if (zeroAxisMask == 0u) {
        const Float4 ox = Float4::splat(origin.x);
        const Float4 oy = Float4::splat(origin.y);
        const Float4 oz = Float4::splat(origin.z);
        const Float4 ix = Float4::splat(invDir.x);
        const Float4 iy = Float4::splat(invDir.y);
        const Float4 iz = Float4::splat(invDir.z);

        const Float4 tx0 = (Float4::load(minX) - ox) * ix;
        const Float4 tx1 = (Float4::load(maxX) - ox) * ix;
        const Float4 ty0 = (Float4::load(minY) - oy) * iy;
        const Float4 ty1 = (Float4::load(maxY) - oy) * iy;
        const Float4 tz0 = (Float4::load(minZ) - oz) * iz;
        const Float4 tz1 = (Float4::load(maxZ) - oz) * iz;

        Float4 tEnter = Float4::splat(tMin);
        Float4 tExit = Float4::splat(tMax);

        tEnter = Float4::max(tEnter, Float4::min(tx0, tx1));
        tExit = Float4::min(tExit, Float4::max(tx0, tx1));

        tEnter = Float4::max(tEnter, Float4::min(ty0, ty1));
        tExit = Float4::min(tExit, Float4::max(ty0, ty1));

        tEnter = Float4::max(tEnter, Float4::min(tz0, tz1));
        tExit = Float4::min(tExit, Float4::max(tz0, tz1));

        tEnter.store(outTNear);
        // Symmetric exit padding expands both positive and negative tExit intervals outward;
        // rejecting tEnter > FLT_MAX eliminates +Inf <= +Inf false hits when tMax == +Inf.
        const Float4 paddedExit =
            Float4::fma(Float4::abs(tExit), Float4::splat(kSlabExitPadEps), tExit);
        return Float4::movemaskLe(tEnter, paddedExit) &
               Float4::movemaskLe(tEnter, Float4::splat(kMaxFinite)) & validMask;
    }

    // Exact NaN-free fallback for cardinal axis-parallel rays.
    uint32_t mask = 0u;
    for (int lane = 0; lane < 4; ++lane) {
        if ((validMask & (1u << lane)) == 0u) {
            outTNear[lane] = tMax;
            continue;
        }
        float tEnter = tMin;
        float tExit = tMax;
        const float bMin[3] = {minX[lane], minY[lane], minZ[lane]};
        const float bMax[3] = {maxX[lane], maxY[lane], maxZ[lane]};
        bool hit = true;
        for (int axis = 0; axis < 3; ++axis) {
            if ((zeroAxisMask & static_cast<uint8_t>(1u << axis)) != 0u) {
                if (origin[axis] < bMin[axis] || origin[axis] > bMax[axis]) {
                    hit = false;
                    break;
                }
                continue;
            }
            const float t0 = (bMin[axis] - origin[axis]) * invDir[axis];
            const float t1 = (bMax[axis] - origin[axis]) * invDir[axis];
            tEnter = std::max(tEnter, std::min(t0, t1));
            tExit = std::min(tExit, std::max(t0, t1));
            const float paddedExit = tExit + std::abs(tExit) * kSlabExitPadEps;
            if (!(tEnter <= paddedExit) || tEnter > kMaxFinite) {
                hit = false;
                break;
            }
        }
        outTNear[lane] = tEnter;
        const float finalPaddedExit = tExit + std::abs(tExit) * kSlabExitPadEps;
        if (hit && tEnter <= finalPaddedExit && tEnter <= kMaxFinite) {
            mask |= (1u << lane);
        }
    }
    return mask;
}

/// Structure-of-Arrays packet of 4 triangles tested simultaneously via 4-wide SIMD Möller-Trumbore.
/// Stores `v0`, `e1 = v1 - v0`, and `e2 = v2 - v0` precomputed for minimal register pressure.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct alignas(64) Tri4Block {
    alignas(16) float v0x[4]{};
    alignas(16) float v0y[4]{};
    alignas(16) float v0z[4]{};
    alignas(16) float e1x[4]{};
    alignas(16) float e1y[4]{};
    alignas(16) float e1z[4]{};
    alignas(16) float e2x[4]{};
    alignas(16) float e2y[4]{};
    alignas(16) float e2z[4]{};
    uint32_t triIndex[4]{};
    uint32_t validMask = 0u;
    uint32_t padding[3]{};
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

/// Intersects one ray (unnormalized direction allowed) against 4 SoA triangles simultaneously
/// using 4-wide SIMD Möller-Trumbore (ARM64 NEON / x86-64 SSE2 / scalar fallback).
/// Returns a 4-bit hit mask masked by `block.validMask` and writes `(outT, outU, outV)` per lane.
[[nodiscard]] inline uint32_t intersect4Triangles(const glm::vec3& origin, const glm::vec3& dir,
                                                  const Tri4Block& block, float tMin, float tMax,
                                                  float outT[4], float outU[4],
                                                  float outV[4]) noexcept {
    if (block.validMask == 0u || !std::isfinite(origin.x) || !std::isfinite(origin.y) ||
        !std::isfinite(origin.z) || !std::isfinite(dir.x) || !std::isfinite(dir.y) ||
        !std::isfinite(dir.z) || !std::isfinite(tMin) || std::isnan(tMax) || tMin > tMax) {
        return 0u;
    }

    constexpr float kMinAbsDet = 1e-30f;
    constexpr float kBaryEps = 1e-6f;
    constexpr float kMaxFinite = std::numeric_limits<float>::max();

    const Float4 ox = Float4::splat(origin.x);
    const Float4 oy = Float4::splat(origin.y);
    const Float4 oz = Float4::splat(origin.z);
    const Float4 dx = Float4::splat(dir.x);
    const Float4 dy = Float4::splat(dir.y);
    const Float4 dz = Float4::splat(dir.z);

    const Float4 e1x = Float4::load(block.e1x);
    const Float4 e1y = Float4::load(block.e1y);
    const Float4 e1z = Float4::load(block.e1z);
    const Float4 e2x = Float4::load(block.e2x);
    const Float4 e2y = Float4::load(block.e2y);
    const Float4 e2z = Float4::load(block.e2z);

    // Scale-relative determinant epsilon handles small-unit meshes cleanly while still rejecting
    // collinear zero-area triangles under FMA rounding.
    const float maxAbsD = std::max({std::abs(dir.x), std::abs(dir.y), std::abs(dir.z)});
    const Float4 maxAbsE1 =
        Float4::max(Float4::max(Float4::abs(e1x), Float4::abs(e1y)), Float4::abs(e1z));
    const Float4 maxAbsE2 =
        Float4::max(Float4::max(Float4::abs(e2x), Float4::abs(e2y)), Float4::abs(e2z));
    const Float4 detScale = (maxAbsE1 * Float4::splat(1e-3f)) * (maxAbsE2 * Float4::splat(5e-4f)) *
                            Float4::splat(maxAbsD);
    const Float4 detEps = Float4::max(Float4::splat(kMinAbsDet), detScale);

    // pvec = cross(dir, e2)
    const Float4 px = dy * e2z - dz * e2y;
    const Float4 py = dz * e2x - dx * e2z;
    const Float4 pz = dx * e2y - dy * e2x;

    // det = dot(e1, pvec)
    const Float4 det = Float4::fma(e1x, px, Float4::fma(e1y, py, e1z * pz));
    const Float4 absDet = Float4::abs(det);
    const Float4 maxFiniteVec = Float4::splat(kMaxFinite);
    uint32_t mask = block.validMask & Float4::movemaskGt(absDet, detEps) &
                    Float4::movemaskLe(absDet, maxFiniteVec);
    if (mask == 0u) {
        return 0u;
    }

    // Safe denominator prevents 0/0 NaNs in inactive/degenerate lanes.
    const Float4 safeDet = Float4::selectGt(absDet, detEps, det, Float4::splat(1.0f));
    const Float4 invDet = Float4::splat(1.0f) / safeDet;

    // tvec = origin - v0
    const Float4 tx = ox - Float4::load(block.v0x);
    const Float4 ty = oy - Float4::load(block.v0y);
    const Float4 tz = oz - Float4::load(block.v0z);

    const Float4 u = Float4::fma(tx, px, Float4::fma(ty, py, tz * pz)) * invDet;
    const Float4 negEps = Float4::splat(-kBaryEps);
    const Float4 onePlusEps = Float4::splat(1.0f + kBaryEps);
    mask &= Float4::movemaskGe(u, negEps) & Float4::movemaskLe(u, onePlusEps);
    if (mask == 0u) {
        return 0u;
    }

    // qvec = cross(tvec, e1)
    const Float4 qx = ty * e1z - tz * e1y;
    const Float4 qy = tz * e1x - tx * e1z;
    const Float4 qz = tx * e1y - ty * e1x;

    const Float4 v = Float4::fma(dx, qx, Float4::fma(dy, qy, dz * qz)) * invDet;
    mask &= Float4::movemaskGe(v, negEps) & Float4::movemaskLe(u + v, onePlusEps);
    if (mask == 0u) {
        return 0u;
    }

    const Float4 t = Float4::fma(e2x, qx, Float4::fma(e2y, qy, e2z * qz)) * invDet;
    const float clampedTMax = std::min(tMax, kMaxFinite);
    mask &= Float4::movemaskGe(t, Float4::splat(tMin)) &
            Float4::movemaskLe(t, Float4::splat(clampedTMax));
    if (mask == 0u) {
        return 0u;
    }

    t.store(outT);
    u.store(outU);
    v.store(outV);
    return mask;
}

/// Hardware-accelerated inverse square root (`1 / sqrt(x)`) for positive finite `x`:
/// the modern successor to Quake III's `0x5f3759df` that stays 100% inside FP registers with no
/// FP<->Int stall. Uses ARM64 `vrsqrtes_f32` + 1 `vrsqrtss_f32` Newton step (~17-bit precision,
/// < 2e-5 relative error) and x86-64 `_mm_rsqrt_ss` + 1 Newton step (~23-bit precision).
[[nodiscard]] inline float fastInvSqrt(float x) noexcept {
#if defined(RS_SIMD_NEON)
    float y = vrsqrtes_f32(x);
    y *= vrsqrtss_f32(x * y, y);
    return y;
#elif defined(RS_SIMD_SSE2)
    const __m128 vx = _mm_set_ss(x);
    const __m128 vy = _mm_rsqrt_ss(vx);
    const __m128 half = _mm_set_ss(0.5f);
    const __m128 three = _mm_set_ss(3.0f);
    // y = y * 0.5 * (3 - (x * y) * y) — associate (x * y) first to prevent y * y overflow/underflow
    const __m128 xyy = _mm_mul_ss(_mm_mul_ss(vx, vy), vy);
    const __m128 refined = _mm_mul_ss(vy, _mm_mul_ss(half, _mm_sub_ss(three, xyy)));
    return _mm_cvtss_f32(refined);
#else
    return 1.0f / std::sqrt(x);
#endif
}

/// Normalizes a non-zero vector via `fastInvSqrt` (avoids `fsqrt` + `fdiv` latency).
[[nodiscard]] inline glm::vec3 fastNormalize(const glm::vec3& v) noexcept {
    return v * fastInvSqrt(glm::dot(v, v));
}

/// Exact integer binary exponentiation `x^n` for Blinn-Phong specular (`n >= 1`).
/// Avoids libm `_powf` (~35-45 cycles + register spills): e.g. `x^64` compiles to 6 `fmul`s.
[[nodiscard]] inline float powInt(float x, uint32_t n) noexcept {
    float result = 1.0f;
    while (n > 0u) {
        if ((n & 1u) != 0u) {
            result *= x;
        }
        n >>= 1u;
        x *= x;
    }
    return result;
}

/// Fast branchless `2^x` for `x <= 0` using IEEE-754 exponent construction (`std::bit_cast`) +
/// centered 5th-order polynomial on `f in [-0.5, +0.5]` (< 1e-6 relative error across [-126, 0]).
[[nodiscard]] inline float fastExp2NonPos(float x) noexcept {
    if (!std::isfinite(x)) {
        return (x > 0.0f) ? 1.0f : 0.0f;
    }
    if (x <= -126.0f) {
        return 0.0f;
    }
    if (x >= 0.0f) {
        return 1.0f;
    }
    const int32_t k = static_cast<int32_t>(std::floor(x + 0.5f));
    const float f = x - static_cast<float>(k); // f in [-0.5, +0.5]
    const float p =
        1.0f + f * (0.69314718f +
                    f * (0.24022651f + f * (0.05550411f + f * (0.00961813f + f * 0.00133336f))));
    const uint32_t expBits = static_cast<uint32_t>(k + 127) << 23u;
    return std::bit_cast<float>(expBits) * p;
}

/// Fast `exp(-x)` for `x >= 0` (e.g. exponential distance fog), avoiding libm `_expf`.
[[nodiscard]] inline float fastExpNeg(float x) noexcept {
    constexpr float kLog2E = 1.4426950408889634f;
    return fastExp2NonPos(-x * kLog2E);
}

/// Fast branchless `x^p` for `x in (0, 1]` and `p >= 0` (fractional Blinn-Phong shininess).
/// Uses `std::bit_cast` IEEE-754 `log2(x)` + `fastExp2NonPos(p * log2(x))` (< 5e-5 max error).
[[nodiscard]] inline float fastPowUnit(float x, float p) noexcept {
    if (!std::isfinite(x) || !std::isfinite(p) || x <= 0.0f) {
        return 0.0f;
    }
    if (p <= 0.0f || x >= 1.0f) {
        return 1.0f;
    }
    uint32_t bits = std::bit_cast<uint32_t>(x);
    int32_t expBias = 127;
    if (bits < 0x00800000u) {
        // Normalize subnormal inputs by scaling up by 2^23.
        x *= 8388608.0f;
        bits = std::bit_cast<uint32_t>(x);
        expBias = 150;
    }
    int32_t expInt = static_cast<int32_t>(bits >> 23u) - expBias;
    const uint32_t mantissaBits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m = std::bit_cast<float>(mantissaBits); // m in [1, 2)
    // Range-reduce m into [sqrt(0.5), sqrt(2)] so |u| <= 0.1716 (128x smaller residual error).
    if (m > 1.41421356f) {
        m *= 0.5f;
        ++expInt;
    }
    const float u = (m - 1.0f) / (m + 1.0f);
    const float u2 = u * u;
    const float log2m = 2.8853900817779268f * u * (1.0f + u2 * (0.33333333f + u2 * 0.2f));
    return fastExp2NonPos(p * (static_cast<float>(expInt) + log2m));
}

} // namespace rs::core::simd
