#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>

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
#endif
};

/// Structure-of-Arrays packet of 4 AABBs tested simultaneously via 4-wide SIMD.
/// `validMask` has bit `i` set for each populated lane (empty lanes hold finite `0.0f` bounds).
struct alignas(32) Aabb4Block {
    alignas(16) float minX[4];
    alignas(16) float maxX[4];
    alignas(16) float minY[4];
    alignas(16) float maxY[4];
    alignas(16) float minZ[4];
    alignas(16) float maxZ[4];
    uint32_t validMask = 0u;
};

/// Intersects one ray against 4 SoA AABBs simultaneously using 4-wide SIMD (NEON/SSE2).
/// Returns a 4-bit hit mask masked by `validMask` (bit `i` = lane `i` hit) and writes entry
/// distances to `outTNear`.
[[nodiscard]] inline uint32_t intersect4Aabbs(const glm::vec3& origin, const glm::vec3& invDir,
                                              uint8_t zeroAxisMask, const float* minX,
                                              const float* maxX, const float* minY,
                                              const float* maxY, const float* minZ,
                                              const float* maxZ, uint32_t validMask, float tMin,
                                              float tMax, float outTNear[4]) noexcept {
    // PBRT v4 watertightness factor for float32 slab arithmetic: 1 + 2*gamma(3).
    constexpr float kRobustExitPad = 1.00000024f;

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
        return Float4::movemaskLe(tEnter, tExit * Float4::splat(kRobustExitPad)) & validMask;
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
            if (tEnter > tExit * kRobustExitPad) {
                hit = false;
                break;
            }
        }
        outTNear[lane] = tEnter;
        if (hit && tEnter <= tExit * kRobustExitPad) {
            mask |= (1u << lane);
        }
    }
    return mask;
}

} // namespace rs::core::simd
