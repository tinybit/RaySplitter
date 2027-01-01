#pragma once

#include "core/math.hpp"
#include "core/simd.hpp"
#include "scene/bvh.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace rs::scene {

/// 4-wide SIMD BVH node (128 bytes = 2 cache lines) with Structure-of-Arrays child bounds so a
/// single ARM64 NEON or x86-64 SSE2 test intersects all 4 children simultaneously.
///
/// Child slot encoding:
/// - `child[i] == kEmptySlot`: unused slot (bounds are inverted +inf..-inf so SIMD naturally
/// misses)
/// - `(child[i] & kLeafFlag) != 0`: leaf slot; `child[i] & ~kLeafFlag` is the offset into
///   `primitiveIndices()`, and `leafCount[i]` is the number of primitives (1..N).
/// - `(child[i] & kLeafFlag) == 0`: index of an internal `Bvh4Node` in `nodes()`.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct alignas(64) Bvh4Node {
    static constexpr uint32_t kEmptySlot = 0xFFFFFFFFu;
    static constexpr uint32_t kLeafFlag = 0x80000000u;

    alignas(16) float minX[4];
    alignas(16) float maxX[4];
    alignas(16) float minY[4];
    alignas(16) float maxY[4];
    alignas(16) float minZ[4];
    alignas(16) float maxZ[4];
    uint32_t child[4];
    uint16_t leafCount[4];
    uint32_t validMask;
    uint32_t reserved;
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
static_assert(sizeof(Bvh4Node) == 128, "Bvh4Node must stay 128 bytes (2 cache lines)");

struct Bvh4Stats {
    uint32_t primitiveCount = 0;
    uint32_t nodeCount = 0;
    uint32_t leafCount = 0;
    uint32_t maxDepth = 0;
    double buildTimeMs = 0.0;
};

/// 4-wide SIMD Bounding Volume Hierarchy collapsed from our Binned-SAH binary `Bvh`.
/// Cuts tree depth in half (~log_4 N) and tests 4 child AABBs per NEON/SSE instruction.
class Bvh4 {
public:
    Bvh4() = default;

    /// Collapses a built binary SAH `Bvh` into a cache-aligned 4-wide SIMD `Bvh4`.
    void buildFromBvh2(const Bvh& bvh2);

    void clear() noexcept;

    [[nodiscard]] bool empty() const noexcept { return m_nodes.empty(); }
    [[nodiscard]] const Bvh4Stats& stats() const noexcept { return m_stats; }
    [[nodiscard]] std::span<const Bvh4Node> nodes() const noexcept { return m_nodes; }
    [[nodiscard]] std::span<const uint32_t> primitiveIndices() const noexcept {
        return m_primitiveIndices;
    }

    /// Front-to-back 4-wide SIMD closest-hit traversal.
    /// `intersectLeafFn` must be callable as `void(uint32_t primitiveIndex, float& bestT)`.
    template <typename IntersectLeafFn>
    void traverseClosest(const core::Ray& ray, float tMin, float& bestT,
                         IntersectLeafFn&& intersectLeafFn) const noexcept {
        if (m_nodes.empty() || tMin > bestT) {
            return;
        }

        const Bvh::RaySlabData slab = Bvh::makeRaySlabData(ray);

        struct StackEntry {
            uint32_t nodeIdx = 0;
            float tNear = 0.0f;
        };
        // Worst-case BVH4 pushes up to 3 deferred children per depth level (3 * 60 = 180 < 192).
        constexpr size_t kTraversalStackCapacity = 192;
        std::array<StackEntry, kTraversalStackCapacity> stack{};
        size_t stackTop = 0;

        uint32_t nodeIdx = 0;
        for (;;) {
            const Bvh4Node& node = m_nodes[nodeIdx];
            alignas(16) float tNear[4]{};
            uint32_t hitMask = core::simd::intersect4Aabbs(
                slab.origin, slab.invDir, slab.zeroAxisMask, node.minX, node.maxX, node.minY,
                node.maxY, node.minZ, node.maxZ, node.validMask, tMin, bestT, tNear);

            if (hitMask != 0u) {
                const auto paddedBest = [&]() noexcept {
                    return bestT + std::abs(bestT) * core::simd::kSlabExitPadEps;
                };
                // Fast path 1: single hit lane (most common deep in the BVH4) — zero sort overhead.
                if ((hitMask & (hitMask - 1u)) == 0u) {
                    const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitMask));
                    if (tNear[lane] <= paddedBest()) {
                        const uint32_t childRef = node.child[lane];
                        if ((childRef & Bvh4Node::kLeafFlag) != 0u) {
                            const uint32_t begin = childRef & ~Bvh4Node::kLeafFlag;
                            const uint32_t end = begin + node.leafCount[lane];
                            for (uint32_t p = begin; p < end; ++p) {
                                intersectLeafFn(m_primitiveIndices[p], bestT);
                            }
                        } else {
                            nodeIdx = childRef;
                            continue;
                        }
                    }
                } else {
                    // Collect hit internal children and test hit leaves in front-to-back order.
                    uint32_t lanes[4]{};
                    float laneT[4]{};
                    uint32_t laneCount = 0;
                    while (hitMask != 0u) {
                        const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitMask));
                        hitMask &= (hitMask - 1u);
                        lanes[laneCount] = lane;
                        laneT[laneCount] = tNear[lane];
                        ++laneCount;
                    }

                    // Branchless-friendly 2/3/4-element sort ascending by tNear (closest first).
                    if (laneCount == 2u) {
                        if (laneT[0] > laneT[1]) {
                            std::swap(lanes[0], lanes[1]);
                            std::swap(laneT[0], laneT[1]);
                        }
                    } else {
                        for (uint32_t i = 1u; i < laneCount; ++i) {
                            const uint32_t l = lanes[i];
                            const float t = laneT[i];
                            uint32_t j = i;
                            while (j > 0u && laneT[j - 1u] > t) {
                                lanes[j] = lanes[j - 1u];
                                laneT[j] = laneT[j - 1u];
                                --j;
                            }
                            lanes[j] = l;
                            laneT[j] = t;
                        }
                    }

                    uint32_t hitNodes[4]{};
                    float hitT[4]{};
                    uint32_t internalCount = 0;
                    for (uint32_t i = 0u; i < laneCount; ++i) {
                        if (laneT[i] > paddedBest()) {
                            break;
                        }
                        const uint32_t lane = lanes[i];
                        const uint32_t childRef = node.child[lane];
                        if ((childRef & Bvh4Node::kLeafFlag) != 0u) {
                            const uint32_t begin = childRef & ~Bvh4Node::kLeafFlag;
                            const uint32_t end = begin + node.leafCount[lane];
                            for (uint32_t p = begin; p < end; ++p) {
                                intersectLeafFn(m_primitiveIndices[p], bestT);
                            }
                        } else {
                            hitNodes[internalCount] = childRef;
                            hitT[internalCount] = laneT[i];
                            ++internalCount;
                        }
                    }

                    if (internalCount > 0u) {
                        const float maxAcceptT = paddedBest();
                        for (uint32_t i = internalCount; i > 1u; --i) {
                            if (hitT[i - 1u] <= maxAcceptT && stackTop < stack.size()) {
                                stack[stackTop++] = StackEntry{hitNodes[i - 1u], hitT[i - 1u]};
                            }
                        }
                        if (hitT[0] <= maxAcceptT) {
                            nodeIdx = hitNodes[0];
                            continue;
                        }
                    }
                }
            }

            bool popped = false;
            while (stackTop > 0u) {
                const StackEntry entry = stack[--stackTop];
                const float paddedBest = bestT + std::abs(bestT) * core::simd::kSlabExitPadEps;
                if (entry.tNear <= paddedBest) {
                    nodeIdx = entry.nodeIdx;
                    popped = true;
                    break;
                }
            }
            if (!popped) {
                break;
            }
        }
    }

    /// Early-exit 4-wide SIMD occlusion traversal (shadow rays).
    /// `testLeafFn` must be callable as `bool(uint32_t primitiveIndex)`: returning `true` aborts
    /// traversal immediately.
    template <typename TestLeafFn>
    [[nodiscard]] bool traverseAnyHit(const core::Ray& ray, float tMin, float tMax,
                                      TestLeafFn&& testLeafFn) const noexcept {
        if (m_nodes.empty() || tMin > tMax) {
            return false;
        }

        const Bvh::RaySlabData slab = Bvh::makeRaySlabData(ray);
        constexpr size_t kTraversalStackCapacity = 192;
        std::array<uint32_t, kTraversalStackCapacity> stack{};
        size_t stackTop = 0;

        uint32_t nodeIdx = 0;
        for (;;) {
            const Bvh4Node& node = m_nodes[nodeIdx];
            alignas(16) float tNear[4]{};
            uint32_t hitMask = core::simd::intersect4Aabbs(
                slab.origin, slab.invDir, slab.zeroAxisMask, node.minX, node.maxX, node.minY,
                node.maxY, node.minZ, node.maxZ, node.validMask, tMin, tMax, tNear);

            uint32_t nextInternal = Bvh4Node::kEmptySlot;
            while (hitMask != 0u) {
                const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitMask));
                hitMask &= (hitMask - 1u);
                const uint32_t childRef = node.child[lane];
                if ((childRef & Bvh4Node::kLeafFlag) != 0u) {
                    const uint32_t begin = childRef & ~Bvh4Node::kLeafFlag;
                    const uint32_t end = begin + node.leafCount[lane];
                    for (uint32_t p = begin; p < end; ++p) {
                        if (testLeafFn(m_primitiveIndices[p])) {
                            return true;
                        }
                    }
                } else {
                    if (nextInternal == Bvh4Node::kEmptySlot) {
                        nextInternal = childRef;
                    } else if (stackTop < stack.size()) {
                        stack[stackTop++] = childRef;
                    }
                }
            }

            if (nextInternal != Bvh4Node::kEmptySlot) {
                nodeIdx = nextInternal;
                continue;
            }
            if (stackTop == 0u) {
                break;
            }
            nodeIdx = stack[--stackTop];
        }

        return false;
    }

    /// Front-to-back 4-wide SIMD closest-hit traversal invoking `intersectLeafRangeFn(begin, count,
    /// bestT)` once per hit leaf (ideal for 4-wide SIMD `Tri4Block` triangle packets in BLAS4).
    template <typename IntersectLeafRangeFn>
    void traverseClosestLeafRange(const core::Ray& ray, float tMin, float& bestT,
                                  IntersectLeafRangeFn&& intersectLeafRangeFn) const noexcept {
        if (m_nodes.empty() || tMin > bestT) {
            return;
        }

        const Bvh::RaySlabData slab = Bvh::makeRaySlabData(ray);

        struct StackEntry {
            uint32_t nodeIdx = 0;
            float tNear = 0.0f;
        };
        // Worst-case BVH4 pushes up to 3 deferred children per depth level (3 * 60 = 180 < 192).
        constexpr size_t kTraversalStackCapacity = 192;
        std::array<StackEntry, kTraversalStackCapacity> stack{};
        size_t stackTop = 0;

        uint32_t nodeIdx = 0;
        for (;;) {
            const Bvh4Node& node = m_nodes[nodeIdx];
            alignas(16) float tNear[4]{};
            uint32_t hitMask = core::simd::intersect4Aabbs(
                slab.origin, slab.invDir, slab.zeroAxisMask, node.minX, node.maxX, node.minY,
                node.maxY, node.minZ, node.maxZ, node.validMask, tMin, bestT, tNear);

            if (hitMask != 0u) {
                const auto paddedBest = [&]() noexcept {
                    return bestT + std::abs(bestT) * core::simd::kSlabExitPadEps;
                };
                if ((hitMask & (hitMask - 1u)) == 0u) {
                    const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitMask));
                    if (tNear[lane] <= paddedBest()) {
                        const uint32_t childRef = node.child[lane];
                        if ((childRef & Bvh4Node::kLeafFlag) != 0u) {
                            const uint32_t begin = childRef & ~Bvh4Node::kLeafFlag;
                            intersectLeafRangeFn(begin, static_cast<uint32_t>(node.leafCount[lane]),
                                                 bestT);
                        } else {
                            nodeIdx = childRef;
                            continue;
                        }
                    }
                } else {
                    uint32_t lanes[4]{};
                    float laneT[4]{};
                    uint32_t laneCount = 0;
                    while (hitMask != 0u) {
                        const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitMask));
                        hitMask &= (hitMask - 1u);
                        lanes[laneCount] = lane;
                        laneT[laneCount] = tNear[lane];
                        ++laneCount;
                    }

                    if (laneCount == 2u) {
                        if (laneT[0] > laneT[1]) {
                            std::swap(lanes[0], lanes[1]);
                            std::swap(laneT[0], laneT[1]);
                        }
                    } else {
                        for (uint32_t i = 1u; i < laneCount; ++i) {
                            const uint32_t l = lanes[i];
                            const float t = laneT[i];
                            uint32_t j = i;
                            while (j > 0u && laneT[j - 1u] > t) {
                                lanes[j] = lanes[j - 1u];
                                laneT[j] = laneT[j - 1u];
                                --j;
                            }
                            lanes[j] = l;
                            laneT[j] = t;
                        }
                    }

                    uint32_t hitNodes[4]{};
                    float hitT[4]{};
                    uint32_t internalCount = 0;
                    for (uint32_t i = 0u; i < laneCount; ++i) {
                        if (laneT[i] > paddedBest()) {
                            break;
                        }
                        const uint32_t lane = lanes[i];
                        const uint32_t childRef = node.child[lane];
                        if ((childRef & Bvh4Node::kLeafFlag) != 0u) {
                            const uint32_t begin = childRef & ~Bvh4Node::kLeafFlag;
                            intersectLeafRangeFn(begin, static_cast<uint32_t>(node.leafCount[lane]),
                                                 bestT);
                        } else {
                            hitNodes[internalCount] = childRef;
                            hitT[internalCount] = laneT[i];
                            ++internalCount;
                        }
                    }

                    if (internalCount > 0u) {
                        const float maxAcceptT = paddedBest();
                        for (uint32_t i = internalCount; i > 1u; --i) {
                            if (hitT[i - 1u] <= maxAcceptT && stackTop < stack.size()) {
                                stack[stackTop++] = StackEntry{hitNodes[i - 1u], hitT[i - 1u]};
                            }
                        }
                        if (hitT[0] <= maxAcceptT) {
                            nodeIdx = hitNodes[0];
                            continue;
                        }
                    }
                }
            }

            bool popped = false;
            while (stackTop > 0u) {
                const StackEntry entry = stack[--stackTop];
                const float paddedBest = bestT + std::abs(bestT) * core::simd::kSlabExitPadEps;
                if (entry.tNear <= paddedBest) {
                    nodeIdx = entry.nodeIdx;
                    popped = true;
                    break;
                }
            }
            if (!popped) {
                break;
            }
        }
    }

    /// Early-exit 4-wide SIMD occlusion traversal invoking `testLeafRangeFn(begin, count)` per hit
    /// leaf. Returning `true` aborts traversal immediately.
    template <typename TestLeafRangeFn>
    [[nodiscard]] bool traverseAnyHitLeafRange(const core::Ray& ray, float tMin, float tMax,
                                               TestLeafRangeFn&& testLeafRangeFn) const noexcept {
        if (m_nodes.empty() || tMin > tMax) {
            return false;
        }

        const Bvh::RaySlabData slab = Bvh::makeRaySlabData(ray);
        constexpr size_t kTraversalStackCapacity = 192;
        std::array<uint32_t, kTraversalStackCapacity> stack{};
        size_t stackTop = 0;

        uint32_t nodeIdx = 0;
        for (;;) {
            const Bvh4Node& node = m_nodes[nodeIdx];
            alignas(16) float tNear[4]{};
            uint32_t hitMask = core::simd::intersect4Aabbs(
                slab.origin, slab.invDir, slab.zeroAxisMask, node.minX, node.maxX, node.minY,
                node.maxY, node.minZ, node.maxZ, node.validMask, tMin, tMax, tNear);

            uint32_t nextInternal = Bvh4Node::kEmptySlot;
            while (hitMask != 0u) {
                const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitMask));
                hitMask &= (hitMask - 1u);
                const uint32_t childRef = node.child[lane];
                if ((childRef & Bvh4Node::kLeafFlag) != 0u) {
                    const uint32_t begin = childRef & ~Bvh4Node::kLeafFlag;
                    if (testLeafRangeFn(begin, static_cast<uint32_t>(node.leafCount[lane]))) {
                        return true;
                    }
                } else {
                    if (nextInternal == Bvh4Node::kEmptySlot) {
                        nextInternal = childRef;
                    } else if (stackTop < stack.size()) {
                        stack[stackTop++] = childRef;
                    }
                }
            }

            if (nextInternal != Bvh4Node::kEmptySlot) {
                nodeIdx = nextInternal;
                continue;
            }
            if (stackTop == 0u) {
                break;
            }
            nodeIdx = stack[--stackTop];
        }

        return false;
    }

private:
    std::vector<Bvh4Node> m_nodes;
    std::vector<uint32_t> m_primitiveIndices;
    Bvh4Stats m_stats{};
};

} // namespace rs::scene
