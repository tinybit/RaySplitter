#pragma once

#include "core/math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace rs::scene {

/// Cache-compact 32-byte linear BVH node (2 nodes per 64-byte cache line, DFS preorder).
/// - Internal node (`primitiveCount == 0`): left child is always `nodeIndex + 1`, right child is
///   `firstOrRightChild`.
/// - Leaf node (`primitiveCount > 0`): primitive indices live contiguously in
///   `primitiveIndices[firstOrRightChild .. firstOrRightChild + primitiveCount)`.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct alignas(32) BvhNode {
    glm::vec3 boundsMin{0.0f};
    uint32_t firstOrRightChild = 0;
    glm::vec3 boundsMax{0.0f};
    uint32_t primitiveCount = 0;

    [[nodiscard]] bool isLeaf() const noexcept { return primitiveCount > 0u; }
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
static_assert(sizeof(BvhNode) == 32, "BvhNode must remain 32 bytes for cache-line packing");

struct BvhBuildOptions {
    uint32_t maxLeafPrimitives = 4;
    uint32_t numBins = 12;
    float traversalCost = 1.0f;
    float intersectionCost = 1.0f;
};

struct BvhStats {
    uint32_t primitiveCount = 0;
    uint32_t nodeCount = 0;
    uint32_t leafCount = 0;
    uint32_t maxDepth = 0;
    double buildTimeMs = 0.0;

    [[nodiscard]] float avgLeafPrimitives() const noexcept {
        return (leafCount > 0u)
                   ? (static_cast<float>(primitiveCount) / static_cast<float>(leafCount))
                   : 0.0f;
    }
};

/// Generic Binned-SAH Bounding Volume Hierarchy (Wald 2007) reusable for both world-space
/// scene TLAS (over objects/instances) and local-space triangle mesh BLAS (Epic 3+).
/// Zero GPU/SDL/ImGui dependencies; immutable and thread-safe for concurrent ray traversal.
class Bvh {
public:
    /// Precomputed per-ray slab reciprocals shared by BVH traversal and small-scene linear loops.
    struct RaySlabData {
        glm::vec3 origin{0.0f};
        glm::vec3 invDir{0.0f};
        uint8_t zeroAxisMask = 0;
    };

    static constexpr float kSlabExitPadEps = 4.8e-7f;

    [[nodiscard]] static inline RaySlabData makeRaySlabData(const core::Ray& ray) noexcept {
        constexpr float kParallelEps = 1e-15f;
        RaySlabData data{};
        data.origin = ray.origin;
        for (int axis = 0; axis < 3; ++axis) {
            const float o = ray.origin[axis];
            const float d = ray.dir[axis];
            if (!std::isfinite(o) || !std::isfinite(d)) {
                data.invDir = glm::vec3{0.0f};
                data.zeroAxisMask = 0x80u; // Invalid non-finite ray sentinel
                return data;
            }
            if (std::abs(d) < kParallelEps) {
                data.invDir[axis] = 0.0f;
                data.zeroAxisMask |= static_cast<uint8_t>(1u << axis);
            } else {
                const float inv = 1.0f / d;
                if (!std::isfinite(inv)) {
                    data.invDir[axis] = 0.0f;
                    data.zeroAxisMask |= static_cast<uint8_t>(1u << axis);
                } else {
                    data.invDir[axis] = inv;
                }
            }
        }
        return data;
    }

    /// Watertight IEEE-754 slab intersection (PBRT v4 1 + 2*gamma(3) error bound) with a
    /// branch-free fast path for non-axis-parallel rays and an exact NaN-free fallback for cardinal
    /// rays.
    [[nodiscard]] static inline bool intersectAabb(const RaySlabData& slab, const glm::vec3& bMin,
                                                   const glm::vec3& bMax, float tMin, float tMax,
                                                   float& outTNear) noexcept {
        if ((slab.zeroAxisMask & 0x80u) != 0u || !std::isfinite(slab.origin.x) ||
            !std::isfinite(slab.origin.y) || !std::isfinite(slab.origin.z) ||
            !std::isfinite(slab.invDir.x) || !std::isfinite(slab.invDir.y) ||
            !std::isfinite(slab.invDir.z) || !std::isfinite(tMin) || std::isnan(tMax) ||
            tMin > tMax) {
            return false;
        }

        constexpr float kMaxFinite = std::numeric_limits<float>::max();

        if (slab.zeroAxisMask == 0u) {
            const float tx0 = (bMin.x - slab.origin.x) * slab.invDir.x;
            const float tx1 = (bMax.x - slab.origin.x) * slab.invDir.x;
            const float ty0 = (bMin.y - slab.origin.y) * slab.invDir.y;
            const float ty1 = (bMax.y - slab.origin.y) * slab.invDir.y;
            const float tz0 = (bMin.z - slab.origin.z) * slab.invDir.z;
            const float tz1 = (bMax.z - slab.origin.z) * slab.invDir.z;

            const float tEnter =
                std::max({tMin, std::min(tx0, tx1), std::min(ty0, ty1), std::min(tz0, tz1)});
            const float tExit =
                std::min({tMax, std::max(tx0, tx1), std::max(ty0, ty1), std::max(tz0, tz1)});
            const float paddedExit = tExit + std::abs(tExit) * kSlabExitPadEps;
            if (tEnter <= paddedExit && tEnter <= kMaxFinite) {
                outTNear = tEnter;
                return true;
            }
            return false;
        }

        float tEnter = tMin;
        float tExit = tMax;
        for (int axis = 0; axis < 3; ++axis) {
            if ((slab.zeroAxisMask & static_cast<uint8_t>(1u << axis)) != 0u) {
                if (slab.origin[axis] < bMin[axis] || slab.origin[axis] > bMax[axis]) {
                    return false;
                }
                continue;
            }
            const float t0 = (bMin[axis] - slab.origin[axis]) * slab.invDir[axis];
            const float t1 = (bMax[axis] - slab.origin[axis]) * slab.invDir[axis];
            tEnter = std::max(tEnter, std::min(t0, t1));
            tExit = std::min(tExit, std::max(t0, t1));
            const float paddedExit = tExit + std::abs(tExit) * kSlabExitPadEps;
            if (!(tEnter <= paddedExit) || tEnter > kMaxFinite) {
                return false;
            }
        }
        const float finalPaddedExit = tExit + std::abs(tExit) * kSlabExitPadEps;
        if (tEnter <= finalPaddedExit && tEnter <= kMaxFinite) {
            outTNear = tEnter;
            return true;
        }
        return false;
    }

    Bvh() = default;

    /// Builds a linear SAH BVH from primitive bounding boxes. Invalid AABBs are skipped safely.
    void build(std::span<const core::Aabb> primitiveBounds,
               const BvhBuildOptions& options = {}) noexcept(false);

    void clear() noexcept;

    [[nodiscard]] bool empty() const noexcept { return m_nodes.empty(); }
    [[nodiscard]] const BvhStats& stats() const noexcept { return m_stats; }
    [[nodiscard]] std::span<const BvhNode> nodes() const noexcept { return m_nodes; }
    [[nodiscard]] std::span<const uint32_t> primitiveIndices() const noexcept {
        return m_primitiveIndices;
    }

    /// Front-to-back ordered closest-hit traversal.
    /// `intersectLeafFn` must be callable as `void(uint32_t primitiveIndex, float& bestT)`:
    /// whenever a closer hit is found in `[tMin, bestT)`, the callback updates `bestT` so the BVH
    /// immediately prunes farther subtrees.
    template <typename IntersectLeafFn>
    void traverseClosest(const core::Ray& ray, float tMin, float& bestT,
                         IntersectLeafFn&& intersectLeafFn) const noexcept {
        if (m_nodes.empty() || tMin > bestT) {
            return;
        }

        const RaySlabData slab = makeRaySlabData(ray);
        float rootTNear = 0.0f;
        if (!intersectNodeBounds(slab, m_nodes[0], tMin, bestT, rootTNear)) {
            return;
        }

        struct StackEntry {
            uint32_t nodeIdx = 0;
            float tNear = 0.0f;
        };
        std::array<StackEntry, 64> stack{};
        size_t stackTop = 0;

        uint32_t nodeIdx = 0;
        for (;;) {
            const BvhNode& node = m_nodes[nodeIdx];
            if (node.isLeaf()) {
                const uint32_t begin = node.firstOrRightChild;
                const uint32_t end = begin + node.primitiveCount;
                for (uint32_t i = begin; i < end; ++i) {
                    intersectLeafFn(m_primitiveIndices[i], bestT);
                }
            } else {
                const uint32_t leftIdx = nodeIdx + 1u;
                const uint32_t rightIdx = node.firstOrRightChild;

                float tNearLeft = 0.0f;
                float tNearRight = 0.0f;
                const bool hitLeft =
                    intersectNodeBounds(slab, m_nodes[leftIdx], tMin, bestT, tNearLeft);
                const bool hitRight =
                    intersectNodeBounds(slab, m_nodes[rightIdx], tMin, bestT, tNearRight);

                if (hitLeft && hitRight) {
                    // Always descend into the closer child first so bestT shrinks as early as
                    // possible and prunes the deferred far child on pop.
                    const uint32_t nearIdx = (tNearLeft <= tNearRight) ? leftIdx : rightIdx;
                    const uint32_t farIdx = (tNearLeft <= tNearRight) ? rightIdx : leftIdx;
                    const float farTNear = (tNearLeft <= tNearRight) ? tNearRight : tNearLeft;
                    if (stackTop < stack.size()) {
                        stack[stackTop++] = StackEntry{farIdx, farTNear};
                    }
                    nodeIdx = nearIdx;
                    continue;
                }
                if (hitLeft) {
                    nodeIdx = leftIdx;
                    continue;
                }
                if (hitRight) {
                    nodeIdx = rightIdx;
                    continue;
                }
            }

            // Pop the next deferred subtree whose entry distance can still beat bestT.
            bool popped = false;
            while (stackTop > 0) {
                const StackEntry entry = stack[--stackTop];
                const float paddedBest = bestT + std::abs(bestT) * kSlabExitPadEps;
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

    /// Early-exit occlusion traversal (e.g. opaque shadow rays, or single-pass transmissive +
    /// opaque shadow traversal).
    /// `testLeafFn` must be callable as `bool(uint32_t primitiveIndex)`: returning `true`
    /// immediately aborts traversal and returns `true`.
    template <typename TestLeafFn>
    [[nodiscard]] bool traverseAnyHit(const core::Ray& ray, float tMin, float tMax,
                                      TestLeafFn&& testLeafFn) const noexcept {
        if (m_nodes.empty() || tMin > tMax) {
            return false;
        }

        const RaySlabData slab = makeRaySlabData(ray);
        float rootTNear = 0.0f;
        if (!intersectNodeBounds(slab, m_nodes[0], tMin, tMax, rootTNear)) {
            return false;
        }

        std::array<uint32_t, 64> stack{};
        size_t stackTop = 0;

        uint32_t nodeIdx = 0;
        for (;;) {
            const BvhNode& node = m_nodes[nodeIdx];
            if (node.isLeaf()) {
                const uint32_t begin = node.firstOrRightChild;
                const uint32_t end = begin + node.primitiveCount;
                for (uint32_t i = begin; i < end; ++i) {
                    if (testLeafFn(m_primitiveIndices[i])) {
                        return true;
                    }
                }
            } else {
                const uint32_t leftIdx = nodeIdx + 1u;
                const uint32_t rightIdx = node.firstOrRightChild;

                float tNearLeft = 0.0f;
                float tNearRight = 0.0f;
                const bool hitLeft =
                    intersectNodeBounds(slab, m_nodes[leftIdx], tMin, tMax, tNearLeft);
                const bool hitRight =
                    intersectNodeBounds(slab, m_nodes[rightIdx], tMin, tMax, tNearRight);

                if (hitLeft && hitRight) {
                    const uint32_t nearIdx = (tNearLeft <= tNearRight) ? leftIdx : rightIdx;
                    const uint32_t farIdx = (tNearLeft <= tNearRight) ? rightIdx : leftIdx;
                    if (stackTop < stack.size()) {
                        stack[stackTop++] = farIdx;
                    }
                    nodeIdx = nearIdx;
                    continue;
                }
                if (hitLeft) {
                    nodeIdx = leftIdx;
                    continue;
                }
                if (hitRight) {
                    nodeIdx = rightIdx;
                    continue;
                }
            }

            if (stackTop == 0) {
                break;
            }
            nodeIdx = stack[--stackTop];
        }

        return false;
    }

private:
    [[nodiscard]] static inline bool intersectNodeBounds(const RaySlabData& slab,
                                                         const BvhNode& node, float tMin,
                                                         float tMax, float& outTNear) noexcept {
        return intersectAabb(slab, node.boundsMin, node.boundsMax, tMin, tMax, outTNear);
    }

    std::vector<BvhNode> m_nodes;
    std::vector<uint32_t> m_primitiveIndices;
    BvhStats m_stats{};
};

} // namespace rs::scene
