#include "scene/bvh.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace rs::scene {

namespace {

constexpr uint32_t kMinBins = 2;
constexpr uint32_t kMaxBins = 32;
constexpr float kMinCentroidExtent = 1e-7f;
constexpr uint32_t kMaxBuildDepth = 60; // Keeps traversal stack <= 64 even on adversarial inputs.

struct BuildPrimitive {
    core::Aabb bounds{};
    glm::vec3 centroid{0.0f};
    uint32_t originalIndex = 0;
};

struct SahBin {
    core::Aabb bounds{};
    uint32_t count = 0;
};

struct BuilderContext {
    std::vector<BuildPrimitive> primitives;
    std::vector<BvhNode> nodes;
    std::vector<uint32_t> orderedIndices;
    BvhBuildOptions options{};
    uint32_t leafCount = 0;
    uint32_t maxDepth = 0;
};

void buildRecursive(BuilderContext& ctx, uint32_t start, uint32_t end, uint32_t depth) {
    ctx.maxDepth = std::max(ctx.maxDepth, depth + 1u);

    const uint32_t nodeIdx = static_cast<uint32_t>(ctx.nodes.size());
    ctx.nodes.emplace_back();

    core::Aabb nodeBounds{};
    core::Aabb centroidBounds{};
    for (uint32_t i = start; i < end; ++i) {
        nodeBounds.expand(ctx.primitives[i].bounds);
        centroidBounds.expand(ctx.primitives[i].centroid);
    }

    const uint32_t count = end - start;
    auto makeLeaf = [&]() {
        const uint32_t firstOffset = static_cast<uint32_t>(ctx.orderedIndices.size());
        for (uint32_t i = start; i < end; ++i) {
            ctx.orderedIndices.push_back(ctx.primitives[i].originalIndex);
        }
        BvhNode& leaf = ctx.nodes[nodeIdx];
        leaf.boundsMin = nodeBounds.min;
        leaf.boundsMax = nodeBounds.max;
        leaf.firstOrRightChild = firstOffset;
        leaf.primitiveCount = count;
        ++ctx.leafCount;
    };

    constexpr uint32_t kMaxLeafForBvh4 = 65535u;
    constexpr uint32_t kBalancedReserveDepth = 16u; // 65535 * 2^16 > UINT32_MAX

    if (count <= ctx.options.maxLeafPrimitives ||
        (depth >= kMaxBuildDepth && count <= kMaxLeafForBvh4)) {
        makeLeaf();
        return;
    }

    // Guarantee every leaf fits in Bvh4Node::leafCount (uint16_t) AND depth <= kMaxBuildDepth,
    // even for >65,535 coincident-centroid primitives or deeply unbalanced SAH chains.
    const bool forceBalancedSplit =
        (count > kMaxLeafForBvh4) && (depth >= kMaxBuildDepth - kBalancedReserveDepth);

    const float parentArea = nodeBounds.surfaceArea();
    const double extentX =
        static_cast<double>(centroidBounds.max.x) - static_cast<double>(centroidBounds.min.x);
    const double extentY =
        static_cast<double>(centroidBounds.max.y) - static_cast<double>(centroidBounds.min.y);
    const double extentZ =
        static_cast<double>(centroidBounds.max.z) - static_cast<double>(centroidBounds.min.z);
    const std::array<double, 3> centroidExtentD = {extentX, extentY, extentZ};
    const bool degenerateCentroids = (extentX < kMinCentroidExtent &&
                                      extentY < kMinCentroidExtent && extentZ < kMinCentroidExtent);
    if ((degenerateCentroids || !std::isfinite(parentArea) || parentArea <= 0.0f) &&
        count <= kMaxLeafForBvh4) {
        makeLeaf();
        return;
    }

    const uint32_t numBins = std::clamp(ctx.options.numBins, kMinBins, kMaxBins);
    const uint32_t numSplits = numBins - 1u;

    int bestAxis = -1;
    uint32_t bestSplit = 0;
    float bestCost = std::numeric_limits<float>::infinity();

    std::array<SahBin, kMaxBins> bins{};
    std::array<float, kMaxBins> leftArea{};
    std::array<uint32_t, kMaxBins> leftCount{};

    // Evaluate Binned SAH across all 3 axes to pick the globally lowest-cost partition.
    if (!forceBalancedSplit && !degenerateCentroids && std::isfinite(parentArea) &&
        parentArea > 0.0f) {
        for (int axis = 0; axis < 3; ++axis) {
            const double extent = centroidExtentD[static_cast<size_t>(axis)];
            if (!std::isfinite(extent) || extent < static_cast<double>(kMinCentroidExtent)) {
                continue;
            }

            for (uint32_t b = 0; b < numBins; ++b) {
                bins[b] = SahBin{};
            }

            const double minC = static_cast<double>(centroidBounds.min[axis]);
            const double scale = static_cast<double>(numBins) / extent;
            for (uint32_t i = start; i < end; ++i) {
                double rel = (static_cast<double>(ctx.primitives[i].centroid[axis]) - minC) * scale;
                if (!std::isfinite(rel)) {
                    rel = 0.0;
                }
                const uint32_t b =
                    static_cast<uint32_t>(std::clamp(rel, 0.0, static_cast<double>(numBins - 1u)));
                bins[b].bounds.expand(ctx.primitives[i].bounds);
                ++bins[b].count;
            }

            // Prefix sweep: left subtree bounds & counts for each split plane.
            core::Aabb runLeftBounds{};
            uint32_t runLeftCount = 0;
            for (uint32_t s = 0; s < numSplits; ++s) {
                runLeftBounds.expand(bins[s].bounds);
                runLeftCount += bins[s].count;
                leftCount[s] = runLeftCount;
                leftArea[s] = (runLeftCount > 0u) ? runLeftBounds.surfaceArea() : 0.0f;
            }

            // Suffix sweep: right subtree bounds & exact SAH cost evaluation.
            core::Aabb runRightBounds{};
            uint32_t runRightCount = 0;
            for (uint32_t s = numSplits; s > 0u; --s) {
                const uint32_t splitIdx = s - 1u;
                runRightBounds.expand(bins[s].bounds);
                runRightCount += bins[s].count;

                if (leftCount[splitIdx] == 0u || runRightCount == 0u) {
                    continue;
                }
                const float rightArea = runRightBounds.surfaceArea();
                const float weightedArea =
                    (leftArea[splitIdx] * static_cast<float>(leftCount[splitIdx]) +
                     rightArea * static_cast<float>(runRightCount)) /
                    parentArea;
                const float cost =
                    ctx.options.traversalCost + weightedArea * ctx.options.intersectionCost;
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = axis;
                    bestSplit = splitIdx;
                }
            }
        }
    }

    const float leafCost = static_cast<float>(count) * ctx.options.intersectionCost;
    if ((bestAxis < 0 && count <= kMaxLeafForBvh4) ||
        (bestAxis >= 0 && bestCost >= leafCost && count <= ctx.options.maxLeafPrimitives * 2u &&
         count <= kMaxLeafForBvh4)) {
        makeLeaf();
        return;
    }

    uint32_t mid = start + count / 2u;
    if (bestAxis >= 0) {
        const double minC = static_cast<double>(centroidBounds.min[bestAxis]);
        const double scale =
            static_cast<double>(numBins) / centroidExtentD[static_cast<size_t>(bestAxis)];
        const auto midIt = std::partition(
            ctx.primitives.begin() + static_cast<std::ptrdiff_t>(start),
            ctx.primitives.begin() + static_cast<std::ptrdiff_t>(end),
            [bestAxis, bestSplit, minC, scale, numBins](const BuildPrimitive& p) noexcept {
                double rel = (static_cast<double>(p.centroid[bestAxis]) - minC) * scale;
                if (!std::isfinite(rel)) {
                    rel = 0.0;
                }
                const uint32_t b =
                    static_cast<uint32_t>(std::clamp(rel, 0.0, static_cast<double>(numBins - 1u)));
                return b <= bestSplit;
            });

        mid = static_cast<uint32_t>(std::distance(ctx.primitives.begin(), midIt));
        // Fallback to exact median split on floating-point tie so recursion strictly shrinks.
        if (mid == start || mid == end) {
            mid = start + count / 2u;
            std::nth_element(ctx.primitives.begin() + static_cast<std::ptrdiff_t>(start),
                             ctx.primitives.begin() + static_cast<std::ptrdiff_t>(mid),
                             ctx.primitives.begin() + static_cast<std::ptrdiff_t>(end),
                             [bestAxis](const BuildPrimitive& a, const BuildPrimitive& b) noexcept {
                                 return a.centroid[bestAxis] < b.centroid[bestAxis];
                             });
        }
    }

    // DFS preorder: left child is emitted immediately at nodeIdx + 1.
    buildRecursive(ctx, start, mid, depth + 1u);
    const uint32_t rightChildIdx = static_cast<uint32_t>(ctx.nodes.size());
    buildRecursive(ctx, mid, end, depth + 1u);

    BvhNode& internal = ctx.nodes[nodeIdx];
    internal.boundsMin = nodeBounds.min;
    internal.boundsMax = nodeBounds.max;
    internal.firstOrRightChild = rightChildIdx;
    internal.primitiveCount = 0u;
}

} // namespace

void Bvh::build(std::span<const core::Aabb> primitiveBounds, const BvhBuildOptions& options) {
    clear();

    const auto startTime = std::chrono::steady_clock::now();

    BuilderContext ctx{};
    ctx.options = options;
    ctx.options.maxLeafPrimitives = std::max(1u, options.maxLeafPrimitives);
    ctx.options.numBins = std::clamp(options.numBins, kMinBins, kMaxBins);
    ctx.options.traversalCost = std::max(0.01f, options.traversalCost);
    ctx.options.intersectionCost = std::max(0.01f, options.intersectionCost);

    ctx.primitives.reserve(primitiveBounds.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(primitiveBounds.size()); ++i) {
        const core::Aabb& box = primitiveBounds[i];
        if (!box.valid()) {
            continue;
        }
        ctx.primitives.push_back(BuildPrimitive{box, box.center(), i});
    }

    if (ctx.primitives.empty()) {
        return;
    }

    ctx.nodes.reserve(ctx.primitives.size() * 2u);
    ctx.orderedIndices.reserve(ctx.primitives.size());

    buildRecursive(ctx, 0u, static_cast<uint32_t>(ctx.primitives.size()), 0u);

    const auto endTime = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(endTime - startTime).count();

    m_nodes = std::move(ctx.nodes);
    m_primitiveIndices = std::move(ctx.orderedIndices);
    m_stats.primitiveCount = static_cast<uint32_t>(m_primitiveIndices.size());
    m_stats.nodeCount = static_cast<uint32_t>(m_nodes.size());
    m_stats.leafCount = ctx.leafCount;
    m_stats.maxDepth = ctx.maxDepth;
    m_stats.buildTimeMs = elapsedMs;
}

void Bvh::clear() noexcept {
    m_nodes.clear();
    m_primitiveIndices.clear();
    m_stats = {};
}

} // namespace rs::scene
