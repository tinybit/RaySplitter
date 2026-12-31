#include "gfx/image_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace rs::gfx {

namespace {

struct AxisBoxSpan {
    uint32_t first = 0;
    uint32_t last = 0;
    float firstWeight = 1.0f;
    float lastWeight = 1.0f;
    float invTotalWeight = 1.0f;
};

[[nodiscard]] std::vector<AxisBoxSpan> buildAxisBoxSpans(uint32_t srcLen, uint32_t dstLen) {
    std::vector<AxisBoxSpan> spans(dstLen);
    const double srcD = static_cast<double>(srcLen);
    const double dstD = static_cast<double>(dstLen);

    for (uint32_t i = 0; i < dstLen; ++i) {
        const double s0 = (static_cast<double>(i) * srcD) / dstD;
        const double s1 = (i + 1u == dstLen) ? srcD : (static_cast<double>(i + 1u) * srcD) / dstD;
        const uint32_t first = std::min(srcLen - 1u, static_cast<uint32_t>(std::floor(s0)));
        const uint32_t end = std::min(srcLen, static_cast<uint32_t>(std::ceil(s1)));
        const uint32_t last = (end > first) ? (end - 1u) : first;

        AxisBoxSpan span{};
        span.first = first;
        span.last = last;
        if (first == last) {
            span.firstWeight = 1.0f;
            span.lastWeight = 1.0f;
            span.invTotalWeight = 1.0f;
        } else {
            span.firstWeight =
                std::clamp(static_cast<float>(static_cast<double>(first + 1u) - s0), 0.0f, 1.0f);
            span.lastWeight =
                std::clamp(static_cast<float>(s1 - static_cast<double>(last)), 0.0f, 1.0f);
            const float interiorCount =
                (last > first + 1u) ? static_cast<float>(last - first - 1u) : 0.0f;
            const float totalWeight = span.firstWeight + interiorCount + span.lastWeight;
            span.invTotalWeight = (totalWeight > 0.0f) ? (1.0f / totalWeight) : 0.0f;
        }
        spans[i] = span;
    }

    return spans;
}

} // namespace

TextureDimensions computeClampedTextureSize(uint32_t width, uint32_t height,
                                            uint32_t maxDim) noexcept {
    if (width == 0u || height == 0u) {
        return TextureDimensions{0u, 0u};
    }

    const uint32_t safeMax = std::max<uint32_t>(maxDim, 1u);
    if (width <= safeMax && height <= safeMax) {
        return TextureDimensions{width, height};
    }

    const double scale = std::min(static_cast<double>(safeMax) / static_cast<double>(width),
                                  static_cast<double>(safeMax) / static_cast<double>(height));
    const uint32_t dstW = std::clamp<uint32_t>(
        static_cast<uint32_t>(std::floor(static_cast<double>(width) * scale + 0.5)), 1u, safeMax);
    const uint32_t dstH = std::clamp<uint32_t>(
        static_cast<uint32_t>(std::floor(static_cast<double>(height) * scale + 0.5)), 1u, safeMax);
    return TextureDimensions{dstW, dstH};
}

std::vector<uint8_t> downsampleRgba8Area(std::span<const uint8_t> src, uint32_t srcW, uint32_t srcH,
                                         uint32_t dstW, uint32_t dstH) {
    if (src.empty() || srcW == 0u || srcH == 0u || dstW == 0u || dstH == 0u) {
        return {};
    }

    constexpr size_t kMaxPixels = std::numeric_limits<size_t>::max() / 4u;
    if (static_cast<size_t>(srcW) > kMaxPixels / static_cast<size_t>(srcH) ||
        static_cast<size_t>(dstW) > kMaxPixels / static_cast<size_t>(dstH)) {
        return {};
    }

    const size_t expectedSrcBytes = static_cast<size_t>(srcW) * static_cast<size_t>(srcH) * 4u;
    if (src.size() < expectedSrcBytes) {
        return {};
    }

    std::vector<uint8_t> dst(static_cast<size_t>(dstW) * static_cast<size_t>(dstH) * 4u);
    const std::vector<AxisBoxSpan> xSpans = buildAxisBoxSpans(srcW, dstW);
    const std::vector<AxisBoxSpan> ySpans = buildAxisBoxSpans(srcH, dstH);
    const size_t srcStride = static_cast<size_t>(srcW) * 4u;
    const uint8_t* srcPtr = src.data();

    for (uint32_t dy = 0; dy < dstH; ++dy) {
        const AxisBoxSpan& ys = ySpans[dy];
        uint8_t* dstRow = dst.data() + static_cast<size_t>(dy) * static_cast<size_t>(dstW) * 4u;

        for (uint32_t dx = 0; dx < dstW; ++dx) {
            const AxisBoxSpan& xs = xSpans[dx];
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            float a = 0.0f;

            for (uint32_t sy = ys.first; sy <= ys.last; ++sy) {
                const float wy =
                    (sy == ys.first) ? ys.firstWeight : ((sy == ys.last) ? ys.lastWeight : 1.0f);
                const uint8_t* srcRow = srcPtr + static_cast<size_t>(sy) * srcStride;

                float rowR = 0.0f;
                float rowG = 0.0f;
                float rowB = 0.0f;
                float rowA = 0.0f;
                for (uint32_t sx = xs.first; sx <= xs.last; ++sx) {
                    const float wx = (sx == xs.first) ? xs.firstWeight
                                                      : ((sx == xs.last) ? xs.lastWeight : 1.0f);
                    const uint8_t* px = srcRow + static_cast<size_t>(sx) * 4u;
                    rowR += static_cast<float>(px[0]) * wx;
                    rowG += static_cast<float>(px[1]) * wx;
                    rowB += static_cast<float>(px[2]) * wx;
                    rowA += static_cast<float>(px[3]) * wx;
                }

                r += rowR * wy;
                g += rowG * wy;
                b += rowB * wy;
                a += rowA * wy;
            }

            const float invArea = xs.invTotalWeight * ys.invTotalWeight;
            uint8_t* outPx = dstRow + static_cast<size_t>(dx) * 4u;
            outPx[0] = static_cast<uint8_t>(std::clamp(r * invArea + 0.5f, 0.0f, 255.0f));
            outPx[1] = static_cast<uint8_t>(std::clamp(g * invArea + 0.5f, 0.0f, 255.0f));
            outPx[2] = static_cast<uint8_t>(std::clamp(b * invArea + 0.5f, 0.0f, 255.0f));
            outPx[3] = static_cast<uint8_t>(std::clamp(a * invArea + 0.5f, 0.0f, 255.0f));
        }
    }

    return dst;
}

} // namespace rs::gfx
