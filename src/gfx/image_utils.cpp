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
    double firstWeight = 1.0;
    double lastWeight = 1.0;
    double invTotalWeight = 1.0;
};

[[nodiscard]] size_t checkedRgba8ByteCount(uint32_t width, uint32_t height,
                                           size_t maxBytes) noexcept {
    if (width == 0u || height == 0u) {
        return 0u;
    }
    const size_t w = static_cast<size_t>(width);
    const size_t h = static_cast<size_t>(height);
    const size_t maxPixels = maxBytes / 4u;
    if (w > maxPixels / h) {
        return 0u;
    }
    return w * h * 4u;
}

[[nodiscard]] std::vector<AxisBoxSpan> buildAxisBoxSpans(uint32_t srcLen, uint32_t dstLen) {
    std::vector<AxisBoxSpan> spans(dstLen);
    const double srcD = static_cast<double>(srcLen);
    const double dstD = static_cast<double>(dstLen);

    for (uint32_t i = 0; i < dstLen; ++i) {
        const double s0 = std::clamp((static_cast<double>(i) * srcD) / dstD, 0.0, srcD);
        const double s1 = (i + 1u == dstLen)
                              ? srcD
                              : std::clamp((static_cast<double>(i + 1u) * srcD) / dstD, 0.0, srcD);
        const uint32_t first = std::min(srcLen - 1u, static_cast<uint32_t>(std::floor(s0)));
        const uint32_t end = std::min(srcLen, static_cast<uint32_t>(std::ceil(s1)));
        const uint32_t last = (end > first) ? (end - 1u) : first;

        AxisBoxSpan span{};
        span.first = first;
        span.last = last;
        if (first == last) {
            span.firstWeight = 1.0;
            span.lastWeight = 1.0;
            span.invTotalWeight = 1.0;
        } else {
            span.firstWeight = std::clamp((static_cast<double>(first) + 1.0) - s0, 0.0, 1.0);
            span.lastWeight = std::clamp(s1 - static_cast<double>(last), 0.0, 1.0);
            const double interiorCount =
                (last > first + 1u) ? static_cast<double>(last - first - 1u) : 0.0;
            const double totalWeight = span.firstWeight + interiorCount + span.lastWeight;
            span.invTotalWeight = (totalWeight > 0.0) ? (1.0 / totalWeight) : 0.0;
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

    const size_t maxBytes =
        std::min(static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max()),
                 std::vector<uint8_t>{}.max_size());
    const size_t expectedSrcBytes = checkedRgba8ByteCount(srcW, srcH, maxBytes);
    const size_t dstBytes = checkedRgba8ByteCount(dstW, dstH, maxBytes);
    if (expectedSrcBytes == 0u || dstBytes == 0u || src.size() < expectedSrcBytes) {
        return {};
    }

    const size_t maxSpans = std::vector<AxisBoxSpan>{}.max_size();
    if (static_cast<size_t>(dstW) > maxSpans || static_cast<size_t>(dstH) > maxSpans) {
        return {};
    }

    std::vector<uint8_t> dst(dstBytes);
    const std::vector<AxisBoxSpan> xSpans = buildAxisBoxSpans(srcW, dstW);
    const std::vector<AxisBoxSpan> ySpans = buildAxisBoxSpans(srcH, dstH);
    const size_t srcStride = static_cast<size_t>(srcW) * 4u;
    const uint8_t* srcPtr = src.data();

    for (uint32_t dy = 0; dy < dstH; ++dy) {
        const AxisBoxSpan& ys = ySpans[dy];
        uint8_t* dstRow = dst.data() + static_cast<size_t>(dy) * static_cast<size_t>(dstW) * 4u;

        for (uint32_t dx = 0; dx < dstW; ++dx) {
            const AxisBoxSpan& xs = xSpans[dx];
            double r = 0.0;
            double g = 0.0;
            double b = 0.0;
            double a = 0.0;

            for (uint32_t sy = ys.first; sy <= ys.last; ++sy) {
                const double wy =
                    (sy == ys.first) ? ys.firstWeight : ((sy == ys.last) ? ys.lastWeight : 1.0);
                const uint8_t* srcRow = srcPtr + static_cast<size_t>(sy) * srcStride;

                double rowR = 0.0;
                double rowG = 0.0;
                double rowB = 0.0;
                double rowA = 0.0;
                for (uint32_t sx = xs.first; sx <= xs.last; ++sx) {
                    const double wx =
                        (sx == xs.first) ? xs.firstWeight : ((sx == xs.last) ? xs.lastWeight : 1.0);
                    const uint8_t* px = srcRow + static_cast<size_t>(sx) * 4u;
                    rowR += static_cast<double>(px[0]) * wx;
                    rowG += static_cast<double>(px[1]) * wx;
                    rowB += static_cast<double>(px[2]) * wx;
                    rowA += static_cast<double>(px[3]) * wx;
                }

                r += rowR * wy;
                g += rowG * wy;
                b += rowB * wy;
                a += rowA * wy;
            }

            const double invArea = xs.invTotalWeight * ys.invTotalWeight;
            uint8_t* outPx = dstRow + static_cast<size_t>(dx) * 4u;
            outPx[0] = static_cast<uint8_t>(std::clamp(r * invArea + 0.5, 0.0, 255.0));
            outPx[1] = static_cast<uint8_t>(std::clamp(g * invArea + 0.5, 0.0, 255.0));
            outPx[2] = static_cast<uint8_t>(std::clamp(b * invArea + 0.5, 0.0, 255.0));
            outPx[3] = static_cast<uint8_t>(std::clamp(a * invArea + 0.5, 0.0, 255.0));
        }
    }

    return dst;
}

} // namespace rs::gfx
