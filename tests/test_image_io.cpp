#include "io/image_io.hpp"
#include "io/io_utils.hpp"
#include "io/texture_io.hpp"
#include "scene/framebuffer.hpp"

#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::array<uint8_t, 8> kPngSignature = {
    0x89U, 'P', 'N', 'G', 0x0DU, 0x0AU, 0x1AU, 0x0AU,
};

struct TempPngFileGuard {
    std::filesystem::path path;

    explicit TempPngFileGuard(std::string_view tag) {
        static std::atomic<uint64_t> s_counter{0};
        const auto nowTicks = std::chrono::steady_clock::now().time_since_epoch().count();
        const uint64_t seq = s_counter.fetch_add(1, std::memory_order_relaxed);
        const std::string filename = "raysplitter_test_" + std::string(tag) + "_" +
                                     std::to_string(nowTicks) + "_" + std::to_string(seq) + ".png";
        path = std::filesystem::temp_directory_path() / filename;
    }

    ~TempPngFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        std::filesystem::path tmp = path;
        tmp += ".tmp";
        std::filesystem::remove(tmp, ec);
        std::filesystem::path bak = path;
        bak += ".raysplitter.bak";
        std::filesystem::remove(bak, ec);
    }

    TempPngFileGuard(const TempPngFileGuard&) = delete;
    TempPngFileGuard& operator=(const TempPngFileGuard&) = delete;
};

[[nodiscard]] std::vector<uint8_t> readFileBytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    REQUIRE(in.is_open());
    const std::streampos endPos = in.tellg();
    REQUIRE(endPos >= 0);
    std::vector<uint8_t> bytes(static_cast<size_t>(endPos));
    in.seekg(0, std::ios::beg);
    if (!bytes.empty()) {
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        REQUIRE(static_cast<bool>(in));
    }
    return bytes;
}

[[nodiscard]] uint32_t readBigEndianU32(const std::vector<uint8_t>& bytes, size_t offset) {
    REQUIRE(bytes.size() >= offset + 4);
    return (static_cast<uint32_t>(bytes[offset + 0]) << 24U) |
           (static_cast<uint32_t>(bytes[offset + 1]) << 16U) |
           (static_cast<uint32_t>(bytes[offset + 2]) << 8U) |
           static_cast<uint32_t>(bytes[offset + 3]);
}

void requireValidPngHeader(const std::vector<uint8_t>& bytes, uint32_t expectedWidth,
                           uint32_t expectedHeight) {
    REQUIRE(bytes.size() > 64);
    for (size_t i = 0; i < kPngSignature.size(); ++i) {
        REQUIRE(bytes[i] == kPngSignature[i]);
    }
    // IHDR chunk immediately follows the 8-byte PNG signature: length (13), type "IHDR",
    // then big-endian width, height, bit depth (8), and color type (6 = RGBA).
    REQUIRE(readBigEndianU32(bytes, 8) == 13U);
    REQUIRE(bytes[12] == 'I');
    REQUIRE(bytes[13] == 'H');
    REQUIRE(bytes[14] == 'D');
    REQUIRE(bytes[15] == 'R');
    REQUIRE(readBigEndianU32(bytes, 16) == expectedWidth);
    REQUIRE(readBigEndianU32(bytes, 20) == expectedHeight);
    REQUIRE(bytes[24] == 8U);
    REQUIRE(bytes[25] == 6U);
}

void fillGradientFramebuffer(rs::scene::Framebuffer& fb, uint32_t width, uint32_t height) {
    fb.resize(width, height);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const float r =
                (width > 1) ? static_cast<float>(x) / static_cast<float>(width - 1) : 1.0f;
            const float g =
                (height > 1) ? static_cast<float>(y) / static_cast<float>(height - 1) : 1.0f;
            const float b = 0.2f + 0.6f * (1.0f - r);
            fb.setPixelLinear(x, y, glm::vec3{r, g, b});
        }
    }
}

[[nodiscard]] std::vector<uint8_t> makeGradientRgba8(uint32_t width, uint32_t height) {
    std::vector<uint8_t> pixels(static_cast<size_t>(width) * static_cast<size_t>(height) * 4U);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t base = (static_cast<size_t>(y) * static_cast<size_t>(width) + x) * 4U;
            pixels[base + 0] = static_cast<uint8_t>((x * 255U) / (width > 1 ? width - 1 : 1));
            pixels[base + 1] = static_cast<uint8_t>((y * 255U) / (height > 1 ? height - 1 : 1));
            pixels[base + 2] = static_cast<uint8_t>(((x + y) * 127U) / (width + height));
            pixels[base + 3] = 255U;
        }
    }
    return pixels;
}

} // namespace

TEST_CASE("saveFramebufferToPng writes a valid PNG file cleanly", "[io][image_io]") {
    TempPngFileGuard tempFile("fb_gradient");
    constexpr uint32_t kWidth = 16;
    constexpr uint32_t kHeight = 12;

    rs::scene::Framebuffer fb;
    fillGradientFramebuffer(fb, kWidth, kHeight);
    const auto res = rs::io::saveFramebufferToPng(fb, tempFile.path);
    REQUIRE(res.isOk());
    REQUIRE(std::filesystem::exists(tempFile.path));

    std::filesystem::path tmpArtifact = tempFile.path;
    tmpArtifact += ".tmp";
    REQUIRE_FALSE(std::filesystem::exists(tmpArtifact));

    const std::vector<uint8_t> bytes = readFileBytes(tempFile.path);
    requireValidPngHeader(bytes, kWidth, kHeight);
}

TEST_CASE("saveRgba8ToPng writes a valid PNG file cleanly", "[io][image_io]") {
    TempPngFileGuard tempFile("rgba8_gradient");
    constexpr uint32_t kWidth = 16;
    constexpr uint32_t kHeight = 12;

    const std::vector<uint8_t> pixels = makeGradientRgba8(kWidth, kHeight);
    const auto res = rs::io::saveRgba8ToPng(kWidth, kHeight, pixels, tempFile.path);
    REQUIRE(res.isOk());
    REQUIRE(std::filesystem::exists(tempFile.path));

    std::filesystem::path tmpArtifact = tempFile.path;
    tmpArtifact += ".tmp";
    REQUIRE_FALSE(std::filesystem::exists(tmpArtifact));

    const std::vector<uint8_t> bytes = readFileBytes(tempFile.path);
    requireValidPngHeader(bytes, kWidth, kHeight);
}

TEST_CASE("saveFramebufferToPng atomically overwrites an existing PNG file", "[io][image_io]") {
    TempPngFileGuard tempFile("overwrite");

    rs::scene::Framebuffer first;
    fillGradientFramebuffer(first, 8, 6);
    REQUIRE(rs::io::saveFramebufferToPng(first, tempFile.path).isOk());
    requireValidPngHeader(readFileBytes(tempFile.path), 8, 6);

    rs::scene::Framebuffer second;
    fillGradientFramebuffer(second, 16, 12);
    const auto overwriteRes = rs::io::saveFramebufferToPng(second, tempFile.path);
    REQUIRE(overwriteRes.isOk());

    std::filesystem::path tmpArtifact = tempFile.path;
    tmpArtifact += ".tmp";
    REQUIRE_FALSE(std::filesystem::exists(tmpArtifact));

    std::filesystem::path bakArtifact = tempFile.path;
    bakArtifact += ".raysplitter.bak";
    REQUIRE_FALSE(std::filesystem::exists(bakArtifact));

    requireValidPngHeader(readFileBytes(tempFile.path), 16, 12);
}

TEST_CASE("PNG export rejects invalid inputs cleanly", "[io][image_io]") {
    TempPngFileGuard tempFile("errors");

    SECTION("Empty framebuffer") {
        const rs::scene::Framebuffer emptyFb;
        const auto res = rs::io::saveFramebufferToPng(emptyFb, tempFile.path);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
        REQUIRE_FALSE(std::filesystem::exists(tempFile.path));
    }

    SECTION("Zero dimensions") {
        const std::vector<uint8_t> pixels(16, 255U);
        REQUIRE(rs::io::saveRgba8ToPng(0, 4, pixels, tempFile.path).isErr());
        REQUIRE(rs::io::saveRgba8ToPng(4, 0, pixels, tempFile.path).isErr());
        REQUIRE(rs::io::saveRgba8ToPng(0, 0, pixels, tempFile.path).isErr());
        REQUIRE_FALSE(std::filesystem::exists(tempFile.path));
    }

    SECTION("Undersized RGBA8 buffer") {
        const std::vector<uint8_t> tooSmall(16U * 12U * 4U - 1U, 128U);
        const auto res = rs::io::saveRgba8ToPng(16, 12, tooSmall, tempFile.path);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());

        const std::vector<uint8_t> emptyBuf;
        REQUIRE(rs::io::saveRgba8ToPng(4, 4, emptyBuf, tempFile.path).isErr());
        REQUIRE_FALSE(std::filesystem::exists(tempFile.path));
    }

    SECTION("Empty path") {
        const std::vector<uint8_t> pixels = makeGradientRgba8(4, 4);
        const auto rawRes = rs::io::saveRgba8ToPng(4, 4, pixels, std::filesystem::path{});
        REQUIRE(rawRes.isErr());
        REQUIRE_FALSE(rawRes.error().empty());

        rs::scene::Framebuffer fb;
        fillGradientFramebuffer(fb, 4, 4);
        const auto fbRes = rs::io::saveFramebufferToPng(fb, std::filesystem::path{});
        REQUIRE(fbRes.isErr());
        REQUIRE_FALSE(fbRes.error().empty());
    }

    SECTION("Directory path") {
        const std::filesystem::path dirPath = std::filesystem::temp_directory_path();
        const std::vector<uint8_t> pixels = makeGradientRgba8(4, 4);
        const auto rawRes = rs::io::saveRgba8ToPng(4, 4, pixels, dirPath);
        REQUIRE(rawRes.isErr());
        REQUIRE_FALSE(rawRes.error().empty());

        rs::scene::Framebuffer fb;
        fillGradientFramebuffer(fb, 4, 4);
        const auto fbRes = rs::io::saveFramebufferToPng(fb, dirPath);
        REQUIRE(fbRes.isErr());
        REQUIRE_FALSE(fbRes.error().empty());
    }

    SECTION("Oversized dimensions rejected safely before stb_image_write 32-bit int math") {
        TempPngFileGuard tempFile("oversized");
        const std::vector<uint8_t> dummy(16, 255U);
        const auto res = rs::io::saveRgba8ToPng(33000, 33000, dummy, tempFile.path);
        REQUIRE(res.isErr());
        REQUIRE_FALSE(res.error().empty());
    }
}

TEST_CASE("Audit Wave 2: io_utils UTF-8/JSON/URI/MIME guards, truncated HDR rejection, and PNG "
          "16384 limit alignment",
          "[io][image_io][audit]") {
    SECTION("C2-003 & C2-005: sanitizeUtf8, dumpJsonSafe, and decodeGltfJsonString") {
        const std::string badUtf8 = std::string("M\xE9tal"); // Latin-1 byte 0xE9
        const std::string clean = rs::io::sanitizeUtf8(badUtf8);
        REQUIRE_FALSE(clean.empty());
        nlohmann::json obj = {{"name", badUtf8}};
        const std::string dumped = rs::io::dumpJsonSafe(obj);
        REQUIRE(dumped.find("M") != std::string::npos);

        // Escaped quotes/backslashes/unicode must unescape cleanly without exponential growth.
        CHECK(rs::io::decodeGltfJsonString("Wall \\\"A\\\" \\\\ \\u0041") == "Wall \"A\" \\ A");
    }

    SECTION("C2-006: kMaxPngFilteredBytes accommodates full 16384x16384 RGBA8") {
        const uint64_t expected16k = (16384ull * 4ull + 1ull) * 16384ull;
        CHECK(rs::io::kMaxImageDimension == 16384u);
        CHECK(rs::io::kMaxPngFilteredBytes >= expected16k);
    }

    SECTION("C2-008: resolveSafeRelativeAssetPath blocks traversal, absolute paths, and %00 NULs") {
        const auto baseDir = std::filesystem::temp_directory_path();
        CHECK(rs::io::resolveSafeRelativeAssetPath(baseDir, "../etc/passwd").isErr());
        CHECK(rs::io::resolveSafeRelativeAssetPath(baseDir, "/etc/passwd").isErr());
        CHECK(rs::io::resolveSafeRelativeAssetPath(baseDir, "foo%00.png", true).isErr());
        CHECK(rs::io::resolveSafeRelativeAssetPath(baseDir, "C:\\Windows\\win.ini").isErr());
        CHECK(rs::io::resolveSafeRelativeAssetPath(baseDir, "\\\\server\\share\\x.png").isErr());
    }

    SECTION("C2-019: Truncated Radiance HDR RLE file is rejected cleanly without UB") {
        const std::string truncatedHdr =
            "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 16\n\x02\x02";
        const std::span<const uint8_t> bytes{reinterpret_cast<const uint8_t*>(truncatedHdr.data()),
                                             truncatedHdr.size()};
        const auto res =
            rs::io::loadTextureFromMemory(bytes, rs::scene::TextureColorSpace::HdrFloat, "trunc");
        CHECK(res.isErr());
    }
}
