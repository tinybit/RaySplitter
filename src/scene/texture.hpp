#pragma once

#include "core/ids.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <string>
#include <vector>

namespace rs::scene {

enum class TextureColorSpace {
    Srgb,     // 8-bit sRGB RGBA8 image (albedo, emissive) — decoded to linear on sample
    Linear,   // 8-bit linear RGBA8 data image (normal map, metallic-roughness)
    HdrFloat, // 32-bit float linear RGB image (Radiance .hdr equirectangular HDRI)
};

/// Immutable 2D image / HDRI asset owned via std::shared_ptr<const Texture> inside Scene.
/// Zero GPU/SDL/ImGui dependencies; safe for concurrent multi-threaded ray sampling.
struct Texture {
    core::TextureId id{};
    std::string name = "Texture";
    std::string sourcePath; // UTF-8 path on disk (empty for embedded/procedural textures)
    TextureColorSpace colorSpace = TextureColorSpace::Srgb;

    uint32_t width = 0;
    uint32_t height = 0;

    // Populated for Srgb / Linear (size == width * height * 4, top-down RGBA8)
    std::vector<uint8_t> rgba8;

    // Populated for HdrFloat (size == width * height * 3, top-down linear RGB32F)
    std::vector<float> rgbFloat;

    // Optional original compressed file payload (e.g., "image/jpeg", "image/png",
    // "image/vnd.radiance") preserved on load so .raysplitter / .glb exports embed compact bytes
    // in milliseconds without re-encoding 4K images. Excluded from logical equality comparisons.
    std::vector<uint8_t> encodedBytes;
    std::string encodedMimeType;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] bool isHdr() const noexcept { return colorSpace == TextureColorSpace::HdrFloat; }

    /// Bilinearly samples the texture with repeat/wrap UV addressing (origin top-left matching
    /// glTF/OBJ decoded images). Always returns linear RGB + alpha in [0, 1] (or HDR RGB + 1).
    [[nodiscard]] glm::vec4 sampleBilinear(glm::vec2 uv) const noexcept;

    /// Bilinearly samples an equirectangular (lat-long) environment map for a normalized world
    /// direction `worldDir` with optional horizontal yaw rotation in degrees.
    [[nodiscard]] glm::vec3 sampleEnvironment(const glm::vec3& worldDir,
                                              float rotationDeg = 0.0f) const noexcept;

    /// Creates a crisp procedural checkerboard RGBA8 texture (useful for tests & diagnostics).
    [[nodiscard]] static Texture makeCheckerboard(uint32_t width, uint32_t height,
                                                  uint32_t cellSize = 8);

    [[nodiscard]] bool operator==(const Texture& other) const noexcept {
        return id == other.id && name == other.name && sourcePath == other.sourcePath &&
               colorSpace == other.colorSpace && width == other.width && height == other.height &&
               rgba8 == other.rgba8 && rgbFloat == other.rgbFloat;
    }
};

} // namespace rs::scene
