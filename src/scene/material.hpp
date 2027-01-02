#pragma once

#include "core/ids.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <string>

namespace rs::scene {

/// glTF 2.0 / PBR surface alpha compositing mode.
enum class AlphaMode : uint8_t {
    Opaque = 0, // Fully opaque surface (alpha channel ignored)
    Mask = 1,   // Hard alpha cutout: passes ray through when `opacity * tex.a < alphaCutoff`
    Blend = 2,  // Stochastic transparency: passes ray through with probability `1 - opacity * tex.a`
};

/// Forward-compatible physically-based material definition (linear RGB throughout).
/// Supports Epic 2 Whitted/Blinn-Phong and Epic 3-4 glTF 2.0 PBR + KHR_materials_* extensions
/// (metallic-roughness, anisotropy, clearcoat, transmission, IOR, Beer-Lambert volume, emissive,
/// alpha cutout & opacity).
struct Material {
    core::MaterialId id{};
    std::string name = "Material";

    // Base surface properties (linear RGB)
    glm::vec3 albedo{0.78f, 0.78f, 0.80f};
    glm::vec3 specular{1.0f, 1.0f, 1.0f};
    float shininess = 32.0f;

    // Reflection / dielectric transmission / emission
    float reflectivity = 0.0f;
    float transmission = 0.0f;
    float ior = 1.5f;
    glm::vec3 emission{0.0f};
    float emissiveStrength = 1.0f; // KHR_materials_emissive_strength (HDR radiance multiplier)

    // Core glTF 2.0 PBR metallic-roughness
    float metallic = 0.0f;
    float roughness = 0.5f;

    // Epic 4 glTF 2.0 PBR extensions (KHR_materials_anisotropy, _clearcoat, _volume)
    float anisotropy = 0.0f;            // [0, 1] brushed-metal / directional microfacet stretch
    float anisotropyRotationDeg = 0.0f; // [0, 360] tangent-plane rotation in degrees
    float clearcoat = 0.0f;             // [0, 1] dielectric IOR 1.5 top lacquer coat weight
    float clearcoatRoughness = 0.05f;   // [0.01, 1] top coat microfacet roughness
    glm::vec3 volumeAttenuationColor{1.0f, 1.0f, 1.0f}; // Beer-Lambert tint inside glass
    float volumeAttenuationDistance = 0.0f; // <= 0 = clear (no absorption), > 0 = meters

    // glTF 2.0 Alpha Cutout & Opacity (Issue #75)
    AlphaMode alphaMode = AlphaMode::Opaque;
    float alphaCutoff = 0.5f; // [0, 1] hard cutout threshold when alphaMode == AlphaMode::Mask
    float opacity = 1.0f;     // [0, 1] scalar base-color alpha multiplier (baseColorFactor[3])

    // glTF 2.0 Cloth Sheen (KHR_materials_sheen — Issue #76)
    glm::vec3 sheenColor{0.0f, 0.0f, 0.0f}; // Linear RGB grazing microfiber sheen color
    float sheenRoughness = 0.5f;            // [0.01, 1] Charlie sheen microfacet roughness

    // glTF 2.0 Thin-Film Iridescence (KHR_materials_iridescence — Issue #76)
    float iridescence = 0.0f;               // [0, 1] thin-film interference blend weight
    float iridescenceIor = 1.3f;            // [1.0, 3.0] dielectric thin-film refractive index
    float iridescenceThicknessMin = 100.0f; // [0, 2000] nm (used with thickness texture)
    float iridescenceThicknessMax = 400.0f; // [0, 2000] nm (constant thickness when no texture)

    // glTF 2.0 Chromatic Dispersion & Nested Dielectrics (KHR_materials_dispersion — Issue #77)
    float dispersion = 0.0f;    // [0, 5.0] glTF 2.0 dispersion = 20 / V_d (0 = non-dispersive)
    int32_t mediumPriority = 0; // [-100, 100] nested dielectric priority (higher wins on overlap)

    // Random-Walk Subsurface Scattering (SSS — Issue #78)
    float subsurfaceWeight = 0.0f;                // [0, 1] diffuse -> volumetric SSS blend weight
    glm::vec3 subsurfaceRadius{1.0f, 0.2f, 0.1f}; // [0.001, 100] RGB mean free path (meters)
    float subsurfaceAnisotropy = 0.0f;            // [-0.9, 0.9] Henyey-Greenstein phase g

    // Epic 3 & 4 surface texture asset slots (invalid TextureId = unset / constant factor only)
    core::TextureId albedoTextureId{};
    core::TextureId normalTextureId{};
    core::TextureId metallicRoughnessTextureId{};
    core::TextureId emissiveTextureId{};
    core::TextureId sheenColorTextureId{};
    core::TextureId sheenRoughnessTextureId{};
    core::TextureId iridescenceTextureId{};
    core::TextureId iridescenceThicknessTextureId{};
    float normalStrength = 1.0f;

    [[nodiscard]] bool operator==(const Material&) const noexcept = default;
};

} // namespace rs::scene
