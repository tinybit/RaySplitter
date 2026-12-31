#pragma once

#include "core/ids.hpp"

#include <glm/glm.hpp>
#include <string>

namespace rs::scene {

/// Forward-compatible physically-based material definition (linear RGB throughout).
/// Supports Epic 2 Whitted/Blinn-Phong and Epic 3-4 glTF 2.0 PBR + KHR_materials_* extensions
/// (metallic-roughness, anisotropy, clearcoat, transmission, IOR, Beer-Lambert volume, emissive).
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

    // Epic 3 surface texture asset slots (invalid TextureId = unset / constant factor only)
    core::TextureId albedoTextureId{};
    core::TextureId normalTextureId{};
    core::TextureId metallicRoughnessTextureId{};
    core::TextureId emissiveTextureId{};
    float normalStrength = 1.0f;

    [[nodiscard]] bool operator==(const Material&) const noexcept = default;
};

} // namespace rs::scene
