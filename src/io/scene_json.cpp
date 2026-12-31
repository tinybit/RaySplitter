#include "io/scene_json.hpp"

#include "io/mesh_import.hpp"
#include "io/recent_files.hpp"
#include "io/texture_io.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rs::io {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kAppName = "RaySplitter";

[[nodiscard]] std::string toLowerAscii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char ch : text) {
        if (ch >= 'A' && ch <= 'Z') {
            out.push_back(static_cast<char>(ch - 'A' + 'a'));
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

[[nodiscard]] std::string joinContext(std::string_view parent, std::string_view child) {
    std::string out;
    out.reserve(parent.size() + 1 + child.size());
    out.append(parent);
    out.push_back('.');
    out.append(child);
    return out;
}

[[nodiscard]] std::string indexedContext(std::string_view arrayName, size_t index) {
    return std::string(arrayName) + "[" + std::to_string(index) + "]";
}

[[nodiscard]] std::string_view projectionToString(scene::ProjectionType type) noexcept {
    switch (type) {
    case scene::ProjectionType::Perspective:
        return "perspective";
    case scene::ProjectionType::Orthographic:
        return "orthographic";
    }
    return "perspective";
}

[[nodiscard]] core::Result<scene::ProjectionType> projectionFromString(std::string_view text,
                                                                       std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "perspective") {
        return core::Result<scene::ProjectionType>::ok(scene::ProjectionType::Perspective);
    }
    if (lower == "orthographic") {
        return core::Result<scene::ProjectionType>::ok(scene::ProjectionType::Orthographic);
    }
    return core::Result<scene::ProjectionType>::err(
        std::string(context) + ": unknown projection type '" + std::string(text) + "'");
}

[[nodiscard]] std::string_view primitiveToString(scene::PrimitiveType type) noexcept {
    switch (type) {
    case scene::PrimitiveType::Sphere:
        return "sphere";
    case scene::PrimitiveType::Box:
        return "box";
    case scene::PrimitiveType::Cylinder:
        return "cylinder";
    case scene::PrimitiveType::Cone:
        return "cone";
    case scene::PrimitiveType::Plane:
        return "plane";
    case scene::PrimitiveType::Mesh:
        return "mesh";
    }
    return "sphere";
}

[[nodiscard]] core::Result<scene::PrimitiveType> primitiveFromString(std::string_view text,
                                                                     std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "sphere") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Sphere);
    }
    if (lower == "box") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Box);
    }
    if (lower == "cylinder") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Cylinder);
    }
    if (lower == "cone") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Cone);
    }
    if (lower == "plane") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Plane);
    }
    if (lower == "mesh") {
        return core::Result<scene::PrimitiveType>::ok(scene::PrimitiveType::Mesh);
    }
    return core::Result<scene::PrimitiveType>::err(
        std::string(context) + ": unknown primitive type '" + std::string(text) + "'");
}

[[nodiscard]] std::string_view
textureColorSpaceToString(scene::TextureColorSpace colorSpace) noexcept {
    switch (colorSpace) {
    case scene::TextureColorSpace::Srgb:
        return "srgb";
    case scene::TextureColorSpace::Linear:
        return "linear";
    case scene::TextureColorSpace::HdrFloat:
        return "hdr_float";
    }
    return "srgb";
}

[[nodiscard]] core::Result<scene::TextureColorSpace>
textureColorSpaceFromString(std::string_view text, std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "srgb") {
        return core::Result<scene::TextureColorSpace>::ok(scene::TextureColorSpace::Srgb);
    }
    if (lower == "linear") {
        return core::Result<scene::TextureColorSpace>::ok(scene::TextureColorSpace::Linear);
    }
    if (lower == "hdr_float" || lower == "hdr") {
        return core::Result<scene::TextureColorSpace>::ok(scene::TextureColorSpace::HdrFloat);
    }
    return core::Result<scene::TextureColorSpace>::err(
        std::string(context) + ": unknown texture colorSpace '" + std::string(text) +
        "' (expected srgb, linear, or hdr_float)");
}

[[nodiscard]] std::string_view lightTypeToString(scene::LightType type) noexcept {
    switch (type) {
    case scene::LightType::Point:
        return "point";
    case scene::LightType::Directional:
        return "directional";
    case scene::LightType::Area:
        return "area";
    }
    return "point";
}

[[nodiscard]] core::Result<scene::LightType> lightTypeFromString(std::string_view text,
                                                                 std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "point") {
        return core::Result<scene::LightType>::ok(scene::LightType::Point);
    }
    if (lower == "directional") {
        return core::Result<scene::LightType>::ok(scene::LightType::Directional);
    }
    if (lower == "area") {
        return core::Result<scene::LightType>::ok(scene::LightType::Area);
    }
    return core::Result<scene::LightType>::err(std::string(context) + ": unknown light type '" +
                                               std::string(text) + "'");
}

[[nodiscard]] std::string_view samplePatternToString(scene::SamplePattern pattern) noexcept {
    switch (pattern) {
    case scene::SamplePattern::R2QuasiRandom:
        return "r2";
    case scene::SamplePattern::Stratified:
        return "stratified";
    case scene::SamplePattern::UniformGrid:
        return "uniform_grid";
    case scene::SamplePattern::Random:
        return "random";
    }
    return "r2";
}

[[nodiscard]] core::Result<scene::SamplePattern> samplePatternFromString(std::string_view text,
                                                                         std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "r2") {
        return core::Result<scene::SamplePattern>::ok(scene::SamplePattern::R2QuasiRandom);
    }
    if (lower == "stratified") {
        return core::Result<scene::SamplePattern>::ok(scene::SamplePattern::Stratified);
    }
    if (lower == "uniform_grid") {
        return core::Result<scene::SamplePattern>::ok(scene::SamplePattern::UniformGrid);
    }
    if (lower == "random") {
        return core::Result<scene::SamplePattern>::ok(scene::SamplePattern::Random);
    }
    return core::Result<scene::SamplePattern>::err(
        std::string(context) + ": unknown sample pattern '" + std::string(text) +
        "' (expected r2, stratified, uniform_grid, or random)");
}

[[nodiscard]] std::string_view
reconstructionFilterToString(scene::ReconstructionFilter filter) noexcept {
    switch (filter) {
    case scene::ReconstructionFilter::Mitchell:
        return "mitchell";
    case scene::ReconstructionFilter::BlackmanHarris:
        return "blackman_harris";
    case scene::ReconstructionFilter::Gaussian:
        return "gaussian";
    case scene::ReconstructionFilter::Tent:
        return "tent";
    case scene::ReconstructionFilter::Box:
        return "box";
    }
    return "mitchell";
}

[[nodiscard]] core::Result<scene::ReconstructionFilter>
reconstructionFilterFromString(std::string_view text, std::string_view context) {
    const std::string lower = toLowerAscii(text);
    if (lower == "mitchell") {
        return core::Result<scene::ReconstructionFilter>::ok(scene::ReconstructionFilter::Mitchell);
    }
    if (lower == "blackman_harris") {
        return core::Result<scene::ReconstructionFilter>::ok(
            scene::ReconstructionFilter::BlackmanHarris);
    }
    if (lower == "gaussian") {
        return core::Result<scene::ReconstructionFilter>::ok(scene::ReconstructionFilter::Gaussian);
    }
    if (lower == "tent") {
        return core::Result<scene::ReconstructionFilter>::ok(scene::ReconstructionFilter::Tent);
    }
    if (lower == "box") {
        return core::Result<scene::ReconstructionFilter>::ok(scene::ReconstructionFilter::Box);
    }
    return core::Result<scene::ReconstructionFilter>::err(
        std::string(context) + ": unknown reconstruction filter '" + std::string(text) +
        "' (expected mitchell, blackman_harris, gaussian, tent, or box)");
}

// -----------------------------------------------------------------------------
// Serialization Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] core::Result<double> finiteFloatToJson(float value, std::string_view context) {
    if (!std::isfinite(value)) {
        return core::Result<double>::err(std::string(context) +
                                         ": cannot serialize non-finite floating-point value");
    }
    return core::Result<double>::ok(static_cast<double>(value));
}

[[nodiscard]] core::Result<Json> vec2ToJson(const glm::vec2& vec, std::string_view context) {
    if (!std::isfinite(vec.x) || !std::isfinite(vec.y)) {
        return core::Result<Json>::err(std::string(context) +
                                       ": cannot serialize vec2 containing non-finite components");
    }
    return core::Result<Json>::ok(Json::array({
        static_cast<double>(vec.x),
        static_cast<double>(vec.y),
    }));
}

[[nodiscard]] core::Result<Json> vec3ToJson(const glm::vec3& vec, std::string_view context) {
    if (!std::isfinite(vec.x) || !std::isfinite(vec.y) || !std::isfinite(vec.z)) {
        return core::Result<Json>::err(std::string(context) +
                                       ": cannot serialize vec3 containing non-finite components");
    }
    return core::Result<Json>::ok(Json::array({
        static_cast<double>(vec.x),
        static_cast<double>(vec.y),
        static_cast<double>(vec.z),
    }));
}

[[nodiscard]] core::Result<Json> vec4ToJson(const glm::vec4& vec, std::string_view context) {
    if (!std::isfinite(vec.x) || !std::isfinite(vec.y) || !std::isfinite(vec.z) ||
        !std::isfinite(vec.w)) {
        return core::Result<Json>::err(std::string(context) +
                                       ": cannot serialize vec4 containing non-finite components");
    }
    return core::Result<Json>::ok(Json::array({
        static_cast<double>(vec.x),
        static_cast<double>(vec.y),
        static_cast<double>(vec.z),
        static_cast<double>(vec.w),
    }));
}

[[nodiscard]] core::Result<Json> transformToJson(const core::Transform& transform,
                                                 std::string_view context) {
    auto posRes = vec3ToJson(transform.position, joinContext(context, "position"));
    if (!posRes) {
        return posRes;
    }
    auto rotRes = vec3ToJson(transform.rotationDeg, joinContext(context, "rotationDeg"));
    if (!rotRes) {
        return rotRes;
    }
    auto scaleRes = vec3ToJson(transform.scale, joinContext(context, "scale"));
    if (!scaleRes) {
        return scaleRes;
    }

    Json out = Json::object();
    out["position"] = std::move(posRes).value();
    out["rotationDeg"] = std::move(rotRes).value();
    out["scale"] = std::move(scaleRes).value();
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> renderSettingsToJson(const scene::RenderSettings& settings) {
    auto bgRes = vec3ToJson(settings.backgroundColor, "renderSettings.backgroundColor");
    if (!bgRes) {
        return bgRes;
    }
    auto filterRadiusRes = finiteFloatToJson(settings.filterRadius, "renderSettings.filterRadius");
    if (!filterRadiusRes) {
        return core::Result<Json>::err(filterRadiusRes.error());
    }
    auto adaptiveThresholdRes =
        finiteFloatToJson(settings.adaptiveThreshold, "renderSettings.adaptiveThreshold");
    if (!adaptiveThresholdRes) {
        return core::Result<Json>::err(adaptiveThresholdRes.error());
    }
    auto apertureRes = finiteFloatToJson(settings.aperture, "renderSettings.aperture");
    if (!apertureRes) {
        return core::Result<Json>::err(apertureRes.error());
    }
    auto focusDistanceRes =
        finiteFloatToJson(settings.focusDistance, "renderSettings.focusDistance");
    if (!focusDistanceRes) {
        return core::Result<Json>::err(focusDistanceRes.error());
    }
    auto ambientRes = finiteFloatToJson(settings.ambientStrength, "renderSettings.ambientStrength");
    if (!ambientRes) {
        return core::Result<Json>::err(ambientRes.error());
    }
    auto envIntensityRes =
        finiteFloatToJson(settings.environmentIntensity, "renderSettings.environmentIntensity");
    if (!envIntensityRes) {
        return core::Result<Json>::err(envIntensityRes.error());
    }
    auto envRotationRes =
        finiteFloatToJson(settings.environmentRotationDeg, "renderSettings.environmentRotationDeg");
    if (!envRotationRes) {
        return core::Result<Json>::err(envRotationRes.error());
    }
    auto fogDensityRes = finiteFloatToJson(settings.fogDensity, "renderSettings.fogDensity");
    if (!fogDensityRes) {
        return core::Result<Json>::err(fogDensityRes.error());
    }
    auto fogColorRes = vec3ToJson(settings.fogColor, "renderSettings.fogColor");
    if (!fogColorRes) {
        return fogColorRes;
    }
    auto exposureRes = finiteFloatToJson(settings.exposure, "renderSettings.exposure");
    if (!exposureRes) {
        return core::Result<Json>::err(exposureRes.error());
    }
    auto fireflyClampRes = finiteFloatToJson(settings.fireflyClamp, "renderSettings.fireflyClamp");
    if (!fireflyClampRes) {
        return core::Result<Json>::err(fireflyClampRes.error());
    }

    Json out = Json::object();
    out["width"] = settings.width;
    out["height"] = settings.height;
    out["samplesPerPixel"] = settings.samplesPerPixel;
    out["maxDepth"] = settings.maxDepth;
    out["backgroundColor"] = std::move(bgRes).value();
    out["samplePattern"] = samplePatternToString(settings.samplePattern);
    out["reconstructionFilter"] = reconstructionFilterToString(settings.reconstructionFilter);
    out["filterRadius"] = filterRadiusRes.value();
    out["adaptiveSampling"] = settings.adaptiveSampling;
    out["minAdaptiveSamples"] = settings.minAdaptiveSamples;
    out["adaptiveThreshold"] = adaptiveThresholdRes.value();
    out["showSampleHeatmap"] = settings.showSampleHeatmap;
    out["enableDof"] = settings.enableDof;
    out["aperture"] = apertureRes.value();
    out["focusDistance"] = focusDistanceRes.value();
    out["useSkyGradient"] = settings.useSkyGradient;
    out["environmentTextureId"] = settings.environmentTextureId.value;
    out["environmentIntensity"] = envIntensityRes.value();
    out["environmentRotationDeg"] = envRotationRes.value();
    out["ambientStrength"] = ambientRes.value();
    out["enableShadows"] = settings.enableShadows;
    out["enableReflections"] = settings.enableReflections;
    out["enableRefractions"] = settings.enableRefractions;
    out["enableFog"] = settings.enableFog;
    out["fogDensity"] = fogDensityRes.value();
    out["fogColor"] = std::move(fogColorRes).value();
    out["exposure"] = exposureRes.value();
    out["acesToneMap"] = settings.acesToneMap;
    out["threadCount"] = settings.threadCount;
    out["pathTracerBounces"] = settings.pathTracerBounces;
    out["russianRouletteDepth"] = settings.russianRouletteDepth;
    out["fireflyClamp"] = fireflyClampRes.value();
    out["enableNextEventEstimation"] = settings.enableNextEventEstimation;
    out["enableHdriImportanceSampling"] = settings.enableHdriImportanceSampling;
    auto denoiseStrengthRes =
        finiteFloatToJson(settings.denoiseStrength, "renderSettings.denoiseStrength");
    if (!denoiseStrengthRes) {
        return core::Result<Json>::err(denoiseStrengthRes.error());
    }
    out["enableDenoise"] = settings.enableDenoise;
    out["denoiseStrength"] = denoiseStrengthRes.value();
    out["denoisePasses"] = settings.denoisePasses;
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> cameraToJson(const scene::Camera& camera) {
    auto posRes = vec3ToJson(camera.position, "renderCamera.position");
    if (!posRes) {
        return posRes;
    }
    auto targetRes = vec3ToJson(camera.target, "renderCamera.target");
    if (!targetRes) {
        return targetRes;
    }
    auto upRes = vec3ToJson(camera.up, "renderCamera.up");
    if (!upRes) {
        return upRes;
    }
    auto fovRes = finiteFloatToJson(camera.fovYDeg, "renderCamera.fovYDeg");
    if (!fovRes) {
        return core::Result<Json>::err(fovRes.error());
    }
    auto nearRes = finiteFloatToJson(camera.nearPlane, "renderCamera.nearPlane");
    if (!nearRes) {
        return core::Result<Json>::err(nearRes.error());
    }
    auto farRes = finiteFloatToJson(camera.farPlane, "renderCamera.farPlane");
    if (!farRes) {
        return core::Result<Json>::err(farRes.error());
    }
    auto orthoHalfRes = finiteFloatToJson(camera.orthoHalfHeight, "renderCamera.orthoHalfHeight");
    if (!orthoHalfRes) {
        return core::Result<Json>::err(orthoHalfRes.error());
    }
    auto orthoNearRes = finiteFloatToJson(camera.orthoNear, "renderCamera.orthoNear");
    if (!orthoNearRes) {
        return core::Result<Json>::err(orthoNearRes.error());
    }
    auto orthoFarRes = finiteFloatToJson(camera.orthoFar, "renderCamera.orthoFar");
    if (!orthoFarRes) {
        return core::Result<Json>::err(orthoFarRes.error());
    }

    Json out = Json::object();
    out["projection"] = projectionToString(camera.projection);
    out["position"] = std::move(posRes).value();
    out["target"] = std::move(targetRes).value();
    out["up"] = std::move(upRes).value();
    out["fovYDeg"] = fovRes.value();
    out["nearPlane"] = nearRes.value();
    out["farPlane"] = farRes.value();
    out["orthoHalfHeight"] = orthoHalfRes.value();
    out["orthoNear"] = orthoNearRes.value();
    out["orthoFar"] = orthoFarRes.value();
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> materialToJson(const scene::Material& material, size_t index) {
    const std::string ctx = indexedContext("materials", index);
    auto albedoRes = vec3ToJson(material.albedo, joinContext(ctx, "albedo"));
    if (!albedoRes) {
        return albedoRes;
    }
    auto specRes = vec3ToJson(material.specular, joinContext(ctx, "specular"));
    if (!specRes) {
        return specRes;
    }
    auto emissionRes = vec3ToJson(material.emission, joinContext(ctx, "emission"));
    if (!emissionRes) {
        return emissionRes;
    }
    auto shininessRes = finiteFloatToJson(material.shininess, joinContext(ctx, "shininess"));
    if (!shininessRes) {
        return core::Result<Json>::err(shininessRes.error());
    }
    auto reflRes = finiteFloatToJson(material.reflectivity, joinContext(ctx, "reflectivity"));
    if (!reflRes) {
        return core::Result<Json>::err(reflRes.error());
    }
    auto transRes = finiteFloatToJson(material.transmission, joinContext(ctx, "transmission"));
    if (!transRes) {
        return core::Result<Json>::err(transRes.error());
    }
    auto iorRes = finiteFloatToJson(material.ior, joinContext(ctx, "ior"));
    if (!iorRes) {
        return core::Result<Json>::err(iorRes.error());
    }
    auto metallicRes = finiteFloatToJson(material.metallic, joinContext(ctx, "metallic"));
    if (!metallicRes) {
        return core::Result<Json>::err(metallicRes.error());
    }
    auto roughnessRes = finiteFloatToJson(material.roughness, joinContext(ctx, "roughness"));
    if (!roughnessRes) {
        return core::Result<Json>::err(roughnessRes.error());
    }
    auto emissiveStrengthRes =
        finiteFloatToJson(material.emissiveStrength, joinContext(ctx, "emissiveStrength"));
    if (!emissiveStrengthRes) {
        return core::Result<Json>::err(emissiveStrengthRes.error());
    }
    auto anisotropyRes = finiteFloatToJson(material.anisotropy, joinContext(ctx, "anisotropy"));
    if (!anisotropyRes) {
        return core::Result<Json>::err(anisotropyRes.error());
    }
    auto anisotropyRotRes = finiteFloatToJson(material.anisotropyRotationDeg,
                                              joinContext(ctx, "anisotropyRotationDeg"));
    if (!anisotropyRotRes) {
        return core::Result<Json>::err(anisotropyRotRes.error());
    }
    auto clearcoatRes = finiteFloatToJson(material.clearcoat, joinContext(ctx, "clearcoat"));
    if (!clearcoatRes) {
        return core::Result<Json>::err(clearcoatRes.error());
    }
    auto clearcoatRoughRes =
        finiteFloatToJson(material.clearcoatRoughness, joinContext(ctx, "clearcoatRoughness"));
    if (!clearcoatRoughRes) {
        return core::Result<Json>::err(clearcoatRoughRes.error());
    }
    auto volColorRes =
        vec3ToJson(material.volumeAttenuationColor, joinContext(ctx, "volumeAttenuationColor"));
    if (!volColorRes) {
        return volColorRes;
    }
    auto volDistRes = finiteFloatToJson(material.volumeAttenuationDistance,
                                        joinContext(ctx, "volumeAttenuationDistance"));
    if (!volDistRes) {
        return core::Result<Json>::err(volDistRes.error());
    }
    auto normalStrengthRes =
        finiteFloatToJson(material.normalStrength, joinContext(ctx, "normalStrength"));
    if (!normalStrengthRes) {
        return core::Result<Json>::err(normalStrengthRes.error());
    }

    Json out = Json::object();
    out["id"] = material.id.value;
    out["name"] = material.name;
    out["albedo"] = std::move(albedoRes).value();
    out["specular"] = std::move(specRes).value();
    out["shininess"] = shininessRes.value();
    out["reflectivity"] = reflRes.value();
    out["transmission"] = transRes.value();
    out["ior"] = iorRes.value();
    out["emission"] = std::move(emissionRes).value();
    out["emissiveStrength"] = emissiveStrengthRes.value();
    out["metallic"] = metallicRes.value();
    out["roughness"] = roughnessRes.value();
    out["anisotropy"] = anisotropyRes.value();
    out["anisotropyRotationDeg"] = anisotropyRotRes.value();
    out["clearcoat"] = clearcoatRes.value();
    out["clearcoatRoughness"] = clearcoatRoughRes.value();
    out["volumeAttenuationColor"] = std::move(volColorRes).value();
    out["volumeAttenuationDistance"] = volDistRes.value();
    out["albedoTextureId"] = material.albedoTextureId.value;
    out["normalTextureId"] = material.normalTextureId.value;
    out["metallicRoughnessTextureId"] = material.metallicRoughnessTextureId.value;
    out["emissiveTextureId"] = material.emissiveTextureId.value;
    out["normalStrength"] = normalStrengthRes.value();
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> textureToJson(const scene::Texture& texture) {
    Json out = Json::object();
    out["id"] = texture.id.value;
    out["name"] = texture.name;
    out["sourcePath"] = texture.sourcePath;
    out["colorSpace"] = textureColorSpaceToString(texture.colorSpace);
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> meshToJson(const scene::TriangleMesh& mesh, size_t index) {
    const std::string ctx = indexedContext("meshes", index);
    Json out = Json::object();
    out["id"] = mesh.id.value;
    out["name"] = mesh.name;

    if (!mesh.sourcePath.empty()) {
        out["sourcePath"] = mesh.sourcePath;
        out["sourceSubmeshIndex"] = mesh.sourceSubmeshIndex;
        return core::Result<Json>::ok(std::move(out));
    }

    Json positionsJson = Json::array();
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        auto posRes = vec3ToJson(mesh.positions[i], joinContext(ctx, "positions"));
        if (!posRes) {
            return posRes;
        }
        positionsJson.push_back(std::move(posRes).value());
    }
    out["positions"] = std::move(positionsJson);

    if (mesh.normals.size() == mesh.positions.size()) {
        Json normalsJson = Json::array();
        for (size_t i = 0; i < mesh.normals.size(); ++i) {
            auto normRes = vec3ToJson(mesh.normals[i], joinContext(ctx, "normals"));
            if (!normRes) {
                return normRes;
            }
            normalsJson.push_back(std::move(normRes).value());
        }
        out["normals"] = std::move(normalsJson);
    }

    if (mesh.hasTexCoords && mesh.texCoords.size() == mesh.positions.size()) {
        Json texCoordsJson = Json::array();
        for (size_t i = 0; i < mesh.texCoords.size(); ++i) {
            auto uvRes = vec2ToJson(mesh.texCoords[i], joinContext(ctx, "texCoords"));
            if (!uvRes) {
                return uvRes;
            }
            texCoordsJson.push_back(std::move(uvRes).value());
        }
        out["texCoords"] = std::move(texCoordsJson);
    }

    if (mesh.hasTangents && mesh.tangents.size() == mesh.positions.size()) {
        Json tangentsJson = Json::array();
        for (size_t i = 0; i < mesh.tangents.size(); ++i) {
            auto tanRes = vec4ToJson(mesh.tangents[i], joinContext(ctx, "tangents"));
            if (!tanRes) {
                return tanRes;
            }
            tangentsJson.push_back(std::move(tanRes).value());
        }
        out["tangents"] = std::move(tangentsJson);
    }

    out["indices"] = mesh.indices;
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> objectToJson(const scene::SceneObject& object, size_t index) {
    const std::string ctx = indexedContext("objects", index);
    auto transformRes = transformToJson(object.transform, joinContext(ctx, "transform"));
    if (!transformRes) {
        return transformRes;
    }

    Json out = Json::object();
    out["id"] = object.id.value;
    out["name"] = object.name;
    if (!object.groupName.empty()) {
        out["groupName"] = object.groupName;
    }
    out["primitive"] = primitiveToString(object.primitive);
    if (object.meshId.valid()) {
        out["meshId"] = object.meshId.value;
    }
    out["visible"] = object.visible;
    out["materialId"] = object.materialId.value;
    out["transform"] = std::move(transformRes).value();
    return core::Result<Json>::ok(std::move(out));
}

[[nodiscard]] core::Result<Json> lightToJson(const scene::Light& light, size_t index) {
    const std::string ctx = indexedContext("lights", index);
    auto colorRes = vec3ToJson(light.color, joinContext(ctx, "color"));
    if (!colorRes) {
        return colorRes;
    }
    auto intensityRes = finiteFloatToJson(light.intensity, joinContext(ctx, "intensity"));
    if (!intensityRes) {
        return core::Result<Json>::err(intensityRes.error());
    }
    auto radiusRes = finiteFloatToJson(light.radius, joinContext(ctx, "radius"));
    if (!radiusRes) {
        return core::Result<Json>::err(radiusRes.error());
    }
    auto angularRadiusRes =
        finiteFloatToJson(light.angularRadiusDeg, joinContext(ctx, "angularRadiusDeg"));
    if (!angularRadiusRes) {
        return core::Result<Json>::err(angularRadiusRes.error());
    }
    auto widthRes = finiteFloatToJson(light.width, joinContext(ctx, "width"));
    if (!widthRes) {
        return core::Result<Json>::err(widthRes.error());
    }
    auto heightRes = finiteFloatToJson(light.height, joinContext(ctx, "height"));
    if (!heightRes) {
        return core::Result<Json>::err(heightRes.error());
    }
    auto transformRes = transformToJson(light.transform, joinContext(ctx, "transform"));
    if (!transformRes) {
        return transformRes;
    }

    Json out = Json::object();
    out["id"] = light.id.value;
    out["name"] = light.name;
    out["type"] = lightTypeToString(light.type);
    out["enabled"] = light.enabled;
    out["color"] = std::move(colorRes).value();
    out["intensity"] = intensityRes.value();
    out["radius"] = radiusRes.value();
    out["angularRadiusDeg"] = angularRadiusRes.value();
    out["width"] = widthRes.value();
    out["height"] = heightRes.value();
    out["doubleSided"] = light.doubleSided;
    out["transform"] = std::move(transformRes).value();
    return core::Result<Json>::ok(std::move(out));
}

// -----------------------------------------------------------------------------
// Deserialization & Validation Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] core::Result<float> parseFiniteFloat(const Json& value, std::string_view context) {
    if (!value.is_number()) {
        return core::Result<float>::err(std::string(context) + ": expected a finite number");
    }
    const double asDouble = value.get<double>();
    const float asFloat = static_cast<float>(asDouble);
    // Check finiteness after narrowing to float to catch double->float overflow to Inf.
    if (!std::isfinite(asDouble) || !std::isfinite(asFloat)) {
        return core::Result<float>::err(std::string(context) +
                                        ": number must be finite (NaN/Inf rejected)");
    }
    return core::Result<float>::ok(asFloat);
}

[[nodiscard]] core::Result<glm::vec2> parseVec2(const Json& value, std::string_view context) {
    if (!value.is_array() || value.size() != 2) {
        return core::Result<glm::vec2>::err(std::string(context) +
                                            ": expected a 2-element numeric array");
    }

    glm::vec2 out{0.0f};
    for (size_t i = 0; i < 2; ++i) {
        auto compRes =
            parseFiniteFloat(value.at(i), std::string(context) + "[" + std::to_string(i) + "]");
        if (!compRes) {
            return core::Result<glm::vec2>::err(compRes.error());
        }
        out[static_cast<glm::length_t>(i)] = compRes.value();
    }
    return core::Result<glm::vec2>::ok(out);
}

[[nodiscard]] core::Result<glm::vec3> parseVec3(const Json& value, std::string_view context) {
    if (!value.is_array() || value.size() != 3) {
        return core::Result<glm::vec3>::err(std::string(context) +
                                            ": expected a 3-element numeric array");
    }

    glm::vec3 out{0.0f};
    for (size_t i = 0; i < 3; ++i) {
        auto compRes =
            parseFiniteFloat(value.at(i), std::string(context) + "[" + std::to_string(i) + "]");
        if (!compRes) {
            return core::Result<glm::vec3>::err(compRes.error());
        }
        out[static_cast<glm::length_t>(i)] = compRes.value();
    }
    return core::Result<glm::vec3>::ok(out);
}

[[nodiscard]] core::Result<glm::vec4> parseVec4(const Json& value, std::string_view context) {
    if (!value.is_array() || value.size() != 4) {
        return core::Result<glm::vec4>::err(std::string(context) +
                                            ": expected a 4-element numeric array");
    }

    glm::vec4 out{0.0f};
    for (size_t i = 0; i < 4; ++i) {
        auto compRes =
            parseFiniteFloat(value.at(i), std::string(context) + "[" + std::to_string(i) + "]");
        if (!compRes) {
            return core::Result<glm::vec4>::err(compRes.error());
        }
        out[static_cast<glm::length_t>(i)] = compRes.value();
    }
    return core::Result<glm::vec4>::ok(out);
}

[[nodiscard]] core::Result<std::vector<glm::vec2>> parseVec2Array(const Json& arr,
                                                                  std::string_view context) {
    if (!arr.is_array()) {
        return core::Result<std::vector<glm::vec2>>::err(std::string(context) +
                                                         ": expected a JSON array");
    }
    std::vector<glm::vec2> out;
    if (arr.empty()) {
        return core::Result<std::vector<glm::vec2>>::ok(std::move(out));
    }

    if (arr.at(0).is_number()) {
        if (arr.size() % 2 != 0) {
            return core::Result<std::vector<glm::vec2>>::err(
                std::string(context) + ": flat vec2 array length must be a multiple of 2");
        }
        out.reserve(arr.size() / 2u);
        for (size_t i = 0; i < arr.size(); i += 2u) {
            auto xRes = parseFiniteFloat(arr.at(i + 0u), indexedContext(context, i + 0u));
            if (!xRes) {
                return core::Result<std::vector<glm::vec2>>::err(xRes.error());
            }
            auto yRes = parseFiniteFloat(arr.at(i + 1u), indexedContext(context, i + 1u));
            if (!yRes) {
                return core::Result<std::vector<glm::vec2>>::err(yRes.error());
            }
            out.emplace_back(xRes.value(), yRes.value());
        }
        return core::Result<std::vector<glm::vec2>>::ok(std::move(out));
    }

    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        auto vRes = parseVec2(arr.at(i), indexedContext(context, i));
        if (!vRes) {
            return core::Result<std::vector<glm::vec2>>::err(vRes.error());
        }
        out.push_back(vRes.value());
    }
    return core::Result<std::vector<glm::vec2>>::ok(std::move(out));
}

[[nodiscard]] core::Result<std::vector<glm::vec3>> parseVec3Array(const Json& arr,
                                                                  std::string_view context) {
    if (!arr.is_array()) {
        return core::Result<std::vector<glm::vec3>>::err(std::string(context) +
                                                         ": expected a JSON array");
    }
    std::vector<glm::vec3> out;
    if (arr.empty()) {
        return core::Result<std::vector<glm::vec3>>::ok(std::move(out));
    }

    if (arr.at(0).is_number()) {
        if (arr.size() % 3 != 0) {
            return core::Result<std::vector<glm::vec3>>::err(
                std::string(context) + ": flat vec3 array length must be a multiple of 3");
        }
        out.reserve(arr.size() / 3u);
        for (size_t i = 0; i < arr.size(); i += 3u) {
            auto xRes = parseFiniteFloat(arr.at(i + 0u), indexedContext(context, i + 0u));
            if (!xRes) {
                return core::Result<std::vector<glm::vec3>>::err(xRes.error());
            }
            auto yRes = parseFiniteFloat(arr.at(i + 1u), indexedContext(context, i + 1u));
            if (!yRes) {
                return core::Result<std::vector<glm::vec3>>::err(yRes.error());
            }
            auto zRes = parseFiniteFloat(arr.at(i + 2u), indexedContext(context, i + 2u));
            if (!zRes) {
                return core::Result<std::vector<glm::vec3>>::err(zRes.error());
            }
            out.emplace_back(xRes.value(), yRes.value(), zRes.value());
        }
        return core::Result<std::vector<glm::vec3>>::ok(std::move(out));
    }

    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        auto vRes = parseVec3(arr.at(i), indexedContext(context, i));
        if (!vRes) {
            return core::Result<std::vector<glm::vec3>>::err(vRes.error());
        }
        out.push_back(vRes.value());
    }
    return core::Result<std::vector<glm::vec3>>::ok(std::move(out));
}

[[nodiscard]] core::Result<std::vector<glm::vec4>> parseVec4Array(const Json& arr,
                                                                  std::string_view context) {
    if (!arr.is_array()) {
        return core::Result<std::vector<glm::vec4>>::err(std::string(context) +
                                                         ": expected a JSON array");
    }
    std::vector<glm::vec4> out;
    if (arr.empty()) {
        return core::Result<std::vector<glm::vec4>>::ok(std::move(out));
    }

    if (arr.at(0).is_number()) {
        if (arr.size() % 4 != 0) {
            return core::Result<std::vector<glm::vec4>>::err(
                std::string(context) + ": flat vec4 array length must be a multiple of 4");
        }
        out.reserve(arr.size() / 4u);
        for (size_t i = 0; i < arr.size(); i += 4u) {
            auto xRes = parseFiniteFloat(arr.at(i + 0u), indexedContext(context, i + 0u));
            if (!xRes) {
                return core::Result<std::vector<glm::vec4>>::err(xRes.error());
            }
            auto yRes = parseFiniteFloat(arr.at(i + 1u), indexedContext(context, i + 1u));
            if (!yRes) {
                return core::Result<std::vector<glm::vec4>>::err(yRes.error());
            }
            auto zRes = parseFiniteFloat(arr.at(i + 2u), indexedContext(context, i + 2u));
            if (!zRes) {
                return core::Result<std::vector<glm::vec4>>::err(zRes.error());
            }
            auto wRes = parseFiniteFloat(arr.at(i + 3u), indexedContext(context, i + 3u));
            if (!wRes) {
                return core::Result<std::vector<glm::vec4>>::err(wRes.error());
            }
            out.emplace_back(xRes.value(), yRes.value(), zRes.value(), wRes.value());
        }
        return core::Result<std::vector<glm::vec4>>::ok(std::move(out));
    }

    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        auto vRes = parseVec4(arr.at(i), indexedContext(context, i));
        if (!vRes) {
            return core::Result<std::vector<glm::vec4>>::err(vRes.error());
        }
        out.push_back(vRes.value());
    }
    return core::Result<std::vector<glm::vec4>>::ok(std::move(out));
}

[[nodiscard]] core::Result<uint32_t> parseUInt32(const Json& value, std::string_view context) {
    if (!value.is_number_integer()) {
        return core::Result<uint32_t>::err(std::string(context) +
                                           ": expected a non-negative integer");
    }
    if (value.is_number_unsigned()) {
        const uint64_t raw = value.get<uint64_t>();
        if (raw > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return core::Result<uint32_t>::err(std::string(context) +
                                               ": integer exceeds uint32 range");
        }
        return core::Result<uint32_t>::ok(static_cast<uint32_t>(raw));
    }
    const int64_t raw = value.get<int64_t>();
    if (raw < 0 || raw > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return core::Result<uint32_t>::err(std::string(context) + ": integer out of uint32 range");
    }
    return core::Result<uint32_t>::ok(static_cast<uint32_t>(raw));
}

[[nodiscard]] core::Result<uint64_t> parseUInt64(const Json& value, std::string_view context) {
    if (!value.is_number_integer()) {
        return core::Result<uint64_t>::err(std::string(context) +
                                           ": expected a non-negative integer");
    }
    if (value.is_number_unsigned()) {
        return core::Result<uint64_t>::ok(value.get<uint64_t>());
    }
    const int64_t raw = value.get<int64_t>();
    if (raw < 0) {
        return core::Result<uint64_t>::err(std::string(context) + ": integer must be non-negative");
    }
    return core::Result<uint64_t>::ok(static_cast<uint64_t>(raw));
}

[[nodiscard]] core::Result<bool> parseBool(const Json& value, std::string_view context) {
    if (!value.is_boolean()) {
        return core::Result<bool>::err(std::string(context) + ": expected a boolean");
    }
    return core::Result<bool>::ok(value.get<bool>());
}

[[nodiscard]] core::Result<std::string> parseString(const Json& value, std::string_view context) {
    if (!value.is_string()) {
        return core::Result<std::string>::err(std::string(context) + ": expected a string");
    }
    return core::Result<std::string>::ok(value.get<std::string>());
}

[[nodiscard]] core::Result<void> readOptionalFloat(const Json& obj, const char* key, float& out,
                                                   std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseFiniteFloat(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = res.value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalVec3(const Json& obj, const char* key, glm::vec3& out,
                                                  std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseVec3(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = res.value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalUInt32(const Json& obj, const char* key, uint32_t& out,
                                                    std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseUInt32(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = res.value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalBool(const Json& obj, const char* key, bool& out,
                                                  std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseBool(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = res.value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalString(const Json& obj, const char* key,
                                                    std::string& out, std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseString(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = std::move(res).value();
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<void> readOptionalTextureId(const Json& obj, const char* key,
                                                       core::TextureId& out,
                                                       std::string_view parent) {
    if (!obj.contains(key)) {
        return core::Result<void>::ok();
    }
    auto res = parseUInt64(obj.at(key), joinContext(parent, key));
    if (!res) {
        return core::Result<void>::err(res.error());
    }
    out = core::TextureId{res.value()};
    return core::Result<void>::ok();
}

[[nodiscard]] std::filesystem::path resolveSceneAssetPath(std::string_view rawUtf8,
                                                          const std::filesystem::path& baseDir) {
    const std::filesystem::path p = RecentFiles::utf8ToPath(rawUtf8);
    if (p.is_absolute() || baseDir.empty()) {
        return p;
    }
    std::error_code ec;
    if (std::filesystem::exists(p, ec) && !ec) {
        return p;
    }
    const std::filesystem::path candidate = baseDir / p;
    if (std::filesystem::exists(candidate, ec) && !ec) {
        return candidate;
    }
    return candidate;
}

[[nodiscard]] core::Result<void> validateSchemaVersion(const Json& root) {
    if (!root.contains("schemaVersion")) {
        return core::Result<void>::err("Missing required field 'schemaVersion'");
    }
    const Json& versionNode = root.at("schemaVersion");
    if (!versionNode.is_number_integer()) {
        return core::Result<void>::err("Field 'schemaVersion' must be an integer");
    }

    if (versionNode.is_number_unsigned()) {
        const uint64_t version = versionNode.get<uint64_t>();
        if (version != static_cast<uint64_t>(kSceneSchemaVersion)) {
            return core::Result<void>::err("Unsupported schemaVersion " + std::to_string(version) +
                                           " (supported version is " +
                                           std::to_string(kSceneSchemaVersion) + ")");
        }
        return core::Result<void>::ok();
    }

    const int64_t version = versionNode.get<int64_t>();
    if (version != static_cast<int64_t>(kSceneSchemaVersion)) {
        return core::Result<void>::err("Unsupported schemaVersion " + std::to_string(version) +
                                       " (supported version is " +
                                       std::to_string(kSceneSchemaVersion) + ")");
    }
    return core::Result<void>::ok();
}

[[nodiscard]] core::Result<core::Transform> parseTransform(const Json& obj,
                                                           std::string_view context) {
    if (!obj.is_object()) {
        return core::Result<core::Transform>::err(std::string(context) +
                                                  ": expected a JSON object");
    }

    core::Transform transform{};
    if (auto res = readOptionalVec3(obj, "position", transform.position, context); !res) {
        return core::Result<core::Transform>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "rotationDeg", transform.rotationDeg, context); !res) {
        return core::Result<core::Transform>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "scale", transform.scale, context); !res) {
        return core::Result<core::Transform>::err(res.error());
    }

    // Sanitize scale away from zero so singular transforms cannot poison matrix inversions.
    transform.scale = transform.safeScale();
    return core::Result<core::Transform>::ok(transform);
}

[[nodiscard]] core::Result<scene::RenderSettings> parseRenderSettings(const Json& obj) {
    constexpr std::string_view kCtx = "renderSettings";
    if (!obj.is_object()) {
        return core::Result<scene::RenderSettings>::err("renderSettings: expected a JSON object");
    }

    scene::RenderSettings settings{};
    if (auto res = readOptionalUInt32(obj, "width", settings.width, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "height", settings.height, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "samplesPerPixel", settings.samplesPerPixel, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "maxDepth", settings.maxDepth, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "backgroundColor", settings.backgroundColor, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (obj.contains("samplePattern")) {
        auto strRes = parseString(obj.at("samplePattern"), "renderSettings.samplePattern");
        if (!strRes) {
            return core::Result<scene::RenderSettings>::err(strRes.error());
        }
        auto patternRes = samplePatternFromString(strRes.value(), "renderSettings.samplePattern");
        if (!patternRes) {
            return core::Result<scene::RenderSettings>::err(patternRes.error());
        }
        settings.samplePattern = patternRes.value();
    }
    if (obj.contains("reconstructionFilter")) {
        auto strRes =
            parseString(obj.at("reconstructionFilter"), "renderSettings.reconstructionFilter");
        if (!strRes) {
            return core::Result<scene::RenderSettings>::err(strRes.error());
        }
        auto filterRes =
            reconstructionFilterFromString(strRes.value(), "renderSettings.reconstructionFilter");
        if (!filterRes) {
            return core::Result<scene::RenderSettings>::err(filterRes.error());
        }
        settings.reconstructionFilter = filterRes.value();
    }
    if (auto res = readOptionalFloat(obj, "filterRadius", settings.filterRadius, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "adaptiveSampling", settings.adaptiveSampling, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "minAdaptiveSamples", settings.minAdaptiveSamples, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "adaptiveThreshold", settings.adaptiveThreshold, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "showSampleHeatmap", settings.showSampleHeatmap, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableDof", settings.enableDof, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "aperture", settings.aperture, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "focusDistance", settings.focusDistance, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "useSkyGradient", settings.useSkyGradient, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res =
            readOptionalTextureId(obj, "environmentTextureId", settings.environmentTextureId, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res =
            readOptionalFloat(obj, "environmentIntensity", settings.environmentIntensity, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res =
            readOptionalFloat(obj, "environmentRotationDeg", settings.environmentRotationDeg, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "ambientStrength", settings.ambientStrength, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableShadows", settings.enableShadows, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableReflections", settings.enableReflections, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableRefractions", settings.enableRefractions, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableFog", settings.enableFog, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "fogDensity", settings.fogDensity, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "fogColor", settings.fogColor, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "exposure", settings.exposure, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "acesToneMap", settings.acesToneMap, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "threadCount", settings.threadCount, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalUInt32(obj, "pathTracerBounces", settings.pathTracerBounces, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res =
            readOptionalUInt32(obj, "russianRouletteDepth", settings.russianRouletteDepth, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "fireflyClamp", settings.fireflyClamp, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableNextEventEstimation",
                                    settings.enableNextEventEstimation, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableHdriImportanceSampling",
                                    settings.enableHdriImportanceSampling, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "enableDenoise", settings.enableDenoise, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "denoiseStrength", settings.denoiseStrength, kCtx);
        !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    settings.denoiseStrength = std::clamp(settings.denoiseStrength, 0.25f, 3.0f);
    if (auto res = readOptionalUInt32(obj, "denoisePasses", settings.denoisePasses, kCtx); !res) {
        return core::Result<scene::RenderSettings>::err(res.error());
    }
    settings.denoisePasses = std::clamp(settings.denoisePasses, 1u, 5u);
    return core::Result<scene::RenderSettings>::ok(settings);
}

[[nodiscard]] core::Result<scene::Camera> parseCamera(const Json& obj) {
    constexpr std::string_view kCtx = "renderCamera";
    if (!obj.is_object()) {
        return core::Result<scene::Camera>::err("renderCamera: expected a JSON object");
    }

    scene::Camera camera{};
    if (obj.contains("projection")) {
        auto strRes = parseString(obj.at("projection"), "renderCamera.projection");
        if (!strRes) {
            return core::Result<scene::Camera>::err(strRes.error());
        }
        auto projRes = projectionFromString(strRes.value(), "renderCamera.projection");
        if (!projRes) {
            return core::Result<scene::Camera>::err(projRes.error());
        }
        camera.projection = projRes.value();
    }

    if (auto res = readOptionalVec3(obj, "position", camera.position, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "target", camera.target, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "up", camera.up, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "fovYDeg", camera.fovYDeg, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "nearPlane", camera.nearPlane, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "farPlane", camera.farPlane, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "orthoHalfHeight", camera.orthoHalfHeight, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "orthoNear", camera.orthoNear, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "orthoFar", camera.orthoFar, kCtx); !res) {
        return core::Result<scene::Camera>::err(res.error());
    }
    return core::Result<scene::Camera>::ok(camera);
}

[[nodiscard]] core::Result<scene::Material> parseMaterial(const Json& obj, size_t index) {
    const std::string ctx = indexedContext("materials", index);
    if (!obj.is_object()) {
        return core::Result<scene::Material>::err(ctx + ": expected a JSON object");
    }

    scene::Material material{};
    if (obj.contains("id")) {
        auto idRes = parseUInt64(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<scene::Material>::err(idRes.error());
        }
        material.id = core::MaterialId{idRes.value()};
    }
    if (auto res = readOptionalString(obj, "name", material.name, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "albedo", material.albedo, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "specular", material.specular, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "shininess", material.shininess, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "reflectivity", material.reflectivity, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "transmission", material.transmission, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "ior", material.ior, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "emission", material.emission, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "emissiveStrength", material.emissiveStrength, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "metallic", material.metallic, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "roughness", material.roughness, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "anisotropy", material.anisotropy, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res =
            readOptionalFloat(obj, "anisotropyRotationDeg", material.anisotropyRotationDeg, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "clearcoat", material.clearcoat, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "clearcoatRoughness", material.clearcoatRoughness, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res =
            readOptionalVec3(obj, "volumeAttenuationColor", material.volumeAttenuationColor, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "volumeAttenuationDistance",
                                     material.volumeAttenuationDistance, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalTextureId(obj, "albedoTextureId", material.albedoTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalTextureId(obj, "normalTextureId", material.normalTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalTextureId(obj, "metallicRoughnessTextureId",
                                         material.metallicRoughnessTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalTextureId(obj, "emissiveTextureId", material.emissiveTextureId, ctx);
        !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "normalStrength", material.normalStrength, ctx); !res) {
        return core::Result<scene::Material>::err(res.error());
    }
    return core::Result<scene::Material>::ok(std::move(material));
}

[[nodiscard]] core::Result<std::optional<scene::Texture>>
parseTexture(const Json& obj, size_t index, const std::filesystem::path& baseDir) {
    const std::string ctx = indexedContext("textures", index);
    if (!obj.is_object()) {
        return core::Result<std::optional<scene::Texture>>::err(ctx + ": expected a JSON object");
    }

    core::TextureId parsedId{};
    if (obj.contains("id")) {
        auto idRes = parseUInt64(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<std::optional<scene::Texture>>::err(idRes.error());
        }
        parsedId = core::TextureId{idRes.value()};
    }

    std::string parsedName;
    if (auto res = readOptionalString(obj, "name", parsedName, ctx); !res) {
        return core::Result<std::optional<scene::Texture>>::err(res.error());
    }

    std::string sourcePath;
    if (auto res = readOptionalString(obj, "sourcePath", sourcePath, ctx); !res) {
        return core::Result<std::optional<scene::Texture>>::err(res.error());
    }

    scene::TextureColorSpace colorSpace = scene::TextureColorSpace::Srgb;
    if (obj.contains("colorSpace")) {
        auto strRes = parseString(obj.at("colorSpace"), joinContext(ctx, "colorSpace"));
        if (!strRes) {
            return core::Result<std::optional<scene::Texture>>::err(strRes.error());
        }
        auto csRes = textureColorSpaceFromString(strRes.value(), joinContext(ctx, "colorSpace"));
        if (!csRes) {
            return core::Result<std::optional<scene::Texture>>::err(csRes.error());
        }
        colorSpace = csRes.value();
    }

    // Embedded or procedural textures without a disk sourcePath are skipped gracefully on reload.
    if (sourcePath.empty()) {
        return core::Result<std::optional<scene::Texture>>::ok(std::nullopt);
    }

    const std::filesystem::path resolvedPath = resolveSceneAssetPath(sourcePath, baseDir);
    auto texRes = loadTextureFromFile(resolvedPath, colorSpace);
    if (!texRes) {
        return core::Result<std::optional<scene::Texture>>::err(ctx + ": " + texRes.error());
    }

    scene::Texture texture = std::move(texRes).value();
    texture.id = parsedId;
    if (!parsedName.empty()) {
        texture.name = std::move(parsedName);
    }
    texture.sourcePath = std::move(sourcePath);
    return core::Result<std::optional<scene::Texture>>::ok(std::move(texture));
}

[[nodiscard]] core::Result<scene::TriangleMesh> parseMesh(const Json& obj, size_t index,
                                                          const std::filesystem::path& baseDir) {
    const std::string ctx = indexedContext("meshes", index);
    if (!obj.is_object()) {
        return core::Result<scene::TriangleMesh>::err(ctx + ": expected a JSON object");
    }

    core::MeshId parsedId{};
    if (obj.contains("id")) {
        auto idRes = parseUInt64(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<scene::TriangleMesh>::err(idRes.error());
        }
        parsedId = core::MeshId{idRes.value()};
    }

    std::string parsedName;
    if (auto res = readOptionalString(obj, "name", parsedName, ctx); !res) {
        return core::Result<scene::TriangleMesh>::err(res.error());
    }

    std::string sourcePath;
    if (auto res = readOptionalString(obj, "sourcePath", sourcePath, ctx); !res) {
        return core::Result<scene::TriangleMesh>::err(res.error());
    }

    uint32_t sourceSubmeshIndex = 0;
    if (auto res = readOptionalUInt32(obj, "sourceSubmeshIndex", sourceSubmeshIndex, ctx); !res) {
        return core::Result<scene::TriangleMesh>::err(res.error());
    }

    if (!sourcePath.empty()) {
        const std::filesystem::path resolvedPath = resolveSceneAssetPath(sourcePath, baseDir);
        auto meshRes = loadSubmeshFromFile(resolvedPath, sourceSubmeshIndex);
        if (!meshRes) {
            return core::Result<scene::TriangleMesh>::err(ctx + ": " + meshRes.error());
        }
        scene::TriangleMesh mesh = std::move(meshRes).value();
        mesh.id = parsedId;
        if (!parsedName.empty()) {
            mesh.name = std::move(parsedName);
        }
        mesh.sourcePath = std::move(sourcePath);
        mesh.sourceSubmeshIndex = sourceSubmeshIndex;
        return core::Result<scene::TriangleMesh>::ok(std::move(mesh));
    }

    // Inline / procedural TriangleMesh geometry
    if (!obj.contains("positions")) {
        return core::Result<scene::TriangleMesh>::err(
            joinContext(ctx, "positions") +
            ": missing required field for inline mesh (no sourcePath)");
    }
    if (!obj.contains("indices")) {
        return core::Result<scene::TriangleMesh>::err(
            joinContext(ctx, "indices") +
            ": missing required field for inline mesh (no sourcePath)");
    }

    auto posRes = parseVec3Array(obj.at("positions"), joinContext(ctx, "positions"));
    if (!posRes) {
        return core::Result<scene::TriangleMesh>::err(posRes.error());
    }
    if (posRes.value().empty()) {
        return core::Result<scene::TriangleMesh>::err(joinContext(ctx, "positions") +
                                                      ": inline mesh must have at least 1 vertex");
    }

    const Json& idxNode = obj.at("indices");
    if (!idxNode.is_array()) {
        return core::Result<scene::TriangleMesh>::err(joinContext(ctx, "indices") +
                                                      ": expected a JSON array");
    }
    if (idxNode.size() < 3u || (idxNode.size() % 3u) != 0u) {
        return core::Result<scene::TriangleMesh>::err(
            joinContext(ctx, "indices") +
            ": inline mesh indices must contain a non-empty multiple of 3 entries");
    }

    const size_t vertexCount = posRes.value().size();
    std::vector<uint32_t> indices;
    indices.reserve(idxNode.size());
    for (size_t i = 0; i < idxNode.size(); ++i) {
        auto idxRes = parseUInt32(idxNode.at(i), indexedContext(joinContext(ctx, "indices"), i));
        if (!idxRes) {
            return core::Result<scene::TriangleMesh>::err(idxRes.error());
        }
        if (static_cast<size_t>(idxRes.value()) >= vertexCount) {
            return core::Result<scene::TriangleMesh>::err(
                indexedContext(joinContext(ctx, "indices"), i) + ": vertex index " +
                std::to_string(idxRes.value()) + " out of range (vertex count " +
                std::to_string(vertexCount) + ")");
        }
        indices.push_back(idxRes.value());
    }

    scene::TriangleMesh mesh{};
    mesh.id = parsedId;
    if (!parsedName.empty()) {
        mesh.name = std::move(parsedName);
    }
    mesh.positions = std::move(posRes).value();
    mesh.indices = std::move(indices);

    if (obj.contains("normals")) {
        auto normRes = parseVec3Array(obj.at("normals"), joinContext(ctx, "normals"));
        if (!normRes) {
            return core::Result<scene::TriangleMesh>::err(normRes.error());
        }
        if (!normRes.value().empty()) {
            if (normRes.value().size() != vertexCount) {
                return core::Result<scene::TriangleMesh>::err(
                    joinContext(ctx, "normals") + ": count (" +
                    std::to_string(normRes.value().size()) + ") must match positions (" +
                    std::to_string(vertexCount) + ")");
            }
            mesh.normals = std::move(normRes).value();
        }
    }

    if (obj.contains("texCoords")) {
        auto uvRes = parseVec2Array(obj.at("texCoords"), joinContext(ctx, "texCoords"));
        if (!uvRes) {
            return core::Result<scene::TriangleMesh>::err(uvRes.error());
        }
        if (!uvRes.value().empty()) {
            if (uvRes.value().size() != vertexCount) {
                return core::Result<scene::TriangleMesh>::err(
                    joinContext(ctx, "texCoords") + ": count (" +
                    std::to_string(uvRes.value().size()) + ") must match positions (" +
                    std::to_string(vertexCount) + ")");
            }
            mesh.texCoords = std::move(uvRes).value();
            mesh.hasTexCoords = true;
        }
    }

    if (obj.contains("tangents")) {
        auto tanRes = parseVec4Array(obj.at("tangents"), joinContext(ctx, "tangents"));
        if (!tanRes) {
            return core::Result<scene::TriangleMesh>::err(tanRes.error());
        }
        if (!tanRes.value().empty()) {
            if (tanRes.value().size() != vertexCount) {
                return core::Result<scene::TriangleMesh>::err(
                    joinContext(ctx, "tangents") + ": count (" +
                    std::to_string(tanRes.value().size()) + ") must match positions (" +
                    std::to_string(vertexCount) + ")");
            }
            mesh.tangents = std::move(tanRes).value();
            mesh.hasTangents = true;
        }
    }

    mesh.finalize();
    return core::Result<scene::TriangleMesh>::ok(std::move(mesh));
}

[[nodiscard]] core::Result<scene::SceneObject> parseObject(const Json& obj, size_t index,
                                                           core::MaterialId defaultMaterialId) {
    const std::string ctx = indexedContext("objects", index);
    if (!obj.is_object()) {
        return core::Result<scene::SceneObject>::err(ctx + ": expected a JSON object");
    }

    scene::SceneObject sceneObj{};
    if (obj.contains("id")) {
        auto idRes = parseUInt64(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<scene::SceneObject>::err(idRes.error());
        }
        sceneObj.id = core::ObjectId{idRes.value()};
    }
    if (auto res = readOptionalString(obj, "name", sceneObj.name, ctx); !res) {
        return core::Result<scene::SceneObject>::err(res.error());
    }
    if (auto res = readOptionalString(obj, "groupName", sceneObj.groupName, ctx); !res) {
        return core::Result<scene::SceneObject>::err(res.error());
    }

    if (!obj.contains("primitive")) {
        return core::Result<scene::SceneObject>::err(joinContext(ctx, "primitive") +
                                                     ": missing required field");
    }
    auto primStrRes = parseString(obj.at("primitive"), joinContext(ctx, "primitive"));
    if (!primStrRes) {
        return core::Result<scene::SceneObject>::err(primStrRes.error());
    }
    auto primRes = primitiveFromString(primStrRes.value(), joinContext(ctx, "primitive"));
    if (!primRes) {
        return core::Result<scene::SceneObject>::err(primRes.error());
    }
    sceneObj.primitive = primRes.value();

    if (obj.contains("meshId")) {
        auto meshIdRes = parseUInt64(obj.at("meshId"), joinContext(ctx, "meshId"));
        if (!meshIdRes) {
            return core::Result<scene::SceneObject>::err(meshIdRes.error());
        }
        sceneObj.meshId = core::MeshId{meshIdRes.value()};
    }

    if (auto res = readOptionalBool(obj, "visible", sceneObj.visible, ctx); !res) {
        return core::Result<scene::SceneObject>::err(res.error());
    }

    if (obj.contains("materialId")) {
        auto matIdRes = parseUInt64(obj.at("materialId"), joinContext(ctx, "materialId"));
        if (!matIdRes) {
            return core::Result<scene::SceneObject>::err(matIdRes.error());
        }
        sceneObj.materialId = core::MaterialId{matIdRes.value()};
    } else {
        sceneObj.materialId = defaultMaterialId;
    }

    if (obj.contains("transform")) {
        auto transformRes = parseTransform(obj.at("transform"), joinContext(ctx, "transform"));
        if (!transformRes) {
            return core::Result<scene::SceneObject>::err(transformRes.error());
        }
        sceneObj.transform = transformRes.value();
    } else {
        sceneObj.transform.scale = sceneObj.transform.safeScale();
    }

    return core::Result<scene::SceneObject>::ok(std::move(sceneObj));
}

[[nodiscard]] core::Result<scene::Light> parseLight(const Json& obj, size_t index) {
    const std::string ctx = indexedContext("lights", index);
    if (!obj.is_object()) {
        return core::Result<scene::Light>::err(ctx + ": expected a JSON object");
    }

    scene::Light light{};
    if (obj.contains("id")) {
        auto idRes = parseUInt64(obj.at("id"), joinContext(ctx, "id"));
        if (!idRes) {
            return core::Result<scene::Light>::err(idRes.error());
        }
        light.id = core::LightId{idRes.value()};
    }
    if (auto res = readOptionalString(obj, "name", light.name, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }

    if (!obj.contains("type")) {
        return core::Result<scene::Light>::err(joinContext(ctx, "type") +
                                               ": missing required field");
    }
    auto typeStrRes = parseString(obj.at("type"), joinContext(ctx, "type"));
    if (!typeStrRes) {
        return core::Result<scene::Light>::err(typeStrRes.error());
    }
    auto typeRes = lightTypeFromString(typeStrRes.value(), joinContext(ctx, "type"));
    if (!typeRes) {
        return core::Result<scene::Light>::err(typeRes.error());
    }
    light.type = typeRes.value();

    if (auto res = readOptionalBool(obj, "enabled", light.enabled, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalVec3(obj, "color", light.color, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "intensity", light.intensity, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "radius", light.radius, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "angularRadiusDeg", light.angularRadiusDeg, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "width", light.width, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalFloat(obj, "height", light.height, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }
    if (auto res = readOptionalBool(obj, "doubleSided", light.doubleSided, ctx); !res) {
        return core::Result<scene::Light>::err(res.error());
    }

    if (obj.contains("transform")) {
        auto transformRes = parseTransform(obj.at("transform"), joinContext(ctx, "transform"));
        if (!transformRes) {
            return core::Result<scene::Light>::err(transformRes.error());
        }
        light.transform = transformRes.value();
    } else {
        light.transform.scale = light.transform.safeScale();
    }

    return core::Result<scene::Light>::ok(std::move(light));
}

template <typename Entity, typename IdType>
[[nodiscard]] core::Result<void> validateAndAssignIds(std::vector<Entity>& entities,
                                                      std::string_view kindName) {
    std::unordered_set<uint64_t> seenIds;
    seenIds.reserve(entities.size());
    uint64_t maxId = 0;

    for (const auto& entity : entities) {
        if (!entity.id.valid()) {
            continue;
        }
        if (!seenIds.insert(entity.id.value).second) {
            return core::Result<void>::err("Duplicate " + std::string(kindName) + " id " +
                                           std::to_string(entity.id.value));
        }
        if (entity.id.value > maxId) {
            maxId = entity.id.value;
        }
    }

    for (auto& entity : entities) {
        if (!entity.id.valid()) {
            if (maxId == std::numeric_limits<uint64_t>::max()) {
                return core::Result<void>::err("Cannot allocate new " + std::string(kindName) +
                                               " id: uint64 overflow");
            }
            ++maxId;
            entity.id = IdType{maxId};
        }
    }
    return core::Result<void>::ok();
}

[[nodiscard]] std::string pathToUtf8(const std::filesystem::path& path) {
    return RecentFiles::pathToUtf8(path);
}

[[nodiscard]] core::Result<scene::Scene>
deserializeSceneFromJsonImpl(std::string_view jsonText, const std::filesystem::path& baseDir) {
    try {
        const Json root = Json::parse(jsonText.begin(), jsonText.end());
        if (!root.is_object()) {
            return core::Result<scene::Scene>::err("Scene JSON root must be a JSON object");
        }

        if (auto versionRes = validateSchemaVersion(root); !versionRes) {
            return core::Result<scene::Scene>::err(versionRes.error());
        }

        if (root.contains("app")) {
            auto appRes = parseString(root.at("app"), "app");
            if (!appRes) {
                return core::Result<scene::Scene>::err(appRes.error());
            }
        }

        scene::Scene scene;
        // Preserve any default material created by Scene() in case JSON omits or empties materials.
        const std::vector<scene::Material> initialMaterials = scene.materials();
        scene.objects().clear();
        scene.materials().clear();
        scene.lights().clear();

        if (root.contains("renderSettings")) {
            auto settingsRes = parseRenderSettings(root.at("renderSettings"));
            if (!settingsRes) {
                return core::Result<scene::Scene>::err(settingsRes.error());
            }
            scene.renderSettings() = settingsRes.value();
        }

        if (root.contains("renderCamera")) {
            const Json& camNode = root.at("renderCamera");
            auto cameraRes = parseCamera(camNode);
            if (!cameraRes) {
                return core::Result<scene::Scene>::err(cameraRes.error());
            }
            scene.renderCamera() = cameraRes.value();
            std::string camName = "Render Camera";
            if (auto nameRes = readOptionalString(camNode, "name", camName, "renderCamera");
                !nameRes) {
                return core::Result<scene::Scene>::err(nameRes.error());
            }
            if (!camName.empty()) {
                scene.renderCameraName() = std::move(camName);
            }
        }

        if (root.contains("textures")) {
            const Json& texturesNode = root.at("textures");
            if (!texturesNode.is_array()) {
                return core::Result<scene::Scene>::err("Field 'textures' must be a JSON array");
            }
            std::vector<scene::Texture> parsedTextures;
            parsedTextures.reserve(texturesNode.size());
            for (size_t i = 0; i < texturesNode.size(); ++i) {
                auto texRes = parseTexture(texturesNode.at(i), i, baseDir);
                if (!texRes) {
                    return core::Result<scene::Scene>::err(texRes.error());
                }
                if (texRes.value().has_value()) {
                    parsedTextures.push_back(std::move(*texRes.value()));
                }
            }
            if (auto idRes = validateAndAssignIds<scene::Texture, core::TextureId>(parsedTextures,
                                                                                   "texture");
                !idRes) {
                return core::Result<scene::Scene>::err(idRes.error());
            }
            for (auto& tex : parsedTextures) {
                scene.addTextureWithId(std::make_shared<const scene::Texture>(std::move(tex)));
            }
        }

        if (root.contains("meshes")) {
            const Json& meshesNode = root.at("meshes");
            if (!meshesNode.is_array()) {
                return core::Result<scene::Scene>::err("Field 'meshes' must be a JSON array");
            }
            std::vector<scene::TriangleMesh> parsedMeshes;
            parsedMeshes.reserve(meshesNode.size());
            for (size_t i = 0; i < meshesNode.size(); ++i) {
                auto meshRes = parseMesh(meshesNode.at(i), i, baseDir);
                if (!meshRes) {
                    return core::Result<scene::Scene>::err(meshRes.error());
                }
                parsedMeshes.push_back(std::move(meshRes).value());
            }
            if (auto idRes =
                    validateAndAssignIds<scene::TriangleMesh, core::MeshId>(parsedMeshes, "mesh");
                !idRes) {
                return core::Result<scene::Scene>::err(idRes.error());
            }
            for (auto& mesh : parsedMeshes) {
                scene.addMeshWithId(std::make_shared<const scene::TriangleMesh>(std::move(mesh)));
            }
        }

        std::vector<scene::Material> parsedMaterials;
        if (root.contains("materials")) {
            const Json& materialsNode = root.at("materials");
            if (!materialsNode.is_array()) {
                return core::Result<scene::Scene>::err("Field 'materials' must be a JSON array");
            }
            parsedMaterials.reserve(materialsNode.size());
            for (size_t i = 0; i < materialsNode.size(); ++i) {
                auto matRes = parseMaterial(materialsNode.at(i), i);
                if (!matRes) {
                    return core::Result<scene::Scene>::err(matRes.error());
                }
                parsedMaterials.push_back(std::move(matRes).value());
            }
            if (auto idRes = validateAndAssignIds<scene::Material, core::MaterialId>(
                    parsedMaterials, "material");
                !idRes) {
                return core::Result<scene::Scene>::err(idRes.error());
            }
        }

        if (parsedMaterials.empty()) {
            if (!initialMaterials.empty()) {
                parsedMaterials = initialMaterials;
            } else {
                scene::Material fallback{};
                fallback.id = core::MaterialId{1};
                fallback.name = "Default Matte";
                parsedMaterials.push_back(std::move(fallback));
            }
        }

        for (auto& mat : parsedMaterials) {
            scene.addMaterialWithId(std::move(mat));
        }

        const core::MaterialId defaultMaterialId =
            scene.materials().empty() ? core::MaterialId{1} : scene.materials().front().id;

        if (root.contains("objects")) {
            const Json& objectsNode = root.at("objects");
            if (!objectsNode.is_array()) {
                return core::Result<scene::Scene>::err("Field 'objects' must be a JSON array");
            }
            std::vector<scene::SceneObject> parsedObjects;
            parsedObjects.reserve(objectsNode.size());
            for (size_t i = 0; i < objectsNode.size(); ++i) {
                auto objRes = parseObject(objectsNode.at(i), i, defaultMaterialId);
                if (!objRes) {
                    return core::Result<scene::Scene>::err(objRes.error());
                }
                parsedObjects.push_back(std::move(objRes).value());
            }
            if (auto idRes = validateAndAssignIds<scene::SceneObject, core::ObjectId>(parsedObjects,
                                                                                      "object");
                !idRes) {
                return core::Result<scene::Scene>::err(idRes.error());
            }
            for (auto& obj : parsedObjects) {
                scene.addObjectWithId(std::move(obj));
            }
        }

        if (root.contains("lights")) {
            const Json& lightsNode = root.at("lights");
            if (!lightsNode.is_array()) {
                return core::Result<scene::Scene>::err("Field 'lights' must be a JSON array");
            }
            std::vector<scene::Light> parsedLights;
            parsedLights.reserve(lightsNode.size());
            for (size_t i = 0; i < lightsNode.size(); ++i) {
                auto lightRes = parseLight(lightsNode.at(i), i);
                if (!lightRes) {
                    return core::Result<scene::Scene>::err(lightRes.error());
                }
                parsedLights.push_back(std::move(lightRes).value());
            }
            if (auto idRes =
                    validateAndAssignIds<scene::Light, core::LightId>(parsedLights, "light");
                !idRes) {
                return core::Result<scene::Scene>::err(idRes.error());
            }
            for (auto& light : parsedLights) {
                scene.addLightWithId(std::move(light));
            }
        }

        scene.syncIdCounters();
        return core::Result<scene::Scene>::ok(std::move(scene));
    } catch (const std::exception& ex) {
        return core::Result<scene::Scene>::err(std::string("Failed to deserialize scene JSON: ") +
                                               ex.what());
    } catch (...) {
        return core::Result<scene::Scene>::err("Unknown error deserializing scene JSON");
    }
}

} // namespace

core::Result<std::string> serializeSceneToJson(const scene::Scene& scene) {
    try {
        auto settingsRes = renderSettingsToJson(scene.renderSettings());
        if (!settingsRes) {
            return core::Result<std::string>::err(settingsRes.error());
        }
        auto cameraRes = cameraToJson(scene.renderCamera());
        if (!cameraRes) {
            return core::Result<std::string>::err(cameraRes.error());
        }
        if (!scene.renderCameraName().empty() && scene.renderCameraName() != "Render Camera") {
            cameraRes.value()["name"] = scene.renderCameraName();
        }

        Json texturesJson = Json::array();
        for (const auto& texPtr : scene.textures()) {
            if (!texPtr) {
                continue;
            }
            auto texRes = textureToJson(*texPtr);
            if (!texRes) {
                return core::Result<std::string>::err(texRes.error());
            }
            texturesJson.push_back(std::move(texRes).value());
        }

        Json meshesJson = Json::array();
        for (size_t i = 0; i < scene.meshes().size(); ++i) {
            if (!scene.meshes()[i]) {
                continue;
            }
            auto meshRes = meshToJson(*scene.meshes()[i], i);
            if (!meshRes) {
                return core::Result<std::string>::err(meshRes.error());
            }
            meshesJson.push_back(std::move(meshRes).value());
        }

        Json materialsJson = Json::array();
        for (size_t i = 0; i < scene.materials().size(); ++i) {
            auto matRes = materialToJson(scene.materials()[i], i);
            if (!matRes) {
                return core::Result<std::string>::err(matRes.error());
            }
            materialsJson.push_back(std::move(matRes).value());
        }

        Json objectsJson = Json::array();
        for (size_t i = 0; i < scene.objects().size(); ++i) {
            auto objRes = objectToJson(scene.objects()[i], i);
            if (!objRes) {
                return core::Result<std::string>::err(objRes.error());
            }
            objectsJson.push_back(std::move(objRes).value());
        }

        Json lightsJson = Json::array();
        for (size_t i = 0; i < scene.lights().size(); ++i) {
            auto lightRes = lightToJson(scene.lights()[i], i);
            if (!lightRes) {
                return core::Result<std::string>::err(lightRes.error());
            }
            lightsJson.push_back(std::move(lightRes).value());
        }

        Json root = Json::object();
        root["schemaVersion"] = kSceneSchemaVersion;
        root["app"] = std::string(kAppName);
        root["renderSettings"] = std::move(settingsRes).value();
        root["renderCamera"] = std::move(cameraRes).value();
        root["textures"] = std::move(texturesJson);
        root["meshes"] = std::move(meshesJson);
        root["materials"] = std::move(materialsJson);
        root["objects"] = std::move(objectsJson);
        root["lights"] = std::move(lightsJson);

        return core::Result<std::string>::ok(root.dump(2));
    } catch (const std::exception& ex) {
        return core::Result<std::string>::err(std::string("Failed to serialize scene to JSON: ") +
                                              ex.what());
    } catch (...) {
        return core::Result<std::string>::err("Unknown error serializing scene to JSON");
    }
}

core::Result<scene::Scene> deserializeSceneFromJson(std::string_view jsonText) {
    return deserializeSceneFromJsonImpl(jsonText, {});
}

core::Result<void> saveSceneToFile(const scene::Scene& scene, const std::filesystem::path& path) {
    try {
        if (path.empty()) {
            return core::Result<void>::err("Scene file path cannot be empty");
        }

        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            return core::Result<void>::err("Target path is a directory, not a file: '" +
                                           pathToUtf8(path) + "'");
        }

        auto jsonRes = serializeSceneToJson(scene);
        if (!jsonRes) {
            return core::Result<void>::err(jsonRes.error());
        }
        const std::string& jsonText = jsonRes.value();

        // Write to a sibling temporary file in the same directory so rename stays on one volume.
        std::filesystem::path tempPath = path;
        tempPath += ".tmp";

        {
            std::ofstream out(tempPath, std::ios::binary | std::ios::trunc);
            if (!out.is_open()) {
                return core::Result<void>::err("Failed to open temporary file for writing: '" +
                                               pathToUtf8(tempPath) + "'");
            }

            out.write(jsonText.data(), static_cast<std::streamsize>(jsonText.size()));
            out.flush();
            const bool writeOk = static_cast<bool>(out);
            out.close();

            if (!writeOk || out.fail()) {
                std::error_code removeEc;
                std::filesystem::remove(tempPath, removeEc);
                return core::Result<void>::err("Failed to write scene JSON to temporary file: '" +
                                               pathToUtf8(tempPath) + "'");
            }
        }

        std::error_code renameEc;
        std::filesystem::rename(tempPath, path, renameEc);

#if defined(_WIN32)
        if (renameEc) {
            // Fallback for Windows filesystems where rename rejects an existing destination.
            // Use a RaySplitter-specific backup suffix so unrelated user .bak files are untouched.
            std::filesystem::path backupPath = path;
            backupPath += ".raysplitter.bak";
            std::error_code cleanupEc;
            std::filesystem::remove(backupPath, cleanupEc);

            std::error_code existsEc;
            const bool targetExisted = std::filesystem::exists(path, existsEc);
            bool movedToBackup = false;
            if (targetExisted && !existsEc) {
                std::error_code backupEc;
                std::filesystem::rename(path, backupPath, backupEc);
                if (!backupEc) {
                    movedToBackup = true;
                }
            }

            renameEc.clear();
            std::filesystem::rename(tempPath, path, renameEc);
            if (!renameEc) {
                if (movedToBackup) {
                    std::filesystem::remove(backupPath, cleanupEc);
                }
            } else if (movedToBackup) {
                std::filesystem::rename(backupPath, path, cleanupEc);
            }
        }
#endif

        if (renameEc) {
            std::error_code removeEc;
            std::filesystem::remove(tempPath, removeEc);
            return core::Result<void>::err("Failed to replace target scene file '" +
                                           pathToUtf8(path) + "': " + renameEc.message());
        }

        return core::Result<void>::ok();
    } catch (const std::exception& ex) {
        return core::Result<void>::err(std::string("Failed to save scene file: ") + ex.what());
    } catch (...) {
        return core::Result<void>::err("Unknown error saving scene file");
    }
}

core::Result<scene::Scene> loadSceneFromFile(const std::filesystem::path& path) {
    try {
        if (path.empty()) {
            return core::Result<scene::Scene>::err("Scene file path cannot be empty");
        }

        std::error_code ec;
        if (!std::filesystem::exists(path, ec)) {
            if (ec) {
                return core::Result<scene::Scene>::err("Failed to check scene file '" +
                                                       pathToUtf8(path) + "': " + ec.message());
            }
            return core::Result<scene::Scene>::err("Scene file does not exist: '" +
                                                   pathToUtf8(path) + "'");
        }

        if (std::filesystem::is_directory(path, ec)) {
            return core::Result<scene::Scene>::err("Scene path is a directory, not a file: '" +
                                                   pathToUtf8(path) + "'");
        }

        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) {
            return core::Result<scene::Scene>::err("Failed to open scene file for reading: '" +
                                                   pathToUtf8(path) + "'");
        }

        std::string content;
        const auto fileSize = std::filesystem::file_size(path, ec);
        if (!ec && fileSize > 0 && fileSize <= static_cast<std::uintmax_t>(content.max_size())) {
            content.reserve(static_cast<std::size_t>(fileSize));
        }
        content.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        if (in.bad()) {
            return core::Result<scene::Scene>::err("I/O error while reading scene file: '" +
                                                   pathToUtf8(path) + "'");
        }

        return deserializeSceneFromJsonImpl(content, path.parent_path());
    } catch (const std::exception& ex) {
        return core::Result<scene::Scene>::err(std::string("Failed to load scene file: ") +
                                               ex.what());
    } catch (...) {
        return core::Result<scene::Scene>::err("Unknown error loading scene file");
    }
}

} // namespace rs::io
