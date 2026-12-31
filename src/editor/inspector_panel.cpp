#include "editor/inspector_panel.hpp"

#include "core/math.hpp"
#include "scene/light.hpp"
#include "scene/material.hpp"
#include "scene/primitive.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <string>
#include <string_view>
#include <utility>

namespace rs::editor {

namespace {

constexpr int kMinRenderDim = 16;
constexpr int kMaxRenderDim = 16384;

struct ResolutionPreset {
    const char* label;
    uint32_t width;
    uint32_t height;
};

constexpr std::array<ResolutionPreset, 10> kResolutionPresets = {{
    {"16K UHD (15360x8640)", 15360u, 8640u},
    {"8K UHD (7680x4320)", 7680u, 4320u},
    {"6K XDR (6016x3384)", 6016u, 3384u},
    {"5K Studio (5120x2880)", 5120u, 2880u},
    {"4K UHD (3840x2160)", 3840u, 2160u},
    {"QHD (2560x1440)", 2560u, 1440u},
    {"1080p (1920x1080)", 1920u, 1080u},
    {"720p (1280x720)", 1280u, 720u},
    {"VGA (640x480)", 640u, 480u},
    {"320x240", 320u, 240u},
}};

[[nodiscard]] const char* samplePatternName(scene::SamplePattern pattern) noexcept {
    switch (pattern) {
    case scene::SamplePattern::R2QuasiRandom:
        return "R2 Quasi-Random";
    case scene::SamplePattern::Stratified:
        return "Stratified Jittered";
    case scene::SamplePattern::UniformGrid:
        return "Uniform Grid (MSAA)";
    case scene::SamplePattern::Random:
        return "Random Monte Carlo";
    }
    return "R2 Quasi-Random";
}

[[nodiscard]] const char* reconstructionFilterName(scene::ReconstructionFilter filter) noexcept {
    switch (filter) {
    case scene::ReconstructionFilter::Mitchell:
        return "Mitchell-Netravali";
    case scene::ReconstructionFilter::BlackmanHarris:
        return "Blackman-Harris";
    case scene::ReconstructionFilter::Gaussian:
        return "Gaussian";
    case scene::ReconstructionFilter::Tent:
        return "Tent";
    case scene::ReconstructionFilter::Box:
        return "Box";
    }
    return "Mitchell-Netravali";
}

bool drawAccentSmallButton(const char* label, bool active) {
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.46f, 0.82f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.54f, 0.90f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.18f, 0.40f, 0.74f, 1.0f));
    }
    const bool clicked = ImGui::SmallButton(label);
    if (active) {
        ImGui::PopStyleColor(3);
    }
    return clicked;
}

} // namespace

void InspectorPanel::resetPendingEdit(bool clearLastEntity) noexcept {
    m_activeEditSnapshot.reset();
    m_activeEditLabel.clear();
    m_lastDrawnSelection = {};
    if (clearLastEntity) {
        m_lastEntitySelection = {};
    }
}

glm::vec3 InspectorPanel::resolveCameraFocusTarget(const scene::Scene& scene) const noexcept {
    if (m_lastEntitySelection.kind == scene::SelectionKind::Object) {
        if (const auto* obj = scene.findObject(core::ObjectId{m_lastEntitySelection.id})) {
            return obj->transform.position;
        }
    } else if (m_lastEntitySelection.kind == scene::SelectionKind::Light) {
        if (const auto* light = scene.findLight(core::LightId{m_lastEntitySelection.id})) {
            return light->transform.position;
        }
    }

    // Fallback to centroid of visible scene objects, or world origin if empty.
    glm::vec3 sum{0.0f};
    size_t visibleCount = 0;
    for (const auto& obj : scene.objects()) {
        if (obj.visible) {
            sum += obj.transform.position;
            ++visibleCount;
        }
    }
    if (visibleCount > 0) {
        return sum / static_cast<float>(visibleCount);
    }
    return glm::vec3{0.0f};
}

bool InspectorPanel::draw(scene::Scene& scene, scene::Selection& selection,
                          scene::UndoStack& undoStack) {
    if (!ImGui::Begin("Inspector")) {
        ImGui::End();
        return false;
    }

    bool mutated = false;

    // Validate selection against current scene state (e.g., after Undo/Redo or external delete).
    if (selection.kind == scene::SelectionKind::Object &&
        scene.findObject(core::ObjectId{selection.id}) == nullptr) {
        selection = {};
    } else if (selection.kind == scene::SelectionKind::Light &&
               scene.findLight(core::LightId{selection.id}) == nullptr) {
        selection = {};
    }

    // If selection switched while a widget had a pending snapshot, flush it before switching UI.
    if (selection != m_lastDrawnSelection) {
        if (m_activeEditSnapshot.has_value()) {
            if (*m_activeEditSnapshot != scene) {
                undoStack.pushUndoState(std::move(*m_activeEditSnapshot), m_activeEditLabel);
            }
            m_activeEditSnapshot.reset();
            m_activeEditLabel.clear();
        }
        m_lastDrawnSelection = selection;
    }

    if (selection.kind == scene::SelectionKind::Object ||
        selection.kind == scene::SelectionKind::Light) {
        m_lastEntitySelection = selection;
    }

    switch (selection.kind) {
    case scene::SelectionKind::Object:
        if (auto* obj = scene.findObject(core::ObjectId{selection.id})) {
            mutated |= drawObjectInspector(scene, *obj, undoStack);
        }
        break;
    case scene::SelectionKind::Light:
        if (auto* light = scene.findLight(core::LightId{selection.id})) {
            mutated |= drawLightInspector(scene, *light, undoStack);
        }
        break;
    case scene::SelectionKind::RenderCamera:
        mutated |= drawCameraInspector(scene, undoStack);
        break;
    case scene::SelectionKind::None:
        ImGui::TextDisabled("Nothing selected");
        ImGui::Spacing();
        ImGui::TextWrapped(
            "Select an object, light, or Render Camera in any viewport or Scene Hierarchy "
            "to inspect and edit its properties.");
        break;
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    mutated |= drawRenderSettingsSection(scene, undoStack);

    ImGui::End();
    return mutated;
}

bool InspectorPanel::drawTransformEditor(core::Transform& transform, const scene::Scene& scene,
                                         scene::UndoStack& undoStack, const char* undoLabel) {
    bool mutated = false;

    {
        const scene::Scene before = scene;
        const bool edited = ImGui::DragFloat3("Position", glm::value_ptr(transform.position), 0.05f,
                                              0.0f, 0.0f, "%.3f");
        if (edited) {
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, undoLabel);
    }

    {
        const scene::Scene before = scene;
        const bool edited = ImGui::DragFloat3(
            "Rotation (deg)", glm::value_ptr(transform.rotationDeg), 0.5f, 0.0f, 0.0f, "%.2f");
        if (edited) {
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, undoLabel);
    }

    {
        const scene::Scene before = scene;
        const bool edited =
            ImGui::DragFloat3("Scale", glm::value_ptr(transform.scale), 0.02f, 0.0f, 0.0f, "%.3f");
        if (edited) {
            // Prevent singular zero-scale matrices from injecting NaNs into picking/rendering.
            transform.scale = transform.safeScale();
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, undoLabel);
    }

    return mutated;
}

bool InspectorPanel::drawObjectInspector(scene::Scene& scene, scene::SceneObject& obj,
                                         scene::UndoStack& undoStack) {
    bool mutated = false;

    ImGui::Text("Object  #%llu", static_cast<unsigned long long>(obj.id.value));
    ImGui::Separator();

    // Name
    {
        char nameBuf[128]{};
        std::snprintf(nameBuf, sizeof(nameBuf), "%s", obj.name.c_str());
        const scene::Scene before = scene;
        const bool edited = ImGui::InputText("Name", nameBuf, sizeof(nameBuf));
        if (edited) {
            obj.name = nameBuf;
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Rename Object");
    }

    // Visibility
    {
        bool visible = obj.visible;
        if (ImGui::Checkbox("Visible", &visible)) {
            undoStack.pushUndoState(scene, visible ? "Show Object" : "Hide Object");
            obj.visible = visible;
            mutated = true;
        }
    }

    // Primitive Type
    {
        constexpr std::array<scene::PrimitiveType, 5> kPrimitives = {
            scene::PrimitiveType::Sphere,   scene::PrimitiveType::Box,
            scene::PrimitiveType::Cylinder, scene::PrimitiveType::Cone,
            scene::PrimitiveType::Plane,
        };
        const std::string_view currentName = scene::primitiveTypeName(obj.primitive);
        if (ImGui::BeginCombo("Primitive", currentName.data())) {
            for (const auto prim : kPrimitives) {
                const bool isSelected = (prim == obj.primitive);
                if (ImGui::Selectable(scene::primitiveTypeName(prim).data(), isSelected)) {
                    if (prim != obj.primitive) {
                        undoStack.pushUndoState(scene, "Change Primitive");
                        obj.primitive = prim;
                        mutated = true;
                    }
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
        mutated |= drawTransformEditor(obj.transform, scene, undoStack, "Transform Object");
        if (ImGui::Button("Reset Transform")) {
            undoStack.pushUndoState(scene, "Reset Transform");
            obj.transform = core::Transform{};
            mutated = true;
        }
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        const scene::Material* currentMat = scene.findMaterial(obj.materialId);
        const char* previewName =
            (currentMat != nullptr) ? currentMat->name.c_str() : "<Default Material>";

        if (ImGui::BeginCombo("Assigned", previewName)) {
            for (const auto& mat : scene.materials()) {
                const bool isSelected = (mat.id == obj.materialId);
                char itemLabel[192]{};
                std::snprintf(itemLabel, sizeof(itemLabel), "%s##mat_%llu", mat.name.c_str(),
                              static_cast<unsigned long long>(mat.id.value));
                if (ImGui::Selectable(itemLabel, isSelected)) {
                    if (mat.id != obj.materialId) {
                        undoStack.pushUndoState(scene, "Assign Material");
                        obj.materialId = mat.id;
                        mutated = true;
                    }
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }

        if (ImGui::Button("+ New Material")) {
            undoStack.pushUndoState(scene, "Create Material");
            scene::Material newMat{};
            newMat.name = "Material " + std::to_string(scene.materials().size() + 1);
            const core::MaterialId newId = scene.addMaterial(std::move(newMat));
            obj.materialId = newId;
            mutated = true;
        }

        if (scene::Material* mat = scene.findMaterial(obj.materialId)) {
            ImGui::Separator();
            ImGui::PushID("MaterialProps");

            {
                char matNameBuf[128]{};
                std::snprintf(matNameBuf, sizeof(matNameBuf), "%s", mat->name.c_str());
                const scene::Scene before = scene;
                const bool edited = ImGui::InputText("Name", matNameBuf, sizeof(matNameBuf));
                if (edited) {
                    mat->name = matNameBuf;
                    mutated = true;
                }
                trackWidgetUndo(before, edited, undoStack, "Rename Material");
            }

            {
                const scene::Scene before = scene;
                const bool edited = ImGui::ColorEdit3("Albedo", glm::value_ptr(mat->albedo));
                if (edited) {
                    mutated = true;
                }
                trackWidgetUndo(before, edited, undoStack, "Edit Material");
            }

            {
                const scene::Scene before = scene;
                const bool edited = ImGui::ColorEdit3("Specular", glm::value_ptr(mat->specular));
                if (edited) {
                    mutated = true;
                }
                trackWidgetUndo(before, edited, undoStack, "Edit Material");
            }

            {
                const scene::Scene before = scene;
                const bool edited =
                    ImGui::DragFloat("Shininess", &mat->shininess, 1.0f, 1.0f, 512.0f, "%.1f");
                if (edited) {
                    mat->shininess = std::clamp(mat->shininess, 1.0f, 512.0f);
                    mutated = true;
                }
                trackWidgetUndo(before, edited, undoStack, "Edit Material");
            }

            {
                const scene::Scene before = scene;
                const bool edited =
                    ImGui::SliderFloat("Reflectivity", &mat->reflectivity, 0.0f, 1.0f, "%.2f");
                if (edited) {
                    mutated = true;
                }
                trackWidgetUndo(before, edited, undoStack, "Edit Material");
            }

            {
                const scene::Scene before = scene;
                const bool edited =
                    ImGui::SliderFloat("Transmission", &mat->transmission, 0.0f, 1.0f, "%.2f");
                if (edited) {
                    mutated = true;
                }
                trackWidgetUndo(before, edited, undoStack, "Edit Material");
            }

            {
                const scene::Scene before = scene;
                const bool edited = ImGui::DragFloat("IOR", &mat->ior, 0.01f, 1.0f, 3.0f, "%.3f");
                if (edited) {
                    mat->ior = std::clamp(mat->ior, 1.0f, 3.0f);
                    mutated = true;
                }
                trackWidgetUndo(before, edited, undoStack, "Edit Material");
            }

            {
                const scene::Scene before = scene;
                const bool edited =
                    ImGui::ColorEdit3("Emission", glm::value_ptr(mat->emission),
                                      ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
                if (edited) {
                    mutated = true;
                }
                trackWidgetUndo(before, edited, undoStack, "Edit Material");
            }

            {
                const scene::Scene before = scene;
                const bool edited =
                    ImGui::SliderFloat("Metallic", &mat->metallic, 0.0f, 1.0f, "%.2f");
                if (edited) {
                    mutated = true;
                }
                trackWidgetUndo(before, edited, undoStack, "Edit Material");
            }

            {
                const scene::Scene before = scene;
                const bool edited =
                    ImGui::SliderFloat("Roughness", &mat->roughness, 0.0f, 1.0f, "%.2f");
                if (edited) {
                    mutated = true;
                }
                trackWidgetUndo(before, edited, undoStack, "Edit Material");
            }

            ImGui::PopID();
        } else {
            ImGui::TextDisabled("Assign or create a material to edit surface properties.");
        }
    }

    return mutated;
}

bool InspectorPanel::drawLightInspector(scene::Scene& scene, scene::Light& light,
                                        scene::UndoStack& undoStack) {
    bool mutated = false;

    ImGui::Text("Light  #%llu", static_cast<unsigned long long>(light.id.value));
    ImGui::Separator();

    {
        char nameBuf[128]{};
        std::snprintf(nameBuf, sizeof(nameBuf), "%s", light.name.c_str());
        const scene::Scene before = scene;
        const bool edited = ImGui::InputText("Name", nameBuf, sizeof(nameBuf));
        if (edited) {
            light.name = nameBuf;
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Rename Light");
    }

    {
        bool enabled = light.enabled;
        if (ImGui::Checkbox("Enabled", &enabled)) {
            undoStack.pushUndoState(scene, enabled ? "Enable Light" : "Disable Light");
            light.enabled = enabled;
            mutated = true;
        }
    }

    {
        constexpr std::array<scene::LightType, 2> kLightTypes = {
            scene::LightType::Point,
            scene::LightType::Directional,
        };
        const std::string_view currentType = scene::lightTypeName(light.type);
        if (ImGui::BeginCombo("Type", currentType.data())) {
            for (const auto type : kLightTypes) {
                const bool isSelected = (type == light.type);
                if (ImGui::Selectable(scene::lightTypeName(type).data(), isSelected)) {
                    if (type != light.type) {
                        undoStack.pushUndoState(scene, "Change Light Type");
                        light.type = type;
                        mutated = true;
                    }
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
        mutated |= drawTransformEditor(light.transform, scene, undoStack, "Transform Light");
        if (light.type == scene::LightType::Directional) {
            const glm::vec3 dir = light.worldDirection();
            ImGui::TextDisabled("World Dir: (%.2f, %.2f, %.2f)", dir.x, dir.y, dir.z);
        }
    }

    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Emission", ImGuiTreeNodeFlags_DefaultOpen)) {
        {
            const scene::Scene before = scene;
            const bool edited = ImGui::ColorEdit3("Color", glm::value_ptr(light.color));
            if (edited) {
                mutated = true;
            }
            trackWidgetUndo(before, edited, undoStack, "Edit Light Color");
        }

        {
            const scene::Scene before = scene;
            const bool edited =
                ImGui::DragFloat("Intensity", &light.intensity, 0.05f, 0.0f, 100.0f, "%.2f");
            if (edited) {
                light.intensity = std::max(0.0f, light.intensity);
                mutated = true;
            }
            trackWidgetUndo(before, edited, undoStack, "Edit Light Intensity");
        }
    }

    return mutated;
}

bool InspectorPanel::drawCameraInspector(scene::Scene& scene, scene::UndoStack& undoStack) {
    bool mutated = false;
    scene::Camera& cam = scene.renderCamera();

    ImGui::TextUnformatted("Render Camera");
    ImGui::Separator();

    {
        const scene::Scene before = scene;
        const bool edited =
            ImGui::DragFloat3("Position", glm::value_ptr(cam.position), 0.05f, 0.0f, 0.0f, "%.3f");
        if (edited) {
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Move Render Camera");
    }

    {
        const scene::Scene before = scene;
        const bool edited =
            ImGui::DragFloat3("Target", glm::value_ptr(cam.target), 0.05f, 0.0f, 0.0f, "%.3f");
        if (edited) {
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Aim Render Camera");
    }

    {
        const scene::Scene before = scene;
        const bool edited = ImGui::SliderFloat("FOV Y (deg)", &cam.fovYDeg, 15.0f, 120.0f, "%.1f");
        if (edited) {
            cam.fovYDeg = std::clamp(cam.fovYDeg, 15.0f, 120.0f);
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Camera FOV");
    }

    {
        const scene::Scene before = scene;
        const bool edited =
            ImGui::DragFloat("Near Plane", &cam.nearPlane, 0.01f, 0.001f, 100.0f, "%.3f");
        if (edited) {
            cam.nearPlane =
                std::clamp(cam.nearPlane, 0.001f, std::max(0.01f, cam.farPlane - 0.01f));
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Camera Near Plane");
    }

    {
        const scene::Scene before = scene;
        const bool edited =
            ImGui::DragFloat("Far Plane", &cam.farPlane, 1.0f, 1.0f, 10000.0f, "%.1f");
        if (edited) {
            cam.farPlane = std::clamp(cam.farPlane, cam.nearPlane + 0.1f, 10000.0f);
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Camera Far Plane");
    }

    ImGui::Spacing();
    if (ImGui::Button("Look at Origin")) {
        undoStack.pushUndoState(scene, "Camera Look at Origin");
        cam.target = glm::vec3{0.0f};
        mutated = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Look at Selected")) {
        undoStack.pushUndoState(scene, "Camera Look at Selected");
        cam.target = resolveCameraFocusTarget(scene);
        mutated = true;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Aim at last selected object/light (or center of visible objects)");
    }

    return mutated;
}

bool InspectorPanel::drawRenderSettingsSection(scene::Scene& scene, scene::UndoStack& undoStack) {
    if (!ImGui::CollapsingHeader("Render Settings", ImGuiTreeNodeFlags_DefaultOpen)) {
        return false;
    }

    bool mutated = false;
    scene::RenderSettings& rs = scene.renderSettings();

    ImGui::PushID("RenderSettings");

    auto flushPending = [&]() {
        if (m_activeEditSnapshot.has_value()) {
            if (*m_activeEditSnapshot != scene) {
                undoStack.pushUndoState(std::move(*m_activeEditSnapshot), m_activeEditLabel);
            }
            m_activeEditSnapshot.reset();
            m_activeEditLabel.clear();
        }
    };

    auto applyResolution = [&](uint32_t newW, uint32_t newH, const char* undoLabel) {
        if (rs.width != newW || rs.height != newH) {
            flushPending();
            undoStack.pushUndoState(scene, undoLabel);
            rs.width = newW;
            rs.height = newH;
            mutated = true;
        }
    };

    auto applyResolutionScale = [&](double factor, const char* undoLabel) {
        const double curW = static_cast<double>(std::max(rs.width, 1u));
        const double curH = static_cast<double>(std::max(rs.height, 1u));
        double effectiveFactor = factor;
        if (factor > 1.0) {
            const double maxFactor = std::min(static_cast<double>(kMaxRenderDim) / curW,
                                              static_cast<double>(kMaxRenderDim) / curH);
            effectiveFactor = std::min(factor, std::max(1.0, maxFactor));
        } else if (factor < 1.0) {
            const double minFactor = std::max(static_cast<double>(kMinRenderDim) / curW,
                                              static_cast<double>(kMinRenderDim) / curH);
            effectiveFactor = std::max(factor, std::min(1.0, minFactor));
        }
        const uint32_t newW = static_cast<uint32_t>(std::clamp(std::lround(curW * effectiveFactor),
                                                               static_cast<long>(kMinRenderDim),
                                                               static_cast<long>(kMaxRenderDim)));
        const uint32_t newH = static_cast<uint32_t>(std::clamp(std::lround(curH * effectiveFactor),
                                                               static_cast<long>(kMinRenderDim),
                                                               static_cast<long>(kMaxRenderDim)));
        applyResolution(newW, newH, undoLabel);
    };

    // Resolution presets & quick scaling
    char nativeLabel[64]{};
    std::snprintf(nativeLabel, sizeof(nativeLabel), "Native Display (%ux%u)",
                  static_cast<unsigned>(m_nativeDisplayWidth),
                  static_cast<unsigned>(m_nativeDisplayHeight));

    const bool isNative = (rs.width == m_nativeDisplayWidth && rs.height == m_nativeDisplayHeight);

    char presetPreview[64]{};
    if (isNative) {
        std::snprintf(presetPreview, sizeof(presetPreview), "%s", nativeLabel);
    } else {
        const char* matchedLabel = nullptr;
        for (const auto& preset : kResolutionPresets) {
            if (rs.width == preset.width && rs.height == preset.height) {
                matchedLabel = preset.label;
                break;
            }
        }
        if (matchedLabel != nullptr) {
            std::snprintf(presetPreview, sizeof(presetPreview), "%s", matchedLabel);
        } else {
            std::snprintf(presetPreview, sizeof(presetPreview), "Custom (%ux%u)",
                          static_cast<unsigned>(rs.width), static_cast<unsigned>(rs.height));
        }
    }

    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::BeginCombo("##ResPreset", presetPreview)) {
        if (ImGui::Selectable(nativeLabel, isNative)) {
            applyResolution(m_nativeDisplayWidth, m_nativeDisplayHeight,
                            "Set Native Display Resolution");
        }
        if (isNative) {
            ImGui::SetItemDefaultFocus();
        }
        ImGui::Separator();
        for (const auto& preset : kResolutionPresets) {
            const bool selected =
                (!isNative && rs.width == preset.width && rs.height == preset.height);
            if (ImGui::Selectable(preset.label, selected)) {
                applyResolution(preset.width, preset.height, "Change Render Resolution");
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }

    if (drawAccentSmallButton("Native", isNative)) {
        applyResolution(m_nativeDisplayWidth, m_nativeDisplayHeight,
                        "Set Native Display Resolution");
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Match display physical resolution (%ux%u)",
                          static_cast<unsigned>(m_nativeDisplayWidth),
                          static_cast<unsigned>(m_nativeDisplayHeight));
    }

    const bool canScaleDown = (rs.width > static_cast<uint32_t>(kMinRenderDim) &&
                               rs.height > static_cast<uint32_t>(kMinRenderDim));
    const bool canScaleUp = (rs.width < static_cast<uint32_t>(kMaxRenderDim) &&
                             rs.height < static_cast<uint32_t>(kMaxRenderDim));

    ImGui::SameLine();
    ImGui::BeginDisabled(!canScaleDown);
    if (ImGui::SmallButton("0.5x")) {
        applyResolutionScale(0.5, "Halve Render Resolution");
    }
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Halve render resolution (0.5x)");
    }

    ImGui::SameLine();
    ImGui::BeginDisabled(!canScaleUp);
    if (ImGui::SmallButton("2x")) {
        applyResolutionScale(2.0, "Double Render Resolution");
    }
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Double render resolution (2x)");
    }

    // Freeform Width & Height with optional proportional aspect lock
    {
        int width = static_cast<int>(rs.width);
        const scene::Scene before = scene;
        const bool edited = ImGui::DragInt("Width", &width, 8.0f, kMinRenderDim, kMaxRenderDim);
        if (edited) {
            const bool justActivated = ImGui::IsItemActivated();
            const scene::RenderSettings& aspectRef =
                (!justActivated && m_activeEditSnapshot.has_value())
                    ? m_activeEditSnapshot->renderSettings()
                    : before.renderSettings();
            const double aspect =
                (aspectRef.width > 0u && aspectRef.height > 0u)
                    ? (static_cast<double>(aspectRef.width) / static_cast<double>(aspectRef.height))
                    : (16.0 / 9.0);
            rs.width = static_cast<uint32_t>(std::clamp(width, kMinRenderDim, kMaxRenderDim));
            if (m_lockRenderAspect) {
                rs.height = static_cast<uint32_t>(
                    std::clamp(std::lround(static_cast<double>(rs.width) / aspect),
                               static_cast<long>(kMinRenderDim), static_cast<long>(kMaxRenderDim)));
            }
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Render Width");
    }

    {
        int height = static_cast<int>(rs.height);
        const scene::Scene before = scene;
        const bool edited = ImGui::DragInt("Height", &height, 8.0f, kMinRenderDim, kMaxRenderDim);
        if (edited) {
            const bool justActivated = ImGui::IsItemActivated();
            const scene::RenderSettings& aspectRef =
                (!justActivated && m_activeEditSnapshot.has_value())
                    ? m_activeEditSnapshot->renderSettings()
                    : before.renderSettings();
            const double aspect =
                (aspectRef.width > 0u && aspectRef.height > 0u)
                    ? (static_cast<double>(aspectRef.width) / static_cast<double>(aspectRef.height))
                    : (16.0 / 9.0);
            rs.height = static_cast<uint32_t>(std::clamp(height, kMinRenderDim, kMaxRenderDim));
            if (m_lockRenderAspect) {
                rs.width = static_cast<uint32_t>(
                    std::clamp(std::lround(static_cast<double>(rs.height) * aspect),
                               static_cast<long>(kMinRenderDim), static_cast<long>(kMaxRenderDim)));
            }
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Render Height");
    }

    ImGui::Checkbox("Lock Aspect", &m_lockRenderAspect);
    ImGui::SameLine();
    const double megapixels =
        (static_cast<double>(rs.width) * static_cast<double>(rs.height)) / 1.0e6;
    ImGui::TextDisabled("Aspect %.3f (%.2f MP)", static_cast<double>(rs.aspectRatio()), megapixels);

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::TextDisabled("Sampling & Anti-Aliasing");

    {
        int spp = static_cast<int>(rs.samplesPerPixel);
        const scene::Scene before = scene;
        const bool edited = ImGui::DragInt("Samples / Pixel", &spp, 1.0f, 1, 1024);
        if (edited) {
            rs.samplesPerPixel = static_cast<uint32_t>(std::clamp(spp, 1, 1024));
            if (rs.samplesPerPixel >= 2u && rs.minAdaptiveSamples > rs.samplesPerPixel) {
                rs.minAdaptiveSamples = rs.samplesPerPixel;
            }
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Samples Per Pixel");
    }

    {
        constexpr std::array<scene::SamplePattern, 4> kPatterns = {
            scene::SamplePattern::R2QuasiRandom,
            scene::SamplePattern::Stratified,
            scene::SamplePattern::UniformGrid,
            scene::SamplePattern::Random,
        };
        if (ImGui::BeginCombo("Sample Pattern", samplePatternName(rs.samplePattern))) {
            for (const auto pattern : kPatterns) {
                const bool isSelected = (pattern == rs.samplePattern);
                if (ImGui::Selectable(samplePatternName(pattern), isSelected)) {
                    if (pattern != rs.samplePattern) {
                        flushPending();
                        undoStack.pushUndoState(scene, "Change Sample Pattern");
                        rs.samplePattern = pattern;
                        mutated = true;
                    }
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }

    {
        constexpr std::array<scene::ReconstructionFilter, 5> kFilters = {
            scene::ReconstructionFilter::Mitchell, scene::ReconstructionFilter::BlackmanHarris,
            scene::ReconstructionFilter::Gaussian, scene::ReconstructionFilter::Tent,
            scene::ReconstructionFilter::Box,
        };
        if (ImGui::BeginCombo("Filter", reconstructionFilterName(rs.reconstructionFilter))) {
            for (const auto filter : kFilters) {
                const bool isSelected = (filter == rs.reconstructionFilter);
                if (ImGui::Selectable(reconstructionFilterName(filter), isSelected)) {
                    if (filter != rs.reconstructionFilter) {
                        flushPending();
                        undoStack.pushUndoState(scene, "Change Reconstruction Filter");
                        rs.reconstructionFilter = filter;
                        mutated = true;
                    }
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }

    ImGui::BeginDisabled(rs.reconstructionFilter == scene::ReconstructionFilter::Box);
    {
        const scene::Scene before = scene;
        const bool edited =
            ImGui::DragFloat("Filter Radius", &rs.filterRadius, 0.05f, 0.5f, 3.0f, "%.2f");
        if (edited) {
            rs.filterRadius = std::clamp(rs.filterRadius, 0.5f, 3.0f);
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Filter Radius");
    }
    ImGui::EndDisabled();

    {
        bool adaptive = rs.adaptiveSampling;
        if (ImGui::Checkbox("Adaptive AA", &adaptive)) {
            flushPending();
            undoStack.pushUndoState(scene, adaptive ? "Enable Adaptive AA" : "Disable Adaptive AA");
            rs.adaptiveSampling = adaptive;
            mutated = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Early-stop converged pixels using luminance variance");
        }
    }

    if (rs.adaptiveSampling) {
        ImGui::Indent();
        const int maxMinSpp = std::max(2, static_cast<int>(rs.samplesPerPixel));
        ImGui::BeginDisabled(rs.samplesPerPixel < 2u);
        {
            int minSpp = std::clamp(static_cast<int>(rs.minAdaptiveSamples), 2, maxMinSpp);
            const scene::Scene before = scene;
            const bool edited = ImGui::DragInt("Min SPP", &minSpp, 1.0f, 2, maxMinSpp);
            if (edited) {
                rs.minAdaptiveSamples = static_cast<uint32_t>(std::clamp(minSpp, 2, maxMinSpp));
                mutated = true;
            }
            trackWidgetUndo(before, edited, undoStack, "Edit Adaptive Min SPP");
        }
        ImGui::EndDisabled();

        {
            const scene::Scene before = scene;
            const bool edited = ImGui::DragFloat("Noise Threshold", &rs.adaptiveThreshold, 0.0005f,
                                                 0.001f, 0.2f, "%.4f");
            if (edited) {
                rs.adaptiveThreshold = std::clamp(rs.adaptiveThreshold, 0.001f, 0.2f);
                mutated = true;
            }
            trackWidgetUndo(before, edited, undoStack, "Edit Adaptive Noise Threshold");
        }

        {
            bool heatmap = rs.showSampleHeatmap;
            if (ImGui::Checkbox("Sample Heatmap", &heatmap)) {
                flushPending();
                undoStack.pushUndoState(scene, heatmap ? "Enable Sample Heatmap"
                                                       : "Disable Sample Heatmap");
                rs.showSampleHeatmap = heatmap;
                mutated = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip(
                    "Visualize per-pixel adaptive sample density (blue = low, red = max)");
            }
        }
        ImGui::Unindent();
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::TextDisabled("Thin-Lens Depth of Field");

    {
        bool dof = rs.enableDof;
        if (ImGui::Checkbox("Depth of Field", &dof)) {
            flushPending();
            undoStack.pushUndoState(scene,
                                    dof ? "Enable Depth of Field" : "Disable Depth of Field");
            rs.enableDof = dof;
            mutated = true;
        }
    }

    if (rs.enableDof) {
        ImGui::Indent();
        {
            const scene::Scene before = scene;
            const bool edited =
                ImGui::DragFloat("Aperture", &rs.aperture, 0.005f, 0.0f, 2.0f, "%.3f");
            if (edited) {
                rs.aperture = std::clamp(rs.aperture, 0.0f, 2.0f);
                mutated = true;
            }
            trackWidgetUndo(before, edited, undoStack, "Edit DoF Aperture");
        }

        {
            const scene::Scene before = scene;
            const bool edited =
                ImGui::DragFloat("Focus Dist", &rs.focusDistance, 0.05f, 0.1f, 200.0f, "%.2f");
            if (edited) {
                rs.focusDistance = std::clamp(rs.focusDistance, 0.1f, 200.0f);
                mutated = true;
            }
            trackWidgetUndo(before, edited, undoStack, "Edit DoF Focus Distance");
        }

        if (ImGui::Button("Focus on Selected")) {
            const float dist =
                glm::length(resolveCameraFocusTarget(scene) - scene.renderCamera().position);
            if (std::isfinite(dist)) {
                const float clampedDist = std::clamp(dist, 0.1f, 200.0f);
                if (clampedDist != rs.focusDistance) {
                    flushPending();
                    undoStack.pushUndoState(scene, "Focus DoF on Selected");
                    rs.focusDistance = clampedDist;
                    mutated = true;
                }
            }
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Set focus distance to last selected object/light (or scene center)");
        }
        ImGui::Unindent();
    }

    ImGui::Spacing();
    ImGui::Separator();

    {
        int maxDepth = static_cast<int>(rs.maxDepth);
        const scene::Scene before = scene;
        const bool edited = ImGui::DragInt("Max Depth", &maxDepth, 0.25f, 0, 32);
        if (edited) {
            rs.maxDepth = static_cast<uint32_t>(std::clamp(maxDepth, 0, 32));
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Max Ray Depth");
    }

    {
        const scene::Scene before = scene;
        const bool edited = ImGui::ColorEdit3("Background", glm::value_ptr(rs.backgroundColor));
        if (edited) {
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Background Color");
    }

    ImGui::Spacing();
    ImGui::Separator();

    // Environment & Shading
    {
        bool useSky = rs.useSkyGradient;
        if (ImGui::Checkbox("Sky Gradient", &useSky)) {
            flushPending();
            undoStack.pushUndoState(scene, useSky ? "Enable Sky Gradient" : "Disable Sky Gradient");
            rs.useSkyGradient = useSky;
            mutated = true;
        }
    }

    {
        const scene::Scene before = scene;
        const bool edited =
            ImGui::SliderFloat("Ambient Strength", &rs.ambientStrength, 0.0f, 1.0f, "%.2f");
        if (edited) {
            rs.ambientStrength = std::clamp(rs.ambientStrength, 0.0f, 1.0f);
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Ambient Strength");
    }

    {
        bool shadows = rs.enableShadows;
        if (ImGui::Checkbox("Shadows", &shadows)) {
            flushPending();
            undoStack.pushUndoState(scene, shadows ? "Enable Shadows" : "Disable Shadows");
            rs.enableShadows = shadows;
            mutated = true;
        }
    }

    {
        bool reflections = rs.enableReflections;
        if (ImGui::Checkbox("Reflections", &reflections)) {
            flushPending();
            undoStack.pushUndoState(scene,
                                    reflections ? "Enable Reflections" : "Disable Reflections");
            rs.enableReflections = reflections;
            mutated = true;
        }
    }

    {
        bool refractions = rs.enableRefractions;
        if (ImGui::Checkbox("Refractions", &refractions)) {
            flushPending();
            undoStack.pushUndoState(scene,
                                    refractions ? "Enable Refractions" : "Disable Refractions");
            rs.enableRefractions = refractions;
            mutated = true;
        }
    }

    ImGui::Spacing();
    ImGui::Separator();

    // Atmosphere (Distance Fog)
    {
        bool enableFog = rs.enableFog;
        if (ImGui::Checkbox("Distance Fog", &enableFog)) {
            flushPending();
            undoStack.pushUndoState(scene,
                                    enableFog ? "Enable Distance Fog" : "Disable Distance Fog");
            rs.enableFog = enableFog;
            mutated = true;
        }
    }

    ImGui::BeginDisabled(!rs.enableFog);
    {
        const scene::Scene before = scene;
        const bool edited =
            ImGui::DragFloat("Fog Density", &rs.fogDensity, 0.005f, 0.0f, 2.0f, "%.3f");
        if (edited) {
            rs.fogDensity = std::clamp(rs.fogDensity, 0.0f, 5.0f);
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Fog Density");
    }

    {
        const scene::Scene before = scene;
        const bool edited = ImGui::ColorEdit3("Fog Color", glm::value_ptr(rs.fogColor));
        if (edited) {
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Fog Color");
    }
    ImGui::EndDisabled();

    ImGui::Spacing();
    ImGui::Separator();

    // Tone Mapping & Threading
    {
        const scene::Scene before = scene;
        const bool edited = ImGui::DragFloat("Exposure", &rs.exposure, 0.02f, 0.05f, 10.0f, "%.2f");
        if (edited) {
            rs.exposure = std::clamp(rs.exposure, 0.05f, 10.0f);
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Exposure");
    }

    {
        bool aces = rs.acesToneMap;
        if (ImGui::Checkbox("ACES Tone Map", &aces)) {
            flushPending();
            undoStack.pushUndoState(scene, aces ? "Enable ACES Tone Map" : "Disable ACES Tone Map");
            rs.acesToneMap = aces;
            mutated = true;
        }
    }

    {
        int threads = static_cast<int>(rs.threadCount);
        const scene::Scene before = scene;
        const bool edited = ImGui::DragInt("Threads (0 = Auto)", &threads, 0.25f, 0, 256);
        if (edited) {
            rs.threadCount = static_cast<uint32_t>(std::clamp(threads, 0, 256));
            mutated = true;
        }
        trackWidgetUndo(before, edited, undoStack, "Edit Thread Count");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Number of CPU worker threads (0 uses all available cores)");
        }
    }

    ImGui::PopID();
    return mutated;
}

void InspectorPanel::trackWidgetUndo(const scene::Scene& sceneBeforeWidget, bool editedThisFrame,
                                     scene::UndoStack& undoStack, const char* label) {
    const char* safeLabel = (label != nullptr) ? label : "Edit";
    const bool activated = ImGui::IsItemActivated();
    const bool deactivatedAfterEdit = ImGui::IsItemDeactivatedAfterEdit();
    const bool deactivated = ImGui::IsItemDeactivated();

    if (activated) {
        if (m_activeEditSnapshot.has_value() && *m_activeEditSnapshot != sceneBeforeWidget) {
            undoStack.pushUndoState(std::move(*m_activeEditSnapshot), m_activeEditLabel);
        }
        m_activeEditSnapshot = sceneBeforeWidget;
        m_activeEditLabel = safeLabel;
    } else if (editedThisFrame && !m_activeEditSnapshot.has_value()) {
        m_activeEditSnapshot = sceneBeforeWidget;
        m_activeEditLabel = safeLabel;
    }

    if (deactivatedAfterEdit) {
        if (m_activeEditSnapshot.has_value()) {
            undoStack.pushUndoState(std::move(*m_activeEditSnapshot), m_activeEditLabel);
            m_activeEditSnapshot.reset();
            m_activeEditLabel.clear();
        } else {
            undoStack.pushUndoState(sceneBeforeWidget, safeLabel);
        }
    } else if (deactivated) {
        m_activeEditSnapshot.reset();
        m_activeEditLabel.clear();
    }
}

} // namespace rs::editor
