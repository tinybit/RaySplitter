#pragma once

#include "core/math.hpp"
#include "scene/camera.hpp"
#include "scene/scene.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace rs::scene {

enum class SelectionKind {
    None,
    Object,
    Light,
    RenderCamera,
};

/// Editor selection state supporting single Light / RenderCamera selection and single-or-multi
/// SceneObject selection while remaining aggregate-initializable for `{SelectionKind, id}`.
struct Selection {
    SelectionKind kind = SelectionKind::None;
    uint64_t id = 0; // Primary ObjectId::value or LightId::value; unused for None / RenderCamera
    std::vector<uint64_t> extraObjectIds; // Additional selected ObjectIds when kind == Object

    Selection() = default;
    Selection(SelectionKind k, uint64_t primaryId = 0) noexcept : kind(k), id(primaryId) {}

    [[nodiscard]] bool isEmpty() const noexcept { return kind == SelectionKind::None; }

    [[nodiscard]] size_t selectedObjectCount() const noexcept {
        if (kind != SelectionKind::Object || id == 0) {
            return 0u;
        }
        return 1u + extraObjectIds.size();
    }

    [[nodiscard]] bool isMultiObject() const noexcept { return selectedObjectCount() > 1u; }

    [[nodiscard]] bool isObjectSelected(core::ObjectId oid) const noexcept {
        if (kind != SelectionKind::Object || !oid.valid()) {
            return false;
        }
        if (id == oid.value) {
            return true;
        }
        return std::find(extraObjectIds.begin(), extraObjectIds.end(), oid.value) !=
               extraObjectIds.end();
    }

    [[nodiscard]] std::vector<core::ObjectId> selectedObjectIds() const {
        std::vector<core::ObjectId> out;
        if (kind != SelectionKind::Object || id == 0) {
            return out;
        }
        out.reserve(1u + extraObjectIds.size());
        out.push_back(core::ObjectId{id});
        for (const uint64_t extra : extraObjectIds) {
            if (extra != 0 && extra != id) {
                out.push_back(core::ObjectId{extra});
            }
        }
        return out;
    }

    void clear() noexcept {
        kind = SelectionKind::None;
        id = 0;
        extraObjectIds.clear();
    }

    void setSingleObject(core::ObjectId oid) {
        if (!oid.valid()) {
            clear();
            return;
        }
        kind = SelectionKind::Object;
        id = oid.value;
        extraObjectIds.clear();
    }

    void setObjects(std::span<const core::ObjectId> ids) {
        clear();
        for (const core::ObjectId oid : ids) {
            addObject(oid);
        }
    }

    void addObject(core::ObjectId oid) {
        if (!oid.valid()) {
            return;
        }
        if (kind != SelectionKind::Object || id == 0) {
            kind = SelectionKind::Object;
            id = oid.value;
            extraObjectIds.clear();
            return;
        }
        if (id == oid.value) {
            return;
        }
        if (std::find(extraObjectIds.begin(), extraObjectIds.end(), oid.value) ==
            extraObjectIds.end()) {
            extraObjectIds.push_back(oid.value);
        }
    }

    void removeObject(core::ObjectId oid) {
        if (kind != SelectionKind::Object || !oid.valid()) {
            return;
        }
        if (id == oid.value) {
            if (extraObjectIds.empty()) {
                clear();
            } else {
                id = extraObjectIds.back();
                extraObjectIds.pop_back();
            }
            return;
        }
        extraObjectIds.erase(std::remove(extraObjectIds.begin(), extraObjectIds.end(), oid.value),
                             extraObjectIds.end());
    }

    void toggleObject(core::ObjectId oid) {
        if (!oid.valid()) {
            return;
        }
        if (isObjectSelected(oid)) {
            removeObject(oid);
        } else {
            addObject(oid);
        }
    }

    /// Drops any object or light IDs that no longer exist in `scene`.
    void pruneInvalid(const Scene& scene) {
        if (kind == SelectionKind::Object) {
            std::vector<core::ObjectId> kept;
            for (const core::ObjectId oid : selectedObjectIds()) {
                if (scene.findObject(oid) != nullptr) {
                    kept.push_back(oid);
                }
            }
            setObjects(kept);
        } else if (kind == SelectionKind::Light) {
            if (scene.findLight(core::LightId{id}) == nullptr) {
                clear();
            }
        }
    }

    [[nodiscard]] bool operator==(const Selection&) const noexcept = default;
};

struct PickResult {
    Selection selection{};
    float distance = 0.0f;
    glm::vec3 hitPoint{0.0f};
    glm::vec3 hitNormal{0.0f, 1.0f, 0.0f};

    [[nodiscard]] bool hit() const noexcept { return !selection.isEmpty(); }
};

struct PickOptions {
    bool includeLights = true;
    bool includeRenderCamera = true;
    float lightProxyRadius = 0.28f;
    float cameraProxyRadius = 0.35f;
    float tMin = core::kEpsilon;
    float tMax = std::numeric_limits<float>::max();
};

/// Computes the tight world-space AABB for any SceneObject (analytic primitive or TriangleMesh).
[[nodiscard]] core::Aabb computeObjectWorldBounds(const Scene& scene,
                                                  const SceneObject& obj) noexcept;

/// Performs exact CPU ray picking across all visible objects, light proxies, and render camera
/// proxy. Works identically across all graphics backends and both orthographic and perspective
/// viewports.
[[nodiscard]] PickResult pickScene(const Scene& scene, const core::Ray& worldRay,
                                   const PickOptions& options = {}) noexcept;

/// Selects all visible SceneObjects overlapping the normalized `[0, 1]^2` top-left screen-space
/// marquee rectangle `[uvMin, uvMax]` in the given camera viewport.
/// Ground/backdrop `Plane` objects are selected only when their center or full corners lie inside
/// the marquee so boxing objects standing on a floor does not accidentally grab the floor.
[[nodiscard]] std::vector<core::ObjectId> pickObjectsInScreenRect(const Scene& scene,
                                                                  const Camera& camera,
                                                                  float aspect, glm::vec2 uvMin,
                                                                  glm::vec2 uvMax);

} // namespace rs::scene
