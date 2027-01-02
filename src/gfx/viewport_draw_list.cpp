#include "gfx/viewport_draw_list.hpp"

#include "core/math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rs::gfx {

namespace {

void pushLine(std::vector<LineVertex>& lines, const glm::vec3& a, const glm::vec3& b,
              const glm::vec3& color) {
    lines.push_back(LineVertex{a, color});
    lines.push_back(LineVertex{b, color});
}

void pushOctahedron(std::vector<LineVertex>& lines, const glm::vec3& center, float radius,
                    const glm::vec3& color) {
    const glm::vec3 px = center + glm::vec3{radius, 0.0f, 0.0f};
    const glm::vec3 nx = center + glm::vec3{-radius, 0.0f, 0.0f};
    const glm::vec3 py = center + glm::vec3{0.0f, radius, 0.0f};
    const glm::vec3 ny = center + glm::vec3{0.0f, -radius, 0.0f};
    const glm::vec3 pz = center + glm::vec3{0.0f, 0.0f, radius};
    const glm::vec3 nz = center + glm::vec3{0.0f, 0.0f, -radius};

    // Equator
    pushLine(lines, px, pz, color);
    pushLine(lines, pz, nx, color);
    pushLine(lines, nx, nz, color);
    pushLine(lines, nz, px, color);
    // Upper pyramid
    pushLine(lines, py, px, color);
    pushLine(lines, py, pz, color);
    pushLine(lines, py, nx, color);
    pushLine(lines, py, nz, color);
    // Lower pyramid
    pushLine(lines, ny, px, color);
    pushLine(lines, ny, pz, color);
    pushLine(lines, ny, nx, color);
    pushLine(lines, ny, nz, color);
}

[[nodiscard]] glm::vec3 mapGridPoint(GridPlane plane, float u, float v) noexcept {
    switch (plane) {
    case GridPlane::XZ:
        return glm::vec3{u, 0.0f, v};
    case GridPlane::XY:
        return glm::vec3{u, v, 0.0f};
    case GridPlane::YZ:
        return glm::vec3{0.0f, v, u};
    }
    return glm::vec3{u, 0.0f, v};
}

[[nodiscard]] double finiteOrZero(float value) noexcept {
    return std::isfinite(value) ? static_cast<double>(value) : 0.0;
}

void appendGridLines(std::vector<LineVertex>& lines, GridPlane plane, const scene::Camera& camera,
                     float aspect) {
    const bool isOrtho = (camera.projection == scene::ProjectionType::Orthographic);
    const double safeAspect =
        (std::isfinite(aspect) && aspect > 1e-4f) ? static_cast<double>(aspect) : 1.0;

    const double camPosX = finiteOrZero(camera.position.x);
    const double camPosY = finiteOrZero(camera.position.y);
    const double camPosZ = finiteOrZero(camera.position.z);
    const double camTargetX = finiteOrZero(camera.target.x);
    const double camTargetY = finiteOrZero(camera.target.y);
    const double camTargetZ = finiteOrZero(camera.target.z);

    double orthoHalfH = 5.0;
    double viewScale = 10.0;
    if (isOrtho) {
        const double rawHalfH = std::isfinite(camera.orthoHalfHeight)
                                    ? static_cast<double>(camera.orthoHalfHeight)
                                    : 5.0;
        orthoHalfH = std::max(rawHalfH, 0.25);
        viewScale = orthoHalfH;
    } else {
        const double dist =
            std::hypot(camPosX - camTargetX, camPosY - camTargetY, camPosZ - camTargetZ);
        viewScale = std::isfinite(dist) ? std::clamp(dist, 1.0, 500.0) : 10.0;
    }

    double minorStep = 1.0;
    int64_t baseHalfCells = 40;
    if (viewScale > 160.0) {
        minorStep = 10.0;
        baseHalfCells = 50;
    } else if (viewScale > 55.0) {
        minorStep = 5.0;
        baseHalfCells = 45;
    } else if (viewScale > 18.0) {
        minorStep = 2.0;
        baseHalfCells = 45;
    }
    if (isOrtho) {
        while (minorStep * 50.0 < viewScale && minorStep < 1.0e12) {
            minorStep *= 10.0;
        }
    }

    constexpr int64_t kMajorEvery = 5;
    const double majorStep = minorStep * static_cast<double>(kMajorEvery);

    constexpr int64_t kMaxHalfCells = 512;
    int64_t halfCellsU = baseHalfCells;
    int64_t halfCellsV = baseHalfCells;
    if (isOrtho) {
        const double orthoHalfW = orthoHalfH * safeAspect;
        const auto computeOrthoHalfCells = [&](double halfSpanMeters) noexcept -> int64_t {
            const double neededD = std::ceil((halfSpanMeters + 0.5 * majorStep) / minorStep) + 1.0;
            if (!std::isfinite(neededD)) {
                return baseHalfCells;
            }
            const double clampedD = std::clamp(neededD, static_cast<double>(baseHalfCells),
                                               static_cast<double>(kMaxHalfCells));
            return static_cast<int64_t>(clampedD);
        };
        // In all canonical orthographic views (XZ=Top/Bottom, XY=Front/Back, YZ=Right/Left),
        // grid U maps to the horizontal axis (orthoHalfH * aspect) and V maps to vertical.
        halfCellsU = computeOrthoHalfCells(orthoHalfW);
        halfCellsV = computeOrthoHalfCells(orthoHalfH);
    }

    // Anchor grids around the panned target (snapped to major lines) using int64_t cell offsets so
    // cameras at large world coordinates (|coord| > 500,000) still see a continuous grid under
    // the target without signed int overflow or float-to-int NaN UB.
    double targetU = 0.0;
    double targetV = 0.0;
    switch (plane) {
    case GridPlane::XZ:
        targetU = camTargetX;
        targetV = camTargetZ;
        break;
    case GridPlane::XY:
        targetU = camTargetX;
        targetV = camTargetY;
        break;
    case GridPlane::YZ:
        targetU = camTargetZ;
        targetV = camTargetY;
        break;
    }

    const auto computeSnappedCenterCell = [&](double targetCoord) noexcept -> int64_t {
        if (!std::isfinite(targetCoord) || !std::isfinite(majorStep) || majorStep <= 0.0) {
            return 0;
        }
        const double majorIndexD = std::round(targetCoord / majorStep);
        if (!std::isfinite(majorIndexD)) {
            return 0;
        }
        constexpr double kMaxMajorIndex = 1.0e12;
        const double clampedMajor = std::clamp(majorIndexD, -kMaxMajorIndex, kMaxMajorIndex);
        return static_cast<int64_t>(clampedMajor) * kMajorEvery;
    };

    const int64_t centerUCell = computeSnappedCenterCell(targetU);
    const int64_t centerVCell = computeSnappedCenterCell(targetV);

    const int64_t minU = centerUCell - halfCellsU;
    const int64_t maxU = centerUCell + halfCellsU;
    const int64_t minV = centerVCell - halfCellsV;
    const int64_t maxV = centerVCell + halfCellsV;

    const float uMinWorld = static_cast<float>(static_cast<double>(minU) * minorStep);
    const float uMaxWorld = static_cast<float>(static_cast<double>(maxU) * minorStep);
    const float vMinWorld = static_cast<float>(static_cast<double>(minV) * minorStep);
    const float vMaxWorld = static_cast<float>(static_cast<double>(maxV) * minorStep);
    if (!std::isfinite(uMinWorld) || !std::isfinite(uMaxWorld) || !std::isfinite(vMinWorld) ||
        !std::isfinite(vMaxWorld)) {
        return;
    }

    constexpr glm::vec3 kMinorColor{0.20f, 0.22f, 0.26f};
    constexpr glm::vec3 kMajorColor{0.30f, 0.33f, 0.40f};
    constexpr glm::vec3 kAxisXColor{0.82f, 0.26f, 0.28f};
    constexpr glm::vec3 kAxisYColor{0.28f, 0.78f, 0.35f};
    constexpr glm::vec3 kAxisZColor{0.28f, 0.54f, 0.92f};

    glm::vec3 axisUColor = kAxisXColor;
    glm::vec3 axisVColor = kAxisZColor;
    switch (plane) {
    case GridPlane::XZ:
        axisUColor = kAxisXColor;
        axisVColor = kAxisZColor;
        break;
    case GridPlane::XY:
        axisUColor = kAxisXColor;
        axisVColor = kAxisYColor;
        break;
    case GridPlane::YZ:
        axisUColor = kAxisZColor;
        axisVColor = kAxisYColor;
        break;
    }

    // Lines parallel to V axis (constant U)
    for (int64_t iu = minU; iu <= maxU; ++iu) {
        if (iu == 0) {
            continue;
        }
        const float u = static_cast<float>(static_cast<double>(iu) * minorStep);
        const glm::vec3 color = (iu % kMajorEvery == 0) ? kMajorColor : kMinorColor;
        pushLine(lines, mapGridPoint(plane, u, vMinWorld), mapGridPoint(plane, u, vMaxWorld),
                 color);
    }

    // Lines parallel to U axis (constant V)
    for (int64_t iv = minV; iv <= maxV; ++iv) {
        if (iv == 0) {
            continue;
        }
        const float v = static_cast<float>(static_cast<double>(iv) * minorStep);
        const glm::vec3 color = (iv % kMajorEvery == 0) ? kMajorColor : kMinorColor;
        pushLine(lines, mapGridPoint(plane, uMinWorld, v), mapGridPoint(plane, uMaxWorld, v),
                 color);
    }

    // Crisp colored world axes whenever they intersect the visible grid span.
    if (minV <= 0 && maxV >= 0) {
        pushLine(lines, mapGridPoint(plane, uMinWorld, 0.0f), mapGridPoint(plane, uMaxWorld, 0.0f),
                 axisUColor);
    }
    if (minU <= 0 && maxU >= 0) {
        pushLine(lines, mapGridPoint(plane, 0.0f, vMinWorld), mapGridPoint(plane, 0.0f, vMaxWorld),
                 axisVColor);
    }
}

void appendLightGizmoLines(std::vector<LineVertex>& lines, const scene::Light& light,
                           bool selected) {
    glm::vec3 color{0.42f, 0.44f, 0.48f};
    if (selected) {
        color = glm::vec3{1.0f, 0.80f, 0.20f};
    } else if (light.enabled) {
        const glm::vec3 srgbLight =
            glm::pow(glm::clamp(light.color, 0.0f, 1.0f), glm::vec3{1.0f / 2.2f});
        color = glm::mix(glm::vec3{0.35f}, srgbLight, 0.85f);
    }

    const glm::vec3 p = light.transform.position;
    constexpr float kRadius = 0.22f;

    switch (light.type) {
    case scene::LightType::Point: {
        pushOctahedron(lines, p, kRadius, color);
        constexpr float kRayInner = kRadius * 1.15f;
        constexpr float kRayOuter = kRadius * 1.75f;
        constexpr std::array<glm::vec3, 6> kAxes = {{
            {1.0f, 0.0f, 0.0f},
            {-1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, -1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
            {0.0f, 0.0f, -1.0f},
        }};
        for (const glm::vec3& axis : kAxes) {
            pushLine(lines, p + axis * kRayInner, p + axis * kRayOuter, color);
        }
        break;
    }

    case scene::LightType::Directional: {
        pushOctahedron(lines, p, kRadius, color);
        const glm::vec3 dir = light.worldDirection();
        const glm::vec3 ref =
            std::abs(dir.y) < 0.95f ? glm::vec3{0.0f, 1.0f, 0.0f} : glm::vec3{1.0f, 0.0f, 0.0f};
        const glm::vec3 tangent = glm::normalize(glm::cross(dir, ref));
        const glm::vec3 bitangent = glm::normalize(glm::cross(dir, tangent));

        const glm::vec3 tip = p + dir * 1.25f;
        const glm::vec3 headBase = tip - dir * 0.24f;
        pushLine(lines, p, tip, color);
        pushLine(lines, tip, headBase + tangent * 0.10f, color);
        pushLine(lines, tip, headBase - tangent * 0.10f, color);
        pushLine(lines, tip, headBase + bitangent * 0.10f, color);
        pushLine(lines, tip, headBase - bitangent * 0.10f, color);

        // Two subtle parallel rays reinforce that directional lights cast parallel illumination.
        const glm::vec3 rayColor = color * 0.75f;
        for (const float sign : {-1.0f, 1.0f}) {
            const glm::vec3 offset = tangent * (0.22f * sign);
            pushLine(lines, p + offset + dir * 0.25f, p + offset + dir * 0.90f, rayColor);
        }
        break;
    }

    case scene::LightType::Area: {
        const glm::vec3 dir = light.worldDirection();
        const glm::vec3 right = light.worldRight();
        const glm::vec3 up = light.worldUp();
        const float halfW =
            0.5f * (std::isfinite(light.width) ? std::max(0.01f, light.width) : 2.0f);
        const float halfH =
            0.5f * (std::isfinite(light.height) ? std::max(0.01f, light.height) : 2.0f);

        const glm::vec3 c0 = p - right * halfW - up * halfH;
        const glm::vec3 c1 = p + right * halfW - up * halfH;
        const glm::vec3 c2 = p + right * halfW + up * halfH;
        const glm::vec3 c3 = p - right * halfW + up * halfH;

        // Exact width x height rectangular softbox frame
        pushLine(lines, c0, c1, color);
        pushLine(lines, c1, c2, color);
        pushLine(lines, c2, c3, color);
        pushLine(lines, c3, c0, color);

        // Subtle diagonal crossbars inside the softbox
        const glm::vec3 crossbarColor = color * 0.65f;
        pushLine(lines, c0, c2, crossbarColor);
        pushLine(lines, c1, c3, crossbarColor);

        // Compact center marker so small softboxes stay clearly legible from any view
        const float centerMark = std::clamp(std::min(halfW, halfH) * 0.16f, 0.04f, 0.12f);
        pushOctahedron(lines, p, centerMark, color);

        // Crisp emission normal arrow along worldDirection()
        const float arrowLen = std::clamp(std::max(halfW, halfH) * 0.75f, 0.65f, 1.50f);
        const float headLen = arrowLen * 0.22f;
        const float headWidth = arrowLen * 0.09f;
        const glm::vec3 tip = p + dir * arrowLen;
        const glm::vec3 headBase = tip - dir * headLen;
        pushLine(lines, p, tip, color);
        pushLine(lines, tip, headBase + right * headWidth, color);
        pushLine(lines, tip, headBase - right * headWidth, color);
        pushLine(lines, tip, headBase + up * headWidth, color);
        pushLine(lines, tip, headBase - up * headWidth, color);

        // Shorter reverse normal arrow when double-sided emission is active
        if (light.doubleSided) {
            const glm::vec3 backColor = color * 0.80f;
            const float backLen = arrowLen * 0.62f;
            const float backHeadLen = backLen * 0.25f;
            const float backHeadWidth = backLen * 0.10f;
            const glm::vec3 backTip = p - dir * backLen;
            const glm::vec3 backHeadBase = backTip + dir * backHeadLen;
            pushLine(lines, p, backTip, backColor);
            pushLine(lines, backTip, backHeadBase + right * backHeadWidth, backColor);
            pushLine(lines, backTip, backHeadBase - right * backHeadWidth, backColor);
            pushLine(lines, backTip, backHeadBase + up * backHeadWidth, backColor);
            pushLine(lines, backTip, backHeadBase - up * backHeadWidth, backColor);
        }
        break;
    }
    }
}

void appendCameraFrustumLines(std::vector<LineVertex>& lines, const scene::Camera& renderCamera,
                              float aspect, bool selected) {
    const glm::vec3 color =
        selected ? glm::vec3{1.0f, 0.82f, 0.22f} : glm::vec3{0.28f, 0.80f, 0.95f};
    const glm::vec3 rayColor = color * 0.75f;
    const float safeAspect = (std::isfinite(aspect) && aspect > 1e-4f) ? aspect : (16.0f / 9.0f);

    const auto corners = renderCamera.frustumCornersWorld(safeAspect, 0.25f, 2.2f);
    const glm::vec3 pos = renderCamera.position;

    // Small marker at the camera eye so it remains visible from every orthographic angle.
    pushOctahedron(lines, pos, 0.10f, color);

    // Near plane rectangle (BL, BR, TR, TL)
    pushLine(lines, corners[0], corners[1], color);
    pushLine(lines, corners[1], corners[2], color);
    pushLine(lines, corners[2], corners[3], color);
    pushLine(lines, corners[3], corners[0], color);

    // Far plane rectangle
    pushLine(lines, corners[4], corners[5], color);
    pushLine(lines, corners[5], corners[6], color);
    pushLine(lines, corners[6], corners[7], color);
    pushLine(lines, corners[7], corners[4], color);

    // Connecting frustum edges
    pushLine(lines, corners[0], corners[4], color);
    pushLine(lines, corners[1], corners[5], color);
    pushLine(lines, corners[2], corners[6], color);
    pushLine(lines, corners[3], corners[7], color);

    // Camera origin rays to the near plane corners
    for (size_t i = 0; i < 4u; ++i) {
        pushLine(lines, pos, corners[i], rayColor);
    }

    // "Up" indicator triangle perched above the top near edge (TL=3, TR=2)
    const glm::vec3 topEdge = corners[2] - corners[3];
    const float topWidth = glm::length(topEdge);
    if (topWidth > 1e-4f) {
        const glm::vec3 topMid = 0.5f * (corners[2] + corners[3]);
        const glm::vec3 rightDir = topEdge / topWidth;
        const glm::vec3 upDir = renderCamera.orthoUp();

        const glm::vec3 baseOffset = upDir * (0.06f * topWidth);
        const glm::vec3 triLeft = topMid - rightDir * (0.25f * topWidth) + baseOffset;
        const glm::vec3 triRight = topMid + rightDir * (0.25f * topWidth) + baseOffset;
        const glm::vec3 triApex = topMid + upDir * (0.34f * topWidth) + baseOffset;

        pushLine(lines, triLeft, triRight, color);
        pushLine(lines, triRight, triApex, color);
        pushLine(lines, triApex, triLeft, color);
    }
}

void appendSelectedObjectCageLines(std::vector<LineVertex>& lines, const scene::SceneObject& obj,
                                   const scene::Material& mat, const scene::TriangleMesh* meshAsset,
                                   const scene::Camera& camera) {
    const glm::mat4 model = obj.transform.modelMatrix();
    const auto toWorld = [&](float x, float y, float z) noexcept -> glm::vec3 {
        return glm::vec3{model * glm::vec4{x, y, z, 1.0f}};
    };

    // Classic Maya active-selection accent: crisp emerald green (switches cleanly to bright cyan
    // when the object's own albedo is greenish so every material has unmistakable contrast and
    // never clashes with the dark viewport grid).
    const glm::vec3 clampedAlbedo = glm::clamp(mat.albedo, 0.0f, 1.0f);
    const bool greenSurface =
        (clampedAlbedo.g > clampedAlbedo.r + 0.08f) && (clampedAlbedo.g > clampedAlbedo.b + 0.04f);
    const glm::vec3 primaryColor =
        greenSurface ? glm::vec3{0.08f, 0.72f, 1.00f} : glm::vec3{0.10f, 0.86f, 0.46f};
    const glm::vec3 secondaryColor =
        greenSurface ? glm::vec3{0.06f, 0.56f, 0.86f} : glm::vec3{0.08f, 0.68f, 0.36f};

    const auto pushLocalLine = [&](const glm::vec3& a, const glm::vec3& b, const glm::vec3& color) {
        pushLine(lines, toWorld(a.x, a.y, a.z), toWorld(b.x, b.y, b.z), color);
    };

    const auto pushLocalCircle = [&](const glm::vec3& center, const glm::vec3& axisU,
                                     const glm::vec3& axisV, float radius, int segments,
                                     const glm::vec3& color) {
        glm::vec3 prev = center + axisU * radius;
        for (int s = 1; s <= segments; ++s) {
            const float ang = (core::kTwoPi * static_cast<float>(s)) / static_cast<float>(segments);
            const glm::vec3 cur = center + (axisU * std::cos(ang) + axisV * std::sin(ang)) * radius;
            pushLocalLine(prev, cur, color);
            prev = cur;
        }
    };

    switch (obj.primitive) {
    case scene::PrimitiveType::Box: {
        constexpr float kH = 0.5015f;
        // Keep bottom y flush at -0.4995 so a box resting on y=0 never clips beneath Ground Plane.
        constexpr float kYBot = -0.4995f;
        constexpr float kYTop = 0.5010f;
        constexpr std::array<glm::vec3, 8> kCorners = {{
            {-kH, kYBot, -kH},
            {kH, kYBot, -kH},
            {kH, kYBot, kH},
            {-kH, kYBot, kH},
            {-kH, kYTop, -kH},
            {kH, kYTop, -kH},
            {kH, kYTop, kH},
            {-kH, kYTop, kH},
        }};
        // 12 crisp outer edges
        for (int i = 0; i < 4; ++i) {
            const int next = (i + 1) % 4;
            pushLocalLine(kCorners[static_cast<size_t>(i)], kCorners[static_cast<size_t>(next)],
                          primaryColor);
            pushLocalLine(kCorners[static_cast<size_t>(i + 4)],
                          kCorners[static_cast<size_t>(next + 4)], primaryColor);
            pushLocalLine(kCorners[static_cast<size_t>(i)], kCorners[static_cast<size_t>(i + 4)],
                          primaryColor);
        }
        // Clean 2x2 center crosshairs on all 6 faces (3 orthogonal loops: x=0, y=0, z=0) so Top,
        // Front, Right, and Perspective views clearly show interior structure and rotation.
        pushLocalLine({0.0f, kYBot, -kH}, {0.0f, kYBot, kH}, secondaryColor);
        pushLocalLine({0.0f, kYTop, -kH}, {0.0f, kYTop, kH}, secondaryColor);
        pushLocalLine({0.0f, kYBot, -kH}, {0.0f, kYTop, -kH}, secondaryColor);
        pushLocalLine({0.0f, kYBot, kH}, {0.0f, kYTop, kH}, secondaryColor);

        pushLocalLine({-kH, 0.0f, -kH}, {kH, 0.0f, -kH}, secondaryColor);
        pushLocalLine({kH, 0.0f, -kH}, {kH, 0.0f, kH}, secondaryColor);
        pushLocalLine({kH, 0.0f, kH}, {-kH, 0.0f, kH}, secondaryColor);
        pushLocalLine({-kH, 0.0f, kH}, {-kH, 0.0f, -kH}, secondaryColor);

        pushLocalLine({-kH, kYBot, 0.0f}, {kH, kYBot, 0.0f}, secondaryColor);
        pushLocalLine({-kH, kYTop, 0.0f}, {kH, kYTop, 0.0f}, secondaryColor);
        pushLocalLine({-kH, kYBot, 0.0f}, {-kH, kYTop, 0.0f}, secondaryColor);
        pushLocalLine({kH, kYBot, 0.0f}, {kH, kYTop, 0.0f}, secondaryColor);
        break;
    }

    case scene::PrimitiveType::Plane: {
        constexpr float kH = 0.5f;
        // Offset 1 mm in world space toward the camera along the plane's unit world normal AFTER
        // transforming by `modelMatrix` so `Plane` `scale.y` (unused by the flat XZ surface) never
        // scales the bias and floats the selection cage off the plane.
        const glm::vec3 planeNormalWorld =
            glm::normalize(obj.transform.rotationQuat() * glm::vec3{0.0f, 1.0f, 0.0f});
        const glm::vec3 camPos{
            std::isfinite(camera.position.x) ? camera.position.x : 0.0f,
            std::isfinite(camera.position.y) ? camera.position.y : 0.0f,
            std::isfinite(camera.position.z) ? camera.position.z : 0.0f,
        };
        const glm::vec3 toCam = (camera.projection == scene::ProjectionType::Orthographic)
                                    ? (-camera.forward())
                                    : (camPos - glm::vec3{model[3]});
        const float biasSign = (glm::dot(planeNormalWorld, toCam) >= 0.0f) ? 1.0f : -1.0f;
        const glm::vec3 worldBias = planeNormalWorld * (0.001f * biasSign);

        const auto pushPlaneLine = [&](float ax, float az, float bx, float bz,
                                       const glm::vec3& color) {
            pushLine(lines, toWorld(ax, 0.0f, az) + worldBias, toWorld(bx, 0.0f, bz) + worldBias,
                     color);
        };

        // Dynamic subdivision density scaled independently to X and Z world dimensions (~1 cell per
        // 1.75 m, clamped to 2..16 divisions per axis) so small quads stay minimal, a 14m floor
        // gets a crisp ~8x8 square grid, and non-uniform rectangles keep clean square cells.
        const float worldSpanX = glm::length(glm::vec3{model[0]});
        const float worldSpanZ = glm::length(glm::vec3{model[2]});
        constexpr float kTargetCellMeters = 1.75f;
        const auto computeDivs = [](float spanMeters) noexcept -> int {
            if (!std::isfinite(spanMeters)) {
                return 2;
            }
            const float clamped = std::clamp(spanMeters / kTargetCellMeters, 2.0f, 16.0f);
            return static_cast<int>(std::lround(clamped));
        };
        const int divsX = computeDivs(worldSpanX);
        const int divsZ = computeDivs(worldSpanZ);

        // Crisp outer border
        pushPlaneLine(-kH, -kH, kH, -kH, primaryColor);
        pushPlaneLine(kH, -kH, kH, kH, primaryColor);
        pushPlaneLine(kH, kH, -kH, kH, primaryColor);
        pushPlaneLine(-kH, kH, -kH, -kH, primaryColor);

        // Dynamic interior quad lines
        for (int ix = 1; ix < divsX; ++ix) {
            const float x =
                -kH + (static_cast<float>(ix) / static_cast<float>(divsX)) * (2.0f * kH);
            pushPlaneLine(x, -kH, x, kH, secondaryColor);
        }
        for (int iz = 1; iz < divsZ; ++iz) {
            const float z =
                -kH + (static_cast<float>(iz) / static_cast<float>(divsZ)) * (2.0f * kH);
            pushPlaneLine(-kH, z, kH, z, secondaryColor);
        }
        break;
    }

    case scene::PrimitiveType::Sphere: {
        // Slight radial pad (0.502 vs 0.500) prevents 48-seg chords from dipping inside mesh.
        constexpr float kR = 0.502f;
        constexpr int kSegs = 48;
        // 3 primary orthogonal great circles (XY, YZ, XZ equator)
        pushLocalCircle({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, kR, kSegs,
                        primaryColor);
        pushLocalCircle({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, kR, kSegs,
                        primaryColor);
        pushLocalCircle({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, kR, kSegs,
                        primaryColor);
        // 2 diagonal meridians + 2 mid-latitude parallels so rotation is obvious from every view
        constexpr float kInvSqrt2 = 0.70710678f;
        pushLocalCircle({0.0f, 0.0f, 0.0f}, {kInvSqrt2, 0.0f, kInvSqrt2}, {0.0f, 1.0f, 0.0f}, kR,
                        kSegs, secondaryColor);
        pushLocalCircle({0.0f, 0.0f, 0.0f}, {kInvSqrt2, 0.0f, -kInvSqrt2}, {0.0f, 1.0f, 0.0f}, kR,
                        kSegs, secondaryColor);
        constexpr float kLatY = 0.251f;
        const float latR = std::sqrt(kR * kR - kLatY * kLatY);
        pushLocalCircle({0.0f, kLatY, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, latR, kSegs,
                        secondaryColor);
        pushLocalCircle({0.0f, -kLatY, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, latR, kSegs,
                        secondaryColor);
        break;
    }

    case scene::PrimitiveType::Cylinder: {
        constexpr float kR = 0.503f;
        constexpr float kYBot = -0.4995f;
        constexpr float kYTop = 0.5010f;
        constexpr int kSegs = 48;
        // Top, bottom, and equator circles
        pushLocalCircle({0.0f, kYTop, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, kR, kSegs,
                        primaryColor);
        pushLocalCircle({0.0f, kYBot, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, kR, kSegs,
                        primaryColor);
        pushLocalCircle({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, kR, kSegs,
                        secondaryColor);
        // 8 clean vertical ribs
        for (int i = 0; i < 8; ++i) {
            const float ang = (core::kTwoPi * static_cast<float>(i)) / 8.0f;
            const float x = std::cos(ang) * kR;
            const float z = std::sin(ang) * kR;
            pushLocalLine({x, kYBot, z}, {x, kYTop, z},
                          (i % 2 == 0) ? primaryColor : secondaryColor);
        }
        // Cap diameter crosshairs so Y-axis spin is unmistakable in Top orthographic view
        pushLocalLine({-kR, kYTop, 0.0f}, {kR, kYTop, 0.0f}, secondaryColor);
        pushLocalLine({0.0f, kYTop, -kR}, {0.0f, kYTop, kR}, secondaryColor);
        pushLocalLine({-kR, kYBot, 0.0f}, {kR, kYBot, 0.0f}, secondaryColor);
        pushLocalLine({0.0f, kYBot, -kR}, {0.0f, kYBot, kR}, secondaryColor);
        break;
    }

    case scene::PrimitiveType::Cone: {
        constexpr float kR = 0.504f;
        // Keep base y slightly above -0.5 so a cone resting on Ground Plane (y=0) stays visible in
        // Top and Perspective views instead of being depth-occluded beneath the floor.
        constexpr float kYBot = -0.499f;
        constexpr float kYTop = 0.502f;
        constexpr int kSegs = 48;
        const glm::vec3 apex{0.0f, kYTop, 0.0f};
        // Base circle + mid-height circle
        pushLocalCircle({0.0f, kYBot, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, kR, kSegs,
                        primaryColor);
        pushLocalCircle({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, kR * 0.5f,
                        kSegs, secondaryColor);
        // 8 slant ribs from base to apex (clearly show spin in Top & side views)
        for (int i = 0; i < 8; ++i) {
            const float ang = (core::kTwoPi * static_cast<float>(i)) / 8.0f;
            const float x = std::cos(ang) * kR;
            const float z = std::sin(ang) * kR;
            pushLocalLine({x, kYBot, z}, apex, (i % 2 == 0) ? primaryColor : secondaryColor);
        }
        // Base crosshairs
        pushLocalLine({-kR, kYBot, 0.0f}, {kR, kYBot, 0.0f}, secondaryColor);
        pushLocalLine({0.0f, kYBot, -kR}, {0.0f, kYBot, kR}, secondaryColor);
        break;
    }

    case scene::PrimitiveType::Mesh: {
        if (meshAsset == nullptr || meshAsset->empty() || !meshAsset->localBounds.valid()) {
            break;
        }
        const glm::vec3 extents = meshAsset->localBounds.extents();
        const float maxExtent = std::max({extents.x, extents.y, extents.z});
        // Subtle outward extent padding keeps the 12-edge local AABB cage cleanly visible over
        // coplanar outer faces without z-fighting, while keeping bottom edges flush on non-flat
        // meshes so models resting on y=0 never clip beneath the Ground Plane.
        const float pad = std::max(maxExtent * 0.002f, 1e-4f);
        const float xMin = meshAsset->localBounds.min.x - pad;
        const float xMax = meshAsset->localBounds.max.x + pad;
        const float zMin = meshAsset->localBounds.min.z - pad;
        const float zMax = meshAsset->localBounds.max.z + pad;
        const float yBot = (extents.y > pad * 2.0f) ? (meshAsset->localBounds.min.y + pad * 0.25f)
                                                    : (meshAsset->localBounds.min.y - pad);
        const float yTop = meshAsset->localBounds.max.y + pad;

        const std::array<glm::vec3, 8> corners = {{
            {xMin, yBot, zMin},
            {xMax, yBot, zMin},
            {xMax, yBot, zMax},
            {xMin, yBot, zMax},
            {xMin, yTop, zMin},
            {xMax, yTop, zMin},
            {xMax, yTop, zMax},
            {xMin, yTop, zMax},
        }};
        for (int i = 0; i < 4; ++i) {
            const int next = (i + 1) % 4;
            pushLocalLine(corners[static_cast<size_t>(i)], corners[static_cast<size_t>(next)],
                          primaryColor);
            pushLocalLine(corners[static_cast<size_t>(i + 4)],
                          corners[static_cast<size_t>(next + 4)], primaryColor);
            pushLocalLine(corners[static_cast<size_t>(i)], corners[static_cast<size_t>(i + 4)],
                          primaryColor);
        }
        break;
    }
    }
}

[[nodiscard]] scene::AlphaMode sanitizeAlphaMode(scene::AlphaMode mode) noexcept {
    switch (mode) {
    case scene::AlphaMode::Opaque:
    case scene::AlphaMode::Mask:
    case scene::AlphaMode::Blend:
        return mode;
    }
    return scene::AlphaMode::Opaque;
}

} // namespace

void buildViewportDrawList(const scene::Scene& scene, const ViewportRenderRequest& request,
                           ViewportDrawList& out) {
    out.clear();

    out.pixelWidth = std::max<uint32_t>(request.pixelWidth, 1u);
    out.pixelHeight = std::max<uint32_t>(request.pixelHeight, 1u);
    out.aspect = static_cast<float>(out.pixelWidth) / static_cast<float>(out.pixelHeight);
    out.isOrtho = (request.camera.projection == scene::ProjectionType::Orthographic);
    out.cameraPos = request.camera.position;
    out.cameraForward = request.camera.forward();
    out.clearColor = request.clearColor;
    out.shadingMode = request.shadingMode;

    // Collect up to kMaxPreviewLights active scene lights for viewport preview shading.
    for (const scene::Light& light : scene.lights()) {
        if (!light.enabled) {
            continue;
        }
        if (out.lightCount >= static_cast<uint32_t>(kMaxPreviewLights)) {
            break;
        }

        PreviewLight& dst = out.lights[out.lightCount];
        if (light.type == scene::LightType::Directional) {
            dst.isDirectional = true;
            dst.positionOrDirection = light.worldDirection();
        } else {
            dst.isDirectional = false;
            dst.positionOrDirection = light.transform.position;
        }
        const float safeIntensity =
            std::isfinite(light.intensity) ? std::max(light.intensity, 0.0f) : 0.0f;
        if (light.type == scene::LightType::Area) {
            // Match physical Area light power (`area * avgCos * L_e / d^2`) in the interactive
            // viewport shader alongside Point lights (`I / d^2`) and Directional lights.
            const float safeW = std::isfinite(light.width) ? std::max(light.width, 0.01f) : 1.0f;
            const float safeH = std::isfinite(light.height) ? std::max(light.height, 0.01f) : 1.0f;
            dst.colorIntensity = light.color * (safeIntensity * safeW * safeH * 0.5f);
        } else {
            dst.colorIntensity = light.color * safeIntensity;
        }
        ++out.lightCount;
    }

    // Build O(1) lookup tables once per frame so draw-list generation stays O(N) on large scenes.
    if (!scene.objects().empty()) {
        std::unordered_set<uint64_t> selectedObjectIds;
        if (request.selection.kind == scene::SelectionKind::Object) {
            selectedObjectIds.reserve(1u + request.selection.extraObjectIds.size());
            if (request.selection.id != 0u) {
                selectedObjectIds.insert(request.selection.id);
            }
            for (const uint64_t extraId : request.selection.extraObjectIds) {
                if (extraId != 0u) {
                    selectedObjectIds.insert(extraId);
                }
            }
        }

        std::unordered_map<uint64_t, const scene::Material*> materialById;
        materialById.reserve(scene.materials().size());
        for (const scene::Material& mat : scene.materials()) {
            materialById.emplace(mat.id.value, &mat);
        }
        const scene::Material& defaultMaterial = !scene.materials().empty()
                                                     ? scene.materials().front()
                                                     : scene.resolveMaterial(core::MaterialId{});

        std::unordered_map<uint64_t, std::shared_ptr<const scene::TriangleMesh>> meshById;
        meshById.reserve(scene.meshes().size());
        for (const auto& mesh : scene.meshes()) {
            if (mesh && mesh->id.valid()) {
                meshById.emplace(mesh->id.value, mesh);
            }
        }

        std::unordered_map<uint64_t, std::shared_ptr<const scene::Texture>> textureById;
        textureById.reserve(scene.textures().size());
        for (const auto& tex : scene.textures()) {
            if (tex && tex->id.valid()) {
                textureById.emplace(tex->id.value, tex);
            }
        }

        const bool emitSelectionCages =
            (request.shadingMode == ShadingMode::Shaded &&
             request.selection.kind == scene::SelectionKind::Object && request.selection.id != 0u);

        // Populate visible mesh draw items (and Shaded-mode selection cages in the same O(N) pass).
        out.meshItems.reserve(scene.objects().size());
        for (const scene::SceneObject& obj : scene.objects()) {
            if (!obj.visible) {
                continue;
            }

            std::shared_ptr<const scene::TriangleMesh> meshAsset;
            if (obj.primitive == scene::PrimitiveType::Mesh) {
                if (obj.meshId.valid()) {
                    if (const auto it = meshById.find(obj.meshId.value); it != meshById.end()) {
                        meshAsset = it->second;
                    }
                }
                if (!meshAsset || meshAsset->empty()) {
                    continue;
                }
            }

            const glm::mat4 model = obj.transform.modelMatrix();
            const glm::mat3 normalMat = obj.transform.normalMatrix();
            const auto matIt = materialById.find(obj.materialId.value);
            const scene::Material& mat =
                (matIt != materialById.end()) ? *matIt->second : defaultMaterial;
            const bool selected = obj.id.valid() && selectedObjectIds.contains(obj.id.value);
            const float emissiveStrength =
                std::isfinite(mat.emissiveStrength) ? std::max(mat.emissiveStrength, 0.0f) : 1.0f;

            MeshDrawItem item{};
            item.primitive = obj.primitive;
            item.mesh = std::move(meshAsset);
            item.modelMatrix = model;
            item.normalMatrix = normalMat;
            item.negativeDeterminant = (glm::determinant(glm::mat3{model}) < 0.0f);
            item.albedo = mat.albedo;
            item.specular = mat.specular;
            item.emission = mat.emission * emissiveStrength;
            item.shininess = mat.shininess;
            item.selected = selected;
            item.alphaMode = sanitizeAlphaMode(mat.alphaMode);
            item.alphaCutoff =
                std::isfinite(mat.alphaCutoff) ? std::clamp(mat.alphaCutoff, 0.0f, 1.0f) : 0.5f;
            item.opacity = std::isfinite(mat.opacity) ? std::clamp(mat.opacity, 0.0f, 1.0f) : 1.0f;

            if (item.mesh && item.mesh->hasTexCoords && mat.albedoTextureId.valid()) {
                if (const auto texIt = textureById.find(mat.albedoTextureId.value);
                    texIt != textureById.end() && texIt->second && texIt->second->valid() &&
                    !texIt->second->isHdr()) {
                    item.albedoTextureIsSrgb =
                        (texIt->second->colorSpace == scene::TextureColorSpace::Srgb);
                    item.albedoTexture = texIt->second;
                }
            }

            if (selected) {
                constexpr glm::vec3 kSelectedWireColor{1.0f, 0.64f, 0.18f};
                item.wireframeOverlayColor = kSelectedWireColor;
                item.wireframeColor = kSelectedWireColor;
                if (emitSelectionCages) {
                    appendSelectedObjectCageLines(out.selectionCageLines, obj, mat, item.mesh.get(),
                                                  request.camera);
                }
            } else {
                item.wireframeOverlayColor = glm::vec3{0.10f, 0.12f, 0.15f};
                const glm::vec3 srgbAlbedo =
                    glm::pow(glm::clamp(mat.albedo, 0.0f, 1.0f), glm::vec3{1.0f / 2.2f});
                item.wireframeColor = glm::mix(glm::vec3{0.58f, 0.63f, 0.72f}, srgbAlbedo, 0.45f);
            }

            out.meshItems.push_back(std::move(item));
        }
    }

    // In Orthographic views, draw the reference grid behind all 3D geometry so grid lines never
    // slice through shaded objects.
    if (request.showGrid && out.isOrtho) {
        appendGridLines(out.backgroundLines, request.gridPlane, request.camera, out.aspect);
    }

    // Editor overlay lines (Perspective 3D grid, light gizmos, render camera frustum).
    if (request.showGrid && !out.isOrtho) {
        appendGridLines(out.overlayLines, request.gridPlane, request.camera, out.aspect);
    }
    if (request.showLightGizmos) {
        for (const scene::Light& light : scene.lights()) {
            const bool selected = (request.selection.kind == scene::SelectionKind::Light &&
                                   request.selection.id == light.id.value);
            appendLightGizmoLines(out.overlayLines, light, selected);
        }
    }
    if (request.showRenderCameraFrustum) {
        const bool selected = (request.selection.kind == scene::SelectionKind::RenderCamera);
        appendCameraFrustumLines(out.overlayLines, scene.renderCamera(), request.renderCameraAspect,
                                 selected);
    }
}

} // namespace rs::gfx
