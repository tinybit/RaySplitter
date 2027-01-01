#include "gfx/viewport_draw_list.hpp"

#include "core/math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

void appendGridLines(std::vector<LineVertex>& lines, GridPlane plane, const scene::Camera& camera) {
    const float viewScale =
        camera.projection == scene::ProjectionType::Orthographic
            ? std::max(camera.orthoHalfHeight, 0.25f)
            : std::clamp(glm::length(camera.position - camera.target), 1.0f, 500.0f);

    float minorStep = 1.0f;
    int halfCells = 40;
    if (viewScale > 160.0f) {
        minorStep = 10.0f;
        halfCells = 50;
    } else if (viewScale > 55.0f) {
        minorStep = 5.0f;
        halfCells = 45;
    } else if (viewScale > 18.0f) {
        minorStep = 2.0f;
        halfCells = 45;
    }
    constexpr int kMajorEvery = 5;

    // Anchor orthographic grids around the panned target (snapped to major lines) so panning
    // never leaves the grid behind; keep perspective grounded near the target too.
    float targetU = 0.0f;
    float targetV = 0.0f;
    switch (plane) {
    case GridPlane::XZ:
        targetU = camera.target.x;
        targetV = camera.target.z;
        break;
    case GridPlane::XY:
        targetU = camera.target.x;
        targetV = camera.target.y;
        break;
    case GridPlane::YZ:
        targetU = camera.target.z;
        targetV = camera.target.y;
        break;
    }

    const float majorStep = minorStep * static_cast<float>(kMajorEvery);
    const int centerUCell =
        static_cast<int>(std::clamp(std::round(targetU / majorStep), -100000.0f, 100000.0f)) *
        kMajorEvery;
    const int centerVCell =
        static_cast<int>(std::clamp(std::round(targetV / majorStep), -100000.0f, 100000.0f)) *
        kMajorEvery;

    const int minU = centerUCell - halfCells;
    const int maxU = centerUCell + halfCells;
    const int minV = centerVCell - halfCells;
    const int maxV = centerVCell + halfCells;

    const float uMinWorld = static_cast<float>(minU) * minorStep;
    const float uMaxWorld = static_cast<float>(maxU) * minorStep;
    const float vMinWorld = static_cast<float>(minV) * minorStep;
    const float vMaxWorld = static_cast<float>(maxV) * minorStep;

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
    for (int iu = minU; iu <= maxU; ++iu) {
        if (iu == 0) {
            continue;
        }
        const float u = static_cast<float>(iu) * minorStep;
        const glm::vec3 color = (iu % kMajorEvery == 0) ? kMajorColor : kMinorColor;
        pushLine(lines, mapGridPoint(plane, u, vMinWorld), mapGridPoint(plane, u, vMaxWorld),
                 color);
    }

    // Lines parallel to U axis (constant V)
    for (int iv = minV; iv <= maxV; ++iv) {
        if (iv == 0) {
            continue;
        }
        const float v = static_cast<float>(iv) * minorStep;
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

void appendSelectedObjectCageLines(std::vector<LineVertex>& lines, const scene::Scene& scene,
                                   const scene::SceneObject& obj, const scene::Material& mat,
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
        // Offset a hair toward the camera along the plane's local Y normal so lines stay 100%
        // unbroken across large maximized ortho planes without z-fighting.
        const glm::vec3 axisY{model[1]};
        const float axisYLen = glm::length(axisY);
        const glm::vec3 planeNormalWorld =
            axisYLen > 1e-6f ? (axisY / axisYLen) : glm::vec3{0.0f, 1.0f, 0.0f};
        const glm::vec3 toCam = (camera.projection == scene::ProjectionType::Orthographic)
                                    ? (-camera.forward())
                                    : (camera.position - glm::vec3{model[3]});
        const float yBias = (glm::dot(planeNormalWorld, toCam) >= 0.0f) ? 0.001f : -0.001f;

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
        pushLocalLine({-kH, yBias, -kH}, {kH, yBias, -kH}, primaryColor);
        pushLocalLine({kH, yBias, -kH}, {kH, yBias, kH}, primaryColor);
        pushLocalLine({kH, yBias, kH}, {-kH, yBias, kH}, primaryColor);
        pushLocalLine({-kH, yBias, kH}, {-kH, yBias, -kH}, primaryColor);

        // Dynamic interior quad lines
        for (int ix = 1; ix < divsX; ++ix) {
            const float x =
                -kH + (static_cast<float>(ix) / static_cast<float>(divsX)) * (2.0f * kH);
            pushLocalLine({x, yBias, -kH}, {x, yBias, kH}, secondaryColor);
        }
        for (int iz = 1; iz < divsZ; ++iz) {
            const float z =
                -kH + (static_cast<float>(iz) / static_cast<float>(divsZ)) * (2.0f * kH);
            pushLocalLine({-kH, yBias, z}, {kH, yBias, z}, secondaryColor);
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
        const auto mesh = scene.findMesh(obj.meshId);
        if (!mesh || mesh->empty() || !mesh->localBounds.valid()) {
            break;
        }
        const glm::vec3 extents = mesh->localBounds.extents();
        const float maxExtent = std::max({extents.x, extents.y, extents.z});
        // Subtle outward extent padding keeps the 12-edge local AABB cage cleanly visible over
        // coplanar outer faces without z-fighting, while keeping bottom edges flush on non-flat
        // meshes so models resting on y=0 never clip beneath the Ground Plane.
        const float pad = std::max(maxExtent * 0.002f, 1e-4f);
        const float xMin = mesh->localBounds.min.x - pad;
        const float xMax = mesh->localBounds.max.x + pad;
        const float zMin = mesh->localBounds.min.z - pad;
        const float zMax = mesh->localBounds.max.z + pad;
        const float yBot = (extents.y > pad * 2.0f) ? (mesh->localBounds.min.y + pad * 0.25f)
                                                    : (mesh->localBounds.min.y - pad);
        const float yTop = mesh->localBounds.max.y + pad;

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
        dst.colorIntensity = light.color * safeIntensity;
        ++out.lightCount;
    }

    // Populate visible mesh draw items.
    out.meshItems.reserve(scene.objects().size());
    for (const scene::SceneObject& obj : scene.objects()) {
        if (!obj.visible) {
            continue;
        }

        std::shared_ptr<const scene::TriangleMesh> meshAsset;
        if (obj.primitive == scene::PrimitiveType::Mesh) {
            meshAsset = scene.findMesh(obj.meshId);
            if (!meshAsset || meshAsset->empty()) {
                continue;
            }
        }

        const glm::mat4 model = obj.transform.modelMatrix();
        const glm::mat3 normalMat = obj.transform.normalMatrix();
        const scene::Material& mat = scene.resolveMaterial(obj.materialId);
        const bool selected = request.selection.isObjectSelected(obj.id);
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

        if (item.mesh && item.mesh->hasTexCoords && mat.albedoTextureId.valid()) {
            if (auto texAsset = scene.findTexture(mat.albedoTextureId);
                texAsset && texAsset->valid() && !texAsset->isHdr()) {
                item.albedoTextureIsSrgb = (texAsset->colorSpace == scene::TextureColorSpace::Srgb);
                item.albedoTexture = std::move(texAsset);
            }
        }

        if (selected) {
            constexpr glm::vec3 kSelectedWireColor{1.0f, 0.64f, 0.18f};
            item.wireframeOverlayColor = kSelectedWireColor;
            item.wireframeColor = kSelectedWireColor;
        } else {
            item.wireframeOverlayColor = glm::vec3{0.10f, 0.12f, 0.15f};
            const glm::vec3 srgbAlbedo =
                glm::pow(glm::clamp(mat.albedo, 0.0f, 1.0f), glm::vec3{1.0f / 2.2f});
            item.wireframeColor = glm::mix(glm::vec3{0.58f, 0.63f, 0.72f}, srgbAlbedo, 0.45f);
        }

        out.meshItems.push_back(std::move(item));
    }

    // In Orthographic views, draw the reference grid behind all 3D geometry so grid lines never
    // slice through shaded objects.
    if (request.showGrid && out.isOrtho) {
        appendGridLines(out.backgroundLines, request.gridPlane, request.camera);
    }

    // Editor overlay lines (Perspective 3D grid, light gizmos, render camera frustum).
    if (request.showGrid && !out.isOrtho) {
        appendGridLines(out.overlayLines, request.gridPlane, request.camera);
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

    // Maya-style parametric selection cages on all selected visible objects in Shaded mode.
    if (request.shadingMode == ShadingMode::Shaded &&
        request.selection.kind == scene::SelectionKind::Object) {
        for (const core::ObjectId oid : request.selection.selectedObjectIds()) {
            if (const auto* selectedObj = scene.findObject(oid);
                selectedObj != nullptr && selectedObj->visible) {
                const scene::Material& mat = scene.resolveMaterial(selectedObj->materialId);
                appendSelectedObjectCageLines(out.selectionCageLines, scene, *selectedObj, mat,
                                              request.camera);
            }
        }
    }
}

} // namespace rs::gfx
