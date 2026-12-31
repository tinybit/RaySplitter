#include <metal_stdlib>
using namespace metal;

// -----------------------------------------------------------------------------
// Shared Host/GPU Uniform & Vertex Layouts
// Every constant-buffer struct uses explicit float4/float4x4 fields (16-byte
// aligned, <= 4096 bytes) matching the static_assert-verified C++20 structs in
// metal_backend.mm.
// -----------------------------------------------------------------------------

struct MeshVertexIn {
    float3 position [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float2 texCoord [[attribute(2)]];
};

struct MeshFrameUniforms {
    float4x4 viewProj;
    float4 cameraPosAndIsOrtho;        // xyz = cameraPos, w = isOrtho (0 or 1)
    float4 cameraForwardAndLightCount; // xyz = cameraForward, w = float(lightCount)
    float4 lightPosDirAndType[8];      // xyz = pos or dir, w = isDirectional (0 or 1)
    float4 lightColorIntensity[8];     // xyz = color * intensity, w = 0
};

struct MeshObjectUniforms {
    float4x4 model;
    float4 normalCol0;           // xyz = column 0 of normalMatrix
    float4 normalCol1;           // xyz = column 1 of normalMatrix
    float4 normalCol2;           // xyz = column 2 of normalMatrix
    float4 albedoAndShininess;   // xyz = albedo, w = shininess
    float4 specularAndHasTex;    // xyz = specular, w = hasAlbedoTex (0 or 1)
    float4 emissionAndTexSrgb;   // xyz = emission, w = albedoTexIsSrgb (0 or 1)
    float4 wireframeColorAndPad; // xyz = wireframeColor, w = 0
    float4 flags;                // x = selected (0 or 1), y = wireframeOverlay (0 or 1)
};

struct MeshVertexOut {
    float4 position [[position]];
    float3 worldPos;
    float3 worldNormal;
    float2 texCoord;
};

struct LineVertexIn {
    float3 position [[attribute(0)]];
    float3 color [[attribute(1)]];
};

struct LineUniforms {
    float4x4 viewProj;
};

struct LineVertexOut {
    float4 position [[position]];
    float3 color;
};

// Matches rs::gfx::LineVertex (24 bytes: two packed float3 vectors).
struct GpuLineVertex {
    packed_float3 position;
    packed_float3 color;
};

struct ThickLineUniforms {
    float4x4 viewProj;
    float2 viewportSize;
    float lineWidthPx;
    float pad;
};

// -----------------------------------------------------------------------------
// 1. Shaded / Wireframe 3D Mesh Pipeline
// -----------------------------------------------------------------------------

vertex MeshVertexOut meshVertexMain(MeshVertexIn in [[stage_in]],
                                    constant MeshFrameUniforms& frame [[buffer(1)]],
                                    constant MeshObjectUniforms& obj [[buffer(2)]]) {
    MeshVertexOut out;
    float4 worldPos = obj.model * float4(in.position, 1.0);
    out.worldPos = worldPos.xyz;

    float3x3 normalMat = float3x3(obj.normalCol0.xyz, obj.normalCol1.xyz, obj.normalCol2.xyz);
    float3 worldNormal = normalMat * in.normal;
    float normalLen = length(worldNormal);
    out.worldNormal = (normalLen > 1e-5) ? (worldNormal / normalLen) : float3(0.0, 1.0, 0.0);

    out.texCoord = in.texCoord;
    out.position = frame.viewProj * worldPos;
    return out;
}

fragment float4 meshFragmentMain(MeshVertexOut in [[stage_in]],
                                 bool isFrontFacing [[front_facing]],
                                 constant MeshFrameUniforms& frame [[buffer(1)]],
                                 constant MeshObjectUniforms& obj [[buffer(2)]],
                                 texture2d<float> albedoTex [[texture(0)]],
                                 sampler albedoSampler [[sampler(0)]]) {
    if (obj.flags.y > 0.5) {
        return float4(obj.wireframeColorAndPad.xyz, 1.0);
    }

    float3 baseAlbedo = obj.albedoAndShininess.xyz;
    if (obj.specularAndHasTex.w > 0.5) {
        float4 texSample = albedoTex.sample(albedoSampler, in.texCoord);
        float3 texRgb = (obj.emissionAndTexSrgb.w > 0.5)
                            ? pow(max(texSample.rgb, float3(0.0)), float3(2.2))
                            : texSample.rgb;
        baseAlbedo *= texRgb;
    }

    float nLen = length(in.worldNormal);
    float3 N = (nLen > 1e-5) ? (in.worldNormal / nLen) : float3(0.0, 1.0, 0.0);
    if (!isFrontFacing) {
        N = -N;
    }

    float3 toEye = frame.cameraPosAndIsOrtho.xyz - in.worldPos;
    float eyeLen = length(toEye);
    float3 orthoView = -frame.cameraForwardAndLightCount.xyz;
    float orthoLen = length(orthoView);
    float3 V = (frame.cameraPosAndIsOrtho.w > 0.5)
                   ? ((orthoLen > 1e-5) ? (orthoView / orthoLen) : float3(0.0, 0.0, 1.0))
                   : ((eyeLen > 1e-4) ? (toEye / eyeLen) : float3(0.0, 0.0, 1.0));

    // Hemisphere ambient + subtle camera headlight keeps geometry legible even with zero lights.
    int lightCount = clamp(int(frame.cameraForwardAndLightCount.w + 0.5), 0, 8);
    float hemi = 0.5 * N.y + 0.5;
    float3 ambient = baseAlbedo * mix(float3(0.08, 0.09, 0.11), float3(0.18, 0.20, 0.24), hemi);
    float headlightStrength = (lightCount > 0) ? 0.22 : 0.58;
    float3 lit = ambient + baseAlbedo * (headlightStrength * max(dot(N, V), 0.0));

    float specExp = clamp(obj.albedoAndShininess.w, 2.0, 256.0);
    float3 specularColor = obj.specularAndHasTex.xyz;
    for (int i = 0; i < lightCount; ++i) {
        float3 L;
        float atten = 1.0;
        if (frame.lightPosDirAndType[i].w < 0.5) {
            float3 toLight = frame.lightPosDirAndType[i].xyz - in.worldPos;
            float dist = length(toLight);
            L = toLight / max(dist, 1e-4);
            atten = 1.0 / (1.0 + 0.09 * dist + 0.032 * dist * dist);
        } else {
            float3 negDir = -frame.lightPosDirAndType[i].xyz;
            float dirLen = length(negDir);
            L = (dirLen > 1e-5) ? (negDir / dirLen) : float3(0.0, 1.0, 0.0);
        }

        float ndotl = max(dot(N, L), 0.0);
        if (ndotl > 0.0) {
            float3 hv = L + V;
            float hvLen = length(hv);
            float spec =
                (hvLen > 1e-5) ? (pow(max(dot(N, hv / hvLen), 0.0), specExp) * 0.25) : 0.0;
            lit += (baseAlbedo * ndotl + specularColor * spec) *
                   frame.lightColorIntensity[i].xyz * atten;
        }
    }

    lit += obj.emissionAndTexSrgb.xyz;

    if (obj.flags.x > 0.5) {
        float fresnel = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.5);
        float3 selTint = float3(1.0, 0.56, 0.14);
        lit = mix(lit, selTint, 0.16) + selTint * (0.55 * fresnel);
    }

    float3 color = clamp(lit, 0.0, 1.0);
    return float4(pow(color, float3(1.0 / 2.2)), 1.0);
}

// -----------------------------------------------------------------------------
// 2. Thin Line Pipeline (Grids, Light Gizmos, Render Camera Frustum)
// -----------------------------------------------------------------------------

vertex LineVertexOut lineVertexMain(LineVertexIn in [[stage_in]],
                                    constant LineUniforms& uniforms [[buffer(1)]]) {
    LineVertexOut out;
    out.position = uniforms.viewProj * float4(in.position, 1.0);
    out.color = in.color;
    return out;
}

fragment float4 lineFragmentMain(LineVertexOut in [[stage_in]]) {
    return float4(in.color, 1.0);
}

// -----------------------------------------------------------------------------
// 3. Thick Selection Cage Pipeline (Instanced Screen-Space Quad Expansion)
// Drawn as MTLPrimitiveTypeTriangleStrip with vertexCount = 4,
// instanceCount = lineVertexCount / 2 using direct vertex pulling.
// -----------------------------------------------------------------------------

vertex LineVertexOut thickLineVertexMain(uint vid [[vertex_id]],
                                         uint segId [[instance_id]],
                                         const device GpuLineVertex* verts [[buffer(0)]],
                                         constant ThickLineUniforms& uniforms [[buffer(1)]]) {
    LineVertexOut out;
    const uint baseIdx = segId * 2u;

    float4 p0 = uniforms.viewProj * float4(float3(verts[baseIdx].position), 1.0);
    float4 p1 = uniforms.viewProj * float4(float3(verts[baseIdx + 1u].position), 1.0);

    constexpr float kEps = 1e-4;
    if (p0.w <= kEps && p1.w <= kEps) {
        // Strictly behind near clip plane (z < 0 in Metal [0, 1] depth) + zero area.
        out.position = float4(0.0, 0.0, -1.0, 1.0);
        out.color = float3(0.0);
        return out;
    }

    float3 c0 = float3(verts[baseIdx].color);
    float3 c1 = float3(verts[baseIdx + 1u].color);
    if (p0.w <= kEps) {
        float t = (kEps - p0.w) / (p1.w - p0.w);
        p0 = mix(p0, p1, t);
        c0 = mix(c0, c1, t);
    } else if (p1.w <= kEps) {
        float t = (kEps - p1.w) / (p0.w - p1.w);
        p1 = mix(p1, p0, t);
        c1 = mix(c1, c0, t);
    }

    float2 ndc0 = p0.xy / p0.w;
    float2 ndc1 = p1.xy / p1.w;
    float2 screenDir = (ndc1 - ndc0) * uniforms.viewportSize;
    float segLen = length(screenDir);
    if (segLen < 1e-4) {
        out.position = float4(0.0, 0.0, -1.0, 1.0);
        out.color = float3(0.0);
        return out;
    }

    float2 perpPx = float2(-screenDir.y, screenDir.x) / segLen;
    float2 offsetNdc = (perpPx * uniforms.lineWidthPx) / uniforms.viewportSize;

    const bool isEnd = (vid >= 2u);
    const float side = ((vid & 1u) == 0u) ? 1.0 : -1.0;
    const float4 p = isEnd ? p1 : p0;
    out.position = float4(p.xy + (offsetNdc * side) * p.w, p.z, p.w);
    out.color = isEnd ? c1 : c0;
    return out;
}
