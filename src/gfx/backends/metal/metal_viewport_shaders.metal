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
    float4 wireframeColorAndPad; // xyz = wireframeColor, w = opacity [0, 1]
    float4 flags; // x = selected (0 or 1), y = wireframeOverlay (0 or 1), z = alphaMode (0/1/2),
                  // w = alphaCutoff [0, 1]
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
// Numeric Helpers
// -----------------------------------------------------------------------------

// Scale-safe vector normalization resilient to large non-uniform scales (> 1e5) where
// inverse-transpose normal matrices shrink normals below 1e-5, as well as extreme tiny scales
// that would overflow length(v) in float32 (C5-025).
inline float3 safeNormalize(float3 v, float3 fallback) {
    if (!all(isfinite(v))) {
        return fallback;
    }
    float3 absV = abs(v);
    float maxAbs = max(absV.x, max(absV.y, absV.z));
    if (!(maxAbs > 1e-30)) {
        return fallback;
    }
    float3 scaled = v / maxAbs;
    float len = length(scaled);
    if (!(len > 0.0) || !isfinite(len)) {
        return fallback;
    }
    return scaled / len;
}

inline float3 acesFilmic(float3 x) {
    float3 safe = min(max(x, float3(0.0)), float3(1e6));
    float3 num = safe * (2.51 * safe + 0.03);
    float3 den = safe * (2.43 * safe + 0.59) + 0.14;
    return clamp(num / den, float3(0.0), float3(1.0));
}

inline float3 linearToSrgb(float3 c) {
    float3 clamped = clamp(c, float3(0.0), float3(1.0));
    float3 lo = clamped * 12.92;
    float3 hi = 1.055 * pow(max(clamped, float3(0.0031308)), float3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(float3(0.0031308), clamped));
}

inline LineVertexOut culledLineVertex() {
    LineVertexOut out;
    // Strictly behind near clip plane (z < 0 in Metal [0, 1] depth) + zero area.
    out.position = float4(0.0, 0.0, -1.0, 1.0);
    out.color = float3(0.0);
    return out;
}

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
    out.worldNormal = safeNormalize(worldNormal, float3(0.0, 1.0, 0.0));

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

    // sRGB albedo textures are uploaded as MTLPixelFormatRGBA8Unorm_sRGB so Metal decodes them to
    // linear RGB during hardware filtering & mipmap generation, matching linear material albedo.
    // `obj.emissionAndTexSrgb.w` stays 0 for hardware-sRGB textures (software decode fallback).
    float3 baseAlbedo = obj.albedoAndShininess.xyz;
    float texAlpha = 1.0;
    if (obj.specularAndHasTex.w > 0.5) {
        float4 texSample = albedoTex.sample(albedoSampler, in.texCoord);
        float3 texRgb = (obj.emissionAndTexSrgb.w > 0.5)
                            ? pow(max(texSample.rgb, float3(0.0)), float3(2.2))
                            : texSample.rgb;
        baseAlbedo *= texRgb;
        texAlpha = texSample.a;
    }

    float effAlpha = clamp(obj.wireframeColorAndPad.w * texAlpha, 0.0, 1.0);
    if (obj.flags.z > 0.5 && obj.flags.z < 1.5 && effAlpha < obj.flags.w) {
        discard_fragment();
    }

    float3 N = safeNormalize(in.worldNormal, float3(0.0, 1.0, 0.0));
    if (!isFrontFacing) {
        N = -N;
    }

    float3 toEye = frame.cameraPosAndIsOrtho.xyz - in.worldPos;
    float eyeLen = length(toEye);
    float3 orthoView = -frame.cameraForwardAndLightCount.xyz;
    float3 V = (frame.cameraPosAndIsOrtho.w > 0.5)
                   ? safeNormalize(orthoView, float3(0.0, 0.0, 1.0))
                   : ((eyeLen > 1e-4 && isfinite(eyeLen)) ? (toEye / eyeLen)
                                                          : float3(0.0, 0.0, 1.0));

    // Hemisphere sky-tinted ambient + subtle camera headlight keeps geometry legible even with
    // zero lights, while matching the physical photometric scale (1/d^2, 1/pi, ACES) of Whitted
    // and Path Tracer renders.
    constexpr float kInvPi = 1.0 / 3.14159265358979323846;
    int lightCount = clamp(int(frame.cameraForwardAndLightCount.w + 0.5), 0, 8);
    float hemi = 0.5 * N.y + 0.5;
    float3 ambient = baseAlbedo * mix(float3(0.08, 0.10, 0.13), float3(0.16, 0.21, 0.30), hemi);
    float headlightStrength = (lightCount > 0) ? 0.12 : 0.45;
    float3 lit = ambient + baseAlbedo * (headlightStrength * max(dot(N, V), 0.0));

    float specExp = clamp(obj.albedoAndShininess.w, 2.0, 256.0);
    float specNorm = (specExp + 8.0) * (kInvPi * 0.125);
    float3 specularColor = obj.specularAndHasTex.xyz;
    for (int i = 0; i < lightCount; ++i) {
        float3 L;
        float atten = 1.0;
        if (frame.lightPosDirAndType[i].w < 0.5) {
            float3 toLight = frame.lightPosDirAndType[i].xyz - in.worldPos;
            float distSq = dot(toLight, toLight);
            if (!(distSq > 1e-10) || !isfinite(distSq)) {
                continue;
            }
            float dist = sqrt(distSq);
            L = toLight / dist;
            // Physical inverse-square attenuation matching Whitted & Path Tracer.
            atten = 1.0 / max(distSq, 1e-4);
        } else {
            L = safeNormalize(-frame.lightPosDirAndType[i].xyz, float3(0.0, 1.0, 0.0));
        }

        float ndotl = max(dot(N, L), 0.0);
        if (ndotl > 0.0) {
            float3 irradiance = frame.lightColorIntensity[i].xyz * (atten * ndotl);
            float3 diffuse = baseAlbedo * kInvPi;
            float3 specular = float3(0.0);
            float3 hv = L + V;
            float hvLen = length(hv);
            if (hvLen > 1e-5 && isfinite(hvLen)) {
                float3 H = hv / hvLen;
                float ndoth = max(dot(N, H), 0.0);
                if (ndoth > 0.0) {
                    float vDotH = clamp(dot(V, H), 0.0, 1.0);
                    float omv = 1.0 - vDotH;
                    float omv2 = omv * omv;
                    float omv5 = omv2 * omv2 * omv;
                    float3 f0 = 0.04 * specularColor;
                    float3 fresnel = f0 + (float3(1.0) - f0) * omv5;
                    specular = fresnel * (specNorm * pow(ndoth, specExp));
                }
            }
            lit += (diffuse + specular) * irradiance;
        }
    }

    lit += obj.emissionAndTexSrgb.xyz;

    float3 displayLinear = acesFilmic(lit);
    if (obj.flags.x > 0.5) {
        float fresnel = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.5);
        float3 selTint = float3(1.0, 0.56, 0.14);
        displayLinear = mix(displayLinear, selTint, 0.16) + selTint * (0.55 * fresnel);
    }

    float outAlpha = (obj.flags.z >= 1.5) ? effAlpha : 1.0;
    return float4(linearToSrgb(displayLinear), outAlpha);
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
    const uint baseIdx = segId * 2u;

    if (!(uniforms.viewportSize.x > 0.0) || !(uniforms.viewportSize.y > 0.0) ||
        !all(isfinite(uniforms.viewportSize)) || !isfinite(uniforms.lineWidthPx)) {
        return culledLineVertex();
    }

    float4 p0 = uniforms.viewProj * float4(float3(verts[baseIdx].position), 1.0);
    float4 p1 = uniforms.viewProj * float4(float3(verts[baseIdx + 1u].position), 1.0);
    if (!all(isfinite(p0)) || !all(isfinite(p1))) {
        return culledLineVertex();
    }

    constexpr float kEps = 1e-4;
    constexpr float kMinDenom = 1e-7;
    if (p0.w <= kEps && p1.w <= kEps) {
        return culledLineVertex();
    }

    float3 c0 = float3(verts[baseIdx].color);
    float3 c1 = float3(verts[baseIdx + 1u].color);
    if (p0.w <= kEps) {
        float denom = p1.w - p0.w;
        if (!(denom > kMinDenom) || !isfinite(denom)) {
            return culledLineVertex();
        }
        float t = clamp((kEps - p0.w) / denom, 0.0, 1.0);
        if (!isfinite(t)) {
            return culledLineVertex();
        }
        // Blend via (1 - t) * p0 + t * p1 to avoid float32 (p1 - p0) overflow at extreme ±w.
        p0 = (1.0 - t) * p0 + t * p1;
        p0.w = max(p0.w, kEps);
        c0 = (1.0 - t) * c0 + t * c1;
    } else if (p1.w <= kEps) {
        float denom = p0.w - p1.w;
        if (!(denom > kMinDenom) || !isfinite(denom)) {
            return culledLineVertex();
        }
        float t = clamp((kEps - p1.w) / denom, 0.0, 1.0);
        if (!isfinite(t)) {
            return culledLineVertex();
        }
        p1 = (1.0 - t) * p1 + t * p0;
        p1.w = max(p1.w, kEps);
        c1 = (1.0 - t) * c1 + t * c0;
    }

    if (!all(isfinite(p0)) || !all(isfinite(p1)) || !(p0.w > 0.0) || !(p1.w > 0.0)) {
        return culledLineVertex();
    }

    float2 ndc0 = p0.xy / p0.w;
    float2 ndc1 = p1.xy / p1.w;
    if (!all(isfinite(ndc0)) || !all(isfinite(ndc1))) {
        return culledLineVertex();
    }

    float2 screenDir = (ndc1 - ndc0) * uniforms.viewportSize;
    if (!all(isfinite(screenDir))) {
        return culledLineVertex();
    }
    float maxDir = max(abs(screenDir.x), abs(screenDir.y));
    if (!(maxDir > 1e-4) || !isfinite(maxDir)) {
        return culledLineVertex();
    }
    float2 scaledDir = screenDir / maxDir;
    float scaledLen = length(scaledDir);
    if (!(scaledLen > 0.0) || !isfinite(scaledLen)) {
        return culledLineVertex();
    }

    float2 perpPx = float2(-scaledDir.y, scaledDir.x) / scaledLen;
    float2 offsetNdc = (perpPx * uniforms.lineWidthPx) / uniforms.viewportSize;
    if (!all(isfinite(offsetNdc))) {
        return culledLineVertex();
    }

    const bool isEnd = (vid >= 2u);
    const float side = ((vid & 1u) == 0u) ? 1.0 : -1.0;
    const float4 p = isEnd ? p1 : p0;
    float4 outPos = float4(p.xy + (offsetNdc * side) * p.w, p.z, p.w);
    if (!all(isfinite(outPos))) {
        return culledLineVertex();
    }

    LineVertexOut out;
    out.position = outPos;
    out.color = isEnd ? c1 : c0;
    return out;
}
