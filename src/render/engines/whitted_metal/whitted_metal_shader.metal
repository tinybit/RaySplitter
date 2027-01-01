#include <metal_stdlib>
using namespace metal;

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
#include <metal_raytracing>
using namespace metal::raytracing;
#define RS_HWRT_PARAMS , instance_acceleration_structure hwTlas, const device uint* hwInstanceToObj
#define RS_HWRT_ARGS , hwTlas, hwInstanceToObj
#else
#define RS_HWRT_PARAMS
#define RS_HWRT_ARGS
#endif

// -----------------------------------------------------------------------------
// Shared Host <-> GPU Packed Structures (strictly 16-byte aligned float4/uint)
// -----------------------------------------------------------------------------

struct GpuObject {
    float4 invRow0;       // xyz = invLinear row 0, w = invTranslation.x
    float4 invRow1;       // xyz = invLinear row 1, w = invTranslation.y
    float4 invRow2;       // xyz = invLinear row 2, w = invTranslation.z
    float4 normRow0;      // xyz = normalMatrix row 0
    float4 normRow1;      // xyz = normalMatrix row 1
    float4 normRow2;      // xyz = normalMatrix row 2
    float4 modelRow0;     // xyz = modelMatrix row 0 (for local->world tangent transform)
    float4 modelRow1;     // xyz = modelMatrix row 1
    float4 modelRow2;     // xyz = modelMatrix row 2
    float4 aabbMin;       // xyz = world AABB min
    float4 aabbMax;       // xyz = world AABB max
    float4 albedoRefl;    // rgb = albedo, w = reflectivity
    float4 specShininess; // rgb = specular, w = shininess
    float4 emissionTrans; // rgb = emission, w = transmission
    float4 matParams;     // x = metallic, y = ior, z = roughness, w = normalStrength
    int4 meshAndTex0;     // x = meshIndex, y = albedoTex, z = normalTex, w = mrTex
    int4 primAndTex1;     // x = emissiveTex, y = primitiveType, z = 0, w = 0
};
static_assert(sizeof(GpuObject) == 272, "GpuObject must match C++ layout (272 bytes)");

struct GpuLight {
    float4 posOrDir;          // xyz = pos (Point/Area) or dirToLight (Dir), w = type (0/1/2)
    float4 radiance;          // rgb = max(color, 0) * intensity, w = doubleSided ? 1.0 : 0.0
    float4 emitNormalAndArea; // xyz = normalized emitNormal (Area), w = safeArea
    float4 axisUAndWidth;     // xyz = axisU (Area), w = width (Area) or radius (Point)
    float4 axisVAndHeight;    // xyz = axisV (Area), w = height (Area) or angularRadiusRad (Dir)
};
static_assert(sizeof(GpuLight) == 80, "GpuLight must match C++ layout (80 bytes)");

struct GpuBvhNode {
    float4 boundsMinAndChild; // xyz = boundsMin, w = as_type<float>(firstOrRightChild)
    float4 boundsMaxAndCount; // xyz = boundsMax, w = as_type<float>(primitiveCount)
};
static_assert(sizeof(GpuBvhNode) == 32, "GpuBvhNode must match C++ layout (32 bytes)");

struct GpuMeshDesc {
    uint vertexOffset;
    uint indexOffset;
    uint triangleCount;
    uint blasNodeOffset;
    uint blasNodeCount;
    uint blasPrimOffset;
    uint flags; // bit 0 = hasTexCoords, bit 1 = hasTangents
    uint pad;
};
static_assert(sizeof(GpuMeshDesc) == 32, "GpuMeshDesc must match C++ layout (32 bytes)");

struct GpuMeshVertex {
    float4 posAndU;  // xyz = position, w = texCoord.x
    float4 normAndV; // xyz = normal, w = texCoord.y
    float4 tangent;  // xyz = tangent, w = handedness
};
static_assert(sizeof(GpuMeshVertex) == 48, "GpuMeshVertex must match C++ layout (48 bytes)");

struct GpuTextureDesc {
    uint width;
    uint height;
    uint pixelOffset; // Offset into texLdrPixels (uint) or texHdrPixels (float4)
    uint format;      // 0 = Srgb RGBA8, 1 = Linear RGBA8, 2 = HdrFloat float4
};
static_assert(sizeof(GpuTextureDesc) == 16, "GpuTextureDesc must match C++ layout (16 bytes)");

struct GpuRenderParams {
    uint width;
    uint height;
    uint stripY;
    uint stripHeight;

    uint spp;
    uint maxDepth;
    uint samplePattern; // 0=R2, 1=Stratified, 2=UniformGrid, 3=Random
    uint filterType;    // 0=Mitchell, 1=BlackmanHarris, 2=Gaussian, 3=Tent, 4=Box

    float filterRadius;
    uint adaptiveActive;
    uint minAdaptiveSamples;
    float adaptiveThreshold;

    uint showSampleHeatmap;
    uint dofActive;
    float aperture;
    float focusDistance;

    uint isPerspective;
    uint gridDim;
    uint useSkyGradient;
    uint enableShadows;

    uint enableReflections;
    uint enableRefractions;
    uint enableFog;
    uint acesToneMap;

    float fogDensity;
    float ambientStrength;
    float exposure;
    uint objectCount;

    uint lightCount;
    uint useBvh;
    uint hasTransmissiveObjects;
    uint directResolve; // 1 = resolve directly in trace pass; 0 = preview + final filter pass

    int environmentTexIndex; // Index into texDescs (-1 = procedural sky / background)
    float environmentIntensity;
    float environmentRotationDeg;
    uint meshCount;

    uint textureCount;
    float orthoNear;
    uint gridDimY;
    uint bvhNodeCount;

    uint enableSoftShadows;
    uint enableGlossyReflRefr;
    uint enableAmbientOcclusion;
    uint aoSamples;

    float aoRadius;
    float aoStrength;
    uint enableVolumetricFog;
    uint fogSteps;

    float fogAnisotropy;
    float fogScatterStrength;
    uint useHwRt;
    uint hwInstanceCount;

    float4 backgroundColor;
    float4 fogColor;
    float4 camOrigin;
    float4 camForward;
    float4 camRight;
    float4 camUp;
    float4 camTopLeft;
    float4 camStepU;
    float4 camStepV;
};
static_assert(sizeof(GpuRenderParams) == 352, "GpuRenderParams must match C++ layout (352 bytes)");

struct GpuCounters {
    atomic_uint stripRaysLo;
    atomic_uint stripRaysHi;
    atomic_uint stripSamplesLo;
    atomic_uint stripSamplesHi;
};
static_assert(sizeof(GpuCounters) == 16, "GpuCounters must match C++ layout (16 bytes)");

struct MeshBuffers {
    const device GpuMeshDesc* descs;
    const device GpuMeshVertex* vertices;
    const device uint* indices;
    const device GpuBvhNode* blasNodes;
    const device uint* blasPrims;
};

struct TextureBuffers {
    const device GpuTextureDesc* descs;
    const device uint* ldrPixels;
    const device float4* hdrPixels;
};

// -----------------------------------------------------------------------------
// Constants & Primitive IDs (matching rs::scene::PrimitiveType)
// -----------------------------------------------------------------------------

constant uint kPrimSphere = 0u;
constant uint kPrimBox = 1u;
constant uint kPrimCylinder = 2u;
constant uint kPrimCone = 3u;
constant uint kPrimPlane = 4u;
constant uint kPrimMesh = 5u;

constant uint kMeshFlagHasTexCoords = 1u;
constant uint kMeshFlagHasTangents = 2u;

constant uint kTexFormatSrgb = 0u;
constant uint kTexFormatLinear = 1u;
constant uint kTexFormatHdrFloat = 2u;

constant uint kPatternR2 = 0u;
constant uint kPatternStratified = 1u;
constant uint kPatternUniformGrid = 2u;
constant uint kPatternRandom = 3u;

constant uint kFilterMitchell = 0u;
constant uint kFilterBlackmanHarris = 1u;
constant uint kFilterGaussian = 2u;
constant uint kFilterTent = 3u;
constant uint kFilterBox = 4u;

constant float kMaxRayT = 1e30f; // Finite ray-bound sentinel (safe under all FP modes)
constant float kBaseRayBias = 1e-4f;
constant float kMinDirSqEps = 1e-30f;
constant float kZeroNormalSqEps = 1e-30f;
constant float kSlabExitPadEps = 4.8e-7f;
constant float kMinAbsDet = 1e-30f;
constant float kBaryEps = 1e-6f;
constant float kMaxSampleRadiance = 1e6f;
constant float kMinThroughput = 1e-3f;
constant int kMaxGlassShadowInterfaces = 4;
constant uint kLensSeedOffset = 9973u;
constant float kPi = 3.14159265358979323846f;
constant float kTwoPi = 6.28318530717958647692f;
constant float kInvTwoPi = 1.0f / 6.28318530717958647692f;
constant float kInvPi = 1.0f / 3.14159265358979323846f;

// -----------------------------------------------------------------------------
// Scale-Safe Vector Helpers
// -----------------------------------------------------------------------------

static inline float maxAbsComponent(float3 v) {
    return max(abs(v.x), max(abs(v.y), abs(v.z)));
}

static inline float3 safeNormalize(float3 v, float3 fallback) {
    if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z)) {
        return fallback;
    }
    float lenSq = dot(v, v);
    if (lenSq > kZeroNormalSqEps && isfinite(lenSq)) {
        return v * rsqrt(lenSq);
    }
    // Scale-invariant fallback for tiny (< 1e-15) or huge (> 1e19) vectors.
    float maxC = maxAbsComponent(v);
    if (maxC > 0.0f && isfinite(maxC)) {
        float3 scaled = v / maxC;
        float sLenSq = dot(scaled, scaled);
        if (sLenSq > 0.0f && isfinite(sLenSq)) {
            return scaled * rsqrt(sLenSq);
        }
    }
    return fallback;
}

static inline float3 safeNormalizeCross(float3 a, float3 b, float3 fallback) {
    float3 c = cross(a, b);
    float lenSq = dot(c, c);
    if (lenSq > kZeroNormalSqEps && isfinite(lenSq)) {
        return c * rsqrt(lenSq);
    }
    float sa = maxAbsComponent(a);
    float sb = maxAbsComponent(b);
    if (sa > 0.0f && sb > 0.0f && isfinite(sa) && isfinite(sb)) {
        return safeNormalize(cross(a / sa, b / sb), fallback);
    }
    return fallback;
}

static inline float3 makeFallbackTangent(float3 n) {
    float3 ref = (abs(n.y) < 0.999f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    return safeNormalize(cross(ref, n), float3(1.0f, 0.0f, 0.0f));
}

// -----------------------------------------------------------------------------
// Deterministic Hash, R2/R4 Quasi-Random, Progressive Stratified/Grid, DoF Disk
// -----------------------------------------------------------------------------

static inline uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float uintToUnitFloat(uint h) {
    return float(h >> 8u) * (1.0f / 16777216.0f);
}

static inline float2 r2Subpixel(uint index, float2 pixelShift) {
    // Plastic constant g = 1.32471795724474602596, a1 = 1/g, a2 = 1/g^2.
    const float kAlpha1 = 0.7548776662466927f;
    const float kAlpha2 = 0.5698402909980532f;
    float idx = float(index + 1u);
    float u = fract(pixelShift.x + idx * kAlpha1);
    float v = fract(pixelShift.y + idx * kAlpha2);
    return float2(u, v);
}

static inline float2 sampleLens2D(uint sampleIdx, float2 lensShift) {
    // Independent R4 generalized golden-ratio dimensions (phi_4^5 = phi_4 + 1,
    // a3 = 1/phi_4^3, a4 = 1/phi_4^4), algebraically independent of 2D R2 subpixel lattice.
    const float kR4Alpha3 = 0.6287067210378087f;
    const float kR4Alpha4 = 0.5385972572236101f;
    float idx = float(sampleIdx + 1u);
    return float2(fract(lensShift.x + idx * kR4Alpha3), fract(lensShift.y + idx * kR4Alpha4));
}

static inline float2 generatePixelSample(uint pattern, uint sampleIdx, uint gridDimX, uint gridDimY,
                                         float2 cpShift, uint2 gridShift, uint pixelHash,
                                         const device uint* progressiveCells) {
    if (pattern == kPatternR2) {
        return r2Subpixel(sampleIdx, cpShift);
    }
    if (pattern == kPatternStratified) {
        uint totalCells = max(1u, gridDimX * gridDimY);
        uint baseCell = progressiveCells[sampleIdx % totalCells];
        uint gx = ((baseCell % gridDimX) + gridShift.x) % gridDimX;
        uint gy = ((baseCell / gridDimX) + gridShift.y) % gridDimY;
        uint h0 = pcgHash(pixelHash ^ (sampleIdx * 0x9E3779B9u + 0xA511E9B3u));
        uint h1 = pcgHash(h0 ^ 0x63D83595u);
        return float2((float(gx) + uintToUnitFloat(h0)) / float(gridDimX),
                      (float(gy) + uintToUnitFloat(h1)) / float(gridDimY));
    }
    if (pattern == kPatternUniformGrid) {
        uint totalCells = max(1u, gridDimX * gridDimY);
        uint baseCell = progressiveCells[sampleIdx % totalCells];
        uint gx = ((baseCell % gridDimX) + gridShift.x) % gridDimX;
        uint gy = ((baseCell / gridDimX) + gridShift.y) % gridDimY;
        return float2((float(gx) + 0.5f) / float(gridDimX),
                      (float(gy) + 0.5f) / float(gridDimY));
    }
    // Random
    uint h0 = pcgHash(pixelHash ^ (sampleIdx * 0x85EBCA6Bu + 0xC2B2AE35u));
    uint h1 = pcgHash(h0 ^ 0x27D4EB2Fu);
    return float2(uintToUnitFloat(h0), uintToUnitFloat(h1));
}

static inline float2 sampleConcentricDisk(float2 u) {
    float2 offset = 2.0f * u - float2(1.0f);
    if (offset.x == 0.0f && offset.y == 0.0f) {
        return float2(0.0f);
    }
    float r;
    float theta;
    if (abs(offset.x) > abs(offset.y)) {
        r = offset.x;
        theta = (kPi * 0.25f) * (offset.y / offset.x);
    } else {
        r = offset.y;
        theta = (kPi * 0.5f) - (kPi * 0.25f) * (offset.x / offset.y);
    }
    return r * float2(cos(theta), sin(theta));
}

// -----------------------------------------------------------------------------
// Distributed Ray Tracing (Cook-Porter-Carpenter 1984) PRNG, Basis & Helpers
// -----------------------------------------------------------------------------

struct DistRng {
    uint state;
};

static inline uint distPcgHash(uint v) {
    v = v * 747796405u + 2891336453u;
    uint word = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline DistRng makeDistRng(uint px, uint py, uint sampleIdx) {
    uint s = distPcgHash(px ^ distPcgHash(py + 0x9E3779B9u) ^
                         distPcgHash(sampleIdx * 0x27D4EB2Du + 0x85EBCA6Bu));
    return DistRng{(s == 0u) ? 1u : s};
}

static inline uint distNextU32(thread DistRng& rng) {
    rng.state = rng.state * 747796405u + 2891336453u;
    uint word = ((rng.state >> ((rng.state >> 28u) + 4u)) ^ rng.state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float distNextFloat(thread DistRng& rng) {
    return float(distNextU32(rng) >> 8u) * (1.0f / 16777216.0f);
}

static inline void buildOrthonormalBasis(float3 n, thread float3& t, thread float3& b) {
    float3 up = (abs(n.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    t = safeNormalize(cross(up, n), float3(1.0f, 0.0f, 0.0f));
    b = cross(n, t);
}

static inline float3 perturbDirectionGlossy(float3 baseDir, float3 geomN, float roughness,
                                            bool preferPositiveSide, thread DistRng& rng) {
    if (!isfinite(roughness) || roughness <= 0.01f) {
        return baseDir;
    }
    float alpha = clamp(roughness * roughness, 0.0f, 1.0f);
    float nExp = clamp(2.0f / max(alpha * alpha, 1e-4f) - 2.0f, 2.0f, 4096.0f);
    float u1 = max(distNextFloat(rng), 1e-6f);
    float u2 = distNextFloat(rng);
    float cosTheta = pow(u1, 1.0f / (nExp + 1.0f));
    float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
    float phi = kTwoPi * u2;

    float3 lu, lv;
    buildOrthonormalBasis(baseDir, lu, lv);
    float3 tang = lu * (sinTheta * cos(phi)) + lv * (sinTheta * sin(phi));
    float3 dir = safeNormalize(baseDir * cosTheta + tang, baseDir);

    if (preferPositiveSide) {
        if (dot(dir, geomN) <= 1e-4f) {
            dir = safeNormalize(baseDir * cosTheta - tang, baseDir);
            if (dot(dir, geomN) <= 1e-4f) {
                return baseDir;
            }
        }
    } else {
        float baseSide = dot(baseDir, geomN);
        if (dot(dir, geomN) * baseSide <= 0.0f) {
            dir = safeNormalize(baseDir * cosTheta - tang, baseDir);
            if (dot(dir, geomN) * baseSide <= 0.0f) {
                return baseDir;
            }
        }
    }
    return dir;
}

static inline float hgPhase(float cosTheta, float g) {
    float gClamped = clamp(g, -0.9f, 0.9f);
    float g2 = gClamped * gClamped;
    float denom = max(1.0f + g2 - 2.0f * gClamped * clamp(cosTheta, -1.0f, 1.0f), 1e-4f);
    return (1.0f - g2) / (4.0f * kPi * denom * sqrt(denom));
}

// -----------------------------------------------------------------------------
// Ray + AABB Slab Helper
// -----------------------------------------------------------------------------

struct Ray {
    float3 origin;
    float3 dir;
};

struct RaySlabData {
    float3 origin;
    float3 invDir;
    uint zeroAxisMask;
};

static inline RaySlabData makeRaySlabData(Ray ray) {
    RaySlabData s;
    s.origin = ray.origin;
    s.zeroAxisMask = 0u;

    if (!isfinite(ray.origin.x) || !isfinite(ray.origin.y) || !isfinite(ray.origin.z) ||
        !isfinite(ray.dir.x) || !isfinite(ray.dir.y) || !isfinite(ray.dir.z)) {
        s.invDir = float3(0.0f);
        s.zeroAxisMask = 0x80u;
        return s;
    }

    if (abs(ray.dir.x) < 1e-15f) {
        s.zeroAxisMask |= 1u;
        s.invDir.x = 0.0f;
    } else {
        float inv = 1.0f / ray.dir.x;
        if (!isfinite(inv)) {
            s.zeroAxisMask |= 1u;
            s.invDir.x = 0.0f;
        } else {
            s.invDir.x = inv;
        }
    }

    if (abs(ray.dir.y) < 1e-15f) {
        s.zeroAxisMask |= 2u;
        s.invDir.y = 0.0f;
    } else {
        float inv = 1.0f / ray.dir.y;
        if (!isfinite(inv)) {
            s.zeroAxisMask |= 2u;
            s.invDir.y = 0.0f;
        } else {
            s.invDir.y = inv;
        }
    }

    if (abs(ray.dir.z) < 1e-15f) {
        s.zeroAxisMask |= 4u;
        s.invDir.z = 0.0f;
    } else {
        float inv = 1.0f / ray.dir.z;
        if (!isfinite(inv)) {
            s.zeroAxisMask |= 4u;
            s.invDir.z = 0.0f;
        } else {
            s.invDir.z = inv;
        }
    }
    return s;
}

static inline bool intersectAabb(RaySlabData slab, float3 bMin, float3 bMax, float tMin,
                                 float tMax, thread float& outTNear) {
    if ((slab.zeroAxisMask & 0x80u) != 0u || !isfinite(tMin) || isnan(tMax) || tMin > tMax) {
        return false;
    }

    if (slab.zeroAxisMask == 0u) {
        float3 t0 = (bMin - slab.origin) * slab.invDir;
        float3 t1 = (bMax - slab.origin) * slab.invDir;
        float3 tSmall = min(t0, t1);
        float3 tBig = max(t0, t1);
        float tEnter = max(tMin, max(tSmall.x, max(tSmall.y, tSmall.z)));
        float tExit = min(tMax, min(tBig.x, min(tBig.y, tBig.z)));
        float paddedExit = tExit + abs(tExit) * kSlabExitPadEps;
        if (isfinite(tEnter) && tEnter <= paddedExit) {
            outTNear = tEnter;
            return true;
        }
        return false;
    }

    float tEnter = tMin;
    float tExit = tMax;
    for (int axis = 0; axis < 3; ++axis) {
        if ((slab.zeroAxisMask & (1u << axis)) != 0u) {
            if (slab.origin[axis] < bMin[axis] || slab.origin[axis] > bMax[axis]) {
                return false;
            }
            continue;
        }
        float t0 = (bMin[axis] - slab.origin[axis]) * slab.invDir[axis];
        float t1 = (bMax[axis] - slab.origin[axis]) * slab.invDir[axis];
        tEnter = max(tEnter, min(t0, t1));
        tExit = min(tExit, max(t0, t1));
        float paddedExit = tExit + abs(tExit) * kSlabExitPadEps;
        if (!isfinite(tEnter) || !(tEnter <= paddedExit)) {
            return false;
        }
    }
    float finalPaddedExit = tExit + abs(tExit) * kSlabExitPadEps;
    if (isfinite(tEnter) && tEnter <= finalPaddedExit) {
        outTNear = tEnter;
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Canonical Unit Primitive Intersectors (Exact Scale-Invariant Unnormalized Ray)
// -----------------------------------------------------------------------------

static inline bool intersectUnitSphere(Ray ray, float tMin, float tMax, thread float& outT,
                                       thread float3& outNormal, thread bool& outFrontFace) {
    const float kR2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isfinite(dirLenSq)) {
        return false;
    }
    float invA = 1.0f / dirLenSq;
    float tc = -dot(ray.origin, ray.dir) * invA;
    float3 closest = ray.origin + ray.dir * tc;
    float q = kR2 - dot(closest, closest);
    if (!(q >= 0.0f)) {
        return false;
    }
    float dt = sqrt(q * invA);
    float signedDt = -dt;
    float t = tc - dt;
    if (!isfinite(t) || t < tMin || t > tMax) {
        signedDt = dt;
        t = tc + dt;
        if (!isfinite(t) || t < tMin || t > tMax) {
            return false;
        }
    }
    // Reconstruct hit point relative to `closest` for full FP32 normal precision at far origins.
    float3 outward = safeNormalize(closest + signedDt * ray.dir, float3(0.0f, 1.0f, 0.0f));
    outFrontFace = dot(ray.dir, outward) < 0.0f;
    outNormal = outFrontFace ? outward : -outward;
    outT = t;
    return true;
}

static inline bool intersectUnitSphereShadow(Ray ray, float tMin, float tMax, thread float& outT,
                                             thread bool& outFrontFace) {
    const float kR2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isfinite(dirLenSq)) {
        return false;
    }
    float invA = 1.0f / dirLenSq;
    float tc = -dot(ray.origin, ray.dir) * invA;
    float3 closest = ray.origin + ray.dir * tc;
    float q = kR2 - dot(closest, closest);
    if (!(q >= 0.0f)) {
        return false;
    }
    float dt = sqrt(q * invA);
    float t0 = tc - dt;
    if (isfinite(t0) && t0 >= tMin && t0 <= tMax) {
        outT = t0;
        outFrontFace = (dt > 0.0f);
        return true;
    }
    float t1 = tc + dt;
    if (isfinite(t1) && t1 >= tMin && t1 <= tMax) {
        outT = t1;
        outFrontFace = false;
        return true;
    }
    return false;
}

static inline bool intersectUnitBox(Ray ray, float tMin, float tMax, thread float& outT,
                                    thread float3& outNormal, thread bool& outFrontFace) {
    float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !isfinite(dirScale)) {
        return false;
    }
    float parallelTol = 1e-12f * dirScale;

    // Unbounded slab interval so interior rays never fabricate phantom hits at t == tMax.
    float tEnter = -1e30f;
    float tExit = 1e30f;
    int enterAxis = -1;
    int exitAxis = -1;
    float enterSign = 0.0f;
    float exitSign = 0.0f;

    for (int axis = 0; axis < 3; ++axis) {
        float o = ray.origin[axis];
        float d = ray.dir[axis];
        if (abs(d) < parallelTol) {
            if (o < -0.5f || o > 0.5f) {
                return false;
            }
            continue;
        }
        float invD = 1.0f / d;
        float t0 = (-0.5f - o) * invD;
        float t1 = (0.5f - o) * invD;
        float nearFaceSign = -1.0f;
        if (t0 > t1) {
            float tmp = t0;
            t0 = t1;
            t1 = tmp;
            nearFaceSign = 1.0f;
        }
        if (enterAxis < 0 || t0 > tEnter) {
            tEnter = t0;
            enterAxis = axis;
            enterSign = nearFaceSign;
        }
        if (exitAxis < 0 || t1 < tExit) {
            tExit = t1;
            exitAxis = axis;
            exitSign = -nearFaceSign;
        }
        if (tEnter > tExit) {
            return false;
        }
    }

    if (enterAxis < 0 || exitAxis < 0 || tExit < tMin || tEnter > tMax) {
        return false;
    }

    float hitT = 0.0f;
    float3 outward = float3(0.0f);
    if (isfinite(tEnter) && tEnter >= tMin && tEnter <= tMax) {
        hitT = tEnter;
        outward[enterAxis] = enterSign;
    } else if (isfinite(tExit) && tExit >= tMin && tExit <= tMax) {
        hitT = tExit;
        outward[exitAxis] = exitSign;
    } else {
        return false;
    }

    outFrontFace = dot(ray.dir, outward) < 0.0f;
    outNormal = outFrontFace ? outward : -outward;
    outT = hitT;
    return true;
}

static inline bool intersectUnitBoxShadow(Ray ray, float tMin, float tMax, thread float& outT,
                                          thread bool& outFrontFace) {
    float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !isfinite(dirScale)) {
        return false;
    }
    float parallelTol = 1e-12f * dirScale;

    float tEnter = -1e30f;
    float tExit = 1e30f;
    bool hasSlab = false;

    for (int axis = 0; axis < 3; ++axis) {
        float o = ray.origin[axis];
        float d = ray.dir[axis];
        if (abs(d) < parallelTol) {
            if (o < -0.5f || o > 0.5f) {
                return false;
            }
            continue;
        }
        float invD = 1.0f / d;
        float t0 = (-0.5f - o) * invD;
        float t1 = (0.5f - o) * invD;
        if (t0 > t1) {
            float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        if (!hasSlab) {
            tEnter = t0;
            tExit = t1;
            hasSlab = true;
        } else {
            tEnter = max(tEnter, t0);
            tExit = min(tExit, t1);
        }
        if (tEnter > tExit) {
            return false;
        }
    }

    if (!hasSlab) {
        return false;
    }
    if (isfinite(tEnter) && tEnter >= tMin && tEnter <= tMax) {
        outT = tEnter;
        outFrontFace = true;
        return true;
    }
    if (isfinite(tExit) && tExit >= tMin && tExit <= tMax) {
        outT = tExit;
        outFrontFace = false;
        return true;
    }
    return false;
}

static inline bool intersectUnitCylinder(Ray ray, float tMin, float tMax, thread float& outT,
                                         thread float3& outNormal, thread bool& outFrontFace) {
    const float kR2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isfinite(dirLenSq)) {
        return false;
    }
    float dirScale = maxAbsComponent(ray.dir);

    float bestT = tMax;
    bool hit = false;
    float3 bestOutward = float3(0.0f, 1.0f, 0.0f);

    // Side wall via 2D XZ closest-approach (cancellation-free at far ray origins).
    float a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z;
    if (a > 1e-24f * dirLenSq) {
        float invA = 1.0f / a;
        float tc = -(ray.origin.x * ray.dir.x + ray.origin.z * ray.dir.z) * invA;
        float cx = ray.origin.x + ray.dir.x * tc;
        float cz = ray.origin.z + ray.dir.z * tc;
        float q = kR2 - (cx * cx + cz * cz);
        if (q >= 0.0f) {
            float dt = sqrt(q * invA);
            float signedDts[2] = {-dt, dt};
            for (int i = 0; i < 2; ++i) {
                float signedDt = signedDts[i];
                float t = tc + signedDt;
                if (isfinite(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
                    float y = ray.origin.y + ray.dir.y * t;
                    if (y >= -0.5f && y <= 0.5f) {
                        bestT = t;
                        hit = true;
                        float px = cx + signedDt * ray.dir.x;
                        float pz = cz + signedDt * ray.dir.z;
                        bestOutward = safeNormalize(float3(px, 0.0f, pz), float3(1.0f, 0.0f, 0.0f));
                    }
                }
            }
        }
    }

    // Top (+0.5) and bottom (-0.5) disk caps (exact radius^2 <= 0.25f, no overhang).
    if (abs(ray.dir.y) > 1e-12f * dirScale) {
        float invDy = 1.0f / ray.dir.y;
        float capYs[2] = {-0.5f, 0.5f};
        for (int i = 0; i < 2; ++i) {
            float capY = capYs[i];
            float t = (capY - ray.origin.y) * invDy;
            if (isfinite(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
                float x = ray.origin.x + ray.dir.x * t;
                float z = ray.origin.z + ray.dir.z * t;
                if (x * x + z * z <= kR2) {
                    bestT = t;
                    hit = true;
                    bestOutward = float3(0.0f, capY > 0.0f ? 1.0f : -1.0f, 0.0f);
                }
            }
        }
    }

    if (!hit) {
        return false;
    }
    outFrontFace = dot(ray.dir, bestOutward) < 0.0f;
    outNormal = outFrontFace ? bestOutward : -bestOutward;
    outT = bestT;
    return true;
}

static inline bool intersectUnitCylinderShadow(Ray ray, float tMin, float tMax, thread float& outT,
                                               thread bool& outFrontFace) {
    const float kR2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isfinite(dirLenSq)) {
        return false;
    }
    float dirScale = maxAbsComponent(ray.dir);

    float bestT = tMax;
    bool hit = false;
    bool bestFront = true;

    float a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z;
    if (a > 1e-24f * dirLenSq) {
        float invA = 1.0f / a;
        float tc = -(ray.origin.x * ray.dir.x + ray.origin.z * ray.dir.z) * invA;
        float cx = ray.origin.x + ray.dir.x * tc;
        float cz = ray.origin.z + ray.dir.z * tc;
        float q = kR2 - (cx * cx + cz * cz);
        if (q >= 0.0f) {
            float dt = sqrt(q * invA);
            float roots[2] = {tc - dt, tc + dt};
            for (int r = 0; r < 2; ++r) {
                float t = roots[r];
                if (isfinite(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
                    float y = ray.origin.y + ray.dir.y * t;
                    if (y >= -0.5f && y <= 0.5f) {
                        hit = true;
                        bestT = t;
                        bestFront = (r == 0 && dt > 0.0f);
                    }
                }
            }
        }
    }

    if (abs(ray.dir.y) > 1e-12f * dirScale) {
        float invDy = 1.0f / ray.dir.y;
        float capYs[2] = {-0.5f, 0.5f};
        for (int i = 0; i < 2; ++i) {
            float capY = capYs[i];
            float t = (capY - ray.origin.y) * invDy;
            if (isfinite(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
                float x = ray.origin.x + ray.dir.x * t;
                float z = ray.origin.z + ray.dir.z * t;
                if (x * x + z * z <= kR2) {
                    hit = true;
                    bestT = t;
                    bestFront = (capY * ray.dir.y) < 0.0f;
                }
            }
        }
    }

    if (!hit) {
        return false;
    }
    outT = bestT;
    outFrontFace = bestFront;
    return true;
}

static inline bool intersectUnitCone(Ray ray, float tMin, float tMax, thread float& outT,
                                     thread float3& outNormal, thread bool& outFrontFace) {
    // Canonical unit cone: apex at (0, +0.5, 0), base at y = -0.5, base radius = 0.5.
    // Equation: x^2 + z^2 = k^2 * (0.5 - y)^2, k = 0.5 => k^2 = 0.25.
    const float k2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isfinite(dirLenSq)) {
        return false;
    }
    float dirScale = maxAbsComponent(ray.dir);

    float bestT = tMax;
    bool hit = false;
    float3 bestOutward = float3(0.0f, 1.0f, 0.0f);

    // Shift ray origin to closest approach to the cone center (0,0,0) for FP32 precision.
    float tShift = -dot(ray.origin, ray.dir) / dirLenSq;
    float3 o = ray.origin + ray.dir * tShift;
    float oy = 0.5f - o.y;
    float dy = ray.dir.y;

    float a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z - k2 * dy * dy;
    float bHalf = o.x * ray.dir.x + o.z * ray.dir.z + k2 * oy * dy;
    float c = o.x * o.x + o.z * o.z - k2 * oy * oy;

    float relRoots[2];
    int rootCount = 0;

    if (abs(a) <= 1e-12f * dirLenSq) {
        if (abs(bHalf) > 1e-12f * sqrt(dirLenSq)) {
            relRoots[rootCount++] = -c / (2.0f * bHalf);
        }
    } else {
        float disc = bHalf * bHalf - a * c;
        if (disc >= 0.0f) {
            float sqrtDisc = sqrt(disc);
            // Citardauq stable quadratic roots preserve both near and far roots cleanly even when
            // `a` is tiny (near-generatrix rays).
            float q = -bHalf - ((bHalf >= 0.0f) ? sqrtDisc : -sqrtDisc);
            if (abs(q) > 0.0f) {
                relRoots[rootCount++] = q / a;
                relRoots[rootCount++] = c / q;
            } else {
                float root = sqrt(max(0.0f, -c / a));
                relRoots[rootCount++] = -root;
                relRoots[rootCount++] = root;
            }
        }
    }

    for (int i = 0; i < rootCount; ++i) {
        float tRel = relRoots[i];
        float t = tShift + tRel;
        if (isfinite(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
            float y = o.y + dy * tRel;
            if (y >= -0.5f && y <= 0.5f) {
                bestT = t;
                hit = true;
                float x = o.x + ray.dir.x * tRel;
                float z = o.z + ray.dir.z * tRel;
                float r = sqrt(x * x + z * z);
                if (r > 1e-6f) {
                    float invRadial = 0.89442719f / r;
                    bestOutward = float3(x * invRadial, 0.44721360f, z * invRadial);
                } else {
                    bestOutward = float3(0.0f, 1.0f, 0.0f);
                }
            }
        }
    }

    // Base cap at y = -0.5 (exact radius^2 <= 0.25f, no overhang).
    if (abs(dy) > 1e-12f * dirScale) {
        float tRel = (-0.5f - o.y) / dy;
        float t = tShift + tRel;
        if (isfinite(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
            float x = o.x + ray.dir.x * tRel;
            float z = o.z + ray.dir.z * tRel;
            if (x * x + z * z <= 0.25f) {
                bestT = t;
                hit = true;
                bestOutward = float3(0.0f, -1.0f, 0.0f);
            }
        }
    }

    if (!hit) {
        return false;
    }
    outFrontFace = dot(ray.dir, bestOutward) < 0.0f;
    outNormal = outFrontFace ? bestOutward : -bestOutward;
    outT = bestT;
    return true;
}

static inline bool intersectUnitConeShadow(Ray ray, float tMin, float tMax, thread float& outT,
                                           thread bool& outFrontFace) {
    const float k2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isfinite(dirLenSq)) {
        return false;
    }
    float dirScale = maxAbsComponent(ray.dir);

    float bestT = tMax;
    bool hit = false;
    bool bestFront = true;

    float tShift = -dot(ray.origin, ray.dir) / dirLenSq;
    float3 o = ray.origin + ray.dir * tShift;
    float oy = 0.5f - o.y;
    float dy = ray.dir.y;

    float a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z - k2 * dy * dy;
    float bHalf = o.x * ray.dir.x + o.z * ray.dir.z + k2 * oy * dy;
    float c = o.x * o.x + o.z * o.z - k2 * oy * oy;

    float relRoots[2];
    int rootCount = 0;

    if (abs(a) <= 1e-12f * dirLenSq) {
        if (abs(bHalf) > 1e-12f * sqrt(dirLenSq)) {
            relRoots[rootCount++] = -c / (2.0f * bHalf);
        }
    } else {
        float disc = bHalf * bHalf - a * c;
        if (disc >= 0.0f) {
            float sqrtDisc = sqrt(disc);
            float q = -bHalf - ((bHalf >= 0.0f) ? sqrtDisc : -sqrtDisc);
            if (abs(q) > 0.0f) {
                relRoots[rootCount++] = q / a;
                relRoots[rootCount++] = c / q;
            } else {
                float root = sqrt(max(0.0f, -c / a));
                relRoots[rootCount++] = -root;
                relRoots[rootCount++] = root;
            }
        }
    }

    for (int i = 0; i < rootCount; ++i) {
        float tRel = relRoots[i];
        float t = tShift + tRel;
        if (isfinite(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
            float y = o.y + dy * tRel;
            if (y >= -0.5f && y <= 0.5f) {
                float x = o.x + ray.dir.x * tRel;
                float z = o.z + ray.dir.z * tRel;
                float r = sqrt(x * x + z * z);
                float dotOut = (r > 1e-6f) ? (ray.dir.x * x + dy * (0.5f * r) + ray.dir.z * z) : dy;
                hit = true;
                bestT = t;
                bestFront = (dotOut < 0.0f);
            }
        }
    }

    if (abs(dy) > 1e-12f * dirScale) {
        float tRel = (-0.5f - o.y) / dy;
        float t = tShift + tRel;
        if (isfinite(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
            float x = o.x + ray.dir.x * tRel;
            float z = o.z + ray.dir.z * tRel;
            if (x * x + z * z <= 0.25f) {
                hit = true;
                bestT = t;
                bestFront = (dy > 0.0f);
            }
        }
    }

    if (!hit) {
        return false;
    }
    outT = bestT;
    outFrontFace = bestFront;
    return true;
}

static inline bool intersectUnitPlane(Ray ray, float tMin, float tMax, thread float& outT,
                                      thread float3& outNormal, thread bool& outFrontFace) {
    float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !isfinite(dirScale) || abs(ray.dir.y) < 1e-12f * dirScale) {
        return false;
    }
    float t = -ray.origin.y / ray.dir.y;
    if (!isfinite(t) || t < tMin || t > tMax) {
        return false;
    }
    float x = ray.origin.x + ray.dir.x * t;
    float z = ray.origin.z + ray.dir.z * t;
    if (!isfinite(x) || !isfinite(z) || abs(x) > 0.5f || abs(z) > 0.5f) {
        return false;
    }
    outFrontFace = (ray.dir.y < 0.0f);
    outNormal = outFrontFace ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, -1.0f, 0.0f);
    outT = t;
    return true;
}

static inline bool intersectUnitPlaneShadow(Ray ray, float tMin, float tMax, thread float& outT,
                                            thread bool& outFrontFace) {
    float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !isfinite(dirScale) || abs(ray.dir.y) < 1e-12f * dirScale) {
        return false;
    }
    float t = -ray.origin.y / ray.dir.y;
    if (!isfinite(t) || t < tMin || t > tMax) {
        return false;
    }
    float x = ray.origin.x + ray.dir.x * t;
    float z = ray.origin.z + ray.dir.z * t;
    if (!isfinite(x) || !isfinite(z) || abs(x) > 0.5f || abs(z) > 0.5f) {
        return false;
    }
    outT = t;
    outFrontFace = (ray.dir.y < 0.0f);
    return true;
}

// -----------------------------------------------------------------------------
// Triangle Mesh BLAS Traversal & Object Intersectors
// -----------------------------------------------------------------------------

struct LocalHitInfo {
    float t;
    float3 shadingNormal;
    float3 geometricNormal;
    float2 texCoord;
    float4 tangent; // xyz = local tangent, w = bitangent handedness
    bool frontFace;
    bool isMesh;
    bool hasTexCoords;
    bool hasTangents;
};

/// Watertight scalar Moller-Trumbore triangle intersection with scale-relative determinant
/// epsilon matching TriangleMesh::intersectTriangle (supports unnormalized local rays).
static inline bool intersectTriangle(Ray ray, float3 v0, float3 v1, float3 v2, float tMin,
                                     float tMax, thread float& outT, thread float& outU,
                                     thread float& outV) {
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float detEps = max(kMinAbsDet, (maxAbsComponent(e1) * 1e-3f) * (maxAbsComponent(e2) * 5e-4f) *
                                       maxAbsComponent(ray.dir));
    float3 pvec = cross(ray.dir, e2);
    float det = dot(e1, pvec);
    if (!isfinite(det) || abs(det) <= detEps) {
        return false;
    }

    float invDet = 1.0f / det;
    float3 tvec = ray.origin - v0;
    float u = dot(tvec, pvec) * invDet;
    if (!(u >= -kBaryEps && u <= 1.0f + kBaryEps)) {
        return false;
    }

    float3 qvec = cross(tvec, e1);
    float v = dot(ray.dir, qvec) * invDet;
    if (!(v >= -kBaryEps && u + v <= 1.0f + kBaryEps)) {
        return false;
    }

    float t = dot(e2, qvec) * invDet;
    if (!isfinite(t) || t < tMin || t > tMax) {
        return false;
    }

    outT = t;
    outU = u;
    outV = v;
    return true;
}

static inline void fillMeshLocalHit(const device GpuMeshDesc& desc, MeshBuffers meshes,
                                    uint triIdx, float finalT, float bestU, float bestV,
                                    float3 localRayDir, thread LocalHitInfo& outHit) {
    uint idxBase = desc.indexOffset + triIdx * 3u;
    uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
    uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
    uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];

    const device GpuMeshVertex& mv0 = meshes.vertices[i0];
    const device GpuMeshVertex& mv1 = meshes.vertices[i1];
    const device GpuMeshVertex& mv2 = meshes.vertices[i2];

    float u = clamp(bestU, 0.0f, 1.0f);
    float v = clamp(bestV, 0.0f, 1.0f - u);
    float w = 1.0f - u - v;

    float3 p0 = mv0.posAndU.xyz;
    float3 p1 = mv1.posAndU.xyz;
    float3 p2 = mv2.posAndU.xyz;

    float3 geomN = safeNormalizeCross(p1 - p0, p2 - p0, float3(0.0f, 1.0f, 0.0f));
    bool frontFace = dot(localRayDir, geomN) < 0.0f;
    if (!frontFace) {
        geomN = -geomN;
    }

    float3 interpN = mv0.normAndV.xyz * w + mv1.normAndV.xyz * u + mv2.normAndV.xyz * v;
    float3 shadeN = safeNormalize(interpN, geomN);
    if (!frontFace) {
        shadeN = -shadeN;
    }
    // Keep shading normal in same hemisphere as geomN, then bend (never negate) at silhouettes.
    if (dot(shadeN, geomN) < 0.0f) {
        shadeN = geomN;
    }
    float3 viewDir = safeNormalize(-localRayDir, geomN);
    float nDotV = dot(shadeN, viewDir);
    if (nDotV < 1e-4f) {
        float3 bent = safeNormalize(shadeN + (1e-3f - nDotV) * viewDir, geomN);
        shadeN = (dot(bent, geomN) > 0.0f) ? bent : geomN;
    }

    float2 uv0 = float2(mv0.posAndU.w, mv0.normAndV.w);
    float2 uv1 = float2(mv1.posAndU.w, mv1.normAndV.w);
    float2 uv2 = float2(mv2.posAndU.w, mv2.normAndV.w);
    float2 texCoord = uv0 * w + uv1 * u + uv2 * v;

    float3 interpT = mv0.tangent.xyz * w + mv1.tangent.xyz * u + mv2.tangent.xyz * v;
    float3 orthoT = interpT - shadeN * dot(shadeN, interpT);
    float orthoLenSq = dot(orthoT, orthoT);
    float handedness =
        ((mv0.tangent.w * w + mv1.tangent.w * u + mv2.tangent.w * v) < 0.0f) ? -1.0f : 1.0f;
    float4 tangent;
    if (orthoLenSq > 1e-16f && isfinite(orthoLenSq)) {
        tangent = float4(orthoT * rsqrt(orthoLenSq), handedness);
    } else {
        tangent = float4(makeFallbackTangent(shadeN), handedness);
    }

    outHit.t = finalT;
    outHit.shadingNormal = shadeN;
    outHit.geometricNormal = geomN;
    outHit.texCoord = texCoord;
    outHit.tangent = tangent;
    outHit.frontFace = frontFace;
    outHit.isMesh = true;
    outHit.hasTexCoords = (desc.flags & kMeshFlagHasTexCoords) != 0u;
    outHit.hasTangents = (desc.flags & kMeshFlagHasTangents) != 0u;
}

static inline bool intersectMeshClosest(const device GpuMeshDesc& desc, MeshBuffers meshes,
                                        Ray localRay, float tMin, float tMax,
                                        thread LocalHitInfo& outHit) {
    if (desc.triangleCount == 0u || desc.blasNodeCount == 0u || tMin > tMax) {
        return false;
    }

    RaySlabData slab = makeRaySlabData(localRay);
    uint nodeBase = desc.blasNodeOffset;
    const device GpuBvhNode& root = meshes.blasNodes[nodeBase];
    float rootTNear = 0.0f;
    if (!intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz, tMin, tMax,
                       rootTNear)) {
        return false;
    }

    // Rebase far local ray origin onto the mesh AABB entry boundary for watertight FP32 precision.
    float tShift = 0.0f;
    if (rootTNear > 0.0f && isfinite(rootTNear)) {
        float backoff = max(1e-3f, rootTNear * 1e-3f);
        if (rootTNear > backoff) {
            tShift = rootTNear - backoff;
        }
    }
    Ray testRay = localRay;
    float tMinLocal = tMin;
    float tMaxLocal = tMax;
    if (tShift > 0.0f) {
        testRay.origin = localRay.origin + localRay.dir * tShift;
        tMinLocal = max(0.0f, tMin - tShift);
        tMaxLocal = max(0.0f, tMax - tShift);
        slab = makeRaySlabData(testRay);
    }

    uint stack[64];
    float stackT[64];
    int stackTop = 0;

    bool found = false;
    float bestT = tMaxLocal;
    uint bestTri = 0xFFFFFFFFu;
    float bestU = 0.0f;
    float bestV = 0.0f;

    uint localNodeIdx = 0u;
    for (;;) {
        const device GpuBvhNode& node = meshes.blasNodes[nodeBase + localNodeIdx];
        uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
        uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

        if (primCount > 0u) {
            uint primBase = desc.blasPrimOffset + firstOrRight;
            for (uint i = 0u; i < primCount; ++i) {
                uint triIdx = meshes.blasPrims[primBase + i];
                uint idxBase = desc.indexOffset + triIdx * 3u;
                uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
                uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
                uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];

                float3 v0 = meshes.vertices[i0].posAndU.xyz;
                float3 v1 = meshes.vertices[i1].posAndU.xyz;
                float3 v2 = meshes.vertices[i2].posAndU.xyz;

                float hitT = 0.0f;
                float hitU = 0.0f;
                float hitV = 0.0f;
                if (intersectTriangle(testRay, v0, v1, v2, tMinLocal, bestT, hitT, hitU, hitV)) {
                    if (!found || hitT < bestT || (hitT == bestT && triIdx < bestTri)) {
                        found = true;
                        bestT = hitT;
                        bestTri = triIdx;
                        bestU = hitU;
                        bestV = hitV;
                    }
                }
            }
        } else {
            uint leftIdx = localNodeIdx + 1u;
            uint rightIdx = firstOrRight;
            const device GpuBvhNode& leftNode = meshes.blasNodes[nodeBase + leftIdx];
            const device GpuBvhNode& rightNode = meshes.blasNodes[nodeBase + rightIdx];

            float tLeft = 0.0f;
            float tRight = 0.0f;
            bool hitLeft = intersectAabb(slab, leftNode.boundsMinAndChild.xyz,
                                         leftNode.boundsMaxAndCount.xyz, tMinLocal, bestT, tLeft);
            bool hitRight = intersectAabb(slab, rightNode.boundsMinAndChild.xyz,
                                          rightNode.boundsMaxAndCount.xyz, tMinLocal, bestT,
                                          tRight);

            if (hitLeft && hitRight) {
                if (tLeft <= tRight) {
                    if (stackTop < 64) {
                        stack[stackTop] = rightIdx;
                        stackT[stackTop] = tRight;
                        ++stackTop;
                    }
                    localNodeIdx = leftIdx;
                    continue;
                } else {
                    if (stackTop < 64) {
                        stack[stackTop] = leftIdx;
                        stackT[stackTop] = tLeft;
                        ++stackTop;
                    }
                    localNodeIdx = rightIdx;
                    continue;
                }
            } else if (hitLeft) {
                localNodeIdx = leftIdx;
                continue;
            } else if (hitRight) {
                localNodeIdx = rightIdx;
                continue;
            }
        }

        bool popped = false;
        while (stackTop > 0) {
            --stackTop;
            if (stackT[stackTop] <= bestT + abs(bestT) * kSlabExitPadEps) {
                localNodeIdx = stack[stackTop];
                popped = true;
                break;
            }
        }
        if (!popped) {
            break;
        }
    }

    if (!found) {
        return false;
    }

    float finalT = tShift + bestT;
    if (!isfinite(finalT) || finalT < tMin || finalT > tMax) {
        return false;
    }

    fillMeshLocalHit(desc, meshes, bestTri, finalT, bestU, bestV, localRay.dir, outHit);
    return true;
}

/// Per-mesh shadow traversal: early-exit any-hit when `!needClosest` (opaque mesh), or
/// closest-hit returning `outT` + `outFrontFace` + `outTexCoord` when `needClosest` (transmissive).
static inline bool intersectMeshShadow(const device GpuMeshDesc& desc, MeshBuffers meshes,
                                       Ray localRay, float tMin, float tMax, bool needClosest,
                                       thread float& outT, thread bool& outFrontFace,
                                       thread float2& outTexCoord, thread bool& outHasTexCoords) {
    outTexCoord = float2(0.0f);
    outHasTexCoords = false;
    if (desc.triangleCount == 0u || desc.blasNodeCount == 0u || tMin > tMax) {
        return false;
    }

    RaySlabData slab = makeRaySlabData(localRay);
    uint nodeBase = desc.blasNodeOffset;
    const device GpuBvhNode& root = meshes.blasNodes[nodeBase];
    float rootTNear = 0.0f;
    if (!intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz, tMin, tMax,
                       rootTNear)) {
        return false;
    }

    float tShift = 0.0f;
    if (rootTNear > 0.0f && isfinite(rootTNear)) {
        float backoff = max(1e-3f, rootTNear * 1e-3f);
        if (rootTNear > backoff) {
            tShift = rootTNear - backoff;
        }
    }
    Ray testRay = localRay;
    float tMinLocal = tMin;
    float tMaxLocal = tMax;
    if (tShift > 0.0f) {
        testRay.origin = localRay.origin + localRay.dir * tShift;
        tMinLocal = max(0.0f, tMin - tShift);
        tMaxLocal = max(0.0f, tMax - tShift);
        slab = makeRaySlabData(testRay);
    }

    if (!needClosest) {
        uint stack[64];
        int stackTop = 0;
        uint localNodeIdx = 0u;
        for (;;) {
            const device GpuBvhNode& node = meshes.blasNodes[nodeBase + localNodeIdx];
            uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
            uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

            if (primCount > 0u) {
                uint primBase = desc.blasPrimOffset + firstOrRight;
                for (uint i = 0u; i < primCount; ++i) {
                    uint triIdx = meshes.blasPrims[primBase + i];
                    uint idxBase = desc.indexOffset + triIdx * 3u;
                    uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
                    uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
                    uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];

                    float3 v0 = meshes.vertices[i0].posAndU.xyz;
                    float3 v1 = meshes.vertices[i1].posAndU.xyz;
                    float3 v2 = meshes.vertices[i2].posAndU.xyz;

                    float hitT = 0.0f;
                    float hitU = 0.0f;
                    float hitV = 0.0f;
                    if (intersectTriangle(testRay, v0, v1, v2, tMinLocal, tMaxLocal, hitT, hitU,
                                          hitV)) {
                        float finalT = tShift + hitT;
                        if (isfinite(finalT) && finalT >= tMin && finalT <= tMax) {
                            outT = finalT;
                            outFrontFace = true;
                            return true;
                        }
                    }
                }
            } else {
                uint leftIdx = localNodeIdx + 1u;
                uint rightIdx = firstOrRight;
                float tDummy = 0.0f;
                bool hitLeft =
                    intersectAabb(slab, meshes.blasNodes[nodeBase + leftIdx].boundsMinAndChild.xyz,
                                  meshes.blasNodes[nodeBase + leftIdx].boundsMaxAndCount.xyz,
                                  tMinLocal, tMaxLocal, tDummy);
                bool hitRight =
                    intersectAabb(slab, meshes.blasNodes[nodeBase + rightIdx].boundsMinAndChild.xyz,
                                  meshes.blasNodes[nodeBase + rightIdx].boundsMaxAndCount.xyz,
                                  tMinLocal, tMaxLocal, tDummy);
                if (hitLeft && hitRight) {
                    if (stackTop < 64) {
                        stack[stackTop++] = rightIdx;
                    }
                    localNodeIdx = leftIdx;
                    continue;
                } else if (hitLeft) {
                    localNodeIdx = leftIdx;
                    continue;
                } else if (hitRight) {
                    localNodeIdx = rightIdx;
                    continue;
                }
            }

            if (stackTop == 0) {
                break;
            }
            localNodeIdx = stack[--stackTop];
        }
        return false;
    }

    uint stack[64];
    float stackT[64];
    int stackTop = 0;

    bool found = false;
    float bestT = tMaxLocal;
    uint bestTri = 0xFFFFFFFFu;
    float bestU = 0.0f;
    float bestV = 0.0f;

    uint localNodeIdx = 0u;
    for (;;) {
        const device GpuBvhNode& node = meshes.blasNodes[nodeBase + localNodeIdx];
        uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
        uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

        if (primCount > 0u) {
            uint primBase = desc.blasPrimOffset + firstOrRight;
            for (uint i = 0u; i < primCount; ++i) {
                uint triIdx = meshes.blasPrims[primBase + i];
                uint idxBase = desc.indexOffset + triIdx * 3u;
                uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
                uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
                uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];

                float3 v0 = meshes.vertices[i0].posAndU.xyz;
                float3 v1 = meshes.vertices[i1].posAndU.xyz;
                float3 v2 = meshes.vertices[i2].posAndU.xyz;

                float hitT = 0.0f;
                float hitU = 0.0f;
                float hitV = 0.0f;
                if (intersectTriangle(testRay, v0, v1, v2, tMinLocal, bestT, hitT, hitU, hitV)) {
                    if (!found || hitT < bestT || (hitT == bestT && triIdx < bestTri)) {
                        found = true;
                        bestT = hitT;
                        bestTri = triIdx;
                        bestU = hitU;
                        bestV = hitV;
                    }
                }
            }
        } else {
            uint leftIdx = localNodeIdx + 1u;
            uint rightIdx = firstOrRight;
            const device GpuBvhNode& leftNode = meshes.blasNodes[nodeBase + leftIdx];
            const device GpuBvhNode& rightNode = meshes.blasNodes[nodeBase + rightIdx];

            float tLeft = 0.0f;
            float tRight = 0.0f;
            bool hitLeft = intersectAabb(slab, leftNode.boundsMinAndChild.xyz,
                                         leftNode.boundsMaxAndCount.xyz, tMinLocal, bestT, tLeft);
            bool hitRight = intersectAabb(slab, rightNode.boundsMinAndChild.xyz,
                                          rightNode.boundsMaxAndCount.xyz, tMinLocal, bestT,
                                          tRight);

            if (hitLeft && hitRight) {
                if (tLeft <= tRight) {
                    if (stackTop < 64) {
                        stack[stackTop] = rightIdx;
                        stackT[stackTop] = tRight;
                        ++stackTop;
                    }
                    localNodeIdx = leftIdx;
                    continue;
                } else {
                    if (stackTop < 64) {
                        stack[stackTop] = leftIdx;
                        stackT[stackTop] = tLeft;
                        ++stackTop;
                    }
                    localNodeIdx = rightIdx;
                    continue;
                }
            } else if (hitLeft) {
                localNodeIdx = leftIdx;
                continue;
            } else if (hitRight) {
                localNodeIdx = rightIdx;
                continue;
            }
        }

        bool popped = false;
        while (stackTop > 0) {
            --stackTop;
            if (stackT[stackTop] <= bestT + abs(bestT) * kSlabExitPadEps) {
                localNodeIdx = stack[stackTop];
                popped = true;
                break;
            }
        }
        if (!popped) {
            break;
        }
    }

    if (!found) {
        return false;
    }

    float finalT = tShift + bestT;
    if (!isfinite(finalT) || finalT < tMin || finalT > tMax) {
        return false;
    }

    uint idxBase = desc.indexOffset + bestTri * 3u;
    uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
    uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
    uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];
    float3 p0 = meshes.vertices[i0].posAndU.xyz;
    float3 geomN = safeNormalizeCross(meshes.vertices[i1].posAndU.xyz - p0,
                                      meshes.vertices[i2].posAndU.xyz - p0,
                                      float3(0.0f, 1.0f, 0.0f));

    outT = finalT;
    outFrontFace = dot(localRay.dir, geomN) < 0.0f;
    outHasTexCoords = (desc.flags & kMeshFlagHasTexCoords) != 0u;
    if (outHasTexCoords) {
        float u = clamp(bestU, 0.0f, 1.0f);
        float v = clamp(bestV, 0.0f, 1.0f - u);
        float w = 1.0f - u - v;
        float2 uv0 = float2(meshes.vertices[i0].posAndU.w, meshes.vertices[i0].normAndV.w);
        float2 uv1 = float2(meshes.vertices[i1].posAndU.w, meshes.vertices[i1].normAndV.w);
        float2 uv2 = float2(meshes.vertices[i2].posAndU.w, meshes.vertices[i2].normAndV.w);
        outTexCoord = uv0 * w + uv1 * u + uv2 * v;
    }
    return true;
}

static inline bool intersectCompiledObject(const device GpuObject& obj, MeshBuffers meshes,
                                           uint meshCount, Ray worldRay, float tMin, float tMax,
                                           thread LocalHitInfo& outHit) {
    Ray localRay;
    localRay.origin = float3(dot(obj.invRow0.xyz, worldRay.origin) + obj.invRow0.w,
                             dot(obj.invRow1.xyz, worldRay.origin) + obj.invRow1.w,
                             dot(obj.invRow2.xyz, worldRay.origin) + obj.invRow2.w);
    localRay.dir = float3(dot(obj.invRow0.xyz, worldRay.dir),
                          dot(obj.invRow1.xyz, worldRay.dir),
                          dot(obj.invRow2.xyz, worldRay.dir));

    uint prim = uint(obj.primAndTex1.y);
    if (prim == kPrimMesh) {
        int meshIdx = obj.meshAndTex0.x;
        if (meshIdx < 0 || uint(meshIdx) >= meshCount) {
            return false;
        }
        return intersectMeshClosest(meshes.descs[meshIdx], meshes, localRay, tMin, tMax, outHit);
    }

    float hitT = 0.0f;
    float3 ln = float3(0.0f, 1.0f, 0.0f);
    bool ff = true;
    bool hit = false;
    if (prim == kPrimSphere) {
        hit = intersectUnitSphere(localRay, tMin, tMax, hitT, ln, ff);
    } else if (prim == kPrimBox) {
        hit = intersectUnitBox(localRay, tMin, tMax, hitT, ln, ff);
    } else if (prim == kPrimCylinder) {
        hit = intersectUnitCylinder(localRay, tMin, tMax, hitT, ln, ff);
    } else if (prim == kPrimCone) {
        hit = intersectUnitCone(localRay, tMin, tMax, hitT, ln, ff);
    } else {
        hit = intersectUnitPlane(localRay, tMin, tMax, hitT, ln, ff);
    }

    if (!hit) {
        return false;
    }

    outHit.t = hitT;
    outHit.shadingNormal = ln;
    outHit.geometricNormal = ln;
    outHit.texCoord = float2(0.0f);
    outHit.tangent = float4(1.0f, 0.0f, 0.0f, 1.0f);
    outHit.frontFace = ff;
    outHit.isMesh = false;
    outHit.hasTexCoords = false;
    outHit.hasTangents = false;
    return true;
}

static inline bool intersectCompiledObjectShadow(const device GpuObject& obj, MeshBuffers meshes,
                                                 uint meshCount, Ray worldRay, float tMin,
                                                 float tMax, bool needClosest, thread float& outT,
                                                 thread bool& outFrontFace,
                                                 thread float2& outTexCoord,
                                                 thread bool& outHasTexCoords) {
    outTexCoord = float2(0.0f);
    outHasTexCoords = false;

    Ray localRay;
    localRay.origin = float3(dot(obj.invRow0.xyz, worldRay.origin) + obj.invRow0.w,
                             dot(obj.invRow1.xyz, worldRay.origin) + obj.invRow1.w,
                             dot(obj.invRow2.xyz, worldRay.origin) + obj.invRow2.w);
    localRay.dir = float3(dot(obj.invRow0.xyz, worldRay.dir),
                          dot(obj.invRow1.xyz, worldRay.dir),
                          dot(obj.invRow2.xyz, worldRay.dir));

    uint prim = uint(obj.primAndTex1.y);
    if (prim == kPrimMesh) {
        int meshIdx = obj.meshAndTex0.x;
        if (meshIdx < 0 || uint(meshIdx) >= meshCount) {
            return false;
        }
        return intersectMeshShadow(meshes.descs[meshIdx], meshes, localRay, tMin, tMax, needClosest,
                                   outT, outFrontFace, outTexCoord, outHasTexCoords);
    }

    if (prim == kPrimSphere) {
        return intersectUnitSphereShadow(localRay, tMin, tMax, outT, outFrontFace);
    }
    if (prim == kPrimBox) {
        return intersectUnitBoxShadow(localRay, tMin, tMax, outT, outFrontFace);
    }
    if (prim == kPrimCylinder) {
        return intersectUnitCylinderShadow(localRay, tMin, tMax, outT, outFrontFace);
    }
    if (prim == kPrimCone) {
        return intersectUnitConeShadow(localRay, tMin, tMax, outT, outFrontFace);
    }
    return intersectUnitPlaneShadow(localRay, tMin, tMax, outT, outFrontFace);
}

// -----------------------------------------------------------------------------
// Bilinear Texture Sampling & Equirectangular HDRI Environment Lookup
// -----------------------------------------------------------------------------

static inline float srgbToLinear(float c) {
    float s = clamp(c, 0.0f, 1.0f);
    return (s <= 0.04045f) ? (s * (1.0f / 12.92f)) : pow((s + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static inline float wrapUnit(float x) {
    if (!isfinite(x)) {
        return 0.0f;
    }
    float wrapped = x - floor(x);
    if (wrapped >= 1.0f || wrapped < 0.0f) {
        wrapped = 0.0f;
    }
    return wrapped;
}

static inline uint wrapTexIndex(int idx, uint dim) {
    int d = int(dim);
    int r = idx % d;
    if (r < 0) {
        r += d;
    }
    return uint(r);
}

static inline float4 fetchTexel(const device GpuTextureDesc& desc, TextureBuffers textures, uint x,
                                uint y) {
    uint pixelIdx = y * desc.width + x;
    if (desc.format == kTexFormatHdrFloat) {
        float4 c = textures.hdrPixels[desc.pixelOffset + pixelIdx];
        return float4(c.rgb, 1.0f);
    }

    uint packed = textures.ldrPixels[desc.pixelOffset + pixelIdx];
    const float kInv255 = 1.0f / 255.0f;
    float r = float(packed & 0xFFu) * kInv255;
    float g = float((packed >> 8u) & 0xFFu) * kInv255;
    float b = float((packed >> 16u) & 0xFFu) * kInv255;
    float a = float((packed >> 24u) & 0xFFu) * kInv255;
    if (desc.format == kTexFormatSrgb) {
        return float4(srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), a);
    }
    return float4(r, g, b, a);
}

static inline float4 sampleTextureBilinear(int texIndex, float2 uv, TextureBuffers textures,
                                           uint textureCount) {
    if (texIndex < 0 || uint(texIndex) >= textureCount) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    const device GpuTextureDesc& desc = textures.descs[texIndex];
    if (desc.width == 0u || desc.height == 0u) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    float u = wrapUnit(uv.x);
    float v = wrapUnit(uv.y);

    float fx = u * float(desc.width) - 0.5f;
    float fy = v * float(desc.height) - 0.5f;

    int ix0 = int(floor(fx));
    int iy0 = int(floor(fy));
    float tx = clamp(fx - float(ix0), 0.0f, 1.0f);
    float ty = clamp(fy - float(iy0), 0.0f, 1.0f);

    uint ux0 = wrapTexIndex(ix0, desc.width);
    uint ux1 = wrapTexIndex(ix0 + 1, desc.width);
    uint uy0 = wrapTexIndex(iy0, desc.height);
    uint uy1 = wrapTexIndex(iy0 + 1, desc.height);

    float4 c00 = fetchTexel(desc, textures, ux0, uy0);
    float4 c10 = fetchTexel(desc, textures, ux1, uy0);
    float4 c01 = fetchTexel(desc, textures, ux0, uy1);
    float4 c11 = fetchTexel(desc, textures, ux1, uy1);

    float4 top = mix(c00, c10, tx);
    float4 bottom = mix(c01, c11, tx);
    return mix(top, bottom, ty);
}

static inline float3 sampleEnvironmentMap(float3 worldDir, float rotationDeg, int envTexIndex,
                                          float envIntensity, TextureBuffers textures,
                                          uint textureCount) {
    if (envTexIndex < 0 || uint(envTexIndex) >= textureCount) {
        return float3(0.0f);
    }
    const device GpuTextureDesc& desc = textures.descs[envTexIndex];
    if (desc.width == 0u || desc.height == 0u) {
        return float3(0.0f);
    }

    float3 d = safeNormalize(worldDir, float3(0.0f, 1.0f, 0.0f));

    float rotOffset = isfinite(rotationDeg) ? (rotationDeg * (1.0f / 360.0f)) : 0.0f;
    float azimuth = (d.x == 0.0f && d.z == 0.0f) ? 0.0f : atan2(d.z, d.x);
    float u = wrapUnit(azimuth * kInvTwoPi + 0.5f + rotOffset);
    float v = clamp(acos(clamp(d.y, -1.0f, 1.0f)) * kInvPi, 0.0f, 1.0f);

    float fx = u * float(desc.width) - 0.5f;
    float fy = v * float(desc.height) - 0.5f;

    int ix0 = int(floor(fx));
    int iy0 = int(floor(fy));
    float tx = clamp(fx - float(ix0), 0.0f, 1.0f);
    float ty = clamp(fy - float(iy0), 0.0f, 1.0f);

    uint ux0 = wrapTexIndex(ix0, desc.width);
    uint ux1 = wrapTexIndex(ix0 + 1, desc.width);
    int maxY = int(desc.height) - 1;
    uint uy0 = uint(clamp(iy0, 0, maxY));
    uint uy1 = uint(clamp(iy0 + 1, 0, maxY));

    float3 c00 = fetchTexel(desc, textures, ux0, uy0).rgb;
    float3 c10 = fetchTexel(desc, textures, ux1, uy0).rgb;
    float3 c01 = fetchTexel(desc, textures, ux0, uy1).rgb;
    float3 c11 = fetchTexel(desc, textures, ux1, uy1).rgb;

    float3 top = mix(c00, c10, tx);
    float3 bottom = mix(c01, c11, tx);
    float3 sampled = max(mix(top, bottom, ty), float3(0.0f));
    return sampled * max(envIntensity, 0.0f);
}

// -----------------------------------------------------------------------------
// Scene Traversal (Hardware RT TLAS + Hybrid Analytic BVH / Software BLAS)
// -----------------------------------------------------------------------------

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
static inline bool intersectHwMeshClosest(instance_acceleration_structure hwTlas,
                                          const device uint* hwInstanceToObj,
                                          const device GpuObject* objects, MeshBuffers meshes,
                                          constant GpuRenderParams& params, Ray worldRay,
                                          float tMin, float tMax, thread uint& outObjIndex,
                                          thread LocalHitInfo& outLocal) {
    if (params.hwInstanceCount == 0u || tMin > tMax) {
        return false;
    }

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.accept_any_intersection(false);

    metal::raytracing::ray r(worldRay.origin, worldRay.dir, tMin, tMax);
    auto res = inter.intersect(r, hwTlas, 0xFFu);
    if (res.type != intersection_type::triangle) {
        return false;
    }

    uint instId = res.instance_id;
    if (instId >= params.hwInstanceCount) {
        return false;
    }
    uint objIdx = hwInstanceToObj[instId];
    if (objIdx >= params.objectCount) {
        return false;
    }

    const device GpuObject& obj = objects[objIdx];
    int meshIdx = obj.meshAndTex0.x;
    if (meshIdx < 0 || uint(meshIdx) >= params.meshCount) {
        return false;
    }

    const device GpuMeshDesc& desc = meshes.descs[meshIdx];
    uint bestTri = res.primitive_id;
    if (bestTri >= desc.triangleCount || !isfinite(res.distance) || res.distance < tMin ||
        res.distance > tMax) {
        return false;
    }

    float3 localRayDir = float3(dot(obj.invRow0.xyz, worldRay.dir),
                                dot(obj.invRow1.xyz, worldRay.dir),
                                dot(obj.invRow2.xyz, worldRay.dir));
    fillMeshLocalHit(desc, meshes, bestTri, res.distance, res.triangle_barycentric_coord.x,
                     res.triangle_barycentric_coord.y, localRayDir, outLocal);
    outObjIndex = objIdx;
    return true;
}

static inline bool intersectHwMeshAny(instance_acceleration_structure hwTlas,
                                      constant GpuRenderParams& params, Ray worldRay, float tMin,
                                      float tMax) {
    if (params.hwInstanceCount == 0u || tMin > tMax) {
        return false;
    }

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.accept_any_intersection(true);

    metal::raytracing::ray r(worldRay.origin, worldRay.dir, tMin, tMax);
    auto res = inter.intersect(r, hwTlas, 0xFFu);
    return (res.type != intersection_type::none);
}

static inline bool intersectHwMeshShadowClosest(
    instance_acceleration_structure hwTlas, const device uint* hwInstanceToObj,
    const device GpuObject* objects, MeshBuffers meshes, constant GpuRenderParams& params,
    Ray worldRay, float tMin, float tMax, thread float& outT, thread uint& outObjIndex,
    thread bool& outFrontFace, thread float2& outTexCoord, thread bool& outHasTexCoords) {
    outTexCoord = float2(0.0f);
    outHasTexCoords = false;
    if (params.hwInstanceCount == 0u || tMin > tMax) {
        return false;
    }

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.accept_any_intersection(false);

    metal::raytracing::ray r(worldRay.origin, worldRay.dir, tMin, tMax);
    auto res = inter.intersect(r, hwTlas, 0xFFu);
    if (res.type != intersection_type::triangle) {
        return false;
    }

    uint instId = res.instance_id;
    if (instId >= params.hwInstanceCount) {
        return false;
    }
    uint objIdx = hwInstanceToObj[instId];
    if (objIdx >= params.objectCount) {
        return false;
    }

    const device GpuObject& obj = objects[objIdx];
    int meshIdx = obj.meshAndTex0.x;
    if (meshIdx < 0 || uint(meshIdx) >= params.meshCount) {
        return false;
    }

    const device GpuMeshDesc& desc = meshes.descs[meshIdx];
    uint triIdx = res.primitive_id;
    if (triIdx >= desc.triangleCount || !isfinite(res.distance) || res.distance < tMin ||
        res.distance > tMax) {
        return false;
    }

    outT = res.distance;
    outObjIndex = objIdx;

    if (obj.emissionTrans.w > 1e-4f) {
        uint idxBase = desc.indexOffset + triIdx * 3u;
        uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
        uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
        uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];
        float3 p0 = meshes.vertices[i0].posAndU.xyz;
        float3 geomN = safeNormalizeCross(meshes.vertices[i1].posAndU.xyz - p0,
                                          meshes.vertices[i2].posAndU.xyz - p0,
                                          float3(0.0f, 1.0f, 0.0f));
        float3 localRayDir = float3(dot(obj.invRow0.xyz, worldRay.dir),
                                    dot(obj.invRow1.xyz, worldRay.dir),
                                    dot(obj.invRow2.xyz, worldRay.dir));
        outFrontFace = dot(localRayDir, geomN) < 0.0f;
        outHasTexCoords = (desc.flags & kMeshFlagHasTexCoords) != 0u;
        if (outHasTexCoords) {
            float u = clamp(res.triangle_barycentric_coord.x, 0.0f, 1.0f);
            float v = clamp(res.triangle_barycentric_coord.y, 0.0f, 1.0f - u);
            float w = 1.0f - u - v;
            float2 uv0 = float2(meshes.vertices[i0].posAndU.w, meshes.vertices[i0].normAndV.w);
            float2 uv1 = float2(meshes.vertices[i1].posAndU.w, meshes.vertices[i1].normAndV.w);
            float2 uv2 = float2(meshes.vertices[i2].posAndU.w, meshes.vertices[i2].normAndV.w);
            outTexCoord = uv0 * w + uv1 * u + uv2 * v;
        }
    } else {
        outFrontFace = true;
    }
    return true;
}
#endif

struct SceneHit {
    bool hit;
    float t;
    float3 position;
    float3 normal;
    float3 geometricNormal;
    float2 texCoord;
    float4 tangent;
    bool frontFace;
    bool hasTexCoords;
    bool hasTangents;
    uint objIndex;
};

static inline SceneHit traceClosest(const device GpuObject* objects,
                                    const device GpuBvhNode* bvhNodes,
                                    const device uint* bvhPrims, MeshBuffers meshes,
                                    constant GpuRenderParams& params, Ray worldRay, float tMin,
                                    float tMax, thread uint& rayCount RS_HWRT_PARAMS) {
    ++rayCount;

    SceneHit result;
    result.hit = false;
    result.t = tMax;
    result.objIndex = 0xFFFFFFFFu;
    result.hasTexCoords = false;
    result.hasTangents = false;

    LocalHitInfo bestLocal;
    bestLocal.t = tMax;
    bestLocal.shadingNormal = float3(0.0f, 1.0f, 0.0f);
    bestLocal.geometricNormal = float3(0.0f, 1.0f, 0.0f);
    bestLocal.texCoord = float2(0.0f);
    bestLocal.tangent = float4(1.0f, 0.0f, 0.0f, 1.0f);
    bestLocal.frontFace = true;
    bestLocal.isMesh = false;
    bestLocal.hasTexCoords = false;
    bestLocal.hasTangents = false;

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
    if (params.useHwRt != 0u) {
        uint hwObjIdx = 0xFFFFFFFFu;
        LocalHitInfo hwLocal;
        if (intersectHwMeshClosest(hwTlas, hwInstanceToObj, objects, meshes, params, worldRay, tMin,
                                   result.t, hwObjIdx, hwLocal)) {
            result.hit = true;
            result.t = hwLocal.t;
            result.objIndex = hwObjIdx;
            bestLocal = hwLocal;
        }
    }
#endif

    if (params.useBvh != 0u && params.bvhNodeCount > 0u) {
        RaySlabData slab = makeRaySlabData(worldRay);
        uint stackNode[64];
        float stackT[64];
        int stackTop = 0;

        uint nodeIdx = 0u;
        float rootTNear = 0.0f;
        const device GpuBvhNode& root = bvhNodes[0];
        if (intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz, tMin,
                          result.t, rootTNear)) {
            for (;;) {
                const device GpuBvhNode& node = bvhNodes[nodeIdx];
                uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
                uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

                if (primCount > 0u) {
                    for (uint i = 0u; i < primCount; ++i) {
                        uint objIdx = bvhPrims[firstOrRight + i];
                        LocalHitInfo candidate;
                        if (intersectCompiledObject(objects[objIdx], meshes, params.meshCount,
                                                    worldRay, tMin, result.t, candidate)) {
                            if (!result.hit || candidate.t < result.t ||
                                (candidate.t == result.t && objIdx < result.objIndex)) {
                                result.hit = true;
                                result.t = candidate.t;
                                result.objIndex = objIdx;
                                bestLocal = candidate;
                            }
                        }
                    }
                } else {
                    uint leftIdx = nodeIdx + 1u;
                    uint rightIdx = firstOrRight;
                    const device GpuBvhNode& leftNode = bvhNodes[leftIdx];
                    const device GpuBvhNode& rightNode = bvhNodes[rightIdx];

                    float tLeft = 0.0f;
                    float tRight = 0.0f;
                    bool hitLeft = intersectAabb(slab, leftNode.boundsMinAndChild.xyz,
                                                 leftNode.boundsMaxAndCount.xyz, tMin, result.t,
                                                 tLeft);
                    bool hitRight = intersectAabb(slab, rightNode.boundsMinAndChild.xyz,
                                                  rightNode.boundsMaxAndCount.xyz, tMin, result.t,
                                                  tRight);

                    if (hitLeft && hitRight) {
                        if (tLeft <= tRight) {
                            if (stackTop < 64) {
                                stackNode[stackTop] = rightIdx;
                                stackT[stackTop] = tRight;
                                ++stackTop;
                            }
                            nodeIdx = leftIdx;
                            continue;
                        } else {
                            if (stackTop < 64) {
                                stackNode[stackTop] = leftIdx;
                                stackT[stackTop] = tLeft;
                                ++stackTop;
                            }
                            nodeIdx = rightIdx;
                            continue;
                        }
                    } else if (hitLeft) {
                        nodeIdx = leftIdx;
                        continue;
                    } else if (hitRight) {
                        nodeIdx = rightIdx;
                        continue;
                    }
                }

                bool popped = false;
                while (stackTop > 0) {
                    --stackTop;
                    if (stackT[stackTop] <= result.t + abs(result.t) * kSlabExitPadEps) {
                        nodeIdx = stackNode[stackTop];
                        popped = true;
                        break;
                    }
                }
                if (!popped) {
                    break;
                }
            }
        }
    } else if (params.useHwRt == 0u) {
        RaySlabData slab = makeRaySlabData(worldRay);
        for (uint i = 0u; i < params.objectCount; ++i) {
            float tNear = 0.0f;
            if (!intersectAabb(slab, objects[i].aabbMin.xyz, objects[i].aabbMax.xyz, tMin, result.t,
                               tNear)) {
                continue;
            }
            LocalHitInfo candidate;
            if (intersectCompiledObject(objects[i], meshes, params.meshCount, worldRay, tMin,
                                        result.t, candidate)) {
                if (!result.hit || candidate.t < result.t ||
                    (candidate.t == result.t && i < result.objIndex)) {
                    result.hit = true;
                    result.t = candidate.t;
                    result.objIndex = i;
                    bestLocal = candidate;
                }
            }
        }
    }

    if (!result.hit) {
        return result;
    }

    const device GpuObject& obj = objects[result.objIndex];
    float3 worldPos = worldRay.origin + worldRay.dir * result.t;
    float3 viewDir = safeNormalize(-worldRay.dir, float3(0.0f, 1.0f, 0.0f));

    result.position = worldPos;
    result.frontFace = bestLocal.frontFace;
    result.texCoord = float2(0.0f);
    result.tangent = float4(1.0f, 0.0f, 0.0f, 1.0f);
    result.hasTexCoords = false;
    result.hasTangents = false;

    if (bestLocal.isMesh) {
        float3 rawWorldGeomN = float3(dot(obj.normRow0.xyz, bestLocal.geometricNormal),
                                      dot(obj.normRow1.xyz, bestLocal.geometricNormal),
                                      dot(obj.normRow2.xyz, bestLocal.geometricNormal));
        float3 worldGeomN = safeNormalize(rawWorldGeomN, viewDir);
        if (dot(worldGeomN, worldRay.dir) > 0.0f) {
            worldGeomN = -worldGeomN;
        }

        float3 rawWorldNormal = float3(dot(obj.normRow0.xyz, bestLocal.shadingNormal),
                                       dot(obj.normRow1.xyz, bestLocal.shadingNormal),
                                       dot(obj.normRow2.xyz, bestLocal.shadingNormal));
        float3 worldNormal = safeNormalize(rawWorldNormal, worldGeomN);
        if (dot(worldNormal, worldGeomN) < 0.0f) {
            worldNormal = worldGeomN;
        }
        float nDotV = dot(worldNormal, viewDir);
        if (nDotV < 1e-4f) {
            float3 bent = safeNormalize(worldNormal + (1e-3f - nDotV) * viewDir, worldGeomN);
            worldNormal = (dot(bent, worldGeomN) > 0.0f) ? bent : worldGeomN;
        }

        result.normal = worldNormal;
        result.geometricNormal = worldGeomN;
        result.texCoord = bestLocal.texCoord;
        result.hasTexCoords = bestLocal.hasTexCoords;

        if (bestLocal.hasTangents) {
            float3 rawWorldT = float3(dot(obj.modelRow0.xyz, bestLocal.tangent.xyz),
                                      dot(obj.modelRow1.xyz, bestLocal.tangent.xyz),
                                      dot(obj.modelRow2.xyz, bestLocal.tangent.xyz));
            float rawTMax = maxAbsComponent(rawWorldT);
            if (rawTMax > 0.0f && isfinite(rawTMax)) {
                float3 unitRawT = safeNormalize(rawWorldT, float3(0.0f));
                float3 orthoT = unitRawT - worldNormal * dot(worldNormal, unitRawT);
                float tanLenSq = dot(orthoT, orthoT);
                if (tanLenSq > 1e-12f && isfinite(tanLenSq)) {
                    float3 worldT = orthoT * rsqrt(tanLenSq);
                    float detM =
                        dot(cross(obj.modelRow0.xyz, obj.modelRow1.xyz), obj.modelRow2.xyz);
                    float handedness = (bestLocal.tangent.w < 0.0f) ? -1.0f : 1.0f;
                    if (detM < 0.0f) {
                        handedness = -handedness;
                    }
                    result.tangent = float4(worldT, handedness);
                    result.hasTangents = true;
                }
            }
        }
    } else {
        float3 rawWorldNormal = float3(dot(obj.normRow0.xyz, bestLocal.shadingNormal),
                                       dot(obj.normRow1.xyz, bestLocal.shadingNormal),
                                       dot(obj.normRow2.xyz, bestLocal.shadingNormal));
        float3 worldNormal = safeNormalize(rawWorldNormal, viewDir);
        if (dot(worldNormal, worldRay.dir) > 0.0f) {
            worldNormal = -worldNormal;
        }
        result.normal = worldNormal;
        result.geometricNormal = worldNormal;
    }

    return result;
}

static inline bool traceAnyHitOpaque(const device GpuObject* objects,
                                     const device GpuBvhNode* bvhNodes,
                                     const device uint* bvhPrims, MeshBuffers meshes,
                                     constant GpuRenderParams& params, Ray testRay, float tMin,
                                     float maxT, thread uint& rayCount RS_HWRT_PARAMS) {
    ++rayCount;
    if (maxT <= tMin) {
        return false;
    }

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
    if (params.useHwRt != 0u && intersectHwMeshAny(hwTlas, params, testRay, tMin, maxT)) {
        return true;
    }
#endif

    if (params.useBvh != 0u && params.bvhNodeCount > 0u) {
        RaySlabData slab = makeRaySlabData(testRay);
        uint stackNode[64];
        int stackTop = 0;
        float rootTNear = 0.0f;
        const device GpuBvhNode& root = bvhNodes[0];
        if (!intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz, tMin, maxT,
                           rootTNear)) {
            return false;
        }

        uint nodeIdx = 0u;
        for (;;) {
            const device GpuBvhNode& node = bvhNodes[nodeIdx];
            uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
            uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

            if (primCount > 0u) {
                for (uint i = 0u; i < primCount; ++i) {
                    uint objIdx = bvhPrims[firstOrRight + i];
                    float hitT = 0.0f;
                    bool ff = true;
                    float2 hitUv = float2(0.0f);
                    bool hitHasUv = false;
                    if (intersectCompiledObjectShadow(objects[objIdx], meshes, params.meshCount,
                                                      testRay, tMin, maxT, false, hitT, ff, hitUv,
                                                      hitHasUv)) {
                        return true;
                    }
                }
            } else {
                uint leftIdx = nodeIdx + 1u;
                uint rightIdx = firstOrRight;
                float tDummy = 0.0f;
                bool hitLeft = intersectAabb(slab, bvhNodes[leftIdx].boundsMinAndChild.xyz,
                                             bvhNodes[leftIdx].boundsMaxAndCount.xyz, tMin, maxT,
                                             tDummy);
                bool hitRight = intersectAabb(slab, bvhNodes[rightIdx].boundsMinAndChild.xyz,
                                              bvhNodes[rightIdx].boundsMaxAndCount.xyz, tMin, maxT,
                                              tDummy);
                if (hitLeft && hitRight) {
                    if (stackTop < 64) {
                        stackNode[stackTop++] = rightIdx;
                    }
                    nodeIdx = leftIdx;
                    continue;
                } else if (hitLeft) {
                    nodeIdx = leftIdx;
                    continue;
                } else if (hitRight) {
                    nodeIdx = rightIdx;
                    continue;
                }
            }

            if (stackTop == 0) {
                break;
            }
            nodeIdx = stackNode[--stackTop];
        }
        return false;
    }

    if (params.useHwRt != 0u) {
        return false;
    }

    RaySlabData slab = makeRaySlabData(testRay);
    for (uint i = 0u; i < params.objectCount; ++i) {
        float tNear = 0.0f;
        if (!intersectAabb(slab, objects[i].aabbMin.xyz, objects[i].aabbMax.xyz, tMin, maxT,
                           tNear)) {
            continue;
        }
        float hitT = 0.0f;
        bool ff = true;
        float2 hitUv = float2(0.0f);
        bool hitHasUv = false;
        if (intersectCompiledObjectShadow(objects[i], meshes, params.meshCount, testRay, tMin, maxT,
                                          false, hitT, ff, hitUv, hitHasUv)) {
            return true;
        }
    }
    return false;
}

static inline float3 traceShadow(const device GpuObject* objects,
                                 const device GpuBvhNode* bvhNodes,
                                 const device uint* bvhPrims, MeshBuffers meshes,
                                 TextureBuffers textures, constant GpuRenderParams& params,
                                 Ray shadowRay, float maxT,
                                 thread uint& rayCount RS_HWRT_PARAMS) {
    // Fast-path opaque shadows (including HW RT accept_any_intersection early exit) when no
    // transmissive glass shadows can occur.
    if (params.enableRefractions == 0u || params.hasTransmissiveObjects == 0u) {
        bool occluded = traceAnyHitOpaque(objects, bvhNodes, bvhPrims, meshes, params, shadowRay,
                                          kBaseRayBias, maxT, rayCount RS_HWRT_ARGS);
        return occluded ? float3(0.0f) : float3(1.0f);
    }

    ++rayCount;
    if (maxT <= kBaseRayBias) {
        return float3(1.0f);
    }

    float3 transmittance = float3(1.0f);
    int glassHits = 0;

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
    if (params.useHwRt != 0u) {
        float tCur = kBaseRayBias;
        for (int step = 0; step < kMaxGlassShadowInterfaces * 4; ++step) {
            float hitT = 0.0f;
            uint hitObjIdx = 0xFFFFFFFFu;
            bool ff = true;
            float2 hitUv = float2(0.0f);
            bool hitHasUv = false;
            if (!intersectHwMeshShadowClosest(hwTlas, hwInstanceToObj, objects, meshes, params,
                                              shadowRay, tCur, maxT, hitT, hitObjIdx, ff, hitUv,
                                              hitHasUv)) {
                break;
            }
            float trans = objects[hitObjIdx].emissionTrans.w;
            if (trans <= 1e-4f) {
                return float3(0.0f);
            }
            if (ff) {
                ++glassHits;
                if (glassHits > kMaxGlassShadowInterfaces) {
                    return float3(0.0f);
                }
                float3 shadowAlbedo = objects[hitObjIdx].albedoRefl.rgb;
                int albedoTexIdx = objects[hitObjIdx].meshAndTex0.y;
                if (hitHasUv && albedoTexIdx >= 0 && uint(albedoTexIdx) < params.textureCount) {
                    float4 texSample =
                        sampleTextureBilinear(albedoTexIdx, hitUv, textures, params.textureCount);
                    shadowAlbedo *= max(texSample.rgb, float3(0.0f));
                }
                float3 tint = clamp(shadowAlbedo, float3(0.08f), float3(1.0f));
                transmittance *= trans * tint;
                if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 1e-3f) {
                    return float3(0.0f);
                }
            }
            float stepBias = max(kBaseRayBias, hitT * 1e-4f);
            float nextT = hitT + stepBias;
            if (!(nextT > tCur) || nextT >= maxT) {
                break;
            }
            tCur = nextT;
        }
    }
#endif

    if (params.useBvh != 0u && params.bvhNodeCount > 0u) {
        RaySlabData slab = makeRaySlabData(shadowRay);
        uint stackNode[64];
        int stackTop = 0;
        float rootTNear = 0.0f;
        const device GpuBvhNode& root = bvhNodes[0];
        if (!intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz,
                           kBaseRayBias, maxT, rootTNear)) {
            return transmittance;
        }

        uint nodeIdx = 0u;
        for (;;) {
            const device GpuBvhNode& node = bvhNodes[nodeIdx];
            uint primCount = as_type<uint>(node.boundsMaxAndCount.w);
            uint firstOrRight = as_type<uint>(node.boundsMinAndChild.w);

            if (primCount > 0u) {
                for (uint i = 0u; i < primCount; ++i) {
                    uint objIdx = bvhPrims[firstOrRight + i];
                    float trans = objects[objIdx].emissionTrans.w;
                    bool isTransmissive = (trans > 1e-4f);
                    float hitT = 0.0f;
                    bool ff = true;
                    float2 hitUv = float2(0.0f);
                    bool hitHasUv = false;
                    if (intersectCompiledObjectShadow(objects[objIdx], meshes, params.meshCount,
                                                      shadowRay, kBaseRayBias, maxT, isTransmissive,
                                                      hitT, ff, hitUv, hitHasUv)) {
                        if (!isTransmissive) {
                            return float3(0.0f);
                        }
                        if (ff) {
                            ++glassHits;
                            if (glassHits > kMaxGlassShadowInterfaces) {
                                return float3(0.0f);
                            }
                            float3 shadowAlbedo = objects[objIdx].albedoRefl.rgb;
                            int albedoTexIdx = objects[objIdx].meshAndTex0.y;
                            if (hitHasUv && albedoTexIdx >= 0 &&
                                uint(albedoTexIdx) < params.textureCount) {
                                float4 texSample = sampleTextureBilinear(
                                    albedoTexIdx, hitUv, textures, params.textureCount);
                                shadowAlbedo *= max(texSample.rgb, float3(0.0f));
                            }
                            float3 tint = clamp(shadowAlbedo, float3(0.08f), float3(1.0f));
                            transmittance *= trans * tint;
                            if (max(transmittance.r, max(transmittance.g, transmittance.b)) <
                                1e-3f) {
                                return float3(0.0f);
                            }
                        }
                    }
                }
            } else {
                uint leftIdx = nodeIdx + 1u;
                uint rightIdx = firstOrRight;
                float tDummy = 0.0f;
                bool hitLeft = intersectAabb(slab, bvhNodes[leftIdx].boundsMinAndChild.xyz,
                                             bvhNodes[leftIdx].boundsMaxAndCount.xyz, kBaseRayBias,
                                             maxT, tDummy);
                bool hitRight = intersectAabb(slab, bvhNodes[rightIdx].boundsMinAndChild.xyz,
                                              bvhNodes[rightIdx].boundsMaxAndCount.xyz,
                                              kBaseRayBias, maxT, tDummy);
                if (hitLeft && hitRight) {
                    if (stackTop < 64) {
                        stackNode[stackTop++] = rightIdx;
                    }
                    nodeIdx = leftIdx;
                    continue;
                } else if (hitLeft) {
                    nodeIdx = leftIdx;
                    continue;
                } else if (hitRight) {
                    nodeIdx = rightIdx;
                    continue;
                }
            }

            if (stackTop == 0) {
                break;
            }
            nodeIdx = stackNode[--stackTop];
        }
        return transmittance;
    }

    if (params.useHwRt != 0u) {
        return transmittance;
    }

    RaySlabData slab = makeRaySlabData(shadowRay);
    for (uint i = 0u; i < params.objectCount; ++i) {
        float tNear = 0.0f;
        if (!intersectAabb(slab, objects[i].aabbMin.xyz, objects[i].aabbMax.xyz, kBaseRayBias, maxT,
                           tNear)) {
            continue;
        }
        float trans = objects[i].emissionTrans.w;
        bool isTransmissive = (trans > 1e-4f);
        float hitT = 0.0f;
        bool ff = true;
        float2 hitUv = float2(0.0f);
        bool hitHasUv = false;
        if (intersectCompiledObjectShadow(objects[i], meshes, params.meshCount, shadowRay,
                                          kBaseRayBias, maxT, isTransmissive, hitT, ff, hitUv,
                                          hitHasUv)) {
            if (!isTransmissive) {
                return float3(0.0f);
            }
            if (ff) {
                ++glassHits;
                if (glassHits > kMaxGlassShadowInterfaces) {
                    return float3(0.0f);
                }
                float3 shadowAlbedo = objects[i].albedoRefl.rgb;
                int albedoTexIdx = objects[i].meshAndTex0.y;
                if (hitHasUv && albedoTexIdx >= 0 && uint(albedoTexIdx) < params.textureCount) {
                    float4 texSample =
                        sampleTextureBilinear(albedoTexIdx, hitUv, textures, params.textureCount);
                    shadowAlbedo *= max(texSample.rgb, float3(0.0f));
                }
                float3 tint = clamp(shadowAlbedo, float3(0.08f), float3(1.0f));
                transmittance *= trans * tint;
                if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 1e-3f) {
                    return float3(0.0f);
                }
            }
        }
    }
    return transmittance;
}

// -----------------------------------------------------------------------------
// Sky / Environment Map, Iterative Whitted Shader, Tone Mapping, sRGB & Reconstruction
// -----------------------------------------------------------------------------

static inline float3 evaluateSky(float3 rayDir, constant GpuRenderParams& params,
                                 TextureBuffers textures) {
    if (params.enableFog != 0u && params.fogDensity > 0.0f) {
        return params.fogColor.rgb;
    }
    if (params.environmentTexIndex >= 0 &&
        uint(params.environmentTexIndex) < params.textureCount) {
        return sampleEnvironmentMap(rayDir, params.environmentRotationDeg,
                                    params.environmentTexIndex, params.environmentIntensity,
                                    textures, params.textureCount);
    }
    if (params.useSkyGradient == 0u) {
        return params.backgroundColor.rgb;
    }

    float3 groundColor = params.backgroundColor.rgb;
    float3 horizonColor = mix(groundColor, float3(0.32f, 0.38f, 0.48f), 0.65f);
    float3 zenithColor = float3(0.06f, 0.13f, 0.28f);

    float y = clamp(rayDir.y, -1.0f, 1.0f);
    float3 bg;
    if (y < 0.0f) {
        float t = clamp(-y * 3.0f, 0.0f, 1.0f);
        float smooth = t * t * (3.0f - 2.0f * t);
        bg = mix(horizonColor, groundColor, smooth);
    } else {
        float zenithT = (y <= 0.0f) ? 0.0f : pow(y, 0.55f);
        bg = mix(horizonColor, zenithColor, zenithT);
    }
    float horizonBand = exp(-abs(y) * 9.0f);
    return bg + float3(0.06f, 0.045f, 0.03f) * horizonBand;
}

static inline float3 offsetOriginForDir(float3 pos, float3 geomN, float rayBias, float3 dir,
                                        bool preferPositive) {
    float d = dot(dir, geomN);
    bool positive = preferPositive ? (d >= 0.0f) : (d > 0.0f);
    return positive ? (pos + geomN * rayBias) : (pos - geomN * rayBias);
}

struct RayWorkItem {
    float3 origin;
    float3 dir;
    float3 weight;
    uint depth;
    float throughput;
};

/// Single-scattering volumetric god-rays via stratified ray marching with Henyey-Greenstein phase,
/// camera/light exponential extinction, physical light attenuation, and glass-aware shadow rays.
static inline float3 evaluateVolumetricFog(
    const device GpuObject* objects, const device GpuLight* lights,
    const device GpuBvhNode* bvhNodes, const device uint* bvhPrims, MeshBuffers meshes,
    TextureBuffers textures, constant GpuRenderParams& params, Ray ray, float tStart, float tEnd,
    thread uint& rayCount, thread DistRng& rng RS_HWRT_PARAMS) {
    if (!(tEnd > tStart + 1e-4f) || params.fogSteps == 0u || params.lightCount == 0u) {
        return float3(0.0f);
    }

    uint steps = params.fogSteps;
    float dt = (tEnd - tStart) / float(steps);
    float fogDensity = params.fogDensity;
    float scatterScale = fogDensity * params.fogScatterStrength * dt;
    float3 inScatter = float3(0.0f);

    for (uint si = 0u; si < steps; ++si) {
        float jitter = distNextFloat(rng);
        float t = tStart + (float(si) + jitter) * dt;
        float3 p = ray.origin + ray.dir * t;
        float camT = exp(-fogDensity * (t - tStart));
        float3 stepScatter = float3(0.0f);

        for (uint li = 0u; li < params.lightCount; ++li) {
            const device GpuLight& light = lights[li];
            float3 L;
            float atten = 1.0f;
            float lightT = 1.0f;
            float shadowMaxT = kMaxRayT;

            if (light.posOrDir.w > 0.5f && light.posOrDir.w < 1.5f) {
                // Directional light
                L = safeNormalize(light.posOrDir.xyz, float3(0.0f, 1.0f, 0.0f));
                atten = 1.0f;
                lightT = 1.0f;
            } else {
                // Point (w == 0) or Area (w == 2) light
                float3 toLight = light.posOrDir.xyz - p;
                float distSq = dot(toLight, toLight);
                if (!isfinite(distSq) || distSq < 1e-10f) {
                    continue;
                }
                float dist = sqrt(distSq);
                L = toLight / dist;
                if (light.posOrDir.w > 1.5f) {
                    float cosLightRaw = dot(light.emitNormalAndArea.xyz, -L);
                    bool doubleSided = (light.radiance.w > 0.5f);
                    if (!doubleSided && cosLightRaw <= 1e-6f) {
                        continue;
                    }
                    float cosLight = doubleSided ? abs(cosLightRaw) : cosLightRaw;
                    if (cosLight <= 1e-6f) {
                        continue;
                    }
                    float safeArea = max(light.emitNormalAndArea.w, 1e-6f);
                    atten = (safeArea * cosLight) / max(distSq, 0.25f);
                } else {
                    atten = 1.0f / max(distSq, 0.25f);
                }
                lightT = exp(-fogDensity * dist);
                shadowMaxT = dist - 1e-3f;
            }

            float3 shadow = float3(1.0f);
            if (params.enableShadows != 0u && shadowMaxT > 1e-3f) {
                shadow = traceShadow(objects, bvhNodes, bvhPrims, meshes, textures, params,
                                     Ray{p, L}, shadowMaxT, rayCount RS_HWRT_ARGS);
                if (max(shadow.r, max(shadow.g, shadow.b)) <= 0.0f) {
                    continue;
                }
            }

            float phase = hgPhase(dot(ray.dir, L), params.fogAnisotropy);
            stepScatter += light.radiance.rgb * (atten * lightT * phase) * shadow;
        }

        inScatter += stepScatter * (camT * scatterScale);
    }

    return inScatter;
}

/// Iterative Cook-Porter-Carpenter (1984) Distributed Whitted shading (meshes + HW RT / BLAS,
/// surface textures, tangent-space normal mapping, HDRI environment maps, soft shadows, glossy
/// reflections & frosted glass, primary ray-traced AO, single-scattering volumetric god-rays,
/// Snell/Schlick refractions, TIR, hybrid glass+mirror, and transmissive shadows).
static inline float3 shadeRayIterative(const device GpuObject* objects,
                                       const device GpuLight* lights,
                                       const device GpuBvhNode* bvhNodes,
                                       const device uint* bvhPrims, MeshBuffers meshes,
                                       TextureBuffers textures, constant GpuRenderParams& params,
                                       Ray primaryRay, thread uint& rayCount,
                                       thread DistRng& rng RS_HWRT_PARAMS) {
    RayWorkItem stack[36];
    int stackTop = 0;
    stack[stackTop++] = {primaryRay.origin, primaryRay.dir, float3(1.0f), 0u, 1.0f};

    float3 accumColor = float3(0.0f);
    bool fogActive = (params.enableFog != 0u && params.fogDensity > 0.0f);
    bool volFogActive = (fogActive && params.enableVolumetricFog != 0u &&
                         params.fogScatterStrength > 0.0f && params.fogSteps > 0u &&
                         params.lightCount > 0u);

    while (stackTop > 0) {
        RayWorkItem item = stack[--stackTop];
        if (item.throughput < kMinThroughput) {
            continue;
        }

        Ray ray{item.origin, item.dir};
        SceneHit hit = traceClosest(objects, bvhNodes, bvhPrims, meshes, params, ray, kBaseRayBias,
                                    kMaxRayT, rayCount RS_HWRT_ARGS);
        if (!hit.hit) {
            accumColor += item.weight * evaluateSky(ray.dir, params, textures);
            if (item.depth == 0u && volFogActive) {
                float tStart = (params.isPerspective == 0u) ? max(0.0f, -params.orthoNear) : 0.0f;
                accumColor += evaluateVolumetricFog(objects, lights, bvhNodes, bvhPrims, meshes,
                                                    textures, params, ray, tStart, tStart + 80.0f,
                                                    rayCount, rng RS_HWRT_ARGS);
            }
            continue;
        }

        const device GpuObject& obj = objects[hit.objIndex];
        float3 albedo = obj.albedoRefl.rgb;
        float reflectivity = obj.albedoRefl.w;
        float3 specularColor = obj.specShininess.rgb;
        float shininess = obj.specShininess.w;
        float3 emission = obj.emissionTrans.rgb;
        float transmission = obj.emissionTrans.w;
        float metallic = obj.matParams.x;
        float ior = obj.matParams.y;
        float roughness = obj.matParams.z;
        float normalStrength = obj.matParams.w;

        int albedoTexIdx = obj.meshAndTex0.y;
        int normalTexIdx = obj.meshAndTex0.z;
        int mrTexIdx = obj.meshAndTex0.w;
        int emissiveTexIdx = obj.primAndTex1.x;

        float3 geomN = hit.geometricNormal;
        float3 N = hit.normal;
        float3 V = -ray.dir;

        if (hit.hasTexCoords) {
            if (albedoTexIdx >= 0 && uint(albedoTexIdx) < params.textureCount) {
                float4 albedoSample =
                    sampleTextureBilinear(albedoTexIdx, hit.texCoord, textures,
                                          params.textureCount);
                albedo *= max(albedoSample.rgb, float3(0.0f));
            }
            if (emissiveTexIdx >= 0 && uint(emissiveTexIdx) < params.textureCount) {
                float4 emissiveSample = sampleTextureBilinear(emissiveTexIdx, hit.texCoord,
                                                              textures, params.textureCount);
                emission *= max(emissiveSample.rgb, float3(0.0f));
            }
            if (mrTexIdx >= 0 && uint(mrTexIdx) < params.textureCount) {
                // glTF 2.0 metallic-roughness packing: G = roughness, B = metallic.
                float4 mr =
                    sampleTextureBilinear(mrTexIdx, hit.texCoord, textures, params.textureCount);
                float effRoughness = clamp(roughness * mr.g, 0.04f, 1.0f);
                float effMetallic = clamp(metallic * mr.b, 0.0f, 1.0f);
                float r2 = effRoughness * effRoughness;
                float r4 = r2 * r2;
                shininess = clamp(2.0f / max(r4, 0.004f) - 2.0f, 4.0f, 512.0f);
                roughness = effRoughness;
                metallic = effMetallic;
                reflectivity = max(reflectivity, effMetallic * (1.0f - effRoughness) * 0.85f);
            }
            if (normalTexIdx >= 0 && hit.hasTangents &&
                uint(normalTexIdx) < params.textureCount) {
                float3 nTex = sampleTextureBilinear(normalTexIdx, hit.texCoord, textures,
                                                    params.textureCount)
                                  .rgb;
                float3 tsN = nTex * 2.0f - float3(1.0f);
                tsN.x *= normalStrength;
                tsN.y *= normalStrength;
                float tsMax = maxAbsComponent(tsN);
                if (tsMax > 0.0f && isfinite(tsMax)) {
                    tsN = safeNormalize(tsN, float3(0.0f, 0.0f, 1.0f));
                    float3 T = hit.tangent.xyz;
                    float3 B = cross(N, T) * hit.tangent.w;
                    float3 perturbedRaw = T * tsN.x + B * tsN.y + N * tsN.z;
                    if (maxAbsComponent(perturbedRaw) > 0.0f) {
                        float3 perturbed = safeNormalize(perturbedRaw, N);
                        float dotGeom = dot(perturbed, geomN);
                        if (dotGeom < 0.05f) {
                            float3 safeRef = (dot(hit.normal, geomN) >= 0.05f) ? hit.normal : geomN;
                            float refDot = dot(safeRef, geomN);
                            float denom = refDot - dotGeom;
                            float alpha = (denom > 1e-5f)
                                              ? clamp((0.05f - dotGeom) / denom, 0.0f, 1.0f)
                                              : 1.0f;
                            perturbed = safeNormalize(mix(perturbed, safeRef, alpha), safeRef);
                        }
                        float dotRay = dot(perturbed, ray.dir);
                        if (dotRay > 0.0f) {
                            float refDotRay = dot(hit.normal, ray.dir);
                            float denom = dotRay - refDotRay;
                            float alpha =
                                (denom > 1e-5f) ? clamp(dotRay / denom, 0.0f, 1.0f) : 1.0f;
                            perturbed =
                                safeNormalize(mix(perturbed, hit.normal, alpha), hit.normal);
                        }
                        N = perturbed;
                    }
                }
            }
        }

        // Magnitude-scaled ray origin bias matching coordinate ULP scale (C3-025).
        float rayBias = kBaseRayBias * max(1.0f, maxAbsComponent(hit.position));

        bool isDielectric = (params.enableRefractions != 0u && transmission > 1e-4f);
        bool isInternalDielectricExit = isDielectric && !hit.frontFace;
        float effectiveTransmission = isDielectric ? transmission : 0.0f;

        // Exponential distance fog + optional single-scattering volumetric god-rays on primary
        // hits: skip on internal dielectric exits and remove orthoNear offset on ortho primaries.
        float fogFactor = 1.0f;
        if (fogActive && !isInternalDielectricExit) {
            float fogDist = hit.t;
            if (item.depth == 0u && params.isPerspective == 0u) {
                fogDist = max(0.0f, hit.t + params.orthoNear);
            }
            fogFactor = clamp(exp(-max(0.0f, fogDist * params.fogDensity)), 0.0f, 1.0f);
            accumColor += item.weight * ((1.0f - fogFactor) * params.fogColor.rgb);
            if (item.depth == 0u && volFogActive) {
                float tStart = (params.isPerspective == 0u) ? max(0.0f, -params.orthoNear) : 0.0f;
                float tEnd = min(hit.t, tStart + 80.0f);
                if (tEnd > tStart + 1e-4f) {
                    accumColor += evaluateVolumetricFog(objects, lights, bvhNodes, bvhPrims, meshes,
                                                        textures, params, ray, tStart, tEnd,
                                                        rayCount, rng RS_HWRT_ARGS);
                }
            }
        }
        float3 segWeight = item.weight * fogFactor;

        // Direct ambient + diffuse + specular (physically normalized to match Path Tracer CPU/Metal
        // photometric units: 1/d^2 Point/Area falloff, albedo/pi*(1-metallic) diffuse, and Schlick
        // Fresnel energy-conserving Blinn-Phong specular).
        float diffuseScale = (1.0f - metallic) * (1.0f - effectiveTransmission);
        float3 direct = float3(0.0f);
        if (!isInternalDielectricExit) {
            float ambStrength = max(params.ambientStrength, 0.0f);
            if (params.environmentTexIndex >= 0 &&
                uint(params.environmentTexIndex) < params.textureCount) {
                float3 envAmbient = sampleEnvironmentMap(N, params.environmentRotationDeg,
                                                         params.environmentTexIndex,
                                                         params.environmentIntensity, textures,
                                                         params.textureCount);
                direct = albedo * envAmbient * (ambStrength * diffuseScale);
            } else if (params.useSkyGradient != 0u &&
                       !(params.enableFog != 0u && params.fogDensity > 0.0f)) {
                float3 skyDir = float3(0.0f, clamp(N.y * 0.5f, -1.0f, 1.0f), 0.0f);
                float3 skyHemisphere = evaluateSky(skyDir, params, textures);
                constexpr float kDefaultAmbientScale = 1.0f / 0.12f;
                direct = albedo * skyHemisphere * (ambStrength * kDefaultAmbientScale * diffuseScale);
            } else {
                direct = albedo * (ambStrength * diffuseScale);
            }

            // Ray-Traced Ambient Occlusion (strictly primary hits, zero diffuse GI recursion).
            if (params.enableAmbientOcclusion != 0u && item.depth == 0u && ambStrength > 0.0f &&
                params.aoStrength > 0.0f && params.aoRadius > 0.0f && params.aoSamples > 0u) {
                float3 aoBasisU, aoBasisV;
                buildOrthonormalBasis(N, aoBasisU, aoBasisV);
                float3 aoOrigin = hit.position + geomN * rayBias;
                uint occluded = 0u;
                uint aoCount = params.aoSamples;
                for (uint ai = 0u; ai < aoCount; ++ai) {
                    float u1 = distNextFloat(rng);
                    float u2 = distNextFloat(rng);
                    float r = sqrt(u1);
                    float phi = kTwoPi * u2;
                    float z = sqrt(max(0.0f, 1.0f - u1));
                    float3 aoDir = safeNormalize(
                        aoBasisU * (r * cos(phi)) + aoBasisV * (r * sin(phi)) + N * z, N);
                    float aoGeomDot = dot(aoDir, geomN);
                    if (aoGeomDot <= 1e-3f) {
                        aoDir = safeNormalize(aoDir + geomN * (0.05f - aoGeomDot), geomN);
                    }
                    if (traceAnyHitOpaque(objects, bvhNodes, bvhPrims, meshes, params,
                                          Ray{aoOrigin, aoDir}, kBaseRayBias, params.aoRadius,
                                          rayCount RS_HWRT_ARGS)) {
                        ++occluded;
                    }
                }
                float aoFactor = 1.0f - params.aoStrength * (float(occluded) / float(aoCount));
                direct *= clamp(aoFactor, 0.0f, 1.0f);
            }

            for (uint li = 0u; li < params.lightCount; ++li) {
                const device GpuLight& light = lights[li];
                float3 L;
                float atten = 1.0f;
                float shadowMaxT = kMaxRayT;

                if (light.posOrDir.w > 0.5f && light.posOrDir.w < 1.5f) {
                    // Directional light (optional uniform cone sampling for sun disk soft shadows)
                    float3 baseDir = safeNormalize(light.posOrDir.xyz, float3(0.0f, 1.0f, 0.0f));
                    float angRad = light.axisVAndHeight.w;
                    if (params.enableSoftShadows != 0u && angRad > 1e-5f) {
                        float cosMax = cos(clamp(angRad, 0.0f, 0.49f * kPi));
                        float u1 = distNextFloat(rng);
                        float u2 = distNextFloat(rng);
                        float cosAlpha = 1.0f - u1 * (1.0f - cosMax);
                        float sinAlpha = sqrt(max(0.0f, 1.0f - cosAlpha * cosAlpha));
                        float phi = kTwoPi * u2;
                        float3 lu, lv;
                        buildOrthonormalBasis(baseDir, lu, lv);
                        L = safeNormalize(lu * (cos(phi) * sinAlpha) + lv * (sin(phi) * sinAlpha) +
                                              baseDir * cosAlpha,
                                          baseDir);
                    } else {
                        L = baseDir;
                    }
                } else if (light.posOrDir.w > 1.5f) {
                    // Area light (optional uniform rectangular surface jitter for soft shadows)
                    float3 samplePos = light.posOrDir.xyz;
                    if (params.enableSoftShadows != 0u) {
                        float su = distNextFloat(rng) - 0.5f;
                        float sv = distNextFloat(rng) - 0.5f;
                        samplePos = light.posOrDir.xyz +
                                    light.axisUAndWidth.xyz * (su * light.axisUAndWidth.w) +
                                    light.axisVAndHeight.xyz * (sv * light.axisVAndHeight.w);
                    }
                    float3 toLight = samplePos - hit.position;
                    float distSq = dot(toLight, toLight);
                    if (!isfinite(distSq) || distSq < 1e-10f) {
                        continue;
                    }
                    float dist = sqrt(distSq);
                    L = toLight / dist;
                    float cosLightRaw = dot(light.emitNormalAndArea.xyz, -L);
                    bool doubleSided = (light.radiance.w > 0.5f);
                    if (!doubleSided && cosLightRaw <= 1e-6f) {
                        continue;
                    }
                    float cosLight = doubleSided ? abs(cosLightRaw) : cosLightRaw;
                    if (cosLight <= 1e-6f) {
                        continue;
                    }
                    float safeArea = max(light.emitNormalAndArea.w, 1e-6f);
                    atten = (safeArea * cosLight) / max(distSq, 1e-4f);
                    shadowMaxT = dist - rayBias;
                } else {
                    // Point light (optional concentric disk jitter over emitter radius)
                    float3 samplePos = light.posOrDir.xyz;
                    float radius = light.axisUAndWidth.w;
                    if (params.enableSoftShadows != 0u && radius > 1e-4f) {
                        float3 toCenter = light.posOrDir.xyz - hit.position;
                        float centerDistSq = dot(toCenter, toCenter);
                        if (!isfinite(centerDistSq) || centerDistSq < 1e-10f) {
                            continue;
                        }
                        float3 centerDir = toCenter * rsqrt(centerDistSq);
                        float3 lu, lv;
                        buildOrthonormalBasis(centerDir, lu, lv);
                        float u1 = distNextFloat(rng);
                        float u2 = distNextFloat(rng);
                        float2 d = sampleConcentricDisk(float2(u1, u2)) * radius;
                        samplePos = light.posOrDir.xyz + lu * d.x + lv * d.y;
                    }
                    float3 toLight = samplePos - hit.position;
                    float distSq = dot(toLight, toLight);
                    if (!isfinite(distSq) || distSq < 1e-10f) {
                        continue;
                    }
                    float dist = sqrt(distSq);
                    L = toLight / dist;
                    atten = 1.0f / max(distSq, 1e-4f);
                    shadowMaxT = dist - rayBias;
                }

                // Guard normal-mapped lighting against crossing below geometric hemisphere.
                float ndotl = dot(N, L);
                if (ndotl <= 0.0f || dot(geomN, L) <= 0.0f) {
                    continue;
                }

                float3 shadow = float3(1.0f);
                if (params.enableShadows != 0u && shadowMaxT > kBaseRayBias) {
                    float3 shadowOrigin = offsetOriginForDir(hit.position, geomN, rayBias, L, true);
                    shadow = traceShadow(objects, bvhNodes, bvhPrims, meshes, textures, params,
                                         Ray{shadowOrigin, L}, shadowMaxT, rayCount RS_HWRT_ARGS);
                    if (max(shadow.r, max(shadow.g, shadow.b)) <= 0.0f) {
                        continue;
                    }
                }

                float3 irradiance = light.radiance.rgb * (atten * ndotl) * shadow;
                float3 diffuse = albedo * (kInvPi * diffuseScale);

                float3 specular = float3(0.0f);
                float3 halfVec = L + V;
                float halfLenSq = dot(halfVec, halfVec);
                if (halfLenSq > 1e-10f) {
                    float3 H = safeNormalize(halfVec, N);
                    float ndoth = max(dot(N, H), 0.0f);
                    if (ndoth > 0.0f) {
                        float specPow = pow(ndoth, shininess);
                        float vDotH = clamp(dot(V, H), 0.0f, 1.0f);
                        float omv = 1.0f - vDotH;
                        float omv2 = omv * omv;
                        float omv5 = omv2 * omv2 * omv;
                        float3 f0 = mix(0.04f * specularColor, albedo, metallic);
                        float3 fresnel = f0 + (float3(1.0f) - f0) * omv5;
                        float specNorm = (shininess + 8.0f) * (kInvPi * 0.125f);
                        specular = fresnel * (specNorm * specPow);
                    }
                }

                direct += (diffuse + specular) * irradiance;
            }
        }

        // Direct + emission contribution algebraically matching recursive Whitted mix order:
        // 1) color = direct
        // 2) if (isDielectric) color = isInternal ? glassColor : color + glassColor * effTrans
        // 3) if (enableRefl && !isInternal && mirrorWeight > 1e-4)
        //    color = color * (1 - mirrorWeight) + refl * (mirrorWeight * mirrorTint)
        // 4) if (!isInternal) color += emission
        float cosV = clamp(dot(V, N), 0.0f, 1.0f);
        float omv = 1.0f - cosV;
        float omv2 = omv * omv;
        float omv5 = omv2 * omv2 * omv;
        float dielectricBase =
            reflectivity * clamp(0.14f + 0.86f * reflectivity * reflectivity, 0.0f, 1.0f);
        float dielectricReflectivity = dielectricBase + (reflectivity - dielectricBase) * omv5;
        float metalReflectivity = max(reflectivity, metallic * (1.0f - 0.5f * roughness));
        float effectiveReflectivity = mix(dielectricReflectivity, metalReflectivity, metallic);
        float mirrorWeight =
            (!isInternalDielectricExit && params.enableReflections != 0u &&
             item.depth < params.maxDepth)
                ? (effectiveReflectivity * (1.0f - effectiveTransmission))
                : 0.0f;
        bool hasMirror = (mirrorWeight > 1e-4f);
        float mirrorScale = hasMirror ? (1.0f - mirrorWeight) : 1.0f;
        float3 mirrorTint = mix(float3(1.0f), albedo, metallic);

        float directScale = isInternalDielectricExit ? 0.0f : 1.0f;
        float3 surfEmission = isInternalDielectricExit ? float3(0.0f) : emission;
        accumColor += segWeight * (direct * (directScale * mirrorScale) + surfEmission);

        if (item.depth < params.maxDepth) {
            float3 reflWeightColor = hasMirror ? (mirrorWeight * mirrorTint) : float3(0.0f);

            if (isDielectric) {
                float eta = hit.frontFace ? (1.0f / ior) : ior;
                float cosI = clamp(dot(V, N), 0.0f, 1.0f);
                float sin2T = eta * eta * max(0.0f, 1.0f - cosI * cosI);
                float glassMixWeight =
                    (isInternalDielectricExit ? 1.0f : effectiveTransmission) * mirrorScale;

                if (sin2T > 1.0f) {
                    // Total Internal Reflection
                    if (params.enableReflections != 0u) {
                        reflWeightColor += float3(glassMixWeight);
                    }
                } else {
                    float cosT = sqrt(max(0.0f, 1.0f - sin2T));
                    float cosFresnel = hit.frontFace ? cosI : cosT;
                    float f0Root = (1.0f - ior) / (1.0f + ior);
                    float f0 = f0Root * f0Root;
                    float omc = 1.0f - cosFresnel;
                    float omc2 = omc * omc;
                    float fresnel = f0 + (1.0f - f0) * (omc2 * omc2 * omc);

                    float3 glassTint =
                        hit.frontFace ? mix(float3(1.0f), albedo, 0.25f) : float3(1.0f);
                    float refrFactor = (params.enableReflections != 0u) ? (1.0f - fresnel) : 1.0f;
                    // Align refraction throughput pruning with actual composition weight (C3-017).
                    float refrWeightScalar = glassMixWeight * refrFactor;
                    float3 refrWeight = segWeight * refrWeightScalar * glassTint;
                    float refrThroughput = item.throughput * refrWeightScalar;

                    if (refrThroughput >= kMinThroughput && stackTop < 36) {
                        // Normalize refracted ray & keep in transmitted geometric hemisphere
                        // (C3-024, C3-032).
                        float3 refractDir =
                            safeNormalize(eta * ray.dir + (eta * cosI - cosT) * N, ray.dir);
                        if (dot(refractDir, geomN) >= -1e-4f) {
                            float3 proj = refractDir - (dot(refractDir, geomN) + 1e-3f) * geomN;
                            refractDir = safeNormalize(proj, ray.dir);
                        }
                        if (params.enableGlossyReflRefr != 0u && roughness > 0.01f) {
                            refractDir =
                                perturbDirectionGlossy(refractDir, geomN, roughness, false, rng);
                        }
                        float3 refrOrigin =
                            offsetOriginForDir(hit.position, geomN, rayBias, refractDir, false);
                        stack[stackTop++] = {refrOrigin, refractDir, refrWeight, item.depth + 1u,
                                             refrThroughput};
                    }

                    if (params.enableReflections != 0u) {
                        reflWeightColor += float3(glassMixWeight * fresnel);
                    }
                }
            }

            // Align reflection throughput pruning with actual combined composition weight (C3-017).
            float reflWeightMax = max(reflWeightColor.r, max(reflWeightColor.g, reflWeightColor.b));
            if (params.enableReflections != 0u && reflWeightMax > 1e-6f &&
                stackTop < 36) {
                float nextThroughput = item.throughput * reflWeightMax;
                if (nextThroughput >= kMinThroughput) {
                    // Normalize reflected ray & prevent normal-mapped reflections from crossing
                    // below the geometric surface hemisphere (C3-024, C3-032).
                    float3 geomRefl = safeNormalize(reflect(ray.dir, geomN), geomN);
                    float3 reflectDir = safeNormalize(reflect(ray.dir, N), geomRefl);
                    if (dot(reflectDir, geomN) <= 1e-4f) {
                        float3 proj = reflectDir - (dot(reflectDir, geomN) - 1e-3f) * geomN;
                        reflectDir = safeNormalize(proj, geomRefl);
                        if (dot(reflectDir, geomN) <= 0.0f) {
                            reflectDir = geomRefl;
                        }
                    }
                    if (params.enableGlossyReflRefr != 0u && roughness > 0.01f) {
                        reflectDir =
                            perturbDirectionGlossy(reflectDir, geomN, roughness, true, rng);
                    }
                    float3 reflOrigin =
                        offsetOriginForDir(hit.position, geomN, rayBias, reflectDir, true);
                    stack[stackTop++] = {reflOrigin, reflectDir, segWeight * reflWeightColor,
                                         item.depth + 1u, nextThroughput};
                }
            }
        }
    }

    return accumColor;
}

static inline float rec709Luminance(float3 rgb) {
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}

static inline float3 evaluateSampleHeatmap(float ratio) {
    float t = clamp(ratio, 0.0f, 1.0f);
    const float3 kNavy = float3(0.04f, 0.08f, 0.25f);
    const float3 kCyan = float3(0.05f, 0.55f, 0.75f);
    const float3 kGold = float3(0.95f, 0.75f, 0.10f);
    const float3 kCrimson = float3(0.95f, 0.15f, 0.12f);

    if (t <= 0.35f) {
        return mix(kNavy, kCyan, t / 0.35f);
    }
    if (t <= 0.70f) {
        return mix(kCyan, kGold, (t - 0.35f) / 0.35f);
    }
    return mix(kGold, kCrimson, (t - 0.70f) / 0.30f);
}

static inline float3 acesFilmic(float3 x) {
    float3 safe = min(max(x, float3(0.0f)), float3(1e6f));
    float3 num = safe * (2.51f * safe + 0.03f);
    float3 den = safe * (2.43f * safe + 0.59f) + 0.14f;
    return clamp(num / den, float3(0.0f), float3(1.0f));
}

static inline uchar linearToSrgb8(float v) {
    if (!isfinite(v) || v <= 0.0f) {
        return 0;
    }
    if (v >= 1.0f) {
        return 255;
    }
    float srgb = (v <= 0.0031308f) ? (12.92f * v) : (1.055f * pow(v, 1.0f / 2.4f) - 0.055f);
    return uchar(clamp(rint(srgb * 255.0f), 0.0f, 255.0f));
}

static inline uchar4 encodeRgba8(float3 linearRgb, float exposure, uint aces) {
    float3 c = float3(isfinite(linearRgb.r) ? max(linearRgb.r, 0.0f) : 0.0f,
                      isfinite(linearRgb.g) ? max(linearRgb.g, 0.0f) : 0.0f,
                      isfinite(linearRgb.b) ? max(linearRgb.b, 0.0f) : 0.0f);
    c *= exposure;
    if (aces != 0u) {
        c = acesFilmic(c);
    }
    return uchar4(linearToSrgb8(c.r), linearToSrgb8(c.g), linearToSrgb8(c.b), 255);
}

static inline float evalFilter1D(uint filterType, float d, float radius) {
    float ad = abs(d);
    if (filterType == kFilterBox) {
        return (ad <= 0.5f) ? 1.0f : 0.0f;
    }
    if (ad >= radius) {
        return 0.0f;
    }
    float t = ad / radius;
    if (filterType == kFilterTent) {
        return max(0.0f, 1.0f - t);
    }
    if (filterType == kFilterGaussian) {
        return max(0.0f, exp(-4.0f * t * t) - exp(-4.0f));
    }
    if (filterType == kFilterBlackmanHarris) {
        float w = 0.35875f + 0.48829f * cos(kPi * t) + 0.14128f * cos(2.0f * kPi * t) +
                  0.01168f * cos(3.0f * kPi * t);
        return max(0.0f, w);
    }
    // Mitchell-Netravali (B = 1/3, C = 1/3)
    const float kB = 1.0f / 3.0f;
    const float kC = 1.0f / 3.0f;
    float x = 2.0f * t;
    float x2 = x * x;
    float x3 = x2 * x;
    if (x < 1.0f) {
        return ((12.0f - 9.0f * kB - 6.0f * kC) * x3 +
                (-18.0f + 12.0f * kB + 6.0f * kC) * x2 + (6.0f - 2.0f * kB)) *
               (1.0f / 6.0f);
    }
    if (x < 2.0f) {
        return ((-kB - 6.0f * kC) * x3 + (6.0f * kB + 30.0f * kC) * x2 +
                (-12.0f * kB - 48.0f * kC) * x + (8.0f * kB + 24.0f * kC)) *
               (1.0f / 6.0f);
    }
    return 0.0f;
}

/// Integrates the continuous 1D reconstruction filter over source pixel interval
/// [offset - 0.5, offset + 0.5] via 8-point midpoint quadrature (exact analytical expectation of
/// CPU subpixel splatting — eliminates Mitchell unsharp-mask ringing at radius 1.5 and fixes
/// radius <= 1.0 no-op degeneracy, C3-008).
static inline float evalPixelBoxFiltered1D(uint filterType, int offset, float radius) {
    const int kQuadSteps = 8;
    const float step = 1.0f / float(kQuadSteps);
    float sum = 0.0f;
    float base = float(offset) - 0.5f + 0.5f * step;
    for (int i = 0; i < kQuadSteps; ++i) {
        sum += evalFilter1D(filterType, base + float(i) * step, radius);
    }
    return sum * step;
}

// -----------------------------------------------------------------------------
// Kernel 1: Primary Trace + Adaptive Sampling + Direct Preview/Resolve
// -----------------------------------------------------------------------------

kernel void whittedTraceKernel(
    const device GpuObject* objects [[buffer(0)]],
    const device GpuLight* lights [[buffer(1)]],
    const device GpuBvhNode* bvhNodes [[buffer(2)]],
    const device uint* bvhPrims [[buffer(3)]],
    constant GpuRenderParams& params [[buffer(4)]],
    device float4* hdrAccum [[buffer(5)]],
    device packed_float3* outLinear [[buffer(6)]],
    device uchar4* outRgba8 [[buffer(7)]],
    device GpuCounters* counters [[buffer(8)]],
    const device GpuMeshDesc* meshDescs [[buffer(9)]],
    const device GpuMeshVertex* meshVertices [[buffer(10)]],
    const device uint* meshIndices [[buffer(11)]],
    const device GpuBvhNode* blasNodes [[buffer(12)]],
    const device uint* blasPrims [[buffer(13)]],
    const device GpuTextureDesc* texDescs [[buffer(14)]],
    const device uint* texLdrPixels [[buffer(15)]],
    const device float4* texHdrPixels [[buffer(16)]],
    const device uint* progressiveCells [[buffer(17)]],
#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
    instance_acceleration_structure hwTlas [[buffer(18)]],
    const device uint* hwInstanceToObj [[buffer(19)]],
#endif
    uint2 gid [[thread_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]]) {

    MeshBuffers meshes{meshDescs, meshVertices, meshIndices, blasNodes, blasPrims};
    TextureBuffers textures{texDescs, texLdrPixels, texHdrPixels};

    uint localRays = 0u;
    uint localSamples = 0u;

    if (gid.x < params.width && gid.y < params.stripHeight) {
        uint px = gid.x;
        uint py = params.stripY + gid.y;

        uint pixelHash = pcgHash(px ^ pcgHash(py + 0x9E3779B9u));
        float2 cpShift = float2(uintToUnitFloat(pixelHash),
                                uintToUnitFloat(pcgHash(pixelHash + 0x85EBCA6Bu)));

        uint gridDimX = max(1u, params.gridDim);
        uint gridDimY = max(1u, params.gridDimY);
        uint2 gridShift = uint2(pixelHash % gridDimX, pcgHash(pixelHash + 0x517CC1B7u) % gridDimY);

        // Independent per-pixel lens hash offset for decorrelated 4D DoF sampling (C3-019).
        uint lensSeed = pcgHash(px ^ pcgHash(py + 0x27D4EB2Du) ^ pcgHash(kLensSeedOffset));
        float2 lensShift =
            float2(uintToUnitFloat(lensSeed), uintToUnitFloat(pcgHash(lensSeed + 0x85EBCA6Bu)));

        float3 colorSum = float3(0.0f);
        uint validSamples = 0u;
        uint samplesTaken = 0u;
        uint lumCount = 0u;
        float lumMean = 0.0f;
        float lumM2 = 0.0f;

        uint maxSpp = params.spp;
        for (uint s = 0u; s < maxSpp; ++s) {
            // Handle spp == 1 && dofActive identically to WhittedCpuEngine (C3-018).
            float2 sub =
                (maxSpp == 1u && params.dofActive == 0u)
                    ? float2(0.5f, 0.5f)
                    : generatePixelSample(params.samplePattern, s, gridDimX, gridDimY, cpShift,
                                          gridShift, pixelHash, progressiveCells);
            float sx = float(px) + sub.x;
            float sy = float(py) + sub.y;

            Ray primary;
            if (params.isPerspective != 0u) {
                primary.origin = params.camOrigin.xyz;
                primary.dir = safeNormalize(params.camTopLeft.xyz + sx * params.camStepU.xyz +
                                                sy * params.camStepV.xyz,
                                            params.camForward.xyz);
            } else {
                primary.origin =
                    params.camTopLeft.xyz + sx * params.camStepU.xyz + sy * params.camStepV.xyz;
                primary.dir = safeNormalize(params.camForward.xyz, float3(0.0f, 0.0f, -1.0f));
            }

            if (params.dofActive != 0u) {
                float2 lensU = sampleLens2D(s, lensShift);
                float2 disk = sampleConcentricDisk(lensU);
                float cosAngle = max(dot(primary.dir, params.camForward.xyz), 1e-4f);
                float3 focalPoint =
                    primary.origin + primary.dir * (params.focusDistance / cosAngle);
                float3 lensOffset =
                    (disk.x * params.camRight.xyz + disk.y * params.camUp.xyz) * params.aperture;
                float3 dofOrigin = primary.origin + lensOffset;
                primary.origin = dofOrigin;
                primary.dir = safeNormalize(focalPoint - dofOrigin, primary.dir);
            }

            DistRng rng = makeDistRng(px, py, s);
            float3 sampleColor =
                shadeRayIterative(objects, lights, bvhNodes, bvhPrims, meshes, textures, params,
                                  primary, localRays, rng RS_HWRT_ARGS);
            ++samplesTaken;

            if (isfinite(sampleColor.r) && isfinite(sampleColor.g) && isfinite(sampleColor.b)) {
                float3 clamped = clamp(sampleColor, float3(0.0f), float3(kMaxSampleRadiance));
                colorSum += clamped;
                ++validSamples;

                if (params.adaptiveActive != 0u) {
                    float lum = rec709Luminance(clamped);
                    ++lumCount;
                    float delta = lum - lumMean;
                    lumMean += delta / float(lumCount);
                    float delta2 = lum - lumMean;
                    lumM2 += delta * delta2;
                }
            }

            if (params.adaptiveActive != 0u && samplesTaken >= params.minAdaptiveSamples &&
                samplesTaken < maxSpp &&
                ((samplesTaken - params.minAdaptiveSamples) % 4u) == 0u && lumCount >= 2u) {
                float variance = max(lumM2 / float(lumCount - 1u), 0.0f);
                float scaledThresh = params.adaptiveThreshold * max(lumMean, 0.05f);
                if (variance < scaledThresh * scaledThresh * float(lumCount)) {
                    break;
                }
            }
        }

        localSamples = samplesTaken;
        float3 finalLinear =
            (validSamples > 0u) ? (colorSum / float(validSamples)) : float3(0.0f);
        if (params.showSampleHeatmap != 0u) {
            finalLinear = evaluateSampleHeatmap(float(samplesTaken) / float(max(maxSpp, 1u)));
        }

        // Only write to full-frame hdrAccum when a reconstruction filter pass follows (C3-012).
        if (params.directResolve == 0u) {
            uint fullIdx = py * params.width + px;
            hdrAccum[fullIdx] = float4(finalLinear, float(samplesTaken));
        }

        // Write strip output directly (final output if directResolve != 0, live preview otherwise).
        uint stripIdx = gid.y * params.width + px;
        outLinear[stripIdx] = packed_float3(finalLinear);
        outRgba8[stripIdx] = encodeRgba8(finalLinear, params.exposure, params.acesToneMap);
    }

    // Reduce ray & sample counters across the 32-wide Apple Silicon SIMD-group into 64-bit
    // carry-checked atomics (immune to 32-bit overflow even on huge strips, C3-011).
    uint groupRays = simd_sum(localRays);
    uint groupSamples = simd_sum(localSamples);
    if (simdLane == 0u) {
        if (groupRays > 0u) {
            uint prevRays =
                atomic_fetch_add_explicit(&counters->stripRaysLo, groupRays, memory_order_relaxed);
            if (prevRays > 0xFFFFFFFFu - groupRays) {
                atomic_fetch_add_explicit(&counters->stripRaysHi, 1u, memory_order_relaxed);
            }
        }
        if (groupSamples > 0u) {
            uint prevSamples = atomic_fetch_add_explicit(&counters->stripSamplesLo, groupSamples,
                                                         memory_order_relaxed);
            if (prevSamples > 0xFFFFFFFFu - groupSamples) {
                atomic_fetch_add_explicit(&counters->stripSamplesHi, 1u, memory_order_relaxed);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Full-Frame Separable 2D Reconstruction Filter Resolve (Zero Seams)
// -----------------------------------------------------------------------------

kernel void whittedFilterResolveKernel(
    const device float4* hdrAccum [[buffer(0)]],
    constant GpuRenderParams& params [[buffer(1)]],
    device packed_float3* outLinear [[buffer(2)]],
    device uchar4* outRgba8 [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {

    if (gid.x >= params.width || gid.y >= params.stripHeight) {
        return;
    }

    int px = int(gid.x);
    int py = int(params.stripY + gid.y);
    int w = int(params.width);
    int h = int(params.height);
    float radius = params.filterRadius;
    // Pixel support [offset - 0.5, offset + 0.5] overlaps (-radius, +radius) when
    // |offset| < radius + 0.5.
    int rInt = clamp(int(ceil(radius + 0.5f)) - 1, 0, 3);

    float w1d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k <= rInt; ++k) {
        w1d[k] = evalPixelBoxFiltered1D(params.filterType, k, radius);
    }

    float3 sumRgb = float3(0.0f);
    float sumW = 0.0f;

    for (int dy = -rInt; dy <= rInt; ++dy) {
        int ny = py + dy;
        if (ny < 0 || ny >= h) {
            continue;
        }
        float wy = w1d[abs(dy)];
        if (wy == 0.0f) {
            continue;
        }
        int rowOffset = ny * w;
        for (int dx = -rInt; dx <= rInt; ++dx) {
            int nx = px + dx;
            if (nx < 0 || nx >= w) {
                continue;
            }
            float wx = w1d[abs(dx)];
            float weight = wx * wy;
            if (weight == 0.0f) {
                continue;
            }
            float3 sampleRgb = hdrAccum[rowOffset + nx].rgb;
            if (isfinite(sampleRgb.r) && isfinite(sampleRgb.g) && isfinite(sampleRgb.b)) {
                sumRgb += sampleRgb * weight;
                sumW += weight;
            }
        }
    }

    float3 rawCenter = hdrAccum[py * w + px].rgb;
    float3 centerRgb = float3(isfinite(rawCenter.r) ? max(rawCenter.r, 0.0f) : 0.0f,
                              isfinite(rawCenter.g) ? max(rawCenter.g, 0.0f) : 0.0f,
                              isfinite(rawCenter.b) ? max(rawCenter.b, 0.0f) : 0.0f);
    float3 resolved = (isfinite(sumW) && sumW > 1e-4f) ? max(sumRgb / sumW, float3(0.0f))
                                                       : centerRgb;
    uint stripIdx = gid.y * params.width + gid.x;
    outLinear[stripIdx] = packed_float3(resolved);
    outRgba8[stripIdx] = encodeRgba8(resolved, params.exposure, params.acesToneMap);
}
