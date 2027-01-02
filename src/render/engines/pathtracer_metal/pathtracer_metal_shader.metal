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
// Shared Host <-> GPU Packed Structures (strictly 16-byte aligned, verified parity)
// -----------------------------------------------------------------------------

struct GpuPtObject {
    float4 invRow0;           // xyz = invLinear row 0, w = invTranslation.x
    float4 invRow1;           // xyz = invLinear row 1, w = invTranslation.y
    float4 invRow2;           // xyz = invLinear row 2, w = invTranslation.z
    float4 normRow0;          // xyz = normalMatrix row 0, w = opacity
    float4 normRow1;          // xyz = normalMatrix row 1, w = alphaCutoff
    float4 normRow2;          // xyz = normalMatrix row 2, w = subsurfaceAnisotropy ([-0.9, 0.9])
    float4 modelRow0;         // xyz = modelMatrix row 0 (for local->world tangent transform)
    float4 modelRow1;         // xyz = modelMatrix row 1
    float4 modelRow2;         // xyz = modelMatrix row 2
    float4 aabbMin;           // xyz = world AABB min, w = dispersion ([0, 5.0])
    float4 aabbMax;           // xyz = world AABB max, w = float(mediumPriority) ([-100, 100])
    float4 albedoMetallic;    // rgb = albedo, w = metallic
    float4 emissionRoughness; // rgb = emission, w = roughness
    float4 pbrParams;         // x = transmission, y = ior, z = anisotropy, w = anisotropyRotRad
    float4 coatParams;        // x = clearcoat, y = clearcoatRoughness, z = normalStrength, w = emissiveStrength
    float4 volumeParams;      // rgb = volumeAttenuationColor, w = volumeAttenuationDistance
    int4 meshAndTex0;         // x = meshIndex, y = albedoTex, z = normalTex, w = mrTex
    int4 primAndTex1;         // x = emissiveTex, y = primitiveType, z = emissiveOffset, w = alphaMode
    float4 sheenParams;       // rgb = sheenColor ([0, 1]), w = sheenRoughness ([0.01, 1])
    float4 iridescenceParams; // x = iridescence ([0, 1]), y = iridescenceIor ([1, 3]), z = thickMin ([0, 2000]), w = thickMax ([0, 2000])
    int4 tex2;                // x = sheenColorTex, y = sheenRoughnessTex, z = iridescenceTex, w = iridescenceThicknessTex
    float4 sssParams;         // xyz = subsurfaceRadius ([0.001, 100]), w = subsurfaceWeight ([0, 1])
};
static_assert(sizeof(GpuPtObject) == 352, "GpuPtObject must match C++ layout (352 bytes)");

struct GpuEmissiveEmitter {
    uint objectIndex;
    uint triangleIndex;
    float pmf;
    float invAreaOrScale;
};
static_assert(sizeof(GpuEmissiveEmitter) == 16,
              "GpuEmissiveEmitter must match C++ layout (16 bytes)");

struct GpuCausticPhoton {
    float4 posAndPad;    // xyz = world position, w = 0
    float4 fluxAndPad;   // rgb = radiant flux (Watts), w = 0
    float4 normalAndPad; // xyz = receiver geometric normal (unit), w = 0
};
static_assert(sizeof(GpuCausticPhoton) == 48,
              "GpuCausticPhoton must match C++ CausticPhoton layout (48 bytes)");

struct GpuGuidingCell {
    float cdf[65]; // monotonic in [0, 1], cdf[0] = 0, cdf[64] = 1
    uint valid;    // 1 iff cell collected positive indirect radiance
    uint pad0;
    uint pad1;
};
static_assert(sizeof(GpuGuidingCell) == 272,
              "GpuGuidingCell must match C++ GuidingCell layout (272 bytes)");

struct GpuPtLight {
    float4 posAndType;       // xyz = position, w = type (0 = Point, 1 = Directional, 2 = Area)
    float4 dirAndRadius;     // xyz = dirToLight (Dir) / emitNormal (Area), w = radius (Point) / angularRadiusRad (Dir)
    float4 axisUAndWidth;    // xyz = axisU (Area), w = width (Area)
    float4 axisVAndHeight;   // xyz = axisV (Area), w = height (Area)
    float4 radianceAndFlags; // rgb = radiance, w = doubleSided ? 1.0 : 0.0
};
static_assert(sizeof(GpuPtLight) == 80, "GpuPtLight must match C++ layout (80 bytes)");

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

struct GpuPtRenderParams {
    uint width;
    uint height;
    uint stripY;
    uint stripHeight;

    uint sampleOffset;
    uint samplesPerPass;
    uint totalSpp;
    uint maxBounces;

    uint russianRouletteDepth;
    float fireflyClamp;
    uint enableNee;
    uint enableHdriImportance;

    uint samplePattern; // 0=R2, 1=Stratified, 2=UniformGrid, 3=Random
    uint gridDim;
    uint isPerspective;
    uint dofActive;

    float aperture;
    float focusDistance;
    uint useSkyGradient;
    uint enableShadows;

    uint enableReflections;
    uint enableRefractions;
    uint enableFog;
    uint acesToneMap;

    float fogDensity;
    float exposure;
    uint objectCount;
    uint lightCount;

    uint useBvh;
    uint hasAreaLights;
    uint meshCount;
    uint textureCount;

    int environmentTexIndex; // Index into texDescs (-1 = procedural sky / background)
    float environmentIntensity;
    float environmentRotationDeg;
    uint hdriCdfWidth;

    uint hdriCdfHeight;
    uint hdriCdfValid;
    uint hasTransmissiveObjects;
    uint bvhNodeCount;

    uint enableAuxAov;
    uint useHwRt;
    uint hwInstanceCount;
    float orthoNear;

    uint gridDimY;
    uint emissiveCount;
    uint hasAlphaObjects;
    uint enableVolumetricFog;

    float4 backgroundColor;
    float4 fogColor;
    float4 camOrigin;
    float4 camForward;
    float4 camRight;
    float4 camUp;
    float4 camTopLeft;
    float4 camStepU;
    float4 camStepV;
    float4 volumeScatterAndAniso; // rgb = ptVolumeScatterAlbedo, w = ptVolumeAnisotropy
    float4 volumeHeteroParams;    // x = heightFalloff, y = baseHeight, z = noiseStrength, w = noiseScale
    float4 volumeExtraParams;     // x = float(ptMaxVolumeBounces), y = causticGatherRadius, z = causticIntensity, w = float(causticHashMask)
    uint4 restirParams;           // x = enableRestirDi, y = restirCandidates, z = restirSpatialPasses, w = restirSpatialIter
    float4 guidingOriginAndInvSize; // xyz = field.origin, w = guidingValid ? field.invCellSize : 0.0f
    float4 guidingExtra;            // x = guidingValid ? field.guidingProbability : 0.0f, y/z/w = 0
};
static_assert(__builtin_offsetof(GpuPtRenderParams, backgroundColor) == 192,
              "GpuPtRenderParams float4 block must start on a 16-byte boundary matching C++");
static_assert(sizeof(GpuPtRenderParams) == 432,
              "GpuPtRenderParams must match C++ layout (432 bytes)");
static_assert(sizeof(GpuPtRenderParams) % 16 == 0, "GpuPtRenderParams must be 16-byte aligned");

// Issue #81: ReSTIR DI Combined Per-Pixel Primary Surface + Direct-Lighting Reservoir (240 bytes)
struct GpuRestirSample {
    packed_float3 posOrDir; // samplePos (Point/Area/Emissive) or sampleDir (Directional)
    uint kindAndFlags;      // bits 0..1: kind, bit 2: twoSided, bit 3: valid
    packed_float3 normal;   // outward light normal (Area/Emissive)
    uint areaLightIdx;      // Area light index for shadow self-exclusion (0xFFFFFFFFu otherwise)
    float4 radianceAndPad;  // rgb = lightRadiance, w = 0.0f
};
static_assert(sizeof(GpuRestirSample) == 48, "GpuRestirSample must be 48 bytes");

struct GpuRestirReservoir {
    GpuRestirSample sample; // 48 bytes
    float W;                // unbiased contribution weight
    float targetPdf;        // unshadowed pHat at owner surface (0 when occluded/empty)
    uint M;                 // confidence / candidate count
    float shadowTrans;      // cached geometric/alpha shadow transmittance in [0, 1]
};
static_assert(sizeof(GpuRestirReservoir) == 64, "GpuRestirReservoir must be 64 bytes");

struct GpuRestirSurface {
    float4 posAndDepth;             // xyz = hitPos, w = primary hit.t
    float4 geomNAndEtaI;            // xyz = geomN, w = mat.etaI
    float4 shadeNAndEtaT;           // xyz = N, w = mat.etaT
    packed_float3 tangentT;         // orthonormal tangent T
    uint flags;                     // bit 0 = surfaceValid, bit 1 = baseValid
    float4 woAndHand;               // xyz = woLocal, w = tangent handedness (+1 or -1)
    float4 albedoMetallic;          // rgb = mat.albedo, w = mat.metallic
    float4 matParams0;              // x = roughness, y = transmission, z = ax, w = ay
    float4 matParams1;              // x = clearcoat, y = coatAlpha, z = subsurfaceWeight, w = iridescence
    float4 sheenParams;             // rgb = sheenColor, w = sheenAlpha
    float4 baseRadAndIridIor;       // rgb = non-ReSTIR sample radiance, w = iridescenceIor
    float4 directScaleAndIridThick; // rgb = throughput * primaryFogTrans, w = iridescenceThickness
};
static_assert(sizeof(GpuRestirSurface) == 176, "GpuRestirSurface must be 176 bytes");

struct GpuRestirPixel {
    GpuRestirSurface surface; // 176 bytes
    GpuRestirReservoir res;   // 64 bytes
};
static_assert(sizeof(GpuRestirPixel) == 240, "GpuRestirPixel must be 240 bytes");

struct GpuPtCounters {
    atomic_uint passRaysLo;
    atomic_uint passRaysHi;
    atomic_uint passSamplesLo;
    atomic_uint passSamplesHi;
};
static_assert(sizeof(GpuPtCounters) == 16, "GpuPtCounters must match C++ layout (16 bytes)");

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

struct HdriCdfBuffers {
    const device float* data;
    uint condOffset;
    uint pdfOffset;
};

struct EmissiveBuffers {
    const device GpuEmissiveEmitter* emitters;
    const device float* cdf;
};

struct CausticBuffers {
    const device GpuCausticPhoton* photons;
    const device uint* cellOffsets;
};

// -----------------------------------------------------------------------------
// Constants & Enums
// -----------------------------------------------------------------------------

constant uint kPrimSphere = 0u;
constant uint kPrimBox = 1u;
constant uint kPrimCylinder = 2u;
constant uint kPrimCone = 3u;
constant uint kPrimPlane = 4u;
constant uint kPrimMesh = 5u;

constant uint kLightPoint = 0u;
constant uint kLightDirectional = 1u;
constant uint kLightArea = 2u;

constant uint kMeshFlagHasTexCoords = 1u;
constant uint kMeshFlagHasTangents = 2u;

constant uint kTexFormatSrgb = 0u;
constant uint kTexFormatLinear = 1u;
constant uint kTexFormatHdrFloat = 2u;

constant uint kPatternR2 = 0u;
constant uint kPatternStratified = 1u;
constant uint kPatternUniformGrid = 2u;
constant uint kPatternRandom = 3u;

constant uint kAlphaOpaque = 0u;
constant uint kAlphaMask = 1u;
constant uint kAlphaBlend = 2u;
constant uint kMaxAlphaPassThroughs = 32u;
constant uint kMaxFalseBoundaryPassThroughs = 16u;
constant uint kMaxSssWalkSteps = 48u;
constant float kMaxVolumeDist = 250.0f;
constant uint kMaxDeltaTrackingSteps = 128u;

constant float kMaxRayT = 1e30f; // Finite ray-bound sentinel (safe under all FP modes)
constant float kBaseRayBias = 1e-4f;
constant float kBiasedRayTMin = 1e-7f;
constant float kMinDirSqEps = 1e-30f;
constant float kZeroNormalSqEps = 1e-30f;
constant float kSlabExitPadEps = 4.8e-7f;
constant float kMinAbsDet = 1e-30f;
constant float kBaryEps = 1e-6f;
constant float kMinAlpha = 0.002f;
constant float kSmoothGlassRoughnessCutoff = 0.03f;
constant float kMaxSampleRadiance = 1e6f;
constant uint kLensSeedOffset = 9973u;
constant uint kMaxDirectLoopLights = 8u;

// Issue #81: ReSTIR DI constants (matching PathTracerCpuEngine 100%)
constant uint kRestirLightPoint = 0u;
constant uint kRestirLightDirectional = 1u;
constant uint kRestirLightArea = 2u;
constant uint kRestirLightEmissive = 3u;
constant uint kRestirFlagTwoSided = 4u;
constant uint kRestirFlagValid = 8u;
constant uint kRestirSurfValid = 1u;
constant uint kRestirBaseValid = 2u;
constant uint kRestirSpatialNeighbors = 5u;
constant float kRestirSpatialRadiusPx = 12.0f;
constant float kRestirDepthThreshold = 0.10f;
constant float kRestirNormalDotMin = 0.85f;
constant uint kRestirSampleCountCapFactor = 20u;

// Issue #82: Online Directional Path Guiding constants (matching path_guiding.hpp 100%)
constant uint kGuidingGridDim = 8u;
constant uint kGuidingBinCount = 64u;
constant uint kGuidingCellMask = 4095u;
constant float kGuidingInvBinSolidAngle = 16.0f / 3.14159265358979323846f; // 64 / (4 * pi)

constant float kPi = 3.14159265358979323846f;
constant float kTwoPi = 6.28318530717958647692f;
constant float kInvTwoPi = 1.0f / 6.28318530717958647692f;
constant float kInvPi = 1.0f / 3.14159265358979323846f;
constant float kTwoPiSq = 2.0f * 3.14159265358979323846f * 3.14159265358979323846f;

// -----------------------------------------------------------------------------
// Bit-Exact Finite Guards & Scale-Safe Vector Helpers
// -----------------------------------------------------------------------------

static inline bool isFiniteFloat(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

static inline bool isNanFloat(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

static inline bool isFiniteVec3(float3 v) {
    return isFiniteFloat(v.x) && isFiniteFloat(v.y) && isFiniteFloat(v.z);
}

static inline float maxAbsComponent(float3 v) {
    return max(abs(v.x), max(abs(v.y), abs(v.z)));
}

static inline float maxComp(float3 v) {
    return max(v.x, max(v.y, v.z));
}

static inline float3 safeNormalize(float3 v, float3 fallback) {
    if (!isFiniteVec3(v)) {
        return fallback;
    }
    float lenSq = dot(v, v);
    if (lenSq > kZeroNormalSqEps && isFiniteFloat(lenSq)) {
        return v * rsqrt(lenSq);
    }
    // Scale-invariant fallback for tiny (< 1e-15) or huge (> 1e19) vectors (C4-037).
    float maxC = maxAbsComponent(v);
    if (maxC > 0.0f && isFiniteFloat(maxC)) {
        float3 scaled = v / maxC;
        float sLenSq = dot(scaled, scaled);
        if (sLenSq > 0.0f && isFiniteFloat(sLenSq)) {
            return scaled * rsqrt(sLenSq);
        }
    }
    return fallback;
}

static inline float3 safeNormalizeCross(float3 a, float3 b, float3 fallback) {
    float3 c = cross(a, b);
    float lenSq = dot(c, c);
    if (lenSq > kZeroNormalSqEps && isFiniteFloat(lenSq)) {
        return c * rsqrt(lenSq);
    }
    float sa = maxAbsComponent(a);
    float sb = maxAbsComponent(b);
    if (sa > 0.0f && sb > 0.0f && isFiniteFloat(sa) && isFiniteFloat(sb)) {
        return safeNormalize(cross(a / sa, b / sb), fallback);
    }
    return fallback;
}

static inline float3 makeFallbackTangent(float3 n) {
    float3 ref = (abs(n.y) < 0.999f) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, -1.0f);
    return safeNormalize(cross(ref, n), float3(1.0f, 0.0f, 0.0f));
}

// -----------------------------------------------------------------------------
// Deterministic PCG-32 Per-Pixel Per-Sample RNG & Subpixel/Lens Quasi-Random Sampling
// -----------------------------------------------------------------------------

struct PcgRng {
    uint state;
};

static inline uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float uintToUnitFloat(uint h) {
    return float(h >> 8u) * (1.0f / 16777216.0f);
}

static inline PcgRng makeRng(uint px, uint py, uint sampleIdx) {
    uint seed = pcgHash(px + pcgHash(py + pcgHash(sampleIdx ^ 0x9E3779B9u)));
    PcgRng rng;
    rng.state = seed;
    return rng;
}

static inline uint rngNextU32(thread PcgRng& rng) {
    uint oldState = rng.state;
    rng.state = oldState * 747796405u + 2891336453u;
    uint word = ((oldState >> ((oldState >> 28u) + 4u)) ^ oldState) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float rngNextFloat(thread PcgRng& rng) {
    return float(rngNextU32(rng) >> 8u) * (1.0f / 16777216.0f);
}

/// Computes `fract(seed + n * alpha)` in double-equivalent precision using exact 32-bit unsigned
/// integer modular reduction (`alpha = alphaHi32 / 2^32 + alphaRem`) so R2/R4 lattices remain
/// crisp even at 65,536 SPP without FP32 mantissa truncation (C4-018).
static inline float quasiFract(uint n, float seed, uint alphaHi32, float alphaRem) {
    uint frac32 = n * alphaHi32;
    float base = float(frac32 >> 8u) * (1.0f / 16777216.0f);
    float lo = float(frac32 & 0xFFu) * (1.0f / 4294967296.0f) + float(n) * alphaRem;
    float u = fract(seed + base + lo);
    return (u >= 1.0f || u < 0.0f) ? 0.0f : u;
}

static inline float2 r2Subpixel(uint index, float2 pixelShift) {
    // Plastic constant g = 1.32471795724474602596, a1 = 1/g, a2 = 1/g^2.
    uint n = index + 1u;
    float u = quasiFract(n, pixelShift.x, 0xC13FA9A9u, 2.4094060080e-12f);
    float v = quasiFract(n, pixelShift.y, 0x91E10DA5u, 1.8155243975e-10f);
    return float2(u, v);
}

static inline float2 sampleLens2D(uint sampleIdx, float2 lensShift) {
    // Independent R4 generalized golden-ratio dimensions (phi_4^5 = phi_4 + 1,
    // a3 = 1/phi_4^3, a4 = 1/phi_4^4), algebraically independent of 2D R2 subpixel lattice
    // (C4-018, C4-030).
    uint n = sampleIdx + 1u;
    float u = quasiFract(n, lensShift.x, 0xA0F2EC75u, 1.4733125830e-10f);
    float v = quasiFract(n, lensShift.y, 0x89E18285u, 1.1425105306e-10f);
    return float2(u, v);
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

static inline float3 sampleCosineHemisphere(float u1, float u2) {
    float2 d = sampleConcentricDisk(float2(u1, u2));
    float z = sqrt(max(0.0f, 1.0f - d.x * d.x - d.y * d.y));
    return float3(d.x, d.y, z);
}

// -----------------------------------------------------------------------------
// Ray + Watertight AABB Slab Helper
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

    if (!isFiniteVec3(ray.origin) || !isFiniteVec3(ray.dir)) {
        s.invDir = float3(0.0f);
        s.zeroAxisMask = 0x80u;
        return s;
    }

    if (abs(ray.dir.x) < 1e-15f) {
        s.zeroAxisMask |= 1u;
        s.invDir.x = 0.0f;
    } else {
        float inv = 1.0f / ray.dir.x;
        if (!isFiniteFloat(inv)) {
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
        if (!isFiniteFloat(inv)) {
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
        if (!isFiniteFloat(inv)) {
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
    if ((slab.zeroAxisMask & 0x80u) != 0u || !isFiniteFloat(tMin) || isNanFloat(tMax) ||
        tMin > tMax) {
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
        if (isFiniteFloat(tEnter) && tEnter <= paddedExit) {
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
        if (!isFiniteFloat(tEnter) || !(tEnter <= paddedExit)) {
            return false;
        }
    }
    float finalPaddedExit = tExit + abs(tExit) * kSlabExitPadEps;
    if (isFiniteFloat(tEnter) && tEnter <= finalPaddedExit) {
        outTNear = tEnter;
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Canonical Unit Primitive Intersectors (Scale-Invariant Unnormalized Ray)
// -----------------------------------------------------------------------------

static inline bool intersectUnitSphere(Ray ray, float tMin, float tMax, thread float& outT,
                                       thread float3& outNormal, thread bool& outFrontFace) {
    const float kR2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isFiniteFloat(dirLenSq)) {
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
    if (!isFiniteFloat(t) || t < tMin || t > tMax) {
        signedDt = dt;
        t = tc + dt;
        if (!isFiniteFloat(t) || t < tMin || t > tMax) {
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

static inline bool intersectUnitSphereShadow(Ray ray, float tMin, float tMax) {
    const float kR2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isFiniteFloat(dirLenSq)) {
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
    if (isFiniteFloat(t0) && t0 >= tMin && t0 <= tMax) {
        return true;
    }
    float t1 = tc + dt;
    return isFiniteFloat(t1) && t1 >= tMin && t1 <= tMax;
}

static inline bool intersectUnitBox(Ray ray, float tMin, float tMax, thread float& outT,
                                    thread float3& outNormal, thread bool& outFrontFace) {
    float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !isFiniteFloat(dirScale)) {
        return false;
    }
    float parallelTol = 1e-12f * dirScale;

    // Unbounded slab interval so interior rays never fabricate phantom hits at t == tMax (C4-001).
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
    if (isFiniteFloat(tEnter) && tEnter >= tMin && tEnter <= tMax) {
        hitT = tEnter;
        outward[enterAxis] = enterSign;
    } else if (isFiniteFloat(tExit) && tExit >= tMin && tExit <= tMax) {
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

static inline bool intersectUnitBoxShadow(Ray ray, float tMin, float tMax) {
    float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !isFiniteFloat(dirScale)) {
        return false;
    }
    float parallelTol = 1e-12f * dirScale;

    // Unbounded slab interval so interior rays never fabricate phantom hits at t == tMax (C4-001).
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
    if (isFiniteFloat(tEnter) && tEnter >= tMin && tEnter <= tMax) {
        return true;
    }
    return isFiniteFloat(tExit) && tExit >= tMin && tExit <= tMax;
}

static inline bool intersectUnitCylinder(Ray ray, float tMin, float tMax, thread float& outT,
                                         thread float3& outNormal, thread bool& outFrontFace) {
    const float kR2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isFiniteFloat(dirLenSq)) {
        return false;
    }
    float dirScale = maxAbsComponent(ray.dir);

    float bestT = tMax;
    bool hit = false;
    float3 bestOutward = float3(0.0f, 1.0f, 0.0f);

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
                if (isFiniteFloat(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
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

    // Exact cap disk radius^2 <= 0.25f (no 0.2501 overhang — C4-037).
    if (abs(ray.dir.y) > 1e-12f * dirScale) {
        float invDy = 1.0f / ray.dir.y;
        float capYs[2] = {-0.5f, 0.5f};
        for (int i = 0; i < 2; ++i) {
            float capY = capYs[i];
            float t = (capY - ray.origin.y) * invDy;
            if (isFiniteFloat(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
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

static inline bool intersectUnitCylinderShadow(Ray ray, float tMin, float tMax) {
    const float kR2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isFiniteFloat(dirLenSq)) {
        return false;
    }
    float dirScale = maxAbsComponent(ray.dir);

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
            for (int i = 0; i < 2; ++i) {
                float t = roots[i];
                if (isFiniteFloat(t) && t >= tMin && t <= tMax) {
                    float y = ray.origin.y + ray.dir.y * t;
                    if (y >= -0.5f && y <= 0.5f) {
                        return true;
                    }
                }
            }
        }
    }

    if (abs(ray.dir.y) > 1e-12f * dirScale) {
        float invDy = 1.0f / ray.dir.y;
        float capYs[2] = {-0.5f, 0.5f};
        for (int i = 0; i < 2; ++i) {
            float t = (capYs[i] - ray.origin.y) * invDy;
            if (isFiniteFloat(t) && t >= tMin && t <= tMax) {
                float x = ray.origin.x + ray.dir.x * t;
                float z = ray.origin.z + ray.dir.z * t;
                if (x * x + z * z <= kR2) {
                    return true;
                }
            }
        }
    }
    return false;
}

static inline bool intersectUnitCone(Ray ray, float tMin, float tMax, thread float& outT,
                                     thread float3& outNormal, thread bool& outFrontFace) {
    const float k2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isFiniteFloat(dirLenSq)) {
        return false;
    }
    float dirScale = maxAbsComponent(ray.dir);

    float bestT = tMax;
    bool hit = false;
    float3 bestOutward = float3(0.0f, 1.0f, 0.0f);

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
        if (isFiniteFloat(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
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

    // Exact base cap disk radius^2 <= 0.25f (no 0.2501 overhang — C4-037).
    if (abs(dy) > 1e-12f * dirScale) {
        float tRel = (-0.5f - o.y) / dy;
        float t = tShift + tRel;
        if (isFiniteFloat(t) && t >= tMin && (hit ? (t < bestT) : (t <= bestT))) {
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

static inline bool intersectUnitConeShadow(Ray ray, float tMin, float tMax) {
    const float k2 = 0.25f;
    float dirLenSq = dot(ray.dir, ray.dir);
    if (dirLenSq < kMinDirSqEps || !isFiniteFloat(dirLenSq)) {
        return false;
    }
    float dirScale = maxAbsComponent(ray.dir);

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
        if (isFiniteFloat(t) && t >= tMin && t <= tMax) {
            float y = o.y + dy * tRel;
            if (y >= -0.5f && y <= 0.5f) {
                return true;
            }
        }
    }

    if (abs(dy) > 1e-12f * dirScale) {
        float tRel = (-0.5f - o.y) / dy;
        float t = tShift + tRel;
        if (isFiniteFloat(t) && t >= tMin && t <= tMax) {
            float x = o.x + ray.dir.x * tRel;
            float z = o.z + ray.dir.z * tRel;
            if (x * x + z * z <= 0.25f) {
                return true;
            }
        }
    }
    return false;
}

static inline bool intersectUnitPlane(Ray ray, float tMin, float tMax, thread float& outT,
                                      thread float3& outNormal, thread bool& outFrontFace) {
    float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !isFiniteFloat(dirScale) || abs(ray.dir.y) < 1e-12f * dirScale) {
        return false;
    }
    float t = -ray.origin.y / ray.dir.y;
    if (!isFiniteFloat(t) || t < tMin || t > tMax) {
        return false;
    }
    float x = ray.origin.x + ray.dir.x * t;
    float z = ray.origin.z + ray.dir.z * t;
    if (!isFiniteFloat(x) || !isFiniteFloat(z) || abs(x) > 0.5f || abs(z) > 0.5f) {
        return false;
    }
    outFrontFace = (ray.dir.y < 0.0f);
    outNormal = outFrontFace ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, -1.0f, 0.0f);
    outT = t;
    return true;
}

static inline bool intersectUnitPlaneShadow(Ray ray, float tMin, float tMax) {
    float dirScale = maxAbsComponent(ray.dir);
    if (dirScale <= 0.0f || !isFiniteFloat(dirScale) || abs(ray.dir.y) < 1e-12f * dirScale) {
        return false;
    }
    float t = -ray.origin.y / ray.dir.y;
    if (!isFiniteFloat(t) || t < tMin || t > tMax) {
        return false;
    }
    float x = ray.origin.x + ray.dir.x * t;
    float z = ray.origin.z + ray.dir.z * t;
    return isFiniteFloat(x) && isFiniteFloat(z) && abs(x) <= 0.5f && abs(z) <= 0.5f;
}

// -----------------------------------------------------------------------------
// Watertight Triangle Mesh BLAS & Object Intersectors
// -----------------------------------------------------------------------------

struct LocalHitInfo {
    float t;
    float3 shadingNormal;
    float3 geometricNormal;
    float2 texCoord;
    float4 tangent; // xyz = local tangent, w = bitangent handedness
    uint triIndex;
    bool frontFace;
    bool isMesh;
    bool hasTexCoords;
    bool hasTangents;
};

static inline bool intersectTriangle(Ray ray, float3 v0, float3 v1, float3 v2, float tMin,
                                     float tMax, thread float& outT, thread float& outU,
                                     thread float& outV) {
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float detEps = max(kMinAbsDet, (maxAbsComponent(e1) * 1e-3f) * (maxAbsComponent(e2) * 5e-4f) *
                                       maxAbsComponent(ray.dir));
    float3 pvec = cross(ray.dir, e2);
    float det = dot(e1, pvec);
    if (!isFiniteFloat(det) || abs(det) <= detEps) {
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
    if (!isFiniteFloat(t) || t < tMin || t > tMax) {
        return false;
    }

    outT = t;
    outU = u;
    outV = v;
    return true;
}

static inline void fillMeshLocalHit(const device GpuMeshDesc& desc, MeshBuffers meshes,
                                    uint triIdx, float bestT, float bestU, float bestV,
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
    // Keep shading normal in same hemisphere as geomN, then bend toward view plane at grazing
    // silhouettes instead of negating into the surface (C4-027).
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
    float handedness =
        ((mv0.tangent.w * w + mv1.tangent.w * u + mv2.tangent.w * v) < 0.0f) ? -1.0f : 1.0f;
    float3 normT = safeNormalize(orthoT, float3(0.0f));
    float4 tangent = (dot(normT, normT) > 0.5f)
                         ? float4(normT, handedness)
                         : float4(makeFallbackTangent(shadeN), handedness);

    outHit.t = bestT;
    outHit.shadingNormal = shadeN;
    outHit.geometricNormal = geomN;
    outHit.texCoord = texCoord;
    outHit.tangent = tangent;
    outHit.triIndex = triIdx;
    outHit.frontFace = frontFace;
    outHit.isMesh = true;
    outHit.hasTexCoords = (desc.flags & kMeshFlagHasTexCoords) != 0u;
    outHit.hasTangents = (desc.flags & kMeshFlagHasTangents) != 0u;
}

__attribute__((noinline)) static bool intersectMeshClosest(const device GpuMeshDesc& desc, MeshBuffers meshes,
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
    if (rootTNear > 0.0f && isFiniteFloat(rootTNear)) {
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
    if (!isFiniteFloat(finalT) || finalT < tMin || finalT > tMax) {
        return false;
    }

    fillMeshLocalHit(desc, meshes, bestTri, finalT, bestU, bestV, localRay.dir, outHit);
    return true;
}

__attribute__((noinline)) static bool intersectMeshAnyHit(const device GpuMeshDesc& desc, MeshBuffers meshes,
                                       Ray localRay, float tMin, float tMax) {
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
    if (rootTNear > 0.0f && isFiniteFloat(rootTNear)) {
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
                    if (isFiniteFloat(finalT) && finalT >= tMin && finalT <= tMax) {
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
                              meshes.blasNodes[nodeBase + leftIdx].boundsMaxAndCount.xyz, tMinLocal,
                              tMaxLocal, tDummy);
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

__attribute__((noinline)) static bool intersectCompiledObject(const device GpuPtObject& obj, MeshBuffers meshes,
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
    outHit.triIndex = 0u;
    outHit.frontFace = ff;
    outHit.isMesh = false;
    outHit.hasTexCoords = false;
    outHit.hasTangents = false;
    return true;
}

__attribute__((noinline)) static bool intersectCompiledObjectAnyHit(const device GpuPtObject& obj, MeshBuffers meshes,
                                                 uint meshCount, Ray worldRay, float tMin,
                                                 float tMax) {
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
        return intersectMeshAnyHit(meshes.descs[meshIdx], meshes, localRay, tMin, tMax);
    }

    if (prim == kPrimSphere) {
        return intersectUnitSphereShadow(localRay, tMin, tMax);
    }
    if (prim == kPrimBox) {
        return intersectUnitBoxShadow(localRay, tMin, tMax);
    }
    if (prim == kPrimCylinder) {
        return intersectUnitCylinderShadow(localRay, tMin, tMax);
    }
    if (prim == kPrimCone) {
        return intersectUnitConeShadow(localRay, tMin, tMax);
    }
    return intersectUnitPlaneShadow(localRay, tMin, tMax);
}

// -----------------------------------------------------------------------------
// Bilinear Texture Sampling, Equirectangular HDRI & 2D CDF Importance Sampling
// -----------------------------------------------------------------------------

static inline float srgbToLinear(float c) {
    float s = clamp(c, 0.0f, 1.0f);
    return (s <= 0.04045f) ? (s * (1.0f / 12.92f)) : pow((s + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static inline float wrapUnit(float x) {
    if (!isFiniteFloat(x)) {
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

static inline float evalSurfaceAlpha(const device GpuPtObject& obj, float2 texCoord,
                                     bool hasTexCoords, TextureBuffers textures,
                                     uint textureCount) {
    float opacity = clamp(obj.normRow0.w, 0.0f, 1.0f);
    float texAlpha = 1.0f;
    int albedoTexIdx = obj.meshAndTex0.y;
    if (hasTexCoords && albedoTexIdx >= 0 && uint(albedoTexIdx) < textureCount) {
        texAlpha = clamp(
            sampleTextureBilinear(albedoTexIdx, texCoord, textures, textureCount).a, 0.0f, 1.0f);
    }
    float eff = opacity * texAlpha;
    return isFiniteFloat(eff) ? clamp(eff, 0.0f, 1.0f) : 1.0f;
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
    float rotOffset = isFiniteFloat(rotationDeg) ? (rotationDeg * (1.0f / 360.0f)) : 0.0f;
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

static inline uint binarySearchCdf(const device float* cdf, uint offset, uint count, float u) {
    float uc = clamp(u, 0.0f, 0.99999994f);
    uint lo = 0u;
    uint hi = count;
    while (lo + 1u < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        if (cdf[offset + mid] <= uc) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return min(lo, count - 1u);
}

static inline float evalHdriPdf(float3 worldDir, constant GpuPtRenderParams& params,
                                HdriCdfBuffers hdri) {
    if (params.hdriCdfValid == 0u || params.hdriCdfWidth == 0u || params.hdriCdfHeight == 0u) {
        return 0.0f;
    }
    float3 d = safeNormalize(worldDir, float3(0.0f, 1.0f, 0.0f));
    float rotOffset = isFiniteFloat(params.environmentRotationDeg)
                          ? (params.environmentRotationDeg * (1.0f / 360.0f))
                          : 0.0f;
    float azimuth = (d.x == 0.0f && d.z == 0.0f) ? 0.0f : atan2(d.z, d.x);
    float u = wrapUnit(azimuth * kInvTwoPi + 0.5f + rotOffset);
    float theta = acos(clamp(d.y, -1.0f, 1.0f));
    float sinTheta = max(sin(theta), 1e-4f);
    float v = clamp(theta * kInvPi, 0.0f, 0.999999f);

    uint w = params.hdriCdfWidth;
    uint h = params.hdriCdfHeight;
    uint x = min(uint(u * float(w)), w - 1u);
    uint y = min(uint(v * float(h)), h - 1u);
    float pDiscrete = hdri.data[hdri.pdfOffset + y * w + x];
    return (pDiscrete * float(w) * float(h)) / (kTwoPiSq * sinTheta);
}

static inline bool sampleHdriDirection(float r1, float r2, constant GpuPtRenderParams& params,
                                       HdriCdfBuffers hdri, TextureBuffers textures,
                                       thread float3& outDir, thread float3& outRadiance,
                                       thread float& outPdf) {
    if (params.hdriCdfValid == 0u || params.hdriCdfWidth == 0u || params.hdriCdfHeight == 0u ||
        params.environmentTexIndex < 0) {
        return false;
    }

    uint w = params.hdriCdfWidth;
    uint h = params.hdriCdfHeight;

    uint y = binarySearchCdf(hdri.data, 0u, h, r1);
    float y0 = hdri.data[y];
    float y1 = hdri.data[y + 1u];
    float dy = y1 - y0;
    float vFrac = (dy > 1e-12f) ? clamp((r1 - y0) / dy, 0.0f, 0.99999994f) : 0.5f;
    float v = (float(y) + vFrac) / float(h);

    uint rowOffset = hdri.condOffset + y * (w + 1u);
    uint x = binarySearchCdf(hdri.data, rowOffset, w, r2);
    float x0 = hdri.data[rowOffset + x];
    float x1 = hdri.data[rowOffset + x + 1u];
    float dx = x1 - x0;
    float uFrac = (dx > 1e-12f) ? clamp((r2 - x0) / dx, 0.0f, 0.99999994f) : 0.5f;
    float u = (float(x) + uFrac) / float(w);

    float theta = v * kPi;
    float sinThetaRaw = sin(theta);
    float sinThetaPdf = max(sinThetaRaw, 1e-4f);
    float rotOffset = isFiniteFloat(params.environmentRotationDeg)
                          ? (params.environmentRotationDeg * (1.0f / 360.0f))
                          : 0.0f;
    float phi = (u - 0.5f - rotOffset) * kTwoPi;

    float3 dir = float3(sinThetaRaw * cos(phi), cos(theta), sinThetaRaw * sin(phi));
    float pDiscrete = hdri.data[hdri.pdfOffset + y * w + x];
    float pdf = (pDiscrete * float(w) * float(h)) / (kTwoPiSq * sinThetaPdf);
    if (pdf <= 1e-12f || !isFiniteFloat(pdf)) {
        return false;
    }

    outDir = dir;
    outPdf = pdf;
    outRadiance = sampleEnvironmentMap(dir, params.environmentRotationDeg,
                                       params.environmentTexIndex, params.environmentIntensity,
                                       textures, params.textureCount);
    return true;
}

static inline float3 evaluateSky(float3 rayDir, constant GpuPtRenderParams& params,
                                 TextureBuffers textures) {
    if (params.enableFog != 0u && params.fogDensity > 0.0f && params.enableVolumetricFog == 0u) {
        return params.fogColor.rgb;
    }
    if (params.environmentTexIndex >= 0 && uint(params.environmentTexIndex) < params.textureCount) {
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
        float zenithT = pow(y, 0.55f);
        bg = mix(horizonColor, zenithColor, zenithT);
    }
    float horizonBand = exp(-abs(y) * 9.0f);
    return bg + float3(0.06f, 0.045f, 0.03f) * horizonBand;
}

// -----------------------------------------------------------------------------
// Scene Traversal (Hardware RT TLAS + Hybrid Analytic BVH + Area Light Direct Hit)
// -----------------------------------------------------------------------------

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
static inline bool intersectHwMeshClosest(instance_acceleration_structure hwTlas,
                                          const device uint* hwInstanceToObj,
                                          const device GpuPtObject* objects, MeshBuffers meshes,
                                          constant GpuPtRenderParams& params, Ray worldRay,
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

    const device GpuPtObject& obj = objects[objIdx];
    int meshIdx = obj.meshAndTex0.x;
    if (meshIdx < 0 || uint(meshIdx) >= params.meshCount) {
        return false;
    }

    const device GpuMeshDesc& desc = meshes.descs[meshIdx];
    uint bestTri = res.primitive_id;
    if (bestTri >= desc.triangleCount || !isFiniteFloat(res.distance) || res.distance < tMin ||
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

static inline bool intersectHwMeshAnyHit(instance_acceleration_structure hwTlas,
                                         constant GpuPtRenderParams& params, Ray worldRay,
                                         float tMin, float tMax) {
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
    bool isMesh;
    bool hasTexCoords;
    bool hasTangents;
    uint objIndex;
    uint triIndex;
};

__attribute__((noinline)) static SceneHit traceClosest(const device GpuPtObject* objects,
                                    const device GpuBvhNode* bvhNodes,
                                    const device uint* bvhPrims, MeshBuffers meshes,
                                    constant GpuPtRenderParams& params, Ray worldRay, float tMin,
                                    float tMax, thread uint& rayCount RS_HWRT_PARAMS) {
    ++rayCount;

    SceneHit result;
    result.hit = false;
    result.t = tMax;
    result.objIndex = 0xFFFFFFFFu;
    result.triIndex = 0u;
    result.isMesh = false;
    result.hasTexCoords = false;
    result.hasTangents = false;

    LocalHitInfo bestLocal;
    bestLocal.t = tMax;
    bestLocal.shadingNormal = float3(0.0f, 1.0f, 0.0f);
    bestLocal.geometricNormal = float3(0.0f, 1.0f, 0.0f);
    bestLocal.texCoord = float2(0.0f);
    bestLocal.tangent = float4(1.0f, 0.0f, 0.0f, 1.0f);
    bestLocal.triIndex = 0u;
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

    const device GpuPtObject& obj = objects[result.objIndex];
    float3 worldPos = worldRay.origin + worldRay.dir * result.t;
    float3 viewDir = safeNormalize(-worldRay.dir, float3(0.0f, 1.0f, 0.0f));

    result.position = worldPos;
    result.frontFace = bestLocal.frontFace;
    result.isMesh = bestLocal.isMesh;
    result.triIndex = bestLocal.triIndex;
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
        // Keep world shading normal in geometric hemisphere and bend toward view plane instead of
        // negating into the surface at grazing silhouettes (C4-027).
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
            if (rawTMax > 0.0f && isFiniteFloat(rawTMax)) {
                float3 unitRawT = safeNormalize(rawWorldT, float3(0.0f));
                float3 orthoT = unitRawT - worldNormal * dot(worldNormal, unitRawT);
                float tanLenSq = dot(orthoT, orthoT);
                if (tanLenSq > 1e-12f && isFiniteFloat(tanLenSq)) {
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

__attribute__((noinline)) static bool traceOccluded(const device GpuPtObject* objects,
                                 const device GpuBvhNode* bvhNodes,
                                 const device uint* bvhPrims, MeshBuffers meshes,
                                 constant GpuPtRenderParams& params, Ray shadowRay, float maxT,
                                 thread uint& rayCount RS_HWRT_PARAMS) {
    ++rayCount;
    if (maxT <= kBiasedRayTMin) {
        return false;
    }

#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
    if (params.useHwRt != 0u &&
        intersectHwMeshAnyHit(hwTlas, params, shadowRay, kBiasedRayTMin, maxT)) {
        return true;
    }
#endif

    if (params.useBvh != 0u && params.bvhNodeCount > 0u) {
        RaySlabData slab = makeRaySlabData(shadowRay);
        uint stackNode[64];
        int stackTop = 0;
        float rootTNear = 0.0f;
        const device GpuBvhNode& root = bvhNodes[0];
        if (!intersectAabb(slab, root.boundsMinAndChild.xyz, root.boundsMaxAndCount.xyz,
                           kBiasedRayTMin, maxT, rootTNear)) {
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
                    if (intersectCompiledObjectAnyHit(objects[objIdx], meshes, params.meshCount,
                                                      shadowRay, kBiasedRayTMin, maxT)) {
                        return true;
                    }
                }
            } else {
                uint leftIdx = nodeIdx + 1u;
                uint rightIdx = firstOrRight;
                float tDummy = 0.0f;
                bool hitLeft = intersectAabb(slab, bvhNodes[leftIdx].boundsMinAndChild.xyz,
                                             bvhNodes[leftIdx].boundsMaxAndCount.xyz,
                                             kBiasedRayTMin, maxT, tDummy);
                bool hitRight = intersectAabb(slab, bvhNodes[rightIdx].boundsMinAndChild.xyz,
                                              bvhNodes[rightIdx].boundsMaxAndCount.xyz,
                                              kBiasedRayTMin, maxT, tDummy);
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

    RaySlabData slab = makeRaySlabData(shadowRay);
    for (uint i = 0u; i < params.objectCount; ++i) {
        float tNear = 0.0f;
        if (!intersectAabb(slab, objects[i].aabbMin.xyz, objects[i].aabbMax.xyz, kBiasedRayTMin,
                           maxT, tNear)) {
            continue;
        }
        if (intersectCompiledObjectAnyHit(objects[i], meshes, params.meshCount, shadowRay,
                                          kBiasedRayTMin, maxT)) {
            return true;
        }
    }
    return false;
}

struct AreaLightHit {
    bool hit;
    float t;
    float cosLight;
    uint lightIndex;
};

static inline AreaLightHit intersectAreaLights(const device GpuPtLight* lights, uint lightCount,
                                               Ray ray, float tMin, float tMax,
                                               uint ignoreLightIdx) {
    AreaLightHit res;
    res.hit = false;
    res.t = tMax;
    res.cosLight = 0.0f;
    res.lightIndex = 0xFFFFFFFFu;

    for (uint li = 0u; li < lightCount; ++li) {
        if (li == ignoreLightIdx) {
            continue;
        }
        const device GpuPtLight& light = lights[li];
        uint ltype = uint(light.posAndType.w + 0.5f);
        if (ltype != kLightArea) {
            continue;
        }

        float3 emitN = light.dirAndRadius.xyz;
        float denom = dot(ray.dir, emitN);
        if (abs(denom) < 1e-7f) {
            continue;
        }

        bool doubleSided = (light.radianceAndFlags.w > 0.5f);
        float rawCosLight = -denom; // dot(emitN, -ray.dir)
        if (!doubleSided && rawCosLight <= 1e-6f) {
            continue;
        }

        float t = dot(light.posAndType.xyz - ray.origin, emitN) / denom;
        if (!isFiniteFloat(t) || t < tMin || t >= res.t) {
            continue;
        }

        float3 rel = (ray.origin + ray.dir * t) - light.posAndType.xyz;
        float u = dot(rel, light.axisUAndWidth.xyz);
        float v = dot(rel, light.axisVAndHeight.xyz);
        float halfW = 0.5f * light.axisUAndWidth.w;
        float halfH = 0.5f * light.axisVAndHeight.w;
        if (abs(u) <= halfW && abs(v) <= halfH) {
            res.hit = true;
            res.t = t;
            res.cosLight = abs(rawCosLight);
            res.lightIndex = li;
        }
    }
    return res;
}

__attribute__((noinline)) static float traceShadowTransmittance(
    const device GpuPtObject* objects, const device GpuPtLight* lights,
    const device GpuBvhNode* bvhNodes, const device uint* bvhPrims, MeshBuffers meshes,
    TextureBuffers textures, constant GpuPtRenderParams& params, Ray shadowRay, float tMax,
    uint excludeAreaLightIdx, thread uint& rayCount RS_HWRT_PARAMS) {
    if (tMax <= kBiasedRayTMin) {
        return 1.0f;
    }

    // Check intervening rectangular Area softbox lights blocking this NEE ray (C4-016).
    if (params.hasAreaLights != 0u) {
        AreaLightHit blocker = intersectAreaLights(lights, params.lightCount, shadowRay,
                                                   kBiasedRayTMin, tMax, excludeAreaLightIdx);
        if (blocker.hit) {
            return 0.0f;
        }
    }

    // Fast path when scene contains no alpha-cutout or alpha-blend surfaces.
    if (params.hasAlphaObjects == 0u) {
        bool occluded = traceOccluded(objects, bvhNodes, bvhPrims, meshes, params, shadowRay, tMax,
                                      rayCount RS_HWRT_ARGS);
        return occluded ? 0.0f : 1.0f;
    }

    float transmittance = 1.0f;
    Ray curRay = shadowRay;
    float remainingT = tMax;
    for (uint step = 0u; step < kMaxAlphaPassThroughs; ++step) {
        if (remainingT <= kBiasedRayTMin) {
            break;
        }
        SceneHit sh = traceClosest(objects, bvhNodes, bvhPrims, meshes, params, curRay,
                                   kBiasedRayTMin, remainingT, rayCount RS_HWRT_ARGS);
        if (!sh.hit) {
            return transmittance;
        }

        const device GpuPtObject& hitObj = objects[sh.objIndex];
        uint alphaMode = uint(hitObj.primAndTex1.w);
        if (alphaMode == kAlphaOpaque) {
            return 0.0f;
        }

        float effAlpha = evalSurfaceAlpha(hitObj, sh.texCoord, sh.hasTexCoords, textures,
                                          params.textureCount);
        if (alphaMode == kAlphaMask) {
            float alphaCutoff = clamp(hitObj.normRow1.w, 0.0f, 1.0f);
            if (effAlpha >= alphaCutoff) {
                return 0.0f;
            }
        } else if (alphaMode == kAlphaBlend) {
            transmittance *= (1.0f - effAlpha);
            if (transmittance <= 1e-4f) {
                return 0.0f;
            }
        } else {
            return 0.0f;
        }

        float passBias = kBaseRayBias * max(1.0f, maxAbsComponent(sh.position));
        curRay.origin = sh.position - sh.geometricNormal * passBias;
        if (remainingT < kMaxRayT * 0.5f) {
            float stepAdvance = sh.t + passBias * max(0.0f, -dot(sh.geometricNormal, curRay.dir));
            remainingT -= stepAdvance;
        }
    }
    return transmittance;
}

// -----------------------------------------------------------------------------
// Principled Monte Carlo BSDF (Anisotropic GGX VNDF, Clearcoat, Dielectric Glass)
// -----------------------------------------------------------------------------

static inline float powerHeuristic(float pdfA, float pdfB) {
    if (!isFiniteFloat(pdfA) || pdfA <= 0.0f) {
        return 0.0f;
    }
    if (isNanFloat(pdfB) || pdfB <= 0.0f) {
        return 1.0f;
    }
    if (!isFiniteFloat(pdfB)) {
        return 0.0f;
    }
    // Scale by max(pdfA, pdfB) before squaring so tiny PDFs never underflow to 0 and huge PDFs
    // (> 1.84e19) never overflow to Inf/Inf = NaN (C4-023).
    float scale = max(pdfA, pdfB);
    float a = pdfA / scale;
    float b = pdfB / scale;
    float a2 = a * a;
    float b2 = b * b;
    return a2 / (a2 + b2);
}

static inline float3 fresnelSchlick(float cosTheta, float3 f0) {
    float omc = clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float omc2 = omc * omc;
    return f0 + (float3(1.0f) - f0) * (omc2 * omc2 * omc);
}

static inline float fresnelSchlickScalar(float cosTheta, float f0) {
    float omc = clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float omc2 = omc * omc;
    return f0 + (1.0f - f0) * (omc2 * omc2 * omc);
}

static inline float fresnelDielectric(float cosThetaI, float etaI, float etaT) {
    float ci = clamp(cosThetaI, 0.0f, 1.0f);
    float sin2I = max(0.0f, 1.0f - ci * ci);
    float eta = etaI / etaT;
    float sin2T = eta * eta * sin2I;
    if (sin2T >= 1.0f) {
        return 1.0f; // Total Internal Reflection
    }
    float ct = sqrt(max(0.0f, 1.0f - sin2T));
    float rPar = (etaT * ci - etaI * ct) / max(etaT * ci + etaI * ct, 1e-12f);
    float rPerp = (etaI * ci - etaT * ct) / max(etaI * ci + etaT * ct, 1e-12f);
    return clamp(0.5f * (rPar * rPar + rPerp * rPerp), 0.0f, 1.0f);
}

static inline float ggxAnisoD(float3 wm, float ax, float ay) {
    if (wm.z <= 0.0f) {
        return 0.0f;
    }
    float mx = wm.x / ax;
    float my = wm.y / ay;
    float denom = mx * mx + my * my + wm.z * wm.z;
    return 1.0f / max(kPi * ax * ay * denom * denom, 1e-20f);
}

static inline float ggxAnisoSlopeTerm(float3 w, float ax, float ay) {
    return sqrt(w.z * w.z + ax * ax * w.x * w.x + ay * ay * w.y * w.y);
}

static inline float ggxAnisoG1(float3 w, float ax, float ay) {
    float absZ = abs(w.z);
    if (absZ < 1e-7f) {
        return 0.0f;
    }
    return (2.0f * absZ) / max(absZ + ggxAnisoSlopeTerm(w, ax, ay), 1e-20f);
}

static inline float ggxAnisoG2(float3 wo, float3 wi, float ax, float ay) {
    float absZo = abs(wo.z);
    float absZi = abs(wi.z);
    if (absZo < 1e-7f || absZi < 1e-7f) {
        return 0.0f;
    }
    float so = ggxAnisoSlopeTerm(wo, ax, ay);
    float si = ggxAnisoSlopeTerm(wi, ax, ay);
    return (2.0f * absZo * absZi) / max(absZi * so + absZo * si, 1e-20f);
}

/// Heitz (2018) JCGT VNDF sampling of anisotropic GGX microfacet normals in local space.
static inline float3 sampleGgxVndfAniso(float3 ve, float ax, float ay, float u1, float u2) {
    float3 vh = safeNormalize(float3(ax * ve.x, ay * ve.y, max(ve.z, 1e-6f)),
                              float3(0.0f, 0.0f, 1.0f));
    float lensq = vh.x * vh.x + vh.y * vh.y;
    float3 t1 =
        (lensq > 1e-12f) ? (float3(-vh.y, vh.x, 0.0f) * rsqrt(lensq)) : float3(1.0f, 0.0f, 0.0f);
    float3 t2 = cross(vh, t1);

    float r = sqrt(clamp(u1, 0.0f, 0.99999994f));
    float phi = kTwoPi * u2;
    float p1 = r * cos(phi);
    float p2 = r * sin(phi);
    float s = 0.5f * (1.0f + vh.z);
    p2 = (1.0f - s) * sqrt(max(0.0f, 1.0f - p1 * p1)) + s * p2;

    float3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0f, 1.0f - p1 * p1 - p2 * p2)) * vh;
    return safeNormalize(float3(ax * nh.x, ay * nh.y, max(0.0f, nh.z)), float3(0.0f, 0.0f, 1.0f));
}

static inline float ggxAnisoVndfReflPdf(float3 wo, float3 h, float ax, float ay) {
    if (wo.z <= 0.0f || h.z <= 0.0f) {
        return 0.0f;
    }
    float D = ggxAnisoD(h, ax, ay);
    float so = ggxAnisoSlopeTerm(wo, ax, ay);
    return D / max(2.0f * (wo.z + so), 1e-20f);
}

// -----------------------------------------------------------------------------
// Estevez & Kulla (2017) Charlie Microfacet Sheen (KHR_materials_sheen)
// -----------------------------------------------------------------------------

// Precomputed 8x8 directional albedo E(cosT, alphaG) LUT for Charlie sheen
// (rows: alphaG in [0.07, 1.0], cols: cosT in [0.01, 1.0]).
constant float kSheenAlbedoLut[64] = {
    0.96894f, 0.43438f, 0.21229f, 0.10136f, 0.04424f, 0.01651f, 0.00430f, 0.00026f,
    0.80476f, 0.47764f, 0.31014f, 0.20398f, 0.13070f, 0.08024f, 0.04350f, 0.01654f,
    0.81991f, 0.52803f, 0.37170f, 0.26707f, 0.18971f, 0.13260f, 0.08664f, 0.04799f,
    0.86391f, 0.57624f, 0.42089f, 0.31500f, 0.23477f, 0.17425f, 0.12406f, 0.07764f,
    0.90807f, 0.61591f, 0.45898f, 0.35142f, 0.26921f, 0.20678f, 0.15457f, 0.10702f,
    0.93989f, 0.64334f, 0.48553f, 0.37730f, 0.29432f, 0.23125f, 0.17843f, 0.13116f,
    0.95224f, 0.65639f, 0.50018f, 0.39308f, 0.31084f, 0.24842f, 0.19616f, 0.15034f,
    0.94130f, 0.65396f, 0.50277f, 0.39907f, 0.31929f, 0.25884f, 0.20822f, 0.16384f,
};

static inline float charlieD(float hz, float alphaG) {
    if (hz <= 0.0f) {
        return 0.0f;
    }
    float invAlpha = 1.0f / max(alphaG, 0.07f);
    float sin2H = max(1.0f - hz * hz, 0.0f);
    if (sin2H <= 0.0f) {
        return 0.0f;
    }
    float sinH = sqrt(sin2H);
    return ((2.0f + invAlpha) * pow(sinH, invAlpha)) * kInvTwoPi;
}

static inline float charlieL(float x, float alphaG) {
    float r = (1.0f - alphaG) * (1.0f - alphaG);
    float a = mix(21.5473f, 25.3245f, r);
    float b = mix(3.82987f, 3.32435f, r);
    float c = mix(0.19823f, 0.16801f, r);
    float d = mix(-1.97760f, -1.27393f, r);
    float e = mix(-4.32054f, -4.85967f, r);
    float xClamped = max(x, 0.0f);
    float xPowC = (xClamped > 0.0f) ? pow(xClamped, c) : 0.0f;
    return a / (1.0f + b * xPowC) + d * xClamped + e;
}

static inline float charlieLambda(float cosT, float alphaG) {
    float c = clamp(cosT, 1e-4f, 1.0f);
    if (c < 0.5f) {
        return exp(charlieL(c, alphaG));
    }
    return exp(2.0f * charlieL(0.5f, alphaG) - charlieL(1.0f - c, alphaG));
}

static inline float evalSheenAlbedo(float cosT, float alphaG) {
    float v = clamp((alphaG - 0.07f) / (1.0f - 0.07f), 0.0f, 1.0f) * 7.0f;
    float u = clamp((cosT - 0.01f) / (1.0f - 0.01f), 0.0f, 1.0f) * 7.0f;
    int r0 = min(int(v), 6);
    int c0 = min(int(u), 6);
    int r1 = r0 + 1;
    int c1 = c0 + 1;
    float fr = clamp(v - float(r0), 0.0f, 1.0f);
    float fc = clamp(u - float(c0), 0.0f, 1.0f);
    float a00 = kSheenAlbedoLut[r0 * 8 + c0];
    float a01 = kSheenAlbedoLut[r0 * 8 + c1];
    float a10 = kSheenAlbedoLut[r1 * 8 + c0];
    float a11 = kSheenAlbedoLut[r1 * 8 + c1];
    float top = mix(a00, a01, fc);
    float bot = mix(a10, a11, fc);
    return clamp(mix(top, bot, fr), 0.0f, 1.0f);
}

// -----------------------------------------------------------------------------
// Belcour & Barla (2017) Airy Thin-Film Iridescence (KHR_materials_iridescence)
// -----------------------------------------------------------------------------

static inline float3 f0ToIor(float3 f0) {
    float3 sqrtF0 = sqrt(clamp(f0, float3(0.0f), float3(0.9999f)));
    return (float3(1.0f) + sqrtF0) / max(float3(1.0f) - sqrtF0, float3(1e-5f));
}

static inline float iorToF0Scalar(float transmittedIor, float incidentIor) {
    float r = (transmittedIor - incidentIor) / max(transmittedIor + incidentIor, 1e-5f);
    return r * r;
}

static inline float3 iorToF0Vec3(float3 transmittedIor, float incidentIor) {
    float3 r = (transmittedIor - float3(incidentIor)) /
               max(transmittedIor + float3(incidentIor), float3(1e-5f));
    return r * r;
}

static inline float3 evalSensitivity(float opd, float3 shift) {
    // Column-major CIE XYZ -> linear Rec.709 matrix matching Khronos glTF 2.0 spec.
    const float3x3 XYZ_TO_REC709 = float3x3(
        float3(3.2404542f, -0.9692660f, 0.0556434f),
        float3(-1.5371385f, 1.8760108f, -0.2040259f),
        float3(-0.4985314f, 0.0415560f, 1.0572252f));

    float phase = kTwoPi * opd * 1.0e-9f;
    float3 val = float3(5.4856e-13f, 4.4201e-13f, 5.2481e-13f);
    float3 pos = float3(1.6810e+06f, 1.7953e+06f, 2.2084e+06f);
    float3 var = float3(4.3278e+09f, 9.3046e+09f, 6.6121e+09f);

    float phase2 = phase * phase;
    float3 xyz = val * sqrt(kTwoPi * var) * cos(pos * phase + shift) * exp(-phase2 * var);
    xyz.x += 9.7470e-14f * sqrt(kTwoPi * 4.5282e+09f) *
             cos(2.2399e+06f * phase + shift.x) * exp(-4.5282e+09f * phase2);
    xyz /= 1.0685e-7f;

    return XYZ_TO_REC709 * xyz;
}

__attribute__((noinline)) static float3 evalIridescence(float outsideIor, float eta2, float cosTheta1,
                                     float thinFilmThickness, float3 baseF0) {
    float c1 = clamp(cosTheta1, 0.0f, 1.0f);
    float iridescenceIor = mix(outsideIor, eta2, smoothstep(0.0f, 0.03f, thinFilmThickness));
    float etaRatio = outsideIor / max(iridescenceIor, 1e-4f);
    float sinTheta2Sq = (etaRatio * etaRatio) * max(0.0f, 1.0f - c1 * c1);

    // Handle Total Internal Reflection inside the outer interface
    float cosTheta2Sq = 1.0f - sinTheta2Sq;
    if (cosTheta2Sq <= 0.0f) {
        return float3(1.0f);
    }
    float cosTheta2 = sqrt(cosTheta2Sq);

    // First interface (outside medium -> thin film)
    float R0 = iorToF0Scalar(iridescenceIor, outsideIor);
    float R12 = fresnelSchlickScalar(c1, R0);
    float T121 = 1.0f - R12;
    float phi12 = (iridescenceIor < outsideIor) ? kPi : 0.0f;
    float phi21 = kPi - phi12;

    // Second interface (thin film -> base material)
    float3 baseIor = f0ToIor(baseF0);
    float3 R1 = iorToF0Vec3(baseIor, iridescenceIor);
    float3 R23 = fresnelSchlick(cosTheta2, R1);
    float3 phi23 = step(baseIor, float3(iridescenceIor)) * kPi;

    // Optical path difference & phase shift
    float opd = 2.0f * iridescenceIor * thinFilmThickness * cosTheta2;
    float3 phi = float3(phi21) + phi23;

    // Compound Airy reflectance terms
    float3 R123 = clamp(R12 * R23, float3(1e-5f), float3(0.9999f));
    float3 r123 = sqrt(R123);
    float3 Rs = (T121 * T121) * R23 / (float3(1.0f) - R123);

    // Reflectance term for m = 0 (DC term)
    float3 I = float3(R12) + Rs;

    // Reflectance terms for m = 1..2 (Fourier interference sum)
    float3 Cm = Rs - float3(T121);
    for (int m = 1; m <= 2; ++m) {
        Cm *= r123;
        float fm = float(m);
        float3 Sm = 2.0f * evalSensitivity(fm * opd, fm * phi);
        I += Cm * Sm;
    }

    return clamp(I, float3(0.0f), float3(1.0f));
}

struct BsdfMaterial {
    float3 albedo;
    float metallic;
    float roughness;
    float transmission;
    float ior;
    float etaI;
    float etaT;
    float ax;
    float ay;
    float clearcoat;
    float coatAlpha;
    float3 sheenColor;
    float sheenAlpha;
    float iridescence;
    float iridescenceIor;
    float iridescenceThickness;
    float subsurfaceWeight;
    bool enableSpecular;
};

struct LobeProbs {
    float pCoat;
    float pSheen;
    float pSpec;
    float pDiff;
    float pTrans;
    float pSss;
};

__attribute__((noinline)) static LobeProbs computeLobeProbs(BsdfMaterial mat, float3 wo) {
    float cosV = max(wo.z, 1e-4f);
    float fCoatV = fresnelSchlickScalar(cosV, 0.04f);
    float coatAtten = (mat.enableSpecular && mat.clearcoat > 1e-4f)
                          ? max(1.0f - mat.clearcoat * fCoatV, 0.0f)
                          : 1.0f;

    float wCoat = (mat.enableSpecular && mat.clearcoat > 1e-4f)
                      ? max(mat.clearcoat * fCoatV, 0.05f * mat.clearcoat)
                      : 0.0f;

    // Charlie sheen layer sits beneath Clearcoat and above Base Specular/Diffuse/Transmission.
    float sheenMax = maxComp(mat.sheenColor);
    float sheenAttenView = 1.0f;
    float wSheen = 0.0f;
    if (sheenMax > 1e-5f) {
        float sheenEView = evalSheenAlbedo(cosV, mat.sheenAlpha);
        sheenAttenView = clamp(1.0f - sheenMax * sheenEView, 0.0f, 1.0f);
        wSheen = coatAtten * max(sheenMax * sheenEView, 0.05f * sheenMax);
    }

    float baseAttenView = coatAtten * sheenAttenView;
    float opaqueDielWeight = (1.0f - mat.metallic) * (1.0f - mat.transmission);
    float sssBlend = (mat.subsurfaceWeight > 1e-4f) ? clamp(mat.subsurfaceWeight, 0.0f, 1.0f) : 0.0f;
    float diffWeight = opaqueDielWeight * (1.0f - sssBlend);
    float sssWeight = opaqueDielWeight * sssBlend;

    float fDielV = fresnelDielectric(cosV, mat.etaI, mat.etaT);
    float3 fDielVVec = float3(fDielV);
    float3 fMetalVVec = fresnelSchlick(cosV, mat.albedo);
    bool hasIridescence = (mat.iridescence > 1e-4f && mat.iridescenceThickness > 1e-3f);
    if (hasIridescence) {
        float outsideIor = mix(mat.etaI, 1.5f, mat.enableSpecular ? mat.clearcoat : 0.0f);
        if (1.0f - mat.metallic > 1e-4f && fDielV < 0.999999f) {
            float dielF0 = iorToF0Scalar(mat.etaT, mat.etaI);
            float3 iridDielV = evalIridescence(outsideIor, mat.iridescenceIor, cosV,
                                               mat.iridescenceThickness, float3(dielF0));
            fDielVVec = mix(fDielVVec, iridDielV, mat.iridescence);
        }
        if (mat.metallic > 1e-4f) {
            float3 iridMetalV = evalIridescence(outsideIor, mat.iridescenceIor, cosV,
                                                mat.iridescenceThickness, mat.albedo);
            fMetalVVec = mix(fMetalVVec, iridMetalV, mat.iridescence);
        }
    }
    float fDielVMax = maxComp(fDielVVec);
    float3 fBaseV = mix(fDielVVec, fMetalVVec, mat.metallic);
    float fBaseMax = maxComp(fBaseV);

    bool smoothGlass = (mat.roughness < kSmoothGlassRoughnessCutoff);
    float wSpec = 0.0f;
    if (mat.enableSpecular) {
        float specBase;
        if (mat.transmission > 1e-4f && mat.metallic < 0.01f) {
            bool indexMatched = (abs(mat.etaI - mat.etaT) <= 1e-6f);
            specBase = (smoothGlass || indexMatched) ? fDielVMax : max(fDielVMax, 0.05f);
        } else {
            specBase = max(fBaseMax, 0.04f);
        }
        wSpec = baseAttenView * specBase;
    }

    float albedoMax = maxComp(mat.albedo);
    float diffFresnelTerm =
        hasIridescence ? max(1.0f - fDielVMax, 0.15f) : max(1.0f - fDielVMax, 0.0f);
    float wDiff = baseAttenView * diffWeight * diffFresnelTerm * albedoMax;

    float wSss = 0.0f;
    if (sssWeight > 1e-4f) {
        float albedoLum = dot(mat.albedo, float3(0.2126f, 0.7152f, 0.0722f));
        wSss = baseAttenView * sssWeight * max(1.0f - fDielVMax, 0.15f) * max(albedoLum, 0.05f);
    }

    float transTerm = smoothGlass ? max(1.0f - fDielVMax, 0.0f) : max(1.0f - fDielVMax, 0.05f);
    float wTrans = baseAttenView * (1.0f - mat.metallic) * mat.transmission * transTerm;

    float sum = wCoat + wSheen + wSpec + wDiff + wTrans + wSss;
    if (sum <= 1e-8f) {
        return mat.enableSpecular ? LobeProbs{0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}
                                  : LobeProbs{0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    }
    float invSum = 1.0f / sum;
    return LobeProbs{wCoat * invSum, wSheen * invSum, wSpec * invSum, wDiff * invSum,
                     wTrans * invSum, wSss * invSum};
}

__attribute__((noinline)) static float3 evalReflectionBsdf(BsdfMaterial mat, float3 wo, float3 wi,
                                        thread float& outPdf) {
    outPdf = 0.0f;
    if (wo.z <= 1e-6f || wi.z <= 1e-6f) {
        return float3(0.0f);
    }

    float3 hVec = wo + wi;
    float hLenSq = dot(hVec, hVec);
    if (hLenSq <= 1e-12f) {
        return float3(0.0f);
    }
    float3 h = hVec * rsqrt(hLenSq);
    if (h.z <= 0.0f) {
        h = -h;
    }
    float voh = clamp(dot(wo, h), 0.0f, 1.0f);

    LobeProbs lp = computeLobeProbs(mat, wo);

    float3 result = float3(0.0f);
    float pdf = 0.0f;

    // 1. Top Clearcoat GGX lobe (dielectric lacquer IOR = 1.5, F0 = 0.04) with symmetric grazing
    //    transmittance `1 - coat * max(F_coat(wo.z), F_coat(wi.z))` (C4-012).
    float coatAtten = 1.0f;
    if (mat.enableSpecular && mat.clearcoat > 1e-4f) {
        float fCoatH = mat.clearcoat * fresnelSchlickScalar(voh, 0.04f);
        float fCoatO = fresnelSchlickScalar(wo.z, 0.04f);
        float fCoatI = fresnelSchlickScalar(wi.z, 0.04f);
        coatAtten = max(1.0f - mat.clearcoat * max(fCoatO, fCoatI), 0.0f);

        float Dc = ggxAnisoD(h, mat.coatAlpha, mat.coatAlpha);
        float soc = ggxAnisoSlopeTerm(wo, mat.coatAlpha, mat.coatAlpha);
        float sic = ggxAnisoSlopeTerm(wi, mat.coatAlpha, mat.coatAlpha);
        float specCoat = (fCoatH * Dc) / max(2.0f * (wi.z * soc + wo.z * sic), 1e-20f);
        result += float3(specCoat);
        pdf += lp.pCoat * ggxAnisoVndfReflPdf(wo, h, mat.coatAlpha, mat.coatAlpha);
    }

    // 2. Charlie Microfacet Sheen lobe (beneath Clearcoat, above Base Specular/Diffuse)
    float sheenAtten = 1.0f;
    float sheenMax = maxComp(mat.sheenColor);
    if (sheenMax > 1e-5f) {
        float eO = evalSheenAlbedo(wo.z, mat.sheenAlpha);
        float eI = evalSheenAlbedo(wi.z, mat.sheenAlpha);
        sheenAtten = clamp(1.0f - sheenMax * max(eO, eI), 0.0f, 1.0f);

        float dSheen = charlieD(h.z, mat.sheenAlpha);
        float vSheen = 1.0f / max((1.0f + charlieLambda(wo.z, mat.sheenAlpha) +
                                   charlieLambda(wi.z, mat.sheenAlpha)) *
                                      4.0f * wo.z * wi.z,
                                  1e-6f);
        result += (coatAtten * dSheen * vSheen) * mat.sheenColor;
        pdf += lp.pSheen * kInvTwoPi;
    }

    float baseAtten = coatAtten * sheenAtten;
    float sssBlend = (mat.subsurfaceWeight > 1e-4f) ? clamp(mat.subsurfaceWeight, 0.0f, 1.0f) : 0.0f;
    float diffScale = (1.0f - mat.metallic) * (1.0f - mat.transmission) * (1.0f - sssBlend);

    // 3. Base Anisotropic GGX Specular lobe (with Belcour-Barla Airy Thin-Film Iridescence)
    float fDielH = fresnelDielectric(voh, mat.etaI, mat.etaT);
    float3 fDielIrr = float3(fDielH);
    float3 fMetalIrr = fresnelSchlick(voh, mat.albedo);
    if (mat.iridescence > 1e-4f && mat.iridescenceThickness > 1e-3f) {
        float outsideIor = mix(mat.etaI, 1.5f, mat.enableSpecular ? mat.clearcoat : 0.0f);
        if (1.0f - mat.metallic > 1e-4f && fDielH < 0.999999f) {
            float dielF0 = iorToF0Scalar(mat.etaT, mat.etaI);
            float3 iridDiel = evalIridescence(outsideIor, mat.iridescenceIor, voh,
                                              mat.iridescenceThickness, float3(dielF0));
            fDielIrr = mix(float3(fDielH), iridDiel, mat.iridescence);
        }
        if (mat.metallic > 1e-4f) {
            float3 iridMetal = evalIridescence(outsideIor, mat.iridescenceIor, voh,
                                               mat.iridescenceThickness, mat.albedo);
            fMetalIrr = mix(fMetalIrr, iridMetal, mat.iridescence);
        }
    }
    float3 fBase = mix(fDielIrr, fMetalIrr, mat.metallic);

    if (mat.enableSpecular) {
        float Db = ggxAnisoD(h, mat.ax, mat.ay);
        float sob = ggxAnisoSlopeTerm(wo, mat.ax, mat.ay);
        float sib = ggxAnisoSlopeTerm(wi, mat.ax, mat.ay);
        float3 specBase =
            (baseAtten * Db / max(2.0f * (wi.z * sob + wo.z * sib), 1e-20f)) * fBase;
        result += specBase;
        pdf += lp.pSpec * ggxAnisoVndfReflPdf(wo, h, mat.ax, mat.ay);
    }

    // 4. Diffuse Lambertian lobe with roughness-aware symmetric dielectric Fresnel coupling
    //    (strictly reciprocal, energy-conserving <= 1.0 at smooth grazing, no rough dark rim — C4-012).
    if (diffScale > 1e-5f) {
        float avgAlpha = clamp(0.5f * (mat.ax + mat.ay), 0.0f, 1.0f);
        float fDielO = fresnelDielectric(mix(wo.z, 0.5f, avgAlpha), mat.etaI, mat.etaT);
        float fDielI = fresnelDielectric(mix(wi.z, 0.5f, avgAlpha), mat.etaI, mat.etaT);
        float fDiffAtten = max(maxComp(fDielIrr), max(fDielO, fDielI));
        float3 kd = baseAtten * diffScale * max(1.0f - fDiffAtten, 0.0f) * mat.albedo;
        result += kd * kInvPi;
        pdf += lp.pDiff * (wi.z * kInvPi);
    }

    outPdf = pdf;
    return result;
}

struct BsdfSample {
    bool valid;
    bool isDelta;
    bool isTransmission;
    bool isSubsurface;
    bool isRoughBounce;
    float nextMinRoughness;
    float etaScaleFactor;
    float3 wi;
    float3 weight; // throughput multiplier: f * |cosTheta| / pdf
    float pdf;
};

__attribute__((noinline)) static BsdfSample sampleFrontBsdf(BsdfMaterial mat, float3 wo, thread PcgRng& rng) {
    BsdfSample out;
    out.valid = false;
    out.isDelta = false;
    out.isTransmission = false;
    out.isSubsurface = false;
    out.isRoughBounce = false;
    out.nextMinRoughness = 0.0f;
    out.etaScaleFactor = 1.0f;
    out.wi = float3(0.0f, 0.0f, 1.0f);
    out.weight = float3(0.0f);
    out.pdf = 0.0f;

    if (wo.z <= 1e-6f) {
        return out;
    }

    LobeProbs lp = computeLobeProbs(mat, wo);
    float uSelect = rngNextFloat(rng);
    float u1 = rngNextFloat(rng);
    float u2 = rngNextFloat(rng);

    // Branch 1: Clearcoat VNDF reflection
    if (uSelect < lp.pCoat) {
        float3 h = sampleGgxVndfAniso(wo, mat.coatAlpha, mat.coatAlpha, u1, u2);
        float3 wi = reflect(-wo, h);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float pdf = 0.0f;
        float3 f = evalReflectionBsdf(mat, wo, wi, pdf);
        if (pdf <= 1e-12f || !isFiniteFloat(pdf)) {
            return out;
        }
        out.valid = true;
        out.wi = wi;
        out.pdf = pdf;
        out.weight = f * (wi.z / pdf);
        out.isRoughBounce = (mat.coatAlpha > 0.15f);
        out.nextMinRoughness = clamp(sqrt(mat.coatAlpha) * 0.70f, 0.30f, 0.65f);
        return out;
    }

    // Branch 2: Charlie Sheen uniform hemisphere reflection
    if (lp.pSheen > 0.0f && uSelect < lp.pCoat + lp.pSheen) {
        float z = clamp(u1, 0.0f, 1.0f);
        float r = sqrt(max(0.0f, 1.0f - z * z));
        float phi = kTwoPi * u2;
        float3 wi = float3(r * cos(phi), r * sin(phi), z);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float pdf = 0.0f;
        float3 f = evalReflectionBsdf(mat, wo, wi, pdf);
        if (pdf <= 1e-12f || !isFiniteFloat(pdf)) {
            return out;
        }
        out.valid = true;
        out.wi = wi;
        out.pdf = pdf;
        out.weight = f * (wi.z / pdf);
        out.isRoughBounce = (mat.sheenAlpha > 0.15f);
        out.nextMinRoughness = clamp(sqrt(mat.sheenAlpha) * 0.70f, 0.30f, 0.65f);
        return out;
    }

    // Branch 3: Base Anisotropic GGX VNDF reflection
    if (uSelect < lp.pCoat + lp.pSheen + lp.pSpec) {
        float3 h = sampleGgxVndfAniso(wo, mat.ax, mat.ay, u1, u2);
        float3 wi = reflect(-wo, h);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float pdf = 0.0f;
        float3 f = evalReflectionBsdf(mat, wo, wi, pdf);
        if (pdf <= 1e-12f || !isFiniteFloat(pdf)) {
            return out;
        }
        out.valid = true;
        out.wi = wi;
        out.pdf = pdf;
        out.weight = f * (wi.z / pdf);
        float lobeAlpha = sqrt(mat.ax * mat.ay);
        out.isRoughBounce = (lobeAlpha > 0.15f);
        out.nextMinRoughness = clamp(mat.roughness * 0.70f, 0.30f, 0.65f);
        return out;
    }

    // Branch 4: Cosine-weighted Lambertian diffuse reflection
    if (uSelect < lp.pCoat + lp.pSheen + lp.pSpec + lp.pDiff) {
        float3 wi = sampleCosineHemisphere(u1, u2);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float pdf = 0.0f;
        float3 f = evalReflectionBsdf(mat, wo, wi, pdf);
        if (pdf <= 1e-12f || !isFiniteFloat(pdf)) {
            return out;
        }
        out.valid = true;
        out.wi = wi;
        out.pdf = pdf;
        out.weight = f * (wi.z / pdf);
        out.isRoughBounce = true;
        out.nextMinRoughness = clamp(max(mat.roughness, 0.5f) * 0.70f, 0.30f, 0.65f);
        return out;
    }

    // Branch 5: Random-Walk Subsurface Scattering entry (cosine hemisphere inward)
    if (lp.pSss > 1e-8f &&
        (lp.pTrans <= 1e-8f || uSelect < lp.pCoat + lp.pSheen + lp.pSpec + lp.pDiff + lp.pSss)) {
        float3 wi = sampleCosineHemisphere(u1, u2);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float cosV = max(wo.z, 1e-4f);
        float fCoatV = fresnelSchlickScalar(cosV, 0.04f);
        float coatAtten = (mat.enableSpecular && mat.clearcoat > 1e-4f)
                              ? max(1.0f - mat.clearcoat * fCoatV, 0.0f)
                              : 1.0f;
        float sheenMax = maxComp(mat.sheenColor);
        float sheenAttenView =
            (sheenMax > 1e-5f)
                ? clamp(1.0f - sheenMax * evalSheenAlbedo(cosV, mat.sheenAlpha), 0.0f, 1.0f)
                : 1.0f;
        float baseAttenView = coatAtten * sheenAttenView;
        float sssWeight =
            (1.0f - mat.metallic) * (1.0f - mat.transmission) * clamp(mat.subsurfaceWeight, 0.0f, 1.0f);

        float fDielV = fresnelDielectric(cosV, mat.etaI, mat.etaT);
        float3 fDielVVec = float3(fDielV);
        if (mat.iridescence > 1e-4f && mat.iridescenceThickness > 1e-3f &&
            1.0f - mat.metallic > 1e-4f && fDielV < 0.999999f) {
            float outsideIor = mix(mat.etaI, 1.5f, mat.enableSpecular ? mat.clearcoat : 0.0f);
            float dielF0 = iorToF0Scalar(mat.etaT, mat.etaI);
            float3 iridDielV = evalIridescence(outsideIor, mat.iridescenceIor, cosV,
                                               mat.iridescenceThickness, float3(dielF0));
            fDielVVec = mix(fDielVVec, iridDielV, mat.iridescence);
        }
        float fDielVMax = maxComp(fDielVVec);

        out.valid = true;
        out.isSubsurface = true;
        out.isRoughBounce = true;
        out.nextMinRoughness = 0.5f;
        out.wi = wi;
        out.weight = float3((baseAttenView * sssWeight * max(1.0f - fDielVMax, 0.0f)) / lp.pSss);
        out.pdf = wi.z * kInvPi;
        return out;
    }

    // Branch 6: Dielectric Glass Transmission (smooth Snell or rough Walter VNDF)
    if (lp.pTrans <= 1e-8f) {
        return out;
    }

    bool smoothGlass = (mat.roughness < kSmoothGlassRoughnessCutoff);
    float3 h = smoothGlass ? float3(0.0f, 0.0f, 1.0f)
                           : sampleGgxVndfAniso(wo, mat.ax, mat.ay, u1, u2);
    float cosI = clamp(dot(wo, h), 0.0f, 1.0f);
    float eta = mat.etaI / mat.etaT;
    float sin2T = eta * eta * max(0.0f, 1.0f - cosI * cosI);
    if (sin2T >= 1.0f) {
        // Total Internal Reflection at etaI > etaT (e.g., gel -> air bubble) has 1 - F == 0
        // transmittance; 100% of TIR reflection energy is integrated unbiasedly by Branch 3
        // (`fDielH == 1.0` in `evalReflectionBsdf` + `computeLobeProbs`).
        return out;
    }
    float cosT = sqrt(max(0.0f, 1.0f - sin2T));
    float3 wi = safeNormalize(-eta * wo + (eta * cosI - cosT) * h, float3(0.0f, 0.0f, -1.0f));
    if (wi.z >= -1e-6f) {
        return out;
    }

    float fDiel = fresnelDielectric(cosI, mat.etaI, mat.etaT);
    float3 fDielVec = float3(fDiel);
    if (mat.iridescence > 1e-4f && mat.iridescenceThickness > 1e-3f && fDiel < 0.999999f) {
        float outsideIor = mix(mat.etaI, 1.5f, mat.enableSpecular ? mat.clearcoat : 0.0f);
        float f0Diel = iorToF0Scalar(mat.etaT, mat.etaI);
        float3 iridDiel = evalIridescence(outsideIor, mat.iridescenceIor, cosI,
                                          mat.iridescenceThickness, float3(f0Diel));
        fDielVec = mix(fDielVec, iridDiel, mat.iridescence);
    }
    float coatAtten = (mat.enableSpecular && mat.clearcoat > 1e-4f)
                          ? max(1.0f - mat.clearcoat * fresnelSchlickScalar(wo.z, 0.04f), 0.0f)
                          : 1.0f;
    float sheenMax = maxComp(mat.sheenColor);
    float sheenAtten =
        (sheenMax > 1e-5f) ? clamp(1.0f - sheenMax * evalSheenAlbedo(wo.z, mat.sheenAlpha), 0.0f, 1.0f)
                           : 1.0f;
    float gRatio = smoothGlass ? 1.0f
                               : (ggxAnisoG2(wo, wi, mat.ax, mat.ay) /
                                  max(ggxAnisoG1(wo, mat.ax, mat.ay), 1e-6f));
    float3 transEnergy = coatAtten * sheenAtten * (1.0f - mat.metallic) * mat.transmission *
                         max(float3(1.0f) - fDielVec, float3(0.0f));
    // Radiance transport Jacobian `(etaI / etaT)^2` across dielectric interface (C4-025),
    // dividing directly by consistent `lp.pTrans > 1e-8f` (C4-038).
    float etaSq = eta * eta;

    out.valid = true;
    out.isDelta = true;
    out.isTransmission = true;
    out.isRoughBounce = (!smoothGlass && sqrt(mat.ax * mat.ay) > 0.15f);
    out.nextMinRoughness = clamp(mat.roughness * 0.70f, 0.30f, 0.65f);
    out.etaScaleFactor = etaSq;
    out.wi = wi;
    out.pdf = 0.0f;
    out.weight = mat.albedo * transEnergy * ((gRatio * etaSq) / lp.pTrans);
    return out;
}

/// Internal dielectric exit interface (ray exiting active dielectric medium `etaI` -> `etaT`).
__attribute__((noinline)) static BsdfSample sampleInternalDielectric(BsdfMaterial mat, float3 wo, thread PcgRng& rng) {
    BsdfSample out;
    out.valid = false;
    out.isDelta = true;
    out.isTransmission = false;
    out.isSubsurface = false;
    out.isRoughBounce = false;
    out.nextMinRoughness = 0.0f;
    out.etaScaleFactor = 1.0f;
    out.wi = float3(0.0f, 0.0f, 1.0f);
    out.weight = float3(1.0f);
    out.pdf = 0.0f;

    if (wo.z <= 1e-6f) {
        return out;
    }

    bool smoothGlass = (mat.roughness < kSmoothGlassRoughnessCutoff);
    float u1 = rngNextFloat(rng);
    float u2 = rngNextFloat(rng);
    float3 h = smoothGlass ? float3(0.0f, 0.0f, 1.0f)
                           : sampleGgxVndfAniso(wo, mat.ax, mat.ay, u1, u2);
    float cosI = clamp(dot(wo, h), 0.0f, 1.0f);
    float f = fresnelDielectric(cosI, mat.etaI, mat.etaT);
    bool roughGlass = (!smoothGlass && sqrt(mat.ax * mat.ay) > 0.15f);

    if (rngNextFloat(rng) < f) {
        // Internal reflection / Total Internal Reflection
        float3 wi = reflect(-wo, h);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float gRatio = smoothGlass ? 1.0f
                                   : (ggxAnisoG2(wo, wi, mat.ax, mat.ay) /
                                      max(ggxAnisoG1(wo, mat.ax, mat.ay), 1e-6f));
        out.valid = true;
        out.isDelta = true;
        out.isTransmission = false;
        out.isRoughBounce = roughGlass;
        out.nextMinRoughness = clamp(mat.roughness * 0.70f, 0.30f, 0.65f);
        out.wi = wi;
        out.weight = float3(gRatio);
        return out;
    }

    // Refract from incident medium `etaI` into transmitted medium `etaT` (eta = etaI / etaT)
    float eta = mat.etaI / mat.etaT;
    float sin2T = eta * eta * max(0.0f, 1.0f - cosI * cosI);
    if (sin2T >= 1.0f) {
        // Fallback TIR reflection
        float3 wi = reflect(-wo, h);
        if (wi.z <= 1e-6f) {
            return out;
        }
        float gRatio = smoothGlass ? 1.0f
                                   : (ggxAnisoG2(wo, wi, mat.ax, mat.ay) /
                                      max(ggxAnisoG1(wo, mat.ax, mat.ay), 1e-6f));
        out.valid = true;
        out.isDelta = true;
        out.isTransmission = false;
        out.isRoughBounce = roughGlass;
        out.nextMinRoughness = clamp(mat.roughness * 0.70f, 0.30f, 0.65f);
        out.wi = wi;
        out.weight = float3(gRatio);
        return out;
    }

    float cosT = sqrt(max(0.0f, 1.0f - sin2T));
    float3 wi = safeNormalize(-eta * wo + (eta * cosI - cosT) * h, float3(0.0f, 0.0f, -1.0f));
    if (wi.z >= -1e-6f) {
        return out;
    }
    float gRatio = smoothGlass ? 1.0f
                               : (ggxAnisoG2(wo, wi, mat.ax, mat.ay) /
                                  max(ggxAnisoG1(wo, mat.ax, mat.ay), 1e-6f));
    // Radiance transport Jacobian `(etaI / etaT)^2` exiting dielectric interface (C4-025).
    float etaSq = eta * eta;
    out.valid = true;
    out.isDelta = true;
    out.isTransmission = true;
    out.isRoughBounce = roughGlass;
    out.nextMinRoughness = clamp(mat.roughness * 0.70f, 0.30f, 0.65f);
    out.etaScaleFactor = etaSq;
    out.wi = wi;
    out.weight = float3(gRatio * etaSq);
    return out;
}

// -----------------------------------------------------------------------------
// Next-Event Estimation (Point, Directional, Area + MIS, 2D-CDF HDRI + MIS)
// -----------------------------------------------------------------------------

static inline float3 ensureValidShadingNormal(float3 Ng, float3 V, float3 N) {
    float iDotNg = dot(V, Ng);
    if (!(iDotNg > 1e-6f) || !isFiniteFloat(iDotNg)) {
        return Ng;
    }
    float threshold = min(0.9f * iDotNg, 0.01f);
    float iDotN = dot(V, N);
    float3 R = 2.0f * iDotN * N - V;
    if (iDotN > 1e-4f && dot(R, Ng) >= threshold) {
        return N;
    }

    float lo = 0.0f;
    float hi = 1.0f;
    float3 bestN = Ng;
    for (int iter = 0; iter < 8; ++iter) {
        float mid = 0.5f * (lo + hi);
        float3 cand = safeNormalize(mix(N, Ng, mid), Ng);
        float cDotI = dot(V, cand);
        float3 cR = 2.0f * cDotI * cand - V;
        if (cDotI > 1e-4f && dot(cR, Ng) >= threshold) {
            bestN = cand;
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return bestN;
}

static inline float3 offsetOriginForDir(float3 pos, float3 geomN, float rayBias, float3 dir,
                                        bool preferPositive) {
    float d = dot(dir, geomN);
    bool positive = preferPositive ? (d >= 0.0f) : (d > 0.0f);
    return positive ? (pos + geomN * rayBias) : (pos - geomN * rayBias);
}

static inline float3 clampIndirectRadiance(float3 c, float maxLum) {
    if (!isFiniteVec3(c)) {
        return float3(0.0f);
    }
    float3 nonNeg = max(c, float3(0.0f));
    if (maxLum <= 0.0f) {
        return nonNeg;
    }
    // Rec.709 luminance firefly clamp with prior finite guard so +Inf * 0 never yields NaN (C4-015).
    float lum = 0.2126f * nonNeg.r + 0.7152f * nonNeg.g + 0.0722f * nonNeg.b;
    if (!isFiniteFloat(lum)) {
        return float3(0.0f);
    }
    if (lum > maxLum && lum > 1e-8f) {
        return nonNeg * (maxLum / lum);
    }
    return nonNeg;
}

static inline void addPathRadiance(thread float3& radiance, float3 contrib, uint bounce,
                                   float fireflyClamp) {
    if (!isFiniteVec3(contrib)) {
        return;
    }
    float3 nonNeg = max(contrib, float3(0.0f));
    if (bounce > 0u && fireflyClamp > 0.0f) {
        radiance += clampIndirectRadiance(nonNeg, fireflyClamp);
    } else {
        radiance += nonNeg;
    }
}

// -----------------------------------------------------------------------------
// Unbiased Volumetric Path Tracing (Delta / Ratio Tracking — Issue #79)
// -----------------------------------------------------------------------------

static inline float evalHenyeyGreenstein(float cosTheta, float g) {
    float c = clamp(cosTheta, -1.0f, 1.0f);
    float gg = clamp(g, -0.99f, 0.99f);
    float denom = max(1.0f + gg * gg - 2.0f * gg * c, 1e-6f);
    return (1.0f - gg * gg) / (4.0f * kPi * denom * sqrt(denom));
}

static inline float hashGrid3(int ix, int iy, int iz) {
    uint h = uint(ix) * 374761393u + uint(iy) * 668265263u + uint(iz) * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= (h >> 16u);
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline float valueNoise3D(float3 p) {
    if (!isFiniteVec3(p)) {
        return 0.5f;
    }
    float3 safeP = clamp(p, float3(-1e7f), float3(1e7f));
    float3 fl = floor(safeP);
    float3 f = safeP - fl;
    float3 u = f * f * (float3(3.0f) - 2.0f * f);
    int ix = int(fl.x);
    int iy = int(fl.y);
    int iz = int(fl.z);
    float c000 = hashGrid3(ix, iy, iz);
    float c100 = hashGrid3(ix + 1, iy, iz);
    float c010 = hashGrid3(ix, iy + 1, iz);
    float c110 = hashGrid3(ix + 1, iy + 1, iz);
    float c001 = hashGrid3(ix, iy, iz + 1);
    float c101 = hashGrid3(ix + 1, iy, iz + 1);
    float c011 = hashGrid3(ix, iy + 1, iz + 1);
    float c111 = hashGrid3(ix + 1, iy + 1, iz + 1);
    float x00 = mix(c000, c100, u.x);
    float x10 = mix(c010, c110, u.x);
    float x01 = mix(c001, c101, u.x);
    float x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

static inline float fbmNoise3D(float3 p) {
    // 3 octaves normalized strictly to [0, 1]
    float n0 = valueNoise3D(p);
    float n1 = valueNoise3D(p * 2.03f + float3(13.7f, -7.3f, 5.1f));
    float n2 = valueNoise3D(p * 4.07f + float3(-9.2f, 17.4f, -11.8f));
    return clamp((n0 * 0.5714286f) + (n1 * 0.2857143f) + (n2 * 0.1428571f), 0.0f, 1.0f);
}

static inline bool isVolumeHomogeneous(constant GpuPtRenderParams& params) {
    float heightFalloff =
        (isFiniteFloat(params.volumeHeteroParams.x) && params.volumeHeteroParams.x > 0.0f)
            ? params.volumeHeteroParams.x
            : 0.0f;
    float noiseStrength = isFiniteFloat(params.volumeHeteroParams.z)
                              ? clamp(params.volumeHeteroParams.z, 0.0f, 1.0f)
                              : 0.0f;
    return heightFalloff <= 1e-5f && noiseStrength <= 1e-5f;
}

static inline float evalVolumeSigmaT(constant GpuPtRenderParams& params, float3 p) {
    float sigmaMaj = params.fogDensity;
    if (!(sigmaMaj > 0.0f) || !isFiniteFloat(sigmaMaj)) {
        return 0.0f;
    }
    float sigma = sigmaMaj;
    float heightFalloff =
        (isFiniteFloat(params.volumeHeteroParams.x) && params.volumeHeteroParams.x > 0.0f)
            ? params.volumeHeteroParams.x
            : 0.0f;
    if (heightFalloff > 1e-5f) {
        float baseHeight =
            isFiniteFloat(params.volumeHeteroParams.y) ? params.volumeHeteroParams.y : 0.0f;
        sigma *= exp(-heightFalloff * max(0.0f, p.y - baseHeight));
    }
    float noiseStrength = isFiniteFloat(params.volumeHeteroParams.z)
                              ? clamp(params.volumeHeteroParams.z, 0.0f, 1.0f)
                              : 0.0f;
    if (noiseStrength > 1e-5f) {
        float noiseScale =
            (isFiniteFloat(params.volumeHeteroParams.w) && params.volumeHeteroParams.w > 0.0f)
                ? params.volumeHeteroParams.w
                : 0.5f;
        float n = fbmNoise3D(p * noiseScale);
        sigma *= mix(1.0f, n, noiseStrength);
    }
    return isFiniteFloat(sigma) ? clamp(sigma, 0.0f, sigmaMaj) : 0.0f;
}

/// Evaluates unbiased volumetric transmittance along `ray` over `[0, min(dist, kMaxVolumeDist)]`:
/// analytical Beer-Lambert for homogeneous media and Ratio Tracking for heterogeneous media.
__attribute__((noinline)) static float evalVolumeTransmittance(constant GpuPtRenderParams& params, Ray ray,
                                            float dist, thread PcgRng& rng) {
    if (params.enableVolumetricFog == 0u || !(params.fogDensity > 0.0f) ||
        !isFiniteFloat(params.fogDensity)) {
        return 1.0f;
    }
    float d = isNanFloat(dist) ? 0.0f : min(max(dist, 0.0f), kMaxVolumeDist);
    if (d <= 1e-6f) {
        return 1.0f;
    }
    if (isVolumeHomogeneous(params)) {
        return clamp(exp(-params.fogDensity * d), 0.0f, 1.0f);
    }
    float tr = 1.0f;
    float t = 0.0f;
    float invMaj = 1.0f / params.fogDensity;
    for (uint step = 0u; step < kMaxDeltaTrackingSteps; ++step) {
        t += -log(max(1.0f - rngNextFloat(rng), 1e-7f)) * invMaj;
        if (!isFiniteFloat(t) || t >= d) {
            break;
        }
        tr *= clamp(1.0f - evalVolumeSigmaT(params, ray.origin + ray.dir * t) * invMaj, 0.0f, 1.0f);
        if (tr <= 1e-4f) {
            return 0.0f;
        }
    }
    return tr;
}

/// Samples a free-flight volumetric scatter distance along `ray` over `[0, maxTrackT]` via
/// analytical exponential sampling (homogeneous) or Woodcock Delta Tracking (heterogeneous).
__attribute__((noinline)) static bool sampleVolumeScatterDistance(constant GpuPtRenderParams& params, Ray ray,
                                               float maxTrackT, thread PcgRng& rng,
                                               thread float& outTScatter) {
    if (params.enableVolumetricFog == 0u || !(params.fogDensity > 0.0f) ||
        !isFiniteFloat(params.fogDensity) || !(maxTrackT > kBiasedRayTMin)) {
        return false;
    }
    float sigmaMaj = params.fogDensity;
    float invMaj = 1.0f / sigmaMaj;
    if (isVolumeHomogeneous(params)) {
        float t = -log(max(1.0f - rngNextFloat(rng), 1e-7f)) * invMaj;
        if (isFiniteFloat(t) && t < maxTrackT) {
            outTScatter = t;
            return true;
        }
        return false;
    }
    float t = 0.0f;
    for (uint step = 0u; step < kMaxDeltaTrackingSteps; ++step) {
        t += -log(max(1.0f - rngNextFloat(rng), 1e-7f)) * invMaj;
        if (!isFiniteFloat(t) || t >= maxTrackT) {
            return false;
        }
        float sigmaT = evalVolumeSigmaT(params, ray.origin + ray.dir * t);
        if (rngNextFloat(rng) * sigmaMaj < sigmaT) {
            outTScatter = t;
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Issue #82: Online Directional Path Guiding (Spatial-Hash 8x8 Equal-Area Sphere
//            CDF + Defensive One-Sample MIS — 100% CPU/GPU Parity)
// -----------------------------------------------------------------------------

static inline uint hashGuidingCell(int ix, int iy, int iz) {
    uint ux = uint(ix) * 73856093u;
    uint uy = uint(iy) * 19349663u;
    uint uz = uint(iz) * 83492791u;
    return (ux ^ uy ^ uz) & kGuidingCellMask;
}

static inline uint lookupGuidingCellIndex(float3 worldPos, constant GpuPtRenderParams& params,
                                          thread bool& outOk) {
    outOk = false;
    float invCellSize = params.guidingOriginAndInvSize.w;
    if (!(invCellSize > 0.0f) || !isFiniteFloat(invCellSize) || !isFiniteVec3(worldPos)) {
        return 0u;
    }
    float3 rel = (worldPos - params.guidingOriginAndInvSize.xyz) * invCellSize;
    if (!isFiniteVec3(rel) || maxAbsComponent(rel) > 1e8f) {
        return 0u;
    }
    int ix = int(floor(rel.x));
    int iy = int(floor(rel.y));
    int iz = int(floor(rel.z));
    outOk = true;
    return hashGuidingCell(ix, iy, iz);
}

static inline uint dirToGuidingBin(float3 d) {
    float azimuth = (d.x == 0.0f && d.z == 0.0f) ? 0.0f : atan2(d.z, d.x);
    float u = azimuth * kInvTwoPi + 0.5f;
    u = u - floor(u);
    if (u >= 1.0f || u < 0.0f || !isFiniteFloat(u)) {
        u = 0.0f;
    }
    float v = clamp(0.5f * (1.0f - clamp(d.y, -1.0f, 1.0f)), 0.0f, 0.999999f);
    uint bx = min(uint(u * float(kGuidingGridDim)), kGuidingGridDim - 1u);
    uint by = min(uint(v * float(kGuidingGridDim)), kGuidingGridDim - 1u);
    return by * kGuidingGridDim + bx;
}

static inline float3 equalAreaUvToDir(float2 uv) {
    float y = clamp(1.0f - 2.0f * uv.y, -1.0f, 1.0f);
    float r = sqrt(max(0.0f, 1.0f - y * y));
    float phi = (uv.x - 0.5f) * kTwoPi;
    return float3(r * cos(phi), y, r * sin(phi));
}

__attribute__((noinline)) static float evalGuidingPdf(const device GpuGuidingCell& cell,
                                                      float3 worldDir) {
    if (cell.valid == 0u) {
        return 0.0f;
    }
    float3 d = safeNormalize(worldDir, float3(0.0f, 1.0f, 0.0f));
    uint bin = dirToGuidingBin(d);
    float pmf = cell.cdf[bin + 1u] - cell.cdf[bin];
    if (!(pmf > 0.0f) || !isFiniteFloat(pmf)) {
        return 0.0f;
    }
    float pdf = pmf * kGuidingInvBinSolidAngle;
    return (isFiniteFloat(pdf) && pdf > 0.0f) ? pdf : 0.0f;
}

__attribute__((noinline)) static bool sampleGuidingDirection(const device GpuGuidingCell& cell,
                                                             thread PcgRng& rng,
                                                             thread float3& outDir,
                                                             thread float& outPdf) {
    outDir = float3(0.0f, 1.0f, 0.0f);
    outPdf = 0.0f;
    if (cell.valid == 0u) {
        return false;
    }

    float uBin = rngNextFloat(rng);
    float uSubX = clamp(rngNextFloat(rng), 0.0f, 0.999999f);
    float uSubY = clamp(rngNextFloat(rng), 0.0f, 0.999999f);

    uint bin = binarySearchCdf(cell.cdf, 0u, kGuidingBinCount, uBin);
    float pmf = cell.cdf[bin + 1u] - cell.cdf[bin];
    if (!(pmf > 1e-12f) || !isFiniteFloat(pmf)) {
        return false;
    }

    float pdf = pmf * kGuidingInvBinSolidAngle;
    if (!isFiniteFloat(pdf) || !(pdf > 1e-12f)) {
        return false;
    }

    uint bx = bin & (kGuidingGridDim - 1u);
    uint by = bin / kGuidingGridDim;
    float invDim = 1.0f / float(kGuidingGridDim);
    float2 uv = float2((float(bx) + uSubX) * invDim, (float(by) + uSubY) * invDim);
    float3 dir = equalAreaUvToDir(uv);
    if (!isFiniteVec3(dir)) {
        return false;
    }
    outDir = safeNormalize(dir, float3(0.0f, 1.0f, 0.0f));
    outPdf = pdf;
    return true;
}

__attribute__((noinline)) static BsdfSample sampleGuidedFrontBsdf(
    BsdfMaterial mat, float3 woLocal, float3 geomN, float3 T, float3 B, float3 N,
    const device GpuGuidingCell& cell, float alphaGuide, thread PcgRng& rng) {
    float oneMinusAlpha = 1.0f - alphaGuide;
    if (rngNextFloat(rng) < alphaGuide) {
        BsdfSample out;
        out.valid = false;
        out.isDelta = false;
        out.isTransmission = false;
        out.isSubsurface = false;
        out.isRoughBounce = true;
        out.nextMinRoughness = clamp(max(mat.roughness, 0.5f) * 0.70f, 0.30f, 0.65f);
        out.etaScaleFactor = 1.0f;
        out.wi = float3(0.0f, 0.0f, 1.0f);
        out.weight = float3(0.0f);
        out.pdf = 0.0f;

        float3 dirWorld = float3(0.0f, 1.0f, 0.0f);
        float pGuide = 0.0f;
        if (!sampleGuidingDirection(cell, rng, dirWorld, pGuide)) {
            return out;
        }
        if (dot(dirWorld, geomN) <= 1e-5f) {
            return out;
        }
        float3 wiLocal = float3(dot(dirWorld, T), dot(dirWorld, B), dot(dirWorld, N));
        if (wiLocal.z <= 1e-5f) {
            return out;
        }
        float pBsdf = 0.0f;
        float3 f = evalReflectionBsdf(mat, woLocal, wiLocal, pBsdf);
        float pMix = oneMinusAlpha * pBsdf + alphaGuide * pGuide;
        if (!(pMix > 1e-12f) || !isFiniteFloat(pMix) || maxComp(f) <= 1e-12f) {
            return out;
        }
        float3 w = f * (wiLocal.z / pMix);
        if (!isFiniteVec3(w)) {
            return out;
        }
        out.valid = true;
        out.wi = wiLocal;
        out.pdf = pMix;
        out.weight = w;
        return out;
    }

    BsdfSample bsdf = sampleFrontBsdf(mat, woLocal, rng);
    if (!bsdf.valid || !isFiniteVec3(bsdf.weight)) {
        return bsdf;
    }
    if (bsdf.isDelta || bsdf.isTransmission || bsdf.isSubsurface) {
        bsdf.weight /= oneMinusAlpha;
        bsdf.valid = isFiniteVec3(bsdf.weight);
        return bsdf;
    }
    if (!(bsdf.pdf > 1e-12f) || !isFiniteFloat(bsdf.pdf)) {
        bsdf.valid = false;
        return bsdf;
    }
    float3 wiWorld = safeNormalize(bsdf.wi.x * T + bsdf.wi.y * B + bsdf.wi.z * N, N);
    float pGuide = evalGuidingPdf(cell, wiWorld);
    float pMix = oneMinusAlpha * bsdf.pdf + alphaGuide * pGuide;
    if (!(pMix > 1e-12f) || !isFiniteFloat(pMix)) {
        bsdf.valid = false;
        return bsdf;
    }
    bsdf.weight *= (bsdf.pdf / pMix);
    bsdf.pdf = pMix;
    bsdf.valid = isFiniteVec3(bsdf.weight);
    return bsdf;
}

__attribute__((noinline)) static float3 evaluateSingleLightNee(
    const device GpuPtLight* lights, uint lightIdx, float pSelect, float3 hitPos, float3 geomN,
    float3 T, float3 B, float3 N, float3 woLocal, BsdfMaterial mat, float rayBias,
    bool isTerminalBounce, const device GpuPtObject* objects, const device GpuBvhNode* bvhNodes,
    const device uint* bvhPrims, MeshBuffers meshes, TextureBuffers textures,
    const device GpuGuidingCell* guidingCells, uint guidingCellIdx, float vertexAlphaGuide,
    constant GpuPtRenderParams& params, thread PcgRng& rng,
    thread uint& rayCount RS_HWRT_PARAMS) {
    const device GpuPtLight& light = lights[lightIdx];
    uint ltype = uint(light.posAndType.w + 0.5f);
    float3 lightRadiance = light.radianceAndFlags.rgb;
    if (!isFiniteVec3(lightRadiance) ||
        max(lightRadiance.r, max(lightRadiance.g, lightRadiance.b)) <= 1e-9f) {
        return float3(0.0f);
    }

    float3 L = float3(0.0f, 1.0f, 0.0f);
    float shadowMaxT = kMaxRayT;
    float lightDist = kMaxVolumeDist;
    float3 effectiveLi = float3(0.0f);
    float pdfLight = 0.0f;
    bool useMis = false;
    uint ignoreLightIdx = 0xFFFFFFFFu;

    if (ltype == kLightPoint) {
        float3 lightPos = light.posAndType.xyz;
        float lightRadius = light.dirAndRadius.w;
        float3 samplePos = lightPos;
        if (lightRadius > 1e-5f) {
            float3 toCenter = lightPos - hitPos;
            float centerDistSq = dot(toCenter, toCenter);
            if (centerDistSq > lightRadius * lightRadius) {
                float3 diskN = -toCenter * rsqrt(centerDistSq);
                float3 dT = makeFallbackTangent(diskN);
                float3 dB = cross(diskN, dT);
                float2 disk =
                    sampleConcentricDisk(float2(rngNextFloat(rng), rngNextFloat(rng))) * lightRadius;
                samplePos = lightPos + dT * disk.x + dB * disk.y;
            }
            // When d <= radius, fall back smoothly to `lightPos` without blacking out (C4-002).
        }
        float3 toLight = samplePos - hitPos;
        float distSq = dot(toLight, toLight);
        if (distSq < 1e-10f) {
            return float3(0.0f);
        }
        float dist = sqrt(distSq);
        L = toLight / dist;
        // Physical inverse-square attenuation matching CPU (C4-002).
        float atten = 1.0f / max(distSq, 1e-4f);
        effectiveLi = lightRadiance * (atten / pSelect);
        shadowMaxT = dist - 2.0f * rayBias;
        lightDist = dist;
    } else if (ltype == kLightDirectional) {
        float3 dirToLight = safeNormalize(light.dirAndRadius.xyz, float3(0.0f, 1.0f, 0.0f));
        float angRad = light.dirAndRadius.w;
        if (angRad > 1e-5f) {
            float cosMax = cos(angRad);
            float cosTheta = mix(cosMax, 1.0f, rngNextFloat(rng));
            float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
            float phi = kTwoPi * rngNextFloat(rng);
            float3 dT = makeFallbackTangent(dirToLight);
            float3 dB = cross(dirToLight, dT);
            L = safeNormalize(sinTheta * (cos(phi) * dT + sin(phi) * dB) + cosTheta * dirToLight,
                              dirToLight);
        } else {
            L = dirToLight;
        }
        effectiveLi = lightRadiance / pSelect;
        shadowMaxT = kMaxRayT;
        lightDist = kMaxVolumeDist;
    } else {
        // Rectangular Area light (exact solid-angle PDF + Power-Heuristic MIS)
        float width = max(light.axisUAndWidth.w, 1e-4f);
        float height = max(light.axisVAndHeight.w, 1e-4f);
        float area = width * height;
        float su = (rngNextFloat(rng) - 0.5f) * width;
        float sv = (rngNextFloat(rng) - 0.5f) * height;
        float3 samplePos =
            light.posAndType.xyz + light.axisUAndWidth.xyz * su + light.axisVAndHeight.xyz * sv;

        float3 toLight = samplePos - hitPos;
        float distSq = dot(toLight, toLight);
        if (distSq < 1e-10f) {
            return float3(0.0f);
        }
        float dist = sqrt(distSq);
        L = toLight / dist;

        float rawCosLight = dot(light.dirAndRadius.xyz, -L);
        bool doubleSided = (light.radianceAndFlags.w > 0.5f);
        float cosLight = doubleSided ? abs(rawCosLight) : rawCosLight;
        if (cosLight <= 1e-6f) {
            return float3(0.0f);
        }

        pdfLight = pSelect * distSq / max(area * cosLight, 1e-12f);
        if (pdfLight <= 1e-12f || !isFiniteFloat(pdfLight)) {
            return float3(0.0f);
        }
        effectiveLi = lightRadiance / pdfLight;
        shadowMaxT = dist - 2.0f * rayBias;
        lightDist = dist;
        useMis = true;
        ignoreLightIdx = lightIdx;
    }

    float ndotl = dot(N, L);
    if (ndotl <= 1e-6f || dot(geomN, L) <= 1e-6f) {
        return float3(0.0f);
    }

    float3 wiLocal = float3(dot(L, T), dot(L, B), ndotl);
    float pdfBsdf = 0.0f;
    float3 f = evalReflectionBsdf(mat, woLocal, wiLocal, pdfBsdf);
    if (max(f.r, max(f.g, f.b)) <= 1e-12f) {
        return float3(0.0f);
    }

    float shadowTrans = 1.0f;
    float3 shadowOrigin = offsetOriginForDir(hitPos, geomN, rayBias, L, true);
    if (params.enableShadows != 0u && shadowMaxT > kBiasedRayTMin) {
        shadowTrans = traceShadowTransmittance(
            objects, lights, bvhNodes, bvhPrims, meshes, textures, params, Ray{shadowOrigin, L},
            shadowMaxT, ignoreLightIdx, rayCount RS_HWRT_ARGS);
        if (shadowTrans <= 0.0f) {
            return float3(0.0f);
        }
    }
    if (params.enableVolumetricFog != 0u &&
        (ltype != kLightDirectional || params.volumeHeteroParams.x > 1e-5f)) {
        shadowTrans *= evalVolumeTransmittance(params, Ray{shadowOrigin, L}, lightDist, rng);
        if (shadowTrans <= 0.0f) {
            return float3(0.0f);
        }
    }

    // Terminal vertex traces no continuation BSDF ray -> MIS weight = 1.0 (C4-005).
    float misW = 1.0f;
    if (useMis && !isTerminalBounce) {
        float pdfScatter = pdfBsdf;
        if (vertexAlphaGuide > 0.0f) {
            float pdfGuide = evalGuidingPdf(guidingCells[guidingCellIdx], L);
            pdfScatter = (1.0f - vertexAlphaGuide) * pdfBsdf + vertexAlphaGuide * pdfGuide;
        }
        misW = powerHeuristic(pdfLight, pdfScatter);
    }
    return effectiveLi * f * (ndotl * misW * shadowTrans);
}

static inline float evalEmissiveAreaPdf(const device GpuPtObject& obj,
                                        GpuEmissiveEmitter emitter, float3 worldGeomN) {
    if (!(emitter.invAreaOrScale > 0.0f) || !isFiniteFloat(emitter.invAreaOrScale)) {
        return 0.0f;
    }
    uint prim = uint(obj.primAndTex1.y);
    if (prim == kPrimMesh || prim == kPrimPlane || prim == kPrimBox) {
        return emitter.invAreaOrScale;
    }
    float3 c0 = float3(obj.modelRow0.x, obj.modelRow1.x, obj.modelRow2.x);
    float3 c1 = float3(obj.modelRow0.y, obj.modelRow1.y, obj.modelRow2.y);
    float3 c2 = float3(obj.modelRow0.z, obj.modelRow1.z, obj.modelRow2.z);
    float3 ltN = float3(dot(c0, worldGeomN), dot(c1, worldGeomN), dot(c2, worldGeomN));
    float pA = emitter.invAreaOrScale * length(ltN);
    return (isFiniteFloat(pA) && pA > 0.0f) ? pA : 0.0f;
}

static inline float evalEmissiveHitNeePdf(const device GpuPtObject* objects,
                                          EmissiveBuffers emissives,
                                          constant GpuPtRenderParams& params, SceneHit hit,
                                          float cosLight) {
    const float kMinEmissiveCosLight = 1e-4f;
    const float kMinEmissiveDistSq = 1e-8f;
    if (params.emissiveCount == 0u || cosLight <= kMinEmissiveCosLight) {
        return 0.0f;
    }
    float distSq = hit.t * hit.t;
    if (!(distSq > kMinEmissiveDistSq) || !isFiniteFloat(distSq)) {
        return 0.0f;
    }
    const device GpuPtObject& obj = objects[hit.objIndex];
    int baseOffset = obj.primAndTex1.z;
    if (baseOffset < 0) {
        return 0.0f;
    }
    uint emitterIdx = uint(baseOffset) + (hit.isMesh ? hit.triIndex : 0u);
    if (emitterIdx >= params.emissiveCount) {
        return 0.0f;
    }
    GpuEmissiveEmitter emitter = emissives.emitters[emitterIdx];
    if (!(emitter.pmf > 0.0f)) {
        return 0.0f;
    }
    float pA = evalEmissiveAreaPdf(obj, emitter, hit.geometricNormal);
    if (!(pA > 0.0f)) {
        return 0.0f;
    }
    float pNee = (emitter.pmf * pA * distSq) / cosLight;
    return (isFiniteFloat(pNee) && pNee > 1e-12f) ? pNee : 0.0f;
}

struct EmissivePointSample {
    bool valid;
    GpuEmissiveEmitter emitter;
    float3 samplePos;
    float3 outwardWorldN;
    float2 sampleUv;
    bool hasSampleUv;
};

__attribute__((noinline)) static EmissivePointSample sampleEmissiveGeometryPoint(
    const device GpuPtObject* objects, MeshBuffers meshes, EmissiveBuffers emissives,
    constant GpuPtRenderParams& params, thread PcgRng& rng) {
    EmissivePointSample out;
    out.valid = false;
    out.samplePos = float3(0.0f);
    out.outwardWorldN = float3(0.0f, 1.0f, 0.0f);
    out.sampleUv = float2(0.0f);
    out.hasSampleUv = false;

    if (params.emissiveCount == 0u) {
        return out;
    }

    float uPick = rngNextFloat(rng);
    uint emitterIdx = binarySearchCdf(emissives.cdf, 0u, params.emissiveCount, uPick);
    if (emitterIdx >= params.emissiveCount) {
        return out;
    }
    GpuEmissiveEmitter emitter = emissives.emitters[emitterIdx];
    if (!(emitter.pmf > 0.0f) || !(emitter.invAreaOrScale > 0.0f) ||
        emitter.objectIndex >= params.objectCount) {
        return out;
    }
    out.emitter = emitter;

    const device GpuPtObject& emObj = objects[emitter.objectIndex];
    uint prim = uint(emObj.primAndTex1.y);

    float uPart = rngNextFloat(rng);
    float u1 = rngNextFloat(rng);
    float u2 = rngNextFloat(rng);

    if (prim == kPrimMesh) {
        int meshIdx = emObj.meshAndTex0.x;
        if (meshIdx < 0 || uint(meshIdx) >= params.meshCount) {
            return out;
        }
        const device GpuMeshDesc& desc = meshes.descs[meshIdx];
        if (emitter.triangleIndex >= desc.triangleCount) {
            return out;
        }
        uint idxBase = desc.indexOffset + emitter.triangleIndex * 3u;
        uint i0 = desc.vertexOffset + meshes.indices[idxBase + 0u];
        uint i1 = desc.vertexOffset + meshes.indices[idxBase + 1u];
        uint i2 = desc.vertexOffset + meshes.indices[idxBase + 2u];

        const device GpuMeshVertex& mv0 = meshes.vertices[i0];
        const device GpuMeshVertex& mv1 = meshes.vertices[i1];
        const device GpuMeshVertex& mv2 = meshes.vertices[i2];

        float su0 = sqrt(max(0.0f, u1));
        float b0 = 1.0f - su0;
        float b1 = u2 * su0;
        float b2 = 1.0f - b0 - b1;

        float3 p0 = mv0.posAndU.xyz;
        float3 p1 = mv1.posAndU.xyz;
        float3 p2 = mv2.posAndU.xyz;
        float3 pLocal = p0 * b0 + p1 * b1 + p2 * b2;
        float3 localGeomN = safeNormalizeCross(p1 - p0, p2 - p0, float3(0.0f, 1.0f, 0.0f));

        out.samplePos = float3(dot(emObj.modelRow0.xyz, pLocal) + emObj.modelRow0.w,
                               dot(emObj.modelRow1.xyz, pLocal) + emObj.modelRow1.w,
                               dot(emObj.modelRow2.xyz, pLocal) + emObj.modelRow2.w);
        out.outwardWorldN = safeNormalize(float3(dot(emObj.normRow0.xyz, localGeomN),
                                                 dot(emObj.normRow1.xyz, localGeomN),
                                                 dot(emObj.normRow2.xyz, localGeomN)),
                                          float3(0.0f, 1.0f, 0.0f));

        if ((desc.flags & kMeshFlagHasTexCoords) != 0u) {
            float2 uv0 = float2(mv0.posAndU.w, mv0.normAndV.w);
            float2 uv1 = float2(mv1.posAndU.w, mv1.normAndV.w);
            float2 uv2 = float2(mv2.posAndU.w, mv2.normAndV.w);
            out.sampleUv = uv0 * b0 + uv1 * b1 + uv2 * b2;
            out.hasSampleUv = true;
        }
    } else {
        float3 pLocal = float3(0.0f);
        float3 nLocal = float3(0.0f, 1.0f, 0.0f);
        if (prim == kPrimPlane) {
            pLocal = float3(u1 - 0.5f, 0.0f, u2 - 0.5f);
            nLocal = float3(0.0f, 1.0f, 0.0f);
        } else if (prim == kPrimBox) {
            float3 c0 = float3(emObj.modelRow0.x, emObj.modelRow1.x, emObj.modelRow2.x);
            float3 c1 = float3(emObj.modelRow0.y, emObj.modelRow1.y, emObj.modelRow2.y);
            float3 c2 = float3(emObj.modelRow0.z, emObj.modelRow1.z, emObj.modelRow2.z);
            float aX = length(cross(c1, c2));
            float aY = length(cross(c2, c0));
            float aZ = length(cross(c0, c1));
            float halfSum = aX + aY + aZ;
            if (!(halfSum > 1e-12f) || !isFiniteFloat(halfSum)) {
                return out;
            }
            float pick = uPart * halfSum;
            if (pick < aX) {
                float sign = (pick < 0.5f * aX) ? -1.0f : 1.0f;
                pLocal = float3(0.5f * sign, u1 - 0.5f, u2 - 0.5f);
                nLocal = float3(sign, 0.0f, 0.0f);
            } else if (pick < aX + aY) {
                float sign = ((pick - aX) < 0.5f * aY) ? -1.0f : 1.0f;
                pLocal = float3(u1 - 0.5f, 0.5f * sign, u2 - 0.5f);
                nLocal = float3(0.0f, sign, 0.0f);
            } else {
                float sign = ((pick - aX - aY) < 0.5f * aZ) ? -1.0f : 1.0f;
                pLocal = float3(u1 - 0.5f, u2 - 0.5f, 0.5f * sign);
                nLocal = float3(0.0f, 0.0f, sign);
            }
        } else if (prim == kPrimSphere) {
            float z = 1.0f - 2.0f * u1;
            float r = sqrt(max(0.0f, 1.0f - z * z));
            float phi = kTwoPi * u2;
            nLocal = float3(r * cos(phi), z, r * sin(phi));
            pLocal = 0.5f * nLocal;
        } else if (prim == kPrimCylinder) {
            if (uPart < (2.0f / 3.0f)) {
                float phi = kTwoPi * u1;
                float cp = cos(phi);
                float sp = sin(phi);
                pLocal = float3(0.5f * cp, u2 - 0.5f, 0.5f * sp);
                nLocal = float3(cp, 0.0f, sp);
            } else {
                float sign = (uPart < (5.0f / 6.0f)) ? 1.0f : -1.0f;
                float r = 0.5f * sqrt(max(0.0f, u1));
                float phi = kTwoPi * u2;
                pLocal = float3(r * cos(phi), 0.5f * sign, r * sin(phi));
                nLocal = float3(0.0f, sign, 0.0f);
            }
        } else {
            // kPrimCone: side = sqrt(5)/(1 + sqrt(5)), base = 1/(1 + sqrt(5))
            const float kConeSideFrac = 0.6909830056f;
            const float kConeNormalY = 0.4472135955f;
            const float kConeRadialScale = 0.8944271910f;
            if (uPart < kConeSideFrac) {
                float s = sqrt(max(0.0f, u1));
                float phi = kTwoPi * u2;
                float cp = cos(phi);
                float sp = sin(phi);
                float r = 0.5f * s;
                pLocal = float3(r * cp, 0.5f - s, r * sp);
                nLocal = float3(kConeRadialScale * cp, kConeNormalY, kConeRadialScale * sp);
            } else {
                float r = 0.5f * sqrt(max(0.0f, u1));
                float phi = kTwoPi * u2;
                pLocal = float3(r * cos(phi), -0.5f, r * sin(phi));
                nLocal = float3(0.0f, -1.0f, 0.0f);
            }
        }

        out.samplePos = float3(dot(emObj.modelRow0.xyz, pLocal) + emObj.modelRow0.w,
                               dot(emObj.modelRow1.xyz, pLocal) + emObj.modelRow1.w,
                               dot(emObj.modelRow2.xyz, pLocal) + emObj.modelRow2.w);
        out.outwardWorldN = safeNormalize(float3(dot(emObj.normRow0.xyz, nLocal),
                                                 dot(emObj.normRow1.xyz, nLocal),
                                                 dot(emObj.normRow2.xyz, nLocal)),
                                          float3(0.0f, 1.0f, 0.0f));
    }

    out.valid = true;
    return out;
}

__attribute__((noinline)) static float3 evaluateEmissiveGeometryNee(
    float3 hitPos, float3 geomN, float3 T, float3 B, float3 N, float3 woLocal, BsdfMaterial mat,
    float rayBias, bool isTerminalBounce, const device GpuPtObject* objects,
    const device GpuPtLight* lights, const device GpuBvhNode* bvhNodes, const device uint* bvhPrims,
    MeshBuffers meshes, TextureBuffers textures, EmissiveBuffers emissives,
    const device GpuGuidingCell* guidingCells, uint guidingCellIdx, float vertexAlphaGuide,
    constant GpuPtRenderParams& params, thread PcgRng& rng,
    thread uint& rayCount RS_HWRT_PARAMS) {
    const float kMinEmissiveCosLight = 1e-4f;
    const float kMinEmissiveDistSq = 1e-8f;
    EmissivePointSample sp = sampleEmissiveGeometryPoint(objects, meshes, emissives, params, rng);
    if (!sp.valid) {
        return float3(0.0f);
    }

    GpuEmissiveEmitter emitter = sp.emitter;
    const device GpuPtObject& emObj = objects[emitter.objectIndex];
    float3 samplePos = sp.samplePos;
    float3 outwardWorldN = sp.outwardWorldN;
    float2 sampleUv = sp.sampleUv;
    bool hasSampleUv = sp.hasSampleUv;

    float3 toLight = samplePos - hitPos;
    float distSq = dot(toLight, toLight);
    if (!(distSq > kMinEmissiveDistSq) || !isFiniteFloat(distSq)) {
        return float3(0.0f);
    }
    float dist = sqrt(distSq);
    float3 L = toLight / dist;

    float ndotl = dot(N, L);
    if (ndotl <= 1e-6f || dot(geomN, L) <= 1e-6f) {
        return float3(0.0f);
    }

    float3 lightRadiance = max(emObj.emissionRoughness.rgb, float3(0.0f)) * max(emObj.coatParams.w, 0.0f);
    int emissiveTexIdx = emObj.primAndTex1.x;
    if (hasSampleUv && emissiveTexIdx >= 0 && uint(emissiveTexIdx) < params.textureCount) {
        float4 s = sampleTextureBilinear(emissiveTexIdx, sampleUv, textures, params.textureCount);
        lightRadiance *= max(s.rgb, float3(0.0f));
    }
    uint emAlphaMode = uint(emObj.primAndTex1.w);
    if (emAlphaMode != kAlphaOpaque) {
        float emAlpha =
            evalSurfaceAlpha(emObj, sampleUv, hasSampleUv, textures, params.textureCount);
        if (emAlphaMode == kAlphaMask) {
            float emCutoff = clamp(emObj.normRow1.w, 0.0f, 1.0f);
            if (emAlpha < emCutoff) {
                return float3(0.0f);
            }
        } else if (emAlphaMode == kAlphaBlend) {
            if (emAlpha <= 1e-6f) {
                return float3(0.0f);
            }
            lightRadiance *= emAlpha;
        }
    }
    if (!isFiniteVec3(lightRadiance) ||
        max(lightRadiance.r, max(lightRadiance.g, lightRadiance.b)) <= 1e-9f) {
        return float3(0.0f);
    }

    float lightMetallic = clamp(emObj.albedoMetallic.w, 0.0f, 1.0f);
    int mrTexIdx = emObj.meshAndTex0.w;
    if (hasSampleUv && mrTexIdx >= 0 && uint(mrTexIdx) < params.textureCount) {
        float4 mr = sampleTextureBilinear(mrTexIdx, sampleUv, textures, params.textureCount);
        lightMetallic = clamp(lightMetallic * mr.b, 0.0f, 1.0f);
    }
    float lightTrans =
        (params.enableRefractions != 0u) ? clamp(emObj.pbrParams.x, 0.0f, 1.0f) : 0.0f;
    bool lightIsDielectric = ((1.0f - lightMetallic) * lightTrans) > 1e-4f;

    float cosLightRaw = dot(outwardWorldN, -L);
    if (lightIsDielectric && cosLightRaw <= kMinEmissiveCosLight) {
        return float3(0.0f);
    }
    float cosLight = lightIsDielectric ? cosLightRaw : abs(cosLightRaw);
    if (cosLight <= kMinEmissiveCosLight) {
        return float3(0.0f);
    }

    float pA = evalEmissiveAreaPdf(emObj, emitter, outwardWorldN);
    if (!(pA > 0.0f)) {
        return float3(0.0f);
    }
    float pNee = (emitter.pmf * pA * distSq) / cosLight;
    if (!(pNee > 1e-12f) || !isFiniteFloat(pNee)) {
        return float3(0.0f);
    }

    float3 wiLocal = float3(dot(L, T), dot(L, B), ndotl);
    float pdfBsdf = 0.0f;
    float3 f = evalReflectionBsdf(mat, woLocal, wiLocal, pdfBsdf);
    if (max(f.r, max(f.g, f.b)) <= 1e-12f) {
        return float3(0.0f);
    }

    float shadowTrans = 1.0f;
    float3 shadowOrigin = hitPos + geomN * rayBias;
    if (params.enableShadows != 0u) {
        float3 facingLightN = (cosLightRaw >= 0.0f) ? outwardWorldN : -outwardWorldN;
        float sampleBias = kBaseRayBias * max(1.0f, maxAbsComponent(samplePos));
        float3 shadowTarget = samplePos + facingLightN * sampleBias;
        float3 shadowDelta = shadowTarget - shadowOrigin;
        float shadowDistSq = dot(shadowDelta, shadowDelta);
        if (shadowDistSq > kBiasedRayTMin * kBiasedRayTMin && isFiniteFloat(shadowDistSq)) {
            float shadowDist = sqrt(shadowDistSq);
            Ray shadowRay{shadowOrigin, shadowDelta / shadowDist};
            float shadowMaxT = shadowDist * (1.0f - 1e-5f);
            if (shadowMaxT > kBiasedRayTMin) {
                shadowTrans = traceShadowTransmittance(
                    objects, lights, bvhNodes, bvhPrims, meshes, textures, params, shadowRay,
                    shadowMaxT, 0xFFFFFFFFu, rayCount RS_HWRT_ARGS);
                if (shadowTrans <= 0.0f) {
                    return float3(0.0f);
                }
            }
        }
    }
    if (params.enableVolumetricFog != 0u) {
        shadowTrans *= evalVolumeTransmittance(params, Ray{shadowOrigin, L}, dist, rng);
        if (shadowTrans <= 0.0f) {
            return float3(0.0f);
        }
    }

    float misW = 1.0f;
    if (!isTerminalBounce && params.enableShadows != 0u) {
        float pdfScatter = pdfBsdf;
        if (vertexAlphaGuide > 0.0f) {
            float pdfGuide = evalGuidingPdf(guidingCells[guidingCellIdx], L);
            pdfScatter = (1.0f - vertexAlphaGuide) * pdfBsdf + vertexAlphaGuide * pdfGuide;
        }
        misW = powerHeuristic(pNee, pdfScatter);
    }
    float3 contrib = lightRadiance * f * ((ndotl * misW * shadowTrans) / pNee);
    return isFiniteVec3(contrib) ? max(contrib, float3(0.0f)) : float3(0.0f);
}

__attribute__((noinline)) static float3 evaluateHdriDirectLighting(
    float3 hitPos, float3 geomN, float3 T, float3 B, float3 N, float3 woLocal, BsdfMaterial mat,
    float rayBias, bool isTerminalBounce, const device GpuPtObject* objects,
    const device GpuPtLight* lights, const device GpuBvhNode* bvhNodes, const device uint* bvhPrims,
    MeshBuffers meshes, TextureBuffers textures, HdriCdfBuffers hdri,
    const device GpuGuidingCell* guidingCells, uint guidingCellIdx, float vertexAlphaGuide,
    constant GpuPtRenderParams& params, thread PcgRng& rng,
    thread uint& rayCount RS_HWRT_PARAMS) {
    float3 envDir = float3(0.0f, 1.0f, 0.0f);
    float3 envRad = float3(0.0f);
    float pdfEnv = 0.0f;
    float r1 = rngNextFloat(rng);
    float r2 = rngNextFloat(rng);
    if (!sampleHdriDirection(r1, r2, params, hdri, textures, envDir, envRad, pdfEnv)) {
        return float3(0.0f);
    }
    float ndotl = dot(N, envDir);
    if (ndotl <= 1e-6f || dot(geomN, envDir) <= 1e-6f || !isFiniteVec3(envRad) ||
        max(envRad.r, max(envRad.g, envRad.b)) <= 1e-9f) {
        return float3(0.0f);
    }
    float3 wiLocal = float3(dot(envDir, T), dot(envDir, B), ndotl);
    float pdfBsdf = 0.0f;
    float3 f = evalReflectionBsdf(mat, woLocal, wiLocal, pdfBsdf);
    if (max(f.r, max(f.g, f.b)) <= 1e-12f) {
        return float3(0.0f);
    }
    float shadowTrans = 1.0f;
    float3 shadowOrigin = offsetOriginForDir(hitPos, geomN, rayBias, envDir, true);
    if (params.enableShadows != 0u) {
        shadowTrans = traceShadowTransmittance(
            objects, lights, bvhNodes, bvhPrims, meshes, textures, params,
            Ray{shadowOrigin, envDir}, kMaxRayT, 0xFFFFFFFFu, rayCount RS_HWRT_ARGS);
    }
    if (shadowTrans > 0.0f && params.enableVolumetricFog != 0u) {
        shadowTrans *=
            evalVolumeTransmittance(params, Ray{shadowOrigin, envDir}, kMaxVolumeDist, rng);
    }
    if (shadowTrans <= 0.0f) {
        return float3(0.0f);
    }
    float misW = 1.0f;
    if (!isTerminalBounce) {
        float pdfScatter = pdfBsdf;
        if (vertexAlphaGuide > 0.0f) {
            float pdfGuide = evalGuidingPdf(guidingCells[guidingCellIdx], envDir);
            pdfScatter = (1.0f - vertexAlphaGuide) * pdfBsdf + vertexAlphaGuide * pdfGuide;
        }
        misW = powerHeuristic(pdfEnv, pdfScatter);
    }
    float3 contrib = envRad * f * ((ndotl * misW * shadowTrans) / pdfEnv);
    return isFiniteVec3(contrib) ? max(contrib, float3(0.0f)) : float3(0.0f);
}

__attribute__((noinline)) static float3 evaluateDirectLighting(
    float3 hitPos, float3 geomN, float3 T, float3 B, float3 N, float3 woLocal, BsdfMaterial mat,
    float rayBias, bool isTerminalBounce, const device GpuPtObject* objects,
    const device GpuPtLight* lights, const device GpuBvhNode* bvhNodes, const device uint* bvhPrims,
    MeshBuffers meshes, TextureBuffers textures, HdriCdfBuffers hdri, EmissiveBuffers emissives,
    const device GpuGuidingCell* guidingCells, uint guidingCellIdx, float vertexAlphaGuide,
    constant GpuPtRenderParams& params, bool hdriNeeActive, thread PcgRng& rng,
    thread uint& rayCount RS_HWRT_PARAMS) {

    float3 direct = float3(0.0f);

    // 1. Explicit scene lights (all lights when <= 8 for zero selection variance; stochastic above)
    if (params.lightCount > 0u) {
        if (params.lightCount <= kMaxDirectLoopLights) {
            for (uint li = 0u; li < params.lightCount; ++li) {
                direct += evaluateSingleLightNee(lights, li, 1.0f, hitPos, geomN, T, B, N, woLocal,
                                                 mat, rayBias, isTerminalBounce, objects, bvhNodes,
                                                 bvhPrims, meshes, textures, guidingCells,
                                                 guidingCellIdx, vertexAlphaGuide, params, rng,
                                                 rayCount RS_HWRT_ARGS);
            }
        } else {
            uint li = min(uint(rngNextFloat(rng) * float(params.lightCount)),
                          params.lightCount - 1u);
            float pSelect = 1.0f / float(params.lightCount);
            direct += evaluateSingleLightNee(lights, li, pSelect, hitPos, geomN, T, B, N, woLocal,
                                             mat, rayBias, isTerminalBounce, objects, bvhNodes,
                                             bvhPrims, meshes, textures, guidingCells,
                                             guidingCellIdx, vertexAlphaGuide, params, rng,
                                             rayCount RS_HWRT_ARGS);
        }
    }

    // 2. Power-weighted Emissive Geometry NEE + Veach Power-Heuristic MIS
    if (params.emissiveCount > 0u) {
        direct += evaluateEmissiveGeometryNee(
            hitPos, geomN, T, B, N, woLocal, mat, rayBias, isTerminalBounce, objects, lights,
            bvhNodes, bvhPrims, meshes, textures, emissives, guidingCells, guidingCellIdx,
            vertexAlphaGuide, params, rng, rayCount RS_HWRT_ARGS);
    }

    // 3. 2D CDF HDRI Environment Importance Sampling + Power-Heuristic MIS
    if (hdriNeeActive) {
        direct += evaluateHdriDirectLighting(
            hitPos, geomN, T, B, N, woLocal, mat, rayBias, isTerminalBounce, objects, lights,
            bvhNodes, bvhPrims, meshes, textures, hdri, guidingCells, guidingCellIdx,
            vertexAlphaGuide, params, rng, rayCount RS_HWRT_ARGS);
    }

    return direct;
}

// -----------------------------------------------------------------------------
// ReSTIR DI: Direct-Lighting Reservoir Resampling (Bitterli 2020 + 2021 Pairwise MIS — Issue #81)
// -----------------------------------------------------------------------------

static inline float rec709Luminance(float3 c) {
    return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
}

static inline float pairwiseMisFrac(float mA, float pA, float mB, float pB) {
    float pScale = max(pA, pB);
    if (!isFiniteFloat(pScale) || pScale <= 0.0f) {
        return 0.0f;
    }
    float a = mA * (pA / pScale);
    float b = mB * (pB / pScale);
    float denom = a + b;
    return (denom > 0.0f && isFiniteFloat(denom)) ? (a / denom) : 0.0f;
}

struct RestirEvalSurface {
    float3 pos;
    float3 geomN;
    float3 N;
    float3 T;
    float3 B;
    float3 woLocal;
    BsdfMaterial mat;
};

static inline GpuRestirSample makeZeroRestirSample() {
    GpuRestirSample s;
    s.posOrDir = packed_float3(float3(0.0f));
    s.kindAndFlags = 0u;
    s.normal = packed_float3(float3(0.0f));
    s.areaLightIdx = 0xFFFFFFFFu;
    s.radianceAndPad = float4(0.0f);
    return s;
}

static inline GpuRestirReservoir makeZeroRestirReservoir() {
    GpuRestirReservoir r;
    r.sample = makeZeroRestirSample();
    r.W = 0.0f;
    r.targetPdf = 0.0f;
    r.M = 0u;
    r.shadowTrans = 0.0f;
    return r;
}

static inline GpuRestirPixel makeZeroRestirPixel() {
    GpuRestirPixel px;
    px.surface.posAndDepth = float4(0.0f);
    px.surface.geomNAndEtaI = float4(0.0f, 1.0f, 0.0f, 1.0f);
    px.surface.shadeNAndEtaT = float4(0.0f, 1.0f, 0.0f, 1.5f);
    px.surface.tangentT = packed_float3(float3(1.0f, 0.0f, 0.0f));
    px.surface.flags = 0u;
    px.surface.woAndHand = float4(0.0f, 0.0f, 1.0f, 1.0f);
    px.surface.albedoMetallic = float4(0.0f);
    px.surface.matParams0 = float4(0.0f);
    px.surface.matParams1 = float4(0.0f);
    px.surface.sheenParams = float4(0.0f);
    px.surface.baseRadAndIridIor = float4(0.0f, 0.0f, 0.0f, 1.3f);
    px.surface.directScaleAndIridThick = float4(1.0f, 1.0f, 1.0f, 0.0f);
    px.res = makeZeroRestirReservoir();
    return px;
}

static inline RestirEvalSurface unpackRestirSurface(GpuRestirSurface s, bool enableSpecular) {
    RestirEvalSurface out;
    out.pos = s.posAndDepth.xyz;
    out.geomN = s.geomNAndEtaI.xyz;
    out.N = s.shadeNAndEtaT.xyz;
    out.T = float3(s.tangentT);
    float hand = (s.woAndHand.w < 0.0f) ? -1.0f : 1.0f;
    out.B = cross(out.N, out.T) * hand;
    out.woLocal = s.woAndHand.xyz;

    out.mat.albedo = s.albedoMetallic.rgb;
    out.mat.metallic = s.albedoMetallic.w;
    out.mat.roughness = s.matParams0.x;
    out.mat.transmission = s.matParams0.y;
    out.mat.ior = s.shadeNAndEtaT.w;
    out.mat.etaI = s.geomNAndEtaI.w;
    out.mat.etaT = s.shadeNAndEtaT.w;
    out.mat.ax = s.matParams0.z;
    out.mat.ay = s.matParams0.w;
    out.mat.clearcoat = s.matParams1.x;
    out.mat.coatAlpha = s.matParams1.y;
    out.mat.sheenColor = s.sheenParams.rgb;
    out.mat.sheenAlpha = s.sheenParams.w;
    out.mat.iridescence = s.matParams1.w;
    out.mat.iridescenceIor = s.baseRadAndIridIor.w;
    out.mat.iridescenceThickness = s.directScaleAndIridThick.w;
    out.mat.subsurfaceWeight = s.matParams1.z;
    out.mat.enableSpecular = enableSpecular;
    return out;
}

/// Evaluates the unshadowed direct-lighting integrand `contribVec(surf, sample)` in measure `dmu`
/// (counting measure for Point/Directional lights, world area measure `dA(y)` for Area/Emissive).
__attribute__((noinline)) static float3 evalRestirContrib(RestirEvalSurface surf,
                                                          GpuRestirSample sample) {
    if ((sample.kindAndFlags & kRestirFlagValid) == 0u) {
        return float3(0.0f);
    }
    float3 lightRad = sample.radianceAndPad.rgb;
    if (!isFiniteVec3(lightRad) || maxComp(lightRad) <= 1e-9f) {
        return float3(0.0f);
    }

    uint kind = sample.kindAndFlags & 3u;
    bool twoSided = (sample.kindAndFlags & kRestirFlagTwoSided) != 0u;
    float3 L;
    float geomWeight = 1.0f;

    if (kind == kRestirLightDirectional) {
        L = float3(sample.posOrDir);
        geomWeight = 1.0f;
    } else {
        float3 toLight = float3(sample.posOrDir) - surf.pos;
        float distSq = dot(toLight, toLight);
        float minDistSq = (kind == kRestirLightEmissive) ? 1e-8f : 1e-10f;
        if (!(distSq > minDistSq) || !isFiniteFloat(distSq)) {
            return float3(0.0f);
        }
        L = toLight * rsqrt(distSq);

        if (kind == kRestirLightPoint) {
            geomWeight = 1.0f / max(distSq, 1e-4f);
        } else {
            float minCos = (kind == kRestirLightEmissive) ? 1e-4f : 1e-6f;
            float rawCosLight = dot(float3(sample.normal), -L);
            if (!twoSided && rawCosLight <= minCos) {
                return float3(0.0f);
            }
            float cosLight = twoSided ? abs(rawCosLight) : rawCosLight;
            if (!(cosLight > minCos)) {
                return float3(0.0f);
            }
            geomWeight = cosLight / distSq;
        }
    }

    float ndotl = dot(surf.N, L);
    if (!(ndotl > 1e-6f) || !(dot(surf.geomN, L) > 1e-6f)) {
        return float3(0.0f);
    }

    float3 wiLocal = float3(dot(L, surf.T), dot(L, surf.B), ndotl);
    float pdfBsdf = 0.0f;
    float3 f = evalReflectionBsdf(surf.mat, surf.woLocal, wiLocal, pdfBsdf);
    if (!isFiniteVec3(f) || maxComp(f) <= 1e-12f) {
        return float3(0.0f);
    }

    float3 contrib = lightRad * f * (ndotl * geomWeight);
    return isFiniteVec3(contrib) ? max(contrib, float3(0.0f)) : float3(0.0f);
}

/// Evaluates geometric + alpha-cutout/blend shadow transmittance in `[0, 1]` from `surfPos` to
/// `sample` across all 4 ReSTIR emitter kinds (matching `evaluateSingleLightNee` and
/// `evaluateEmissiveGeometryNee` shadow ray biasing identically).
__attribute__((noinline)) static float evalRestirGeomShadowTrans(
    float3 surfPos, float3 surfGeomN, GpuRestirSample sample,
    const device GpuPtObject* objects, const device GpuPtLight* lights,
    const device GpuBvhNode* bvhNodes, const device uint* bvhPrims,
    MeshBuffers meshes, TextureBuffers textures, constant GpuPtRenderParams& params,
    thread uint& rayCount RS_HWRT_PARAMS) {
    if (params.enableShadows == 0u) {
        return 1.0f;
    }
    if ((sample.kindAndFlags & kRestirFlagValid) == 0u) {
        return 0.0f;
    }

    uint kind = sample.kindAndFlags & 3u;
    float rayBias = kBaseRayBias * max(1.0f, maxAbsComponent(surfPos));

    if (kind == kRestirLightEmissive) {
        float3 samplePos = float3(sample.posOrDir);
        float3 toLight = samplePos - surfPos;
        float distSq = dot(toLight, toLight);
        if (!(distSq > 1e-8f) || !isFiniteFloat(distSq)) {
            return 0.0f;
        }
        float3 L = toLight * rsqrt(distSq);
        float3 outwardWorldN = float3(sample.normal);
        float cosLightRaw = dot(outwardWorldN, -L);
        float3 shadowOrigin = surfPos + surfGeomN * rayBias;
        float3 facingLightN = (cosLightRaw >= 0.0f) ? outwardWorldN : -outwardWorldN;
        float sampleBias = kBaseRayBias * max(1.0f, maxAbsComponent(samplePos));
        float3 shadowTarget = samplePos + facingLightN * sampleBias;
        float3 shadowDelta = shadowTarget - shadowOrigin;
        float shadowDistSq = dot(shadowDelta, shadowDelta);
        if (dot(shadowDelta, L) > 0.0f && shadowDistSq > kBiasedRayTMin * kBiasedRayTMin &&
            isFiniteFloat(shadowDistSq)) {
            float shadowDist = sqrt(shadowDistSq);
            Ray shadowRay{shadowOrigin, shadowDelta / shadowDist};
            float shadowMaxT = shadowDist * (1.0f - 1e-5f);
            if (shadowMaxT > kBiasedRayTMin) {
                return traceShadowTransmittance(
                    objects, lights, bvhNodes, bvhPrims, meshes, textures, params,
                    shadowRay, shadowMaxT, 0xFFFFFFFFu, rayCount RS_HWRT_ARGS);
            }
        }
        return 1.0f;
    }

    float3 L;
    float shadowMaxT = kMaxRayT;
    uint excludeAreaLightIdx = 0xFFFFFFFFu;
    if (kind == kRestirLightDirectional) {
        L = float3(sample.posOrDir);
        shadowMaxT = kMaxRayT;
    } else {
        float3 toLight = float3(sample.posOrDir) - surfPos;
        float distSq = dot(toLight, toLight);
        if (!(distSq > 1e-10f) || !isFiniteFloat(distSq)) {
            return 0.0f;
        }
        float dist = sqrt(distSq);
        L = toLight / dist;
        shadowMaxT = dist - 2.0f * rayBias;
        if (kind == kRestirLightArea) {
            excludeAreaLightIdx = sample.areaLightIdx;
        }
    }

    if (shadowMaxT <= kBiasedRayTMin) {
        return 1.0f;
    }
    float3 shadowOrigin = offsetOriginForDir(surfPos, surfGeomN, rayBias, L, true);
    return traceShadowTransmittance(
        objects, lights, bvhNodes, bvhPrims, meshes, textures, params,
        Ray{shadowOrigin, L}, shadowMaxT, excludeAreaLightIdx, rayCount RS_HWRT_ARGS);
}

static inline float evalRestirVolumeTrans(float3 surfPos, float3 surfGeomN, GpuRestirSample sample,
                                          constant GpuPtRenderParams& params, thread PcgRng& rng) {
    if (params.enableVolumetricFog == 0u) {
        return 1.0f;
    }
    uint kind = sample.kindAndFlags & 3u;
    if (kind == kRestirLightDirectional && !(params.volumeHeteroParams.x > 1e-5f)) {
        return 1.0f;
    }
    float rayBias = kBaseRayBias * max(1.0f, maxAbsComponent(surfPos));
    float3 L;
    float lightDist = kMaxVolumeDist;
    if (kind == kRestirLightDirectional) {
        L = float3(sample.posOrDir);
    } else {
        float3 toLight = float3(sample.posOrDir) - surfPos;
        float distSq = dot(toLight, toLight);
        if (!(distSq > 1e-10f) || !isFiniteFloat(distSq)) {
            return 1.0f;
        }
        lightDist = sqrt(distSq);
        L = toLight / lightDist;
    }
    float3 shadowOrigin = (kind == kRestirLightEmissive)
                              ? (surfPos + surfGeomN * rayBias)
                              : offsetOriginForDir(surfPos, surfGeomN, rayBias, L, true);
    return evalVolumeTransmittance(params, Ray{shadowOrigin, L}, lightDist, rng);
}

/// Samples one candidate from the unified `(compiledLights + emissiveTable)` ReSTIR proposal
/// (`pExpGroup = 0.5 / 1.0`, `pEmGroup = 0.5 / 1.0`), returning its exact proposal PDF `q(y)`
/// w.r.t. the sample measure `dmu` (counting measure for Point/Dir, area measure for Area/Emissive).
__attribute__((noinline)) static bool sampleRestirCandidate(
    float3 surfacePos, const device GpuPtObject* objects, const device GpuPtLight* lights,
    MeshBuffers meshes, TextureBuffers textures, EmissiveBuffers emissives,
    constant GpuPtRenderParams& params, thread PcgRng& rng,
    thread GpuRestirSample& outSample, thread float& outProposalPdf) {
    outProposalPdf = 0.0f;
    bool hasExp = (params.lightCount > 0u);
    bool hasEm = (params.emissiveCount > 0u);
    if (!hasExp && !hasEm) {
        return false;
    }

    float pExpGroup = (hasExp && hasEm) ? 0.5f : (hasExp ? 1.0f : 0.0f);
    float pEmGroup = (hasExp && hasEm) ? 0.5f : (hasEm ? 1.0f : 0.0f);
    bool pickExplicit = hasExp && (!hasEm || rngNextFloat(rng) < pExpGroup);

    if (pickExplicit) {
        uint li = min(uint(rngNextFloat(rng) * float(params.lightCount)), params.lightCount - 1u);
        float pLight = pExpGroup / float(params.lightCount);
        const device GpuPtLight& light = lights[li];
        uint ltype = uint(light.posAndType.w + 0.5f);
        float3 lightRad = light.radianceAndFlags.rgb;
        if (!isFiniteVec3(lightRad) || maxComp(lightRad) <= 1e-9f) {
            return false;
        }

        if (ltype == kLightPoint) {
            float3 lightPos = light.posAndType.xyz;
            float lightRadius = light.dirAndRadius.w;
            float3 samplePos = lightPos;
            if (lightRadius > 1e-5f) {
                float3 toCenter = lightPos - surfacePos;
                float centerDistSq = dot(toCenter, toCenter);
                if (centerDistSq > lightRadius * lightRadius) {
                    float3 diskN = -toCenter * rsqrt(centerDistSq);
                    float3 dT = makeFallbackTangent(diskN);
                    float3 dB = cross(diskN, dT);
                    float2 disk =
                        sampleConcentricDisk(float2(rngNextFloat(rng), rngNextFloat(rng))) *
                        lightRadius;
                    samplePos = lightPos + dT * disk.x + dB * disk.y;
                }
            }
            outSample.posOrDir = packed_float3(samplePos);
            outSample.kindAndFlags = kRestirLightPoint | kRestirFlagValid;
            outSample.normal = packed_float3(float3(0.0f));
            outSample.areaLightIdx = 0xFFFFFFFFu;
            outSample.radianceAndPad = float4(lightRad, 0.0f);
            outProposalPdf = pLight;
            return (pLight > 1e-20f && isFiniteFloat(pLight));
        }

        if (ltype == kLightDirectional) {
            float3 dirToLight = safeNormalize(light.dirAndRadius.xyz, float3(0.0f, 1.0f, 0.0f));
            float angRad = light.dirAndRadius.w;
            float3 sampleDir = dirToLight;
            if (angRad > 1e-5f) {
                float cosMax = cos(angRad);
                float cosTheta = mix(cosMax, 1.0f, rngNextFloat(rng));
                float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
                float phi = kTwoPi * rngNextFloat(rng);
                float3 dT = makeFallbackTangent(dirToLight);
                float3 dB = cross(dirToLight, dT);
                sampleDir = safeNormalize(
                    sinTheta * (cos(phi) * dT + sin(phi) * dB) + cosTheta * dirToLight,
                    dirToLight);
            }
            outSample.posOrDir = packed_float3(sampleDir);
            outSample.kindAndFlags = kRestirLightDirectional | kRestirFlagValid;
            outSample.normal = packed_float3(float3(0.0f));
            outSample.areaLightIdx = 0xFFFFFFFFu;
            outSample.radianceAndPad = float4(lightRad, 0.0f);
            outProposalPdf = pLight;
            return (pLight > 1e-20f && isFiniteFloat(pLight));
        }

        // Rectangular Area light (uniform area measure dA)
        float width = max(light.axisUAndWidth.w, 1e-4f);
        float height = max(light.axisVAndHeight.w, 1e-4f);
        float area = width * height;
        float su = (rngNextFloat(rng) - 0.5f) * width;
        float sv = (rngNextFloat(rng) - 0.5f) * height;
        float3 samplePos =
            light.posAndType.xyz + light.axisUAndWidth.xyz * su + light.axisVAndHeight.xyz * sv;
        bool doubleSided = (light.radianceAndFlags.w > 0.5f);
        float qArea = pLight / max(area, 1e-12f);
        if (!(qArea > 1e-20f) || !isFiniteFloat(qArea)) {
            return false;
        }
        outSample.posOrDir = packed_float3(samplePos);
        outSample.kindAndFlags =
            kRestirLightArea | kRestirFlagValid | (doubleSided ? kRestirFlagTwoSided : 0u);
        outSample.normal =
            packed_float3(safeNormalize(light.dirAndRadius.xyz, float3(0.0f, -1.0f, 0.0f)));
        outSample.areaLightIdx = li;
        outSample.radianceAndPad = float4(lightRad, 0.0f);
        outProposalPdf = qArea;
        return true;
    }

    // Power-weighted Emissive Geometry emitter (exact world area measure dA)
    EmissivePointSample sp = sampleEmissiveGeometryPoint(objects, meshes, emissives, params, rng);
    if (!sp.valid) {
        return false;
    }

    GpuEmissiveEmitter emitter = sp.emitter;
    const device GpuPtObject& emObj = objects[emitter.objectIndex];

    float3 lightRadiance =
        max(emObj.emissionRoughness.rgb, float3(0.0f)) * max(emObj.coatParams.w, 0.0f);
    int emissiveTexIdx = emObj.primAndTex1.x;
    if (sp.hasSampleUv && emissiveTexIdx >= 0 && uint(emissiveTexIdx) < params.textureCount) {
        float4 s = sampleTextureBilinear(emissiveTexIdx, sp.sampleUv, textures, params.textureCount);
        lightRadiance *= max(s.rgb, float3(0.0f));
    }
    uint emAlphaMode = uint(emObj.primAndTex1.w);
    if (emAlphaMode != kAlphaOpaque) {
        float emAlpha =
            evalSurfaceAlpha(emObj, sp.sampleUv, sp.hasSampleUv, textures, params.textureCount);
        if (emAlphaMode == kAlphaMask) {
            float emCutoff = clamp(emObj.normRow1.w, 0.0f, 1.0f);
            if (emAlpha < emCutoff) {
                return false;
            }
        } else if (emAlphaMode == kAlphaBlend) {
            if (emAlpha <= 1e-6f) {
                return false;
            }
            lightRadiance *= emAlpha;
        }
    }
    if (!isFiniteVec3(lightRadiance) || maxComp(lightRadiance) <= 1e-9f) {
        return false;
    }

    float lightMetallic = clamp(emObj.albedoMetallic.w, 0.0f, 1.0f);
    int mrTexIdx = emObj.meshAndTex0.w;
    if (sp.hasSampleUv && mrTexIdx >= 0 && uint(mrTexIdx) < params.textureCount) {
        float4 mr = sampleTextureBilinear(mrTexIdx, sp.sampleUv, textures, params.textureCount);
        lightMetallic = clamp(lightMetallic * mr.b, 0.0f, 1.0f);
    }
    float lightTrans =
        (params.enableRefractions != 0u) ? clamp(emObj.pbrParams.x, 0.0f, 1.0f) : 0.0f;
    bool lightIsDielectric = ((1.0f - lightMetallic) * lightTrans) > 1e-4f;

    float pA = evalEmissiveAreaPdf(emObj, emitter, sp.outwardWorldN);
    if (!(pA > 0.0f)) {
        return false;
    }
    float qArea = pEmGroup * emitter.pmf * pA;
    if (!(qArea > 1e-20f) || !isFiniteFloat(qArea)) {
        return false;
    }

    bool twoSided = !lightIsDielectric;
    outSample.posOrDir = packed_float3(sp.samplePos);
    outSample.kindAndFlags =
        kRestirLightEmissive | kRestirFlagValid | (twoSided ? kRestirFlagTwoSided : 0u);
    outSample.normal = packed_float3(sp.outwardWorldN);
    outSample.areaLightIdx = 0xFFFFFFFFu;
    outSample.radianceAndPad = float4(lightRadiance, 0.0f);
    outProposalPdf = qArea;
    return true;
}

/// Runs initial M-candidate Resampled Importance Sampling (RIS) + 1 visibility validation ray
/// (Bitterli et al. 2020 Alg. 4), producing a visibility-validated unbiased reservoir.
__attribute__((noinline)) static GpuRestirReservoir runRestirInitialRis(
    RestirEvalSurface surf, const device GpuPtObject* objects, const device GpuPtLight* lights,
    const device GpuBvhNode* bvhNodes, const device uint* bvhPrims, MeshBuffers meshes,
    TextureBuffers textures, EmissiveBuffers emissives, constant GpuPtRenderParams& params,
    thread PcgRng& rng, thread uint& rayCount,
    thread float3& outWinningContrib RS_HWRT_PARAMS) {
    GpuRestirReservoir res = makeZeroRestirReservoir();
    outWinningContrib = float3(0.0f);

    uint candCount = clamp(params.restirParams.y, 4u, 64u);
    float wSum = 0.0f;
    float winTargetPdf = 0.0f;
    GpuRestirSample winSample = makeZeroRestirSample();
    float3 winContrib = float3(0.0f);

    for (uint c = 0u; c < candCount; ++c) {
        GpuRestirSample cand = makeZeroRestirSample();
        float qPdf = 0.0f;
        if (sampleRestirCandidate(surf.pos, objects, lights, meshes, textures, emissives, params,
                                  rng, cand, qPdf)) {
            float3 contrib = evalRestirContrib(surf, cand);
            float pHat = rec709Luminance(contrib);
            if (isFiniteFloat(pHat) && pHat > 1e-20f && qPdf > 1e-20f) {
                float w = pHat / qPdf;
                if (isFiniteFloat(w) && w > 0.0f) {
                    wSum += w;
                    if (winTargetPdf <= 0.0f || rngNextFloat(rng) * wSum < w) {
                        winSample = cand;
                        winTargetPdf = pHat;
                        winContrib = contrib;
                    }
                }
            }
        }
    }

    res.M = candCount;
    if (winTargetPdf > 1e-20f && wSum > 0.0f && isFiniteFloat(wSum)) {
        float W = wSum / (float(candCount) * winTargetPdf);
        if (isFiniteFloat(W) && W > 0.0f) {
            float shadowTrans = evalRestirGeomShadowTrans(
                surf.pos, surf.geomN, winSample, objects, lights, bvhNodes, bvhPrims, meshes,
                textures, params, rayCount RS_HWRT_ARGS);
            if (shadowTrans > 0.0f && isFiniteFloat(shadowTrans)) {
                res.sample = winSample;
                res.W = W;
                res.targetPdf = winTargetPdf;
                res.shadowTrans = shadowTrans;
                outWinningContrib = winContrib;
            }
        }
    }
    return res;
}

/// Case A (`restirSpatialPasses == 0`): Inline M-candidate RIS + 1 visibility ray at bounce == 0.
__attribute__((noinline)) static float3 evaluateRestirInlineRis(
    float3 hitPos, float3 geomN, float3 T, float3 B, float3 N, float3 woLocal, BsdfMaterial mat,
    const device GpuPtObject* objects, const device GpuPtLight* lights,
    const device GpuBvhNode* bvhNodes, const device uint* bvhPrims, MeshBuffers meshes,
    TextureBuffers textures, EmissiveBuffers emissives, constant GpuPtRenderParams& params,
    thread PcgRng& rng, thread uint& rayCount RS_HWRT_PARAMS) {
    RestirEvalSurface surf{hitPos, geomN, N, T, B, woLocal, mat};
    float3 winContrib = float3(0.0f);
    GpuRestirReservoir res = runRestirInitialRis(
        surf, objects, lights, bvhNodes, bvhPrims, meshes, textures, emissives, params, rng,
        rayCount, winContrib RS_HWRT_ARGS);
    if (!(res.W > 0.0f) || !(res.shadowTrans > 0.0f)) {
        return float3(0.0f);
    }
    float volTrans = evalRestirVolumeTrans(hitPos, geomN, res.sample, params, rng);
    if (!(volTrans > 0.0f)) {
        return float3(0.0f);
    }
    float3 direct = winContrib * (res.W * res.shadowTrans * volTrans);
    return isFiniteVec3(direct) ? max(direct, float3(0.0f)) : float3(0.0f);
}

/// Case B (`restirSpatialPasses >= 1`): Runs initial RIS + visibility validation and writes the
/// combined primary surface + reservoir directly into `restirOutBuf[pixelFullIdx]` (zero stack
/// overhead when ReSTIR spatial reuse is inactive).
__attribute__((noinline)) static void buildAndStoreRestirPrimary(
    device GpuRestirPixel* restirOutBuf, uint pixelFullIdx, float3 hitPos, float hitT,
    float3 geomN, float3 T, float3 B, float3 N, float3 woLocal, BsdfMaterial mat,
    float3 directScale, const device GpuPtObject* objects, const device GpuPtLight* lights,
    const device GpuBvhNode* bvhNodes, const device uint* bvhPrims, MeshBuffers meshes,
    TextureBuffers textures, EmissiveBuffers emissives, constant GpuPtRenderParams& params,
    thread PcgRng& rng, thread uint& rayCount RS_HWRT_PARAMS) {
    RestirEvalSurface surf{hitPos, geomN, N, T, B, woLocal, mat};
    float3 unusedContrib = float3(0.0f);
    GpuRestirReservoir res = runRestirInitialRis(
        surf, objects, lights, bvhNodes, bvhPrims, meshes, textures, emissives, params, rng,
        rayCount, unusedContrib RS_HWRT_ARGS);

    float hand = (dot(cross(N, T), B) < 0.0f) ? -1.0f : 1.0f;
    GpuRestirPixel px;
    px.surface.posAndDepth = float4(hitPos, hitT);
    px.surface.geomNAndEtaI = float4(geomN, mat.etaI);
    px.surface.shadeNAndEtaT = float4(N, mat.etaT);
    px.surface.tangentT = packed_float3(T);
    px.surface.flags = kRestirSurfValid;
    px.surface.woAndHand = float4(woLocal, hand);
    px.surface.albedoMetallic = float4(mat.albedo, mat.metallic);
    px.surface.matParams0 = float4(mat.roughness, mat.transmission, mat.ax, mat.ay);
    px.surface.matParams1 =
        float4(mat.clearcoat, mat.coatAlpha, mat.subsurfaceWeight, mat.iridescence);
    px.surface.sheenParams = float4(mat.sheenColor, mat.sheenAlpha);
    px.surface.baseRadAndIridIor = float4(0.0f, 0.0f, 0.0f, mat.iridescenceIor);
    px.surface.directScaleAndIridThick = float4(directScale, mat.iridescenceThickness);
    px.res = res;
    restirOutBuf[pixelFullIdx] = px;
}

__attribute__((noinline)) static float3 evaluateSingleLightVolumeNee(
    const device GpuPtLight* lights, uint lightIdx, float pSelect, float3 scatterPos, float3 inDir,
    float g, bool isTerminalBounce, const device GpuPtObject* objects,
    const device GpuBvhNode* bvhNodes, const device uint* bvhPrims, MeshBuffers meshes,
    TextureBuffers textures, constant GpuPtRenderParams& params, thread PcgRng& rng,
    thread uint& rayCount RS_HWRT_PARAMS) {
    const device GpuPtLight& light = lights[lightIdx];
    uint ltype = uint(light.posAndType.w + 0.5f);
    float3 lightRadiance = light.radianceAndFlags.rgb;
    if (!isFiniteVec3(lightRadiance) ||
        max(lightRadiance.r, max(lightRadiance.g, lightRadiance.b)) <= 1e-9f) {
        return float3(0.0f);
    }

    float volBias = kBaseRayBias * max(1.0f, maxAbsComponent(scatterPos));
    float3 wi = float3(0.0f, 1.0f, 0.0f);
    float shadowMaxT = kMaxRayT;
    float lightDist = kMaxVolumeDist;
    float3 effectiveLi = float3(0.0f);
    float pdfLight = 0.0f;
    bool useMis = false;
    uint ignoreLightIdx = 0xFFFFFFFFu;

    if (ltype == kLightPoint) {
        float3 lightPos = light.posAndType.xyz;
        float lightRadius = light.dirAndRadius.w;
        float3 samplePos = lightPos;
        if (lightRadius > 1e-5f) {
            float3 toCenter = lightPos - scatterPos;
            float centerDistSq = dot(toCenter, toCenter);
            if (centerDistSq > lightRadius * lightRadius) {
                float3 diskN = -toCenter * rsqrt(centerDistSq);
                float3 dT = makeFallbackTangent(diskN);
                float3 dB = cross(diskN, dT);
                float2 disk =
                    sampleConcentricDisk(float2(rngNextFloat(rng), rngNextFloat(rng))) * lightRadius;
                samplePos = lightPos + dT * disk.x + dB * disk.y;
            }
        }
        float3 toLight = samplePos - scatterPos;
        float distSq = dot(toLight, toLight);
        if (distSq < 1e-10f) {
            return float3(0.0f);
        }
        float dist = sqrt(distSq);
        wi = toLight / dist;
        float atten = 1.0f / max(distSq, 1e-4f);
        effectiveLi = lightRadiance * (atten / pSelect);
        shadowMaxT = dist - 2.0f * volBias;
        lightDist = dist;
    } else if (ltype == kLightDirectional) {
        float3 dirToLight = safeNormalize(light.dirAndRadius.xyz, float3(0.0f, 1.0f, 0.0f));
        float angRad = light.dirAndRadius.w;
        if (angRad > 1e-5f) {
            float cosMax = cos(angRad);
            float cosTheta = mix(cosMax, 1.0f, rngNextFloat(rng));
            float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
            float phi = kTwoPi * rngNextFloat(rng);
            float3 dT = makeFallbackTangent(dirToLight);
            float3 dB = cross(dirToLight, dT);
            wi = safeNormalize(sinTheta * (cos(phi) * dT + sin(phi) * dB) + cosTheta * dirToLight,
                               dirToLight);
        } else {
            wi = dirToLight;
        }
        effectiveLi = lightRadiance / pSelect;
        shadowMaxT = kMaxRayT;
        lightDist = kMaxVolumeDist;
    } else {
        float width = max(light.axisUAndWidth.w, 1e-4f);
        float height = max(light.axisVAndHeight.w, 1e-4f);
        float area = width * height;
        float su = (rngNextFloat(rng) - 0.5f) * width;
        float sv = (rngNextFloat(rng) - 0.5f) * height;
        float3 samplePos =
            light.posAndType.xyz + light.axisUAndWidth.xyz * su + light.axisVAndHeight.xyz * sv;

        float3 toLight = samplePos - scatterPos;
        float distSq = dot(toLight, toLight);
        if (distSq < 1e-10f) {
            return float3(0.0f);
        }
        float dist = sqrt(distSq);
        wi = toLight / dist;

        float rawCosLight = dot(light.dirAndRadius.xyz, -wi);
        bool doubleSided = (light.radianceAndFlags.w > 0.5f);
        float cosLight = doubleSided ? abs(rawCosLight) : rawCosLight;
        if (cosLight <= 1e-6f) {
            return float3(0.0f);
        }

        pdfLight = pSelect * distSq / max(area * cosLight, 1e-12f);
        if (pdfLight <= 1e-12f || !isFiniteFloat(pdfLight)) {
            return float3(0.0f);
        }
        effectiveLi = lightRadiance / pdfLight;
        shadowMaxT = dist - 2.0f * volBias;
        lightDist = dist;
        useMis = true;
        ignoreLightIdx = lightIdx;
    }

    float phase = evalHenyeyGreenstein(dot(inDir, wi), g);
    if (!(phase > 1e-12f) || !isFiniteFloat(phase)) {
        return float3(0.0f);
    }

    float shadowTrans = 1.0f;
    if (params.enableShadows != 0u && shadowMaxT > kBiasedRayTMin) {
        shadowTrans = traceShadowTransmittance(
            objects, lights, bvhNodes, bvhPrims, meshes, textures, params, Ray{scatterPos, wi},
            shadowMaxT, ignoreLightIdx, rayCount RS_HWRT_ARGS);
        if (shadowTrans <= 0.0f) {
            return float3(0.0f);
        }
    }
    if (ltype != kLightDirectional || params.volumeHeteroParams.x > 1e-5f) {
        shadowTrans *= evalVolumeTransmittance(params, Ray{scatterPos, wi}, lightDist, rng);
        if (shadowTrans <= 0.0f) {
            return float3(0.0f);
        }
    }

    float misW = (useMis && !isTerminalBounce) ? powerHeuristic(pdfLight, phase) : 1.0f;
    float3 contrib = effectiveLi * (phase * misW * shadowTrans);
    return isFiniteVec3(contrib) ? max(contrib, float3(0.0f)) : float3(0.0f);
}

__attribute__((noinline)) static float3 evaluateEmissiveGeometryVolumeNee(
    float3 scatterPos, float3 inDir, float g, bool isTerminalBounce,
    const device GpuPtObject* objects, const device GpuPtLight* lights,
    const device GpuBvhNode* bvhNodes, const device uint* bvhPrims, MeshBuffers meshes,
    TextureBuffers textures, EmissiveBuffers emissives, constant GpuPtRenderParams& params,
    thread PcgRng& rng, thread uint& rayCount RS_HWRT_PARAMS) {
    const float kMinEmissiveCosLight = 1e-4f;
    const float kMinEmissiveDistSq = 1e-8f;
    EmissivePointSample sp = sampleEmissiveGeometryPoint(objects, meshes, emissives, params, rng);
    if (!sp.valid) {
        return float3(0.0f);
    }

    GpuEmissiveEmitter emitter = sp.emitter;
    const device GpuPtObject& emObj = objects[emitter.objectIndex];
    float3 samplePos = sp.samplePos;
    float3 outwardWorldN = sp.outwardWorldN;
    float2 sampleUv = sp.sampleUv;
    bool hasSampleUv = sp.hasSampleUv;

    float3 toLight = samplePos - scatterPos;
    float distSq = dot(toLight, toLight);
    if (!(distSq > kMinEmissiveDistSq) || !isFiniteFloat(distSq)) {
        return float3(0.0f);
    }
    float dist = sqrt(distSq);
    float3 wi = toLight / dist;

    float3 lightRadiance = max(emObj.emissionRoughness.rgb, float3(0.0f)) * max(emObj.coatParams.w, 0.0f);
    int emissiveTexIdx = emObj.primAndTex1.x;
    if (hasSampleUv && emissiveTexIdx >= 0 && uint(emissiveTexIdx) < params.textureCount) {
        float4 s = sampleTextureBilinear(emissiveTexIdx, sampleUv, textures, params.textureCount);
        lightRadiance *= max(s.rgb, float3(0.0f));
    }
    uint emAlphaMode = uint(emObj.primAndTex1.w);
    if (emAlphaMode != kAlphaOpaque) {
        float emAlpha =
            evalSurfaceAlpha(emObj, sampleUv, hasSampleUv, textures, params.textureCount);
        if (emAlphaMode == kAlphaMask) {
            float emCutoff = clamp(emObj.normRow1.w, 0.0f, 1.0f);
            if (emAlpha < emCutoff) {
                return float3(0.0f);
            }
        } else if (emAlphaMode == kAlphaBlend) {
            if (emAlpha <= 1e-6f) {
                return float3(0.0f);
            }
            lightRadiance *= emAlpha;
        }
    }
    if (!isFiniteVec3(lightRadiance) ||
        max(lightRadiance.r, max(lightRadiance.g, lightRadiance.b)) <= 1e-9f) {
        return float3(0.0f);
    }

    float lightMetallic = clamp(emObj.albedoMetallic.w, 0.0f, 1.0f);
    int mrTexIdx = emObj.meshAndTex0.w;
    if (hasSampleUv && mrTexIdx >= 0 && uint(mrTexIdx) < params.textureCount) {
        float4 mr = sampleTextureBilinear(mrTexIdx, sampleUv, textures, params.textureCount);
        lightMetallic = clamp(lightMetallic * mr.b, 0.0f, 1.0f);
    }
    float lightTrans =
        (params.enableRefractions != 0u) ? clamp(emObj.pbrParams.x, 0.0f, 1.0f) : 0.0f;
    bool lightIsDielectric = ((1.0f - lightMetallic) * lightTrans) > 1e-4f;

    float cosLightRaw = dot(outwardWorldN, -wi);
    if (lightIsDielectric && cosLightRaw <= kMinEmissiveCosLight) {
        return float3(0.0f);
    }
    float cosLight = lightIsDielectric ? cosLightRaw : abs(cosLightRaw);
    if (cosLight <= kMinEmissiveCosLight) {
        return float3(0.0f);
    }

    float pA = evalEmissiveAreaPdf(emObj, emitter, outwardWorldN);
    if (!(pA > 0.0f)) {
        return float3(0.0f);
    }
    float pNee = (emitter.pmf * pA * distSq) / cosLight;
    if (!(pNee > 1e-12f) || !isFiniteFloat(pNee)) {
        return float3(0.0f);
    }

    float phase = evalHenyeyGreenstein(dot(inDir, wi), g);
    if (!(phase > 1e-12f) || !isFiniteFloat(phase)) {
        return float3(0.0f);
    }

    float shadowTrans = 1.0f;
    if (params.enableShadows != 0u) {
        float3 facingLightN = (cosLightRaw >= 0.0f) ? outwardWorldN : -outwardWorldN;
        float sampleBias = kBaseRayBias * max(1.0f, maxAbsComponent(samplePos));
        float3 shadowTarget = samplePos + facingLightN * sampleBias;
        float3 shadowDelta = shadowTarget - scatterPos;
        float shadowDistSq = dot(shadowDelta, shadowDelta);
        if (shadowDistSq > kBiasedRayTMin * kBiasedRayTMin && isFiniteFloat(shadowDistSq)) {
            float shadowDist = sqrt(shadowDistSq);
            Ray shadowRay{scatterPos, shadowDelta / shadowDist};
            float shadowMaxT = shadowDist * (1.0f - 1e-5f);
            if (shadowMaxT > kBiasedRayTMin) {
                shadowTrans = traceShadowTransmittance(
                    objects, lights, bvhNodes, bvhPrims, meshes, textures, params, shadowRay,
                    shadowMaxT, 0xFFFFFFFFu, rayCount RS_HWRT_ARGS);
                if (shadowTrans <= 0.0f) {
                    return float3(0.0f);
                }
            }
        }
    }
    shadowTrans *= evalVolumeTransmittance(params, Ray{scatterPos, wi}, dist, rng);
    if (shadowTrans <= 0.0f) {
        return float3(0.0f);
    }

    float misW = (!isTerminalBounce && params.enableShadows != 0u)
                     ? powerHeuristic(pNee, phase)
                     : 1.0f;
    float3 contrib = lightRadiance * ((phase * misW * shadowTrans) / pNee);
    return isFiniteVec3(contrib) ? max(contrib, float3(0.0f)) : float3(0.0f);
}

__attribute__((noinline)) static float3 evaluateVolumeDirectLighting(
    float3 scatterPos, float3 inDir, float g, bool isTerminalBounce,
    const device GpuPtObject* objects, const device GpuPtLight* lights,
    const device GpuBvhNode* bvhNodes, const device uint* bvhPrims, MeshBuffers meshes,
    TextureBuffers textures, HdriCdfBuffers hdri, EmissiveBuffers emissives,
    constant GpuPtRenderParams& params, bool hdriNeeActive, thread PcgRng& rng,
    thread uint& rayCount RS_HWRT_PARAMS) {

    float3 direct = float3(0.0f);

    // 1. Explicit scene lights (all lights when <= 8; stochastic above, matching surface NEE)
    if (params.lightCount > 0u) {
        if (params.lightCount <= kMaxDirectLoopLights) {
            for (uint li = 0u; li < params.lightCount; ++li) {
                direct += evaluateSingleLightVolumeNee(
                    lights, li, 1.0f, scatterPos, inDir, g, isTerminalBounce, objects, bvhNodes,
                    bvhPrims, meshes, textures, params, rng, rayCount RS_HWRT_ARGS);
            }
        } else {
            uint li = min(uint(rngNextFloat(rng) * float(params.lightCount)),
                          params.lightCount - 1u);
            float pSelect = 1.0f / float(params.lightCount);
            direct += evaluateSingleLightVolumeNee(
                lights, li, pSelect, scatterPos, inDir, g, isTerminalBounce, objects, bvhNodes,
                bvhPrims, meshes, textures, params, rng, rayCount RS_HWRT_ARGS);
        }
    }

    // 2. Power-weighted Emissive Geometry NEE + Veach Power-Heuristic MIS
    if (params.emissiveCount > 0u) {
        direct += evaluateEmissiveGeometryVolumeNee(
            scatterPos, inDir, g, isTerminalBounce, objects, lights, bvhNodes, bvhPrims, meshes,
            textures, emissives, params, rng, rayCount RS_HWRT_ARGS);
    }

    // 3. 2D CDF HDRI Environment Importance Sampling + Veach Power-Heuristic MIS
    if (hdriNeeActive) {
        float3 envDir = float3(0.0f, 1.0f, 0.0f);
        float3 envRad = float3(0.0f);
        float pdfEnv = 0.0f;
        float r1 = rngNextFloat(rng);
        float r2 = rngNextFloat(rng);
        if (sampleHdriDirection(r1, r2, params, hdri, textures, envDir, envRad, pdfEnv)) {
            if (isFiniteVec3(envRad) && max(envRad.r, max(envRad.g, envRad.b)) > 1e-9f) {
                float phase = evalHenyeyGreenstein(dot(inDir, envDir), g);
                if (phase > 1e-12f && isFiniteFloat(phase)) {
                    float shadowTrans = 1.0f;
                    if (params.enableShadows != 0u) {
                        shadowTrans = traceShadowTransmittance(
                            objects, lights, bvhNodes, bvhPrims, meshes, textures, params,
                            Ray{scatterPos, envDir}, kMaxRayT, 0xFFFFFFFFu,
                            rayCount RS_HWRT_ARGS);
                    }
                    if (shadowTrans > 0.0f) {
                        shadowTrans *= evalVolumeTransmittance(
                            params, Ray{scatterPos, envDir}, kMaxVolumeDist, rng);
                    }
                    if (shadowTrans > 0.0f) {
                        float misW = isTerminalBounce ? 1.0f : powerHeuristic(pdfEnv, phase);
                        float3 contrib = envRad * ((phase * misW * shadowTrans) / pdfEnv);
                        if (isFiniteVec3(contrib)) {
                            direct += max(contrib, float3(0.0f));
                        }
                    }
                }
            }
        }
    }

    return direct;
}

// -----------------------------------------------------------------------------
// Chromatic Dispersion (KHR_materials_dispersion) & Nested Dielectric Stack
// -----------------------------------------------------------------------------

/// Evaluates three overlapping raised-cosine spectral bands on [0, 1] whose analytical integrals
/// over [0, 1] are each identically 1.0: Red [0.5, 1.0], Green [0.25, 0.75], Blue [0.0, 0.5].
static inline float3 evalSpectralRgbWeight(float u) {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    if (u > 0.5f && u < 1.0f) {
        float t = (u - 0.5f) * 2.0f;
        r = 2.0f * max(1.0f - cos(kTwoPi * t), 0.0f);
    }
    if (u > 0.25f && u < 0.75f) {
        float t = (u - 0.25f) * 2.0f;
        g = 2.0f * max(1.0f - cos(kTwoPi * t), 0.0f);
    }
    if (u > 0.0f && u < 0.5f) {
        float t = u * 2.0f;
        b = 2.0f * max(1.0f - cos(kTwoPi * t), 0.0f);
    }
    return float3(r, g, b);
}

/// Evaluates wavelength-dependent IOR using the Cauchy / Fraunhofer relation matching glTF 2.0
/// `KHR_materials_dispersion` (`dispersion = 20 / V_d`, `lambda_d = 587.6 nm`).
static inline float evalDispersiveIor(float baseIor, float dispersion, float lambdaNm) {
    float safeIor = isFiniteFloat(baseIor) ? max(baseIor, 1.0001f) : 1.5f;
    if (!isFiniteFloat(lambdaNm) || lambdaNm <= 0.0f || !isFiniteFloat(dispersion) ||
        dispersion <= 1e-5f) {
        return safeIor;
    }
    float invLamSq = 1.0f / (lambdaNm * lambdaNm);
    const float kInvLambdaDSq = 1.0f / (587.6f * 587.6f);
    const float kCauchyScale = 26172.5f;
    float n = safeIor + (safeIor - 1.0f) * dispersion * kCauchyScale * (invLamSq - kInvLambdaDSq);
    return isFiniteFloat(n) ? max(n, 1.0001f) : safeIor;
}

struct DielectricMedium {
    uint objectIndex;
    float ior;
    float dispersion;
    float3 sigmaA;
    int priority;
};
constant int kMaxMediumStack = 6;

static inline DielectricMedium makeAirMedium() {
    DielectricMedium air;
    air.objectIndex = 0xFFFFFFFFu;
    air.ior = 1.0f;
    air.dispersion = 0.0f;
    air.sigmaA = float3(0.0f);
    air.priority = -1000;
    return air;
}

static inline float3 computeMediumSigmaA(float3 volumeColor, float volumeDist) {
    if (!isFiniteFloat(volumeDist) || volumeDist <= 1e-6f) {
        return float3(0.0f);
    }
    float3 safeColor = clamp(volumeColor, float3(1e-4f), float3(1.0f));
    float3 sigmaA = -log(safeColor) / volumeDist;
    return isFiniteVec3(sigmaA) ? max(sigmaA, float3(0.0f)) : float3(0.0f);
}

static inline DielectricMedium makeObjectMedium(const device GpuPtObject& obj, uint objIdx) {
    DielectricMedium m;
    m.objectIndex = objIdx;
    m.ior = isFiniteFloat(obj.pbrParams.y) ? max(obj.pbrParams.y, 1.0001f) : 1.5f;
    m.dispersion = isFiniteFloat(obj.aabbMin.w) ? clamp(obj.aabbMin.w, 0.0f, 5.0f) : 0.0f;
    m.sigmaA = computeMediumSigmaA(obj.volumeParams.rgb, obj.volumeParams.w);
    m.priority =
        isFiniteFloat(obj.aabbMax.w) ? int(clamp(rint(obj.aabbMax.w), -100.0f, 100.0f)) : 0;
    return m;
}

static inline DielectricMedium getActiveMedium(thread const DielectricMedium* stack, int depth) {
    if (depth <= 0) {
        return makeAirMedium();
    }
    int bestIdx = 0;
    for (int i = 1; i < depth; ++i) {
        if (stack[i].priority >= stack[bestIdx].priority) {
            bestIdx = i;
        }
    }
    return stack[bestIdx];
}

static inline DielectricMedium getActiveMediumExcluding(thread const DielectricMedium* stack,
                                                        int depth, uint objIdx) {
    int bestIdx = -1;
    for (int i = 0; i < depth; ++i) {
        if (stack[i].objectIndex == objIdx) {
            continue;
        }
        if (bestIdx < 0 || stack[i].priority >= stack[bestIdx].priority) {
            bestIdx = i;
        }
    }
    return (bestIdx >= 0) ? stack[bestIdx] : makeAirMedium();
}

static inline void pushMedium(thread DielectricMedium* stack, thread int& depth,
                              DielectricMedium m) {
    if (depth < kMaxMediumStack) {
        stack[depth++] = m;
        return;
    }
    int minIdx = 0;
    for (int i = 1; i < kMaxMediumStack; ++i) {
        if (stack[i].priority < stack[minIdx].priority) {
            minIdx = i;
        }
    }
    for (int i = minIdx; i + 1 < kMaxMediumStack; ++i) {
        stack[i] = stack[i + 1];
    }
    stack[kMaxMediumStack - 1] = m;
}

static inline bool popMediumByObject(thread DielectricMedium* stack, thread int& depth,
                                     uint objIdx) {
    for (int i = depth - 1; i >= 0; --i) {
        if (stack[i].objectIndex == objIdx) {
            for (int j = i; j + 1 < depth; ++j) {
                stack[j] = stack[j + 1];
            }
            --depth;
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Random-Walk Subsurface Scattering (Chiang et al. 2016 + Henyey-Greenstein — Issue #78)
// -----------------------------------------------------------------------------

static inline float3 sssAlbedoToSingleScatter(float3 albedo, float g) {
    float3 a = clamp(albedo, float3(0.0f), float3(0.9999f));
    float3 s = float3(4.09712f) + 4.20863f * a -
               sqrt(max(float3(0.0f), float3(9.59217f) + 41.6808f * a + 17.7126f * a * a));
    float3 s2 = s * s;
    float3 num = max(float3(1.0f) - s2, float3(0.0f));
    float3 den = max(float3(1.0f) - g * s2, float3(1e-4f));
    return clamp(num / den, float3(0.0f), float3(0.9999f));
}

static inline float3 sampleHenyeyGreenstein(float3 dir, float g, float u1, float u2) {
    float3 w = safeNormalize(dir, float3(0.0f, 1.0f, 0.0f));
    float cosTheta;
    if (abs(g) < 1e-3f) {
        cosTheta = 2.0f * u1 - 1.0f;
    } else {
        float sqTerm = (1.0f - g * g) / max(1.0f - g + 2.0f * g * u1, 1e-6f);
        cosTheta = clamp((1.0f + g * g - sqTerm * sqTerm) / (2.0f * g), -1.0f, 1.0f);
    }
    float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
    float phi = kTwoPi * u2;
    float3 T = makeFallbackTangent(w);
    float3 B = cross(w, T);
    return safeNormalize(sinTheta * (cos(phi) * T + sin(phi) * B) + cosTheta * w, w);
}

// -----------------------------------------------------------------------------
// Unidirectional Monte Carlo Path Integrator (Full PBR + MIS + Volume + RR)
// -----------------------------------------------------------------------------

// -----------------------------------------------------------------------------
// Caustic Photon Map Spatial-Hash Gathering (Jensen Cone Filter — Issue #80)
// -----------------------------------------------------------------------------

static inline uint hashCausticCell(int ix, int iy, int iz, uint mask) {
    uint ux = uint(ix) * 73856093u;
    uint uy = uint(iy) * 19349663u;
    uint uz = uint(iz) * 83492791u;
    return (ux ^ uy ^ uz) & mask;
}

// Kept as a regular `static` helper (not `static inline`) so Metal library compilation stays fast
// and avoids inlining the 27-cell spatial-hash gather loop into `pathtracePassKernel`.
__attribute__((noinline)) static float3 evalCausticIrradiance(CausticBuffers caustics, float gatherRadius, float intensity,
                                    uint hashMask, float3 hitPos, float3 geomN) {
    if (!isFiniteVec3(hitPos) || !isFiniteVec3(geomN) || !(gatherRadius > 1e-4f) ||
        !(intensity > 0.0f) || hashMask == 0u) {
        return float3(0.0f);
    }

    const float kConeFilter = 1.1f;
    const uint kMaxPhotonsPerCell = 128u;

    float invR = 1.0f / gatherRadius;
    float3 gridP = hitPos * invR;
    if (!isFiniteVec3(gridP) || maxAbsComponent(gridP) > 1e8f) {
        return float3(0.0f);
    }

    int cx = int(floor(gridP.x));
    int cy = int(floor(gridP.y));
    int cz = int(floor(gridP.z));

    float r2 = gatherRadius * gatherRadius;
    float invKR = 1.0f / (kConeFilter * gatherRadius);

    float3 sumFlux = float3(0.0f);
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                uint h = hashCausticCell(cx + dx, cy + dy, cz + dz, hashMask);
                uint start = caustics.cellOffsets[h];
                uint end = caustics.cellOffsets[h + 1u];
                if (end <= start) {
                    continue;
                }

                uint count = end - start;
                uint limit = min(count, kMaxPhotonsPerCell);
                float3 cellSum = float3(0.0f);

                for (uint i = 0u; i < limit; ++i) {
                    GpuCausticPhoton p = caustics.photons[start + i];
                    float3 diff = p.posAndPad.xyz - hitPos;
                    float distSq = dot(diff, diff);
                    if (!(distSq < r2)) {
                        continue;
                    }
                    float3 pN = p.normalAndPad.xyz;
                    if (!(dot(pN, geomN) >= 0.7f)) {
                        continue;
                    }
                    float w = 1.0f - sqrt(distSq) * invKR;
                    if (w > 0.0f) {
                        cellSum += p.fluxAndPad.rgb * w;
                    }
                }

                if (count > kMaxPhotonsPerCell) {
                    cellSum *= float(count) / float(kMaxPhotonsPerCell);
                }
                sumFlux += cellSum;
            }
        }
    }

    if (maxComp(sumFlux) <= 0.0f) {
        return float3(0.0f);
    }

    float coneNorm = 1.0f / ((1.0f - 2.0f / (3.0f * kConeFilter)) * kPi * r2);
    return sumFlux * (intensity * coneNorm);
}

struct PrimaryAov {
    float3 albedo;
    float3 normal;
};

__attribute__((noinline)) static float3 tracePath(const device GpuPtObject* objects, const device GpuPtLight* lights,
                               const device GpuBvhNode* bvhNodes, const device uint* bvhPrims,
                               MeshBuffers meshes, TextureBuffers textures, HdriCdfBuffers hdri,
                               EmissiveBuffers emissives, CausticBuffers caustics,
                               const device GpuGuidingCell* guidingCells,
                               constant GpuPtRenderParams& params, Ray ray, thread PcgRng& rng,
                               thread uint& rayCount, thread PrimaryAov& outAov,
                               device GpuRestirPixel* restirOutBuf,
                               uint pixelFullIdx RS_HWRT_PARAMS) {
    float3 radiance = float3(0.0f);
    float3 throughput = float3(1.0f);
    float etaScale = 1.0f;
    outAov.albedo = float3(0.0f);
    outAov.normal = float3(0.0f);
    bool aovCaptured = (params.enableAuxAov == 0u);

    bool prevWasDelta = true;
    bool prevWasRestir = false;
    bool seenDiffuse = false;
    float prevBsdfPdf = 0.0f;
    bool restirActive = (params.restirParams.x != 0u && params.enableNee != 0u);
    bool restirSpatialMode = (restirActive && params.restirParams.z > 0u);
    bool wroteRestirPrimary = false;
    // Path-space roughness regularization (Filter Glossy, Kaplanyan & Dachsbacher 2013):
    // floors indirect GGX roughness ONLY after rough/diffuse bounces (alpha > 0.15), keeping
    // smooth mirrors, clearcoats, and crystal-clear glass reflections/refractions sharp (C4-006).
    float pathMinRoughness = 0.0f;

    // Continuous rainbow Cauchy spectral dispersion state (KHR_materials_dispersion — Issue #77):
    // <= 0.0 = broadband RGB; once locked at first dispersive dielectric interface, [420, 680] nm.
    float heroLambdaNm = 0.0f;

    // Unified nested dielectric medium priority stack (Schmidt & Buddhiraju 2002 — Issue #77):
    // tracks active dielectric volumes for Beer-Lambert absorption, relative IOR, dispersion, and
    // false-boundary elimination across overlapping glass/liquid/bubble volumes (C4-024).
    DielectricMedium mediumStack[kMaxMediumStack];
    int mediumDepth = 0;

    bool fogActive = (params.enableFog != 0u && params.fogDensity > 0.0f);
    bool volumetricActive = (fogActive && params.enableVolumetricFog != 0u);
    bool applyPrimaryFog = false;
    float primaryHitT = 0.0f;
    uint volumeBounces = 0u;
    uint maxVolBounces = max(1u, uint(params.volumeExtraParams.x + 0.5f));

    float causticGatherRadius = params.volumeExtraParams.y;
    float causticIntensity = params.volumeExtraParams.z;
    bool causticsActive = (params.volumeExtraParams.w > 0.5f && causticGatherRadius > 1e-4f &&
                           causticIntensity > 0.0f);
    uint causticHashMask = causticsActive ? uint(rint(params.volumeExtraParams.w)) : 0u;

    float guidingInvCellSize = params.guidingOriginAndInvSize.w;
    float alphaGuide =
        (isFiniteFloat(params.guidingExtra.x) && params.guidingExtra.x > 0.0f)
            ? clamp(params.guidingExtra.x, 0.1f, 0.85f)
            : 0.0f;
    bool guidingActive =
        (isFiniteFloat(guidingInvCellSize) && guidingInvCellSize > 0.0f && alphaGuide > 0.0f);

    bool hdriNeeActive = (params.enableNee != 0u && params.enableHdriImportance != 0u &&
                          params.hdriCdfValid != 0u && params.environmentTexIndex >= 0 &&
                          (!fogActive || volumetricActive));
    float pSelectArea = (params.lightCount <= kMaxDirectLoopLights)
                            ? 1.0f
                            : (1.0f / float(max(params.lightCount, 1u)));

    for (uint bounce = 0u; bounce <= params.maxBounces; ++bounce) {
        float3 bounceStartOrigin = ray.origin;
        float rayTMin = (bounce == 0u) ? kBaseRayBias : kBiasedRayTMin;
        float accumT = 0.0f;
        SceneHit hit;
        hit.hit = false;
        bool hitAreaLight = false;
        AreaLightHit areaHit;
        areaHit.hit = false;
        areaHit.t = kMaxRayT;
        areaHit.cosLight = 0.0f;
        areaHit.lightIndex = 0xFFFFFFFFu;
        float areaTotalT = 0.0f;
        bool pathTerminated = false;
        uint alphaSteps = 0u;
        uint falseBoundarySteps = 0u;
        const uint maxAlphaPassThroughs =
            (params.hasAlphaObjects != 0u) ? kMaxAlphaPassThroughs : 0u;
        const uint maxTotalSteps = maxAlphaPassThroughs + kMaxFalseBoundaryPassThroughs;

        for (uint step = 0u; step <= maxTotalSteps; ++step) {
            hit = traceClosest(objects, bvhNodes, bvhPrims, meshes, params, ray, rayTMin, kMaxRayT,
                               rayCount RS_HWRT_ARGS);

            // Check direct intersection against rectangular Area lights in front of closest
            // geometry. Radiance accumulation is deferred until after confirming no volumetric
            // scatter occurred before `areaTotalT` (Issue #79).
            if (params.hasAreaLights != 0u) {
                float areaMaxT = hit.hit ? hit.t : kMaxRayT;
                AreaLightHit candArea = intersectAreaLights(lights, params.lightCount, ray, rayTMin,
                                                            areaMaxT, 0xFFFFFFFFu);
                if (candArea.hit) {
                    areaHit = candArea;
                    areaTotalT = accumT + candArea.t;
                    hitAreaLight = true;
                    break;
                }
            }

            if (!hit.hit) {
                break;
            }

            if (params.hasAlphaObjects != 0u) {
                const device GpuPtObject& hitObj = objects[hit.objIndex];
                uint alphaMode = uint(hitObj.primAndTex1.w);
                if (alphaMode != kAlphaOpaque) {
                    float effAlpha = evalSurfaceAlpha(hitObj, hit.texCoord, hit.hasTexCoords,
                                                      textures, params.textureCount);
                    float alphaCutoff = clamp(hitObj.normRow1.w, 0.0f, 1.0f);
                    bool passThrough =
                        (alphaMode == kAlphaMask && effAlpha < alphaCutoff) ||
                        (alphaMode == kAlphaBlend &&
                         (effAlpha <= 0.0f ||
                          (effAlpha < 1.0f && rngNextFloat(rng) >= effAlpha)));
                    if (passThrough) {
                        if (alphaSteps < maxAlphaPassThroughs) {
                            ++alphaSteps;
                            float passBias =
                                kBaseRayBias * max(1.0f, maxAbsComponent(hit.position));
                            float forwardAdvance =
                                max(0.0f, -dot(hit.geometricNormal, ray.dir)) * passBias;
                            accumT += hit.t + forwardAdvance;
                            ray.origin = hit.position - hit.geometricNormal * passBias;
                            rayTMin = kBiasedRayTMin;
                            hit.hit = false;
                            continue;
                        }
                        hit.hit = false;
                        break;
                    }
                }
            }

            // Nested dielectric false-boundary overlap check (Issue #77):
            // lower-priority boundaries embedded inside a higher-priority medium update the stack
            // and pass straight through without consuming a scatter bounce.
            if (mediumDepth > 0 && params.enableRefractions != 0u) {
                const device GpuPtObject& hitObj = objects[hit.objIndex];
                float rawTrans = clamp(hitObj.pbrParams.x, 0.0f, 1.0f);
                if (rawTrans > 1e-4f) {
                    float effMetallic = clamp(hitObj.albedoMetallic.w, 0.0f, 1.0f);
                    int mrTexIdx = hitObj.meshAndTex0.w;
                    if (hit.hasTexCoords && mrTexIdx >= 0 && uint(mrTexIdx) < params.textureCount) {
                        float4 mr = sampleTextureBilinear(mrTexIdx, hit.texCoord, textures,
                                                          params.textureCount);
                        effMetallic = clamp(effMetallic * mr.b, 0.0f, 1.0f);
                    }
                    if ((1.0f - effMetallic) * rawTrans > 1e-4f) {
                        DielectricMedium hitMed = makeObjectMedium(hitObj, hit.objIndex);
                        bool isFalseBoundary = false;
                        if (hit.frontFace) {
                            DielectricMedium activeMed = getActiveMedium(mediumStack, mediumDepth);
                            if (hitMed.priority < activeMed.priority) {
                                pushMedium(mediumStack, mediumDepth, hitMed);
                                isFalseBoundary = true;
                            }
                        } else {
                            DielectricMedium nextMed =
                                getActiveMediumExcluding(mediumStack, mediumDepth, hit.objIndex);
                            if (hitMed.priority < nextMed.priority) {
                                popMediumByObject(mediumStack, mediumDepth, hit.objIndex);
                                isFalseBoundary = true;
                            }
                        }
                        if (isFalseBoundary) {
                            if (falseBoundarySteps >= kMaxFalseBoundaryPassThroughs) {
                                pathTerminated = true;
                                break;
                            }
                            ++falseBoundarySteps;
                            float passBias =
                                kBaseRayBias * max(1.0f, maxAbsComponent(hit.position));
                            float forwardAdvance =
                                max(0.0f, -dot(hit.geometricNormal, ray.dir)) * passBias;
                            accumT += hit.t + forwardAdvance;
                            ray.origin = hit.position - hit.geometricNormal * passBias;
                            rayTMin = kBiasedRayTMin;
                            hit.hit = false;
                            continue;
                        }
                    }
                }
            }

            hit.t = accumT + hit.t;
            break;
        }

        if (pathTerminated) {
            break;
        }

        // Unbiased Participating Media: Woodcock Delta Tracking + Multi-Scattering Volumetric NEE
        // (Issue #79). Active only while traveling through the world medium outside glass.
        if (volumetricActive && mediumDepth == 0) {
            float segT = hitAreaLight ? areaTotalT : (hit.hit ? hit.t : kMaxVolumeDist);
            float maxTrackT = min(max(segT, 0.0f), kMaxVolumeDist);
            float tScatter = 0.0f;
            if (sampleVolumeScatterDistance(params, Ray{bounceStartOrigin, ray.dir}, maxTrackT, rng,
                                            tScatter)) {
                float3 scatterPos = bounceStartOrigin + ray.dir * tScatter;
                float3 scatterAlbedo =
                    clamp(params.volumeScatterAndAniso.rgb, float3(0.0f), float3(0.99f));
                float volG = clamp(params.volumeScatterAndAniso.w, -0.9f, 0.9f);

                if (!aovCaptured) {
                    outAov.albedo = scatterAlbedo;
                    outAov.normal = -ray.dir;
                    aovCaptured = true;
                }

                throughput *= scatterAlbedo;
                float maxTp = maxComp(throughput);
                if (!isFiniteVec3(throughput) || maxTp <= 0.0f) {
                    break;
                }

                bool isVolTerminal =
                    (bounce >= params.maxBounces) || (volumeBounces + 1u >= maxVolBounces);

                if (params.enableNee != 0u) {
                    float3 volDirect = evaluateVolumeDirectLighting(
                        scatterPos, ray.dir, volG, isVolTerminal, objects, lights, bvhNodes,
                        bvhPrims, meshes, textures, hdri, emissives, params, hdriNeeActive, rng,
                        rayCount RS_HWRT_ARGS);
                    addPathRadiance(radiance, throughput * volDirect, bounce, params.fireflyClamp);
                }

                if (isVolTerminal) {
                    break;
                }

                float3 nextDir =
                    sampleHenyeyGreenstein(ray.dir, volG, rngNextFloat(rng), rngNextFloat(rng));
                prevBsdfPdf = evalHenyeyGreenstein(dot(ray.dir, nextDir), volG);
                prevWasDelta = false;
                prevWasRestir = false;
                ray.origin = scatterPos;
                ray.dir = nextDir;
                ++volumeBounces;

                if (bounce >= params.russianRouletteDepth) {
                    float rrTp = maxTp / max(etaScale, 1e-4f);
                    float pSurvive = clamp(rrTp, 0.05f, 0.95f);
                    if (rngNextFloat(rng) >= pSurvive) {
                        break;
                    }
                    throughput /= pSurvive;
                }

                continue;
            }
        }

        // Direct AreaLight hit (confirmed no volume scatter occurred before `areaTotalT`)
        if (hitAreaLight) {
            const device GpuPtLight& light = lights[areaHit.lightIndex];
            if (!aovCaptured) {
                float3 safeRad = isFiniteVec3(light.radianceAndFlags.rgb)
                                     ? light.radianceAndFlags.rgb
                                     : float3(0.0f);
                outAov.albedo = clamp(safeRad, float3(0.0f), float3(1.0f));
                float3 emitN = safeNormalize(light.dirAndRadius.xyz, -ray.dir);
                outAov.normal = (dot(emitN, ray.dir) < 0.0f) ? emitN : -emitN;
                aovCaptured = true;
            }
            if (mediumDepth > 0) {
                DielectricMedium activeMed = getActiveMedium(mediumStack, mediumDepth);
                if (maxComp(activeMed.sigmaA) > 0.0f) {
                    throughput *= exp(-activeMed.sigmaA * max(areaTotalT, 0.0f));
                }
            }
            if (bounce == 0u) {
                applyPrimaryFog = true;
                primaryHitT = areaTotalT;
            }
            if (!(causticsActive && seenDiffuse && prevWasDelta)) {
                float3 emitRad = light.radianceAndFlags.rgb;
                float misW = 1.0f;
                if (bounce > 0u && !prevWasDelta && params.enableNee != 0u) {
                    if (bounce == 1u && prevWasRestir) {
                        misW = 0.0f;
                    } else {
                        float area = max(light.axisUAndWidth.w * light.axisVAndHeight.w, 1e-6f);
                        float pdfLight = pSelectArea * (areaTotalT * areaTotalT) /
                                         max(area * areaHit.cosLight, 1e-12f);
                        misW = powerHeuristic(prevBsdfPdf, pdfLight);
                    }
                }
                addPathRadiance(radiance, throughput * emitRad * misW, bounce, params.fireflyClamp);
            }
            break;
        }

        // Missed all geometry & area lights -> evaluate sky / HDRI environment with MIS
        if (!hit.hit) {
            float3 envRad = evaluateSky(ray.dir, params, textures);
            if (!aovCaptured) {
                if (bounce == 0u) {
                    outAov.albedo = float3(0.0f);
                    outAov.normal = float3(0.0f);
                } else {
                    float3 safeEnv = isFiniteVec3(envRad) ? envRad : float3(0.0f);
                    outAov.albedo = clamp(safeEnv, float3(0.0f), float3(1.0f));
                    outAov.normal = -ray.dir;
                }
                aovCaptured = true;
            }
            float misW = 1.0f;
            if (bounce > 0u && !prevWasDelta && hdriNeeActive) {
                float pdfEnv = evalHdriPdf(ray.dir, params, hdri);
                misW = powerHeuristic(prevBsdfPdf, pdfEnv);
            }
            addPathRadiance(radiance, throughput * envRad * misW, bounce, params.fireflyClamp);
            break;
        }

        const device GpuPtObject& obj = objects[hit.objIndex];

        // Unpack material parameters
        float3 albedo = clamp(obj.albedoMetallic.rgb, float3(0.0f), float3(1.0f));
        float metallic = clamp(obj.albedoMetallic.w, 0.0f, 1.0f);
        float3 emission = max(obj.emissionRoughness.rgb, float3(0.0f));
        float roughness = clamp(obj.emissionRoughness.w, 0.0f, 1.0f);

        float transmission =
            (params.enableRefractions != 0u) ? clamp(obj.pbrParams.x, 0.0f, 1.0f) : 0.0f;
        float ior = max(obj.pbrParams.y, 1.0001f);
        float anisotropy = clamp(obj.pbrParams.z, -1.0f, 1.0f);
        float anisoRotRad = obj.pbrParams.w;

        float clearcoat = clamp(obj.coatParams.x, 0.0f, 1.0f);
        float clearcoatRoughness = clamp(obj.coatParams.y, 0.01f, 1.0f);
        float normalStrength = clamp(obj.coatParams.z, 0.0f, 4.0f);
        float emissiveStrength = max(obj.coatParams.w, 0.0f);

        float3 volumeColor = clamp(obj.volumeParams.rgb, float3(1e-4f), float3(1.0f));
        float volumeDist = obj.volumeParams.w;

        float3 sheenColor = clamp(obj.sheenParams.rgb, float3(0.0f), float3(1.0f));
        float sheenRoughness = clamp(obj.sheenParams.w, 0.01f, 1.0f);

        float iridescence = clamp(obj.iridescenceParams.x, 0.0f, 1.0f);
        float iridescenceIor = clamp(obj.iridescenceParams.y, 1.0f, 3.0f);
        float iridescenceThickMin = clamp(obj.iridescenceParams.z, 0.0f, 2000.0f);
        float iridescenceThickMax = clamp(obj.iridescenceParams.w, 0.0f, 2000.0f);
        float iridescenceThickness = iridescenceThickMax;

        float subsurfaceWeight =
            isFiniteFloat(obj.sssParams.w) ? clamp(obj.sssParams.w, 0.0f, 1.0f) : 0.0f;

        int albedoTexIdx = obj.meshAndTex0.y;
        int normalTexIdx = obj.meshAndTex0.z;
        int mrTexIdx = obj.meshAndTex0.w;
        int emissiveTexIdx = obj.primAndTex1.x;
        int sheenColorTexIdx = obj.tex2.x;
        int sheenRoughnessTexIdx = obj.tex2.y;
        int iridescenceTexIdx = obj.tex2.z;
        int iridescenceThicknessTexIdx = obj.tex2.w;

        // Surface texture modulation + tangent-space normal mapping (evaluated BEFORE
        // `isInternalExit` so MR textures modulating metallic are honored cleanly — C4-021).
        float3 geomN = hit.geometricNormal;
        float3 N = hit.normal;
        float3 V = -ray.dir;

        if (hit.hasTexCoords) {
            if (albedoTexIdx >= 0 && uint(albedoTexIdx) < params.textureCount) {
                float4 s = sampleTextureBilinear(albedoTexIdx, hit.texCoord, textures,
                                                 params.textureCount);
                albedo = clamp(albedo * max(s.rgb, float3(0.0f)), float3(0.0f), float3(1.0f));
            }
            if (emissiveTexIdx >= 0 && uint(emissiveTexIdx) < params.textureCount) {
                float4 s = sampleTextureBilinear(emissiveTexIdx, hit.texCoord, textures,
                                                 params.textureCount);
                emission *= max(s.rgb, float3(0.0f));
            }
            if (mrTexIdx >= 0 && uint(mrTexIdx) < params.textureCount) {
                // glTF 2.0 metallic-roughness packing: G = roughness, B = metallic
                float4 mr =
                    sampleTextureBilinear(mrTexIdx, hit.texCoord, textures, params.textureCount);
                roughness = clamp(roughness * mr.g, 0.0f, 1.0f);
                metallic = clamp(metallic * mr.b, 0.0f, 1.0f);
            }
            if (sheenColorTexIdx >= 0 && uint(sheenColorTexIdx) < params.textureCount) {
                float4 s = sampleTextureBilinear(sheenColorTexIdx, hit.texCoord, textures,
                                                 params.textureCount);
                sheenColor =
                    clamp(sheenColor * max(s.rgb, float3(0.0f)), float3(0.0f), float3(1.0f));
            }
            if (sheenRoughnessTexIdx >= 0 && uint(sheenRoughnessTexIdx) < params.textureCount) {
                // glTF 2.0 KHR_materials_sheen: roughness stored in alpha channel (.a)
                float4 s = sampleTextureBilinear(sheenRoughnessTexIdx, hit.texCoord, textures,
                                                 params.textureCount);
                sheenRoughness = clamp(sheenRoughness * s.a, 0.01f, 1.0f);
            }
            if (iridescenceTexIdx >= 0 && uint(iridescenceTexIdx) < params.textureCount) {
                // glTF 2.0 KHR_materials_iridescence: factor stored in red channel (.r)
                float4 s = sampleTextureBilinear(iridescenceTexIdx, hit.texCoord, textures,
                                                 params.textureCount);
                iridescence = clamp(iridescence * s.r, 0.0f, 1.0f);
            }
            if (iridescenceThicknessTexIdx >= 0 &&
                uint(iridescenceThicknessTexIdx) < params.textureCount) {
                // glTF 2.0 KHR_materials_iridescence: thickness stored in green channel (.g)
                float4 s = sampleTextureBilinear(iridescenceThicknessTexIdx, hit.texCoord, textures,
                                                 params.textureCount);
                iridescenceThickness =
                    mix(iridescenceThickMin, iridescenceThickMax, clamp(s.g, 0.0f, 1.0f));
            }
            if (normalTexIdx >= 0 && hit.hasTangents &&
                uint(normalTexIdx) < params.textureCount) {
                float3 nTex =
                    sampleTextureBilinear(normalTexIdx, hit.texCoord, textures, params.textureCount)
                        .rgb;
                float3 tsN = nTex * 2.0f - float3(1.0f);
                tsN.x *= normalStrength;
                tsN.y *= normalStrength;
                if (maxAbsComponent(tsN) > 0.0f && isFiniteVec3(tsN)) {
                    tsN = safeNormalize(tsN, float3(0.0f, 0.0f, 1.0f));
                    // Back faces negate N (which flips mB = cross(N, mT) * w), so negate tsN.x to
                    // keep the perturbed normal strictly equal to -N_front (C4-036).
                    if (!hit.frontFace) {
                        tsN.x = -tsN.x;
                    }
                    float3 mT = hit.tangent.xyz;
                    float3 mB = cross(N, mT) * hit.tangent.w;
                    float3 perturbedRaw = mT * tsN.x + mB * tsN.y + N * tsN.z;
                    if (maxAbsComponent(perturbedRaw) > 0.0f && isFiniteVec3(perturbedRaw)) {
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
                            perturbed = safeNormalize(mix(perturbed, hit.normal, alpha), hit.normal);
                        }
                        N = perturbed;
                    }
                }
            }
        }

        // Ensure shading normal produces valid grazing reflections above the geometric triangle
        // plane (eliminates pitch-black rim bands on smooth-shaded beveled glass/glossy meshes).
        N = ensureValidShadingNormal(geomN, V, N);

        // Determine dielectric exit AFTER MR texture modulation (C4-021).
        bool isDielectric = ((1.0f - metallic) * transmission > 1e-4f);
        bool isInternalExit = isDielectric && !hit.frontFace;

        // Primary camera fog applies ONLY on bounce == 0 exterior hits, never on indirect bounces
        // or internal dielectric exits (C4-003).
        if (bounce == 0u && !isInternalExit) {
            applyPrimaryFog = true;
            primaryHitT = hit.t;
        }

        // Beer-Lambert absorption along the incoming segment using tracked active medium (or
        // fallback to hit material if the camera started inside glass — C4-024 / Issue #77).
        DielectricMedium activeMed = getActiveMedium(mediumStack, mediumDepth);
        float3 hitSigmaA = isDielectric ? computeMediumSigmaA(volumeColor, volumeDist)
                                        : float3(0.0f);
        if (mediumDepth > 0) {
            if (maxComp(activeMed.sigmaA) > 0.0f) {
                throughput *= exp(-activeMed.sigmaA * max(hit.t, 0.0f));
            }
        } else if (isInternalExit && maxComp(hitSigmaA) > 0.0f) {
            throughput *= exp(-hitSigmaA * max(hit.t, 0.0f));
        }

        // Capture noise-free deterministic first-hit AOVs right after textures & normal mapping.
        float3 aovAlb = float3(0.0f);
        if (!aovCaptured) {
            aovAlb = isFiniteVec3(albedo) ? clamp(albedo, float3(0.0f), float3(1.0f))
                                          : float3(0.0f);
            float3 surfEm = emission * emissiveStrength;
            if (isFiniteVec3(surfEm) && max(surfEm.r, max(surfEm.g, surfEm.b)) > 0.0f) {
                aovAlb = max(aovAlb, clamp(surfEm, float3(0.0f), float3(1.0f)));
            }
            outAov.albedo = aovAlb;
            outAov.normal = N;
            aovCaptured = true;
        }

        // Emissive surface contribution (with finite guard before accumulation — C4-015),
        // weighted by Veach Power-Heuristic MIS when emissive geometry NEE is active.
        // Suppress duplicate unidirectional `L S+ D E` caustics when handled by the caustic map.
        if (!isInternalExit && !(causticsActive && seenDiffuse && prevWasDelta)) {
            float3 surfEmission = emission * emissiveStrength;
            if (isFiniteVec3(surfEmission) &&
                max(surfEmission.r, max(surfEmission.g, surfEmission.b)) > 0.0f) {
                float misW = 1.0f;
                if (bounce > 0u && !prevWasDelta && params.enableNee != 0u &&
                    params.emissiveCount > 0u) {
                    if (bounce == 1u && prevWasRestir && obj.primAndTex1.z >= 0) {
                        misW = 0.0f;
                    } else if (params.enableShadows == 0u) {
                        misW = 0.0f;
                    } else {
                        float cosLight = abs(dot(hit.geometricNormal, -ray.dir));
                        float pNee =
                            evalEmissiveHitNeePdf(objects, emissives, params, hit, cosLight);
                        if (pNee > 0.0f) {
                            misW = powerHeuristic(prevBsdfPdf, pNee);
                        }
                    }
                }
                addPathRadiance(radiance, throughput * surfEmission * misW, bounce,
                                params.fireflyClamp);
            }
        }

        // Construct orthonormal shading frame (T, B, N) honoring tangent.w handedness (C4-014) +
        // anisotropy rotation.
        float3 T;
        float3 B;
        if (hit.hasTangents) {
            float3 projT = hit.tangent.xyz - N * dot(N, hit.tangent.xyz);
            float projLenSq = dot(projT, projT);
            if (projLenSq > kZeroNormalSqEps && isFiniteFloat(projLenSq)) {
                T = projT * rsqrt(projLenSq);
                B = cross(N, T) * hit.tangent.w;
            } else {
                T = makeFallbackTangent(N);
                B = cross(N, T);
            }
        } else {
            T = makeFallbackTangent(N);
            B = cross(N, T);
        }
        if (abs(anisoRotRad) > 1e-6f && abs(anisotropy) > 1e-4f) {
            float ca = cos(anisoRotRad);
            float sa = sin(anisoRotRad);
            float3 rotT = T * ca + B * sa;
            float3 rotB = -T * sa + B * ca;
            T = rotT;
            B = rotB;
        }

        // Clamp grazing woLocal.z after normal mapping instead of terminating to black (C4-017).
        float3 woLocal = float3(dot(V, T), dot(V, B), dot(V, N));
        if (woLocal.z <= 1e-4f) {
            woLocal.z = 1e-4f;
            woLocal = safeNormalize(woLocal, float3(0.0f, 0.0f, 1.0f));
        }

        // Resolve nested dielectric interface media and lock hero wavelength on first dispersive
        // dielectric boundary (KHR_materials_dispersion / Issue #77).
        DielectricMedium hitMed;
        hitMed.objectIndex = hit.objIndex;
        hitMed.ior = ior;
        hitMed.dispersion =
            (isDielectric && isFiniteFloat(obj.aabbMin.w)) ? clamp(obj.aabbMin.w, 0.0f, 5.0f) : 0.0f;
        hitMed.sigmaA = hitSigmaA;
        hitMed.priority =
            isFiniteFloat(obj.aabbMax.w) ? int(clamp(rint(obj.aabbMax.w), -100.0f, 100.0f)) : 0;

        float matEtaI = 1.0f;
        float matEtaT = ior;
        if (isDielectric) {
            DielectricMedium medI = isInternalExit ? hitMed : activeMed;
            DielectricMedium medT =
                isInternalExit ? getActiveMediumExcluding(mediumStack, mediumDepth, hit.objIndex)
                               : hitMed;
            if (heroLambdaNm <= 0.0f && (medI.dispersion > 1e-5f || medT.dispersion > 1e-5f)) {
                float uSpec = rngNextFloat(rng);
                heroLambdaNm = 420.0f + 260.0f * uSpec;
                throughput *= evalSpectralRgbWeight(uSpec);
                if (!isFiniteVec3(throughput) || maxComp(throughput) <= 0.0f) {
                    break;
                }
            }
            matEtaI = evalDispersiveIor(medI.ior, medI.dispersion, heroLambdaNm);
            matEtaT = evalDispersiveIor(medT.ior, medT.dispersion, heroLambdaNm);
        }

        // Apply path-space roughness regularization strictly on indirect bounces after rough hits,
        // and apply GGX kMinAlpha BEFORE anisotropy stretch (C4-006, C4-021).
        float regRoughness = (bounce > 0u) ? max(roughness, pathMinRoughness) : roughness;
        float regCoatRoughness =
            (bounce > 0u) ? max(clearcoatRoughness, pathMinRoughness) : clearcoatRoughness;
        float alpha = max(regRoughness * regRoughness, kMinAlpha);
        float alphaSheen = clamp(sheenRoughness * sheenRoughness, 0.07f, 1.0f);
        BsdfMaterial mat;
        mat.albedo = albedo;
        mat.metallic = metallic;
        mat.roughness = regRoughness;
        mat.transmission = transmission;
        mat.ior = ior;
        mat.etaI = matEtaI;
        mat.etaT = matEtaT;
        mat.ax = max(alpha * (1.0f + anisotropy), kMinAlpha);
        mat.ay = max(alpha * (1.0f - anisotropy), kMinAlpha);
        mat.clearcoat = clearcoat;
        mat.coatAlpha = max(regCoatRoughness * regCoatRoughness, kMinAlpha);
        mat.sheenColor = sheenColor;
        mat.sheenAlpha = alphaSheen;
        mat.iridescence = iridescence;
        mat.iridescenceIor = iridescenceIor;
        mat.iridescenceThickness = iridescenceThickness;
        mat.subsurfaceWeight = subsurfaceWeight;
        mat.enableSpecular = (params.enableReflections != 0u);

        // Magnitude-scaled ray origin bias matching coordinate ULP scale (C4-028).
        float rayBias = kBaseRayBias * max(1.0f, maxAbsComponent(hit.position));
        bool isTerminalBounce = (bounce >= params.maxBounces);

        // Issue #82: Resolve spatial-hash directional guiding cell once per exterior rough/diffuse
        // hit so surface NEE Veach MIS and continuation bounce sampling share the exact same
        // one-sample mixture PDF `pMix = (1 - alpha) * pBsdf + alpha * pGuide`.
        float sssBlend = (mat.subsurfaceWeight > 1e-4f)
                             ? clamp(mat.subsurfaceWeight, 0.0f, 1.0f)
                             : 0.0f;
        float diffWeight =
            (1.0f - mat.metallic) * (1.0f - mat.transmission) * (1.0f - sssBlend);
        uint guidingCellIdx = 0u;
        float vertexAlphaGuide = 0.0f;
        if (!isTerminalBounce && guidingActive && !isInternalExit && diffWeight > 0.05f &&
            regRoughness > 0.15f) {
            bool cellOk = false;
            uint cellIdx = lookupGuidingCellIndex(hit.position, params, cellOk);
            if (cellOk && guidingCells[cellIdx].valid != 0u) {
                guidingCellIdx = cellIdx;
                vertexAlphaGuide = alphaGuide;
            }
        }

        // Next-Event Estimation on exterior surfaces (evaluated on bounce = 0..maxBounces; uses
        // MIS weight = 1.0 on terminal vertex bounce == maxBounces — C4-004, C4-005).
        // Issue #81: At bounce == 0 when ReSTIR DI is active, explicit lights + emissive geometry
        // are resampled via M-candidate RIS (inline or deferred spatial reuse) while HDRI NEE
        // continues using 2D-CDF importance sampling + Veach MIS.
        bool ranRestirThisBounce = false;
        if (!isInternalExit && params.enableNee != 0u) {
            if (bounce == 0u && restirActive) {
                if (restirSpatialMode) {
                    buildAndStoreRestirPrimary(
                        restirOutBuf, pixelFullIdx, hit.position, hit.t, geomN, T, B, N, woLocal,
                        mat, throughput, objects, lights, bvhNodes, bvhPrims, meshes, textures,
                        emissives, params, rng, rayCount RS_HWRT_ARGS);
                    wroteRestirPrimary = true;
                } else {
                    float3 restirDirect = evaluateRestirInlineRis(
                        hit.position, geomN, T, B, N, woLocal, mat, objects, lights, bvhNodes,
                        bvhPrims, meshes, textures, emissives, params, rng,
                        rayCount RS_HWRT_ARGS);
                    addPathRadiance(radiance, throughput * restirDirect, bounce,
                                    params.fireflyClamp);
                }
                if (hdriNeeActive) {
                    float3 hdriDirect = evaluateHdriDirectLighting(
                        hit.position, geomN, T, B, N, woLocal, mat, rayBias, isTerminalBounce,
                        objects, lights, bvhNodes, bvhPrims, meshes, textures, hdri, guidingCells,
                        guidingCellIdx, vertexAlphaGuide, params, rng, rayCount RS_HWRT_ARGS);
                    addPathRadiance(radiance, throughput * hdriDirect, bounce, params.fireflyClamp);
                }
                ranRestirThisBounce = true;
            } else {
                float3 direct = evaluateDirectLighting(
                    hit.position, geomN, T, B, N, woLocal, mat, rayBias, isTerminalBounce, objects,
                    lights, bvhNodes, bvhPrims, meshes, textures, hdri, emissives, guidingCells,
                    guidingCellIdx, vertexAlphaGuide, params, hdriNeeActive, rng,
                    rayCount RS_HWRT_ARGS);
                addPathRadiance(radiance, throughput * direct, bounce, params.fireflyClamp);
            }
        }

        // Caustic Photon Map density estimation (Issue #80 — `L S+ D` transport on exterior
        // diffuse/rough surfaces, evaluated on bounce = 0..maxBounces including terminal vertex).
        if (causticsActive && !isInternalExit && regRoughness > 0.15f && diffWeight > 0.05f) {
            float3 causticIrr =
                evalCausticIrradiance(caustics, causticGatherRadius, causticIntensity,
                                      causticHashMask, hit.position, geomN);
            if (maxComp(causticIrr) > 0.0f) {
                float cosV = clamp(woLocal.z, 1e-4f, 1.0f);
                float coatAttenView =
                    (mat.enableSpecular && mat.clearcoat > 1e-4f)
                        ? clamp(1.0f - mat.clearcoat * fresnelSchlickScalar(cosV, 0.04f),
                                0.0f, 1.0f)
                        : 1.0f;
                float sheenMax = maxComp(mat.sheenColor);
                float sheenAttenView =
                    (sheenMax > 1e-5f)
                        ? clamp(1.0f - sheenMax * evalSheenAlbedo(cosV, mat.sheenAlpha),
                                0.0f, 1.0f)
                        : 1.0f;
                float3 causticRad = throughput *
                                    (coatAttenView * sheenAttenView * diffWeight * kInvPi) *
                                    albedo * causticIrr;
                addPathRadiance(radiance, causticRad, bounce, params.fireflyClamp);
            }
        }

        // Stop tracing further continuation rays AFTER evaluating terminal vertex NEE (C4-004).
        if (isTerminalBounce) {
            break;
        }

        // Sample next path direction from Principled BSDF (or One-Sample MIS Path Guiding — #82).
        BsdfSample bsdf;
        if (isInternalExit) {
            bsdf = sampleInternalDielectric(mat, woLocal, rng);
        } else if (vertexAlphaGuide > 0.0f) {
            bsdf = sampleGuidedFrontBsdf(mat, woLocal, geomN, T, B, N,
                                         guidingCells[guidingCellIdx], vertexAlphaGuide, rng);
        } else {
            bsdf = sampleFrontBsdf(mat, woLocal, rng);
        }
        if (!bsdf.valid || !isFiniteVec3(bsdf.weight)) {
            break;
        }

        // Random-Walk Subsurface Scattering internal volume transport + exit-point NEE (Issue #78)
        if (bsdf.isSubsurface) {
            throughput *= max(bsdf.weight, float3(0.0f));
            float maxTp = maxComp(throughput);
            if (!isFiniteVec3(throughput) || maxTp <= 0.0f) {
                break;
            }

            if (bounce >= params.russianRouletteDepth) {
                float rrTp = maxTp / max(etaScale, 1e-4f);
                float pSurvive = clamp(rrTp, 0.05f, 0.95f);
                if (rngNextFloat(rng) >= pSurvive) {
                    break;
                }
                throughput /= pSurvive;
            }

            float3 rawRadius =
                isFiniteVec3(obj.sssParams.xyz) ? obj.sssParams.xyz : float3(1.0f, 0.2f, 0.1f);
            float3 sssRadius = clamp(rawRadius, float3(0.001f), float3(100.0f));
            float3 sigmaT = float3(1.0f) / sssRadius;
            float sssG = isFiniteFloat(obj.normRow2.w) ? clamp(obj.normRow2.w, -0.9f, 0.9f) : 0.0f;
            float3 alphaS = sssAlbedoToSingleScatter(albedo, sssG);
            float3 sigmaS = alphaS * sigmaT;

            float3 walkDir = safeNormalize(bsdf.wi.x * T + bsdf.wi.y * B - bsdf.wi.z * N, -geomN);
            float walkGeomDot = dot(walkDir, geomN);
            if (walkGeomDot >= -1e-4f) {
                walkDir = safeNormalize(walkDir - (walkGeomDot + 1e-3f) * geomN, -geomN);
            }
            float3 walkOrigin = hit.position - geomN * rayBias;
            float3 walkTp = float3(1.0f);
            bool exited = false;

            for (uint step = 0u; step < kMaxSssWalkSteps; ++step) {
                float tpSum = walkTp.r + walkTp.g + walkTp.b;
                if (!isFiniteFloat(tpSum) || tpSum <= 1e-12f) {
                    break;
                }
                float3 pCh = walkTp / tpSum;

                float uCh = rngNextFloat(rng);
                float sigmaTCh;
                if (uCh < pCh.r) {
                    sigmaTCh = sigmaT.r;
                } else if (uCh < pCh.r + pCh.g) {
                    sigmaTCh = sigmaT.g;
                } else if (pCh.b > 0.0f) {
                    sigmaTCh = sigmaT.b;
                } else if (pCh.g > 0.0f) {
                    sigmaTCh = sigmaT.g;
                } else {
                    sigmaTCh = sigmaT.r;
                }

                float tSample = -log(max(1.0f - rngNextFloat(rng), 1e-7f)) / sigmaTCh;

                LocalHitInfo localHit;
                bool hitFound = false;
                if (tSample > kBiasedRayTMin) {
                    ++rayCount;
                    hitFound = intersectCompiledObject(obj, meshes, params.meshCount,
                                                       Ray{walkOrigin, walkDir}, kBiasedRayTMin,
                                                       tSample, localHit);
                }

                if (hitFound) {
                    float3 exitPos = walkOrigin + walkDir * localHit.t;
                    float3 exitN = safeNormalize(
                        float3(dot(obj.normRow0.xyz, localHit.geometricNormal),
                               dot(obj.normRow1.xyz, localHit.geometricNormal),
                               dot(obj.normRow2.xyz, localHit.geometricNormal)),
                        walkDir);
                    if (dot(exitN, walkDir) < 0.0f) {
                        exitN = -exitN;
                    }

                    float3 trans = exp(-sigmaT * localHit.t);
                    float pdfSurf = dot(pCh, trans);
                    walkTp *= trans / max(pdfSurf, 1e-12f);

                    throughput *= walkTp;
                    if (!isFiniteVec3(throughput) || maxComp(throughput) <= 0.0f) {
                        break;
                    }

                    float exitBias = kBaseRayBias * max(1.0f, maxAbsComponent(exitPos));
                    float3 eT = makeFallbackTangent(exitN);
                    float3 eB = cross(exitN, eT);

                    BsdfMaterial exitMat;
                    exitMat.albedo = float3(1.0f);
                    exitMat.metallic = 0.0f;
                    exitMat.roughness = 1.0f;
                    exitMat.transmission = 0.0f;
                    exitMat.ior = 1.0001f;
                    exitMat.etaI = 1.0f;
                    exitMat.etaT = 1.0001f;
                    exitMat.ax = 1.0f;
                    exitMat.ay = 1.0f;
                    exitMat.clearcoat = 0.0f;
                    exitMat.coatAlpha = 1.0f;
                    exitMat.sheenColor = float3(0.0f);
                    exitMat.sheenAlpha = 1.0f;
                    exitMat.iridescence = 0.0f;
                    exitMat.iridescenceIor = 1.3f;
                    exitMat.iridescenceThickness = 0.0f;
                    exitMat.subsurfaceWeight = 0.0f;
                    exitMat.enableSpecular = false;

                    if (params.enableNee != 0u) {
                        float3 exitDirect = evaluateDirectLighting(
                            exitPos, exitN, eT, eB, exitN, float3(0.0f, 0.0f, 1.0f), exitMat,
                            exitBias, false, objects, lights, bvhNodes, bvhPrims, meshes, textures,
                            hdri, emissives, guidingCells, 0u, 0.0f, params, hdriNeeActive, rng,
                            rayCount RS_HWRT_ARGS);
                        addPathRadiance(radiance, throughput * exitDirect, bounce,
                                        params.fireflyClamp);
                    }

                    float3 exitLocal = sampleCosineHemisphere(rngNextFloat(rng), rngNextFloat(rng));
                    if (exitLocal.z <= 1e-6f) {
                        break;
                    }
                    float3 exitWorldDir = safeNormalize(
                        exitLocal.x * eT + exitLocal.y * eB + exitLocal.z * exitN, exitN);
                    ray.origin = exitPos + exitN * exitBias;
                    ray.dir = exitWorldDir;
                    prevWasDelta = false;
                    prevWasRestir = false;
                    prevBsdfPdf = exitLocal.z * kInvPi;
                    pathMinRoughness = max(pathMinRoughness, 0.5f);
                    exited = true;
                    break;
                } else {
                    walkOrigin = walkOrigin + walkDir * tSample;
                    float3 trans = exp(-sigmaT * tSample);
                    float pdfVol = dot(pCh, sigmaT * trans);
                    walkTp *= (sigmaS * trans) / max(pdfVol, 1e-12f);
                    if (!isFiniteVec3(walkTp) || maxComp(walkTp) <= 0.0f) {
                        break;
                    }
                    walkDir = sampleHenyeyGreenstein(walkDir, sssG, rngNextFloat(rng),
                                                     rngNextFloat(rng));
                    if (step >= 8u) {
                        float pSurv = clamp(maxComp(walkTp), 0.1f, 0.95f);
                        if (rngNextFloat(rng) >= pSurv) {
                            break;
                        }
                        walkTp /= pSurv;
                    }
                }
            }

            if (!exited) {
                break;
            }
            continue;
        }

        float3 nextDir = safeNormalize(bsdf.wi.x * T + bsdf.wi.y * B + bsdf.wi.z * N, N);
        float geomDot = dot(nextDir, geomN);
        if (bsdf.isTransmission) {
            if (geomDot >= -1e-5f) {
                nextDir = safeNormalize(nextDir - (geomDot + 1e-3f) * geomN, -geomN);
            }
        } else {
            if (geomDot <= 1e-6f) {
                nextDir = safeNormalize(nextDir + (1e-3f - geomDot) * geomN, geomN);
            }
        }

        throughput *= max(bsdf.weight, float3(0.0f));
        etaScale *= bsdf.etaScaleFactor;
        float maxTp = max(throughput.r, max(throughput.g, throughput.b));
        // No biased 1e-5 hard throughput cutoff before RR — only terminate on zero/non-finite
        // throughput (C4-039).
        if (!isFiniteVec3(throughput) || maxTp <= 0.0f) {
            break;
        }

        // Unbiased Russian Roulette path termination (normalized by etaScale for refractive paths)
        if (bounce >= params.russianRouletteDepth) {
            float rrTp = maxTp / max(etaScale, 1e-4f);
            float pSurvive = clamp(rrTp, 0.05f, 0.95f);
            if (rngNextFloat(rng) >= pSurvive) {
                break;
            }
            throughput /= pSurvive;
        }

        // Update nested dielectric medium priority stack when entering/exiting a dielectric
        // volume or TIR-reflecting when the camera started inside glass (Issue #77 / C4-024).
        if (bsdf.isTransmission) {
            if (hit.frontFace && isDielectric) {
                pushMedium(mediumStack, mediumDepth, hitMed);
            } else if (isInternalExit) {
                popMediumByObject(mediumStack, mediumDepth, hit.objIndex);
            }
        } else if (isInternalExit && mediumDepth == 0) {
            // Camera started inside glass and TIR reflected back inside: push medium for next seg.
            pushMedium(mediumStack, mediumDepth, hitMed);
        }

        prevWasDelta = bsdf.isDelta;
        prevWasRestir = ranRestirThisBounce;
        prevBsdfPdf = bsdf.pdf;
        if (!bsdf.isDelta && !bsdf.isTransmission && bsdf.isRoughBounce) {
            seenDiffuse = true;
        }
        // Apply roughness regularization ONLY after rough/diffuse bounces (alpha > 0.15 — C4-006).
        if (bsdf.isRoughBounce) {
            pathMinRoughness = max(pathMinRoughness, bsdf.nextMinRoughness);
        }

        ray.origin =
            offsetOriginForDir(hit.position, geomN, rayBias, nextDir, !bsdf.isTransmission);
        ray.dir = nextDir;
    }

    // Exponential distance fog applied strictly to primary camera rays (`bounce == 0`, excluding
    // internal dielectric exits) with orthographic `orthoNear` offset subtraction (C4-003).
    // Disabled when unbiased volumetric path tracing (Issue #79) is active.
    float primaryFogTrans = 1.0f;
    if (applyPrimaryFog && fogActive && params.enableVolumetricFog == 0u) {
        float fogDist = primaryHitT;
        if (params.isPerspective == 0u && params.orthoNear < 0.0f) {
            fogDist = max(0.0f, primaryHitT + params.orthoNear);
        }
        primaryFogTrans = clamp(exp(-max(0.0f, fogDist * params.fogDensity)), 0.0f, 1.0f);
        radiance = mix(params.fogColor.rgb, radiance, primaryFogTrans);
    }

    if (restirSpatialMode) {
        if (wroteRestirPrimary) {
            if (primaryFogTrans < 1.0f) {
                float savedIridThick =
                    restirOutBuf[pixelFullIdx].surface.directScaleAndIridThick.w;
                float3 scaled =
                    restirOutBuf[pixelFullIdx].surface.directScaleAndIridThick.rgb *
                    primaryFogTrans;
                restirOutBuf[pixelFullIdx].surface.directScaleAndIridThick =
                    float4(scaled, savedIridThick);
            }
        } else {
            restirOutBuf[pixelFullIdx] = makeZeroRestirPixel();
        }
    }

    return radiance;
}

// -----------------------------------------------------------------------------
// Narkowicz ACES Tone Mapping & IEC 61966-2-1 Linear -> sRGB8 Encoding
// -----------------------------------------------------------------------------

static inline float3 acesFilmic(float3 x) {
    float3 safe = min(max(x, float3(0.0f)), float3(1e6f));
    float3 num = safe * (2.51f * safe + 0.03f);
    float3 den = safe * (2.43f * safe + 0.59f) + 0.14f;
    return clamp(num / den, float3(0.0f), float3(1.0f));
}

static inline uchar linearToSrgb8(float v) {
    if (!isFiniteFloat(v) || v <= 0.0f) {
        return 0;
    }
    if (v >= 1.0f) {
        return 255;
    }
    float srgb = (v <= 0.0031308f) ? (12.92f * v) : (1.055f * pow(v, 1.0f / 2.4f) - 0.055f);
    return uchar(clamp(rint(srgb * 255.0f), 0.0f, 255.0f));
}

static inline uchar4 encodeRgba8(float3 linearRgb, float exposure, uint aces) {
    float3 c = float3(isFiniteFloat(linearRgb.r) ? max(linearRgb.r, 0.0f) : 0.0f,
                      isFiniteFloat(linearRgb.g) ? max(linearRgb.g, 0.0f) : 0.0f,
                      isFiniteFloat(linearRgb.b) ? max(linearRgb.b, 0.0f) : 0.0f);
    c *= exposure;
    if (aces != 0u) {
        c = acesFilmic(c);
    }
    return uchar4(linearToSrgb8(c.r), linearToSrgb8(c.g), linearToSrgb8(c.b), 255);
}

// -----------------------------------------------------------------------------
// Main Progressive Path-Tracing + Inline Resolve Kernel (28..30 Buffer Bindings)
// -----------------------------------------------------------------------------

kernel void pathtracePassKernel(
    const device GpuPtObject* objects [[buffer(0)]],
    const device GpuPtLight* lights [[buffer(1)]],
    const device GpuBvhNode* bvhNodes [[buffer(2)]],
    const device uint* bvhPrims [[buffer(3)]],
    constant GpuPtRenderParams& params [[buffer(4)]],
    device float4* accumBuf [[buffer(5)]],
    device packed_float3* linearOutBuf [[buffer(6)]],
    device uchar4* rgba8OutBuf [[buffer(7)]],
    device GpuPtCounters* counters [[buffer(8)]],
    const device GpuMeshDesc* meshDescs [[buffer(9)]],
    const device GpuMeshVertex* meshVertices [[buffer(10)]],
    const device uint* meshIndices [[buffer(11)]],
    const device GpuBvhNode* blasNodes [[buffer(12)]],
    const device uint* blasPrims [[buffer(13)]],
    const device GpuTextureDesc* texDescs [[buffer(14)]],
    const device uint* texLdrPixels [[buffer(15)]],
    const device float4* texHdrPixels [[buffer(16)]],
    const device float* hdriCdfBuf [[buffer(17)]],
    const device GpuGuidingCell* guidingCells [[buffer(18)]],
    device float4* auxAlbedoAccumBuf [[buffer(20)]],
    device float4* auxNormalAccumBuf [[buffer(21)]],
#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
    instance_acceleration_structure hwTlas [[buffer(22)]],
    const device uint* hwInstanceToObj [[buffer(23)]],
#endif
    device float2* auxMomentBuf [[buffer(24)]],
    const device uint* progressiveCells [[buffer(25)]],
    const device GpuEmissiveEmitter* emissiveEmitters [[buffer(26)]],
    const device float* emissiveCdf [[buffer(27)]],
    const device GpuCausticPhoton* causticPhotons [[buffer(28)]],
    const device uint* causticCellOffsets [[buffer(29)]],
    device GpuRestirPixel* restirOutBuf [[buffer(30)]],
    uint2 gid [[thread_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]]) {

    MeshBuffers meshes{meshDescs, meshVertices, meshIndices, blasNodes, blasPrims};
    TextureBuffers textures{texDescs, texLdrPixels, texHdrPixels};
    uint hdriCondOffset = params.hdriCdfHeight + 1u;
    uint hdriPdfOffset = hdriCondOffset + params.hdriCdfHeight * (params.hdriCdfWidth + 1u);
    HdriCdfBuffers hdri{hdriCdfBuf, hdriCondOffset, hdriPdfOffset};
    EmissiveBuffers emissives{emissiveEmitters, emissiveCdf};
    CausticBuffers caustics{causticPhotons, causticCellOffsets};

    uint localRays = 0u;
    uint localSamples = 0u;

    if (gid.x < params.width && gid.y < params.stripHeight) {
        uint px = gid.x;
        uint py = params.stripY + gid.y;

        uint pixelHash = pcgHash((px * 1973u) ^ (py * 9277u) ^ 0x9E3779B9u);
        uint hShift0 = pcgHash(pixelHash ^ 0x517CC1B7u);
        uint hShift1 = pcgHash(hShift0 ^ 0x2545F491u);
        float2 cpShift = float2(uintToUnitFloat(hShift0), uintToUnitFloat(hShift1));

        uint gridDimX = max(params.gridDim, 1u);
        uint gridDimY = max(params.gridDimY, 1u);
        uint2 gridShift = uint2(0u, 0u);
        if (gridDimX > 1u || gridDimY > 1u) {
            gridShift.x = pixelHash % gridDimX;
            gridShift.y = pcgHash(pixelHash + 0x517CC1B7u) % gridDimY;
        }

        // Independent pixel hash for DoF lens Cranley-Patterson shift (decorrelated from subpixel
        // shift — C4-018, C4-030).
        uint lensHash =
            pcgHash((px * 3989u) ^ pcgHash((py * 6133u) + 0x27D4EB2Du) ^ pcgHash(kLensSeedOffset));
        uint hLens0 = pcgHash(lensHash ^ 0xA511E9B3u);
        uint hLens1 = pcgHash(lensHash + 0x85EBCA6Bu);
        float2 lensShift = float2(uintToUnitFloat(hLens0), uintToUnitFloat(hLens1));

        uint fullIdx = py * params.width + px;
        bool restirSpatialMode =
            (params.restirParams.x != 0u && params.enableNee != 0u && params.restirParams.z > 0u);

        float4 prev =
            (!restirSpatialMode && params.sampleOffset != 0u) ? accumBuf[fullIdx] : float4(0.0f);
        float welfordCount = prev.w;
        float2 welfordState = (!restirSpatialMode && params.enableAuxAov != 0u &&
                               params.sampleOffset != 0u)
                                  ? auxMomentBuf[fullIdx]
                                  : float2(0.0f);

        float3 passSum = float3(0.0f);
        float passValid = 0.0f;
        float3 passAlbedoSum = float3(0.0f);
        float3 passNormalSum = float3(0.0f);
        float passAovValid = 0.0f;

        bool singleCenterRay = (params.totalSpp == 1u && params.dofActive == 0u);
        uint batchCount = restirSpatialMode ? 1u : params.samplesPerPass;
        for (uint s = 0u; s < batchCount; ++s) {
            uint globalS = params.sampleOffset + s;
            PcgRng rng = makeRng(px, py, globalS);

            float2 sub = singleCenterRay
                             ? float2(0.5f, 0.5f)
                             : generatePixelSample(params.samplePattern, globalS, gridDimX,
                                                   gridDimY, cpShift, gridShift, pixelHash,
                                                   progressiveCells);
            float sx = float(px) + sub.x;
            float sy = float(py) + sub.y;

            Ray primary;
            if (params.isPerspective != 0u) {
                primary.origin = params.camOrigin.xyz;
                primary.dir =
                    safeNormalize(params.camTopLeft.xyz + sx * params.camStepU.xyz +
                                      sy * params.camStepV.xyz,
                                  params.camForward.xyz);
            } else {
                primary.origin =
                    params.camTopLeft.xyz + sx * params.camStepU.xyz + sy * params.camStepV.xyz;
                primary.dir = params.camForward.xyz;
            }

            if (params.dofActive != 0u) {
                // Independent R4 lens dimensions + camera-relative focal offset so large camera
                // origins (e.g. 1e8) never cancel to NaN (C4-018, C4-030).
                float2 lensU = sampleLens2D(globalS, lensShift);
                float2 disk = sampleConcentricDisk(lensU);
                float cosAngle = max(dot(primary.dir, params.camForward.xyz), 1e-4f);
                float3 focalOffset = primary.dir * (params.focusDistance / cosAngle);
                float3 lensOffset =
                    (disk.x * params.camRight.xyz + disk.y * params.camUp.xyz) * params.aperture;
                primary.origin = primary.origin + lensOffset;
                primary.dir = safeNormalize(focalOffset - lensOffset, primary.dir);
            }

            PrimaryAov sampleAov{float3(0.0f), float3(0.0f)};
            float3 sampleColor = tracePath(objects, lights, bvhNodes, bvhPrims, meshes, textures,
                                           hdri, emissives, caustics, guidingCells, params, primary,
                                           rng, localRays, sampleAov, restirOutBuf,
                                           fullIdx RS_HWRT_ARGS);
            ++localSamples;

            if (restirSpatialMode) {
                bool baseValid = isFiniteVec3(sampleColor);
                float3 safeBase = baseValid ? max(sampleColor, float3(0.0f)) : float3(0.0f);
                float savedIridIor = restirOutBuf[fullIdx].surface.baseRadAndIridIor.w;
                restirOutBuf[fullIdx].surface.baseRadAndIridIor = float4(safeBase, savedIridIor);
                if (baseValid) {
                    restirOutBuf[fullIdx].surface.flags |= kRestirBaseValid;
                }
            } else if (isFiniteVec3(sampleColor)) {
                float3 clampedColor = clamp(sampleColor, float3(0.0f), float3(kMaxSampleRadiance));
                passSum += clampedColor;
                passValid += 1.0f;
                if (params.enableAuxAov != 0u) {
                    // Online Welford update for perceptual luminance variance (C4-022).
                    float lum = 0.2126f * clampedColor.r + 0.7152f * clampedColor.g +
                                0.0722f * clampedColor.b;
                    float y = sqrt(lum / (1.0f + lum));
                    welfordCount += 1.0f;
                    float delta = y - welfordState.x;
                    welfordState.x += delta / welfordCount;
                    float delta2 = y - welfordState.x;
                    welfordState.y += delta * delta2;
                }
            }
            if (params.enableAuxAov != 0u && isFiniteVec3(sampleAov.albedo) &&
                isFiniteVec3(sampleAov.normal)) {
                passAlbedoSum += sampleAov.albedo;
                passNormalSum += sampleAov.normal;
                passAovValid += 1.0f;
            }
        }

        if (restirSpatialMode) {
            if (params.enableAuxAov != 0u) {
                float4 prevAlb =
                    (params.sampleOffset == 0u) ? float4(0.0f) : auxAlbedoAccumBuf[fullIdx];
                float4 prevNrm =
                    (params.sampleOffset == 0u) ? float4(0.0f) : auxNormalAccumBuf[fullIdx];
                auxAlbedoAccumBuf[fullIdx] =
                    float4(prevAlb.rgb + passAlbedoSum, prevAlb.w + passAovValid);
                auxNormalAccumBuf[fullIdx] = float4(prevNrm.rgb + passNormalSum, prevNrm.w);
            }
        } else {
            float3 newSum = prev.rgb + passSum;
            float newCount = prev.w + passValid;
            accumBuf[fullIdx] = float4(newSum, newCount);

            if (params.enableAuxAov != 0u) {
                float4 prevAlb =
                    (params.sampleOffset == 0u) ? float4(0.0f) : auxAlbedoAccumBuf[fullIdx];
                float4 prevNrm =
                    (params.sampleOffset == 0u) ? float4(0.0f) : auxNormalAccumBuf[fullIdx];
                auxAlbedoAccumBuf[fullIdx] =
                    float4(prevAlb.rgb + passAlbedoSum, prevAlb.w + passAovValid);
                // Store exact valid-radiance sample count (`newCount`) in `auxNormalAccumBuf.w` so
                // the host resolves unbiased Welford variance `m2Y / (N * (N - 1))` without reading
                // private `accumBuf` (`auxAlbedoAccumBuf.w` holds valid AOV count for albedo/normal).
                auxNormalAccumBuf[fullIdx] = float4(prevNrm.rgb + passNormalSum, newCount);
                auxMomentBuf[fullIdx] = welfordState;
            }

            float3 avgLinear = (newCount > 0.0f) ? (newSum / newCount) : float3(0.0f);
            uint stripIdx = gid.y * params.width + px;
            linearOutBuf[stripIdx] = packed_float3(avgLinear);
            rgba8OutBuf[stripIdx] = encodeRgba8(avgLinear, params.exposure, params.acesToneMap);
        }
    }

    // Reduce ray & sample counters across the 32-wide Apple Silicon SIMD-group into 64-bit lo/hi
    // atomic counters so huge high-bounce strips can never wrap uint32 (C4-041).
    uint groupRays = simd_sum(localRays);
    uint groupSamples = simd_sum(localSamples);
    if (simdLane == 0u) {
        if (groupRays > 0u) {
            uint oldRays =
                atomic_fetch_add_explicit(&counters->passRaysLo, groupRays, memory_order_relaxed);
            if (oldRays > 0xFFFFFFFFu - groupRays) {
                atomic_fetch_add_explicit(&counters->passRaysHi, 1u, memory_order_relaxed);
            }
        }
        if (groupSamples > 0u) {
            uint oldSamples = atomic_fetch_add_explicit(&counters->passSamplesLo, groupSamples,
                                                        memory_order_relaxed);
            if (oldSamples > 0xFFFFFFFFu - groupSamples) {
                atomic_fetch_add_explicit(&counters->passSamplesHi, 1u, memory_order_relaxed);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Issue #81: ReSTIR DI Spatial Reuse Kernel (Exact Bitterli 2021 Pairwise MIS)
// -----------------------------------------------------------------------------

kernel void restirSpatialReuseKernel(
    const device GpuPtObject* objects [[buffer(0)]],
    const device GpuPtLight* lights [[buffer(1)]],
    const device GpuBvhNode* bvhNodes [[buffer(2)]],
    const device uint* bvhPrims [[buffer(3)]],
    constant GpuPtRenderParams& params [[buffer(4)]],
    const device GpuRestirPixel* restirInBuf [[buffer(5)]],
    device GpuRestirPixel* restirOutBuf [[buffer(6)]],
    device GpuPtCounters* counters [[buffer(7)]],
    const device GpuMeshDesc* meshDescs [[buffer(8)]],
    const device GpuMeshVertex* meshVertices [[buffer(9)]],
    const device uint* meshIndices [[buffer(10)]],
    const device GpuBvhNode* blasNodes [[buffer(11)]],
    const device uint* blasPrims [[buffer(12)]],
    const device GpuTextureDesc* texDescs [[buffer(13)]],
    const device uint* texLdrPixels [[buffer(14)]],
    const device float4* texHdrPixels [[buffer(15)]],
#if defined(RS_METAL_HAS_HW_RT) && RS_METAL_HAS_HW_RT
    instance_acceleration_structure hwTlas [[buffer(16)]],
    const device uint* hwInstanceToObj [[buffer(17)]],
#endif
    uint2 gid [[thread_position_in_grid]],
    uint simdLane [[thread_index_in_simdgroup]]) {

    MeshBuffers meshes{meshDescs, meshVertices, meshIndices, blasNodes, blasPrims};
    TextureBuffers textures{texDescs, texLdrPixels, texHdrPixels};

    uint localRays = 0u;

    if (gid.x < params.width && gid.y < params.stripHeight) {
        uint px = gid.x;
        uint py = params.stripY + gid.y;
        uint fullIdx = py * params.width + px;

        GpuRestirPixel center = restirInBuf[fullIdx];
        if ((center.surface.flags & kRestirSurfValid) == 0u) {
            restirOutBuf[fullIdx] = center;
        } else {
            uint spatialIter = params.restirParams.w;
            PcgRng rng = makeRng(px, py, params.sampleOffset * 7u + 0x51A7u + spatialIter * 1013u);

            float centerDepth = center.surface.posAndDepth.w;
            float3 centerN = center.surface.shadeNAndEtaT.xyz;
            float maxDepthDiff = kRestirDepthThreshold * max(centerDepth, 1e-4f);

            uint validNbrIdx[kRestirSpatialNeighbors];
            uint kValid = 0u;
            uint mNbrSum = 0u;

            for (uint ni = 0u; ni < kRestirSpatialNeighbors; ++ni) {
                float2 disk = sampleConcentricDisk(float2(rngNextFloat(rng), rngNextFloat(rng))) *
                              kRestirSpatialRadiusPx;
                int nx = int(px) + int(rint(disk.x));
                int ny = int(py) + int(rint(disk.y));
                if (nx < 0 || ny < 0 || uint(nx) >= params.width || uint(ny) >= params.height) {
                    continue;
                }
                if (uint(nx) == px && uint(ny) == py) {
                    continue;
                }
                uint nbrIdx = uint(ny) * params.width + uint(nx);

                bool dup = false;
                for (uint prev = 0u; prev < kValid; ++prev) {
                    if (validNbrIdx[prev] == nbrIdx) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    continue;
                }

                const device GpuRestirPixel& nbrRef = restirInBuf[nbrIdx];
                if ((nbrRef.surface.flags & kRestirSurfValid) == 0u) {
                    continue;
                }
                float nbrDepth = nbrRef.surface.posAndDepth.w;
                if (abs(nbrDepth - centerDepth) > maxDepthDiff) {
                    continue;
                }
                float3 nbrN = nbrRef.surface.shadeNAndEtaT.xyz;
                if (dot(centerN, nbrN) < kRestirNormalDotMin) {
                    continue;
                }
                uint nbrM = nbrRef.res.M;
                if (nbrM == 0u) {
                    continue;
                }

                validNbrIdx[kValid++] = nbrIdx;
                mNbrSum += nbrM;
            }

            if (kValid == 0u || mNbrSum == 0u) {
                restirOutBuf[fullIdx] = center;
            } else {
                uint mCenter = center.res.M;
                float mCenterF = float(mCenter);
                float mNbrSumF = float(mNbrSum);
                bool enableSpec = (params.enableReflections != 0u);
                RestirEvalSurface centerSurf = unpackRestirSurface(center.surface, enableSpec);

                bool centerHasSample =
                    (center.res.W > 0.0f && center.res.targetPdf > 1e-20f &&
                     center.res.shadowTrans > 0.0f &&
                     (center.res.sample.kindAndFlags & kRestirFlagValid) != 0u);
                float pHatCAtYc = centerHasSample ? center.res.targetPdf : 0.0f;

                float mCanonical = 0.0f;
                float outWSum = 0.0f;
                GpuRestirSample outSample = makeZeroRestirSample();
                float outTargetPdf = 0.0f;
                float outShadowTrans = 0.0f;

                for (uint i = 0u; i < kValid; ++i) {
                    GpuRestirPixel nbr = restirInBuf[validNbrIdx[i]];
                    float mIF = float(nbr.res.M);
                    float nbrShare = mIF / mNbrSumF;
                    RestirEvalSurface nbrSurf = unpackRestirSurface(nbr.surface, enableSpec);

                    // 1. Canonical pairwise MIS contribution for center's own sample at neighbor i
                    if (centerHasSample) {
                        float3 contribIAtYc = evalRestirContrib(nbrSurf, center.res.sample);
                        float pHatIAtYc = rec709Luminance(contribIAtYc);
                        if (!isFiniteFloat(pHatIAtYc) || pHatIAtYc <= 1e-20f) {
                            pHatIAtYc = 0.0f;
                        } else if (params.enableShadows != 0u) {
                            float visI = evalRestirGeomShadowTrans(
                                nbrSurf.pos, nbrSurf.geomN, center.res.sample, objects, lights,
                                bvhNodes, bvhPrims, meshes, textures, params,
                                localRays RS_HWRT_ARGS);
                            if (visI <= 0.0f) {
                                pHatIAtYc = 0.0f;
                            }
                        }
                        float pairMc = pairwiseMisFrac(mCenterF, pHatCAtYc, mNbrSumF, pHatIAtYc);
                        mCanonical += nbrShare * pairMc;
                    }

                    // 2. Neighbor i's sample evaluated & visibility-validated at center pixel
                    bool nbrHasSample =
                        (nbr.res.W > 0.0f && nbr.res.targetPdf > 1e-20f &&
                         nbr.res.shadowTrans > 0.0f &&
                         (nbr.res.sample.kindAndFlags & kRestirFlagValid) != 0u);
                    if (nbrHasSample) {
                        float3 contribCAtYi = evalRestirContrib(centerSurf, nbr.res.sample);
                        float pHatCAtYi = rec709Luminance(contribCAtYi);
                        if (isFiniteFloat(pHatCAtYi) && pHatCAtYi > 1e-20f) {
                            float visTransC = 1.0f;
                            if (params.enableShadows != 0u) {
                                visTransC = evalRestirGeomShadowTrans(
                                    centerSurf.pos, centerSurf.geomN, nbr.res.sample, objects,
                                    lights, bvhNodes, bvhPrims, meshes, textures, params,
                                    localRays RS_HWRT_ARGS);
                            }
                            if (visTransC > 0.0f && isFiniteFloat(visTransC)) {
                                float pHatIAtYi = nbr.res.targetPdf;
                                float mNbr = nbrShare *
                                             pairwiseMisFrac(mNbrSumF, pHatIAtYi, mCenterF,
                                                             pHatCAtYi);
                                float wI = mNbr * pHatCAtYi * nbr.res.W;
                                if (isFiniteFloat(wI) && wI > 0.0f) {
                                    outWSum += wI;
                                    if (outTargetPdf <= 0.0f || rngNextFloat(rng) * outWSum < wI) {
                                        outSample = nbr.res.sample;
                                        outTargetPdf = pHatCAtYi;
                                        outShadowTrans = visTransC;
                                    }
                                }
                            }
                        }
                    }
                }

                // 3. Stream canonical center sample with accumulated Pairwise MIS weight
                if (centerHasSample && mCanonical > 0.0f) {
                    float wC = mCanonical * pHatCAtYc * center.res.W;
                    if (isFiniteFloat(wC) && wC > 0.0f) {
                        outWSum += wC;
                        if (outTargetPdf <= 0.0f || rngNextFloat(rng) * outWSum < wC) {
                            outSample = center.res.sample;
                            outTargetPdf = pHatCAtYc;
                            outShadowTrans = center.res.shadowTrans;
                        }
                    }
                }

                // 4. Finalize unbiased output reservoir (confidence-capped M, zero bias)
                uint maxM = max(params.restirParams.y, 1u) * kRestirSampleCountCapFactor;
                GpuRestirPixel outPx = center;
                outPx.res.sample = outSample;
                outPx.res.M = min(mCenter + mNbrSum, maxM);
                if (outTargetPdf > 1e-20f && outWSum > 0.0f && isFiniteFloat(outWSum)) {
                    float outW = outWSum / outTargetPdf;
                    if (isFiniteFloat(outW) && outW > 0.0f) {
                        outPx.res.W = outW;
                        outPx.res.targetPdf = outTargetPdf;
                        outPx.res.shadowTrans = outShadowTrans;
                    } else {
                        outPx.res.W = 0.0f;
                        outPx.res.targetPdf = 0.0f;
                        outPx.res.shadowTrans = 0.0f;
                    }
                } else {
                    outPx.res.W = 0.0f;
                    outPx.res.targetPdf = 0.0f;
                    outPx.res.shadowTrans = 0.0f;
                }
                restirOutBuf[fullIdx] = outPx;
            }
        }
    }

    uint groupRays = simd_sum(localRays);
    if (simdLane == 0u && groupRays > 0u) {
        uint oldRays =
            atomic_fetch_add_explicit(&counters->passRaysLo, groupRays, memory_order_relaxed);
        if (oldRays > 0xFFFFFFFFu - groupRays) {
            atomic_fetch_add_explicit(&counters->passRaysHi, 1u, memory_order_relaxed);
        }
    }
}

// -----------------------------------------------------------------------------
// Issue #81: ReSTIR DI Final Shade, Welford Variance Update & Strip Resolve Kernel
// -----------------------------------------------------------------------------

kernel void restirShadeKernel(
    constant GpuPtRenderParams& params [[buffer(0)]],
    const device GpuRestirPixel* restirFinalBuf [[buffer(1)]],
    device float4* accumBuf [[buffer(2)]],
    device packed_float3* linearOutBuf [[buffer(3)]],
    device uchar4* rgba8OutBuf [[buffer(4)]],
    device float4* auxNormalAccumBuf [[buffer(5)]],
    device float2* auxMomentBuf [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {

    if (gid.x >= params.width || gid.y >= params.stripHeight) {
        return;
    }

    uint px = gid.x;
    uint py = params.stripY + gid.y;
    uint fullIdx = py * params.width + px;

    GpuRestirPixel pxData = restirFinalBuf[fullIdx];
    GpuRestirSurface pxSurf = pxData.surface;

    float3 direct = float3(0.0f);
    if ((pxSurf.flags & kRestirSurfValid) != 0u && pxData.res.W > 0.0f &&
        pxData.res.shadowTrans > 0.0f &&
        (pxData.res.sample.kindAndFlags & kRestirFlagValid) != 0u) {
        RestirEvalSurface surf = unpackRestirSurface(pxSurf, params.enableReflections != 0u);
        float3 contrib = evalRestirContrib(surf, pxData.res.sample);
        float volTrans = 1.0f;
        if (params.enableVolumetricFog != 0u) {
            PcgRng rng = makeRng(px, py, params.sampleOffset * 13u + 0x7F4Au);
            volTrans =
                evalRestirVolumeTrans(surf.pos, surf.geomN, pxData.res.sample, params, rng);
        }
        float3 rawDirect = contrib * (pxData.res.W * pxData.res.shadowTrans * volTrans);
        if (isFiniteVec3(rawDirect)) {
            direct = max(rawDirect, float3(0.0f));
        }
    }

    bool baseValid = (pxSurf.flags & kRestirBaseValid) != 0u;
    float3 baseRad = pxSurf.baseRadAndIridIor.rgb;
    float3 directScale = max(pxSurf.directScaleAndIridThick.rgb, float3(0.0f));
    float3 sampleColor = baseRad + directScale * direct;

    float4 prev = (params.sampleOffset == 0u) ? float4(0.0f) : accumBuf[fullIdx];
    float2 welfordState = (params.enableAuxAov != 0u && params.sampleOffset != 0u)
                              ? auxMomentBuf[fullIdx]
                              : float2(0.0f);

    float3 newSum = prev.rgb;
    float newCount = prev.w;
    if (baseValid && isFiniteVec3(sampleColor)) {
        float3 clampedColor = clamp(sampleColor, float3(0.0f), float3(kMaxSampleRadiance));
        newSum += clampedColor;
        newCount += 1.0f;
        if (params.enableAuxAov != 0u) {
            float lum = rec709Luminance(clampedColor);
            float y = sqrt(lum / (1.0f + lum));
            float delta = y - welfordState.x;
            welfordState.x += delta / newCount;
            float delta2 = y - welfordState.x;
            welfordState.y += delta * delta2;
        }
    }

    accumBuf[fullIdx] = float4(newSum, newCount);
    if (params.enableAuxAov != 0u) {
        auxMomentBuf[fullIdx] = welfordState;
        float4 curNrm = auxNormalAccumBuf[fullIdx];
        auxNormalAccumBuf[fullIdx] = float4(curNrm.rgb, newCount);
    }

    float3 avgLinear = (newCount > 0.0f) ? (newSum / newCount) : float3(0.0f);
    uint stripIdx = gid.y * params.width + px;
    linearOutBuf[stripIdx] = packed_float3(avgLinear);
    rgba8OutBuf[stripIdx] = encodeRgba8(avgLinear, params.exposure, params.acesToneMap);
}
