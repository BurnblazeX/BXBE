// --- Rigs: posed characters' faces (render/rigs.h) ---
//
// A quad a face in binding 30, six float4: its corner, its s and t edges (in
// world metres, s right and t down seen from outside) with the pixel at the
// corner, the pixel's steps along s and t, its normal, and the rig's feet. The vertex shader
// makes six vertices a face (no vertex buffer); the fragment finds the texel
// it's in on the face's own grid - square however the cube is turned - takes
// its pixel from the skins (binding 31), cut out under half alpha, and lights
// it at the texel's centre as a model is lit, but for Tier C's box light: read
// at the feet as a sprite's is (its bricks are only near surfaces: up in the
// air there's none), the sun's N.L the face's own. Tier B: the field's sun
// and lights at the texel, its own boxes' shadows (and the other casters')
// on them and its boxes' cover of the sky (rigshadow.slang): an arm shades
// the chest. Tier C's rig takes neither: its light is the feet's.

#include "scale.slang"
#include "lightread.slang"
#include "cardshadow.slang"  // the casters: sprites' cards, rigs' boxes (bindings 4, 5, 23)

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 sun;                     // xyz toward the sun, w its light
  float4 light;                   // x the ambient, y the sky floor, z 1 with the box light on
  float4 debug;                   // x the shading left out
  float4 misc;
};
[[vk::push_constant]] ConstantBuffer<Params> params;

// The faces, then from kRigLightAt each face's texels' light (Tier B: lightMain
// writes it, a texel's at its centre; f4.w 1 when it's there, f5.w where the face's start;
// f4.w 2: a light's cube, drawn unlit).
[[vk::binding(30, 0)]] StructuredBuffer<float4> rigFaces;
[[vk::binding(30, 0)]] RWStructuredBuffer<float4> rigFacesOut;  // the same, for lightMain to write (the vertex stage mayn't see it writable)
static const uint kRigLightAt = 6u * 1024u;  // render/rigs.h kMaxRigFaces faces of six
[[vk::binding(31, 0)]] Texture2DArray<float4> skins;
// Tier B's field (render/field_pass.h), for the sun marched through it (kFieldSun).
[[vk::binding(14, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(15, 0)]] StructuredBuffer<uint> fieldBricks;
#include "fieldcommon.slang"
#include "smokecommon.slang"
#define FIELD_LAMP_SMOKE
#define FIELD_LAMP_CARDS
#include "fieldlamp.slang"
#include "skycommon.slang"
#include "texelkey.slang"
#define GI_READ
#include "gicommon.slang"
#include "mirrorcommon.slang"  // the mirror light (bindings 37, 38: lightMain's only)

static const float kPi = 3.14159265;
static const float kAmbientDiffuse = 0.95;

struct VertexOut {
  float4 position : SV_Position;
  float2 st : TEXCOORD0;
  nointerpolation uint face : TEXCOORD1;
};

[shader("vertex")]
VertexOut vsMain(uint vid : SV_VulkanVertexID) {
  // Counter-clockwise seen from outside: s runs right, t down.
  static const float2 kCorners[6] = {float2(0, 0), float2(0, 1), float2(1, 1), float2(0, 0), float2(1, 1), float2(1, 0)};
  const uint f = vid / 6u;
  const float2 st = kCorners[vid % 6u];
  const float3 p = rigFaces[6u * f].xyz + rigFaces[6u * f + 1u].xyz * st.x + rigFaces[6u * f + 2u].xyz * st.y;
  const float4 w = float4(p, 1.0);
  VertexOut out;
  out.position = float4(dot(params.row0, w), dot(params.row1, w), dot(params.row2, w), dot(params.row3, w));
  out.st = st;
  out.face = f;
  return out;
}

// Tier B: what a face's texel sees round it (the sprite's spriteSky and
// giBounceAround, per texel, over its own hemisphere): kRigSkyRays fixed
// cosine-weighted rays through the field (the same every frame: no shimmer).
// V the share that gets out to the sky (out of the field, or 32 m and above
// the tops); bounce pi times the mean light the rest bring back from GI's
// entries where they hit (giHitEntry). The rig isn't in the field, so a room
// shuts its sky as it does the walls'. Each ray is a cone (kRigSkyCone, about
// its share of the sky; the field's distance softens it, fieldMarch's vis)
// and reads the glass it crosses blurred over its width (gPaneBlur): hard
// rays drew a window's frames and edges onto the rig's faces wherever a room's
// only sky came in by a few of them (the texel cache's rays average theirs).
static const uint kRigSkyRays = 12;
static const float kRigSkyCone = 0.25;  // tan of each ray's half-angle
// Ray i of kRigSkyRays at a point: its share of the sky seen (w; 1 out of the
// field) and the bounce it brings back (xyz, before the gain), unnormalised.
float4 rigSkyRay(float3 at, float3 n, uint i) {
  const float3 o = fieldLocal(at + n * 0.01);
  const int3 tiles = fieldTileCount();
  const int F = kFieldVoxels;
  const float3 D = float3(tiles * F);
  if (any(o < 0.0) || any(o >= D)) return float4(0.0, 0.0, 0.0, 1.0);  // out of the field: open
  const int steps = (tiles.x + tiles.y + tiles.z) * F;
  const float reach = 32.0 / asfloat(fieldTiles[3]);
  const uint tops = kFieldHeader + uint(tiles.x * tiles.y * tiles.z * fieldStride());
  const float3 t = normalize(cross(abs(n.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), n));
  const float3 b = cross(n, t);
  const bool gi = giGain() > 0.0;
  {
    const float u = (float(i) + 0.5) / float(kRigSkyRays);
    const float r = sqrt(u), phi = float(i) * 2.3999632;
    const float3 d = t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(1.0 - u);
    gPaneBlur = kRigSkyCone;
    const FieldHit h = fieldMarch(o, d, reach, steps, tiles, kRigSkyCone);
    gPaneBlur = 0.0;
    if (h.hit) {
      float3 L;
      return float4(gi && giHitEntry(o, d, h, L) ? L : float3(0.0, 0.0, 0.0), 0.0);
    }
    float exit = 1.0e30;
    [unroll] for (int a = 0; a < 3; ++a) {
      if (d[a] != 0.0) exit = min(exit, ((d[a] > 0.0 ? D[a] : 0.0) - o[a]) / d[a]);
    }
    const int3 v = int3(floor(o + d * reach));
    const int3 tile = v / F;
    if (exit <= reach || any(v < 0) || any(v >= tiles * F) || tile.y > int(fieldTiles[tops + uint(tile.z * tiles.x + tile.x)]))
      return float4(0.0, 0.0, 0.0, fieldPassOf(h) * saturate(h.vis));
    return float4(0.0, 0.0, 0.0, 0.0);
  }
}
// The rays' sum as the sky's share and the bounce (after the gain).
float rigSkyOf(float4 sum, out float3 bounce) {
  bounce = sum.xyz * (kPi / float(kRigSkyRays) * giGain());
  return sum.w / float(kRigSkyRays);
}
float rigSkyAt(float3 at, float3 n, out float3 bounce) {
  float4 sum = float4(0.0, 0.0, 0.0, 0.0);
  for (uint i = 0u; i < kRigSkyRays; ++i) sum += rigSkyRay(at, n, i);
  return rigSkyOf(sum, bounce);
}

// The field's sky and GI's bounce, already worked out for this texel (w the
// sky's share, xyz the bounce; lightMain's, a face's four samples blended):
// rigLight takes them, not its own 12 rays. w < 0: none (the fragments' own).
static float4 gRigSky = float4(0.0, 0.0, 0.0, -1.0);

// The light at a face's texel centre at (n its normal, feet the rig's): the
// ambient, the sun and the lights, before the albedo / pi.
float3 rigLight(float3 at, float3 n, float3 feet) {
  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = 1.0;
  lit.lamp = float3(0.0, 0.0, 0.0);
  lit.bounce = float3(0.0, 0.0, 0.0);
  if ((uint(params.light.z) & 1u) != 0 && (uint(params.debug.x) & 4u) == 0) {
    lit = boxLitAt(feet + float3(0.0, 0.01, 0.0), float3(0.0, 1.0, 0.0));
    // The sun half a metre toward it: at the feet the cells hold the rig's own shadow (rigshadow.slang).
    const float2 toSun = length(params.sun.xz) > 1e-3 ? normalize(params.sun.xz) : float2(1.0, 0.0);
    lit.sun = boxLitAt(feet + float3(toSun.x * 0.5, 0.01, toSun.y * 0.5), float3(0.0, 1.0, 0.0)).sun;
  }
  if (kFieldSun && clouds.head.y > 0.5) lit.sky *= smokeSky(at, n);  // Tier B: the smoke over it
  // Tier B: off the face (its own box behind it), the casters' shadows and the boxes' cover of the sky.
  const float3 off = at + n * 2e-3;
  const float cover = kFieldSun && cards[0].z > 0.5 ? rigSkyOcclusion(at, n) : 1.0;
  float3 bounce = float3(0.0, 0.0, 0.0);
  if (kFieldSun && gRigSky.w >= 0.0) lit.sky *= gRigSky.w, bounce = gRigSky.xyz;
  else if (kFieldSun) lit.sky *= rigSkyAt(at, n, bounce);  // Tier B: the field's sky and GI's bounce (Tier C: the box light's)
  const float3 ambient = (skyIrradiance(n) * lerp(params.light.y, 1.0, lit.sky) + bounce + lit.bounce) * (kAmbientDiffuse * cover);
  const float nl = max(dot(n, params.sun.xyz), 0.0);
  float3 sun = skyLight(params.sun.w) * lit.sun * nl;
  if (kFieldSun) {
    // Tier B: the field's sun at the texel.
    sun = float3(0.0, 0.0, 0.0);
    if (nl > 0.0 && params.sun.w > 0.0 && params.sun.y > 0.0)
      sun = fieldSun(at, n, params.sun.xyz) * smokeSun(at, params.sun.xyz) * skyLight(params.sun.w * nl);
    if (any(sun > 0.0) && anyCasters()) sun *= sunCards(off, asfloat(fieldTiles[9]), asfloat(fieldTiles[11]) * asfloat(fieldTiles[3]));
  }
  if (kFieldSun && fieldLampList[0].x > 0.5 && (uint(params.debug.x) & 4u) == 0) lit.lamp = fieldLampsAt(off, n, anyCasters());
  return ambient + sun + lit.lamp;
}

float2 rigFaceSize(float4 f3) { return max(float2(max(abs(f3.x), abs(f3.y)), max(abs(f3.z), abs(f3.w))), float2(1.0, 1.0)); }

// Tier B: each face's texels lit once a frame (a group a face), for the
// fragments to read: a close rig's texel covers many pixels, and each lit it
// again (its lights' cones, the sun's) when they share the texel's centre.
// A face's sky: its 12 wide cones (kRigSkyCone, 32 m) at four points inside
// it (st 0.25 and 0.75), each texel bilinear between them (clamped past
// them). The cones blur it over far more than a face, so a texel's own 12 were
// the same light again (most of the pass: 1.9 ms for the character at 1440p).
groupshared float4 gFaceSky[4];
groupshared float4 gFaceRays[4 * kRigSkyRays];
[shader("compute")]
[numthreads(64, 1, 1)]
void lightMain(uint3 group : SV_GroupID, uint3 lid : SV_GroupThreadID) {
  const uint q = 6u * group.x;
  const float4 f0 = rigFacesOut[q], f1 = rigFacesOut[q + 1u], f2 = rigFacesOut[q + 2u], f3 = rigFacesOut[q + 3u], f4 = rigFacesOut[q + 4u],
               f5 = rigFacesOut[q + 5u];
  if (f4.w < 0.5 || f4.w > 1.5) return;  // not lit here, or a light's
  const uint2 size = uint2(rigFaceSize(f3));
  const uint at = kRigLightAt + uint(f5.w);
  const uint k = group.y * 64u + lid.x;  // a group a face's 64 texels (WorldRigs::recordLight)
  if (group.y * 64u >= size.x * size.y) return;  // the whole group past the face (uniform, before the barrier)
  // A lane a ray (4 points x 12): each a long march, so one lane walking all 12 took 12 marches' time.
  if (kFieldSun && lid.x < 4u * kRigSkyRays) {
    const uint s = lid.x / kRigSkyRays;
    const float2 sst = float2(float(s & 1u), float(s >> 1)) * 0.5 + 0.25;
    gFaceRays[lid.x] = rigSkyRay(f0.xyz + f1.xyz * sst.x + f2.xyz * sst.y, f4.xyz, lid.x % kRigSkyRays);
  }
  GroupMemoryBarrierWithGroupSync();
  if (kFieldSun && lid.x < 4u) {
    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    for (uint i = 0u; i < kRigSkyRays; ++i) sum += gFaceRays[lid.x * kRigSkyRays + i];
    float3 bo;
    const float seen = rigSkyOf(sum, bo);
    gFaceSky[lid.x] = float4(bo, seen);
  }
  GroupMemoryBarrierWithGroupSync();
  if (k < size.x * size.y) {
    const float2 st = (float2(float(k % size.x), float(k / size.x)) + 0.5) / float2(size);
    const float3 p = f0.xyz + f1.xyz * st.x + f2.xyz * st.y;
    if (kFieldSun) {
      const float2 w = saturate((st - 0.25) / 0.5);
      gRigSky = lerp(lerp(gFaceSky[0], gFaceSky[1], w.x), lerp(gFaceSky[2], gFaceSky[3], w.x), w.y);
    }
    float3 light = rigLight(p, f4.xyz, f5.xyz);
    // Tier B: the glare the mirrors throw (render/mirrors.h), off the face as its sun is.
    if (kFieldSun) light += mirrorLightAt(p + f4.xyz * 2e-3, f4.xyz, f4.xyz, anyCasters(), params.sun.xyz, params.sun.w);
    rigFacesOut[at + k] = float4(light, 0.0);
  }
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const uint q = 6u * in.face;
  const float4 f0 = rigFaces[q], f1 = rigFaces[q + 1u], f2 = rigFaces[q + 2u], f3 = rigFaces[q + 3u], f4 = rigFaces[q + 4u],
               f5 = rigFaces[q + 5u];
  // The texel's centre on the face's own grid: its pixels along s and t.
  const float2 size = rigFaceSize(f3);
  const float2 tx = min(floor(saturate(in.st) * size), size - 1.0);
  const float2 st = (tx + 0.5) / size;
  const float2 pixel = float2(f1.w, f2.w) + f3.xy * st.x + f3.zw * st.y;
  const float4 albedo = skins.Load(int4(int2(floor(pixel)), int(f0.w), 0));
  if (albedo.a < 0.5) discard;
  if (f4.w > 1.5) return float4(albedo.rgb, 1.0);  // a light's cube: unlit (model.slang's)
  const float3 at = f0.xyz + f1.xyz * st.x + f2.xyz * st.y;
  const float3 light = f4.w > 0.5 ? rigFaces[kRigLightAt + uint(f5.w) + uint(tx.y) * uint(size.x) + uint(tx.x)].rgb
                                  : rigLight(at, f4.xyz, f5.xyz);
  return float4(skyAerial(albedo.rgb * light / kPi, at), 1.0);
}

// BXSS's word beside the colour (bxss.slang): which face the pixel shows, and the alpha that says it's still it.
struct CodeOut {
  float4 colour : SV_Target0;
  uint code : SV_Target1;
};
[shader("fragment")]
CodeOut fsCode(VertexOut in) {
  CodeOut o;
  o.colour = float4(fsMain(in).rgb, 2.0);
  o.code = 0x50000000u | in.face;
  return o;
}
