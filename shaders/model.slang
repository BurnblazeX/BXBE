// --- Placed models (world/model.h): their faces, drawn in Tier C ---
//
// Every placed face is a quad in a buffer (render/terrain.h), four int4: its
// cube's box in world texels and its direction; its pixel map (pixel = o + d x
// the texel's coordinate along an axis, as world/model.h AxisMap) and where
// its model's texture is in the atlas; its frames. The vertex shader makes
// the quad's corners (no vertex buffer), wound outward. The fragment takes
// the pixel of the texel it's in - one pixel per texel - cut out under half
// alpha, and lights it as the terrain is lit (terrain.slang), sprites'
// shadows too, without the voxel AO; a lightSource cube is drawn unlit. The
// models shade each other and themselves through the box light's model cells.

#include "scale.slang"
#include "lightread.slang"
#include "interiorcommon.slang"

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 sun;                     // xyz toward the sun, w its light
  float4 light;                   // x the ambient, y the sky floor, z 1 with the box light on, w outside's dark
  float4 debug;                   // x the shading left out, yzw the lift mask's origin
  float4 misc;                    // x seconds (animated textures); y the picture's width, z where the texel table's data start
};
[[vk::push_constant]] ConstantBuffer<Params> params;

// Per quad: (box min xyz, dir | unlit << 3 | frame ms << 4), (box max xyz, frames | frame height << 8 | wrap << 24),
// (u axis, u o, u d, v axis), (v o, v d, atlas x, atlas y).
[[vk::binding(11, 0)]] StructuredBuffer<int4> quads;
[[vk::binding(12, 0)]] Texture2DArray<float4> atlas;

static const float kPi = 3.14159265;
static const float kAmbientDiffuse = 0.95;

#include "cardshadow.slang"
// Tier B's field (render/field_pass.h), for the sun marched through it (kFieldSun).
[[vk::binding(14, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(15, 0)]] StructuredBuffer<uint> fieldBricks;
#include "fieldcommon.slang"
#include "texelcache.slang"
#define GI_READ
#include "gicommon.slang"
#include "smokecommon.slang"
#define FIELD_LAMP_CARDS
#define FIELD_LAMP_SMOKE
#include "fieldlamp.slang"
#include "skycommon.slang"

struct VertexOut {
  float4 position : SV_Position;
  float3 world : TEXCOORD0;
  nointerpolation int4 q0 : TEXCOORD1;
  nointerpolation int4 q1 : TEXCOORD2;
  nointerpolation int4 q2 : TEXCOORD3;
  nointerpolation int4 q3 : TEXCOORD4;
};

float3 normalOf(int dir) {
  const float s = (dir & 1) != 0 ? -1.0 : 1.0;
  const int axis = dir >> 1;
  return axis == 0 ? float3(s, 0, 0) : (axis == 1 ? float3(0, s, 0) : float3(0, 0, s));
}

[shader("vertex")]
VertexOut vsMain(uint vid : SV_VulkanVertexID) {
  const uint q = vid / 6u, k = vid % 6u;
  VertexOut out;
  out.q0 = quads[4 * q];
  out.q1 = quads[4 * q + 1];
  out.q2 = quads[4 * q + 2];
  out.q3 = quads[4 * q + 3];
  const int dir = out.q0.w & 7;
  const int axis = dir >> 1, t1 = (axis + 1) % 3, t2 = (axis + 2) % 3;
  // Two triangles over (s, t) along t1 and t2: counter-clockwise seen from
  // +axis (t1 x t2 = axis), so a face looking down the axis swaps them.
  static const float2 kCorners[6] = {float2(0, 0), float2(1, 0), float2(1, 1), float2(0, 0), float2(1, 1), float2(0, 1)};
  float2 st = kCorners[k];
  if ((dir & 1) != 0) st = st.yx;
  const float3 lo = float3(out.q0.xyz), hi = float3(out.q1.xyz);
  float3 p;
  p[axis] = (dir & 1) != 0 ? lo[axis] : hi[axis];
  p[t1] = lerp(lo[t1], hi[t1], st.x);
  p[t2] = lerp(lo[t2], hi[t2], st.y);
  const float4 w = float4(p * kTexelMetres, 1.0);
  out.position = float4(dot(params.row0, w), dot(params.row1, w), dot(params.row2, w), dot(params.row3, w));
  // Profiling (terrain_skip 256): no tiled faces (a tree's wood).
  if ((uint(params.debug.x) & 256u) != 0 && ((out.q1.w >> 24) & 255) != 0) out.position = float4(0.0, 0.0, 0.0, 0.0);
  out.world = w.xyz;
  return out;
}

// The centre of the texel at p on a face with normal n (terrain.slang texelCentre).
float3 texelCentre(float3 p, float3 n) {
  const float3 a = step(0.99, abs(n));
  const float3 across = (floor((p - n * (kTexelMetres * 0.01)) / kTexelMetres) + 0.5) * kTexelMetres;
  const float3 onPlane = round(p / kTexelMetres) * kTexelMetres;
  return lerp(across, onPlane, a);
}

// The face lit, its texel's alpha in a. Faces with translucent texels are
// drawn by fsBlend (alpha blended, farthest first), the rest by fsMain
// (a texel under half alpha discarded).
// The face's art at this texel (animated frames, tiling).
float4 modelAlbedo(VertexOut in) {
  const float3 n = normalOf(in.q0.w & 7);
  const int3 m = int3(floor(in.world / kTexelMetres - n * 0.01));
  int2 px = int2(in.q2.y + in.q2.z * m[in.q2.x], in.q3.x + in.q3.y * m[in.q2.w]);
  // A tiling texture (a tree's bark): the pixel taken round the tile.
  const int wrap = (in.q1.w >> 24) & 255;
  if (wrap > 0) px = ((px % wrap) + wrap) % wrap;
  const int frames = in.q1.w & 255, frameH = (in.q1.w >> 8) & 0xFFFF, frameMs = in.q0.w >> 4;
  if (frames > 1 && frameMs > 0) px.y += (int(params.misc.x * 1000.0 / float(frameMs)) % frames) * frameH;
  return atlas.Load(int4(in.q3.zw + px, 0, 0));
}

float4 shadeModel(VertexOut in) {
  const int dir = in.q0.w & 7;
  const float3 n = normalOf(dir);
  const float4 albedo = modelAlbedo(in);
  if (albedo.a < 1.0 / 255.0) discard;
  // The texel cache keeps the light without the view's parts (texelcache.slang): the read darkens it.
  const float outside = gDeferSun ? 1.0 : outsideShade(in.world, params.debug.yzw, params.light.w);
  if (((in.q0.w >> 3) & 1) != 0) return float4(albedo.rgb * outside, albedo.a);  // a light: unlit

  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = 1.0;
  lit.lamp = float3(0.0, 0.0, 0.0);
  if ((uint(params.light.z) & 1u) != 0 && (uint(params.debug.x) & 4u) == 0) lit = boxLitAt(texelCentre(in.world, n), n);
  const float3 at = texelCentre(in.world, n);
  if (kFieldSun && !gDeferSun && clouds.head.y > 0.5) lit.sky *= smokeSky(at, n);  // uncached Tier B: the smoke over it
  const float contact = cards[0].x > 0.5 ? spriteContact(at) : 1.0;  // a sprite beside or on it
  float3 ambient = skyIrradiance(n) * (kAmbientDiffuse * lerp(params.light.y, 1.0, lit.sky));
  // GI's bounce for a texel the cache has no slot for (misc.w its gain, 0 with no GI; terrain.slang has the same).
  float3 gE;
  float gAO;
  if (kFieldSun && !gDeferSun && params.misc.w > 0.0 && giBounceAt(at, n, gE, gAO)) ambient += gE * (kAmbientDiffuse * params.misc.w);
  float3 sun = skyLight(params.sun.w) * lit.sun * max(dot(n, params.sun.xyz), 0.0);
  if (kFieldSun) {
    // Tier B: the field's sun at the texel (terrain.slang has the same).
    const float nl = max(dot(n, params.sun.xyz), 0.0);
    sun = float3(0.0, 0.0, 0.0);
    if (nl > 0.0 && params.sun.w > 0.0 && params.sun.y > 0.0) {
      float3 v = gDeferSun ? float3(1.0, 1.0, 1.0) : fieldSun(at, n, params.sun.xyz) * smokeSun(at, params.sun.xyz);  // deferred: texelsun.slang
      if (any(v > 0.0) && cards[0].x > 0.5 && (uint(params.debug.x) & 1u) == 0) v *= sunCards(at, asfloat(fieldTiles[9]), asfloat(fieldTiles[11]) * asfloat(fieldTiles[3]));
      sun = v * skyLight(params.sun.w * nl);
    }
  }
  if (any(lit.lamp > 0.0) && cards[0].x > 0.5 && (uint(params.debug.x) & 1u) == 0) lit.lamp *= lampCards(at, n);
  if (kFieldSun && fieldLampList[0].x > 0.5 && (uint(params.debug.x) & 4u) == 0) {
    // Tier B (fieldlamp.slang); the texel cache's after (texellamp.slang).
    const bool lampCards = cards[0].x > 0.5 && (uint(params.debug.x) & 1u) == 0;
    if (gDeferSun) {
      gLampPart = albedo.rgb * contact / kPi * outside;
      gLampCards = lampCards;
    } else {
      lit.lamp = fieldLampsAt(at, n, lampCards);
    }
  }
  if (gDeferSun && kFieldSun) {
    gSunPart = albedo.rgb * sun * contact / kPi * outside;
    gSkyPart = albedo.rgb * kAmbientDiffuse * contact / kPi * outside;
    sun = float3(0.0, 0.0, 0.0);
    ambient = float3(0.0, 0.0, 0.0);
  }
  return float4(albedo.rgb * (ambient + sun + lit.lamp) * contact / kPi * outside, albedo.a);
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const float4 c = shadeModel(in);
  if (c.a < 0.5) discard;
  return float4(skyAerial(c.rgb, in.world), 1.0);
}

[shader("fragment")]
float4 fsBlend(VertexOut in) : SV_Target {
  const float4 c = shadeModel(in);
  return float4(skyAerial(c.rgb, in.world), c.a);
}

// --- The texel cache (Tier B, texelcache.slang: the visible-texel table) ---
uint2 modelKey(VertexOut in, out float3 c) {
  const float3 n = normalOf(in.q0.w & 7);
  c = texelCentre(in.world, n);
  return texelKey(c, faceCode(n) + 8u);
}

[shader("fragment")]
KeyOut fsKey(VertexOut in) {
  float3 c;
  KeyOut o;
  o.key = modelKey(in, c);
  if (modelAlbedo(in).a < 0.5) discard;
  return o;
}

[shader("fragment")]
void fsShade(VertexOut in) {
  float3 c;
  const uint2 key = modelKey(in, c);
  uint slot;
  if (!texelClaimed(in.position.xy, uint(params.misc.y), key, slot)) return;
  VertexOut v = in;
  v.world = c;
  gDeferSun = true;
  const float3 base = shadeModel(v).rgb;
  const float3 n = normalOf(in.q0.w & 7);
  float3 at, as;
  skyAerialParts(c, at, as);  // the view's parts: the read puts them on the texel's light
  const float outside = outsideShade(c, params.debug.yzw, params.light.w);
  texelStore(slot, base, gSunPart, gSkyPart, gLampPart, gLampCards, c, n, faceCode(n) + 8u, at * outside, as);
}

// The sun map (terrain.slang fsSunMap): the model's solid faces, through vsMain
// with the sun's rows.
[shader("fragment")]
float fsSunMap(VertexOut in) : SV_Target {
  return dot(in.world, params.sun.xyz) - params.sun.w;
}
