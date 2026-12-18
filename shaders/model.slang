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
// Tier B's PBR (pbr.slang): the atlas's _n (layer 0) and _s (layer 1), packed alike.
[[vk::binding(29, 0)]] Texture2DArray<float4> atlasMaps;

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
#define FIELD_LAMP_PBR
#include "fieldlamp.slang"
#include "skycommon.slang"

struct VertexOut {
  float4 position : SV_Position;
  float3 world : TEXCOORD0;
  nointerpolation int4 q0 : TEXCOORD1;
  nointerpolation int4 q1 : TEXCOORD2;
  nointerpolation int4 q2 : TEXCOORD3;
  nointerpolation int4 q3 : TEXCOORD4;
  nointerpolation uint quad : TEXCOORD5;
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
  out.quad = q;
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
// The face's pixel in the atlas at this texel (animated frames, tiling).
int2 modelPixel(VertexOut in) {
  const float3 n = normalOf(in.q0.w & 7);
  const int3 m = int3(floor(in.world / kTexelMetres - n * 0.01));
  int2 px = int2(in.q2.y + in.q2.z * m[in.q2.x], in.q3.x + in.q3.y * m[in.q2.w]);
  // A tiling texture (a tree's bark): the pixel taken round the tile.
  const int wrap = (in.q1.w >> 24) & 255;
  if (wrap > 0) px = ((px % wrap) + wrap) % wrap;
  const int frames = in.q1.w & 255, frameH = (in.q1.w >> 8) & 0xFFFF, frameMs = in.q0.w >> 4;
  if (frames > 1 && frameMs > 0) px.y += (int(params.misc.x * 1000.0 / float(frameMs)) % frames) * frameH;
  return in.q3.zw + px;
}
float4 modelAlbedo(VertexOut in) { return atlas.Load(int4(modelPixel(in), 0, 0)); }

// Tier B's PBR on (terrain.slang pbrOn: light.z's bit 4; terrain_skip 8192) and its debug view.
bool pbrOn() { return kFieldSun && (uint(params.light.z) & 4u) != 0 && (uint(params.debug.x) & 8192u) == 0; }
uint pbrView() { return (uint(params.light.z) >> 3) & 3u; }
float3 pbrViewColour(Pbr p, float3 spec) {
  const uint v = pbrView();
  if (v == 1u) return (p.n * 0.5 + 0.5) * 0.3;
  if (v == 2u) return float3(dot(p.f0, float3(0.2126, 0.7152, 0.0722)), pbrAlpha(p), p.metal ? 1.0 : 0.0) * 0.3;
  return spec;
}

float4 shadeModel(VertexOut in) {
  const int dir = in.q0.w & 7;
  const float3 n = normalOf(dir);
  const int2 pixel = modelPixel(in);
  float4 albedo = atlas.Load(int4(pixel, 0, 0));
  if (albedo.a < 1.0 / 255.0) discard;
  // The texel cache keeps the light without the view's parts (texelcache.slang): the read darkens it.
  const float outside = gDeferSun ? 1.0 : outsideShade(in.world, params.debug.yzw, params.light.w);
  if (((in.q0.w >> 3) & 1) != 0) return float4(albedo.rgb * outside, albedo.a);  // a light: unlit

  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = 1.0;
  lit.lamp = float3(0.0, 0.0, 0.0);
  lit.bounce = float3(0.0, 0.0, 0.0);
  if ((uint(params.light.z) & 1u) != 0 && (uint(params.debug.x) & 4u) == 0) lit = boxLitAt(texelCentre(in.world, n), n, true, true, (uint(params.debug.x) & (1u | 16u)) == 0);
  const float3 at = texelCentre(in.world, n);
  // PBR (pbr.slang): the face's frame is its pixel map's (the atlas's columns
  // run along the u axis by the sign of its step, its rows along v), so a turned or mirrored face's bumps turn with it.
  Pbr pb = pbrOff(n);
  if (pbrOn()) {
    float3 T = float3(0.0, 0.0, 0.0), B = float3(0.0, 0.0, 0.0);
    T[in.q2.x] = in.q2.z >= 0 ? 1.0 : -1.0;
    B[in.q2.w] = in.q3.y >= 0 ? -1.0 : 1.0;
    pb = pbrAt(n, T, B, atlasMaps.Load(int4(pixel, 0, 0)), atlasMaps.Load(int4(pixel, 1, 0)), albedo.rgb,
               normalize(sky.camera.xyz - at));
    albedo.rgb *= pb.kd;
  }
  if (kFieldSun && !gDeferSun && clouds.head.y > 0.5) lit.sky *= smokeSky(at, n);  // uncached Tier B: the smoke over it
  const float contact = cards[0].x > 0.5 ? spriteContact(at) : 1.0;  // a sprite beside or on it
  const float rigSky = cards[0].z > 0.5 && (uint(params.debug.x) & 1u) == 0 ? rigSkyOcclusion(at, n) : 1.0;  // a rig's boxes over it
  float3 ambient = skyIrradiance(pb.n) * (pb.ao * rigSky * kAmbientDiffuse * lerp(params.light.y, 1.0, lit.sky));
  ambient += lit.bounce * (pb.ao * rigSky * kAmbientDiffuse);  // Tier C's (floodread.slang)
  // GI's bounce for a texel the cache has no slot for (misc.w its gain, 0 with no GI; terrain.slang has the same).
  float3 gE;
  float gAO;
  if (kFieldSun && !gDeferSun && params.misc.w > 0.0 && giBounceAt(at, n, pb.n, gE, gAO)) ambient += gE * (pb.ao * kAmbientDiffuse * params.misc.w);
  // PBR's specular (terrain.slang has the same): the reflection's ambient part, uncached; the highlights.
  float3 spec = float3(0.0, 0.0, 0.0);
  if (pb.on && !gDeferSun) {
    float3 env = skyIrradiance(pbrReflect(pb, n)) * lerp(params.light.y, 1.0, lit.sky);
    if (params.misc.w > 0.0 && giBounceAt(at, n, n, gE, gAO)) env += gE * params.misc.w;
    spec = pb.F * env / kPi;
  }
  float3 sun = skyLight(params.sun.w) * lit.sun * max(dot(n, params.sun.xyz), 0.0);
  if (kFieldSun) {
    // Tier B: the field's sun at the texel (terrain.slang has the same).
    const float nl = max(dot(n, params.sun.xyz), 0.0);
    sun = float3(0.0, 0.0, 0.0);
    if (nl > 0.0 && params.sun.w > 0.0 && params.sun.y > 0.0) {
      float3 v = gDeferSun ? float3(1.0, 1.0, 1.0) : fieldSun(at, n, params.sun.xyz) * smokeSun(at, params.sun.xyz);  // deferred: texelsun.slang
      if (any(v > 0.0) && anyCasters() && (uint(params.debug.x) & 1u) == 0) v *= sunCards(at, asfloat(fieldTiles[9]), asfloat(fieldTiles[11]) * asfloat(fieldTiles[3]));
      sun = v * skyLight(params.sun.w * (pb.on ? max(dot(pb.n, params.sun.xyz), 0.0) : nl));
      if (pb.on) {
        const float3 hl = skyLight(params.sun.w) * pbrSpec(pb, params.sun.xyz, sky.sunDir.w);
        if (gDeferSun) gSunSpec = hl * contact;
        else spec += hl * v;
      }
    }
  }
  if (kFieldSun && (gDeferSun || fieldLampList[0].x > 0.5) && (uint(params.debug.x) & 4u) == 0) {
    // Tier B (fieldlamp.slang); the texel cache's after (texellamp.slang).
    const bool lampCards = anyCasters() && (uint(params.debug.x) & 1u) == 0;
    if (gDeferSun) {
      gLampPart = albedo.rgb * contact / kPi * outside;
      gLampCards = lampCards;
    } else {
      gLampPbr = pb;
      gLampDisc = false;  // drawn every frame, not kept: the centre ray's glass and leaves (fieldlamp.slang)
      lit.lamp = fieldLampsAt(at, n, lampCards);
      spec += gLampSpec;
      gLampPbr = pbrOff(n);
    }
  }
  if (gDeferSun && kFieldSun) {
    gSunPart = albedo.rgb * sun * contact / kPi * outside;
    gSkyPart = albedo.rgb * (pb.ao * rigSky * kAmbientDiffuse) * contact / kPi * outside;
    gPbr = pb;
    sun = float3(0.0, 0.0, 0.0);
    ambient = float3(0.0, 0.0, 0.0);
  }
  if (pb.on && pbrView() != 0u && !gDeferSun) return float4(pbrViewColour(pb, spec * contact * outside), albedo.a);
  return float4((albedo.rgb * (ambient + sun + lit.lamp) * contact / kPi + spec * contact) * outside, albedo.a);
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const float4 c = shadeModel(in);
  if (c.a < 0.5) discard;
  return float4(skyAerial(c.rgb, in.world), 1.0);
}

// BXSS's word beside the colour (bxss.slang): which quad the pixel shows, and the alpha that says it's still it.
struct CodeOut {
  float4 colour : SV_Target0;
  uint code : SV_Target1;
};
[shader("fragment")]
CodeOut fsCode(VertexOut in) {
  CodeOut o;
  o.colour = float4(fsMain(in).rgb, 2.0);
  o.code = 0x40000000u | in.quad;
  return o;
}

[shader("fragment")]
float4 fsBlend(VertexOut in) : SV_Target {
  const float4 c = shadeModel(in);
  return float4(skyAerial(c.rgb, in.world), c.a);
}

// ... a light's alone (a torch's flames: unlit, shadeModel's way out), without the rest of the shader.
[shader("fragment")]
float4 fsBlendFlame(VertexOut in) : SV_Target {
  const float4 albedo = modelAlbedo(in);
  if (albedo.a < 1.0 / 255.0) discard;
  return float4(skyAerial(albedo.rgb * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), albedo.a);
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

// ... with BXSS's word (fsCode's).
struct KeyCodeOut {
  uint2 key : SV_Target0;
  uint code : SV_Target1;
};
[shader("fragment")]
KeyCodeOut fsKeyCode(VertexOut in) {
  KeyCodeOut o;
  o.key = fsKey(in).key;
  o.code = 0x40000000u | in.quad;
  return o;
}

[shader("fragment")]
[earlydepthstencil]
PixelOut fsShade(VertexOut in) {
  float3 c;
  const uint2 key = modelKey(in, c);
  if (modelAlbedo(in).a < 0.5) discard;
  PixelOut o;
  o.far = uint4(rgbBits(float3(1.0, 1.0, 1.0)), 0u, 0u, 0u);  // models' art isn't filtered far off (yet)
  uint slot;
  if (!texelClaimed(in.position.xy, uint(params.misc.y), key, slot) || texelFresh(slot)) return o;
  VertexOut v = in;
  v.world = c;
  gDeferSun = true;
  const float3 base = shadeModel(v).rgb;
  const float3 n = normalOf(in.q0.w & 7);
  float3 at, as;
  skyAerialParts(c, at, as);  // the view's parts: the read puts them on the texel's light
  const float outside = outsideShade(c, params.debug.yzw, params.light.w);
  texelStore(slot, base, gSunPart, gSkyPart, gLampPart, c, n, faceCode(n) + 8u, at * outside, as, gPbr, gSunSpec);
  return o;
}

// The sun map (terrain.slang fsSunMap): the model's solid faces, through vsMain
// with the sun's rows.
[shader("fragment")]
float fsSunMap(VertexOut in) : SV_Target {
  return dot(in.world, params.sun.xyz) - params.sun.w;
}
