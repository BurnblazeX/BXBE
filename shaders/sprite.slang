// --- Sprites: a character's frame on a card (render/sprites.h) ---
//
// One card a sprite, six vertices made here (no vertex buffer). It turns to
// face the camera's heading and leans back toward its pitch, up to 22.5
// degrees (WebBXB's MAX_CHARACTER_TILT: upright looked squashed under the
// steep camera, a full tilt swung the top into the blocks behind). The frame
// is 32 x 32 pixels, two metres at 16 a metre, with the feet pixel row at the
// sprite's feet and the frame's middle column over them. Pixels under half
// alpha are discarded; the rest are lit as the terrain is, by the box light
// read where the sprite stands - its sun, sky and lights - with the sun on the card
// wrapped (0.5 + 0.5 N.L) so a sprite with the sun behind it isn't black.

#include "lightread.slang"

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 sun;                     // xyz toward the sun, w its light
  float4 light;                   // x the ambient's light, y the sky floor, z 1 with the box light on
  float4 card;                    // xyz the feet, w the camera's heading
  float4 frame;                   // x layer, y column, z row, w the feet's pixel row from the frame's top
};
[[vk::push_constant]] ConstantBuffer<Params> params;

// The sheets: one layer an animation, rows top-down as the PNGs have them.
[[vk::binding(4, 0)]] Texture2DArray<float4> sheets;
// Tier B's field (render/field_pass.h): the sun marched from each of the sprite's pixels (kFieldSun).
[[vk::binding(14, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(15, 0)]] StructuredBuffer<uint> fieldBricks;
#include "fieldcommon.slang"
#include "smokecommon.slang"
#define FIELD_LAMP_SMOKE
#include "fieldlamp.slang"
#include "skycommon.slang"
#include "texelkey.slang"
#define GI_READ
#include "gicommon.slang"

static const float kPi = 3.14159265;
static const float kFrame = 32.0;           // pixels a side
// kPixelsPerMetre: scale.slang
static const float kLean = 0.39269908;      // 22.5 degrees
static const float kAmbientDiffuse = 0.95;

struct VertexOut {
  float4 position : SV_Position;
  float2 uv : TEXCOORD0;  // across the frame, 0..1, v up
  nointerpolation float sky : TEXCOORD1;  // how much of the sky the sprite sees (Tier B: spriteSky)
  nointerpolation float3 bounce : TEXCOORD2;  // Tier B's GI: the bounce on its rounded body, gained
};

// Tier B's GI: the bounce the sprite takes, from its middle, kSpriteBounceRays
// rays all round reading the entries of the faces they hit (gicommon.slang
// giBounceAround), as its sky: the same every vertex and frame.
static const uint kSpriteBounceRays = 32;
static const float kSpriteBounceReach = 16.0;  // metres

// Tier B: the sky a sprite sees, as the texel cache's sky rays (texelsun.slang
// skyMain) but a whole sprite at once: kSpriteSkyRays fixed directions over
// the hemisphere (a golden-angle spiral, evenly spread) from its middle,
// marched through the field; those that leave it, or end their reach above
// their column's top, see the sky. The same in every vertex, every frame:
// it doesn't shimmer.
static const uint kSpriteSkyRays = 16;
float spriteSky(float3 feet) {
  const float3 o = fieldLocal(feet + float3(0.0, 0.75, 0.0));
  const float voxel = asfloat(fieldTiles[3]);
  const int3 tiles = fieldTileCount();
  const int F = kFieldVoxels;
  const float3 D = float3(tiles * F);
  const int steps = (tiles.x + tiles.y + tiles.z) * F;
  const float reach = 32.0 / voxel;
  const uint tops = kFieldHeader + uint(tiles.x * tiles.y * tiles.z * fieldStride());
  float seen = 0.0;
  for (uint i = 0u; i < kSpriteSkyRays; ++i) {
    const float z = 1.0 - (float(i) + 0.5) / float(kSpriteSkyRays);  // up, evenly in solid angle
    const float r = sqrt(max(1.0 - z * z, 0.0)), phi = float(i) * 2.3999632;
    const float3 d = float3(r * cos(phi), z, r * sin(phi));
    const FieldHit h = fieldMarch(o, d, reach, steps, tiles, 0.0);
    if (h.hit) continue;
    float exit = 1.0e30;
    [unroll] for (int a = 0; a < 3; ++a) {
      if (d[a] != 0.0) exit = min(exit, ((d[a] > 0.0 ? D[a] : 0.0) - o[a]) / d[a]);
    }
    if (exit <= reach) {
      seen += fieldPassOf(h);
      continue;
    }
    const int3 v = int3(floor(o + d * reach));
    const int3 tile = v / F;
    if (any(v < 0) || any(v >= tiles * F) || tile.y > int(fieldTiles[tops + uint(tile.z * tiles.x + tile.x)])) seen += fieldPassOf(h);
  }
  return seen / float(kSpriteSkyRays);
}

[shader("vertex")]
VertexOut vsMain(uint vertex : SV_VulkanVertexID) {
  static const float2 kCorners[6] = {float2(0, 0), float2(1, 0), float2(1, 1), float2(0, 0), float2(1, 1), float2(0, 1)};
  const float2 uv = kCorners[vertex];
  const float h = params.card.w;
  // The camera's right, and away from it along the ground (movement.h's screen basis).
  const float3 right = float3(cos(h), 0.0, -sin(h));
  const float3 away = float3(-sin(h), 0.0, -cos(h));
  const float3 up = float3(0.0, cos(kLean), 0.0) + away * sin(kLean);
  const float size = kFrame / kPixelsPerMetre;
  const float below = (kFrame - params.frame.w) / kPixelsPerMetre;  // the frame under the feet
  const float3 p = params.card.xyz + right * ((uv.x - 0.5) * size) + up * (uv.y * size - below);
  VertexOut out;
  const float4 q = float4(p, 1.0);
  out.position = float4(dot(params.row0, q), dot(params.row1, q), dot(params.row2, q), dot(params.row3, q));
  out.uv = uv;
  out.sky = 1.0;
  if (kFieldSun && (uint(params.light.z) & 4u) != 0u) out.sky = spriteSky(params.card.xyz);
  out.bounce = float3(0.0, 0.0, 0.0);
  if (kFieldSun && giGain() > 0.0)
    out.bounce = giBounceAround(params.card.xyz + float3(0.0, 0.75, 0.0), kSpriteBounceRays, kSpriteBounceReach) * giGain();
  // Tier B: the smoke over it (Tier C's box light walks have it).
  if (kFieldSun && clouds.head.y > 0.5) out.sky *= smokeSky(params.card.xyz + float3(0.0, 0.5, 0.0));
  return out;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const int2 pixel = int2(floor(float2(in.uv.x, 1.0 - in.uv.y) * kFrame - 1e-4));
  const int2 at = int2(int(params.frame.y), int(params.frame.z)) * int(kFrame) + clamp(pixel, 0, int(kFrame) - 1);
  const float4 albedo = sheets.Load(int4(at, int(params.frame.x), 0));
  if (albedo.a < 0.5) discard;
  const float h = params.card.w;
  const float3 toward = float3(sin(h), 0.0, cos(h));  // the card's face, toward the camera
  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = in.sky;  // Tier B's (spriteSky, through the smoke); 1 else
  lit.lamp = float3(0.0, 0.0, 0.0);
  lit.bounce = float3(0.0, 0.0, 0.0);
  if ((uint(params.light.z) & 1u) != 0) lit = boxLitAt(params.card.xyz + float3(0.0, 0.01, 0.0), float3(0.0, 1.0, 0.0));
  // A rounded body: the mean of the ambient over its normals.
  const float3 ambient = skyIrradianceMean() * (kAmbientDiffuse * lerp(params.light.y, 1.0, lit.sky)) + (in.bounce + lit.bounce) * kAmbientDiffuse;
  if (kFieldSun && params.sun.w > 0.0 && params.sun.y > 0.0) {
    // The pixel's centre on the card (vsMain's mapping), a voxel toward the
    // sun: the field's shadow there, in whole sprite pixels.
    const float hh = params.card.w;
    const float3 right = float3(cos(hh), 0.0, -sin(hh)), away = float3(-sin(hh), 0.0, -cos(hh));
    const float3 up = float3(0.0, cos(kLean), 0.0) + away * sin(kLean);
    const float size = kFrame / kPixelsPerMetre, below = (kFrame - params.frame.w) / kPixelsPerMetre;
    const float2 c = float2((float(pixel.x) + 0.5) / kFrame, 1.0 - (float(pixel.y) + 0.5) / kFrame);
    const float3 p = params.card.xyz + right * ((c.x - 0.5) * size) + up * (c.y * size - below);
    lit.sun = fieldSun(p, params.sun.xyz, params.sun.xyz) * smokeSun(p, params.sun.xyz);
  }
  if (kFieldSun && fieldLampList[0].x > 0.5) {
    // Tier B's lights (fieldlamp.slang) at the pixel's centre, wrapped round the card as the sun is.
    const float hh = params.card.w;
    const float3 right = float3(cos(hh), 0.0, -sin(hh)), away = float3(-sin(hh), 0.0, -cos(hh));
    const float3 up = float3(0.0, cos(kLean), 0.0) + away * sin(kLean);
    const float size = kFrame / kPixelsPerMetre, below = (kFrame - params.frame.w) / kPixelsPerMetre;
    const float2 c = float2((float(pixel.x) + 0.5) / kFrame, 1.0 - (float(pixel.y) + 0.5) / kFrame);
    const float3 p = params.card.xyz + right * ((c.x - 0.5) * size) + up * (c.y * size - below);
    lit.lamp = fieldLampsAt(p, toward, false, 1.0);
  }
  const float3 sun = skyLight(params.sun.w) * lit.sun * (0.5 + 0.5 * dot(toward, params.sun.xyz));
  return float4(skyAerial(albedo.rgb * (ambient + sun + lit.lamp) / kPi, params.card.xyz), 1.0);
}

// BXSS's word beside the colour (bxss.slang): which sprite (light.w its number, from 1) the pixel shows, and the alpha that says it's still it.
struct CodeOut {
  float4 colour : SV_Target0;
  uint code : SV_Target1;
};
[shader("fragment")]
CodeOut fsCode(VertexOut in) {
  CodeOut o;
  const uint number = uint(params.light.w);
  o.colour = float4(fsMain(in).rgb, number > 0u ? 2.0 : 1.0);
  o.code = number > 0u ? 0x70000000u | (number - 1u) : 0u;
  return o;
}
