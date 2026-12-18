// --- The visible-texel table's read: each pixel its texel's colour (texelcache.slang) ---
//
// A triangle over the picture in the main pass, before the sprites and the
// translucent faces; a pixel with no texel (the sky) is left as it was.

#include "scale.slang"
#include "texelslot.slang"
#define TEXEL_SLOTS (uint(params.misc.z) / 4u)

struct Params {  // the draws' (terrain.slang): misc.y the picture's width, z where the slots' data start
  float4 row0, row1, row2, row3, sun, light, debug, misc;
};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(16, 0)]] StructuredBuffer<uint> texelTable;
[[vk::binding(17, 0)]] StructuredBuffer<uint> pixelSlot;
// The key pass's per pixel: the art's far filtering on its texel's colour (terrain.slang artFarRatio).
[[vk::binding(27, 0)]] Texture2D<uint4> artFar;

// Halves by integer bit work (f32tof16 would need the 16-bit shader features
// the base path doesn't enable): truncated, no denormals; for colours.
uint halfBits(float f) {
  const uint x = asuint(f);
  const uint sign = (x >> 16) & 0x8000u;
  const int e = int((x >> 23) & 255u) - 112;
  if (e <= 0) return sign;
  if (e >= 31) return sign | 0x7C00u;
  return sign | (uint(e) << 10) | ((x & 0x7FFFFFu) >> 13);
}
float halfValue(uint h) {
  const uint e = (h >> 10) & 31u;
  return e == 0u ? 0.0 : asfloat(((h & 0x8000u) << 16) | ((e + 112u) << 23) | ((h & 1023u) << 13));
}

float3 rgbValue(uint w) { return float3(halfValue((w & 2047u) << 4), halfValue(((w >> 11) & 2047u) << 4), halfValue((w >> 22) << 5)); }

// texel_quality medium and low: a texel's own light in its key's block (texelslot.slang's ten words;
// terrain.slang texelOwn the texel's: own). The shadow is the corners' and the middle's, drawn between
// them texel by texel, then steepened where it should be hard, which turns the blocks' stairs into an edge
// at the texels' scale; the lights the same, unsteepened. Then the texel's normal: the sun by its N.L, the
// ambient and the lights turned by the way each comes from (gicommon.slang giTilt).
float blockAt(float4 c, float mid, float2 u) {
  const float v = lerp(lerp(c.x, c.y, u.x), lerp(c.z, c.w, u.x), u.y);
  const float2 t = 1.0 - abs(2.0 * u - 1.0);
  return v + (mid - dot(c, float4(0.25, 0.25, 0.25, 0.25))) * t.x * t.y;
}
float blockTilt(float3 m, float3 n, float3 nb) {
  const float mn = dot(m, n);
  return mn < 0.05 ? 1.0 : clamp(dot(m, nb) / mn, 0.0, 2.0);
}
static const float kBlockSharp = 3.5;  // a hard shadow's slope over the blocks' own
float3 blockLight(uint4 texel, uint x0, uint x, float3 base, float3 sun, float vis) {
  const uint own = texel.y, x1 = texelTable[x + 1u], x2 = texelTable[x + 2u], x3 = texelTable[x + 3u], x4 = texelTable[x + 4u];
  const float2 u = float2(float(own & 15u), float((own >> 4) & 15u)) / 16.0;
  const float3 nb = octByteValue(own >> 8);
  const float ao = float((own >> 24) & 31u) / 31.0;
  const uint f = own >> 29;
  float3 n = nb;  // a slope's: its own (no turning)
  if (f < 6u) {
    n = float3(0.0, 0.0, 0.0);
    n[f >> 1] = (f & 1u) != 0u ? -1.0 : 1.0;
  }
  float s = blockAt(float4(float(x1 & 255u), float((x1 >> 8) & 255u), float((x1 >> 16) & 255u), float(x1 >> 24)) / 255.0, vis, u);
  s = saturate((s - 0.5) * lerp(kBlockSharp, 1.0, float((x0 >> 10) & 15u) / 15.0) + 0.5);
  // ... times the cards' and rigs' at the texel itself, and what the glass and leaves let through.
  const uint cell = blockCell(u, uint(kTexelQuality));
  s *= float((texelTable[x + (cell < 5u ? 7u : 8u)] >> (6u * (cell < 5u ? cell : cell - 5u))) & 63u) / 63.0;
  const uint x9 = texelTable[x + 9u];
  s *= max(blockAt(float4(blockPass(x9), blockPass(x9 >> 6), blockPass(x9 >> 12), blockPass(x9 >> 18)), blockPass(x9 >> 24), u), 0.0);
  float3 light = base * (ao * blockTilt(octByteValue(x0 >> 14), n, nb)) + sun * (s * saturate(dot(nb, params.sun.xyz)));
  if (x3 != 0u) {
    const float l = blockAt(float4(float(x2 & 63u), float((x2 >> 6) & 63u), float((x2 >> 12) & 63u), float((x2 >> 18) & 63u)) / 63.0, float((x2 >> 24) & 63u) / 63.0, u);
    light += rgbValue(x3) * (max(l, 0.0) * blockTilt(octByteValue(x4), n, nb));
  }
  // Its art (its diffuse share in it), then what it reflects and the sun's highlight, by its own surface.
  return light * rgbValue(texel.x) + rgbValue(texelTable[x + 5u]) * rgbValue(texel.z) + rgbValue(texelTable[x + 6u]) * rgbValue(texel.w) * s;
}

struct VertexOut {
  float4 position : SV_Position;
};

[shader("vertex")]
VertexOut vsMain(uint id: SV_VulkanVertexID) {
  VertexOut o;
  const float2 uv = float2(float((id << 1) & 2u), float(id & 2u));
  o.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
  return o;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const uint slot = pixelSlot[uint(in.position.y) * (uint(params.misc.y) & 8191u) + uint(in.position.x)];
  if (slot == 0xFFFFFFFFu) discard;
  const uint d = uint(params.misc.z) + slot * 4u;
  const uint w0 = texelTable[texelRemap(d, TEXEL_SLOTS)], w1 = texelTable[texelRemap(d + 1u, TEXEL_SLOTS)], w2 = texelTable[texelRemap(d + 2u, TEXEL_SLOTS)];
  const float3 base = float3(halfValue(w0 & 0xFFFFu), halfValue(w0 >> 16), halfValue(w1 & 0xFFFFu));
  const float3 sun = float3(halfValue(w1 >> 16), halfValue(w2 & 0xFFFFu), halfValue(w2 >> 16));
  // The art far off, then the view's parts on the texel's light (texelcache.slang).
  const uint4 own = artFar.Load(int3(int2(in.position.xy), 0));
  const float3 far = rgbValue(own.x);
  const float vis = asfloat(texelTable[texelRemap(d + 3u, TEXEL_SLOTS)]);
  float3 light = far * (base + sun * vis);
  if (kTexelQuality > 1) {
    const uint x = texelBlockAt(slot, TEXEL_SLOTS), x0 = texelTable[x];
    if ((x0 >> 31) != 0u) light = blockLight(own, x0, x, base, sun, vis);
    else if ((x0 >> 30) != 0u) light = base;  // a debug view (texelsun.slang blendMain)
  }
  const uint v = uint(params.misc.z) / 4u * 21u + slot * 2u;
  return float4(rgbValue(texelTable[texelRemap(v, TEXEL_SLOTS)]) * light + rgbValue(texelTable[texelRemap(v + 1u, TEXEL_SLOTS)]), 2.0);  // the alpha: BXSS's (terrain.slang kBxssFace)
}
