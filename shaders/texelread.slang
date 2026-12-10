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
[[vk::binding(27, 0)]] Texture2D<uint> artFar;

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
  const float3 far = rgbValue(artFar.Load(int3(int2(in.position.xy), 0)));
  const uint v = uint(params.misc.z) / 4u * 21u + slot * 2u;
  return float4(rgbValue(texelTable[texelRemap(v, TEXEL_SLOTS)]) * (far * (base + sun * asfloat(texelTable[texelRemap(d + 3u, TEXEL_SLOTS)]))) + rgbValue(texelTable[texelRemap(v + 1u, TEXEL_SLOTS)]), 1.0);
}
