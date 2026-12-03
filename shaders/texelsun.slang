// --- The visible-texel table's sun: the field marched once a listed texel (texelcache.slang) ---
//
// The shade pass shades a texel but for the field's shadow, and lists it
// (slot, centre, normal) when the sun reaches its face. Here a thread a
// listed texel marches the field (fieldcommon.slang fieldSun) - densely, not
// one lane in a dozen as a fragment would - into the slot's visibility,
// which the read multiplies the sun's share by.
//
// The rays over the disc and the texel (the field's mode 2): a world tick
// fires all kSunRays, a frame between ticks none, their mean kept in the
// slot's fourth key word (below). A texel without one fires them at once
// (newly seen, or every texel on a restart: the sun jumped).
//
// Then the blend (blendMain): each listed texel's shadow is the 1-2-1 tent
// over it and its 8 neighbours on its face (found by their keys), those that
// had theirs this frame: no steps between the rays' levels or the cone's.
// The raw shadow is the slot's fourth key word: the top bit set, the frame it
// was made or kept in the next 15, the shadow and how much it may blend in
// the low 16 (rawShadow). The cone's contact hardening stays: a neighbour
// counts only as much as the harder of the two lets (fieldSunCone's soft);
// the hard ray never blends, the rays always. Slopes' texels
// (face 6) aren't on the grid their neighbours' keys would need: unblended.

#include "scale.slang"
#include "texelkey.slang"

struct Params {
  float4 sun;    // xyz toward the sun
  uint data;     // where the slots' data start in the table (4 x slots)
  uint frame;    // a count of frames: which raw shadows are this frame's
  uint fire;     // ticks since the last frame: any, and every texel fires its rays
  uint mask;     // the table's slots less one
};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> table;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> list;  // [0] count, [4..6] the dispatch, then 5 a texel from 8
[[vk::binding(2, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(3, 0)]] StructuredBuffer<uint> fieldBricks;

#include "fieldcommon.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void argsMain(uint3 id: SV_DispatchThreadID) {
  list[4] = (list[0] + 63u) / 64u;
  list[5] = 1u;
  list[6] = 1u;
}

float snormOf(uint v) { return float(int(v << 24) >> 24) / 127.0; }

[shader("compute")]
[numthreads(64, 1, 1)]
void sunMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= list[0]) return;
  const uint e = 8u + id.x * 5u;
  const uint slot = list[e];
  const float3 p = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint packed = list[e + 4u];
  const float3 n = normalize(float3(snormOf(packed), snormOf(packed >> 8), snormOf(packed >> 16)));
  const uint stamp = 0x80000000u | ((params.frame & 0x7FFFu) << 16);
  uint w = table[slot * 4u + 3u];
  const uint mode = fieldTiles[8];
  if (mode == 1u) {
    float soft;
    const float v = fieldSunCone(p, n, params.sun.xyz, soft);
    w = rawShadow(v, soft);
  } else if (mode == 0u) {
    w = rawShadow(fieldSun(p, n, params.sun.xyz), 0.0);  // hard: never blended
  } else if (params.fire != 0u || (w >> 31) == 0u) {
    float sum = 0.0;
    for (uint i = 0u; i < kSunRays; ++i) sum += saturate(fieldSunRay(p, n, params.sun.xyz, i));
    const float near = sum / float(kSunRays);
    w = rawShadow(near > 0.0 ? near * fieldSunFar(fieldSunReach(p), p) : 0.0, 1.0);
  }
  table[slot * 4u + 3u] = stamp | (w & 0xFFFFu);
}

// The raw shadow's low 16 bits: what gets through (11 bits) and how much it
// may blend (5 bits, fieldSunCone's soft).
uint rawShadow(float vis, float soft) { return uint(round(saturate(vis) * 2047.0)) | (uint(round(saturate(soft) * 31.0)) << 11); }
float rawVis(uint w) { return float(w & 2047u) / 2047.0; }
float rawSoft(uint w) { return float((w >> 11) & 31u) / 31.0; }

// A key's slot, or kNoSlot (texeltable.slang's probing, not inserting).
uint findTexel(uint2 key) {
  for (uint i = 0u; i < 128u; ++i) {
    const uint s = (key.x + i) & params.mask;
    const uint check = table[s * 4u];
    if (check == key.y) return s;
    if (check == 0u) break;
  }
  return 0xFFFFFFFFu;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void blendMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= list[0]) return;
  const uint e = 8u + id.x * 5u;
  const uint slot = list[e];
  const float3 c = float3(asfloat(list[e + 1u]), asfloat(list[e + 2u]), asfloat(list[e + 3u]));
  const uint face = list[e + 4u] >> 24;
  const uint stamp = 0x80000000u | ((params.frame & 0x7FFFu) << 16);
  const uint own = table[slot * 4u + 3u];
  const float soft = rawSoft(own);
  float sum = rawVis(own) * 4.0, weight = 4.0;
  if ((face & 7u) < 6u && soft > 0.0) {
    const uint axis = (face & 7u) >> 1;
    const float3 a = axis == 0u ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    const float3 b = axis == 2u ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0);
    for (int y = -1; y <= 1; ++y) {
      for (int x = -1; x <= 1; ++x) {
        if (x == 0 && y == 0) continue;
        const uint s = findTexel(texelKey(c + (a * float(x) + b * float(y)) * kTexelMetres, face));
        if (s == 0xFFFFFFFFu) continue;
        const uint w = table[s * 4u + 3u];
        if ((w & 0xFFFF0000u) != stamp) continue;  // not shadowed this frame
        // As much as the harder of the two lets: a contact edge stays hard on both sides.
        const float k = float((2 - abs(x)) * (2 - abs(y))) * min(soft, rawSoft(w));
        sum += rawVis(w) * k;
        weight += k;
      }
    }
  }
  table[params.data + slot * 4u + 3u] = asuint(sum / weight);
}
