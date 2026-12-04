#pragma once

// --- Tier B's lights: the torches through the field (render/terrain.h recordFieldLamps) ---
//
// WebBXB's light list: every light in it lights a texel by WebBXB's falloff
// (not D&D's bands: those are the rules', world/lights.h), N.L, and its
// shadow, the field's cone toward it (fieldcommon.slang fieldMarch), widened
// over the flame (a disc of its radius: the cone from the texel to it, so the
// penumbra grows away from what casts it, hard at contact), and with
// FIELD_LAMP_CARDS the sprites' cards turned to it (cardshadow.slang
// lightCards). The lights add up. At most kFieldLampMax: those that give the
// player most, faded in and out over a quarter second as they join or leave
// those (a light lit or put out shows at once).
//
// The list: [0] (count, strength), then three each: (xyz where, metres; the
// flame's radius), (rgb its colour times its fade; the reach), (its lane in
// the texel cache, -1 none; the lane's generation).
// The including shader has included fieldcommon.slang (and lightcards.slang
// with FIELD_LAMP_CARDS defined, texelparams.slang with FIELD_LAMP_CACHE).
//
// FIELD_LAMP_CACHE (texellamp.slang, the texel cache's lamp kernel: a thread
// a listed texel, so a warp marches together, where the shade pass's
// fragments left most of a warp idle round the one that claimed its texel):
// gLampSlot is the texel's slot, and the shadows (not the falloff, N.L or the
// cards: those are every frame's) are kept in it: 8 lanes in 4 words after the slots' data, 16 bits each, the
// lane's generation (high 8; 0 none) and what got through (low 8). A lane
// whose generation is the light's is used as it is; else the light is
// marched and kept. The CPU moves a lane's generation on when its light moves
// (the carried one each 0.125 m: terrain.h kFieldLampLanes), changes or the
// field does; a texel's lane is emptied whenever the light can't reach it, so
// a kept generation is at most the 30 frames a slot lasts unseen old, never
// one wrapped round to it.
[[vk::binding(24, 0)]] StructuredBuffer<float4> fieldLampList;
static const uint kLampNoSlot = 0xFFFFFFFFu;
static uint gLampSlot = kLampNoSlot;

// How much of a light reaches distance d (WebBXB core/lights.js
// lightFalloff): log2(1 + u), u = 1 - d / reach. 1 at the flame, 0 at the
// reach, and 0.58 at half of it: bright across most of its range, then
// falling off, as a torch looks.
float fieldLampFalloff(float d, float reach) { return log2(2.0 - saturate(d / reach)); }

// What gets through from p (n its face's normal) to a flame at q of radius r
// (metres): 0 behind anything solid, the leaves' share through them and the
// glass's (its tint's mean: a lamp's shadow is one number), times the cone's. The march stops kLampClear voxels short of the flame's edge:
// its own fixture there (a torch's stick, right under the flame, would put a
// hard square round its foot) shadows nothing; the stick's foot still does.
static const float kLampClear = 3.0;
float fieldLampShadow(float3 p, float3 n, float3 q, float r) {
  const float voxel = asfloat(fieldTiles[3]);
  const float3 o = fieldSunOrigin(p, n);
  const float3 to = fieldLocal(q) - o;
  const float D = length(to);
  const float rv = r / voxel;
  if (D <= rv + kLampClear) return 1.0;
  const int3 tiles = fieldTileCount();
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const FieldHit h = fieldMarch(o, to / D, D - rv - kLampClear, steps, tiles, rv / D);
  return h.hit ? 0.0 : fieldPassOf(h) * saturate(h.vis);
}

// The lights at p on a face with normal n: their irradiance (rgb). wrap 0
// is N.L; a sprite (no normal of its own) passes n toward the camera and
// wrap 1, half and half as it takes the sun.
float3 fieldLampsAt(float3 p, float3 n, bool cardsOn, float wrap = 0.0) {
  const int count = int(fieldLampList[0].x);
  float3 sum = float3(0.0, 0.0, 0.0);
#ifdef FIELD_LAMP_CACHE
  const bool cached = gLampSlot != kLampNoSlot;
  const uint at = params.data * 2u + gLampSlot * 4u;  // after the slots' data (texelcache.slang)
  uint4 kept = cached ? uint4(table[at], table[at + 1u], table[at + 2u], table[at + 3u]) : uint4(0u);
  const uint4 was = kept;
#endif
  for (int i = 0; i < count; ++i) {
    const float4 a = fieldLampList[1 + 3 * i], b = fieldLampList[2 + 3 * i];
    const float3 to = a.xyz - p;
    const float d = length(to);
    const float nl = saturate((dot(n, to / max(d, 1e-4)) + wrap) / (1.0 + wrap));
#ifdef FIELD_LAMP_CACHE
    const int lane = cached ? int(fieldLampList[3 + 3 * i].x) : -1;
    const uint gen = uint(fieldLampList[3 + 3 * i].y);
    const uint shift = uint(lane & 1) * 16u;
    const uint entry = lane >= 0 ? (kept[lane >> 1] >> shift) & 0xFFFFu : 0u;
    const bool fresh = lane >= 0 && (entry >> 8) == gen;
#endif
    if (d >= b.w || !any(b.rgb > 0.0) || nl <= 0.0) {
#ifdef FIELD_LAMP_CACHE
      if (lane >= 0) kept[lane >> 1] &= ~(0xFFFFu << shift);  // out of its reach: nothing kept
#endif
      continue;
    }
    float v = fieldLampFalloff(d, b.w) * nl;
#ifdef FIELD_LAMP_CARDS
    if (cardsOn) v *= lightCards(p, a.xyz, a.w);
    if (v <= 0.0) {
#ifdef FIELD_LAMP_CACHE
      if (lane >= 0 && !fresh) kept[lane >> 1] &= ~(0xFFFFu << shift);
#endif
      continue;
    }
#endif
    float s;
#ifdef FIELD_LAMP_CACHE
    if (fresh) {
      s = float(entry & 255u) / 255.0;
    } else {
      s = fieldLampShadow(p, wrap > 0.0 ? to / max(d, 1e-4) : n, a.xyz, a.w);
      if (lane >= 0) kept[lane >> 1] = (kept[lane >> 1] & ~(0xFFFFu << shift)) | (((gen << 8) | uint(round(saturate(s) * 255.0))) << shift);
    }
#else
    s = fieldLampShadow(p, wrap > 0.0 ? to / max(d, 1e-4) : n, a.xyz, a.w);
#endif
    sum += b.rgb * (v * s);
  }
#ifdef FIELD_LAMP_CACHE
  if (cached) {
    for (uint k = 0u; k < 4u; ++k) {
      if (kept[k] != was[k]) table[at + k] = kept[k];
    }
  }
#endif
  return sum * fieldLampList[0].y;
}
