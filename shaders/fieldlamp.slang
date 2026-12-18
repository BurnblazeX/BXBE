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
// The list: [0] (count, strength, GI's stamp: moved on when any light but
// the carried one changes, the carried one's index + 1, 0 none), then three each: (xyz where, metres; the
// flame's radius), (rgb its colour times its fade; the reach), (its lane in
// the texel cache, -1 none; the lane's generation).
// The including shader has included fieldcommon.slang (and lightcards.slang
// with FIELD_LAMP_CARDS defined, texelparams.slang with FIELD_LAMP_CACHE,
// smokecommon.slang with FIELD_LAMP_SMOKE: each light through the cloud
// spells' smoke on its way, every frame, not kept, as the smoke rolls).
//
// FIELD_LAMP_CACHE (texellamp.slang, the texel cache's lamp kernel: a thread
// a listed texel, so a warp marches together, where the shade pass's
// fragments left most of a warp idle round the one that claimed its texel):
// gLampSlot is the texel's slot, and the shadows (not the falloff, N.L or the
// cards: those are every frame's) are kept in it: 8 lanes a word each, 0-3
// after the slots' data, 4-7 after GI's eased bounce (24 x slots), the lane's
// generation (high 8; 0 none) and what got through, RGB8 as fieldTint8 keeps it (glass tints it, caustics focus it). A lane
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
// (metres), in colour: 0 behind anything solid, the leaves' share through them
// and the glass's tint (as the sun's: each pane's image to the power of the
// blocks crossed, times its faces' Fresnel loss), times the cone's. The march stops kLampClear voxels short of the flame's edge:
// its own fixture there (a torch's stick, right under the flame, would put a
// hard square round its foot) shadows nothing; the stick's foot still does.
// The cone sees only what's solid, so the leaves' and glass's share is the
// mean over kLampDiscRays hard rays across a disc at the flame (and the
// centre's), fired when the centre's march crossed a tile with any: the
// flame's, at least kLampGlassBlur wide as seen from p (the sun's disc's,
// 0.12 rad), so a glass block's or a leaf cell's edge is soft, not where the
// centre ray happened to cross it or not. Each ray's glass is its image
// blurred over that ray's share of the cone's width where it crosses it
// (fieldcommon.slang gPaneBlur): a pane's leading isn't drawn as thin hard
// lines, nor as a copy a ray. gLampDisc false (GI's lights, taken often and
// averaged) keeps the centre ray's, hard.
static const float kLampClear = 3.0;
static const uint kLampDiscRays = 16;
static const float kLampGlassBlur = 0.06;
static bool gLampDisc = true;
// The lights fieldLampsAt takes: from gLampFirst, every gLampStride-th (GI
// splits them over its 16 lanes, so no lane marches them all while the rest wait).
static int gLampFirst = 0;
static int gLampStride = 1;
// A light it leaves out (GI keeps the others' sum and takes the carried one fresh), -1 none.
static int gLampSkip = -1;
// Reflections' hits: only the kLampMarchMost brightest lights at the point
// (falloff x N.L, unshadowed) march their shadows; the rest take the mean of
// theirs, weighted by what each gives (a hit seen in a gloss: a dim light's
// own shadow there doesn't show, and many lights made the rays most of the frame).
static const int kLampMarchMost = 6;
static bool gLampMarchMost = false;
float3 fieldLampShadow(float3 p, float3 n, float3 q, float r) {
  const float voxel = asfloat(fieldTiles[3]);
  const float3 o = fieldSunOrigin(p, n);
  const float3 to = fieldLocal(q) - o;
  const float D = length(to);
  const float rv = r / voxel;
  if (D <= rv + kLampClear) return float3(1.0, 1.0, 1.0);
  const int3 tiles = fieldTileCount();
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const float3 dir = to / D;
  const float blur = max(rv / D, kLampGlassBlur);
  gPaneBlur = gLampDisc ? blur : 0.0;
  const FieldHit h = fieldMarch(o, dir, D - rv - kLampClear, steps, tiles, rv / D, false, false, true);
  if (h.hit) {
    gPaneBlur = 0.0;
    return float3(0.0, 0.0, 0.0);
  }
  float3 pass = fieldThroughOf(h);
  if (gLampDisc && h.seeThrough) {
    gPaneBlur = blur / sqrt(float(kLampDiscRays + 1u));
    const float rd = blur * D;  // the disc's radius, voxels
    // A Vogel disc at the flame, across the way to it.
    const float3 side = normalize(abs(dir.y) < 0.9 ? cross(dir, float3(0.0, 1.0, 0.0)) : cross(dir, float3(1.0, 0.0, 0.0)));
    const float3 up = cross(side, dir);
    const float3 c = fieldLocal(q);
    for (uint i = 0u; i < kLampDiscRays; ++i) {
      const float rho = rd * sqrt((float(i) + 0.5) / float(kLampDiscRays));
      const float phi = float(i) * 2.39996323;
      const float3 at = c + (side * cos(phi) + up * sin(phi)) * rho - o;
      const float Di = length(at);
      // Each its leaves' and glass's share only: the cone has what's solid.
      pass += fieldThroughOf(fieldMarch(o, at / Di, max(Di - rv - kLampClear, 0.0), steps, tiles, 0.0, false, false, true));
    }
    pass /= float(kLampDiscRays + 1u);
  }
  gPaneBlur = 0.0;
  return pass * saturate(h.vis);
}

#ifdef FIELD_LAMP_SMOKE
// What gets through the smoke from p to the flame (a: where, its radius):
// as the sun's (smokeSun), none left past kSunBoxes cubes; 1 with none.
float fieldLampSmoke(float3 p, float4 a) {
  if (clouds.head.y < 0.5) return 1.0;
  const float3 to = a.xyz - p;
  const float d = length(to);
  return 1.0 - saturate(smokeAlong(p, to / max(d, 1e-4), max(d - a.w, 0.0)).x / kSunBoxes);
}
#endif

#ifdef FIELD_LAMP_PBR
// PBR (pbr.slang): with gLampPbr on, a light's N.L is the bumped normal's
// (n, the face's, still says whether it reaches the face and marches its
// shadow), and its highlight, with the same falloff, cards, shadow and
// smoke, goes in gLampSpec (times the list's strength, as the sum is).
#include "pbr.slang"
static Pbr gLampPbr = pbrOff(float3(0.0, 1.0, 0.0));
static float3 gLampSpec = float3(0.0, 0.0, 0.0);
// A key's block (texel_quality medium and low): its light by the face's N.L, and the way it comes from
// (gLampWay, its first moment); its texels turn it by their own normals (texelread.slang).
static bool gLampFlat = false;
static float3 gLampWay = float3(0.0, 0.0, 0.0);
#endif

// The lights at p on a face with normal n: their irradiance (rgb). wrap 0
// is N.L; a sprite (no normal of its own) passes n toward the camera and
// wrap 1, half and half as it takes the sun.
float3 fieldLampsAt(float3 p, float3 n, bool cardsOn, float wrap = 0.0) {
  const int count = int(fieldLampList[0].x);
  float3 sum = float3(0.0, 0.0, 0.0);
#ifdef FIELD_LAMP_PBR
  gLampSpec = float3(0.0, 0.0, 0.0);
#endif
#ifdef FIELD_LAMP_CACHE
  const bool cached = gLampSlot != kLampNoSlot;
  // Lanes 0-3 after the slots' data, 4-7 after GI's eased bounce (texelcache.slang).
  const uint at = params.data * 2u + gLampSlot * 4u, atHi = params.data * 6u + gLampSlot * 4u;
  uint kept[8];
  for (uint k = 0u; k < 8u; ++k) kept[k] = cached ? table[texelRemap(k < 4u ? at + k : atHi + k - 4u, TEXEL_SLOTS)] : 0u;
  uint was[8] = kept;
#endif
  // The brightest kLampMarchMost's least (gLampMarchMost): below it, the marched ones' mean shadow.
  float cut = -1.0;
  if (gLampMarchMost && (count - gLampFirst + gLampStride - 1) / gLampStride > kLampMarchMost) {
    float top[kLampMarchMost];
    for (int k = 0; k < kLampMarchMost; ++k) top[k] = 0.0;
    for (int i = gLampFirst; i < count; i += gLampStride) {
      if (i == gLampSkip) continue;
      const float4 a = fieldLampList[1 + 3 * i], b = fieldLampList[2 + 3 * i];
      const float3 to = a.xyz - p;
      const float d = length(to);
      if (d >= b.w) continue;
      float g = fieldLampFalloff(d, b.w) * saturate((dot(n, to / max(d, 1e-4)) + wrap) / (1.0 + wrap)) * dot(b.rgb, float3(0.2126, 0.7152, 0.0722));
      for (int k = 0; k < kLampMarchMost; ++k) {
        const float t = top[k];
        top[k] = max(t, g);
        g = min(t, g);
      }
    }
    cut = top[kLampMarchMost - 1];
  }
  float3 rest = float3(0.0, 0.0, 0.0);
  float restSeen = 0.0, restOf = 0.0;
  for (int i = gLampFirst; i < count; i += gLampStride) {
    if (i == gLampSkip) continue;
    const float4 a = fieldLampList[1 + 3 * i], b = fieldLampList[2 + 3 * i];
    const float3 to = a.xyz - p;
    const float d = length(to);
    const float nl = saturate((dot(n, to / max(d, 1e-4)) + wrap) / (1.0 + wrap));
#ifdef FIELD_LAMP_CACHE
    const int lane = cached ? int(fieldLampList[3 + 3 * i].x) : -1;
    const uint gen = uint(fieldLampList[3 + 3 * i].y);
    const uint entry = lane >= 0 ? kept[lane] : 0u;
    const bool fresh = lane >= 0 && (entry >> 24) == gen;
#endif
    if (d >= b.w || !any(b.rgb > 0.0) || nl <= 0.0) {
#ifdef FIELD_LAMP_CACHE
      if (lane >= 0) kept[lane] = 0u;  // out of its reach: nothing kept
#endif
      continue;
    }
    const float fall = fieldLampFalloff(d, b.w);
    float v = fall * nl;
#ifdef FIELD_LAMP_PBR
    const float3 toL = to / max(d, 1e-4);
    if (gLampPbr.on && !gLampFlat) v = fall * saturate(dot(gLampPbr.n, toL));
    float through = fall;  // the highlight's: the falloff and the cards
#endif
#ifdef FIELD_LAMP_CARDS
    if (cardsOn) {
      const float c = lightCards(p, a.xyz, a.w);
      v *= c;
#ifdef FIELD_LAMP_PBR
      through *= c;
#endif
    }
    if (v <= 0.0) {
#ifdef FIELD_LAMP_CACHE
      if (lane >= 0 && !fresh) kept[lane] = 0u;
#endif
      continue;
    }
#endif
    if (cut >= 0.0) {
      const float g = fall * nl * dot(b.rgb, float3(0.2126, 0.7152, 0.0722));
      if (g < cut) {
        rest += b.rgb * v;
        continue;
      }
    }
    float3 s;
#ifdef FIELD_LAMP_CACHE
    if (fresh) {
      s = fieldTintOf8(uint3(entry & 255u, (entry >> 8) & 255u, (entry >> 16) & 255u));
    } else {
      s = fieldLampShadow(p, wrap > 0.0 ? to / max(d, 1e-4) : n, a.xyz, a.w);
      const uint3 q = fieldTint8(s);
      if (lane >= 0) kept[lane] = (gen << 24) | q.x | (q.y << 8) | (q.z << 16);
    }
#else
    s = fieldLampShadow(p, wrap > 0.0 ? to / max(d, 1e-4) : n, a.xyz, a.w);
#endif
#ifdef FIELD_LAMP_SMOKE
    s *= fieldLampSmoke(p, a);
#endif
    sum += b.rgb * (v * s);
#ifdef FIELD_LAMP_PBR
    if (gLampFlat) gLampWay += toL * (v / max(nl, 0.05) * dot(b.rgb * s, float3(0.2126, 0.7152, 0.0722)));
#endif
    if (cut >= 0.0) {
      const float g = fall * nl * dot(b.rgb, float3(0.2126, 0.7152, 0.0722));
      restSeen += g * dot(s, float3(0.2126, 0.7152, 0.0722));
      restOf += g;
    }
#ifdef FIELD_LAMP_PBR
    if (gLampPbr.on && any(s > 0.0)) gLampSpec += b.rgb * s * (through * pbrSpec(gLampPbr, toL, 0.5 * a.w / max(d, a.w)));
#endif
  }
#ifdef FIELD_LAMP_CACHE
  if (cached) {
    for (uint k = 0u; k < 8u; ++k) {
      if (kept[k] != was[k]) table[texelRemap(k < 4u ? at + k : atHi + k - 4u, TEXEL_SLOTS)] = kept[k];
    }
  }
#endif
  if (cut >= 0.0) sum += rest * (restOf > 0.0 ? restSeen / restOf : 1.0);
#ifdef FIELD_LAMP_PBR
  gLampSpec *= fieldLampList[0].y;
#endif
  return sum * fieldLampList[0].y;
}
