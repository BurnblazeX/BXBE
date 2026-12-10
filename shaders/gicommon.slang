#pragma once

// --- GI's surface cache: an entry a Grid cell's face that something asked for (plan §3.3) ---
//
// Tier B's bounce. A hash table of world Grid cells' faces (the cell on the
// solid side, its face toward the air: +x -x +y -y +z -z), linear probing
// like the texel table (texeltable.slang). An entry is asked for by the
// texels that read it (blendMain: the four round a texel on its plane) and,
// one step on, by its own rays where they hit a face no texel of the cache
// covers; one asked for by nobody for kGiKeep frames is emptied. Each is lit
// in its slice of the frames (texelgi.slang updateMain): its rays through the
// field bring back the light leaving what they hit (the texel cache's texel
// there, else that face's entry), so the light goes round frame by frame.
//
// The buffer (binding 27): [0] the update list's count, [4..6] its dispatch,
// [8] the entries live, [9] those lit this frame, [10] the asks that ran out
// of probes, [11] the slots' mask (for the draws, which read it with GI_READ:
// binding 25 of theirs), [12] the bounce's gain the draws give it (float:
// gi_strength, 0 while GI doesn't run; the CPU writes it each frame,
// terrain_cache.cpp); the update list from 16 (giMask + 1 words); then kGiWords a slot:
//   [0] its check (0 empty), [1] the frame a texel last asked, [2] the frame a
//   ray last asked, [3] the cell's x, z (+ 32768, 16 bits each), [4] its y
//   (+ 32768), the face (3 bits from 16), the updates kept (8 bits from 24),
//   [5] the light leaving it (R11G11B10: its albedo / pi times all that
//   reaches it, bounce and all), [6] [7] the bounce's irradiance (rgb as
//   halves) and V (the sky its rays see, half), [8] the sun's share that
//   reaches it (unorm16) and the AO (unorm16), [9] bit 0 set when it's
//   buried (its rays all start in something solid, or it's out of the
//   field: read by nobody), bit 1 when the field changed since the sun was
//   taken, bits 2 and 3 when the last update strayed up or down (texelgi.slang), from bit 8 the glass's tint on the sun's way (RGB8, the face's
//   mean), [11] the sun store's epoch + 1 the sun was taken in (0 not yet;
//   texelgi.slang updateMain), [10] the mean of the bounce's luminance squared
//   (float: with the bounce's own mean, how far an update may stray before
//   the history is cut short), [12] the glass's tint on the sky's way (RGB8,
//   its rays' mean: a stained skylight colours the sky it lets in), [13] the
//   way the bounce comes from (octahedral, unorm16 x 2; 0 not yet): its
//   first moment's (each ray's light along it, over its cosine), eased as
//   the bounce is, so a texel turned by a normal map reads the bounce at its
//   own normal (giTilt; WebBXB's texel GI keeps the moment itself), [14] [15]
//   Tier B's lights at it (rgb halves) and, in [15]'s top 16 bits, the
//   lights' list's upload they were taken with ([0].z; 0 not yet).
// Then kGiCards cards' light (two words each: rgb halves, the light on the
// sprite's card, its albedo left out; texelgi.slang cardsMain), for the rays
// that hit a sprite.
// A face of leaves (a leaf Grid cell's, toward the air) has an entry too,
// asked for by the rays that go into the leaves: lit as any, with the
// species' albedo, so a canopy bounces green.
// The including shader has included texelparams.slang (params, the table),
// or texelkey.slang with GI_READ defined (a draw: read only).

#ifdef GI_READ
[[vk::binding(25, 0)]] StructuredBuffer<uint> gi;
uint giMaskOf() { return gi[11]; }
#else
[[vk::binding(27, 0)]] RWStructuredBuffer<uint> gi;
uint giMaskOf() { return params.giMask; }
#endif

static const uint kGiWords = 16;
static const uint kGiCards = 8;          // sprites' cards whose light the rays see
static const uint kGiProbes = 32;
static const uint kGiNone = 0xFFFFFFFFu;
static const uint kGiKeep = 60;          // frames an entry stays unasked for
static const float kGiAOReach = 1.0;     // metres: a hit this near is the AO's (texelsun.slang kAOReach)
static const float kGiAmbient = 0.95;    // of the sky's ambient, what reaches the diffuse layer (terrain.slang kAmbientDiffuse)
static const float kGiPi = 3.14159265;
static const float kGiTexelEase = 0.2;  // a frame's share of a texel's bounce (texelsun.slang blendMain)
static const uint kGiFadeIn = 4;        // updates a new entry takes to count in full at the texels
static const float kGiTiltMax = 2.0;    // the most a turned normal may gather over the face's own (giTilt)

uint giSlotsAt() { return 16u + giMaskOf() + 1u; }
uint giAt(uint s) { return giSlotsAt() + s * kGiWords; }
uint giCardAt(uint c) { return giAt(giMaskOf() + 1u) + c * 2u; }

float giCellMetres() { return kBlockMetres / float(kGridCells); }
// The world Grid cell p (metres) is in: block 0's are 0 .. kGridCells - 1.
int3 giCellOf(float3 p) { return int3(floor((p + 0.5 * kBlockMetres) / giCellMetres())); }
float3 giCellLow(int3 c) { return float3(c) * giCellMetres() - 0.5 * kBlockMetres; }

uint2 giKey(int3 c, uint face) {
  const uint3 k = uint3(c + 32768);
  return uint2(texelHash(k, face, 0x6A09E667u), texelHash(k, face, 0x3C6EF372u) | 1u);
}

// The face's axis and code (+x -x +y -y +z -z) its normal's longest axis gives.
uint giFaceOf(float3 n) {
  const float3 an = abs(n);
  const uint axis = an.x >= an.y && an.x >= an.z ? 0u : (an.y >= an.z ? 1u : 2u);
  return axis * 2u + (n[axis] < 0.0 ? 1u : 0u);
}

// A face's entry, or kGiNone.
uint giFind(int3 c, uint face) {
  const uint2 key = giKey(c, face);
  for (uint i = 0u; i < kGiProbes; ++i) {
    const uint s = (key.x + i) & giMaskOf();
    const uint check = gi[giAt(s)];
    if (check == key.y) return s;
    if (check == 0u) return kGiNone;
  }
  return kGiNone;
}

#ifndef GI_READ
// A face's entry, put in if it isn't there, asked for this frame (by: 1 a texel, 2 a ray).
uint giAsk(int3 c, uint face, uint by) {
  const uint2 key = giKey(c, face);
  for (uint i = 0u; i < kGiProbes; ++i) {
    const uint s = (key.x + i) & giMaskOf();
    const uint a = giAt(s);
    uint check = gi[a];
    if (check == 0u) {
      InterlockedCompareExchange(gi[a], 0u, key.y, check);
      if (check == 0u) {  // this thread put it in: its cell (read by the update, a later pass)
        gi[a + 3u] = uint(c.x + 32768) | (uint(c.z + 32768) << 16);
        gi[a + 4u] = uint(c.y + 32768) | (face << 16);
        check = key.y;
      }
    }
    if (check == key.y) {
      if (gi[a + by] != params.frame) gi[a + by] = params.frame;
      return s;
    }
  }
  InterlockedAdd(gi[10], 1u);
  return kGiNone;
}
#endif

// The bounce's gain the draws give it (header word 12).
float giGain() { return asfloat(gi[12]); }

// Whether an entry has light to read (lit at least once, and not buried).
bool giLit(uint a) { return (gi[a + 4u] >> 24) != 0u && (gi[a + 9u] & 1u) == 0u; }
float3 giBounceOf(uint a) {
  const uint w6 = gi[a + 6u], w7 = gi[a + 7u];
  return float3(halfValue(w6 & 0xFFFFu), halfValue(w6 >> 16), halfValue(w7 & 0xFFFFu));
}
float giAOOf(uint a) { return float(gi[a + 8u] >> 16) / 65535.0; }

// A way as a word (octahedral, unorm16 x 2), and back; 0 is none.
float2 giOctWrap(float2 v) { return (1.0 - abs(v.yx)) * float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0); }
uint giDirBits(float3 d) {
  d /= abs(d.x) + abs(d.y) + abs(d.z);
  const float2 e = d.z >= 0.0 ? d.xy : giOctWrap(d.xy);
  const uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 65534.0)) + 1u;  // never 0
  return q.x | (q.y << 16);
}
float3 giDirValue(uint w) {
  const float2 e = (float2(float(w & 0xFFFFu), float(w >> 16)) - 1.0) / 65534.0 * 2.0 - 1.0;
  float3 d = float3(e, 1.0 - abs(e.x) - abs(e.y));
  if (d.z < 0.0) d.xy = giOctWrap(d.xy);
  return normalize(d);
}

// What a normal nS turned off the face's n gathers of light whose first
// moment points along m, over what n does: (m . nS) / (m . n), the first
// moment's irradiance (WebBXB patchLightTSL's m1), so a bump turned toward
// the bright side catches more and one turned away less. 1 with nothing to go by.
float giTilt(float3 m, float3 n, float3 nS) {
  const float mn = dot(m, n);
  if (mn < 0.05) return 1.0;
  return clamp(dot(m, nS) / mn, 0.0, kGiTiltMax);
}

#ifdef FIELD_COMMON_IN
// The light leaving what a march from o along d (local voxels) hit: its
// face's entry's (word 5), times what the leaves and glass on the way let
// through; false when it hit nothing, started inside, or nothing's lit there.
bool giHitEntry(float3 o, float3 d, FieldHit h, out float3 L) {
  L = float3(0.0, 0.0, 0.0);
  if (!h.hit || h.axis < 0) return false;
  float3 hn = float3(0.0, 0.0, 0.0);
  hn[h.axis] = d[h.axis] > 0.0 ? -1.0 : 1.0;
  const uint s = giFind(giCellOf(fieldWorld(o + d * h.t) - hn * (giCellMetres() * 0.25)), giFaceOf(hn));
  if (s == kGiNone) return false;
  const uint a = giAt(s);
  if (!giLit(a)) return false;
  L = rgbValue(gi[a + 5u]) * h.tint * h.pass;
  return true;
}

// The bounce a lump in the air takes at p (metres), the same all round (a
// sprite's rounded body, a cube of smoke): pi times the mean light leaving
// what `rays` rays, evenly over the sphere, hit within reachMetres (fixed
// directions, a golden-angle spiral: the same every frame, no shimmer). A
// ray that hits nothing lit brings nothing (the sky is the sky's).
float3 giBounceAround(float3 p, uint rays, float reachMetres) {
  const float3 o = fieldLocal(p);
  const int3 tiles = fieldTileCount();
  if (any(o < 0.0) || any(o >= float3(tiles * kFieldVoxels))) return float3(0.0, 0.0, 0.0);
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const float reach = reachMetres / asfloat(fieldTiles[3]);
  float3 sum = float3(0.0, 0.0, 0.0);
  for (uint i = 0u; i < rays; ++i) {
    const float z = 1.0 - 2.0 * (float(i) + 0.5) / float(rays);
    const float r = sqrt(max(1.0 - z * z, 0.0)), phi = float(i) * 2.3999632;
    const float3 d = float3(r * cos(phi), z, r * sin(phi));
    float3 L;
    if (giHitEntry(o, d, fieldMarch(o, d, reach, steps, tiles, 0.0), L)) sum += L;
  }
  return sum * (kGiPi / float(rays));
}
#endif

// A face of leaves' bounce: its own entry's (the leaf Grid cell c, facing
// the way face says), faded in as a texel's; 0 when it has none lit.
float3 giLeafBounce(int3 c, uint face) {
  const uint s = giFind(c, face);
  if (s == kGiNone) return float3(0.0, 0.0, 0.0);
  const uint a = giAt(s);
  if (!giLit(a)) return float3(0.0, 0.0, 0.0);
  return giBounceOf(a) * min(float(gi[a + 4u] >> 24) / float(kGiFadeIn), 1.0);
}

// A texel's bounce (irradiance) at its centre c on a face turned n: the
// entries of the Grid faces round it on its plane, bilinear between their
// middles (a slope or a model's face takes its normal's longest axis, the
// cell just behind it), each asked for (with GI_READ, a draw's texel the
// cache has no slot for, only found). aoE: their AO, the same way. A new
// entry fades in over its first kGiFadeIn updates (not normalised away: a
// lone new one starts dark rather than at one update's noise).
// nS: the normal it's seen by (a normal map's; n without one): the bounce
// is turned to it by the entries' ways (word 13, giTilt).
// false when none has light yet.
bool giBounceAt(float3 c, float3 n, float3 nS, out float3 E, out float aoE) {
  E = float3(0.0, 0.0, 0.0);
  aoE = 1.0;
  const uint face = giFaceOf(n);
  const uint axis = face >> 1;
  const uint ua = axis == 0u ? 1u : 0u, va = axis == 2u ? 1u : 2u;
  const float g = giCellMetres();
  const int3 behind = giCellOf(c - n * (g * 0.25));
  const float3 q = (c + 0.5 * kBlockMetres) / g - 0.5;  // in cells, from the cells' middles
  const float fu = q[ua] - floor(q[ua]), fv = q[va] - floor(q[va]);
  const int u0 = int(floor(q[ua])), v0 = int(floor(q[va]));
  float wsum = 0.0, ao = 0.0;
  float3 m = float3(0.0, 0.0, 0.0);
  const bool turned = dot(nS, n) < 0.9999;
  for (uint k = 0u; k < 4u; ++k) {
    const float w = ((k & 1u) != 0u ? fu : 1.0 - fu) * ((k >> 1) != 0u ? fv : 1.0 - fv);
    if (w <= 1e-4) continue;
    int3 cell = behind;
    cell[ua] = u0 + int(k & 1u);
    cell[va] = v0 + int(k >> 1);
#ifdef GI_READ
    const uint s = giFind(cell, face);
#else
    const uint s = giAsk(cell, face, 1u);
#endif
    if (s == kGiNone) continue;
    const uint a = giAt(s);
    if (!giLit(a)) continue;
    const float3 Ek = giBounceOf(a) * (w * min(float(gi[a + 4u] >> 24) / float(kGiFadeIn), 1.0));
    E += Ek;
    if (turned) {
      const uint dw = gi[a + 13u];
      m += (dw != 0u ? giDirValue(dw) : n) * dot(Ek, float3(0.2126, 0.7152, 0.0722));
    }
    ao += giAOOf(a) * w;
    wsum += w;
  }
  if (wsum <= 0.0) return false;
  E /= wsum;
  aoE = ao / wsum;
  if (turned) E *= giTilt(m, n, nS);
  return true;
}
