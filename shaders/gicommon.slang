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
// Levels (WebBXB has none; the distance levels of the surfel caches, GIBS's and
// SRC-DGI's): far off, an entry stands for a patch of a face kGiLevelScale
// Grid cells across (level 1 a tile, 2 three), still on the face's own plane
// (its cell along the face's axis is the Grid's, so a wall in the middle of a
// coarse cell has its own and nothing leaks round it). Texels read the level
// their distance gives (giLevelAt: an entry kept to about gi_level_px pixels
// on screen; the CPU writes where level 1 starts, header word 7, and the
// camera, 13-15), the two blended over kGiLevelBand before each step; a
// ray's hit reads the level there, at least its entry's.
//
// The buffer (binding 27): [0] the update list's count, [1..3] the entries
// live at each level, [4..6] its dispatch, [7] where level 1 starts (metres
// from the camera, float; 0 no levels), [8] the entries live, [9] those lit this frame, [10] the asks that ran out
// of probes, [11] the slots' mask (for the draws, which read it with GI_READ:
// binding 25 of theirs), [12] the bounce's gain the draws give it (float:
// gi_strength, 0 while GI doesn't run; the CPU writes it each frame,
// terrain_cache.cpp), [13..15] the camera (levels), [16..27] the cascades'
// (texelgi.slang: their lists' counts, live counts, dispatches); the update
// list from kGiHeader (giMask + 1 words); then kGiWords a slot:
//   [0] its check (0 empty), [1] the frame a texel last asked, [2] the frame a
//   ray last asked, [3] the cell's x, z (+ 32768, 16 bits each), [4] its y
//   (+ 32768), the face (3 bits from 16), the level (2 bits from 19; the
//   cell across the face in the level's cells, along it the Grid's), the
//   updates kept (8 bits from 24),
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
//   lights' list's upload they were taken with ([0].z; 0 not yet), [16] the
//   bounce the texels read (R11G11B10): [6] [7]'s blurred with its plane's
//   neighbours (texelgi.slang updateMain).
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

static const uint kGiWords = 17;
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

static const uint kGiHeader = 32u;
uint giSlotsAt() { return kGiHeader + giMaskOf() + 1u; }
uint giAt(uint s) { return giSlotsAt() + s * kGiWords; }
uint giCardAt(uint c) { return giAt(giMaskOf() + 1u) + c * 2u; }

float giCellMetres() { return kBlockMetres / float(kGridCells); }
// The world Grid cell p (metres) is in: block 0's are 0 .. kGridCells - 1.
int3 giCellOf(float3 p) { return int3(floor((p + 0.5 * kBlockMetres) / giCellMetres())); }
float3 giCellLow(int3 c) { return float3(c) * giCellMetres() - 0.5 * kBlockMetres; }

uint2 giKey(int3 c, uint face, uint level) {
  const uint3 k = uint3(c + 32768);
  const uint f = face | (level << 3);
  return uint2(texelHash(k, f, 0x6A09E667u), texelHash(k, f, 0x3C6EF372u) | 1u);
}

// --- Levels ---
static const uint kGiLevels = 3;
static const float kGiLevelBand = 0.8;  // of a level's span (in log3 of the distance): from here it blends into the next
float giLevelScale(uint level) { return level == 0u ? 1.0 : level == 1u ? 3.0 : 9.0; }
float giLevelMetres(uint level) { return giCellMetres() * giLevelScale(level); }
// The level at p (metres), fractional: 0 nearer than where level 1 starts / 3, k from there x 3^(k - 1).
float giLevelAt(float3 p) {
  const float d1 = asfloat(gi[7]);
  if (!(d1 > 0.0)) return 0.0;
  const float d = distance(p, float3(asfloat(gi[13]), asfloat(gi[14]), asfloat(gi[15])));
  return clamp(log2(max(d / d1, 1e-6)) * 0.63092975 + 1.0, 0.0, float(kGiLevels - 1u));
}
// The level a hit at p reads (the one its texels read most).
uint giLevelOf(float3 p) { return uint(floor(giLevelAt(p))); }
// The key cell of the patch of a face `face` holding p (metres, just behind the face): along the
// face's axis the Grid cell, across it the level's.
int3 giPatchOf(float3 p, uint face, uint level) {
  int3 c = int3(floor((p + 0.5 * kBlockMetres) / giLevelMetres(level)));
  c[face >> 1] = int(floor((p[face >> 1] + 0.5 * kBlockMetres) / giCellMetres()));
  return c;
}
// Its low corner (metres): across, the level's cell; along, the Grid cell's.
float3 giPatchLow(int3 c, uint face, uint level) {
  float3 low = float3(c) * giLevelMetres(level) - 0.5 * kBlockMetres;
  low[face >> 1] = float(c[face >> 1]) * giCellMetres() - 0.5 * kBlockMetres;
  return low;
}

// The face's axis and code (+x -x +y -y +z -z) its normal's longest axis gives.
uint giFaceOf(float3 n) {
  const float3 an = abs(n);
  const uint axis = an.x >= an.y && an.x >= an.z ? 0u : (an.y >= an.z ? 1u : 2u);
  return axis * 2u + (n[axis] < 0.0 ? 1u : 0u);
}

// A face's entry (its patch at the level: giPatchOf), or kGiNone.
uint giFind(int3 c, uint face, uint level = 0u) {
  const uint2 key = giKey(c, face, level);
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
uint giAsk(int3 c, uint face, uint by, uint level = 0u) {
  const uint2 key = giKey(c, face, level);
  for (uint i = 0u; i < kGiProbes; ++i) {
    const uint s = (key.x + i) & giMaskOf();
    const uint a = giAt(s);
    uint check = gi[a];
    if (check == 0u) {
      InterlockedCompareExchange(gi[a], 0u, key.y, check);
      if (check == 0u) {  // this thread put it in: its cell (read by the update, a later pass)
        gi[a + 3u] = uint(c.x + 32768) | (uint(c.z + 32768) << 16);
        gi[a + 4u] = uint(c.y + 32768) | (face << 16) | (level << 19);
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
// Its own mean (words 6, 7: the history), and the bounce the texels read (word 16: blurred with its neighbours).
float3 giBounceRaw(uint a) {
  const uint w6 = gi[a + 6u], w7 = gi[a + 7u];
  return float3(halfValue(w6 & 0xFFFFu), halfValue(w6 >> 16), halfValue(w7 & 0xFFFFu));
}
float3 giBounceOf(uint a) { return rgbValue(gi[a + 16u]); }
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
  const float3 ph = fieldWorld(o + d * h.t) - hn * (giCellMetres() * 0.25);
  const uint face = giFaceOf(hn), level = giLevelOf(ph);
  const uint s = giFind(giPatchOf(ph, face, level), face, level);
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
bool giBounceAtLevel(float3 c, float3 n, float3 nS, uint level, out float3 E, out float aoE) {
  E = float3(0.0, 0.0, 0.0);
  aoE = 1.0;
  const uint face = giFaceOf(n);
  const uint axis = face >> 1;
  const uint ua = axis == 0u ? 1u : 0u, va = axis == 2u ? 1u : 2u;
  const float g = giCellMetres();
  const int3 behind = giPatchOf(c - n * (g * 0.25), face, level);
  const float3 q = (c + 0.5 * kBlockMetres) / giLevelMetres(level) - 0.5;  // in the level's cells, from their middles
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
    const uint s = giFind(cell, face, level);
#else
    const uint s = giAsk(cell, face, 1u, level);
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

// The level its distance gives (giLevelAt), blended into the next over the
// last (1 - kGiLevelBand) of its span; one level alone the rest of the way, so
// a far texel asks for (and keeps) only the coarse entries. A level with
// nothing lit yet gives way to the other.
bool giBounceAt(float3 c, float3 n, float3 nS, out float3 E, out float aoE) {
  const float x = giLevelAt(c);
  const uint l0 = uint(floor(x));
  const float t = l0 + 1u < kGiLevels ? saturate((x - float(l0) - kGiLevelBand) / (1.0 - kGiLevelBand)) : 0.0;
  const bool ok0 = giBounceAtLevel(c, n, nS, l0, E, aoE);
  if (t <= 0.0) return ok0;
  float3 E1;
  float ao1;
  if (!giBounceAtLevel(c, n, nS, l0 + 1u, E1, ao1)) return ok0;
  if (!ok0) {
    E = E1, aoE = ao1;
    return true;
  }
  E = lerp(E, E1, t);
  aoE = lerp(aoE, ao1, t);
  return true;
}
