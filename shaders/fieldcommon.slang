#pragma once

// --- The field's march (render/field.h marchField, line for line) ---
//
// The field is occupancy in a shallow brick map: a tile's entry is its first
// brick, then kFieldWords u32s of the bricks stored, then as many of the
// bricks full; a stored brick is 16 u32s, voxel (x, y, z) bit x + b (y + b z).
// Then the Grid cells holding leaves (a bit each), which dim a march; then
// its first brick in the distance band and the band's mask (render/field.h):
// 4 bits a voxel, the distance to the nearest solid voxel, for the cone.
// fieldTiles starts with a header of kFieldHeader u32s (render/field_pass.cpp
// writes it): the origin (metres, local voxel 0's low corner) and a voxel's
// side, the region in tiles, a voxel's length of leaves as extinction, the
// sun's cone on or off and its radius, where the band's bricks start in
// fieldBricks (after the solid ones), the penumbra's widest (voxels). Coordinates are the field's local voxels;
// the including shader declares fieldTiles and fieldBricks
// (StructuredBuffer<uint>) before including this. After the tiles, each tile
// column's top (local tile y, -1 empty: int), x fastest; then each group's of
// kFieldGroup x kFieldGroup columns.
#include "scale.slang"

static const uint kFieldHeader = 16;
static const int kFieldGroup = 4;
static const int kFieldBand = 15;  // render/field.h

struct FieldHit {
  bool hit;
  float t;
  int3 voxel;
  int axis;  // the face's axis it came in through; -1: it started inside
  int steps;
  bool full;  // a full brick's voxel
  float pass;  // what the leaves crossed let through
  float vis;   // the cone's: min (d - 1/2) / (R t) over the band's voxels it crossed
  float visT;  // the t it was least at (the blocker, for the penumbra's width there); at a hit, t
};

bool fieldBit(uint word, int i) { return ((word >> uint(i & 31)) & 1u) != 0; }

// Leaves the box lo..hi (voxels, inclusive): t, v and axis to the first voxel past it.
void fieldLeave(float3 o, float3 d, float3 inv, int3 lo, int3 hi, inout float t, inout int3 v, inout int axis) {
  float best = 3.4e38;
  int ax = 0;
  [unroll] for (int a = 0; a < 3; ++a) {
    if (d[a] == 0.0) continue;
    const float ta = (float(d[a] > 0.0 ? hi[a] + 1 : lo[a]) - o[a]) * inv[a];
    if (ta < best) {
      best = ta;
      ax = a;
    }
  }
  t = best;
  [unroll] for (int a = 0; a < 3; ++a) {
    if (a != ax) v[a] = clamp(int(floor(o[a] + d[a] * t)), lo[a], hi[a]);
  }
  v[ax] = d[ax] > 0.0 ? hi[ax] + 1 : lo[ax] - 1;
  axis = ax;
}

// From o along d (local voxels), at most maxT along it and maxSteps steps.
// tiles: the region's size in tiles.
FieldHit fieldMarch(float3 o, float3 d, float maxT, int maxSteps, int3 tiles, float coneR) {
  FieldHit h;
  h.hit = false;
  h.t = 0;
  h.voxel = int3(0);
  h.axis = -1;
  h.steps = 0;
  h.full = false;
  h.pass = 1.0;
  h.vis = 1.0;
  h.visT = 1.0e30;
  const int G = kGridCells;
  const int LW = (G * G * G + 31) / 32;
  const int F = kFieldVoxels, b = kFieldBrick, n = kFieldBricks, W = kFieldWords, S = 2 + 3 * kFieldWords + LW;
  const int DM = 2 + 2 * W + LW;  // the band's mask in an entry; its first brick just before
  const bool cone = coneR > 0.0;
  const float capR = asfloat(fieldTiles[11]);  // the penumbra's widest, voxels (render/field.h kSunPenumbraCap)
  const uint distAt = fieldTiles[10];
  const int gs = F / G;
  const float k = asfloat(fieldTiles[7]);  // a voxel's length of leaves
  const int3 D = tiles * F;
  const float3 inv = float3(d.x != 0.0 ? 1.0 / d.x : 0.0, d.y != 0.0 ? 1.0 / d.y : 0.0, d.z != 0.0 ? 1.0 / d.z : 0.0);
  // Clipped to the region.
  float t0 = 0, t1 = maxT;
  int axis = -1;
  [unroll] for (int a = 0; a < 3; ++a) {
    if (d[a] == 0.0) {
      if (o[a] < 0.0 || o[a] >= float(D[a])) return h;
      continue;
    }
    float ta = (0.0 - o[a]) * inv[a], tb = (float(D[a]) - o[a]) * inv[a];
    if (ta > tb) {
      const float s = ta;
      ta = tb;
      tb = s;
    }
    if (ta > t0) {
      t0 = ta;
      axis = a;
    }
    t1 = min(t1, tb);
  }
  if (t0 > t1) return h;
  int3 v = clamp(int3(floor(o + d * t0)), int3(0), D - 1);
  if (axis >= 0) v[axis] = d[axis] > 0.0 ? 0 : D[axis] - 1;
  float t = t0;
  for (; h.steps < maxSteps; ++h.steps) {
    if (t > maxT || any(v < 0) || any(v >= D)) return h;
    const int3 tile = v / F;
    const uint e = kFieldHeader + uint(((tile.z * tiles.y + tile.y) * tiles.x + tile.x) * S);
    uint anyBits = 0, leafBits = 0;
    const bool reading = cone;
    if (reading) {
      for (int w = 0; w < W; ++w) anyBits |= fieldTiles[e + uint(DM + w)];
    }
    for (int w = 0; w < 2 * W; ++w) anyBits |= fieldTiles[e + 1 + uint(w)];
    for (int w = 0; w < LW; ++w) leafBits |= fieldTiles[e + 1 + uint(2 * W + w)];
    if ((anyBits | leafBits) == 0) {
      // Above its group's top: the group, up to the region's, in one step;
      // above its column's, the column.
      const uint tops = kFieldHeader + uint(tiles.x * tiles.y * tiles.z * S);
      const int2 g = tile.xz / kFieldGroup;
      const int groupsX = (tiles.x + kFieldGroup - 1) / kFieldGroup;
      const int groupTop = int(fieldTiles[tops + uint(tiles.x * tiles.z + g.y * groupsX + g.x)]);
      int3 lo = tile * F, hi = lo + F - 1;
      if (tile.y > groupTop) {
        lo = int3(g.x * kFieldGroup * F, (groupTop + 1) * F, g.y * kFieldGroup * F);
        hi = int3(min(lo.x + kFieldGroup * F, D.x) - 1, D.y - 1, min(lo.z + kFieldGroup * F, D.z) - 1);
      } else {
        const int top = int(fieldTiles[tops + uint(tile.z * tiles.x + tile.x)]);
        if (tile.y > top) {
          lo.y = (top + 1) * F;
          hi.y = D.y - 1;
        }
      }
      fieldLeave(o, d, inv, lo, hi, t, v, axis);
      continue;
    }
    const int3 inTile = v - tile * F;
    const int3 bc = inTile / b;
    const int bi = bc.x + n * (bc.y + n * bc.z);
    const int3 gc = inTile / gs;
    const int gi = gc.x + G * (gc.y + G * gc.z);
    const bool leafy = leafBits != 0 && fieldBit(fieldTiles[e + 1 + uint(2 * W + (gi >> 5))], gi);
    const float tIn = t;
    float jump = 0.0;  // the band's room ahead: sphere traced past it
    const bool full = fieldBit(fieldTiles[e + 1 + uint(W + (bi >> 5))], bi);
    bool hit = full;
    const bool band = reading && fieldBit(fieldTiles[e + uint(DM + (bi >> 5))], bi);
    if (!full) {
      const uint storedWord = fieldTiles[e + 1 + uint(bi >> 5)];
      if (!fieldBit(storedWord, bi) && !band) {
        // The brick, and in a tile with leaves the Grid cell too: alike all through.
        int3 lo = tile * F + bc * b, hi = lo + b - 1;
        if (leafBits != 0) {
          lo = max(lo, tile * F + gc * gs);
          hi = min(hi, tile * F + gc * gs + gs - 1);
        }
        fieldLeave(o, d, inv, lo, hi, t, v, axis);
        if (leafy) {
          h.pass *= exp(-k * (t - tIn));
          if (h.pass < 1e-3) return h;
        }
        continue;
      }
      const int3 inBrick = inTile - bc * b;
      const int vb = inBrick.x + b * (inBrick.y + b * inBrick.z);
      if (fieldBit(storedWord, bi)) {
        uint index = fieldTiles[e];
        for (int w = 0; w < (bi >> 5); ++w) index += countbits(fieldTiles[e + 1 + uint(w)]);
        index += countbits(storedWord & ((1u << uint(bi & 31)) - 1u));
        hit = fieldBit(fieldBricks[index * 16u + uint(vb >> 5)], vb);
      }
      if (band && !hit && t >= 1.0) {
        // The cone: how much room there is beside the ray here, over its width.
        const uint maskWord = fieldTiles[e + uint(DM + (bi >> 5))];
        uint index = fieldTiles[e + uint(DM - 1)];
        for (int w = 0; w < (bi >> 5); ++w) index += countbits(fieldTiles[e + uint(DM + w)]);
        index += countbits(maskWord & ((1u << uint(bi & 31)) - 1u));
        const uint word = fieldBricks[distAt + index * 64u + uint(vb >> 3)];
        const float dist = float((word >> uint((vb & 7) * 4)) & 15u);
        const float cv = max(dist - 0.5, 0.0) / min(coneR * t, capR);
        if (cv < h.vis) {
          h.vis = cv;
          h.visT = t;
        }
        // Nothing solid within dist - 2.5 of anywhere in this voxel (the
        // distance is centre to centre, rounded): jump that far, as WebBXB's
        // sphere trace did. Not through leaves (the distances don't see them).
        if (dist >= 4.0 && leafBits == 0u) jump = dist - 2.5;
        if (h.vis <= 0.0) {
          h.hit = true;
          h.t = t;
          h.voxel = v;
          h.axis = axis;
          return h;
        }
      }
    }
    if (hit) {
      h.hit = true;
      h.t = t;
      h.voxel = v;
      h.axis = axis;
      h.full = full;
      h.vis = 0.0;
      h.visT = t;
      return h;
    }
    if (jump > 0.0) {
      t += jump;
      v = int3(floor(o + d * t));
      axis = -1;
    } else {
      fieldLeave(o, d, inv, v, v, t, v, axis);
    }
    if (leafy) {
      h.pass *= exp(-k * (t - tIn));
      if (h.pass < 1e-3) return h;
    }
  }
  return h;
}

// --- The sun through the field, at a texel ---
//
// p: the texel's centre on its face (texelCentre), n the face's normal, L
// toward the sun. The header's mode (word 8, FieldPass::setSun): 0 one hard
// ray; 1 WebBXB's cone, one ray widened over the sun's disc (the room beside
// it in the distance band over the cone's width, so the penumbra grows with
// the distance to what casts it); 2 hard rays jittered over the disc and the
// texel, kSunRays of them averaged, the same pattern at every texel: the
// texel cache (texelsun.slang) fires them a world tick and keeps them for the
// frames between, anything else fires them every frame.
// Word 9: tan of half the sun's angle. What gets through: 0 behind anything
// solid, the leaves' share through them, times the cone's.

static const uint kSunRays = 9;  // a 3 x 3 grid (fieldSunJitter)

float3 fieldLocal(float3 p) {
  const float voxel = asfloat(fieldTiles[3]);
  return (p - float3(asfloat(fieldTiles[0]), asfloat(fieldTiles[1]), asfloat(fieldTiles[2]))) / voxel;
}

int3 fieldTileCount() { return int3(int(fieldTiles[4]), int(fieldTiles[5]), int(fieldTiles[6])); }

// From half a voxel off the face (a slope's plane, a voxel: its steps are inscribed under it).
float3 fieldSunOrigin(float3 p, float3 n) {
  const float3 an = abs(n);
  const bool axial = max(an.x, max(an.y, an.z)) > 0.99;
  return fieldLocal(p) + n * (axial ? 0.5 : 1.0);
}

// --- The sun map: the far half of the sun's shadow (render/terrain_sunmap.cpp; WebBXB core/sunmap.js) ---
//
// A depth map from the sun: each texel how far along the sun (s, metres over
// a base) the first surface it meets is, 0 nothing; its texels two field
// voxels. A receiver on it marches to the reach (fieldSunReach: where the
// ray leaves the field) and fades its march out over the last 3%; the map
// counts the blockers past where that fade starts, fading them in.
// Softened as the cone is: a search for the blockers' mean distance, then a
// grid of bilinear taps over the penumbra (R times that, capped as the
// cone's), at most side x side, the receiver's own box filter read 1 - 2f
// (the penumbra outside the edge, as the cone's). Bindings 21 (the depth,
// a nearest sampler for gathers) and 22 (its numbers below), declared here:
// only the shaders that call fieldSun read them.
[[vk::binding(21, 0)]] Sampler2D<float> sunMapDepth;
[[vk::binding(22, 0)]] StructuredBuffer<uint> sunMapParams;  // terrain_sunmap.cpp kSunMapWords

// The words: 0-15 the view's rows; 16-18 the sun it was drawn for; 19 the
// base; 20 its size, texels; 21 a texel, metres; 22 half its side, metres;
// 23 on; 24 the softening grid's widest side (0 one hard tap); 25 where the
// march's fade starts, a share of the reach; 26 the penumbra's widest, metres.
float sunMapF(uint i) { return asfloat(sunMapParams[i]); }
static const float kSunMapTapSpacing = 1.5;   // the widest apart its taps are, texels
static const int kSunMapMaxSide = 8;
static const int kSunMapSearch = 4;

// How far a march from p goes toward the sun, and where the map takes over.
struct SunReach {
  float maxT, from, span;  // voxels: the march's end, its fade's start and length
  float fromM, spanM;      // the same in metres, for the map
  bool map;
  float2 px;               // where p is on the map, texels
};

// The far part's occlusion of four depths (one gather) at receiver depth sp.
float4 sunMapOcc(float4 d, float sp, SunReach r) { return saturate((d - sp - r.fromM) / r.spanM); }

// A bilinear tap at q (texels): its four texels' occlusions, blended.
float sunMapTap(float2 q, float sp, SunReach r) {
  const float size = sunMapF(20);
  const float2 g = q - 0.5;
  const float2 f = frac(g);
  const float4 o = sunMapOcc(sunMapDepth.Gather((floor(g) + 1.0) / size), sp, r);
  // Gather's order: w (0, 0), z (1, 0), x (0, 1), y (1, 1).
  return lerp(lerp(o.w, o.z, f.x), lerp(o.x, o.y, f.x), f.y);
}

// The far half's visibility at p (1 lit).
float sunMapFar(float3 p, SunReach r, bool hard) {
  const float sp = dot(p, float3(sunMapF(16), sunMapF(17), sunMapF(18))) - sunMapF(19);
  const int side = hard ? 0 : int(sunMapParams[24]);
  if (side <= 0) return 1.0 - sunMapTap(r.px, sp, r);
  const float size = sunMapF(20), texel = sunMapF(21), cap = sunMapF(26), coneR = asfloat(fieldTiles[9]);
  // Where the blockers are: their mean distance over the widest penumbra.
  const float search = cap / texel;
  float sum = 0.0, count = 0.0;
  for (int i = 0; i < kSunMapSearch; ++i) {
    for (int j = 0; j < kSunMapSearch; ++j) {
      const float2 at = (float2(float(i), float(j)) + 0.5) / float(kSunMapSearch) * 2.0 - 1.0;
      const float b = sunMapDepth.SampleLevel((r.px + at * search) / size, 0.0) - sp;
      if (b > r.fromM) {
        sum += b;
        count += 1.0;
      }
    }
  }
  if (count == 0.0) return 1.0 - sunMapTap(r.px, sp, r);  // a lone edge between the search's taps
  // Blockers all round, as far as the widest penumbra: inside the shadow.
  if (count == float(kSunMapSearch * kSunMapSearch)) return 1.0 - sunMapTap(r.px, sp, r);
  // The grid this penumbra needs: enough taps that none is more than
  // kSunMapTapSpacing from the next, up to side; past that they spread.
  const float want = max(min(coneR * sum / count, cap) / texel, 0.5);
  const float g = clamp(ceil(want * 2.0 / kSunMapTapSpacing), 1.0, float(side));
  float occ = 0.0;
  for (int i = 0; i < kSunMapMaxSide; ++i) {
    for (int j = 0; j < kSunMapMaxSide; ++j) {
      if (float(i) >= g || float(j) >= g) continue;
      const float2 cell = (float2(float(i), float(j)) + 0.5) / g * 2.0 - 1.0;
      occ += sunMapTap(r.px + cell * want, sp, r);
    }
  }
  return saturate(1.0 - occ / (g * g) * 2.0);
}

// The reach (WebBXB's sunSoftReach): as far as the ray stays in the field,
// whose march is the finer, so the map counts only what the field doesn't
// hold and nearly every shadow in view is the march's; the march skips the
// air above the tops, so a long reach costs little. A receiver outside the field marches kSunMapMinReach for its
// contact shadows, never less, so none reads its own surface in the map.
static const float kSunMapMinReach = 1.5;
SunReach fieldSunReach(float3 p) {
  SunReach r;
  r.maxT = 1.0e6;
  r.from = r.fromM = 1.0e30;
  r.span = r.spanM = 1.0;
  r.map = false;
  r.px = float2(0.0, 0.0);
  if (sunMapParams[23] == 0u) return r;
  const float4 P = float4(p, 1.0);
  const float2 ndc = float2(dot(float4(sunMapF(0), sunMapF(1), sunMapF(2), sunMapF(3)), P),
                            dot(float4(sunMapF(4), sunMapF(5), sunMapF(6), sunMapF(7)), P));
  if (abs(ndc.x) >= 1.0 || abs(ndc.y) >= 1.0) return r;
  r.map = true;
  r.px = (ndc * 0.5 + 0.5) * sunMapF(20);
  // Where the ray toward the sun leaves the field (0 when p is outside it).
  const float voxel = asfloat(fieldTiles[3]);
  const float3 L = float3(sunMapF(16), sunMapF(17), sunMapF(18));
  const float3 o = fieldLocal(p), hiB = float3(fieldTileCount() * kFieldVoxels);
  float exitT = 1.0e9;
  [unroll] for (int a = 0; a < 3; ++a) {
    if (abs(L[a]) > 1e-5) exitT = min(exitT, ((L[a] > 0.0 ? hiB[a] : 0.0) - o[a]) / L[a]);
  }
  const bool inside = all(o >= 0.0) && all(o < hiB);
  const float reach = max(inside ? exitT * voxel : 0.0, kSunMapMinReach);
  r.fromM = reach * sunMapF(25);
  r.spanM = max(reach - r.fromM, 1e-3);
  r.maxT = reach / voxel;
  r.from = r.fromM / voxel;
  r.span = r.spanM / voxel;
  return r;
}

// The far part at p: the map's, or 1 off it (the march went all the way).
// hard: one tap (sun_shadow hard).
float fieldSunFar(SunReach r, float3 p, bool hard = false) { return r.map ? sunMapFar(p, r, hard) : 1.0; }

// The march's part from o along L (cone radius coneR, 0 a ray), to the reach.
float fieldSunNearHit(FieldHit h, SunReach r) {
  if (h.hit) return saturate((h.t - r.from) / r.span);
  return h.pass * lerp(saturate(h.vis), 1.0, saturate((h.visT - r.from) / r.span));
}
float fieldSunNear(float3 o, float3 L, float coneR, SunReach r) {
  const int3 tiles = fieldTileCount();
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  return fieldSunNearHit(fieldMarch(o, L, r.maxT, steps, tiles, coneR), r);
}

// The cone at a texel, near and far, and how much its shadow may blend with
// its neighbours' (texelsun.slang blendMain): none where the penumbra is
// under a texel wide at its blocker (contact: kept hard), all from 3 texels.
float fieldSunCone(float3 p, float3 n, float3 L, out float soft) {
  const int3 tiles = fieldTileCount();
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const float R = asfloat(fieldTiles[9]);
  const SunReach r = fieldSunReach(p);
  const FieldHit h = fieldMarch(fieldSunOrigin(p, n), L, r.maxT, steps, tiles, R);
  const float near = fieldSunNearHit(h, r);
  const float width = min(R * h.visT, asfloat(fieldTiles[11])) * asfloat(fieldTiles[3]);  // metres
  soft = near < 1.0 ? saturate((width - kTexelMetres) / (2.0 * kTexelMetres)) : 1.0;
  return near > 0.0 ? near * fieldSunFar(r, p) : 0.0;
}

// Ray i of kSunRays at a texel, the same at every texel: the centres of a
// 3 x 3 grid over the square round the sun's disc and over the texel (-1..1
// across), the ray toward that point of the disc's square (its corners 0.94
// of the radius out) from that point of the texel.
float2 fieldSunJitter(uint i) { return (float2(float(i % 3u), float(i / 3u)) - 1.0) * (2.0 / 3.0); }

// Its near part (fieldSunNear): the far part is the texel's, once (fieldSunFar).
float fieldSunRay(float3 p, float3 n, float3 L, uint i) {
  const float R = asfloat(fieldTiles[9]);
  const float2 q = fieldSunJitter(i);
  const float3 u = normalize(cross(L, abs(L.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
  const float3 w = cross(L, u);
  const float3 d = normalize(L + (u * q.x + w * q.y) * R);
  const float3 t1 = normalize(cross(n, abs(n.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
  const float3 t2 = cross(n, t1);
  return fieldSunNear(fieldSunOrigin(p + (t1 * q.x + t2 * q.y) * (0.5 * kTexelMetres), n), d, 0.0, fieldSunReach(p));
}

// The sun at p, near and far, whichever the mode.
float fieldSun(float3 p, float3 n, float3 L) {
  const uint mode = fieldTiles[8];
  if (mode == 1u) {
    float soft;
    return fieldSunCone(p, n, L, soft);
  }
  const SunReach r = fieldSunReach(p);
  float near;
  if (mode == 2u) {
    float sum = 0.0;
    for (uint i = 0u; i < kSunRays; ++i) sum += fieldSunRay(p, n, L, i);
    near = sum / float(kSunRays);
  } else {
    near = fieldSunNear(fieldSunOrigin(p, n), L, 0.0, r);
  }
  return near > 0.0 ? near * fieldSunFar(r, p, mode == 0u) : 0.0;
}
