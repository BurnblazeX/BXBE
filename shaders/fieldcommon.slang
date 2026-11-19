#pragma once

// --- The field's march (render/field.h marchField, line for line) ---
//
// The field is occupancy in a shallow brick map: a tile's entry is its first
// brick, then kFieldWords u32s of the bricks stored, then as many of the
// bricks full; a stored brick is 16 u32s, voxel (x, y, z) bit x + b (y + b z).
// Coordinates are the field's local voxels; the including shader declares
// fieldTiles and fieldBricks (StructuredBuffer<uint>) before including this.
#include "scale.slang"

struct FieldHit {
  bool hit;
  float t;
  int3 voxel;
  int axis;  // the face's axis it came in through; -1: it started inside
  int steps;
  bool full;  // a full brick's voxel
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
FieldHit fieldMarch(float3 o, float3 d, float maxT, int maxSteps, int3 tiles) {
  FieldHit h;
  h.hit = false;
  h.t = 0;
  h.voxel = int3(0);
  h.axis = -1;
  h.steps = 0;
  h.full = false;
  const int F = kFieldVoxels, b = kFieldBrick, n = kFieldBricks, W = kFieldWords, S = 1 + 2 * kFieldWords;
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
    const uint e = uint(((tile.z * tiles.y + tile.y) * tiles.x + tile.x) * S);
    uint anyBits = 0;
    for (int w = 0; w < 2 * W; ++w) anyBits |= fieldTiles[e + 1 + uint(w)];
    if (anyBits == 0) {
      const int3 lo = tile * F;
      fieldLeave(o, d, inv, lo, lo + F - 1, t, v, axis);
      continue;
    }
    const int3 inTile = v - tile * F;
    const int3 bc = inTile / b;
    const int bi = bc.x + n * (bc.y + n * bc.z);
    const bool full = fieldBit(fieldTiles[e + 1 + uint(W + (bi >> 5))], bi);
    bool hit = full;
    if (!full) {
      const uint storedWord = fieldTiles[e + 1 + uint(bi >> 5)];
      if (!fieldBit(storedWord, bi)) {
        const int3 lo = tile * F + bc * b;
        fieldLeave(o, d, inv, lo, lo + b - 1, t, v, axis);
        continue;
      }
      uint index = fieldTiles[e];
      for (int w = 0; w < (bi >> 5); ++w) index += countbits(fieldTiles[e + 1 + uint(w)]);
      index += countbits(storedWord & ((1u << uint(bi & 31)) - 1u));
      const int3 inBrick = inTile - bc * b;
      const int vb = inBrick.x + b * (inBrick.y + b * inBrick.z);
      hit = fieldBit(fieldBricks[index * 16u + uint(vb >> 5)], vb);
    }
    if (hit) {
      h.hit = true;
      h.t = t;
      h.voxel = v;
      h.axis = axis;
      h.full = full;
      return h;
    }
    fieldLeave(o, d, inv, v, v, t, v, axis);
  }
  return h;
}
