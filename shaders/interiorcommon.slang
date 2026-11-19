// --- The interiors' lift, as the draws read it (render/terrain.h, world/interior.h) ---
//
// Set 0, binding 7: a byte per cell of the mask round the player (64 x 32 x
// 64, x fastest), how far it's lifted, 0..255; then a byte per column of the
// mask (64 x 64), 255 inside the building. Outside the mask: not lifted, not
// inside. The draws push the mask's origin (its cell 0, block coordinates)
// and how dark outside the building goes.

#include "scale.slang"
[[vk::binding(7, 0)]] StructuredBuffer<uint> liftMask;

static const int3 kMaskDims = int3(64, 32, 64);
static const uint kMaskCells = 64u * 32u * 64u;

uint maskByte(uint i) { return (liftMask[i >> 2] >> ((i & 3u) * 8u)) & 255u; }

// How far block cell `cell` is lifted, 0..1.
float liftAt(int3 cell, float3 origin) {
  const int3 l = cell - int3(origin);
  if (any(l < 1) || any(l > kMaskDims - 2)) return 0.0;
  return float(maskByte(uint(l.x + kMaskDims.x * (l.y + kMaskDims.y * l.z)))) / 255.0;
}

float insideColumn(int2 c) {
  if (any(c < 0) || any(c >= kMaskDims.xz)) return 0.0;
  return float(maskByte(kMaskCells + uint(c.x + kMaskDims.x * c.y))) / 255.0;
}

// The share of the building's inside at world point p, blended between
// column centres, so the dark comes in over a column at the walls.
float insideAt(float3 p, float3 origin) {
  const float2 u = p.xz / kBlockMetres - origin.xz;
  const int2 b = int2(floor(u));
  const float2 f = u - float2(b);
  return lerp(lerp(insideColumn(b), insideColumn(b + int2(1, 0)), f.x),
              lerp(insideColumn(b + int2(0, 1)), insideColumn(b + int2(1, 1)), f.x), f.y);
}

// The colour's share left at p: outside the building, less by `dark`.
float outsideShade(float3 p, float3 origin, float dark) {
  return dark > 0.0 ? 1.0 - dark * (1.0 - insideAt(p, origin)) : 1.0;
}
