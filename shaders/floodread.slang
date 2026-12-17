#pragma once
// --- Reading the flood (Tier C's GI; shaders/floodcells.slang has the layout) ---
#include "floodcells.slang"
[[vk::binding(32, 0)]] Sampler3D<float4> floodLight;
[[vk::binding(33, 0)]] StructuredBuffer<uint> floodCells;

static const float kFloodEdge = 3.0;  // cells at the grid's sides over which it gives way to what's without it

bool floodOn() { return floodCells[0] != 0u; }

// At a face at p, normal n: sky the share of the open sky that gets there (by
// its way in, what it scattered off on the way too), bounce the irradiance of
// the light come round off other surfaces. near how much to take it (0 past
// the grid).
// Read half a cell off the face, filtered; but not across a face of its cell
// that's shut: the light on a wall's other side would come through it.
float floodAt(float3 p, float3 n, out float sky, out float3 bounce) {
  sky = 1.0;
  bounce = float3(0.0, 0.0, 0.0);
  const int3 dims = int3(int(floodCells[1]), int(floodCells[2]), int(floodCells[3]));
  const float perMetre = asfloat(floodCells[7]);
  const float3 g = (p - float3(asfloat(floodCells[4]), asfloat(floodCells[5]), asfloat(floodCells[6]))) * perMetre;
  const float3 size = float3(dims);
  const float3 side = min(g, size - g);
  const float near = saturate((min(side.x, min(side.y, side.z)) - 0.5) / kFloodEdge);
  if (near <= 0.0) return 0.0;
  const float3 air = g + n * 0.1;  // in the air before the face
  const int3 c = clamp(int3(floor(air)), int3(0, 0, 0), dims - 1);
  const uint flags = floodCells[kFloodHeader + uint((c.z * dims.y + c.y) * dims.x + c.x) * kFloodWords + 1u] >> 24;
  float3 s = g + n * 0.5;
  const float3 mid = float3(c) + 0.5;
  for (int a = 0; a < 3; ++a) {
    if ((flags & (2u << uint(2 * a))) != 0u) s[a] = min(s[a], mid[a]);
    if ((flags & (4u << uint(2 * a))) != 0u) s[a] = max(s[a], mid[a]);
  }
  s = clamp(s, float3(0.5, 0.5, 0.5), size - 0.5);
  const float3 scale = 1.0 / float3(size.x, size.y, 3.0 * size.z);
  const float4 A = floodLight.SampleLevel(s * scale, 0.0);
  const float4 B = floodLight.SampleLevel(float3(s.x, s.y, s.z + size.z) * scale, 0.0);
  const float4 C = floodLight.SampleLevel(float3(s.x, s.y, s.z + 2.0 * size.z) * scale, 0.0);
  if (A.w < 0.02) return 0.0;  // all wall
  const float k = 1.0 / A.w;
  // The light that lands on the face travels against its normal.
  const float3 q = n * n;
  const float x = n.x > 0.0 ? A.y * asfloat(floodCells[9]) : A.x * asfloat(floodCells[8]);
  const float y = n.y > 0.0 ? B.x * asfloat(floodCells[11]) : A.z * asfloat(floodCells[10]);
  const float z = n.z > 0.0 ? B.z * asfloat(floodCells[13]) : B.y * asfloat(floodCells[12]);
  sky = saturate((q.x * x + q.y * y + q.z * z) * k);
  bounce = C.rgb * (k / 6.0 * asfloat(floodCells[14]));
  return near;
}
