#pragma once
// --- Reading the box light (included by terrain.slang and sprite.slang) ---
//
// render/terrain.h has the layout: light cells, n a block, kept in bricks of
// one 3D texture (a block's cells with a cell of its neighbours' all round),
// a buffer giving each block's brick, and the grid in a uniform buffer.
// Set 0, bindings 0-2, and 6: in a world with glass, the sun's colour
// through it, laid out as the bricks are.

struct LightGrid {
  float4 origin;    // xyz the light cell coordinate of world 0 (minus), w cells a metre
  int4 blocks;      // xyz the region in blocks, w n
  int4 atlas;       // xyz bricks along the texture's axes, w a brick's texels a side (n + 2)
  float4 atlasInv;  // xyz one over the texture's size in texels; w 1 with the tint texture
};
// The bricks: r the sun, g the sky, b 1 at a surface cell (0 elsewhere), a
// above 0 near a cell where glass colours the sun (only there is boxTint read).
[[vk::binding(0, 0)]] Sampler3D<float4> boxLight;
[[vk::binding(1, 0)]] StructuredBuffer<uint> bricks;  // per block: its brick, or none
[[vk::binding(2, 0)]] ConstantBuffer<LightGrid> grid;
[[vk::binding(6, 0)]] Sampler3D<float4> boxTint;
// The lights (boxlight.slang lampMain): their list (lampcommon.slang has the
// layout) and their light, laid out as the bricks (rgb, a the level).
[[vk::binding(9, 0)]] StructuredBuffer<float4> lamps;
[[vk::binding(10, 0)]] Sampler3D<float4> lampLight;
#include "lampcommon.slang"

// A world point as light cell coordinates: cell centres on whole numbers.
float3 cellAt(float3 q) { return q * grid.origin.w - grid.origin.xyz; }

// Whether any light reaches near cell coordinates u (its reach and the
// filter's two cells): only then is the lights' texture read. A few ALU ops
// a light are cheaper than a 3D read a pixel on a phone.
bool lampNear(float3 u) {
  const int count = int(lamps[0].x);
  for (int i = 0; i < count; ++i) {
    const float3 d = lamps[1 + 2 * i].xyz - u;
    const float r = lamps[2 + 2 * i].w + 2.0;
    if (dot(d, d) < r * r) return true;
  }
  return false;
}

// Where the light at cell coordinates u is in the texture: in the brick of
// the block holding u, whose border has the neighbours' cells. False where
// there's none.
bool brickAt(float3 u, out float3 at) {
  at = float3(0.0, 0.0, 0.0);
  const int n = grid.blocks.w;
  const int3 b = int3(floor((u + 0.5) / float(n)));
  if (b.x < 0 || b.y < 0 || b.z < 0 || b.x >= grid.blocks.x || b.y >= grid.blocks.y || b.z >= grid.blocks.z) {
    return false;
  }
  const uint k = bricks[(b.z * grid.blocks.y + b.y) * grid.blocks.x + b.x];
  if (k == 0xFFFFFFFFu) return false;
  const uint X = uint(grid.atlas.x), Y = uint(grid.atlas.y);
  const float3 origin = float3(uint3(k % X, (k / X) % Y, k / (X * Y))) * float(grid.atlas.w);
  at = (origin + u - float3(b * n) + 1.5) * grid.atlasInv.xyz;
  return true;
}

// The light at cell coordinates u, filtered; 0 where there's none.
float4 lightAt(float3 u) {
  float3 at;
  return brickAt(u, at) ? boxLight.SampleLevel(at, 0.0) : float4(0.0, 0.0, 0.0, 0.0);
}

// The sun, sky and lights at a face at p, normal n (WebBXB gpu/boxlight.js
// boxLightAtTSL): read in the layer of cells in front of it, at their centres
// along n, and divided by how much of the blend was surface cells. Where none
// were (a slope's plane over a step), a cell further out. Off the region:
// unshadowed and open, and unlit by the lights. sun its colour through glass;
// lamp the lights' irradiance (no N.L: they light what sees them).
struct BoxLit {
  float3 sun;
  float sky;
  float3 lamp;
};
BoxLit boxLitAt(float3 p, float3 n, bool tint = true) {
  BoxLit out;
  out.sun = float3(1.0, 1.0, 1.0);
  out.sky = 1.0;
  out.lamp = float3(0.0, 0.0, 0.0);
  const float cell = 1.0 / grid.origin.w;
  float3 u = cellAt(p + n * (cell * 0.5));
  const float3 last = float3(grid.blocks.xyz * grid.blocks.w) - 0.5;
  if (any(u < -0.5) || any(u > last)) return out;
  float3 at;
  bool has = brickAt(u, at);
  float4 a = has ? boxLight.SampleLevel(at, 0.0) : float4(0.0, 0.0, 0.0, 0.0);
  if (a.b < 0.01) {
    u = cellAt(p + n * (cell * 1.5));
    has = brickAt(u, at);
    a = has ? boxLight.SampleLevel(at, 0.0) : float4(0.0, 0.0, 0.0, 0.0);
  }
  const float k = min(a.b * 100.0, 1.0) / max(a.b, 1e-3);
  out.sun = float3(a.r, a.r, a.r);
  if (tint && grid.atlasInv.w > 0.5 && a.a > 0.0 && has) out.sun = boxTint.SampleLevel(at, 0.0).rgb;
  out.sun *= k;
  out.sky = a.g * k;
  if (has && lamps[0].x > 0.5 && lampNear(u)) out.lamp = lampLight.SampleLevel(at, 0.0).rgb * (k * lamps[0].y);
  return out;
}
