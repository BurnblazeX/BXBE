#pragma once
#include "scale.slang"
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
// layout) and their light, laid out as the bricks in the lower half of its
// layers, and past the sprites and rigs too in the upper (lampCardMain).
[[vk::binding(9, 0)]] StructuredBuffer<float4> lamps;
[[vk::binding(10, 0)]] Sampler3D<float4> lampLight;
#include "lampcommon.slang"
#include "floodread.slang"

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

// Shadow edges: the cells' sun is a 25 cm grid, and the filtered read draws
// a shadow edge across it as stairs, blurred. Where the four cells the read
// blends at a flat face differ, its blend is sharpened about the middle of
// their range: the blend's middle runs straight across a staircase (a step a
// cell is a diagonal), so the edge is a line, crisp over kEdgeSoft of a cell
// each side. Read at texel centres, it stays texel-locked. Even reads (lit,
// shadowed, or evenly part lit through glass or smoke) are left as they are.
static const float kEdgeSoft = 0.25;
float sharpenSun(float v, float3 u, float3 at, float3 n) {
  if (v <= 0.002 || v >= 0.998) return v;  // even: no edge to find
  const float3 an = abs(n);
  if (max(an.x, max(an.y, an.z)) < 0.99) return v;  // a slope's plane: as it is
  const int axis = an.x >= an.y && an.x >= an.z ? 0 : (an.y >= an.z ? 1 : 2);
  const int t1 = axis == 0 ? 1 : 0, t2 = axis == 2 ? 1 : 2;
  float3 f = u - floor(u);
  f[axis] = 0.0;
  const float3 base = at - f * grid.atlasInv.xyz;  // the first of the four cells' centres
  float lo = 2.0, hi = -1.0;
  for (int k = 0; k < 4; ++k) {
    float3 o = float3(0.0, 0.0, 0.0);
    o[t1] = float(k & 1);
    o[t2] = float(k >> 1);
    const float4 c = boxLight.SampleLevel(base + o * grid.atlasInv.xyz, 0.0);
    if (c.b < 0.5) continue;  // not a surface cell: not in the blend
    const float r = c.r / c.b;
    lo = min(lo, r);
    hi = max(hi, r);
  }
  if (hi - lo < 0.05) return v;
  const float t = smoothstep(0.5 - kEdgeSoft, 0.5 + kEdgeSoft, saturate((v - lo) / (hi - lo)));
  return lo + (hi - lo) * t;
}

// The sun, sky and lights at a face at p, normal n (WebBXB gpu/boxlight.js
// boxLightAtTSL): read in the layer of cells in front of it, at their centres
// along n, and divided by how much of the blend was surface cells. Where none
// were (a slope's plane over a step), a cell further out. Off the region:
// unshadowed and open, and unlit by the lights. sun its colour through glass;
// lamp the lights' irradiance (no N.L: they light what sees them), past the
// blocks, and with lampShadows past the sprites and rigs (not for a rig's or a
// sprite's own light: their feet are in their own shadow).
struct BoxLit {
  float3 sun;
  float sky;
  float3 lamp;
  float3 bounce;  // off other surfaces: the flood's (Tier C's GI), else none
};
BoxLit boxLitAt(float3 p, float3 n, bool tint = true, bool sharpen = true, bool lampShadows = false) {
  BoxLit out;
  out.sun = float3(1.0, 1.0, 1.0);
  out.sky = 1.0;
  out.lamp = float3(0.0, 0.0, 0.0);
  out.bounce = float3(0.0, 0.0, 0.0);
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
  const float sunV = has && sharpen ? sharpenSun(a.r * k, u, at, n) : a.r * k;
  out.sun = float3(sunV, sunV, sunV) / max(k, 1e-6);
  if (tint && grid.atlasInv.w > 0.5 && a.a > 0.0 && has) out.sun = boxTint.SampleLevel(at, 0.0).rgb;
  out.sun *= k;
  out.sky = a.g * k;
  if (has && lamps[0].x > 0.5 && lampNear(u)) {
    // (A brick's border keeps the filter in its half.)
    const float3 to = float3(at.xy, (at.z + (lampShadows ? 1.0 : 0.0)) * 0.5);
    out.lamp = lampLight.SampleLevel(to, 0.0).rgb * (k * lamps[0].y);
  }
  // The flood: the sky that came round corners as well as what the cell's
  // walks see straight, and the bounce.
  if (floodOn()) {
    float sky;
    float3 bounce;
    const float near = floodAt(p, n, sky, bounce);
    out.sky = lerp(out.sky, max(out.sky, sky), near);
    out.bounce = bounce * near;
  }
  return out;
}
