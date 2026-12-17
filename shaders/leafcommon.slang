#pragma once

// --- The trees' leaves: how a crown sways, and a leaf face's texels (leaves.slang has the why) ---
//
// Shared by the leaves' draw and BXSS's resolve (bxss.slang), which finds the
// texel a full-size pixel is on.

#include "windcommon.slang"

// The look (WebBXB DEFAULT_LEAVES).
static const float kSway = 0.06, kSpeed = 1.6, kWaveLength = 6.0, kClump = 4.0;
static const float kCutout = 0.65, kHideRadius = 2.5;

// Where the sway moves a corner at rest position r at time (seconds): smooth in r, so shared corners move together.
float3 leafSway(float3 r, float time) {
  const float turn = 6.2831853;
  const float2 w = windDir();
  const float along = dot(r.xz, w) * turn / kWaveLength;
  const float across = dot(r.xz, float2(-w.y, w.x)) * turn / (kWaveLength * 1.7);
  const float t = time * kSpeed;
  const float push = sin(t - along) * 0.5 + 0.5;
  const float flutter = sin(t * 1.9 - along * 1.3 + across) * 0.35;
  const float lift = sin(t * 1.3 - along + r.y * 0.9) * 0.25;
  return float3(w.x * push - w.y * flutter, lift, w.y * push + w.x * flutter) * (kSway * windStrength());
}

// lowbias32: every input bit reaches every output bit.
uint mix32(uint h) {
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  return h ^ (h >> 16);
}
// A point in the unit square for lattice cell v of face plane s: exact integers in, no sin().
float2 hash2(int2 v, int s) {
  const uint h = mix32(uint(v.x & 255) + uint(v.y & 255) * 256u + uint(s) * 65536u);
  return float2(float(h & 0xFFFFu), float(h >> 16)) / 65536.0;
}

// A face's texel coordinates at rest position q (in texels), by its normal's axis.
float2 leafUv(float3 q, float3 n) {
  const float3 an = abs(n);
  return an.x > 0.5 ? q.zy : (an.y > 0.5 ? q.xz : q.xy);
}

// The texel at rest position `rest` (metres) of a face turned n: its colour's
// level in the species' ramp (0 dark, 3 light), -1 cut out (a gap of the
// noise, or near the camera's line to the player).
int leafTexel(float3 rest, float3 n) {
  const float3 q = rest / kTexelMetres;
  const float2 uv = leafUv(q, n);
  // The face's plane: its place along its axis and which way it looks, shared with coplanar faces.
  const int plane = (int(floor(dot(q, n) + 0.5)) & 255) + int(dot(n, float3(1, 2, 3)) + 3.0) * 256;
  const float2 g = (floor(uv) + 0.5) / kClump;
  const float2 cell = floor(g), f = g - cell;
  float d2 = 16.0;
  for (int oy = -1; oy <= 1; ++oy) {
    for (int ox = -1; ox <= 1; ++ox) {
      const float2 o = float2(ox, oy);
      const float2 e = o + hash2(int2(cell + o), plane) - f;
      d2 = min(d2, dot(e, e));
    }
  }
  const float near = 1.0 - sqrt(d2);
  // This texel's centre: across the face snapped to it, along the normal the face's plane.
  const float3 centre = lerp((floor(q) + 0.5) * kTexelMetres, rest, abs(n));
  // Cut out: the gaps, and round the camera's line to the player, more of them.
  float cut = kCutout;
  if (leafCubes[1].w > 0.5) {
    const float3 focus = leafCubes[1].xyz, back = -leafCubes[2].xyz;
    const float3 r = centre - focus;
    const float s = dot(r, back);
    const float d = length(r - back * s);
    cut = lerp(kCutout, 1.01, smoothstep(kHideRadius, kHideRadius * 0.4, d) * step(0.0, s));
  }
  if (near < cut) return -1;
  return int(clamp(floor(near * 4.0), 0.0, 3.0));
}
