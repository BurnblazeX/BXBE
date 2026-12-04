// --- The cloud spells' smoke as the shaders see it (set 1; render/terrain.h, world/smoke.h) ---
//
// Up to eight clouds, each in a slot of the atlas: its 64^3 box of BoxGrid
// cells, a byte each - 0 no smoke, else 1 + 254 x how far the smoke went to
// get there (a share of the cloud's farthest). A cloud rolls out by that
// share over its grow time, each cell growing in over kGrowIn, worked out
// here from its cast time and the clock (WebBXB gpu/smokeshadow.js).
//
// The cubes drawn (the ones that can be seen) and the light the walks found
// for each are in two more buffers: shaders/smoke.slang draws them.

#include "scale.slang"
struct SmokeSlot {
  float4 box;     // xyz the world corner of the box's first cell, w 1 when live
  float4 colour;  // xyz linear, w density (extinction a metre through a full cube)
  float4 lo;      // xyz the smoke's tight bounds, min; w the cast time
  float4 hi;      // xyz max; w the seconds it rolls out over
};
struct SmokeClouds {
  float4 head;    // x the smoke's clock (seconds), y how many slots are live
  SmokeSlot slot[8];
};
[[vk::binding(0, 1)]] StructuredBuffer<uint> smokeAtlas;
[[vk::binding(1, 1)]] ConstantBuffer<SmokeClouds> clouds;
// Per cube drawn, three float4: (centre xyz, slot), (travel share, enclosed
// share - 1e9 open to air -, born, died), (seen until, -, -, -).
[[vk::binding(2, 1)]] StructuredBuffer<float4> smokeCubes;

static const int kSmokeBox = 64;
static const float kGrowIn = 0.3;
static const float kEnclosedDelay = 0.25;  // a cube stays seen this long after it's enclosed, rolling out
static const float kSunBoxes = 8.0;        // cubes of smoke that block the sun whole

// How grown slot k's smoke is (0..1) where it travelled `share` of its farthest.
float smokeGrowth(int k, float share) {
  const float appear = share * clouds.slot[k].hi.w;
  return smoothstep(appear, appear + kGrowIn, clouds.head.x - clouds.slot[k].lo.w);
}

// Slot k's smoke at world point p: its growth there, 0 for none.
float smokeIn(int k, float3 p) {
  const int3 c = int3(floor((p - clouds.slot[k].box.xyz) / kGridMetres));
  if (any(c < 0) || any(c >= kSmokeBox)) return 0.0;
  const uint i = uint(k) * uint(kSmokeBox * kSmokeBox * kSmokeBox) + uint(c.x + kSmokeBox * (c.y + kSmokeBox * c.z));
  const uint v = (smokeAtlas[i >> 2] >> ((i & 3u) * 8u)) & 255u;
  if (v == 0u) return 0.0;
  return smokeGrowth(k, float(v - 1u) / 254.0);
}

// Along the ray from p (dir unit) up to `reach` metres, through every live
// cloud: x the cubes of smoke crossed, y the optical depth (density x metres).
// Marched a quarter cube at a time inside each cloud's tight bounds; no live
// cloud costs a test.
float2 smokeAlong(float3 p, float3 dir, float reach) {
  float2 sum = float2(0.0, 0.0);
  if (clouds.head.y < 0.5) return sum;
  const float3 inv = 1.0 / select(abs(dir) > 1e-6, dir, float3(1e-6, 1e-6, 1e-6));
  const float step = kGridMetres * 0.25;
  for (int k = 0; k < 8; ++k) {
    if (clouds.slot[k].box.w < 0.5) continue;
    const float3 a = (clouds.slot[k].lo.xyz - p) * inv, b = (clouds.slot[k].hi.xyz - p) * inv;
    const float3 near = min(a, b), far = max(a, b);
    const float t0 = max(max(max(near.x, near.y), near.z), 0.0);
    const float t1 = min(min(min(far.x, far.y), far.z), reach);
    if (t1 <= t0) continue;
    float boxes = 0.0;
    for (float t = t0 + step * 0.5; t < t1; t += step) boxes += smokeIn(k, p + dir * t);
    boxes *= step / kGridMetres;
    sum += float2(boxes, boxes * kGridMetres * clouds.slot[k].colour.w);
  }
  return sum;
}

// Whether cube i (of smokeCubes) is drawn now: rolling out, or open to air.
bool cubeShown(int i) {
  const float4 a = smokeCubes[3 * i], e = smokeCubes[3 * i + 1], s = smokeCubes[3 * i + 2];
  const int k = int(a.w);
  const float since = clouds.head.x - clouds.slot[k].lo.w;
  return since < e.y * clouds.slot[k].hi.w + kGrowIn + kEnclosedDelay || clouds.head.x < s.x;
}

// The sun through the smoke from p: falling off linearly to nothing at kSunBoxes cubes.
float smokeSun(float3 p, float3 sunDir) { return 1.0 - saturate(smokeAlong(p, sunDir, 1e4).x / kSunBoxes); }
// The sky through the smoke over p.
float smokeSky(float3 p) { return exp(-0.5 * smokeAlong(p, float3(0.0, 1.0, 0.0), 8.0).y); }
