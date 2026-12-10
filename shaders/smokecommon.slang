// --- The cloud spells' smoke as the shaders see it (set 1; render/terrain.h, world/smoke.h) ---
//
// Up to kSmokeSlots clouds (the spells' eight, then the smoke placed as
// blocks, world/smoke.h SmokeClouds), each in a slot of the atlas: its 64^3 box of BoxGrid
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
  SmokeSlot slot[16];  // kSmokeSlots
};
[[vk::binding(0, 1)]] StructuredBuffer<uint> smokeAtlas;
[[vk::binding(1, 1)]] ConstantBuffer<SmokeClouds> clouds;
// Per cube drawn, three float4: (centre xyz, slot), (travel share, enclosed
// share - 1e9 open to air -, born, died), (seen until, -, -, -).
[[vk::binding(2, 1)]] StructuredBuffer<float4> smokeCubes;

static const int kSmokeBox = 64;
static const int kSmokeSlots = 16;  // world/smoke.h SmokeClouds::kSlots
static const float kGrowIn = 0.3;
static const float kEnclosedDelay = 0.25;  // a cube stays seen this long after it's enclosed, rolling out
static const float kSunBoxes = 8.0;        // cubes of smoke that block the sun whole

// How grown slot k's smoke is (0..1) where it travelled `share` of its farthest.
float smokeGrowth(int k, float share) {
  const float appear = share * clouds.slot[k].hi.w;
  return smoothstep(appear, appear + kGrowIn, clouds.head.x - clouds.slot[k].lo.w);
}

// Slot k's smoke in its box's cell c: its growth there, 0 for none.
float smokeCell(int k, int3 c) {
  if (any(c < 0) || any(c >= kSmokeBox)) return 0.0;
  const uint i = uint(k) * uint(kSmokeBox * kSmokeBox * kSmokeBox) + uint(c.x + kSmokeBox * (c.y + kSmokeBox * c.z));
  const uint v = (smokeAtlas[i >> 2] >> ((i & 3u) * 8u)) & 255u;
  if (v == 0u) return 0.0;
  return smokeGrowth(k, float(v - 1u) / 254.0);
}

// Slot k's smoke at world point p: the cell it's in.
float smokeIn(int k, float3 p) { return smokeCell(k, int3(floor((p - clouds.slot[k].box.xyz) / kGridMetres))); }

// Slot k's smoke at p, blended between the cubes' centres (trilinear): what
// the soft marches read, so a ray's count runs on smoothly as it slides
// across a cube's edge instead of a whole cube at a time. For the coarse
// readers (Tier C's quarter-metre light cells showed those steps as blotches;
// the cubes' own light); a texel's are fine enough without, at an eighth of
// the reads. Half a cube past the smoke's bounds.
float smokeSoft(int k, float3 p) {
  const float3 q = (p - clouds.slot[k].box.xyz) / kGridMetres - 0.5;
  const int3 c = int3(floor(q));
  const float3 f = q - float3(c);
  float sum = 0.0;
  [unroll] for (int i = 0; i < 8; ++i) {
    const int3 o = int3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
    const float3 w = lerp(1.0 - f, f, float3(o));
    sum += smokeCell(k, c + o) * (w.x * w.y * w.z);
  }
  return sum;
}

// Along the ray from p (dir unit) up to `reach` metres, through every live
// cloud: x the cubes of smoke crossed, y the optical depth (density x metres).
// Marched a quarter cube at a time inside each cloud's tight bounds, or with
// `soft` half a cube at a time through the blended smoke (smokeSoft) in the
// bounds widened half a cube; no live cloud costs a test.
float2 smokeAlong(float3 p, float3 dir, float reach, bool soft = false) {
  float2 sum = float2(0.0, 0.0);
  if (clouds.head.y < 0.5) return sum;
  const float3 inv = 1.0 / select(abs(dir) > 1e-6, dir, float3(1e-6, 1e-6, 1e-6));
  const float step = kGridMetres * (soft ? 0.5 : 0.25), widen = soft ? kGridMetres * 0.5 : 0.0;
  for (int k = 0; k < kSmokeSlots; ++k) {
    if (clouds.slot[k].box.w < 0.5) continue;
    const float3 a = (clouds.slot[k].lo.xyz - widen - p) * inv, b = (clouds.slot[k].hi.xyz + widen - p) * inv;
    const float3 near = min(a, b), far = max(a, b);
    const float t0 = max(max(max(near.x, near.y), near.z), 0.0);
    const float t1 = min(min(min(far.x, far.y), far.z), reach);
    if (t1 <= t0) continue;
    float boxes = 0.0;
    for (float t = t0 + step * 0.5; t < t1; t += step) boxes += soft ? smokeSoft(k, p + dir * t) : smokeIn(k, p + dir * t);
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
float smokeSun(float3 p, float3 sunDir, bool soft = false) { return 1.0 - saturate(smokeAlong(p, sunDir, 1e4, soft).x / kSunBoxes); }
// Along the ray from p (dir unit) up to `reach` metres, a cube a step (with
// `soft` through the blended smoke, the bounds widened, as smokeAlong): the
// optical depth through every live cloud (density x metres), and `albedo`
// the clouds' colours' mean weighted by it (what the smoke scatters on
// rather than takes: the spell's colour is its albedo).
float smokeTau(float3 p, float3 dir, float reach, out float albedo, bool soft = false) {
  float tau = 0.0, weighted = 0.0;
  albedo = 1.0;
  const float3 inv = 1.0 / select(abs(dir) > 1e-6, dir, float3(1e-6, 1e-6, 1e-6));
  const float step = kGridMetres, widen = soft ? kGridMetres * 0.5 : 0.0;
  for (int k = 0; k < kSmokeSlots; ++k) {
    if (clouds.slot[k].box.w < 0.5) continue;
    const float3 a = (clouds.slot[k].lo.xyz - widen - p) * inv, b = (clouds.slot[k].hi.xyz + widen - p) * inv;
    const float3 near = min(a, b), far = max(a, b);
    const float t0 = max(max(max(near.x, near.y), near.z), 0.0);
    const float t1 = min(min(min(far.x, far.y), far.z), reach);
    if (t1 <= t0) continue;
    float boxes = 0.0;
    for (float t = t0 + step * 0.5; t < t1; t += step) boxes += soft ? smokeSoft(k, p + dir * t) : smokeIn(k, p + dir * t);
    const float d = boxes * step * clouds.slot[k].colour.w;
    tau += d;
    weighted += d * dot(clouds.slot[k].colour.xyz, float3(1.0, 1.0, 1.0)) / 3.0;
  }
  if (tau > 0.0) albedo = weighted / tau;
  return tau;
}

// The sky's share that gets through the smoke to p on a face turned n (up
// for a cube of smoke, a sprite, a leaf): `rays` cosine-weighted rays over
// the hemisphere (a golden-angle spiral, turned by a hash of the point's
// 6.25 cm cell and `salt`: fixed rays would show as so many copies of a
// cloud's edge; the texel cache salts it with the frame and keeps a mean),
// each out to kSmokeSkyReach. A ray brings what crossed the smoke unscattered,
// exp(-tau), and what the smoke scattered on down: a slab of conservative
// isotropic scatterers passes 1 / (1 + 0.75 tau) of diffuse light (Eddington's
// two-stream), of which the spell's albedo isn't absorbed. So under a cloud
// it's overcast, not dark, and the shade comes in over an overhang's edge as
// less and less of the sky is open. `even`: the rays spread evenly over the
// dome, for a cube of smoke, which the sky lights from every way it's open
// (one at a cloud's side sees the sky beside it). `turned` false: the same
// rays everywhere (Tier C's walks: nothing averages them, so a turn a cell
// would show as noise; through the blended smoke the rays' copies of a
// cloud's edge are soft). `soft`: through the blended smoke (smokeSoft).
// 1 with no smoke near.
static const float kSmokeSkyReach = 16.0;
float smokeSky(float3 p, float3 n = float3(0.0, 1.0, 0.0), uint rays = 8u, uint salt = 0u, bool even = false, bool turned = true, bool soft = false) {
  if (clouds.head.y < 0.5) return 1.0;
  bool near = false;
  for (int k = 0; k < kSmokeSlots; ++k) {
    if (clouds.slot[k].box.w < 0.5) continue;
    const float3 o = max(max(clouds.slot[k].lo.xyz - p, p - clouds.slot[k].hi.xyz), float3(0.0, 0.0, 0.0));
    near = near || dot(o, o) < kSmokeSkyReach * kSmokeSkyReach;
  }
  if (!near) return 1.0;
  const float3 tx = abs(n.y) < 0.99 ? normalize(cross(n, float3(0.0, 1.0, 0.0))) : float3(1.0, 0.0, 0.0);
  const float3 ty = cross(n, tx);
  const int3 cell = int3(floor(p * 16.0));
  uint h = uint(cell.x) * 73856093u ^ uint(cell.y) * 19349663u ^ uint(cell.z) * 83492791u ^ salt * 2654435761u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  const float turn = turned ? float(h & 0xFFFFu) / 65536.0 * 6.2831853 : 0.0, shift = turned ? float(h >> 16) / 65536.0 : 0.5;
  float sum = 0.0;
  for (uint i = 0u; i < rays; ++i) {
    const float u = (float(i) + shift) / float(rays), phi = float(i) * 2.3999632 + turn;
    // Even over the dome (a cube of smoke: lit from every way the sky is), else cosine-weighted (a face).
    const float up = even ? 1.0 - u : sqrt(max(1.0 - u, 0.0)), r = sqrt(max(1.0 - up * up, 0.0));
    const float3 d = tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * up;
    float albedo;
    const float tau = smokeTau(p, d, kSmokeSkyReach, albedo, soft);
    const float direct = exp(-tau);
    sum += direct + albedo * max(1.0 / (1.0 + 0.75 * tau) - direct, 0.0);
  }
  return sum / float(rays);
}
