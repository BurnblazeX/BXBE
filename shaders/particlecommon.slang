#pragma once

// --- Particles on the GPU (render/world_particles.h has the frame; world/particles.h the kinds) ---
//
// A pool of particles, 12 words (48 bytes) each, owned by the GPU: a dead
// list of free slots, two alive lists (this frame's and the next's, turn
// about) and an event list each way (what a hit or a death spawns, emitted
// next frame). Each frame: argsMain sizes the emit from the CPU's list and the
// last frame's events; emitMain takes a dead slot for each; argsMain sizes the
// sim; simMain moves, collides, ages and lights each alive particle, keeping
// the living in the other list; argsMain sizes the draw: six vertices a
// particle, a card, alpha tested, writing depth (never blended: nothing smears
// behind what moves).
//
// A particle's words:
//   0-2  position (metres)     3-5 velocity (m/s)
//   6    age as a share of its life (unorm16) | its life (half) << 16
//   7    kind (8) | flags (8) << 8 | seed (16) << 16
//   8-9  free cards: a quaternion, snorm16 x 4; else 8 the spin (half angle |
//        half rate << 16) and 9 the normal it lies on (snorm8 x 3)
//   10   scale (x 64, 8 bits) | tint (linear RGB8) << 8
//   11   its light (RGB9E5): what reaches it, / pi times the albedo is its colour
//
// Light (every tier): Tier C's box light where the particle is, as Bob's
// sprite reads it (lightread.slang boxLitAt); Tier B and A the field's sun
// (fieldSun), a few sky rays, the lights (fieldLampsAt) and the smoke. Cards
// up to kSmallCard pixels are lit once a particle in simMain (every 4th frame
// moving, 16th resting), bigger ones per pixel in fsMain. Collision is
// against a grid of Grid cells round the player (WorldParticles builds it on
// the CPU from each tile's parts' solid cells): solid or not, sub-stepped so
// a fast particle can't skip a cell.

#include "lightread.slang"

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 sun;                     // xyz toward the sun, w its light
  float4 light;                   // x the ambient's light, y the sky floor, z bit 0 the box light on
  float4 debug;                   // x the shading's skips; y the step (kStep*); z the material view's property
  float4 misc;                    // x seconds
};
[[vk::push_constant]] ConstantBuffer<Params> params;

[[vk::binding(14, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(15, 0)]] StructuredBuffer<uint> fieldBricks;
#include "fieldcommon.slang"
#include "smokecommon.slang"
#define FIELD_LAMP_SMOKE
#include "fieldlamp.slang"
#include "skycommon.slang"

struct Frame {
  float4 right;    // xyz the camera's right, w the frame's seconds
  float4 up;       // xyz the camera's up, w seconds since start
  float4 forward;  // xyz the camera's way, w its heading
  float4 eye;      // xyz the camera, w unused
  float4 wind;     // xyz the wind (m/s, way times strength)
  float4 gridMin;  // xyz the collision grid's low corner (metres), w its cell (metres)
  uint4 gridDims;  // xyz its cells, w 1 when there's one
  uint4 counts;    // x the pool, y the CPU's emits, z the events' room, w which alive list is this frame's
  uint4 view;      // x particles_view (0 off, 1 kind, 2 light, 3 rest), y frames since start, z kinds
};

// The kernels write these; the draw only reads them (a vertex shader may not write without
// vertexPipelineStoresAndAtomics), so particledraw.slang declares them read-only.
#ifdef PARTICLE_KERNELS
#define PARTICLE_BUFFER RWStructuredBuffer
#else
#define PARTICLE_BUFFER StructuredBuffer
#endif
[[vk::binding(0, 2)]] PARTICLE_BUFFER<uint> pool;
[[vk::binding(1, 2)]] PARTICLE_BUFFER<uint> dead;
[[vk::binding(2, 2)]] PARTICLE_BUFFER<uint> alive;     // 2 x the pool: this frame's list, the next's
[[vk::binding(3, 2)]] PARTICLE_BUFFER<uint> counters;  // kCount*, then the indirect arguments
[[vk::binding(4, 2)]] StructuredBuffer<uint> emits;       // 12 words each (world/particles.h ParticleEmit)
[[vk::binding(5, 2)]] PARTICLE_BUFFER<uint> events;    // 2 x the room, 8 words each
[[vk::binding(6, 2)]] StructuredBuffer<float4> kinds;     // kKindRows each
[[vk::binding(7, 2)]] StructuredBuffer<uint2> materials;  // x the props word (materials.h), y the mean top colour | dust << 24
[[vk::binding(8, 2)]] ConstantBuffer<Frame> frame;
[[vk::binding(9, 2)]] Texture2DArray<float4> atlas;       // a 64 x 64 layer a frame, sRGB
[[vk::binding(10, 2)]] Texture2DArray<float4> glowArt;    // the _e masks
[[vk::binding(11, 2)]] Sampler3D<float4> curlNoise;       // 32^3, repeating, linear
[[vk::binding(12, 2)]] StructuredBuffer<uint> solidGrid;     // a bit a Grid cell: solid
[[vk::binding(13, 2)]] StructuredBuffer<uint> layerProps; // the material view: a terrain art layer's material's props word

static const float kPi = 3.14159265;
static const uint kWords = 12u;
static const uint kEventWords = 8u;
static const uint kKindRows = 7u;
static const float kSmallCard = 8.0;  // pixels: lit a particle at a time up to this
// counters
static const uint kDead = 0u, kAlive = 1u, kEvents = 3u, kDropped = 5u, kResting = 6u, kHits = 7u;
static const uint kSimArgs = 8u, kDrawArgs = 12u, kEmitArgs = 16u;
// debug.y: the step
static const uint kStepEmitArgs = 0u, kStepSimArgs = 1u, kStepDrawArgs = 2u, kStepInit = 3u;
// flags (word 7, bits 8-15)
static const uint kRest = 1u, kLanded = 2u;
// collide
static const uint kNone = 0u, kDie = 1u, kBounce = 2u, kSlide = 3u, kSettle = 4u;
// facing
static const uint kUpright = 0u, kCamera = 1u, kFlat = 2u, kFree = 3u, kVelocity = 4u;
// tint
static const uint kTintNone = 0u, kTintMaterial = 1u, kTintBlackbody = 2u;
static const float kLean = 0.39269908;  // 22.5 degrees, sprite.slang's
static const float kAmbientDiffuse = 0.95;

// --- Packing ---

uint pHalfBits(float f) {
  const uint x = asuint(f);
  const uint sign = (x >> 16) & 0x8000u;
  const int e = int((x >> 23) & 255u) - 112;
  if (e <= 0) return sign;
  if (e >= 31) return sign | 0x7BFFu;
  return sign | (uint(e) << 10) | ((x & 0x7FFFFFu) >> 13);
}
float pHalf(uint h) {
  const uint e = (h >> 10) & 31u;
  return e == 0u ? 0.0 : asfloat(((h & 0x8000u) << 16) | ((e + 112u) << 23) | ((h & 1023u) << 13));
}
uint rgb9e5(float3 c) {
  c = clamp(c, float3(0.0, 0.0, 0.0), float3(65408.0, 65408.0, 65408.0));
  const float m = max(max(c.r, c.g), max(c.b, 1e-30));
  int e = max(-16, int(floor(log2(m)))) + 16;
  float denom = exp2(float(e - 24));
  if (floor(m / denom + 0.5) >= 512.0) denom *= 2.0, ++e;
  const uint3 q = uint3(min(floor(c / denom + 0.5), float3(511.0, 511.0, 511.0)));
  return q.r | (q.g << 9) | (q.b << 18) | (uint(e) << 27);
}
float3 rgb9e5Value(uint w) {
  return float3(float(w & 511u), float((w >> 9) & 511u), float((w >> 18) & 511u)) * exp2(float(int(w >> 27) - 24));
}
float snorm8Of(uint v) { return clamp(float(int(v << 24) >> 24) / 127.0, -1.0, 1.0); }
uint snorm8Bits(float v) { return uint(int(round(clamp(v, -1.0, 1.0) * 127.0))) & 255u; }
float3 normalOf(uint w) { return float3(snorm8Of(w), snorm8Of(w >> 8), snorm8Of(w >> 16)); }
uint normalBits(float3 n) { return snorm8Bits(n.x) | (snorm8Bits(n.y) << 8) | (snorm8Bits(n.z) << 16); }
float snorm16Of(uint v) { return clamp(float(int(v << 16) >> 16) / 32767.0, -1.0, 1.0); }
uint snorm16Bits(float v) { return uint(int(round(clamp(v, -1.0, 1.0) * 32767.0))) & 65535u; }
float4 quatOf(uint a, uint b) { return float4(snorm16Of(a), snorm16Of(a >> 16), snorm16Of(b), snorm16Of(b >> 16)); }
uint2 quatBits(float4 q) { return uint2(snorm16Bits(q.x) | (snorm16Bits(q.y) << 16), snorm16Bits(q.z) | (snorm16Bits(q.w) << 16)); }
float3 rgb8(uint c) { return float3(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u)) / 255.0; }
uint rgb8Bits(float3 c) {
  const uint3 q = uint3(round(saturate(c) * 255.0));
  return q.r | (q.g << 8) | (q.b << 16);
}

uint hash(uint x) {
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  x ^= x >> 16;
  return x;
}
float hashReal(uint x) { return float(hash(x) >> 8) / 16777216.0; }

float3 rotateQ(float4 q, float3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

// --- A kind's rows (render/world_particles.cpp kindRows) ---
struct Kind {
  float gravity, drag, wind, curl;
  uint collide;
  float bounce, friction;
  uint tint;
  float fadeOut, glow, spin, tumble;
  uint facing;
  float fps;
  uint frames, side, firstLayer, flags;  // flags: 1 frames over its life, 2 an emissive mask
  float pulse;
  int onHit, onDeath;
  uint onHitCount;
  float lifeMin, lifeMax;
  float3 colour;  // tint none's, linear
  float stretch;
};
Kind kindAt(uint k) {
  const uint at = k * kKindRows;
  const float4 a = kinds[at], b = kinds[at + 1u], c = kinds[at + 2u], d = kinds[at + 3u], e = kinds[at + 4u], f = kinds[at + 5u],
               g = kinds[at + 6u];
  Kind o;
  o.gravity = a.x, o.drag = a.y, o.wind = a.z, o.curl = a.w;
  o.collide = uint(b.x), o.bounce = b.y, o.friction = b.z, o.tint = uint(b.w);
  o.fadeOut = c.x, o.glow = c.y, o.spin = c.z, o.tumble = c.w;
  o.facing = uint(d.x), o.fps = d.y, o.frames = max(uint(d.z), 1u), o.side = max(uint(d.w), 1u);
  o.firstLayer = uint(e.x), o.flags = uint(e.y), o.pulse = e.z, o.onHit = int(e.w);
  o.onDeath = int(f.x), o.onHitCount = uint(f.y), o.lifeMin = f.z, o.lifeMax = f.w;
  o.colour = g.xyz, o.stretch = g.w;
  return o;
}

// --- The collision grid ---
bool solidAt(float3 p) {
  if (frame.gridDims.w == 0u) return false;
  const int3 c = int3(floor((p - frame.gridMin.xyz) / frame.gridMin.w));
  if (any(c < 0) || any(c >= int3(frame.gridDims.xyz))) return false;
  const uint i = uint(c.x) + frame.gridDims.x * (uint(c.y) + frame.gridDims.y * uint(c.z));
  return ((solidGrid[i >> 5] >> (i & 31u)) & 1u) != 0u;
}
float cellTop(float y) {
  const float s = frame.gridMin.w;
  return frame.gridMin.y + (floor((y - frame.gridMin.y) / s) + 1.0) * s;
}

// --- The light at a point (irradiance: the colour is albedo x this / pi) ---
// n: the way the card faces (the sun and lights are wrapped round it, as a sprite's).
static const uint kSkyRays = 6u;
float fieldSkySeen(float3 p) {
  const float3 o = fieldLocal(p);
  const float voxel = asfloat(fieldTiles[3]);
  const int3 tiles = fieldTileCount();
  const int F = kFieldVoxels;
  const float3 D = float3(tiles * F);
  const int steps = (tiles.x + tiles.y + tiles.z) * F;
  const float reach = 32.0 / voxel;
  const uint tops = kFieldHeader + uint(tiles.x * tiles.y * tiles.z * fieldStride());
  float seen = 0.0;
  for (uint i = 0u; i < kSkyRays; ++i) {
    const float z = 1.0 - (float(i) + 0.5) / float(kSkyRays);
    const float r = sqrt(max(1.0 - z * z, 0.0)), phi = float(i) * 2.3999632;
    const float3 d = float3(r * cos(phi), z, r * sin(phi));
    const FieldHit h = fieldMarch(o, d, reach, steps, tiles, 0.0);
    if (h.hit) continue;
    float exit = 1.0e30;
    [unroll] for (int a = 0; a < 3; ++a) {
      if (d[a] != 0.0) exit = min(exit, ((d[a] > 0.0 ? D[a] : 0.0) - o[a]) / d[a]);
    }
    if (exit <= reach) {
      seen += fieldPassOf(h);
      continue;
    }
    const int3 v = int3(floor(o + d * reach));
    const int3 tile = v / F;
    if (any(v < 0) || any(v >= tiles * F) || tile.y > int(fieldTiles[tops + uint(tile.z * tiles.x + tile.x)])) seen += fieldPassOf(h);
  }
  return seen / float(kSkyRays);
}

float3 particleLight(float3 p, float3 n) {
  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = 1.0;
  lit.lamp = float3(0.0, 0.0, 0.0);
  lit.bounce = float3(0.0, 0.0, 0.0);
  if ((uint(params.light.z) & 1u) != 0u) {
    // The box light keeps only the cells by a surface: a particle in the air takes the light on what's
    // under it (the floor of its room, the ground below), the first surface cell down within 3 m; none, open sky.
    const float cell = 1.0 / grid.origin.w;
    for (uint i = 0u; i < 12u; ++i) {
      const float3 q = p - float3(0.0, float(i) * 0.25, 0.0);
      float3 at;
      if (!brickAt(cellAt(q + float3(0.0, cell * 0.5, 0.0)), at) || boxLight.SampleLevel(at, 0.0).b < 0.01) continue;
      lit = boxLitAt(q, float3(0.0, 1.0, 0.0));
      break;
    }
  }
  if (kFieldSun) {
    lit.sky = fieldSkySeen(p);
    if (clouds.head.y > 0.5) lit.sky *= smokeSky(p);
    if (params.sun.w > 0.0 && params.sun.y > 0.0) lit.sun = fieldSun(p, params.sun.xyz, params.sun.xyz) * smokeSun(p, params.sun.xyz);
    if (fieldLampList[0].x > 0.5) lit.lamp = fieldLampsAt(p, n, false, 1.0);
  }
  const float3 ambient = skyIrradianceMean() * (kAmbientDiffuse * lerp(params.light.y, 1.0, lit.sky)) + lit.bounce * kAmbientDiffuse;
  const float3 sun = skyLight(params.sun.w) * lit.sun * (0.5 + 0.5 * dot(n, params.sun.xyz));
  return ambient + sun + lit.lamp;
}

// A blackbody's colour as it cools: yellow hot (age 0) through orange to a dull red, linear.
float3 blackbody(float heat) {
  heat = saturate(heat);
  const float3 red = float3(0.35, 0.02, 0.0), orange = float3(1.0, 0.25, 0.02), white = float3(1.0, 0.62, 0.22);
  return heat < 0.5 ? lerp(red, orange, heat * 2.0) : lerp(orange, white, heat * 2.0 - 1.0);
}

