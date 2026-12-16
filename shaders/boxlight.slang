// --- The box light's walks (A00//09): Tier C's sun and sky per light cell ---
//
// render/boxlight.h has the why and the CPU reference these mirror (boxRay,
// boxSky, boxSun), line for line but in float. Two kernels over the surface
// cells:
//   sky   the 13 sky walks: the cell's openness into a buffer. When the world changes.
//   sun   the walk to the sun, and the cell's texel: r the sun, g the sky,
//         b 1 - "a surface cell", so a filtered read can drop the rest -
//         and, in a world with glass, the sun's colour in the tint texture.
//         When the sun moves (or the world changes).
// The texel goes in its block's brick, and in the border of each neighbour's
// brick it lies against, so a filtered read stays in one brick. A walk
// crosses a block with no solid cell in one step (boxRaySkipping).
// Each pane of glass entered multiplies in its cell's tint (boxRay).
// The cloud spells' smoke (smokecommon.slang) shades the sun past it (half
// a cube at a time, blended between cubes) and the sky over it (smokeSky).
//   smoke the light on each smoke cube drawn, every frame: the sun walked to
//         from its centre, through the smoke, and the sky over the dome.
//   card  the sprites' shadows from the sun (render/terrain.h's cards), every
//         frame they or the light change: each surface cell a card blocks
//         toward the sun gets no sun; one it blocked last frame gets it back.
//         The fragments read it with the rest, filtered over the cells.
//   lamp  the lights (world/lights.h): from each surface cell, a walk to every
//         light in reach; the brightest that gets through, its colour at its
//         drawn level (lampBand), into the lamp texture (laid out as lit)
//         and a buffer (for the room meter). When the lights or the world
//         change; the carried light's alone as it moves.
//   lampcard  the sprites' and rigs' shadows from the lights, into the lamp
//         texture's upper half, when they or a light move.

#include "scale.slang"
struct Params {
  int4 dims;   // the region in cells; w the top (local y over the highest solid cell)
  int4 size;   // the region in blocks; w how many surface cells
  float4 sun;  // xyz toward the sun, w the sky's reach in cells
  int4 grid;   // cells a block, bricks along the texture's x and y, u32s of a block's mask
  int4 glass;  // x bit 0: walks take glass tints and model cells; bit 1: the world has glass, the sun's colour is stored;
               // y the smoke cubes drawn; z, w the slice compose and smoke take this
               // frame (from z, w of them, wrapping round); lamp: y half the lights' texture's layers
               // (0 while it's a texel), z, w its slice
  float4 world;  // xyz the light cell coordinate of world 0 (minus), w metres a cell
  float4 room0;  // the interior: xyz the lift mask's origin, w the room's floor (block y)
  float4 room1;  // x the roof (block y), y the ambient's light, z the sun's, w the sky floor
  // (the room meter's ease also takes room0.x as the frame's seconds: see roomEase)
};
[[vk::push_constant]] ConstantBuffer<Params> params;

[[vk::binding(0, 0)]] StructuredBuffer<uint> blocks;  // per block: its solid cells, grid.w u32s
[[vk::binding(1, 0)]] StructuredBuffer<uint> cells;   // x | y << 10 | z << 20
[[vk::binding(2, 0)]] RWStructuredBuffer<float> sky;
[[vk::binding(3, 0)]] [[vk::image_format("rgba8")]] RWTexture3D<float4> lit;
[[vk::binding(4, 0)]] StructuredBuffer<uint> bricks;  // per block: its brick, or none
[[vk::binding(5, 0)]] StructuredBuffer<uint> solidBlocks;  // a bit a block: any solid or glass cell
[[vk::binding(6, 0)]] [[vk::image_format("rgba8")]] RWTexture3D<float4> tint;  // the sun's colour, laid out as lit
[[vk::binding(7, 0)]] StructuredBuffer<uint> glassAt;  // per block: where its cells' tints start, 0 none
[[vk::binding(8, 0)]] StructuredBuffer<uint> tints;    // rgb a byte each, bit 24 a glass cell
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> sunWalked;  // per cell: the sun's walk, rgb a byte each
[[vk::binding(10, 0)]] StructuredBuffer<uint> liftMask;     // the interiors' (interiorcommon.slang's layout)
// The room meter: rgb sums and a count (fixed point, 1/256), then the eased mean light (floats), primed.
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> room;
[[vk::binding(12, 0)]] [[vk::image_format("rgba8")]] RWTexture3D<float4> lampLit;  // the lights, laid out as lit
[[vk::binding(13, 0)]] StructuredBuffer<float4> lamps;  // the lights (lampcommon.slang has the layout)
[[vk::binding(14, 0)]] RWStructuredBuffer<uint> lampWalked;  // per cell: the lights, rgb and level a byte each; then per cell again, without the carried one
// The sprites' shadow cards (terrain.slang's layout), their sheets, and per cell 1 where a card shadowed it.
[[vk::binding(15, 0)]] StructuredBuffer<float4> cards;
[[vk::binding(16, 0)]] Texture2DArray<float4> sheets;
#include "rigshadow.slang"  // the rigs' boxes, after the cards
#include "cardrow.slang"
// Per surface cell, how much a sprite's card shades it, 0..255: eased toward
// shaded or not over kCardFade (cardMain) while a neighbour's shaded, so a
// shadow moves smoothly cell to cell; at once otherwise (no ghost).
[[vk::binding(17, 0)]] RWStructuredBuffer<uint> carded;
#include "lampcommon.slang"

#include "smokecommon.slang"
// Per smoke cube, four float4: the sun direct, the sun scattered in the smoke, the sky, (Tier B's bounce) (smoke.slang).
[[vk::binding(3, 1)]] RWStructuredBuffer<float4> smokeLight;

// A light cell's centre in world metres.
float3 cellWorld(int3 c) { return (float3(c) + params.world.xyz) * params.world.w; }

static const int kSkyRays = 13;
static const uint kNoBrick = 0xFFFFFFFFu;
// render/boxlight.cpp skyDir: straight up, six at 60 degrees, six at 30 between them.
static const float3 kSkyDirs[13] = {
  float3(0, 1, 0),
  float3(0.5, 0.8660254, 0), float3(0.25, 0.8660254, 0.4330127), float3(-0.25, 0.8660254, 0.4330127),
  float3(-0.5, 0.8660254, 0), float3(-0.25, 0.8660254, -0.4330127), float3(0.25, 0.8660254, -0.4330127),
  float3(0.75, 0.5, 0.4330127), float3(0, 0.5, 0.8660254), float3(-0.75, 0.5, 0.4330127),
  float3(-0.75, 0.5, -0.4330127), float3(0, 0.5, -0.8660254), float3(0.75, 0.5, -0.4330127)
};

int3 cellAt(uint v) { return int3(int(v & 1023u), int((v >> 10) & 1023u), int(v >> 20)); }

int blockIndex(int3 b) { return (b.z * params.size.y + b.y) * params.size.x + b.x; }

// Cell c, inside the region: solid?
bool solidAt(int3 c) {
  const int n = params.grid.x;
  const int3 b = c / n;
  const int3 l = c - b * n;
  const uint bit = uint(l.x + n * (l.y + n * l.z));
  const uint at = uint(blockIndex(b) * params.grid.w) + (bit >> 5);
  return ((blocks[at] >> (bit & 31u)) & 1u) != 0u;
}

// Cell c's glass tint, packed (bit 24 set), what a model cell lets through
// along x, y, z (bit 25 set), or 0 where it's neither.
static const uint kGlassFlag = 0x1000000u;
static const uint kModelFlag = 0x2000000u;
uint glassOf(int3 c) {
  const int n = params.grid.x;
  const int3 b = c / n;
  const uint at = glassAt[blockIndex(b)];
  if (at == 0u) return 0u;
  const int3 l = c - b * n;
  const uint v = tints[at + uint(l.x + n * (l.y + n * l.z))];
  return (v & (kGlassFlag | kModelFlag)) != 0u ? v : 0u;
}

// What a ray along dir lets through model cell p (boxlight.cpp boxModelPass):
// its pass along dir, or all of it where its way through the cell, entering
// at t0 and leaving at t1 (from c's centre), misses the box its cubes take.
float modelPass(uint v, int3 c, int3 p, float3 dir, float t0, float t1) {
  const float3 a = float3(c) + dir * t0 - float3(p) + 0.5, b = float3(c) + dir * t1 - float3(p) + 0.5;
  const float3 lo = float3(uint3(v >> 18, v >> 20, v >> 22) & 3u) / 4.0;
  const float3 hi = float3((uint3(v >> 26, v >> 28, v >> 30) & 3u) + 1u) / 4.0;
  float s0 = 0.0, s1 = 1.0;
  for (int k = 0; k < 3; ++k) {
    const float d = b[k] - a[k];
    if (abs(d) < 1e-6) {
      if (a[k] <= lo[k] || a[k] >= hi[k]) return 1.0;
      continue;
    }
    float e0 = (lo[k] - a[k]) / d, e1 = (hi[k] - a[k]) / d;
    if (e0 > e1) { const float m = e0; e0 = e1; e1 = m; }
    s0 = max(s0, e0);
    s1 = min(s1, e1);
  }
  if (s0 >= s1) return 1.0;  // past the cubes
  const float3 pass = float3(uint3(v, v >> 6, v >> 12) & 63u) / 63.0;
  const float3 ad = abs(dir);
  return dot(ad, pass) / max(ad.x + ad.y + ad.z, 1e-9);
}

float3 unpackTint(uint v) { return float3(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u)) / 255.0; }

// Cell c's texel, in every brick that holds it: its block's, and the
// neighbours' whose border it is (at the block's first cell along an axis,
// the brick before's last border texel; at its last, the next one's first).
// The k-th of up to eight; false where there's none.
bool texelOf(int3 c, int k, out uint3 at) {
  at = uint3(0, 0, 0);
  const int n = params.grid.x;
  const int3 b = c / n;
  const int3 l = c - b * n;
  const int3 other = int3(l.x == 0 ? -1 : (l.x == n - 1 ? 1 : 0), l.y == 0 ? -1 : (l.y == n - 1 ? 1 : 0),
                          l.z == 0 ? -1 : (l.z == n - 1 ? 1 : 0));
  const int3 pick = int3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
  if ((pick.x == 1 && other.x == 0) || (pick.y == 1 && other.y == 0) || (pick.z == 1 && other.z == 0)) return false;
  const int3 to = b + pick * other;
  if (to.x < 0 || to.y < 0 || to.z < 0 || to.x >= params.size.x || to.y >= params.size.y || to.z >= params.size.z) return false;
  const uint brick = bricks[blockIndex(to)];
  if (brick == kNoBrick) return false;
  const uint X = uint(params.grid.y), Y = uint(params.grid.z);
  const int3 origin = int3(uint3(brick % X, (brick / X) % Y, brick / (X * Y))) * (n + 2);
  at = uint3(origin + l + 1 - pick * other * n);
  return true;
}

void store(int3 c, float4 v, float3 sun) {
  for (int k = 0; k < 8; ++k) {
    uint3 at;
    if (!texelOf(c, k, at)) continue;
    lit[at] = v;
    if ((params.glass.x & 2) != 0) tint[at] = float4(sun, 1.0);
  }
}

int stepOf(float v) { return v > 0.0 ? 1 : (v < 0.0 ? -1 : 0); }
float deltaOf(float v) { return abs(v) > 1e-6 ? 1.0 / abs(v) : 1e30; }

// The walk from cell c's centre along dir: the light that gets out, rgb - 0
// at anything solid, each pane of glass entered multiplying in its tint, each
// model cell entered what it lets through along dir (boxModelPass). In a block with no solid cell it jumps to where the ray leaves it:
// the first cell past the face it leaves by, the other axes' cells where the
// ray is then (cell boundaries along an axis are crossed at td/2 + k td).
float3 walk(int3 c, float3 dir, float maxT) {
  int3 p = c;
  const bool glassy = (params.glass.x & 1) != 0;
  // Starting in glass (a cell behind a pane): through it already. Starting in a model cell: not shaded by it.
  uint g = glassy ? glassOf(c) : 0u;
  if ((g & kModelFlag) != 0u) g = 0u;
  bool inGlass = g != 0u;
  float3 light = inGlass ? unpackTint(g) : float3(1.0, 1.0, 1.0);
  const int3 s = int3(stepOf(dir.x), stepOf(dir.y), stepOf(dir.z));
  const float3 td = float3(deltaOf(dir.x), deltaOf(dir.y), deltaOf(dir.z));
  float3 tm = td * 0.5;
  const int3 d = params.dims.xyz;
  const int n = params.grid.x;
  const int steps = d.x + d.y + d.z + 3;
  for (int i = 0; i < steps; ++i) {
    float t;
    const int3 b = p / n;
    const uint block = uint(blockIndex(b));
    if (((solidBlocks[block >> 5] >> (block & 31u)) & 1u) == 0u) {
      const float3 face = float3(select(s > 0, b * n + n, b * n)) - 0.5;
      const float3 exits = float3(s.x != 0 ? abs(face.x - float(c.x)) * td.x : 1e30,
                                  s.y != 0 ? abs(face.y - float(c.y)) * td.y : 1e30,
                                  s.z != 0 ? abs(face.z - float(c.z)) * td.z : 1e30);
      const int m = exits.x <= exits.y && exits.x <= exits.z ? 0 : (exits.y <= exits.z ? 1 : 2);
      t = exits[m];
      for (int a = 0; a < 3; ++a) {
        if (s[a] == 0) continue;
        if (a == m) {
          p[a] = s[a] > 0 ? b[a] * n + n : b[a] * n - 1;
        } else {
          const int k = t > td[a] * 0.5 ? int(ceil((t - td[a] * 0.5) / td[a])) : 0;
          p[a] = clamp(c[a] + s[a] * k, b[a] * n, b[a] * n + n - 1);
        }
        tm[a] = td[a] * 0.5 + float(abs(p[a] - c[a])) * td[a];
      }
    } else if (tm.x <= tm.y && tm.x <= tm.z) {
      t = tm.x; p.x += s.x; tm.x += td.x;
    } else if (tm.y <= tm.z) {
      t = tm.y; p.y += s.y; tm.y += td.y;
    } else {
      t = tm.z; p.z += s.z; tm.z += td.z;
    }
    if (t >= maxT || p.y >= params.dims.w) break;
    if (p.x < 0 || p.y < 0 || p.z < 0 || p.x >= d.x || p.y >= d.y || p.z >= d.z) break;
    if (solidAt(p)) return float3(0.0, 0.0, 0.0);
    if (glassy) {
      g = glassOf(p);
      if ((g & kModelFlag) != 0u) {
        light *= modelPass(g, c, p, dir, t, min(tm.x, min(tm.y, tm.z)));
        g = 0u;
      } else if (g != 0u && !inGlass) {
        light *= unpackTint(g);
      }
      inGlass = g != 0u;
    }
  }
  return light;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void skyMain(uint3 id: SV_DispatchThreadID) {
  // glass.w cells from glass.z: all of them, or a moved window's share (terrain.cpp, as the sun's).
  if (int(id.x) >= params.glass.w) return;
  const uint i = (uint(params.glass.z) + id.x) % uint(params.size.w);
  const int3 c = cellAt(cells[i]);
  float sum = 0.0;
  for (int k = 0; k < kSkyRays; ++k) sum += dot(walk(c, kSkyDirs[k], params.sun.w), float3(1.0, 1.0, 1.0)) / 3.0;
  sky[i] = sum / float(kSkyRays);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sunMain(uint3 id: SV_DispatchThreadID) {
  // glass.w cells from glass.z: all of them, or a turning sun's share (terrain.cpp kRollFrames).
  if (int(id.x) >= params.glass.w) return;
  const uint i = (uint(params.glass.z) + id.x) % uint(params.size.w);
  const int3 c = cellAt(cells[i]);
  const float3 s = params.sun.y > 0.0 ? walk(c, params.sun.xyz, 1e30) : float3(0.0, 0.0, 0.0);
  const uint3 q = uint3(round(saturate(s) * 255.0));
  sunWalked[i] = q.x | (q.y << 8) | (q.z << 16);
}

// The sun's walk kept (sunMain), through the smoke as it is now, into the
// cell's texel: every frame while a cloud rolls out, with no walking.
[shader("compute")]
[numthreads(64, 1, 1)]
void composeMain(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= params.glass.w) return;
  const uint at = (uint(params.glass.z) + id.x) % uint(params.size.w);
  const int3 c = cellAt(cells[at]);
  const uint w = sunWalked[at];
  float3 sun = float3(float(w & 255u), float((w >> 8) & 255u), float((w >> 16) & 255u)) / 255.0;
  const float3 p = cellWorld(c);
  if (any(sun > 0.0)) sun *= smokeSun(p, params.sun.xyz, true);
  // a: the sun here is coloured by glass, so a read near it needs the tint
  // texture; elsewhere r is the whole answer (the tint holds the same grey).
  const float grey = dot(sun, float3(1.0, 1.0, 1.0)) / 3.0;
  const float tinted = any(abs(sun - grey) > 0.5 / 255.0) ? 1.0 : 0.0;
  store(c, float4(grey, sky[at] * smokeSky(p, float3(0.0, 1.0, 0.0), 4u, 0u, false, false, true), 1.0, tinted), sun);
}

// Whether a sprite's card blocks the sun at p: each card upright at the feet,
// facing the sun, its frame as the sun sees it (cardshadow.slang's test).
bool cardShades(float3 p) {
  const float3 L = params.sun.xyz;
  if (cards[0].z > 0.5 && rigBlocks(p, L, 64.0)) return true;  // a rig's boxes (rigshadow.slang)
  const float flat = length(L.xz);
  if (flat < 1e-3) return false;  // straight overhead, a card has no shadow
  const float3 toward = float3(L.x, 0.0, L.z) / flat;
  const float3 right = float3(toward.z, 0.0, -toward.x);
  const float frameSide = 32.0, size = frameSide / kPixelsPerMetre;  // a frame's pixels, and its metres
  const int count = int(cards[0].x);
  for (int i = 0; i < count; ++i) {
    const float3 feet = cards[1 + 2 * i].xyz;
    const float4 frame = cards[2 + 2 * i];
    const float t = dot(feet - p, toward) / flat;
    if (t <= 0.0) continue;
    const float u = dot(p - feet, right) / size + 0.5;
    const float v = (p.y + L.y * t - feet.y) / size + (frameSide - frame.w) / frameSide;
    if (u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0) continue;
    const int2 pixel = int2(floor(float2(u, 1.0 - v) * frameSide));
    const int2 at = int2(int(frame.y), int(frame.z)) * int(frameSide) + clamp(pixel, 0, int(frameSide) - 1);
    if (sheets.Load(int4(at, int(frame.x), 0)).a >= 0.5) return true;
  }
  return false;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cardMain(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= params.glass.w) return;  // glass.w cells from glass.z, as sunMain
  const uint i = (uint(params.glass.z) + id.x) % uint(params.size.w);
  const int3 c = cellAt(cells[i]);
  // Only the cells the cards' shadows can reach (render/boxlight.h cardShadowBox,
  // this frame's and the last pass's): room0.yzw to room1.xyz, local cells.
  if (any(c < int3(params.room0.yzw)) || any(c > int3(params.room1.xyz))) return;
  const float3 p = cellWorld(c);
  const bool shaded = cardShades(p);
  const uint was = carded[i];
  if (!shaded && was == 0u) return;
  // Toward shaded (255) or not (0), room0.x of the way (the frame's seconds
  // over the fade's) - only while a neighbour is shaded (the shadow moved on
  // next door); else at once, so a shadow gone or gone far leaves no ghost.
  const uint target = shaded ? 255u : 0u;
  uint now = target;
  if (was != target) {
    static const int3 kNear[6] = {int3(1, 0, 0), int3(-1, 0, 0), int3(0, 1, 0), int3(0, -1, 0), int3(0, 0, 1), int3(0, 0, -1)};
    bool near = false;
    for (int k = 0; k < 6 && !near; ++k) near = cardShades(cellWorld(c + kNear[k]));
    if (near) {
      const uint step = max(uint(params.room0.x * 255.0 + 0.5), 1u);
      now = shaded ? min(was + step, 255u) : (was > step ? was - step : 0u);
    }
  }
  carded[i] = now;
  // As composeMain lays it, with the card's shadow over it.
  const uint w = sunWalked[i];
  float3 sun = float3(float(w & 255u), float((w >> 8) & 255u), float((w >> 16) & 255u)) / 255.0;
  if (any(sun > 0.0)) sun *= smokeSun(p, params.sun.xyz, true);
  sun *= 1.0 - float(now) / 255.0;
  const float grey = dot(sun, float3(1.0, 1.0, 1.0)) / 3.0;
  const float tinted = any(abs(sun - grey) > 0.5 / 255.0) ? 1.0 : 0.0;
  store(c, float4(grey, sky[i] * smokeSky(p, float3(0.0, 1.0, 0.0), 4u, 0u, false, false, true), 1.0, tinted), sun);
}

// Light i on cell c (its world point p) through the blocks, glass and the
// smoke (exp of minus the smoke's optical depth to it, as WebBXB's lights took
// it): its colour at its drawn level; a that level. 0 where it doesn't reach.
float4 lampOne(int i, int3 c, float3 p) {
  const float4 none = float4(0.0, 0.0, 0.0, 0.0);
  const float4 a = lamps[1 + 2 * i], b = lamps[2 + 2 * i];
  const float3 d = a.xyz - float3(c);
  const float len = length(d);
  if (len > b.w) return none;
  const float k = lampBand(len, a.w, b.w, lamps[0].z, lamps[0].w);
  if (k <= 0.0) return none;
  const float3 dir = d / max(len, 1e-4);
  float3 t = walk(c, dir, len);
  if (t.x + t.y + t.z <= 0.0) return none;
  t *= exp(-smokeAlong(p, dir, len * params.world.w, true).y);
  return float4(b.rgb * k * t, k);
}

// The lights from `first` up to `end` of the list on cell c: the brightest
// that gets there, and the highest level (boxLamp in render/boxlight.cpp,
// smoke aside).
float4 lampsFrom(int first, int end, int3 c, float3 p) {
  float4 most = float4(0.0, 0.0, 0.0, 0.0);
  for (int i = first; i < end; ++i) most = max(most, lampOne(i, c, p));
  return most;
}
float4 lampsOn(int3 c, float3 p) { return lampsFrom(0, int(lamps[0].x), c, p); }

uint packLamp(float4 v) {
  const uint4 q = uint4(round(saturate(v) * 255.0));
  return q.x | (q.y << 8) | (q.z << 16) | (q.w << 24);
}
float4 unpackLamp(uint v) {
  return float4(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u), float(v >> 24)) / 255.0;
}

// Cell c's light in the texture: past the blocks alone in the lower half of
// its layers (glass.y of them), past the sprites and rigs too in the upper.
void storeLamp(int3 c, float3 rgb, uint upper) {
  for (int k = 0; k < 8; ++k) {
    uint3 at;
    if (texelOf(c, k, at)) lampLit[at + uint3(0u, 0u, upper * uint(params.glass.y))] = float4(rgb, 1.0);
  }
}

// The lights on the surface cells: all of them (glass.z 0, glass.w all), or
// a slice while a cloud rolls out (from z, w of them, wrapping round).
// glass.y the layers of half the texture (storeLamp), 0 while it's a texel. The carried light is the list's last
// (room0.x 1 when there's one), and the others' light is kept apart (the
// second half of lampWalked), so as it moves (room1.w 1) only its own walks
// are done again, on the cells in the box room0.yzw to room1.xyz (its reach,
// now and where it was), over what the others left there.
[shader("compute")]
[numthreads(64, 1, 1)]
void lampMain(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= params.glass.w) return;
  const uint n = uint(params.size.w);
  const uint idx = (uint(params.glass.z) + id.x) % n;
  const int3 c = cellAt(cells[idx]);
  const int count = int(lamps[0].x), others = count - int(params.room0.x);
  const bool alone = params.room1.w > 0.5;
  if (alone && (any(c < int3(params.room0.yzw)) || any(c > int3(params.room1.xyz)))) return;
  const float3 p = cellWorld(c);
  const uint kept = alone ? lampWalked[n + idx] : packLamp(lampsFrom(0, others, c, p));
  if (!alone) lampWalked[n + idx] = kept;
  const uint now = packLamp(max(unpackLamp(kept), lampsFrom(others, count, c, p)));
  lampWalked[idx] = now;
  if (params.glass.y == 0) return;  // the texture is a texel (no lights yet)
  storeLamp(c, unpackLamp(now).rgb, 0u);
  storeLamp(c, unpackLamp(now).rgb, 1u);
}

// Whether anything (a sprite's card turned to the light, showing the row it
// sees; a rig's boxes) is between p and a light at L.
bool lampShut(float3 p, float3 L) {
  const float3 dir = L - p;
  const float len = length(dir);
  if (cards[0].z > 0.5 && len > 1e-4 && rigBlocks(p, dir / len, len)) return true;
  const float side = 32.0, size = side / kPixelsPerMetre;  // a frame's pixels, and its metres
  const int count = int(cards[0].x);
  for (int i = 0; i < count; ++i) {
    const float4 feet = cards[1 + 2 * i], frame = cards[2 + 2 * i];
    const float2 to = L.xz - feet.xz;
    const float flat = length(to);
    if (flat < 1e-3) continue;
    const float3 toward = float3(to.x, 0.0, to.y) / flat;
    const float denom = dot(dir, toward);
    if (abs(denom) < 1e-6) continue;
    const float t = dot(feet.xyz - p, toward) / denom;
    if (t <= 0.0 || t >= 1.0) continue;
    const float3 hit = p + dir * t;
    const float u = dot(hit - feet.xyz, float3(toward.z, 0.0, -toward.x)) / size + 0.5;
    const float v = (hit.y - feet.y) / size + (side - frame.w) / side;
    if (u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0) continue;
    const int2 pixel = int2(floor(float2(u, 1.0 - v) * side));
    const int2 at = int2(int(frame.y), cardRowSeen(feet.w, int(frame.z), to)) * int(side) + clamp(pixel, 0, int(side) - 1);
    if (sheets.Load(int4(at, int(frame.x), 0)).a >= 0.5) return true;
  }
  return false;
}

// The sprites' and rigs' shadows from the lights, over the cells they can
// reach (render/boxlight.h lampShadowBox: room0.yzw to room1.xyz, this
// frame's and the last pass's), whenever a light or one of them moves: each
// cell keeps what's left of its light past them. In a shadow that's what the
// other lights bring there through the blocks: the kept walks
// with only the carried one shut (room0.x 1 with one), else walked again. (A
// light behind a wall once filled the shadow in as if the wall weren't there.)
// A cell the walks left dark is passed over.
[shader("compute")]
[numthreads(64, 1, 1)]
void lampCardMain(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= params.glass.w) return;
  const uint n = uint(params.size.w);
  const uint i = (uint(params.glass.z) + id.x) % n;
  const int3 c = cellAt(cells[i]);
  if (any(c < int3(params.room0.yzw)) || any(c > int3(params.room1.xyz))) return;
  const uint w = lampWalked[i];
  if ((w & 0xFFFFFFu) == 0u) return;
  const float3 p = cellWorld(c);
  const int count = int(lamps[0].x), others = count - int(params.room0.x);
  uint shut[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};  // a bit a light (world/lights.h kMax 256)
  bool othersShut = false, carriedShut = false;
  for (int l = 0; l < count; ++l) {
    const float4 a = lamps[1 + 2 * l];
    if (length(a.xyz - float3(c)) >= lamps[2 + 2 * l].w) continue;
    if (!lampShut(p, (a.xyz + params.world.xyz) * params.world.w)) continue;
    shut[l >> 5] |= 1u << uint(l & 31);
    if (l < others) othersShut = true;
    else carriedShut = true;
  }
  const float3 all = unpackLamp(w).rgb;
  float3 open = all;
  if (othersShut || carriedShut) {
    open = float3(0.0, 0.0, 0.0);
    if (!othersShut) {
      open = unpackLamp(lampWalked[n + i]).rgb;
    } else {
      for (int l = 0; l < count; ++l) {
        if (((shut[l >> 5] >> uint(l & 31)) & 1u) == 0u) open = max(open, lampOne(l, c, p).rgb);
      }
    }
  }
  storeLamp(c, min(open, all), 1u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void smokeMain(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= params.glass.w) return;
  const int i = int((uint(params.glass.z) + id.x) % uint(params.glass.y));
  float3 direct = float3(0.0, 0.0, 0.0), scattered = direct, iso = direct, lamp = direct;
  bool inside = false;
  int3 c = int3(0, 0, 0);
  if (cubeShown(i)) {
    const float3 p = smokeCubes[3 * i].xyz;
    // The light cell at the cube's centre (a corner of eight: the one up and
    // along +x, +z), and the world's sun and sky from there.
    c = int3(floor(p / params.world.w - params.world.xyz + 0.5 + 1e-3));
    const int3 d = params.dims.xyz;
    inside = all(c >= 0) && all(c < d);
    float3 sunIn = params.sun.y > 0.0 ? (inside ? walk(c, params.sun.xyz, 1e30) : float3(1.0, 1.0, 1.0)) : float3(0.0, 0.0, 0.0);
    const float open = inside ? dot(walk(c, float3(0.0, 1.0, 0.0), params.sun.w), float3(1.0, 1.0, 1.0)) / 3.0 : 1.0;
    // Through the smoke: the sun falls off to nothing at eight cubes, and
    // the glow spreads what gets through (WebBXB gpu/smoke.js).
    const float transmission = smokeSun(p, params.sun.xyz, true);
    const float glow = transmission * (1.0 - transmission) * 0.8;
    direct = sunIn * (transmission - glow);
    scattered = sunIn * glow;
    iso = float3(open, open, open) * smokeSky(p, float3(0.0, 1.0, 0.0), 8u, 0u, true, true, true);
    // The lights, their irradiance (the w's: smoke.slang).
    if (inside && lamps[0].x > 0.5) lamp = lampsOn(c, p).rgb * lamps[0].y;
  }
  smokeLight[4 * i] = float4(direct, lamp.r);
  smokeLight[4 * i + 1] = float4(scattered, lamp.g);
  smokeLight[4 * i + 2] = float4(iso, lamp.b);
  smokeLight[4 * i + 3] = float4(0.0, 0.0, 0.0, 0.0);  // GI's bounce: Tier B's
}

// --- The room meter (WebBXB gpu/roommeter.js) ---
// A face a lifted block hid is buried in what the box light sees, so it takes
// the room's light: the mean over every 7th surface cell inside the building
// (its column inside, between the floor and the roof) of what a face there
// gets - the ambient by the sky it sees, the sun (through glass, coloured) at
// a mean slant, the lights. One value for every cut face, eased.
static const uint kRoomStride = 7u;
static const float kRoomFixed = 256.0;

uint maskByteAt(uint i) { return (liftMask[i >> 2] >> ((i & 3u) * 8u)) & 255u; }

[shader("compute")]
[numthreads(64, 1, 1)]
void roomMain(uint3 id: SV_DispatchThreadID) {
  const uint at = id.x * kRoomStride;
  if (int(at) >= params.size.w) return;
  const int3 c = cellAt(cells[at]);
  const int3 b = int3(floor(cellWorld(c) / kBlockMetres + 0.5));
  const int3 l = b - int3(params.room0.xyz);
  if (any(l.xz < 0) || any(l.xz >= int2(64, 64)) || b.y < int(params.room0.w) || b.y >= int(params.room1.x)) return;
  if (maskByteAt(64u * 32u * 64u + uint(l.x + 64 * l.z)) == 0u) return;
  const uint w = sunWalked[at];
  const float3 sun = float3(float(w & 255u), float((w >> 8) & 255u), float((w >> 16) & 255u)) / 255.0 *
                     smokeSun(cellWorld(c), params.sun.xyz, true);
  const float open = sky[at] * smokeSky(cellWorld(c), float3(0.0, 1.0, 0.0), 4u, 0u, false, false, true);
  // The lights: walked (lampMain), or with the box light off (Tier B, which
  // doesn't walk them) taken here on the sampled cell.
  float3 lamp;
  if (params.glass.z != 0) {
    lamp = lamps[0].x > 0.5 ? lampsOn(c, cellWorld(c)).rgb * lamps[0].y : float3(0.0, 0.0, 0.0);
  } else {
    const uint lw = lampWalked[at];
    lamp = float3(float(lw & 255u), float((lw >> 8) & 255u), float((lw >> 16) & 255u)) / 255.0 * lamps[0].y;
  }
  const float3 light = params.room1.y * 0.95 * lerp(params.room1.w, 1.0, open) + params.room1.z * sun * 0.5 + lamp;
  const uint3 q = uint3(round(saturate(light / 4.0) * 4.0 * kRoomFixed));
  InterlockedAdd(room[0], q.x);
  InterlockedAdd(room[1], q.y);
  InterlockedAdd(room[2], q.z);
  InterlockedAdd(room[3], 1u);
}

// One thread: the mean toward this frame's (over half a second; at once on
// entering a room), and the sums cleared. room0.x: the frame's seconds.
[shader("compute")]
[numthreads(1, 1, 1)]
void roomEase(uint3 id: SV_DispatchThreadID) {
  const uint n = room[3];
  if (n > 0u) {
    const float3 mean = float3(float(room[0]), float(room[1]), float(room[2])) / (float(n) * kRoomFixed);
    const float3 was = float3(asfloat(room[4]), asfloat(room[5]), asfloat(room[6]));
    const float3 eased = room[7] != 0u ? lerp(was, mean, saturate(params.room0.x / 0.5)) : mean;
    room[4] = asuint(eased.x);
    room[5] = asuint(eased.y);
    room[6] = asuint(eased.z);
    room[7] = 1u;
  }
  room[0] = 0u;
  room[1] = 0u;
  room[2] = 0u;
  room[3] = 0u;
}
