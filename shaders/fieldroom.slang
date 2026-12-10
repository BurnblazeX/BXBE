// --- Tier B's room meter: the light in the room Bob is in, from the field ---
//
// Tier C's is boxlight.slang roomMain, over the box light's surface cells;
// Tier B has no box light, so this samples the room's air instead: a point
// a thread, one per inside column (the lift mask's inside layer) and block
// level from the floor to under the roof, jittered over the block each frame
// and skipped where it's within a voxel and a half of anything solid. Each
// takes the sun through the field (fieldSun, toward the sun), the sky's
// share (fieldSkySeen, kRoomSkyRays up), Tier B's lights (fieldlamp.slang,
// all round), the smoke on the sun and the sky, and adds the light
// boxlight.slang roomMain would into the same sums; roomEase (the same as
// boxlight.slang's) eases the mean the draws read for the faces lifted
// blocks hid (terrain.slang) and the smoke's room light (smoke.slang).

#include "lightread.slang"
[[vk::binding(14, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(15, 0)]] StructuredBuffer<uint> fieldBricks;
#include "fieldcommon.slang"
#include "fieldlamp.slang"
#include "interiorcommon.slang"
#include "smokecommon.slang"

struct Params {
  float4 row0;  // the mask's origin (block cell 0), xyz; w the floor's block y
  float4 row1;  // x the roof's block y, y the ambient, z the sun, w the sky's floor
  float4 row2;  // x the frame (the jitter), y the frame's seconds (roomEase)
  float4 row3;
  float4 sun;   // xyz toward it, w its height
  float4 light, debug, misc;
};
[[vk::push_constant]] ConstantBuffer<Params> params;
// rgb sums and a count (fixed point, 1/256), then the eased mean light (floats), primed.
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> room;

static const float kRoomFixed = 256.0;  // boxlight.slang's
static const uint kRoomSkyRays = 4;
static const uint kRoomShare = 8;  // a point is lit a frame in this many (a power of two)
static const float kRoomSkyReach = 32.0;  // metres (texelsun.slang kSkyReach)

uint roomHash(uint x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}
float roomUnit(uint h) { return float(h >> 8) / 16777216.0; }

// x: a run of kRoomShare columns (x + 64 z), y: the level over the floor.
// An eighth of the points a frame, in turn (the mean is eased over half a
// second, so it's the same): a thread the run's point whose turn it is
// ((point x 5 + level x 3 + frame) % 8 == 0), so no lane waits idle.
[shader("compute")]
[numthreads(64, 1, 1)]
void roomMain(uint3 gid: SV_DispatchThreadID) {
  const uint turn = (0u - 5u * (gid.y * 3u + uint(params.row2.x))) & (kRoomShare - 1u);
  const uint3 id = uint3(gid.x * kRoomShare + turn, gid.y, 0u);
  const int2 col = int2(int(id.x % 64u), int(id.x / 64u));
  const int level = int(params.row0.w) + int(id.y);
  if (col.y >= 64 || level >= int(params.row1.x)) return;
  if (insideColumn(col) <= 0.0) return;
  const uint h = roomHash(id.x * 977u + id.y * 7919u + uint(params.row2.x) * 0x9e3779b9u);
  const float3 off = float3(roomUnit(h), roomUnit(roomHash(h + 1u)), roomUnit(roomHash(h + 2u)));
  const float3 b = float3(params.row0.x + float(col.x), float(level), params.row0.z + float(col.y));
  // A block's centre is its cell times its size; the point anywhere in its middle 80% (its height 70%).
  const float3 p = (b + (off - 0.5) * float3(0.8, 0.7, 0.8)) * kBlockMetres;
  const int3 tiles = fieldTileCount();
  const int3 v = int3(floor(fieldLocal(p)));
  if (any(v < 0) || any(v >= tiles * kFieldVoxels) || fieldDistance(v, tiles) < 1.5) return;
  const float3 up = float3(0.0, 1.0, 0.0), L = params.sun.xyz;
  float3 sun = float3(0.0, 0.0, 0.0);
  if (params.sun.w > 0.0 && L.y > 0.0) sun = fieldSun(p, L, L) * smokeSun(p, L, true);
  const float open = fieldSkySeen(p, up, kRoomSkyRays, kRoomSkyReach) * smokeSky(p, up, 4u, 0u, false, false, true);
  gLampDisc = false;  // a mean over the room: the centre ray's glass and leaves
  const float3 lamp = fieldLampList[0].x > 0.5 ? fieldLampsAt(p, up, false, 1.0) : float3(0.0, 0.0, 0.0);
  const float3 light = params.row1.y * 0.95 * lerp(params.row1.w, 1.0, open) + params.row1.z * sun * 0.5 + lamp;
  const uint3 q = uint3(round(saturate(light / 4.0) * 4.0 * kRoomFixed));
  InterlockedAdd(room[0], q.x);
  InterlockedAdd(room[1], q.y);
  InterlockedAdd(room[2], q.z);
  InterlockedAdd(room[3], 1u);
}

// One thread: the mean toward this frame's (over half a second; at once on
// entering a room), and the sums cleared. row2.y: the frame's seconds.
[shader("compute")]
[numthreads(1, 1, 1)]
void roomEase(uint3 id: SV_DispatchThreadID) {
  const uint n = room[3];
  if (n > 0u) {
    const float3 mean = float3(float(room[0]), float(room[1]), float(room[2])) / (float(n) * kRoomFixed);
    const float3 was = float3(asfloat(room[4]), asfloat(room[5]), asfloat(room[6]));
    const float3 eased = room[7] != 0u ? lerp(was, mean, saturate(params.row2.y / 0.5)) : mean;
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
