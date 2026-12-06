// --- A moved box light window's carry (TerrainPass::recordCarry) ---
//
// The old window's light copied into the new one where they overlap: each
// shared block's brick (border and all) from the old atlas into the new, and
// the shared surface cells' walks (the sky, the sun, the lights, the cards'
// shade) in runs from the old lists into the new. Two dispatches, a group a
// brick or a run, looping when there are more than the groups: a copy
// region a brick took the GPU 150 ms on a 96-block window.

[[vk::binding(0, 0)]] [[vk::image_format("rgba8")]] RWTexture3D<float4> oldLit;
[[vk::binding(1, 0)]] [[vk::image_format("rgba8")]] RWTexture3D<float4> newLit;
[[vk::binding(2, 0)]] [[vk::image_format("rgba8")]] RWTexture3D<float4> oldTint;
[[vk::binding(3, 0)]] [[vk::image_format("rgba8")]] RWTexture3D<float4> newTint;
[[vk::binding(4, 0)]] StructuredBuffer<uint> pairs;  // old brick, new brick
[[vk::binding(5, 0)]] StructuredBuffer<uint> runs;   // old cell, new cell, count
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> oldSky;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> oldSun;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> oldLamp;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> oldCarded;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> newSky;
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> newSun;
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> newLamp;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint> newCarded;

struct CarryPush {
  uint4 atlas;  // xy the old atlas's bricks along x and y, zw the new's
  uint4 misc;   // x a brick's side in texels, y the count (pairs or runs), z 1 to copy the tint, w the groups
};
[[vk::push_constant]] ConstantBuffer<CarryPush> push;

uint3 brickOrigin(uint brick, uint2 atlas, uint side) {
  return uint3(brick % atlas.x, (brick / atlas.x) % atlas.y, brick / (atlas.x * atlas.y)) * side;
}

[numthreads(64, 1, 1)]
void bricksMain(uint3 group: SV_GroupID, uint lane: SV_GroupIndex) {
  const uint side = push.misc.x, texels = side * side * side;
  for (uint b = group.x; b < push.misc.y; b += push.misc.w) {
    const uint3 from = brickOrigin(pairs[2 * b], push.atlas.xy, side);
    const uint3 to = brickOrigin(pairs[2 * b + 1], push.atlas.zw, side);
    for (uint t = lane; t < texels; t += 64) {
      const uint3 at = uint3(t % side, (t / side) % side, t / (side * side));
      newLit[to + at] = oldLit[from + at];
      if (push.misc.z != 0) newTint[to + at] = oldTint[from + at];
    }
  }
}

[numthreads(64, 1, 1)]
void runsMain(uint3 group: SV_GroupID, uint lane: SV_GroupIndex) {
  for (uint r = group.x; r < push.misc.y; r += push.misc.w) {
    const uint from = runs[3 * r], to = runs[3 * r + 1], count = runs[3 * r + 2];
    for (uint i = lane; i < count; i += 64) {
      newSky[to + i] = oldSky[from + i];
      newSun[to + i] = oldSun[from + i];
      newLamp[to + i] = oldLamp[from + i];
      newCarded[to + i] = oldCarded[from + i];
    }
  }
}
