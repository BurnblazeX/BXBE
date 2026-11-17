// --- The wind, and the trees' leaf cubes (set 0, binding 13; render/terrain.h) ---
//
// One buffer: a head of kLeafHead float4, written every frame, then a float4
// per leaf face drawn (its cube's centre in metres; w the face x 4 + species,
// plus its height in the crown, 0..0.999), then the order they're drawn in
// (a uint each, four to a float4: nearest the camera first). The head:
//   [0] xz the way the wind blows (unit), y its strength (1 a breeze)
//   [1] xyz where the player stands, w 1 when there's one (the crown thins
//       round the camera's view of them)
//   [2] xyz the camera's view direction
//   [3] x how many faces
//   [4 + 4 s + k] species s's leaf colour k (dark to light), linear
[[vk::binding(13, 0)]] StructuredBuffer<float4> leafCubes;
static const int kLeafHead = 20;

float2 windDir() { return leafCubes[0].xz; }
float windStrength() { return leafCubes[0].y; }

// The face drawn at slot i (the order).
uint leafCubeAt(uint i) {
  const uint count = uint(leafCubes[3].x);
  const float4 o = leafCubes[kLeafHead + int(count + i / 4u)];
  return asuint(o[i % 4u]);
}

static const float kLeafCube = 0.5;
static const float3 kLeafNormals[6] = {float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0),
                                       float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1)};
// Corner k (0..3, counter-clockwise from outside) of face f of a unit cube about its centre.
float3 leafCorner(uint face, uint k) {
  float3 t1, t2;
  switch (face) {
    case 0: t1 = float3(0, 1, 0); t2 = float3(0, 0, 1); break;
    case 1: t1 = float3(0, 0, 1); t2 = float3(0, 1, 0); break;
    case 2: t1 = float3(0, 0, 1); t2 = float3(1, 0, 0); break;
    case 3: t1 = float3(1, 0, 0); t2 = float3(0, 0, 1); break;
    case 4: t1 = float3(1, 0, 0); t2 = float3(0, 1, 0); break;
    default: t1 = float3(0, 1, 0); t2 = float3(1, 0, 0); break;
  }
  static const float2 kQuad[4] = {float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, 1)};
  return 0.5 * (kLeafNormals[face] + t1 * kQuad[k].x + t2 * kQuad[k].y);
}
