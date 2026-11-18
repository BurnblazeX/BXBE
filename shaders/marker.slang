// --- The hover border: a square ribbon round a tile (render/terrain.h TileMarker) ---
//
// WebBXB render/markers.js: an outline 0.95 of a tile across, lying on the
// tile, unlit and blended. Here a ribbon a few centimetres wide instead of a
// one-pixel line, made of eight pieces - corner to edge middle and on round -
// each at the surface's height at its ends, so it lies along a slope. Six
// vertices a piece, made here (no vertex buffer); lifted 2 cm off the ground.

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 colour;                  // rgb linear, a the opacity
  float4 centre;                  // xz the tile's middle, w the half-size in metres
  float4 heights0, heights1;      // the surface round it, from (-x, -z) toward +x
};
[[vk::push_constant]] ConstantBuffer<Params> params;

static const float kWidth = 0.05;  // metres
static const float kLift = 0.02;
static const float kPull = 0.1;  // metres

struct VertexOut {
  float4 position : SV_Position;
};

float heightAt(uint i) {
  i = i % 8;
  return i < 4 ? params.heights0[i] : params.heights1[i - 4];
}

[shader("vertex")]
VertexOut vsMain(uint vertex : SV_VulkanVertexID) {
  static const float2 kRound[8] = {float2(-1, -1), float2(0, -1), float2(1, -1), float2(1, 0),
                                   float2(1, 1),   float2(0, 1),  float2(-1, 1), float2(-1, 0)};
  // Two triangles a piece: (outer a, outer b, inner b), (outer a, inner b, inner a).
  static const uint kEnd[6] = {0, 1, 1, 0, 1, 0};
  static const uint kInner[6] = {0, 0, 1, 0, 1, 1};
  const uint piece = vertex / 6, corner = vertex % 6;
  const uint i = piece + kEnd[corner];
  const float half = params.centre.w;
  // Scaling the square in moves each side in by the same width.
  const float reach = kInner[corner] == 1 ? (half - kWidth) : half;
  const float2 xz = params.centre.xz + kRound[i % 8] * reach;
  const float4 q = float4(xz.x, heightAt(i) + kLift, xz.y, 1.0);
  VertexOut out;
  out.position = float4(dot(params.row0, q), dot(params.row1, q), dot(params.row2, q), dot(params.row3, q));
  // Its depth pulled 10 cm toward the camera (the picture the same): it
  // shows over what's thin on the ground (a carpet), walls still hide it.
  // Reversed, infinite Z: depth = near / w.
  out.position.z *= out.position.w / max(out.position.w - kPull, 1e-3);
  return out;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  return params.colour;
}
