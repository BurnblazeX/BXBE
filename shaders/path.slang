// --- A clicked walk's path: a line lying on the ground (render/terrain.h TerrainFrame::pathLine) ---
//
// BG3's path shown: each piece a flat strip from a to b, pathWidth across,
// lifted 2 cm off the ground, unlit and blended. Six vertices, made here.

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 colour;                  // rgb linear, a the opacity
  float4 a;                       // the piece's start (metres), w its width
  float4 b;                       // its end
};
[[vk::push_constant]] ConstantBuffer<Params> params;

static const float kLift = 0.02;
static const float kPull = 0.1;  // metres

struct VertexOut {
  float4 position : SV_Position;
};

[shader("vertex")]
VertexOut vsMain(uint vertex : SV_VulkanVertexID) {
  static const float2 kCorner[6] = {float2(0, -1), float2(1, -1), float2(1, 1), float2(0, -1), float2(1, 1), float2(0, 1)};
  const float2 c = kCorner[vertex];
  const float2 along = params.b.xz - params.a.xz;
  const float2 dir = length(along) > 1e-5 ? normalize(along) : float2(1, 0);
  const float2 side = float2(-dir.y, dir.x) * (params.a.w * 0.5);
  const float3 p = lerp(params.a.xyz, params.b.xyz, c.x) + float3(side.x, 0, side.y) * c.y + float3(0, kLift, 0);
  const float4 q = float4(p, 1.0);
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
