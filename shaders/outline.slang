// --- The outline round what's in reach to use (render/terrain.h ObjectOutline) ---
//
// Each of its boxes drawn again grown by a few centimetres, front faces,
// unlit and blended, last (over the flames), not writing depth; where the
// camera's ray meets the box itself it's cut, so only the rim round its edge
// shows. Depth-tested, so walls hide it. 36 vertices, made here (no vertex buffer).

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 colour;                  // rgb linear, a the opacity
  float4 lo;                      // the cube's low corner (metres), w how far it's grown
  float4 hi;                      // its high corner
  float4 eye;                     // xyz the camera
};
[[vk::push_constant]] ConstantBuffer<Params> params;

struct VertexOut {
  float4 position : SV_Position;
  float3 world : TEXCOORD0;
};

[shader("vertex")]
VertexOut vsMain(uint vertex : SV_VulkanVertexID) {
  // Two triangles a face, counter-clockwise from outside: -x, +x, -y, +y, -z, +z.
  static const uint3 kCorner[36] = {
      uint3(0, 0, 0), uint3(0, 0, 1), uint3(0, 1, 1), uint3(0, 0, 0), uint3(0, 1, 1), uint3(0, 1, 0),
      uint3(1, 0, 0), uint3(1, 1, 0), uint3(1, 1, 1), uint3(1, 0, 0), uint3(1, 1, 1), uint3(1, 0, 1),
      uint3(0, 0, 0), uint3(1, 0, 0), uint3(1, 0, 1), uint3(0, 0, 0), uint3(1, 0, 1), uint3(0, 0, 1),
      uint3(0, 1, 0), uint3(0, 1, 1), uint3(1, 1, 1), uint3(0, 1, 0), uint3(1, 1, 1), uint3(1, 1, 0),
      uint3(0, 0, 0), uint3(0, 1, 0), uint3(1, 1, 0), uint3(0, 0, 0), uint3(1, 1, 0), uint3(1, 0, 0),
      uint3(0, 0, 1), uint3(1, 0, 1), uint3(1, 1, 1), uint3(0, 0, 1), uint3(1, 1, 1), uint3(0, 1, 1)};
  const float3 c = float3(kCorner[vertex]);
  const float grow = params.lo.w;
  const float3 p = lerp(params.lo.xyz - grow, params.hi.xyz + grow, c);
  const float4 q = float4(p, 1.0);
  VertexOut out;
  out.position = float4(dot(params.row0, q), dot(params.row1, q), dot(params.row2, q), dot(params.row3, q));
  out.world = p;
  return out;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  // Over the box itself (the camera's ray through here meets it): not the rim.
  const float3 d = in.world - params.eye.xyz;
  const float3 inv = 1.0 / (abs(d) < 1e-6 ? sign(d + 1e-12) * 1e-6 : d);
  const float3 t0 = (params.lo.xyz - params.eye.xyz) * inv, t1 = (params.hi.xyz - params.eye.xyz) * inv;
  const float3 near3 = min(t0, t1), far3 = max(t0, t1);
  if (max(max(near3.x, near3.y), near3.z) <= min(min(far3.x, far3.y), far3.z)) discard;
  return params.colour;
}
