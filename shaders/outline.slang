// --- The outline round what's in reach to use (render/terrain.h ObjectOutline) ---
//
// Each of its boxes drawn again grown by a few centimetres, front faces,
// unlit and blended, last (over the flames), not writing depth; where the
// camera's ray meets the box itself it's cut, so only the rim round its edge
// shows. Depth-tested, so walls hide it. 36 vertices, made here (no vertex buffer).
// Smoothed by its coverage of each pixel: drawn a pixel and a half bigger,
// each fragment takes the share of its pixel inside the grown box and out of
// the box itself, from how long its ray is in each (it goes to nothing at
// a silhouette, along a line) over that length's change across a pixel.

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 colour;                  // rgb linear, a the opacity
  float4 lo;                      // the cube's low corner (metres), w how far it's grown
  float4 hi;                      // its high corner
  float4 eye;                     // xyz the camera; w 2 / the draw's height in pixels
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
  const float3 at = lerp(params.lo.xyz - grow, params.hi.xyz + grow, c);
  // A pixel and a half more, a pixel's metres at this corner.
  const float pixel = params.eye.w * max(dot(params.row3, float4(at, 1.0)), 1e-3) / max(length(params.row1.xyz), 1e-6);
  const float3 p = lerp(params.lo.xyz - grow - 1.5 * pixel, params.hi.xyz + grow + 1.5 * pixel, c);
  const float4 q = float4(p, 1.0);
  VertexOut out;
  out.position = float4(dot(params.row0, q), dot(params.row1, q), dot(params.row2, q), dot(params.row3, q));
  out.world = p;
  return out;
}

// How long the camera's ray through here is in the box lo..hi (the fragment 1 along it), less than 0 when it misses.
float chord(float3 inv, float3 lo, float3 hi) {
  const float3 t0 = (lo - params.eye.xyz) * inv, t1 = (hi - params.eye.xyz) * inv;
  const float3 near3 = min(t0, t1), far3 = max(t0, t1);
  // (Held near the edge: a ray along a slab misses by an endless length, which would make the step a pixel endless.)
  return clamp(min(min(far3.x, far3.y), far3.z) - max(max(near3.x, near3.y), near3.z), -0.05, 0.05);
}
float coverOf(float d) { return saturate(0.5 + d / max(length(float2(ddx(d), ddy(d))), 1e-9)); }

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  // In the grown box, and not over the box itself (the camera's ray through here meets it): the rim.
  const float3 d = in.world - params.eye.xyz;
  const float3 inv = 1.0 / (abs(d) < 1e-6 ? sign(d + 1e-12) * 1e-6 : d);
  const float grow = params.lo.w;
  const float cover = coverOf(chord(inv, params.lo.xyz - grow, params.hi.xyz + grow)) * (1.0 - coverOf(chord(inv, params.lo.xyz, params.hi.xyz)));
  if (cover <= 0.0) discard;
  return float4(params.colour.rgb, params.colour.a * cover);
}
