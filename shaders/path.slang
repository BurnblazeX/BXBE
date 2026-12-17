// --- A clicked walk's path: a line lying on the ground (render/terrain.h TerrainFrame::pathLine) ---
//
// BG3's path shown: each piece a flat strip from a to b, pathWidth across,
// lifted 2 cm off the ground, unlit and blended. Six vertices, made here.
// Smoothed by its coverage of each pixel: drawn a pixel and a half wider each
// side, each fragment takes the share of its pixel the strip covers, from its
// distance to the strip's sides in pixels. Where two pieces meet each is cut
// at the bend's mitre (the line halving it), so they never overlap and blend
// twice; the path's two ends are smoothed as its sides are.

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 colour;                  // rgb linear, a the opacity
  float4 a;                       // the piece's start (metres), w its width
  float4 b;                       // its end; w 2 / the draw's height in pixels
  float4 cut;                     // xy (x, z): the mitre's way at a, zw at b, along the path; a zero way: the path ends there
};
[[vk::push_constant]] ConstantBuffer<Params> params;

static const float kLift = 0.02;
static const float kPull = 0.1;  // metres

struct VertexOut {
  float4 position : SV_Position;
  float2 xz : TEXCOORD0;  // the world's (metres)
};

[shader("vertex")]
VertexOut vsMain(uint vertex : SV_VulkanVertexID) {
  static const float2 kCorner[6] = {float2(0, -1), float2(1, -1), float2(1, 1), float2(0, -1), float2(1, 1), float2(0, 1)};
  const float2 c = kCorner[vertex];
  const float2 along = params.b.xz - params.a.xz;
  const float2 dir = length(along) > 1e-5 ? normalize(along) : float2(1, 0);
  const float half = params.a.w * 0.5;
  const float3 end = lerp(params.a.xyz, params.b.xyz, c.x) + float3(0, kLift, 0);
  // A pixel and a half past the sides (a pixel's metres at this end), and past the ends: a mitre reaches out as far
  // as the strip is wide.
  const float pixel = params.b.w * max(dot(params.row3, float4(end, 1.0)), 1e-3) / max(length(params.row1.xyz), 1e-6);
  const float margin = 1.5 * pixel;
  const float far = c.x > 0.5 ? (any(params.cut.zw != 0.0) ? 1.0 : 0.0) : (any(params.cut.xy != 0.0) ? 1.0 : 0.0);
  const float reach = far > 0.5 ? half + margin : margin;
  const float2 side = float2(-dir.y, dir.x) * (half + margin);
  const float3 p = end + float3(side.x, 0, side.y) * c.y + float3(dir.x, 0, dir.y) * (c.x > 0.5 ? reach : -reach);
  const float4 q = float4(p, 1.0);
  VertexOut o;
  o.position = float4(dot(params.row0, q), dot(params.row1, q), dot(params.row2, q), dot(params.row3, q));
  o.xz = p.xz;
  // Its depth pulled 10 cm toward the camera (the picture the same): it
  // shows over what's thin on the ground (a carpet), walls still hide it.
  // Reversed, infinite Z: depth = near / w.
  o.position.z *= o.position.w / max(o.position.w - kPull, 1e-3);
  return o;
}

// The share of the pixel on the inside of a line at signed distance d (metres, inside positive).
float coverOf(float d) { return saturate(0.5 + d / max(length(float2(ddx(d), ddy(d))), 1e-6)); }

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const float2 along = params.b.xz - params.a.xz;
  const float2 dir = length(along) > 1e-5 ? normalize(along) : float2(1, 0);
  const float half = params.a.w * 0.5;
  float cover = coverOf(half - abs(dot(in.xz - params.a.xz, float2(-dir.y, dir.x))));
  // The ends: a bend's mitre cut sharp (the next piece takes the rest of the pixel), the path's own smoothed.
  const float da = dot(in.xz - params.a.xz, any(params.cut.xy != 0.0) ? params.cut.xy : dir);
  const float db = dot(params.b.xz - in.xz, any(params.cut.zw != 0.0) ? params.cut.zw : dir);
  const float ca = coverOf(da), cb = coverOf(db);  // (every lane, for the derivatives)
  cover *= any(params.cut.xy != 0.0) ? (da >= 0.0 ? 1.0 : 0.0) : ca;
  cover *= any(params.cut.zw != 0.0) ? (db > 0.0 ? 1.0 : 0.0) : cb;
  if (cover <= 0.0) discard;
  return float4(params.colour.rgb, params.colour.a * cover);
}
