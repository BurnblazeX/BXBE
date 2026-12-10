// --- Rigs: posed characters' faces (render/rigs.h) ---
//
// A quad a face in binding 30, six float4: its corner, its s and t edges (in
// world metres, s right and t down seen from outside) with the pixel at the
// corner, the pixel's steps along s and t, its normal, and the rig's feet. The vertex shader
// makes six vertices a face (no vertex buffer); the fragment finds the texel
// it's in on the face's own grid - square however the cube is turned - takes
// its pixel from the skins (binding 31), cut out under half alpha, and lights
// it at the texel's centre as a model is lit, but for Tier C's box light: read
// at the feet as a sprite's is (its bricks are only near surfaces: up in the
// air there's none), the sun's N.L the face's own. Tier B: the field's sun
// and lights at the texel. The rig isn't in the box light or the
// field, so it doesn't shade itself (yet).

#include "scale.slang"
#include "lightread.slang"

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 sun;                     // xyz toward the sun, w its light
  float4 light;                   // x the ambient, y the sky floor, z 1 with the box light on
  float4 debug;                   // x the shading left out
  float4 misc;
};
[[vk::push_constant]] ConstantBuffer<Params> params;

[[vk::binding(30, 0)]] StructuredBuffer<float4> rigFaces;
[[vk::binding(31, 0)]] Texture2DArray<float4> skins;
// Tier B's field (render/field_pass.h), for the sun marched through it (kFieldSun).
[[vk::binding(14, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(15, 0)]] StructuredBuffer<uint> fieldBricks;
#include "fieldcommon.slang"
#include "smokecommon.slang"
#define FIELD_LAMP_SMOKE
#include "fieldlamp.slang"
#include "skycommon.slang"

static const float kPi = 3.14159265;
static const float kAmbientDiffuse = 0.95;

struct VertexOut {
  float4 position : SV_Position;
  float2 st : TEXCOORD0;
  nointerpolation uint face : TEXCOORD1;
};

[shader("vertex")]
VertexOut vsMain(uint vid : SV_VulkanVertexID) {
  // Counter-clockwise seen from outside: s runs right, t down.
  static const float2 kCorners[6] = {float2(0, 0), float2(0, 1), float2(1, 1), float2(0, 0), float2(1, 1), float2(1, 0)};
  const uint f = vid / 6u;
  const float2 st = kCorners[vid % 6u];
  const float3 p = rigFaces[6u * f].xyz + rigFaces[6u * f + 1u].xyz * st.x + rigFaces[6u * f + 2u].xyz * st.y;
  const float4 w = float4(p, 1.0);
  VertexOut out;
  out.position = float4(dot(params.row0, w), dot(params.row1, w), dot(params.row2, w), dot(params.row3, w));
  out.st = st;
  out.face = f;
  return out;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const uint q = 6u * in.face;
  const float4 f0 = rigFaces[q], f1 = rigFaces[q + 1u], f2 = rigFaces[q + 2u], f3 = rigFaces[q + 3u], f4 = rigFaces[q + 4u];
  const float3 feet = rigFaces[q + 5u].xyz;
  // The texel's centre on the face's own grid: its pixels along s and t.
  const float2 size = max(float2(max(abs(f3.x), abs(f3.y)), max(abs(f3.z), abs(f3.w))), float2(1.0, 1.0));
  const float2 st = (min(floor(saturate(in.st) * size), size - 1.0) + 0.5) / size;
  const float2 pixel = float2(f1.w, f2.w) + f3.xy * st.x + f3.zw * st.y;
  const float4 albedo = skins.Load(int4(int2(floor(pixel)), int(f0.w), 0));
  if (albedo.a < 0.5) discard;
  const float3 n = f4.xyz;
  const float3 at = f0.xyz + f1.xyz * st.x + f2.xyz * st.y;

  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = 1.0;
  lit.lamp = float3(0.0, 0.0, 0.0);
  if ((uint(params.light.z) & 1u) != 0 && (uint(params.debug.x) & 4u) == 0) lit = boxLitAt(feet + float3(0.0, 0.01, 0.0), float3(0.0, 1.0, 0.0));
  if (kFieldSun && clouds.head.y > 0.5) lit.sky *= smokeSky(at, n);  // Tier B: the smoke over it
  const float3 ambient = skyIrradiance(n) * (kAmbientDiffuse * lerp(params.light.y, 1.0, lit.sky));
  const float nl = max(dot(n, params.sun.xyz), 0.0);
  float3 sun = skyLight(params.sun.w) * lit.sun * nl;
  if (kFieldSun) {
    // Tier B: the field's sun at the texel.
    sun = float3(0.0, 0.0, 0.0);
    if (nl > 0.0 && params.sun.w > 0.0 && params.sun.y > 0.0)
      sun = fieldSun(at, n, params.sun.xyz) * smokeSun(at, params.sun.xyz) * skyLight(params.sun.w * nl);
  }
  if (kFieldSun && fieldLampList[0].x > 0.5 && (uint(params.debug.x) & 4u) == 0) lit.lamp = fieldLampsAt(at, n, false);
  return float4(skyAerial(albedo.rgb * (ambient + sun + lit.lamp) / kPi, at), 1.0);
}
