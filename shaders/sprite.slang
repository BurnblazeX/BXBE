// --- Sprites: a character's frame on a card (render/sprites.h) ---
//
// One card a sprite, six vertices made here (no vertex buffer). It turns to
// face the camera's heading and leans back toward its pitch, up to 22.5
// degrees (WebBXB's MAX_CHARACTER_TILT: upright looked squashed under the
// steep camera, a full tilt swung the top into the blocks behind). The frame
// is 32 x 32 pixels, two metres at 16 a metre, with the feet pixel row at the
// sprite's feet and the frame's middle column over them. Pixels under half
// alpha are discarded; the rest are lit as the terrain is, by the box light
// read where the sprite stands - its sun, sky and lights - with the sun on the card
// wrapped (0.5 + 0.5 N.L) so a sprite with the sun behind it isn't black.

#include "lightread.slang"

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 sun;                     // xyz toward the sun, w its light
  float4 light;                   // x the ambient's light, y the sky floor, z 1 with the box light on
  float4 card;                    // xyz the feet, w the camera's heading
  float4 frame;                   // x layer, y column, z row, w the feet's pixel row from the frame's top
};
[[vk::push_constant]] ConstantBuffer<Params> params;

// The sheets: one layer an animation, rows top-down as the PNGs have them.
[[vk::binding(4, 0)]] Texture2DArray<float4> sheets;

static const float kPi = 3.14159265;
static const float kFrame = 32.0;           // pixels a side
static const float kPixelsPerMetre = 16.0;
static const float kLean = 0.39269908;      // 22.5 degrees
static const float kAmbientDiffuse = 0.95;

struct VertexOut {
  float4 position : SV_Position;
  float2 uv : TEXCOORD0;  // across the frame, 0..1, v up
};

[shader("vertex")]
VertexOut vsMain(uint vertex : SV_VulkanVertexID) {
  static const float2 kCorners[6] = {float2(0, 0), float2(1, 0), float2(1, 1), float2(0, 0), float2(1, 1), float2(0, 1)};
  const float2 uv = kCorners[vertex];
  const float h = params.card.w;
  // The camera's right, and away from it along the ground (movement.h's screen basis).
  const float3 right = float3(cos(h), 0.0, -sin(h));
  const float3 away = float3(-sin(h), 0.0, -cos(h));
  const float3 up = float3(0.0, cos(kLean), 0.0) + away * sin(kLean);
  const float size = kFrame / kPixelsPerMetre;
  const float below = (kFrame - params.frame.w) / kPixelsPerMetre;  // the frame under the feet
  const float3 p = params.card.xyz + right * ((uv.x - 0.5) * size) + up * (uv.y * size - below);
  VertexOut out;
  const float4 q = float4(p, 1.0);
  out.position = float4(dot(params.row0, q), dot(params.row1, q), dot(params.row2, q), dot(params.row3, q));
  out.uv = uv;
  return out;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const int2 pixel = int2(floor(float2(in.uv.x, 1.0 - in.uv.y) * kFrame - 1e-4));
  const int2 at = int2(int(params.frame.y), int(params.frame.z)) * int(kFrame) + clamp(pixel, 0, int(kFrame) - 1);
  const float4 albedo = sheets.Load(int4(at, int(params.frame.x), 0));
  if (albedo.a < 0.5) discard;
  const float h = params.card.w;
  const float3 toward = float3(sin(h), 0.0, cos(h));  // the card's face, toward the camera
  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = 1.0;
  lit.lamp = float3(0.0, 0.0, 0.0);
  if (params.light.z > 0.5) lit = boxLitAt(params.card.xyz + float3(0.0, 0.01, 0.0), float3(0.0, 1.0, 0.0));
  const float ambient = params.light.x * kAmbientDiffuse * lerp(params.light.y, 1.0, lit.sky);
  const float3 sun = params.sun.w * lit.sun * (0.5 + 0.5 * dot(toward, params.sun.xyz));
  return float4(albedo.rgb * (ambient + sun + lit.lamp) / kPi, 1.0);
}
