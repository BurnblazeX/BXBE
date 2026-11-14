// --- The test pattern (A00//03) ---
//
// A compute pass that fills the scene image, so B0 can show a compute pass
// drawing to the screen and a cvar switching it. Generated, not art: a slow
// gradient with a grid of 24-pixel cells (a block's texels) that drifts.

struct Params {
  float time;
  uint width;
  uint height;
};

[[vk::push_constant]] ConstantBuffer<Params> params;
// The format is stated so the shader needs no "without format" image features.
[[vk::binding(0, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> scene;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID) {
  if (id.x >= params.width || id.y >= params.height) return;
  const float2 uv = float2(id.xy) / float2(params.width, params.height);
  const float t = params.time;

  float3 colour = float3(0.10 + 0.25 * uv.x, 0.12 + 0.18 * uv.y, 0.22 + 0.10 * sin(t * 0.5));
  const uint2 cell = (id.xy + uint2(uint(t * 24.0), 0)) / 24;
  if (((cell.x + cell.y) & 1) == 0) colour *= 0.82;
  const uint2 inCell = (id.xy + uint2(uint(t * 24.0), 0)) % 24;
  if (inCell.x == 0 || inCell.y == 0) colour = lerp(colour, float3(0.9, 0.75, 0.35), 0.35);

  scene[id.xy] = float4(colour, 1.0);
}
