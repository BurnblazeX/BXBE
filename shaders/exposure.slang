// --- Auto exposure's meter (the `autoexposure` module; WebBXB gpu/exposure.js) ---
//
// A 64 x 64 grid over the scene: each sample's log2 luminance (from 2^-16 up,
// fixed point, 256 a stop) summed with atomics into this frame slot's two
// words. The CPU reads them back when the slot comes round again and eases
// the exposure toward middle grey (renderer.cpp).

struct Params {
  uint width, height, slot, pad;
};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> scene;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> meter;  // per frame slot: sum, count

static const float kLogMin = -16.0, kLogScale = 256.0;

[shader("compute")]
[numthreads(8, 8, 1)]
void meterMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= 64u || id.y >= 64u) return;
  const uint2 p = uint2((float2(id.xy) + 0.5) / 64.0 * float2(params.width, params.height));
  const float l = dot(scene[p].rgb, float3(0.2126, 0.7152, 0.0722));
  const uint q = uint(clamp((log2(max(l, exp2(kLogMin))) - kLogMin) * kLogScale, 0.0, 32.0 * kLogScale - 1.0));
  InterlockedAdd(meter[params.slot * 2u], q);
  InterlockedAdd(meter[params.slot * 2u + 1u], 1u);
}
