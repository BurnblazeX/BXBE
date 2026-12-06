// --- Auto exposure's meter (the `autoexposure` module) ---
//
// A histogram of the scene's log2 luminance: a pixel a 4 x 4 block (its
// middle), kMeterBins bins from kMeterLogMin to kMeterLogMax (24 EV, 0.1875 a
// bin), each counted 1 to 4 times by how near the picture's middle it is
// (where Bob is). A group sums its own in shared memory, then adds it into
// this frame slot's bins. The CPU reads them when the slot comes round again,
// takes the mean log luminance between two percentiles (exposure_low,
// exposure_high: the darkest and brightest tails, a black corner or the sun
// on a window, don't move it) and eases the exposure toward middle grey
// (renderer.cpp updateExposure).

struct Params {
  uint width, height, slot, pad;
};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> scene;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> meter;  // per frame slot: kMeterBins counts

static const uint kMeterBins = 128;  // render/renderer.cpp kMeterBins
static const float kMeterLogMin = -16.0, kMeterLogMax = 8.0;

groupshared uint bins[kMeterBins];

[shader("compute")]
[numthreads(16, 16, 1)]
void meterMain(uint3 id: SV_DispatchThreadID, uint gi: SV_GroupIndex) {
  if (gi < kMeterBins) bins[gi] = 0u;
  GroupMemoryBarrierWithGroupSync();
  const uint2 p = id.xy * 4u + 2u;
  if (p.x < params.width && p.y < params.height) {
    const float l = dot(scene[p].rgb, float3(0.2126, 0.7152, 0.0722));
    const float f = (log2(max(l, exp2(kMeterLogMin))) - kMeterLogMin) / (kMeterLogMax - kMeterLogMin);
    const uint bin = uint(clamp(f * float(kMeterBins), 0.0, float(kMeterBins - 1u)));
    // The middle counts most: 4 there, 1 at the corners (by the picture's height, so it's round).
    const float2 q = (float2(p) - 0.5 * float2(params.width, params.height)) / (0.5 * float(params.height));
    const uint w = 1u + uint(round(3.0 * saturate(1.0 - 0.5 * dot(q, q))));
    InterlockedAdd(bins[bin], w);
  }
  GroupMemoryBarrierWithGroupSync();
  if (gi < kMeterBins && bins[gi] != 0u) InterlockedAdd(meter[params.slot * kMeterBins + gi], bins[gi]);
}
