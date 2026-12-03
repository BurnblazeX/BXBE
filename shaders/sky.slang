// --- The sky (plan §3.5) ---
//
// A full-screen triangle at the far plane (reversed Z: 0), drawn after the
// opaque passes with the depth test, so only pixels with nothing in front
// shade: a view without sky costs nothing. Its ray from the inverse
// view-projection; the sky view, the sun and moon discs, the night's floor.

#include "skycommon.slang"

struct VertexOut {
  float4 position : SV_Position;
  float2 ndc : TEXCOORD0;
};

[shader("vertex")]
VertexOut vsMain(uint vertex: SV_VulkanVertexID) {
  const float2 uv = float2((vertex << 1) & 2, vertex & 2);
  VertexOut out;
  out.ndc = uv * 2.0 - 1.0;
  out.position = float4(out.ndc, 0.0, 1.0);
  return out;
}

float3 unproject(float2 ndc, float z) {
  const float4 p = float4(ndc, z, 1.0);
  const float4 w = float4(dot(sky.inverse[0], p), dot(sky.inverse[1], p), dot(sky.inverse[2], p), dot(sky.inverse[3], p));
  return w.xyz / w.w;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  // Reversed Z: 1 the near plane, toward 0 far.
  const float3 near = unproject(in.ndc, 1.0), far = unproject(in.ndc, 0.001);
  const float3 d = normalize(far - near);
  return float4(skyRadiance(d, true), 1.0);
}
