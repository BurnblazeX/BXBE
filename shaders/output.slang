// --- The output pass (A00//03) ---
//
// Copies the scene image to the swapchain image inside the frame's render
// pass, as a full-screen triangle. Nearest sampling, so texels stay sharp.
// Tone mapping (AgX) moves in here later (plan §3.1).

[[vk::binding(0, 0)]] Sampler2D scene;
// x: quarter turns clockwise the picture goes in (a phone's pre-rotated swapchain, render/rendertarget.h).
struct Turn {
  int quarters;
};
[[vk::push_constant]] ConstantBuffer<Turn> turn;

struct VertexOut {
  float4 position : SV_Position;
  float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOut vsMain(uint vertex: SV_VulkanVertexID) {  // not SV_VertexID: that needs draw parameters
  // One triangle that covers the screen: (0,0), (2,0), (0,2) in uv.
  const float2 uv = float2((vertex << 1) & 2, vertex & 2);
  VertexOut out;
  out.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
  // The image's (u, v) is the picture's (v, 1 - u) a quarter on, (1 - v, u) three.
  out.uv = turn.quarters == 1 ? float2(uv.y, 1.0 - uv.x) : (turn.quarters == 3 ? float2(1.0 - uv.y, uv.x) : uv);
  return out;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  return float4(scene.Sample(in.uv).rgb, 1.0);
}
