// --- The trees' leaves' light (shaders/leaves.slang draws them) ---
//
// Each leaf quad's four corners read the box light outside the face, as
// boxLitAt reads it for any face, into leafLight: per face, corner by
// corner, two float4 - (the sun that gets there, the sky's share), (the
// lamps, -). Run only when the light changes (the walks, the lights, the
// cubes, the box light switched), a slice of the cubes a frame when it keeps
// changing (the sun rolling round), all of them when the cubes are new.

#include "lightread.slang"
#include "windcommon.slang"

struct Params {
  float4 row0, row1, row2, row3;
  float4 sun;
  float4 light;  // z 1 with the box light on
  float4 debug;  // x the shading left out (4: the box light)
  float4 misc;   // x the first face, y how many, z the faces in all
};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(4, 1)]] RWStructuredBuffer<float4> leafLight;

[shader("compute")]
[numthreads(64, 1, 1)]
void lightMain(uint3 id: SV_DispatchThreadID) {
  const uint total = uint(params.misc.z), t = id.x;
  if (t / 4u >= uint(params.misc.y) || total == 0u) return;
  const uint entry = (uint(params.misc.x) + t / 4u) % total;
  const uint k = t % 4u;
  const float4 c = leafQuadA(entry);
  const uint face = uint(floor(c.w)) / 4u;
  BoxLit lit;
  lit.sun = float3(1.0, 1.0, 1.0);
  lit.sky = 1.0;
  lit.lamp = float3(0.0, 0.0, 0.0);
  if ((uint(params.light.z) & 1u) != 0 && (uint(params.debug.x) & 4u) == 0) {
    lit = boxLitAt(c.xyz + leafCorner(face, k, leafQuadB(entry).xy), kLeafNormals[face], true, false);
  }
  const uint at = entry * 8u + k * 2u;
  leafLight[at] = float4(lit.sun, lit.sky);
  leafLight[at + 1u] = float4(lit.lamp, 0.0);
}
