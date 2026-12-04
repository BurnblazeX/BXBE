// --- The trees' leaves' light (shaders/leaves.slang draws them) ---
//
// Each leaf quad's four corners read the box light outside the face, as
// boxLitAt reads it for any face, into leafLight: per face, corner by
// corner, two float4 - (the sun that gets there, the sky's share), (the
// lamps, -). Run only when the light changes (the walks, the lights, the
// cubes, the box light switched), a slice of the cubes a frame when it keeps
// changing (the sun rolling round), all of them when the cubes are new.
//
// Tier B (kFieldSun; no box light): through the field instead. The sun is
// the field's at the corner (fieldSun: the leaves and glass on its way, a
// half voxel off the face, so the leaf's own cell is behind it), the sky's
// share kLeafSkyRays cosine-weighted rays off the face (fieldSkySeen), run
// when the field changes or the sun turns; the lamps Tier B's lights
// (fieldlamp.slang, wrapped round the face as a sprite's), in a pass of
// their own (misc.w 2) whenever their list changes.

#include "lightread.slang"
#include "windcommon.slang"
[[vk::binding(14, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(15, 0)]] StructuredBuffer<uint> fieldBricks;
#include "fieldcommon.slang"
#include "fieldlamp.slang"

struct Params {
  float4 row0, row1, row2, row3;
  float4 sun;
  float4 light;  // z 1 with the box light on
  float4 debug;  // x the shading left out (4: the box light)
  float4 misc;   // x the first face, y how many, z the faces in all, w 1: the sun alone again (the sky kept), 2: Tier B's lamps alone
};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(4, 1)]] RWStructuredBuffer<float4> leafLight;

static const uint kLeafSkyRays = 12;
static const float kLeafSkyReach = 32.0;  // metres (texelsun.slang kSkyReach)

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
  const float3 p = c.xyz + leafCorner(face, k, leafQuadB(entry).xy);
  const uint at = entry * 8u + k * 2u;
  if (kFieldSun) {
    const float3 n = kLeafNormals[face];
    if (params.misc.w > 1.5) {
      leafLight[at + 1u] = float4(fieldLampList[0].x > 0.5 ? fieldLampsAt(p, n, false, 1.0) : float3(0.0, 0.0, 0.0), 0.0);
      return;
    }
    lit.sun = params.sun.w > 0.0 && params.sun.y > 0.0 ? fieldSun(p, n, params.sun.xyz) : float3(0.0, 0.0, 0.0);
    lit.sky = params.misc.w > 0.5 ? leafLight[at].w : fieldSkySeen(p, n, kLeafSkyRays, kLeafSkyReach);  // the sun turning: its sky stays
    leafLight[at] = float4(lit.sun, lit.sky);  // the lamps are their own pass's
    return;
  } else if ((uint(params.light.z) & 1u) != 0 && (uint(params.debug.x) & 4u) == 0) {
    lit = boxLitAt(p, kLeafNormals[face], true, false);
  }
  leafLight[at] = float4(lit.sun, lit.sky);
  leafLight[at + 1u] = float4(lit.lamp, 0.0);
}
