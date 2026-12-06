// --- The cloud spells' cubes' light in Tier B: through the field (smoke.slang draws them) ---
//
// What boxlight.slang smokeMain finds in Tier C, from Tier B's light: per
// cube, at its centre, the sun the field lets through (fieldSun: leaves and
// glass tint it, the cone or rays as the terrain's), the sky's share
// kSmokeSkyRays cosine-weighted rays upward (fieldSkySeen), and Tier B's
// lights (fieldlamp.slang), even all round (no N.L: a cube is a lump of
// smoke). Through the smoke as Tier C: the sun falls off to nothing at
// kSunBoxes cubes and the glow spreads what gets through, each light the
// same toward its flame; the sky by the smoke over it; GI's bounce (gicommon.slang
// giHitEntry: kSmokeBounceRays rays all round, each through the smoke to what
// it hit, gained). Writes the same smokeLight words: (direct, lamp r),
// (scattered, lamp g), (sky, lamp b), (bounce, -). misc.w 2: the lamps alone,
// 3: the bounce alone (a slice a frame while GI runs), the rest kept.

#include "smokecommon.slang"
[[vk::binding(14, 0)]] StructuredBuffer<uint> fieldTiles;
[[vk::binding(15, 0)]] StructuredBuffer<uint> fieldBricks;
#include "fieldcommon.slang"
#include "fieldlamp.slang"
#include "texelkey.slang"
#define GI_READ
#include "gicommon.slang"

struct Params {
  float4 row0, row1, row2, row3;
  float4 sun;    // xyz toward the sun, w its light
  float4 light;
  float4 debug;
  float4 misc;   // x the first cube, y how many, z the cubes in all, w 2: the lamps alone
};
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(3, 1)]] RWStructuredBuffer<float4> smokeLight;

static const uint kSmokeSkyRays = 8;
static const uint kSmokeBounceRays = 12;
static const float kSmokeBounceReach = 16.0;  // metres

// GI's bounce on a cube at p, even all round (gicommon.slang giBounceAround,
// each ray through the smoke to what it hit as a light's is), gained; 0
// without GI.
float3 smokeBounce(float3 p) {
  if (!kFieldSun || giGain() <= 0.0) return float3(0.0, 0.0, 0.0);
  const float3 o = fieldLocal(p);
  const int3 tiles = fieldTileCount();
  if (any(o < 0.0) || any(o >= float3(tiles * kFieldVoxels))) return float3(0.0, 0.0, 0.0);
  const int steps = (tiles.x + tiles.y + tiles.z) * kFieldVoxels;
  const float voxel = asfloat(fieldTiles[3]);
  float3 sum = float3(0.0, 0.0, 0.0);
  for (uint i = 0u; i < kSmokeBounceRays; ++i) {
    const float z = 1.0 - 2.0 * (float(i) + 0.5) / float(kSmokeBounceRays);
    const float r = sqrt(max(1.0 - z * z, 0.0)), phi = float(i) * 2.3999632;
    const float3 d = float3(r * cos(phi), z, r * sin(phi));
    const FieldHit h = fieldMarch(o, d, kSmokeBounceReach / voxel, steps, tiles, 0.0);
    float3 L;
    if (giHitEntry(o, d, h, L)) sum += L * (1.0 - saturate(smokeAlong(p, d, h.t * voxel).x / kSunBoxes));
  }
  return sum * (kGiPi / float(kSmokeBounceRays) * giGain());
}
static const float kCubeSkyReach = 32.0;  // metres (texelsun.slang kSkyReach)

// Tier B's lights at p in the cloud: fieldlamp.slang's falloff and shadow,
// even all round, each through the smoke on the way to its flame as the sun
// is (nothing left at kSunBoxes cubes), so a cloud is lit at its near side.
float3 smokeLamps(float3 p) {
  const int count = int(fieldLampList[0].x);
  float3 sum = float3(0.0, 0.0, 0.0);
  for (int i = 0; i < count; ++i) {
    const float4 a = fieldLampList[1 + 3 * i], b = fieldLampList[2 + 3 * i];
    const float3 to = a.xyz - p;
    const float d = length(to);
    if (d >= b.w || !any(b.rgb > 0.0)) continue;
    const float3 dir = to / max(d, 1e-4);
    const float through = 1.0 - saturate(smokeAlong(p, dir, max(d - a.w, 0.0), true).x / kSunBoxes);
    if (through <= 0.0) continue;
    sum += b.rgb * (fieldLampFalloff(d, b.w) * through * fieldLampShadow(p, dir, a.xyz, a.w));
  }
  return sum * fieldLampList[0].y;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void smokeMain(uint3 id: SV_DispatchThreadID) {
  if (id.x >= uint(params.misc.y) || params.misc.z < 0.5) return;
  const int i = int((uint(params.misc.x) + id.x) % uint(params.misc.z));
  const bool shown = cubeShown(i);
  const float3 p = smokeCubes[3 * i].xyz;
  if (params.misc.w > 2.5) {
    smokeLight[4 * i + 3] = float4(shown ? smokeBounce(p) : float3(0.0, 0.0, 0.0), 0.0);
    return;
  }
  float3 lamp = float3(0.0, 0.0, 0.0);
  if (shown && fieldLampList[0].x > 0.5) lamp = smokeLamps(p);
  if (params.misc.w > 1.5) {
    smokeLight[4 * i].w = lamp.r;
    smokeLight[4 * i + 1].w = lamp.g;
    smokeLight[4 * i + 2].w = lamp.b;
    return;
  }
  float3 direct = float3(0.0, 0.0, 0.0), scattered = direct, iso = direct;
  if (shown) {
    const float3 L = params.sun.xyz;
    const float3 sunIn = params.sun.w > 0.0 && L.y > 0.0 ? fieldSun(p, L, L) : float3(0.0, 0.0, 0.0);
    const float open = fieldSkySeen(p, float3(0.0, 1.0, 0.0), kSmokeSkyRays, kCubeSkyReach);
    const float transmission = smokeSun(p, L, true);
    const float glow = transmission * (1.0 - transmission) * 0.8;
    direct = sunIn * (transmission - glow);
    scattered = sunIn * glow;
    iso = float3(open, open, open) * smokeSky(p, float3(0.0, 1.0, 0.0), 8u, 0u, true, true, true);
  }
  smokeLight[4 * i] = float4(direct, lamp.r);
  smokeLight[4 * i + 1] = float4(scattered, lamp.g);
  smokeLight[4 * i + 2] = float4(iso, lamp.b);
  smokeLight[4 * i + 3] = float4(shown ? smokeBounce(p) : float3(0.0, 0.0, 0.0), 0.0);
}
