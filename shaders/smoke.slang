// --- The cloud spells' cubes, drawn (Tier C; WebBXB gpu/smoke.js, gpu/smokeview.js) ---
//
// One instanced cube per cube that can be seen (render/terrain.h lists them):
// its full 0.5 m cell at rest. It grows in as the cloud rolls out to it, or
// as it comes after the cast (born), shrinks out as it goes (died), and
// breathes, swelling larger and back with a wave through the cloud. While
// the cloud rolls out every cube shows from its arrival until it's enclosed
// (and a little after), so the front grows layer by layer; after that only
// the ones open to air (enclosed share 1e9), and one a newcomer covers until
// the newcomer has grown over it.
//
// Its light is the box light kernel's (boxlight.slang smokeMain; Tier B's
// through the field, smokefield.slang): the sun
// direct, taking the face's N.L; the sun scattered in the smoke, which shows
// a soft value noise on the texel grid drifting through the cloud; and the
// sky, lighting it evenly. The colour is the spell's. Each cube has a sliver
// of depth bias of its own, so faces of two cubes crossing flush don't flicker.

#include "smokecommon.slang"
#include "interiorcommon.slang"
#include "windcommon.slang"
#include "skycommon.slang"
[[vk::binding(3, 1)]] StructuredBuffer<float4> smokeLight;
// The room's mean light under a lifted roof (terrain.slang's, boxlight.slang's room meter).
[[vk::binding(8, 0)]] StructuredBuffer<uint> roomMeter;

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 sun;                     // xyz toward the sun, w its light
  float4 light;                   // x the ambient's light
  float4 debug;
};
[[vk::push_constant]] ConstantBuffer<Params> params;

static const float kPi = 3.14159265;
// The look (WebBXB DEFAULT_SMOKE).
static const float kWave = 0.22, kSpeed = 2.2, kNoise = 0.35, kDrift = 0.12;
static const float kSunGain = 1.0, kSkyGain = 0.6;
static const float kDepthBias = 2e-6;

// A cube's 36 corners (two triangles a face, counter-clockwise from outside) and normals.
static const float3 kNormals[6] = {float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0),
                                   float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1)};

float3 corner(uint v, out float3 n) {
  const uint face = v / 6u, k = v % 6u;
  n = kNormals[face];
  // The face's two tangents, so (t1 x t2) = n.
  float3 t1, t2;
  switch (face) {
    case 0: t1 = float3(0, 1, 0); t2 = float3(0, 0, 1); break;
    case 1: t1 = float3(0, 0, 1); t2 = float3(0, 1, 0); break;
    case 2: t1 = float3(0, 0, 1); t2 = float3(1, 0, 0); break;
    case 3: t1 = float3(1, 0, 0); t2 = float3(0, 0, 1); break;
    case 4: t1 = float3(1, 0, 0); t2 = float3(0, 1, 0); break;
    default: t1 = float3(0, 1, 0); t2 = float3(1, 0, 0); break;
  }
  static const float2 kQuad[6] = {float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(-1, 1)};
  const float2 q = kQuad[k];
  return 0.5 * (n + t1 * q.x + t2 * q.y);
}

float hash3(float3 v) { return frac(sin(dot(v, float3(12.9898, 78.233, 37.719))) * 43758.5453); }

struct VertexOut {
  float4 position : SV_Position;
  float3 world : TEXCOORD0;
  nointerpolation float3 normal : TEXCOORD1;
  nointerpolation float3 direct : TEXCOORD2;
  nointerpolation float3 scattered : TEXCOORD3;
  nointerpolation float3 iso : TEXCOORD4;
  nointerpolation float3 lamp : TEXCOORD6;
  nointerpolation float3 colour : TEXCOORD5;
};

[shader("vertex")]
VertexOut vsMain(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID) {
  const int i = int(instance);
  const float4 a = smokeCubes[3 * i], e = smokeCubes[3 * i + 1], s = smokeCubes[3 * i + 2];
  const int k = int(a.w);
  const float now = clouds.head.x;
  const float since = now - clouds.slot[k].lo.w;
  const bool shown = since < e.y * clouds.slot[k].hi.w + kGrowIn + kEnclosedDelay || now < s.x;
  const float life = smoothstep(e.z, e.z + kGrowIn, now) * (1.0 - smoothstep(e.w, e.w + kGrowIn, now));
  const float swell = 0.5 - 0.5 * cos(now * kSpeed - dot(a.xyz, float3(1.1, 1.7, 0.8)) * 2.0);
  const float scale = shown ? smokeGrowth(k, e.x) * life * (1.0 + kWave * swell) : 0.0;
  float3 n;
  const float3 p = a.xyz + corner(vertex, n) * (kGridMetres * scale);
  const float4 q = float4(p, 1.0);
  VertexOut out;
  out.position = float4(dot(params.row0, q), dot(params.row1, q), dot(params.row2, q), dot(params.row3, q));
  out.position.z += hash3(a.xyz) * kDepthBias * out.position.w;  // reversed Z: a sliver nearer
  out.world = p;
  out.normal = n;
  out.direct = smokeLight[4 * i].xyz;
  out.scattered = smokeLight[4 * i + 1].xyz;
  out.iso = smokeLight[4 * i + 2].xyz;
  // The lights' irradiance, and GI's bounce's (smokefield.slang), even all round alike.
  out.lamp = float3(smokeLight[4 * i].w, smokeLight[4 * i + 1].w, smokeLight[4 * i + 2].w) + smokeLight[4 * i + 3].xyz;
  out.colour = clouds.slot[k].colour.xyz;
  return out;
}

float latticeHash(float3 c) { return frac(sin(dot(c, float3(127.1, 311.7, 74.7))) * 43758.5453); }

// Value noise, 0..1: lattice values blended smoothly between whole coordinates.
float valueNoise(float3 q) {
  const float3 c = floor(q), f = q - c;
  const float3 w = f * f * (3.0 - 2.0 * f);
  float sum = 0.0;
  for (int k = 0; k < 8; ++k) {
    const float3 o = float3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    const float3 ww = lerp(1.0 - w, w, o);
    sum += latticeHash(c + o) * ww.x * ww.y * ww.z;
  }
  return sum;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  // The noise drifts with the wind (windcommon.slang), rising a little.
  const float drift = kDrift * clouds.head.x;
  const float2 w = windDir() * (drift * max(windStrength(), 0.25));
  const float3 q = (in.world - float3(w.x, -drift * 0.4, w.y)) / 0.125;
  const float noise = valueNoise(q) * 0.4 + valueNoise(q / 4.0) * 0.6;
  const float thin = kNoise * (noise - 0.5) * 2.0;
  // The basic material's units: irradiance / pi.
  const float3 sunL = skyLight(params.sun.w) * (kSunGain / kPi), skyL = skyIrradianceMean() * (kSkyGain / kPi);
  const float3 c = in.direct * sunL * (0.45 + 0.55 * max(dot(in.normal, params.sun.xyz), 0.0)) +
                   in.scattered * sunL * (1.0 + thin) +
                   in.iso * skyL * (0.8 + 0.2 * in.normal.y) * (1.0 + thin * 0.25) +
                   in.lamp / kPi * (1.0 + thin * 0.25);
  // Inside a room whose roof is lifted, the room's light as well: the walks
  // see no sky in there, and a cloud filling the room would show black.
  float3 room = float3(0.0, 0.0, 0.0);
  if (params.light.w > 0.0) {
    room = float3(asfloat(roomMeter[4]), asfloat(roomMeter[5]), asfloat(roomMeter[6])) / kPi *
           insideAt(in.world, params.debug.yzw) * (1.0 + thin * 0.25);
  }
  return float4(skyAerial((c + room) * in.colour * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), 1.0);
}
