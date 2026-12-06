// --- The trees' leaves (WebBXB gpu/leaves.js): cubes that sway, textured by noise ---
//
// Every placed tree's crown shell (world/trees.h) is one instanced draw of
// the half-metre cubes' drawn faces, a quad each (a cube a draw ran 36
// vertices, most for faces not drawn), so no face of one cube lies on
// another's. Both sides of a
// face are drawn: through the cut-outs - texels of the noise's darkest gaps,
// under kCutout - the eye sees the faces behind and the branches. Round the
// camera's line to the player the cut-outs open further, texel by texel, so a
// crown in front of them thins instead of hiding them.
//
// The crown sways as one body: every corner is moved by a smooth field of
// its rest position - a lean along the wind, a flutter across it and a little
// lift - so the corners neighbouring cubes share move together and the crown
// stays watertight. Its faces are cellular (Worley) noise on the texel grid,
// one value a texel, read at the rest position, so the pattern moves with the
// cube and continues across coplanar faces; four levels, coloured by the
// species' ramp, darker toward the crown's bottom.
//
// Lit by the box light, read at each corner of a face, outside it, when the
// light changes (leaflight.slang; the leaf cells are the box light's model
// cells, letting kLeafPass through: the crown shades itself and what's under
// it), and blended across the face - a read a pixel through the crown's
// layers cost the phone ~10 ms an oak at full scale, a read a corner every
// frame ~4. The sun that gets through, T: a share T(1 - T) scattered, lighting
// every face alike, so a half-lit crown glows; the rest direct, wrapped (a
// face turned from the sun still takes kSss of it). The sky and the lamps
// light every face evenly (Tier B: through the field, the lamps wrapped
// round the face; leaflight.slang).

#include "scale.slang"
#include "interiorcommon.slang"
#include "windcommon.slang"
#include "skycommon.slang"
#include "smokecommon.slang"
#include "texelkey.slang"
#define GI_READ
#include "gicommon.slang"

struct Params {
  float4 row0, row1, row2, row3;  // the view-projection, by row
  float4 sun;                     // xyz toward the sun, w its light
  float4 light;                   // x the ambient, y the sky floor, z 1 with the box light on, w outside's dark
  float4 debug;                   // x the shading left out, yzw the lift mask's origin
  float4 misc;                    // x seconds (game time)
};
[[vk::push_constant]] ConstantBuffer<Params> params;

static const float kPi = 3.14159265;
// The look (WebBXB DEFAULT_LEAVES).
static const float kSway = 0.06, kSpeed = 1.6, kWaveLength = 6.0, kClump = 4.0;
static const float kGradient = 0.35, kSss = 0.45, kMs = 0.8, kCutout = 0.65, kHideRadius = 2.5;

[[vk::binding(4, 1)]] StructuredBuffer<float4> leafLight;  // leaflight.slang

// Where the sway moves a corner at rest position r: smooth in r, so shared corners move together.
float3 sway(float3 r) {
  const float2 w = windDir();
  const float along = dot(r.xz, w) * 2.0 * kPi / kWaveLength;
  const float across = dot(r.xz, float2(-w.y, w.x)) * 2.0 * kPi / (kWaveLength * 1.7);
  const float t = params.misc.x * kSpeed;
  const float push = sin(t - along) * 0.5 + 0.5;
  const float flutter = sin(t * 1.9 - along * 1.3 + across) * 0.35;
  const float lift = sin(t * 1.3 - along + r.y * 0.9) * 0.25;
  return float3(w.x * push - w.y * flutter, lift, w.y * push + w.x * flutter) * (kSway * windStrength());
}

// Tier B's lights (fieldlamp.slang's list): the leaves' corners take them
// lit (leaflight.slang), and here only the smoke on their way.
[[vk::binding(24, 0)]] StructuredBuffer<float4> fieldLampList;
// The share of the lights' light at p that gets through the smoke to it:
// each light's (as fieldlamp.slang fieldLampSmoke), weighted by what it gives here.
float leafLampSmoke(float3 p) {
  const int count = int(fieldLampList[0].x);
  float sum = 0.0, weight = 0.0;
  for (int i = 0; i < count; ++i) {
    const float4 a = fieldLampList[1 + 3 * i], b = fieldLampList[2 + 3 * i];
    const float3 to = a.xyz - p;
    const float d = length(to);
    if (d >= b.w) continue;
    const float w = dot(b.rgb, float3(1.0, 1.0, 1.0)) * log2(2.0 - saturate(d / b.w));
    if (w <= 0.0) continue;
    sum += w * (1.0 - saturate(smokeAlong(p, to / max(d, 1e-4), max(d - a.w, 0.0)).x / kSunBoxes));
    weight += w;
  }
  return weight > 0.0 ? sum / weight : 1.0;
}

struct VertexOut {
  float4 position : SV_Position;
  float3 world : TEXCOORD0;
  float3 rest : TEXCOORD1;
  nointerpolation float3 normal : TEXCOORD2;
  nointerpolation float w : TEXCOORD3;
  float height : TEXCOORD6;  // in the crown, 0 its lowest leaf, 1 its highest
  float3 sun : TEXCOORD4;   // the sun that gets here, T
  float4 sky : TEXCOORD5;   // the lamps (rgb), the sky's share (a)
  float3 bounce : TEXCOORD7;  // Tier B's GI: the corner's cell's face's bounce, gained
};

[shader("vertex")]
VertexOut vsMain(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID) {
  const uint index = leafCubeAt(instance);
  const float4 cube = leafQuadA(index), extra = leafQuadB(index);
  const uint face = uint(floor(cube.w)) / 4u;
  static const uint kQuadCorner[6] = {0u, 1u, 2u, 0u, 2u, 3u};
  const uint k = kQuadCorner[vertex];
  // Profiling (terrain_skip 64): no faces, what's left is the vertices' cost.
  const bool drawn = (uint(params.debug.x) & 64u) == 0;
  const float3 offset = leafCorner(face, k, extra.xy);
  const float3 rest = cube.xyz + offset;
  const float3 p = drawn ? rest + sway(rest) : cube.xyz;
  const float4 q = float4(p, 1.0);
  VertexOut out;
  out.position = float4(dot(params.row0, q), dot(params.row1, q), dot(params.row2, q), dot(params.row3, q));
  out.world = p;
  out.rest = rest;
  out.normal = kLeafNormals[face];
  out.w = cube.w;
  out.height = offset.y > 0.3 ? extra.z : frac(cube.w);  // its top edge's, else its bottom's
  // The corner's light (leaflight.slang).
  const uint at = index * 8u + k * 2u;
  const float4 a = leafLight[at], b = leafLight[at + 1u];
  out.sun = a.xyz;
  // Tier B: the smoke on the way, every frame (the light above is relit only as the field or sun change).
  if (kFieldSun && clouds.head.y > 0.5 && any(a.xyz > 0.0)) out.sun *= smokeSun(rest, params.sun.xyz);
  out.sky = float4(b.xyz, a.w);
  if (kFieldSun && clouds.head.y > 0.5) {
    out.sky.a *= smokeSky(rest, float3(0.0, 1.0, 0.0), 4u);  // and the sky through it
    if (any(b.xyz > 0.0)) out.sky.rgb *= leafLampSmoke(rest);  // and the lights
  }
  // GI's bounce: the corner's cell's face's entry (asked for by texelgi.slang leafAskMain).
  out.bounce = float3(0.0, 0.0, 0.0);
  if (kFieldSun && giGain() > 0.0) {
    const float3 inner = offset - out.normal * (kLeafCube * 0.5);
    out.bounce = giLeafBounce(giCellOf(cube.xyz + inner - sign(inner) * (kLeafCube * 0.5)), face) * giGain();
  }
  return out;
}

// lowbias32: every input bit reaches every output bit.
uint mix32(uint h) {
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  return h ^ (h >> 16);
}
// A point in the unit square for lattice cell v of face plane s: exact integers in, no sin().
float2 hash2(int2 v, int s) {
  const uint h = mix32(uint(v.x & 255) + uint(v.y & 255) * 256u + uint(s) * 65536u);
  return float2(float(h & 0xFFFFu), float(h >> 16)) / 65536.0;
}

[shader("fragment")]
float4 fsMain(VertexOut in, bool front: SV_IsFrontFace) : SV_Target {
  const float3 n = in.normal;
  const float3 ns = front ? n : -n;  // the side seen: the light
  // Profiling (terrain_skip 128): flat, no noise, no cut-outs.
  if ((uint(params.debug.x) & 128u) != 0) return float4(leafCubes[5].rgb * in.sun * params.sun.w / kPi, 1.0);
  const float3 q = in.rest / kTexelMetres;
  const float3 an = abs(n);
  const float2 uv = an.x > 0.5 ? q.zy : (an.y > 0.5 ? q.xz : q.xy);
  // The face's plane: its place along its axis and which way it looks, shared with coplanar faces.
  const int plane = (int(floor(dot(q, n) + 0.5)) & 255) + int(dot(n, float3(1, 2, 3)) + 3.0) * 256;
  const float2 g = (floor(uv) + 0.5) / kClump;
  const float2 cell = floor(g), f = g - cell;
  float d2 = 16.0;
  for (int oy = -1; oy <= 1; ++oy) {
    for (int ox = -1; ox <= 1; ++ox) {
      const float2 o = float2(ox, oy);
      const float2 e = o + hash2(int2(cell + o), plane) - f;
      d2 = min(d2, dot(e, e));
    }
  }
  const float near = 1.0 - sqrt(d2);
  // This texel's centre: across the face snapped to it, along the normal the face's plane.
  const float3 centre = lerp((floor(q) + 0.5) * kTexelMetres, in.rest, an);
  // Cut out: the gaps, and round the camera's line to the player, more of them.
  float cut = kCutout;
  if (leafCubes[1].w > 0.5) {
    const float3 focus = leafCubes[1].xyz, back = -leafCubes[2].xyz;
    const float3 r = centre - focus;
    const float s = dot(r, back);
    const float d = length(r - back * s);
    cut = lerp(kCutout, 1.01, smoothstep(kHideRadius, kHideRadius * 0.4, d) * step(0.0, s));
  }
  if (near < cut) discard;

  const int level = int(clamp(floor(near * 4.0), 0.0, 3.0));
  const int species = int(floor(in.w)) % 4;
  const float3 albedo = leafCubes[4 + species * 4 + level].rgb * (1.0 - kGradient * (1.0 - in.height));
  const float3 T = in.sun;
  const float3 glow = T * (1.0 - T) * kMs;
  const float wrap = kSss + (1.0 - kSss) * max(dot(ns, params.sun.xyz), 0.0);
  const float even = 0.8 + 0.2 * ns.y;
  const float3 sun = skyLight(params.sun.w) * ((T - glow) * wrap + glow);
  // A crown is a volume: the ambient's mean, a little more from above.
  const float3 ambient = skyIrradianceMean() * (lerp(params.light.y, 1.0, in.sky.a) * even);
  const float3 c = albedo * (sun + ambient + in.sky.rgb * even + in.bounce) / kPi;
  return float4(skyAerial(c * outsideShade(in.world, params.debug.yzw, params.light.w), in.world), 1.0);
}
