// --- BXSS for a phone: the resolve cut to what most pixels need ---
//
// bxss.slang with only the blocks' faces rebuilt: a pixel whose four small
// pixels saw one plane of one face takes the texel its own ray lands in, its
// colour from the small pixel nearest if that's on it, else that one's light
// on its own art. Where they saw more than one, the nearest of their planes
// it really hits. Everything else (models, rigs, leaves, sprites, slopes,
// cut-outs, glass, lifting blocks, the sky) is the nearest small pixel, as
// with BXSS off. No smoothing, no history, no tiles to sort: one triangle.
// The words and the frame's numbers are bxss.slang's.

#include "scale.slang"

[[vk::binding(26, 0)]] Sampler2DArray<float4> art;
struct Frame {  // the start of bxss.slang's
  float4 eye, d0, dx, dy;
  float4 eyeWas, d0Was, dxWas, dyWas;
  float4 rowWas0, rowWas1, rowWas3;
  float4 size, look;
};
[[vk::binding(0, 1)]] ConstantBuffer<Frame> u;
[[vk::binding(1, 1)]] Sampler2D scene;
[[vk::binding(2, 1)]] Texture2D<uint> codes;
[[vk::binding(3, 1)]] Texture2D<float> depth;
[[vk::binding(4, 1)]] SamplerState near4;

static const float kFace = 1.5, kFar = 1e30, kArtEps = 0.02;
static const uint kNotPlain = 0xF8000800u;  // another kind, cut-out, glass, lifting

float2 across(float3 p, uint d) { return d < 2u ? p.yz : d < 4u ? p.xz : p.xy; }
float along(float3 p, uint d) { return d < 2u ? p.x : d < 4u ? p.y : p.z; }
float2 artTurn(float2 ab, uint d) {
  return d == 0u ? 1.0 - ab.yx : d == 1u ? float2(ab.y, 1.0 - ab.x) : d == 2u ? ab : d < 5u ? float2(ab.x, 1.0 - ab.y) : 1.0 - ab;
}
// The art of the texel `at` (in texels over the world) is in.
float3 artAt(uint code, float2 at) {
  const float2 ab = (floor(at) + 0.5) / kTexels;
  return art.Load(int4(int2(artTurn(ab - floor(ab), (code >> 12) & 7u) * kTexels), int(code & 0x7FFu), 0)).rgb;
}

[shader("fragment")]
float4 fsMain(float4 position : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
  const float2 size = u.size.zw, inv = 1.0 / size;
  const float2 at = uv * size - 0.5;
  const int2 base = clamp(int2(floor(at)), int2(0, 0), int2(size) - 2);
  const float2 f = at - float2(base);
  const int2 n2 = int2(f.x >= 0.5 ? 1 : 0, f.y >= 0.5 ? 1 : 0);
  const int near = n2.x + 2 * n2.y;
  const float4 seen = scene.Load(int3(base + n2, 0));
  const float2 mid = (float2(base) + 1.0) * inv;
  const uint4 word = codes.Gather(near4, mid).wzxy;
  if (seen.a < kFace || (word[near] & kNotPlain) != 0u) return float4(seen.rgb, 1.0);

  const float2 ndc = uv * 2.0 - 1.0;
  const float3 eye = u.eye.xyz, r = u.d0.xyz + u.dx.xyz * ndc.x + u.dy.xyz * ndc.y;
  const float2 c0 = (float2(base) + 0.5) * inv * 2.0 - 1.0, step = 2.0 * inv;
  const float4 view = u.eye.w * depth.Gather(near4, mid).wzxy + u.d0.w;
  // The nearest small pixel's plane first: whole, and the others on it too, it's the answer.
  int best = -1;
  float bestT = kFar, bestOff = kFar;
  float2 here = float2(0.0, 0.0), from = float2(0.0, 0.0);
  const bool same = all(word == word.xxxx);
  [loop] for (int k = 0; k < 4; ++k) {
    const int i = near ^ k;
    const uint w = word[i];
    if ((w & kNotPlain) != 0u || w == 0u) continue;
    const uint d = (w >> 12) & 7u;
    const float2 cn = c0 + step * float2(float(i & 1), float(i >> 1));
    const float3 rn = (u.d0.xyz + u.dx.xyz * cn.x + u.dy.xyz * cn.y) / view[i];
    const float high = round((along(eye, d) + along(rn, d)) / kTexelMetres) * kTexelMetres - along(eye, d);
    const float t = high / along(r, d);
    if (!(t > 0.0) || t > bestT * 1.00001) continue;
    const float2 e = across(eye, d) / kTexelMetres + 0.5 * kTexels;
    const float2 p = e + across(r, d) * (t / kTexelMetres), q = e + across(rn, d) / kTexelMetres;
    const float2 cell = floor(q / kTexels) * kTexels;
    const float per = kTexels / float(kGridCells);
    const bool whole = ((w >> 15) & 0xFFFu) == (uint(kGridCells) << 3 | uint(kGridCells) << 9);
    const float2 lo = cell + float2(float((w >> 15) & 7u), float((w >> 21) & 7u)) * per, hi = cell + float2(float((w >> 18) & 7u), float((w >> 24) & 7u)) * per;
    const bool one = k == 0 && same && whole && all(abs(high / float4(along(u.d0.xyz + u.dx.xyz * c0.x + u.dy.xyz * c0.y, d),
                                                                           along(u.d0.xyz + u.dx.xyz * (c0.x + step.x) + u.dy.xyz * c0.y, d),
                                                                           along(u.d0.xyz + u.dx.xyz * c0.x + u.dy.xyz * (c0.y + step.y), d),
                                                                           along(u.d0.xyz + u.dx.xyz * (c0.x + step.x) + u.dy.xyz * (c0.y + step.y), d)) * view - 1.0) < 2e-4);
    if (!one && (any(p < lo - 2e-3) || any(p > hi + 2e-3))) continue;
    const float2 o = abs(floor(p) - floor(q));
    if (t >= bestT * 0.99999 && o.x + o.y >= bestOff) continue;
    best = i;
    bestT = t;
    bestOff = o.x + o.y;
    here = p;
    from = q;
    if (one) break;
  }
  if (best < 0) return float4(seen.rgb, 1.0);
  const float3 c = best == near ? seen.rgb : scene.Load(int3(base + int2(best & 1, best >> 1), 0)).rgb;
  if (bestOff == 0.0) return float4(c, 1.0);
  return float4(c * (artAt(word[best], here) + kArtEps) / (artAt(word[best], from) + kArtEps), 1.0);
}
