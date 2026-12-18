// --- Particles' draw (cards) and the material view (particlecommon.slang has the whole story) ---
#include "particlecommon.slang"

// --- The draw: a card a particle, six vertices ---

struct VertexOut {
  float4 position : SV_Position;
  float2 uv : TEXCOORD0;                     // across the frame, 0..1, v down
  nointerpolation uint slot : TEXCOORD1;
  nointerpolation uint layer : TEXCOORD2;    // the frame's art layer
  float3 world : TEXCOORD3;
  nointerpolation float3 normal : TEXCOORD4;
};

[shader("vertex")]
VertexOut vsMain(uint vertex : SV_VulkanVertexID) {
  static const float2 kCorners[6] = {float2(0, 0), float2(1, 0), float2(1, 1), float2(0, 0), float2(1, 1), float2(0, 1)};
  const uint N = frame.counts.x, next = 1u - frame.counts.w;
  const uint slot = alive[next * N + vertex / 6u];
  const float2 c = kCorners[vertex % 6u];
  const uint at = slot * kWords;
  const float3 p = float3(asfloat(pool[at]), asfloat(pool[at + 1u]), asfloat(pool[at + 2u]));
  const float3 v = float3(asfloat(pool[at + 3u]), asfloat(pool[at + 4u]), asfloat(pool[at + 5u]));
  const uint w6 = pool[at + 6u], w7 = pool[at + 7u], w8 = pool[at + 8u], w9 = pool[at + 9u];
  const Kind k = kindAt(w7 & 255u);
  const float age = float(w6 & 0xFFFFu) / 65535.0;
  const float life = pHalf(w6 >> 16);
  const uint seed = w7 >> 16, flags = (w7 >> 8) & 255u;
  const float scale = float(pool[at + 10u] & 255u) / 64.0 * (1.0 + k.pulse * sin(age * 2.0 * kPi * 2.0 + float(seed)));
  const float size = float(k.side) * kTexelMetres * scale;
  // Which frame: over its life, or at its rate from a point its seed picks.
  uint f = k.frames > 1u ? ((k.flags & 1u) != 0u ? min(uint(age * float(k.frames)), k.frames - 1u)
                                                 : uint(age * life * k.fps + float(seed % k.frames)) % k.frames)
                         : 0u;
  float3 right, up, centre = p;
  float2 o = (c - 0.5) * size;  // the corner from the card's middle
  if (k.facing == kFree) {
    const float4 q = quatOf(w8, w9);
    right = rotateQ(q, float3(1.0, 0.0, 0.0));
    up = rotateQ(q, float3(0.0, 1.0, 0.0));
  } else {
    const float angle = pHalf(w8 & 0xFFFFu);
    const float ca = cos(angle), sa = sin(angle);
    o = float2(o.x * ca - o.y * sa, o.x * sa + o.y * ca);
    const float h = frame.forward.w;
    if (k.facing == kFlat || (flags & kLanded) != 0u && k.facing != kCamera) {
      const float3 n = normalize(normalOf(w9) + 1e-5);
      right = normalize(cross(abs(n.y) > 0.9 ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0), n));
      up = cross(n, right);
      centre = p + n * 0.003;
    } else if (k.facing == kCamera) {
      right = frame.right.xyz, up = frame.up.xyz;
    } else if (k.facing == kVelocity && length(v - dot(v, frame.forward.xyz) * frame.forward.xyz) > 0.05) {
      const float3 along = v - dot(v, frame.forward.xyz) * frame.forward.xyz;
      up = normalize(along);
      right = normalize(cross(frame.forward.xyz, up));
      o = (c - 0.5) * size;
      o.y *= 1.0 + length(along) * max(k.stretch, 0.0);
    } else {
      // Upright: the sprites' card, standing on its point.
      right = float3(cos(h), 0.0, -sin(h));
      const float3 away = float3(-sin(h), 0.0, -cos(h));
      up = float3(0.0, cos(kLean), 0.0) + away * sin(kLean);
      centre = p + up * (0.5 * size);
    }
  }
  const float3 world = centre + right * o.x + up * o.y;
  VertexOut out;
  const float4 q4 = float4(world, 1.0);
  out.position = float4(dot(params.row0, q4), dot(params.row1, q4), dot(params.row2, q4), dot(params.row3, q4));
  out.uv = float2(c.x, 1.0 - c.y);
  out.slot = slot;
  out.layer = k.side > 1u || k.firstLayer > 0u ? k.firstLayer + f : 0u;
  out.world = world;
  out.normal = normalize(cross(right, up));
  return out;
}

[shader("fragment")]
float4 fsMain(VertexOut in) : SV_Target {
  const uint at = in.slot * kWords;
  const uint w6 = pool[at + 6u], w7 = pool[at + 7u], w10 = pool[at + 10u];
  const Kind k = kindAt(w7 & 255u);
  const uint seed = w7 >> 16;
  const int2 pixel = clamp(int2(floor(in.uv * float(k.side))), 0, int(k.side) - 1);
  const float4 texel = atlas.Load(int4(pixel, int(in.layer), 0));
  if (texel.a < 0.5) discard;
  const float age = float(w6 & 0xFFFFu) / 65535.0;
  // Thinning out: each texel of the card goes at its own moment (fixed to the
  // card, so the pattern doesn't crawl over the screen).
  if (k.fadeOut > 0.0) {
    const float left = saturate((1.0 - age) / k.fadeOut);
    if (hashReal(uint(pixel.x) + 64u * uint(pixel.y) + 4096u * seed + 0x5A5Au) >= left) discard;
  }
  const uint view = frame.view.x;
  if (view == 1u) return float4(rgb8(hash(w7 & 255u) | 0x404040u), 1.0);
  if (view == 3u) return float4(((w7 >> 8) & kRest) != 0u ? float3(0.1, 0.9, 0.1) : float3(0.9, 0.1, 0.1), 1.0);
  float3 albedo = texel.rgb;
  if (k.tint == kTintBlackbody) albedo *= blackbody(1.0 - age);
  else albedo *= rgb8(w10 >> 8);
  float3 light = float(k.side) <= kSmallCard ? rgb9e5Value(pool[at + 11u]) : particleLight(in.world, -normalize(frame.forward.xyz));
  if (view == 2u) return float4(light / kPi, 1.0);
  float3 colour = albedo * light / kPi;
  if (k.glow > 0.0) {
    const float mask = (k.flags & 2u) != 0u ? glowArt.Load(int4(pixel, int(in.layer), 0)).r : 1.0;
    colour += albedo * k.glow * mask;
  }
  return float4(skyAerial(colour, in.world), 1.0);
}

// --- The material view: the terrain tinted by a property of its material ---
struct MatIn {
  [[vk::location(0)]] float3 pos : POSITION;
  [[vk::location(1)]] float2 ab : TEXCOORD0;
  [[vk::location(2)]] uint packed : TEXCOORD1;
  [[vk::location(3)]] uint look : TEXCOORD2;
  [[vk::location(4)]] uint4 ao : TEXCOORD3;
};
struct MatOut {
  float4 position : SV_Position;
  nointerpolation uint layer : TEXCOORD0;
};
[shader("vertex")]
MatOut vsMatView(MatIn in) {
  MatOut out;
  const float4 p = float4(in.pos, 1.0);
  out.position = float4(dot(params.row0, p), dot(params.row1, p), dot(params.row2, p), dot(params.row3, p));
  out.layer = in.look & 0xFFFu;
  return out;
}
[shader("fragment")]
float4 fsMatView(MatOut in) : SV_Target {
  const uint props = layerProps[in.layer];
  const uint which = uint(params.debug.z);  // 1 flammability, 2 porosity, 3 hardness, 4 dust
  const uint shift = which == 1u ? 0u : which == 2u ? 3u : which == 3u ? 9u : 18u;
  const float value = float((props >> shift) & 7u) / 7.0;
  // Blue (0) through green to red (7).
  const float3 ramp = value < 0.5 ? lerp(float3(0.05, 0.1, 0.9), float3(0.1, 0.85, 0.1), value * 2.0)
                                  : lerp(float3(0.1, 0.85, 0.1), float3(0.95, 0.08, 0.05), value * 2.0 - 1.0);
  return float4(ramp, 0.7);
}
