#pragma once

// --- PBR: LabPBR's maps at a texel and the BRDF (WebBXB gpu/specular.js, gpu/normals.js; render/pbr.h the CPU's) ---
//
// Tier B (kFieldSun) with the `pbr` module. The art's _n and _s (render/
// textures.h) are read at the texel, like its colour, never between texels:
//   the normal  bumped in the face's own frame (the way the art's columns
//               run, and up its rows: artPixel's layout, WebBXB
//               boxBumpedNormalTSL), so it's the same from every view. It
//               turns the light's N.L, the highlights and the reflection;
//               the marches stay on the face (the field knows occupancy, the
//               map only shading: WebBXB §6.4a). Its blue is the art's own AO,
//               on the ambient.
//   specular    R smoothness (alpha = (1 - R)^2), G F0 (230-237 the
//               standard's metals, 238-255 the albedo as F0).
// The light, in the units the diffuse is in (albedo / pi x irradiance):
//   diffuse     x (1 - F)(1 - metal), F roughness-aware Schlick at N.V
//   highlights  GGX, height-correlated Smith, Schlick at V.H, x N.L, the
//               sun's and each light's, taking the diffuse's visibility;
//               at least kPbrMinAlpha (the sun is a disc), at most kPbrMaxSpec
//   reflection  F x what's seen along R: Tier B's texel cache marches a ray
//               for a texel smoother than kReflectRoughEnd (texelgi.slang
//               reflectMain); over the rough band, and past it, the ambient
//               (the sky at R, occluded as the sky is, and GI's bounce).
// Everything is at the texel's centre, the view too.

static const float kPbrPi = 3.14159265;
static const float kPbrMinAlpha = 0.03;
static const float kPbrMaxSpec = 4.0 / kPbrPi;  // a highlight's BRDF x N.L: 4 x a white Lambert face's head on
static const float kReflectRoughStart = 0.2;    // alpha: from here the ray gives way to the ambient ...
static const float kReflectRoughEnd = 0.45;     // ... all of it here (no ray past it)
static const float kReflectReach = 24.0;        // metres

// LabPBR's metals 230-237 (render/pbr.h kLabMetals): F0 from their n, k.
static const float3 kLabMetalF0[8] = {
    float3(0.5312, 0.5124, 0.4958),  // iron
    float3(0.9442, 0.7761, 0.3734),  // gold
    float3(0.9123, 0.9139, 0.9197),  // aluminum
    float3(0.5556, 0.5545, 0.5548),  // chrome
    float3(0.9260, 0.7209, 0.5042),  // copper
    float3(0.6325, 0.6259, 0.6415),  // lead
    float3(0.6788, 0.6424, 0.5884),  // platinum
    float3(0.9620, 0.9495, 0.9221),  // silver
};

struct Pbr {
  bool on;
  float3 n;      // the bumped normal (the face's when off)
  float3 v;      // toward the camera
  float3 f0;
  float rough;   // 1 - smoothness; alpha = rough^2
  bool metal;
  float ao;      // the art's (the normal map's blue)
  float3 kd;     // the diffuse's share: (1 - F)(1 - metal)
  float3 F;      // roughness-aware Schlick at N.V: the reflection's share
};

Pbr pbrOff(float3 n) {
  Pbr p;
  p.on = false;
  p.n = n;
  p.v = n;
  p.f0 = float3(0.04, 0.04, 0.04);
  p.rough = 1.0;
  p.metal = false;
  p.ao = 1.0;
  p.kd = float3(1.0, 1.0, 1.0);
  p.F = float3(0.0, 0.0, 0.0);
  return p;
}

float pbrAlpha(Pbr p) { return p.rough * p.rough; }

// Fresnel for the reflection (WebBXB fresnelRoughTSL): a rough face's grazing reflection doesn't climb to white.
float3 pbrFresnelRough(float3 f0, float nv, float alpha) {
  return f0 + (max(float3(1.0 - alpha, 1.0 - alpha, 1.0 - alpha), f0) - f0) * pow(1.0 - nv, 5.0);
}

// The surface at a texel: n the face's normal, T and B the art's columns'
// way and up its rows' (both across the face), nm / sm its _n / _s texels
// (0-1), albedo linear, v toward the camera.
Pbr pbrAt(float3 n, float3 T, float3 B, float4 nm, float4 sm, float3 albedo, float3 v) {
  Pbr p;
  p.on = true;
  const float x = nm.r * 2.0 - 1.0, y = 1.0 - nm.g * 2.0;  // green is DirectX's: down the rows
  const float z = sqrt(max(1.0 - x * x - y * y, 0.0));
  p.n = normalize(T * x + B * y + n * max(z, 0.05));
  p.v = v;
  p.ao = nm.b;
  p.rough = 1.0 - sm.r;
  const float g = sm.g * 255.0;
  p.metal = g >= 229.5;
  p.f0 = p.metal ? (g >= 237.5 ? albedo : kLabMetalF0[clamp(int(round(g - 230.0)), 0, 7)]) : float3(sm.g, sm.g, sm.g);
  p.F = pbrFresnelRough(p.f0, saturate(dot(p.n, v)), pbrAlpha(p));
  p.kd = p.metal ? float3(0.0, 0.0, 0.0) : float3(1.0, 1.0, 1.0) - p.F;
  return p;
}

// A face's frame in its art (terrain.slang artPixel's layout), made square to n (a slope's plane).
void pbrBoxFrame(uint d, float3 n, out float3 T, out float3 B) {
  switch (d) {
    case 0: T = float3(0.0, 0.0, -1.0); B = float3(0.0, 1.0, 0.0); break;  // +x
    case 1: T = float3(0.0, 0.0, 1.0); B = float3(0.0, 1.0, 0.0); break;   // -x
    case 2: T = float3(1.0, 0.0, 0.0); B = float3(0.0, 0.0, -1.0); break;  // +y: its first row to the north
    case 3: T = float3(1.0, 0.0, 0.0); B = float3(0.0, 0.0, 1.0); break;   // -y
    case 4: T = float3(1.0, 0.0, 0.0); B = float3(0.0, 1.0, 0.0); break;   // +z
    default: T = float3(-1.0, 0.0, 0.0); B = float3(0.0, 1.0, 0.0); break; // -z
  }
  T = normalize(T - n * dot(T, n));
  B = normalize(B - n * dot(B, n) - T * dot(B, T));
}

// A highlight from a light toward l: GGX x height-correlated Smith x Schlick, times N.L (capped).
float3 pbrSpec(Pbr p, float3 l) {
  const float nl = dot(p.n, l);
  if (!p.on || nl <= 0.0) return float3(0.0, 0.0, 0.0);
  const float a = max(pbrAlpha(p), kPbrMinAlpha), a2 = a * a;
  const float nv = max(dot(p.n, p.v), 1e-4);
  const float3 h = normalize(l + p.v);
  const float nh = max(dot(p.n, h), 0.0), vh = max(dot(p.v, h), 0.0);
  const float dd = nh * nh * (a2 - 1.0) + 1.0;
  const float D = a2 / (kPbrPi * dd * dd);
  const float vis = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-5);
  const float3 F = p.f0 + (float3(1.0, 1.0, 1.0) - p.f0) * pow(1.0 - vh, 5.0);
  return F * min(D * vis * nl, kPbrMaxSpec);
}

// How much of the reflection is the ray's (texelgi.slang reflectMain), the rest the ambient's.
float pbrRayShare(Pbr p) { return 1.0 - smoothstep(kReflectRoughStart, kReflectRoughEnd, pbrAlpha(p)); }

// The way the reflection goes, kept off the face (a bump can turn it in).
float3 pbrReflect(Pbr p, float3 faceN) {
  float3 r = reflect(-p.v, p.n);
  const float into = dot(r, faceN);
  if (into < 0.02) r = normalize(r + faceN * (0.02 - into));
  return r;
}

// --- The texel cache's surface words (texelcache.slang), 4 a slot from 28 x slots ---
// [0] the bumped normal (octahedral, unorm16 x 2); [1] F0 (rgb8, its red at
// least 1: 0 means no PBR here), roughness (7 bits), metal (the top bit);
// [2] the sun's highlight unshadowed (R11G11B10: the blend takes its shadow
// and the glass's tint); [3] the lights' highlights (texellamp.slang).
float2 pbrOctWrap(float2 v) { return (1.0 - abs(v.yx)) * float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0); }
uint pbrNormalBits(float3 n) {
  n /= abs(n.x) + abs(n.y) + abs(n.z);
  const float2 e = n.z >= 0.0 ? n.xy : pbrOctWrap(n.xy);
  const uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 65535.0));
  return q.x | (q.y << 16);
}
float3 pbrNormalValue(uint w) {
  const float2 e = float2(float(w & 0xFFFFu), float(w >> 16)) / 65535.0 * 2.0 - 1.0;
  float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) n.xy = pbrOctWrap(n.xy);
  return normalize(n);
}
uint pbrSurfaceBits(Pbr p) {
  if (!p.on) return 0u;
  const uint3 f = uint3(round(saturate(p.f0) * 255.0));
  return max(f.x, 1u) | (f.y << 8) | (f.z << 16) | (uint(round(saturate(p.rough) * 127.0)) << 24) | (p.metal ? 0x80000000u : 0u);
}
// The surface back from its words (v: toward the camera; the texel's diffuse share isn't needed again).
Pbr pbrFromBits(uint nw, uint sw, float3 faceN, float3 v) {
  if (sw == 0u) return pbrOff(faceN);
  Pbr p;
  p.on = true;
  p.n = pbrNormalValue(nw);
  p.v = v;
  p.f0 = float3(float(sw & 255u), float((sw >> 8) & 255u), float((sw >> 16) & 255u)) / 255.0;
  p.rough = float((sw >> 24) & 127u) / 127.0;
  p.metal = (sw >> 31) != 0u;
  p.ao = 1.0;
  p.F = pbrFresnelRough(p.f0, saturate(dot(p.n, v)), pbrAlpha(p));
  p.kd = p.metal ? float3(0.0, 0.0, 0.0) : float3(1.0, 1.0, 1.0) - p.F;
  return p;
}
