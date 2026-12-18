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
//               widened by the light's disc (alpha' = sqrt(alpha^2 + spread^2),
//               spread the disc's half-vector radius: the energy kept, no cap)
//   reflection  F x what's seen along R: Tier B's texel cache marches a ray
//               for a texel smoother than kReflectRoughEnd (texelgi.slang
//               reflectMain); over the rough band, and past it, the ambient
//               (the sky at R, occluded as the sky is, and GI's bounce).
//               With reflect_rough (params flag 16384) a texel's ray is drawn
//               from its GGX lobe (visible normals), up to kLobeRoughEnd, and
//               texelgi.slang reflectResolveMain takes it with its neighbours'
//               (the ratio estimator) into a history kept as long as its lobe
//               and the view's turn allow, clipped to the neighbours' spread.
// Everything is at the texel's centre, the view too.

static const float kPbrPi = 3.14159265;
static const float kPbrMinAlpha = 0.03;
static const float kPbrLeastAlpha = 0.002;     // a highlight's narrowest lobe (a perfect mirror and a point light)
static const float kReflectRoughStart = 0.2;    // alpha: from here the ray gives way to the ambient ...
static const float kReflectRoughEnd = 0.45;     // ... all of it here (no ray past it)
// reflect_rough: the lobe's rays, whole below kLobeRoughStart, none past kLobeRoughEnd (the
// ambient's instead: semi-gloss is traced, the art's stone, 0.66 and up, isn't). Glass and a reflection's own
// reflections (texelgi.slang traceSeen) keep the mirror's band above.
static const float kLobeRoughStart = 0.35;
static const float kLobeRoughEnd = 0.65;
static const float kLobeMinAlpha = 0.002;  // the lobe's narrowest (a mirror's still a lobe: no division by 0)
static const float kLobeTrim = 0.3;        // the lobe's tail left out (Frostbite's SSSR bias: its few far rays were most of the noise)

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
  // A 230-237 metal's F0 tinted by its albedo (render/pbr.h: dark art is dark metal).
  p.f0 = p.metal ? (g >= 237.5 ? albedo : kLabMetalF0[clamp(int(round(g - 230.0)), 0, 7)] * albedo) : float3(sm.g, sm.g, sm.g);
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

// The surface with its bump turned to n.
Pbr pbrTurned(Pbr p, float3 n) {
  p.n = n;
  return p;
}

// A highlight from a light toward l: GGX x height-correlated Smith x Schlick, times N.L. spread: the light's
// disc as a half-vector radius (radians, half its angular radius), which widens the lobe (Karis's sphere light,
// as alpha^2 adds): a smooth face shows the sun's disc as bright as it is, not a capped smudge.
float3 pbrSpec(Pbr p, float3 l, float spread) {
  const float nl = dot(p.n, l);
  if (!p.on || nl <= 0.0) return float3(0.0, 0.0, 0.0);
  const float a0 = pbrAlpha(p), a = max(sqrt(a0 * a0 + spread * spread), kPbrLeastAlpha), a2 = a * a;
  const float nv = max(dot(p.n, p.v), 1e-4);
  const float3 h = normalize(l + p.v);
  const float nh = max(dot(p.n, h), 0.0), vh = max(dot(p.v, h), 0.0);
  const float dd = nh * nh * (a2 - 1.0) + 1.0;
  const float D = a2 / (kPbrPi * dd * dd);
  const float vis = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-5);
  const float3 F = p.f0 + (float3(1.0, 1.0, 1.0) - p.f0) * pow(1.0 - vh, 5.0);
  return F * (D * vis * nl);
}

// --- The lobe (reflect_rough) ---
// GGX's D, Smith's G1 (a2 = alpha^2).
float pbrLobeD(float nh, float a2) {
  const float dd = nh * nh * (a2 - 1.0) + 1.0;
  return a2 / (kPbrPi * dd * dd);
}
float pbrLobeG1(float nx, float a2) { return 2.0 * nx / (nx + sqrt(a2 + (1.0 - a2) * nx * nx)); }
// A frame round n (Duff et al.'s, no branch on its way).
void pbrLobeBasis(float3 n, out float3 t, out float3 b) {
  const float s = n.z >= 0.0 ? 1.0 : -1.0;
  const float a = -1.0 / (s + n.z), c = n.x * n.y * a;
  t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
  b = float3(c, s + n.y * n.y * a, -n.y);
}
// A ray from the lobe of normal n, view v, alpha a: a visible normal (Heitz 2018), the
// tail trimmed (kLobeTrim), v reflected in it. u: two numbers in [0, 1).
float3 pbrLobeSample(float3 n, float3 v, float a, float2 u) {
  float3 t, b;
  pbrLobeBasis(n, t, b);
  const float3 ve = normalize(float3(dot(v, t), dot(v, b), max(dot(v, n), 1e-3)));
  const float3 vh = normalize(float3(a * ve.x, a * ve.y, ve.z));
  const float lensq = vh.x * vh.x + vh.y * vh.y;
  const float3 t1 = lensq > 1e-12 ? float3(-vh.y, vh.x, 0.0) * rsqrt(lensq) : float3(1.0, 0.0, 0.0);
  const float3 t2 = cross(vh, t1);
  const float r = sqrt(u.x * (1.0 - kLobeTrim)), phi = 6.2831853 * u.y;
  const float p1 = r * cos(phi);
  const float s = 0.5 * (1.0 + vh.z);
  const float p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * r * sin(phi);
  const float3 nh = p1 * t1 + p2 * t2 + sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0)) * vh;
  const float3 hl = normalize(float3(a * nh.x, a * nh.y, max(nh.z, 1e-6)));
  const float3 h = t * hl.x + b * hl.y + n * hl.z;
  return reflect(-v, h);
}
// That sampling's density at l (over directions; its trim a factor every texel shares).
float pbrLobePdf(float3 n, float3 v, float3 l, float a) {
  const float a2 = a * a, nv = max(dot(n, v), 1e-3);
  const float3 h = normalize(v + l);
  return pbrLobeG1(nv, a2) * pbrLobeD(max(dot(n, h), 0.0), a2) / (4.0 * nv);
}
// The lobe's BRDF x N.L at l, F aside (it's the reflection's share, p.F): D x the height-correlated visibility x N.L.
float pbrLobeWeight(float3 n, float3 v, float3 l, float a) {
  const float nl = dot(n, l);
  if (nl <= 0.0) return 0.0;
  const float a2 = a * a, nv = max(dot(n, v), 1e-3);
  const float3 h = normalize(v + l);
  const float vis = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-5);
  return pbrLobeD(max(dot(n, h), 0.0), a2) * vis * nl;
}

// How much of the reflection is the ray's (texelgi.slang reflectMain), the rest the ambient's.
float pbrRayShare(Pbr p) { return 1.0 - smoothstep(kReflectRoughStart, kReflectRoughEnd, pbrAlpha(p)); }
// ... an opaque texel's: the lobe's band with reflect_rough (lobe), else the mirror's.
float pbrRayShareFor(Pbr p, bool lobe) {
  return lobe ? 1.0 - smoothstep(kLobeRoughStart, kLobeRoughEnd, pbrAlpha(p)) : pbrRayShare(p);
}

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
