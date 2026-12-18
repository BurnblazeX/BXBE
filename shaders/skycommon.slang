#pragma once

// --- The sky's light (render/skylight.h SkyFrame, render/world_sky.cpp) ---
//
// The light slot's colour (the sun, or the moon at night), the ambient as the
// sky's irradiance in L2 SH, and the aerial perspective: a homogeneous medium
// at the ground (extinction and in-scatter), from the camera's focus on.

struct SkyParams {
  float4 tint;        // xyz the light slot's colour (luminance 1; push sun.w is its luminance), w 1: the aerial on
  float4 sh[9];       // xyz the ambient's irradiance SH (Atmosphere::irradianceAt)
  float4 camera;      // xyz the camera (metres), w the metres before the aerial starts
  float4 extinction;  // xyz the aerial's, a metre; w Mie's g
  float4 rayleigh;    // xyz scattering a metre
  float4 mie;         // xyz
  float4 light;       // xyz the slot's light at the ground (the aerial's)
  float4 ms;          // xyz multiple scattering per unit scattering
  float4 lightDir;    // xyz toward the slot
  float4 sunDisc;     // xyz radiance at the centre, w cos of the discs' radius
  float4 sunDir;      // xyz toward the sun, w its highlights' spread (pbr.slang pbrSpec)
  float4 moonDisc;    // xyz radiance at the centre
  float4 moonDir;     // xyz toward the moon
  float4 night;       // xyz the night sky's floor (radiance), w the art's gain on the view
  float4 ground;      // xyz the ground's radiance in the ambient's lower half from the sun and moon (the sky's own not in)
  float4 inverse[4];  // the view-projection's inverse, rows (the sky's rays)
};
[[vk::binding(19, 0)]] ConstantBuffer<SkyParams> sky;
[[vk::binding(20, 0)]] Sampler2D skyView;  // Atmosphere::kViewW x kViewH, row 0 the zenith

static const float kSkyPi = 3.14159265;

// The light slot's colour times a luminance (the push's sun.w).
float3 skyLight(float luminance) { return sky.tint.xyz * luminance; }

// The ambient at a normal: the sky above, the ground below, convolved.
float3 skyIrradiance(float3 n) {
  const float3 e = sky.sh[0].xyz + sky.sh[1].xyz * n.y + sky.sh[2].xyz * n.z + sky.sh[3].xyz * n.x +
                   sky.sh[4].xyz * (n.x * n.y) + sky.sh[5].xyz * (n.y * n.z) + sky.sh[6].xyz * (3.0 * n.z * n.z - 1.0) +
                   sky.sh[7].xyz * (n.x * n.z) + sky.sh[8].xyz * (n.x * n.x - n.y * n.y);
  return max(e, float3(0.0, 0.0, 0.0));
}
// Its green alone, for how much brighter one way is than another.
float skyIrradianceGreen(float3 n) {
  return max(sky.sh[0].y + sky.sh[1].y * n.y + sky.sh[2].y * n.z + sky.sh[3].y * n.x + sky.sh[4].y * (n.x * n.y) +
             sky.sh[5].y * (n.y * n.z) + sky.sh[6].y * (3.0 * n.z * n.z - 1.0) + sky.sh[7].y * (n.x * n.z) +
             sky.sh[8].y * (n.x * n.x - n.y * n.y), 0.0);
}
// The share of skyIrradiance(n) that the sun and moon's bounce off the
// ground below gives (a uniform lower hemisphere: E = pi L (1 - n.y) / 2), so
// a texel whose ground is in shadow can take it out.
float3 skyGroundLights(float3 n) { return sky.ground.xyz * (kSkyPi * 0.5 * (1.0 - n.y)); }
// With no normal (sprites, smoke): the mean over the directions.
float3 skyIrradianceMean() { return sky.sh[0].xyz; }

// What the air between the camera's focus and p does to the light leaving
// p: c t + s (the texel cache splits it: a texel's two parts, both times t).
void skyAerialParts(float3 p, out float3 t, out float3 s) {
  t = float3(1.0, 1.0, 1.0);
  s = float3(0.0, 0.0, 0.0);
  if (sky.tint.w == 0.0) return;
  const float3 v = p - sky.camera.xyz;
  const float len = length(v);
  const float d = max(len - sky.camera.w, 0.0);
  if (d <= 0.0) return;
  const float3 ext = sky.extinction.xyz;
  t = exp(-ext * d);
  const float cosT = dot(v / len, sky.lightDir.xyz);
  const float g = sky.extinction.w;
  const float pr = 3.0 / (16.0 * kSkyPi) * (1.0 + cosT * cosT);
  const float k = 3.0 / (8.0 * kSkyPi) * (1.0 - g * g) / (2.0 + g * g);
  const float pm = k * (1.0 + cosT * cosT) / pow(max(1.0 + g * g - 2.0 * g * cosT, 1e-4), 1.5);
  const float3 src = sky.light.xyz * (sky.rayleigh.xyz * pr + sky.mie.xyz * pm) + sky.ms.xyz * (sky.rayleigh.xyz + sky.mie.xyz);
  s = src * (1.0 - t) / ext;
}
float3 skyAerial(float3 c, float3 p) {
  float3 t, s;
  skyAerialParts(p, t, s);
  return c * t + s;
}

// The sky view's coordinates for a direction (Atmosphere::viewUv).
float2 skyViewUv(float3 d) {
  const float zenith = acos(clamp(d.y, 0.0, 1.0));
  const float v = 1.0 - sqrt(max(1.0 - zenith / (kSkyPi * 0.5), 0.0));
  const float2 h = d.xz, s = sky.sunDir.xz;
  const float hl = length(h), sl = length(s);
  const float c = (hl > 1e-6 && sl > 1e-6) ? clamp(dot(h, s) / (hl * sl), -1.0, 1.0) : 1.0;
  return float2(sqrt((1.0 - c) * 0.5), v);
}

// A disc's light along d: radiance at its centre, limb darkened.
float3 skyDisc(float3 d, float3 toward, float3 radiance) {
  const float c = dot(d, toward), cosR = sky.sunDisc.w;
  if (c < cosR) return float3(0.0, 0.0, 0.0);
  const float r = sqrt(max(1.0 - c * c, 0.0)) / sqrt(max(1.0 - cosR * cosR, 1e-12));  // 0 the centre, 1 the rim
  const float mu = sqrt(max(1.0 - r * r, 0.0));
  return radiance * (1.0 - 0.6 * (1.0 - mu));  // a linear limb darkening
}

// The sky along d (unit): the view, the discs, the night's floor.
float3 skyRadiance(float3 d, bool discs) {
  float3 l = skyView.SampleLevel(skyViewUv(d), 0.0).xyz * sky.night.w + sky.night.xyz;
  if (discs && d.y > -0.01) l += skyDisc(d, sky.sunDir.xyz, sky.sunDisc.xyz) + skyDisc(d, sky.moonDir.xyz, sky.moonDisc.xyz);
  return l;
}
