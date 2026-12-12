#pragma once

// --- LabPBR's specular texel, decoded (WebBXB core/materials.js; shaders/pbr.slang is the GPU's) ---
//
// The layout (labpbr.github.io), per channel of an _s texel:
//   R  perceptual smoothness: roughness alpha = (1 - R / 255)^2
//   G  0-229: F0 (linear) G / 255; 230-237: one of the standard's metals,
//      F0 from its complex index (kLabMetals) tinted by the albedo (the
//      shader packs' way, a departure from WebBXB: dark art is dark metal,
//      cast iron, where the bare metal's F0 alone drew it bright grey);
//      238-255: a metal whose albedo is its F0
//   B  porosity (0-64) or subsurface (65-255); not used yet
//   A  emission (0-254; 255 none); not used yet
// A face with no _s is (0, 10, 0, 255): rough, F0 0.04.
#include <array>
#include <cmath>
#include <cstdint>

namespace bxbe {

struct LabMetal {
  const char* name;
  std::array<double, 3> n, k;  // the complex index of refraction, per RGB
};
// 230-237, from the standard's table.
inline constexpr LabMetal kLabMetals[8] = {
    {"iron", {2.9114, 2.9497, 2.5845}, {3.0893, 2.9318, 2.7670}},
    {"gold", {0.18299, 0.42108, 1.3734}, {3.4242, 2.34590, 1.7704}},
    {"aluminum", {1.3456, 0.96521, 0.61722}, {7.4746, 6.3995, 5.3031}},
    {"chrome", {3.1071, 3.1812, 2.3230}, {3.3314, 3.3291, 3.1350}},
    {"copper", {0.27105, 0.67693, 1.31640}, {3.60920, 2.62480, 2.29210}},
    {"lead", {1.9100, 1.8300, 1.4400}, {3.5100, 3.4000, 3.1800}},
    {"platinum", {2.3757, 2.0847, 1.8453}, {4.2655, 3.7153, 3.1365}},
    {"silver", {0.15943, 0.14512, 0.13547}, {3.9291, 3.1900, 2.3808}},
};

// A conductor's reflectance head on: ((n - 1)^2 + k^2) / ((n + 1)^2 + k^2).
inline std::array<double, 3> conductorF0(const LabMetal& m) {
  std::array<double, 3> f{};
  for (int c = 0; c < 3; ++c) {
    const double n = m.n[c], k = m.k[c];
    f[c] = ((n - 1) * (n - 1) + k * k) / ((n + 1) * (n + 1) + k * k);
  }
  return f;
}

struct LabSpecular {
  double smoothness = 0, alpha = 1;
  bool metal = false;
  std::array<double, 3> f0{0.04, 0.04, 0.04};
};

// albedo (linear, 0-1): the F0 of a 238-255 metal, the tint of a 230-237 one.
inline LabSpecular decodeSpecular(const uint8_t s[4], std::array<double, 3> albedo = {1, 1, 1}) {
  LabSpecular d;
  d.smoothness = s[0] / 255.0;
  d.alpha = (1 - d.smoothness) * (1 - d.smoothness);
  d.metal = s[1] >= 230;
  if (!d.metal) {
    d.f0 = {s[1] / 255.0, s[1] / 255.0, s[1] / 255.0};
  } else if (s[1] <= 237) {
    d.f0 = conductorF0(kLabMetals[s[1] - 230]);
    for (int c = 0; c < 3; ++c) d.f0[c] *= albedo[c];
  } else {
    d.f0 = albedo;
  }
  return d;
}

}  // namespace bxbe
