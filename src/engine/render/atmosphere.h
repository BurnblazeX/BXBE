#pragma once

// --- The sky: Hillaire's LUT atmosphere (2020), on the CPU (plan §3.5) ---
// Rayleigh, Mie and ozone over a round Earth, with multiple scattering. Built
// off the main thread; the GPU only reads what it gives: the sky view (sky
// pixels, later misses), the sun's colour at the ground and the sky's
// irradiance as L2 SH (the ambient).
//
// Units are ratios: the sun at noon (60 degrees up) keeps the scene's old
// brightness, kNoonSun at the ground; everything else follows from that scale.
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "engine/vec.h"

namespace bxbe {

// What the art can change. 1 is Earth's for the scales.
struct AtmosphereParams {
  double rayleigh = 1;      // Rayleigh scattering (the blue)
  double mie = 1;           // Mie scattering and absorption (the haze, the sun's glow)
  double ozone = 1;         // ozone absorption (the blue of twilight)
  double mieG = 0.8;        // Mie's forward lobe
  double groundAlbedo = 0.3;  // the ground the sky bounces off, and the ambient's from below
  bool operator==(const AtmosphereParams&) const = default;
};

// The sun's light at the ground at noon: the scene's old sun (WebBXB's 1.2).
inline constexpr double kNoonSun = 1.2;

// The lights the sky is lit by, toward each; intensities in the scene's units
// before the atmosphere (the sun's is the scale; the moon's a share of it).
struct SkyLights {
  Vec3 sunDir{0, 1, 0};
  Vec3 moonDir{0, -1, 0};
  Vec3 moon{0, 0, 0};  // the moon's light above the atmosphere, RGB, as a share of the sun's
  bool operator==(const SkyLights&) const = default;
};

// The aerial perspective's medium at the ground, for one light (per metre).
struct AerialMedium {
  Vec3 extinction;  // RGB
  Vec3 rayleigh, mie;  // scattering
  double g = 0.8;
};

// What a sky build gives.
struct SkyResult {
  SkyLights lights;
  std::shared_ptr<const std::vector<uint16_t>> view;  // kViewW x kViewH RGBA16F, row 0 the zenith
  std::array<Vec3, 9> irradiance{};  // shader-ready: E(n) = c0 + c1 y + c2 z + c3 x + c4 xy + c5 yz + c6 (3z²-1) + c7 xz + c8 (x²-y²)
  Vec3 groundLights;   // the ground's radiance in the ambient's lower half from the sun and moon (not the sky)
  Vec3 sunMs, moonMs;  // the multiply scattered light at the ground per metre of medium (aerial)
  double buildMs = 0;
};

class Atmosphere {
 public:
  static constexpr int kTransW = 256, kTransH = 64;
  static constexpr int kMs = 32;
  static constexpr int kViewW = 128, kViewH = 64;
  static constexpr double kViewerKm = 0.02;  // the viewer's height: the zone's ground

  // The LUTs that don't move with the sun: transmittance and multiple scattering.
  explicit Atmosphere(const AtmosphereParams& params);
  const AtmosphereParams& params() const { return params_; }
  // The sun's intensity above the atmosphere that puts kNoonSun's luminance at the ground at noon.
  double scale() const { return scale_; }

  // From the viewer toward dir (unit): what's left of light coming the other
  // way. Zero below the horizon (the Earth's shadow).
  Vec3 transmittance(const Vec3& dir) const;
  // The light at the ground from a source of intensity (in units of the sun's) toward dir.
  Vec3 atGround(const Vec3& dir, const Vec3& intensity) const;

  // The sky view, the ambient's SH and the aerial's light. Thread safe.
  SkyResult sky(const SkyLights& lights) const;
  // One direction marched directly (tests; the view's reference).
  Vec3 radiance(const Vec3& dir, const SkyLights& lights) const;
  // The sky view's texel coordinates (0..1) for a direction (y up, above the
  // horizon: below it reads the horizon) and the sun's azimuth (unit xz).
  static void viewUv(const Vec3& dir, double sunX, double sunZ, double* u, double* v);
  // A sky view sampled bilinearly as the shader does (tests).
  static Vec3 sampleView(const std::vector<uint16_t>& view, const Vec3& dir, const Vec3& sunDir);
  // Irradiance from the SH at a normal (the shader's skyIrradiance).
  static Vec3 irradianceAt(const std::array<Vec3, 9>& sh, const Vec3& n);

  AerialMedium aerial(double density) const;

 private:
  struct Medium {
    Vec3 rayleigh, mie, extinction;
  };
  Medium medium(double heightKm) const;
  Vec3 transmittance(double r, double mu) const;  // the LUT, bilinear
  Vec3 multiple(double r, double muSun) const;    // Ψ_ms, bilinear
  Vec3 march(const Vec3& dir, const SkyLights& lights, int steps) const;

  AtmosphereParams params_;
  double scale_ = 1;
  std::vector<Vec3> trans_, ms_;
};

// Half floats for the GPU's RGBA16F.
uint16_t toHalf(float f);
float fromHalf(uint16_t h);

}  // namespace bxbe
