// --- The sky: the atmosphere's LUTs, view, SH ambient (render/atmosphere.h) ---
#include <doctest/doctest.h>

#include <cmath>
#include <numbers>

#include "engine/render/atmosphere.h"

using namespace bxbe;

namespace {

double lum(const Vec3& c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }
Vec3 elevated(double degrees, double azimuth = 0) {
  const double e = degrees * std::numbers::pi / 180, a = azimuth * std::numbers::pi / 180;
  return {std::cos(e) * std::cos(a), std::sin(e), std::cos(e) * std::sin(a)};
}
const Atmosphere& earth() {
  static const Atmosphere a{AtmosphereParams{}};
  return a;
}

}  // namespace

TEST_CASE("half floats round trip the sky's range") {
  for (float f : {0.0f, 1.0f, 0.5f, 0.0123f, 3.75f, 1234.5f, 6.1e-5f, 17500.0f}) {
    CHECK(fromHalf(toHalf(f)) == doctest::Approx(f).epsilon(1e-3));
  }
  CHECK(fromHalf(toHalf(1e6f)) == doctest::Approx(65504.0f));
}

TEST_CASE("the noon sun keeps the scene's brightness; a low sun is dimmer and redder") {
  const Atmosphere& a = earth();
  const Vec3 noon = a.atGround(elevated(60), {1, 1, 1});
  CHECK(lum(noon) == doctest::Approx(kNoonSun).epsilon(1e-3));
  CHECK(noon.x > noon.z);  // a little warm: blue is scattered out
  const Vec3 low = a.atGround(elevated(4), {1, 1, 1});
  CHECK(lum(low) < 0.6 * lum(noon));
  CHECK(low.x / low.z > 1.5 * (noon.x / noon.z));
  CHECK(lum(a.atGround(elevated(-2), {1, 1, 1})) == 0.0);  // under the horizon: the Earth's shadow
}

TEST_CASE("a clear day's sky: blue overhead, brighter at the horizon, ambient a physical share of the sun") {
  const Atmosphere& a = earth();
  SkyLights lights;
  lights.sunDir = elevated(60);
  lights.moonDir = lights.sunDir * -1;
  const Vec3 zenith = a.radiance({0, 1, 0}, lights);
  CHECK(zenith.z > zenith.y);
  CHECK(zenith.y > zenith.x);
  const Vec3 away = a.radiance(elevated(3, 180), lights);
  CHECK(lum(away) > lum(zenith));
  const SkyResult r = a.sky(lights);
  // The view against the march it stores.
  for (const Vec3& d : {Vec3{0, 1, 0}, elevated(30, 90), elevated(10, 180), elevated(45, 20)}) {
    const Vec3 v = Atmosphere::sampleView(*r.view, d, lights.sunDir), m = a.radiance(d, lights);
    CHECK(lum(v) == doctest::Approx(lum(m)).epsilon(0.08));
  }
  const Vec3 up = Atmosphere::irradianceAt(r.irradiance, {0, 1, 0});
  const Vec3 down = Atmosphere::irradianceAt(r.irradiance, {0, -1, 0});
  const double sunOnGround = lum(a.atGround(lights.sunDir, {1, 1, 1})) * lights.sunDir.y;
  CHECK(up.z > up.x);                         // the sky's blue
  CHECK(lum(up) > 0.08 * sunOnGround);        // a clear sky: some 10-25% of the sun on a level face
  CHECK(lum(up) < 0.35 * sunOnGround);
  // From below, the ground's bounce: its albedo of the sun and sky on it (more than the sky's own).
  CHECK(lum(down) == doctest::Approx(0.3 * (sunOnGround + lum(up))).epsilon(0.1));
}

TEST_CASE("the SH's irradiance matches the sky's, integrated") {
  const Atmosphere& a = earth();
  SkyLights lights;
  lights.sunDir = elevated(25, 40);
  lights.moonDir = lights.sunDir * -1;
  const SkyResult r = a.sky(lights);
  // Up: the sky alone, cosine weighted.
  Vec3 e;
  constexpr int kT = 64, kP = 128;
  for (int i = 0; i < kT; ++i) {
    const double t0 = i * (std::numbers::pi / 2) / kT, t1 = (i + 1) * (std::numbers::pi / 2) / kT, t = (t0 + t1) / 2;
    for (int j = 0; j < kP; ++j) {
      const double p = (j + 0.5) * 2 * std::numbers::pi / kP;
      const Vec3 d{std::sin(t) * std::cos(p), std::cos(t), std::sin(t) * std::sin(p)};
      e += Atmosphere::sampleView(*r.view, d, lights.sunDir) * (d.y * (std::cos(t0) - std::cos(t1)) * 2 * std::numbers::pi / kP);
    }
  }
  CHECK(lum(Atmosphere::irradianceAt(r.irradiance, {0, 1, 0})) == doctest::Approx(lum(e)).epsilon(0.1));
}

TEST_CASE("at night the moon lights the sky, and the sun's sky is gone") {
  const Atmosphere& a = earth();
  SkyLights night;
  night.sunDir = elevated(-40);
  night.moonDir = night.sunDir * -1;
  const Vec3 dark = a.radiance({0, 1, 0}, night);
  night.moon = {0.06, 0.06, 0.06};
  const Vec3 moonlit = a.radiance({0, 1, 0}, night);
  SkyLights day;
  day.sunDir = elevated(40);
  day.moonDir = day.sunDir * -1;
  const Vec3 noon = a.radiance({0, 1, 0}, day);
  CHECK(lum(dark) < 1e-3 * lum(noon));
  CHECK(lum(moonlit) == doctest::Approx(0.06 * lum(noon)).epsilon(0.05));
}

TEST_CASE("the art's scales change the sky") {
  AtmosphereParams p;
  p.rayleigh = 3;
  const Atmosphere bluer{p};
  SkyLights lights;
  lights.sunDir = elevated(50);
  lights.moonDir = lights.sunDir * -1;
  // A thicker air reddens the sun more; the noon scale keeps its luminance.
  CHECK(lum(bluer.atGround(elevated(60), {1, 1, 1})) == doctest::Approx(kNoonSun).epsilon(1e-3));
  const Vec3 low = bluer.atGround(elevated(8), {1, 1, 1}), lowEarth = earth().atGround(elevated(8), {1, 1, 1});
  CHECK(low.x / low.z > lowEarth.x / lowEarth.z);
}
