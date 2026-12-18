#include "engine/render/skylight.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <numbers>

#include "engine/console.h"
#include "engine/cvar.h"
#include "engine/jobs.h"

namespace bxbe {

namespace {

constexpr double kPi = std::numbers::pi;
// The sun turns this far before the sky view is built again (a few times a
// minute of a 48 minute day); this far and it's a jump, built at once.
const double kStepCos = std::cos(0.15 * kPi / 180);
const double kJumpCos = std::cos(3.0 * kPi / 180);
// A light fades in over this much of its height above the horizon (sin of
// its elevation, about 2.3 degrees), so the slot swaps with both dark.
constexpr double kFade = 0.04;

double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double luminance(const Vec3& c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }
double smooth(double t) {
  t = std::clamp(t, 0.0, 1.0);
  return t * t * (3 - 2 * t);
}

}  // namespace

SkyLight::SkyLight(CvarRegistry& cvars, Console& console)
    : brightness_(cvars.addFloat("sky_brightness", 2, 0, 10, "the whole sky's brightness, as physical: what's drawn and the ambient it gives")),
      rayleigh_(cvars.addFloat("sky_rayleigh", 1, 0, 10, "the sky's Rayleigh scattering (the blue), as Earth's")),
      mie_(cvars.addFloat("sky_mie", 1, 0, 50, "the sky's Mie scattering (haze, the sun's glow), as Earth's")),
      ozone_(cvars.addFloat("sky_ozone", 1, 0, 10, "the sky's ozone (twilight's blue), as Earth's")),
      mieG_(cvars.addFloat("sky_mie_g", 0.8, 0, 0.99, "Mie's forward lobe: how tight the glow round the sun is")),
      albedo_(cvars.addFloat("sky_albedo", 0.3, 0, 1, "the ground's albedo: the sky's bounce, the ambient from below")),
      ambientGain_(cvars.addFloat("sky_ambient", 1, 0, 4, "the sky's ambient light, as physical")),
      aerialDensity_(cvars.addFloat("aerial_density", 1, 0, 1000, "the aerial perspective's haze, as Earth's air")),
      moonLight_(cvars.addFloat("moon_light", 0.06, 0, 1, "the moon's light, as the sun's (art: a real moon is 0.0000025)")),
      moonBlue_(cvars.addFloat("moon_blue", 0.35, 0, 1, "how blue the moon's light is")),
      highlightSize_(cvars.addFloat("highlight_sun_size", 0.02, 0, 0.5,
                                    "the sun's disc in its highlights (angular diameter, radians; the real sun 0.0093): "
                                    "smaller, a smooth face's glint smaller and brighter")),
      nightSky_(cvars.addFloat("night_sky", 0.003, 0, 0.1, "the night sky's floor (radiance), and its share of the ambient")) {
  console.addCommand("sky", "sky [rebuild]",
                     "the sky's light: the slot (sun or moon), its colour, the ambient, the last build; rebuild builds it again",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() == 2 && a[1] == "rebuild") {
                         rebuild_ = true;
                         return out.print("the sky builds again next frame");
                       }
                       if (a.size() != 1) return out.fail("usage: sky [rebuild]");
                       const SkyFrame& f = frame_;
                       const Vec3 c = f.lightTint * f.light;
                       out.print(std::format("{}: toward {:.3f} {:.3f} {:.3f}, light {:.3f} {:.3f} {:.3f} (luminance {:.3f})",
                                             f.lightDir == f.sunDir ? "sun" : "moon", f.lightDir.x, f.lightDir.y,
                                             f.lightDir.z, c.x, c.y, c.z, f.light));
                       const Vec3 up = Atmosphere::irradianceAt(f.irradiance, {0, 1, 0});
                       const Vec3 side = Atmosphere::irradianceAt(f.irradiance, {1, 0, 0});
                       const Vec3 down = Atmosphere::irradianceAt(f.irradiance, {0, -1, 0});
                       out.print(std::format("ambient: up {:.3f} {:.3f} {:.3f}, east {:.3f} {:.3f} {:.3f}, down {:.3f} {:.3f} {:.3f}",
                                             up.x, up.y, up.z, side.x, side.y, side.z, down.x, down.y, down.z));
                       if (f.view) {
                         const Vec3 zenith = Atmosphere::sampleView(*f.view, {0, 1, 0}, f.sunDir);
                         const Vec3 h = Atmosphere::sampleView(*f.view, Vec3{-f.sunDir.x, 0, -f.sunDir.z}.normalized(), f.sunDir);
                         out.print(std::format("sky: zenith {:.4f} {:.4f} {:.4f}, horizon away from the sun {:.4f} {:.4f} {:.4f}",
                                               zenith.x, zenith.y, zenith.z, h.x, h.y, h.z));
                       }
                       if (result_) out.print(std::format("built in {:.1f} ms (view {})", result_->buildMs, f.viewGeneration));
                       out.print(f.aerial ? std::format("aerial: on, from {:.0f} m, blue extinction {:.2e}/m", f.aerialFrom,
                                                        f.aerialExtinction.z)
                                          : "aerial: off (can't show in this zone)");
                     });
}

SkyLight::~SkyLight() {
  if (job_) job_->done.wait();
}

AtmosphereParams SkyLight::paramsNow() const {
  AtmosphereParams p;
  p.rayleigh = rayleigh_.getFloat();
  p.mie = mie_.getFloat();
  p.ozone = ozone_.getFloat();
  p.mieG = mieG_.getFloat();
  p.groundAlbedo = albedo_.getFloat();
  return p;
}

SkyLights SkyLight::lightsFor(const Vec3& sunDir) const {
  SkyLights l;
  l.sunDir = sunDir.normalized();
  l.moonDir = l.sunDir * -1;  // full, opposite the sun
  // Moonlight is the sun's, a touch redder; the art makes it cooler (the
  // eye's night blue), kept at the same luminance.
  const double b = moonBlue_.getFloat();
  Vec3 tint = Vec3{1, 1, 1} * (1 - b) + Vec3{0.62, 0.8, 1.35} * b;
  tint = tint * (1 / luminance(tint));
  l.moon = tint * moonLight_.getFloat();
  return l;
}

void SkyLight::take(std::shared_ptr<const Atmosphere> atmosphere, SkyResult result) {
  atmosphere_ = std::move(atmosphere);
  result_ = std::move(result);
  frame_.view = result_->view;
  ++frame_.viewGeneration;
}

const SkyFrame& SkyLight::update(const Vec3& sunDirIn, const Vec3& camera, double focusMetres, const Vec3& zoneMin,
                                 const Vec3& zoneMax) {
  const AtmosphereParams params = paramsNow();
  const SkyLights lights = lightsFor(sunDirIn);
  // A finished build.
  if (job_ && job_->done.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    auto [atmosphere, result] = job_->done.get();
    job_.reset();
    take(std::move(atmosphere), std::move(result));
  }
  // What's built against what's wanted: a step, or a jump (at once).
  const bool paramsMoved = !atmosphere_ || atmosphere_->params() != params;
  const SkyLights* built = result_ ? &result_->lights : nullptr;
  const bool moonMoved = !built || built->moon != lights.moon;
  const double turned = built ? dot(built->sunDir, lights.sunDir) : -1;
  const bool jump = !result_ || turned < kJumpCos;
  const bool step = rebuild_ || paramsMoved || moonMoved || turned < kStepCos;
  if (jump && !paramsMoved && atmosphere_) {
    if (job_) {
      job_->done.wait();
      job_.reset();
    }
    take(atmosphere_, atmosphere_->sky(lights));
  } else if (!atmosphere_) {
    auto a = std::make_shared<const Atmosphere>(params);
    take(a, a->sky(lights));
  } else if (step && !job_) {
    // Off the main thread; a new atmosphere too if the art changed it.
    std::shared_ptr<const Atmosphere> base = paramsMoved ? nullptr : atmosphere_;
    job_ = Job{jobs::async([base, params, lights] {
                 auto a = base ? base : std::make_shared<const Atmosphere>(params);
                 return std::pair{a, a->sky(lights)};
               }),
               lights, params};
  }
  rebuild_ = false;
  const Atmosphere& atm = *atmosphere_;

  // The slot: the sun by day, the moon by night, each faded in over its first degrees.
  frame_.sunDir = lights.sunDir;
  frame_.moonDir = lights.moonDir;
  const bool day = lights.sunDir.y >= 0;
  const Vec3 dir = day ? lights.sunDir : lights.moonDir;
  const Vec3 power = day ? Vec3{1, 1, 1} : lights.moon;
  const Vec3 rgb = atm.atGround(dir, power) * smooth(dir.y / kFade);
  frame_.lightDir = dir;
  frame_.light = luminance(rgb);
  const Vec3 raw = atm.atGround(dir, power);
  const double rawLum = luminance(raw);
  frame_.lightTint = rawLum > 1e-12 ? raw * (1 / rawLum) : Vec3{1, 1, 1};

  // The ambient: the built sky's SH, the art's gain, the night floor (uniform: E = π L).
  const double sky = brightness_.getFloat(), gain = ambientGain_.getFloat() * sky;
  frame_.skyGain = sky;
  const Vec3 floor = Vec3{0.55, 0.75, 1.3} * (nightSky_.getFloat() / luminance(Vec3{0.55, 0.75, 1.3}));
  frame_.nightSky = floor;
  for (int k = 0; k < 9; ++k) frame_.irradiance[k] = result_->irradiance[k] * gain;
  frame_.irradiance[0] += floor * (kPi * gain);
  frame_.groundLights = result_->groundLights * gain;
  frame_.ambient = luminance(Atmosphere::irradianceAt(frame_.irradiance, {0, 1, 0}));

  // The discs: E / (π r²) at the centre, before limb darkening.
  const double solid = kPi * frame_.discRadius * frame_.discRadius;
  frame_.highlightSpread = highlightSize_.getFloat() * 0.25;
  frame_.sunDisc = atm.atGround(lights.sunDir, {1, 1, 1}) * (1 / solid);
  // The moon's albedo is in moon_light already; its disc is its light over its size.
  frame_.moonDisc = atm.atGround(lights.moonDir, lights.moon) * (1 / solid);
  frame_.horizon = Atmosphere::sampleView(*result_->view, Vec3{-lights.sunDir.x, 0.02, -lights.sunDir.z}.normalized(),
                                          lights.sunDir) * sky + floor;

  // The aerial perspective, at the ground's air times the art's density;
  // off when the zone's far corner can't show it.
  const AerialMedium m = atm.aerial(aerialDensity_.getFloat());
  double far = 0;
  for (int c = 0; c < 8; ++c) {
    const Vec3 p{(c & 1) ? zoneMax.x : zoneMin.x, (c & 2) ? zoneMax.y : zoneMin.y, (c & 4) ? zoneMax.z : zoneMin.z};
    far = std::max(far, p.distanceTo(camera) - focusMetres);
  }
  const double strongest = std::max({m.extinction.x, m.extinction.y, m.extinction.z});
  frame_.aerial = 1 - std::exp(-strongest * far) > 0.002;
  frame_.aerialFrom = focusMetres;
  frame_.aerialExtinction = m.extinction;
  frame_.aerialRayleigh = m.rayleigh;
  frame_.aerialMie = m.mie;
  frame_.aerialG = m.g;
  frame_.aerialLight = rgb;
  frame_.aerialMs = result_->sunMs + result_->moonMs;  // both: twilight's glow is the sun's
  return frame_;
}

}  // namespace bxbe
