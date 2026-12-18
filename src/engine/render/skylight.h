#pragma once

// --- The sky's light each frame (plan §3.5) ---
// Owns the atmosphere (render/atmosphere.h), rebuilds the sky view off the
// main thread as the sun turns (at once when it jumps: a time set, a zone
// load) and gives the frame its lights: the sun, or at night the moon
// opposite it, in one slot, swapped where both have faded out at the
// horizon; the ambient's SH; the discs; the aerial perspective's medium.
#include <array>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <vector>

#include "engine/render/atmosphere.h"
#include "engine/vec.h"

namespace bxbe {

class Console;
class Cvar;
class CvarRegistry;

// What a frame lights and draws the sky with (TerrainFrame::sky).
struct SkyFrame {
  Vec3 lightDir{0, 1, 0};   // the light slot, toward it: the sun, or the moon at night
  double light = kNoonSun;  // its luminance at the ground (faded at the horizon)
  Vec3 lightTint{1, 1, 1};  // its colour, luminance 1
  double ambient = 0.6;     // the ambient's luminance on an upward face (the scalar users)
  std::array<Vec3, 9> irradiance{Vec3{0.6, 0.6, 0.6}};  // the ambient (Atmosphere::irradianceAt)
  std::shared_ptr<const std::vector<uint16_t>> view;     // Atmosphere::kViewW x kViewH RGBA16F; null: none yet
  uint64_t viewGeneration = 0;
  Vec3 sunDir{0, 1, 0}, sunDisc;    // the discs: toward each, radiance at the centre
  Vec3 moonDir{0, -1, 0}, moonDisc;
  double discRadius = 0.00465;      // radians
  double highlightSpread = 0.005;   // the sun's highlights: its disc as a half-vector radius (highlight_sun_size / 4)
  Vec3 groundLights;                // the ambient's ground radiance from the sun and moon (SkyResult's, the gain on)
  Vec3 nightSky;                    // radiance added to the whole sky (the art's floor)
  double skyGain = 1;               // the art's brightness on the sky's radiance (the view, the horizon, the ambient)
  // The aerial perspective: off when it can't show at the zone's far corner.
  bool aerial = false;
  double aerialFrom = 0;            // metres from the camera before it starts (the focus)
  Vec3 aerialExtinction, aerialRayleigh, aerialMie;  // per metre
  double aerialG = 0.8;
  Vec3 aerialLight, aerialMs;       // the slot's light at the ground; the multiple scattering per unit scattering
  Vec3 horizon{0.47, 0.66, 0.85};   // the clear colour under the sky (the zone's void), linear
};

class SkyLight {
 public:
  SkyLight(CvarRegistry& cvars, Console& console);
  ~SkyLight();
  SkyLight(const SkyLight&) = delete;
  SkyLight& operator=(const SkyLight&) = delete;

  // A frame: the sun toward sunDir; the camera, how far its focus is, and
  // the zone's box (metres) for the aerial's check.
  const SkyFrame& update(const Vec3& sunDir, const Vec3& camera, double focusMetres, const Vec3& zoneMin,
                         const Vec3& zoneMax);
  const SkyFrame& frame() const { return frame_; }
  const Atmosphere* atmosphere() const { return atmosphere_.get(); }

 private:
  AtmosphereParams paramsNow() const;
  SkyLights lightsFor(const Vec3& sunDir) const;
  void take(std::shared_ptr<const Atmosphere> atmosphere, SkyResult result);

  Cvar &brightness_, &rayleigh_, &mie_, &ozone_, &mieG_, &albedo_, &ambientGain_, &aerialDensity_, &moonLight_, &moonBlue_, &highlightSize_,
      &nightSky_;
  std::shared_ptr<const Atmosphere> atmosphere_;
  std::optional<SkyResult> result_;
  struct Job {
    std::future<std::pair<std::shared_ptr<const Atmosphere>, SkyResult>> done;
    SkyLights lights;
    AtmosphereParams params;
  };
  std::optional<Job> job_;
  SkyFrame frame_;
  bool rebuild_ = false;  // `sky rebuild`
};

}  // namespace bxbe
