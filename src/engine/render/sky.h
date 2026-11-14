#pragma once

// --- Where the sun is, by the hour (WebBXB core/sky.js) ---
#include <algorithm>
#include <cmath>
#include <numbers>

#include "engine/vec.h"

namespace bxbe {

// Toward the sun: rises in the east (+x) at 6, highest at noon, sets in the
// west at 18. A sun that never quite reaches overhead reads better, so noon's
// elevation is 60 degrees.
inline Vec3 sunForHour(double hour, double noonElevationDegrees = 60) {
  const double a = (hour - 6) / 12 * std::numbers::pi;
  const double e = noonElevationDegrees * std::numbers::pi / 180;
  return Vec3{std::cos(a), std::sin(a) * std::sin(e), std::sin(a) * std::cos(e)}.normalized();
}

// How much of the sun's light is left as it crosses the horizon: none below,
// all once it's a little above (a smoothstep), so a sun under the ground
// doesn't light the undersides of things.
inline double sunAboveHorizon(const Vec3& toSun) {
  const double t = std::clamp((toSun.y + 0.05) / 0.1, 0.0, 1.0);
  return t * t * (3 - 2 * t);
}

}  // namespace bxbe
