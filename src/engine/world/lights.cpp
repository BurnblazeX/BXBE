#include "engine/world/lights.h"

#include <algorithm>
#include <cmath>

#include "engine/world/ground.h"

namespace bxbe {

namespace {
double linearOf(int srgb) {
  const double c = srgb / 255.0;
  return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}
}  // namespace

Vec3 torchColour() { return {linearOf(0xF8), linearOf(0xA0), linearOf(0x18)}; }

namespace {
double smoothstep(double a, double b, double x) {
  const double t = std::clamp((x - a) / (b - a), 0.0, 1.0);
  return t * t * (3 - 2 * t);
}
}  // namespace

double Light::drawnAt(double d) const {
  const double reach = reachMetres(), bright = brightMetres();
  if (d >= reach) return 0;
  const double blend = kBandBlendFeet * kMetresPerFoot, fade = kEdgeFadeFeet * kMetresPerFoot;
  const double band = 1 + (kDimLevel - 1) * smoothstep(bright - blend / 2, bright + blend / 2, d);
  return band * (1 - smoothstep(reach - fade, reach, d));
}

Light torchOn(const World& world, const Cell& tile) {
  Light l;
  l.tile = tile;
  l.colour = torchColour();
  l.at = {tile.x * kBlockMetres, surfaceHeight(world, tile.x, tile.y, tile.z) + 1.0, tile.z * kBlockMetres};
  return l;
}

Light torchHeld(const Vec3& feet, int facing) {
  static constexpr double kForward[4][2] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};  // x, z
  const auto& f = kForward[((facing % 4) + 4) % 4];
  // The right hand: the facing turned a quarter clockwise, seen from above.
  const double rx = -f[1], rz = f[0];
  Light l;
  l.colour = torchColour();
  l.at = feet + Vec3{f[0] * kHeldForward + rx * kHeldSide, kHeldHeight, f[1] * kHeldForward + rz * kHeldSide};
  l.kind = "held torch";
  return l;
}

bool Lights::add(const Light& light) {
  if (lights_.size() >= kMax) return false;
  lights_.insert(lights_.end() - (carried_ ? 1 : 0), light);
  ++revision_, ++walkRevision_;
  return true;
}

bool Lights::removeOn(const Cell& tile) {
  const auto end = lights_.end() - (carried_ ? 1 : 0);
  const auto it = std::find_if(lights_.begin(), end, [&](const Light& l) { return l.tile == tile; });
  if (it == end) return false;
  lights_.erase(it);
  ++revision_, ++walkRevision_;
  return true;
}

const Light* Lights::on(const Cell& tile) const {
  for (size_t i = 0; i + (carried_ ? 1 : 0) < lights_.size(); ++i) {
    if (lights_[i].tile == tile) return &lights_[i];
  }
  return nullptr;
}

void Lights::clear() {
  if (lights_.size() == (carried_ ? 1u : 0u)) return;
  lights_.erase(lights_.begin(), lights_.end() - (carried_ ? 1 : 0));
  ++revision_, ++walkRevision_;
}

void Lights::setCarried(const std::optional<Light>& light) {
  if (!light) {
    if (!carried_) return;
    lights_.pop_back();
    carried_ = false;
    ++revision_, ++walkRevision_;
    return;
  }
  if (carried_) {
    Light& was = lights_.back();
    if (was.at.distanceTo(light->at) < kMoveStep && was.colour == light->colour && was.brightFeet == light->brightFeet &&
        was.reachFeet == light->reachFeet) {
      return;
    }
    was = *light;
    ++revision_;
    if (walkedAt_.distanceTo(light->at) >= kWalkStep) walkedAt_ = light->at, ++walkRevision_;
    return;
  }
  if (lights_.size() >= kMax) lights_.pop_back();  // the carried one comes first
  lights_.push_back(*light);
  carried_ = true;
  walkedAt_ = light->at;
  ++revision_, ++walkRevision_;
}

const char* levelName(LightLevel level) {
  switch (level) {
    case LightLevel::Bright: return "bright";
    case LightLevel::Dim: return "dim";
    default: return "dark";
  }
}

}  // namespace bxbe
