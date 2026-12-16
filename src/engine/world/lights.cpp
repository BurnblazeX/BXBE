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

void Lights::refresh() {
  lights_ = placed_;
  lights_.insert(lights_.end(), models_.begin(), models_.end());
  if (lights_.size() > kMax - (carried_ ? 1 : 0)) lights_.resize(kMax - (carried_ ? 1 : 0));
  if (carried_) lights_.push_back(*carried_);
}

bool Lights::add(const Light& light) {
  if (placed_.size() + models_.size() + (carried_ ? 1 : 0) >= kMax) return false;
  placed_.push_back(light);
  ++revision_, ++walkRevision_, ++fixedRevision_;
  refresh();
  return true;
}

bool Lights::removeOn(const Cell& tile) {
  const auto it = std::find_if(placed_.begin(), placed_.end(), [&](const Light& l) { return !l.grid && l.tile == tile; });
  if (it == placed_.end()) return false;
  placed_.erase(it);
  placedChanged();
  return true;
}

const Light* Lights::on(const Cell& tile) const {
  for (const Light& l : placed_) {
    if (!l.grid && l.tile == tile) return &l;
  }
  return nullptr;
}

void Lights::clear() {
  if (std::erase_if(placed_, [](const Light& l) { return !l.grid; })) placedChanged();
}

bool Lights::put(const Light& light) {
  const auto it = std::find_if(placed_.begin(), placed_.end(), [&](const Light& l) { return l.grid && l.grid == light.grid; });
  if (it == placed_.end()) return add(light);
  *it = light;
  placedChanged();
  return true;
}

const Light* Lights::in(const std::array<int, 3>& cell) const {
  for (const Light& l : placed_) {
    if (l.grid == cell) return &l;
  }
  return nullptr;
}

bool Lights::removeIn(const std::array<int, 3>& cell) {
  if (!std::erase_if(placed_, [&](const Light& l) { return l.grid == cell; })) return false;
  placedChanged();
  return true;
}

void Lights::clearGrid() {
  if (std::erase_if(placed_, [](const Light& l) { return l.grid.has_value(); })) placedChanged();
}

void Lights::placedChanged() {
  ++revision_, ++walkRevision_, ++fixedRevision_;
  refresh();
}

void Lights::setModelLights(std::vector<Light> lights) {
  models_ = std::move(lights);
  ++revision_, ++walkRevision_, ++fixedRevision_;
  refresh();
}

void Lights::setCarried(const std::optional<Light>& light) {
  if (!light) {
    if (!carried_) return;
    carried_.reset();
    ++revision_, ++walkRevision_;
    refresh();
    return;
  }
  if (carried_) {
    if (carried_->at.distanceTo(light->at) < kMoveStep && carried_->colour == light->colour &&
        carried_->brightFeet == light->brightFeet && carried_->reachFeet == light->reachFeet) {
      return;
    }
    carried_ = *light;
    ++revision_;
    if (walkedAt_.distanceTo(light->at) >= kWalkStep) walkedAt_ = light->at, ++walkRevision_;
    refresh();
    return;
  }
  carried_ = *light;
  walkedAt_ = light->at;
  ++revision_, ++walkRevision_;
  refresh();
}

const char* levelName(LightLevel level) {
  switch (level) {
    case LightLevel::Bright: return "bright";
    case LightLevel::Dim: return "dim";
    default: return "dark";
  }
}

}  // namespace bxbe
