#pragma once

// --- Using things (world/interact.h): F, or the Use button on phones ---
//
// Each frame the usable model in the player's reach is found again; its
// outline shows round it, blue, and F (the Use button on the right on
// phones) uses it: the outline pulses out, yellow. Its sizes are cvars
// (outline_width, outline_pulse, outline_pulse_time): tune them by eye,
// `interact pulse` replays the pulse. `interact` does it from the
// console, or on a block (`interact <x> <y> <z>`, `interact at <px> <py>`).
#include <optional>

#include "engine/vec.h"
#include "engine/render/terrain.h"
#include "engine/world/interact.h"
#include "engine/common.h"

namespace bxbe {

class Console;
class Cvar;
class CvarRegistry;
class ModelSet;

class Interactions {
 public:
  Interactions(World& world, ModelSet& models, CvarRegistry& cvars, Console& console, const TilePicker& pick);
  Interactions(const Interactions&) = delete;
  Interactions& operator=(const Interactions&) = delete;

  // The one in reach of the chest (metres), or none (no player, the editor on).
  void update(const std::optional<Vec3>& chest);
  const std::optional<InteractTarget>& target() const { return target_; }
  // The pulse of the last use: 1 when used, down to 0 over a quarter second.
  double pop = 0;
  // The outline this frame (after the pulse moves on dt), if there's a target.
  std::optional<ObjectOutline> outline(double dt);
  // Interactions the one in reach; what it did, or empty when there was none.
  std::string useTarget();

  // --- An NPC's: no outline, no pulse ---
  std::optional<InteractTarget> on(const Cell& block, const Vec3* chest = nullptr) const;
  std::optional<GridSpot> spotFor(const Cell& block, const Character& c) const;
  bool useAs(const InteractTarget& t);  // false when it isn't there any more

 private:
  std::string use(InteractTarget t);  // a copy: using it finds the target again

  World& world_;
  ModelSet& models_;
  Cvar& width_;   // outline_width: the rim, metres
  Cvar& pulse_;   // outline_pulse: how far it swells on a use, metres
  Cvar& pulseSeconds_;  // outline_pulse_time
  std::optional<Vec3> chest_;
  std::optional<InteractTarget> target_;
};

}  // namespace bxbe
