#pragma once

// --- The cloud spells the player casts (world/smoke.h, WebBXB render/features/smoke.js) ---
//
// F casts the chosen spell on the tile under the pointer, Shift+F clears; on
// phones the Cast button readies it for the next tap on the world, and two
// quick taps clear. The smoke's clock is game time (headless, a frame is a
// tick). `smoke` casts, chooses and lists from the console.
#include <algorithm>
#include <string>

#include "engine/world/smoke.h"
#include "engine/common.h"

namespace bxbe {

class Console;
class Renderer;
class TickClock;

class SmokeSpells {
 public:
  SmokeSpells(World& world, Renderer& renderer, Console& console, const TickClock& ticks, const TilePicker& pick);
  SmokeSpells(const SmokeSpells&) = delete;
  SmokeSpells& operator=(const SmokeSpells&) = delete;

  // The chosen spell at the chosen level (F, a readied tap); what it did.
  std::string cast(const Cell& tile) { return cast(tile, *spell_, level_); }
  std::string cast(const Cell& tile, const CloudSpell& spell, int level);
  void clear() { clouds_.clear(); }
  // The Cast button: readies a cast, or puts it away; tapped twice quickly, clears.
  void tapCast(double seconds);
  // Takes the readied cast, if there is one.
  bool takeArmed() { return std::exchange(armed_, false); }
  bool armed() const { return armed_; }
  // What F casts: the spell, and the level it's cast at (1-9).
  const CloudSpell& spell() const { return *spell_; }
  void choose(const CloudSpell& spell) { spell_ = &spell; }
  int level() const { return level_; }
  void setLevel(int level) { level_ = std::clamp(level, 1, kMaxCastLevel); }

  // The frame: the smoke round the bodies in it, on its clock, to the renderer.
  void update(const SmokeCells& bodies);

 private:
  double now() const;

  World& world_;
  Renderer& renderer_;
  const TickClock& ticks_;
  SmokeClouds clouds_;
  const CloudSpell* spell_ = &kCloudSpells[0];
  int level_ = 1;
  bool armed_ = false;
  double tappedAt_ = -1;
  int placedLeft_ = 0;  // placed smoke cells with no slot, last warned of
};

}  // namespace bxbe
