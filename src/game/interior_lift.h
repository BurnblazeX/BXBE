#pragma once

// --- The lift: an interior's roof and camera-side walls easing away (world/interior.h) ---
//
// Under a roof, the roof and the walls facing the camera lift away after
// kRoofDelay and outside the building darkens; clicks pass through what's
// lifted (liftedAt). The room is found again when the player moves a Grid column or
// the world changes, each cell eased toward its target. The mask the terrain
// reads is relative to an origin that follows the player, written again when
// it or the room moves.
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/render/terrain.h"
#include "engine/world/interior.h"

namespace bxbe {

class InteriorLift {
 public:
  InteriorLift();

  // The frame's lift. cell: the player's interior cell, none when interiors
  // are off (or there's no player to have one); heading: the camera's;
  // dark: how far outside darkens at most (interior_dark); dt: real seconds.
  InteriorFrame update(const World& world, const std::optional<Cell>& cell, const std::array<int, 2>& spot, double heading,
                       double dark, double dt);

  // Whether a block is lifted enough to click through.
  bool liftedAt(int x, int y, int z) const;
  // The room for the console (`interior`): its roof, walls, inside and how long it took to find.
  std::string describe() const;

 private:
  std::optional<Interior> interior_;
  std::optional<Cell> at_;
  std::array<int, 2> spot_{};  // the player's Grid column
  uint64_t worldRevision_ = UINT64_MAX;
  double buildMs_ = 0;
  double underRoof_ = 0, outside_ = 0;  // seconds under it; how dark outside has eased in
  Cell maskAt_ = maskOrigin({0, 0, 0});
  std::unordered_map<int, double> lifting_;
  std::vector<uint8_t> mask_;
  std::vector<std::array<int, 2>> insideCols_;     // kept while the dark eases out
  std::vector<std::array<int, 3>> interiorCells_;  // world cells this room's roof and walls take
  std::vector<std::array<int, 3>> liftable_;       // and the last room's, until they've grown back
  uint64_t liftRevision_ = 1, liftableRevision_ = 1;
  std::unordered_map<int, double> targets_;  // kept while nothing they depend on changes
  int targetsFacing_ = -1;
  bool targetsLifted_ = false, settled_ = false, liftingWasEmpty_ = true;
  bool moved_ = false;  // the last interior moved from the one before, not found again
};

}  // namespace bxbe
