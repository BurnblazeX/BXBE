#pragma once

// --- The game's lights (world/lights.h): the player's torch and placed ones ---
//
// T lights or puts out the torch the player holds (the Torch button on
// phones); `torch` places others for testing, or takes the one on a block
// away. Placed torches aren't saved with the zone; a model's light is (models.h).
#include <string>

#include "engine/world/lights.h"
#include "engine/common.h"

namespace bxbe {

class Console;

class Torches {
 public:
  Torches(World& world, Console& console, const TilePicker& pick);
  Torches(const Torches&) = delete;
  Torches& operator=(const Torches&) = delete;

  // A torch on the block, or the one there taken away; what it did.
  std::string toggle(const Cell& tile);

  Lights lights;
  bool holding = false;  // the player's torch is lit

 private:
  World& world_;
};

}  // namespace bxbe
