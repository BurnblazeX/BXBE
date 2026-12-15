#pragma once

// --- Walking somewhere on an order, others in the way ---
//
// A path (character.h walkTo) is found round whoever stands where at the
// time; they move on after. pathBlocked looks a little ahead along it: someone
// on a tile it's about to enter, or its next spot gone (an edit). A WalkOrder
// is an NPC told to be somewhere: blocked, it stops a moment, finds another
// way, and after kWalkTries of those, each wait twice the last, gives up.
#include "engine/world/character.h"

namespace bxbe {

inline constexpr double kPathLook = 0.75;       // metres ahead a path is looked along
inline constexpr double kWalkFirstWait = 0.5;   // seconds
inline constexpr int kWalkTries = 3;

bool pathBlocked(const World& world, const Character& c);

struct WalkOrder {
  GridSpot to;
  bool run = false;
  // Where it's got to.
  bool going = false;
  double wait = 0;
  int tries = 0;  // blocked in a row: 0 again a tile on
  Vec3 blockedAt;
};
enum class OrderState { Working, Done, Failed };
// A tick of it, before updateCharacter walks the path. Failed leaves the character where it stopped.
OrderState stepWalk(const World& world, Character& c, WalkOrder& order, double dt);

}  // namespace bxbe
