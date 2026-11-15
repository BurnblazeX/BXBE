#pragma once

// --- Interiors: the roof lifted, the room shown against the dark (WebBXB core/interior.js) ---
//
// Under a roof, the building round the player opens the way Octopath
// Traveler shows a room: the roof and the storeys above go, and what's
// outside the building darkens. Found on the blocks, not the pixels.
//
//   the roof    the first opaque block straight above the player that isn't
//               a lintel (a beam over an opening, a doorway's top: air past
//               both its ends across one axis, at its height and below), and
//               every opaque block connected to it at or above that height.
//   the walls   opaque blocks under the roof's footprint and its eaves (a
//               block out), from one above the player's floor up to the roof:
//               the bottom row stays, a stub. Each knows which of the room's
//               sides it closes (+x, -x, +z, -z); the sides facing the camera
//               lift, asked every frame, so it follows the camera round.
//   the inside  the room's columns: a flood fill from the player's within the
//               footprint, through columns open at the player's height or one
//               above, its edge filled but not spread from, widened by one.
//               Under the eaves outside the walls isn't under a roof at all.
//
// Each cell eases toward its target on its own over kCellEase (after
// kRoofDelay under the roof). The cells live in a mask round the player,
// kInteriorDims cells with the player's at kInteriorHalf; its outermost layer
// is never written. The lighting still sees the whole building.
#include <array>
#include <optional>
#include <unordered_map>
#include <vector>

#include "engine/vec.h"
#include "engine/world/world.h"

namespace bxbe {

inline constexpr std::array<int, 3> kInteriorDims{64, 32, 64};
inline constexpr std::array<int, 3> kInteriorHalf{32, 8, 32};
inline constexpr int kRoofReach = 12;      // cells up looking for a roof
inline constexpr int kFillCap = 20000;     // cells, so a mountain can't stall the frame
inline constexpr double kFacingCos = 0.38;  // a wall side faces the camera within ~67 degrees
inline constexpr double kCellEase = 0.25;  // seconds for a cell to lift or come back
inline constexpr double kRoofDelay = 0.25; // under a roof this long before it lifts
inline constexpr double kOutsideDark = 0.9;  // how far outside the building darkens

// A roof or a wall: an opaque block (glass is seen through already).
bool opaqueAt(const World& world, int x, int y, int z);
// The cell the player stands in, from its feet.
Cell interiorCell(const Vec3& feet);
// The mask's cell 0 for the player's cell, and a cell's index in it (x
// fastest, then y, then z), or -1 outside its inner part.
Cell maskOrigin(const Cell& cell);
int maskIndex(const Cell& origin, int x, int y, int z);

struct Interior {
  Cell origin;
  int roofY = 0;
  std::vector<int> roof;  // mask indices
  struct Wall {
    int i, x, z;
    int sides;  // bits of kSideDirs it closes
  };
  std::vector<Wall> walls;
  std::vector<std::array<int, 2>> inside;  // columns x, z
};
inline constexpr std::array<std::array<int, 2>, 4> kSideDirs{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}};

// The interior round the player's cell, or nullopt in the open.
std::optional<Interior> buildInterior(const World& world, const Cell& cell);
// Each cell's target this frame: the roof, and the walls of the sides facing
// the camera (ahead: its horizontal view, unit x, z).
std::unordered_map<int, double> interiorTargets(const Interior* interior, double aheadX, double aheadZ, bool walls = true);
// Every cell toward its target (missing: 0) by dt / kCellEase; values at 0
// with no target are dropped. Returns whether any moved.
bool easeCells(std::unordered_map<int, double>& values, const std::unordered_map<int, double>& targets, double dt);
// The mask moved with the player (origin a -> b): the same cells, reindexed.
std::unordered_map<int, double> rekeyCells(const std::unordered_map<int, double>& values, const Cell& a, const Cell& b);

}  // namespace bxbe
