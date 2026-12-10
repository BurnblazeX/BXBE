#pragma once

// --- Interiors: the roof lifted, the room shown against the dark (WebBXB core/interior.js) ---
//
// Under a roof, the building round the player opens the way Octopath
// Traveler shows a room: the roof and the storeys above go, and what's
// outside the building darkens. Found on the blocks, not the pixels.
//
//   the roof    the first opaque Grid cell (opaqueCells) straight above the player's column, in a tile that isn't
//               a lintel (a beam over an opening, a doorway's top: air past
//               both its ends across one axis, at its height and below), and
//               every opaque block connected to it at or above that height.
//   the walls   opaque blocks under the roof's footprint and its eaves (a
//               block out), from one above the player's floor up to the roof:
//               the bottom row stays, a stub. Each knows which of the room's
//               sides it closes (+x, -x, +z, -z); the sides facing the camera
//               lift, asked every frame, so it follows the camera round.
//   the inside  the room's columns: a flood fill on Grid columns from the
//               player's within the footprint, through columns open at the
//               player's height or one above, its edge filled but not spread
//               from; the tiles it reaches, widened by one.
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
inline constexpr int kMoveMargin = 4;      // tiles clear round a building in the mask for it to move (movedInterior)

// A tile's opaque parts' Grid cells (block.h partTakenCells; glass is seen
// through already, leaves too), and what they make of it: anything opaque
// (lifts with a roof or a wall), a wall (seen along x or z they close the
// whole tile face: a full block, a pane, steps; not a slab or a segment on
// the floor) and a roof (seen from above they close it: a slab, not a pane).
GridCells opaqueCells(const Block& block);
GridCells opaqueCells(const World& world, int x, int y, int z);
bool opaqueAt(const World& world, int x, int y, int z);
bool wallAt(const World& world, int x, int y, int z);
bool roofAt(const World& world, int x, int y, int z);
// The cell the player stands in, from its feet, and its Grid column (world
// Grid x, z: tile x kGrid + cell).
Cell interiorCell(const Vec3& feet);
std::array<int, 2> interiorSpot(const Vec3& feet);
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
  // The player's tile's Grid columns (spot among them) a build from would
  // find this same interior: the room's covered, passable columns under the
  // same roof height. Walking among them needn't find it again.
  std::vector<std::array<int, 2>> same;
  // The room's Grid columns (sorted) in tiles a step into which finds this
  // same interior (movedInterior); empty when it can't.
  std::vector<std::array<int, 2>> movable;
  std::array<int, 4> reach{};  // the building's tiles: x0, z0, x1, z1
};
inline constexpr std::array<std::array<int, 2>, 4> kSideDirs{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}};

// The interior round the player's cell (standing in Grid column spot; none:
// the tile's middle), or nullopt in the open. The room is filled on Grid
// columns, so a wall a Grid cell thick bounds it.
std::optional<Interior> buildInterior(const World& world, const Cell& cell,
                                      std::optional<std::array<int, 2>> spot = std::nullopt);
// The interior `from`, built from another tile, as a build from cell and
// spot (spot in cell's tile) would find it: the same cells, its mask left
// where it was (a build's would centre on cell). nullopt when that can't be
// known without building it (spot not in from.movable, another roof over
// it, a mask on cell too near the building).
std::optional<Interior> movedInterior(const World& world, const Interior& from, const Cell& cell, const std::array<int, 2>& spot);
// Each cell's target this frame: the roof, and the walls of the sides facing
// the camera (ahead: its horizontal view, unit x, z).
std::unordered_map<int, double> interiorTargets(const Interior* interior, double aheadX, double aheadZ, bool walls = true);
// Every cell toward its target (missing: 0) by dt / kCellEase; values at 0
// with no target are dropped. Returns whether any moved.
bool easeCells(std::unordered_map<int, double>& values, const std::unordered_map<int, double>& targets, double dt);
// The mask moved with the player (origin a -> b): the same cells, reindexed.
std::unordered_map<int, double> rekeyCells(const std::unordered_map<int, double>& values, const Cell& a, const Cell& b);

}  // namespace bxbe
