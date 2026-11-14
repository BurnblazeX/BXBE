#pragma once

// --- Walking: collision on the Grid and A* over tiles (WebBXB core/world.js) ---
//
// What a character walks into is measured in Grid cells (World::solids): a
// body is a box kBodyHalf either side of its point and kBodyHeight tall from
// the ground under it, and goes where that box meets no taken cell
// (bodyFits). A path steps from tile to tile only where the body slides from
// middle to middle (canCross): a fence along a tile's edge blocks the
// crossing, not the tile. The ground - steps, headroom - is tile by tile
// (ground.h), and so are characters among themselves (occupants): battle is
// fought on tiles.
#include <functional>
#include <vector>

#include "engine/world/ground.h"

namespace bxbe {

inline constexpr double kGridMetres = kBlockMetres / kGrid;  // 0.5
inline constexpr double kBodyHalf = kGridMetres / 2;
inline constexpr double kBodyHeight = kBlockMetres;

// Manhattan distance, the vertical term included.
int pathDistance(const Cell& a, const Cell& b);

// Whether a body standing at (wx, wz) on ground at height wy (metres) meets no taken Grid cell.
bool bodyFits(const World& world, double wx, double wy, double wz);
// Whether a body slides straight from neighbouring tile a's middle to b's.
bool canCross(const World& world, const Cell& a, const Cell& b);
// A tile a character can stand on: standable, no one on it, room for the body.
bool isEnterable(const World& world, const Cell& c);

struct PathOptions {
  bool diagonals = false;
  // When set, only tiles it allows (a battle's arena).
  std::function<bool(const Cell&)> within;
};

// A* over standable tiles: the tiles after start up to and including end,
// or none when end can't be reached (or is start). Ties break as WebBXB's
// did - the first opened of the lowest f - so the paths are the same.
std::vector<Cell> findPath(const World& world, const Cell& start, const Cell& end, const PathOptions& options = {});

}  // namespace bxbe
