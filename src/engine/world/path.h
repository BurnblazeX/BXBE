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
#include <cstdint>
#include <functional>
#include <unordered_set>
#include <vector>

#include "engine/world/ground.h"
#include "engine/world/scale.h"

namespace bxbe {

inline const double& kBodyHalf = kHalfGridMetres;
inline constexpr double kBodyHeight = 1.5;  // metres, whatever the block (plan §3.2: physical)

// A Grid column (0.5 m, global: tile t's are 3t .. 3t + 2) and the level of
// the tile whose part it stands on: where explore walks (gridwalk.h).
struct GridSpot {
  int x = 0, z = 0;
  int y = 0;
  bool operator==(const GridSpot&) const = default;
};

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

// Every tile findPath can walk to from a start, by its steps: flooded once,
// so a click on a tile outside it needs no search - a search for a tile it
// can't reach opens every tile it can before it gives up (the whole level).
// Kept until the world changes or the start isn't inside it: anything
// reachable from a tile inside is inside too. Characters standing in the way
// count as at the flood (only the player walks yet).
class Reach {
 public:
  static Reach flood(const World& world, const Cell& start, bool diagonals);
  // Still right for a search from `start`.
  bool covers(const World& world, const Cell& start, bool diagonals) const;
  bool has(const Cell& c) const;
  size_t size() const { return tiles_.size(); }

 private:
  const World* world_ = nullptr;
  uint64_t loads_ = 0, revision_ = 0;
  bool diagonals_ = false;
  std::unordered_set<int64_t> tiles_;
};

}  // namespace bxbe
