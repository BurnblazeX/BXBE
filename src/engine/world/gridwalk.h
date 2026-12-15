#pragma once

// --- Explore's walking, on the Grid (0.5 m) ---
//
// Battle walks tile to tile (path.h findPath, movement.h followPath and walk:
// WebBXB's rules, kept for its golden tests and for battle). Explore walks the
// BoxGrid: the player clicks a Grid cell, not a tile, and paths and keys go
// round a fence inside a tile, onto a slab that covers part of one, along the
// open side of a pane.
//
// A spot is a Grid column and the level of the tile whose part makes its
// surface there (the block it stands on, as an entity's cell is). It can be
// stood on when a part of that tile covers the column's middle and a body
// fits over it: kBodyHeight of the column clear of every part and model cell,
// from kClearance above the surface (a slope stood on rises that much across
// a column). A step goes to one of the eight columns round, to the level
// within a step (kStepBlocks, a Grid cell) of this one's, the nearest; a
// diagonal only where both columns beside it can be stepped to as well, so
// no corner is cut.
#include <array>
#include <cmath>
#include <deque>
#include <optional>
#include <unordered_set>
#include <vector>

#include "engine/world/movement.h"

namespace bxbe {

inline const double& kClearance = kHalfGridMetres;  // metres over a spot's surface the body may cross parts

// The Grid column a world coordinate (metres) is in, and a column's middle.
inline int gridColumn(double m) { return static_cast<int>(std::floor((m + kBlockMetres / 2) / kGridMetres)); }
inline double gridCentre(int g) { return g * kGridMetres - kGridMetres; }
// The tile a column is in: tile t holds columns 3t .. 3t + 2.
inline int gridTile(int g) { return g >= 0 ? g / kGrid : -((-g + kGrid - 1) / kGrid); }

inline Cell spotTile(const GridSpot& s) { return {gridTile(s.x), s.y, gridTile(s.z)}; }
// A tile's middle column.
inline GridSpot spotOf(const Cell& tile) { return {tile.x * kGrid + kGrid / 2, tile.z * kGrid + kGrid / 2, tile.y}; }

// The surface's level over the spot's middle (ground.h's levels), if a part of its tile covers it.
std::optional<double> spotLevel(const World& world, const GridSpot& s);
// That level in world metres (the spot's tile's middle when nothing covers it).
double spotHeight(const World& world, const GridSpot& s);
// Whether a body's column, from feet (metres) up, meets no part or model cell.
bool columnClear(const World& world, int gx, int gz, double feet);
// As self, below: everyone is walked through (what the blocks and models alone allow).
inline constexpr EntityId kThroughAll = ~EntityId{0};
// A spot a character can stand on: a surface, room for the body, no one else on its tile.
bool spotStandable(const World& world, const GridSpot& s, EntityId self = 0);
// The spot to stand at in a neighbouring column (nx, nz), stepping from `from`.
std::optional<GridSpot> stepSpot(const World& world, const GridSpot& from, int nx, int nz, EntityId self = 0);

// A* to end, eight ways, an OPEN tile (its nine columns at one level, all
// stood on, no model in it) taken as one node: across open ground it goes
// tile to tile, and Grid cell by Grid cell only in tiles with something in
// them. The columns to walk through, each in a straight line from the last,
// ending on end; none when end can't be reached or is start.
std::vector<GridSpot> findGridPath(const World& world, const GridSpot& start, const GridSpot& end, EntityId self = 0);
// A path made straight from where the walker stands: each column it can walk
// to in a line (up to 7 on) instead of those between, so a path made again
// while it's between columns (the button held) goes on from there and
// doesn't turn back to the middle of the one it left.
void pullPath(const World& world, const Walker& w, std::vector<GridSpot>& path);

// Every spot findGridPath can walk to from a start, flooded once (path.h
// Reach's why), open tiles whole.
class GridReach {
 public:
  static GridReach flood(const World& world, const GridSpot& start, EntityId self = 0);
  bool covers(const World& world, const GridSpot& start) const;
  bool has(const GridSpot& s) const;
  size_t size() const { return spots_.size() + tiles_.size(); }  // nodes

 private:
  const World* world_ = nullptr;
  uint64_t loads_ = 0, revision_ = 0;
  size_t solids_ = 0;
  std::unordered_set<int64_t> spots_, tiles_;  // Grid cells of busy tiles; open tiles
};

// The spot a world point (a click's hit) is on: its column, at the standable
// surface nearest the point's height.
std::optional<GridSpot> spotAt(const World& world, const Vec3& point, EntityId self = 0);

// Onto a spot: the walker's spot and cell, its tile held as the occupant.
void setSpot(World& world, Walker& w, const GridSpot& s);
// The ground's height under a world point, for a walker on the Grid.
double gridGroundAt(const World& world, const Walker& w, double wx, double wz);

// movement.h's followPath and walk, on the Grid: toward each spot's middle;
// the keys move the body only where every column it reaches over can be
// stepped to from the one under its middle.
bool followGridPath(World& world, Walker& w, std::deque<GridSpot>& path, double speed, double dt, double heading);
// The path still to walk on the ground (the walker's feet, then toward each
// spot's middle as followGridPath goes), a point every `step` metres or less
// along it, each at the ground's height there (steps and slopes followed).
std::vector<Vec3> pathOnGround(const World& world, const Walker& w, const std::deque<GridSpot>& path, double step = 0.125);
void walkGrid(World& world, Walker& w, const WalkKeys& keys, double heading, double dt, double speed = kWalkSpeed);

}  // namespace bxbe
