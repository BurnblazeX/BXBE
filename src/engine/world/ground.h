#pragma once

// --- The ground: what stands where, and how far a step goes (WebBXB core/world.js) ---
//
// The world holds SOLID blocks. An entity's cell is the block it stands ON,
// and its feet are on that block's surface. "Standable" is derived, never
// stored: a block can be stood on when there's headroom over it, so digging
// a block out exposes the one beneath with no flag to keep in sync.
//
// Levels are in blocks, measured from the floor of cell y = 0, so they
// compare across cells: a slab on ground y = 0 stands at 1 1/3. A point of a
// tile is given as fractions (fx, fz) across it, 0..1.
//
// Slopes are stood on at their PLANE (what's drawn), not their baked steps:
// a character climbs one smoothly. A step may rise or drop a Grid cell, a
// third of a tile - a slab, a tread; more needs steps, a slope or a jump.
#include <array>
#include <functional>
#include <optional>

#include "engine/vec.h"
#include "engine/world/world.h"

namespace bxbe {

inline double stepBlocks() { return 1.0 / kGrid + 1e-6; }  // a Grid cell

// A slope part's surface at a point of its cell, as a fraction of the cell's height.
double slopeLevel(const Part& part, double fx, double fz);

// The standing surface over a point of the cell: the top of the highest part
// over it - a slope's plane, a step's tread, a slab's top - and that part;
// no top where no part covers it. Closed: on the edge between two treads, the higher.
struct TopPart {
  std::optional<double> top;
  const Part* part = nullptr;
};
TopPart topPartAt(const Block& block, double fx, double fz);
// The same where something covers it; else the floor beside open steps, else
// the block's top (a pane is stood on at its top, as a wall). 0 for air.
double surfaceOr(const Block* block, double fx, double fz);

// Whether a world point (metres) lies inside a block's solid part. Half-open:
// a point on a top face (a sprite's feet) is outside. A slope is solid under
// its plane less slopeClearance (a fraction of a block).
bool isSolidAt(const World& world, double wx, double wy, double wz, double slopeClearance = 0);
// The part whose ray box holds a world point (WebBXB world.js partAt), else nullptr.
const Part* partAt(const World& world, double wx, double wy, double wz);

// A block with headroom: the cell above empty, or solid only from this one's top up.
bool isStandable(const World& world, int x, int y, int z);

// The standing surface's level over the cell's middle, or at a point of it
// (nullopt where there's no block).
double surfaceLevel(const World& world, int x, int y, int z);
std::optional<double> surfaceLevelAt(const World& world, int x, int y, int z, double fx, double fz);
// Where plants can grow at a point: the surface's level there when the part
// on top is of a nature material and nothing on the cell above lies on it.
std::optional<double> natureLevelAt(const World& world, int x, int y, int z, double fx, double fz);
// The surface's level at the edge toward (dx, dz): two cells join where their
// facing edges meet (a slope at its ends, steps at their treads).
double edgeLevel(const World& world, int x, int y, int z, int dx, int dz);
// Where an entity standing on the cell stands, in world metres.
double surfaceHeight(const World& world, int x, int y, int z);
// The ground under a world point (metres) for an entity standing on cell
// `at`: the surface of the column the point is in, at the level a step from
// `at` lands on - on a slope the plane right there, on steps the tread.
double groundHeightAt(const World& world, const Cell& at, double wx, double wz);

// The level to stand at in column (nx, nz), stepping from block (x, y, z): a
// standable block in y - 1 .. y + 1 whose edge meets this one's within a
// step, the nearest winning, then the same y. nullopt when it can't be stepped into.
std::optional<int> stepLevel(const World& world, int x, int y, int z, int nx, int nz);
// The highest standable level in a column.
std::optional<int> columnTop(const World& world, int x, int z);

// The tile whose standing surface a ray (world metres, dir unit) meets
// first: what a click lands on (WebBXB core/pickgrid.js pickTop). It goes on
// past the sides of blocks, as WebBXB's does, and past blocks with no
// headroom; nullopt when it meets none within maxMetres.
// passes: cells the ray goes through as if empty (an interior's lifted roof).
// hit: where the ray meets the surface, if given.
std::optional<Cell> pickTile(const World& world, const Vec3& origin, const Vec3& dir, double maxMetres = 400,
                             const std::function<bool(int, int, int)>& passes = {}, Vec3* hit = nullptr);

// The standing surface's height (world metres) round a square on the tile,
// `half` of a block from its middle: the corners and the edges' middles,
// from (-x, -z) toward +x and on round, so the hover border lies on slopes.
std::array<double, 8> outlineHeights(const World& world, const Cell& tile, double half);

}  // namespace bxbe
