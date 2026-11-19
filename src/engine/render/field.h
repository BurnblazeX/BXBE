#pragma once

// --- The field: what Tier B's rays march (plan §3.4) ---
//
// Occupancy, not a distance field: a voxel is solid or it isn't, at the
// world scale's field density (scale.h: BoxBlade's 24 a block, 6.25 cm). Its
// geometry is what the blocks' parts take (block.h partBoxes: a slope's
// twelve steps, steps by the step) and the placed models' solid cubes; a
// voxel is solid when its centre is inside one. Leaves (ModelBox::medium)
// and what light passes (glass) aren't told apart yet: leaves are left out,
// glass is solid.
//
// Stored as a shallow brick map: a tile (block) is n x n x n BRICKS of b x b x b
// voxels (n b = the field density, b at most 8: 3 of 8 at 24, one a Grid
// cell; 2 of 8 at 16; 2 of 6 at 12). A tile's entry is its first brick in the
// pool, then two masks of n³ bits: the bricks stored (some voxels solid),
// the bricks full (every voxel solid, nothing stored). A brick is 16 u32s,
// b³ bits used, voxel (x, y, z) bit x + b (y + b z). An empty tile's masks are
// zero; a tile of full blocks stores nothing.
//
// The march (marchField; shaders/fieldcommon.slang is the same, line for
// line) steps the ray across what it meets: an empty tile in one step, an
// empty brick in one, a stored brick voxel by voxel, ending at the first
// solid voxel (a full brick's first). Each step leaves a box: to the first
// voxel past it, the other axes' voxels where the ray is then.
//
// The field covers the box light's window (boxlight.h BoxRegion, kBoxLight-
// MaxBlocks round the player): built whole when the window moves, the world
// loads or the models change much; an edit rebuilds only its tiles' bricks
// (into their old place if they fit, else at the pool's end).
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "engine/render/boxlight.h"
#include "engine/vec.h"
#include "engine/world/model.h"

namespace bxbe {

class World;

struct FieldLayout {
  int voxels = 24;  // along a tile
  int brick = 8;    // along a brick, in voxels
  int bricks = 3;   // along a tile, in bricks
  int words = 1;    // u32s of a tile's brick mask
  int stride() const { return 1 + 2 * words; }       // u32s of a tile's entry
  int tileBricks() const { return bricks * bricks * bricks; }
  double voxelMetres() const;
};
// The fewest bricks along a tile that are whole voxels and at most 8 of them.
FieldLayout fieldLayout(int voxels);
FieldLayout fieldLayout();  // the world scale's

inline constexpr int kBrickWords = 16;  // u32s of a brick: 512 bits
inline constexpr uint32_t kNoBricks = 0xFFFFFFFF;

class Field {
 public:
  FieldLayout layout;
  BoxRegion region;  // its n is the layout's voxels
  std::vector<uint32_t> tiles;   // stride() u32s a tile, in region.block order
  std::vector<uint32_t> bricks;  // kBrickWords a brick
  uint32_t leaked = 0;           // bricks no tile points at (left by edits)
  double ms = 0;                 // how long the last build or update took

  std::array<int, 3> dims() const;  // in voxels
  // The metres of local voxel (0, 0, 0)'s low corner.
  Vec3 origin() const;
  // Local voxel (x, y, z); off the region is air.
  bool solid(int x, int y, int z) const;
  uint32_t storedBricks() const { return static_cast<uint32_t>(bricks.size() / kBrickWords) - leaked; }
  uint32_t fullBricks() const;
  uint32_t usedTiles() const;  // with any solid voxel
};

// A march's end, in local voxels: t along dir (in voxels when dir is unit),
// the voxel hit, the axis of the face it came in through (-1: it started in it).
struct FieldHit {
  bool hit = false;
  double t = 0;
  std::array<int, 3> voxel{};
  int axis = -1;
  int steps = 0;
};
// From o (local voxels) along dir, at most maxT along it and maxSteps steps.
FieldHit marchField(const Field& f, const Vec3& o, const Vec3& dir, double maxT, int maxSteps = 4096);
// The same walk a voxel at a time, reading solid(): the reference marchField skips through.
FieldHit marchFieldPlain(const Field& f, const Vec3& o, const Vec3& dir, double maxT, int maxSteps = 1 << 20);

// The world's field: in the region given, else the box light's (round centre, block x z).
Field buildField(const World& world, const std::vector<ModelBox>& models, const BoxRegion& region);
Field buildField(const World& world, const std::vector<ModelBox>& models, const std::array<int, 2>* centre = nullptr);
// The tiles given (world block coordinates) built again from the world as it
// is now. false, and f untouched, when one is outside the region's inside
// (the region would grow: build it whole).
bool updateField(Field& f, const World& world, const std::vector<ModelBox>& models,
                 std::span<const std::array<int, 3>> tiles);
// The tiles the cubes that are in one list but not the other reach into
// (solid cubes only: what the field takes).
std::vector<std::array<int, 3>> modelTilesChanged(const std::vector<ModelBox>& before,
                                                  const std::vector<ModelBox>& after);
// "field: 96 x 9 x 96 tiles (24 voxels, bricks 3 x 8), 3021 used, 1402 bricks stored, 50112 full; 1.2 MB; built in 8.1 ms"
std::string fieldSummary(const Field& f);

}  // namespace bxbe
