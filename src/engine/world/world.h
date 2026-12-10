#pragma once

// --- The world: the loaded zone's blocks and settings (WebBXB core/world.js) ---
//
// What the editor saves and the game loads: every block, every placed model
// by name, and the zone's settings, spawns and exits. A zone loads whole,
// replacing what was there, and saves back to the same bytes WebBXB would
// write (zone.h).
//
// Models are kept as the rows the file has, [name, x, y, z, yaw, wall?, n?],
// until they're placed in the world with their boxes (Blockbench import, B3).
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "engine/json.h"
#include "engine/world/chunks.h"
#include "engine/world/exits.h"
#include "engine/world/grid.h"
#include "engine/world/zone.h"

namespace bxbe {

struct Spawn {
  std::string name;
  std::array<int, 3> at{};  // the cell stood on
  bool operator==(const Spawn&) const = default;
};

// A tile's cell; for an entity, the cell of the block it stands on.
struct Cell {
  int x = 0, y = 0, z = 0;
  bool operator==(const Cell&) const = default;
};

// Who stands where: an entity's id, 0 for none.
using EntityId = uint32_t;

// --- The Grid cells models take (collision.h's bodyFits reads them) ---
//
// A placed model's bounding boxes (Blockbench bounding_box elements) take
// every Grid cell (0.5 m) they reach into, not the whole tile, so a fence
// along a tile's edge blocks crossing that edge and nothing else. Grid cell
// g along an axis spans [g, g + 1) x 0.5 m from the floor of tile 0's cell,
// a tile's three being 3t .. 3t + 2.
class GridSolids {
 public:
  // A box in world metres takes every Grid cell it reaches into; touching a face isn't reaching in.
  void addBox(const std::array<double, 3>& min, const std::array<double, 3>& max);
  void clear();
  bool empty() const { return cells_.empty(); }
  size_t size() const { return cells_.size(); }
  bool has(int gx, int gy, int gz) const { return cells_.contains(key(gx, gy, gz)); }
  // Whether any taken cell is in tile column (tx, tz).
  bool tileHas(int tx, int tz) const { return tiles_.contains(key(tx, 0, tz)); }
  // Every taken cell (for tests and the hitbox view).
  std::vector<std::array<int, 3>> cells() const;

 private:
  static int64_t key(int x, int y, int z) {
    return (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
           static_cast<int64_t>(y + (1 << 20));
  }
  std::unordered_set<int64_t> cells_;
  std::unordered_set<int64_t> tiles_;
};

class World {
 public:
  World() : blocks_(kWorldShape) {}

  ChunkWorld& blocks() { return blocks_; }
  const ChunkWorld& blocks() const { return blocks_; }

  // The loaded zone's settings.
  std::optional<std::string> name;
  std::optional<Bounds> bounds;  // x0, x1, z0, z1, inclusive
  std::optional<double> seaLevel;
  std::vector<Spawn> spawns;     // in the file's order
  std::vector<Exit> exits;       // those that can work (validExit)
  JsonValue models = JsonValue::array();

  // Replaces the world with a level, any version (migrateLevel). The name is
  // the level's, else `fallbackName`. Throws ZoneError.
  void load(const Level& level, std::optional<std::string> fallbackName = std::nullopt);
  // How many zones have loaded: what follows a zone (the camera's pivot) resets when it moves.
  uint64_t loads() const { return loads_; }
  // The world as a v4 level: its chunks in the order they were made, a
  // palette of only the block types in use, in the order they're first met.
  // The bounds grow to take in any block outside them.
  Level save() const;
  void clear();

  // A spawn by name, else the zone's start, else nullptr.
  const Spawn* spawn(std::string_view spawnName = "start") const;

  // A block set or emptied in play. Emptying a cell takes its occupant with
  // it. (blocks() changes cells without that, for loading and tools.)
  bool setBlock(int x, int y, int z, const Block& block) { return blocks_.set(x, y, z, block); }
  bool eraseBlock(int x, int y, int z);
  // The block there as what's solid sees it: its smoke parts left out
  // (materials.h), nullptr for air or smoke alone. rawBlock: every part (the
  // editor, saving, the placed smoke).
  const Block* block(int x, int y, int z) const { return blocks_.getSolid(x, y, z); }
  const Block* rawBlock(int x, int y, int z) const { return blocks_.get(x, y, z); }

  // --- Who stands where: a few entries, by cell ---
  EntityId occupant(int x, int y, int z) const;
  void setOccupant(int x, int y, int z, EntityId id);  // 0 clears it
  // Off a cell, only if it's the occupant there.
  void vacate(int x, int y, int z, EntityId id);
  // Every held cell and who holds it (the occupancy view).
  std::vector<std::pair<Cell, EntityId>> occupants() const;

  // The Grid cells placed models take; empty until models are placed (B3).
  GridSolids solids;
  // The wind: where it blows toward (degrees round from +x toward +z) and how
  // hard (1 a breeze). What sways and drifts reads it (leaves, smoke); the
  // weather will drive it.
  struct Wind {
    double heading = 0, strength = 1;
  } wind;

 private:
  static int64_t cellKey(int x, int y, int z) {
    return (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
           static_cast<int64_t>(y + (1 << 20));
  }
  ChunkWorld blocks_;
  std::unordered_map<int64_t, EntityId> occupants_;
  uint64_t loads_ = 0;
};

// "dev_level: 4056 blocks in 26 chunks, 37 kinds of block, 70 models, 2 spawns, 1 exit"
std::string zoneSummary(const World& world);

}  // namespace bxbe
