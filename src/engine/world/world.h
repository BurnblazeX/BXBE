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
#include <optional>
#include <string>
#include <string_view>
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
  // The world as a v4 level: its chunks in the order they were made, a
  // palette of only the block types in use, in the order they're first met.
  // The bounds grow to take in any block outside them.
  Level save() const;
  void clear();

  // A spawn by name, else the zone's start, else nullptr.
  const Spawn* spawn(std::string_view spawnName = "start") const;

 private:
  ChunkWorld blocks_;
};

// "dev_level: 4056 blocks in 26 chunks, 37 kinds of block, 70 models, 2 spawns, 1 exit"
std::string zoneSummary(const World& world);

}  // namespace bxbe
