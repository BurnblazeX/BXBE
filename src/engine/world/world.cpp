#include "engine/world/world.h"

#include <cmath>
#include <format>
#include <unordered_map>

#include "engine/log.h"

namespace bxbe {

void World::load(const Level& source, std::optional<std::string> fallbackName) {
  // Never silently at another scale: another Grid can't be read; another
  // block size or density loads, shown at the game's.
  const WorldScale made = source.scale.value_or(kBoxBladeScale), now = worldScale();
  if (made.grid != now.grid) {
    throw ZoneError(std::format("it was made at {}, the game is at {}: its Grid doesn't match", made.text(), now.text()));
  }
  if (made.block != now.block || made.art != now.art) {
    log::warn("{}: made at {}, shown at the game's {}", source.name.value_or(fallbackName.value_or("the level")),
              made.text(), now.text());
  }
  const Level level = migrateLevel(source, blocks_.shape());
  std::vector<std::optional<Block>> types;
  types.reserve(level.palette.size());
  for (const JsonValue& row : level.palette) {
    types.push_back(types.empty() || row.falsy() ? std::nullopt : blockFromRows(row));
  }
  clear();
  for (const LevelChunk& c : level.chunks) {
    if (!blocks_.putChunk(c.cx, c.cz, c.cells, types)) throw ZoneError("zone chunk is corrupt");
  }
  name = level.name ? level.name : std::move(fallbackName);
  bounds = level.bounds;
  seaLevel = level.seaLevel;
  if (level.spawns.isObject()) {
    for (const auto& [key, at] : level.spawns.asObject()) {
      // One that isn't three whole numbers is dropped, not tripped on.
      if (!at.isArray() || at.asArray().size() != 3) continue;
      const auto& a = at.asArray();
      if (!a[0].isInteger() || !a[1].isInteger() || !a[2].isInteger()) continue;
      spawns.push_back({key, {static_cast<int>(a[0].asNumber()), static_cast<int>(a[1].asNumber()),
                              static_cast<int>(a[2].asNumber())}});
    }
  }
  if (level.exits.isArray()) {
    for (const JsonValue& e : level.exits.asArray()) {
      if (auto exit = validExit(e)) exits.push_back(std::move(*exit));
    }
  }
  models = level.models;
  ++loads_;
}

Level World::save() const {
  Level level;
  level.name = name;
  level.seaLevel = seaLevel;
  if (const WorldScale& s = worldScale(); s.block != kBoxBladeScale.block || s.grid != kBoxBladeScale.grid || s.art != kBoxBladeScale.art) {
    level.scale = WorldScale{s.block, s.grid, s.art, s.art, s.art};
  }
  level.spawns = JsonValue::object();
  for (const Spawn& s : spawns) level.spawns.set(s.name, JsonValue::array({s.at[0], s.at[1], s.at[2]}));
  level.exits = JsonValue::array();
  for (const Exit& e : exits) level.exits.push(exitJson(e));
  level.models = models;
  level.chunk = blocks_.shape();
  level.palette.push_back(nullptr);
  std::unordered_map<uint16_t, uint16_t> fileType;  // the world's type -> the file's
  blocks_.forEachChunk([&](int cx, int cz, std::span<const uint16_t> cells, std::span<const Block> palette) {
    LevelChunk out{cx, cz, std::vector<uint16_t>(cells.size(), 0)};
    for (size_t i = 0; i < cells.size(); ++i) {
      const uint16_t t = cells[i];
      if (!t) continue;
      auto f = fileType.find(t);
      if (f == fileType.end()) {
        f = fileType.emplace(t, static_cast<uint16_t>(level.palette.size())).first;
        level.palette.push_back(blockRows(palette[t]));
      }
      out.cells[i] = f->second;
    }
    level.chunks.push_back(std::move(out));
  });
  level.bounds = unionBounds(bounds, chunkBounds(level.chunks, blocks_.shape()));
  return level;
}

void GridSolids::addBox(const std::array<double, 3>& min, const std::array<double, 3>& max) {
  // A tile's Grid cells start half a tile below its middle.
  int lo[3], hi[3];
  for (int a = 0; a < 3; ++a) {
    lo[a] = static_cast<int>(std::floor((min[a] + kBlockMetres / 2) / kBoxMetres));
    hi[a] = static_cast<int>(std::ceil((max[a] + kBlockMetres / 2) / kBoxMetres)) - 1;
  }
  for (int x = lo[0]; x <= hi[0]; ++x) {
    for (int y = lo[1]; y <= hi[1]; ++y) {
      for (int z = lo[2]; z <= hi[2]; ++z) {
        cells_.insert(key(x, y, z));
        tiles_.insert(key(floorDivBy(x, kBoxCells), 0, floorDivBy(z, kBoxCells)));
      }
    }
  }
}

void GridSolids::clear() {
  cells_.clear();
  tiles_.clear();
}

std::vector<std::array<int, 3>> GridSolids::cells() const {
  std::vector<std::array<int, 3>> out;
  for (int64_t k : cells_) {
    out.push_back({static_cast<int>(k >> 42) - (1 << 20), static_cast<int>(k & ((1 << 21) - 1)) - (1 << 20),
                   static_cast<int>((k >> 21) & ((1 << 21) - 1)) - (1 << 20)});
  }
  return out;
}

bool World::eraseBlock(int x, int y, int z) {
  occupants_.erase(cellKey(x, y, z));
  return blocks_.erase(x, y, z);
}

std::vector<std::pair<Cell, EntityId>> World::occupants() const {
  std::vector<std::pair<Cell, EntityId>> out;
  out.reserve(occupants_.size());
  constexpr int64_t kMask = (int64_t{1} << 21) - 1, kBias = 1 << 20;
  for (const auto& [key, id] : occupants_) {
    out.push_back({Cell{static_cast<int>((key >> 42) - kBias), static_cast<int>((key & kMask) - kBias),
                        static_cast<int>(((key >> 21) & kMask) - kBias)},
                   id});
  }
  return out;
}

EntityId World::occupant(int x, int y, int z) const {
  auto it = occupants_.find(cellKey(x, y, z));
  return it == occupants_.end() ? 0 : it->second;
}

void World::setOccupant(int x, int y, int z, EntityId id) {
  if (id) {
    occupants_[cellKey(x, y, z)] = id;
  } else {
    occupants_.erase(cellKey(x, y, z));
  }
}

void World::vacate(int x, int y, int z, EntityId id) {
  auto it = occupants_.find(cellKey(x, y, z));
  if (it != occupants_.end() && it->second == id) occupants_.erase(it);
}

void World::clear() {
  blocks_.clear();
  occupants_.clear();
  solids.clear();
  name.reset();
  bounds.reset();
  seaLevel.reset();
  spawns.clear();
  exits.clear();
  models = JsonValue::array();
}

const Spawn* World::spawn(std::string_view spawnName) const {
  for (const Spawn& s : spawns) {
    if (s.name == spawnName) return &s;
  }
  for (const Spawn& s : spawns) {
    if (s.name == "start") return &s;
  }
  return nullptr;
}

std::string zoneSummary(const World& world) {
  const auto stats = world.blocks().stats();
  // Kinds of block in use, not every type the store has interned.
  std::vector<bool> used(stats.types + 1, false);
  size_t kinds = 0;
  world.blocks().forEachChunk([&](int, int, std::span<const uint16_t> cells, std::span<const Block>) {
    for (uint16_t t : cells) {
      if (t && !used[t]) {
        used[t] = true;
        ++kinds;
      }
    }
  });
  const size_t models = world.models.isArray() ? world.models.asArray().size() : 0;
  auto n = [](size_t count, std::string_view one, std::string_view many) {
    return std::format("{} {}", count, count == 1 ? one : many);
  };
  return std::format("{}: {} in {}, {}, {}, {}, {}", world.name.value_or("(unnamed)"), n(stats.blocks, "block", "blocks"),
                     n(stats.chunks, "chunk", "chunks"), n(kinds, "kind of block", "kinds of block"),
                     n(models, "model", "models"), n(world.spawns.size(), "spawn", "spawns"),
                     n(world.exits.size(), "exit", "exits"));
}

}  // namespace bxbe
