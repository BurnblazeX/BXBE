#pragma once

// --- The world's blocks, stored by chunk (WebBXB core/chunks.js) ---
//
// Chunks of size x height x size cells (12 x 48 x 12), each an array of
// 16-bit block types, made when something is first put in them and dropped
// when emptied. A block TYPE is what a block is (block.h): interned once in a
// shared palette, so every grass block is the same entry. What belongs to one
// cell and changes in play lives beside it: the simulation's per-chunk layers
// (one byte a cell each, made on the first write) and, later, who stands where.
//
// Cells are indexed x + size * (z + size * (y - yMin)) (Gameplay §3.3), the
// order a .bxz's runs come in. Chunks are walked in the order they were made,
// cells in index order: a zone saves its chunks in that order (zone.h).
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include "engine/world/block.h"

namespace bxbe {

struct ChunkShape {
  int size = 12;
  int yMin = -8;
  int height = 48;
  int yMax() const { return yMin + height - 1; }
  int cells() const { return size * size * height; }
  bool operator==(const ChunkShape&) const = default;
};

// The simulation's per-chunk layers (Gameplay §3.3): empty until their systems come.
enum class Layer : uint8_t { Coating, CoatingAmount, Temperature, Air, AirDensity, Fuel, Water };
inline constexpr int kLayerCount = 7;

class ChunkWorld {
 public:
  explicit ChunkWorld(ChunkShape shape);

  const ChunkShape& shape() const { return shape_; }

  // The block at a cell, or nullptr for air (or a y outside the world).
  const Block* get(int x, int y, int z) const;
  bool has(int x, int y, int z) const { return get(x, y, z) != nullptr; }
  // The block with its smoke parts left out (materials.h), nullptr when
  // that leaves none: what's solid, drawn as blocks and walked on.
  const Block* getSolid(int x, int y, int z) const;
  // false, and nothing set, for a y outside yMin..yMax.
  bool set(int x, int y, int z, const Block& block);
  // true if there was a block.
  bool erase(int x, int y, int z);
  void clear();
  size_t size() const { return count_; }  // blocks
  // Changes whenever a block does: what's drawn from the blocks rebuilds when it moves.
  uint64_t revision() const { return revision_; }
  // The cells set or erased since a revision, in order (repeats and all);
  // false when the log doesn't reach back that far (a clear, a chunk loaded
  // whole, or too many since): then everything may have changed.
  bool changesSince(uint64_t revision, std::vector<std::array<int, 3>>& out) const;

  using BlockFn = std::function<void(int x, int y, int z, const Block& block)>;
  void forEachBlock(const BlockFn& fn) const;
  // Blocks with x0 <= x <= x1 and z0 <= z <= z1, visiting only the chunks that box overlaps.
  void forEachBlockIn(int x0, int x1, int z0, int z1, const BlockFn& fn) const;

  uint8_t layer(Layer l, int x, int y, int z) const;
  bool setLayer(Layer l, int x, int y, int z, uint8_t value);

  // --- Whole chunks, for zones on disk ---
  // fn(cx, cz, cells, palette) per chunk, in the order they were made: cells
  // index the palette (0 empty, palette[0] unused).
  using ChunkFn = std::function<void(int cx, int cz, std::span<const uint16_t> cells, std::span<const Block> palette)>;
  void forEachChunk(const ChunkFn& fn) const;
  // Sets a whole chunk: cells (shape.cells() long) index blocks, blocks[0]
  // (and any nullopt) empty. false if a cell names a type past blocks.
  bool putChunk(int cx, int cz, std::span<const uint16_t> cells, std::span<const std::optional<Block>> blocks);
  // This (empty) world made a copy of from's chunks holding blocks x0..x1,
  // z0..z1: the palette once and the cells as they are (no layers), what a
  // build thread reads. false, nothing copied, if the shapes differ or this isn't empty.
  bool copyChunks(const ChunkWorld& from, int x0, int x1, int z0, int z1);

  struct Stats {
    size_t chunks = 0, blocks = 0, types = 0, cellBytes = 0, layerBytes = 0;
  };
  Stats stats() const;

 private:
  struct Chunk {
    int cx = 0, cz = 0;
    std::vector<uint16_t> cells;
    size_t count = 0;
    std::array<std::unique_ptr<uint8_t[]>, kLayerCount> layers;
    bool hasLayers() const;
  };
  static int64_t key(int cx, int cz) { return (int64_t{cx} << 32) ^ static_cast<uint32_t>(cz); }
  int floorDiv(int v) const { return v >= 0 ? v / shape_.size : -((-v + shape_.size - 1) / shape_.size); }
  size_t cellOf(int x, int y, int z) const;
  bool inY(int y) const { return y >= shape_.yMin && y <= shape_.yMax(); }
  Chunk* find(int cx, int cz) const;
  Chunk& make(int cx, int cz);
  void drop(const Chunk& c);
  uint16_t intern(const Block& block);
  void eachIn(const Chunk& c, const BlockFn& fn, const int* box) const;

  ChunkShape shape_;
  std::vector<std::unique_ptr<Chunk>> chunks_;  // in the order they were made
  std::unordered_map<int64_t, Chunk*> byKey_;
  std::vector<Block> palette_;  // [0] unused: type 0 is empty
  std::vector<uint16_t> solid_;  // each type's twin with no smoke parts (0 none left)
  std::unordered_map<Block, uint16_t, BlockHash> types_;
  size_t count_ = 0;
  uint64_t revision_ = 0;
  // changes_[i] is the cell changed at revision changesFrom_ + i + 1.
  std::vector<std::array<int, 3>> changes_;
  uint64_t changesFrom_ = 0;
  void logChange(int x, int y, int z);
  void resetChanges();
};

}  // namespace bxbe
