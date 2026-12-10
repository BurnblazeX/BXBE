#include "engine/world/chunks.h"

#include <algorithm>
#include <stdexcept>

#include "engine/world/materials.h"

namespace bxbe {

ChunkWorld::ChunkWorld(ChunkShape shape) : shape_(shape) {
  palette_.emplace_back();
  solid_.push_back(0);
}

bool ChunkWorld::Chunk::hasLayers() const {
  return std::any_of(layers.begin(), layers.end(), [](const auto& l) { return l != nullptr; });
}

size_t ChunkWorld::cellOf(int x, int y, int z) const {
  const int lx = x - floorDiv(x) * shape_.size, lz = z - floorDiv(z) * shape_.size;
  return static_cast<size_t>(lx + shape_.size * (lz + shape_.size * (y - shape_.yMin)));
}

ChunkWorld::Chunk* ChunkWorld::find(int cx, int cz) const {
  auto it = byKey_.find(key(cx, cz));
  return it == byKey_.end() ? nullptr : it->second;
}

ChunkWorld::Chunk& ChunkWorld::make(int cx, int cz) {
  if (Chunk* c = find(cx, cz)) return *c;
  auto c = std::make_unique<Chunk>();
  c->cx = cx;
  c->cz = cz;
  c->cells.assign(static_cast<size_t>(shape_.cells()), 0);
  Chunk& ref = *c;
  byKey_.emplace(key(cx, cz), &ref);
  chunks_.push_back(std::move(c));
  return ref;
}

void ChunkWorld::drop(const Chunk& c) {
  byKey_.erase(key(c.cx, c.cz));
  std::erase_if(chunks_, [&](const auto& p) { return p.get() == &c; });
}

uint16_t ChunkWorld::intern(const Block& block) {
  if (auto it = types_.find(block); it != types_.end()) return it->second;
  if (palette_.size() > 65535) throw std::length_error("chunks: more than 65535 kinds of block");
  const auto t = static_cast<uint16_t>(palette_.size());
  palette_.push_back(block);
  types_.emplace(block, t);
  solid_.push_back(t);
  // Its twin without smoke (getSolid), interned too: the type itself when it has none.
  Block solid;
  for (const Part& p : block.view()) {
    if (!isSmokeMaterial(p.material)) solid.parts[solid.count++] = p;
  }
  if (solid.count != block.count) solid_[t] = solid.count ? intern(solid) : 0;
  return t;
}

const Block* ChunkWorld::getSolid(int x, int y, int z) const {
  if (!inY(y)) return nullptr;
  const Chunk* c = find(floorDiv(x), floorDiv(z));
  if (!c) return nullptr;
  const uint16_t t = solid_[c->cells[cellOf(x, y, z)]];
  return t ? &palette_[t] : nullptr;
}

const Block* ChunkWorld::get(int x, int y, int z) const {
  if (!inY(y)) return nullptr;
  const Chunk* c = find(floorDiv(x), floorDiv(z));
  if (!c) return nullptr;
  const uint16_t t = c->cells[cellOf(x, y, z)];
  return t ? &palette_[t] : nullptr;
}

bool ChunkWorld::set(int x, int y, int z, const Block& block) {
  if (!inY(y)) return false;
  const uint16_t t = intern(block);
  Chunk& c = make(floorDiv(x), floorDiv(z));
  uint16_t& cell = c.cells[cellOf(x, y, z)];
  if (!cell) {
    ++c.count;
    ++count_;
  }
  cell = t;
  ++revision_;
  logChange(x, y, z);
  return true;
}

bool ChunkWorld::erase(int x, int y, int z) {
  if (!inY(y)) return false;
  Chunk* c = find(floorDiv(x), floorDiv(z));
  if (!c) return false;
  uint16_t& cell = c->cells[cellOf(x, y, z)];
  if (!cell) return false;
  cell = 0;
  --c->count;
  --count_;
  ++revision_;
  logChange(x, y, z);
  if (c->count == 0 && !c->hasLayers()) drop(*c);
  return true;
}

void ChunkWorld::clear() {
  chunks_.clear();
  byKey_.clear();
  count_ = 0;
  ++revision_;
  resetChanges();
}

void ChunkWorld::logChange(int x, int y, int z) {
  constexpr size_t kMaxChanges = 1 << 16;
  if (changes_.size() >= kMaxChanges) return resetChanges();
  changes_.push_back({x, y, z});
}

void ChunkWorld::resetChanges() {
  changes_.clear();
  changesFrom_ = revision_;
}

bool ChunkWorld::changesSince(uint64_t revision, std::vector<std::array<int, 3>>& out) const {
  if (revision < changesFrom_ || revision > revision_) return false;
  out.insert(out.end(), changes_.begin() + static_cast<std::ptrdiff_t>(revision - changesFrom_), changes_.end());
  return true;
}

void ChunkWorld::eachIn(const Chunk& c, const BlockFn& fn, const int* box) const {
  const int s = shape_.size, x0 = c.cx * s, z0 = c.cz * s;
  const size_t n = c.cells.size();
  for (size_t i = 0; i < n; ++i) {
    const uint16_t t = c.cells[i];
    if (!t) continue;
    const int li = static_cast<int>(i);
    const int x = x0 + li % s, z = z0 + li / s % s, y = shape_.yMin + li / (s * s);
    if (box && (x < box[0] || x > box[1] || z < box[2] || z > box[3])) continue;
    fn(x, y, z, palette_[t]);
  }
}

void ChunkWorld::forEachBlock(const BlockFn& fn) const {
  for (const auto& c : chunks_) eachIn(*c, fn, nullptr);
}

void ChunkWorld::forEachBlockIn(int x0, int x1, int z0, int z1, const BlockFn& fn) const {
  const int box[4] = {x0, x1, z0, z1};
  for (int cx = floorDiv(x0); cx <= floorDiv(x1); ++cx) {
    for (int cz = floorDiv(z0); cz <= floorDiv(z1); ++cz) {
      if (const Chunk* c = find(cx, cz)) eachIn(*c, fn, box);
    }
  }
}

uint8_t ChunkWorld::layer(Layer l, int x, int y, int z) const {
  if (!inY(y)) return 0;
  const Chunk* c = find(floorDiv(x), floorDiv(z));
  const uint8_t* data = c ? c->layers[static_cast<size_t>(l)].get() : nullptr;
  return data ? data[cellOf(x, y, z)] : 0;
}

bool ChunkWorld::setLayer(Layer l, int x, int y, int z, uint8_t value) {
  if (!inY(y)) return false;
  Chunk& c = make(floorDiv(x), floorDiv(z));
  auto& data = c.layers[static_cast<size_t>(l)];
  if (!data) data = std::make_unique<uint8_t[]>(static_cast<size_t>(shape_.cells()));  // zeroed
  data[cellOf(x, y, z)] = value;
  return true;
}

void ChunkWorld::forEachChunk(const ChunkFn& fn) const {
  for (const auto& c : chunks_) fn(c->cx, c->cz, c->cells, palette_);
}

bool ChunkWorld::putChunk(int cx, int cz, std::span<const uint16_t> cells, std::span<const std::optional<Block>> blocks) {
  if (cells.size() != static_cast<size_t>(shape_.cells())) return false;
  for (uint16_t t : cells) {
    if (t >= blocks.size()) return false;
  }
  std::vector<uint16_t> ids(blocks.size(), 0);
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (i && blocks[i]) ids[i] = intern(*blocks[i]);
  }
  Chunk& c = make(cx, cz);
  size_t n = 0;
  for (size_t i = 0; i < cells.size(); ++i) {
    c.cells[i] = ids[cells[i]];
    if (c.cells[i]) ++n;
  }
  ++revision_;
  resetChanges();
  count_ += n;
  count_ -= c.count;
  c.count = n;
  if (n == 0 && !c.hasLayers()) drop(c);
  return true;
}

bool ChunkWorld::copyChunks(const ChunkWorld& from, int x0, int x1, int z0, int z1) {
  if (!(from.shape_ == shape_) || !chunks_.empty() || count_) return false;
  palette_ = from.palette_;
  types_ = from.types_;
  solid_ = from.solid_;
  const int size = shape_.size;
  for (const auto& f : from.chunks_) {
    if ((f->cx + 1) * size - 1 < x0 || f->cx * size > x1 || (f->cz + 1) * size - 1 < z0 || f->cz * size > z1) continue;
    if (!f->count) continue;
    Chunk& c = make(f->cx, f->cz);
    c.cells = f->cells;
    c.count = f->count;
    count_ += f->count;
  }
  ++revision_;
  resetChanges();
  return true;
}

ChunkWorld::Stats ChunkWorld::stats() const {
  Stats s;
  s.chunks = chunks_.size();
  s.blocks = count_;
  s.types = palette_.size() - 1;
  s.cellBytes = chunks_.size() * static_cast<size_t>(shape_.cells()) * 2;
  for (const auto& c : chunks_) {
    for (const auto& l : c->layers) {
      if (l) s.layerBytes += static_cast<size_t>(shape_.cells());
    }
  }
  return s;
}

}  // namespace bxbe
