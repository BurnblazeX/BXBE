#include "engine/world/edit.h"

#include <algorithm>
#include <cmath>

#include "engine/world/grid.h"

namespace bxbe {

// --- Parts on the Grid ---

std::optional<Block> withPart(const Block* block, const Part& part, const GridCells& modelCells) {
  if (!partFits(part)) return std::nullopt;
  if ((partSolidCells(part) & modelCells).any()) return std::nullopt;
  if (!block || block->count == 0) return makeBlock(std::span<const Part>(&part, 1));
  if (block->count >= kMaxParts) return std::nullopt;
  // Packed: any parts whose volumes don't meet (block.h partTakenCells).
  GridCells taken;
  for (const Part& p : block->view()) taken |= partTakenCells(p);
  if ((taken & partTakenCells(part)).any()) return std::nullopt;
  std::vector<Part> parts(block->view().begin(), block->view().end());
  parts.push_back(part);
  return makeBlock(parts);
}

std::optional<Block> withoutPart(const Block& block, int i) {
  std::vector<Part> parts;
  for (int k = 0; k < block.count; ++k) {
    if (k != i) parts.push_back(block.parts[k]);
  }
  if (parts.empty()) return std::nullopt;
  return makeBlock(parts);
}

int gridAt(const Part& part, const std::array<int, 3>& g) {
  Part p = part;
  p.at = 0;
  const std::array<int, 6> b = partGridBox(p);
  int c[3];
  for (int a = 0; a < 3; ++a) c[a] = std::clamp(g[a], 0, kGrid - (b[2 * a + 1] - b[2 * a]));
  return cellAt(c[0], c[1], c[2]);
}

// --- Model states ---

std::string_view modelBase(std::string_view name) {
  // ^([^_]+_[^_]+)_(.+)$: the base is everything before the second underscore.
  const size_t first = name.find('_');
  if (first == std::string_view::npos || first == 0) return name;
  const size_t second = name.find('_', first + 1);
  if (second == std::string_view::npos || second == first + 1 || second + 1 >= name.size()) return name;
  return name.substr(0, second);
}

std::string nextModelState(const ModelLibrary& library, const std::string& name) {
  const std::string_view base = modelBase(name);
  std::vector<std::string> states;  // the library's map is sorted, so these are too
  for (const auto& [n, m] : library.all()) {
    if (modelBase(n) == base) states.push_back(n);
  }
  const auto it = std::find(states.begin(), states.end(), name);
  if (it == states.end()) return states.empty() ? name : states.front();
  return *(it + 1 == states.end() ? states.begin() : it + 1);
}

// --- What a ray meets ---

namespace {

// The slab test: where the ray enters the box (lo, hi), and through which
// face; nullopt when it misses or starts inside.
struct BoxEntry {
  double t;
  int axis, sign;  // the face: -sign along axis is the way the ray came in
};
std::optional<BoxEntry> enterBox(const double o[3], const double d[3], const double lo[3], const double hi[3]) {
  double tIn = -1e300, tOut = 1e300;
  int axis = -1, sign = 0;
  for (int a = 0; a < 3; ++a) {
    if (d[a] == 0) {
      if (o[a] <= lo[a] || o[a] >= hi[a]) return std::nullopt;
      continue;
    }
    double t0 = (lo[a] - o[a]) / d[a], t1 = (hi[a] - o[a]) / d[a];
    int s = -1;  // entering at lo: the face looks -a
    if (t0 > t1) std::swap(t0, t1), s = 1;
    if (t0 > tIn) tIn = t0, axis = a, sign = s;
    tOut = std::min(tOut, t1);
  }
  if (axis < 0 || tIn > tOut || tIn < 0) return std::nullopt;
  return BoxEntry{tIn, axis, sign};
}

}  // namespace

std::optional<WorldHit> raycastWorld(const World& world, const ModelPlacements* models, const Vec3& origin,
                                     const Vec3& dir, double maxMetres, const std::function<bool(int x, int y, int z)>& skip) {
  const double o[3] = {origin.x, origin.y, origin.z}, d[3] = {dir.x, dir.y, dir.z};
  std::optional<WorldHit> best;
  auto take = [&](const BoxEntry& e, int part, int model) {
    if (best && best->t <= e.t) return;
    WorldHit h;
    h.t = e.t;
    h.point = origin + dir * e.t;
    h.normal[e.axis] = e.sign;
    h.part = part;
    h.model = model;
    best = h;
  };

  // The tiles, nearest first (Amanatides & Woo): the first with a part hit is the nearest block.
  const double q[3] = {o[0] / kBlockMetres + 0.5, o[1] / kBlockMetres + 0.5, o[2] / kBlockMetres + 0.5};
  int c[3], step[3];
  double next[3], delta[3];
  for (int a = 0; a < 3; ++a) {
    c[a] = static_cast<int>(std::floor(q[a]));
    step[a] = d[a] > 0 ? 1 : d[a] < 0 ? -1 : 0;
    delta[a] = step[a] ? kBlockMetres / std::abs(d[a]) : 1e300;
    next[a] = step[a] > 0 ? (c[a] + 1 - q[a]) * delta[a] : step[a] < 0 ? (q[a] - c[a]) * delta[a] : 1e300;
  }
  double tEnter = 0;
  while (tEnter <= maxMetres) {
    if ((c[1] < kYMin && d[1] <= 0) || (c[1] > kYMax && d[1] >= 0)) break;
    if (const Block* b = world.rawBlock(c[0], c[1], c[2]); b && !(skip && skip(c[0], c[1], c[2]))) {  // smoke too: the editor removes it
      const double base[3] = {(c[0] - 0.5) * kBlockMetres, (c[1] - 0.5) * kBlockMetres, (c[2] - 0.5) * kBlockMetres};
      for (int i = 0; i < b->count; ++i) {
        for (const Box36& box : partBoxes(b->parts[i])) {
          double lo[3], hi[3];
          for (int a = 0; a < 3; ++a) {
            lo[a] = base[a] + box[2 * a] * kBlockMetres / kTile36;
            hi[a] = base[a] + box[2 * a + 1] * kBlockMetres / kTile36;
          }
          if (const auto e = enterBox(o, d, lo, hi)) take(*e, i, -1);
        }
      }
      if (best) {
        best->block = {c[0], c[1], c[2]};
        break;
      }
    }
    const double tExit = std::min({next[0], next[1], next[2]});
    const int a = next[0] == tExit ? 0 : next[1] == tExit ? 1 : 2;
    c[a] += step[a];
    next[a] += delta[a];
    tEnter = tExit;
  }
  if (best && best->t > maxMetres) best.reset();

  if (models) {
    for (size_t m = 0; m < models->placed.size(); ++m) {
      for (const ModelCube& cube : models->placed[m].cubes) {
        if (cube.light) continue;
        double lo[3], hi[3];
        for (int a = 0; a < 3; ++a) lo[a] = cube.min[a] * kModelTexelMetres, hi[a] = cube.max[a] * kModelTexelMetres;
        const auto e = enterBox(o, d, lo, hi);
        if (!e || e->t > maxMetres) continue;
        if (skip) {
          const Vec3 p = origin + dir * e->t;
          const int at[3] = {static_cast<int>(std::lround(p.x / kBlockMetres)), static_cast<int>(std::lround(p.y / kBlockMetres)),
                             static_cast<int>(std::lround(p.z / kBlockMetres))};
          if (world.rawBlock(at[0], at[1], at[2]) && skip(at[0], at[1], at[2])) continue;
        }
        take(*e, -1, static_cast<int>(m));
      }
    }
    if (best && best->model >= 0) {
      // The tile the point is in, nudged off the face into the cube.
      const Vec3 p = best->point - Vec3{static_cast<double>(best->normal[0]), static_cast<double>(best->normal[1]),
                                        static_cast<double>(best->normal[2])} * 0.01;
      best->block = {static_cast<int>(std::lround(p.x / kBlockMetres)), static_cast<int>(std::lround(p.y / kBlockMetres)),
                     static_cast<int>(std::lround(p.z / kBlockMetres))};
    }
  }
  return best;
}

// --- Where models are ---

std::vector<std::array<int, 3>> ModelOccupancy::cellsOf(const std::vector<ModelCube>& cubes) {
  // A tile's centre is kModelUnits texels times its index, its Grid cells kModelUnits / kGrid each from -half.
  const int kHalfTile = kModelUnits / 2, kCell = kModelUnits / kGrid;
  const auto lowCell = [&](int t) { return static_cast<int>(std::floor((t + kHalfTile) / static_cast<double>(kCell))); };
  std::vector<std::array<int, 3>> out;
  for (const ModelCube& c : cubes) {
    if (c.light) continue;
    int lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
      lo[a] = lowCell(c.min[a]);
      hi[a] = std::max(lo[a], static_cast<int>(std::floor((c.max[a] + kHalfTile) / static_cast<double>(kCell) - 1e-9)));
    }
    for (int x = lo[0]; x <= hi[0]; ++x) {
      for (int y = lo[1]; y <= hi[1]; ++y) {
        for (int z = lo[2]; z <= hi[2]; ++z) out.push_back({x, y, z});
      }
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

namespace {
int tileOf(int g) { return g >= 0 ? g / kGrid : -((-g + kGrid - 1) / kGrid); }
}  // namespace

void ModelOccupancy::build(const ModelPlacements& placements) {
  cells_.clear();
  tiles_.clear();
  for (size_t m = 0; m < placements.placed.size(); ++m) {
    for (const auto& g : cellsOf(placements.placed[m].cubes)) {
      if (cells_.emplace(key(g[0], g[1], g[2]), static_cast<int>(m)).second) {
        ++tiles_[key(tileOf(g[0]), tileOf(g[1]), tileOf(g[2]))];
      }
    }
  }
}

bool ModelOccupancy::tileHas(int x, int y, int z) const { return tiles_.contains(key(x, y, z)); }

GridCells ModelOccupancy::tileCells(int x, int y, int z) const {
  GridCells out;
  if (!tileHas(x, y, z)) return out;
  for (int c = 0; c < kGrid * kGrid * kGrid; ++c) {
    const auto [i, j, k] = atCell(c);
    if (cells_.contains(key(x * kGrid + i, y * kGrid + j, z * kGrid + k))) out.set(static_cast<size_t>(c));
  }
  return out;
}

bool ModelOccupancy::fits(const World& world, const std::vector<ModelCube>& cubes, int except) const {
  for (const auto& g : cellsOf(cubes)) {
    const auto it = cells_.find(key(g[0], g[1], g[2]));
    if (it != cells_.end() && it->second != except) return false;
    const int t[3] = {tileOf(g[0]), tileOf(g[1]), tileOf(g[2])};
    if (const Block* b = world.rawBlock(t[0], t[1], t[2])) {
      const int at = cellAt(g[0] - t[0] * kGrid, g[1] - t[1] * kGrid, g[2] - t[2] * kGrid);
      for (const Part& p : b->view()) {
        if (partSolidCells(p).test(static_cast<size_t>(at))) return false;
      }
    }
  }
  return true;
}

// --- Undo ---

void EditHistory::begin(std::string what) {
  open_ = Edit{};
  open_->what = std::move(what);
}

void EditHistory::apply(World& world, const Cell& at, const std::optional<Block>& block) {
  if (block) {
    world.setBlock(at.x, at.y, at.z, *block);
  } else {
    world.eraseBlock(at.x, at.y, at.z);
  }
}

bool EditHistory::set(World& world, int x, int y, int z, const std::optional<Block>& block) {
  const Block* now = world.rawBlock(x, y, z);
  const std::optional<Block> before = now ? std::optional<Block>(*now) : std::nullopt;
  if (before == block) return false;
  if (open_) {
    const int64_t k = (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
                      static_cast<int64_t>(y + (1 << 20));
    const auto [it, added] = open_->index.emplace(k, open_->blocks.size());
    if (added) open_->blocks.push_back({{x, y, z}, before, block});
    else open_->blocks[it->second].after = block;
  }
  apply(world, {x, y, z}, block);
  return true;
}

void EditHistory::setModels(World& world, JsonValue::Array rows) {
  if (!world.models.isArray()) world.models = JsonValue::array();
  if (open_ && !open_->modelsBefore) open_->modelsBefore = world.models.asArray();
  if (open_) open_->modelsAfter = rows;
  world.models = JsonValue::array(std::move(rows));
}

void EditHistory::setMarkers(World& world, std::vector<Spawn> spawns, std::vector<Exit> exits) {
  if (open_ && !open_->markersBefore) open_->markersBefore = Edit::Markers{world.spawns, world.exits};
  world.spawns = std::move(spawns);
  world.exits = std::move(exits);
  if (open_) open_->markersAfter = Edit::Markers{world.spawns, world.exits};
}

size_t EditHistory::commit() {
  if (!open_) return 0;
  Edit e = std::move(*open_);
  open_.reset();
  // Cells set back to what they were aren't changes.
  std::erase_if(e.blocks, [](const BlockChange& c) { return c.before == c.after; });
  e.index.clear();
  const bool models = e.modelsBefore && e.modelsAfter && [&] {
    const auto& a = *e.modelsBefore;
    const auto& b = *e.modelsAfter;
    if (a.size() != b.size()) return true;
    for (size_t i = 0; i < a.size(); ++i) {
      std::string x, y;
      writeJson(a[i], x);
      writeJson(b[i], y);
      if (x != y) return true;
    }
    return false;
  }();
  if (!models) e.modelsBefore.reset(), e.modelsAfter.reset();
  const bool markers = e.markersBefore && e.markersAfter && *e.markersBefore != *e.markersAfter;
  if (!markers) e.markersBefore.reset(), e.markersAfter.reset();
  if (e.blocks.empty() && !models && !markers) return 0;
  const size_t n = e.blocks.size() + (models ? 1 : 0) + (markers ? 1 : 0);
  done_.push_back(std::move(e));
  if (done_.size() > kMaxEdits) done_.pop_front();
  undone_.clear();
  return n;
}

std::optional<std::string> EditHistory::undo(World& world) {
  open_.reset();
  if (done_.empty()) return std::nullopt;
  Edit e = std::move(done_.back());
  done_.pop_back();
  for (auto it = e.blocks.rbegin(); it != e.blocks.rend(); ++it) apply(world, it->at, it->before);
  if (e.modelsBefore) world.models = JsonValue::array(*e.modelsBefore);
  if (e.markersBefore) world.spawns = e.markersBefore->spawns, world.exits = e.markersBefore->exits;
  std::string what = e.what;
  undone_.push_back(std::move(e));
  return what;
}

std::optional<std::string> EditHistory::redo(World& world) {
  open_.reset();
  if (undone_.empty()) return std::nullopt;
  Edit e = std::move(undone_.back());
  undone_.pop_back();
  for (const BlockChange& c : e.blocks) apply(world, c.at, c.after);
  if (e.modelsAfter) world.models = JsonValue::array(*e.modelsAfter);
  if (e.markersAfter) world.spawns = e.markersAfter->spawns, world.exits = e.markersAfter->exits;
  std::string what = e.what;
  done_.push_back(std::move(e));
  return what;
}

void EditHistory::clear() {
  open_.reset();
  done_.clear();
  undone_.clear();
}

}  // namespace bxbe
