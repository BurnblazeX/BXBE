#include "engine/render/field.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <format>
#include <climits>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "engine/world/block.h"
#include "engine/world/materials.h"
#include "engine/world/world.h"

namespace bxbe {

double FieldLayout::voxelMetres() const { return kBlockMetres / voxels; }

double sunPenumbraCapVoxels(double voxelMetres) { return std::min(kSunPenumbraCap / voxelMetres, kFieldBand - 1.0); }

FieldLayout fieldLayout(int voxels) {
  FieldLayout l;
  l.voxels = std::max(1, voxels);
  l.bricks = (l.voxels + 7) / 8;
  while (l.voxels % l.bricks) ++l.bricks;
  l.brick = l.voxels / l.bricks;
  l.words = (l.tileBricks() + 31) / 32;
  l.leafWords = (kGrid * kGrid * kGrid + 31) / 32;
  return l;
}

double leafExtinction() { return -std::log(kLeafPass) / (kBlockMetres / kLightCells); }

FieldLayout fieldLayout() { return fieldLayout(worldScale().field); }

namespace {

int64_t ceilDiv(int64_t a, int64_t b) { return a >= 0 ? (a + b - 1) / b : -((-a) / b); }

bool bit(const uint32_t* words, int i) { return (words[i >> 5] >> (i & 31)) & 1u; }
void setBit(uint32_t* words, int i) { words[i >> 5] |= 1u << (i & 31); }

// Sets count bits from start.
void setBits(uint32_t* words, int start, int count) {
  while (count > 0) {
    const int w = start >> 5, s = start & 31, n = std::min(count, 32 - s);
    words[w] |= (n == 32 ? 0xFFFFFFFFu : ((1u << n) - 1)) << s;
    start += n;
    count -= n;
  }
}

// A box of a tile's voxels, the far sides exclusive.
using VoxBox = std::array<int, 6>;  // x0, x1, y0, y1, z0, z1

// A part's box (36ths) as the tile's voxels whose centres are inside it.
VoxBox partVoxels(const Box36& b, int F) {
  VoxBox v{};
  for (int a = 0; a < 6; ++a) v[a] = static_cast<int>(std::clamp<int64_t>(ceilDiv(2 * F * int64_t{b[a]} - 36, 72), 0, F));
  return v;
}

// A model cube (world texels) as the voxels of tile t whose centres are inside it:
// global voxel G's centre is at (2G + 1 - F) / 2F blocks.
VoxBox cubeVoxels(const ModelBox& m, const std::array<int, 3>& tile, int F) {
  const int64_t art = kModelUnits;
  VoxBox v{};
  for (int a = 0; a < 3; ++a) {
    const int64_t lo = ceilDiv(2 * F * int64_t{m.min[a]} + art * (F - 1), 2 * art) - int64_t{F} * tile[a];
    const int64_t hi = ceilDiv(2 * F * int64_t{m.max[a]} + art * (F - 1), 2 * art) - int64_t{F} * tile[a];
    v[2 * a] = static_cast<int>(std::clamp<int64_t>(lo, 0, F));
    v[2 * a + 1] = static_cast<int>(std::clamp<int64_t>(hi, 0, F));
  }
  return v;
}

bool emptyBox(const VoxBox& v) { return v[0] >= v[1] || v[2] >= v[3] || v[4] >= v[5]; }

// The tiles (world) a cube reaches into: x0, x1, y0, y1, z0, z1 inclusive.
std::array<int, 6> cubeTiles(const ModelBox& m) {
  // Tile b spans texels [art b - art/2, art b + art/2).
  std::array<int, 6> r{};
  const double art = kModelUnits;
  for (int a = 0; a < 3; ++a) {
    r[2 * a] = static_cast<int>(std::floor(m.min[a] / art + 0.5));
    r[2 * a + 1] = static_cast<int>(std::ceil(m.max[a] / art + 0.5)) - 1;
  }
  return r;
}

// Builds tiles' bricks from their boxes into the field.
class TileBuilder {
 public:
  explicit TileBuilder(Field& f) : f_(f), L_(f.layout) {
    scratch_.resize(static_cast<size_t>(L_.tileBricks()) * kBrickWords);
    const int b3 = L_.brick * L_.brick * L_.brick;
    fullBrick_.fill(0);
    setBits(fullBrick_.data(), 0, b3);
  }

  // Tile (local) from its boxes; whole: a part fills it.
  void build(int lx, int ly, int lz, std::span<const VoxBox> boxes, bool whole, std::span<const uint32_t> leaves) {
    const int n = L_.bricks, nb = L_.tileBricks(), b = L_.brick, W = L_.words;
    uint32_t* entry = &f_.tiles[static_cast<size_t>(f_.region.block(lx, ly, lz)) * L_.stride()];
    // What it had: its stored bricks, given back (reused if the new ones fit).
    uint32_t oldCount = 0;
    for (int w = 0; w < W; ++w) oldCount += std::popcount(entry[1 + w]);
    const uint32_t oldFirst = entry[0];
    std::fill(entry, entry + L_.distFirstAt(), 0u);  // the band's words stay (buildBand redoes them)
    entry[0] = kNoBricks;
    uint32_t* stored = entry + 1;
    uint32_t* full = entry + 1 + W;
    std::copy(leaves.begin(), leaves.end(), entry + 1 + 2 * W);
    std::vector<uint32_t> keep;
    if (whole) {
      setBits(full, 0, nb);
    } else if (!boxes.empty()) {
      std::fill(scratch_.begin(), scratch_.end(), 0u);
      for (const VoxBox& v : boxes) {
        if (emptyBox(v)) continue;
        for (int bz = v[4] / b; bz <= (v[5] - 1) / b; ++bz) {
          for (int by = v[2] / b; by <= (v[3] - 1) / b; ++by) {
            for (int bx = v[0] / b; bx <= (v[1] - 1) / b; ++bx) {
              uint32_t* brick = &scratch_[static_cast<size_t>(bx + n * (by + n * bz)) * kBrickWords];
              const int x0 = std::max(v[0] - bx * b, 0), x1 = std::min(v[1] - bx * b, b);
              const int y0 = std::max(v[2] - by * b, 0), y1 = std::min(v[3] - by * b, b);
              const int z0 = std::max(v[4] - bz * b, 0), z1 = std::min(v[5] - bz * b, b);
              for (int z = z0; z < z1; ++z) {
                for (int y = y0; y < y1; ++y) setBits(brick, x0 + b * (y + b * z), x1 - x0);
              }
            }
          }
        }
      }
      for (int i = 0; i < nb; ++i) {
        const uint32_t* brick = &scratch_[static_cast<size_t>(i) * kBrickWords];
        bool any = false, all = true;
        for (int w = 0; w < kBrickWords; ++w) {
          any = any || brick[w];
          all = all && brick[w] == fullBrick_[static_cast<size_t>(w)];
        }
        if (all) {
          setBit(full, i);
        } else if (any) {
          setBit(stored, i);
          keep.insert(keep.end(), brick, brick + kBrickWords);
        }
      }
    }
    const uint32_t count = static_cast<uint32_t>(keep.size() / kBrickWords);
    if (count == 0) {
      f_.leaked += oldCount;
      return;
    }
    if (oldCount >= count && oldFirst != kNoBricks) {
      entry[0] = oldFirst;
      std::copy(keep.begin(), keep.end(), f_.bricks.begin() + static_cast<ptrdiff_t>(oldFirst) * kBrickWords);
      f_.leaked += oldCount - count;
    } else {
      entry[0] = static_cast<uint32_t>(f_.bricks.size() / kBrickWords);
      f_.bricks.insert(f_.bricks.end(), keep.begin(), keep.end());
      f_.leaked += oldCount;
    }
  }

 private:
  Field& f_;
  const FieldLayout& L_;
  std::vector<uint32_t> scratch_;
  std::array<uint32_t, kBrickWords> fullBrick_{};
};

int64_t tileKey(int x, int y, int z) {
  return (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
         static_cast<int64_t>(y + (1 << 20));
}
std::array<int, 3> tileOfKey(int64_t k) {
  constexpr int64_t kMask = (int64_t{1} << 21) - 1;
  return {static_cast<int>((k >> 42) - (1 << 20)), static_cast<int>((k & kMask) - (1 << 20)),
          static_cast<int>(((k >> 21) & kMask) - (1 << 20))};
}

// Every solid cube's tiles inside the region: tile key -> the cubes.
std::unordered_map<int64_t, std::vector<const ModelBox*>> cubesByTile(const BoxRegion& r, const std::vector<ModelBox>& models,
                                                                     const std::unordered_set<int64_t>* only) {
  std::unordered_map<int64_t, std::vector<const ModelBox*>> out;
  for (const ModelBox& m : models) {
    const auto t = cubeTiles(m);
    for (int z = std::max(t[4], r.lo[2]); z <= std::min(t[5], r.lo[2] + r.size[2] - 1); ++z) {
      for (int y = std::max(t[2], r.lo[1]); y <= std::min(t[3], r.lo[1] + r.size[1] - 1); ++y) {
        for (int x = std::max(t[0], r.lo[0]); x <= std::min(t[1], r.lo[0] + r.size[0] - 1); ++x) {
          const int64_t k = tileKey(x, y, z);
          if (!only || only->contains(k)) out[k].push_back(&m);
        }
      }
    }
  }
  return out;
}

// One tile (world x, y, z) from its block and cubes.
void buildTile(TileBuilder& tb, const Field& f, const World& world, int x, int y, int z,
               const std::vector<const ModelBox*>* cubes, std::vector<VoxBox>& boxes) {
  const int F = f.layout.voxels;
  boxes.clear();
  bool whole = false;
  if (const Block* block = world.block(x, y, z)) {
    for (const Part& p : block->view()) {
      if (isGlassMaterial(p.material) || isTranslucentMaterial(p.material)) continue;  // light passes
      for (const Box36& b : partBoxes(p)) {
        if (b[0] <= 0 && b[2] <= 0 && b[4] <= 0 && b[1] >= kTile36 && b[3] >= kTile36 && b[5] >= kTile36) whole = true;
        boxes.push_back(partVoxels(b, F));
      }
    }
  }
  uint32_t leaves[8] = {};
  if (cubes) {
    const int g = kModelUnits / kGrid;  // a Grid cell's texels
    for (const ModelBox* m : *cubes) {
      if (m->medium <= 0) {
        if (!whole) boxes.push_back(cubeVoxels(*m, {x, y, z}, F));
        continue;
      }
      // A leaf cell: the Grid cell of this tile its centre is in.
      int c[3];
      const int tile[3] = {x, y, z};
      bool in = true;
      for (int a = 0; a < 3; ++a) {
        const int centre = (m->min[a] + m->max[a]) / 2 - (kModelUnits * tile[a] - kModelUnits / 2);
        c[a] = centre >= 0 ? centre / g : -1;
        in = in && c[a] >= 0 && c[a] < kGrid;
      }
      if (in) setBit(leaves, cellAt(c[0], c[1], c[2]));
    }
  }
  tb.build(x - f.region.lo[0], y - f.region.lo[1], z - f.region.lo[2], boxes, whole,
           std::span<const uint32_t>(leaves, static_cast<size_t>(f.layout.leafWords)));
}

bool inside(const BoxRegion& r, int x, int y, int z) {
  return x >= r.lo[0] && y >= r.lo[1] && z >= r.lo[2] && x < r.lo[0] + r.size[0] && y < r.lo[1] + r.size[1] &&
         z < r.lo[2] + r.size[2];
}

double msSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

std::array<int, 3> Field::dims() const {
  return {region.size[0] * layout.voxels, region.size[1] * layout.voxels, region.size[2] * layout.voxels};
}

Vec3 Field::origin() const {
  return {(region.lo[0] - 0.5) * kBlockMetres, (region.lo[1] - 0.5) * kBlockMetres, (region.lo[2] - 0.5) * kBlockMetres};
}

bool Field::solid(int x, int y, int z) const {
  const auto D = dims();
  if (x < 0 || y < 0 || z < 0 || x >= D[0] || y >= D[1] || z >= D[2]) return false;
  const int F = layout.voxels, b = layout.brick, n = layout.bricks, W = layout.words;
  const uint32_t* entry = &tiles[static_cast<size_t>(region.block(x / F, y / F, z / F)) * layout.stride()];
  const int ix = x % F, iy = y % F, iz = z % F;
  const int bi = ix / b + n * (iy / b + n * (iz / b));
  if (bit(entry + 1 + W, bi)) return true;
  if (!bit(entry + 1, bi)) return false;
  uint32_t index = entry[0];
  for (int w = 0; w < bi >> 5; ++w) index += std::popcount(entry[1 + w]);
  index += std::popcount(entry[1 + (bi >> 5)] & ((1u << (bi & 31)) - 1));
  const uint32_t* brick = &bricks[static_cast<size_t>(index) * kBrickWords];
  return bit(brick, ix % b + b * (iy % b + b * (iz % b)));
}

uint32_t Field::fullBricks() const {
  uint32_t n = 0;
  for (size_t t = 0; t < tiles.size(); t += layout.stride()) {
    for (int w = 0; w < layout.words; ++w) n += std::popcount(tiles[t + 1 + layout.words + w]);
  }
  return n;
}

uint32_t Field::usedTiles() const {
  uint32_t n = 0;
  for (size_t t = 0; t < tiles.size(); t += layout.stride()) {
    bool any = false;
    for (int w = 0; w < 2 * layout.words + layout.leafWords; ++w) any = any || tiles[t + 1 + w];
    n += any;
  }
  return n;
}

void Field::findTop(int lx, int lz) {
  int32_t top = -1;
  for (int y = region.size[1] - 1; y >= 0 && top < 0; --y) {
    const uint32_t* e = &tiles[static_cast<size_t>(region.block(lx, y, lz)) * layout.stride()];
    for (int w = 0; w < 2 * layout.words + layout.leafWords; ++w) {
      if (e[1 + w]) top = y;
    }
    for (int w = 0; w < layout.words; ++w) {
      if (e[layout.distMaskAt() + w]) top = y;  // the band over the top: the cone reads it
    }
  }
  tops[static_cast<size_t>(lz * region.size[0] + lx)] = top;
}

void Field::findGroupTop(int gx, int gz) {
  int32_t top = -1;
  for (int z = gz * kFieldGroup; z < std::min((gz + 1) * kFieldGroup, region.size[2]); ++z) {
    for (int x = gx * kFieldGroup; x < std::min((gx + 1) * kFieldGroup, region.size[0]); ++x) {
      top = std::max(top, tops[static_cast<size_t>(z * region.size[0] + x)]);
    }
  }
  groupTops[static_cast<size_t>(gz * groupsX() + gx)] = top;
}

bool Field::leafy(int x, int y, int z) const {
  const auto D = dims();
  if (x < 0 || y < 0 || z < 0 || x >= D[0] || y >= D[1] || z >= D[2]) return false;
  const int F = layout.voxels, gs = F / kGrid;
  const uint32_t* entry = &tiles[static_cast<size_t>(region.block(x / F, y / F, z / F)) * layout.stride()];
  return bit(entry + 1 + 2 * layout.words, cellAt(x % F / gs, y % F / gs, z % F / gs));
}

namespace {

constexpr double kPassGone = 1e-3;  // leaves let so little through the march stops

// The march's set-up: the ray clipped to the region, its first voxel.
struct MarchStart {
  bool ok = false;
  double t = 0;
  std::array<int, 3> v{};
  int axis = -1;
};

MarchStart marchStart(const std::array<int, 3>& D, const double o[3], const double d[3], double maxT) {
  MarchStart s;
  double t0 = 0, t1 = maxT;
  for (int a = 0; a < 3; ++a) {
    if (d[a] == 0) {
      if (o[a] < 0 || o[a] >= D[a]) return s;
      continue;
    }
    double ta = (0 - o[a]) / d[a], tb = (D[a] - o[a]) / d[a];
    if (ta > tb) std::swap(ta, tb);
    if (ta > t0) t0 = ta, s.axis = a;
    t1 = std::min(t1, tb);
  }
  if (t0 > t1) return s;
  for (int a = 0; a < 3; ++a) s.v[a] = std::clamp(static_cast<int>(std::floor(o[a] + d[a] * t0)), 0, D[a] - 1);
  if (s.axis >= 0) s.v[s.axis] = d[s.axis] > 0 ? 0 : D[s.axis] - 1;
  s.t = t0;
  s.ok = true;
  return s;
}

// Leaves the box lo..hi (voxels, inclusive) the ray is in: t, v and axis to the first voxel past it.
void leaveBox(const double o[3], const double d[3], const double inv[3], const int lo[3], const int hi[3], double& t,
              std::array<int, 3>& v, int& axis) {
  double best = std::numeric_limits<double>::infinity();
  int ax = 0;
  for (int a = 0; a < 3; ++a) {
    if (d[a] == 0) continue;
    const double ta = ((d[a] > 0 ? hi[a] + 1 : lo[a]) - o[a]) * inv[a];
    if (ta < best) best = ta, ax = a;
  }
  t = best;
  for (int a = 0; a < 3; ++a) {
    if (a == ax) continue;
    v[a] = std::clamp(static_cast<int>(std::floor(o[a] + d[a] * t)), lo[a], hi[a]);
  }
  v[ax] = d[ax] > 0 ? hi[ax] + 1 : lo[ax] - 1;
  axis = ax;
}

}  // namespace

FieldHit marchField(const Field& f, const Vec3& origin, const Vec3& dir, double maxT, int maxSteps, double coneR) {
  const double o[3] = {origin.x, origin.y, origin.z}, d[3] = {dir.x, dir.y, dir.z};
  const double inv[3] = {d[0] ? 1 / d[0] : 0, d[1] ? 1 / d[1] : 0, d[2] ? 1 / d[2] : 0};
  const auto D = f.dims();
  FieldHit h;
  MarchStart s = marchStart(D, o, d, maxT);
  if (!s.ok) return h;
  const int F = f.layout.voxels, b = f.layout.brick, n = f.layout.bricks, W = f.layout.words, S = f.layout.stride();
  const int LW = f.layout.leafWords, gs = F / kGrid;
  const double k = leafExtinction() * f.layout.voxelMetres();  // a voxel's length of leaves
  const bool cone = coneR > 0;
  const double capR = sunPenumbraCapVoxels(f.layout.voxelMetres());  // the penumbra's widest, voxels
  const int DM = f.layout.distMaskAt();
  double t = s.t;
  std::array<int, 3> v = s.v;
  int axis = s.axis;
  for (; h.steps < maxSteps; ++h.steps) {
    if (t > maxT || v[0] < 0 || v[1] < 0 || v[2] < 0 || v[0] >= D[0] || v[1] >= D[1] || v[2] >= D[2]) return h;
    const int tile[3] = {v[0] / F, v[1] / F, v[2] / F};
    const uint32_t* entry = &f.tiles[static_cast<size_t>(f.region.block(tile[0], tile[1], tile[2])) * S];
    bool any = false, leafTile = false;
    const bool reading = cone;
    if (reading) {
      for (int w = 0; w < W; ++w) any = any || entry[DM + w];
    }
    for (int w = 0; w < 2 * W; ++w) any = any || entry[1 + w];
    for (int w = 0; w < LW; ++w) leafTile = leafTile || entry[1 + 2 * W + w];
    if (!any && !leafTile) {
      // Above its group's top: the group, up to the region's, in one step;
      // above its column's, the column.
      const int g[2] = {tile[0] / kFieldGroup, tile[2] / kFieldGroup};
      const int groupTop = f.groupTops[static_cast<size_t>(g[1] * f.groupsX() + g[0])];
      const int top = f.tops[static_cast<size_t>(tile[2] * f.region.size[0] + tile[0])];
      int lo[3] = {tile[0] * F, tile[1] * F, tile[2] * F};
      int hi[3] = {lo[0] + F - 1, lo[1] + F - 1, lo[2] + F - 1};
      if (tile[1] > groupTop) {
        lo[0] = g[0] * kFieldGroup * F, lo[1] = (groupTop + 1) * F, lo[2] = g[1] * kFieldGroup * F;
        hi[0] = std::min(lo[0] + kFieldGroup * F, D[0]) - 1, hi[1] = D[1] - 1;
        hi[2] = std::min(lo[2] + kFieldGroup * F, D[2]) - 1;
      } else if (tile[1] > top) {
        lo[1] = (top + 1) * F, hi[1] = D[1] - 1;
      }
      leaveBox(o, d, inv, lo, hi, t, v, axis);
      continue;
    }
    const int in[3] = {v[0] - tile[0] * F, v[1] - tile[1] * F, v[2] - tile[2] * F};
    const int gc[3] = {in[0] / gs, in[1] / gs, in[2] / gs};
    const bool leafy = leafTile && bit(entry + 1 + 2 * W, cellAt(gc[0], gc[1], gc[2]));
    const double t0 = t;
    double jump = 0;  // the band's room ahead: sphere traced past it
    const int bc[3] = {in[0] / b, in[1] / b, in[2] / b};
    const int bi = bc[0] + n * (bc[1] + n * bc[2]);
    const bool full = bit(entry + 1 + W, bi);
    bool hit = full;
    const bool band = reading && bit(entry + DM, bi);
    if (!full) {
      if (!bit(entry + 1, bi) && !band) {
        // The brick, and in a tile with leaves the Grid cell too: alike all through.
        int lo[3] = {tile[0] * F + bc[0] * b, tile[1] * F + bc[1] * b, tile[2] * F + bc[2] * b};
        int hi[3] = {lo[0] + b - 1, lo[1] + b - 1, lo[2] + b - 1};
        if (leafTile) {
          for (int a = 0; a < 3; ++a) {
            lo[a] = std::max(lo[a], tile[a] * F + gc[a] * gs);
            hi[a] = std::min(hi[a], tile[a] * F + gc[a] * gs + gs - 1);
          }
        }
        leaveBox(o, d, inv, lo, hi, t, v, axis);
        if (leafy && (h.pass *= std::exp(-k * (t - t0))) < kPassGone) return h;
        continue;
      }
      const int vb = in[0] % b + b * (in[1] % b + b * (in[2] % b));
      if (bit(entry + 1, bi)) {
        uint32_t index = entry[0];
        for (int w = 0; w < bi >> 5; ++w) index += std::popcount(entry[1 + w]);
        index += std::popcount(entry[1 + (bi >> 5)] & ((1u << (bi & 31)) - 1));
        hit = bit(&f.bricks[static_cast<size_t>(index) * kBrickWords], vb);
      }
      if (band && !hit && t >= 1) {
        // The cone: how much room there is beside the ray here, over its width.
        uint32_t index = entry[DM - 1];
        for (int w = 0; w < bi >> 5; ++w) index += std::popcount(entry[DM + w]);
        index += std::popcount(entry[DM + (bi >> 5)] & ((1u << (bi & 31)) - 1));
        const uint32_t word = f.dists[static_cast<size_t>(index) * kDistWords + static_cast<size_t>(vb >> 3)];
        const double dist = static_cast<double>((word >> ((vb & 7) * 4)) & 15u);
        const double cv = std::max(dist - 0.5, 0.0) / std::min(coneR * t, capR);
        if (cv < h.vis) h.vis = cv, h.visT = t;
        // Nothing solid within dist - 2.5 of anywhere in this voxel (the
        // distance is centre to centre, rounded): jump that far, as WebBXB's
        // sphere trace did. Not through leaves (the distances don't see them).
        if (dist >= 4 && !leafTile) jump = dist - 2.5;
        if (h.vis <= 0) {
          h.hit = true, h.t = t, h.voxel = v, h.axis = axis;
          return h;
        }
      }
    }
    if (hit) {
      h.hit = true;
      h.t = t;
      h.voxel = v;
      h.axis = axis;
      h.vis = 0;
      h.visT = t;
      return h;
    }
    if (jump > 0) {
      t += jump;
      for (int a = 0; a < 3; ++a) v[a] = static_cast<int>(std::floor(o[a] + d[a] * t));
      axis = -1;
    } else {
      const int lo[3] = {v[0], v[1], v[2]};
      leaveBox(o, d, inv, lo, lo, t, v, axis);
    }
    if (leafy && (h.pass *= std::exp(-k * (t - t0))) < kPassGone) return h;
  }
  return h;
}

FieldHit marchFieldPlain(const Field& f, const Vec3& origin, const Vec3& dir, double maxT, int maxSteps) {
  const double o[3] = {origin.x, origin.y, origin.z}, d[3] = {dir.x, dir.y, dir.z};
  const double inv[3] = {d[0] ? 1 / d[0] : 0, d[1] ? 1 / d[1] : 0, d[2] ? 1 / d[2] : 0};
  const auto D = f.dims();
  FieldHit h;
  MarchStart s = marchStart(D, o, d, maxT);
  if (!s.ok) return h;
  const double k = leafExtinction() * f.layout.voxelMetres();
  double t = s.t;
  std::array<int, 3> v = s.v;
  int axis = s.axis;
  for (; h.steps < maxSteps; ++h.steps) {
    if (t > maxT || v[0] < 0 || v[1] < 0 || v[2] < 0 || v[0] >= D[0] || v[1] >= D[1] || v[2] >= D[2]) return h;
    const bool leafy = f.leafy(v[0], v[1], v[2]);
    const double t0 = t;
    if (f.solid(v[0], v[1], v[2])) {
      h.hit = true;
      h.t = t;
      h.voxel = v;
      h.axis = axis;
      return h;
    }
    const int lo[3] = {v[0], v[1], v[2]};
    leaveBox(o, d, inv, lo, lo, t, v, axis);
    if (leafy && (h.pass *= std::exp(-k * (t - t0))) < kPassGone) return h;
  }
  return h;
}

Field buildField(const World& world, const std::vector<ModelBox>& models, const BoxRegion& region) {
  const auto t0 = std::chrono::steady_clock::now();
  Field f;
  f.layout = fieldLayout();
  f.region = region;
  f.tiles.assign(static_cast<size_t>(region.blocks()) * f.layout.stride(), 0u);
  for (size_t t = 0; t < f.tiles.size(); t += f.layout.stride()) {
    f.tiles[t] = kNoBricks;
    f.tiles[t + f.layout.distFirstAt()] = kNoBricks;
  }
  const auto cubes = cubesByTile(region, models, nullptr);
  TileBuilder tb(f);
  std::vector<VoxBox> boxes;
  std::unordered_set<int64_t> done;
  const BoxRegion& r = region;
  world.blocks().forEachBlockIn(r.lo[0], r.lo[0] + r.size[0] - 1, r.lo[2], r.lo[2] + r.size[2] - 1,
                                [&](int x, int y, int z, const Block&) {
                                  if (!inside(r, x, y, z)) return;
                                  const int64_t k = tileKey(x, y, z);
                                  const auto it = cubes.find(k);
                                  buildTile(tb, f, world, x, y, z, it == cubes.end() ? nullptr : &it->second, boxes);
                                  if (it != cubes.end()) done.insert(k);
                                });
  // Tiles with cubes and no block.
  for (const auto& [k, list] : cubes) {
    if (done.contains(k)) continue;
    const auto [x, y, z] = tileOfKey(k);
    buildTile(tb, f, world, x, y, z, &list, boxes);
  }
  f.buildBand({0, 0, 0}, {region.size[0] - 1, region.size[1] - 1, region.size[2] - 1});
  f.tops.assign(static_cast<size_t>(region.size[0] * region.size[2]), -1);
  for (int z = 0; z < region.size[2]; ++z) {
    for (int x = 0; x < region.size[0]; ++x) f.findTop(x, z);
  }
  f.groupTops.assign(static_cast<size_t>(f.groupsX() * f.groupsZ()), -1);
  for (int z = 0; z < f.groupsZ(); ++z) {
    for (int x = 0; x < f.groupsX(); ++x) f.findGroupTop(x, z);
  }
  f.ms = msSince(t0);
  return f;
}

Field buildField(const World& world, const std::vector<ModelBox>& models, const std::array<int, 2>* centre) {
  return buildField(world, models, boxLightRegion(world, fieldLayout().voxels, centre));
}

bool updateField(Field& f, const World& world, const std::vector<ModelBox>& models,
                 std::span<const std::array<int, 3>> tiles) {
  const auto t0 = std::chrono::steady_clock::now();
  const BoxRegion& r = f.region;
  std::unordered_set<int64_t> wanted;
  std::vector<std::array<int, 3>> build;
  for (const auto& t : tiles) {
    // The region's rim is its margin of air: a tile there (or past it) grows
    // the region. A window's cut sides have no margin: past one is outside it.
    bool skip = false;
    for (int a = 0; a < 3; ++a) {
      const int lo = r.lo[a], hi = r.lo[a] + r.size[a] - 1;
      const bool cutLo = a != 1 && r.clipped && lo > r.spanLo[a];
      const bool cutHi = a != 1 && r.clipped && hi < r.spanHi[a];
      if ((t[a] < lo && cutLo) || (t[a] > hi && cutHi)) skip = true;
      else if ((t[a] <= lo && !cutLo) || (t[a] >= hi && !cutHi)) return false;
    }
    if (skip || !wanted.insert(tileKey(t[0], t[1], t[2])).second) continue;
    build.push_back(t);
  }
  const auto cubes = cubesByTile(r, models, &wanted);
  TileBuilder tb(f);
  std::vector<VoxBox> boxes;
  for (const auto& t : build) {
    const auto it = cubes.find(tileKey(t[0], t[1], t[2]));
    buildTile(tb, f, world, t[0], t[1], t[2], it == cubes.end() ? nullptr : &it->second, boxes);
  }
  // The band round them (a tile reaches a band past its side), and the tops of the columns it touched.
  if (!build.empty()) {
    std::array<int, 3> lo{INT_MAX, INT_MAX, INT_MAX}, hi{INT_MIN, INT_MIN, INT_MIN};
    const int reach = (kFieldBand + f.layout.voxels - 1) / f.layout.voxels;
    for (const auto& t : build) {
      for (int a = 0; a < 3; ++a) {
        lo[a] = std::min(lo[a], std::max(t[a] - r.lo[a] - reach, 0));
        hi[a] = std::max(hi[a], std::min(t[a] - r.lo[a] + reach, r.size[a] - 1));
      }
    }
    f.buildBand(lo, hi);
    for (int z = lo[2]; z <= hi[2]; ++z) {
      for (int x = lo[0]; x <= hi[0]; ++x) f.findTop(x, z);
    }
    for (int z = lo[2] / kFieldGroup; z <= hi[2] / kFieldGroup; ++z) {
      for (int x = lo[0] / kFieldGroup; x <= hi[0] / kFieldGroup; ++x) f.findGroupTop(x, z);
    }
  }
  f.ms = msSince(t0);
  return true;
}

std::vector<std::array<int, 3>> modelTilesChanged(const std::vector<ModelBox>& before,
                                                  const std::vector<ModelBox>& after) {
  auto key = [](const ModelBox& m) { return std::tuple(m.min, m.max); };
  auto solids = [&](const std::vector<ModelBox>& list) {
    std::vector<std::tuple<std::array<int, 3>, std::array<int, 3>>> out;
    for (const ModelBox& m : list) out.push_back(key(m));
    std::sort(out.begin(), out.end());
    return out;
  };
  const auto a = solids(before), b = solids(after);
  std::vector<std::tuple<std::array<int, 3>, std::array<int, 3>>> diff;
  std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(diff));
  std::unordered_set<int64_t> seen;
  std::vector<std::array<int, 3>> out;
  for (const auto& [mn, mx] : diff) {
    ModelBox m;
    m.min = mn, m.max = mx;
    const auto t = cubeTiles(m);
    for (int z = t[4]; z <= t[5]; ++z) {
      for (int y = t[2]; y <= t[3]; ++y) {
        for (int x = t[0]; x <= t[1]; ++x) {
          if (seen.insert(tileKey(x, y, z)).second) out.push_back({x, y, z});
        }
      }
    }
  }
  return out;
}

std::string fieldSummary(const Field& f) {
  const FieldLayout& L = f.layout;
  const double mb =
      static_cast<double>((f.tiles.size() + f.bricks.size() + f.dists.size()) * sizeof(uint32_t)) / (1024.0 * 1024.0);
  return std::format(
      "field: {} x {} x {} tiles from ({}, {}, {}) ({} voxels a tile, {} x {} bricks of {}), {} used, {} bricks "
      "stored, {} full, {} left by edits, {} in the distance band; {:.2f} MB; last built in {:.1f} ms",
      f.region.size[0], f.region.size[1], f.region.size[2], f.region.lo[0], f.region.lo[1], f.region.lo[2], L.voxels,
      L.bricks, L.bricks, L.brick, f.usedTiles(), f.storedBricks(), f.fullBricks(), f.leaked, f.bandBricks(), mb, f.ms);
}

}  // namespace bxbe
