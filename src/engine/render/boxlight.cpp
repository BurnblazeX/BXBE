#include "engine/render/boxlight.h"

#include <algorithm>
#include <bit>
#include <unordered_map>
#include <chrono>
#include <iterator>
#include <unordered_set>
#include <cmath>
#include <limits>
#include <numbers>

#include "engine/render/textures.h"
#include "engine/world/ground.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

int jsRound(double v) { return static_cast<int>(std::floor(v + 0.5)); }

void setBit(uint32_t* words, int bit) { words[bit >> 5] |= 1u << (bit & 31); }
bool getBit(const uint32_t* words, int bit) { return (words[bit >> 5] >> (bit & 31)) & 1; }

double srgbToLinear(uint8_t c) {
  const double v = c / 255.0;
  return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
}

uint32_t packTint(const Vec3& t) {
  const auto q = [](double v) { return static_cast<uint32_t>(std::clamp(jsRound(v * 255), 0, 255)); };
  return q(t.x) | (q(t.y) << 8) | (q(t.z) << 16) | kGlassFlag;
}
Vec3 unpackTint(uint32_t v) { return {(v & 255) / 255.0, ((v >> 8) & 255) / 255.0, ((v >> 16) & 255) / 255.0}; }

Vec3 times(const Vec3& a, const Vec3& b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }

// Whether a glass block's face is crossed along x (WebBXB crossedAlongX): a
// pane facing east or west, or a whole block in a wall that runs along z.
bool crossedAlongX(const World& world, const Block& block, int x, int y, int z) {
  for (const Part& p : block.view()) {
    if (p.shape == Shape::Pane) return p.facing == Facing::E || p.facing == Facing::W || p.facing == Facing::None;
  }
  const auto has = [&](int dx, int dz) { return world.block(x + dx, y, z + dz) != nullptr; };
  return !(has(1, 0) || has(-1, 0)) && (has(0, 1) || has(0, -1));
}

}  // namespace

double BoxRegion::cellMetres() const { return kBlockMetres / n; }

Vec3 glassTexelTint(const uint8_t* t) {
  if (t[3] >= kSolidAlpha) return {0, 0, 0};
  const double a = t[3] / 255.0;
  const auto lerp = [&](uint8_t c) { return 1 + (srgbToLinear(c) - 1) * a; };
  return {lerp(t[0]), lerp(t[1]), lerp(t[2])};
}

Vec3 glassCellTint(const uint8_t* rgba, int n, int i, int j, int k, bool alongX) {
  const int col = alongX ? k : i, row = n - 1 - j;
  const int x0 = col * kTextureTexels / n, x1 = ((col + 1) * kTextureTexels + n - 1) / n;
  const int y0 = row * kTextureTexels / n, y1 = ((row + 1) * kTextureTexels + n - 1) / n;
  Vec3 sum{};
  int count = 0;
  for (int y = y0; y < y1; ++y) {
    for (int x = x0; x < x1; ++x, ++count) {
      sum += glassTexelTint(rgba + (static_cast<size_t>(y) * kTextureTexels + x) * 4);
    }
  }
  return count ? sum * (1.0 / count) : Vec3{1, 1, 1};
}

Vec3 boxTint(const BoxRegion& region, const BoxMasks& masks, int x, int y, int z) {
  const int n = region.n, bx = x / n, by = y / n, bz = z / n;
  const uint32_t at = masks.glassAt.empty() ? 0 : masks.glassAt[region.block(bx, by, bz)];
  if (!at) return {1, 1, 1};
  const uint32_t v = masks.tints[at + cellBit(n, x - bx * n, y - by * n, z - bz * n)];
  return v & kGlassFlag ? unpackTint(v) : Vec3{1, 1, 1};
}

Vec3 skyDir(int k) {
  if (k == 0) return {0, 1, 0};
  const bool high = k <= 6;
  const double e = (high ? 60 : 30) * std::numbers::pi / 180;
  const double a = ((high ? k - 1 : k - 7) * 60 + (high ? 0 : 30)) * std::numbers::pi / 180;
  return {std::cos(e) * std::cos(a), std::sin(e), std::cos(e) * std::sin(a)};
}

namespace {

// The window's lo along an axis: centred on c (or the span's middle), kept in the span.
int windowLo(int a, int b, int count, const int* c) {
  const int lo = c ? *c - (count - 1) / 2 : jsRound((a + b) / 2.0 - (count - 1) / 2.0);
  return c ? std::clamp(lo, a, b - count + 1) : lo;
}

void finishRegion(BoxRegion& r) {
  for (int a = 0; a < 3; ++a) {
    r.box0[a] = r.n * r.lo[a] - r.n / 2;
    r.dims[a] = r.size[a] * r.n;
  }
  r.clipped = r.size[0] < r.spanHi[0] - r.spanLo[0] + 1 || r.size[2] < r.spanHi[2] - r.spanLo[2] + 1;
}

}  // namespace

BoxRegion boxRegionAt(const BoxRegion& region, const std::array<int, 2>& centre) {
  BoxRegion r = region;
  r.lo[0] = windowLo(r.spanLo[0], r.spanHi[0], r.size[0], &centre[0]);
  r.lo[2] = windowLo(r.spanLo[2], r.spanHi[2], r.size[2], &centre[1]);
  finishRegion(r);
  return r;
}

std::optional<std::array<int, 2>> boxRegionMove(const BoxRegion& region, double focusX, double focusZ) {
  if (!region.clipped) return std::nullopt;
  const double f[2] = {focusX, focusZ};
  bool move = false;
  for (int k = 0; k < 2; ++k) {
    const int a = k * 2;
    const int lo = region.lo[a], hi = region.lo[a] + region.size[a] - 1;
    if ((f[k] - lo < kBoxLightEdge && lo > region.spanLo[a]) || (hi - f[k] < kBoxLightEdge && hi < region.spanHi[a])) move = true;
  }
  if (!move) return std::nullopt;
  const std::array<int, 2> centre{jsRound(focusX), jsRound(focusZ)};
  const BoxRegion next = boxRegionAt(region, centre);
  if (next.lo == region.lo) return std::nullopt;  // against the span's sides already
  return centre;
}

BoxRegion boxLightRegion(const World& world, int n, const std::array<int, 2>* centre) {
  int x0 = std::numeric_limits<int>::max(), z0 = x0, y0 = x0;
  int x1 = std::numeric_limits<int>::min(), z1 = x1, y1 = x1;
  world.blocks().forEachBlock([&](int x, int y, int z, const Block&) {
    x0 = std::min(x0, x), x1 = std::max(x1, x);
    y0 = std::min(y0, y), y1 = std::max(y1, y);
    z0 = std::min(z0, z), z1 = std::max(z1, z);
  });
  if (x0 > x1) x0 = z0 = x1 = z1 = 0;
  if (y0 > y1) y0 = y1 = 0;
  const int ly = std::max(kYMin, y0 - 1), hy = std::min(kYMax + 1, y1 + 1);
  // Wider than the most: a window, round the centre given, else the world's middle.
  BoxRegion r;
  r.n = n;
  r.spanLo = {x0 - 1, ly, z0 - 1};
  r.spanHi = {x1 + 1, hy, z1 + 1};
  for (int a : {0, 2}) {
    r.size[a] = std::min(r.spanHi[a] - r.spanLo[a] + 1, kBoxLightMaxBlocks);
    r.lo[a] = windowLo(r.spanLo[a], r.spanHi[a], r.size[a], centre ? &(*centre)[a / 2] : nullptr);
  }
  r.lo[1] = ly;
  r.size[1] = hy - ly + 1;
  finishRegion(r);
  return r;
}

namespace {

// One block's cells into the masks: the block at world x, y, z, inside the region.
void maskBlock(const BoxRegion& region, const World& world, const TerrainArt* art, BoxMasks& m, int x, int y, int z,
               const Block& block) {
  const int n = region.n, w = region.words();
  // Cell centres sit at (2i + 1 - n) / 2n of a block from the block's.
  double at[16];
  for (int i = 0; i < n; ++i) at[i] = static_cast<double>(2 * i + 1 - n) / (2 * n);
  {
    {
        const int l[3] = {x - region.lo[0], y - region.lo[1], z - region.lo[2]};
        uint32_t* solid = &m.solid[static_cast<size_t>(region.block(l[0], l[1], l[2])) * w];
        uint32_t* glass = &m.glass[static_cast<size_t>(region.block(l[0], l[1], l[2])) * w];
        // Most blocks are whole and opaque: every cell solid.
        const bool whole = block.count == 1 && block.first().shape == Shape::Full;
        if (whole && !isGlassMaterial(block.first().material) && !isTranslucentMaterial(block.first().material) &&
            !isLeavesMaterial(block.first().material)) {
          for (int b = 0; b < n * n * n; ++b) setBit(solid, b);
          return;
        }
        // A slope's cell is tested at its top: solid only under the plane throughout.
        bool slope = false;
        for (const Part& p : block.view()) slope = slope || isSlope(p);
        const double lift = slope ? region.cellMetres() / 2 - 1e-4 : 0;
        const int blockAt = region.block(l[0], l[1], l[2]);
        bool alongX = false, alongKnown = false;
        for (int k = 0; k < n; ++k) {
          for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
              const double wx = (x + at[i]) * kBlockMetres;
              const double wy = (y + at[j]) * kBlockMetres;
              const double wz = (z + at[k]) * kBlockMetres;
              if (!isSolidAt(world, wx, wy + lift, wz)) continue;
              const Part* part = partAt(world, wx, wy, wz);
              const MaterialId id = part ? part->material : block.first().material;
              if (isLeavesMaterial(id)) {  // a leaf cell, as a tree's: the whole cell, letting kLeafPass through
                setBit(glass, cellBit(n, i, j, k));
                m.glassCells = true;
                if (!m.glassAt[blockAt]) {
                  m.glassAt[blockAt] = static_cast<uint32_t>(m.tints.size());
                  m.tints.resize(m.tints.size() + n * n * n, 0);
                }
                m.tints[m.glassAt[blockAt] + cellBit(n, i, j, k)] =
                    packModelCell(Vec3{kLeafPass, kLeafPass, kLeafPass}, {0, 0, 0}, {4, 4, 4});
                continue;
              }
              const bool passes = isGlassMaterial(id) || isTranslucentMaterial(id);
              setBit(passes ? glass : solid, cellBit(n, i, j, k));
              if (!passes) continue;
              m.glassCells = true;
              if (!m.glassAt[blockAt]) {
                m.glassAt[blockAt] = static_cast<uint32_t>(m.tints.size());
                m.tints.resize(m.tints.size() + n * n * n, 0);
              }
              if (!alongKnown) alongX = crossedAlongX(world, block, x, y, z), alongKnown = true;
              // Glass with no art (layer 0, white or the missing texture) lets the sun through untinted.
              const uint16_t layer = art ? art->layerFor(id, 0) : 0;
              const Vec3 tint = layer ? glassCellTint(&art->rgba[static_cast<size_t>(layer) * kTextureTexels *
                                                                 kTextureTexels * 4],
                                                      n, i, j, k, alongX)
                                      : Vec3{1, 1, 1};
              m.tints[m.glassAt[blockAt] + cellBit(n, i, j, k)] = packTint(tint);
            }
          }
        }
        // A slope's open cells are all surface cells: the gap between its
        // plane and the staircase under it can be a cell with nothing solid
        // beside it.
        if (slope) {
          for (int b = 0; b < n * n * n; ++b) {
            if (getBit(solid, b)) continue;
            m.touch.push_back(packCell(l[0] * n + b % n, l[1] * n + (b / n) % n, l[2] * n + b / (n * n)));
          }
        }
    }
  }
}

}  // namespace

BoxMasks buildBoxMasks(const BoxRegion& region, const World& world, const TerrainArt* art) {
  const int nx = region.size[0], ny = region.size[1], w = region.words();
  BoxMasks m;
  m.solid.assign(static_cast<size_t>(region.blocks()) * w, 0);
  m.glass.assign(m.solid.size(), 0);
  m.glassAt.assign(region.blocks(), 0);
  m.tints.assign(1, 0);
  world.blocks().forEachBlockIn(region.lo[0], region.lo[0] + nx - 1, region.lo[2], region.lo[2] + region.size[2] - 1,
                                [&](int x, int y, int z, const Block&) {
                                  const int ly = y - region.lo[1];
                                  if (ly < 0 || ly >= ny) return;
                                  // Smoke left out: the smoke's own shadows are the clouds'.
                                  if (const Block* solid = world.block(x, y, z)) maskBlock(region, world, art, m, x, y, z, *solid);
                                });
  return m;
}

int boxKind(const BoxRegion& region, const BoxMasks& masks, int x, int y, int z) {
  const auto& d = region.dims;
  if (x < 0 || y < 0 || z < 0 || x >= d[0] || y >= d[1] || z >= d[2]) return 0;
  const int n = region.n, bx = x / n, by = y / n, bz = z / n;
  const size_t at = static_cast<size_t>(region.block(bx, by, bz)) * region.words();
  const int bit = cellBit(n, x - bx * n, y - by * n, z - bz * n);
  if (getBit(&masks.solid[at], bit)) return 1;
  if (!getBit(&masks.glass[at], bit)) return 0;
  const uint32_t g = masks.glassAt[region.block(bx, by, bz)];
  return g && (masks.tints[g + bit] & kModelFlag) ? 3 : 2;
}

uint32_t packModelCell(const Vec3& pass, const std::array<int, 3>& lo, const std::array<int, 3>& hi) {
  const auto q = [](double v) { return static_cast<uint32_t>(std::clamp(jsRound(v * 63), 0, 63)); };
  uint32_t v = q(pass.x) | (q(pass.y) << 6) | (q(pass.z) << 12) | kModelFlag;
  for (int a = 0; a < 3; ++a) {
    v |= static_cast<uint32_t>(std::clamp(lo[a], 0, 3)) << (18 + 2 * a);
    v |= static_cast<uint32_t>(std::clamp(hi[a] - 1, 0, 3)) << (26 + 2 * a);
  }
  return v;
}

double boxModelPass(const BoxRegion& region, const BoxMasks& masks, int x, int y, int z, const Vec3& dir,
                    const Vec3* in, const Vec3* out) {
  const int n = region.n, bx = x / n, by = y / n, bz = z / n;
  const uint32_t v = masks.tints[masks.glassAt[region.block(bx, by, bz)] + cellBit(n, x - bx * n, y - by * n, z - bz * n)];
  if (in && out) {
    // The way through against the cubes' box (the slab test on the segment).
    double t0 = 0, t1 = 1;
    const double a[3] = {in->x, in->y, in->z}, b[3] = {out->x, out->y, out->z};
    for (int k = 0; k < 3 && t0 <= t1; ++k) {
      const double lo = ((v >> (18 + 2 * k)) & 3) / 4.0, hi = (((v >> (26 + 2 * k)) & 3) + 1) / 4.0;
      const double d = b[k] - a[k];
      if (std::abs(d) < 1e-9) {
        if (a[k] <= lo || a[k] >= hi) return 1;
        continue;
      }
      double e0 = (lo - a[k]) / d, e1 = (hi - a[k]) / d;
      if (e0 > e1) std::swap(e0, e1);
      t0 = std::max(t0, e0), t1 = std::min(t1, e1);
    }
    if (t0 >= t1) return 1;  // past the cubes
  }
  const Vec3 t{(v & 63) / 63.0, ((v >> 6) & 63) / 63.0, ((v >> 12) & 63) / 63.0};
  const double ax = std::abs(dir.x), ay = std::abs(dir.y), az = std::abs(dir.z);
  return (ax * t.x + ay * t.y + az * t.z) / std::max(ax + ay + az, 1e-9);
}

void addModelCells(const BoxRegion& region, BoxMasks& masks, const std::vector<ModelBox>& models,
                   const std::function<bool(int, int, int)>& only) {
  const int n = region.n, per = kModelUnits / n, w = region.words();
  // Global cell g spans texels g per + off .. (block b's first cell starts at 24 b - 12).
  const int off = (n / 2) * per - kModelUnits / 2;
  const auto floorDiv = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  // Per cell, its face covered seen down each axis: a bit a texel (per x per <= 64).
  // And the box the cubes take in it, in texels.
  struct Cover {
    uint64_t along[3] = {0, 0, 0};
    bool full = false;
    double medium = 1;  // what leaves in it let through
    std::array<int, 3> lo{64, 64, 64}, hi{0, 0, 0};
  };
  std::unordered_map<uint32_t, Cover> cover;
  for (const ModelBox& m : models) {
    if (m.min[0] >= m.max[0] || m.min[1] >= m.max[1] || m.min[2] >= m.max[2]) continue;  // a plane
    std::array<int, 3> lo{}, hi{};
    for (int a = 0; a < 3; ++a) {
      lo[a] = std::max(floorDiv(m.min[a] - off, per) - region.box0[a], 0);
      hi[a] = std::min(floorDiv(m.max[a] - 1 - off, per) - region.box0[a], region.dims[a] - 1);
    }
    for (int z = lo[2]; z <= hi[2]; ++z) {
      for (int y = lo[1]; y <= hi[1]; ++y) {
        for (int x = lo[0]; x <= hi[0]; ++x) {
          const int c[3] = {x, y, z};
          int a0[3], a1[3];  // the cube in the cell, texels 0..per
          for (int a = 0; a < 3; ++a) {
            const int base = (c[a] + region.box0[a]) * per + off;
            a0[a] = std::max(m.min[a] - base, 0);
            a1[a] = std::min(m.max[a] - base, per);
          }
          Cover& cv = cover[packCell(x, y, z)];
          if (m.medium > 0) {  // leaves: the whole cell, letting some through
            cv.medium = std::min(cv.medium, m.medium);
            cv.lo = {0, 0, 0};
            cv.hi = {per, per, per};
            continue;
          }
          cv.full = cv.full || (a0[0] == 0 && a0[1] == 0 && a0[2] == 0 && a1[0] == per && a1[1] == per && a1[2] == per);
          for (int a = 0; a < 3; ++a) cv.lo[a] = std::min(cv.lo[a], a0[a]), cv.hi[a] = std::max(cv.hi[a], a1[a]);
          for (int a = 0; a < 3; ++a) {
            const int u = (a + 1) % 3, v = (a + 2) % 3;
            for (int j = a0[v]; j < a1[v]; ++j) {
              for (int i = a0[u]; i < a1[u]; ++i) cv.along[a] |= uint64_t{1} << (i + per * j);
            }
          }
        }
      }
    }
  }
  const double area = per * per;
  for (const auto& [key, cv] : cover) {
    const auto [x, y, z] = unpackCell(key);
    if (boxKind(region, masks, x, y, z)) continue;  // solid or glass already
    const int bx = x / n, by = y / n, bz = z / n, blockAt = region.block(bx, by, bz);
    if (only && !only(bx, by, bz)) continue;
    const int bit = cellBit(n, x - bx * n, y - by * n, z - bz * n);
    if (cv.full) {
      setBit(&masks.solid[static_cast<size_t>(blockAt) * w], bit);
      continue;
    }
    setBit(&masks.glass[static_cast<size_t>(blockAt) * w], bit);
    if (!masks.glassAt[blockAt]) {
      masks.glassAt[blockAt] = static_cast<uint32_t>(masks.tints.size());
      masks.tints.resize(masks.tints.size() + n * n * n, 0);
    }
    const Vec3 pass = Vec3{1 - std::popcount(cv.along[0]) / area, 1 - std::popcount(cv.along[1]) / area,
                           1 - std::popcount(cv.along[2]) / area} * cv.medium;
    std::array<int, 3> lo{}, hi{};  // in quarters, out to whole ones
    for (int a = 0; a < 3; ++a) {
      lo[a] = std::clamp(cv.lo[a] * 4 / per, 0, 3);
      hi[a] = std::clamp((cv.hi[a] * 4 + per - 1) / per, lo[a] + 1, 4);
    }
    masks.tints[masks.glassAt[blockAt] + bit] = packModelCell(pass, lo, hi);
  }
}

BoxCells buildBoxCells(const BoxRegion& region, const BoxMasks& masks) {
  const int dx = region.dims[0], dy = region.dims[1], dz = region.dims[2], n = region.n, w = region.words();
  const int nx = region.size[0], ny = region.size[1], nz = region.size[2];
  // One byte a cell, with a cell of air all round, so the neighbour reads
  // need no bounds tests.
  const size_t px = dx + 2, py = dy + 2, plane = px * py;
  std::vector<uint8_t> occ(plane * (dz + 2), 0);
  BoxCells out;
  for (int bz = 0; bz < nz; ++bz) {
    for (int by = 0; by < ny; ++by) {
      for (int bx = 0; bx < nx; ++bx) {
        const size_t at = static_cast<size_t>(region.block(bx, by, bz)) * w;
        bool any = false;
        for (int i = 0; i < w; ++i) any = any || (masks.solid[at + i] | masks.glass[at + i]);
        if (!any) continue;
        for (int b = 0; b < n * n * n; ++b) {
          const uint8_t kind = getBit(&masks.solid[at], b) ? 1 : getBit(&masks.glass[at], b) ? 2 : 0;
          if (!kind) continue;
          const int y = by * n + (b / n) % n;
          occ[(bz * n + b / (n * n) + 1) * plane + (y + 1) * px + bx * n + b % n + 1] = kind;
          out.top = std::max(out.top, y + 1);
        }
      }
    }
  }
  // Touched cells: 3, open, but surface cells whatever is beside them.
  for (uint32_t v : masks.touch) {
    const auto [x, y, z] = unpackCell(v);
    uint8_t& o = occ[(z + 1) * plane + (y + 1) * px + x + 1];
    if (!o) o = 3;
  }
  for (int z = 0; z < dz; ++z) {
    for (int y = 0; y < dy; ++y) {
      size_t o = (z + 1) * plane + (y + 1) * px + 1;
      for (int x = 0; x < dx; ++x, ++o) {
        if (occ[o] == 1) continue;
        if (occ[o] == 3 || (occ[o + 1] | occ[o - 1] | occ[o + px] | occ[o - px] | occ[o + plane] | occ[o - plane])) {
          out.cells.push_back(packCell(x, y, z));
        }
      }
    }
  }
  return out;
}

BoxBricks buildBoxBricks(const BoxRegion& region, const BoxCells& cells) {
  BoxBricks b;
  b.of.assign(region.blocks(), kNoBrick);
  const int n = region.n;
  for (uint32_t v : cells.cells) {
    const auto [x, y, z] = unpackCell(v);
    b.of[region.block(x / n, y / n, z / n)] = 0;
  }
  for (uint32_t& k : b.of) {
    if (k != kNoBrick) k = b.count++;
  }
  return b;
}

Vec3 boxRay(const BoxRegion& region, const BoxMasks& masks, const std::array<int, 3>& c, const Vec3& dir,
            double maxT, int top) {
  int x = c[0], y = c[1], z = c[2];
  const double v[3] = {dir.x, dir.y, dir.z};
  int s[3];
  double td[3], tm[3];
  for (int a = 0; a < 3; ++a) {
    s[a] = v[a] > 0 ? 1 : v[a] < 0 ? -1 : 0;
    td[a] = std::abs(v[a]) > 1e-6 ? 1 / std::abs(v[a]) : 1e30;
    tm[a] = td[a] * 0.5;
  }
  const auto& d = region.dims;
  const int steps = d[0] + d[1] + d[2] + 3;
  // Starting in glass (a cell behind a pane): through it already.
  bool inGlass = boxKind(region, masks, x, y, z) == 2;
  Vec3 light = inGlass ? boxTint(region, masks, x, y, z) : Vec3{1, 1, 1};
  for (int i = 0; i < steps; ++i) {
    double t;
    if (tm[0] <= tm[1] && tm[0] <= tm[2]) {
      t = tm[0], x += s[0], tm[0] += td[0];
    } else if (tm[1] <= tm[2]) {
      t = tm[1], y += s[1], tm[1] += td[1];
    } else {
      t = tm[2], z += s[2], tm[2] += td[2];
    }
    if (t >= maxT || y >= top) break;
    if (x < 0 || y < 0 || z < 0 || x >= d[0] || y >= d[1] || z >= d[2]) break;
    const int kind = boxKind(region, masks, x, y, z);
    if (kind == 1) return {};
    if (kind == 3) {
      const double out = std::min({tm[0], tm[1], tm[2]});
      const Vec3 from{c[0] + dir.x * t - x + 0.5, c[1] + dir.y * t - y + 0.5, c[2] + dir.z * t - z + 0.5};
      const Vec3 to{c[0] + dir.x * out - x + 0.5, c[1] + dir.y * out - y + 0.5, c[2] + dir.z * out - z + 0.5};
      light = light * boxModelPass(region, masks, x, y, z, dir, &from, &to);
    }
    if (kind == 2 && !inGlass) light = times(light, boxTint(region, masks, x, y, z));
    inGlass = kind == 2;
  }
  return light;
}

std::vector<uint32_t> blockSolidBits(const BoxRegion& region, const BoxMasks& masks) {
  const int w = region.words();
  std::vector<uint32_t> bits((region.blocks() + 31) / 32, 0);
  for (int b = 0; b < region.blocks(); ++b) {
    for (int i = 0; i < w; ++i) {
      if (masks.solid[static_cast<size_t>(b) * w + i] | masks.glass[static_cast<size_t>(b) * w + i]) {
        bits[b >> 5] |= 1u << (b & 31);
        break;
      }
    }
  }
  return bits;
}

Vec3 boxRaySkipping(const BoxRegion& region, const BoxMasks& masks, const std::vector<uint32_t>& solidBlocks,
                    const std::array<int, 3>& c, const Vec3& dir, double maxT, int top) {
  const int n = region.n;
  int p[3] = {c[0], c[1], c[2]};
  const double v[3] = {dir.x, dir.y, dir.z};
  int s[3];
  double td[3], tm[3];
  for (int a = 0; a < 3; ++a) {
    s[a] = v[a] > 0 ? 1 : v[a] < 0 ? -1 : 0;
    td[a] = std::abs(v[a]) > 1e-6 ? 1 / std::abs(v[a]) : 1e30;
    tm[a] = td[a] * 0.5;
  }
  const auto& d = region.dims;
  const int steps = d[0] + d[1] + d[2] + 3;
  bool inGlass = boxKind(region, masks, p[0], p[1], p[2]) == 2;
  Vec3 light = inGlass ? boxTint(region, masks, p[0], p[1], p[2]) : Vec3{1, 1, 1};
  for (int i = 0; i < steps; ++i) {
    double t;
    const int b[3] = {p[0] / n, p[1] / n, p[2] / n};
    const int block = region.block(b[0], b[1], b[2]);
    if (!((solidBlocks[block >> 5] >> (block & 31)) & 1)) {
      // Empty: out through the face it leaves by first. A cell boundary
      // along a is crossed at tm0 + k td (tm0 = td / 2, from c's centre).
      int m = 0;
      double exit[3];
      for (int a = 0; a < 3; ++a) {
        const double face = s[a] > 0 ? b[a] * n + n - 0.5 : b[a] * n - 0.5;
        exit[a] = s[a] ? std::abs(face - c[a]) * td[a] : 1e30;
        if (exit[a] < exit[m]) m = a;
      }
      t = exit[m];
      for (int a = 0; a < 3; ++a) {
        if (!s[a]) continue;
        if (a == m) {
          p[a] = s[a] > 0 ? b[a] * n + n : b[a] * n - 1;
        } else {
          // The boundaries crossed before t: the ray is still in this block.
          const int k = t > td[a] * 0.5 ? static_cast<int>(std::ceil((t - td[a] * 0.5) / td[a])) : 0;
          p[a] = std::clamp(c[a] + s[a] * k, b[a] * n, b[a] * n + n - 1);
        }
        tm[a] = td[a] * 0.5 + std::abs(p[a] - c[a]) * td[a];
      }
    } else if (tm[0] <= tm[1] && tm[0] <= tm[2]) {
      t = tm[0], p[0] += s[0], tm[0] += td[0];
    } else if (tm[1] <= tm[2]) {
      t = tm[1], p[1] += s[1], tm[1] += td[1];
    } else {
      t = tm[2], p[2] += s[2], tm[2] += td[2];
    }
    if (t >= maxT || p[1] >= top) break;
    if (p[0] < 0 || p[1] < 0 || p[2] < 0 || p[0] >= d[0] || p[1] >= d[1] || p[2] >= d[2]) break;
    const int kind = boxKind(region, masks, p[0], p[1], p[2]);
    if (kind == 1) return {};
    if (kind == 3) {
      const double out = std::min({tm[0], tm[1], tm[2]});
      const Vec3 from{c[0] + dir.x * t - p[0] + 0.5, c[1] + dir.y * t - p[1] + 0.5, c[2] + dir.z * t - p[2] + 0.5};
      const Vec3 to{c[0] + dir.x * out - p[0] + 0.5, c[1] + dir.y * out - p[1] + 0.5, c[2] + dir.z * out - p[2] + 0.5};
      light = light * boxModelPass(region, masks, p[0], p[1], p[2], dir, &from, &to);
    }
    if (kind == 2 && !inGlass) light = times(light, boxTint(region, masks, p[0], p[1], p[2]));
    inGlass = kind == 2;
  }
  return light;
}

Vec3 boxSun(const BoxRegion& region, const BoxMasks& masks, int top, const std::array<int, 3>& c, const Vec3& sunDir) {
  if (sunDir.y <= 0) return {};
  return boxRay(region, masks, c, sunDir, std::numeric_limits<double>::infinity(), top);
}

BoxLamp boxLamp(const BoxRegion& region, const BoxMasks& masks, int top, const std::array<int, 3>& c,
                const std::vector<Light>& lights) {
  BoxLamp out;
  const double m = region.cellMetres();
  for (const Light& l : lights) {
    const Vec3 at{l.at.x / m - region.box0[0] - region.offset(), l.at.y / m - region.box0[1] - region.offset(),
                  l.at.z / m - region.box0[2] - region.offset()};
    const Vec3 d = at - Vec3{static_cast<double>(c[0]), static_cast<double>(c[1]), static_cast<double>(c[2])};
    const double k = l.drawnAt(d.length() * m);
    if (k <= 0) continue;
    const Vec3 t = boxRay(region, masks, c, d.normalized(), d.length(), top);
    if (t.x + t.y + t.z <= 0) continue;
    out.rgb = {std::max(out.rgb.x, l.colour.x * k * t.x), std::max(out.rgb.y, l.colour.y * k * t.y),
               std::max(out.rgb.z, l.colour.z * k * t.z)};
    out.level = std::max(out.level, k);
  }
  return out;
}

double boxSky(const BoxRegion& region, const BoxMasks& masks, int top, const std::array<int, 3>& c) {
  const double reach = kSkyReachMetres / region.cellMetres();
  double sum = 0;
  for (int k = 0; k < kSkyRays; ++k) {
    const Vec3 t = boxRay(region, masks, c, skyDir(k), reach, top);
    sum += (t.x + t.y + t.z) / 3;
  }
  return sum / kSkyRays;
}

namespace {

// The local cells round a model box, a cell out (those its faces read),
// into touch; only: if given, just those in the blocks it accepts.
void touchRound(const BoxRegion& r, const ModelBox& m, std::vector<uint32_t>& touch,
                const std::function<bool(int, int, int)>& only = {}) {
  const int per = kModelUnits / r.n;  // texels a cell
  const int off = (r.n / 2) * per - kModelUnits / 2;
  const auto cellOf = [&](int t) { t -= off; return t >= 0 ? t / per : -((-t + per - 1) / per); };
  std::array<int, 3> lo{}, hi{};
  for (int a = 0; a < 3; ++a) {
    lo[a] = std::max(cellOf(m.min[a]) - 1 - r.box0[a], 0);
    hi[a] = std::min(cellOf(std::max(m.max[a] - 1, m.min[a])) + 1 - r.box0[a], r.dims[a] - 1);
  }
  for (int z = lo[2]; z <= hi[2]; ++z) {
    for (int y = lo[1]; y <= hi[1]; ++y) {
      for (int x = lo[0]; x <= hi[0]; ++x) {
        if (!only || only(x / r.n, y / r.n, z / r.n)) touch.push_back(packCell(x, y, z));
      }
    }
  }
}

}  // namespace

bool updateBoxLight(BoxLightBuild& b, const World& world, const std::vector<std::array<int, 3>>& blocks,
                    const TerrainArt* art, const std::vector<ModelBox>* models) {
  const auto t0 = std::chrono::steady_clock::now();
  const BoxRegion& r = b.region;
  const int n = r.n, w = r.words();
  const auto key = [&](int x, int y, int z) { return static_cast<int64_t>(r.block(x, y, z)); };
  const auto unkey = [&](int64_t k) {
    return std::array<int, 3>{static_cast<int>(k % r.size[0]), static_cast<int>((k / r.size[0]) % r.size[1]),
                              static_cast<int>(k / (static_cast<int64_t>(r.size[0]) * r.size[1]))};
  };
  // The edited blocks, local. A block must stay inside the region's border
  // of air (on it or past it the region moves: the whole build); the floor
  // has no border at the world's bottom.
  // Flags a block, local block order: 1 edited, 2 near one (the blocks round it),
  // 4 next to a near one (whose touched cells a near cell can see).
  std::vector<uint8_t> flag(static_cast<size_t>(r.blocks()), 0);
  std::vector<int64_t> edited;
  for (const auto& c : blocks) {
    const int l[3] = {c[0] - r.lo[0], c[1] - r.lo[1], c[2] - r.lo[2]};
    const bool inside = l[0] >= 1 && l[2] >= 1 && l[0] < r.size[0] - 1 && l[2] < r.size[2] - 1 &&
                        l[1] < r.size[1] - 1 && (l[1] >= 1 || (l[1] == 0 && r.lo[1] == kYMin));
    if (!inside) {
      // A window on a wider world: a block off a clipped side isn't in it,
      // and one on a clipped edge is masked like any (that border isn't kept
      // clear); elsewhere the border must stay air.
      bool beside = false, masked = l[1] < r.size[1] - 1 && (l[1] >= 1 || (l[1] == 0 && r.lo[1] == kYMin));
      for (int a : {0, 2}) {
        const bool clipped = r.size[a] < r.spanHi[a] - r.spanLo[a] + 1;
        if (l[a] < 0 || l[a] >= r.size[a]) beside = beside || clipped, masked = false;
        if ((l[a] == 0 || l[a] == r.size[a] - 1) && !clipped) masked = false;
      }
      if (beside) continue;
      if (!masked) {
        if (world.block(c[0], c[1], c[2])) return false;
        continue;  // emptied outside the region: nothing there was in the masks
      }
    }
    const int64_t k = key(l[0], l[1], l[2]);
    if (!(flag[k] & 1)) flag[k] |= 1, edited.push_back(k);
  }
  if (edited.empty()) return true;
  const auto isEdited = [&](int x, int y, int z) { return (flag[key(x, y, z)] & 1) != 0; };
  const auto blockOfCell = [&](uint32_t v) {
    const auto [x, y, z] = unpackCell(v);
    return key(x / n, y / n, z / n);
  };
  // Masked again: cleared, then the parts, then the model cubes in them.
  std::erase_if(b.masks.touch, [&](uint32_t v) { return (flag[blockOfCell(v)] & 1) != 0; });
  for (const int64_t k : edited) {
    uint32_t* solid = &b.masks.solid[static_cast<size_t>(k) * w];
    uint32_t* glass = &b.masks.glass[static_cast<size_t>(k) * w];
    std::fill_n(solid, w, 0u);
    std::fill_n(glass, w, 0u);
    if (const uint32_t g = b.masks.glassAt[k]) std::fill_n(&b.masks.tints[g], n * n * n, 0u);
    const auto [x, y, z] = unkey(k);
    if (const Block* block = world.block(x + r.lo[0], y + r.lo[1], z + r.lo[2])) {
      maskBlock(r, world, art, b.masks, x + r.lo[0], y + r.lo[1], z + r.lo[2], *block);
    }
  }
  if (models) {
    addModelCells(r, b.masks, *models, isEdited);
    for (const ModelBox& m : *models) touchRound(r, m, b.masks.touch, isEdited);
  }
  for (const int64_t k : edited) {
    const int y = unkey(k)[1];
    for (int c = 0; c < n * n * n; ++c) {
      if (getBit(&b.masks.solid[static_cast<size_t>(k) * w], c) || getBit(&b.masks.glass[static_cast<size_t>(k) * w], c)) {
        b.cells.top = std::max(b.cells.top, y * n + (c / n) % n + 1);
      }
    }
  }
  // The surface cells again in the edited blocks and the blocks round them.
  std::vector<int64_t> near;
  const auto around = [&](int64_t k, int radius, uint8_t bit, std::vector<int64_t>* list) {
    const auto [x, y, z] = unkey(k);
    for (int dz = -radius; dz <= radius; ++dz) {
      for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
          const int bx = x + dx, by = y + dy, bz = z + dz;
          if (bx < 0 || by < 0 || bz < 0 || bx >= r.size[0] || by >= r.size[1] || bz >= r.size[2]) continue;
          const int64_t j = key(bx, by, bz);
          if (flag[j] & bit) continue;
          flag[j] |= bit;
          if (list) list->push_back(j);
        }
      }
    }
  };
  for (const int64_t k : edited) around(k, 1, 2, &near);
  for (const int64_t k : edited) around(k, 2, 4, nullptr);
  // As buildBoxCells: a cell is taken (solid, glass, or open but touched),
  // and a surface cell is one not solid that's touched open or beside a taken one.
  std::unordered_set<uint32_t> touched;
  for (uint32_t v : b.masks.touch) {
    if (flag[blockOfCell(v)] & 4) touched.insert(v);
  }
  const auto taken = [&](int x, int y, int z) {
    if (x < 0 || y < 0 || z < 0 || x >= r.dims[0] || y >= r.dims[1] || z >= r.dims[2]) return false;
    return boxKind(r, b.masks, x, y, z) != 0 || touched.contains(packCell(x, y, z));
  };
  std::vector<uint32_t> found;
  for (const int64_t k : near) {
    const auto [bx, by, bz] = unkey(k);
    for (int c = 0; c < n * n * n; ++c) {
      const int x = bx * n + c % n, y = by * n + (c / n) % n, z = bz * n + c / (n * n);
      const int kind = boxKind(r, b.masks, x, y, z);
      if (kind == 1) continue;
      const uint32_t v = packCell(x, y, z);
      if ((kind == 0 && touched.contains(v)) || taken(x + 1, y, z) || taken(x - 1, y, z) || taken(x, y + 1, z) ||
          taken(x, y - 1, z) || taken(x, y, z + 1) || taken(x, y, z - 1)) {
        found.push_back(v);
      }
    }
  }
  std::sort(found.begin(), found.end());
  // The list ascends z-major: only the near blocks' slab of it is redone.
  int zLo = r.size[2], zHi = -1;
  for (const int64_t k : near) zLo = std::min(zLo, unkey(k)[2]), zHi = std::max(zHi, unkey(k)[2]);
  std::vector<uint32_t>& cells = b.cells.cells;
  const auto from = std::lower_bound(cells.begin(), cells.end(), packCell(0, 0, zLo * n));
  const auto to = std::lower_bound(from, cells.end(), packCell(0, 0, (zHi + 1) * n));
  std::vector<uint32_t> slab;
  slab.reserve(static_cast<size_t>(to - from));
  std::copy_if(from, to, std::back_inserter(slab), [&](uint32_t v) { return (flag[blockOfCell(v)] & 2) == 0; });
  std::vector<uint32_t> merged;
  merged.reserve(cells.size() - static_cast<size_t>(to - from) + slab.size() + found.size());
  merged.insert(merged.end(), cells.begin(), from);
  std::merge(slab.begin(), slab.end(), found.begin(), found.end(), std::back_inserter(merged));
  merged.insert(merged.end(), to, cells.end());
  cells = std::move(merged);
  // The bricks: the near blocks' again, then all numbered in block order (as buildBoxBricks).
  for (const int64_t k : near) b.bricks.of[static_cast<size_t>(k)] = kNoBrick;
  for (uint32_t v : found) b.bricks.of[static_cast<size_t>(blockOfCell(v))] = 0;
  b.bricks.count = 0;
  for (uint32_t& k : b.bricks.of) {
    if (k != kNoBrick) k = b.bricks.count++;
  }
  b.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

BoxLightBuild buildBoxLight(const World& world, int n, const TerrainArt* art, const std::vector<ModelBox>* models) {
  const auto t0 = std::chrono::steady_clock::now();
  BoxLightBuild b = buildBoxLight(world, boxLightRegion(world, n), art, models);
  b.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return b;
}

BoxLightBuild buildBoxLight(const World& world, const BoxRegion& region, const TerrainArt* art,
                            const std::vector<ModelBox>* models) {
  const auto t0 = std::chrono::steady_clock::now();
  BoxLightBuild b;
  b.region = region;
  b.masks = buildBoxMasks(b.region, world, art);
  // The cells a model's faces read: those round each cube, a cell out.
  if (models) {
    addModelCells(b.region, b.masks, *models);
    for (const ModelBox& m : *models) touchRound(b.region, m, b.masks.touch);
  }
  b.cells = buildBoxCells(b.region, b.masks);
  b.bricks = buildBoxBricks(b.region, b.cells);
  b.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return b;
}

BoxCarry boxCarry(const BoxRegion& from, const BoxCells& fromCells, const BoxBricks& fromBricks, const BoxRegion& to,
                  const BoxCells& toCells, const BoxBricks& toBricks) {
  BoxCarry out;
  if (from.n != to.n) return out;
  // Both lists ascend by (z, y, x) local, and a shift keeps that order: one
  // merge in world cells (local + box0).
  const auto global = [](const BoxRegion& r, uint32_t v) {
    const auto c = unpackCell(v);
    return std::array<int, 3>{c[2] + r.box0[2], c[1] + r.box0[1], c[0] + r.box0[0]};  // z, y, x: the order
  };
  size_t i = 0, j = 0;
  const size_t ni = fromCells.cells.size(), nj = toCells.cells.size();
  while (i < ni && j < nj) {
    const auto a = global(from, fromCells.cells[i]), b = global(to, toCells.cells[j]);
    if (a < b) {
      ++i;
    } else if (b < a) {
      ++j;
    } else {
      auto& runs = out.runs;
      if (!runs.empty() && runs.back()[0] + runs.back()[2] == i && runs.back()[1] + runs.back()[2] == j) {
        ++runs.back()[2];
      } else {
        runs.push_back({static_cast<uint32_t>(i), static_cast<uint32_t>(j), 1});
      }
      ++out.cells;
      ++i, ++j;
    }
  }
  // The blocks both hold, with a brick in each.
  int lo[3], hi[3];
  for (int a = 0; a < 3; ++a) {
    lo[a] = std::max(from.lo[a], to.lo[a]);
    hi[a] = std::min(from.lo[a] + from.size[a], to.lo[a] + to.size[a]) - 1;
    if (lo[a] > hi[a]) return out;
  }
  for (int z = lo[2]; z <= hi[2]; ++z) {
    for (int y = lo[1]; y <= hi[1]; ++y) {
      for (int x = lo[0]; x <= hi[0]; ++x) {
        const uint32_t a = fromBricks.of[from.block(x - from.lo[0], y - from.lo[1], z - from.lo[2])];
        const uint32_t b = toBricks.of[to.block(x - to.lo[0], y - to.lo[1], z - to.lo[2])];
        if (a != kNoBrick && b != kNoBrick) out.bricks.push_back({a, b});
      }
    }
  }
  return out;
}

std::vector<uint32_t> boxZStarts(const BoxRegion& region, const BoxCells& cells) {
  std::vector<uint32_t> starts(static_cast<size_t>(region.dims[2]) + 1, static_cast<uint32_t>(cells.cells.size()));
  size_t at = 0;
  for (int z = 0; z <= region.dims[2]; ++z) {
    while (at < cells.cells.size() && static_cast<int>(cells.cells[at] >> 20) < z) ++at;
    starts[z] = static_cast<uint32_t>(at);
  }
  return starts;
}

bool cardShadowBox(const BoxRegion& region, const Vec3& feet, double feetRow, double framePixels, const Vec3& sunDir,
                   std::array<int, 3>& lo, std::array<int, 3>& hi) {
  const double flat = std::hypot(sunDir.x, sunDir.z);
  if (sunDir.y <= 0 || flat < 1e-3) return false;  // as cardShades: no sun, or overhead
  const Vec3 toward{sunDir.x / flat, 0, sunDir.z / flat};
  const Vec3 right{toward.z, 0, -toward.x};
  const double size = framePixels / kSpritePixelsPerMetre;
  const double bottom = feet.y - (framePixels - feetRow) / kSpritePixelsPerMetre, top = bottom + size;
  // Local cell c's centre is at (c + box0 + offset) x cell metres.
  const double cell = region.cellMetres();
  const double floorY = (-0.5 + region.box0[1] + region.offset()) * cell;
  double mn[3] = {1e30, 1e30, 1e30}, mx[3] = {-1e30, -1e30, -1e30};
  const auto take = [&](const Vec3& p) {
    const double v[3] = {p.x, p.y, p.z};
    for (int a = 0; a < 3; ++a) mn[a] = std::min(mn[a], v[a]), mx[a] = std::max(mx[a], v[a]);
  };
  // Each corner of the card, and where the sun's ray through it meets the
  // floor; a low sun's reach is cut at the region's width (no cells past it).
  const double reach = std::hypot(region.dims[0], region.dims[2]) * cell;
  for (const double u : {-0.5, 0.5}) {
    for (const double y : {bottom, top}) {
      const Vec3 q{feet.x + right.x * u * size, y, feet.z + right.z * u * size};
      take(q);
      const double t = std::max(0.0, std::min((y - floorY) / sunDir.y, reach / flat));
      take({q.x - sunDir.x * t, q.y - sunDir.y * t, q.z - sunDir.z * t});
    }
  }
  for (int a = 0; a < 3; ++a) {
    lo[a] = std::max(0, static_cast<int>(std::floor(mn[a] / cell - region.box0[a] - region.offset())) - 1);
    hi[a] = std::min(region.dims[a] - 1, static_cast<int>(std::ceil(mx[a] / cell - region.box0[a] - region.offset())) + 1);
    if (lo[a] > hi[a]) return false;
  }
  return true;
}

bool rigShadowBox(const BoxRegion& region, const Vec3& centre, double radius, const Vec3& sunDir, std::array<int, 3>& lo,
                  std::array<int, 3>& hi) {
  if (sunDir.y <= 0) return false;
  const double cell = region.cellMetres();
  const double floorY = (-0.5 + region.box0[1] + region.offset()) * cell;
  // Its top followed down the sun's ray to the floor; a low sun's reach is cut at the region's width.
  const double flat = std::hypot(sunDir.x, sunDir.z), reach = std::hypot(region.dims[0], region.dims[2]) * cell;
  double t = std::max(0.0, (centre.y + radius - floorY) / sunDir.y);
  if (flat > 0) t = std::min(t, reach / flat);
  const double from[3] = {centre.x, centre.y, centre.z};
  const double to[3] = {centre.x - sunDir.x * t, centre.y - sunDir.y * t, centre.z - sunDir.z * t};
  for (int a = 0; a < 3; ++a) {
    const double mn = std::min(from[a], to[a]) - radius, mx = std::max(from[a], to[a]) + radius;
    lo[a] = std::max(0, static_cast<int>(std::floor(mn / cell - region.box0[a] - region.offset())) - 1);
    hi[a] = std::min(region.dims[a] - 1, static_cast<int>(std::ceil(mx / cell - region.box0[a] - region.offset())) + 1);
    if (lo[a] > hi[a]) return false;
  }
  return true;
}

namespace {
// The cells whose centres a box in metres holds, a cell more all round, cut to the region.
bool cellsIn(const BoxRegion& region, const std::array<double, 3>& mn, const std::array<double, 3>& mx, std::array<int, 3>& lo,
             std::array<int, 3>& hi) {
  const double cell = region.cellMetres();
  for (int a = 0; a < 3; ++a) {
    lo[a] = std::max(0, static_cast<int>(std::floor(mn[a] / cell - region.box0[a] - region.offset())) - 1);
    hi[a] = std::min(region.dims[a] - 1, static_cast<int>(std::ceil(mx[a] / cell - region.box0[a] - region.offset())) + 1);
    if (lo[a] > hi[a]) return false;
  }
  return true;
}
}  // namespace

bool lampReachBox(const BoxRegion& region, const Vec3& light, double reach, std::array<int, 3>& lo, std::array<int, 3>& hi) {
  return cellsIn(region, {light.x - reach, light.y - reach, light.z - reach}, {light.x + reach, light.y + reach, light.z + reach},
                 lo, hi);
}

bool lampShadowBox(const BoxRegion& region, const Vec3& centre, double radius, const Vec3& light, double reach,
                   std::array<int, 3>& lo, std::array<int, 3>& hi) {
  const double d = centre.distanceTo(light);
  if (d - radius >= reach) return false;
  if (d <= radius * 1.05) return lampReachBox(region, light, reach, lo, hi);
  // The cone is the spheres touching its sides: from the caster's own to the
  // one that touches them at the reach.
  const double sine = radius / d, far = std::max(d, reach / std::sqrt(1 - sine * sine)), farRadius = far * sine;
  const double from[3] = {centre.x, centre.y, centre.z}, at[3] = {light.x, light.y, light.z};
  std::array<double, 3> mn{}, mx{};
  for (int a = 0; a < 3; ++a) {
    const double to = at[a] + (from[a] - at[a]) / d * far;
    mn[a] = std::max(std::min(from[a] - radius, to - farRadius), at[a] - reach);
    mx[a] = std::min(std::max(from[a] + radius, to + farRadius), at[a] + reach);
    if (mn[a] > mx[a]) return false;
  }
  return cellsIn(region, mn, mx, lo, hi);
}

std::vector<CellBox> mergeByRows(std::vector<CellBox> boxes) {
  std::sort(boxes.begin(), boxes.end(), [](const CellBox& a, const CellBox& b) { return a[0][2] < b[0][2]; });
  std::vector<CellBox> out;
  for (const CellBox& b : boxes) {
    if (out.empty() || b[0][2] > out.back()[1][2]) {
      out.push_back(b);
      continue;
    }
    for (int a = 0; a < 3; ++a) {
      out.back()[0][a] = std::min(out.back()[0][a], b[0][a]);
      out.back()[1][a] = std::max(out.back()[1][a], b[1][a]);
    }
  }
  return out;
}

}  // namespace bxbe
