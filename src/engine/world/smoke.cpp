#include "engine/world/smoke.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <format>
#include <queue>

#include "engine/world/grid.h"
#include "engine/world/ground.h"
#include "engine/world/materials.h"

namespace bxbe {
namespace {

constexpr int kB = kSmokeBox, kF = -kSmokeBoxFrom;
constexpr int kN = kB * kB * kB;
constexpr double kSpareShare = 0.25;
constexpr int kSpareMin = 256, kSpareMax = 8192;
// Seconds past a newcomer's growing in that a cube it covers stays drawn.
constexpr double kCoverMargin = 0.05;
constexpr int kFaces[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

int jsRound(double v) { return static_cast<int>(std::floor(v + 0.5)); }
int boxAt(int i, int j, int k) { return (i + kF) + kB * ((j + kF) + kB * (k + kF)); }
bool inBox(int i, int j, int k) { return i >= -kF && j >= -kF && k >= -kF && i < kB - kF && j < kB - kF && k < kB - kF; }
std::array<int, 3> boxCell(int m) { return {m % kB - kF, (m / kB) % kB - kF, m / (kB * kB) - kF}; }

using Point = std::array<double, 3>;

// Whether the straight line between p and q (emitter-relative cube
// coordinates: cube (i, j, k) is [i - 0.5, i + 0.5] x [j, j + 1] x [k - 0.5,
// k + 0.5]) passes only through air. Along an edge or through a corner,
// every cube touching it must be air: smoke doesn't squeeze between two solids.
template <class Solid>
bool lineOfSight(const Point& p, const Point& q, const Solid& solid) {
  const double ox = p[0] + 0.5, oy = p[1], oz = p[2] + 0.5;
  const double dx = q[0] + 0.5 - ox, dy = q[1] - oy, dz = q[2] + 0.5 - oz;
  if (std::sqrt(dx * dx + dy * dy + dz * dz) < 1e-9) return true;
  const auto nudge = [](double v) { return v > 0 ? 1e-9 : v < 0 ? -1e-9 : 0.0; };
  const auto sgn = [](double v) { return v > 0 ? 1 : v < 0 ? -1 : 0; };
  int cx = static_cast<int>(std::floor(ox + nudge(dx))), cy = static_cast<int>(std::floor(oy + nudge(dy)));
  int cz = static_cast<int>(std::floor(oz + nudge(dz)));
  const int lx = static_cast<int>(std::floor(q[0] + 0.5 - nudge(dx))), ly = static_cast<int>(std::floor(q[1] - nudge(dy)));
  const int lz = static_cast<int>(std::floor(q[2] + 0.5 - nudge(dz)));
  const int sx = sgn(dx), sy = sgn(dy), sz = sgn(dz);
  constexpr double kInf = std::numeric_limits<double>::infinity();
  double tx = sx ? ((sx > 0 ? cx + 1 : cx) - ox) / dx : kInf;
  double ty = sy ? ((sy > 0 ? cy + 1 : cy) - oy) / dy : kInf;
  double tz = sz ? ((sz > 0 ? cz + 1 : cz) - oz) / dz : kInf;
  const double ux = dx != 0 ? std::abs(1 / dx) : kInf, uy = dy != 0 ? std::abs(1 / dy) : kInf;
  const double uz = dz != 0 ? std::abs(1 / dz) : kInf;
  for (int n = 0; n < 1024; ++n) {
    if (solid(cx, cy, cz)) return false;
    if (cx == lx && cy == ly && cz == lz) return true;
    const double t = std::min({tx, ty, tz});
    if (t > 1 + 1e-9) return true;
    const bool ax = tx <= t + 1e-9, ay = ty <= t + 1e-9, az = tz <= t + 1e-9;
    if (ax + ay + az > 1) {
      if (ax && solid(cx + sx, cy, cz)) return false;
      if (ay && solid(cx, cy + sy, cz)) return false;
      if (az && solid(cx, cy, cz + sz)) return false;
    }
    if (ax) cx += sx, tx += ux;
    if (ay) cy += sy, ty += uy;
    if (az) cz += sz, tz += uz;
  }
  return true;
}

// A cell's world centre: the emitter plus (i, j + 0.5, k) cubes.
Vec3 cellCentre(const SmokeCloud& c, int i, int j, int k) {
  return {c.centre.x + i * kBoxMetres, c.centre.y + (j + 0.5) * kBoxMetres, c.centre.z + k * kBoxMetres};
}

int64_t blockKeyOf(const Vec3& p) {
  return smokeKey(jsRound(p.x / kBlockMetres), jsRound(p.y / kBlockMetres), jsRound(p.z / kBlockMetres));
}

}  // namespace

const CloudSpell* cloudSpell(std::string_view key) {
  for (const CloudSpell& s : kCloudSpells) {
    if (s.key == key) return &s;
  }
  return nullptr;
}

double smokeRadius(const CloudSpell& spell, int level) {
  const int at = std::max(spell.level, std::min(level, kMaxCastLevel)) - spell.level;
  int last = 0;
  while (last + 1 < static_cast<int>(spell.radii.size()) && spell.radii[last + 1] > 0) ++last;
  return spell.radii[std::min(at, last)];
}

void bodyCells(const std::array<double, 6>& box, SmokeCells& out) {
  const auto lo = [&](int d) { return static_cast<int>(std::floor(box[d] / kBoxMetres)) + 1; };
  const auto hi = [&](int d) { return static_cast<int>(std::ceil(box[d + 3] / kBoxMetres)) - 1; };
  for (int bz = lo(2); bz <= hi(2); ++bz) {
    for (int by = lo(1); by <= hi(1); ++by) {
      for (int bx = lo(0); bx <= hi(0); ++bx) out.insert(smokeKey(bx, by, bz));
    }
  }
}

SpriteProfile silhouetteRadii(const uint8_t* rgba, int w, int h, int stride, double planeW, double planeH,
                              int alphaMin) {
  SpriteProfile p;
  p.rowH = planeH / h;
  p.radii.assign(h, 0);
  const double pxW = planeW / w;
  for (int row = 0; row < h; ++row) {
    double reach = 0;
    for (int col = 0; col < w; ++col) {
      if (rgba[static_cast<size_t>(row) * stride + col * 4 + 3] < alphaMin) continue;
      reach = std::max({reach, std::abs(col - w / 2.0), std::abs(col + 1 - w / 2.0)});
    }
    p.radii[h - 1 - row] = reach * pxW;
  }
  return p;
}

void profileCells(const SpriteProfile& profile, const Vec3& feet, SmokeCells& out) {
  const double x = feet.x, y = feet.y, z = feet.z, rowH = profile.rowH;
  const int rows = static_cast<int>(profile.radii.size());
  const double top = y + rowH * rows, H = kBoxMetres / 2;
  for (int by = static_cast<int>(std::ceil(y / kBoxMetres - 0.5)); by * kBoxMetres - H < top; ++by) {
    const double lo = std::max(by * kBoxMetres - H, y), hi = std::min(by * kBoxMetres + H, top);
    if (hi <= lo) continue;
    double r = 0;
    const int rowEnd = std::min(rows, static_cast<int>(std::ceil((hi - y) / rowH)));
    for (int row = static_cast<int>(std::floor((lo - y) / rowH)); row < rowEnd; ++row) r = std::max(r, profile.radii[row]);
    if (r <= 0) continue;
    const auto span = [&](int c, double at) { return std::max(std::abs(at - c * kBoxMetres) - H, 0.0); };
    for (int bz = static_cast<int>(std::ceil((z - r - H) / kBoxMetres)); bz <= static_cast<int>(std::floor((z + r + H) / kBoxMetres)); ++bz) {
      for (int bx = static_cast<int>(std::ceil((x - r - H) / kBoxMetres)); bx <= static_cast<int>(std::floor((x + r + H) / kBoxMetres)); ++bx) {
        const double dx = span(bx, x), dz = span(bz, z);
        if (dx * dx + dz * dz < r * r) out.insert(smokeKey(bx, by, bz));
      }
    }
  }
}

double sphereMeasure(int i, int j, int k, double rh, double rv) {
  return (i * i + k * k) / (rh * rh) + (j + 0.5) * (j + 0.5) / (rv * rv);
}

std::vector<std::array<int, 3>> sphereCubes(double radius) {
  const double rh = radius, rv = radius + 0.5;
  std::vector<std::array<int, 3>> out;
  const int n = static_cast<int>(std::ceil(rv)), r = static_cast<int>(std::floor(rh));
  for (int j = -n; j < n; ++j) {
    for (int k = -r; k <= r; ++k) {
      for (int i = -r; i <= r; ++i) {
        if (sphereMeasure(i, j, k, rh, rv) <= 1) out.push_back({i, j, k});
      }
    }
  }
  return out;
}

double SmokeCloud::at(int x, int y, int z) const {
  const auto it = blocks_.find(smokeKey(x, y, z));
  return it == blocks_.end() ? 0.0 : it->second / static_cast<double>(kBoxCells * kBoxCells * kBoxCells);
}

SmokeCloud createSmokeCloud(const World& world, const Cell& tile, const CloudSpell& spell, int level,
                            const std::vector<const SmokeCells*>& taken, const SmokeCells* blocked) {
  SmokeCloud c;
  c.tile = tile;
  c.spell = &spell;
  c.level = std::max(level, spell.level);
  const double rh = smokeRadius(spell, c.level), rv = rh + 0.5;
  c.radius = rh;
  c.centre = {tile.x * kBlockMetres, (tile.y + 0.5) * kBlockMetres, tile.z * kBlockMetres};
  // The box over the emitter: under the block's middle, just above its top.
  const std::array<int, 3> over{kBoxCells * tile.x, kBoxCells * tile.y + (kBoxCells + 1) / 2, kBoxCells * tile.z};
  c.box = {over[0] + kSmokeBoxFrom, over[1] + kSmokeBoxFrom, over[2] + kSmokeBoxFrom};
  // 1 a block's solid, 3 a block's glass, 2 another cloud's: all walls to the
  // spread, but only a block's face is hidden by it.
  c.wall_.assign(kN, -1);
  const auto wall = [&](int i, int j, int k) -> int {
    if (!inBox(i, j, k)) return 1;
    int8_t& w = c.wall_[boxAt(i, j, k)];
    if (w < 0) {
      const Vec3 p = cellCentre(c, i, j, k);
      if (isSolidAt(world, p.x, p.y, p.z)) {
        const Part* part = partAt(world, p.x, p.y, p.z);
        w = part && (isGlassMaterial(part->material) || isLeavesMaterial(part->material)) ? 3 : 1;  // seen through: its face drawn
      } else {
        const int64_t key = smokeKey(over[0] + i, over[1] + j, over[2] + k);
        const auto grid = [](double m) { return static_cast<int>(std::floor((m + kBlockMetres / 2) / kBoxMetres)); };
        // A model's Grid cell (its bounding boxes, world.h GridSolids) walls it as another cloud's does.
        w = world.solids.has(grid(p.x), grid(p.y), grid(p.z)) ||
                    std::any_of(taken.begin(), taken.end(), [&](const SmokeCells* s) { return s && s->contains(key); })
                ? 2
                : 0;
      }
    }
    return w;
  };
  const auto solid = [&](int i, int j, int k) { return wall(i, j, k) != 0; };
  // Below the emitter's plane, a cube counts only where the column down to it is open air.
  const auto open = [&](int i, int j, int k) {
    for (int y = -1; y >= j; --y) {
      if (solid(i, y, k)) return false;
    }
    return true;
  };
  for (const auto& [i, j, k] : sphereCubes(rh)) {
    if (j >= 0 || open(i, j, k)) ++c.volume;
  }

  // Travel in the ellipsoid's measure between emitter-relative points.
  const auto dist = [&](const Point& p, const Point& q) {
    return std::sqrt(((q[0] - p[0]) * (q[0] - p[0]) + (q[2] - p[2]) * (q[2] - p[2])) / (rh * rh) +
                     (q[1] - p[1]) * (q[1] - p[1]) / (rv * rv));
  };
  const auto centreOf = [](int i, int j, int k) { return Point{static_cast<double>(i), j + 0.5, static_cast<double>(k)}; };
  const int spare = std::min(kSpareMax, std::max(kSpareMin, static_cast<int>(std::ceil(c.volume * kSpareShare))));
  c.g_.assign(kN, std::numeric_limits<float>::infinity());
  std::vector<Point> anchor(kN);
  std::vector<uint8_t> took(kN, 0);
  if (!solid(0, 0, 0)) {
    // Least travel first, ties by index, so a cloud is the same every cast.
    using Entry = std::pair<double, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> frontier;
    const int start = boxAt(0, 0, 0);
    c.g_[start] = static_cast<float>(dist({0, 0, 0}, centreOf(0, 0, 0)));
    anchor[start] = {0, 0, 0};
    frontier.push({c.g_[start], start});
    while (!frontier.empty() && static_cast<int>(c.order_.size()) < c.volume + spare) {
      const int n = frontier.top().second;
      frontier.pop();
      if (took[n]) continue;
      const auto [i, j, k] = boxCell(n);
      took[n] = 1;
      c.order_.push_back({i, j, k, c.g_[n]});
      const Point here = centreOf(i, j, k);
      for (const auto& f : kFaces) {
        const int a = i + f[0], b = j + f[1], d = k + f[2];
        if (solid(a, b, d)) continue;
        const int m = boxAt(a, b, d);
        if (took[m]) continue;
        const Point there = centreOf(a, b, d);
        // Straight from this cube's anchor if it sees the next cube; else via this cube.
        Point via = anchor[n];
        double cost = static_cast<double>(c.g_[n]) - dist(anchor[n], here) + dist(anchor[n], there);
        if (!lineOfSight(anchor[n], there, solid)) {
          via = here;
          cost = static_cast<double>(c.g_[n]) + dist(here, there);
        }
        if (cost < static_cast<double>(c.g_[m]) - 1e-9) {
          c.g_[m] = static_cast<float>(cost);
          anchor[m] = via;
          frontier.push({cost, m});
        }
      }
    }
  }
  // The cast's shape: its first `volume` cells with nothing in them.
  int counted = 0;
  for (const auto& o : c.order_) {
    if (counted >= c.volume) break;
    if (blocked && blocked->contains(smokeKey(over[0] + o.i, over[1] + o.j, over[2] + o.k))) continue;
    if (o.travel > c.gMax) c.gMax = o.travel;
    ++counted;
  }
  c.growSeconds = kSmokeGrowSeconds * rh / kSmokeRadius;
  c.candidates = static_cast<int>(c.order_.size());
  c.idx_.resize(c.order_.size());
  c.ord_.assign(kN, -1);
  for (size_t n = 0; n < c.order_.size(); ++n) {
    c.idx_[n] = boxAt(c.order_[n].i, c.order_[n].j, c.order_[n].k);
    c.ord_[c.idx_[n]] = static_cast<int>(n);
  }
  // Every wall the reshapes may look at, known now (the world can't be asked later).
  for (int m : c.idx_) {
    const auto [i, j, k] = boxCell(m);
    for (const auto& f : kFaces) wall(i + f[0], j + f[1], k + f[2]);
  }
  c.mark_.assign(kN, 0);
  c.next_.assign(kN, 0);
  c.cells_.assign(kN, 0);
  c.cubeAt_.assign(kN, -1);
  c.castEnd_ = std::min(c.volume, c.candidates);
  reshapeSmokeCloud(c, blocked, {}, std::nullopt, true);
  return c;
}

SmokeCloud placedSmokeCloud(const World& world, const std::vector<std::array<int, 3>>& cells, const CloudSpell& spell) {
  SmokeCloud c;
  c.spell = &spell;
  c.level = spell.level;
  if (cells.empty()) return c;
  std::array<int, 3> lo = cells[0];
  for (const auto& b : cells) {
    for (int a = 0; a < 3; ++a) lo[a] = std::min(lo[a], b[a]);
  }
  c.box = lo;
  // The emitter: the box's middle cell (cube (0, 0, 0)), its centre's floor.
  const std::array<int, 3> over{lo[0] - kSmokeBoxFrom, lo[1] - kSmokeBoxFrom, lo[2] - kSmokeBoxFrom};
  c.centre = {boxCentre(over[0]), boxCentre(over[1]) - kBoxMetres / 2, boxCentre(over[2])};
  c.tile = {blockOfBox(over[0]), blockOfBox(over[1]), blockOfBox(over[2])};
  c.wall_.assign(kN, -1);
  const auto wall = [&](int i, int j, int k) -> int {
    if (!inBox(i, j, k)) return 1;
    int8_t& w = c.wall_[boxAt(i, j, k)];
    if (w < 0) {
      const Vec3 p = cellCentre(c, i, j, k);
      if (isSolidAt(world, p.x, p.y, p.z)) {
        const Part* part = partAt(world, p.x, p.y, p.z);
        w = part && (isGlassMaterial(part->material) || isLeavesMaterial(part->material)) ? 3 : 1;
      } else {
        w = world.solids.has(boxIndex(p.x), boxIndex(p.y), boxIndex(p.z)) ? 2 : 0;
      }
    }
    return w;
  };
  c.g_.assign(kN, std::numeric_limits<float>::infinity());
  for (const auto& b : cells) {
    const int i = b[0] - over[0], j = b[1] - over[1], k = b[2] - over[2];
    if (!inBox(i, j, k) || c.g_[boxAt(i, j, k)] == 0) continue;
    c.g_[boxAt(i, j, k)] = 0;
    c.order_.push_back({i, j, k, 0});
  }
  c.volume = c.candidates = c.castEnd_ = static_cast<int>(c.order_.size());
  c.gMax = 0;
  // Not 0: the shaders keep a cube open to air seen while the clock is under
  // its share (1e9) times this (smoke.slang), which 0 would never be.
  c.growSeconds = 1e-3;
  c.idx_.resize(c.order_.size());
  c.ord_.assign(kN, -1);
  for (size_t n = 0; n < c.order_.size(); ++n) {
    c.idx_[n] = boxAt(c.order_[n].i, c.order_[n].j, c.order_[n].k);
    c.ord_[c.idx_[n]] = static_cast<int>(n);
  }
  for (int m : c.idx_) {
    const auto [i, j, k] = boxCell(m);
    for (const auto& f : kFaces) wall(i + f[0], j + f[1], k + f[2]);
  }
  c.mark_.assign(kN, 0);
  c.next_.assign(kN, 0);
  c.cells_.assign(kN, 0);
  c.cubeAt_.assign(kN, -1);
  reshapeSmokeCloud(c, nullptr, {}, std::nullopt, true);
  return c;
}

bool reshapeSmokeCloud(SmokeCloud& c, const SmokeCells* blocked, const std::vector<const SmokeCells*>& taken,
                       std::optional<double> now, bool settle) {
  const std::array<int, 3> over{c.box[0] - kSmokeBoxFrom, c.box[1] - kSmokeBoxFrom, c.box[2] - kSmokeBoxFrom};
  // The occupied cells inside its box, marked (and unmarked after).
  std::vector<int> marked;
  const auto markAll = [&](const SmokeCells* set) {
    if (!set) return;
    for (const int64_t key : *set) {
      const auto [bx, by, bz] = smokeKeyCell(key);
      const int i = bx - over[0], j = by - over[1], k = bz - over[2];
      if (!inBox(i, j, k)) continue;
      const int m = boxAt(i, j, k);
      if (!c.mark_[m]) c.mark_[m] = 1, marked.push_back(m);
    }
  };
  markAll(blocked);
  for (const SmokeCells* t : taken) markAll(t);
  if (settle) {
    // The first `volume` free cells: the rim grows or draws back to keep the volume.
    int count = 0;
    for (size_t n = 0; n < c.idx_.size() && count < c.volume; ++n) {
      const int m = c.idx_[n];
      if (!c.mark_[m]) c.next_[m] = 1, ++count;
    }
  } else {
    // Moving: every cube keeps its cell unless something now stands in it,
    // and every free cell of the cast's shape is smoke; the rim is left alone.
    for (int m : c.list_) {
      if (!c.mark_[m]) c.next_[m] = 1;
    }
    for (int n = 0; n < c.castEnd_; ++n) {
      const int m = c.idx_[n];
      if (!c.mark_[m]) c.next_[m] = 1;
    }
  }
  std::vector<int> take;
  for (int m : c.idx_) {
    if (c.next_[m]) take.push_back(m);
  }
  for (int m : marked) c.mark_[m] = 0;
  std::vector<int> added, removed;
  for (int m : take) {
    if (!c.cells_[m]) added.push_back(m);
  }
  for (int m : c.list_) {
    if (!c.next_[m]) removed.push_back(m);
  }
  for (int m : take) c.next_[m] = 0;
  if (added.empty() && removed.empty()) return false;

  const auto keyAt = [&](int m) {
    const auto& o = c.order_[c.ord_[m]];
    return smokeKey(over[0] + o.i, over[1] + o.j, over[2] + o.k);
  };
  const auto blockKey = [&](int m) {
    const auto& o = c.order_[c.ord_[m]];
    return blockKeyOf(cellCentre(c, o.i, o.j, o.k));
  };
  for (int m : removed) {
    c.cells_[m] = 0;
    if (now) c.fading.push_back({c.cubes[c.cubeAt_[m]], *now});
    const int at = c.cubeAt_[m];
    const SmokeCube last = c.cubes.back();
    c.cubes.pop_back();
    if (at < static_cast<int>(c.cubes.size())) c.cubes[at] = last, c.cubeAt_[last.m] = at;
    c.cubeAt_[m] = -1;
    const auto it = c.blocks_.find(blockKey(m));
    if (--it->second <= 0) c.blocks_.erase(it);
    c.set_.erase(keyAt(m));
  }
  std::vector<uint8_t> fresh;  // a cube with no look yet
  for (int m : added) {
    c.cells_[m] = 1;
    c.cubeAt_[m] = static_cast<int>(c.cubes.size());
    c.cubes.push_back({});
    c.cubes.back().m = -1;
    ++c.blocks_[blockKey(m)];
    c.set_.insert(keyAt(m));
  }
  c.list_ = std::move(take);

  // Faces again: of every cube that came, and of the cubes beside any change.
  const auto cubeFor = [&](int m, double born) {
    const auto& o = c.order_[c.ord_[m]];
    SmokeCube q;
    q.travel = std::min(static_cast<double>(o.travel), c.gMax);
    q.centre = cellCentre(c, o.i, o.j, o.k);
    q.bx = over[0] + o.i, q.by = over[1] + o.j, q.bz = over[2] + o.k;
    double enclosed = q.travel;
    bool air = false;
    uint8_t against = 0;
    for (int f = 0; f < 6; ++f) {
      const int a = o.i + kFaces[f][0], b = o.j + kFaces[f][1], d = o.k + kFaces[f][2];
      if (inBox(a, b, d) && c.cells_[boxAt(a, b, d)]) {
        enclosed = std::max(enclosed, std::min(static_cast<double>(c.g_[boxAt(a, b, d)]), c.gMax));
        continue;
      }
      if (!inBox(a, b, d) || c.wall_[boxAt(a, b, d)] == 1) {
        against |= 1 << f;
      } else {
        air = true;
      }
    }
    q.air = air;
    q.against = air ? 0 : against;
    q.enclosed = air ? kNever : enclosed;
    q.m = m;
    q.born = born;
    return q;
  };
  std::unordered_set<int> touch(added.begin(), added.end());
  const auto near = [&](int m) {
    const auto [i, j, k] = boxCell(m);
    for (const auto& f : kFaces) {
      if (!inBox(i + f[0], j + f[1], k + f[2])) continue;
      const int q = boxAt(i + f[0], j + f[1], k + f[2]);
      if (c.cells_[q]) touch.insert(q);
    }
  };
  for (int m : removed) near(m);
  for (int m : added) near(m);
  // A cube looked at again keeps its birth; one that came is born now. One
  // seen and now covered (a newcomer beside it) stays drawn until the
  // newcomer has grown over it.
  for (int m : touch) {
    SmokeCube& slot = c.cubes[c.cubeAt_[m]];
    const bool had = slot.m >= 0;
    SmokeCube q = cubeFor(m, had ? slot.born : now ? *now : kSmokeCastBorn);
    q.coveredUntil = had ? slot.coveredUntil : 0;
    if (now && had && slot.air && !q.air) q.coveredUntil = std::max(q.coveredUntil, *now + kSmokeGrowIn + kCoverMargin);
    if (q.coveredUntil != 0) c.covered_.insert(m);
    slot = q;
  }
  return true;
}

bool expireCovered(SmokeCloud& c, double now) {
  bool any = false;
  for (auto it = c.covered_.begin(); it != c.covered_.end();) {
    const int at = c.cubeAt_[*it];
    SmokeCube* q = at >= 0 ? &c.cubes[at] : nullptr;
    if (q && q->coveredUntil > now) {
      ++it;
      continue;
    }
    if (q) q->coveredUntil = 0;
    it = c.covered_.erase(it);
    any = true;
  }
  return any;
}

bool pruneFading(SmokeCloud& c, double now) {
  const size_t n = c.fading.size();
  std::erase_if(c.fading, [&](const SmokeCloud::Fading& f) { return now - f.died >= kSmokeGrowIn; });
  return c.fading.size() != n;
}

// --- The clouds in the world ---

std::vector<const SmokeCells*> SmokeClouds::othersThan(int skip) const {
  std::vector<const SmokeCells*> out;
  for (int k = 0; k < kSlots; ++k) {
    if (k != skip && slots_[k].cloud) out.push_back(&slots_[k].cloud->cells());
  }
  return out;
}

bool SmokeClouds::any() const {
  return std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.cloud.has_value(); });
}

std::string SmokeClouds::cast(const World& world, const Cell& tile, const CloudSpell& spell, int level, double now) {
  const int k = next_;  // the one it replaces is no wall to it (othersThan)
  SmokeCloud cloud = createSmokeCloud(world, tile, spell, level, othersThan(k), &blocked_);
  if (cloud.cubes.empty()) return std::format("no air round block {} {} {}", tile.x, tile.y, tile.z);
  int open = 0;
  for (const SmokeCube& q : cloud.cubes) open += q.air ? 1 : 0;
  const std::string what = std::format("{} (level {}, radius {} cubes) on block {} {} {}: {} cubes, {} open to air",
                                       spell.name, cloud.level, cloud.radius, tile.x, tile.y, tile.z, cloud.cubes.size(), open);
  slots_[k].cloud = std::move(cloud);
  slots_[k].castAt = now;
  slots_[k].compact = false;
  ++slots_[k].revision;
  ++revision_;
  next_ = (next_ + 1) % kCastSlots;
  return what;
}

void SmokeClouds::clear() {
  for (int k = 0; k < kCastSlots; ++k) {
    Slot& s = slots_[k];
    if (s.cloud) ++s.revision;
    s.cloud.reset();
    s.compact = false;
  }
  next_ = 0;
  ++revision_;
}

int SmokeClouds::placedSlots() const {
  int n = 0;
  for (int k = kCastSlots; k < kSlots; ++k) n += slots_[k].cloud ? 1 : 0;
  return n;
}

int SmokeClouds::placeFrom(const World& world) {
  if (&world == placedWorld_ && world.loads() == placedLoads_ && world.blocks().revision() == placedRevision_) {
    return placedLeft_;
  }
  placedWorld_ = &world;
  placedLoads_ = world.loads();
  placedRevision_ = world.blocks().revision();
  // Every Grid cell a smoke part fills, as BoxGrid cells; only the chunks whose palette has smoke walked.
  std::vector<int64_t> cells;
  const ChunkShape& shape = world.blocks().shape();
  world.blocks().forEachChunk([&](int cx, int cz, std::span<const uint16_t> types, std::span<const Block> palette) {
    std::vector<uint8_t> smoky(palette.size(), 0);
    bool any = false;
    for (size_t t = 1; t < palette.size(); ++t) {
      for (const Part& p : palette[t].view()) smoky[t] |= isSmokeMaterial(p.material) ? 1 : 0;
      any = any || smoky[t];
    }
    if (!any) return;
    for (size_t i = 0; i < types.size(); ++i) {
      if (!smoky[types[i]]) continue;
      const int x = cx * shape.size + static_cast<int>(i % shape.size);
      const int z = cz * shape.size + static_cast<int>(i / shape.size % shape.size);
      const int y = static_cast<int>(i / (shape.size * shape.size)) + shape.yMin;
      for (const Part& p : palette[types[i]].view()) {
        if (!isSmokeMaterial(p.material)) continue;
        const GridCells in = partSolidCells(p);
        for (int b = 0; b < kGrid * kGrid * kGrid; ++b) {
          if (!in.test(static_cast<size_t>(b))) continue;
          const auto [gi, gj, gk] = atCell(b);
          const auto at = [&](int tile, int g) { return boxIndex((tile - 0.5 + (g + 0.5) / kGrid) * kBlockMetres); };
          cells.push_back(smokeKey(at(x, gi), at(y, gj), at(z, gk)));
        }
      }
    }
  });
  std::sort(cells.begin(), cells.end());
  cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
  // Made again on any change while there's placed smoke: the blocks round it are its walls.
  if (cells.empty() && placed_.empty()) return 0;
  placed_ = cells;
  // Into boxes: from the least x left, the cells within a box of it along x,
  // then of those the least y's box, then the least z's; again with the rest.
  std::vector<std::array<int, 3>> rest;
  for (const int64_t k : cells) rest.push_back(smokeKeyCell(k));
  int k = kCastSlots;
  while (!rest.empty() && k < kSlots) {
    std::array<int, 3> lo{INT_MAX, INT_MAX, INT_MAX};
    for (const auto& c : rest) lo[0] = std::min(lo[0], c[0]);
    for (const auto& c : rest) {
      if (c[0] < lo[0] + kSmokeBox) lo[1] = std::min(lo[1], c[1]);
    }
    for (const auto& c : rest) {
      if (c[0] < lo[0] + kSmokeBox && c[1] >= lo[1] && c[1] < lo[1] + kSmokeBox) lo[2] = std::min(lo[2], c[2]);
    }
    std::vector<std::array<int, 3>> in, out;
    for (const auto& c : rest) {
      bool inside = true;
      for (int a = 0; a < 3; ++a) inside = inside && c[a] >= lo[a] && c[a] < lo[a] + kSmokeBox;
      (inside ? in : out).push_back(c);
    }
    Slot& s = slots_[k++];
    s.cloud = placedSmokeCloud(world, in, kPlacedSmoke);
    s.castAt = kSmokeCastBorn;
    s.compact = true;
    ++s.revision;
    rest = std::move(out);
  }
  for (; k < kSlots; ++k) {
    if (slots_[k].cloud) ++slots_[k].revision;
    slots_[k].cloud.reset();
  }
  ++revision_;
  placedLeft_ = static_cast<int>(rest.size());
  return placedLeft_;
}

SmokeCells SmokeClouds::heldNow(const SmokeCells& bodies, double now) {
  for (const int64_t k : bodies) heldAt_[k] = now;
  SmokeCells out;
  for (auto it = heldAt_.begin(); it != heldAt_.end();) {
    if (now - it->second < kSmokeRelease) {
      out.insert(it->first);
      ++it;
    } else {
      it = heldAt_.erase(it);
    }
  }
  return out;
}

void SmokeClouds::reshapeEvery(double now, bool settle) {
  // The spells' clouds only: placed smoke is walked through and stays put.
  for (int k = 0; k < kCastSlots; ++k) {
    Slot& s = slots_[k];
    if (s.cloud && reshapeSmokeCloud(*s.cloud, &blocked_, othersThan(k), now, settle)) {
      ++s.revision;
      ++revision_;
    }
  }
}

void SmokeClouds::update(const SmokeCells& bodies, double now) {
  SmokeCells held = heldNow(bodies, now);
  if (!any()) {
    blocked_ = std::move(held);
    return;
  }
  if (held != blocked_) {
    changedAt_ = now;
    settled_ = false;
    if (now - reshapedAt_ >= kSmokeReshape) {
      blocked_ = std::move(held);
      reshapedAt_ = now;
      reshapeEvery(now, false);
    }
  } else if (!settled_ && now - changedAt_ >= kSmokeSettle) {
    settled_ = true;
    reshapeEvery(now, true);
  }
  for (Slot& s : slots_) {
    if (!s.cloud) continue;
    // Cubes done shrinking out, and covered ones whose newcomers have grown over them, leave the list.
    if (!s.cloud->fading.empty() && pruneFading(*s.cloud, now)) ++revision_;
    if (expireCovered(*s.cloud, now)) ++revision_;
    // Rolled out: the inside is enclosed now.
    if (!s.compact && now - s.castAt > s.cloud->growSeconds + kSmokeGrowIn + kSmokeEnclosedDelay + 0.1) {
      s.compact = true;
      ++revision_;
    }
  }
}

bool SmokeClouds::growing(double now) const {
  return std::any_of(slots_.begin(), slots_.end(), [&](const Slot& s) {
    return s.cloud && now - s.castAt < s.cloud->growSeconds + kSmokeGrowIn + 0.3;
  });
}

double SmokeClouds::at(int x, int y, int z) const {
  double most = 0;
  for (const Slot& s : slots_) {
    if (s.cloud) most = std::max(most, s.cloud->at(x, y, z));
  }
  return most;
}

}  // namespace bxbe
