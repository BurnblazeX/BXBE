#include "engine/world/path.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <deque>
#include <unordered_map>

namespace bxbe {
namespace {

constexpr double kEdge = 1e-6;

// Metres to a Grid cell coordinate (fractional): cell g spans [g, g + 1).
double toCell(double m) { return (m + kBlockMetres / 2) / kGridMetres; }

int64_t pathKey(int x, int y, int z) {
  return ((int64_t{x} + 32768) * 65536 + (int64_t{z} + 32768)) * 1024 + (int64_t{y} + 512);
}

}  // namespace

int pathDistance(const Cell& a, const Cell& b) { return std::abs(a.x - b.x) + std::abs(a.y - b.y) + std::abs(a.z - b.z); }

bool bodyFits(const World& world, double wx, double wy, double wz) {
  const GridSolids& solids = world.solids;
  if (solids.empty()) return true;
  const int x0 = static_cast<int>(std::floor(toCell(wx - kBodyHalf) + kEdge));
  const int x1 = static_cast<int>(std::ceil(toCell(wx + kBodyHalf) - kEdge)) - 1;
  const int y0 = static_cast<int>(std::floor(toCell(wy) + kEdge));
  const int y1 = static_cast<int>(std::ceil(toCell(wy + kBodyHeight) - kEdge)) - 1;
  const int z0 = static_cast<int>(std::floor(toCell(wz - kBodyHalf) + kEdge));
  const int z1 = static_cast<int>(std::ceil(toCell(wz + kBodyHalf) - kEdge)) - 1;
  for (int x = x0; x <= x1; ++x) {
    for (int y = y0; y <= y1; ++y) {
      for (int z = z0; z <= z1; ++z) {
        if (solids.has(x, y, z)) return false;
      }
    }
  }
  return true;
}

bool canCross(const World& world, const Cell& a, const Cell& b) {
  if (world.solids.empty()) return true;
  // Only the tiles of the step's square can be reached into.
  bool near = false;
  for (int x = std::min(a.x, b.x); x <= std::max(a.x, b.x) && !near; ++x) {
    for (int z = std::min(a.z, b.z); z <= std::max(a.z, b.z) && !near; ++z) near = world.solids.tileHas(x, z);
  }
  if (!near) return true;
  // Tried every half a body's width, on a's ground the first half of the way and b's the rest.
  const double ga = surfaceHeight(world, a.x, a.y, a.z), gb = surfaceHeight(world, b.x, b.y, b.z);
  const int n = static_cast<int>(std::ceil(std::hypot(b.x - a.x, b.z - a.z) * kBlockMetres / kBodyHalf));
  for (int i = 0; i <= n; ++i) {
    const double t = static_cast<double>(i) / n;
    if (!bodyFits(world, (a.x + (b.x - a.x) * t) * kBlockMetres, t <= 0.5 ? ga : gb, (a.z + (b.z - a.z) * t) * kBlockMetres)) {
      return false;
    }
  }
  return true;
}

bool isEnterable(const World& world, const Cell& c) {
  if (!isStandable(world, c.x, c.y, c.z)) return false;
  if (world.occupant(c.x, c.y, c.z)) return false;
  return bodyFits(world, c.x * kBlockMetres, surfaceHeight(world, c.x, c.y, c.z), c.z * kBlockMetres);
}

Reach Reach::flood(const World& world, const Cell& start, bool diagonals) {
  Reach r;
  r.world_ = &world;
  r.loads_ = world.loads();
  r.revision_ = world.blocks().revision();
  r.diagonals_ = diagonals;
  std::unordered_map<int64_t, bool> enterable;
  auto canEnter = [&](const Cell& c) {
    const int64_t k = pathKey(c.x, c.y, c.z);
    auto it = enterable.find(k);
    if (it == enterable.end()) it = enterable.emplace(k, isEnterable(world, c)).first;
    return it->second;
  };
  auto canStepInto = [&](const Cell& from, int nx, int nz) {
    const auto ny = stepLevel(world, from.x, from.y, from.z, nx, nz);
    return ny && canEnter({nx, *ny, nz});
  };
  // findPath's steps, in its order of tests.
  static constexpr int kDirs[8][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
  std::deque<Cell> open{start};
  r.tiles_.insert(pathKey(start.x, start.y, start.z));
  while (!open.empty()) {
    const Cell current = open.front();
    open.pop_front();
    for (int d = 0; d < (diagonals ? 8 : 4); ++d) {
      const int dx = kDirs[d][0], dz = kDirs[d][1];
      const auto ny = stepLevel(world, current.x, current.y, current.z, current.x + dx, current.z + dz);
      if (!ny) continue;
      const Cell next{current.x + dx, *ny, current.z + dz};
      const int64_t key = pathKey(next.x, next.y, next.z);
      if (r.tiles_.contains(key)) continue;
      if (!canEnter(next)) continue;
      if (!canCross(world, current, next)) continue;
      if (d >= 4 && (!canStepInto(current, current.x + dx, current.z) || !canStepInto(current, current.x, current.z + dz))) {
        continue;
      }
      r.tiles_.insert(key);
      open.push_back(next);
    }
  }
  return r;
}

bool Reach::covers(const World& world, const Cell& start, bool diagonals) const {
  return world_ == &world && loads_ == world.loads() && revision_ == world.blocks().revision() &&
         diagonals_ == diagonals && has(start);
}

bool Reach::has(const Cell& c) const { return tiles_.contains(pathKey(c.x, c.y, c.z)); }

std::vector<Cell> findPath(const World& world, const Cell& start, const Cell& end, const PathOptions& options) {
  // A target nothing can stand on is never reached; without this the search
  // exhausts everything reachable first.
  if (!isEnterable(world, end)) return {};

  struct Entry {
    double f;
    int64_t order;  // when the tile entered the open set
    int64_t key;
  };
  std::unordered_map<int64_t, Cell> cameFrom, nodeOf;
  std::unordered_map<int64_t, double> gScore, fScore;
  std::unordered_map<int64_t, int64_t> openOrder;  // open tiles -> the order they entered
  // Whether a tile can be entered doesn't change during a search; each is asked up to nine times.
  std::unordered_map<int64_t, bool> enterable;
  auto canEnter = [&](const Cell& c) {
    const int64_t k = pathKey(c.x, c.y, c.z);
    auto it = enterable.find(k);
    if (it == enterable.end()) it = enterable.emplace(k, isEnterable(world, c)).first;
    return it->second;
  };
  auto canStepInto = [&](const Cell& from, int nx, int nz) {
    const auto ny = stepLevel(world, from.x, from.y, from.z, nx, nz);
    return ny && canEnter({nx, *ny, nz});
  };
  // A binary heap by (f, order): the old open-set scan's choice exactly.
  std::vector<Entry> heap;
  auto before = [](const Entry& a, const Entry& b) { return a.f < b.f || (a.f == b.f && a.order < b.order); };
  auto push = [&](Entry e) {
    heap.push_back(e);
    size_t i = heap.size() - 1;
    while (i > 0) {
      const size_t up = (i - 1) / 2;
      if (!before(heap[i], heap[up])) break;
      std::swap(heap[i], heap[up]);
      i = up;
    }
  };
  auto pop = [&]() {
    const Entry top = heap[0];
    const Entry last = heap.back();
    heap.pop_back();
    if (!heap.empty()) {
      heap[0] = last;
      size_t i = 0;
      for (;;) {
        const size_t l = 2 * i + 1, r = l + 1;
        size_t m = i;
        if (l < heap.size() && before(heap[l], heap[m])) m = l;
        if (r < heap.size() && before(heap[r], heap[m])) m = r;
        if (m == i) break;
        std::swap(heap[i], heap[m]);
        i = m;
      }
    }
    return top;
  };
  // Octile for eight ways, Manhattan for four.
  auto h = [&](const Cell& a, const Cell& b) {
    const double dx = std::abs(a.x - b.x), dz = std::abs(a.z - b.z);
    return options.diagonals ? std::max(dx, dz) + (std::numbers::sqrt2 - 1) * std::min(dx, dz) : dx + dz;
  };

  int64_t entered = 0;
  const int64_t startKey = pathKey(start.x, start.y, start.z);
  gScore[startKey] = 0;
  fScore[startKey] = h(start, end);
  openOrder[startKey] = entered;
  nodeOf[startKey] = start;
  push({fScore[startKey], entered++, startKey});

  struct Dir {
    int x, z;
    double cost;
  };
  std::vector<Dir> dirs = {{0, -1, 1}, {0, 1, 1}, {-1, 0, 1}, {1, 0, 1}};
  if (options.diagonals) {
    for (Dir d : {Dir{-1, -1, std::numbers::sqrt2}, Dir{1, -1, std::numbers::sqrt2}, Dir{-1, 1, std::numbers::sqrt2},
                  Dir{1, 1, std::numbers::sqrt2}}) {
      dirs.push_back(d);
    }
  }

  while (!openOrder.empty()) {
    // The live entry: still open under the same entry, at its current f.
    Entry e = pop();
    for (;;) {
      auto o = openOrder.find(e.key);
      if (o != openOrder.end() && o->second == e.order && fScore[e.key] == e.f) break;
      e = pop();
    }
    const int64_t currentKey = e.key;
    const Cell current = nodeOf[currentKey];

    if (current == end) {
      std::vector<Cell> path;
      int64_t k = currentKey;
      Cell node = current;
      for (auto it = cameFrom.find(k); it != cameFrom.end(); it = cameFrom.find(k)) {
        path.push_back(node);
        node = it->second;
        k = pathKey(node.x, node.y, node.z);
      }
      std::reverse(path.begin(), path.end());
      return path;
    }

    openOrder.erase(currentKey);

    for (const Dir& dir : dirs) {
      const auto ny = stepLevel(world, current.x, current.y, current.z, current.x + dir.x, current.z + dir.z);
      if (!ny) continue;
      const Cell next{current.x + dir.x, *ny, current.z + dir.z};
      if (options.within && !options.within(next)) continue;
      if (!canEnter(next)) continue;
      if (!canCross(world, current, next)) continue;
      // No clipping through solid or occupied corners: both must be steppable from here too.
      if (options.diagonals && dir.cost > 1) {
        if (!canStepInto(current, current.x + dir.x, current.z)) continue;
        if (!canStepInto(current, current.x, current.z + dir.z)) continue;
      }
      const int64_t nextKey = pathKey(next.x, next.y, next.z);
      const auto g = gScore.find(currentKey);
      const double tentative = (g == gScore.end() ? INFINITY : g->second) + dir.cost;
      const auto old = gScore.find(nextKey);
      if (tentative < (old == gScore.end() ? INFINITY : old->second)) {
        cameFrom[nextKey] = current;
        gScore[nextKey] = tentative;
        const double f = tentative + h(next, end);
        fScore[nextKey] = f;
        // Already open: it keeps its place in the order. Otherwise it joins the end.
        auto order = openOrder.find(nextKey);
        if (order == openOrder.end()) {
          order = openOrder.emplace(nextKey, entered++).first;
          nodeOf[nextKey] = next;
        }
        push({f, order->second, nextKey});
      }
    }
  }
  return {};
}

}  // namespace bxbe
