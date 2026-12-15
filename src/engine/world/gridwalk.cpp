#include "engine/world/gridwalk.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <queue>
#include <tuple>
#include <unordered_map>

namespace bxbe {
namespace {

constexpr double kEdge = 1e-6;

int jsRound(double v) { return static_cast<int>(std::floor(v + 0.5)); }

int64_t spotKey(const GridSpot& s) {
  return (static_cast<int64_t>(s.x + (1 << 20)) << 42) | (static_cast<int64_t>(s.z + (1 << 20)) << 21) |
         static_cast<int64_t>(s.y + (1 << 20));
}

// A column's middle as fractions across its tile.
double columnFraction(int g) { return (g - gridTile(g) * kGrid + 0.5) / kGrid; }

double levelMetres(double level) { return (level - 0.5) * kBlockMetres; }

// A step to a neighbouring column, a diagonal only past both columns beside it.
std::optional<GridSpot> moveSpot(const World& world, const GridSpot& from, int nx, int nz, EntityId self) {
  const std::optional<GridSpot> to = stepSpot(world, from, nx, nz, self);
  if (!to) return std::nullopt;
  if (nx != from.x && nz != from.z &&
      (!stepSpot(world, from, nx, from.z, self) || !stepSpot(world, from, from.x, nz, self))) {
    return std::nullopt;
  }
  return to;
}

constexpr int kDirs[8][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};

// spotStandable with the level already read.
bool standableAt(const World& world, const GridSpot& s, double level, EntityId self) {
  const Cell t = spotTile(s);
  const EntityId o = world.occupant(t.x, t.y, t.z);
  if (o && o != self && self != kThroughAll) return false;
  return columnClear(world, s.x, s.z, levelMetres(level));
}

// stepSpot from a level already read.
std::optional<GridSpot> stepFrom(const World& world, int fromY, double fromLevel, int nx, int nz, EntityId self) {
  std::optional<GridSpot> best;
  double bestD = INFINITY;
  for (int ny : {fromY, fromY + 1, fromY - 1}) {
    const GridSpot s{nx, nz, ny};
    const std::optional<double> level = spotLevel(world, s);
    if (!level) continue;
    const double d = std::abs(*level - fromLevel);
    if (d <= stepBlocks() && d < bestD && standableAt(world, s, *level, self)) {
      best = s;
      bestD = d;
    }
  }
  return best;
}

// All eight steps out of a spot (kDirs' order): the sides, then the
// diagonals past both sides - each side tested once. A search's expansion.
std::array<std::optional<GridSpot>, 8> stepsFrom(const World& world, const GridSpot& from, EntityId self) {
  std::array<std::optional<GridSpot>, 8> out;
  const std::optional<double> level = spotLevel(world, from);
  if (!level) return out;
  for (int d = 0; d < 4; ++d) out[d] = stepFrom(world, from.y, *level, from.x + kDirs[d][0], from.z + kDirs[d][1], self);
  // Sides by kDirs: 0 -z, 1 +z, 2 -x, 3 +x.
  for (int d = 4; d < 8; ++d) {
    const int sx = kDirs[d][0] < 0 ? 2 : 3, sz = kDirs[d][1] < 0 ? 0 : 1;
    if (out[sx] && out[sz]) out[d] = stepFrom(world, from.y, *level, from.x + kDirs[d][0], from.z + kDirs[d][1], self);
  }
  return out;
}

// The column under the walker's middle changed: onto the spot a step from its old one reaches there.
void trackGridColumn(World& world, Walker& w) {
  const int gx = gridColumn(w.position.x), gz = gridColumn(w.position.z);
  if (gx == w.spot.x && gz == w.spot.z) return;
  setSpot(world, w, stepSpot(world, w.spot, gx, gz, w.id).value_or(GridSpot{gx, gz, w.spot.y}));
}

}  // namespace

std::optional<double> spotLevel(const World& world, const GridSpot& s) {
  const Block* block = world.block(gridTile(s.x), s.y, gridTile(s.z));
  if (!block) return std::nullopt;
  const std::optional<double> top = topPartAt(*block, columnFraction(s.x), columnFraction(s.z)).top;
  if (!top) return std::nullopt;
  return s.y + *top;
}

double spotHeight(const World& world, const GridSpot& s) {
  const std::optional<double> level = spotLevel(world, s);
  const Cell t = spotTile(s);
  return level ? levelMetres(*level) : surfaceHeight(world, t.x, t.y, t.z);
}

bool columnClear(const World& world, int gx, int gz, double feet) {
  if (!bodyFits(world, gridCentre(gx), feet, gridCentre(gz))) return false;
  const int tx = gridTile(gx), tz = gridTile(gz);
  const int x0 = (gx - tx * kGrid) * (kTile36 / kGrid), z0 = (gz - tz * kGrid) * (kTile36 / kGrid);
  const int x1 = x0 + kTile36 / kGrid, z1 = z0 + kTile36 / kGrid;
  const double lo = feet + kClearance, hi = feet + kBodyHeight;
  // Tile y spans (y - 0.5 .. y + 0.5) blocks.
  for (int y = jsRound(lo / kBlockMetres); y <= jsRound(hi / kBlockMetres); ++y) {
    const Block* block = world.block(tx, y, tz);
    if (!block) continue;
    for (const Part& part : block->view()) {
      for (const Box36& b : partBoxes(part)) {
        if (b[1] <= x0 || b[0] >= x1 || b[5] <= z0 || b[4] >= z1) continue;
        const double b0 = (y - 0.5 + b[2] / 36.0) * kBlockMetres, b1 = (y - 0.5 + b[3] / 36.0) * kBlockMetres;
        if (b1 > lo + kEdge && b0 < hi - kEdge) return false;
      }
    }
  }
  return true;
}

bool spotStandable(const World& world, const GridSpot& s, EntityId self) {
  const std::optional<double> level = spotLevel(world, s);
  return level && standableAt(world, s, *level, self);
}

std::optional<GridSpot> stepSpot(const World& world, const GridSpot& from, int nx, int nz, EntityId self) {
  const std::optional<double> fromLevel = spotLevel(world, from);
  if (!fromLevel) return std::nullopt;
  return stepFrom(world, from.y, *fromLevel, nx, nz, self);
}

namespace {

double octile(const GridSpot& a, const GridSpot& b) {
  const double dx = std::abs(a.x - b.x), dz = std::abs(a.z - b.z);
  return std::max(dx, dz) + (std::numbers::sqrt2 - 1) * std::min(dx, dz);
}

int64_t tileKey(int tx, int y, int tz) { return spotKey({tx, tz, y}); }

// The searches' view of the Grid: an OPEN tile - its nine columns at one
// level, every one stood on, no model cell in its column - is one node, kept
// at its middle column; the search goes tile to tile across open ground in
// one step, and Grid cell by Grid cell only in tiles with something in them.
// Tiles' openness is kept for the search.
class SpotGraph {
 public:
  SpotGraph(const World& world, EntityId self) : world_(world), self_(self) {}

  // The tile's level if it's open.
  std::optional<double> openLevel(int tx, int y, int tz) {
    const int64_t k = tileKey(tx, y, tz);
    if (const auto it = open_.find(k); it != open_.end()) return it->second;
    std::optional<double> out;
    if (world_.block(tx, y, tz) && !world_.solids.tileHas(tx, tz)) {
      std::optional<double> level;
      bool ok = true;
      for (int i = 0; i < kGrid * kGrid && ok; ++i) {
        const GridSpot c{tx * kGrid + i % kGrid, tz * kGrid + i / kGrid, y};
        const std::optional<double> l = spotLevel(world_, c);
        ok = l && (!level || *l == *level) && standableAt(world_, c, *l, self_);
        level = l;
      }
      if (ok) out = level;
    }
    open_.emplace(k, out);
    return out;
  }
  bool isOpen(const GridSpot& s) { return openLevel(gridTile(s.x), s.y, gridTile(s.z)).has_value(); }
  // The node a spot is in: its open tile's middle, else itself.
  GridSpot node(const GridSpot& s) { return isOpen(s) ? spotOf(spotTile(s)) : s; }

  // A step to another node: from the column `via` (in this node) into `entry` (in that one).
  struct Edge {
    GridSpot to, via, entry;
  };
  void edges(const GridSpot& n, std::vector<Edge>& out) {
    out.clear();
    auto add = [&](const GridSpot& to, const GridSpot& via, const GridSpot& entry) {
      for (const Edge& e : out) {
        if (e.to == to) return;
      }
      out.push_back({to, via, entry});
    };
    if (!isOpen(n)) {
      for (const std::optional<GridSpot>& s : stepsFrom(world_, n, self_)) {
        if (s) add(node(*s), n, *s);
      }
      return;
    }
    const int tx = gridTile(n.x), tz = gridTile(n.z);
    const double level = *openLevel(tx, n.y, tz);
    // Open tile to open tile within a step: the sides, then the diagonals past two such sides.
    std::array<bool, 8> whole{};
    for (int d = 0; d < 8; ++d) {
      if (d >= 4 && !(whole[kDirs[d][0] < 0 ? 2 : 3] && whole[kDirs[d][1] < 0 ? 0 : 1])) continue;
      for (int ny : {n.y, n.y + 1, n.y - 1}) {
        const std::optional<double> l = openLevel(tx + kDirs[d][0], ny, tz + kDirs[d][1]);
        if (l && std::abs(*l - level) <= stepBlocks()) {
          const GridSpot to = spotOf({tx + kDirs[d][0], ny, tz + kDirs[d][1]});
          add(to, n, to);
          whole[d] = true;
          break;
        }
      }
    }
    // Toward the other tiles, column by column out of the border columns.
    for (int i = 0; i < kGrid * kGrid; ++i) {
      if (i == 4) continue;  // the middle borders nothing
      const GridSpot c{tx * kGrid + i % kGrid, tz * kGrid + i / kGrid, n.y};
      for (const auto& dir : kDirs) {
        const int nx = c.x + dir[0], nz = c.z + dir[1];
        const int tdx = gridTile(nx) - tx, tdz = gridTile(nz) - tz;
        if (tdx == 0 && tdz == 0) continue;
        int td = 0;
        while (kDirs[td][0] != tdx || kDirs[td][1] != tdz) ++td;
        if (whole[td]) continue;
        if (const std::optional<GridSpot> s = moveSpot(world_, c, nx, nz, self_)) add(node(*s), c, *s);
      }
    }
  }

 private:
  const World& world_;
  EntityId self_;
  std::unordered_map<int64_t, std::optional<double>> open_;
};

}  // namespace

std::vector<GridSpot> findGridPath(const World& world, const GridSpot& start, const GridSpot& end, EntityId self) {
  if (start == end || !spotStandable(world, end, self)) return {};
  SpotGraph graph(world, self);
  const GridSpot from = graph.node(start), goal = graph.node(end);
  if (from == goal) return {end};  // across one open tile
  struct Came {
    GridSpot node, via, entry;
  };
  using Entry = std::tuple<double, int64_t, int64_t>;  // f, the order it was pushed, key
  std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
  std::unordered_map<int64_t, GridSpot> nodes;
  std::unordered_map<int64_t, Came> cameFrom;
  std::unordered_map<int64_t, double> g;
  std::unordered_set<int64_t> closed;
  std::vector<SpotGraph::Edge> edges;
  int64_t order = 0;
  const int64_t startKey = spotKey(from);
  nodes[startKey] = from;
  g[startKey] = 0;
  open.emplace(octile(from, goal), order++, startKey);
  while (!open.empty()) {
    const auto [f, o, key] = open.top();
    open.pop();
    if (!closed.insert(key).second) continue;
    const GridSpot current = nodes[key];
    if (current == goal) {
      // The columns walked: each step's way out of its node (where that isn't
      // where the last step came in) and its way in; then the clicked spot.
      std::vector<Came> steps;
      for (GridSpot n = current; !(n == from);) {
        const Came& c = cameFrom[spotKey(n)];
        steps.push_back({n, c.via, c.entry});
        n = c.node;
      }
      std::reverse(steps.begin(), steps.end());
      std::vector<GridSpot> path;
      GridSpot last = start;
      for (const Came& c : steps) {
        if (!(c.via == last)) path.push_back(c.via);
        path.push_back(c.entry);
        last = c.entry;
      }
      if (!(last == end)) path.push_back(end);
      return path;
    }
    graph.edges(current, edges);
    for (const SpotGraph::Edge& e : edges) {
      const int64_t nextKey = spotKey(e.to);
      if (closed.contains(nextKey)) continue;
      const double tentative = g[key] + octile(current, e.to);
      const auto old = g.find(nextKey);
      if (old != g.end() && tentative >= old->second) continue;
      g[nextKey] = tentative;
      nodes[nextKey] = e.to;
      cameFrom[nextKey] = {current, e.via, e.entry};
      open.emplace(tentative + octile(e.to, goal), order++, nextKey);
    }
  }
  return {};
}

GridReach GridReach::flood(const World& world, const GridSpot& start, EntityId self) {
  GridReach r;
  r.world_ = &world;
  r.loads_ = world.loads();
  r.revision_ = world.blocks().revision();
  r.solids_ = world.solids.size();
  SpotGraph graph(world, self);
  auto mark = [&](const GridSpot& n) {
    return graph.isOpen(n) ? r.tiles_.insert(tileKey(gridTile(n.x), n.y, gridTile(n.z))).second
                           : r.spots_.insert(spotKey(n)).second;
  };
  const GridSpot first = graph.node(start);
  std::deque<GridSpot> open{first};
  mark(first);
  std::vector<SpotGraph::Edge> edges;
  while (!open.empty()) {
    const GridSpot current = open.front();
    open.pop_front();
    graph.edges(current, edges);
    for (const SpotGraph::Edge& e : edges) {
      if (mark(e.to)) open.push_back(e.to);
    }
  }
  return r;
}

bool GridReach::covers(const World& world, const GridSpot& start) const {
  return world_ == &world && loads_ == world.loads() && revision_ == world.blocks().revision() &&
         solids_ == world.solids.size() && has(start);
}

bool GridReach::has(const GridSpot& s) const {
  return spots_.contains(spotKey(s)) || tiles_.contains(tileKey(gridTile(s.x), s.y, gridTile(s.z)));
}

namespace {

// Whether a walker's body goes straight from `from` (its feet, on spot
// fromSpot) to `to`'s middle, stepping column to column as the keys would.
bool lineWalkable(const World& world, const Vec3& from, const GridSpot& fromSpot, const GridSpot& to, EntityId self) {
  const double ex = gridCentre(to.x), ez = gridCentre(to.z);
  const int n = std::max(1, static_cast<int>(std::ceil(std::hypot(ex - from.x, ez - from.z) / (kGridMetres / 4))));
  GridSpot cur = fromSpot;
  for (int i = 1; i <= n; ++i) {
    const double t = static_cast<double>(i) / n;
    const double x = from.x + (ex - from.x) * t, z = from.z + (ez - from.z) * t;
    const int gx = gridColumn(x), gz = gridColumn(z);
    if (gx != cur.x || gz != cur.z) {
      if (std::abs(gx - cur.x) > 1 || std::abs(gz - cur.z) > 1) return false;
      const std::optional<GridSpot> s = moveSpot(world, cur, gx, gz, self);
      if (!s) return false;
      cur = *s;
    }
    // The columns the body reaches over, a step from the one under its middle.
    for (int cx = gridColumn(x - kBodyHalf + kEdge); cx <= gridColumn(x + kBodyHalf - kEdge); ++cx) {
      for (int cz = gridColumn(z - kBodyHalf + kEdge); cz <= gridColumn(z + kBodyHalf - kEdge); ++cz) {
        if ((cx != cur.x || cz != cur.z) && !moveSpot(world, cur, cx, cz, self)) return false;
      }
    }
  }
  return cur == to;
}

}  // namespace

void pullPath(const World& world, const Walker& w, std::vector<GridSpot>& path) {
  constexpr size_t kLookAhead = 7;
  std::vector<GridSpot> out;
  Vec3 at = w.position;
  GridSpot spot = w.spot;
  for (size_t i = 0; i < path.size();) {
    size_t j = std::min(path.size() - 1, i + kLookAhead);
    while (j > i && !lineWalkable(world, at, spot, path[j], w.id)) --j;
    out.push_back(path[j]);
    spot = path[j];
    at = {gridCentre(spot.x), at.y, gridCentre(spot.z)};
    i = j + 1;
  }
  path = std::move(out);
}

std::optional<GridSpot> spotAt(const World& world, const Vec3& point, EntityId self) {
  const int gx = gridColumn(point.x), gz = gridColumn(point.z), y0 = jsRound(point.y / kBlockMetres);
  std::optional<GridSpot> best;
  double bestD = INFINITY;
  for (int y = y0 - 1; y <= y0 + 1; ++y) {
    const GridSpot s{gx, gz, y};
    const std::optional<double> level = spotLevel(world, s);
    if (!level || !spotStandable(world, s, self)) continue;
    const double d = std::abs(levelMetres(*level) - point.y);
    if (d < bestD) {
      best = s;
      bestD = d;
    }
  }
  return best;
}

void setSpot(World& world, Walker& w, const GridSpot& s) {
  vacate(world, w);
  w.spot = s;
  w.at = spotTile(s);
  occupy(world, w);
}

double gridGroundAt(const World& world, const Walker& w, double wx, double wz) {
  const int gx = gridColumn(wx), gz = gridColumn(wz);
  std::optional<GridSpot> s;
  if (gx == w.spot.x && gz == w.spot.z) {
    s = w.spot;
  } else if (std::abs(gx - w.spot.x) <= 1 && std::abs(gz - w.spot.z) <= 1) {
    s = stepSpot(world, w.spot, gx, gz, w.id);
  }
  if (!s) return spotHeight(world, w.spot);
  const int tx = gridTile(gx), tz = gridTile(gz);
  const Block* block = world.block(tx, s->y, tz);
  const std::optional<double> top =
      block ? topPartAt(*block, wx / kBlockMetres - tx + 0.5, wz / kBlockMetres - tz + 0.5).top : std::nullopt;
  return top ? levelMetres(s->y + *top) : spotHeight(world, *s);
}

bool followGridPath(World& world, Walker& w, std::deque<GridSpot>& path, double speed, double dt, double heading) {
  if (path.empty()) return false;
  const GridSpot node = path.front();
  const Vec3 target{gridCentre(node.x), w.position.y, gridCentre(node.z)};
  const double step = speed * dt * climbScale(world, w, target.x - w.position.x, target.z - w.position.z);
  if (w.position.distanceTo(target) <= step) {
    w.position = target;
    setSpot(world, w, node);
    path.pop_front();
    return true;
  }
  const Vec3 dir = (target - w.position).normalized();
  const double dot = dir.x * std::cos(heading) - dir.z * std::sin(heading);
  if (std::abs(dot) > 0.05) w.facingRight = dot > 0;
  w.position += dir * step;
  trackGridColumn(world, w);
  return false;
}

std::vector<Vec3> pathOnGround(const World& world, const Walker& w, const std::deque<GridSpot>& path, double step) {
  std::vector<Vec3> out;
  if (path.empty()) return out;
  Walker at = w;  // its spot moved along as walking would move it
  double fx = w.position.x, fz = w.position.z;
  out.push_back({fx, gridGroundAt(world, at, fx, fz), fz});
  for (const GridSpot& node : path) {
    const double tx = gridCentre(node.x), tz = gridCentre(node.z);
    const int n = std::max(1, static_cast<int>(std::ceil(std::hypot(tx - fx, tz - fz) / step)));
    for (int i = 1; i <= n; ++i) {
      const double t = static_cast<double>(i) / n, x = fx + (tx - fx) * t, z = fz + (tz - fz) * t;
      const int gx = gridColumn(x), gz = gridColumn(z);
      if (gx != at.spot.x || gz != at.spot.z) {
        if (const auto s = stepSpot(world, at.spot, gx, gz, at.id)) at.spot = *s;
      }
      if (i == n) at.spot = node;
      out.push_back({x, gridGroundAt(world, at, x, z), z});
    }
    fx = tx, fz = tz;
  }
  return out;
}

void walkGrid(World& world, Walker& w, const WalkKeys& keys, double heading, double dt, double speed) {
  double rawDx = 0, rawDz = 0;
  if (keys.w) rawDz -= 1;
  if (keys.s) rawDz += 1;
  if (keys.a) rawDx -= 1;
  if (keys.d) rawDx += 1;
  if (rawDx == 0 && rawDz == 0) return;
  if (rawDx != 0) w.facingRight = rawDx > 0;
  if (rawDx != 0 && rawDz != 0) {
    rawDx /= std::numbers::sqrt2;
    rawDz /= std::numbers::sqrt2;
  }
  const double cosH = std::cos(heading), sinH = std::sin(heading);
  const double dx = rawDx * cosH + rawDz * sinH;
  const double dz = -rawDx * sinH + rawDz * cosH;
  const double along = speed * dt * climbScale(world, w, dx, dz);
  const double newX = w.position.x + dx * along, newZ = w.position.z + dz * along;

  const GridSpot from = w.spot;
  // The columns the body reaches over at a point: touching a column's edge isn't reaching over it.
  auto lo = [](double m) { return gridColumn(m - kBodyHalf + kEdge); };
  auto hi = [](double m) { return gridColumn(m + kBodyHalf - kEdge); };
  // Every column the body reaches over at (wx, wz) can be stepped to from the one under its middle.
  auto fits = [&](double wx, double wz, const GridSpot& middle) {
    for (int cx = lo(wx); cx <= hi(wx); ++cx) {
      for (int cz = lo(wz); cz <= hi(wz); ++cz) {
        if ((cx != middle.x || cz != middle.z) && !moveSpot(world, middle, cx, cz, w.id)) return false;
      }
    }
    return true;
  };
  // In something already (a model placed on it): it may walk out.
  const bool stuck = !spotStandable(world, from, w.id) || !fits(w.position.x, w.position.z, from);
  auto canWalk = [&](double wx, double wz) {
    const int gx = gridColumn(wx), gz = gridColumn(wz);
    if (std::abs(gx - from.x) > 1 || std::abs(gz - from.z) > 1) return false;
    const std::optional<GridSpot> middle = gx == from.x && gz == from.z ? std::optional(from) : moveSpot(world, from, gx, gz, w.id);
    return middle && (stuck || fits(wx, wz, *middle));
  };
  if (canWalk(newX, newZ)) {
    w.position.x = newX;
    w.position.z = newZ;
  } else {
    if (canWalk(newX, w.position.z)) w.position.x = newX;
    if (canWalk(w.position.x, newZ)) w.position.z = newZ;
  }
  trackGridColumn(world, w);
}

}  // namespace bxbe
