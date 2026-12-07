#include "engine/world/interior.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

#include "engine/world/materials.h"

namespace bxbe {
namespace {

int64_t colKey(int x, int z) { return (static_cast<int64_t>(x + (1 << 20)) << 21) | static_cast<int64_t>(z + (1 << 20)); }

// A beam over an opening: across x or z at most two blocks through, with air
// past both ends at its height and the one below.
bool lintelAt(const World& w, int x, int y, int z) {
  for (const auto& [dx, dz] : {std::array<int, 2>{1, 0}, std::array<int, 2>{0, 1}}) {
    const auto end = [&](int s) {
      for (int k = 1; k <= 2; ++k) {
        if (!opaqueAt(w, x + dx * s * k, y, z + dz * s * k)) return k;
      }
      return 0;
    };
    const int a = end(1), b = end(-1);
    if (a && b && a + b <= 3 && !opaqueAt(w, x + dx * a, y - 1, z + dz * a) && !opaqueAt(w, x - dx * b, y - 1, z - dz * b)) {
      return true;
    }
  }
  return false;
}

// Which sides of the room a wall column closes: out past it, through any
// thickness, isn't the room, and in from it is - straight in through up to
// three blocks of wall, or diagonally at a corner.
int wallSides(int x, int z, const std::unordered_set<int64_t>& core, const std::unordered_set<int64_t>& wallCols) {
  int sides = 0;
  for (int bit = 0; bit < 4; ++bit) {
    const int dx = kSideDirs[bit][0], dz = kSideDirs[bit][1];
    int k = 1;
    while (k <= 3 && wallCols.contains(colKey(x + dx * k, z + dz * k))) ++k;
    if (core.contains(colKey(x + dx * k, z + dz * k))) continue;
    bool done = false;
    for (int j = 1; j <= 3; ++j) {
      const int64_t c = colKey(x - dx * j, z - dz * j);
      if (core.contains(c)) {
        sides |= 1 << bit;
        done = true;
        break;
      }
      if (!wallCols.contains(c)) break;
    }
    if (done) continue;
    if (k == 1 && (core.contains(colKey(x - dx + dz, z - dz + dx)) || core.contains(colKey(x - dx - dz, z - dz - dx)))) {
      sides |= 1 << bit;
    }
  }
  return sides;
}

}  // namespace

bool opaqueAt(const World& world, int x, int y, int z) {
  const Block* b = world.block(x, y, z);
  return b && !isGlassMaterial(b->first().material);
}

Cell interiorCell(const Vec3& feet) {
  return {static_cast<int>(std::floor(feet.x / kBlockMetres + 0.5)), static_cast<int>(std::floor(feet.y / kBlockMetres + 0.5 + 1e-3)),
          static_cast<int>(std::floor(feet.z / kBlockMetres + 0.5))};
}

Cell maskOrigin(const Cell& c) { return {c.x - kInteriorHalf[0], c.y - kInteriorHalf[1], c.z - kInteriorHalf[2]}; }

int maskIndex(const Cell& o, int x, int y, int z) {
  const auto [W, H, D] = kInteriorDims;
  const int i = x - o.x, j = y - o.y, k = z - o.z;
  if (i < 1 || j < 1 || k < 1 || i > W - 2 || j > H - 2 || k > D - 2) return -1;
  return i + W * (j + H * k);
}

std::optional<Interior> buildInterior(const World& w, const Cell& cell) {
  std::optional<int> roofY;
  for (int y = cell.y + 1; y <= cell.y + kRoofReach; ++y) {
    if (opaqueAt(w, cell.x, y, cell.z) && !lintelAt(w, cell.x, y, cell.z)) {
      roofY = y;
      break;
    }
  }
  if (!roofY) return std::nullopt;
  Interior in;
  in.origin = maskOrigin(cell);
  in.roofY = *roofY;
  const Cell& o = in.origin;
  const auto inMask = [&](int x, int z) { return maskIndex(o, x, cell.y, z) >= 0; };
  // The room first, then the roof over it: the building the player is in,
  // not every roof it touches (a terrace's are one connected sheet).
  //   covered   something opaque over the column, above head height
  //   passable  open at the player's height or one above (a window, a door's step)
  std::unordered_map<int64_t, bool> coveredMemo;
  const auto covered = [&](int x, int z) {
    auto [it, fresh] = coveredMemo.try_emplace(colKey(x, z), false);
    if (fresh) {
      for (int y = cell.y + 2; y <= cell.y + kRoofReach && !it->second; ++y) it->second = opaqueAt(w, x, y, z);
    }
    return it->second;
  };
  const auto passable = [&](int x, int z) { return !opaqueAt(w, x, cell.y, z) || !opaqueAt(w, x, cell.y + 1, z); };
  // The inside: filled from the player's column through covered, passable
  // columns; one with an uncovered side (the eaves, a door's step) fills but
  // spreads no further, but from the player's own, so a door's step leads in.
  std::unordered_set<int64_t> filled{colKey(cell.x, cell.z)}, core;
  std::vector<std::array<int, 2>> queue{{cell.x, cell.z}};
  std::vector<std::array<int, 2>> filledList{{cell.x, cell.z}};
  while (!queue.empty() && static_cast<int>(filled.size()) < kFillCap) {
    const auto [x, z] = queue.back();
    queue.pop_back();
    const bool edge = !std::all_of(kSideDirs.begin(), kSideDirs.end(), [&](const auto& d) { return covered(x + d[0], z + d[1]); });
    if (!edge) core.insert(colKey(x, z));
    if (edge && (x != cell.x || z != cell.z)) continue;
    for (const auto& d : kSideDirs) {
      const int nx = x + d[0], nz = z + d[1];
      const int64_t key = colKey(nx, nz);
      if (filled.contains(key) || !inMask(nx, nz) || !covered(nx, nz) || !passable(nx, nz)) continue;
      filled.insert(key);
      filledList.push_back({nx, nz});
      queue.push_back({nx, nz});
    }
  }
  if (core.empty()) return std::nullopt;  // under the eaves, outside
  // The building's columns: the room, out through its walls (up to three
  // thick, blocked at head height), then round those walls the corners and
  // the eaves (covered, at the building's edge: open beside it), not the
  // next building's room.
  std::unordered_set<int64_t> zone(filled.begin(), filled.end());
  std::vector<std::array<int, 2>> band;
  const auto wallAt = [&](int x, int z) { return opaqueAt(w, x, cell.y + 1, z); };
  const auto atEdge = [&](int x, int z) {
    return std::any_of(kSideDirs.begin(), kSideDirs.end(), [&](const auto& d) { return !covered(x + d[0], z + d[1]); });
  };
  for (const auto& [fx, fz] : filledList) {
    for (const auto& d : kSideDirs) {
      int x = fx + d[0], z = fz + d[1];
      std::vector<std::array<int, 2>> walked;
      for (int k = 0; k < 3 && inMask(x, z) && !zone.contains(colKey(x, z)) && wallAt(x, z); ++k) {
        walked.push_back({x, z});
        x += d[0], z += d[1];
      }
      // Past a thick wall only if it comes out of the building (not into the next one's room).
      if (walked.size() > 1 && covered(x, z) && !atEdge(x, z)) walked.resize(1);
      for (const auto& c : walked) {
        zone.insert(colKey(c[0], c[1]));
        band.push_back(c);
      }
    }
  }
  // The corners: walls beside the band and diagonal to the room (no
  // further: past them is the next building's wall).
  const auto byRoom = [&](int x, int z) {
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dz = -1; dz <= 1; ++dz) {
        if (filled.contains(colKey(x + dx, z + dz))) return true;
      }
    }
    return false;
  };
  const size_t straight = band.size();
  for (size_t i = 0; i < straight; ++i) {
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dz = -1; dz <= 1; ++dz) {
        const int x = band[i][0] + dx, z = band[i][1] + dz;
        if (inMask(x, z) && !zone.contains(colKey(x, z)) && wallAt(x, z) && byRoom(x, z)) {
          zone.insert(colKey(x, z));
          band.push_back({x, z});
        }
      }
    }
  }
  for (const auto& [bx, bz] : band) {
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dz = -1; dz <= 1; ++dz) {
        const int x = bx + dx, z = bz + dz;
        if (inMask(x, z) && !zone.contains(colKey(x, z)) && !wallAt(x, z) && covered(x, z) && atEdge(x, z)) {
          zone.insert(colKey(x, z));
        }
      }
    }
  }
  // The roof: connected opaque blocks at or above its height, over the building's columns.
  std::unordered_set<int> inRoof;
  std::unordered_map<int64_t, int> cols;  // column -> its lowest roof cell
  std::vector<std::array<int, 3>> stack{{cell.x, *roofY, cell.z}};
  inRoof.insert(maskIndex(o, cell.x, *roofY, cell.z));
  constexpr int kSteps[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  while (!stack.empty() && static_cast<int>(in.roof.size()) < kFillCap) {
    const auto [x, y, z] = stack.back();
    stack.pop_back();
    in.roof.push_back(maskIndex(o, x, y, z));
    auto [it, fresh] = cols.try_emplace(colKey(x, z), y);
    if (!fresh) it->second = std::min(it->second, y);
    for (const auto& s : kSteps) {
      const int nx = x + s[0], ny = y + s[1], nz = z + s[2];
      if (ny < *roofY || !zone.contains(colKey(nx, nz))) continue;
      const int i = maskIndex(o, nx, ny, nz);
      if (i < 0 || inRoof.contains(i) || !opaqueAt(w, nx, ny, nz)) continue;
      inRoof.insert(i);
      stack.push_back({nx, ny, nz});
    }
  }
  // The walls: in the building's columns, above the stub, below the roof.
  int top = *roofY;
  for (const auto& [k, y] : cols) top = std::max(top, y);
  std::unordered_set<int64_t> wallCols;
  for (const int64_t ck : zone) {
    const int x = static_cast<int>(ck >> 21) - (1 << 20), z = static_cast<int>(ck & ((1 << 21) - 1)) - (1 << 20);
    const auto c = cols.find(ck);
    const int ceiling = c != cols.end() ? c->second : top;
    for (int y = cell.y + 1; y < ceiling; ++y) {
      const int i = maskIndex(o, x, y, z);
      if (i >= 0 && !inRoof.contains(i) && opaqueAt(w, x, y, z)) {
        in.walls.push_back({i, x, z, 0});
        wallCols.insert(ck);
      }
    }
  }
  std::unordered_set<int64_t> insideSet;
  for (const auto& [x, z] : filledList) {
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dz = -1; dz <= 1; ++dz) {
        if (insideSet.insert(colKey(x + dx, z + dz)).second) in.inside.push_back({x + dx, z + dz});
      }
    }
  }
  // The room's floor: the fill less the columns walls stand in (a window's, a door's).
  std::unordered_set<int64_t> floor;
  for (const int64_t k : core) {
    if (!wallCols.contains(k)) floor.insert(k);
  }
  std::unordered_map<int64_t, int> sidesOf;
  for (Interior::Wall& wall : in.walls) {
    const int64_t k = colKey(wall.x, wall.z);
    auto [it, fresh] = sidesOf.try_emplace(k, 0);
    if (fresh) it->second = wallSides(wall.x, wall.z, floor, wallCols);
    wall.sides = it->second;
  }
  return in;
}

std::unordered_map<int, double> interiorTargets(const Interior* in, double aheadX, double aheadZ, bool walls) {
  std::unordered_map<int, double> out;
  if (!in) return out;
  for (int i : in->roof) out[i] = 1;
  if (!walls) return out;
  int facing = 0;
  for (int bit = 0; bit < 4; ++bit) {
    if (-(kSideDirs[bit][0] * aheadX + kSideDirs[bit][1] * aheadZ) > kFacingCos) facing |= 1 << bit;
  }
  for (const auto& wall : in->walls) {
    if (wall.sides & facing) out[wall.i] = 1;
  }
  return out;
}

bool easeCells(std::unordered_map<int, double>& values, const std::unordered_map<int, double>& targets, double dt) {
  const double step = dt / kCellEase;
  bool moved = false;
  for (const auto& [i, t] : targets) {
    if (values.try_emplace(i, 0.0).second) moved = true;
  }
  for (auto it = values.begin(); it != values.end();) {
    const auto t = targets.find(it->first);
    const double target = t == targets.end() ? 0.0 : t->second, v = it->second;
    const double n = target > v ? std::min(target, v + step) : std::max(target, v - step);
    if (n != v) moved = true;
    if (n <= 0 && target == 0) {
      it = values.erase(it);
    } else {
      it->second = n;
      ++it;
    }
  }
  return moved;
}

std::unordered_map<int, double> rekeyCells(const std::unordered_map<int, double>& values, const Cell& a, const Cell& b) {
  const auto [W, H, D] = kInteriorDims;
  std::unordered_map<int, double> out;
  for (const auto& [i, v] : values) {
    const int x = i % W, y = (i / W) % H, z = i / (W * H);
    const int j = maskIndex(b, a.x + x, a.y + y, a.z + z);
    if (j >= 0) out[j] = v;
  }
  return out;
}

}  // namespace bxbe
