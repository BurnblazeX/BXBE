#include "engine/world/interior.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "engine/world/materials.h"

namespace bxbe {
namespace {

// A beam over an opening: across x or z at most two blocks through, with air
// past both ends at its height and the one below.
// (opaque(x, y, z): whether the tile has opaque cells.)
template <class Opaque>
bool lintelAt(const Opaque& opaqueAt, int x, int y, int z) {
  for (const auto& [dx, dz] : {std::array<int, 2>{1, 0}, std::array<int, 2>{0, 1}}) {
    const auto end = [&](int s) {
      for (int k = 1; k <= 2; ++k) {
        if (!opaqueAt(x + dx * s * k, y, z + dz * s * k)) return k;
      }
      return 0;
    };
    const int a = end(1), b = end(-1);
    if (a && b && a + b <= 3 && !opaqueAt(x + dx * a, y - 1, z + dz * a) && !opaqueAt(x - dx * b, y - 1, z - dz * b)) {
      return true;
    }
  }
  return false;
}

// Which sides of the room a wall column closes: out past it, through any
// thickness, isn't the room, and in from it is - straight in through up to
// three blocks of wall, or diagonally at a corner.
template <class Core, class Wall>
int wallSides(int x, int z, const Core& core, const Wall& wallCol) {
  int sides = 0;
  for (int bit = 0; bit < 4; ++bit) {
    const int dx = kSideDirs[bit][0], dz = kSideDirs[bit][1];
    int k = 1;
    while (k <= 3 && wallCol(x + dx * k, z + dz * k)) ++k;
    if (core(x + dx * k, z + dz * k)) continue;
    bool done = false;
    for (int j = 1; j <= 3; ++j) {
      const int cx = x - dx * j, cz = z - dz * j;
      if (core(cx, cz)) {
        sides |= 1 << bit;
        done = true;
        break;
      }
      if (!wallCol(cx, cz)) break;
    }
    if (done) continue;
    if (k == 1 && (core(x - dx + dz, z - dz + dx) || core(x - dx - dz, z - dz - dx))) {
      sides |= 1 << bit;
    }
  }
  return sides;
}

}  // namespace

GridCells opaqueCells(const Block& b) {
  GridCells cells;
  for (const Part& p : b.view()) {
    if (!isGlassMaterial(p.material) && !isLeavesMaterial(p.material)) cells |= partTakenCells(p);
  }
  return cells;
}

GridCells opaqueCells(const World& world, int x, int y, int z) {
  const Block* b = world.block(x, y, z);
  return b ? opaqueCells(*b) : GridCells{};
}

bool opaqueAt(const World& world, int x, int y, int z) { return opaqueCells(world, x, y, z).any(); }

namespace {
// Whether cells seen along axis a (0 x, 1 y, 2 z) cover the whole tile face.
bool coversAlong(const GridCells& cells, int a) {
  for (int i = 0; i < kGrid; ++i) {
    for (int j = 0; j < kGrid; ++j) {
      bool any = false;
      for (int k = 0; k < kGrid && !any; ++k) {
        const int c[3] = {a == 0 ? k : i, a == 1 ? k : a == 0 ? i : j, a == 2 ? k : j};
        any = cells.test(static_cast<size_t>(cellAt(c[0], c[1], c[2])));
      }
      if (!any) return false;
    }
  }
  return true;
}
}  // namespace

bool wallAt(const World& world, int x, int y, int z) {
  const GridCells c = opaqueCells(world, x, y, z);
  return c.any() && (coversAlong(c, 0) || coversAlong(c, 2));
}

bool roofAt(const World& world, int x, int y, int z) {
  const GridCells c = opaqueCells(world, x, y, z);
  return c.any() && coversAlong(c, 1);
}

Cell interiorCell(const Vec3& feet) {
  return {static_cast<int>(std::floor(feet.x / kBlockMetres + 0.5)), static_cast<int>(std::floor(feet.y / kBlockMetres + 0.5 + 1e-3)),
          static_cast<int>(std::floor(feet.z / kBlockMetres + 0.5))};
}

std::array<int, 2> interiorSpot(const Vec3& feet) {
  return {static_cast<int>(std::floor((feet.x / kBlockMetres + 0.5) * kGrid)),
          static_cast<int>(std::floor((feet.z / kBlockMetres + 0.5) * kGrid))};
}

Cell maskOrigin(const Cell& c) { return {c.x - kInteriorHalf[0], c.y - kInteriorHalf[1], c.z - kInteriorHalf[2]}; }

int maskIndex(const Cell& o, int x, int y, int z) {
  const auto [W, H, D] = kInteriorDims;
  const int i = x - o.x, j = y - o.y, k = z - o.z;
  if (i < 1 || j < 1 || k < 1 || i > W - 2 || j > H - 2 || k > D - 2) return -1;
  return i + W * (j + H * k);
}

std::optional<Interior> buildInterior(const World& w, const Cell& cell, std::optional<std::array<int, 2>> spotAt) {
  // The room is found on Grid columns (tile x kGrid + cell), so a wall a Grid
  // cell thick bounds it and the player's own column has the roof over it;
  // what lifts is still whole tiles. On whole blocks it's WebBXB's, tile for
  // tile: each test reaches a tile (kGrid columns) as WebBXB's reached one.
  const int G = kGrid;
  const auto [W, H, D] = kInteriorDims;
  const int GW = W * G, GD = D * G;
  const std::array<int, 2> spot = spotAt ? *spotAt : std::array<int, 2>{cell.x * G + G / 2, cell.z * G + G / 2};
  const auto floorDiv = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  std::unordered_map<const Block*, GridCells> memo;
  memo.reserve(1024);
  const auto cellsAt = [&](int x, int y, int z) -> GridCells {
    const Block* b = w.block(x, y, z);
    if (!b) return {};
    auto [it, fresh] = memo.try_emplace(b);
    if (fresh) it->second = opaqueCells(*b);
    return it->second;
  };
  const auto colHas = [](const GridCells& c, int i, int k) {
    for (int j = 0; j < kGrid; ++j) {
      if (c.test(static_cast<size_t>(cellAt(i, j, k)))) return true;
    }
    return false;
  };
  // The roof: the first opaque cell over the player's column that isn't in a lintel.
  const auto opaque = [&](int x, int y, int z) { return cellsAt(x, y, z).any(); };
  std::array<int8_t, kRoofReach + 1> lintel;  // per height over the player's tile, -1 not asked yet
  lintel.fill(-1);
  const auto roofOver = [&](int si, int sk) -> std::optional<int> {
    for (int y = cell.y + 1; y <= cell.y + kRoofReach; ++y) {
      if (!colHas(cellsAt(cell.x, y, cell.z), si, sk)) continue;
      int8_t& l = lintel[static_cast<size_t>(y - cell.y)];
      if (l < 0) l = lintelAt(opaque, cell.x, y, cell.z) ? 1 : 0;
      if (!l) return y;
    }
    return std::nullopt;
  };
  const std::optional<int> roofY =
      roofOver(std::clamp(spot[0] - cell.x * G, 0, G - 1), std::clamp(spot[1] - cell.z * G, 0, G - 1));
  if (!roofY) return std::nullopt;
  Interior in;
  in.origin = maskOrigin(cell);
  in.roofY = *roofY;
  const Cell& o = in.origin;
  // Each Grid column's facts, a tile column at a time:
  //   covered   something opaque over it, above head height
  //   passable  open at the player's height or one above (a window, a door's step)
  //   wall      something opaque in it at head height
  enum : uint8_t { kKnown = 1, kCovered = 2, kPassable = 4, kWall = 8 };
  std::vector<uint8_t> facts(static_cast<size_t>(GW) * GD, 0);
  const auto colIndex = [&](int gx, int gz) -> int {
    const int i = gx - o.x * G, k = gz - o.z * G;
    return i < 0 || k < 0 || i >= GW || k >= GD ? -1 : i + GW * k;
  };
  const auto fact = [&](int gx, int gz) -> uint8_t {
    const int ci = colIndex(gx, gz);
    if (ci < 0) return 0;
    if (!(facts[static_cast<size_t>(ci)] & kKnown)) {
      const int x = floorDiv(gx, G), z = floorDiv(gz, G);
      const GridCells low = cellsAt(x, cell.y, z), mid = cellsAt(x, cell.y + 1, z);
      std::array<bool, kMaxGridCells> cover{};
      int left = G * G;
      for (int y = cell.y + 2; y <= cell.y + kRoofReach && left > 0; ++y) {
        const GridCells c = cellsAt(x, y, z);
        if (c.none()) continue;
        for (int k = 0; k < G; ++k) {
          for (int i = 0; i < G; ++i) {
            if (!cover[static_cast<size_t>(i + G * k)] && colHas(c, i, k)) cover[static_cast<size_t>(i + G * k)] = true, --left;
          }
        }
      }
      for (int k = 0; k < G; ++k) {
        for (int i = 0; i < G; ++i) {
          const int at = colIndex(x * G + i, z * G + k);
          if (at < 0) continue;
          uint8_t f = kKnown;
          if (cover[static_cast<size_t>(i + G * k)]) f |= kCovered;
          if (!colHas(low, i, k) || !colHas(mid, i, k)) f |= kPassable;
          if (colHas(mid, i, k)) f |= kWall;
          facts[static_cast<size_t>(at)] = f;
        }
      }
    }
    return facts[static_cast<size_t>(ci)];
  };
  const auto covered = [&](int gx, int gz) { return (fact(gx, gz) & kCovered) != 0; };
  const auto wallAbove = [&](int gx, int gz) { return (fact(gx, gz) & kWall) != 0; };
  const auto inMask = [&](int gx, int gz) { return maskIndex(o, floorDiv(gx, G), cell.y, floorDiv(gz, G)) >= 0; };
  // At the building's edge: something uncovered within a tile along a side,
  // short of a wall (a wall a Grid cell thick inside the edge tile shields).
  const auto atEdge = [&](int gx, int gz) {
    for (const auto& d : kSideDirs) {
      for (int s = 1; s <= G; ++s) {
        const uint8_t f = fact(gx + d[0] * s, gz + d[1] * s);
        if (!(f & kCovered)) return true;
        if (!(f & kPassable)) break;
      }
    }
    return false;
  };
  const auto playerTile = [&](int gx, int gz) { return floorDiv(gx, G) == cell.x && floorDiv(gz, G) == cell.z; };
  std::vector<uint8_t> filled(facts.size(), 0), core(facts.size(), 0), zone(facts.size(), 0);
  const auto at = [&](std::vector<uint8_t>& v, int gx, int gz) -> uint8_t& { return v[static_cast<size_t>(colIndex(gx, gz))]; };
  // The inside: filled from the player's column through covered, passable
  // columns; one at the edge (the eaves, a door's step) fills but spreads no
  // further, but in the player's own tile, so a door's step leads in.
  std::vector<std::array<int, 2>> queue{spot}, filledList{spot};
  at(filled, spot[0], spot[1]) = 1;
  bool anyCore = false;
  std::array<int, 2> lo = spot, hi = spot;  // the fill's bounds
  const int cap = kFillCap * G * G;
  while (!queue.empty() && static_cast<int>(filledList.size()) < cap) {
    const auto [x, z] = queue.back();
    queue.pop_back();
    const bool edge = atEdge(x, z);
    if (!edge) at(core, x, z) = 1, anyCore = true;
    if (edge && !playerTile(x, z)) continue;
    for (const auto& d : kSideDirs) {
      const int nx = x + d[0], nz = z + d[1];
      if (!inMask(nx, nz) || at(filled, nx, nz)) continue;
      const uint8_t f = fact(nx, nz);
      if (!(f & kCovered) || !(f & kPassable)) continue;
      at(filled, nx, nz) = 1;
      filledList.push_back({nx, nz});
      lo = {std::min(lo[0], nx), std::min(lo[1], nz)}, hi = {std::max(hi[0], nx), std::max(hi[1], nz)};
      queue.push_back({nx, nz});
    }
  }
  if (!anyCore) return std::nullopt;  // under the eaves, outside
  // The fill's set doesn't hang on where it started, among the columns that
  // spread (in the player's tile all do) and that the fill could enter
  // (covered, passable: the seed too, else it's reached from nowhere else):
  // each reaches the others back. So a build from any such column of the
  // player's tile under the same roof height is this one (the fill in x then
  // z order, so the walk out through the walls goes the same way whatever its start).
  filledList.clear();
  for (int x = lo[0]; x <= hi[0]; ++x) {
    for (int z = lo[1]; z <= hi[1]; ++z) {
      if (at(filled, x, z)) filledList.push_back({x, z});
    }
  }
  const uint8_t seedFact = fact(spot[0], spot[1]);
  const bool exact = queue.empty() && (seedFact & kCovered) && (seedFact & kPassable);
  if (exact) {
    for (int k = 0; k < G; ++k) {
      for (int i = 0; i < G; ++i) {
        const int gx = cell.x * G + i, gz = cell.z * G + k;
        const uint8_t f = fact(gx, gz);
        if (gx == spot[0] && gz == spot[1]) {
          in.same.push_back({gx, gz});
        } else if (at(filled, gx, gz) && (f & kCovered) && (f & kPassable) && roofOver(i, k) == roofY) {
          in.same.push_back({gx, gz});
        }
      }
    }
  } else {
    in.same.push_back(spot);
  }
  // The building's columns: the room, out through its walls (up to three
  // tiles thick, blocked at head height), then round those walls the corners
  // and the eaves (covered, at the building's edge: open beside it), not the
  // next building's room.
  std::vector<std::array<int, 2>> zoneList = filledList;
  for (const auto& [x, z] : filledList) at(zone, x, z) = 1;
  std::vector<std::array<int, 2>> band;
  for (const auto& [fx, fz] : filledList) {
    for (const auto& d : kSideDirs) {
      int x = fx + d[0], z = fz + d[1];
      std::vector<std::array<int, 2>> walked;
      for (int k = 0; k < 3 * G && inMask(x, z) && !at(zone, x, z) && wallAbove(x, z); ++k) {
        walked.push_back({x, z});
        x += d[0], z += d[1];
      }
      // Past a thick wall only if it comes out of the building (not into the
      // next one's room): else just the first wall's tile (a pane at its far
      // side: the pane alone, not the next building's wall behind it).
      if (static_cast<int>(walked.size()) > G && covered(x, z) && !atEdge(x, z)) {
        const int tx = floorDiv(walked[0][0], G), tz = floorDiv(walked[0][1], G);
        size_t keep = 0;
        while (keep < walked.size() && floorDiv(walked[keep][0], G) == tx && floorDiv(walked[keep][1], G) == tz) ++keep;
        walked.resize(keep);
      }
      for (const auto& c : walked) {
        at(zone, c[0], c[1]) = 1;
        band.push_back(c);
        zoneList.push_back(c);
      }
    }
  }
  // The corners: walls beside the band and diagonal to the room (no
  // further: past them is the next building's wall).
  const auto byRoom = [&](int x, int z) {
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dz = -1; dz <= 1; ++dz) {
        if (colIndex(x + dx, z + dz) >= 0 && at(filled, x + dx, z + dz)) return true;
      }
    }
    return false;
  };
  const size_t straight = band.size();
  for (size_t i = 0; i < straight; ++i) {
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dz = -1; dz <= 1; ++dz) {
        const int x = band[i][0] + dx, z = band[i][1] + dz;
        if (inMask(x, z) && !at(zone, x, z) && wallAbove(x, z) && byRoom(x, z)) {
          at(zone, x, z) = 1;
          band.push_back({x, z});
          zoneList.push_back({x, z});
        }
      }
    }
  }
  for (const auto& [bx, bz] : band) {
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dz = -1; dz <= 1; ++dz) {
        const int x = bx + dx, z = bz + dz;
        if (inMask(x, z) && !at(zone, x, z) && !wallAbove(x, z) && covered(x, z) && atEdge(x, z)) {
          at(zone, x, z) = 1;
          zoneList.push_back({x, z});
        }
      }
    }
  }
  // Onto tiles, flags a mask column each: a tile is the building's, filled or
  // the room's core if any of its columns is.
  enum : uint8_t { kZone = 1, kFilled = 2, kCore = 4, kWallCol = 8, kFloor = 16, kInside = 32 };
  std::vector<uint8_t> tiles(static_cast<size_t>(W) * D, 0);
  const auto tileAt = [&](int x, int z) -> int {
    const int i = x - o.x, k = z - o.z;
    return i < 0 || k < 0 || i >= W || k >= D ? -1 : i + W * k;
  };
  const auto tileHas = [&](int x, int z, uint8_t flag) {
    const int t = tileAt(x, z);
    return t >= 0 && (tiles[static_cast<size_t>(t)] & flag) != 0;
  };
  std::vector<int> zoneTiles;
  std::vector<std::array<int, 2>> filledTiles;
  for (const auto& [gx, gz] : zoneList) {
    const int x = floorDiv(gx, G), z = floorDiv(gz, G);
    uint8_t& t = tiles[static_cast<size_t>(tileAt(x, z))];
    if (!(t & kZone)) t |= kZone, zoneTiles.push_back(tileAt(x, z));
    if (at(filled, gx, gz) && !(t & kFilled)) t |= kFilled, filledTiles.push_back({x, z});
    if (at(core, gx, gz)) t |= kCore;
  }
  std::sort(zoneTiles.begin(), zoneTiles.end());
  std::sort(filledTiles.begin(), filledTiles.end(), [](const auto& a, const auto& b) { return a[1] != b[1] ? a[1] < b[1] : a[0] < b[0]; });
  // The roof: connected opaque blocks at or above its height, over the building's columns.
  const size_t cells = static_cast<size_t>(W) * H * D;
  std::vector<uint8_t> inRoof(cells, 0);
  constexpr int kNoRoof = std::numeric_limits<int>::max();
  std::vector<int> lowest(static_cast<size_t>(W) * D, kNoRoof);  // a mask column's lowest roof cell
  int top = *roofY;
  std::vector<std::array<int, 3>> stack{{cell.x, *roofY, cell.z}};
  inRoof[static_cast<size_t>(maskIndex(o, cell.x, *roofY, cell.z))] = 1;
  constexpr int kSteps[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  while (!stack.empty() && static_cast<int>(in.roof.size()) < kFillCap) {
    const auto [x, y, z] = stack.back();
    stack.pop_back();
    in.roof.push_back(maskIndex(o, x, y, z));
    int& low = lowest[static_cast<size_t>(tileAt(x, z))];
    low = std::min(low, y);
    for (const auto& s : kSteps) {
      const int nx = x + s[0], ny = y + s[1], nz = z + s[2];
      if (ny < *roofY || !tileHas(nx, nz, kZone)) continue;
      const int i = maskIndex(o, nx, ny, nz);
      if (i < 0 || inRoof[static_cast<size_t>(i)] || !cellsAt(nx, ny, nz).any()) continue;
      inRoof[static_cast<size_t>(i)] = 1;
      stack.push_back({nx, ny, nz});
    }
  }
  for (const int low : lowest) {
    if (low != kNoRoof) top = std::max(top, low);
  }
  // The walls: in the building's columns, above the stub, below the roof.
  for (const int t : zoneTiles) {
    const int x = o.x + t % W, z = o.z + t / W;
    const int low = lowest[static_cast<size_t>(t)];
    const int ceiling = low != kNoRoof ? low : top;
    for (int y = cell.y + 1; y < ceiling; ++y) {
      const int i = maskIndex(o, x, y, z);
      if (i >= 0 && !inRoof[static_cast<size_t>(i)] && cellsAt(x, y, z).any()) {
        in.walls.push_back({i, x, z, 0});
        tiles[static_cast<size_t>(t)] |= kWallCol;
      }
    }
  }
  for (const auto& [x, z] : filledTiles) {
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dz = -1; dz <= 1; ++dz) {
        const int t = tileAt(x + dx, z + dz);
        if (t >= 0 && !(tiles[static_cast<size_t>(t)] & kInside)) {
          tiles[static_cast<size_t>(t)] |= kInside;
          in.inside.push_back({x + dx, z + dz});
        }
      }
    }
  }
  // The room's floor: the fill less the columns walls stand in (a window's, a door's).
  for (uint8_t& t : tiles) {
    if ((t & kCore) && !(t & kWallCol)) t |= kFloor;
  }
  const auto floorAt = [&](int x, int z) { return tileHas(x, z, kFloor); };
  const auto wallColAt = [&](int x, int z) { return tileHas(x, z, kWallCol); };
  std::vector<int8_t> sidesOf(static_cast<size_t>(W) * D, -1);
  for (Interior::Wall& wall : in.walls) {
    int8_t& sides = sidesOf[static_cast<size_t>(tileAt(wall.x, wall.z))];
    if (sides < 0) sides = static_cast<int8_t>(wallSides(wall.x, wall.z, floorAt, wallColAt));
    wall.sides = sides;
  }
  // Where Bob can walk into another tile and find this same interior, moved
  // with its mask (movedInterior). With no edge column in the player's tile
  // or the one it goes to (every filled column of both the room's core), the
  // fill spreads from the same columns whichever starts it; a margin round
  // the building keeps either mask from clipping what's found.
  if (exact && !zoneTiles.empty()) {
    std::vector<uint8_t> mixed(static_cast<size_t>(W) * D, 0);  // a tile with a filled edge column
    for (const auto& [gx, gz] : filledList) {
      if (!at(core, gx, gz)) mixed[static_cast<size_t>(tileAt(floorDiv(gx, G), floorDiv(gz, G)))] = 1;
    }
    int x0 = W, z0 = D, x1 = -1, z1 = -1;
    for (const int t : zoneTiles) x0 = std::min(x0, t % W), x1 = std::max(x1, t % W), z0 = std::min(z0, t / W), z1 = std::max(z1, t / W);
    in.reach = {o.x + x0, o.z + z0, o.x + x1, o.z + z1};
    if (!mixed[static_cast<size_t>(tileAt(cell.x, cell.z))] && x0 - kMoveMargin >= 1 && z0 - kMoveMargin >= 1 &&
        x1 + kMoveMargin <= W - 2 && z1 + kMoveMargin <= D - 2) {
      for (const auto& [gx, gz] : filledList) {
        if (!mixed[static_cast<size_t>(tileAt(floorDiv(gx, G), floorDiv(gz, G)))]) in.movable.push_back({gx, gz});
      }
    }
  }
  return in;
}

std::optional<Interior> movedInterior(const World& w, const Interior& from, const Cell& cell, const std::array<int, 2>& spot) {
  const int G = kGrid;
  const auto [W, H, D] = kInteriorDims;
  if (cell.y != from.origin.y + kInteriorHalf[1]) return std::nullopt;
  if (from.movable.empty()) return std::nullopt;
  if (!std::binary_search(from.movable.begin(), from.movable.end(), spot)) return std::nullopt;
  if (spot[0] < cell.x * G || spot[0] >= (cell.x + 1) * G || spot[1] < cell.z * G || spot[1] >= (cell.z + 1) * G) return std::nullopt;
  const Cell o = maskOrigin(cell);
  if (from.reach[0] - o.x - kMoveMargin < 1 || from.reach[1] - o.z - kMoveMargin < 1 ||
      from.reach[2] - o.x + kMoveMargin > W - 2 || from.reach[3] - o.z + kMoveMargin > D - 2) {
    return std::nullopt;
  }
  // The same roof: the first one over the column at its height, and in the roof found (its fill reaches the same).
  const int r = maskIndex(from.origin, cell.x, from.roofY, cell.z);
  if (r < 0 || std::find(from.roof.begin(), from.roof.end(), r) == from.roof.end()) return std::nullopt;
  std::array<int8_t, kRoofReach + 1> lintel;
  lintel.fill(-1);
  const auto opaque = [&](int x, int y, int z) { return opaqueAt(w, x, y, z); };
  const auto roofOver = [&](int si, int sk) -> std::optional<int> {
    for (int y = cell.y + 1; y <= cell.y + kRoofReach; ++y) {
      const GridCells c = opaqueCells(w, cell.x, y, cell.z);
      bool has = false;
      for (int j = 0; j < G && !has; ++j) has = c.test(static_cast<size_t>(cellAt(si, j, sk)));
      if (!has) continue;
      int8_t& l = lintel[static_cast<size_t>(y - cell.y)];
      if (l < 0) l = lintelAt(opaque, cell.x, y, cell.z) ? 1 : 0;
      if (!l) return y;
    }
    return std::nullopt;
  };
  if (roofOver(spot[0] - cell.x * G, spot[1] - cell.z * G) != from.roofY) return std::nullopt;
  // Its mask stays where it was: the building is inside it with the margin.
  Interior in = from;
  in.same.clear();
  for (int k = 0; k < G; ++k) {
    for (int i = 0; i < G; ++i) {
      const std::array<int, 2> c{cell.x * G + i, cell.z * G + k};
      if (c == spot || (std::binary_search(from.movable.begin(), from.movable.end(), c) && roofOver(i, k) == from.roofY)) {
        in.same.push_back(c);
      }
    }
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
