#include "engine/world/ground.h"

#include <algorithm>
#include <cmath>

namespace bxbe {
namespace {


// Math.round, as JS rounds: halves up.
int jsRound(double v) { return static_cast<int>(std::floor(v + 0.5)); }

// Uphill, as (dx, dz).
std::array<int, 2> facingStep(Facing f) {
  switch (f) {
    case Facing::N: return {0, -1};
    case Facing::S: return {0, 1};
    case Facing::W: return {-1, 0};
    default: return {1, 0};
  }
}

double frac(int v36) { return v36 / 36.0; }

bool hasTreads(const Part& p) { return partShape(p) == Shape::Steps && partState(p) != 2; }  // three, two

}  // namespace

double slopeLevel(const Part& part, double fx, double fz) {
  const int rise = partState(part) + 1, y = atCell(part.at)[1];
  const auto [dx, dz] = facingStep(partFacing(part));
  const double u = std::min(1.0, std::max(0.0, (fx - 0.5) * dx + (fz - 0.5) * dz + 0.5));
  return (y + rise * u) * (1.0 / kGrid);  // times a third, as WebBXB: the golden levels match to the bit
}

TopPart topPartAt(const Block& block, double fx, double fz) {
  TopPart out;
  for (const Part& part : block.view()) {
    if (isSlope(part)) {
      const double l = slopeLevel(part, fx, fz);
      if (!out.top || l > *out.top) out = {l, &part};
      continue;
    }
    for (const Box36& b : partBoxes(part)) {
      if (fx >= frac(b[0]) && fx <= frac(b[1]) && fz >= frac(b[4]) && fz <= frac(b[5]) &&
          (!out.top || frac(b[3]) > *out.top)) {
        out = {frac(b[3]), &part};
      }
    }
  }
  return out;
}

double surfaceOr(const Block* block, double fx, double fz) {
  if (!block) return 0;
  if (const auto top = topPartAt(*block, fx, fz).top) return *top;
  const auto parts = block->view();
  if (std::any_of(parts.begin(), parts.end(), hasTreads)) return 0;
  return frac(blockSpan(*block)[1]);
}

const Part* partAt(const World& world, double wx, double wy, double wz) {
  const int c[3] = {jsRound(wx / kBlockMetres), jsRound(wy / kBlockMetres), jsRound(wz / kBlockMetres)};
  const Block* block = world.block(c[0], c[1], c[2]);
  if (!block) return nullptr;
  const double f[3] = {wx / kBlockMetres - c[0] + 0.5, wy / kBlockMetres - c[1] + 0.5, wz / kBlockMetres - c[2] + 0.5};
  for (const Part& part : block->view()) {
    const auto b = partGridBox(part);
    const double g = 1.0 / kGrid;  // times, as WebBXB divided its thirds: the golden tests match to the bit
    if (f[0] >= b[0] * g && f[0] < b[1] * g && f[1] >= b[2] * g && f[1] < b[3] * g && f[2] >= b[4] * g && f[2] < b[5] * g) {
      return &part;
    }
  }
  return nullptr;
}

bool isSolidAt(const World& world, double wx, double wy, double wz, double slopeClearance) {
  const int bx = jsRound(wx / kBlockMetres), by = jsRound(wy / kBlockMetres), bz = jsRound(wz / kBlockMetres);
  const Block* block = world.block(bx, by, bz);
  if (!block) return false;
  const double fx = wx / kBlockMetres - bx + 0.5, fy = wy / kBlockMetres - by + 0.5, fz = wz / kBlockMetres - bz + 0.5;
  for (const Part& part : block->view()) {
    if (isSlope(part)) {
      if (fy >= atCell(part.at)[1] * (1.0 / kGrid) && fy < slopeLevel(part, fx, fz) - slopeClearance) return true;
      continue;
    }
    for (const Box36& b : partBoxes(part)) {
      if (fx >= frac(b[0]) && fx < frac(b[1]) && fy >= frac(b[2]) && fy < frac(b[3]) && fz >= frac(b[4]) &&
          fz < frac(b[5])) {
        return true;
      }
    }
  }
  return false;
}

bool isStandable(const World& world, int x, int y, int z) {
  const Block* block = world.block(x, y, z);
  if (!block) return false;
  // Headroom: a whole block of air over the surface. The own cell is clear
  // over its span; the cell above must be air, or solid only from this one's
  // top up (a slab at the top over one at the bottom leaves 2 m). A slope
  // counts its high edge.
  const Block* above = world.block(x, y + 1, z);
  return !above || blockSpan(*above)[0] >= blockSpan(*block)[1];
}

double surfaceLevel(const World& world, int x, int y, int z) { return y + surfaceOr(world.block(x, y, z), 0.5, 0.5); }

std::optional<double> surfaceLevelAt(const World& world, int x, int y, int z, double fx, double fz) {
  const Block* block = world.block(x, y, z);
  if (!block) return std::nullopt;
  return y + surfaceOr(block, fx, fz);
}

std::optional<double> natureLevelAt(const World& world, int x, int y, int z, double fx, double fz) {
  const Block* block = world.block(x, y, z);
  if (!block) return std::nullopt;
  const TopPart t = topPartAt(*block, fx, fz);
  if (!t.top || !isNatureMaterial(t.part->material)) return std::nullopt;
  const Block* above = *t.top >= 1 ? world.block(x, y + 1, z) : nullptr;
  if (above && topPartAt(*above, fx, fz).top && blockSpan(*above)[0] <= 0) return std::nullopt;
  return y + *t.top;
}

double edgeLevel(const World& world, int x, int y, int z, int dx, int dz) {
  return y + surfaceOr(world.block(x, y, z), 0.5 + dx * 0.5, 0.5 + dz * 0.5);
}

double surfaceHeight(const World& world, int x, int y, int z) {
  return (surfaceLevel(world, x, y, z) - 0.5) * kBlockMetres;
}

double groundHeightAt(const World& world, const Cell& at, double wx, double wz) {
  const int bx = jsRound(wx / kBlockMetres), bz = jsRound(wz / kBlockMetres);
  int y = at.y;
  if (bx != at.x || bz != at.z) y = stepLevel(world, at.x, at.y, at.z, bx, bz).value_or(at.y);
  const Block* block = world.block(bx, y, bz);
  if (!block) return surfaceHeight(world, at.x, at.y, at.z);
  const double level = y + surfaceOr(block, wx / kBlockMetres - bx + 0.5, wz / kBlockMetres - bz + 0.5);
  return (level - 0.5) * kBlockMetres;
}

std::optional<int> stepLevel(const World& world, int x, int y, int z, int nx, int nz) {
  const int dx = (nx > x) - (nx < x), dz = (nz > z) - (nz < z);
  const double from = edgeLevel(world, x, y, z, dx, dz);
  std::optional<int> best;
  double bestD = INFINITY;
  for (int ny : {y, y + 1, y - 1}) {
    if (!isStandable(world, nx, ny, nz)) continue;
    const double d = std::abs(edgeLevel(world, nx, ny, nz, -dx, -dz) - from);
    if (d <= stepBlocks() && d < bestD) {
      best = ny;
      bestD = d;
    }
  }
  return best;
}

std::optional<int> columnTop(const World& world, int x, int z) {
  for (int y = kYMax; y >= kYMin; --y) {
    if (isStandable(world, x, y, z)) return y;
  }
  return std::nullopt;
}

std::optional<Cell> pickTile(const World& world, const Vec3& origin, const Vec3& dir, double maxMetres,
                             const std::function<bool(int, int, int)>& passes, Vec3* hitAt) {
  // Amanatides & Woo over block cells: cell c spans (c - 0.5 .. c + 0.5) x kBlockMetres.
  const double o[3] = {origin.x / kBlockMetres + 0.5, origin.y / kBlockMetres + 0.5, origin.z / kBlockMetres + 0.5};
  const double d[3] = {dir.x, dir.y, dir.z};
  int c[3], step[3];
  double next[3], delta[3];
  for (int a = 0; a < 3; ++a) {
    c[a] = static_cast<int>(std::floor(o[a]));
    step[a] = d[a] > 0 ? 1 : d[a] < 0 ? -1 : 0;
    delta[a] = step[a] ? kBlockMetres / std::abs(d[a]) : 1e300;
    next[a] = step[a] > 0 ? (c[a] + 1 - o[a]) * delta[a] : step[a] < 0 ? (o[a] - c[a]) * delta[a] : 1e300;
  }
  constexpr double kEps = 1e-6;
  double tEnter = 0;
  while (tEnter <= maxMetres) {
    const double tExit = std::min({next[0], next[1], next[2]});
    if (c[1] < kYMin && d[1] <= 0) break;
    if (c[1] <= kYMax + 1 && world.block(c[0], c[1], c[2]) && !(passes && passes(c[0], c[1], c[2])) &&
        isStandable(world, c[0], c[1], c[2])) {
      // Where the ray crosses the surface: at its level in the middle, then
      // at its level where that lands (a slope's plane).
      double level = surfaceLevel(world, c[0], c[1], c[2]);
      double t = 0;
      bool hit = false;
      for (int i = 0; i < 2 && d[1] < 0; ++i) {
        t = (origin.y - (level - 0.5) * kBlockMetres) / -d[1];
        const double fx = (origin.x + d[0] * t) / kBlockMetres - c[0] + 0.5;
        const double fz = (origin.z + d[2] * t) / kBlockMetres - c[2] + 0.5;
        hit = fx >= -kEps && fx <= 1 + kEps && fz >= -kEps && fz <= 1 + kEps;
        if (!hit) break;
        level = surfaceLevelAt(world, c[0], c[1], c[2], std::clamp(fx, 0.0, 1.0), std::clamp(fz, 0.0, 1.0)).value_or(level);
      }
      if (hit && t >= tEnter - kEps && t <= tExit + kEps) {
        if (hitAt) *hitAt = origin + dir * t;
        return Cell{c[0], c[1], c[2]};
      }
    }
    const int a = next[0] == tExit ? 0 : next[1] == tExit ? 1 : 2;
    c[a] += step[a];
    next[a] += delta[a];
    tEnter = tExit;
  }
  return std::nullopt;
}

std::array<double, 8> outlineHeights(const World& world, const Cell& tile, double half) {
  static constexpr int kRound[8][2] = {{-1, -1}, {0, -1}, {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}};
  const double middle = surfaceHeight(world, tile.x, tile.y, tile.z);
  std::array<double, 8> h{};
  for (int i = 0; i < 8; ++i) {
    const auto level = surfaceLevelAt(world, tile.x, tile.y, tile.z, 0.5 + kRound[i][0] * half, 0.5 + kRound[i][1] * half);
    h[i] = level ? (*level - 0.5) * kBlockMetres : middle;
  }
  return h;
}

}  // namespace bxbe
