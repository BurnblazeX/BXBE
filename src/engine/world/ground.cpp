#include "engine/world/ground.h"

#include <algorithm>
#include <cmath>

namespace bxbe {
namespace {

constexpr double G = 1.0 / kGrid;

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
  return (y + rise * u) * G;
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

bool isSolidAt(const World& world, double wx, double wy, double wz, double slopeClearance) {
  const int bx = jsRound(wx / kBlockMetres), by = jsRound(wy / kBlockMetres), bz = jsRound(wz / kBlockMetres);
  const Block* block = world.block(bx, by, bz);
  if (!block) return false;
  const double fx = wx / kBlockMetres - bx + 0.5, fy = wy / kBlockMetres - by + 0.5, fz = wz / kBlockMetres - bz + 0.5;
  for (const Part& part : block->view()) {
    if (isSlope(part)) {
      if (fy >= atCell(part.at)[1] * G && fy < slopeLevel(part, fx, fz) - slopeClearance) return true;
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
    if (d <= kStepBlocks && d < bestD) {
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

}  // namespace bxbe
