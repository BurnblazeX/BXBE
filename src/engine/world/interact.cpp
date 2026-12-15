#include "engine/world/interact.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "engine/world/world.h"

namespace bxbe {

namespace {

// Whether the cubes fill the box round them, no gap (cut on their own edges).
bool fillsItsBox(const std::vector<const ModelCube*>& cubes) {
  std::array<std::vector<int>, 3> cuts;
  for (const ModelCube* c : cubes) {
    for (int a = 0; a < 3; ++a) cuts[a].push_back(c->min[a]), cuts[a].push_back(c->max[a]);
  }
  for (auto& v : cuts) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    if (v.size() > 17) return false;  // too many pieces to bother
  }
  for (size_t i = 0; i + 1 < cuts[0].size(); ++i) {
    for (size_t j = 0; j + 1 < cuts[1].size(); ++j) {
      for (size_t k = 0; k + 1 < cuts[2].size(); ++k) {
        const int p[3] = {cuts[0][i], cuts[1][j], cuts[2][k]};
        const bool in = std::any_of(cubes.begin(), cubes.end(), [&](const ModelCube* c) {
          return c->min[0] <= p[0] && p[0] < c->max[0] && c->min[1] <= p[1] && p[1] < c->max[1] && c->min[2] <= p[2] &&
                 p[2] < c->max[2];
        });
        if (!in) return false;
      }
    }
  }
  return true;
}

std::optional<InteractTarget> targetOf(const PlacedModel& p, const ModelLibrary& library, const Vec3* chest) {
  const ModelUse* use = library.use(p.name);
  if (!use || p.cubes.empty()) return std::nullopt;
  InteractTarget t;
  t.row = p.row;
  t.block = {p.block[0], p.block[1], p.block[2]};
  t.name = p.name;
  t.becomes = use->becomes;
  t.prompt = use->prompt;
  double best = std::numeric_limits<double>::infinity();
  std::vector<const ModelCube*> solid;
  for (const ModelCube& c : p.cubes) {
    // Planes (a flame) left out: the outline goes round the body (a torch's
    // stem, and its light source lit).
    if (c.min[0] < c.max[0] && c.min[1] < c.max[1] && c.min[2] < c.max[2]) solid.push_back(&c);
    if (!chest) continue;
    // The chest to the cube's nearest point.
    const double at[3] = {chest->x / kModelTexelMetres, chest->y / kModelTexelMetres, chest->z / kModelTexelMetres};
    double d2 = 0;
    for (int a = 0; a < 3; ++a) {
      const double d = std::max({c.min[a] - at[a], 0.0, at[a] - c.max[a]});
      d2 += d * d;
    }
    best = std::min(best, std::sqrt(d2) * kModelTexelMetres);
  }
  t.distance = chest ? best : 0;
  const auto metres = [](const std::array<int, 3>& v) {
    return Vec3{static_cast<double>(v[0]), static_cast<double>(v[1]), static_cast<double>(v[2])} * kModelTexelMetres;
  };
  if (!solid.empty() && fillsItsBox(solid)) {  // one rim round the lot (the stem and light source stacked)
    std::array<int, 3> lo = solid[0]->min, hi = solid[0]->max;
    for (const ModelCube* c : solid) {
      for (int a = 0; a < 3; ++a) lo[a] = std::min(lo[a], c->min[a]), hi[a] = std::max(hi[a], c->max[a]);
    }
    t.boxes.push_back({metres(lo), metres(hi)});
  } else {
    for (const ModelCube* c : solid) t.boxes.push_back({metres(c->min), metres(c->max)});
  }
  return t;
}

}  // namespace

std::optional<InteractTarget> usableNear(const ModelPlacements& placements, const ModelLibrary& library, const Vec3& chest,
                                         double reach) {
  std::optional<InteractTarget> best;
  for (const PlacedModel& p : placements.placed) {
    const auto t = targetOf(p, library, &chest);
    if (t && t->distance <= reach && (!best || t->distance < best->distance)) best = t;
  }
  return best;
}

std::optional<InteractTarget> usableOn(const ModelPlacements& placements, const ModelLibrary& library, const Cell& block,
                                       const Vec3* chest) {
  for (const PlacedModel& p : placements.placed) {
    if (p.block != std::array<int, 3>{block.x, block.y, block.z}) continue;
    if (auto t = targetOf(p, library, chest)) return t;
  }
  return std::nullopt;
}

std::optional<GridSpot> spotToUse(const World& world, const ModelPlacements& placements, const ModelLibrary& library,
                                  const Cell& block, const Character& c) {
  std::optional<GridSpot> best;
  double bestAway = 0, bestWalk = 0;
  const GridSpot mid = spotOf(block);
  const int r = static_cast<int>(std::ceil((kInteractReach + kBlockMetres / 2) / kGridMetres));
  const int down = static_cast<int>(std::ceil((kInteractReach + kChestHeight) / kBlockMetres)) + 1;
  for (int y = block.y - down; y <= block.y + 1; ++y) {
    for (int z = mid.z - r; z <= mid.z + r; ++z) {
      for (int x = mid.x - r; x <= mid.x + r; ++x) {
        const GridSpot s{x, z, y};
        if (!c.reach.has(s) || !spotStandable(world, s, c.walker.id)) continue;
        const Vec3 feet{gridCentre(x), spotHeight(world, s), gridCentre(z)}, chest = feet + Vec3{0, kChestHeight, 0};
        const auto t = usableOn(placements, library, block, &chest);
        if (!t || t->distance > kInteractReach) continue;
        const double walk = feet.distanceTo(c.walker.position);
        if (!best || t->distance < bestAway - 0.05 || (t->distance < bestAway + 0.05 && walk < bestWalk)) {
          best = s, bestAway = t->distance, bestWalk = walk;
        }
      }
    }
  }
  return best;
}

bool useModel(World& world, const InteractTarget& target) {
  auto& rows = world.models.asArray();
  if (target.row >= rows.size() || !rows[target.row].isArray()) return false;
  auto& row = rows[target.row].asArray();
  if (row.empty() || !row[0].isString() || row[0].asString() != target.name) return false;
  row[0] = JsonValue(target.becomes);
  return true;
}

}  // namespace bxbe
