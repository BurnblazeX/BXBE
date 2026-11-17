#include "engine/tools/debug_views.h"

#include <algorithm>
#include <unordered_set>
#include <vector>

#include "engine/cvar.h"
#include "engine/devui.h"
#include "engine/tools/overlay.h"
#include "engine/world/character.h"
#include "engine/world/gridwalk.h"
#include "engine/world/model.h"
#include "engine/world/world.h"

#include <cmath>
#include <tuple>

namespace bxbe {
namespace {

constexpr double kLift = 0.04;  // metres a path stands off the ground
constexpr uint32_t kPathColour = 0xffdd33, kStepColour = 0x33ddff, kEndColour = 0x55ff66;
constexpr uint32_t kModelBoxColour = 0xffaa33, kBodyColour = 0xff55ff;
constexpr uint32_t kSolidColour = 0xff4444, kHeldColour = 0x4488ff;

// A Grid column's square at height y, shrunk by `in` metres a side.
void square(int gx, int gz, double y, double in, std::vector<OverlayLine>& out) {
  const double x0 = gridCentre(gx) - kGridMetres / 2 + in, x1 = gridCentre(gx) + kGridMetres / 2 - in;
  const double z0 = gridCentre(gz) - kGridMetres / 2 + in, z1 = gridCentre(gz) + kGridMetres / 2 - in;
  out.push_back({Vec3{x0, y, z0}, Vec3{x1, y, z0}});
  out.push_back({Vec3{x1, y, z0}, Vec3{x1, y, z1}});
  out.push_back({Vec3{x1, y, z1}, Vec3{x0, y, z1}});
  out.push_back({Vec3{x0, y, z1}, Vec3{x0, y, z0}});
}

}  // namespace

DebugViews::DebugViews(CvarRegistry& cvars, const World& world, const ModelPlacements& models)
    : world_(world),
      models_(models),
      path_(cvars.addBool("debug_path", false, "debug view: each character's path from a click", CvarSession)),
      hitboxes_(cvars.addBool("debug_hitboxes", false, "debug view: the models' bounding boxes and the characters' bodies",
                              CvarSession)),
      occupancy_(cvars.addBool("debug_occupancy", false,
                               "debug view: the Grid cells models take and the tiles characters hold", CvarSession)) {}

std::vector<std::array<int, 6>> DebugViews::mergeCells(std::vector<std::array<int, 3>> cells) {
  std::vector<std::array<int, 6>> boxes;
  const auto key = [](int x, int y, int z) {
    return (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
           static_cast<int64_t>(y + (1 << 20));
  };
  std::unordered_set<int64_t> left;
  for (const auto& c : cells) left.insert(key(c[0], c[1], c[2]));
  std::sort(cells.begin(), cells.end(), [](const auto& a, const auto& b) {
    return std::tie(a[1], a[2], a[0]) < std::tie(b[1], b[2], b[0]);
  });
  const auto has = [&](int x, int y, int z) { return left.contains(key(x, y, z)); };
  for (const auto& [x0, y0, z0] : cells) {
    if (!has(x0, y0, z0)) continue;
    int x1 = x0, z1 = z0, y1 = y0;
    while (has(x1 + 1, y0, z0)) ++x1;
    const auto row = [&](int y, int z) {
      for (int x = x0; x <= x1; ++x) {
        if (!has(x, y, z)) return false;
      }
      return true;
    };
    while (row(y0, z1 + 1)) ++z1;
    const auto layer = [&](int y) {
      for (int z = z0; z <= z1; ++z) {
        if (!row(y, z)) return false;
      }
      return true;
    };
    while (layer(y1 + 1)) ++y1;
    for (int y = y0; y <= y1; ++y) {
      for (int z = z0; z <= z1; ++z) {
        for (int x = x0; x <= x1; ++x) left.erase(key(x, y, z));
      }
    }
    boxes.push_back({x0, y0, z0, x1 + 1, y1 + 1, z1 + 1});
  }
  return boxes;
}

// A Vec3's coordinate by axis.
static double& axisOf(Vec3& v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }
static double axisOf(const Vec3& v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }

std::vector<DebugViews::Box> DebugViews::mergeBoxes(std::vector<Box> boxes) {
  constexpr double kEps = 1e-6;
  const auto same = [](double a, double b) { return std::abs(a - b) < kEps; };
  bool merged = true;
  while (merged) {
    merged = false;
    for (size_t i = 0; i < boxes.size() && !merged; ++i) {
      for (size_t j = i + 1; j < boxes.size() && !merged; ++j) {
        auto& [alo, ahi] = boxes[i];
        const auto& [blo, bhi] = boxes[j];
        for (int axis = 0; axis < 3 && !merged; ++axis) {
          bool sides = true;  // the other two axes match
          for (int o = 0; o < 3; ++o) {
            if (o != axis && !(same(axisOf(alo, o), axisOf(blo, o)) && same(axisOf(ahi, o), axisOf(bhi, o)))) sides = false;
          }
          // ... and they touch or overlap along this one.
          if (sides && axisOf(alo, axis) <= axisOf(bhi, axis) + kEps && axisOf(blo, axis) <= axisOf(ahi, axis) + kEps) {
            axisOf(alo, axis) = std::min(axisOf(alo, axis), axisOf(blo, axis));
            axisOf(ahi, axis) = std::max(axisOf(ahi, axis), axisOf(bhi, axis));
            boxes.erase(boxes.begin() + static_cast<std::ptrdiff_t>(j));
            merged = true;
          }
        }
      }
    }
  }
  return boxes;
}

void DebugViews::refresh() {
  if (models_.revision == revision_ && world_.loads() == loads_) return;
  revision_ = models_.revision;
  loads_ = world_.loads();
  // Grid cell g spans [g, g + 1) x 0.5 m from the floor of tile 0's cell.
  const std::vector<std::array<int, 6>> cells = mergeCells(world_.solids.cells());
  solids_.clear();
  constexpr double kOff = kBlockMetres / 2;
  for (const auto& c : cells) {
    solids_.push_back({Vec3{c[0] * kGridMetres - kOff, c[1] * kGridMetres - kOff, c[2] * kGridMetres - kOff},
                       Vec3{c[3] * kGridMetres - kOff, c[4] * kGridMetres - kOff, c[5] * kGridMetres - kOff}});
  }
  std::vector<Box> bounds;
  for (const PlacedModel& p : models_.placed) {
    for (const ModelBox& b : p.bounds) {
      bounds.push_back({Vec3{b.min[0] * kModelTexelMetres, b.min[1] * kModelTexelMetres, b.min[2] * kModelTexelMetres},
                        Vec3{b.max[0] * kModelTexelMetres, b.max[1] * kModelTexelMetres, b.max[2] * kModelTexelMetres}});
    }
  }
  bounds_ = mergeBoxes(std::move(bounds));
}

bool DebugViews::any() const { return path_.getBool() || hitboxes_.getBool() || occupancy_.getBool(); }

void DebugViews::draw(DevUi& devui, const Mat4& vp, float ww, float wh, std::span<const Character* const> characters) {
  if (!any()) return;
  refresh();
  const auto put = [&](const std::vector<OverlayLine>& lines, uint32_t colour) {
    if (!lines.empty()) devui.drawOverlayLines(projectLines(vp, lines, ww, wh), colour, true);
  };

  if (occupancy_.getBool()) {
    std::vector<OverlayLine> solid, held;
    for (const auto& [lo, hi] : solids_) boxLines(lo, hi, solid, -0.01);
    for (const auto& [cell, id] : world_.occupants()) {
      // The tile over the block it stands on.
      const Vec3 lo{(cell.x - 0.5) * kBlockMetres, (cell.y + 0.5) * kBlockMetres, (cell.z - 0.5) * kBlockMetres};
      boxLines(lo, lo + Vec3{kBlockMetres, kBlockMetres, kBlockMetres}, held, -0.02);
    }
    for (const Character* c : characters) {
      const GridSpot& s = c->walker.spot;
      square(s.x, s.z, spotHeight(world_, s) + kLift, 0.03, held);
    }
    put(solid, kSolidColour);
    put(held, kHeldColour);
  }

  if (hitboxes_.getBool()) {
    std::vector<OverlayLine> boxes, bodies;
    for (const auto& [lo, hi] : bounds_) boxLines(lo, hi, boxes, 0.01);
    for (const Character* c : characters) {
      const Vec3& p = c->walker.position;
      boxLines(Vec3{p.x - kBodyHalf, p.y, p.z - kBodyHalf}, Vec3{p.x + kBodyHalf, p.y + kBodyHeight, p.z + kBodyHalf}, bodies);
    }
    put(boxes, kModelBoxColour);
    put(bodies, kBodyColour);
  }

  if (path_.getBool()) {
    std::vector<OverlayLine> line, steps, end;
    for (const Character* c : characters) {
      if (c->path.empty()) continue;
      Vec3 from = c->walker.position + Vec3{0, kLift, 0};
      for (size_t i = 0; i < c->path.size(); ++i) {
        const GridSpot& s = c->path[i];
        const double y = spotHeight(world_, s) + kLift;
        const Vec3 at{gridCentre(s.x), y, gridCentre(s.z)};
        line.push_back({from, at});
        from = at;
        const bool last = i + 1 == c->path.size();
        square(s.x, s.z, y, 0.06, last ? end : steps);
        if (last) {
          const double h = kGridMetres / 2 - 0.06;
          end.push_back({at + Vec3{-h, 0, -h}, at + Vec3{h, 0, h}});
          end.push_back({at + Vec3{-h, 0, h}, at + Vec3{h, 0, -h}});
        }
      }
    }
    put(steps, kStepColour);
    put(line, kPathColour);
    put(end, kEndColour);
  }
}

}  // namespace bxbe
