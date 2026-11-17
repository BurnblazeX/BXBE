#pragma once

// --- Debug views: what the walks and collisions see, over the picture ---
//
// Session cvars, in the side panel's Debug tab (Views):
//   debug_path       each character's path from a click: the line it walks
//                    (yellow), the Grid cells it goes through (cyan), the
//                    one it ends on (green, crossed)
//   debug_hitboxes   the placed models' bounding boxes, what collides (orange), and each
//                    character's body (magenta: kBodyHalf round its feet,
//                    kBodyHeight tall)
//   debug_occupancy  the Grid cells models take, which walks go round
//                    (world.solids, red), and the tiles characters hold
//                    (blue) with the Grid cell each stands in
// Drawn windowed only, under the dev UI's windows, through the walls. Boxes
// that touch face to face and the cells next to each other are merged into
// fewer, bigger boxes, worked out again only when the models or the zone change.
#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "engine/mat.h"
#include "engine/vec.h"

namespace bxbe {

class Cvar;
class CvarRegistry;
class DevUi;
class World;
struct Character;
struct ModelPlacements;

class DebugViews {
 public:
  DebugViews(CvarRegistry& cvars, const World& world, const ModelPlacements& models);

  bool any() const;
  // vp: the camera's view-projection; ww x wh the window; the characters shown.
  void draw(DevUi& devui, const Mat4& vp, float ww, float wh, std::span<const Character* const> characters);

  using Box = std::pair<Vec3, Vec3>;  // min, max in metres
  // Grid cells (x, y, z) as few boxes as greedy merging finds: along x, then z, then y.
  // Each box is x0, y0, z0, x1, y1, z1 in cells, the far side exclusive.
  static std::vector<std::array<int, 6>> mergeCells(std::vector<std::array<int, 3>> cells);
  // Boxes that share a face whole, joined, until none do.
  static std::vector<Box> mergeBoxes(std::vector<Box> boxes);

 private:
  void refresh();  // the merged boxes, if the models or the zone changed

  const World& world_;
  const ModelPlacements& models_;
  Cvar& path_;
  Cvar& hitboxes_;
  Cvar& occupancy_;
  std::vector<Box> solids_, bounds_;
  uint64_t revision_ = UINT64_MAX, loads_ = UINT64_MAX;
};

}  // namespace bxbe
