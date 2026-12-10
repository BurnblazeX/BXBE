#include "engine/world/faces.h"

#include <algorithm>

namespace bxbe {
namespace {

// rect less cover: up to four rectangles, the strips either side along u,
// then above and below the cover between them.
void subtract(const Rect36& r, const Rect36& c, std::vector<Rect36>& out) {
  const int u0 = std::max(r[0], c[0]), u1 = std::min(r[1], c[1]);
  const int v0 = std::max(r[2], c[2]), v1 = std::min(r[3], c[3]);
  if (u0 >= u1 || v0 >= v1) {
    out.push_back(r);
    return;
  }
  for (const Rect36& p : {Rect36{r[0], u0, r[2], r[3]}, Rect36{u1, r[1], r[2], r[3]}, Rect36{u0, u1, r[2], v0},
                          Rect36{u0, u1, v1, r[3]}}) {
    if (p[1] > p[0] && p[3] > p[2]) out.push_back(p);
  }
}

// The two in-face axes of a face along axis a.
constexpr int kFacePlane[3][2] = {{1, 2}, {0, 2}, {0, 1}};

}  // namespace

bool rectCovered(const Rect36& rect, std::span<const Rect36> covers) {
  std::vector<Rect36> rest = {rect}, next;
  for (const Rect36& c : covers) {
    next.clear();
    for (const Rect36& r : rest) subtract(r, c, next);
    rest.swap(next);
    if (rest.empty()) return true;
  }
  return false;
}

std::vector<Box36> drawnBoxes(const Part& part) {
  if (!isSlope(part)) {
    const auto b = partBoxes(part);
    return {b.begin(), b.end()};
  }
  const auto [lo, hi] = partSpan(part);
  return {Box36{0, kTile36, static_cast<int8_t>(lo), static_cast<int8_t>(hi), 0, kTile36}};
}

std::vector<Box36> opaqueBoxes(const Block* block) {
  std::vector<Box36> out;
  if (!block) return out;
  for (const Part& part : block->view()) {
    if (isGlassMaterial(part.material) || isSeeThroughMaterial(part.material) || isLeavesMaterial(part.material)) continue;
    if (isSlope(part)) {
      const auto y = static_cast<int8_t>(atCell(part.at)[1] * (kTile36 / kGrid));
      out.push_back({0, kTile36, y, y, 0, kTile36});
    } else {
      const auto b = partBoxes(part);
      out.insert(out.end(), b.begin(), b.end());
    }
  }
  return out;
}

int exposedFaceMask(int x, int y, int z, const Box36& box, bool slope, const BoxesAt& boxesAt) {
  int mask = 0;
  std::vector<Rect36> covers;
  for (int d = 0; d < 6; ++d) {
    if (slope && d == 2) {
      mask |= 1 << d;
      continue;
    }
    const int* step = kFaceSteps[d];
    const int a = d / 2, s = step[a];
    const int u = kFacePlane[a][0], v = kFacePlane[a][1];
    const int at = box[2 * a + (s > 0 ? 1 : 0)];
    const bool edge = s > 0 ? at == kTile36 : at == 0;
    const std::vector<Box36>& others = edge ? boxesAt(x + step[0], y + step[1], z + step[2]) : boxesAt(x, y, z);
    // Past the face: a box whose near side lies on its plane.
    const int nearSide = edge ? (s > 0 ? 0 : kTile36) : at;
    covers.clear();
    for (const Box36& o : others) {
      if (o[2 * a + (s > 0 ? 0 : 1)] == nearSide) covers.push_back({o[2 * u], o[2 * u + 1], o[2 * v], o[2 * v + 1]});
    }
    if (!rectCovered({box[2 * u], box[2 * u + 1], box[2 * v], box[2 * v + 1]}, covers)) mask |= 1 << d;
  }
  return mask;
}

}  // namespace bxbe
