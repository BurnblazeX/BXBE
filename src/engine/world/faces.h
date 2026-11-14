#pragma once

// --- Buried faces: which of a drawn box's faces can be seen (WebBXB core/world.js) ---
//
// A face is buried when the opaque boxes just past it cover all of it: the
// next cell's, from their near side, for a face on the cell's boundary; this
// cell's others for one inside it (steps' upper treads on their lower, a
// stack's parts on each other). So two slabs side by side, a slab on a slab,
// a row of panes hide the faces between them, and a face only partly covered
// is drawn whole. Raster only: lighting reads the world, not these triangles.
//
// What a block draws is its parts' boxes, but a slope its span (the box its
// plane is drawn over): drawnBoxes. Glass hides nothing (it's seen through);
// a slope hides only with its floor (its sides are a profile, its top a
// plane, which is never buried). Nor does a material whose art is see-through
// (cut out or translucent, render/textures.h).
//
// Faces are bits d: +x, -x, +y, -y, +z, -z; set = drawn.
#include <functional>
#include <span>
#include <vector>

#include "engine/world/block.h"

namespace bxbe {

inline constexpr int kAllFaces = 63;
inline constexpr int kFaceSteps[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

// A rectangle on a face, in 36ths: u0, u1, v0, v1.
using Rect36 = std::array<int, 4>;
// Whether the covers leave nothing of rect.
bool rectCovered(const Rect36& rect, std::span<const Rect36> covers);

// The boxes a part draws: its boxes, or a slope's span.
std::vector<Box36> drawnBoxes(const Part& part);
// The boxes in a block that hide a face pressed against them.
std::vector<Box36> opaqueBoxes(const Block* block);

// The drawn faces of a box of cell (x, y, z). boxesAt(x, y, z): the boxes in
// that cell that hide faces (opaqueBoxes of its block).
using BoxesAt = std::function<const std::vector<Box36>&(int x, int y, int z)>;
int exposedFaceMask(int x, int y, int z, const Box36& box, bool slope, const BoxesAt& boxesAt);

}  // namespace bxbe
