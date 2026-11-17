#pragma once

// --- Lines over the picture: world segments projected to the window ---
//
// What the editor's cursor and the debug views draw (DevUi::drawOverlayLines):
// segments in world metres, cut at the near plane, in window coordinates.
#include <array>
#include <vector>

#include "engine/mat.h"
#include "engine/vec.h"

namespace bxbe {

using OverlayLine = std::array<Vec3, 2>;

// A box's twelve edges, grown by `grow` metres each way.
void boxLines(Vec3 lo, Vec3 hi, std::vector<OverlayLine>& out, double grow = 0);
// The segments through vp (the camera's view-projection) into a window
// ww x wh: x0, y0, x1, y1 each; those behind the camera left out.
std::vector<std::array<float, 4>> projectLines(const Mat4& vp, const std::vector<OverlayLine>& lines, float ww, float wh);

}  // namespace bxbe
