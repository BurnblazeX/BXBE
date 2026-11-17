#include "engine/tools/overlay.h"

namespace bxbe {

void boxLines(Vec3 lo, Vec3 hi, std::vector<OverlayLine>& out, double grow) {
  lo = lo - Vec3{grow, grow, grow};
  hi = hi + Vec3{grow, grow, grow};
  const Vec3 c[8] = {{lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z}, {lo.x, hi.y, lo.z},
                     {lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z}, {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}};
  static constexpr int kEdges[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
                                        {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
  for (const auto& e : kEdges) out.push_back({c[e[0]], c[e[1]]});
}

std::vector<std::array<float, 4>> projectLines(const Mat4& vp, const std::vector<OverlayLine>& lines, float ww, float wh) {
  constexpr float kNear = 0.05f;
  std::vector<std::array<float, 4>> out;
  out.reserve(lines.size());
  for (const auto& [p, q] : lines) {
    auto a = vp.apply(p.x, p.y, p.z), b = vp.apply(q.x, q.y, q.z);
    if (a[3] < kNear && b[3] < kNear) continue;  // behind the camera
    if (a[3] < kNear || b[3] < kNear) {           // cut at the near plane
      const float t = (kNear - a[3]) / (b[3] - a[3]);
      std::array<float, 4> m{};
      for (int i = 0; i < 4; ++i) m[i] = a[i] + (b[i] - a[i]) * t;
      (a[3] < kNear ? a : b) = m;
    }
    out.push_back({(a[0] / a[3] * 0.5f + 0.5f) * ww, (a[1] / a[3] * 0.5f + 0.5f) * wh, (b[0] / b[3] * 0.5f + 0.5f) * ww,
                   (b[1] / b[3] * 0.5f + 0.5f) * wh});
  }
  return out;
}

}  // namespace bxbe
