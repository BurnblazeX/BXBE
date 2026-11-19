#pragma once

// --- 4 x 4 matrices for the camera: row-major, acting on column vectors ---
//
// m[r][c]; a point p goes to m * (p, 1). Shaders get the rows and take dot
// products, so no layout convention has to agree between C++ and Slang.
#include <array>
#include <cmath>
#include <utility>

#include "engine/vec.h"

namespace bxbe {

struct Mat4 {
  std::array<std::array<float, 4>, 4> m{};

  static Mat4 identity() {
    Mat4 r;
    for (int i = 0; i < 4; ++i) r.m[i][i] = 1;
    return r;
  }
  Mat4 operator*(const Mat4& o) const {
    Mat4 r;
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        float s = 0;
        for (int k = 0; k < 4; ++k) s += m[i][k] * o.m[k][j];
        r.m[i][j] = s;
      }
    }
    return r;
  }
  // m * (x, y, z, w).
  std::array<float, 4> apply(double x, double y, double z, double w = 1) const {
    std::array<float, 4> r{};
    for (int i = 0; i < 4; ++i) {
      r[i] = static_cast<float>(m[i][0] * x + m[i][1] * y + m[i][2] * z + m[i][3] * w);
    }
    return r;
  }
};

// The inverse (identity for a singular matrix), worked in doubles.
inline Mat4 inverse(const Mat4& a) {
  double m[4][8];
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) m[r][c] = a.m[r][c], m[r][c + 4] = r == c ? 1 : 0;
  }
  for (int c = 0; c < 4; ++c) {
    int pivot = c;
    for (int r = c + 1; r < 4; ++r) {
      if (std::abs(m[r][c]) > std::abs(m[pivot][c])) pivot = r;
    }
    if (std::abs(m[pivot][c]) < 1e-30) return Mat4::identity();
    if (pivot != c) {
      for (int k = 0; k < 8; ++k) std::swap(m[c][k], m[pivot][k]);
    }
    const double s = 1 / m[c][c];
    for (int k = 0; k < 8; ++k) m[c][k] *= s;
    for (int r = 0; r < 4; ++r) {
      if (r == c || m[r][c] == 0) continue;
      const double f = m[r][c];
      for (int k = 0; k < 8; ++k) m[r][k] -= f * m[c][k];
    }
  }
  Mat4 out;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) out.m[r][c] = static_cast<float>(m[r][c + 4]);
  }
  return out;
}

// A right-handed view from eye toward target, y up.
inline Mat4 lookAt(const Vec3& eye, const Vec3& target, const Vec3& up = {0, 1, 0}) {
  const Vec3 f = (target - eye).normalized();
  const Vec3 s = Vec3{f.y * up.z - f.z * up.y, f.z * up.x - f.x * up.z, f.x * up.y - f.y * up.x}.normalized();
  const Vec3 u{s.y * f.z - s.z * f.y, s.z * f.x - s.x * f.z, s.x * f.y - s.y * f.x};
  auto dot = [](const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
  Mat4 v = Mat4::identity();
  v.m[0] = {static_cast<float>(s.x), static_cast<float>(s.y), static_cast<float>(s.z), static_cast<float>(-dot(s, eye))};
  v.m[1] = {static_cast<float>(u.x), static_cast<float>(u.y), static_cast<float>(u.z), static_cast<float>(-dot(u, eye))};
  v.m[2] = {static_cast<float>(-f.x), static_cast<float>(-f.y), static_cast<float>(-f.z), static_cast<float>(dot(f, eye))};
  return v;
}

// Vulkan's perspective, reversed-Z with no far plane: depth 1 at `near`,
// falling toward 0 far off (the precision lands where it's needed); clip y
// down, so the picture comes out upright.
inline Mat4 perspectiveReversedZ(double fovYRadians, double aspect, double near) {
  const float f = static_cast<float>(1 / std::tan(fovYRadians / 2));
  Mat4 p;
  p.m[0][0] = f / static_cast<float>(aspect);
  p.m[1][1] = -f;
  p.m[2][3] = static_cast<float>(near);
  p.m[3][2] = -1;
  return p;
}

}  // namespace bxbe
