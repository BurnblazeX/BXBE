#pragma once

// --- A 3D vector in world metres: x east, y up, z south ---
#include <cmath>

namespace bxbe {

struct Vec3 {
  double x = 0, y = 0, z = 0;

  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
  Vec3& operator+=(const Vec3& o) {
    x += o.x;
    y += o.y;
    z += o.z;
    return *this;
  }
  bool operator==(const Vec3&) const = default;
  double length() const { return std::sqrt(x * x + y * y + z * z); }
  double distanceTo(const Vec3& o) const { return (*this - o).length(); }
  // Unit length; a zero vector stays zero.
  Vec3 normalized() const {
    const double l = length();
    return *this * (1 / (l != 0 ? l : 1));
  }
};

}  // namespace bxbe
