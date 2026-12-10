#include "engine/render/rigs.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "engine/world/scale.h"

namespace bxbe {
namespace {

// Blockbench's faces in rig order (+x -x +y -y +z -z): the axis u runs along
// and whether against it, then v's (world/model.cpp kBBFaces).
struct FaceUv {
  int u;
  bool uRev;
  int v;
  bool vRev;
};
constexpr FaceUv kFaceUv[6] = {{2, true, 1, true}, {2, false, 1, true}, {0, false, 2, false},
                               {0, false, 2, true}, {0, false, 1, true}, {0, true, 1, true}};

Vec3 apply(const Mat4& m, const Vec3& p, double w) {
  const auto r = m.apply(p.x, p.y, p.z, w);
  return {r[0], r[1], r[2]};
}
Vec3 cross(const Vec3& a, const Vec3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double& at(Vec3& v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }
double at(const Vec3& v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }

}  // namespace

Mat4 rigPlacement(const Vec3& feet, double yaw) {
  const double s = kBlockMetres / kModelUnits, c = std::cos(yaw), n = std::sin(yaw);
  Mat4 m = Mat4::identity();
  m.m[0][0] = static_cast<float>(c * s), m.m[0][2] = static_cast<float>(n * s);
  m.m[1][1] = static_cast<float>(s);
  m.m[2][0] = static_cast<float>(-n * s), m.m[2][2] = static_cast<float>(c * s);
  m.m[0][3] = static_cast<float>(feet.x), m.m[1][3] = static_cast<float>(feet.y), m.m[2][3] = static_cast<float>(feet.z);
  return m;
}

void appendRigFaces(const Rig& rig, const RigPose& pose, const Mat4& place, int skin, std::vector<float>& out) {
  const std::vector<Mat4> bones = boneMatrices(rig, pose);
  for (const RigCube& cube : rig.cubes) {
    const Mat4 m = place * cubeMatrix(rig, cube, bones);
    for (int d = 0; d < 6; ++d) {
      if (!cube.faces[d]) continue;
      if (out.size() / kRigFaceFloats >= kMaxRigFaces) return;
      const RigFace& f = *cube.faces[d];
      const FaceUv& fu = kFaceUv[d];
      const int axis = d / 2;
      // The corner at (s, t) = (0, 0) and the far ends of its edges, in the cube's frame.
      Vec3 corner;
      at(corner, axis) = (d & 1) ? at(cube.from, axis) : at(cube.to, axis);
      at(corner, fu.u) = fu.uRev ? at(cube.to, fu.u) : at(cube.from, fu.u);
      at(corner, fu.v) = fu.vRev ? at(cube.to, fu.v) : at(cube.from, fu.v);
      Vec3 sEnd = corner, tEnd = corner;
      at(sEnd, fu.u) = fu.uRev ? at(cube.from, fu.u) : at(cube.to, fu.u);
      at(tEnd, fu.v) = fu.vRev ? at(cube.from, fu.v) : at(cube.to, fu.v);
      const Vec3 c = apply(m, corner, 1), es = apply(m, sEnd, 1) - c, et = apply(m, tEnd, 1) - c;
      Vec3 n = cross(et, es);  // down x right: out of the face
      const double len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
      if (len <= 1e-12) continue;  // flat: nothing to draw
      n = n * (1 / len);
      // The pixel at (s, t): the face's turns go clockwise round the texture
      // (a quarter: its top edge down the face's right).
      const double u0 = f.uv[0], v0 = f.uv[1], u1 = f.uv[2], v1 = f.uv[3], du = u1 - u0, dv = v1 - v0;
      if (std::abs(du) < 1e-6 || std::abs(dv) < 1e-6) continue;
      std::array<double, 6> px;  // p0, step along s, step along t
      switch (((f.turns % 4) + 4) % 4) {
        case 1: px = {u0, v1, 0, -dv, du, 0}; break;
        case 2: px = {u1, v1, -du, 0, 0, -dv}; break;
        case 3: px = {u1, v0, 0, dv, -du, 0}; break;
        default: px = {u0, v0, du, 0, 0, dv}; break;
      }
      const float q[kRigFaceFloats] = {
          static_cast<float>(c.x),  static_cast<float>(c.y),  static_cast<float>(c.z),  static_cast<float>(skin),
          static_cast<float>(es.x), static_cast<float>(es.y), static_cast<float>(es.z), static_cast<float>(px[0]),
          static_cast<float>(et.x), static_cast<float>(et.y), static_cast<float>(et.z), static_cast<float>(px[1]),
          static_cast<float>(px[2]), static_cast<float>(px[3]), static_cast<float>(px[4]), static_cast<float>(px[5]),
          static_cast<float>(n.x),  static_cast<float>(n.y),  static_cast<float>(n.z),  0.0f,
          place.m[0][3],            place.m[1][3],            place.m[2][3],            0.0f};
      out.insert(out.end(), q, q + kRigFaceFloats);
    }
  }
}

}  // namespace bxbe
