#include "engine/render/rigs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <regex>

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

bool rigCubeIsLight(const RigCube& cube) {
  static const std::regex kLightCube(R"(^lightSource(?:_(\d+))?$)", std::regex::icase);  // world/model.cpp's
  return std::regex_match(cube.name, kLightCube);
}

void appendRigFaces(const Rig& rig, const RigPose& pose, const Mat4& place, int skin, std::vector<float>& out,
                    std::vector<RigCubeFaces>* cubeFaces, int frame, const std::optional<Vec3>& feet) {
  const float fx = feet ? static_cast<float>(feet->x) : place.m[0][3], fy = feet ? static_cast<float>(feet->y) : place.m[1][3],
              fz = feet ? static_cast<float>(feet->z) : place.m[2][3];
  const double down = rig.frames > 1 ? static_cast<double>(((frame % rig.frames) + rig.frames) % rig.frames) * rig.frameHeight : 0;
  const std::vector<Mat4> bones = boneMatrices(rig, pose);
  if (cubeFaces) cubeFaces->assign(rig.cubes.size(), RigCubeFaces{});
  for (size_t ci = 0; ci < rig.cubes.size(); ++ci) {
    const RigCube& cube = rig.cubes[ci];
    const Mat4 m = place * cubeMatrix(rig, cube, bones);
    const bool light = rigCubeIsLight(cube);
    if (cubeFaces) (*cubeFaces)[ci].first = static_cast<uint32_t>(out.size() / kRigFaceFloats);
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
          static_cast<float>(et.x), static_cast<float>(et.y), static_cast<float>(et.z), static_cast<float>(px[1] + down),
          static_cast<float>(px[2]), static_cast<float>(px[3]), static_cast<float>(px[4]), static_cast<float>(px[5]),
          static_cast<float>(n.x),  static_cast<float>(n.y),  static_cast<float>(n.z),  light ? 2.0f : 0.0f,
          fx,                       fy,                       fz,                       0.0f};
      out.insert(out.end(), q, q + kRigFaceFloats);
      if (cubeFaces) (*cubeFaces)[ci].mask |= 1u << d;
    }
  }
}

std::vector<float> rigCubeAlbedo(const Rig& rig) {
  const auto linear = [](uint8_t v) {
    const double c = v / 255.0;
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
  };
  std::vector<float> out;
  out.reserve(rig.cubes.size());
  for (const RigCube& cube : rig.cubes) {
    double sum[3] = {0, 0, 0}, count = 0;
    for (const auto& f : cube.faces) {
      if (!f || rig.width <= 0 || rig.rgba.size() < static_cast<size_t>(rig.width) * rig.height * 4) continue;
      const int u0 = std::clamp(static_cast<int>(std::floor(std::min(f->uv[0], f->uv[2]))), 0, rig.width);
      const int u1 = std::clamp(static_cast<int>(std::ceil(std::max(f->uv[0], f->uv[2]))), 0, rig.width);
      const int v0 = std::clamp(static_cast<int>(std::floor(std::min(f->uv[1], f->uv[3]))), 0, rig.height);
      const int v1 = std::clamp(static_cast<int>(std::ceil(std::max(f->uv[1], f->uv[3]))), 0, rig.height);
      for (int y = v0; y < v1; ++y) {
        for (int x = u0; x < u1; ++x) {
          const uint8_t* p = &rig.rgba[(static_cast<size_t>(y) * rig.width + x) * 4];
          if (p[3] < 128) continue;
          for (int c = 0; c < 3; ++c) sum[c] += linear(p[c]);
          ++count;
        }
      }
    }
    uint32_t rgb = 0;
    for (int c = 0; c < 3; ++c) {
      const double mean = count > 0 ? sum[c] / count : 0.5;
      rgb = rgb << 8 | static_cast<uint32_t>(std::clamp(std::lround(mean * 255), 0L, 255L));
    }
    out.push_back(static_cast<float>(rgb));
  }
  return out;
}

size_t appendRigBoxes(const Rig& rig, const RigPose& pose, const Mat4& place, const std::vector<float>& albedo,
                      const std::vector<RigCubeFaces>& faces, size_t room, std::vector<float>& out, Vec3& centre, double& radius) {
  const std::vector<Mat4> bones = boneMatrices(rig, pose);
  const size_t first = out.size();
  struct Box {
    Vec3 c;
    double r;
  };
  std::vector<Box> boxes;
  for (size_t i = 0; i < rig.cubes.size() && boxes.size() < room; ++i) {
    const RigCube& cube = rig.cubes[i];
    const Mat4 m = place * cubeMatrix(rig, cube, bones);
    const Vec3 c = apply(m, (cube.from + cube.to) * 0.5, 1);
    const Vec3 half = (cube.to - cube.from) * 0.5;
    Vec3 axes[3];
    double h[3];
    for (int a = 0; a < 3; ++a) {
      Vec3 unit;
      at(unit, a) = 1;
      const Vec3 e = apply(m, unit, 0);
      const double len = std::sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
      axes[a] = len > 1e-12 ? e * (1 / len) : unit;
      h[a] = std::abs(at(half, a)) * len;
    }
    if (std::min({h[0], h[1], h[2]}) < 1e-6) continue;  // flat: a card, not a box
    for (int a = 0; a < 3; ++a) {
      const Vec3& x = axes[a];
      out.insert(out.end(), {static_cast<float>(x.x), static_cast<float>(x.y), static_cast<float>(x.z),
                             static_cast<float>(-(x.x * c.x + x.y * c.y + x.z * c.z))});
    }
    out.insert(out.end(), {static_cast<float>(h[0]), static_cast<float>(h[1]), static_cast<float>(h[2]),
                           i < albedo.size() ? albedo[i] : 0.0f});
    const RigCubeFaces f = i < faces.size() ? faces[i] : RigCubeFaces{};
    out.insert(out.end(), {static_cast<float>(f.first), static_cast<float>(f.mask), rigCubeIsLight(cube) ? 1.0f : 0.0f, 0.0f});
    boxes.push_back({c, std::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2])});
  }
  // The sphere: round the boxes' bounds' middle.
  Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
  for (const Box& b : boxes) {
    for (int a = 0; a < 3; ++a) {
      at(lo, a) = std::min(at(lo, a), at(b.c, a) - b.r);
      at(hi, a) = std::max(at(hi, a), at(b.c, a) + b.r);
    }
  }
  centre = boxes.empty() ? apply(place, Vec3{}, 1) : (lo + hi) * 0.5;
  radius = 0;
  for (const Box& b : boxes) {
    const Vec3 d = b.c - centre;
    radius = std::max(radius, std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z) + b.r);
  }
  return (out.size() - first) / kRigBoxFloats;
}

}  // namespace bxbe
