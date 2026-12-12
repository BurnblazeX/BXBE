#include "engine/render/mirrors.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <tuple>

#include "engine/render/terrain_mesh.h"
#include "engine/render/textures.h"
#include "engine/world/scale.h"

namespace bxbe {

namespace {

double at(const Vec3& v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }

// The point of r nearest p, and the distance to it.
double nearestOn(const MirrorRect& r, const Vec3& p) {
  const int ua = kMirrorPlaneAxes[r.axis][0], va = kMirrorPlaneAxes[r.axis][1];
  const double du = at(p, ua) - std::clamp(at(p, ua), r.min[0], r.max[0]);
  const double dv = at(p, va) - std::clamp(at(p, va), r.min[1], r.max[1]);
  const double dn = at(p, r.axis) - r.plane;
  return std::sqrt(du * du + dv * dv + dn * dn);
}

Vec3 centreOf(const MirrorRect& r) {
  double c[3];
  c[r.axis] = r.plane;
  c[kMirrorPlaneAxes[r.axis][0]] = (r.min[0] + r.max[0]) / 2;
  c[kMirrorPlaneAxes[r.axis][1]] = (r.min[1] + r.max[1]) / 2;
  return {c[0], c[1], c[2]};
}

// Tier B's lights' falloff (fieldlamp.slang fieldLampFalloff).
double falloff(double d, double reach) { return std::log2(2.0 - std::clamp(d / std::max(reach, 1e-6), 0.0, 1.0)); }

}  // namespace

std::vector<uint8_t> reflectiveLayers(const TerrainArt& art) {
  std::vector<uint8_t> out(static_cast<size_t>(std::max(art.layers, 0)), 0);
  const size_t layer = static_cast<size_t>(kTextureTexels) * kTextureTexels * 4;
  if (art.specular.size() < layer * out.size()) return out;
  for (size_t l = 0; l < out.size(); ++l) {
    for (size_t i = 0; i < layer; i += 4) {
      if (art.specular[l * layer + i] > kMirrorSmoothStart) {
        out[l] = 1;
        break;
      }
    }
  }
  return out;
}

void mirrorQuads(const TerrainMesh& mesh, const std::vector<uint8_t>& reflective, std::vector<MirrorQuad>& out, bool glass) {
  if (reflective.empty()) return;
  const double B = kBlockMetres;
  const int G = kGrid;
  for (const std::vector<uint32_t>* list : {&mesh.indices, &mesh.cutIndices, &mesh.blendIndices}) {
    if (list == &mesh.blendIndices && !glass) break;
    const std::vector<uint32_t>& ix = *list;
    // A quad is two triangles over four vertices from one base (terrain_mesh.cpp polygon: (0 1 2), (0 2 3)).
    for (size_t i = 0; i + 6 <= ix.size();) {
      const uint32_t lo = std::min({ix[i], ix[i + 1], ix[i + 2]}), hi = std::max({ix[i], ix[i + 1], ix[i + 2]});
      const uint32_t lo2 = std::min({ix[i + 3], ix[i + 4], ix[i + 5]}), hi2 = std::max({ix[i + 3], ix[i + 4], ix[i + 5]});
      if (!(hi == lo + 2 && lo2 == lo && hi2 == lo + 3)) {
        i += 3;  // a triangle (a slope's side): no mirror
        continue;
      }
      i += 6;
      const TerrainVertex& v0 = mesh.vertices[lo];
      const size_t layer = v0.look & 0xFFFu;
      if (layer >= reflective.size() || !reflective[layer]) continue;
      // Its normal, axis-aligned only (a slope's ramp throws none).
      int axis = -1, sign = 0;
      for (int a = 0; a < 3; ++a) {
        const auto s = static_cast<int8_t>((v0.packed >> (8 * a)) & 0xFFu);
        if (s >= 126) axis = a, sign = 1;
        if (s <= -126) axis = a, sign = -1;
      }
      if (axis < 0) continue;
      const int ua = kMirrorPlaneAxes[axis][0], va = kMirrorPlaneAxes[axis][1];
      double umin = 1e30, umax = -1e30, vmin = 1e30, vmax = -1e30;
      for (uint32_t k = lo; k <= lo + 3; ++k) {
        const float* p = mesh.vertices[k].pos;
        umin = std::min(umin, double(p[ua])), umax = std::max(umax, double(p[ua]));
        vmin = std::min(vmin, double(p[va])), vmax = std::max(vmax, double(p[va]));
      }
      MirrorQuad q;
      q.axis = axis, q.sign = sign;
      q.plane36 = static_cast<int>(std::lround((v0.pos[axis] / B + 0.5) * 36.0));
      q.u0 = static_cast<int>(std::lround((umin / B + 0.5) * G));
      q.u1 = static_cast<int>(std::lround((umax / B + 0.5) * G));
      q.v0 = static_cast<int>(std::lround((vmin / B + 0.5) * G));
      q.v1 = static_cast<int>(std::lround((vmax / B + 0.5) * G));
      if (q.u1 > q.u0 && q.v1 > q.v0) out.push_back(q);
    }
  }
}

std::vector<MirrorRect> mergeMirrors(std::span<const MirrorQuad> quads) {
  // By plane: the Grid cells its quads cover, (v, u) so a set runs row by row.
  std::map<std::tuple<int, int, int>, std::set<std::pair<int, int>>> planes;
  for (const MirrorQuad& q : quads) {
    auto& cells = planes[{q.axis, q.sign, q.plane36}];
    for (int v = q.v0; v < q.v1; ++v) {
      for (int u = q.u0; u < q.u1; ++u) cells.insert({v, u});
    }
  }
  const double B = kBlockMetres, cell = kBlockMetres / kGrid;
  std::vector<MirrorRect> out;
  for (auto& [key, cells] : planes) {
    const auto [axis, sign, plane36] = key;
    // Greedy: the lowest cell left, grown along u as far as it goes, then along v while the whole row is there.
    while (!cells.empty()) {
      const auto [v0, u0] = *cells.begin();
      int u1 = u0;
      while (cells.contains({v0, u1 + 1})) ++u1;
      int v1 = v0;
      const auto rowFull = [&](int v) {
        for (int u = u0; u <= u1; ++u) {
          if (!cells.contains({v, u})) return false;
        }
        return true;
      };
      while (rowFull(v1 + 1)) ++v1;
      for (int v = v0; v <= v1; ++v) {
        for (int u = u0; u <= u1; ++u) cells.erase({v, u});
      }
      MirrorRect r;
      r.axis = axis, r.sign = sign;
      r.plane = (plane36 / 36.0 - 0.5) * B;
      r.min = {u0 * cell - B / 2, v0 * cell - B / 2};
      r.max = {(u1 + 1) * cell - B / 2, (v1 + 1) * cell - B / 2};
      out.push_back(r);
    }
  }
  return out;
}

std::vector<int> pickMirrored(std::span<const MirrorLight> lights, std::span<const MirrorRect> rects, const Vec3& focus,
                              int budget) {
  std::vector<std::pair<double, int>> ranked;
  std::vector<double> near(rects.size());
  for (size_t i = 0; i < rects.size(); ++i) near[i] = std::max(0.0, 1.0 - nearestOn(rects[i], focus) / kMirrorReach);
  for (size_t l = 0; l < lights.size(); ++l) {
    const MirrorLight& L = lights[l];
    double best = 0;
    for (size_t i = 0; i < rects.size(); ++i) {
      const MirrorRect& r = rects[i];
      if (near[i] <= 0 || (at(L.at, r.axis) - r.plane) * r.sign <= 0) continue;  // too far, or behind it
      const double d = nearestOn(r, L.at);
      if (d >= L.reach) continue;
      best = std::max(best, L.brightness * falloff(d, L.reach) * near[i]);
    }
    if (best > 0) ranked.emplace_back(best, static_cast<int>(l));
  }
  std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<int> out;
  for (const auto& [score, l] : ranked) {
    if (static_cast<int>(out.size()) >= budget) break;
    out.push_back(l);
  }
  return out;
}

void easeMirrorLanes(std::array<MirrorLane, kMirrorLights>& lanes, std::span<const std::string> picked,
                     const std::set<std::string>& present, const std::set<std::string>& known, double step) {
  const auto isPicked = [&](const std::string& k) { return std::find(picked.begin(), picked.end(), k) != picked.end(); };
  for (MirrorLane& l : lanes) {
    if (l.key.empty()) continue;
    l.weight = isPicked(l.key) ? std::min(l.weight + step, 1.0) : l.weight - step;
    if (l.weight <= 0 || !present.contains(l.key)) l = {};
  }
  for (const std::string& k : picked) {
    if (std::any_of(lanes.begin(), lanes.end(), [&](const MirrorLane& l) { return l.key == k; })) continue;
    const auto free = std::find_if(lanes.begin(), lanes.end(), [](const MirrorLane& l) { return l.key.empty(); });
    if (free == lanes.end()) break;  // the rest wait for a lane
    *free = {k, known.contains(k) ? std::min(step, 1.0) : 1.0};
  }
}

MirrorReach mirrorReach(const MirrorRect& r, const Vec3& sun, bool sunOn, std::span<const MirrorLight> mirrored) {
  MirrorReach m;
  m.receivers = {1e30, 1e30, 1e30, -1e30, -1e30, -1e30};
  const auto grow = [&](const std::array<double, 6>& b) {
    for (int a = 0; a < 3; ++a) m.receivers[a] = std::min(m.receivers[a], b[a]), m.receivers[3 + a] = std::max(m.receivers[3 + a], b[3 + a]);
  };
  for (size_t j = 0; j < mirrored.size() && j < static_cast<size_t>(kMirrorLights); ++j) {
    const MirrorLight& L = mirrored[j];
    if (L.index < 0) continue;  // an empty lane
    if ((at(L.at, r.axis) - r.plane) * r.sign <= 0) continue;  // behind it
    if (nearestOn(r, L.at) >= L.reach) continue;
    m.mask |= 1u << j;
    // Its image, and its reach round it (the whole path falls off).
    double c[3] = {L.at.x, L.at.y, L.at.z};
    c[r.axis] = 2 * r.plane - c[r.axis];
    grow({c[0] - L.reach, c[1] - L.reach, c[2] - L.reach, c[0] + L.reach, c[1] + L.reach, c[2] + L.reach});
  }
  if (sunOn && at(sun, r.axis) * r.sign > 0) {
    m.mask |= kMirrorSunBit;
    // The reflected sun goes along reflect(-L, N): -L with the axis flipped.
    double R[3] = {-sun.x, -sun.y, -sun.z};
    R[r.axis] = -R[r.axis];
    const int ua = kMirrorPlaneAxes[r.axis][0], va = kMirrorPlaneAxes[r.axis][1];
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    for (int c = 0; c < 4; ++c) {
      double p[3];
      p[r.axis] = r.plane;
      p[ua] = c & 1 ? r.max[0] : r.min[0];
      p[va] = c & 2 ? r.max[1] : r.min[1];
      for (const double s : {0.0, kMirrorReach}) {
        for (int a = 0; a < 3; ++a) lo[a] = std::min(lo[a], p[a] + R[a] * s), hi[a] = std::max(hi[a], p[a] + R[a] * s);
      }
    }
    constexpr double kPad = 0.25;
    for (int a = 0; a < 3; ++a) m.box[a] = lo[a] - kPad, m.box[3 + a] = hi[a] + kPad;
    grow(m.box);
  }
  return m;
}

std::array<uint32_t, 2> mirrorTexelDims(const MirrorRect& r) {
  return {static_cast<uint32_t>(std::lround((r.max[0] - r.min[0]) / kModelTexelMetres)),
          static_cast<uint32_t>(std::lround((r.max[1] - r.min[1]) / kModelTexelMetres))};
}

MirrorPack packMirrors(std::span<const MirrorRect> rects, const Vec3& focus, const Vec3& sun, bool sunOn,
                       std::span<const MirrorLight> mirrored, const std::array<double, 6>& area, uint32_t capacity,
                       std::vector<float>& out, std::span<const std::array<double, 4>> planes) {
  out.assign(4 * (kMirrorHeader + kMaxMirrors * kMirrorRectFloat4s), 0.0f);
  for (int j = 0; j < 8; ++j) {  // [1], [2]: the lanes' rows; [3], [4]: their weights
    const bool in = j < kMirrorLights && j < static_cast<int>(mirrored.size()) && mirrored[j].index >= 0;
    out[4 + j] = in ? static_cast<float>(mirrored[j].index) : -1.0f;
    out[12 + j] = in ? static_cast<float>(std::clamp(mirrored[j].weight, 0.0, 1.0)) : 0.0f;
  }
  struct Live {
    double d2;
    size_t i;
    MirrorReach reach;
  };
  std::vector<Live> live;
  for (size_t i = 0; i < rects.size(); ++i) {
    const MirrorRect& r = rects[i];
    // Within the field's window (a receiver marches through it).
    double lo[3], hi[3];
    lo[r.axis] = hi[r.axis] = r.plane;
    for (int k = 0; k < 2; ++k) lo[kMirrorPlaneAxes[r.axis][k]] = r.min[k], hi[kMirrorPlaneAxes[r.axis][k]] = r.max[k];
    bool in = true;
    for (int a = 0; a < 3; ++a) in = in && hi[a] >= area[a] && lo[a] <= area[3 + a];
    if (!in) continue;
    const MirrorReach m = mirrorReach(r, sun, sunOn, mirrored);
    if (!m.mask) continue;
    // Its receivers' box in view: not wholly outside any side (its corner farthest along the side's normal inside).
    bool seen = true;
    for (const auto& p : planes) {
      double s = p[3];
      for (int a = 0; a < 3; ++a) s += p[a] * (p[a] >= 0 ? m.receivers[3 + a] : m.receivers[a]);
      seen = seen && s >= 0;
    }
    if (!seen) continue;
    const Vec3 c = centreOf(r) - focus;
    live.push_back({c.x * c.x + c.y * c.y + c.z * c.z, i, m});
  }
  std::sort(live.begin(), live.end(), [](const Live& a, const Live& b) { return a.d2 < b.d2; });
  MirrorPack pack;
  for (const Live& l : live) {
    if (pack.count >= static_cast<uint32_t>(kMaxMirrors)) break;
    const MirrorRect& r = rects[l.i];
    const auto [nu, nv] = mirrorTexelDims(r);
    if (uint64_t{pack.texels} + uint64_t{nu} * nv > capacity) continue;  // a nearer one filled it: a smaller one may fit
    float* f = &out[4 * (kMirrorHeader + pack.count * kMirrorRectFloat4s)];
    const float row[16] = {float(r.axis), float(r.sign), float(r.plane), float(l.reach.mask),
                           float(r.min[0]), float(r.min[1]), float(r.max[0]), float(r.max[1]),
                           float(l.reach.box[0]), float(l.reach.box[1]), float(l.reach.box[2]), float(pack.texels),
                           float(l.reach.box[3]), float(l.reach.box[4]), float(l.reach.box[5]), float(nu)};
    std::copy(row, row + 16, f);
    pack.texels += nu * nv;
    ++pack.count;
  }
  out[0] = static_cast<float>(pack.count);
  out[1] = static_cast<float>(pack.texels);
  return pack;
}

std::array<std::array<double, 4>, 4> viewSides(const std::array<std::array<float, 4>, 4>& m) {
  // Gribb and Hartmann's: -w <= x, y <= w.
  std::array<std::array<double, 4>, 4> out{};
  for (int k = 0; k < 4; ++k) {
    const int row = k / 2;
    const double s = k % 2 ? -1.0 : 1.0;
    for (int c = 0; c < 4; ++c) out[static_cast<size_t>(k)][static_cast<size_t>(c)] = double(m[3][c]) + s * m[row][c];
  }
  return out;
}

}  // namespace bxbe
