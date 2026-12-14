// --- Tier A's scene: the field's faces as rectangles, and the ray query's hits (render/rt_scene.h) ---
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <set>
#include <string>
#include <tuple>

#include "engine/render/field.h"
#include "engine/render/rt_scene.h"
#include "engine/world/world.h"
#include "engine/world/zone.h"
#include "golden.h"

using namespace bxbe;

namespace {

World loadLevel(const std::string& name) {
  World w;
  w.load(decodeZone(golden::bytes(golden::levels() / (name + ".bxz"))), name);
  return w;
}

using Face = std::tuple<int, int, int, int, int>;  // geometry, plane, u, v

}  // namespace

TEST_CASE("Tier A's scene is the field's solid faces that meet air, each once") {
  World w = loadLevel("dev_level");
  const Field f = buildField(w, {});
  const int F = f.layout.voxels;
  // The two groups with the most faces.
  std::vector<std::pair<size_t, std::array<int, 2>>> sizes;
  for (int gz = 0; gz < f.groupsZ(); ++gz) {
    for (int gx = 0; gx < f.groupsX(); ++gx) sizes.push_back({rtGroupRects(f, gx, gz).size(), {gx, gz}});
  }
  std::sort(sizes.begin(), sizes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  REQUIRE(sizes.size() >= 2);
  for (int g = 0; g < 2; ++g) {
    const auto [gx, gz] = sizes[static_cast<size_t>(g)].second;
    CAPTURE(gx);
    CAPTURE(gz);
    std::set<Face> got;
    size_t unitFaces = 0;
    for (const RtRect& r : rtGroupRects(f, gx, gz)) {
      if (r.geometry >= kRtSeeThrough) continue;
      CHECK(r.u1 > r.u0);
      CHECK(r.v1 > r.v0);
      for (int u = r.u0; u < r.u1; ++u) {
        for (int v = r.v0; v < r.v1; ++v) {
          got.insert({r.geometry, r.k, u, v, 0});
          ++unitFaces;
        }
      }
    }
    CHECK(unitFaces == got.size());  // none twice
    std::set<Face> want;
    const int x0 = gx * kFieldGroup * F, z0 = gz * kFieldGroup * F;
    const int x1 = std::min(x0 + kFieldGroup * F, f.dims()[0]), z1 = std::min(z0 + kFieldGroup * F, f.dims()[2]);
    for (int z = z0; z < z1; ++z) {
      for (int y = 0; y < f.dims()[1]; ++y) {
        for (int x = x0; x < x1; ++x) {
          if (!f.solid(x, y, z)) continue;
          const int p[3] = {x, y, z};
          for (int axis = 0; axis < 3; ++axis) {
            for (int sign = 0; sign < 2; ++sign) {
              int n[3] = {x, y, z};
              n[axis] += sign == 0 ? 1 : -1;
              if (f.solid(n[0], n[1], n[2])) continue;
              want.insert({2 * axis + sign, p[axis] + (sign == 0 ? 1 : 0), p[(axis + 1) % 3], p[(axis + 2) % 3], 0});
            }
          }
        }
      }
    }
    CHECK(want.size() > 1000);
    CHECK(got == want);
  }
}

TEST_CASE("a ray query through Tier A's scene hits what the field's march does") {
  for (const std::string name : {"dev_level", "test_b"}) {
    CAPTURE(name);
    World w = loadLevel(name);
    const Field f = buildField(w, {});
    const auto groups = rtFieldRects(f);
    const auto D = f.dims();
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(0, 1);
    // The see-through faces, to aim half the rays at (through leaves and glass).
    std::vector<const RtRect*> see;
    for (const auto& g : groups) {
      for (const RtRect& r : g) {
        if (r.geometry >= kRtSeeThrough) see.push_back(&r);
      }
    }
    REQUIRE(!see.empty());
    int rays = 0, same = 0, hits = 0, through = 0;
    for (int i = 0; i < 1200; ++i) {
      // From above the field, or anywhere in it, any way; or at a see-through face.
      Vec3 o{u(rng) * D[0], i % 2 ? D[1] + 40.0 : u(rng) * D[1], u(rng) * D[2]};
      Vec3 d{u(rng) * 2 - 1, i % 2 ? -0.2 - u(rng) : u(rng) * 2 - 1, u(rng) * 2 - 1};
      if (i % 4 >= 2) {
        const RtRect& r = *see[static_cast<size_t>(u(rng) * see.size()) % see.size()];
        const auto c = rtQuadCorners(r);
        const Vec3 at = (c[0] + c[2]) * 0.5 + Vec3{u(rng) - 0.5, u(rng) - 0.5, u(rng) - 0.5};
        d = at - o;
      }
      d = d.normalized();
      const bool stops = i % 3 == 0;
      const FieldHit a = marchFieldRt(f, groups, o, d, 1e6, stops);
      const FieldHit b = marchField(f, o, d, 1e6, 1 << 20, 0, stops);
      const RtQuery q = rtQuery(groups, o, d, 1e6);
      through += !q.seen.empty();  // walked from the query's faces
      ++rays;
      CAPTURE(i);
      const auto near = [](double x, double y) { return std::abs(x - y) <= 1e-6 * std::max(1.0, std::abs(y)); };
      const bool ok = a.hit == b.hit && near(a.pass, b.pass) && near(a.tint.x, b.tint.x) && near(a.tint.y, b.tint.y) &&
                      near(a.tint.z, b.tint.z) &&
                      (!a.hit || (a.voxel == b.voxel && a.axis == b.axis && std::abs(a.t - b.t) < 1e-6));
      if (!ok) MESSAGE("ray ", i, ": rt ", a.hit, " ", a.t, " pass ", a.pass, " tint ", a.tint.x, "; march ", b.hit, " ", b.t,
                       " pass ", b.pass, " tint ", b.tint.x, "; faces ", q.seen.size());
      same += ok;
      hits += b.hit;
    }
    CHECK(same == rays);
    CHECK(hits > rays / 6);
    CHECK(through > rays / 8);
  }
}
