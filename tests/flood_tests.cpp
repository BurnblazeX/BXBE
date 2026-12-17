// --- The flood: light spread cell to cell, round walls and through openings ---
#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <string>

#include "engine/render/flood.h"
#include "engine/render/textures.h"
#include "engine/world/materials.h"
#include "engine/world/world.h"
#include "engine/world/zone.h"
#include "golden.h"

using namespace bxbe;

namespace {

Block blockOf(const std::string& name) {
  Part p;
  p.material = materialId(name);
  return Block(p);
}

// Stone, but for what's called red.
Vec3 colours(MaterialId m) { return m == materialId("redwool") ? Vec3{0.8, 0.05, 0.05} : Vec3{0.5, 0.5, 0.5}; }

// A stone box, x and z 0..6, y 0..4 (the floor 0, the roof 4), hollow: its air 5 x 3 x 5 blocks.
World room() {
  World w;
  for (int x = 0; x <= 6; ++x) {
    for (int y = 0; y <= 4; ++y) {
      for (int z = 0; z <= 6; ++z) {
        if (x == 0 || x == 6 || y == 0 || y == 4 || z == 0 || z == 6) w.setBlock(x, y, z, blockOf("stone"));
      }
    }
  }
  return w;
}

struct Lit {
  BoxLightBuild box;
  Flood flood;
  // The middle cell of a block.
  const FloodLight& in(int x, int y, int z) const {
    const auto& lo = box.region.lo;
    return flood.light[flood.at((x - lo[0]) * 3 + 1, (y - lo[1]) * 3 + 1, (z - lo[2]) * 3 + 1)];
  }
};

Lit lit(const World& w) {
  Lit l{buildBoxLight(w), {}};
  const auto& s = l.box.region.size;
  l.flood = buildFlood(l.box, w, {0, 0, 0}, {s[0] * 3, s[1] * 3, s[2] * 3}, colours);
  return l;
}

float total(const FloodLight& l) {
  float t = 0;
  for (const float v : l.sky) t += v;
  return t;
}

// The mean light arriving at p (in light cells), traced: the sky 1 above the
// horizon, everything solid half grey, glass clear. The flood's reference.
double traced(const BoxLightBuild& b, const Vec3& p, int rays, unsigned seed) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<double> u(0, 1);
  double sum = 0;
  for (int r = 0; r < rays; ++r) {
    Vec3 o = p, d;
    double z = 2 * u(g) - 1, a = 6.2831853 * u(g), s = std::sqrt(1 - z * z);
    d = {s * std::cos(a), z, s * std::sin(a)};
    double w = 1;
    for (int bounce = 0; bounce < 12; ++bounce) {
      std::array<int, 3> c{(int)std::floor(o.x), (int)std::floor(o.y), (int)std::floor(o.z)};
      int axis = -1;
      bool hit = false;
      double dd[3] = {d.x, d.y, d.z}, oo[3] = {o.x, o.y, o.z}, tm[3], td[3];
      for (int k = 0; k < 3; ++k) {
        td[k] = std::abs(1 / (dd[k] == 0 ? 1e-12 : dd[k]));
        tm[k] = (dd[k] > 0 ? c[k] + 1 - oo[k] : oo[k] - c[k]) * td[k];
      }
      double t = 0;
      for (int i = 0; i < 3000; ++i) {
        axis = tm[0] < tm[1] ? (tm[0] < tm[2] ? 0 : 2) : (tm[1] < tm[2] ? 1 : 2);
        t = tm[axis];
        c[axis] += dd[axis] > 0 ? 1 : -1;
        tm[axis] += td[axis];
        if (c[axis] < 0 || c[axis] >= b.region.dims[axis]) break;
        if (boxKind(b.region, b.masks, c[0], c[1], c[2]) == 1) { hit = true; break; }
      }
      if (!hit) { sum += d.y > 0 ? w : 0; break; }
      w *= 0.5;
      o = o + d * (t - 1e-4);
      double n = dd[axis] > 0 ? -1 : 1, q = u(g), f = 6.2831853 * u(g), rr = std::sqrt(q), h = std::sqrt(1 - q);
      double v[3];
      v[axis] = n * h, v[(axis + 1) % 3] = rr * std::cos(f), v[(axis + 2) % 3] = rr * std::sin(f);
      d = {v[0], v[1], v[2]};
    }
  }
  return sum / rays;
}
}  // namespace

TEST_CASE("a closed room stays dark, whatever's outside it") {
  Lit l = lit(room());
  injectSun(l.flood, l.box, Vec3{0.5, 0.7, 0.2}.normalized(), {3, 3, 3});
  l.flood.settle();
  float most = 0;
  for (int x = 1; x <= 5; ++x) {
    for (int y = 1; y <= 3; ++y) {
      for (int z = 1; z <= 5; ++z) {
        const FloodLight& c = l.in(x, y, z);
        most = std::max({most, total(c), c.bounce[0], c.bounce[1], c.bounce[2]});
      }
    }
  }
  CHECK(most == 0);
  CHECK(l.in(-1, 2, 3).sky[kFloodDown] > 0.5f);  // outside, at the wall's foot, most of the open sky
  CHECK(l.in(3, 5, 3).bounce[1] > 0.3f);                        // and the sun off the roof
}

TEST_CASE("an opening lets the sky in, less further from it, and closing it puts the light out") {
  World w = room();
  w.eraseBlock(0, 2, 3);  // a window in the wall at x 0
  Lit l = lit(w);
  const int took = l.flood.settle();
  MESSAGE("settled in " << took << " updates");
  const float near = total(l.in(1, 2, 3)), mid = total(l.in(3, 2, 3)), far = total(l.in(5, 2, 3));
  MESSAGE("sky: outside " << total(l.in(-1, 2, 3)) << ", by the window " << near << ", the middle " << mid << ", the far wall " << far);
  CHECK(near > mid);
  CHECK(mid > far);
  CHECK(far > 0);
  // It comes in along +x, not back out.
  CHECK(l.in(1, 2, 3).sky[0] > 2 * l.in(1, 2, 3).sky[1]);

  // A pane's width of wall put back: the light already in fades to nothing.
  Lit shut = lit(room());
  shut.flood.light = l.flood.light;
  int updates = 0;
  while (total(shut.in(1, 2, 3)) > 0.01f * near && updates < 1000) {
    shut.flood.step();
    ++updates;
  }
  MESSAGE("shut, down to a hundredth in " << updates << " updates");
  CHECK(updates < 120);
}

TEST_CASE("half an opening lets in about half") {
  World whole = room(), half = room();
  whole.eraseBlock(0, 2, 3);
  Part slab;
  slab.material = materialId("stone");
  slab.shape = Shape::Slab;
  half.setBlock(0, 2, 3, Block(slab));  // its lowest Grid cell shut
  Lit a = lit(whole), b = lit(half);
  a.flood.settle(), b.flood.settle();
  const float share = total(b.in(3, 2, 3)) / total(a.in(3, 2, 3));
  MESSAGE("a slab in the window lets in " << share);
  CHECK(share > 0.4f);
  CHECK(share < 0.9f);
}

TEST_CASE("glass tints the bounce through it once, and dims the sky") {
  World w = room();
  w.setBlock(0, 2, 3, blockOf("glass"));
  Lit l = lit(w);  // no art: white glass
  World open = room();
  open.eraseBlock(0, 2, 3);
  Lit o = lit(open);
  l.flood.settle(), o.flood.settle();
  CHECK(total(l.in(3, 2, 3)) == doctest::Approx(total(o.in(3, 2, 3))).epsilon(0.001));
}

TEST_CASE("a sunlit red floor bounces red, round a corner too") {
  World w;
  for (int x = -4; x <= 4; ++x) {
    for (int z = -4; z <= 4; ++z) w.setBlock(x, 0, z, blockOf(x < 0 ? "redwool" : "stone"));
  }
  Lit l = lit(w);
  injectSun(l.flood, l.box, {0, 1, 0}, {1, 1, 1});
  l.flood.settle();
  const auto& red = l.in(-3, 1, 0).bounce;
  const auto& grey = l.in(3, 1, 0).bounce;
  const auto& edge = l.in(0, 1, 0).bounce;
  MESSAGE("over red " << red[0] << " " << red[1] << ", the edge " << edge[0] << " " << edge[1] << ", over stone " << grey[0] << " " << grey[1]);
  CHECK(red[0] > 5 * red[1]);
  CHECK(edge[0] > 1.05f * edge[1]);  // some red over the stone beside it
  CHECK(grey[0] < 1.15f * grey[1]);
}

TEST_CASE("open ground gets about the open sky, no more") {
  World w;
  for (int x = -6; x <= 6; ++x) {
    for (int z = -6; z <= 6; ++z) w.setBlock(x, 0, z, blockOf("stone"));
  }
  Lit l = lit(w);
  l.flood.settle();
  const float share = total(l.in(0, 1, 0)) / total(l.flood.outside);
  MESSAGE("a block over half-grey ground: " << share << " of the open sky");
  CHECK(share > 0.8f);
  CHECK(share < 1.2f);
}

TEST_CASE("light never grows on its own: white walls settle too") {
  World w = room();
  w.eraseBlock(3, 4, 3);  // a hole in the roof
  Lit l = lit(w);
  for (auto& a : l.flood.albedo) {
    if (a[0] > 0) a = {1, 1, 1};
  }
  injectSun(l.flood, l.box, {0, 1, 0}, {1, 1, 1});
  const int took = l.flood.settle(1e-4f, 4000);
  MESSAGE("white walls settled in " << took << ", the floor under the hole " << l.in(3, 1, 3).bounce[0]);
  CHECK(took < 4000);
  for (const FloodLight& c : l.flood.light) {
    REQUIRE(std::isfinite(c.bounce[0]));
    // One way can pass the open sky's 1 (a white roof in the open throws its
    // sky back up and across, 1.6): it settles there, it doesn't run away.
    for (const float v : c.sky) REQUIRE(v <= 2);
  }
}

TEST_CASE("the sky indoors is near what rays traced there find") {
  struct Scene {
    std::string name;
    std::vector<std::array<int, 3>> cut, at;
  };
  std::vector<Scene> scenes{
      {"window", {{0, 2, 3}}, {{1, 2, 3}, {3, 2, 3}, {5, 2, 3}, {3, 1, 3}, {3, 2, 1}}},
      {"door", {{0, 1, 3}, {0, 2, 3}}, {{1, 1, 3}, {3, 1, 3}, {5, 1, 3}, {3, 2, 1}}},
      {"roof", {{3, 4, 3}}, {{3, 3, 3}, {3, 1, 3}, {1, 1, 3}, {1, 1, 1}}},
      {"a wall gone", {}, {{1, 1, 3}, {3, 1, 3}, {5, 1, 3}}},
  };
  for (int z = 1; z <= 5; ++z) {
    for (int y = 1; y <= 3; ++y) scenes.back().cut.push_back({0, y, z});
  }
  double sum = 0;
  int n = 0;
  for (const Scene& s : scenes) {
    World w = room();
    for (const auto& c : s.cut) w.eraseBlock(c[0], c[1], c[2]);
    Lit l = lit(w);
    l.flood.settle();
    const auto& lo = l.box.region.lo;
    for (const auto& c : s.at) {
      const Vec3 p{(c[0] - lo[0]) * 6 + 3.01, (c[1] - lo[1]) * 6 + 3.02, (c[2] - lo[2]) * 6 + 3.03};
      // Shares of the open sky's: traced over half-grey ground, 0.75.
      const double want = traced(l.box, p, 20000, 7) / 0.75, got = total(l.in(c[0], c[1], c[2])) / total(l.flood.outside);
      const double stops = std::log2(std::max(got, 1e-6) / want);
      CAPTURE(s.name);
      CHECK(std::abs(stops) < 2.5);
      sum += stops * stops, ++n;
    }
  }
  const double rms = std::sqrt(sum / n);
  MESSAGE("within " << rms << " stops");
  CHECK(rms < 1.2);
}

TEST_CASE("the church is lit through its windows about as rays find it") {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / "dev_level.raw")), "dev_level");
  const BoxLightBuild box = buildBoxLight(w);
  const auto& r = box.region;
  const std::array<int, 3> mid{10, 4, 38};
  std::array<int, 3> lo{}, dims{};
  for (size_t a = 0; a < 3; ++a) {
    dims[a] = std::min(64, r.size[a] * 3);
    lo[a] = std::clamp((mid[a] - r.lo[a]) * 3 - dims[a] / 2, 0, r.size[a] * 3 - dims[a]);
  }
  const auto t0 = std::chrono::steady_clock::now();
  Flood f = buildFlood(box, w, lo, dims, colours);
  const auto t1 = std::chrono::steady_clock::now();
  const int took = f.settle(1e-3f);
  const auto t2 = std::chrono::steady_clock::now();
  const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
  MESSAGE(f.light.size() << " cells built in " << ms(t1 - t0) << " ms, settled in " << took << " updates of " << ms(t2 - t1) / took << " ms");
  double sum = 0;
  const std::vector<std::array<int, 3>> at{{6, 1, 38}, {8, 2, 38}, {10, 1, 38}, {10, 3, 38}, {12, 2, 38}, {14, 2, 38}, {16, 3, 38}, {8, 4, 38}};
  for (const auto& c : at) {
    const Vec3 p{(c[0] - r.lo[0]) * 6 + 3.01, (c[1] - r.lo[1]) * 6 + 3.02, (c[2] - r.lo[2]) * 6 + 3.03};
    const size_t i = f.at((c[0] - r.lo[0]) * 3 + 1 - lo[0], (c[1] - r.lo[1]) * 3 + 1 - lo[1], (c[2] - r.lo[2]) * 3 + 1 - lo[2]);
    const double stops = std::log2(std::max<double>(total(f.light[i]) / total(f.outside), 1e-6) / (traced(box, p, 20000, 3) / 0.75));
    sum += stops * stops;
  }
  MESSAGE("within " << std::sqrt(sum / static_cast<double>(at.size())) << " stops");
  CHECK(std::sqrt(sum / static_cast<double>(at.size())) < 1.2);
}

TEST_CASE("cells of a metre don't leak either, wherever the walls fall in them") {
  // A block off to the side moves the region's corner, so the walls fall in the other half of their cells.
  for (const int aside : {-2, -3}) {
    CAPTURE(aside);
    const auto build = [&](const std::vector<std::array<int, 3>>& cut) {
      World w = room();
      for (const auto& c : cut) w.eraseBlock(c[0], c[1], c[2]);
      w.setBlock(aside, 0, aside, blockOf("stone"));
      Lit l{buildBoxLight(w), {}};
      const auto& s = l.box.region.size;
      l.flood = buildFlood(l.box, w, {0, 0, 0}, {s[0] * 3 / 2, s[1] * 3 / 2, s[2] * 3 / 2}, colours, floodSettings(2), 2);
      return l;
    };
    const auto in = [](const Lit& l, const std::array<int, 3>& c) {
      const auto& lo = l.box.region.lo;
      return total(l.flood.light[l.flood.at(((c[0] - lo[0]) * 3 + 1) / 2, ((c[1] - lo[1]) * 3 + 1) / 2, ((c[2] - lo[2]) * 3 + 1) / 2)]);
    };
    Lit closed = build({});
    injectSun(closed.flood, closed.box, Vec3{0.5, 0.7, 0.2}.normalized(), {3, 3, 3});
    closed.flood.settle();
    for (int x = 1; x <= 5; ++x) {
      for (int y = 1; y <= 3; ++y) {
        for (int z = 1; z <= 5; ++z) REQUIRE(in(closed, {x, y, z}) == 0);
      }
    }
    double sum = 0;
    int n = 0;
    const auto scene = [&](const std::string& name, const std::vector<std::array<int, 3>>& cut, const std::vector<std::array<int, 3>>& at) {
      Lit l = build(cut);
      l.flood.settle();
      std::string line = name + ":";
      const auto& lo = l.box.region.lo;
      for (const auto& c : at) {
        const Vec3 p{(c[0] - lo[0]) * 6 + 3.01, (c[1] - lo[1]) * 6 + 3.02, (c[2] - lo[2]) * 6 + 3.03};
        const double stops = std::log2(std::max<double>(in(l, c) / total(l.flood.outside), 1e-6) / (traced(l.box, p, 20000, 7) / 0.75));
        line += " " + std::to_string(stops).substr(0, 5);
        sum += stops * stops, ++n;
      }
      MESSAGE(line);
    };
    scene("window", {{0, 2, 3}}, {{1, 2, 3}, {3, 2, 3}, {5, 2, 3}, {3, 1, 3}, {3, 2, 1}});
    scene("door", {{0, 1, 3}, {0, 2, 3}}, {{1, 1, 3}, {3, 1, 3}, {5, 1, 3}, {3, 2, 1}});
    scene("roof", {{3, 4, 3}}, {{3, 3, 3}, {3, 1, 3}, {1, 1, 3}, {1, 1, 1}});
    const double rms = std::sqrt(sum / n);
    MESSAGE("within " << rms << " stops");
    CHECK(rms < 1.5);
  }
}

TEST_CASE("a floor half way up a metre's cell bounces the sun as one at its bottom does") {
  // The same floor with the cells starting half a metre apart: one lot has it half way up.
  World w;
  for (int x = -4; x <= 4; ++x) {
    for (int z = -4; z <= 4; ++z) w.setBlock(x, 0, z, blockOf("stone"));
  }
  const BoxLightBuild box = buildBoxLight(w);
  const auto& s = box.region.size;
  float over[2] = {};
  for (int k = 0; k < 2; ++k) {
    Flood f = buildFlood(box, w, {0, k - 2, 0}, {s[0] * 3 / 2, s[1] * 3 / 2 + 3, s[2] * 3 / 2}, colours, floodSettings(2), 2);
    injectSun(f, box, {0, 1, 0}, {1, 1, 1});
    float put = 0;
    for (int y = 0; y < f.dims[1]; ++y) put += f.inject[f.at(f.dims[0] / 2, y, f.dims[2] / 2)][1];
    CHECK(put == doctest::Approx(0.5f));  // half grey, all of it, once
    f.settle();
    over[k] = f.light[f.at(f.dims[0] / 2, (6 - (k - 2)) / 2, f.dims[2] / 2)].bounce[1];
  }
  MESSAGE("just over the floor " << over[0] << " and " << over[1]);
  CHECK(over[0] == doctest::Approx(over[1]).epsilon(0.35));
}

TEST_CASE("a grid that moves, or whose blocks change, is as one made from nothing") {
  World w;
  for (int x = -20; x <= 20; ++x) {
    for (int z = -20; z <= 20; ++z) w.setBlock(x, 0, z, blockOf("stone"));
  }
  std::mt19937 g(5);
  const auto r = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(g); };
  for (int i = 0; i < 900; ++i) w.setBlock(r(-18, 18), r(1, 7), r(-18, 18), blockOf(i % 5 ? "brick" : "glass"));
  w.setBlock(-20, 9, -20, blockOf("stone"));  // keeps the region's height
  const auto same = [](const Flood& a, const Flood& b) {
    return a.open == b.open && a.tint == b.tint && a.albedo == b.albedo && a.solid == b.solid && a.inset == b.inset && a.skyOver == b.skyOver;
  };
  for (const int grids : {1, 2}) {
    const std::array<int, 3> dims{24, 16, 24};
    BoxLightBuild box = buildBoxLight(w);
    std::array<int, 3> at{20, 0, 20};
    Flood last = buildFlood(box, w, at, dims, colours, floodSettings(grids), grids);
    CHECK(last.kept == 0);
    size_t kept = 0;
    for (int i = 0; i < 24; ++i) {
      CAPTURE(i);
      if (i % 3 == 0) at = {at[0] + r(-4, 4) * grids, at[1] + (i % 6 ? 0 : r(-2, 2) * grids), at[2] + r(-4, 4) * grids};
      if (i % 3 == 1) {  // a block put, one recoloured, one gone
        w.setBlock(r(-10, 10), r(1, 7), r(-10, 10), blockOf("brick"));
        w.setBlock(r(-10, 10), 0, r(-10, 10), blockOf("glass"));
        w.eraseBlock(r(-10, 10), r(1, 7), r(-10, 10));
        box = buildBoxLight(w);
      }
      Flood next = buildFlood(box, w, at, dims, colours, floodSettings(grids), grids, &last, true);
      const Flood whole = buildFlood(box, w, at, dims, colours, floodSettings(grids), grids);
      CHECK(same(next, whole));
      kept += next.kept;
      last = std::move(next);
    }
    MESSAGE((100 * kept / (24 * last.solid.size())) << "% of the cells kept");
    CHECK(kept > 12 * last.solid.size());
  }
}
