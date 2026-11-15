// --- The ground, collision on the Grid and A*, against WebBXB's world.js (world.test.mjs) ---
#include <doctest/doctest.h>

#include <algorithm>
#include <format>
#include <set>

#include "engine/world/path.h"
#include "golden.h"

using namespace bxbe;

namespace {

World loadRaw(const std::string& name) {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / (name + ".raw"))), name);
  return w;
}

Cell cellOf(const JsonValue& v) {
  const auto& a = v.asArray();
  return {static_cast<int>(a[0].asNumber()), static_cast<int>(a[1].asNumber()), static_cast<int>(a[2].asNumber())};
}

std::string flat(const std::vector<Cell>& path) {
  std::string s;
  for (const Cell& c : path) s += std::format("{},{},{} ", c.x, c.y, c.z);
  return s;
}
std::string flat(const JsonValue& v) {
  std::string s;
  const auto& a = v.asArray();
  for (size_t i = 0; i + 2 < a.size(); i += 3) {
    s += std::format("{},{},{} ", a[i].asNumber(), a[i + 1].asNumber(), a[i + 2].asNumber());
  }
  return s;
}

// nullopt and null agree; numbers agree exactly (JSON carries the shortest
// digits that read back the same, so the same sums give the same doubles).
template <typename T>
bool same(const std::optional<T>& v, const JsonValue& j) {
  if (!v) return j.isNull();
  return j.isNumber() && static_cast<double>(*v) == j.asNumber();
}

// N, E, S, W.
constexpr int kDirs[4][2] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};

}  // namespace

TEST_CASE("every standable cell stands, steps and joins as in WebBXB") {
  const JsonValue g = golden::json("ground.json");
  for (const JsonValue& zone : g.get("zones")->asArray()) {
    const std::string name = zone.get("name")->asString();
    CAPTURE(name);
    const World w = loadRaw(name);
    size_t standable = 0;
    w.blocks().forEachBlock([&](int x, int y, int z, const Block&) { standable += isStandable(w, x, y, z); });
    if (name != "test_b") CHECK(standable == zone.get("cells")->asArray().size());  // test_b's are sampled
    for (const JsonValue& c : zone.get("cells")->asArray()) {
      const Cell at = cellOf(*c.get("c"));
      const std::string label = std::format("{} {} {}", at.x, at.y, at.z);
      CAPTURE(label);
      CHECK(isStandable(w, at.x, at.y, at.z));
      CHECK(surfaceLevel(w, at.x, at.y, at.z) == c.get("s")->asNumber());
      CHECK(surfaceHeight(w, at.x, at.y, at.z) == c.get("h")->asNumber());
      for (int d = 0; d < 4; ++d) {
        CHECK(edgeLevel(w, at.x, at.y, at.z, kDirs[d][0], kDirs[d][1]) == c.get("e")->asArray()[d].asNumber());
        CHECK(same(stepLevel(w, at.x, at.y, at.z, at.x + kDirs[d][0], at.z + kDirs[d][1]), c.get("n")->asArray()[d]));
      }
    }
    for (const JsonValue& t : zone.get("tops")->asArray()) {
      const auto& a = t.asArray();
      CHECK(same(columnTop(w, static_cast<int>(a[0].asNumber()), static_cast<int>(a[1].asNumber())), a[2]));
    }
  }
}

TEST_CASE("A* finds WebBXB's paths, ties and all") {
  const JsonValue g = golden::json("ground.json");
  for (const JsonValue& zone : g.get("zones")->asArray()) {
    const std::string name = zone.get("name")->asString();
    const World w = loadRaw(name);
    for (const JsonValue& p : zone.get("paths")->asArray()) {
      const Cell from = cellOf(*p.get("from")), to = cellOf(*p.get("to"));
      PathOptions options;
      options.diagonals = p.get("diag")->asBool();
      const std::string label = std::format("{}: {},{},{} to {},{},{}{}", name, from.x, from.y, from.z, to.x, to.y, to.z,
                                            options.diagonals ? " diag" : "");
      CAPTURE(label);
      CHECK(flat(findPath(w, from, to, options)) == flat(*p.get("path")));
    }
  }
}

TEST_CASE("points on the test area's shapes: surfaces, plants, solids") {
  const JsonValue g = golden::json("ground.json");
  const World w = loadRaw("test_area");
  const double F[] = {0, 0.25, 0.5, 0.75, 1}, I[] = {0.125, 0.375, 0.625, 0.875};
  REQUIRE(g.get("points")->asArray().size() > 50);
  for (const JsonValue& p : g.get("points")->asArray()) {
    const Cell at = cellOf(*p.get("c"));
    const std::string label = std::format("{} {} {}", at.x, at.y, at.z);
    CAPTURE(label);
    size_t i = 0;
    for (double fx : F) {
      for (double fz : F) {
        CHECK(same(surfaceLevelAt(w, at.x, at.y, at.z, fx, fz), p.get("at")->asArray()[i]));
        CHECK(same(natureLevelAt(w, at.x, at.y, at.z, fx, fz), p.get("nature")->asArray()[i]));
        ++i;
      }
    }
    std::string solid, clear;
    for (double fx : I) {
      for (double fy : I) {
        for (double fz : I) {
          const double wx = (at.x + fx - 0.5) * 1.5, wy = (at.y + fy - 0.5) * 1.5, wz = (at.z + fz - 0.5) * 1.5;
          solid += isSolidAt(w, wx, wy, wz) ? '1' : '0';
          clear += isSolidAt(w, wx, wy, wz, 0.1) ? '1' : '0';
        }
      }
    }
    CHECK(solid == p.get("solid")->asString());
    CHECK(clear == p.get("clear")->asString());
  }
  for (const JsonValue& r : g.get("ground")->asArray()) {
    const auto& a = r.asArray();
    const Cell at{static_cast<int>(a[0].asNumber()), static_cast<int>(a[1].asNumber()), static_cast<int>(a[2].asNumber())};
    const double ox = a[3].asNumber(), oz = a[4].asNumber();
    CHECK(groundHeightAt(w, at, (at.x + ox) * 1.5, (at.z + oz) * 1.5) == a[5].asNumber());
  }
}

TEST_CASE("model bounds block the body by Grid cell, not by tile") {
  const JsonValue g = golden::json("collision.json");
  World w = loadRaw("test_area");
  for (const JsonValue& b : g.get("bounds")->asArray()) {
    std::array<double, 3> lo{}, hi{};
    for (int a = 0; a < 3; ++a) {
      lo[a] = b.get("min")->asArray()[a].asNumber() * kBlockMetres / 12;  // WebBXB's texels, 12 a block
      hi[a] = b.get("max")->asArray()[a].asNumber() * kBlockMetres / 12;
    }
    w.solids.addBox(lo, hi);
  }
  std::set<std::string> ours, theirs;
  for (const auto& c : w.solids.cells()) ours.insert(std::format("{},{},{}", c[0], c[1], c[2]));
  for (const JsonValue& c : g.get("cells")->asArray()) theirs.insert(c.asString());
  CHECK(ours == theirs);
  // bodyFits as the golden data asked it: on a tile's ground, offset within it.
  size_t k = 0;
  const auto& fits = g.get("fits")->asArray();
  for (int x = 2; x <= 17; ++x) {
    for (int z = 1; z <= 14; ++z) {
      for (int o = 0; o < 6; ++o, ++k) {
        const auto& a = fits[k].asArray();
        CHECK(bodyFits(w, a[0].asNumber(), surfaceHeight(w, x, 0, z), a[1].asNumber()) == (a[2].asNumber() == 1));
      }
    }
  }
  CHECK(k == fits.size());
  for (const JsonValue& c : g.get("crosses")->asArray()) {
    const auto& a = c.asArray();
    const Cell from{static_cast<int>(a[0].asNumber()), 0, static_cast<int>(a[1].asNumber())};
    const Cell to{from.x + static_cast<int>(a[2].asNumber()), 0, from.z + static_cast<int>(a[3].asNumber())};
    CHECK(canCross(w, from, to) == (a[4].asNumber() == 1));
  }
  for (const JsonValue& p : g.get("paths")->asArray()) {
    PathOptions options;
    options.diagonals = p.get("diag")->asBool();
    CHECK(flat(findPath(w, cellOf(*p.get("from")), cellOf(*p.get("to")), options)) == flat(*p.get("path")));
  }
}

TEST_CASE("occupants: a tile is entered by one at a time") {
  World w = loadRaw("test_area");
  const Cell a{8, 0, 8}, b{14, 0, 8};
  CHECK_FALSE(findPath(w, a, b).empty());
  w.setOccupant(b.x, b.y, b.z, 7);
  CHECK(w.occupant(b.x, b.y, b.z) == 7);
  CHECK(findPath(w, a, b).empty());  // the target is taken
  w.vacate(b.x, b.y, b.z, 9);         // not the occupant: no change
  CHECK(w.occupant(b.x, b.y, b.z) == 7);
  w.vacate(b.x, b.y, b.z, 7);
  CHECK(w.occupant(b.x, b.y, b.z) == 0);
  w.setOccupant(b.x, b.y, b.z, 7);
  w.eraseBlock(b.x, b.y, b.z);  // an emptied cell takes its occupant with it
  CHECK(w.occupant(b.x, b.y, b.z) == 0);
  // An arena keeps the search inside it.
  PathOptions arena;
  arena.within = [](const Cell& c) { return c.x <= 10; };
  CHECK(findPath(w, a, {12, 0, 8}, arena).empty());
  CHECK(pathDistance({0, 0, 0}, {2, -1, 3}) == 6);
}

TEST_CASE("a click lands on the first tile top its ray meets, past sides and covered blocks") {
  World w;
  Part stone;
  stone.material = materialId("stone");
  for (int x = -3; x <= 3; ++x) {
    for (int z = -2; z <= 2; ++z) w.setBlock(x, 0, z, Block(stone));
  }
  w.setBlock(1, 1, 0, Block(stone));   // a block on the floor: stood on at y 1
  w.setBlock(-2, 1, 0, Block(stone));  // covers (-2, 0, 0)
  const Vec3 down{0, -1, 0};
  CHECK(pickTile(w, {0.2, 10, 0.3}, down) == Cell{0, 0, 0});
  CHECK(pickTile(w, {1.5, 10, 0}, down) == Cell{1, 1, 0});
  CHECK(pickTile(w, {-3, 10, 0.1}, down) == Cell{-2, 1, 0});
  CHECK(!pickTile(w, {9, 10, 0}, down));
  // Slanted, from up and to one side, onto the middle of (-1, 0, 0).
  const Vec3 back = Vec3{0.3, 0.9, 0.2}.normalized();
  const Vec3 at{-1.4, 0.75, 0.1};
  CHECK(pickTile(w, at + back * 20, back * -1) == Cell{-1, 0, 0});
  // Into the block's side, low: through it, and over the floor's edge.
  CHECK(!pickTile(w, {-3, 1.2, 0}, Vec3{1, -0.05, 0}.normalized()));
  // Down at 45 degrees from the west: crossing the block's top height over
  // its column, its top; crossing it short of the column, into its side and
  // on under the floor's (covered) and its neighbour's tops - nothing.
  CHECK(pickTile(w, {0.3, 3.0, 0}, Vec3{1, -1, 0}.normalized()) == Cell{1, 1, 0});
  CHECK(!pickTile(w, {-0.3, 3.0, 0}, Vec3{1, -1, 0}.normalized()));
}

TEST_CASE("the hover border's outline lies on the tile's surface") {
  World w;
  Part stone;
  stone.material = materialId("stone");
  w.setBlock(0, 0, 0, Block(stone));
  w.setBlock(2, 0, 0, Block(partFromRow(JsonValue::array({"stone", "slope", "E"}))));
  for (double h : outlineHeights(w, {0, 0, 0}, 0.475)) CHECK(h == doctest::Approx(surfaceHeight(w, 0, 0, 0)));
  // A slope: one side of the square higher than the other, its middle between.
  const auto s = outlineHeights(w, {2, 0, 0}, 0.475);
  CHECK(s[0] != doctest::Approx(s[2]));
  CHECK(s[0] == doctest::Approx(s[6]));
  CHECK(s[1] == doctest::Approx(surfaceHeight(w, 2, 0, 0)).epsilon(0.05));
}
