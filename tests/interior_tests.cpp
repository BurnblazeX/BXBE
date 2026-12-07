// --- Interiors: the roof, walls and inside as WebBXB finds them (core/interior.js) ---
#include <doctest/doctest.h>

#include <algorithm>
#include <string>

#include "engine/world/interior.h"
#include "engine/world/materials.h"
#include "engine/world/zone.h"
#include "golden.h"

using namespace bxbe;

TEST_CASE("interiors are found as WebBXB finds them") {
  const JsonValue g = golden::json("interior.json");
  for (const std::string name : {"dev_level", "test_b"}) {
    World w;
    w.load(unpackZone(golden::bytes(golden::dir() / (name + ".raw"))), name);
    const auto& cases = g.get(name)->get("cases")->asArray();
    REQUIRE(!cases.empty());
    for (const JsonValue& e : cases) {
      const auto& c = e.get("cell")->asArray();
      const Cell cell{static_cast<int>(c[0].asNumber()), static_cast<int>(c[1].asNumber()), static_cast<int>(c[2].asNumber())};
      CAPTURE(name);
      CAPTURE(cell.x);
      CAPTURE(cell.z);
      const auto in = buildInterior(w, cell);
      REQUIRE(in);
      CHECK(in->roofY == static_cast<int>(e.get("roofY")->asNumber()));
      std::vector<int> roof = in->roof;
      std::sort(roof.begin(), roof.end());
      std::vector<int> wantRoof;
      for (const JsonValue& v : e.get("roof")->asArray()) wantRoof.push_back(static_cast<int>(v.asNumber()));
      CHECK(roof == wantRoof);
      std::vector<std::array<int, 2>> walls, wantWalls;
      for (const auto& wl : in->walls) walls.push_back({wl.i, wl.sides});
      std::sort(walls.begin(), walls.end());
      for (const JsonValue& v : e.get("walls")->asArray()) {
        wantWalls.push_back({static_cast<int>(v.asArray()[0].asNumber()), static_cast<int>(v.asArray()[1].asNumber())});
      }
      CHECK(walls == wantWalls);
      std::vector<std::array<int, 2>> inside = in->inside, wantInside;
      std::sort(inside.begin(), inside.end());
      for (const JsonValue& v : e.get("inside")->asArray()) {
        wantInside.push_back({static_cast<int>(v.asArray()[0].asNumber()), static_cast<int>(v.asArray()[1].asNumber())});
      }
      CHECK(inside == wantInside);
    }
  }
}

TEST_CASE("an attached building's roof and walls stay: only the one the player is in lifts") {
  // Two houses in a row, x 0..6 and 6..12 (the wall at x 6 shared), z 0..6,
  // walls two high, one flat roof over both at y 3; a door in each front
  // (z 0) and the street open in front.
  World w;
  Part stone;
  stone.material = materialId("stone");
  for (int x = -3; x <= 15; ++x) {
    for (int z = -4; z <= 9; ++z) w.setBlock(x, 0, z, Block(stone));
  }
  for (int x = 0; x <= 12; ++x) {
    for (int z = 0; z <= 6; ++z) {
      w.setBlock(x, 3, z, Block(stone));
      const bool wall = x == 0 || x == 6 || x == 12 || z == 0 || z == 6;
      const bool door = z == 0 && (x == 3 || x == 9);
      if (!wall) continue;
      if (!door) w.setBlock(x, 1, z, Block(stone));
      if (!door) w.setBlock(x, 2, z, Block(stone));
      if (door) w.setBlock(x, 2, z, Block(stone));  // the lintel
    }
  }
  const Cell cell{3, 1, 3};
  const auto in = buildInterior(w, cell);
  REQUIRE(in);
  CHECK(in->roofY == 3);
  const auto [W, H, D] = kInteriorDims;
  const auto xOf = [&](int i) { return in->origin.x + i % W; };
  int mine = 0, theirs = 0;
  for (int i : in->roof) (xOf(i) <= 6 ? mine : theirs)++;
  CHECK(mine == 7 * 7);  // the house's roof, its walls' tops with it
  CHECK(theirs == 0);
  for (const auto& wall : in->walls) CHECK(wall.x <= 6);
  for (const auto& [x, z] : in->inside) CHECK(x <= 6);
  // From the other house, the same the other way.
  const auto other = buildInterior(w, {9, 1, 3});
  REQUIRE(other);
  for (int i : other->roof) CHECK(other->origin.x + i % W >= 6);
}

TEST_CASE("cells ease toward their targets, and follow the mask as it moves") {
  std::unordered_map<int, double> values;
  const std::unordered_map<int, double> targets{{5, 1.0}};
  CHECK(easeCells(values, targets, 0.1));
  CHECK(values.at(5) == doctest::Approx(0.4));
  easeCells(values, targets, 1.0);
  CHECK(values.at(5) == 1.0);
  CHECK_FALSE(easeCells(values, targets, 0.1));
  easeCells(values, {}, 1.0);
  CHECK(values.empty());
  // A cell keeps its value under the mask's new origin.
  const Cell a{0, 0, 0}, b{1, 0, 0};
  const int i = maskIndex(a, 10, 10, 10);
  const auto moved = rekeyCells({{i, 0.5}}, a, b);
  CHECK(moved.at(maskIndex(b, 10, 10, 10)) == 0.5);
}
