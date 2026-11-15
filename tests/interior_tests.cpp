// --- Interiors: the roof, walls and inside as WebBXB finds them (core/interior.js) ---
#include <doctest/doctest.h>

#include <algorithm>
#include <string>

#include "engine/world/interior.h"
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
