// --- Interiors: the roof, walls and inside as WebBXB finds them (core/interior.js) ---
#include <doctest/doctest.h>

#include <algorithm>
#include <format>
#include <string>
#include <tuple>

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

TEST_CASE("walls and roofs are read from the parts' Grid cells, not the tile") {
  const auto block = [](const char* json) { return *blockFromRows(*parseJson(json)); };
  World w;
  w.setBlock(0, 0, 0, block(R"([["marble","slab"]])"));
  CHECK(roofAt(w, 0, 0, 0));
  CHECK_FALSE(wallAt(w, 0, 0, 0));
  w.setBlock(1, 0, 0, block(R"([["marble","pane"]])"));
  CHECK(wallAt(w, 1, 0, 0));
  CHECK_FALSE(roofAt(w, 1, 0, 0));
  // A segment on the floor is neither; packed with glass first, a stone pane is still a wall.
  w.setBlock(2, 0, 0, block(R"([["marble","segment"]])"));
  CHECK(opaqueAt(w, 2, 0, 0));
  CHECK_FALSE(wallAt(w, 2, 0, 0));
  CHECK_FALSE(roofAt(w, 2, 0, 0));
  w.setBlock(3, 0, 0, block(R"([["glass","pane"],["marble","pane",null,null,2]])"));
  CHECK(wallAt(w, 3, 0, 0));

  // A room 5 x 5 inside, a slab roof: a ledge of segments in it doesn't wall
  // it off, and the room is the same from the floor and standing on the ledge.
  World r;
  for (int x = -1; x <= 5; ++x) {
    for (int z = -1; z <= 5; ++z) {
      r.setBlock(x, 0, z, block(R"([["marble"]])"));
      r.setBlock(x, 4, z, block(R"([["marble","slab"]])"));
      const bool edge = x == -1 || x == 5 || z == -1 || z == 5;
      for (int y = 1; y <= 3 && edge; ++y) r.setBlock(x, y, z, block(R"([["marble"]])"));
    }
  }
  for (int z = 0; z <= 4; ++z) r.setBlock(2, 1, z, block(R"([["marble","segment","S"]])"));
  const auto floor = buildInterior(r, Cell{0, 1, 2});
  const auto ledge = buildInterior(r, Cell{2, 1, 2});
  REQUIRE(floor);
  REQUIRE(ledge);
  CHECK(floor->inside.size() == 7 * 7);
  CHECK(ledge->inside.size() == floor->inside.size());
  CHECK(ledge->walls.size() == floor->walls.size());
}

TEST_CASE("a room walled by panes inside its edge tiles is found from every Grid spot, and stops at its panes") {
  const auto block = [](const std::string& json) { return *blockFromRows(*parseJson(json)); };
  World w;
  for (int x = -2; x <= 7; ++x) {
    for (int z = -7; z <= 7; ++z) w.setBlock(x, 0, z, block(R"([["marble"]])"));
  }
  // Room A: tiles 0..4 x 0..4, walls two high as panes on the room's outer side of its edge tiles, a roof at 3.
  for (int x = 0; x <= 4; ++x) {
    for (int z = 0; z <= 4; ++z) {
      std::string rows;
      if (z == 0) rows += R"(["stoneBricks","pane","S"],)";
      if (z == 4) rows += R"(["stoneBricks","pane","S",null,18],)";
      if (x == 0) rows += R"(["stoneBricks","pane","E"],)";
      if (x == 4) rows += R"(["stoneBricks","pane","E",null,2],)";
      if (!rows.empty()) {
        rows.pop_back();
        for (int y = 1; y <= 2; ++y) w.setBlock(x, y, z, block("[" + rows + "]"));
      }
      w.setBlock(x, 3, z, block(R"([["stoneBricks"]])"));
    }
  }
  // Building B behind its north wall: walls six high, a roof at 7.
  for (int x = -1; x <= 5; ++x) {
    for (int z = -5; z <= -1; ++z) {
      const bool wall = x == -1 || x == 5 || z == -5 || z == -1;
      for (int y = 1; y <= 6 && wall; ++y) w.setBlock(x, y, z, block(R"([["stoneBricks"]])"));
      w.setBlock(x, 7, z, block(R"([["stoneBricks"]])"));
    }
  }
  const auto [W, H, D] = kInteriorDims;
  int moves = 0;
  for (int gx = 0; gx < 15; ++gx) {
    for (int gz = 0; gz < 15; ++gz) {
      const Cell c{gx / 3, 1, gz / 3};
      if (opaqueCells(w, c.x, 1, c.z).test(static_cast<size_t>(cellAt(gx % 3, 0, gz % 3)))) continue;  // in a pane
      CAPTURE(gx);
      CAPTURE(gz);
      const auto in = buildInterior(w, c, std::array<int, 2>{gx, gz});
      REQUIRE(in);
      CHECK(in->roofY == 3);
      int behind = 0;
      for (int i : in->roof) behind += in->origin.z + i / (W * H) < 0;
      for (const auto& wall : in->walls) behind += wall.z < 0;
      CHECK(behind == 0);
      // Built again from any of its `same` columns, the interior is this one.
      // In world cells: a moved interior keeps its mask where it was.
      const auto key = [&](const Interior& r) {
        const auto world = [&](int i) {
          return std::array<int, 3>{r.origin.x + i % W, r.origin.y + (i / W) % H, r.origin.z + i / (W * H)};
        };
        std::vector<std::array<int, 3>> roof;
        for (int i : r.roof) roof.push_back(world(i));
        std::vector<std::array<int, 4>> walls;
        for (const auto& wl : r.walls) walls.push_back({world(wl.i)[0], world(wl.i)[1], world(wl.i)[2], wl.sides});
        auto inside = r.inside, same = r.same;
        std::sort(roof.begin(), roof.end());
        std::sort(walls.begin(), walls.end());
        std::sort(inside.begin(), inside.end());
        std::sort(same.begin(), same.end());
        return std::tuple(r.roofY, roof, walls, inside, same);
      };
      CHECK(std::find(in->same.begin(), in->same.end(), std::array<int, 2>{gx, gz}) != in->same.end());
      for (const auto& s : in->same) {
        const auto again = buildInterior(w, c, s);
        REQUIRE(again);
        CHECK(key(*again) == key(*in));
      }
      // Moved into another tile, it's what a build from there finds (a sample of the moves).
      if (gx % 3 != 1 || gz % 3 != 1) continue;
      for (const auto& s : in->movable) {
        if ((s[0] + s[1]) % 4 != 0) continue;
        const Cell to{s[0] / 3, 1, s[1] / 3};
        const auto moved = movedInterior(w, *in, to, s);
        if (!moved) continue;
        ++moves;
        const auto built = buildInterior(w, to, s);
        REQUIRE(built);
        CHECK(key(*moved) == key(*built));
        CHECK(moved->movable == built->movable);
      }
    }
  }
  CHECK(moves > 0);
}
