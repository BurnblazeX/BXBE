// --- Characters walking and holding their block (WebBXB game/movement.js, movement.test.mjs) ---
#include <doctest/doctest.h>

#include <cmath>
#include <format>

#include "engine/world/orders.h"
#include "engine/world/character.h"
#include "engine/world/gridwalk.h"
#include "engine/world/movement.h"
#include "golden.h"

using namespace bxbe;

namespace {

const double B = kBlockMetres;
constexpr EntityId kP = 1, kQ = 2;

Block grass() { return *blockFromRows(JsonValue::array({JsonValue::array({"grass"})})); }

// A flat 6 x 6 floor at y 0.
World floorWorld() {
  World w;
  for (int x = 0; x < 6; ++x) {
    for (int z = 0; z < 6; ++z) w.setBlock(x, 0, z, grass());
  }
  return w;
}

Walker character(World& world, EntityId id, int x, int z) {
  Walker c;
  c.id = id;
  c.at = {x, 0, z};
  c.position = standPosition(world, c.at);
  occupy(world, c);
  return c;
}

// The test area with the golden data's model bounds in it.
World testArea(const JsonValue& bounds) {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / "test_area.raw")), "test_area");
  for (const JsonValue& b : bounds.asArray()) {
    std::array<double, 3> lo{}, hi{};
    for (int a = 0; a < 3; ++a) {
      lo[a] = b.get("min")->asArray()[a].asNumber() * B / 12;
      hi[a] = b.get("max")->asArray()[a].asNumber() * B / 12;
    }
    w.solids.addBox(lo, hi);
  }
  return w;
}

Cell cellOf(const JsonValue& v) {
  const auto& a = v.asArray();
  return {static_cast<int>(a[0].asNumber()), static_cast<int>(a[1].asNumber()), static_cast<int>(a[2].asNumber())};
}

// A recorded frame: [frame, x, y, z, cell x, y, z, facing right].
void checkFrame(const Walker& w, const JsonValue& row) {
  const auto& a = row.asArray();
  const std::string label = std::format("frame {}", a[0].asNumber());
  CAPTURE(label);
  // Within a nanometre: heading's cos and sin are the maths library's.
  CHECK(w.position.x == doctest::Approx(a[1].asNumber()).epsilon(1e-12).scale(1));
  CHECK(w.position.y == doctest::Approx(a[2].asNumber()).epsilon(1e-12).scale(1));
  CHECK(w.position.z == doctest::Approx(a[3].asNumber()).epsilon(1e-12).scale(1));
  CHECK(w.at == cellOf(JsonValue::array({a[4], a[5], a[6]})));
  CHECK(w.facingRight == (a[7].asNumber() == 1));
}

}  // namespace

TEST_CASE("each character holds its own block") {
  World w = floorWorld();
  Walker a = character(w, kP, 1, 1);
  character(w, kQ, 2, 1);
  CHECK(w.occupant(1, 0, 1) == kP);
  CHECK(w.occupant(2, 0, 1) == kQ);
  a.at = {2, 0, 1};
  vacate(w, a);
  CHECK(w.occupant(2, 0, 1) == kQ);  // vacating never clears another's
}

TEST_CASE("following a path") {
  World w = floorWorld();
  Walker p = character(w, kP, 0, 0);
  std::deque<Cell> path = {{1, 0, 0}};
  CHECK_FALSE(followPath(w, p, path, 8, 0.1, 0));  // 0.8 m: not there yet
  CHECK(p.position.x == doctest::Approx(0.8));
  CHECK(w.occupant(0, 0, 0) == kP);  // arrival-only occupancy stays put
  CHECK(p.facingRight);              // walking +x at heading 0
  CHECK(followPath(w, p, path, 8, 0.1, 0));
  CHECK(p.position.x == doctest::Approx(B));
  CHECK(p.at == Cell{1, 0, 0});
  CHECK(path.empty());
  CHECK(w.occupant(0, 0, 0) == 0);
  CHECK(w.occupant(1, 0, 0) == kP);

  World w2 = floorWorld();
  Walker q = character(w2, kP, 0, 0);
  std::deque<Cell> path2 = {{1, 0, 0}};
  followPath(w2, q, path2, 8, 0.1, 0, true);  // past the column edge at 0.75 m
  CHECK(w2.occupant(1, 0, 0) == kP);          // continuous: the column it's over holds it
  CHECK(w2.occupant(0, 0, 0) == 0);
  CHECK(q.at.x == 1);
}

TEST_CASE("walking on the keys") {
  {
    World w = floorWorld();
    Walker p = character(w, kP, 1, 1);
    walk(w, p, {.d = true}, 0, 0.1, kRunSpeed);
    CHECK(p.position.x == doctest::Approx(B + 0.1 * kRunSpeed));
    CHECK(p.at.x == 2);
    CHECK(w.occupant(2, 0, 1) == kP);
  }
  {
    World w = floorWorld();
    Walker p = character(w, kP, 1, 1);
    walk(w, p, {.d = true}, 0, 0.1);
    CHECK(p.position.x == doctest::Approx(B + 0.1 * kWalkSpeed));  // walking: half the sprint
  }
  {
    World w = floorWorld();
    Walker p = character(w, kP, 1, 1);
    character(w, kQ, 2, 1);
    walk(w, p, {.d = true}, 0, 0.1, kRunSpeed);  // a step that reaches into the next tile
    CHECK(p.position.x == doctest::Approx(B));  // blocked by another's block
    p.position.x = B + 0.7;
    walk(w, p, {.s = true, .d = true}, 0, 0.1);
    CHECK(p.position.z > B);  // diagonal into it slides along z
    CHECK(p.position.x == B + 0.7);
  }
  {
    World w = floorWorld();
    w.setBlock(2, 1, 1, grass());  // a full block up: a jump, not a step
    Walker p = character(w, kP, 1, 1);
    walk(w, p, {.d = true}, 0, 0.1, kRunSpeed);
    CHECK(p.position.x == doctest::Approx(B));
  }
  {
    // Two walls meeting at a corner, the tile beyond open: the body may not slip between them.
    World w = floorWorld();
    w.setBlock(2, 1, 1, grass());
    w.setBlock(1, 1, 2, grass());
    Walker p = character(w, kP, 1, 1);
    for (int i = 0; i < 40; ++i) walk(w, p, {.s = true, .d = true}, 0, 0.02);
    CHECK(p.at == Cell{1, 0, 1});
    CHECK(p.position.x <= 1.5 * B - 0.25 + 1e-9);
    CHECK(p.position.z <= 1.5 * B - 0.25 + 1e-9);
  }
  {
    World w = floorWorld();
    w.setBlock(2, 1, 1, grass());
    Walker p = character(w, kP, 1, 1);
    for (int i = 0; i < 40; ++i) walk(w, p, {.d = true}, 0, 0.01);
    CHECK(p.position.x <= 1.5 * B - 0.25 + 1e-9);  // stops at the wall's face
    CHECK(p.position.x > 1.5 * B - 0.25 - 0.1);    // and gets close to it
  }
}

TEST_CASE("walks over the test area go as WebBXB's, frame by frame") {
  const JsonValue g = golden::json("movement.json");
  const JsonValue bounds = *golden::json("collision.json").get("bounds");
  const double dt = 1.0 / 60;
  for (const JsonValue& run : g.get("walks")->asArray()) {
    World w = testArea(bounds);
    EntityId next = 10;
    for (const JsonValue& o : run.get("others")->asArray()) {
      Walker other;
      other.id = next++;
      other.at = {static_cast<int>(o.asArray()[1].asNumber()), 0, static_cast<int>(o.asArray()[2].asNumber())};
      occupy(w, other);
    }
    Walker p;
    p.alongGround = false;  // WebBXB set speeds across the ground
    p.id = kP;
    p.at = cellOf(*run.get("start"));
    p.position = standPosition(w, p.at);
    occupy(w, p);
    const auto& frames = run.get("frames")->asArray();
    size_t k = 0;
    int f = 0;
    for (const JsonValue& seg : run.get("segs")->asArray()) {
      const JsonValue& keys = seg.asArray()[0];
      auto held = [&](const char* key) { return keys.get(key) && keys.get(key)->asBool(); };
      const WalkKeys wk{held("w"), held("a"), held("s"), held("d")};
      const double heading = seg.asArray()[1].asNumber();
      for (int i = 0; i < 60; ++i, ++f) {
        walk(w, p, wk, heading, dt, kRunSpeed);  // WebBXB's walk is BXBE's sprint
        followGround(w, p, dt);
        if (f % 5 == 0) checkFrame(p, frames[k++]);
      }
    }
    checkFrame(p, frames[k++]);
    CHECK(k == frames.size());
  }
}

TEST_CASE("paths over the test area are walked as WebBXB walks them") {
  const JsonValue g = golden::json("movement.json");
  const JsonValue bounds = *golden::json("collision.json").get("bounds");
  const double dt = 1.0 / 60;
  for (const JsonValue& run : g.get("paths")->asArray()) {
    World w = testArea(bounds);
    Walker p;
    p.alongGround = false;  // WebBXB set speeds across the ground
    p.id = kP;
    p.at = cellOf(*run.get("from"));
    p.position = standPosition(w, p.at);
    occupy(w, p);
    const auto found = findPath(w, p.at, cellOf(*run.get("to")));
    std::deque<Cell> path(found.begin(), found.end());
    REQUIRE_FALSE(path.empty());
    const auto& frames = run.get("frames")->asArray();
    const double heading = run.get("heading")->asNumber();
    const bool continuous = run.get("continuous")->asBool();
    size_t k = 0;
    int f = 0;
    while (!path.empty() && f < 3000) {
      followPath(w, p, path, kRunSpeed, dt, heading, continuous);  // WebBXB's walk
      followGround(w, p, dt);
      if (f % 5 == 0) checkFrame(p, frames[k++]);
      ++f;
    }
    checkFrame(p, frames[k++]);
    CHECK(k == frames.size());
    CHECK(p.at == cellOf(*run.get("to")));
  }
}

TEST_CASE("speeds are along the ground: a slope or stairs is climbed no faster than the flat") {
  World w;
  for (int x = -2; x <= 6; ++x) w.setBlock(x, 0, 0, grass());
  w.setBlock(1, 0, 0, *blockFromRows(JsonValue::array({JsonValue::array({"grass", "slope", "E", "high"})})));
  for (int x = 2; x <= 6; ++x) w.setBlock(x, 1, 0, grass());
  Walker p = character(w, kP, 1, 0);
  const double scale = climbScale(w, p, 1, 0);
  const double ahead = groundHeightAt(w, p.at, B + kGradeWindow / 2, 0) - groundHeightAt(w, p.at, B - kGradeWindow / 2, 0);
  const double grade = std::abs(ahead) / kGradeWindow;
  CHECK(grade > 0.3);  // it's a climb
  CHECK(scale == doctest::Approx(1 / std::sqrt(1 + grade * grade)));
  // The step along the ground is the speed's: horizontal and vertical together.
  const double dt = 1.0 / 60;
  const Vec3 was = p.position;
  walk(w, p, WalkKeys{.d = true}, 0, dt, kWalkSpeed);
  const double run = std::abs(p.position.x - was.x);
  CHECK(run == doctest::Approx(kWalkSpeed * dt * scale));
  CHECK(std::sqrt(run * run + (run * grade) * (run * grade)) == doctest::Approx(kWalkSpeed * dt));
  // On the flat, nothing changes; and off, it's across the ground as WebBXB.
  Walker f = character(w, kQ, -1, 0);
  CHECK(climbScale(w, f, 1, 0) == 1.0);
  p.alongGround = false;
  CHECK(climbScale(w, p, 1, 0) == 1.0);
}

TEST_CASE("stairs are climbed at their mean slope, not a step at a time") {
  World w;
  for (int x = -2; x <= 6; ++x) w.setBlock(x, 0, 0, grass());
  w.setBlock(1, 0, 0, *blockFromRows(JsonValue::array({JsonValue::array({"grass", "steps", "E", "three"})})));
  for (int x = 2; x <= 6; ++x) w.setBlock(x, 1, 0, grass());
  Walker p = character(w, kP, 1, 0);
  // Across the block, wherever the window lies within it (its treads are
  // half a metre, as the window), the same scale.
  double lo = 1, hi = 0;
  for (int i = 0; i < 10; ++i) {
    p.position.x = B - B / 2 + kGradeWindow / 2 + (B - kGradeWindow) * i / 10;
    const double s = climbScale(w, p, 1, 0);
    lo = std::min(lo, s);
    hi = std::max(hi, s);
  }
  CAPTURE(lo);
  CAPTURE(hi);
  CHECK(hi < 0.99);  // a climb
  CHECK(hi - lo < 1e-9);
}

// --- Explore walks the Grid (gridwalk.h) ---

namespace {

// The floor with a pane of stone on tile (2, 1, 2), standing in its first
// Grid column of x (column 6), the tile's whole depth: a wall a column thick.
World paneWorld() {
  World w = floorWorld();
  Part pane;
  pane.material = materialId("stone");
  pane.shape = Shape::Pane;
  pane.facing = Facing::E;
  pane.at = cellAt(0, 0, 0);
  w.setBlock(2, 1, 2, Block(pane));
  return w;
}

Walker gridWalker(World& world, EntityId id, const GridSpot& s) {
  Walker c;
  c.id = id;
  c.onGrid = true;
  setSpot(world, c, s);
  c.position = {gridCentre(s.x), spotHeight(world, s), gridCentre(s.z)};
  return c;
}

}  // namespace

TEST_CASE("a Grid column is stood on where its tile's part covers it and the body fits") {
  World w = paneWorld();
  CHECK(gridColumn(0.0) == 1);  // tile 0's middle
  CHECK(gridTile(-1) == -1);
  CHECK(gridCentre(7) == doctest::Approx(3.0));
  // Beside the pane, on the floor: the tile above holds the pane, yet these columns are open.
  CHECK(spotStandable(w, {7, 7, 0}));
  CHECK(spotStandable(w, {8, 6, 0}));
  CHECK(spotHeight(w, {7, 7, 0}) == doctest::Approx(0.75));
  // Under the pane: no room. On it: room, but a block up from the floor.
  CHECK(!spotStandable(w, {6, 7, 0}));
  CHECK(spotStandable(w, {6, 7, 1}));
  CHECK(!stepSpot(w, {5, 7, 0}, 6, 7));
  CHECK(stepSpot(w, {8, 7, 0}, 7, 7) == GridSpot{7, 7, 0});
  // The click's point finds the column and the surface nearest its height.
  CHECK(spotAt(w, {gridCentre(7), 0.75, gridCentre(7)}) == GridSpot{7, 7, 0});
  CHECK(spotAt(w, {gridCentre(6), 2.25, gridCentre(7)}) == GridSpot{6, 7, 1});
}

TEST_CASE("a Grid path goes round a pane inside a tile, and the reach agrees") {
  World w = paneWorld();
  const GridSpot from{4, 7, 0}, to{7, 7, 0};
  const std::vector<GridSpot> path = findGridPath(w, from, to);
  REQUIRE(!path.empty());
  CHECK(path.back() == to);
  for (const GridSpot& s : path) CHECK(!(s.x == 6 && s.z >= 6 && s.z <= 8));
  CHECK(path.size() <= 6);  // round the pane's end
  const GridReach reach = GridReach::flood(w, from);
  CHECK(reach.covers(w, from));
  for (int x = 0; x < 18; ++x) {
    for (int z = 0; z < 18; ++z) {
      const GridSpot t{x, z, 0};
      if (t == from) continue;
      CHECK_MESSAGE(reach.has(t) == !findGridPath(w, from, t).empty(), x, " ", z);
    }
  }
  CHECK(!reach.has({6, 7, 1}));  // the pane's top
}

TEST_CASE("a model's Grid cells are walked round, and no corner between two is cut") {
  World w = floorWorld();
  // Two posts on diagonal columns of tile 2's middle row.
  w.solids.addBox({gridCentre(6) - 0.25, 0.75, gridCentre(6) - 0.25}, {gridCentre(6) + 0.25, 1.5, gridCentre(6) + 0.25});
  w.solids.addBox({gridCentre(7) - 0.25, 0.75, gridCentre(7) - 0.25}, {gridCentre(7) + 0.25, 1.5, gridCentre(7) + 0.25});
  CHECK(!spotStandable(w, {6, 6, 0}));
  CHECK(spotStandable(w, {7, 6, 0}));
  // From (6, 7) to (7, 6) is a diagonal between the two posts: not taken.
  const std::vector<GridSpot> path = findGridPath(w, {6, 7, 0}, {7, 6, 0});
  REQUIRE(!path.empty());
  CHECK(path.size() > 1);
}

TEST_CASE("the keys walk the Grid: open columns beside a pane, stopped by it") {
  World w = paneWorld();
  // In tile 1, walking +x toward the pane: stopped short of column 6, within a frame's step.
  Walker p = gridWalker(w, kP, {4, 7, 0});
  for (int i = 0; i < 60; ++i) walkGrid(w, p, {.d = true}, 0, 1.0 / 60);
  CHECK(p.position.x <= gridCentre(5) + 1e-9);
  CHECK(p.position.x > gridCentre(5) - kWalkSpeed / 60);
  CHECK(p.spot == GridSpot{5, 7, 0});
  CHECK(p.at == Cell{1, 0, 2});
  // Round the end and back in behind it: the columns the tile-based rules had shut.
  Walker q = gridWalker(w, kQ, {8, 4, 0});
  for (int i = 0; i < 30; ++i) walkGrid(w, q, {.s = true}, 0, 1.0 / 60);  // +z, 2 m: into tile 2 beside the pane
  CHECK(q.spot.x == 8);
  CHECK(q.spot.z == 8);
  CHECK(q.at == Cell{2, 0, 2});
  followGround(w, q, 1.0 / 60);
  CHECK(q.position.y == doctest::Approx(0.75));
}

TEST_CASE("a Grid path is walked to its spot's middle, the walker's tile following") {
  World w = paneWorld();
  Walker p = gridWalker(w, kP, {4, 7, 0});
  std::vector<GridSpot> found = findGridPath(w, p.spot, {8, 7, 0}, kP);
  REQUIRE(!found.empty());
  std::deque<GridSpot> path(found.begin(), found.end());
  int frames = 0;
  while (!path.empty() && frames < 600) {
    followGridPath(w, p, path, kWalkSpeed, 1.0 / 60, 0);
    followGround(w, p, 1.0 / 60);
    ++frames;
  }
  CHECK(path.empty());
  CHECK(p.spot == GridSpot{8, 7, 0});
  CHECK(p.at == Cell{2, 0, 2});
  CHECK(w.occupant(2, 0, 2) == kP);
  CHECK(!w.occupant(1, 0, 2));
  CHECK(p.position.x == doctest::Approx(gridCentre(8)));
}

TEST_CASE("a path made again every frame, the button held, goes straight on and never turns back") {
  World w = floorWorld();
  Character c;
  spawnCharacter(w, c, {0, 0, 0}, kP);
  // The pointer wobbles between two cells across the floor; the path is made again each frame.
  const GridSpot a{16, 15, 0}, b{16, 16, 0};
  double lastX = c.walker.position.x;
  int turnedBack = 0;
  for (int i = 0; i < 200 && c.walker.spot.x < 15; ++i) {  // ~10 m at 4 m/s
    REQUIRE(walkTo(w, c, i % 2 ? a : b));
    CHECK(c.path.size() <= 2);  // straight there across open ground
    updateCharacter(w, c, {}, 0, 1.0 / 60);
    if (c.walker.position.x < lastX - 1e-9) ++turnedBack;
    lastX = c.walker.position.x;
  }
  CHECK(turnedBack == 0);
  CHECK(c.walker.spot.x >= 15);
}

TEST_CASE("a held path moved on a little is added to, not searched again, and walks as a whole one would") {
  World w = floorWorld();
  Character c;
  spawnCharacter(w, c, {0, 0, 0}, kP);
  Character fresh = c;  // the same, for a whole search
  REQUIRE(walkTo(w, c, GridSpot{12, 12, 0}));
  // Moved on two columns: added to, ending there.
  REQUIRE(extendWalk(w, c, GridSpot{14, 13, 0}));
  CHECK(c.path.back() == GridSpot{14, 13, 0});
  CHECK(c.extends == 1);
  // As long as a whole search's, straightened.
  const auto length = [](const Character& ch) {
    double sum = 0;
    double x = ch.walker.position.x, z = ch.walker.position.z;
    for (const GridSpot& s : ch.path) {
      sum += std::hypot(gridCentre(s.x) - x, gridCentre(s.z) - z);
      x = gridCentre(s.x), z = gridCentre(s.z);
    }
    return sum;
  };
  REQUIRE(walkTo(w, fresh, GridSpot{14, 13, 0}));
  CHECK(length(c) <= length(fresh) * 1.05);
  // Back onto the path: cut there.
  const GridSpot onIt = c.path[c.path.size() / 2];
  REQUIRE(extendWalk(w, c, onIt));
  CHECK(c.path.back() == onIt);
  // Far from its end: not extended (a whole search instead).
  CHECK_FALSE(extendWalk(w, c, GridSpot{onIt.x + kExtendColumns + 4, onIt.z, 0}));
  // Walked, it gets there.
  for (int i = 0; i < 400 && !c.path.empty(); ++i) updateCharacter(w, c, {}, 0, 1.0 / 60);
  CHECK(c.walker.spot == onIt);
}

TEST_CASE("an order to walk somewhere goes round whoever steps in, and gives up walled in") {
  World w;  // 12 x 3
  for (int x = 0; x < 12; ++x) {
    for (int z = 0; z < 3; ++z) w.setBlock(x, 0, z, grass());
  }
  Character c, other;
  spawnCharacter(w, c, {0, 0, 1}, 100);
  spawnCharacter(w, other, {6, 0, 0}, 1);
  const auto run = [&](WalkOrder& order, int ticks, const auto& each) {
    OrderState state = OrderState::Working;
    for (int i = 0; i < ticks && state == OrderState::Working; ++i) {
      each();
      state = stepWalk(w, c, order, 1.0 / 60);
      updateCharacter(w, c, {}, 0, 1.0 / 60);
      CHECK(w.occupant(other.walker.at.x, 0, other.walker.at.z) == 1);  // never walked through
    }
    return state;
  };
  // Someone steps into the way after it set off.
  WalkOrder there{spotOf({11, 0, 1})};
  bool stepped = false;
  CHECK(run(there, 1200, [&] {
          if (!stepped && c.walker.at.x >= 3) spawnCharacter(w, other, {6, 0, 1}, 1), stepped = true;
        }) == OrderState::Done);
  CHECK(stepped);
  CHECK(c.walker.spot == spotOf({11, 0, 1}));
  CHECK(w.occupant(11, 0, 1) == 100);
  // The corridor closed at their tile: given up after the tries, unmoved; let go again once they're off.
  w.eraseBlock(6, 0, 0);
  w.eraseBlock(6, 0, 2);
  WalkOrder back{spotOf({0, 0, 1})};
  CHECK(run(back, 1200, [] {}) == OrderState::Failed);
  CHECK(c.path.empty());
  CHECK(c.walker.at.x > 6);
  spawnCharacter(w, other, {5, 0, 0}, 1);
  WalkOrder again{spotOf({0, 0, 1})};
  CHECK(run(again, 1200, [] {}) == OrderState::Done);
}
