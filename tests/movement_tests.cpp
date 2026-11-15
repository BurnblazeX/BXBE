// --- Characters walking and holding their block (WebBXB game/movement.js, movement.test.mjs) ---
#include <doctest/doctest.h>

#include <cmath>
#include <format>

#include "engine/world/movement.h"
#include "golden.h"

using namespace bxbe;

namespace {

constexpr double B = kBlockMetres;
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
