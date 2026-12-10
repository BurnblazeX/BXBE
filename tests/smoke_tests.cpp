// --- Cloud spells: the cast as WebBXB casts it, and bodies displacing it (core/smoke.js) ---
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>

#include "engine/world/smoke.h"
#include "engine/world/world.h"
#include "engine/world/zone.h"
#include "golden.h"

using namespace bxbe;

namespace {

World loadRaw(const std::string& name) {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / (name + ".raw"))), name);
  return w;
}

int num(const JsonValue& v) { return static_cast<int>(v.asNumber()); }

}  // namespace

TEST_CASE("cloud spells are cast as WebBXB casts them") {
  const JsonValue g = golden::json("smoke.json");
  for (const std::string zone : {"dev_level", "test_area"}) {
    const World w = loadRaw(zone);
    std::vector<SmokeCloud> made;
    for (const JsonValue& e : g.get(zone)->asArray()) {
      const auto& t = e.get("tile")->asArray();
      const Cell tile{num(t[0]), num(t[1]), num(t[2])};
      CAPTURE(zone);
      CAPTURE(tile.x);
      CAPTURE(tile.z);
      const CloudSpell* spell = cloudSpell(e.get("spell")->asString());
      REQUIRE(spell);
      SmokeCells blocked;
      if (!e.get("body")->isNull()) {
        const auto& b = e.get("body")->asArray();
        bodyCells({b[0].asNumber(), b[1].asNumber(), b[2].asNumber(), b[3].asNumber(), b[4].asNumber(), b[5].asNumber()},
                  blocked);
      }
      std::vector<const SmokeCells*> taken;
      if (!e.get("round")->isNull()) taken.push_back(&made[num(*e.get("round"))].cells());
      SmokeCloud c = createSmokeCloud(w, tile, *spell, num(*e.get("level")), taken, blocked.empty() ? nullptr : &blocked);
      CHECK(c.radius == e.get("radius")->asNumber());
      CHECK(c.volume == num(*e.get("volume")));
      CHECK(c.candidates == num(*e.get("candidates")));
      CHECK(c.gMax == doctest::Approx(e.get("gMax")->asNumber()).epsilon(1e-5));
      const auto& box = e.get("box")->asArray();
      CHECK(c.box == std::array<int, 3>{num(box[0]), num(box[1]), num(box[2])});
      // Cube by cube, by cell.
      std::map<int64_t, const JsonValue*> want;
      for (const JsonValue& q : e.get("cubes")->asArray()) {
        const auto& a = q.asArray();
        want[smokeKey(num(a[0]), num(a[1]), num(a[2]))] = &q;
      }
      REQUIRE(c.cubes.size() == want.size());
      int bad = 0;
      for (const SmokeCube& q : c.cubes) {
        const auto it = want.find(smokeKey(q.bx, q.by, q.bz));
        if (it == want.end()) {
          ++bad;
          continue;
        }
        const auto& a = it->second->asArray();
        const double enclosed = a[6].asNumber();
        const bool same = std::abs(q.travel - a[3].asNumber()) < 2e-5 && q.air == (num(a[4]) != 0) &&
                          q.against == num(a[5]) &&
                          (enclosed < 0 ? q.enclosed == kNever : std::abs(q.enclosed - enclosed) < 2e-5);
        if (!same) ++bad;
      }
      CHECK(bad == 0);
      CHECK(c.cells().size() == c.cubes.size());
      made.push_back(std::move(c));
    }
  }
}

TEST_CASE("a body walking into a cloud pushes its smoke to the rim, and it comes back") {
  const World w = loadRaw("test_area");
  SmokeCloud c = createSmokeCloud(w, {10, 0, 10}, *cloudSpell("fogCloud"), 1);
  const int volume = static_cast<int>(c.cubes.size());
  REQUIRE(volume == c.volume);
  // A body by the emitter: its cells go, and settling puts the volume back at the rim.
  SmokeCells body;
  bodyCells({14.6, 0.75, 14.6, 15.4, 2.25, 15.4}, body);
  int inside = 0;
  for (const int64_t k : body) inside += c.cells().contains(k) ? 1 : 0;
  REQUIRE(inside > 0);
  CHECK(reshapeSmokeCloud(c, &body, {}, 1.0, false));
  for (const int64_t k : body) CHECK_FALSE(c.cells().contains(k));
  CHECK(static_cast<int>(c.cubes.size()) == volume - inside);  // moving: short by what it holds
  CHECK(c.fading.size() == static_cast<size_t>(inside));
  CHECK(reshapeSmokeCloud(c, &body, {}, 1.2, true));
  CHECK(static_cast<int>(c.cubes.size()) == volume);  // settled: the rim grew
  for (const int64_t k : body) CHECK_FALSE(c.cells().contains(k));
  // Gone again: the hole fills and the rim draws back.
  CHECK(reshapeSmokeCloud(c, nullptr, {}, 2.0, true));
  CHECK(static_cast<int>(c.cubes.size()) == volume);
  for (const int64_t k : body) CHECK(c.cells().contains(k));
  CHECK(pruneFading(c, 3.0));
  CHECK(c.fading.empty());
  // A block's share of smoke, for a line of sight.
  CHECK(c.at(10, 1, 10) == doctest::Approx(1.0));
  CHECK(c.at(10, 40, 10) == 0);
}

TEST_CASE("a sprite displaces smoke by its turned silhouette") {
  // A 4 x 4 picture: a wide top row, a narrow stem.
  std::vector<uint8_t> px(4 * 4 * 4, 0);
  const auto opaque = [&](int x, int y) { px[(y * 4 + x) * 4 + 3] = 255; };
  for (int x = 0; x < 4; ++x) opaque(x, 0);
  opaque(1, 1), opaque(1, 2), opaque(1, 3);
  const SpriteProfile p = silhouetteRadii(px.data(), 4, 4, 16, 2.0, 2.0);
  REQUIRE(p.radii.size() == 4);
  CHECK(p.rowH == 0.5);
  CHECK(p.radii[3] == 1.0);  // the top row reaches the edge
  CHECK(p.radii[0] == 0.5);  // the stem: a column off the middle
  SmokeCells cells;
  profileCells(p, {0, 0, 0}, cells);
  CHECK(cells.contains(smokeKey(0, 0, 0)));
  CHECK(cells.contains(smokeKey(1, 3, 0)));       // the crown reaches a cell over
  CHECK_FALSE(cells.contains(smokeKey(2, 0, 2)));  // nothing far out at the feet
}

TEST_CASE("smoke placed as blocks is a cloud that stays") {
  World w;
  const MaterialId marble = materialId("marble"), smoke = materialId(kSmokeMaterial);
  for (int x = -3; x <= 3; ++x) {
    for (int z = -3; z <= 3; ++z) w.setBlock(x, 0, z, Block(Part{marble}));
  }
  w.setBlock(0, 1, 0, Block(Part{smoke, Shape::Slab}));
  SmokeClouds clouds;
  CHECK(clouds.placeFrom(w) == 0);
  CHECK(clouds.placedCells() == 9);
  CHECK(clouds.placedSlots() == 1);
  const auto& slot = clouds.slots()[SmokeClouds::kCastSlots];
  REQUIRE(slot.cloud);
  CHECK(slot.cloud->cubes.size() == 9);
  for (const SmokeCube& q : slot.cloud->cubes) {
    CHECK(q.air);  // open above
    CHECK(q.centre.y == doctest::Approx(1.0));
  }
  CHECK(clouds.at(0, 1, 0) == doctest::Approx(9.0 / 27));
  // A body standing in it doesn't push it out: it's walked through, as it was placed.
  {
    const SmokeCells before = slot.cloud->cells();
    const uint64_t revision = clouds.revision();
    SmokeCells body(before.begin(), before.end());
    for (double t = 0; t < 1; t += 0.05) clouds.update(body, t);
    CHECK(slot.cloud->cells() == before);
    CHECK(clouds.revision() == revision);
    clouds.update({}, 2);
  }
  // Cleared with the spells, it stays; a spell cast beside it goes round it.
  clouds.clear();
  CHECK(clouds.placedSlots() == 1);
  clouds.cast(w, Cell{2, 0, 2}, kCloudSpells[0], 1, 0);
  REQUIRE(clouds.slots()[0].cloud);
  for (const int64_t k : slot.cloud->cells()) CHECK_FALSE(clouds.slots()[0].cloud->cells().contains(k));
  // Taken out of the blocks, it's gone.
  w.eraseBlock(0, 1, 0);
  clouds.placeFrom(w);
  CHECK(clouds.placedSlots() == 0);
  CHECK(clouds.placedCells() == 0);
}
