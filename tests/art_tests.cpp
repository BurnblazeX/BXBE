// --- The art: terrain textures, LPC sprite sheets, and a character's facing and frames ---
#include <doctest/doctest.h>

#include <cmath>
#include <fstream>
#include <numbers>

#include "engine/render/sprites.h"
#include "engine/render/textures.h"
#include "engine/world/character.h"
#include "engine/world/faces.h"
#include "engine/world/ground.h"
#include "engine/world/zone.h"
#include "golden.h"

using namespace bxbe;

namespace {

std::filesystem::path scratch(const char* name) {
  const auto dir = std::filesystem::temp_directory_path() / "bxbe_tests" / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

void writeSolid(const std::filesystem::path& file, int w, int h, uint8_t alpha, uint8_t holeAlpha = 255) {
  std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4, 200);
  for (size_t i = 0; i < px.size() / 4; ++i) px[i * 4 + 3] = (i == 5 ? holeAlpha : alpha);
  REQUIRE(writePng(file, px.data(), w, h));
}

}  // namespace

TEST_CASE("alpha sorts art into opaque, cutout and translucent") {
  uint8_t px[4 * 4] = {};
  for (int i = 0; i < 4; ++i) px[i * 4 + 3] = 255;
  CHECK(classifyAlpha(px, 4) == Look::Opaque);
  px[3] = 0;
  CHECK(classifyAlpha(px, 4) == Look::Cutout);
  px[7] = 128;
  CHECK(classifyAlpha(px, 4) == Look::Translucent);
}

TEST_CASE("terrain art: sides, tops and bottoms in one array, white first") {
  const auto dir = scratch("terrain");
  writeSolid(dir / "artTestStone.png", 24, 24, 255);
  writeSolid(dir / "artTestStone_top.png", 24, 24, 255);
  writeSolid(dir / "artTestLeaves.png", 24, 24, 255, 0);
  writeSolid(dir / "artTestWater.png", 24, 24, 160);
  writeSolid(dir / "artTestBig.png", 48, 48, 255);
  writeSolid(dir / "artTestStone_n.png", 24, 24, 255);  // not read yet
  const TerrainArt art = loadTerrainArt(dir);
  CHECK(art.layers == 5);  // white, leaves, stone, stone_top, water
  CHECK(art.rgba.size() == 5u * 24 * 24 * 4);
  CHECK(art.rgba[0] == 255);
  const MaterialId stone = materialId("artTestStone");
  CHECK(art.layerFor(stone, 0) == art.layerFor(stone, 3));
  CHECK(art.layerFor(stone, 2) != art.layerFor(stone, 0));
  CHECK(art.lookOf(stone) == Look::Opaque);
  CHECK(art.lookOf(materialId("artTestLeaves")) == Look::Cutout);
  CHECK(art.lookOf(materialId("artTestWater")) == Look::Translucent);
  CHECK(art.layerFor(materialId("artTestBig"), 0) == 0);  // left out: white
  CHECK(art.problems.size() == 1);
  CHECK(art.layerFor(materialId("artTestUnknown"), 2) == 0);
  CHECK(loadTerrainArt(dir / "missing").layers == 1);
}

TEST_CASE("see-through art hides nothing behind it") {
  const MaterialId id = materialId("artTestSeeThrough");
  Part p;
  p.material = id;
  const Block b(p);
  CHECK(!opaqueBoxes(&b).empty());
  setMaterialSeeThrough(id, true, false);
  CHECK(opaqueBoxes(&b).empty());
  CHECK(!isTranslucentMaterial(id));
  setMaterialSeeThrough(id, false, false);
  CHECK(!opaqueBoxes(&b).empty());
}

TEST_CASE("the folder stamp changes when a file does") {
  const auto dir = scratch("stamp");
  const std::string empty = folderStamp(dir);
  writeSolid(dir / "a.png", 24, 24, 255);
  const std::string one = folderStamp(dir);
  CHECK(one != empty);
  CHECK(folderStamp(dir) == one);
  writeSolid(dir / "a.png", 24, 24, 128);
  writeSolid(dir / "b.png", 24, 24, 128);
  CHECK(folderStamp(dir) != one);
}

TEST_CASE("Bob's LPC sheets load as LPC lays them out") {
  const auto bob = std::filesystem::path(BXBE_SOURCE_DIR) / "assets" / "sprites" / "character" / "Bob";
  if (!std::filesystem::exists(bob)) return;  // the user's art, not in every checkout
  const SpriteSet set = loadSpriteSet(bob);
  CHECK(set.problems.empty());
  REQUIRE(set.anim("walk"));
  REQUIRE(set.anim("idle"));
  CHECK(set.anim("walk")->rows == 4);
  CHECK(set.anim("walk")->frames == 9);
  CHECK(set.anim("idle")->frames >= 1);
  if (set.anim("climb")) CHECK(set.anim("climb")->rows == 1);
  CHECK(set.width % kSpriteFrame == 0);
  CHECK(set.rgba.size() == static_cast<size_t>(set.layers) * set.width * set.height * 4);
  CHECK(set.feetRow > kSpriteFrame / 2);
  CHECK(set.feetRow <= kSpriteFrame);
}

TEST_CASE("each animation plays at its own rate: built in, shared, then the character's own") {
  const auto root = scratch("sprites");
  const auto dir = root / "Tester";
  std::filesystem::create_directories(dir / "standard");
  // Two sheets, one frame each, solid.
  for (const char* n : {"idle", "walk", "run"}) writeSolid(dir / "standard" / (std::string(n) + ".png"), 32, 128, 255);
  SpriteSet set = loadSpriteSet(dir);
  REQUIRE(set.anim("idle"));
  CHECK(set.anim("idle")->fps == 2);  // built in
  CHECK(set.anim("walk")->fps == 0);  // sprite_fps
  const std::string before = spriteStamp(dir);
  std::ofstream(root / "animations.json") << R"({"walk": 6, "run": 12})";
  CHECK(spriteStamp(dir) != before);
  std::ofstream(dir / "animations.json") << R"({"run": 10, "idle": 3})";
  set = loadSpriteSet(dir);
  CHECK(set.anim("walk")->fps == 6);
  CHECK(set.anim("run")->fps == 10);
  CHECK(set.anim("idle")->fps == 3);
  CHECK(set.problems.empty());
  std::ofstream(dir / "animations.json") << R"({"run": "fast"})";
  CHECK(loadSpriteSet(dir).problems.size() == 1);
}

TEST_CASE("keys turn the character on screen whatever the camera's turn") {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / "test_area.raw")), "test_area");
  const Spawn* start = w.spawn();
  REQUIRE(start);
  const Cell at{start->at[0], start->at[1], start->at[2]};
  // Each key, from each turn of the camera: the row is the screen's way.
  const std::pair<WalkKeys, int> keys[] = {{{true, false, false, false}, 0},   // W: away, LPC's N row
                                           {{false, true, false, false}, 1},   // A: left, W row
                                           {{false, false, true, false}, 2},   // S: toward, S row
                                           {{false, false, false, true}, 3}};  // D: right, E row
  for (int turn = -1; turn <= 4; ++turn) {
    for (const auto& [k, row] : keys) {
      Character c;
      spawnCharacter(w, c, at, 7);
      updateCharacter(w, c, k, turn * std::numbers::pi / 2, 1.0 / 60);
      CAPTURE(turn);
      CHECK(lpcRow(c.facing, turn) == row);
    }
  }
  // The facing stays the world's: turned, the same facing shows another row.
  CHECK(lpcRow(kFaceN, 0) == 0);
  CHECK(lpcRow(kFaceN, 1) == 3);
  CHECK(lpcRow(kFaceN, 2) == 2);
  CHECK(lpcRow(kFaceN, -1) == 1);
}

TEST_CASE("a character walks, faces the way it goes, and stands when it stops") {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / "test_area.raw")), "test_area");
  const Spawn* start = w.spawn();
  REQUIRE(start);
  Character c;
  spawnCharacter(w, c, {start->at[0], start->at[1], start->at[2]}, 7);
  const Vec3 from = c.walker.position;
  for (int i = 0; i < 10; ++i) updateCharacter(w, c, {false, false, false, true}, 0, 1.0 / 60);
  CHECK(c.moving);
  CHECK(c.facing == kFaceE);
  CHECK(c.walker.position.x > from.x);
  updateCharacter(w, c, {}, 0, 1.0 / 60);
  CHECK(!c.moving);
  CHECK(c.facing == kFaceE);
  CHECK(c.animTime == doctest::Approx(1.0 / 60));
}

TEST_CASE("animation frames loop at their rate; LPC's walk skips its standing frame") {
  CHECK(animFrame(0, 8, 2, false) == 0);
  CHECK(animFrame(0.13, 8, 2, false) == 1);
  CHECK(animFrame(0.26, 8, 2, false) == 0);
  CHECK(animFrame(0, 8, 9, true) == 1);
  CHECK(animFrame(7.5 / 8, 8, 9, true) == 8);
  CHECK(animFrame(1.01, 8, 9, true) == 1);
  CHECK(animFrame(1, 8, 0, false) == 0);
  CHECK(facingToward(1, -1, kFaceN) == kFaceN);
  CHECK(facingToward(1, -1, kFaceS) == kFaceN);
  CHECK(facingToward(1, -1, kFaceE) == kFaceE);
  CHECK(facingToward(0.2, 1, kFaceE) == kFaceS);
}
