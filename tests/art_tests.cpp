// --- The art: terrain textures, LPC sprite sheets, and a character's facing and frames ---
#include <doctest/doctest.h>

#include <cmath>
#include <fstream>
#include <numbers>
#include <optional>

#include "engine/render/pbr.h"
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
  writeSolid(dir / "artTestStone_n.png", 24, 24, 255);  // stone's normals: no layer of its own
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
  CHECK(!art.missingArt);
}

TEST_CASE("terrain art: each face's _n, _s and _a in its layer; a metal takes its _a too") {
  const auto dir = scratch("pbr");
  writeSolid(dir / "artTestPlate.png", 24, 24, 255);  // grey 200
  std::vector<uint8_t> n(24 * 24 * 4), s(24 * 24 * 4), a(24 * 24 * 4, 90);
  for (size_t i = 0; i < n.size(); i += 4) {
    n[i] = 255, n[i + 1] = 128, n[i + 2] = 200, n[i + 3] = 255;
    s[i] = 196, s[i + 1] = i < 4 ? 230 : 10, s[i + 2] = 0, s[i + 3] = 255;  // the first texel iron, the rest stone
  }
  REQUIRE(writePng(dir / "artTestPlate_n.png", n.data(), 24, 24));
  REQUIRE(writePng(dir / "artTestPlate_s.png", s.data(), 24, 24));
  REQUIRE(writePng(dir / "artTestPlate_a.png", a.data(), 24, 24));
  writeSolid(dir / "artTestPlate_top.png", 24, 24, 255);
  writeSolid(dir / "artTestGhost_n.png", 24, 24, 255);  // a map without its art
  const TerrainArt art = loadTerrainArt(dir);
  REQUIRE(art.layers == 3);
  CHECK(art.pbrFiles == 3);
  REQUIRE(art.normals.size() == art.rgba.size());
  REQUIRE(art.specular.size() == art.rgba.size());
  REQUIRE(art.shaded.size() == art.rgba.size());
  const MaterialId plate = materialId("artTestPlate");
  const size_t side = static_cast<size_t>(art.layerFor(plate, 0)) * 24 * 24 * 4;
  const size_t top = static_cast<size_t>(art.layerFor(plate, 2)) * 24 * 24 * 4;
  CHECK(art.normals[side] == 255);
  CHECK(art.specular[side + 1] == 230);
  CHECK(art.shaded[side] == 90);       // iron: the _a too (its tint)
  CHECK(art.shaded[side + 4] == 90);   // stone: the _a
  CHECK(art.shaded[side + 7] == 255);  // the main art's alpha
  CHECK(art.normals[top] == 128);      // the top has no maps: flat, rough
  CHECK(art.normals[top + 2] == 255);
  CHECK(art.specular[top + 1] == 10);
  CHECK(art.shaded[top] == 200);
  CHECK(art.problems.size() == 1);  // the ghost's map
}

TEST_CASE("LabPBR's specular decodes as WebBXB's materials.js, the preset metals tinted by their albedo") {
  const uint8_t stone[4] = {48, 10, 0, 255}, iron[4] = {196, 230, 0, 255}, mirror[4] = {255, 10, 0, 255},
                gold[4] = {255, 240, 0, 255};
  const LabSpecular st = decodeSpecular(stone);
  CHECK(!st.metal);
  CHECK(st.f0[0] == doctest::Approx(10.0 / 255));
  CHECK(st.alpha == doctest::Approx((1 - 48.0 / 255) * (1 - 48.0 / 255)));
  const LabSpecular ir = decodeSpecular(iron);
  CHECK(ir.metal);
  CHECK(ir.f0[0] == doctest::Approx(0.5312).epsilon(0.001));
  CHECK(ir.f0[2] == doctest::Approx(0.4958).epsilon(0.001));
  const LabSpecular cast = decodeSpecular(iron, {0.03, 0.03, 0.04});  // cast iron: dark art, dark metal
  CHECK(cast.f0[0] == doctest::Approx(0.5312 * 0.03).epsilon(0.001));
  CHECK(decodeSpecular(mirror).alpha == 0);
  const LabSpecular au = decodeSpecular(gold, {0.9, 0.6, 0.2});
  CHECK(au.metal);
  CHECK(au.f0[1] == doctest::Approx(0.6));  // 238-255: the albedo is its F0
}

TEST_CASE("terrain art: the missing texture is layer 0, for no art and for files that can't be used") {
  const auto dir = scratch("terrain_missing");
  std::vector<uint8_t> checker(24 * 24 * 4, 0);
  for (size_t i = 0; i < checker.size() / 4; ++i) {
    checker[i * 4 + 0] = checker[i * 4 + 2] = (i % 2) ? 255 : 0;
    checker[i * 4 + 3] = 255;
  }
  REQUIRE(writePng(dir / "missingTexture.png", checker.data(), 24, 24));
  writeSolid(dir / "artTestGood.png", 24, 24, 255);
  writeSolid(dir / "artTestGood_top.png", 48, 48, 255);  // bad: its top falls back
  writeSolid(dir / "artTestWrong.png", 12, 12, 255);     // bad: the whole material falls back
  {
    std::ofstream junk(dir / "artTestJunk.png", std::ios::binary);
    junk << "not a png";
  }
  const TerrainArt art = loadTerrainArt(dir);
  CHECK(art.missingArt);
  CHECK(art.layers == 2);  // the missing texture, artTestGood
  CHECK(std::equal(checker.begin(), checker.end(), art.rgba.begin()));
  const MaterialId good = materialId("artTestGood");
  CHECK(art.layerFor(good, 0) == 1);
  CHECK(art.layerFor(good, 2) == 0);
  CHECK(art.layerFor(good, 3) == 1);
  CHECK(art.layerFor(materialId("artTestWrong"), 0) == 0);
  CHECK(art.layerFor(materialId("artTestJunk"), 1) == 0);
  CHECK(art.layerFor(materialId("artTestNoArt"), 2) == 0);
  CHECK(art.problems.size() == 3);
  // Not a material of its own.
  CHECK(art.of(materialId("missingTexture")).side == 0);
  // A bad missing texture: layer 0 stays white.
  writeSolid(dir / "missingTexture.png", 8, 8, 255);
  const TerrainArt white = loadTerrainArt(dir);
  CHECK(!white.missingArt);
  CHECK(white.rgba[0] == 255);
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

TEST_CASE("sprinting builds from walking to running, eased out") {
  CHECK(sprintSpeed(0) == kWalkSpeed);
  CHECK(sprintSpeed(1) == kRunSpeed);
  CHECK(sprintSpeed(-1) == kWalkSpeed);
  CHECK(sprintSpeed(0.5) > (kWalkSpeed + kRunSpeed) / 2);  // most of it early
  CHECK(sprintSpeed(0.25) < sprintSpeed(0.5));
}

TEST_CASE("a clicked tile is walked to, facing the way; a key drops the path") {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / "test_area.raw")), "test_area");
  const Spawn* start = w.spawn();
  REQUIRE(start);
  Character c;
  spawnCharacter(w, c, {start->at[0], start->at[1], start->at[2]}, 7);
  std::optional<Cell> target;
  for (const auto& [dx, dz] : {std::pair{4, 0}, std::pair{-4, 0}, std::pair{0, 4}, std::pair{0, -4}, std::pair{3, 3}}) {
    const auto y = columnTop(w, c.walker.at.x + dx, c.walker.at.z + dz);
    if (y && walkTo(w, c, spotOf({c.walker.at.x + dx, *y, c.walker.at.z + dz}))) {
      target = Cell{c.walker.at.x + dx, *y, c.walker.at.z + dz};
      break;
    }
  }
  REQUIRE(target);
  const int far = std::max(std::abs(target->x - c.walker.at.x), std::abs(target->z - c.walker.at.z));
  int frames = 0;
  while (!c.path.empty() && frames < 600) {
    updateCharacter(w, c, {}, 0, 1.0 / 60);
    ++frames;
    if (frames == 2) CHECK((c.moving && !c.running && animName(c) == std::string("walk")));
  }
  CHECK(c.walker.at == *target);
  CHECK(frames < far * 45);  // 4 m/s: a tile in 23 frames, diagonals 32
  updateCharacter(w, c, {}, 0, 1.0 / 60);
  CHECK(!c.moving);
  // Back again, and a key mid-way stops it.
  REQUIRE(walkTo(w, c, spotOf({start->at[0], start->at[1], start->at[2]})));
  updateCharacter(w, c, {.run = true}, 0, 1.0 / 60);
  CHECK((c.running && animName(c) == std::string("run")));
  updateCharacter(w, c, {false, false, true, false}, 0, 1.0 / 60);
  CHECK(c.path.empty());
  CHECK(c.facing == kFaceS);
  CHECK(!walkTo(w, c, c.walker.spot));  // no path to where it stands
  // A double click's path is sprinted to its end, the keys up; then it walks again.
  spawnCharacter(w, c, {start->at[0], start->at[1], start->at[2]}, 7);
  REQUIRE(walkTo(w, c, spotOf(*target), true));
  int runFrames = 0;
  while (!c.path.empty() && runFrames < 600) {
    updateCharacter(w, c, {}, 0, 1.0 / 60);
    ++runFrames;
    if (runFrames == 2) CHECK(c.running);
    if (runFrames == 30) CHECK(c.sprint == doctest::Approx(0.5));  // building over kSprintRamp
  }
  CHECK(c.walker.at == *target);
  CHECK(runFrames < frames * 0.8);  // up to twice the speed
  CHECK(!c.pathRun);
  updateCharacter(w, c, {}, 0, 1.0 / 60);
  CHECK(!c.running);
  // A key drops a sprinted path too.
  REQUIRE(walkTo(w, c, spotOf({start->at[0], start->at[1], start->at[2]}), true));
  updateCharacter(w, c, {false, false, true, false}, 0, 1.0 / 60);
  CHECK((c.path.empty() && !c.pathRun));
}

TEST_CASE("where clicks can reach agrees with the search, and a tile outside it isn't searched") {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / "test_area.raw")), "test_area");
  const Spawn* start = w.spawn();
  REQUIRE(start);
  const Cell from{start->at[0], start->at[1], start->at[2]};
  Character c;
  spawnCharacter(w, c, from, 7);
  const Reach reach = Reach::flood(w, from, true);
  CHECK(reach.has(from));
  CHECK(reach.covers(w, from, true));
  CHECK(!reach.covers(w, from, false));
  int inside = 0, outside = 0;
  for (int dx = -12; dx <= 12; ++dx) {
    for (int dz = -12; dz <= 12; ++dz) {
      for (int y = from.y - 3; y <= from.y + 3; ++y) {
        const Cell t{from.x + dx, y, from.z + dz};
        if (t == from || !isStandable(w, t.x, t.y, t.z)) continue;
        const bool found = !findPath(w, from, t, {.diagonals = true}).empty();
        CHECK_MESSAGE(found == reach.has(t), t.x, " ", t.y, " ", t.z);
        (found ? inside : outside)++;
      }
    }
  }
  CHECK(inside > 0);
  // A tile walled off from the rest: turned down, the old path kept.
  World island;
  Part stone;
  stone.material = materialId("stone");
  for (int x = 0; x < 6; ++x) {
    for (int z = 0; z < 3; ++z) island.setBlock(x, 0, z, Block(stone));
  }
  for (int y = 1; y <= 2; ++y) {
    for (int z = 0; z < 3; ++z) island.setBlock(3, y, z, Block(stone));  // a wall two blocks high
  }
  Character d;
  spawnCharacter(island, d, {0, 0, 1}, 8);
  CHECK(walkTo(island, d, spotOf({2, 0, 1})));
  CHECK(!walkTo(island, d, spotOf({5, 0, 1})));
  CHECK(d.path.back() == spotOf({2, 0, 1}));
  CHECK(!d.reach.has(spotOf({5, 0, 1})));
  // The wall gone: the flood is made again.
  for (int y = 1; y <= 2; ++y) {
    for (int z = 0; z < 3; ++z) island.eraseBlock(3, y, z);
  }
  CHECK(walkTo(island, d, spotOf({5, 0, 1})));
}
