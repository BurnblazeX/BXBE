// --- The chunk store, exits, the grids and zones in the world (chunks, exits, region, zone tests) ---
#include <algorithm>
#include <doctest/doctest.h>

#include "engine/world/world.h"
#include "engine/world/world_commands.h"
#include "golden.h"

using namespace bxbe;

namespace {

Block block(const char* material, const char* shape = nullptr) {
  return *blockFromRows(JsonValue::array({JsonValue::array({material, shape ? JsonValue(shape) : JsonValue(nullptr)})}));
}

World loadZone(const char* name) {
  World w;
  w.load(decodeZone(golden::bytes(golden::levels() / (std::string(name) + ".bxz"))), name);
  return w;
}

}  // namespace

TEST_CASE("the chunk store keeps blocks by cell") {
  ChunkWorld w(kWorldShape);
  const Block grass = block("grass"), slab = block("marble", "slab");
  CHECK(w.set(0, 0, 0, grass));
  CHECK(w.set(-1, kYMin, -13, slab));
  CHECK(w.set(30, kYMax, 5, grass));
  CHECK_FALSE(w.set(0, kYMax + 1, 0, grass));  // outside the world's y
  CHECK(w.size() == 3);
  CHECK(w.stats().chunks == 3);
  REQUIRE(w.get(-1, kYMin, -13));
  CHECK(*w.get(-1, kYMin, -13) == slab);
  CHECK(w.get(0, 0, 0) == w.get(30, kYMax, 5));  // one type, shared
  CHECK_FALSE(w.has(0, 1, 0));
  CHECK(w.set(0, 0, 0, slab));  // overwritten, not added
  CHECK(w.size() == 3);
  CHECK(w.erase(-1, kYMin, -13));
  CHECK_FALSE(w.erase(-1, kYMin, -13));
  CHECK(w.stats().chunks == 2);  // an emptied chunk is dropped
  w.clear();
  CHECK(w.size() == 0);
}

TEST_CASE("windowed walks visit only the chunks a box overlaps") {
  ChunkWorld w(kWorldShape);
  for (int x = -30; x < 30; ++x) w.set(x, 0, x, block("grass"));
  int n = 0;
  w.forEachBlockIn(0, 11, 0, 11, [&](int x, int y, int z, const Block&) {
    CHECK(x == z);
    CHECK(y == 0);
    ++n;
  });
  CHECK(n == 12);
  n = 0;
  w.forEachBlock([&](int, int, int, const Block&) { ++n; });
  CHECK(n == 60);
}

TEST_CASE("a window's chunks copy whole, the palette once, and the copy can be edited apart") {
  ChunkWorld w(kWorldShape);
  const Block grass = block("grass"), slab = block("marble", "slab");
  for (int x = -30; x < 30; ++x) w.set(x, 0, x, x % 2 ? grass : slab);
  ChunkWorld copy(kWorldShape);
  REQUIRE(copy.copyChunks(w, 0, 11, 0, 11));
  CHECK(copy.size() == 12);
  CHECK(copy.stats().chunks == 1);
  for (int x = 0; x < 12; ++x) {
    REQUIRE(copy.get(x, 0, x));
    CHECK(*copy.get(x, 0, x) == (x % 2 ? grass : slab));
  }
  CHECK_FALSE(copy.has(12, 0, 12));
  CHECK(copy.set(1, 1, 1, slab));  // its own types: the source untouched
  CHECK_FALSE(w.has(1, 1, 1));
  CHECK_FALSE(copy.copyChunks(w, 0, 11, 0, 11));  // only into an empty world
  ChunkWorld other(ChunkShape{12, -8, 24});
  CHECK_FALSE(other.copyChunks(w, 0, 11, 0, 11));  // another shape
}

TEST_CASE("layers are a byte a cell, made on first write, and keep their chunk") {
  ChunkWorld w(kWorldShape);
  CHECK(w.layer(Layer::Water, 3, 0, 3) == 0);
  CHECK(w.setLayer(Layer::Water, 3, 0, 3, 200));
  CHECK(w.layer(Layer::Water, 3, 0, 3) == 200);
  CHECK(w.layer(Layer::Fuel, 3, 0, 3) == 0);
  w.set(3, 0, 3, block("grass"));
  w.erase(3, 0, 3);
  CHECK(w.stats().chunks == 1);  // its layer keeps it
  CHECK(w.stats().layerBytes == static_cast<size_t>(kWorldShape.cells()));
}

TEST_CASE("exits from files are checked as WebBXB checks them") {
  const JsonValue exits = golden::json("exits.json");
  for (const JsonValue& c : exits.asArray()) {
    const std::string label = writeJson(*c.get("in"));
    CAPTURE(label);
    const auto e = validExit(*c.get("in"));
    CHECK(writeJson(e ? exitJson(*e) : JsonValue(nullptr)) == writeJson(*c.get("out")));
  }
}

TEST_CASE("an exit is offered once the party has stood off every exit") {
  const std::vector<Exit> exits = {{{0, 0, 0, 1, 0, 1}, "b", "start"}, {{1, 0, 1, 2, 0, 2}, "c", "start"}};
  CHECK(exitAt(exits, 1, 0, 1)->target == "b");  // the first, where boxes overlap
  CHECK(exitAt(exits, 5, 0, 5) == nullptr);
  CHECK(exitsWithout(exits, {2, 0, 2, 2, 0, 2}).size() == 1);
  ExitTracker t;
  t.disarm();  // arrived on one
  CHECK(t.update(exits, 0, 0, 0) == nullptr);
  CHECK(t.update(exits, 5, 0, 5) == nullptr);
  CHECK(t.armed());
  CHECK(t.update(exits, 0, 0, 0)->target == "b");
}

TEST_CASE("the storage grid: regions of 32 x 32 chunks") {
  CHECK(regionOf(0, 0) == std::array<int, 2>{0, 0});
  CHECK(regionOf(31, 31) == std::array<int, 2>{0, 0});
  CHECK(regionOf(32, 0) == std::array<int, 2>{1, 0});
  CHECK(regionOf(-1, -33) == std::array<int, 2>{-1, -2});
  CHECK(chunkSlot(0, 0) == 0);
  CHECK(chunkSlot(1, 0) == 1);
  CHECK(chunkSlot(0, 1) == 32);
  CHECK(chunkSlot(31, 31) == 1023);
  CHECK(chunkSlot(-1, -1) == 1023);
  CHECK(regionChunks(1, -1) == std::array<int, 4>{32, 63, -32, -1});
  CHECK(regionFile(-2, 3) == "r.-2.3.bxr");
}

TEST_CASE("the BoxGrid: three boxes a tile, a tile's centre a box centre") {
  CHECK(kBoxMetres == 0.5);
  CHECK(boxIndex(0.0) == 0);
  CHECK(boxIndex(0.74) == 1);
  CHECK(boxIndex(-0.76) == -2);
  CHECK(blockOfBox(-1) == 0);
  CHECK(blockOfBox(1) == 0);
  CHECK(blockOfBox(2) == 1);
  CHECK(boxCentre(3) == 1.5);
}

TEST_CASE("zones: A, then B, then A again is A loaded fresh") {
  World w = loadZone("dev_level");
  const auto fresh = packZone(w.save());
  CHECK(w.blocks().size() == 4056);
  w.load(decodeZone(golden::bytes(golden::levels() / "test_b.bxz")), "test_b");
  CHECK(w.name == "test_b");
  CHECK(w.blocks().size() == 26154);  // nothing of A is left in B
  REQUIRE(w.spawn("hut"));
  CHECK(w.spawn("hut")->at == std::array<int, 3>{19, 0, 15});
  CHECK(w.spawn("nowhere")->at == std::array<int, 3>{12, 0, 30});  // an unknown spawn is the start
  REQUIRE(w.exits.size() == 1);
  CHECK(w.exits[0].target == "dev_level");
  w.load(decodeZone(golden::bytes(golden::levels() / "dev_level.bxz")), "dev_level");
  CHECK(packZone(w.save()) == fresh);
}

TEST_CASE("the world grows its bounds to take in a block outside them") {
  World w = loadZone("dev_level");
  const Bounds before = *w.bounds;
  w.blocks().set(before[1] + 20, 0, before[3] + 20, block("grass"));
  CHECK(w.save().bounds == Bounds{before[0], before[1] + 20, before[2], before[3] + 20});
}

TEST_CASE("zones are found by name: saved first, then shipped") {
  const auto dir = std::filesystem::temp_directory_path() / "bxbe_world_test_levels";
  std::filesystem::remove_all(dir);
  const LevelPaths paths{dir, golden::levels()};
  CHECK(findLevel(paths, "dev_level") == golden::levels() / "dev_level.bxz");
  CHECK(findLevel(paths, "no_such_zone").empty());
  std::filesystem::create_directories(dir);
  std::filesystem::copy_file(golden::levels() / "test_b.bxz", dir / "dev_level.bxz");
  CHECK(findLevel(paths, "dev_level") == dir / "dev_level.bxz");
  CHECK(readLevelFile(findLevel(paths, "dev_level")).name == "test_b");
  std::filesystem::remove_all(dir);
}

TEST_CASE("the world lists who holds which cell") {
  World world;
  world.setOccupant(3, -2, -7, 5);
  world.setOccupant(-4, 0, 9, 6);
  auto held = world.occupants();
  std::sort(held.begin(), held.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
  REQUIRE(held.size() == 2);
  CHECK(held[0].first == Cell{3, -2, -7});
  CHECK(held[0].second == 5u);
  CHECK(held[1].first == Cell{-4, 0, 9});
}

TEST_CASE("smoke parts are left out of what's solid, kept in what's saved") {
  World w;
  const MaterialId smoke = materialId(kSmokeMaterial), marble = materialId("marble");
  CHECK(isSmokeMaterial(smoke));
  CHECK(isLeavesMaterial(materialId(kLeavesMaterial)));
  const Part low{smoke, Shape::Slab};
  const Part high{marble, Shape::Slab, 0, Facing::None, static_cast<uint8_t>(cellAt(0, 2, 0))};
  w.setBlock(0, 0, 0, makeBlock(std::vector<Part>{low, high}));
  w.setBlock(1, 0, 0, Block(low));
  REQUIRE(w.rawBlock(0, 0, 0));
  CHECK(w.rawBlock(0, 0, 0)->count == 2);
  REQUIRE(w.block(0, 0, 0));
  CHECK(w.block(0, 0, 0)->count == 1);
  CHECK(w.block(0, 0, 0)->first().material == marble);
  CHECK(w.block(1, 0, 0) == nullptr);  // smoke alone: air to what's solid
  CHECK(w.rawBlock(1, 0, 0) != nullptr);
  // A copy of the chunks keeps the twins.
  World copy;
  REQUIRE(copy.blocks().copyChunks(w.blocks(), -1, 2, -1, 1));
  CHECK(copy.block(1, 0, 0) == nullptr);
  CHECK(copy.rawBlock(1, 0, 0) != nullptr);
  // Saved and loaded whole.
  World back;
  back.load(w.save());
  REQUIRE(back.rawBlock(0, 0, 0));
  CHECK(*back.rawBlock(0, 0, 0) == *w.rawBlock(0, 0, 0));
  CHECK(back.block(1, 0, 0) == nullptr);
}
