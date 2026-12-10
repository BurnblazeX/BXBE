// --- Editing the world: parts on the Grid, ray hits, model room, undo (world/edit.h) ---
#include <doctest/doctest.h>

#include <filesystem>

#include "engine/tools/debug_views.h"
#include "engine/world/edit.h"
#include "engine/world/materials.h"

using namespace bxbe;

namespace {

Part slab(int y, const char* material = "stone") {
  Part p;
  p.material = materialId(material);
  p.shape = Shape::Slab;
  p.at = static_cast<uint8_t>(cellAt(0, y, 0));
  return p;
}
Part full(const char* material = "stone") {
  Part p;
  p.material = materialId(material);
  return p;
}

}  // namespace

TEST_CASE("parts stack on the Grid until the tile is full") {
  auto b = withPart(nullptr, slab(0));
  REQUIRE(b);
  CHECK(b->count == 1);
  b = withPart(&*b, slab(2, "dirt"));
  REQUIRE(b);
  CHECK(b->count == 2);
  CHECK_FALSE(withPart(&*b, slab(0)));  // that layer's taken
  GridCells middle;  // a model's cubes in the middle layer
  middle.set(static_cast<size_t>(cellAt(1, 1, 1)));
  CHECK_FALSE(withPart(&*b, slab(1), middle));  // not into a model's cells
  b = withPart(&*b, slab(1));
  REQUIRE(b);
  CHECK(b->count == 3);
  CHECK_FALSE(withPart(&*b, slab(1)));
  const Block whole = *withPart(nullptr, full());
  CHECK_FALSE(withPart(&whole, slab(0)));

  const auto less = withoutPart(*b, 1);
  REQUIRE(less);
  CHECK(less->count == 2);
  CHECK_FALSE(withoutPart(*withPart(nullptr, full()), 0));
}

TEST_CASE("parts pack where their volumes don't meet") {
  const auto shaped = [](Shape shape, int state, Facing f, int x, int y, int z) {
    Part p;
    p.material = materialId("stone");
    p.shape = shape;
    p.state = static_cast<uint8_t>(state);
    p.facing = f;
    p.at = static_cast<uint8_t>(cellAt(x, y, z));
    return p;
  };
  // A slope a tile high, rising east: the cells over its low side are free.
  const Part slope = shaped(Shape::Slope, 2, Facing::E, 0, 0, 0);
  const GridCells taken = partTakenCells(slope);
  CHECK(taken.test(static_cast<size_t>(cellAt(0, 0, 1))));
  CHECK(taken.test(static_cast<size_t>(cellAt(2, 2, 1))));
  CHECK_FALSE(taken.test(static_cast<size_t>(cellAt(0, 1, 1))));
  CHECK_FALSE(taken.test(static_cast<size_t>(cellAt(0, 2, 1))));
  auto b = withPart(nullptr, slope);
  REQUIRE(b);
  CHECK(withPart(&*b, shaped(Shape::Cube, 0, Facing::None, 0, 2, 0)));
  CHECK_FALSE(withPart(&*b, shaped(Shape::Cube, 0, Facing::None, 2, 2, 0)));
  // Steps: a cube in the room over the low step.
  b = withPart(nullptr, shaped(Shape::Steps, 0, Facing::E, 0, 0, 0));
  REQUIRE(b);
  CHECK(withPart(&*b, shaped(Shape::Cube, 0, Facing::None, 0, 2, 1)));
  // 27 cubes fill a tile; a 28th has no room.
  std::optional<Block> all;
  for (int i = 0; i < 27; ++i) {
    const auto c = atCell(i);
    all = withPart(all ? &*all : nullptr, shaped(Shape::Cube, 0, Facing::None, c[0], c[1], c[2]));
    REQUIRE(all);
  }
  CHECK(all->count == 27);
}

TEST_CASE("a click's Grid cell is as near as the part goes") {
  CHECK(gridAt(slab(0), {2, 2, 1}) == cellAt(0, 2, 0));  // a slab takes the click's height, the whole layer
  CHECK(gridAt(full(), {2, 1, 2}) == 0);
  Part pane = full();
  pane.shape = Shape::Pane;
  pane.facing = Facing::E;
  const auto [x, y, z] = atCell(gridAt(pane, {2, 1, 1}));
  CHECK(y == 0);
  CHECK((x == 2 || z == 1));  // the clicked column, on the axis the pane spans
}

TEST_CASE("a ray meets the part it enters, through the face it enters") {
  World w;
  w.setBlock(0, 0, 0, *withPart(nullptr, slab(0)));
  w.setBlock(3, 0, 0, *withPart(nullptr, full()));
  // Straight down onto the slab's top (a third of the tile up).
  auto hit = raycastWorld(w, nullptr, {0.2, 5, 0.1}, {0, -1, 0});
  REQUIRE(hit);
  CHECK(hit->block == Cell{0, 0, 0});
  CHECK(hit->part == 0);
  CHECK(hit->normal == std::array<int, 3>{0, 1, 0});
  CHECK(hit->point.y == doctest::Approx(-0.75 + 0.5));
  // Level, above the slab: over it, into the full block's west face.
  hit = raycastWorld(w, nullptr, {-3, 0.3, 0}, {1, 0, 0});
  REQUIRE(hit);
  CHECK(hit->block == Cell{3, 0, 0});
  CHECK(hit->normal == std::array<int, 3>{-1, 0, 0});
  CHECK(hit->point.x == doctest::Approx(3 * 1.5 - 0.75));
  CHECK_FALSE(raycastWorld(w, nullptr, {-3, 5, 0}, {0, 1, 0}));
}

TEST_CASE("a model's cubes take the Grid cells they reach into") {
  ModelCube c;
  c.min = {-12, -12, -12};
  c.max = {12, -4, 12};  // a tile across, a Grid cell high
  const auto cells = ModelOccupancy::cellsOf({c});
  CHECK(cells.size() == 9);
  ModelPlacements placements;
  PlacedModel p;
  p.cubes = {c};
  placements.placed.push_back(p);
  ModelOccupancy occupancy;
  occupancy.build(placements);
  CHECK(occupancy.tileHas(0, 0, 0));
  CHECK_FALSE(occupancy.tileHas(1, 0, 0));
  World w;
  CHECK_FALSE(occupancy.fits(w, {c}));
  CHECK(occupancy.fits(w, {c}, 0));  // itself, swapped for another state
  ModelCube above = c;
  above.min[1] = -4, above.max[1] = 4;
  CHECK(occupancy.fits(w, {above}));
  Block stack = *withPart(nullptr, slab(0));
  stack = *withPart(&stack, slab(1));
  stack = *withPart(&stack, slab(2));
  w.setBlock(0, 0, 0, stack);
  CHECK_FALSE(occupancy.fits(w, {above}));  // not into the parts' cells
  w.setBlock(0, 0, 0, *withPart(nullptr, slab(0)));
  CHECK(occupancy.fits(w, {above}));  // a slab under it leaves it room
  CHECK(occupancy.tileCells(0, 0, 0).count() == 9);
}

TEST_CASE("marker edits undo and redo") {
  World w;
  EditHistory h;
  h.begin("spawn");
  h.setMarkers(w, {{"start", {1, 0, 1}}}, {});
  CHECK(h.commit() == 1);
  h.begin("exit");
  h.setMarkers(w, w.spawns, {{{2, 0, 2, 3, 0, 2}, "test_b", "start"}});
  CHECK(h.commit() == 1);
  h.begin("same");
  h.setMarkers(w, w.spawns, w.exits);
  CHECK(h.commit() == 0);  // nothing changed
  CHECK(h.undo(w) == "exit");
  CHECK(w.exits.empty());
  CHECK(w.spawns.size() == 1);
  CHECK(h.undo(w) == "spawn");
  CHECK(w.spawns.empty());
  CHECK(h.redo(w) == "spawn");
  CHECK(h.redo(w) == "exit");
  REQUIRE(w.exits.size() == 1);
  CHECK(w.exits[0].target == "test_b");
}

TEST_CASE("edits undo and redo whole") {
  World w;
  EditHistory h;
  h.begin("placed");
  CHECK(h.set(w, 1, 0, 1, withPart(nullptr, full())));
  CHECK(h.set(w, 2, 0, 1, withPart(nullptr, full())));
  CHECK_FALSE(h.set(w, 2, 0, 1, withPart(nullptr, full())));
  CHECK(h.commit() == 2);
  h.begin("model");
  JsonValue::Array rows = w.models.asArray();
  rows.push_back(JsonValue::array({"decor_chair", 1, 0, 1, 0}));
  h.setModels(w, rows);
  h.set(w, 1, 0, 1, std::nullopt);
  CHECK(h.commit() == 2);
  h.begin("nothing");
  h.set(w, 5, 0, 5, withPart(nullptr, full()));
  h.set(w, 5, 0, 5, std::nullopt);
  CHECK(h.commit() == 0);  // set back as it was
  CHECK(h.undoCount() == 2);

  CHECK(h.undo(w) == "model");
  CHECK(w.block(1, 0, 1));
  CHECK(w.models.asArray().empty());
  CHECK(h.undo(w) == "placed");
  CHECK_FALSE(w.block(1, 0, 1));
  CHECK_FALSE(w.block(2, 0, 1));
  CHECK_FALSE(h.undo(w));
  CHECK(h.redo(w) == "placed");
  CHECK(w.block(2, 0, 1));
  CHECK(h.redoCount() == 1);
  h.begin("another");
  h.set(w, 7, 0, 7, withPart(nullptr, full()));
  h.commit();
  CHECK(h.redoCount() == 0);  // a new edit drops what could be redone
}

TEST_CASE("a model's states are its category_name_state files") {
  CHECK(modelBase("decor_torch_lit") == "decor_torch");
  CHECK(modelBase("decor_fence_bare") == "decor_fence");
  CHECK(modelBase("decor_chair") == "decor_chair");
  CHECK(modelBase("chair") == "chair");
  ModelLibrary lib;
  lib.load(std::filesystem::path(BXBE_SOURCE_DIR) / "assets" / "objects");
  REQUIRE(lib.find("decor_torch"));
  REQUIRE(lib.find("decor_torch_lit"));
  CHECK(nextModelState(lib, "decor_torch") == "decor_torch_lit");
  CHECK(nextModelState(lib, "decor_torch_lit") == "decor_torch");
  CHECK(nextModelState(lib, "decor_chair") == "decor_chair");
}

TEST_CASE("the debug views merge cells and boxes that touch") {
  // A 3 x 2 x 1 block of cells and one apart: two boxes.
  std::vector<std::array<int, 3>> cells;
  for (int x = 0; x < 3; ++x) {
    for (int z = 0; z < 2; ++z) cells.push_back({x, 0, z});
  }
  cells.push_back({10, 5, 10});
  const auto boxes = DebugViews::mergeCells(cells);
  REQUIRE(boxes.size() == 2);
  CHECK(boxes[0] == std::array<int, 6>{0, 0, 0, 3, 1, 2});
  CHECK(boxes[1] == std::array<int, 6>{10, 5, 10, 11, 6, 11});

  // Two boxes face to face become one; a third, offset, stays.
  const auto merged = DebugViews::mergeBoxes({{Vec3{0, 0, 0}, Vec3{1, 1, 1}}, {Vec3{1, 0, 0}, Vec3{2, 1, 1}},
                                              {Vec3{0, 1, 0.5}, Vec3{1, 2, 1}}});
  REQUIRE(merged.size() == 2);
  CHECK(merged[0].second.x == doctest::Approx(2));
}
