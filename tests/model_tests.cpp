// --- Models: .bbmodel files read, turned and placed ---
#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "engine/render/textures.h"
#include "engine/world/interact.h"
#include "engine/world/model.h"
#include "engine/world/world.h"
#include "engine/world/zone.h"

using namespace bxbe;

namespace {

// A torch-like model: a stick, a plane turned a quarter about y, a cap turned
// on x then y, and a lightSource_8 cube; its texture 24 x 96, four frames of 24.
const char* kModel = R"({
  "meta": {"format_version": "5.0", "model_format": "free"},
  "name": "torch",
  "resolution": {"width": 24, "height": 24},
  "elements": [
    {"name": "stick", "type": "cube", "from": [-1, 0, -1], "to": [1, 8, 1], "origin": [0, 0, 0],
     "faces": {"north": {"uv": [13, 16, 11, 24], "texture": 0}, "east": {"uv": [11, 16, 13, 24], "texture": 0},
               "south": {"uv": [13, 16, 11, 24], "texture": 0}, "west": {"uv": [11, 16, 13, 24], "texture": 0},
               "up": {"uv": [8, 22, 10, 24], "texture": 0}, "down": {"uv": [14, 22, 16, 24], "texture": 0}}},
    {"name": "side", "type": "cube", "from": [-4, 5, 0], "to": [0, 9, 0], "origin": [-2, 7, 0], "rotation": [0, 90, 0],
     "faces": {"north": {"uv": [4, 0, 8, 4], "texture": 0}, "south": {"uv": [4, 0, 0, 4], "texture": 0}}},
    {"name": "cap", "type": "cube", "from": [-2, 7, 0], "to": [2, 11, 0], "origin": [0, 9, 0], "rotation": [90, 90, 0],
     "faces": {"north": {"uv": [4, 0, 8, 4], "texture": 0}, "south": {"uv": [4, 0, 0, 4], "texture": 0}}},
    {"name": "lightSource_8", "type": "cube", "from": [-1, 6, -1], "to": [1, 8, 1], "origin": [0, 6, 0],
     "faces": {"north": {"uv": [0, 8, 2, 10], "texture": 0}}},
    {"name": "tilted", "type": "cube", "from": [0, 0, 0], "to": [1, 1, 1], "rotation": [22.5, 0, 0], "faces": {}}
  ],
  "textures": [{"name": "torch.png", "relative_path": "torch.png", "width": 24, "height": 96,
                "uv_width": 24, "uv_height": 24, "fps": 7, "frame_time": 1}]
})";

std::filesystem::path scratch(const char* name) {
  const auto dir = std::filesystem::temp_directory_path() / "bxbe_model_tests" / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

// The texture: 24 x 96, each frame a different grey; the light's pixels (0..2, 8..10) orange.
void writeModel(const std::filesystem::path& dir) {
  std::vector<uint8_t> rgba(24 * 96 * 4);
  for (int y = 0; y < 96; ++y) {
    for (int x = 0; x < 24; ++x) {
      uint8_t* p = &rgba[(y * 24 + x) * 4];
      const bool light = y < 24 && x < 2 && y >= 8 && y < 10;
      p[0] = light ? 0xF8 : static_cast<uint8_t>(40 * (y / 24 + 1));
      p[1] = light ? 0xA0 : p[0];
      p[2] = light ? 0x18 : p[0];
      p[3] = 255;
    }
  }
  REQUIRE(writePng(dir / "torch.png", rgba.data(), 24, 96));
  std::ofstream(dir / "torch.bbmodel") << kModel;
}

const ModelCube& cubeNamed(const Model& m, const std::string& name) {
  for (const ModelCube& c : m.cubes) {
    if (c.name == name) return c;
  }
  FAIL("no cube " << name);
  return m.cubes[0];
}

}  // namespace

TEST_CASE("a .bbmodel is read: cubes, planes, quarter turns, its light and animated texture") {
  const auto dir = scratch("read");
  writeModel(dir);
  std::string error;
  const std::optional<Model> m = loadBBModel(dir / "torch.bbmodel", "decor_torch", &error);
  REQUIRE(m);
  CHECK(m->width == 24);
  CHECK(m->frames == 4);
  CHECK(m->frameHeight == 24);
  CHECK(m->frameSeconds == doctest::Approx(1.0 / 7));
  CHECK(m->cubes.size() == 4);  // the 22.5 degree cube skipped
  bool warned = false;
  for (const auto& w : m->warnings) warned = warned || w.find("tilted") != std::string::npos;
  CHECK(warned);

  // The stick's north face (-z): u runs from 13 back to 11 along x, v down from 16.
  const ModelCube& stick = cubeNamed(*m, "stick");
  REQUIRE(stick.faces[5]);
  const ModelFace& north = *stick.faces[5];
  CHECK(north.u.axis == 0);
  CHECK(north.v.axis == 1);
  // Seen from the north, +x is on the left: texel x 0 is pixel 12, x -1 pixel 11; y 7 is the top row, 16.
  CHECK(north.u.o + north.u.d * 0 == 12);
  CHECK(north.u.o + north.u.d * -1 == 11);
  CHECK(north.v.o + north.v.d * 7 == 16);

  // A quarter about y through (-2, 7, 0): the plane x -4..0 at z 0 is the plane z -2..2 at x -2.
  const ModelCube& side = cubeNamed(*m, "side");
  CHECK(side.min == std::array<int, 3>{-2, 5, -2});
  CHECK(side.max == std::array<int, 3>{-2, 9, 2});
  CHECK(side.faces[0]);  // its faces now look along x
  CHECK(side.faces[1]);
  // On x then y through (0, 9, 0): the upright plane is the cap, flat at y 9.
  const ModelCube& cap = cubeNamed(*m, "cap");
  CHECK(cap.min == std::array<int, 3>{-2, 9, -2});
  CHECK(cap.max == std::array<int, 3>{2, 9, 2});
  CHECK(cap.faces[2]);
  CHECK(cap.faces[3]);

  // The light: 8 tiles, coloured by its own pixels (F8A018, brightest channel full).
  REQUIRE(m->lightTiles);
  CHECK(*m->lightTiles == 8);
  CHECK(cubeNamed(*m, "lightSource_8").light);
  CHECK(m->lightColour.x == doctest::Approx(1.0));
  CHECK(m->lightColour.y > m->lightColour.z);
}

TEST_CASE("a model's _n and _s load beside its texture; a turned face's normals turn with it") {
  const auto dir = scratch("maps");
  std::vector<uint8_t> white(4 * 4 * 4, 255), n(4 * 4 * 4), s(4 * 4 * 4);
  for (size_t i = 0; i < n.size(); i += 4) {
    n[i] = 255, n[i + 1] = 128, n[i + 2] = 255, n[i + 3] = 255;  // leaning all the way along the texture's u
    s[i] = 200, s[i + 1] = 231, s[i + 2] = 0, s[i + 3] = 255;
  }
  REQUIRE(writePng(dir / "box.png", white.data(), 4, 4));
  REQUIRE(writePng(dir / "box_n.png", n.data(), 4, 4));
  REQUIRE(writePng(dir / "box_s.png", s.data(), 4, 4));
  // Its top drawn a quarter turned: baked below the texture, u running down the bake's rows.
  const std::string text = R"({
    "meta": {"format_version": "5.0", "model_format": "free"},
    "resolution": {"width": 4, "height": 4},
    "elements": [{"name": "box", "type": "cube", "from": [0, 0, 0], "to": [2, 2, 2],
                  "faces": {"up": {"uv": [0, 0, 2, 2], "rotation": 90, "texture": 0}}}],
    "textures": [{"name": "box.png", "relative_path": "box.png", "width": 4, "height": 4}]
  })";
  std::string error;
  const std::optional<Model> m = parseBBModel(text, "box", dir, &error);
  REQUIRE(m);
  REQUIRE(m->height > 4);
  REQUIRE(m->normals.size() == m->rgba.size());
  REQUIRE(m->specular.size() == m->rgba.size());
  CHECK(m->specular[1] == 231);
  CHECK(m->normals[0] == 255);  // the texture's own pixels as they were
  const uint8_t* baked = &m->normals[static_cast<size_t>(4 * m->width) * 4];  // the bake's first pixel
  CHECK(std::abs(baked[0] - 128) <= 1);  // nothing along its columns (128 is +0.004: turned, 127) ...
  CHECK(baked[1] == 255);  // ... all down its rows (green is DirectX's: down)
}

TEST_CASE("a quarter turn through a pivot on half units is exact") {
  const auto dir = scratch("half_pivot");
  writeModel(dir);
  // A chair's rail: x -1..0, z 1..7, turned about y through (-0.5, 1, 3.5): x -3..3, z 3..4.
  const std::string text = R"({
    "meta": {"format_version": "5.0", "model_format": "free"},
    "resolution": {"width": 24, "height": 24},
    "elements": [
      {"name": "rail", "type": "cube", "from": [-1, 1, 1], "to": [0, 2, 7], "origin": [-0.5, 1, 3.5],
       "rotation": [0, 90, 0], "faces": {"up": {"uv": [0, 0, 1, 6], "texture": 0}}},
      {"name": "odd", "type": "cube", "from": [0, 0, 0], "to": [1, 1, 1], "origin": [0.5, 0, 0],
       "rotation": [0, 90, 0], "faces": {"up": {"uv": [0, 0, 1, 1], "texture": 0}}}
    ],
    "textures": [{"name": "torch.png", "relative_path": "torch.png", "width": 24, "height": 96,
                  "uv_width": 24, "uv_height": 24}]
  })";
  std::string error;
  const std::optional<Model> m = parseBBModel(text, "rail", dir, &error);
  REQUIRE(m);
  const ModelCube& rail = cubeNamed(*m, "rail");
  CHECK(rail.min == std::array<int, 3>{-3, 1, 3});
  CHECK(rail.max == std::array<int, 3>{3, 2, 4});
  // The rail turns exactly; a pivot on half a unit on one turned axis only can't, and says so.
  bool railWarned = false, oddWarned = false;
  for (const auto& w : m->warnings) {
    railWarned = railWarned || w.find("rail") != std::string::npos;
    oddWarned = oddWarned || w.find("odd") != std::string::npos;
  }
  CHECK_FALSE(railWarned);
  CHECK(oddWarned);
}

TEST_CASE("models are named by their path and placed from the zone's rows") {
  const auto dir = scratch("library");
  std::filesystem::create_directories(dir / "decor");
  writeModel(dir / "decor");
  ModelLibrary lib;
  lib.load(dir);
  REQUIRE(lib.find("decor_torch"));

  World w;
  const Block stone = *blockFromRows(JsonValue::array({JsonValue::array({"stone"})}));
  w.setBlock(0, 0, 0, stone);
  w.setBlock(3, 1, 0, stone);
  w.models = JsonValue::array({JsonValue::array({"decor_torch", 0, 0, 0, 1}),            // standing, a quarter turn
                               JsonValue::array({"decor_torch", 2, 1, 0, 0, "E"}),       // hung on the east wall
                               JsonValue::array({"decor_chair", 1, 0, 0, 0})});          // not drawn yet
  ModelPlacements placements;
  placements.rebuild(w, lib);
  REQUIRE(placements.placed.size() == 2);
  CHECK(placements.missing == std::vector<std::string>{"decor_chair"});

  // Standing on block 0: its origin the top's centre (texel y 12), the stick turned (a square: the same).
  const PlacedModel& standing = placements.placed[0];
  CHECK(standing.origin == std::array<int, 3>{0, 12, 0});
  CHECK(standing.cubes[0].min == std::array<int, 3>{-1, 12, -1});
  // Hung on the east wall of block (2, 1, 0): its origin that cell's floor, its north turned east.
  const PlacedModel& hung = placements.placed[1];
  CHECK(hung.origin == std::array<int, 3>{48, 12, 0});
  CHECK(hung.yaw == 3);

  // Their lights: 40 ft, bright to 20, over the light cube.
  const std::vector<Light> lights = placements.lights();
  REQUIRE(lights.size() == 2);
  CHECK(lights[0].reachFeet == doctest::Approx(40.0));
  CHECK(lights[0].brightFeet == doctest::Approx(20.0));
  CHECK(lights[0].at.y == doctest::Approx((12 + 7) * kModelTexelMetres));
  // Every cube but the lights and a light's cards (side, cap: flat), for the box light and the field.
  CHECK(placements.boxes().size() == 2 * 1);
}

TEST_CASE("a model in reach is used: its row becomes what interact.json says") {
  const auto dir = scratch("uses");
  std::filesystem::create_directories(dir / "decor");
  writeModel(dir / "decor");
  std::filesystem::copy_file(dir / "decor" / "torch.bbmodel", dir / "decor" / "torch_lit.bbmodel");
  std::ofstream(dir / "interact.json") << R"({"decor_torch": {"becomes": "decor_torch_lit", "prompt": "Light"},
    "decor_torch_lit": {"becomes": "decor_torch", "prompt": "Put out"}, "decor_chair": {"becomes": "decor_torch"}})";
  ModelLibrary lib;
  lib.load(dir);
  REQUIRE(lib.use("decor_torch"));
  CHECK(lib.use("decor_torch")->becomes == "decor_torch_lit");
  CHECK_FALSE(lib.use("decor_stool"));
  // The chair isn't a model: said, and its prompt defaults.
  int said = 0;
  for (const auto& e : lib.errors()) said += e.starts_with("interact.json: no model decor_chair");
  CHECK(said == 1);
  CHECK(lib.use("decor_chair")->prompt == "Use");

  World w;
  const Block stone = *blockFromRows(JsonValue::array({JsonValue::array({"stone"})}));
  w.setBlock(0, 0, 0, stone);
  w.setBlock(4, 0, 0, stone);
  w.models = JsonValue::array({JsonValue::array({"decor_torch", 0, 0, 0, 0}), JsonValue::array({"decor_torch", 4, 0, 0, 0})});
  ModelPlacements placements;
  placements.rebuild(w, lib);
  REQUIRE(placements.placed.size() == 2);

  // A tile off the first, chest high: it's in reach, the other isn't.
  const Vec3 chest{1.0, 0.75 + kChestHeight, 0};
  const auto t = usableNear(placements, lib, chest);
  REQUIRE(t);
  CHECK(t->row == 0);
  CHECK(t->prompt == "Light");
  CHECK(t->distance < kInteractReach);
  CHECK_FALSE(usableNear(placements, lib, Vec3{2.9, 0.75 + kChestHeight, 4}));

  REQUIRE(useModel(w, *t));
  CHECK(w.models.asArray()[0].asArray()[0].asString() == "decor_torch_lit");
  CHECK_FALSE(useModel(w, *t));  // it's the lit one now
  placements.rebuild(w, lib);
  const auto back = usableOn(placements, lib, Cell{0, 0, 0});
  REQUIRE(back);
  CHECK(back->prompt == "Put out");
  REQUIRE(useModel(w, *back));
  CHECK(w.models.asArray()[0].asArray()[0].asString() == "decor_torch");
}

TEST_CASE("leaves placed as blocks are drawn as a tree's leaf cells") {
  World w;
  const MaterialId leaves = materialId(kLeavesMaterial), marble = materialId("marble");
  w.setBlock(0, 0, 0, Block(Part{leaves, Shape::Cube, 0, Facing::None, static_cast<uint8_t>(cellAt(2, 1, 1))}));
  w.setBlock(1, 0, 0, Block(Part{marble}));
  BlockLeaves found = blockLeaves(w);
  CHECK(found.cells == 1);
  REQUIRE(found.shown.size() == 1);
  CHECK(found.shown[0].centre == std::array<int, 3>{8, 0, 0});
  CHECK(found.shown[0].faces == 0b111110);  // all but +x, against the marble
  w.setBlock(0, 2, 0, Block(Part{leaves}));
  found = blockLeaves(w);
  CHECK(found.cells == 28);
  CHECK(w.block(0, 2, 0) != nullptr);  // solid to walk into
}
