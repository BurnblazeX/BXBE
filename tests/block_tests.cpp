// --- Blocks: parts on the Grid, against WebBXB's world.js (world.test.mjs) ---
#include <doctest/doctest.h>

#include "engine/world/block.h"
#include "engine/world/zone.h"
#include "golden.h"

using namespace bxbe;

namespace {

JsonValue boxesJson(std::span<const Box36> boxes) {
  JsonValue out = JsonValue::array();
  for (const Box36& b : boxes) {
    JsonValue box = JsonValue::array();
    for (int8_t v : b) box.push(static_cast<int>(v));
    out.push(box);
  }
  return out;
}

template <size_t N>
JsonValue intsJson(const std::array<int, N>& a) {
  JsonValue out = JsonValue::array();
  for (int v : a) out.push(v);
  return out;
}

}  // namespace

TEST_CASE("every shape, state, facing and Grid cell is as WebBXB has it") {
  const JsonValue cases = golden::json("shapes.json");
  REQUIRE(cases.asArray().size() > 1000);
  for (const JsonValue& c : cases.asArray()) {
    const auto& in = c.get("in")->asArray();
    const std::string label = writeJson(*c.get("in"));
    CAPTURE(label);
    const Part p = partFromRow(JsonValue::array({"marble", in[0], in[2], in[1], in[3]}));
    CHECK(writeJson(partRow(p)) == writeJson(*c.get("row")));
    CHECK(writeJson(boxesJson(partBoxes(p))) == writeJson(*c.get("boxes")));
    CHECK(partFits(p) == c.get("fits")->asBool());
    CHECK(writeJson(intsJson(partSpan(p))) == writeJson(*c.get("span")));
    CHECK((isSlope(p) ? slopeKind(p) : -1) == static_cast<int>(c.get("slopeKind")->asNumber()));
    if (partFits(p)) {
      CHECK(shapeCode(p) == static_cast<int>(c.get("code")->asNumber()));
      CHECK(writeJson(intsJson(codeBox(shapeCode(p)))) == writeJson(*c.get("codeBox")));
      CHECK(partCells(p) == static_cast<uint32_t>(c.get("cells")->asNumber()));
    }
  }
}

TEST_CASE("glass takes only the one-box shapes") {
  const JsonValue expected = golden::json("glass_shapes.json");
  const char* shapes[] = {"full", "slab", "pane", "slope", "steps"};
  for (size_t i = 0; i < 5; ++i) {
    CAPTURE(shapes[i]);
    const Part p = partFromRow(JsonValue::array({"glass", shapes[i], "N"}));
    CHECK(writeJson(boxesJson(partBoxes(p))) == writeJson(expected.asArray()[i]));
  }
  // It keeps the shape it was given, so it saves back the same.
  CHECK(writeJson(partRow(partFromRow(JsonValue::array({"glass", "slope", "N", "high"})))) ==
        R"(["glass","slope","N","high"])");
}

TEST_CASE("v1 and v2 halves become parts as WebBXB makes them") {
  const JsonValue legacy = golden::json("legacy.json");
  for (const JsonValue& c : legacy.asArray()) {
    const std::string label = writeJson(*c.get("in"));
    CAPTURE(label);
    CHECK(writeJson(legacyParts(*c.get("in"))) == writeJson(*c.get("parts")));
  }
}

TEST_CASE("a block's rows read back canonical") {
  // A pane's facing is its axis; a shape that doesn't turn drops its facing;
  // the default state and shape are left off.
  CHECK(writeJson(partRow(partFromRow(JsonValue::array({"marble", "pane", "W"})))) == R"(["marble","pane","E"])");
  CHECK(writeJson(partRow(partFromRow(JsonValue::array({"marble", "slab", "N"})))) == R"(["marble","slab"])");
  CHECK(writeJson(partRow(partFromRow(JsonValue::array({"marble", "slope", "S", "low"})))) == R"(["marble","slope","S"])");
  CHECK(writeJson(partRow(partFromRow(JsonValue::array({"marble", "full"})))) == R"(["marble"])");
  CHECK(writeJson(partRow(partFromRow(JsonValue::array({nullptr})))) == "[null]");
  // A stack of three slabs, and no more than three parts.
  const auto rows = parseJson(R"([["grass","slab"],["marble","slab",null,null,3],["glass","slab",null,null,6],["grass"]])");
  const auto b = blockFromRows(*rows);
  REQUIRE(b);
  CHECK(b->count == 3);
  CHECK(blockBoxes(*b).size() == 3);
  CHECK(blockSpan(*b) == std::array<int, 2>{0, 36});
  CHECK(writeJson(blockRows(*b)) == R"([["grass","slab"],["marble","slab",null,null,3],["glass","slab",null,null,6]])");
  CHECK_FALSE(blockFromRows(JsonValue::array()));
  CHECK_FALSE(blockFromRows(nullptr));
}
