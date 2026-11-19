// --- Zones on disk: .bxz byte for byte against WebBXB (core/zone.js, zone.test.mjs) ---
#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "engine/world/edit.h"
#include "engine/world/world.h"
#include "golden.h"

using namespace bxbe;

namespace {

const char* kZones[] = {"dev_level", "test_b"};

std::vector<std::string> sortedRows(const Level& level) {
  std::vector<std::string> out;
  for (const JsonValue& r : levelRows(level)) out.push_back(writeJson(r));
  std::sort(out.begin(), out.end());
  return out;
}

Level v1Level() { return levelFromJson(golden::json("v1.json")); }

double msSince(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

TEST_CASE("JSON writes as JSON.stringify does") {
  CHECK(jsNumber(0) == "0");
  CHECK(jsNumber(-0.0) == "0");
  CHECK(jsNumber(42) == "42");
  CHECK(jsNumber(-8) == "-8");
  CHECK(jsNumber(1.5) == "1.5");
  CHECK(jsNumber(0.1) == "0.1");
  CHECK(jsNumber(1e21) == "1e+21");
  CHECK(jsNumber(123456789012345680000.0) == "123456789012345680000");
  CHECK(jsNumber(0.000001) == "0.000001");
  CHECK(jsNumber(1.5e-7) == "1.5e-7");
  CHECK(jsNumber(2.5e30) == "2.5e+30");
  const auto v = parseJson(R"({"b":1,"a":[null,true,"xé😀\b"],"b":2})");
  REQUIRE(v);
  CHECK(writeJson(*v) == "{\"b\":2,\"a\":[null,true,\"x\xC3\xA9\xF0\x9F\x98\x80\\b\"]}");
}

TEST_CASE("WebBXB's zones unpack and pack back byte for byte") {
  for (const char* name : kZones) {
    CAPTURE(name);
    const auto file = golden::bytes(golden::levels() / (std::string(name) + ".bxz"));
    const auto raw = golden::bytes(golden::dir() / (std::string(name) + ".raw"));
    const Level level = decodeZone(file);
    CHECK(level.name == name);
    CHECK(packZone(level) == raw);
    // Bytes already inflated are read as they are.
    CHECK(packZone(decodeZone(raw)) == raw);
    // And through our own gzip.
    CHECK(packZone(decodeZone(encodeZone(level))) == raw);
  }
}

TEST_CASE("a zone loaded into the world saves back as WebBXB saves it") {
  for (const char* name : kZones) {
    CAPTURE(name);
    const std::string resave = std::string(name) + ".resave.raw";
    const auto expected = golden::bytes(golden::dir() / (golden::exists(resave) ? resave : std::string(name) + ".raw"));
    // WebBXB's own copy: the shipped levels/ are edited in BXBE.
    World world;
    world.load(unpackZone(golden::bytes(golden::dir() / (std::string(name) + ".raw"))));
    const auto saved = packZone(world.save());
    CHECK(saved == expected);
    // Saved again, nothing moves.
    World again;
    again.load(unpackZone(saved));
    CHECK(packZone(again.save()) == saved);
  }
}

TEST_CASE("v1 levels migrate as WebBXB migrates them") {
  const Level level = migrateLevel(v1Level(), kWorldShape);
  CHECK(packZone(level) == golden::bytes(golden::dir() / "v1.raw"));
  CHECK(level.version == kLevelVersion);
  CHECK(level.bounds == Bounds{-20, 40, -20, 40});  // authored bounds wider than the blocks are kept
  // A v1 level with no bounds takes its blocks'.
  Level bare = v1Level();
  bare.bounds.reset();
  CHECK(migrateLevel(bare, kWorldShape).bounds == Bounds{-1, 30, -13, 5});

  JsonValue outside = JsonValue::object();
  outside.set("format", kLevelFormat);
  outside.set("blocks", JsonValue::array({JsonValue::array({0, kYMax + 1, 0, "grass"})}));
  CHECK_THROWS_AS(migrateLevel(levelFromJson(outside), kWorldShape), ZoneError);
  JsonValue newer = JsonValue::object();
  newer.set("format", kLevelFormat);
  newer.set("version", 99);
  newer.set("blocks", JsonValue::array());
  CHECK_THROWS_AS(migrateLevel(levelFromJson(newer), kWorldShape), ZoneError);
  JsonValue notLevel = JsonValue::object();
  notLevel.set("blocks", JsonValue::array());
  CHECK_THROWS_AS(levelFromJson(notLevel), ZoneError);
}

TEST_CASE("a v3 file: .bxr magic, the zone under region") {
  const auto v4 = golden::bytes(golden::dir() / "v1.raw");
  uint32_t n = 0;
  std::memcpy(&n, v4.data() + 4, 4);
  auto head = parseJson(std::string_view(reinterpret_cast<const char*>(v4.data() + 8), n));
  REQUIRE(head);
  JsonValue old = JsonValue::object();
  for (const auto& [k, v] : head->asObject()) old.set(k == "zone" ? "region" : k, k == "version" ? JsonValue(3) : v);
  const std::string text = writeJson(old);
  std::vector<uint8_t> bytes = {0x42, 0x58, 0x52, 0x00, 0, 0, 0, 0};
  const auto len = static_cast<uint32_t>(text.size());
  std::memcpy(bytes.data() + 4, &len, 4);
  bytes.insert(bytes.end(), text.begin(), text.end());
  bytes.insert(bytes.end(), v4.begin() + 8 + n, v4.end());
  const Level back = migrateLevel(unpackZone(bytes), kWorldShape);
  CHECK(back.name == "test");
  CHECK(packZone(back) == v4);
}

TEST_CASE("another chunk shape converts, and back") {
  const Level level = migrateLevel(v1Level(), kWorldShape);
  const Level wide = migrateLevel(level, {16, -8, 48});
  CHECK(wide.chunk->size == 16);
  const Level back = migrateLevel(wide, kWorldShape);
  CHECK(back.chunk->size == kChunkSize);
  CHECK(sortedRows(back) == sortedRows(level));
}

TEST_CASE("broken files are refused") {
  const std::string notZone = R"({"format":"x"})";
  CHECK_THROWS_AS(unpackZone(std::span(reinterpret_cast<const uint8_t*>(notZone.data()), notZone.size())), ZoneError);
  auto bad = golden::bytes(golden::dir() / "v1.raw");
  bad.back() = 0xff;  // the last run's type, past the palette
  CHECK_THROWS_AS(unpackZone(bad), ZoneError);
  auto cut = golden::bytes(golden::dir() / "v1.raw");
  cut.resize(cut.size() - 3);
  CHECK_THROWS_AS(unpackZone(cut), ZoneError);
  auto gz = encodeZone(migrateLevel(v1Level(), kWorldShape));
  gz[gz.size() / 2] ^= 0x55;
  CHECK_THROWS_AS(decodeZone(gz), ZoneError);
}

TEST_CASE("a large zone: size and speed") {
  // As zone.test.mjs builds it: 384 x 384 blocks of ground four to six deep,
  // hills, a road, a building every 24 blocks, the surface a random mix of
  // four materials cell by cell - worse for runs than any painted map.
  auto hash = [](int x, int z) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(z) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
  };
  const char* top[] = {"grass", "grass", "dirt", "gravel"};
  JsonValue rows = JsonValue::array();
  for (int x = 0; x < 384; ++x) {
    for (int z = 0; z < 384; ++z) {
      const int h = static_cast<int>(std::lround(std::sin(x / 40.0) * std::cos(z / 50.0) * 2)) + 2;
      for (int y = -3; y <= h - 2; ++y) {
        rows.push(JsonValue::array({x, y, z, y == h - 2 ? (z % 64 < 3 ? "path" : top[hash(x, z) & 3]) : "dirt"}));
      }
      if (x % 24 < 6 && z % 24 < 6) {
        for (int y = h - 1; y <= h + 2; ++y) rows.push(JsonValue::array({x, y, z, "stone"}));
      }
    }
  }
  const size_t blocks = rows.asArray().size();
  JsonValue doc = JsonValue::object();
  doc.set("format", kLevelFormat);
  doc.set("blocks", rows);
  const Level level = migrateLevel(levelFromJson(doc), kWorldShape);
  auto t = std::chrono::steady_clock::now();
  const auto gz = encodeZone(level);
  const double encodeMs = msSince(t);
  t = std::chrono::steady_clock::now();
  const Level back = decodeZone(gz);
  const double decodeMs = msSince(t);
  t = std::chrono::steady_clock::now();
  World world;
  world.load(back);
  const double loadMs = msSince(t);
  MESSAGE(blocks << " blocks: " << gz.size() / 1024 << " KB as a .bxz; encode " << encodeMs << " ms, decode "
                 << decodeMs << " ms, into the world " << loadMs << " ms");
  CHECK(gz.size() < (1u << 20));
  CHECK(back.chunks.size() == level.chunks.size());
  CHECK(world.blocks().size() == blocks);
#ifdef NDEBUG
  CHECK(decodeMs + loadMs < 1000);
#endif
}

// --- The world scale (world/scale.h) ---

namespace {
// Sets a scale for one test and puts BoxBlade's back.
struct ScaleFor {
  explicit ScaleFor(const WorldScale& s) { REQUIRE(setWorldScale(s)); }
  ~ScaleFor() { setWorldScale(kBoxBladeScale); }
};
}  // namespace

TEST_CASE("world scales: parsed, checked, derived") {
  const auto s = WorldScale::parse("1/1/16");
  REQUIRE(s);
  CHECK(s->block == 1);
  CHECK(s->grid == 1);
  CHECK(s->art == 16);
  CHECK(s->shade == 16);
  CHECK(s->field == 16);
  CHECK(WorldScale::parse("1.5/3/24/12/48") == WorldScale{1.5, 3, 24, 12, 48});
  CHECK_FALSE(WorldScale::parse("1.5/3"));
  CHECK_FALSE(WorldScale::parse("a/3/24"));
  CHECK(kBoxBladeScale.problem().empty());
  CHECK(WorldScale{1.5, 2, 24, 24, 24}.problem().empty());        // halves
  CHECK(WorldScale{1.5, 4, 24, 24, 24}.problem().empty());        // quarters
  CHECK_FALSE(WorldScale{1.5, 5, 25, 25, 25}.problem().empty());  // 36 doesn't divide by 5
  CHECK_FALSE(WorldScale{1.5, 9, 36, 36, 36}.problem().empty());  // a part's cell in a byte: up to 6
  CHECK_FALSE(WorldScale{1.5, 3, 16, 16, 16}.problem().empty());  // a Grid cell of 5.3 texels
  CHECK_FALSE(WorldScale{1, 1, 64, 24, 64}.problem().empty());    // shading not a whole fraction of the art
  CHECK_FALSE(setWorldScale(WorldScale{0, 3, 24}));
  CHECK(worldScale() == kBoxBladeScale);
  {
    ScaleFor scale(WorldScale{1, 1, 16, 16, 16});
    CHECK(kBlockMetres == 1);
    CHECK(kGridMetres == 1);
    CHECK(kModelUnits == 16);
    CHECK(kModelTexelMetres == doctest::Approx(1.0 / 16));
    CHECK(kSpritePixelsPerMetre == 16);
  }
  CHECK(kBlockMetres == 1.5);
  CHECK(kGridMetres == 0.5);
}

TEST_CASE("a level records its scale, unless it's BoxBlade's") {
  const auto zone = golden::bytes(golden::dir() / (std::string(kZones[0]) + ".raw"));
  World world;
  world.load(unpackZone(zone));
  CHECK_FALSE(world.save().scale);  // BoxBlade's: the file as WebBXB writes it
  Level level = unpackZone(zone);
  {
    ScaleFor scale(WorldScale{1, 3, 24, 24, 24});
    World other;
    other.load(level);  // another block size loads (with a warning)
    const Level saved = unpackZone(packZone(other.save()));
    REQUIRE(saved.scale);
    CHECK(saved.scale->block == 1);
    CHECK(saved.scale->grid == 3);
  }
  {
    ScaleFor scale(WorldScale{1.5, 1, 24, 24, 24});
    World other;
    CHECK_THROWS_AS(other.load(level), ZoneError);  // another Grid can't be read
  }
}

TEST_CASE("shapes are built of Grid cells, whatever the Grid") {
  for (const int g : {2, 4}) {
    CAPTURE(g);
    ScaleFor scale(WorldScale{1.5, g, 24, 24, 24});
    const int c = kTile36 / g;
    Part slab;
    slab.shape = Shape::Slab;
    slab.at = static_cast<uint8_t>(cellAt(0, 1, 0));
    CHECK(partSpan(slab) == std::array<int, 2>{c, 2 * c});  // one Grid cell, the second up
    CHECK(partCells(slab).count() == static_cast<size_t>(g * g));
    // Slabs stack a cell each, and no more than the Grid has.
    std::optional<Block> b;
    for (int y = 0; y < g && y < kMaxParts; ++y) {
      Part p = slab;
      p.at = static_cast<uint8_t>(cellAt(0, y, 0));
      b = withPart(b ? &*b : nullptr, p);
      REQUIRE(b);
    }
    Part steps;
    steps.shape = Shape::Steps;
    CHECK(partBoxes(steps).size() == static_cast<size_t>(g));  // a step a cell
    CHECK(partSpan(steps) == std::array<int, 2>{0, kTile36});
    Part slope;
    slope.shape = Shape::Slope;
    slope.state = 2;  // high: three cells, or the Grid's all
    CHECK(partSpan(slope)[1] == std::min(3, g) * c);
  }
  CHECK(partBoxes(Part{}).size() == 1);  // back at BoxBlade's
}
