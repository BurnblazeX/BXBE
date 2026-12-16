// --- The box light: region, masks, surface cells and walks, as WebBXB works them out ---
#include <doctest/doctest.h>

#include <cmath>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <span>
#include <string>

#include "engine/render/boxlight.h"
#include "engine/render/textures.h"
#include "engine/world/ground.h"
#include "engine/world/materials.h"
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

std::array<int, 3> triple(const JsonValue& v) {
  const auto& a = v.asArray();
  return {static_cast<int>(a[0].asNumber()), static_cast<int>(a[1].asNumber()), static_cast<int>(a[2].asNumber())};
}

}  // namespace

TEST_CASE("the box light is as WebBXB lights it (3 cells a block)") {
  const JsonValue g = golden::json("boxlight.json");
  for (const std::string name : {"test_area", "dev_level"}) {
    CAPTURE(name);
    const World w = loadRaw(name);
    const JsonValue& e = *g.get(name);
    const BoxLightBuild b = buildBoxLight(w, 3);
    CHECK(b.region.lo == triple(*e.get("lo")));
    CHECK(b.region.size == triple(*e.get("size")));
    CHECK(b.cells.top == static_cast<int>(e.get("top")->asNumber()));

    // The masks: the blocks with any solid or glass box.
    size_t blocks = 0, wrongMasks = 0;
    for (size_t i = 0; i < b.masks.solid.size(); ++i) blocks += (b.masks.solid[i] | b.masks.glass[i]) != 0;
    const auto& masks = e.get("masks")->asArray();
    CHECK(blocks == masks.size());
    for (const JsonValue& row : masks) {
      const auto& r = row.asArray();
      const size_t i = static_cast<size_t>(r[0].asNumber());
      wrongMasks += b.masks.solid[i] != static_cast<uint32_t>(r[1].asNumber()) ||
                    b.masks.glass[i] != static_cast<uint32_t>(r[2].asNumber());
    }
    CHECK(wrongMasks == 0);

    // The cells, each a step from the last.
    const auto& steps = e.get("cells")->asArray();
    REQUIRE(b.cells.cells.size() == steps.size());
    size_t wrongCells = 0;
    uint32_t at = 0;
    for (size_t i = 0; i < steps.size(); ++i) {
      at += static_cast<uint32_t>(steps[i].asNumber());
      wrongCells += b.cells.cells[i] != at;
    }
    REQUIRE(wrongCells == 0);

    // The walks: the sky as rays out of 13 (base 14), the sun as hex bits.
    const std::string& sky = e.get("sky")->asString();
    REQUIRE(sky.size() == b.cells.cells.size());
    size_t wrongSky = 0;
    for (size_t i = 0; i < sky.size(); ++i) {
      const int want = sky[i] <= '9' ? sky[i] - '0' : sky[i] - 'a' + 10;
      const double got = boxSky(b.region, b.masks, b.cells.top, unpackCell(b.cells.cells[i])) * kSkyRays;
      wrongSky += std::lround(got) != want;
    }
    CHECK(wrongSky == 0);
    const auto& suns = e.get("suns")->asArray();
    const auto& sun = e.get("sun")->asArray();
    for (size_t s = 0; s < suns.size(); ++s) {
      const auto& d = suns[s].asArray();
      const Vec3 dir{d[0].asNumber(), d[1].asNumber(), d[2].asNumber()};
      const std::string& hex = sun[s].asString();
      size_t wrongSun = 0;
      for (size_t i = 0; i < b.cells.cells.size(); ++i) {
        const char h = hex[i / 4];
        const int nibble = h <= '9' ? h - '0' : h - 'a' + 10;
        const bool want = (nibble >> (i % 4)) & 1;
        wrongSun += (boxSun(b.region, b.masks, b.cells.top, unpackCell(b.cells.cells[i]), dir).x > 0) != want;
      }
      CAPTURE(s);
      CHECK(wrongSun == 0);
    }
  }
}

TEST_CASE("6 cells a block split 3's evenly, and every surface cell's block has a brick") {
  const World w = loadRaw("dev_level");
  const BoxLightBuild three = buildBoxLight(w, 3), six = buildBoxLight(w, 6);
  CHECK(six.region.lo == three.region.lo);
  CHECK(six.region.size == three.region.size);
  for (int a = 0; a < 3; ++a) CHECK(six.region.box0[a] == 2 * three.region.box0[a] - 1);
  // A cell of 3's is a 2 x 2 x 2 of 6's: off slopes (tested at their tops),
  // every child is what its parent is.
  size_t wrong = 0;
  w.blocks().forEachBlock([&](int x, int y, int z, const Block& block) {
    for (const Part& p : block.view()) {
      if (isSlope(p)) return;
    }
    const int lx = x - three.region.lo[0], ly = y - three.region.lo[1], lz = z - three.region.lo[2];
    for (int c = 0; c < 6 * 6 * 6; ++c) {
      const int i = lx * 6 + c % 6, j = ly * 6 + (c / 6) % 6, k = lz * 6 + c / 36;
      wrong += boxKind(six.region, six.masks, i, j, k) != boxKind(three.region, three.masks, i / 2, j / 2, k / 2);
    }
  });
  CHECK(wrong == 0);
  CHECK(six.cells.cells.size() > 3 * three.cells.cells.size());
  size_t missing = 0;
  for (uint32_t v : six.cells.cells) {
    const auto [x, y, z] = unpackCell(v);
    missing += six.bricks.of[six.region.block(x / 6, y / 6, z / 6)] == kNoBrick;
  }
  CHECK(missing == 0);
  MESSAGE(six.region.dims[0] << " x " << six.region.dims[1] << " x " << six.region.dims[2] << " cells, "
                             << six.cells.cells.size() << " surface cells, " << six.bricks.count << " bricks of "
                             << six.region.blocks() << " blocks, " << six.ms << " ms");
}

TEST_CASE("skipping empty blocks meets what the plain walk meets") {
  const World w = loadRaw("dev_level");
  const BoxLightBuild b = buildBoxLight(w, 6);
  const auto bits = blockSolidBits(b.region, b.masks);
  // Off the exact diagonals: a ray through cell corners (x and z tied every
  // step) may take either cell at a corner, and the two walks round differently.
  std::vector<Vec3> dirs = {{0, 1, 0}, {0.5, 0.7071067811865476, 0.47}, {-0.8, 0.35, 0.3}, {0.2, 0.15, -0.9}};
  for (Vec3& d : dirs) d = d * (1 / std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z));
  for (int k = 1; k < kSkyRays; k += 3) dirs.push_back(skyDir(k));
  const double reach = kSkyReachMetres / b.region.cellMetres();
  size_t walks = 0, differ = 0;
  for (size_t i = 0; i < b.cells.cells.size(); i += 5) {
    const auto c = unpackCell(b.cells.cells[i]);
    for (size_t k = 0; k < dirs.size(); ++k) {
      const double maxT = k < 4 ? 1e300 : reach;
      differ += boxRay(b.region, b.masks, c, dirs[k], maxT, b.cells.top) !=
                boxRaySkipping(b.region, b.masks, bits, c, dirs[k], maxT, b.cells.top);
      ++walks;
    }
  }
  CAPTURE(walks);
  CHECK(differ == 0);
}

TEST_CASE("the sky's walks go up and round") {
  for (int k = 0; k < kSkyRays; ++k) {
    const Vec3 d = skyDir(k);
    CHECK(std::abs(d.x * d.x + d.y * d.y + d.z * d.z - 1) < 1e-12);
    CHECK(d.y >= 0.5 - 1e-12);
  }
  CHECK(skyDir(0).y == 1);
}

TEST_CASE("an empty world's region is a block of air round the origin") {
  const World w;
  const BoxRegion r = boxLightRegion(w, 3);
  CHECK(r.lo == std::array<int, 3>{-1, -1, -1});
  CHECK(r.size == std::array<int, 3>{3, 3, 3});
  CHECK(r.dims == std::array<int, 3>{9, 9, 9});
  CHECK(buildBoxCells(r, buildBoxMasks(r, w)).cells.empty());
}

TEST_CASE("glass tints the light through it, a clear texel not at all") {
  World w;
  Part stone;
  stone.material = materialId("stone");
  Part glass;
  glass.material = materialId("stainedGlass");
  for (int x = -2; x <= 2; ++x) {
    for (int z = -2; z <= 2; ++z) w.setBlock(x, 0, z, Block(stone));
  }
  w.setBlock(0, 2, 0, Block(glass));
  // The glass's side: its left half red, as strong as glass goes (alpha just under solid), its right half clear.
  TerrainArt art;
  art.layers = 2;
  art.rgba.assign(2u * kTextureTexels * kTextureTexels * 4, 255);
  for (int y = 0; y < kTextureTexels; ++y) {
    for (int x = 0; x < kTextureTexels; ++x) {
      uint8_t* t = &art.rgba[(static_cast<size_t>(kTextureTexels + y) * kTextureTexels + x) * 4];
      t[1] = t[2] = 0;
      t[3] = x >= kTextureTexels / 2 ? 0 : kSolidAlpha - 1;
    }
  }
  art.materials.resize(glass.material + 1);
  art.materials[glass.material] = {1, 1, 1, Look::Translucent};
  const BoxLightBuild b = buildBoxLight(w, 6, &art);
  REQUIRE(b.masks.hasGlass());
  const int n = b.region.n;
  // A cell on the floor's top (block y 1, its bottom cell) under the glass.
  const auto under = [&](int i) {
    return std::array<int, 3>{i - n / 2 - b.region.box0[0], n - n / 2 - b.region.box0[1], -b.region.box0[2]};
  };
  const Vec3 down{0, 1, 0};
  const Vec3 red = boxSun(b.region, b.masks, b.cells.top, under(1), down);
  CHECK(red.x == doctest::Approx(1));
  CHECK(red.y < 0.1);
  CHECK(boxSun(b.region, b.masks, b.cells.top, under(4), down) == Vec3{1, 1, 1});
  // Beside the glass: unlit by it, so white.
  CHECK(boxSun(b.region, b.masks, b.cells.top, under(1 + n), down) == Vec3{1, 1, 1});
  // Untextured glass is white, and the sky through red loses two thirds.
  const BoxLightBuild white = buildBoxLight(w, 6);
  CHECK(boxSun(white.region, white.masks, white.cells.top, under(1), down) == Vec3{1, 1, 1});
  CHECK(boxSky(b.region, b.masks, b.cells.top, under(1)) < boxSky(white.region, white.masks, white.cells.top, under(1)));
  // The skipping walk steps through glass, as the plain one does.
  const auto bits = blockSolidBits(b.region, b.masks);
  size_t differ = 0;
  for (size_t i = 0; i < b.cells.cells.size(); ++i) {
    for (const Vec3& d : {down, Vec3{0.3, 0.9, 0.316}, Vec3{-0.5, 0.6, 0.6245}}) {
      const auto c = unpackCell(b.cells.cells[i]);
      differ += boxRay(b.region, b.masks, c, d, 1e300, b.cells.top) !=
                boxRaySkipping(b.region, b.masks, bits, c, d, 1e300, b.cells.top);
    }
  }
  CHECK(differ == 0);
}

TEST_CASE("model cubes shade the light by the share of each cell they cover") {
  World w;
  Part stone;
  stone.material = materialId("stone");
  for (int x = -2; x <= 2; ++x) {
    for (int z = -2; z <= 2; ++z) w.setBlock(x, 0, z, Block(stone));
  }
  // On the floor (its top at texel 12): a chair's seat, texels 17..19 up, and a cube filling one cell whole.
  const std::vector<ModelBox> models{{{-4, 17, -4}, {4, 19, 4}}, {{8, 12, 8}, {12, 16, 12}}, {{-8, 12, 0}, {-4, 16, 0}}};
  const BoxLightBuild b = buildBoxLight(w, 6, nullptr, &models);
  REQUIRE(b.masks.hasTints());
  CHECK_FALSE(b.masks.hasGlass());
  // Global cell g spans texels 4g .. 4g + 4 at 6 cells a block.
  const auto local = [&](int x, int y, int z) {
    return std::array<int, 3>{x - b.region.box0[0], y - b.region.box0[1], z - b.region.box0[2]};
  };
  const auto kind = [&](std::array<int, 3> c) { return boxKind(b.region, b.masks, c[0], c[1], c[2]); };
  const Vec3 down{0, 1, 0};
  const auto sun = [&](std::array<int, 3> c, const Vec3& d) { return boxSun(b.region, b.masks, b.cells.top, c, d); };
  // The seat: from overhead its cells are covered whole, from the side half.
  const auto seat = local(0, 4, 0);
  CHECK(kind(seat) == 3);
  CHECK(boxModelPass(b.region, b.masks, seat[0], seat[1], seat[2], down) == doctest::Approx(0));
  CHECK(boxModelPass(b.region, b.masks, seat[0], seat[1], seat[2], Vec3{1, 0, 0}) == doctest::Approx(0.5).epsilon(0.01));
  CHECK(sun(local(0, 3, 0), down) == Vec3{});
  CHECK(sun(local(-2, 3, 0), down) == Vec3{1, 1, 1});
  // A low sun crosses two seat cells: through the first at the seat's height,
  // passing half along x and none along y, weighted; over the seat (texels
  // 17..19) in the second, which lets it all through.
  const Vec3 low = Vec3{-1, 0.2, 0}.normalized();
  const double each = std::abs(low.x) * 0.5 / (std::abs(low.x) + low.y);
  CHECK(sun(local(1, 4, 0), low).x == doctest::Approx(each).epsilon(0.02));
  // A ray low along the floor beside a thin cube (a carpet, texel 12..13 in
  // its cell) passes over it: no dimming from the cells it crosses.
  {
    const std::vector<ModelBox> carpet{{{-36, 12, -12}, {36, 13, 12}}};
    const BoxLightBuild c = buildBoxLight(w, 6, nullptr, &carpet);
    const auto at = std::array<int, 3>{6 - c.region.box0[0], 3 - c.region.box0[1], 0 - c.region.box0[2]};
    const Vec3 flat = Vec3{-1, 0.05, 0}.normalized();
    CHECK(boxSun(c.region, c.masks, c.cells.top, at, flat).x == doctest::Approx(1));
  }
  // A cell filled whole is solid; a plane casts nothing.
  CHECK(kind(local(2, 3, 2)) == 1);
  CHECK(kind(local(-2, 3, 0)) == 0);
  // The skipping walk meets the model cells the plain one does.
  const auto bits = blockSolidBits(b.region, b.masks);
  size_t differ = 0;
  for (uint32_t v : b.cells.cells) {
    for (const Vec3& d : {down, Vec3{0.3, 0.9, 0.316}, Vec3{-0.5, 0.6, 0.6245}}) {
      const auto c = unpackCell(v);
      differ += boxRay(b.region, b.masks, c, d, 1e300, b.cells.top) !=
                boxRaySkipping(b.region, b.masks, bits, c, d, 1e300, b.cells.top);
    }
  }
  CHECK(differ == 0);
}

TEST_CASE("a torch lights bright to 20 feet and dim to 40, blended, and walls shadow it") {
  World w;
  Part stone;
  stone.material = materialId("stone");
  for (int x = -12; x <= 12; ++x) {
    for (int z = -1; z <= 1; ++z) w.setBlock(x, 0, z, Block(stone));
  }
  for (int z = -1; z <= 1; ++z) {  // a wall two blocks high, three west of the torch
    w.setBlock(-3, 1, z, Block(stone));
    w.setBlock(-3, 2, z, Block(stone));
  }
  Lights lights;
  REQUIRE(lights.add(torchOn(w, {0, 0, 0})));
  const Light t = lights.all()[0];
  CHECK(t.at.y == doctest::Approx(0.75 + 1.0));
  CHECK(t.brightMetres() == doctest::Approx(6.0));  // 4 tiles
  CHECK(t.reachMetres() == doctest::Approx(12.0));  // 8 tiles
  CHECK(t.colour.y == doctest::Approx(0.3515327).epsilon(1e-4));  // 0xA0, linear
  // Drawn: bright blends into dim across 20 ft, and fades out over the last 5 ft.
  CHECK(t.drawnAt(5.0) == 1.0);
  CHECK(t.drawnAt(6.0) == doctest::Approx((1 + kDimLevel) / 2));
  CHECK(t.drawnAt(9.0) == kDimLevel);
  CHECK(t.drawnAt(11.25) == doctest::Approx(kDimLevel / 2));
  CHECK(t.drawnAt(12.0) == 0.0);

  const BoxLightBuild b = buildBoxLight(w, kLightCells);
  // The cell over the floor's top at block x (z 0).
  const auto floorCell = [&](double x) {
    const double m = b.region.cellMetres();
    const Vec3 p{x * kBlockMetres, 0.75 + m / 2, 0};
    return std::array<int, 3>{static_cast<int>(std::lround(p.x / m - b.region.offset())) - b.region.box0[0],
                              static_cast<int>(std::lround(p.y / m - b.region.offset())) - b.region.box0[1],
                              static_cast<int>(std::lround(p.z / m - b.region.offset())) - b.region.box0[2]};
  };
  const auto at = [&](double x) { return boxLamp(b.region, b.masks, b.cells.top, floorCell(x), lights.all()); };
  CHECK(at(3).level == 1.0);
  CHECK(at(3).rgb.x == doctest::Approx(t.colour.x));
  CHECK(at(6).level == kDimLevel);
  CHECK(at(6).rgb.y == doctest::Approx(t.colour.y * kDimLevel));
  CHECK(at(9).level == 0.0);
  CHECK(at(-2).level == 1.0);  // this side of the wall
  CHECK(at(-5).level == 0.0);  // behind it
  // A second torch past the wall: the brightest wins, they don't add up.
  REQUIRE(lights.add(torchOn(w, {-7, 0, 0})));
  CHECK(at(-5).level == 1.0);
  CHECK(at(-5).rgb.x == doctest::Approx(t.colour.x));
}

TEST_CASE("lights are placed on tiles and taken off them") {
  World w;
  Part stone;
  stone.material = materialId("stone");
  w.setBlock(2, 0, 3, Block(stone));
  Lights lights;
  const uint64_t r0 = lights.revision();
  CHECK(lights.add(torchOn(w, {2, 0, 3})));
  CHECK(lights.revision() != r0);
  CHECK(lights.on({2, 0, 3}) != nullptr);
  CHECK_FALSE(lights.removeOn({1, 0, 3}));
  CHECK(lights.removeOn({2, 0, 3}));
  CHECK(lights.empty());
  CHECK(Light{}.levelAt(6.0) == LightLevel::Bright);
  CHECK(Light{}.levelAt(6.01) == LightLevel::Dim);
  CHECK(Light{}.levelAt(12.01) == LightLevel::Dark);
}

TEST_CASE("a carried torch follows its holder, a millimetre at a time, after the placed ones") {
  World w;
  Part stone;
  stone.material = materialId("stone");
  w.setBlock(0, 0, 0, Block(stone));
  Lights lights;
  lights.setCarried(torchHeld({1, 0.75, 1}, 0));  // facing north: ahead is -z, the right hand +x
  REQUIRE(lights.carried());
  CHECK(lights.carried()->at.y == doctest::Approx(0.75 + kHeldHeight));
  CHECK(lights.carried()->at.z == doctest::Approx(1 - kHeldForward));
  CHECK(lights.carried()->at.x == doctest::Approx(1 + kHeldSide));
  const Vec3 west = torchHeld({0, 0, 0}, 3).at;  // ahead -x, the right hand -z
  CHECK(west.x == doctest::Approx(-kHeldForward));
  CHECK(west.z == doctest::Approx(-kHeldSide));
  CHECK(lights.add(torchOn(w, {0, 0, 0})));
  CHECK(lights.all().back().kind == "held torch");  // still last
  const uint64_t r = lights.revision();
  lights.setCarried(torchHeld({1 + kMoveStep / 2, 0.75, 1}, 0));
  CHECK(lights.revision() == r);  // under a step: not moved
  const uint64_t walked = lights.walkRevision();
  lights.setCarried(torchHeld({1 + 2 * kMoveStep, 0.75, 1}, 0));
  CHECK(lights.revision() != r);
  CHECK(lights.walkRevision() == walked);  // moved, but not walked to again
  lights.setCarried(torchHeld({1 + kWalkStep, 0.75, 1}, 0));
  CHECK(lights.walkRevision() != walked);
  lights.clear();  // the placed ones only
  CHECK(lights.all().size() == 1);
  lights.setCarried(std::nullopt);
  CHECK(lights.empty());
}

TEST_CASE("an edit updates the box light to what a whole build gives") {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / "dev_level.raw")), "dev_level");
  std::vector<ModelBox> models;
  BoxLightBuild b = buildBoxLight(w, kLightCells, nullptr, &models);
  const uint64_t from = w.blocks().revision();
  // A block put on the ground, one taken away, a slab beside glass, and a model box.
  Part slab;
  slab.material = materialId("marble");
  slab.shape = Shape::Slab;
  const auto top = [&](int x, int z) { return *columnTop(w, x, z); };
  w.setBlock(8, top(8, 8) + 1, 8, Block(Part{materialId("marble")}));
  w.eraseBlock(12, top(12, 12), 12);
  w.setBlock(14, top(14, 6) + 1, 6, Block(slab));
  ModelBox chair;
  chair.min = {10 * 24 - 6, top(10, 10) * 24 + 12, 10 * 24 - 6};
  chair.max = {10 * 24 + 6, top(10, 10) * 24 + 24, 10 * 24 + 6};
  models.push_back(chair);
  std::vector<std::array<int, 3>> changed;
  REQUIRE(w.blocks().changesSince(from, changed));
  CHECK(changed.size() == 3);
  for (int y = top(10, 10) - 1; y <= top(10, 10) + 2; ++y) {
    for (int z = 9; z <= 11; ++z) {
      for (int x = 9; x <= 11; ++x) changed.push_back({x, y, z});
    }
  }
  REQUIRE(updateBoxLight(b, w, changed, nullptr, &models));
  const BoxLightBuild whole = buildBoxLight(w, kLightCells, nullptr, &models);
  REQUIRE(b.region.lo == whole.region.lo);
  REQUIRE(b.region.size == whole.region.size);
  const auto mismatches = [](const std::vector<uint32_t>& x, const std::vector<uint32_t>& y) {
    if (x.size() != y.size()) return static_cast<long long>(-1 - static_cast<long long>(x.size()) + static_cast<long long>(y.size()));
    long long n = 0;
    for (size_t i = 0; i < x.size(); ++i) n += x[i] != y[i];
    return n;
  };
  CHECK(mismatches(b.masks.solid, whole.masks.solid) == 0);
  CHECK(mismatches(b.masks.glass, whole.masks.glass) == 0);
  CHECK(mismatches(b.cells.cells, whole.cells.cells) == 0);
  CHECK(mismatches(b.bricks.of, whole.bricks.of) == 0);
  CHECK(b.cells.top >= whole.cells.top);
  int differ = 0;  // the tints, cell by cell (their slots are laid out differently)
  const auto& r = whole.region;
  for (int z = 0; z < r.dims[2]; z += 1) {
    for (int y = 0; y < r.dims[1]; ++y) {
      for (int x = 0; x < r.dims[0]; ++x) {
        if (boxKind(r, whole.masks, x, y, z) < 2) continue;
        const int n = r.n, blk = r.block(x / n, y / n, z / n), bit = cellBit(n, x % n, y % n, z % n);
        differ += whole.masks.tints[whole.masks.glassAt[blk] + bit] != b.masks.tints[b.masks.glassAt[blk] + bit];
      }
    }
  }
  CHECK(differ == 0);
  // A block put past the region's edge needs the whole build.
  w.setBlock(r.lo[0] + r.size[0] + 3, 0, 0, Block(Part{materialId("marble")}));
  CHECK_FALSE(updateBoxLight(b, w, {{r.lo[0] + r.size[0] + 3, 0, 0}}, nullptr, &models));
}

namespace {

// A flat strip of stone, x0..x1 by z0..z1, on y 0.
World strip(int x0, int x1, int z0, int z1) {
  World w;
  for (int z = z0; z <= z1; ++z) {
    for (int x = x0; x <= x1; ++x) w.setBlock(x, 0, z, Block(Part{materialId("stone")}));
  }
  return w;
}

}  // namespace

TEST_CASE("a window's box light takes edits on its edge and passes over those off its sides") {
  World w = strip(-100, 100, 0, 10);
  const std::array<int, 2> middle{0, 5};
  const BoxRegion r = boxLightRegion(w, kLightCells, &middle);
  REQUIRE(r.clipped);
  BoxLightBuild b = buildBoxLight(w, r, nullptr, nullptr);
  const auto cells = b.cells.cells;
  uint64_t from = w.blocks().revision();
  std::vector<std::array<int, 3>> changed;
  w.setBlock(90, 1, 5, Block(Part{materialId("marble")}));  // off the window's side
  REQUIRE(w.blocks().changesSince(from, changed));
  CHECK(updateBoxLight(b, w, changed, nullptr, nullptr));
  CHECK(b.cells.cells == cells);
  from = w.blocks().revision();
  changed.clear();
  w.setBlock(r.lo[0], 0, 5, Block(Part{materialId("marble")}));  // on its edge
  w.setBlock(r.lo[0] + 5, 0, 4, Block(Part{materialId("marble"), Shape::Slab}));
  w.eraseBlock(r.lo[0] + 9, 0, 6);
  REQUIRE(w.blocks().changesSince(from, changed));
  REQUIRE(updateBoxLight(b, w, changed, nullptr, nullptr));
  const BoxLightBuild whole = buildBoxLight(w, r, nullptr, nullptr);
  CHECK(b.masks.solid == whole.masks.solid);
  CHECK(b.cells.cells == whole.cells.cells);
  CHECK(b.bricks.of == whole.bricks.of);
  CHECK(b.bricks.count == whole.bricks.count);
  // Past the world's own side along z (not clipped): it grew, the whole build.
  w.setBlock(r.lo[0] + 5, 0, 11, Block(Part{materialId("marble")}));
  CHECK_FALSE(updateBoxLight(b, w, {{r.lo[0] + 5, 0, 11}}, nullptr, nullptr));
}

TEST_CASE("a world wider than the box light gets a window round the player, moved as the player nears a side") {
  const World w = strip(-100, 100, 0, 10);
  const std::array<int, 2> middle{0, 5}, east{60, 5};
  const BoxRegion r = boxLightRegion(w, kLightCells, &middle);
  CHECK(r.clipped);
  CHECK(r.size[0] == kBoxLightMaxBlocks);
  CHECK(r.lo[0] == -47);
  CHECK(r.spanLo[0] == -101);
  CHECK(r.spanHi[0] == 101);
  CHECK(r.size[2] == 13);  // z fits whole
  // Kept inside the world: centred on x 60 it stops at the east side.
  const BoxRegion e = boxLightRegion(w, kLightCells, &east);
  CHECK(e.lo[0] == 101 - kBoxLightMaxBlocks + 1);
  CHECK(boxRegionAt(r, east).lo == e.lo);
  // In the middle it stays; near a side the world goes on past, it moves to the player.
  CHECK_FALSE(boxRegionMove(r, 0, 5));
  CHECK_FALSE(boxRegionMove(r, 48 - kBoxLightEdge, 5));
  const auto moved = boxRegionMove(r, 48 - kBoxLightEdge + 1, 5);
  REQUIRE(moved);
  CHECK((*moved)[0] == 48 - kBoxLightEdge + 1);
  // Against the world's side it can't move further.
  CHECK_FALSE(boxRegionMove(e, 95, 5));
  // A world that fits never moves.
  const World small = strip(0, 20, 0, 20);
  const BoxRegion s = boxLightRegion(small, kLightCells, &middle);
  CHECK_FALSE(s.clipped);
  CHECK_FALSE(boxRegionMove(s, 0, 0));
}

TEST_CASE("a moved window's build, from a copy of its chunks, carries the cells both windows hold") {
  World w = strip(-100, 100, 0, 10);
  for (int x = -90; x <= 90; x += 7) w.setBlock(x, 1, 4, Block(Part{materialId("stone")}));
  const std::array<int, 2> a{0, 5}, b{30, 5};
  const BoxLightBuild from = buildBoxLight(w, boxLightRegion(w, kLightCells, &a));
  const BoxRegion next = boxRegionAt(from.region, b);
  // What the move builds from: the window's chunks and a block round (TerrainPass::moveWindow).
  World copy;
  const int size = w.blocks().shape().size;
  const int x0 = next.lo[0] - 1, x1 = next.lo[0] + next.size[0], z0 = next.lo[2] - 1, z1 = next.lo[2] + next.size[2];
  std::vector<std::optional<Block>> palette;
  w.blocks().forEachChunk([&](int cx, int cz, std::span<const uint16_t> cells, std::span<const Block> types) {
    if ((cx + 1) * size - 1 < x0 || cx * size > x1 || (cz + 1) * size - 1 < z0 || cz * size > z1) return;
    palette.assign(types.size(), std::nullopt);
    for (size_t i = 1; i < types.size(); ++i) palette[i] = types[i];
    copy.blocks().putChunk(cx, cz, cells, palette);
  });
  const BoxLightBuild to = buildBoxLight(copy, next);
  const BoxLightBuild whole = buildBoxLight(w, next);
  CHECK(to.cells.cells == whole.cells.cells);
  CHECK(to.masks.solid == whole.masks.solid);
  CHECK(to.bricks.of == whole.bricks.of);
  // Every run maps a cell to the same world cell, and every shared cell is in one.
  const BoxCarry carry = boxCarry(from.region, from.cells, from.bricks, to.region, to.cells, to.bricks);
  const auto global = [](const BoxRegion& r, uint32_t v) {
    const auto c = unpackCell(v);
    return std::array<int, 3>{c[0] + r.box0[0], c[1] + r.box0[1], c[2] + r.box0[2]};
  };
  bool same = true;
  uint32_t carried = 0;
  for (const auto& [i, j, n] : carry.runs) {
    for (uint32_t k = 0; k < n; ++k) same = same && global(from.region, from.cells.cells[i + k]) == global(to.region, to.cells.cells[j + k]);
    carried += n;
  }
  CHECK(same);
  std::set<std::array<int, 3>> old;
  for (uint32_t v : from.cells.cells) old.insert(global(from.region, v));
  uint32_t shared = 0;
  for (uint32_t v : to.cells.cells) shared += old.contains(global(to.region, v));
  CHECK(carried == shared);
  CHECK(carry.cells == shared);
  CHECK(shared > 0);
  CHECK(shared < to.cells.cells.size());
  // Bricks: of the same blocks.
  std::map<uint32_t, std::array<int, 3>> brickBlock;
  for (int z = 0; z < from.region.size[2]; ++z)
    for (int y = 0; y < from.region.size[1]; ++y)
      for (int x = 0; x < from.region.size[0]; ++x) {
        const uint32_t k = from.bricks.of[from.region.block(x, y, z)];
        if (k != kNoBrick) brickBlock[k] = {x + from.region.lo[0], y + from.region.lo[1], z + from.region.lo[2]};
      }
  bool bricksSame = !carry.bricks.empty();
  for (const auto& [i, j] : carry.bricks) {
    const auto& at = brickBlock[i];
    bricksSame = bricksSame && to.bricks.of[to.region.block(at[0] - to.region.lo[0], at[1] - to.region.lo[1], at[2] - to.region.lo[2])] == j;
  }
  CHECK(bricksSame);
  // The cells by z: each z's run holds that z only.
  const auto starts = boxZStarts(to.region, to.cells);
  REQUIRE(starts.size() == static_cast<size_t>(to.region.dims[2]) + 1);
  bool rows = starts.back() == to.cells.cells.size();
  for (int z = 0; z < to.region.dims[2]; ++z) {
    for (uint32_t i = starts[z]; i < starts[z + 1]; ++i) rows = rows && static_cast<int>(unpackCell(to.cells.cells[i])[2]) == z;
  }
  CHECK(rows);
}

TEST_CASE("a card's shadow box holds every cell it shades, however low the sun") {
  World w = strip(0, 24, 0, 24);
  w.setBlock(12, 1, 18, Block(Part{materialId("stone")}));  // a step for the shadow to fall from
  const BoxRegion r = boxLightRegion(w, kLightCells);
  const Vec3 feet{12 * kBlockMetres, 0.5 * kBlockMetres, 12 * kBlockMetres};
  const double feetRow = 31, frame = 32;
  // boxlight.slang cardShades with the whole frame opaque.
  const auto shades = [&](const Vec3& p, const Vec3& L) {
    const double flat = std::hypot(L.x, L.z);
    const Vec3 toward{L.x / flat, 0, L.z / flat}, right{toward.z, 0, -toward.x};
    const double size = frame / kSpritePixelsPerMetre;
    const double t = ((feet.x - p.x) * toward.x + (feet.z - p.z) * toward.z) / flat;
    if (t <= 0) return false;
    const double u = ((p.x - feet.x) * right.x + (p.z - feet.z) * right.z) / size + 0.5;
    const double v = (p.y + L.y * t - feet.y) / size + (frame - feetRow) / frame;
    return u >= 0 && u < 1 && v >= 0 && v < 1;
  };
  for (const double elevation : {80.0, 45.0, 20.0, 6.0, 2.0}) {
    for (const double heading : {0.0, 0.7, 2.0, 3.9}) {
      const double e = elevation * std::numbers::pi / 180;
      const Vec3 L{std::cos(e) * std::cos(heading), std::sin(e), std::cos(e) * std::sin(heading)};
      std::array<int, 3> lo{}, hi{};
      REQUIRE(cardShadowBox(r, feet, feetRow, frame, L, lo, hi));
      int outside = 0, inside = 0;
      for (int z = 0; z < r.dims[2]; ++z)
        for (int y = 0; y < r.dims[1]; ++y)
          for (int x = 0; x < r.dims[0]; ++x) {
            const double cell = r.cellMetres();
            const Vec3 p{(x + r.box0[0] + r.offset()) * cell, (y + r.box0[1] + r.offset()) * cell,
                         (z + r.box0[2] + r.offset()) * cell};
            if (!shades(p, L)) continue;
            const bool in = x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2];
            (in ? inside : outside)++;
          }
      CHECK_MESSAGE(outside == 0, "elevation ", elevation, " heading ", heading);
      CHECK(inside > 0);
      if (elevation >= 45) {  // a high sun's box is a small part of the region
        CHECK((hi[0] - lo[0] + 1) * (hi[2] - lo[2] + 1) * 10 < r.dims[0] * r.dims[2]);
      }
    }
  }
  // No sun, or straight overhead: no shadow.
  std::array<int, 3> lo{}, hi{};
  CHECK_FALSE(cardShadowBox(r, feet, feetRow, frame, Vec3{0.3, -0.5, 0.2}, lo, hi));
  CHECK_FALSE(cardShadowBox(r, feet, feetRow, frame, Vec3{0, 1, 0}, lo, hi));
}

TEST_CASE("a rig's shadow box holds every cell it shades, the sun overhead too") {
  const World w = strip(0, 24, 0, 24);
  const BoxRegion r = boxLightRegion(w, kLightCells);
  const Vec3 centre{12 * kBlockMetres, 1.7, 12 * kBlockMetres};
  const double radius = 1.1, cell = r.cellMetres();
  for (const double elevation : {90.0, 45.0, 10.0, 2.0}) {
    for (const double heading : {0.0, 2.0, 3.9}) {
      const double e = elevation * std::numbers::pi / 180;
      const Vec3 L{std::cos(e) * std::cos(heading), std::sin(e), std::cos(e) * std::sin(heading)};
      std::array<int, 3> lo{}, hi{};
      REQUIRE(rigShadowBox(r, centre, radius, L, lo, hi));
      int outside = 0, inside = 0;
      for (int z = 0; z < r.dims[2]; ++z)
        for (int y = 0; y < r.dims[1]; ++y)
          for (int x = 0; x < r.dims[0]; ++x) {
            const Vec3 p{(x + r.box0[0] + r.offset()) * cell, (y + r.box0[1] + r.offset()) * cell,
                         (z + r.box0[2] + r.offset()) * cell};
            const Vec3 to = centre - p;
            const double along = std::max(0.0, to.x * L.x + to.y * L.y + to.z * L.z);
            if ((to - L * along).length() > radius) continue;  // the sun's ray from it misses the sphere
            const bool in = x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2];
            (in ? inside : outside)++;
          }
      CHECK_MESSAGE(outside == 0, "elevation ", elevation, " heading ", heading);
      CHECK(inside > 0);
    }
  }
  std::array<int, 3> lo{}, hi{};
  CHECK_FALSE(rigShadowBox(r, centre, radius, Vec3{0.3, -0.5, 0.2}, lo, hi));
}

TEST_CASE("a lamp's shadow box holds every cell a caster shades from it") {
  const World w = strip(0, 24, 0, 24);
  const BoxRegion r = boxLightRegion(w, kLightCells);
  const Vec3 centre{12 * kBlockMetres, 1.0, 12 * kBlockMetres};
  const double radius = 1.1, cell = r.cellMetres(), reach = 12.0;
  // In the sphere (a torch in the hand), at its side, near, far, above, and nearly out of reach.
  for (const Vec3& off : {Vec3{0.4, 0.5, 0.3}, Vec3{1.12, 0, 0}, Vec3{-1.5, 0.6, 1.0}, Vec3{5, 1.5, -4}, Vec3{0.1, 3, 0}, Vec3{0, 1, 12.5}}) {
    const Vec3 light = centre + off;
    std::array<int, 3> lo{}, hi{};
    REQUIRE(lampShadowBox(r, centre, radius, light, reach, lo, hi));
    int outside = 0, inside = 0;
    for (int z = 0; z < r.dims[2]; ++z)
      for (int y = 0; y < r.dims[1]; ++y)
        for (int x = 0; x < r.dims[0]; ++x) {
          const Vec3 p{(x + r.box0[0] + r.offset()) * cell, (y + r.box0[1] + r.offset()) * cell, (z + r.box0[2] + r.offset()) * cell};
          const Vec3 d = light - p;
          const double len = d.length();
          if (len >= reach) continue;
          const Vec3 to = centre - p;
          const double t = std::clamp((to.x * d.x + to.y * d.y + to.z * d.z) / std::max(len * len, 1e-9), 0.0, 1.0);
          if ((to - d * t).length() > radius) continue;  // the way to the light misses the sphere
          const bool in = x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2];
          (in ? inside : outside)++;
        }
    CHECK_MESSAGE(outside == 0, "light off ", off.x, " ", off.y, " ", off.z);
    CHECK(inside > 0);
  }
  std::array<int, 3> lo{}, hi{};
  CHECK_FALSE(lampShadowBox(r, centre, radius, centre + Vec3{0, 0, 14}, reach, lo, hi));
}

TEST_CASE("lights placed in Grid cells share a tile, one a cell, apart from the tile's torch") {
  Lights lights;
  Light torch;
  torch.tile = {2, 0, 3};
  Light a = torch, b = torch;
  a.grid = std::array<int, 3>{6, 3, 9};
  b.grid = std::array<int, 3>{7, 3, 9};
  REQUIRE(lights.add(torch));
  REQUIRE(lights.put(a));
  REQUIRE(lights.put(b));
  CHECK(lights.all().size() == 3);
  a.colour = {0, 0, 1};
  REQUIRE(lights.put(a));  // in place of the one there
  CHECK(lights.all().size() == 3);
  CHECK(lights.in(*a.grid)->colour.x == 0);
  CHECK(lights.removeOn(torch.tile));  // the torch alone
  CHECK_FALSE(lights.removeOn(torch.tile));
  lights.clear();  // the tiles' lights
  CHECK(lights.all().size() == 2);
  const uint64_t was = lights.fixedRevision();
  CHECK(lights.removeIn(*b.grid));
  CHECK(lights.fixedRevision() != was);
  CHECK_FALSE(lights.removeIn(*b.grid));
  lights.clearGrid();
  CHECK(lights.empty());
}

TEST_CASE("shadow boxes on the same rows are one, those apart stay apart") {
  const CellBox a{{{0, 0, 0}, {4, 4, 4}}}, b{{{50, 1, 4}, {60, 2, 9}}}, c{{{2, 0, 20}, {3, 1, 22}}};
  const std::vector<CellBox> out = mergeByRows({c, b, a});
  REQUIRE(out.size() == 2);
  CHECK(out[0] == CellBox{{{0, 0, 0}, {60, 4, 9}}});
  CHECK(out[1] == c);
  CHECK(mergeByRows({}).empty());
}

TEST_CASE("leaves placed as blocks let light through as a tree's, smoke isn't there") {
  World w;
  w.setBlock(0, 0, 0, Block(Part{materialId(kLeavesMaterial)}));
  w.setBlock(1, 0, 0, Block(Part{materialId(kSmokeMaterial)}));
  w.setBlock(2, 0, 0, Block(Part{materialId("marble")}));
  const BoxRegion r = boxLightRegion(w, 3);
  const BoxMasks m = buildBoxMasks(r, w);
  const auto mid = [&](int bx) { return std::array<int, 3>{(bx - r.lo[0]) * 3 + 1, (0 - r.lo[1]) * 3 + 1, (0 - r.lo[2]) * 3 + 1}; };
  const auto kind = [&](int bx) { const auto c = mid(bx); return boxKind(r, m, c[0], c[1], c[2]); };
  CHECK(kind(0) == 3);  // a medium cell
  CHECK(kind(1) == 0);  // air
  CHECK(kind(2) == 1);  // solid
}
