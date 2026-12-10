// --- The field: its layout, voxels, march and edits (render/field.h) ---
#include <doctest/doctest.h>

#include <cmath>
#include <random>
#include <string>

#include "engine/render/field.h"
#include "engine/render/textures.h"
#include "engine/world/block.h"
#include "engine/world/materials.h"
#include "engine/world/world.h"
#include "engine/world/zone.h"
#include "golden.h"

using namespace bxbe;

namespace {

World loadLevel(const std::string& name) {
  World w;
  w.load(decodeZone(golden::bytes(golden::levels() / (name + ".bxz"))), name);
  return w;
}

// Whether a voxel's centre (local) is inside the boxes of its tile: the
// block's parts (boxes, 36ths), or a solid cube.
bool reference(const Field& f, const std::vector<Box36>& boxes, const std::vector<ModelBox>& cubes, int x, int y, int z) {
  const int F = f.layout.voxels;
  const int tx = f.region.lo[0] + x / F, ty = f.region.lo[1] + y / F, tz = f.region.lo[2] + z / F;
  // In 36ths of the tile from its low corner: (2i + 1) 36 / 2F.
  const double c36[3] = {(2 * (x % F) + 1) * 18.0 / F, (2 * (y % F) + 1) * 18.0 / F, (2 * (z % F) + 1) * 18.0 / F};
  for (const Box36& box : boxes) {
    if (c36[0] >= box[0] && c36[0] < box[1] && c36[1] >= box[2] && c36[1] < box[3] && c36[2] >= box[4] &&
        c36[2] < box[5]) {
      return true;
    }
  }
  // In world texels: tile t's low corner is art t - art / 2.
  const double art = kModelUnits;
  const double ct[3] = {art * (tx - 0.5) + c36[0] * art / 36, art * (ty - 0.5) + c36[1] * art / 36,
                        art * (tz - 0.5) + c36[2] * art / 36};
  for (const ModelBox& m : cubes) {
    if (m.medium > 0) continue;
    if (ct[0] >= m.min[0] && ct[0] < m.max[0] && ct[1] >= m.min[1] && ct[1] < m.max[1] && ct[2] >= m.min[2] &&
        ct[2] < m.max[2]) {
      return true;
    }
  }
  return false;
}

// The boxes of a block's opaque parts: what the field takes (glass lets light through).
std::vector<Box36> opaqueParts(const Block* b) {
  std::vector<Box36> out;
  if (!b) return out;
  for (const Part& p : b->view()) {
    if (isGlassMaterial(p.material) || isTranslucentMaterial(p.material)) continue;
    for (const Box36& box : partBoxes(p)) out.push_back(box);
  }
  return out;
}

}  // namespace

TEST_CASE("the field's bricks: whole voxels, at most 8 a side") {
  const auto l24 = fieldLayout(24);
  CHECK(l24.bricks == 3);
  CHECK(l24.brick == 8);
  CHECK(l24.words == 1);
  CHECK(fieldLayout(16).brick == 8);
  CHECK(fieldLayout(16).bricks == 2);
  CHECK(fieldLayout(12).brick == 6);
  CHECK(fieldLayout(12).bricks == 2);
  CHECK(fieldLayout(36).brick == 6);
  CHECK(fieldLayout(36).words == 7);  // 216 bricks a tile
  CHECK(fieldLayout(64).brick == 8);
  CHECK(fieldLayout(3).brick == 3);
}

TEST_CASE("the field's voxels are what the parts and cubes take") {
  World w = loadLevel("dev_level");
  // A few cubes: a chair's seat (thin, off the voxels), a post, a leaf cell (left out).
  std::vector<ModelBox> cubes;
  cubes.push_back({{24 * 4 - 7, 24 * 1 - 12 + 9, 24 * 4 - 5}, {24 * 4 + 6, 24 * 1 - 12 + 11, 24 * 4 + 7}, 0});
  cubes.push_back({{24 * 6 - 1, -12, 24 * 3 - 1}, {24 * 6 + 1, 60, 24 * 3 + 2}, 0});
  cubes.push_back({{24 * 5 - 4, 24, 24 * 5 - 4}, {24 * 5 + 4, 32, 24 * 5 + 4}, kLeafPass});
  const Field f = buildField(w, cubes);
  REQUIRE(f.layout.voxels == 24);
  CHECK(f.usedTiles() > 0);
  CHECK(f.storedBricks() > 0);
  CHECK(f.fullBricks() > 0);
  // Every voxel of the tiles that hold anything, and their neighbours'.
  const auto D = f.dims();
  const int F = f.layout.voxels;
  int checked = 0, wrong = 0;
  for (int tz = 0; tz < f.region.size[2]; ++tz) {
    for (int ty = 0; ty < f.region.size[1]; ++ty) {
      for (int tx = 0; tx < f.region.size[0]; ++tx) {
        const int gx = f.region.lo[0] + tx, gy = f.region.lo[1] + ty, gz = f.region.lo[2] + tz;
        const bool block = w.block(gx, gy, gz) != nullptr;
        const bool cube = (gx == 4 && gy == 1 && gz == 4) || (gx == 6 && gz == 3 && gy >= 0 && gy <= 2);
        if (!block && !cube) continue;
        const Block* b = w.block(gx, gy, gz);
        const std::vector<Box36> boxes = opaqueParts(b);
        // A whole block's every other voxel: they're all the same.
        const int every = !cube && b && b->count == 1 && b->first().shape == Shape::Full ? 5 : 1;
        for (int z = 0; z < F; z += every) {
          for (int y = 0; y < F; y += every) {
            for (int x = 0; x < F; x += every) {
              const int vx = tx * F + x, vy = ty * F + y, vz = tz * F + z;
              ++checked;
              if (f.solid(vx, vy, vz) != reference(f, boxes, cubes, vx, vy, vz)) ++wrong;
            }
          }
        }
      }
    }
  }
  CHECK(checked > 100000);
  CHECK(wrong == 0);
  // The leaf cell isn't solid but leafy, and dims a march through it: half a
  // metre straight down, kLeafPass a quarter metre.
  // Its centre, texels (120, 28, 120): tile (5, 1, 5), Grid cell (1, 2, 1), voxels 8-15, 16-23, 8-15.
  const int lx = (5 - f.region.lo[0]) * F + 12, lz = (5 - f.region.lo[2]) * F + 12;
  const int ly = (1 - f.region.lo[1]) * F + 20;
  CHECK(f.leafy(lx, ly, lz));
  CHECK_FALSE(f.solid(lx, ly, lz));
  const FieldHit down = marchField(f, {lx + 0.5, ly + 4.1, lz + 0.5}, {0, -1, 0}, 8.2);
  CHECK_FALSE(down.hit);
  CHECK(down.pass == doctest::Approx(kLeafPass * kLeafPass).epsilon(0.01));
  // Off the region is air.
  CHECK_FALSE(f.solid(-1, 0, 0));
  CHECK_FALSE(f.solid(D[0], 0, 0));
}

TEST_CASE("glass tints a march by the texel of the face it came in by, through its length, less its faces' loss") {
  World w;
  Part stone;
  stone.material = materialId("stone");
  Part glass;
  glass.material = materialId("stainedGlass");
  for (int x = -2; x <= 2; ++x) {
    for (int z = -2; z <= 2; ++z) w.setBlock(x, 0, z, Block(stone));
  }
  w.setBlock(0, 2, 0, Block(glass));
  // The glass's faces: their left half (art column) half red, their right half clear.
  TerrainArt art;
  art.layers = 2;
  art.rgba.assign(2u * kTextureTexels * kTextureTexels * 4, 255);
  for (int y = 0; y < kTextureTexels; ++y) {
    for (int x = 0; x < kTextureTexels; ++x) {
      uint8_t* t = &art.rgba[(static_cast<size_t>(kTextureTexels + y) * kTextureTexels + x) * 4];
      t[1] = t[2] = 64;  // sRGB: about 0.05 linear
      if (x >= kTextureTexels / 2) t[3] = 0;
    }
  }
  art.materials.resize(glass.material + 1);
  art.materials[glass.material] = {1, 1, 1, Look::Translucent};
  Field f = buildField(w, {}, nullptr, &art);
  REQUIRE(f.hasGlass);
  CHECK(f.glassImages() == 1);
  const int F = f.layout.voxels;
  const int bx = -f.region.lo[0] * F, bz = -f.region.lo[2] * F, top = (1 - f.region.lo[1]) * F;  // block 0's low voxel, the floor's top
  CHECK(f.glassy(bx + 2, top + F + 2, bz + 2));
  CHECK_FALSE(f.solid(bx + 2, top + F + 2, bz + 2));
  // Straight up from the floor: through the red half, the clear half, beside it.
  const auto up = [&](const Field& g, double x) { return marchField(g, {x, top + 0.5, bz + 12.5}, {0, 1, 0}, 1e6); };
  // Head on, the faces let (1 - 0.04)^2 through; the bottom face's column 2 is red.
  const double faces = 0.96 * 0.96, g = std::round(glassTexelTint(std::array<uint8_t, 4>{255, 64, 64, 255}.data()).y * 255) / 255;
  const FieldHit red = up(f, bx + 2.5);
  CHECK_FALSE(red.hit);
  CHECK(red.tint.x == doctest::Approx(faces));
  CHECK(red.tint.y == doctest::Approx(g * faces).epsilon(1e-3));
  CHECK(up(f, bx + 20.5).tint.x == doctest::Approx(faces));
  CHECK(up(f, bx + 20.5).tint.y == doctest::Approx(faces));
  CHECK(up(f, bx - 3.5).tint == Vec3{1, 1, 1});
  // Slanted in by the -x face (its texel (2, 2): art column 2, red): 1.118 blocks of it, the faces' loss at that angle.
  const double len = std::sqrt(1.25), cosI = 1 / len, fr = 0.04 + 0.96 * std::pow(1 - cosI, 5);
  const FieldHit side = marchField(f, {bx - 3.5, top + F + 2.5, bz + 2.5 - 2}, Vec3{1, 0, 0.5}.normalized(), 1e6);
  CHECK(side.tint.x == doctest::Approx((1 - fr) * (1 - fr)));
  CHECK(side.tint.y == doctest::Approx(std::pow(g, len) * (1 - fr) * (1 - fr)).epsilon(1e-3));
  // Without art, white but for the faces; the plain walk tints as the skipping march does.
  CHECK(up(buildField(w, {}), bx + 2.5).tint.y == doctest::Approx(faces));
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(0, 1);
  int same = 0, tinted = 0;
  for (int i = 0; i < 2000; ++i) {
    const Vec3 o{bx + (u(rng) * 3 - 1) * F, top + 0.5 + u(rng) * F, bz + (u(rng) * 3 - 1) * F};
    const Vec3 d = Vec3{u(rng) * 2 - 1, 0.2 + u(rng), u(rng) * 2 - 1}.normalized();
    const FieldHit a = marchField(f, o, d, 1e6), b = marchFieldPlain(f, o, d, 1e6);
    same += a.hit == b.hit && a.tint.distanceTo(b.tint) < 1e-6;
    tinted += a.tint.y < 0.5;
  }
  CHECK(same == 2000);
  CHECK(tinted > 20);
  // The glass taken away: the material's images kept, the march white.
  w.eraseBlock(0, 2, 0);
  const std::array<int, 3> tile{0, 2, 0};
  REQUIRE(updateField(f, w, {}, std::span(&tile, 1), &art));
  CHECK(f.glassImages() == 1);
  CHECK(up(f, bx + 2.5).tint == Vec3{1, 1, 1});
}

TEST_CASE("the field's march skips to the voxel a voxel-by-voxel walk reaches") {
  for (const std::string name : {"dev_level", "test_b"}) {
    CAPTURE(name);
    World w = loadLevel(name);
    const Field f = buildField(w, {});
    const auto D = f.dims();
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0, 1);
    int hits = 0, same = 0, rays = 0, fewer = 0;
    for (int i = 0; i < 3000; ++i) {
      // From above the field, or anywhere in it, any way.
      Vec3 o{u(rng) * D[0], i % 2 ? D[1] + 40.0 : u(rng) * D[1], u(rng) * D[2]};
      Vec3 d{u(rng) * 2 - 1, i % 2 ? -0.2 - u(rng) : u(rng) * 2 - 1, u(rng) * 2 - 1};
      d = d.normalized();
      const FieldHit a = marchField(f, o, d, 1e6);
      const FieldHit b = marchFieldPlain(f, o, d, 1e6);
      ++rays;
      if (a.hit == b.hit && std::abs(a.pass - b.pass) < 1e-9 &&
          (!a.hit || (a.voxel == b.voxel && a.axis == b.axis && std::abs(a.t - b.t) < 1e-6))) {
        ++same;
      }
      hits += a.hit;
      fewer += a.steps <= b.steps;
    }
    CHECK(same == rays);
    CHECK(hits > rays / 6);
    CHECK(fewer == rays);
  }
}

TEST_CASE("a march hits the ground where the blocks' tops are") {
  World w = loadLevel("dev_level");
  const Field f = buildField(w, {});
  const int F = f.layout.voxels;
  // Straight down onto every column's top block: the hit is its top face.
  int columns = 0, right = 0;
  for (int tz = 1; tz < f.region.size[2] - 1; ++tz) {
    for (int tx = 1; tx < f.region.size[0] - 1; ++tx) {
      const int gx = f.region.lo[0] + tx, gz = f.region.lo[2] + tz;
      int top = -1000;
      for (int y = f.region.lo[1] + f.region.size[1] - 1; y >= f.region.lo[1]; --y) {
        const Block* b = w.block(gx, y, gz);
        if (b && (isGlassMaterial(b->first().material) || isTranslucentMaterial(b->first().material))) {
          if (b->count == 1) continue;  // light passes: the ground's further down
          break;
        }
        if (b && b->count == 1 && b->first().shape == Shape::Full) {
          top = y;
          break;
        }
        if (b) break;  // a part: its top isn't the tile's
      }
      if (top == -1000) continue;
      ++columns;
      const Vec3 o{tx * F + F / 2.0 + 0.3, f.dims()[1] + 10.0, tz * F + F / 2.0 + 0.3};
      const FieldHit h = marchField(f, o, {0, -1, 0}, 1e6);
      const double topVoxel = (top - f.region.lo[1] + 1) * F;
      if (h.hit && h.axis == 1 && std::abs((o.y - h.t) - topVoxel) < 1e-6) ++right;
    }
  }
  CHECK(columns > 50);
  CHECK(right == columns);
}

TEST_CASE("an edit rebuilds its tiles as a whole build would") {
  World w = loadLevel("dev_level");
  std::vector<ModelBox> cubes{{{24 * 3 - 5, 12, 24 * 2 - 5}, {24 * 3 + 5, 40, 24 * 2 + 5}, 0}};
  Field f = buildField(w, cubes);
  const BoxRegion region = f.region;
  // Blocks taken away, put in (a slope, a slab on steps), and the cube moved.
  std::vector<std::array<int, 3>> changed;
  int erased = 0;
  w.blocks().forEachBlockIn(region.lo[0] + 2, region.lo[0] + 6, region.lo[2] + 2, region.lo[2] + 4,
                            [&](int x, int y, int z, const Block&) {
                              if (erased < 6) changed.push_back({x, y, z}), ++erased;
                            });
  for (const auto& c : changed) w.blocks().erase(c[0], c[1], c[2]);
  Part slope;
  slope.material = 1, slope.shape = Shape::Slope, slope.state = 1, slope.facing = Facing::N;
  const int row = region.lo[1] + 1;
  const std::array<int, 3> a{region.lo[0] + 3, row, region.lo[2] + 3}, b{region.lo[0] + 4, row, region.lo[2] + 3};
  w.blocks().set(a[0], a[1], a[2], Block(slope));
  Part steps;
  steps.material = 2, steps.shape = Shape::Steps, steps.facing = Facing::E;
  Part slab;
  slab.material = 3, slab.shape = Shape::Slab, slab.at = static_cast<uint8_t>(cellAt(0, 2, 0));
  const Part pair[] = {steps, slab};
  w.blocks().set(b[0], b[1], b[2], makeBlock(pair));
  changed.push_back(a);
  changed.push_back(b);
  std::vector<ModelBox> moved{{{24 * 3 - 5, 12, 24 * 2 + 1}, {24 * 3 + 5, 40, 24 * 2 + 11}, 0}};
  for (const auto& t : modelTilesChanged(cubes, moved)) changed.push_back(t);
  REQUIRE(updateField(f, w, moved, changed));
  const Field whole = buildField(w, moved, region);
  REQUIRE(f.dims() == whole.dims());
  // Every voxel of the tiles edited and those beside them.
  const int F = f.layout.voxels;
  int differ = 0, checked = 0;
  for (const auto& t : changed) {
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dx = -1; dx <= 1; ++dx) {
        const int lx = t[0] + dx - region.lo[0], ly = t[1] - region.lo[1], lz = t[2] + dz - region.lo[2];
        if (lx < 0 || lz < 0 || lx >= region.size[0] || lz >= region.size[2] || ly < 0 || ly >= region.size[1]) continue;
        for (int z = lz * F; z < (lz + 1) * F; ++z) {
          for (int y = ly * F; y < (ly + 1) * F; ++y) {
            for (int x = lx * F; x < (lx + 1) * F; ++x) differ += f.solid(x, y, z) != whole.solid(x, y, z), ++checked;
          }
        }
      }
    }
  }
  CHECK(checked > 0);
  CHECK(differ == 0);
  CHECK(f.storedBricks() == whole.storedBricks());
  CHECK(f.fullBricks() == whole.fullBricks());
  // Off the rim: the region would grow.
  const std::array<int, 3> past{region.lo[0] + region.size[0] + 3, 0, region.lo[2]};
  CHECK_FALSE(updateField(f, w, moved, std::span(&past, 1)));
}

TEST_CASE("a window over a wide world") {
  World w = loadLevel("test_b");
  const Field f = buildField(w, {});
  CHECK(f.region.clipped);
  CHECK(f.region.size[0] == kBoxLightMaxBlocks);
  // Moved: built round the new centre.
  const std::array<int, 2> east{f.region.spanHi[0] - 10, (f.region.spanLo[2] + f.region.spanHi[2]) / 2};
  const Field g = buildField(w, {}, &east);
  CHECK(g.region.lo[0] > f.region.lo[0]);
  CHECK(g.usedTiles() > 0);
  MESSAGE(fieldSummary(f));
}

TEST_CASE("the distance band: each voxel's distance to the nearest solid one, to the band's reach") {
  World w = loadLevel("dev_level");
  const Field f = buildField(w, {});
  CHECK(f.bandBricks() > 0);
  auto brute = [&](int x, int y, int z) {
    if (f.solid(x, y, z)) return 0;
    int best = 1 << 20;
    for (int dz = -kFieldBand; dz <= kFieldBand; ++dz) {
      for (int dy = -kFieldBand; dy <= kFieldBand; ++dy) {
        for (int dx = -kFieldBand; dx <= kFieldBand; ++dx) {
          const int d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < best && f.solid(x + dx, y + dy, z + dz)) best = d2;
        }
      }
    }
    return std::min(kFieldBand, static_cast<int>(std::lround(std::sqrt(static_cast<double>(best)))));
  };
  // Voxels just over the ground and round the blocks on it.
  std::mt19937 rng(3);
  const auto D = f.dims();
  int checked = 0, wrong = 0;
  for (int i = 0; i < 4000 && checked < 300; ++i) {
    const int x = static_cast<int>(rng() % D[0]), z = static_cast<int>(rng() % D[2]);
    const int y = (1 - f.region.lo[1]) * f.layout.voxels + static_cast<int>(rng() % 30) - 6;
    if (y < 0 || y >= D[1]) continue;
    ++checked;
    wrong += f.distance(x, y, z) != brute(x, y, z);
  }
  CHECK(checked >= 300);
  CHECK(wrong == 0);
}

TEST_CASE("the cone: open sky lit whole, beside a wall a penumbra, behind it shut") {
  World w;
  Part stone;
  stone.material = 1;
  for (int x = -6; x <= 6; ++x) {
    for (int z = -6; z <= 6; ++z) w.blocks().set(x, 0, z, Block(stone));
  }
  for (int y = 1; y <= 4; ++y) {
    for (int z = -6; z <= 6; ++z) w.blocks().set(0, y, z, Block(stone));  // a wall along z at x = 0
  }
  const Field f = buildField(w, {});
  const int F = f.layout.voxels;
  const double R = std::tan(0.06);
  // From the ground's top at tile x, toward the sun up and over the wall (-x).
  auto sunAt = [&](double tileX) {
    const Vec3 o{(tileX - f.region.lo[0] + 0.5) * F, (1 - f.region.lo[1]) * F + 0.5, (0 - f.region.lo[2] + 0.5) * F};
    const Vec3 d = Vec3{-1, 1, 0}.normalized();
    const FieldHit h = marchField(f, o, d, 1e6, 4096, R);
    return h.hit ? 0.0 : h.vis;
  };
  CHECK(sunAt(-4) == doctest::Approx(1.0));  // the wall's on the far side
  CHECK(sunAt(2) == 0.0);                    // under the wall's shadow
  // Its edge: the wall is 4 tiles high, so the shadow ends near tile 5; across it, lit grows.
  double last = -1;
  int between = 0;
  for (double x = 3.0; x <= 6.0; x += 0.125) {
    const double v = sunAt(x);
    CHECK(v >= last - 1e-9);
    between += v > 0.02 && v < 0.98;
    last = v;
  }
  CHECK(between >= 2);
}


TEST_CASE("leaves placed as blocks are leafy, smoke is air") {
  World w;
  const MaterialId leaves = materialId(kLeavesMaterial), smoke = materialId(kSmokeMaterial), marble = materialId("marble");
  w.setBlock(0, 0, 0, Block(Part{marble}));
  w.setBlock(0, 1, 0, Block(Part{leaves, Shape::Cube, 0, Facing::None, static_cast<uint8_t>(cellAt(1, 1, 1))}));
  w.setBlock(1, 1, 0, Block(Part{smoke}));
  const Field f = buildField(w, {});
  const int F = f.layout.voxels, c = F / 2;
  const auto at = [&](int t, int a) { return (t - f.region.lo[a]) * F; };
  CHECK(f.leafy(at(0, 0) + c, at(1, 1) + c, at(0, 2) + c));
  CHECK_FALSE(f.solid(at(0, 0) + c, at(1, 1) + c, at(0, 2) + c));
  CHECK_FALSE(f.leafy(at(0, 0) + 1, at(1, 1) + 1, at(0, 2) + 1));  // the tile's corner cell: air
  CHECK_FALSE(f.solid(at(1, 0) + c, at(1, 1) + c, at(0, 2) + c));  // the smoke
  CHECK(f.solid(at(0, 0) + c, at(0, 1) + c, at(0, 2) + c));
}

TEST_CASE("a field's tiles name each Grid cell's material and its art layers (reflections)") {
  World w;
  Part stone;
  stone.material = materialId("stone"), stone.shape = Shape::Slab, stone.at = static_cast<uint8_t>(cellAt(0, 0, 0));
  Part marble = stone;
  marble.material = materialId("marble"), marble.at = static_cast<uint8_t>(cellAt(0, kGrid - 1, 0));
  const Part pair[] = {stone, marble};
  w.setBlock(0, 0, 0, makeBlock(pair));
  w.setBlock(2, 0, 0, Block(Part{materialId("stone")}));
  TerrainArt art;
  art.layers = 4;
  art.rgba.assign(4u * kTextureTexels * kTextureTexels * 4, 255);
  art.materials.resize(std::max(stone.material, marble.material) + 1);
  art.materials[stone.material] = {1, 2, 3, Look::Opaque};
  art.materials[marble.material] = {3, 1, 2, Look::Opaque};
  Field f = buildField(w, {}, nullptr, &art);
  const auto entry = [&](int x, int y, int z) {
    return &f.tiles[static_cast<size_t>(f.region.block(x - f.region.lo[0], y - f.region.lo[1], z - f.region.lo[2])) * f.layout.stride()];
  };
  const uint32_t stoneSlot = f.albedoSlot(stone.material, &art), marbleSlot = f.albedoSlot(marble.material, &art);
  REQUIRE(stoneSlot != 0);
  REQUIRE(marbleSlot != 0);
  // A record: six albedos, then the faces' layers (+x -x, +y -y, +z -z), a u16 each.
  CHECK(f.albedos[stoneSlot - 1 + 6] == (1u | (1u << 16)));
  CHECK(f.albedos[stoneSlot - 1 + 7] == (2u | (3u << 16)));
  CHECK(f.albedos[marbleSlot - 1 + 7] == (1u | (2u << 16)));
  // One material, no cubes: no map (the block's slot stands for every cell).
  CHECK(entry(2, 0, 0)[f.layout.cellsAt()] == 0);
  CHECK(entry(2, 0, 0)[f.layout.albedoAt()] == stoneSlot);
  // Two: a map, each cell its part's material's slot, the air between none.
  const uint32_t map = entry(0, 0, 0)[f.layout.cellsAt()];
  REQUIRE(map != 0);
  const auto cell = [&](int c) { return (f.albedos[map - 1 + static_cast<uint32_t>(c) / 2] >> (16 * (c & 1))) & 0xFFFFu; };
  CHECK(cell(cellAt(0, 0, 0)) == stoneSlot);
  CHECK(cell(cellAt(kGrid - 1, 0, kGrid - 1)) == stoneSlot);
  CHECK(cell(cellAt(0, kGrid - 1, 0)) == marbleSlot);
  if (kGrid > 2) CHECK(cell(cellAt(0, 1, 0)) == 0);
}
