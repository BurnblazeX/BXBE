// --- The whiteworld's geometry: buried faces, the terrain mesh, the camera ---
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <format>

#include "engine/render/camera.h"
#include "engine/render/sky.h"
#include "engine/render/terrain_mesh.h"
#include "engine/render/textures.h"
#include "engine/world/faces.h"
#include "golden.h"

using namespace bxbe;

namespace {

// Every face, opaque and cut out (without art, all are cut out), in indices.
TerrainMesh meshAll(const World& w) {
  TerrainMesh m = meshWorld(w);
  m.indices.insert(m.indices.end(), m.cutIndices.begin(), m.cutIndices.end());
  m.cutIndices.clear();
  return m;
}

Block blockOf(const char* json) { return *blockFromRows(*parseJson(json)); }

World loadRaw(const std::string& name) {
  World w;
  w.load(unpackZone(golden::bytes(golden::dir() / (name + ".raw"))), name);
  return w;
}

// Every triangle faces along its vertices' normal (wound counter-clockwise from outside).
bool woundOutward(const TerrainMesh& m) {
  for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
    const float* a = m.vertices[m.indices[i]].pos;
    const float* b = m.vertices[m.indices[i + 1]].pos;
    const float* c = m.vertices[m.indices[i + 2]].pos;
    const float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const float cr[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    const auto n = vertexNormal(m.vertices[m.indices[i]].packed);
    const float area = std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    if (area > 1e-9f && cr[0] * n[0] + cr[1] * n[1] + cr[2] * n[2] <= 0) return false;
  }
  return true;
}

}  // namespace

TEST_CASE("buried faces are as WebBXB buries them") {
  const JsonValue g = golden::json("faces.json");
  for (const std::string name : {"test_area", "dev_level"}) {
    CAPTURE(name);
    const World w = loadRaw(name);
    const auto& rows = g.get(name)->asArray();
    std::unordered_map<int64_t, std::vector<Box36>> cache;
    const BoxesAt at = [&](int x, int y, int z) -> const std::vector<Box36>& {
      const int64_t k = (int64_t{x} << 40) ^ (int64_t{y} << 20) ^ (z & 0xFFFFF);
      auto it = cache.find(k);
      if (it == cache.end()) it = cache.emplace(k, opaqueBoxes(w.block(x, y, z))).first;
      return it->second;
    };
    size_t i = 0;
    bool ok = true;
    w.blocks().forEachBlock([&](int x, int y, int z, const Block& b) {
      for (const Part& p : b.view()) {
        for (const Box36& box : drawnBoxes(p)) {
          if (i >= rows.size()) {
            ok = false;
            return;
          }
          const auto& r = rows[i++].asArray();
          const bool same = r[0].asNumber() == x && r[1].asNumber() == y && r[2].asNumber() == z &&
                            exposedFaceMask(x, y, z, box, isSlope(p), at) == static_cast<int>(r[3].asNumber());
          if (!same) {
            const std::string label = std::format("{} {} {}", x, y, z);
            CAPTURE(label);
            CHECK(same);
            ok = false;
          }
        }
      }
    });
    CHECK(ok);
    CHECK(i == rows.size());
  }
}

TEST_CASE("covering rectangles") {
  const Rect36 face{0, 36, 0, 36};
  const Rect36 halves[] = {{0, 18, 0, 36}, {18, 36, 0, 36}};
  CHECK(rectCovered(face, halves));
  const Rect36 most[] = {{0, 18, 0, 36}, {18, 36, 0, 30}};
  CHECK_FALSE(rectCovered(face, most));
  CHECK_FALSE(rectCovered(face, {}));
}

TEST_CASE("a lone block is six outward faces; neighbours bury theirs") {
  World w;
  w.setBlock(0, 0, 0, blockOf(R"([["marble"]])"));
  TerrainMesh m = meshAll(w);
  CHECK(m.vertices.size() == 24);
  CHECK(m.indices.size() == 36);
  CHECK(woundOutward(m));
  // It sits on its cell: 1.5 m across, centred on the block's coordinate.
  float lo = 1e9f, hi = -1e9f;
  for (const auto& v : m.vertices) {
    lo = std::min(lo, v.pos[0]);
    hi = std::max(hi, v.pos[0]);
  }
  CHECK(lo == doctest::Approx(-0.75));
  CHECK(hi == doctest::Approx(0.75));

  w.setBlock(1, 0, 0, blockOf(R"([["marble"]])"));
  m = meshAll(w);
  CHECK(m.indices.size() == 10 * 6);  // the two faces between are buried
  // Two slabs stacked into one tile with a glass one: the glass hides nothing.
  World s;
  s.setBlock(0, 0, 0, blockOf(R"([["marble","slab"],["glass","slab",null,null,3]])"));
  m = meshAll(s);
  // The opaque slab's top under the glass is drawn (glass hides nothing); the
  // glass slab's underside, on the opaque one, is buried.
  CHECK(m.indices.size() == 11 * 6);
  CHECK(woundOutward(m));
}

TEST_CASE("a glass's faces draw blended; those with solid texels draw again as cut-outs, flagged") {
  World w;
  w.setBlock(0, 0, 0, blockOf(R"([["testFramedGlass"]])"));
  const MaterialId m = materialId("testFramedGlass");
  TerrainArt art;
  art.layers = 3;
  const size_t K = static_cast<size_t>(kTextureTexels);
  art.rgba.assign(3 * K * K * 4, 64);  // layers 1 (sides) and 2 (top, bottom): glass at alpha 64
  art.rgba[(K * K + 5) * 4 + 3] = 255;  // one solid texel on the sides
  art.materials.resize(m + 1u);
  art.materials[m] = {1, 2, 2, Look::Translucent};
  CHECK(art.hasSolidTexels(1));
  CHECK_FALSE(art.hasSolidTexels(2));
  const TerrainMesh mesh = meshWorld(w, &art);
  CHECK(mesh.indices.empty());
  CHECK(mesh.cutIndices.empty());
  CHECK(mesh.blendIndices.size() == 6 * 6);
  CHECK(mesh.glassCutIndices.size() == 4 * 6);  // the four sides
  for (const uint32_t i : mesh.glassCutIndices) CHECK((mesh.vertices[i].look & kGlassLook) != 0);
  for (const uint32_t i : mesh.blendIndices) CHECK((mesh.vertices[i].look & kGlassLook) != 0);
}

TEST_CASE("packed parts' faces in one plane merge") {
  // 27 cubes in a tile draw as the block does: six faces.
  World w;
  std::string rows = "[";
  for (int i = 0; i < 27; ++i) rows += std::format("{}[\"marble\",\"cube\",null,null,{}]", i ? "," : "", i);
  w.setBlock(0, 0, 0, blockOf((rows + "]").c_str()));
  REQUIRE(w.rawBlock(0, 0, 0)->count == 27);
  TerrainMesh m = meshAll(w);
  CHECK(m.indices.size() == 36);
  CHECK(woundOutward(m));
  // An L of three cubes on the floor: its top is two rectangles, not three.
  World l;
  l.setBlock(0, 0, 0, blockOf(R"([["marble","cube",null,null,0],["marble","cube",null,null,1],["marble","cube",null,null,9]])"));
  m = meshAll(l);
  size_t tops = 0;
  for (size_t i = 0; i < m.indices.size(); i += 3) tops += vertexNormal(m.vertices[m.indices[i]].packed)[1] > 0.5f;
  CHECK(tops == 2 * 2);
  CHECK(woundOutward(m));
}

TEST_CASE("a slope is drawn as its plane, leaning back from uphill") {
  for (const char* facing : {"N", "E", "S", "W"}) {
    CAPTURE(facing);
    World w;
    w.setBlock(0, 0, 0, *blockFromRows(JsonValue::array({JsonValue::array({"grass", "slope", facing, "high"})})));
    const TerrainMesh m = meshAll(w);
    CHECK(m.indices.size() == 8 * 3);  // the plane, the uphill side, two side triangles, the floor
    CHECK(woundOutward(m));
    const auto step = std::string(facing) == "N" ? std::array<int, 2>{0, -1}
                      : std::string(facing) == "S" ? std::array<int, 2>{0, 1}
                      : std::string(facing) == "W" ? std::array<int, 2>{-1, 0}
                                                    : std::array<int, 2>{1, 0};
    bool sawPlane = false;
    for (const auto& v : m.vertices) {
      const auto n = vertexNormal(v.packed);
      if (n[1] > 0.1f && n[1] < 0.9f) {
        sawPlane = true;
        CHECK(n[0] * step[0] + n[2] * step[1] < 0);  // its normal leans away from uphill
      }
    }
    CHECK(sawPlane);
  }
}

TEST_CASE("voxel AO on the Grid: a wall darkens the Grid corners beside it") {
  World w;
  for (int x = 0; x < 3; ++x) {
    for (int z = 0; z < 3; ++z) w.setBlock(x, 0, z, blockOf(R"([["grass"]])"));
  }
  w.setBlock(1, 1, 0, blockOf(R"([["marble"]])"));  // north of the middle, one up
  // The middle's top, a lattice of 4 x 4 Grid corners (i along x, j along z):
  // the -z edge sees the wall, its ends half as much; the rest is open.
  auto ao = faceGridAO(w, 1, 0, 1, {0, 1, 0}, kTile36);
  const int edge[4] = {2, 1, 1, 2};
  for (int i = 0; i <= kGrid; ++i) {
    CAPTURE(i);
    CHECK(aoCorner(ao, i, 0) == edge[i]);
    for (int j = 1; j <= kGrid; ++j) CHECK(aoCorner(ao, i, j) == 3);
  }
  // Into a corner of two walls: shut there.
  w.setBlock(0, 1, 1, blockOf(R"([["marble"]])"));
  CHECK(aoCorner(faceGridAO(w, 1, 0, 1, {0, 1, 0}, kTile36), 0, 0) == 0);
  // A slab's top reads the cells just over it, in its own tile: a slab
  // beside it, a third up, is a wall there; the tile over is empty.
  World s;
  s.setBlock(0, 0, 0, blockOf(R"([["grass", "slab"]])"));
  s.setBlock(1, 0, 0, blockOf(R"([["marble", "slab", null, null, 3]])"));  // one Grid cell up
  ao = faceGridAO(s, 0, 0, 0, {0, 1, 0}, kTile36 / kGrid);
  for (int j = 0; j <= kGrid; ++j) CHECK(aoCorner(ao, kGrid, j) < 3);  // the +x edge
  CHECK(aoCorner(ao, 0, 1) == 3);
  // Steps fill a cell a step, a slope the cells under its plane: the AO
  // reads those, not their whole span (block.h partCells is the span).
  Part steps;
  steps.shape = Shape::Steps;
  CHECK(partSolidCells(steps).count() == 6 * 3);  // three steps: 1 + 2 + 3 cells high, 3 deep
  CHECK(partCells(steps).count() == 27);
  Part low;
  low.shape = Shape::Slope;
  CHECK(partSolidCells(low).count() < 9);  // under a one-cell rise: less than the bottom layer
  // The mesh carries the lattice: the middle top's vertices, all the same.
  const TerrainMesh m = meshAll(w);
  bool found = false;
  for (const auto& v : m.vertices) {
    // Its own tile's: pos = (tile - 0.5 + a) x 1.5 along x, b along z.
    const auto tileOf = [](float p, float t) { return std::lround(p / kBlockMetres + 0.5 - t); };
    if (v.pos[1] == 0.75f && tileOf(v.pos[0], v.ab[0]) == 1 && tileOf(v.pos[2], v.ab[1]) == 1 &&
        vertexNormal(v.packed)[1] > 0.9f) {
      found = true;
      const FaceAO got{v.ao[0], v.ao[1], v.ao[2], v.ao[3]};
      CHECK(got == faceGridAO(w, 1, 0, 1, {0, 1, 0}, kTile36));
    }
  }
  CHECK(found);
}

TEST_CASE("WebBXB's zones mesh whole") {
  for (const std::string name : {"dev_level", "test_b", "test_area"}) {
    CAPTURE(name);
    const World w = loadRaw(name);
    const TerrainMesh m = meshAll(w);
    CHECK(m.indices.size() > 1000);
    CHECK(m.indices.size() % 3 == 0);
    bool inRange = true;
    for (uint32_t i : m.indices) inRange = inRange && i < m.vertices.size();
    CHECK(inRange);
    CHECK(woundOutward(m));
    MESSAGE(name << ": " << m.indices.size() / 3 << " triangles, " << m.vertices.size() << " vertices");
  }
}

TEST_CASE("a face's look carries its rectangle on its block, for BXSS") {
  for (const std::string name : {"dev_level", "test_b"}) {
    CAPTURE(name);
    const TerrainMesh m = meshAll(loadRaw(name));
    size_t boxed = 0, slopes = 0, sides = 0, wrong = 0;
    for (const auto* list : {&m.indices, &m.cutIndices, &m.blendIndices}) {
      for (size_t i = 0; i + 2 < list->size(); i += 3) {
        const uint32_t look = m.vertices[(*list)[i]].look;
        const auto n = vertexNormal(m.vertices[(*list)[i]].packed);
        const bool axis = std::max({std::abs(n[0]), std::abs(n[1]), std::abs(n[2])}) > 0.99f;
        if (!(look & kBoxedLook)) {
          ++wrong;
          continue;
        }
        const uint32_t shape = look & kLookSlope;
        if (shape == kLookSlope) {  // a slope's plane: its normal from its rise and the way up it
          ++slopes;
          static constexpr float kWays[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
          const float* way = kWays[(look >> 20) & 3u];
          const float k = static_cast<float>((look >> 17) & 7u) / static_cast<float>(kGrid), len = std::sqrt(k * k + 1);
          if (std::abs(n[0] + k * way[0] / len) > 0.01f || std::abs(n[1] - 1 / len) > 0.01f || std::abs(n[2] + k * way[1] / len) > 0.01f) ++wrong;
          continue;
        }
        if (shape) {  // a slope's side: every corner on or under its line, rising or falling along the level axis
          ++sides;
          const bool xFace = std::abs(n[0]) > 0.99f;
          for (size_t j = i; j < i + 3; ++j) {
            const auto& v = m.vertices[(*list)[j]];
            const auto cell = [&](int shift) { return static_cast<float>((look >> shift) & 7u) / static_cast<float>(kGrid); };
            const float level = v.ab[xFace ? 1 : 0], high = v.ab[xFace ? 0 : 1], from = cell(xFace ? 17 : 23), to = cell(xFace ? 20 : 26);
            if (high > from + (to - from) * (shape == kLookTriUp ? level : 1 - level) + 1e-4f) ++wrong;
          }
          continue;
        }
        ++boxed;
        // Two triangles of a rectangle: each spans the whole of it.
        float lo[2] = {2, 2}, hi[2] = {-1, -1};
        for (size_t k = i; k < i + 3; ++k) {
          const auto& v = m.vertices[(*list)[k]];
          for (int a = 0; a < 2; ++a) lo[a] = std::min(lo[a], v.ab[a]), hi[a] = std::max(hi[a], v.ab[a]);
        }
        const auto cell = [&](int shift) { return static_cast<float>((look >> shift) & 7u) / static_cast<float>(kGrid); };
        const bool same = std::abs(cell(17) - lo[0]) < 1e-4f && std::abs(cell(20) - hi[0]) < 1e-4f &&
                          std::abs(cell(23) - lo[1]) < 1e-4f && std::abs(cell(26) - hi[1]) < 1e-4f;
        if (!axis || !same) ++wrong;
      }
    }
    CHECK(wrong == 0);
    CHECK(boxed > 10 * (slopes + sides));
    MESSAGE(name << ": " << boxed << " triangles of rectangles, " << slopes << " of slopes, " << sides << " their sides");
  }
}

TEST_CASE("the camera orbits its pivot, and Q/E turn it a quarter") {
  CameraRig rig;
  rig.pivot = {10, 1, 5};
  rig.settle();
  const Vec3 eye = rig.eye();
  CHECK(eye.distanceTo(rig.pivot) == doctest::Approx(kExploreFraming.distance));
  CHECK(eye.y > rig.pivot.y);
  CHECK(eye.z > rig.pivot.z);  // heading 0 looks north, from the south
  // The pivot is in the middle of the picture, in front.
  const auto c = rig.viewProjection(16.0 / 9).apply(rig.pivot.x, rig.pivot.y, rig.pivot.z);
  CHECK(c[0] / c[3] == doctest::Approx(0).epsilon(1e-5).scale(1));
  CHECK(c[1] / c[3] == doctest::Approx(0).epsilon(1e-5).scale(1));
  CHECK(c[2] / c[3] > 0);
  CHECK(c[2] / c[3] < 1);
  // Above the pivot is up on screen: clip y down, so negative.
  const auto up = rig.viewProjection(16.0 / 9).apply(rig.pivot.x, rig.pivot.y + 1, rig.pivot.z);
  CHECK(up[1] / up[3] < 0);
  // Nearer is deeper (reversed Z).
  const auto near = rig.viewProjection(16.0 / 9).apply((eye.x + rig.pivot.x) / 2, (eye.y + rig.pivot.y) / 2,
                                                       (eye.z + rig.pivot.z) / 2);
  CHECK(near[2] / near[3] > c[2] / c[3]);

  rig.turn(1);
  for (int i = 0; i < 300; ++i) rig.update(1.0 / 60, {});
  CHECK(rig.heading == doctest::Approx(std::numbers::pi / 2).epsilon(1e-4));
  // Free cam: W flies the pivot away from the camera, whatever the turn.
  const Vec3 before = rig.pivot, eyeBefore = rig.eye();
  CameraKeys w;
  w.w = true;
  rig.update(0.5, w);
  const Vec3 moved = rig.pivot - before, away = (before - eyeBefore);
  CHECK(moved.x * away.x + moved.z * away.z > 0);
  CHECK(moved.length() == doctest::Approx(kFreeCamSpeed * 0.5));
  // Following: the pivot eases toward the focus, a tenth of the way a 60 Hz
  // frame, the same over time at 240 Hz.
  const Vec3 start = rig.pivot, focus = start + Vec3{3, 0, 0};
  CameraRig fast = rig;
  rig.update(1.0 / 60, {}, &focus);
  CHECK(rig.pivot.x - start.x == doctest::Approx(0.3));
  for (int i = 0; i < 4; ++i) fast.update(1.0 / 240, {}, &focus);
  CHECK(fast.pivot.x == doctest::Approx(rig.pivot.x));
  for (int i = 0; i < 600; ++i) rig.update(1.0 / 60, {}, &focus);
  CHECK(rig.pivot.x == doctest::Approx(focus.x));
}

TEST_CASE("the explore camera zooms along an arc to close behind the player, looking past them") {
  CameraRig rig;
  rig.pivot = {10, 1, 5};
  rig.zoom = 1;
  rig.settle();
  CHECK(rig.fov == doctest::Approx(rig.close.fovDegrees));
  CHECK(rig.pitch * 180 / std::numbers::pi == doctest::Approx(rig.close.pitchDegrees));
  // It looks at a point ahead (north, heading 0) and above the player, from close.
  const Vec3 aim = rig.aim();
  CHECK(aim.z == doctest::Approx(rig.pivot.z - rig.close.ahead));
  CHECK(aim.y == doctest::Approx(rig.pivot.y + rig.close.up));
  CHECK(rig.eye().distanceTo(aim) == doctest::Approx(rig.close.distance));
  // The player's feet low in the picture (clip y down), in it.
  const auto c = rig.viewProjection(16.0 / 9).apply(rig.pivot.x, rig.pivot.y, rig.pivot.z);
  CHECK(c[1] / c[3] > 0.4);
  CHECK(c[1] / c[3] < 0.9);
  // Half way: the distance between the two ends geometrically, the angles between.
  rig.zoom = 0.5;
  rig.settle();
  CHECK(rig.distance == doctest::Approx(std::sqrt(kExploreFraming.distance * rig.close.distance)));
  CHECK(rig.pitch < kExploreFraming.pitch);
  CHECK(rig.pitch > rig.close.pitchDegrees * std::numbers::pi / 180);
  // A pinch: the fingers' span doubling halves the distance; held at the ends.
  rig.zoom = 0;
  rig.pinch(2);
  rig.settle();
  CHECK(rig.distance == doctest::Approx(kExploreFraming.distance / 2));
  rig.pinch(100);
  CHECK(rig.zoom == 1);
  rig.pinch(0.001);
  CHECK(rig.zoom == 0);
  // Zoomed in, it follows the player quicker: the lag the same share of the picture.
  {
    CameraRig wide = rig, near = rig;
    wide.zoom = 0, near.zoom = 1;
    wide.settle(), near.settle();
    const Vec3 focus = rig.pivot + Vec3{1, 0, 0};
    wide.update(1.0 / 60, {}, &focus);
    near.update(1.0 / 60, {}, &focus);
    CHECK(wide.pivot.x - rig.pivot.x == doctest::Approx(0.1));
    CHECK(near.pivot.x - rig.pivot.x == doctest::Approx(1 - std::pow(0.9, kExploreFraming.distance / near.close.distance)));
  }
  // Battle ignores it.
  rig.mode = CameraMode::Battle;
  rig.settle();
  CHECK(rig.distance == doctest::Approx(kBattleFraming.distance));
  CHECK(rig.aim().distanceTo(rig.pivot) == doctest::Approx(0));
}

TEST_CASE("the sun rises in the east and is gone at night") {
  const Vec3 dawn = sunForHour(6), noon = sunForHour(12), dusk = sunForHour(18);
  CHECK(dawn.x == doctest::Approx(1));
  CHECK(noon.y > 0.8);
  CHECK(dusk.x == doctest::Approx(-1));
  CHECK(sunAboveHorizon(sunForHour(0)) == 0);
  CHECK(sunAboveHorizon(noon) == 1);
}

TEST_CASE("the camera's ray through the picture's middle meets the pivot") {
  CameraRig rig;
  rig.pivot = {3, 1, -2};
  rig.turn(1);
  rig.settle();
  const Vec3 mid = rig.rayThrough(0, 0, 16.0 / 9);
  const Vec3 to = (rig.aim() - rig.eye()).normalized();
  CHECK(mid.x == doctest::Approx(to.x));
  CHECK(mid.y == doctest::Approx(to.y));
  CHECK(mid.z == doctest::Approx(to.z));
  // The top of the picture looks further off (higher), its right to the camera's right.
  const Vec3 top = rig.rayThrough(0, 1, 16.0 / 9);
  CHECK(top.y > mid.y);
  const Mat4 vp = rig.viewProjection(16.0 / 9);
  const Vec3 p = rig.eye() + rig.rayThrough(0.5, -0.25, 16.0 / 9) * 10;
  const double cx = vp.m[0][0] * p.x + vp.m[0][1] * p.y + vp.m[0][2] * p.z + vp.m[0][3];
  const double cy = vp.m[1][0] * p.x + vp.m[1][1] * p.y + vp.m[1][2] * p.z + vp.m[1][3];
  const double cw = vp.m[3][0] * p.x + vp.m[3][1] * p.y + vp.m[3][2] * p.z + vp.m[3][3];
  CHECK(cx / cw == doctest::Approx(0.5).epsilon(1e-4));
  CHECK(cy / cw == doctest::Approx(0.25).epsilon(1e-4));  // clip y points down
}
