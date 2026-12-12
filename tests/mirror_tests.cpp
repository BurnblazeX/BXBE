// The mirror light's rectangles (render/mirrors.h).
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <string>
#include <vector>

#include "engine/render/mirrors.h"
#include "engine/render/terrain_mesh.h"
#include "engine/render/textures.h"
#include "engine/world/scale.h"

using namespace bxbe;

namespace {

// A quad as terrain_mesh.cpp writes one: four vertices, (0 1 2) (0 2 3).
void addQuad(TerrainMesh& m, const float (&p)[4][3], int axis, int sign, int layer) {
  const auto base = static_cast<uint32_t>(m.vertices.size());
  for (const auto& c : p) {
    TerrainVertex v{};
    for (int k = 0; k < 3; ++k) v.pos[k] = c[k];
    v.packed = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(127 * sign))) << (8 * axis);
    v.look = packLook(layer, 0);
    m.vertices.push_back(v);
  }
  for (const uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) m.indices.push_back(base + i);
}

// Block (x, y, z)'s top, a whole block.
void addTop(TerrainMesh& m, int x, int y, int z, int layer) {
  const float B = static_cast<float>(kBlockMetres), h = B / 2;
  const float X = x * B, Y = y * B + h, Z = z * B;
  const float p[4][3] = {{X - h, Y, Z - h}, {X + h, Y, Z - h}, {X + h, Y, Z + h}, {X - h, Y, Z + h}};
  addQuad(m, p, 1, 1, layer);
}

}  // namespace

TEST_CASE("mirrors: a reflective floor merges into one rectangle") {
  TerrainMesh m;
  for (int x = 0; x < 5; ++x) {
    for (int z = 0; z < 5; ++z) addTop(m, x, 0, z, 1);
  }
  addTop(m, 7, 0, 0, 0);  // a rough layer: no mirror
  std::vector<MirrorQuad> quads;
  mirrorQuads(m, {0, 1}, quads);
  REQUIRE(quads.size() == 25);
  const auto rects = mergeMirrors(quads);
  REQUIRE(rects.size() == 1);
  const MirrorRect& r = rects[0];
  CHECK(r.axis == 1);
  CHECK(r.sign == 1);
  CHECK(r.plane == doctest::Approx(kBlockMetres / 2));
  CHECK(r.min[0] == doctest::Approx(-kBlockMetres / 2));
  CHECK(r.max[0] == doctest::Approx(4.5 * kBlockMetres));
  CHECK(r.min[1] == doctest::Approx(-kBlockMetres / 2));
  CHECK(r.max[1] == doctest::Approx(4.5 * kBlockMetres));
  const auto dims = mirrorTexelDims(r);
  CHECK(dims[0] == static_cast<uint32_t>(5 * kModelUnits));
}

TEST_CASE("mirrors: glass's faces glare only when asked (glass_glare)") {
  TerrainMesh m;
  addTop(m, 0, 0, 0, 1);
  addTop(m, 1, 0, 0, 1);
  // The second top as a translucent face: into the blend list.
  m.blendIndices.assign(m.indices.end() - 6, m.indices.end());
  m.indices.resize(m.indices.size() - 6);
  std::vector<MirrorQuad> quads;
  mirrorQuads(m, {0, 1}, quads);
  CHECK(quads.size() == 1);
  quads.clear();
  mirrorQuads(m, {0, 1}, quads, true);
  CHECK(quads.size() == 2);
  CHECK(mergeMirrors(quads).size() == 1);  // coplanar with the opaque face: one rectangle
}

TEST_CASE("mirrors: an L of faces makes two rectangles, a hole is left out") {
  TerrainMesh m;
  for (int x = 0; x < 3; ++x) {
    for (int z = 0; z < 3; ++z) {
      if (x == 1 && z == 1) continue;
      addTop(m, x, 0, z, 1);
    }
  }
  std::vector<MirrorQuad> quads;
  mirrorQuads(m, {0, 1}, quads);
  const auto rects = mergeMirrors(quads);
  double area = 0;
  for (const auto& r : rects) area += (r.max[0] - r.min[0]) * (r.max[1] - r.min[1]);
  CHECK(area == doctest::Approx(8 * kBlockMetres * kBlockMetres));
  for (const auto& r : rects) {
    // None covers the hole's middle.
    const double c = kBlockMetres;
    CHECK_FALSE((c > r.min[0] && c < r.max[0] && c > r.min[1] && c < r.max[1]));
  }
}

TEST_CASE("mirrors: what a rectangle reflects, and the packed list") {
  MirrorRect floor;
  floor.axis = 1, floor.sign = 1, floor.plane = 0;
  floor.min = {0, 0}, floor.max = {3, 3};
  const Vec3 sunUp{0.6, 0.8, 0};
  MirrorLight near{{1, 1, 1}, 0.1, 6, 1, 3}, below{{1, -1, 1}, 0.1, 6, 1, 5}, far{{40, 1, 1}, 0.1, 6, 1, 7};
  const std::vector<MirrorLight> lights{near, below, far};
  const MirrorReach m = mirrorReach(floor, sunUp, true, lights);
  CHECK((m.mask & 1u) != 0);        // above it, in reach
  CHECK((m.mask & 2u) == 0);        // under it
  CHECK((m.mask & 4u) == 0);        // out of reach
  CHECK((m.mask & kMirrorSunBit) != 0);
  // The sun goes off it up and away from it (-x): the box reaches back along -x.
  CHECK(m.box[0] < -10);
  CHECK(m.box[4] > 10);
  CHECK(mirrorReach(floor, Vec3{0.6, -0.8, 0}, true, {}).mask == 0);  // the sun under it

  const auto picked = pickMirrored(lights, std::vector<MirrorRect>{floor}, Vec3{1, 0, 1}, 4);
  REQUIRE(picked.size() == 1);
  CHECK(picked[0] == 0);

  std::vector<float> out;
  const std::array<double, 6> area{-100, -100, -100, 100, 100, 100};
  const MirrorPack p = packMirrors(std::vector<MirrorRect>{floor}, Vec3{}, sunUp, true, std::vector<MirrorLight>{near},
                                   area, kMirrorTexels, out);
  CHECK(p.count == 1);
  CHECK(p.texels == mirrorTexelDims(floor)[0] * mirrorTexelDims(floor)[1]);
  CHECK(out[0] == 1.0f);
  CHECK(out[4] == 3.0f);   // the mirrored light's row
  CHECK(out[5] == -1.0f);  // no second
  CHECK(out[12] == 1.0f);  // its weight
  CHECK(out[13] == 0.0f);
  CHECK(out[4 * kMirrorHeader + 3] == float(1u | kMirrorSunBit));
  CHECK(out[4 * kMirrorHeader + 11] == 0.0f);  // its first texel
  // Out of the field's window: not packed.
  const std::array<double, 6> away{50, -100, 50, 100, 100, 100};
  CHECK(packMirrors(std::vector<MirrorRect>{floor}, Vec3{}, sunUp, true, {}, away, kMirrorTexels, out).count == 0);
  // Too many texels for the cache: left out.
  CHECK(packMirrors(std::vector<MirrorRect>{floor}, Vec3{}, sunUp, true, {}, area, 10, out).count == 0);
}

TEST_CASE("mirrors: a mirror whose light lands out of view isn't packed") {
  MirrorRect floor;
  floor.axis = 1, floor.sign = 1, floor.plane = 0;
  floor.min = {0, 0}, floor.max = {3, 3};
  const Vec3 sunUp{0.6, 0.8, 0};
  std::vector<float> out;
  const std::array<double, 6> area{-100, -100, -100, 100, 100, 100};
  // The view: x >= 50 only. The reflected sun goes toward -x from the floor: out of it.
  const std::vector<std::array<double, 4>> east{{1, 0, 0, -50}};
  CHECK(packMirrors(std::vector<MirrorRect>{floor}, Vec3{}, sunUp, true, {}, area, kMirrorTexels, out, east).count == 0);
  // x <= -5: the reflected sun gets there.
  const std::vector<std::array<double, 4>> west{{-1, 0, 0, -5}};
  CHECK(packMirrors(std::vector<MirrorRect>{floor}, Vec3{}, sunUp, true, {}, area, kMirrorTexels, out, west).count == 1);
  // A view-projection's sides: identity clip keeps -1..1.
  std::array<std::array<float, 4>, 4> id{};
  for (int i = 0; i < 4; ++i) id[i][i] = 1;
  const auto sides = viewSides(id);
  for (const auto& s : sides) CHECK(s[3] == doctest::Approx(1.0));
}

TEST_CASE("mirrors: a layer reflects past smoothness 128") {
  TerrainArt art;
  art.layers = 2;
  const size_t layer = static_cast<size_t>(kTextureTexels) * kTextureTexels * 4;
  art.specular.assign(2 * layer, 0);
  art.specular[0] = 128;          // layer 0: at the threshold, not past it
  art.specular[layer + 4] = 129;  // layer 1: one texel past
  const auto r = reflectiveLayers(art);
  CHECK(r[0] == 0);
  CHECK(r[1] == 1);
}

TEST_CASE("mirrors: the mirrored lights fade in and out in their lanes") {
  std::array<MirrorLane, kMirrorLights> lanes{};
  const std::set<std::string> none;
  std::set<std::string> lit{"a", "b", "c", "d", "e", "f", "g"};
  // The first frame (nothing known): the picked show at once.
  std::vector<std::string> picked{"a", "b", "c", "d"};
  easeMirrorLanes(lanes, picked, lit, none, 0.25);
  CHECK(lanes[0].key == "a");
  CHECK(lanes[3].weight == 1.0);
  // e takes d's place: e eases in from 0 in a spare lane, d out in its own.
  picked = {"a", "b", "c", "e"};
  easeMirrorLanes(lanes, picked, lit, lit, 0.25);
  CHECK(lanes[3].key == "d");
  CHECK(lanes[3].weight == doctest::Approx(0.75));
  CHECK(lanes[4].key == "e");
  CHECK(lanes[4].weight == doctest::Approx(0.25));
  for (int i = 0; i < 3; ++i) easeMirrorLanes(lanes, picked, lit, lit, 0.25);
  CHECK(lanes[3].key.empty());  // d faded out: its lane is free
  CHECK(lanes[4].weight == 1.0);
  // Two more swaps than the spare lanes take: the last waits for one.
  picked = {"f", "g", "a", "b"};
  easeMirrorLanes(lanes, picked, lit, lit, 0.25);
  CHECK(lanes[3].key == "f");
  CHECK(lanes[5].key == "g");
  picked = {"f", "g", "a", "d"};
  easeMirrorLanes(lanes, picked, lit, lit, 0.25);
  CHECK(std::none_of(lanes.begin(), lanes.end(), [](const MirrorLane& l) { return l.key == "d"; }));
  // A light put out leaves at once; one just lit shows at once.
  lit.erase("a");
  easeMirrorLanes(lanes, std::vector<std::string>{"f", "g", "h"}, lit, lit, 0.25);
  CHECK(std::none_of(lanes.begin(), lanes.end(), [](const MirrorLane& l) { return l.key == "a"; }));
  const auto h = std::find_if(lanes.begin(), lanes.end(), [](const MirrorLane& l) { return l.key == "h"; });
  REQUIRE(h != lanes.end());
  CHECK(h->weight == 1.0);
}
