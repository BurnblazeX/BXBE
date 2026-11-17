// The side panel's icons drawn on the CPU (engine/render/icons.h).
#include <doctest/doctest.h>

#include "engine/render/icons.h"
#include "engine/render/textures.h"
#include "engine/world/materials.h"
#include "engine/world/model.h"

using namespace bxbe;

namespace {

// Art with one material, every face plain red.
TerrainArt redArt(MaterialId* id) {
  *id = materialId("iconTestRed");
  TerrainArt art;
  art.layers = 2;
  art.rgba.assign(2 * kTextureTexels * kTextureTexels * 4, 255);
  for (size_t i = kTextureTexels * kTextureTexels * 4; i < art.rgba.size(); i += 4) art.rgba[i + 1] = art.rgba[i + 2] = 0;
  art.materials.resize(*id + 1);
  art.materials[*id] = {1, 1, 1, Look::Opaque};
  return art;
}

const uint8_t* at(const IconImage& image, int x, int y) { return &image.rgba[(static_cast<size_t>(y) * image.width + x) * 4]; }

int solidPixels(const IconImage& image) {
  int n = 0;
  for (size_t i = 3; i < image.rgba.size(); i += 4) n += image.rgba[i] == 255;
  return n;
}

}  // namespace

TEST_CASE("a part's icon: the block in its art, the top lit most, the corners clear") {
  MaterialId id = 0;
  const TerrainArt art = redArt(&id);
  Part full;
  full.material = id;
  const IconImage icon = renderPartIcon(full, art, 48);
  REQUIRE(icon.width == 48);
  REQUIRE(icon.rgba.size() == 48u * 48 * 4);
  CHECK(at(icon, 0, 0)[3] == 0);
  CHECK(at(icon, 47, 47)[3] == 0);
  const uint8_t* middle = at(icon, 24, 24);
  CHECK(middle[3] == 255);
  CHECK(middle[0] > 100);
  CHECK(middle[1] == 0);
  // The top (above the middle) brighter than the sides below it.
  CHECK(at(icon, 24, 10)[0] > at(icon, 14, 34)[0]);

  Part slab = full;
  slab.shape = Shape::Slab;
  const IconImage slabIcon = renderPartIcon(slab, art, 48);
  CHECK(solidPixels(slabIcon) > 0);
  CHECK(solidPixels(slabIcon) < solidPixels(icon) * 3 / 4);
}

TEST_CASE("a model's icon: its cubes in its texture, fitted") {
  Model m;
  m.width = m.height = 8;
  m.rgba.assign(8 * 8 * 4, 0);
  for (size_t i = 0; i < m.rgba.size(); i += 4) m.rgba[i + 1] = m.rgba[i + 3] = 255;  // green
  ModelCube cube;
  cube.min = {0, 0, 0};
  cube.max = {4, 8, 4};
  for (int f = 0; f < 6; ++f) {
    const int axis = f / 2;
    cube.faces[f] = ModelFace{{(axis + 1) % 3, 0, 1}, {(axis + 2) % 3, 0, 1}};
  }
  m.cubes.push_back(cube);
  const IconImage icon = renderModelIcon(m, 32);
  REQUIRE(icon.width == 32);
  CHECK(at(icon, 16, 16)[3] == 255);
  CHECK(at(icon, 16, 16)[1] > 100);
  CHECK(at(icon, 16, 16)[0] == 0);
  CHECK(at(icon, 0, 16)[3] == 0);  // tall and thin: clear at the sides

  CHECK(renderModelIcon(Model{}, 32).empty());
}

TEST_CASE("art fits an icon by whole pixels up, nearest down") {
  IconImage art{2, 1, {255, 0, 0, 255, 0, 0, 255, 255}};
  const IconImage up = fitIcon(art, 7);  // 3 times: 6 x 3, centred
  REQUIRE(up.width == 7);
  CHECK(at(up, 0, 2)[0] == 255);
  CHECK(at(up, 2, 2)[0] == 255);
  CHECK(at(up, 3, 2)[2] == 255);
  CHECK(at(up, 5, 2)[2] == 255);
  CHECK(at(up, 6, 2)[3] == 0);
  CHECK(at(up, 0, 1)[3] == 0);

  IconImage big{8, 8, std::vector<uint8_t>(8 * 8 * 4, 200)};
  const IconImage down = fitIcon(big, 4);
  CHECK(down.width == 4);
  CHECK(solidPixels(down) == 0);  // alpha 200 everywhere
  CHECK(at(down, 3, 3)[3] == 200);
}
