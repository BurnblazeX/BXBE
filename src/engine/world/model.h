#pragma once

// --- Models: Blockbench .bbmodel files, read and placed (WebBXB core/bbmodel.js) ---
//
// A .bbmodel is JSON: cubes with corners in units, a uv rectangle per face,
// and the textures, embedded as data URLs and named by a path beside the
// file. This reads one into BXBE's model form and places it in the world.
//
// The conventions a model is held to (WebBXB's, at 24):
//   1 unit = 1 texel = 6.25 cm; 24 units are one block. Corners on the unit
//   grid, so every face lies on a texel boundary; off it, they're snapped.
//   The model's origin is the centre of the floor of the cell it stands in.
//   One texture pixel per unit: a face's uv rectangle is its own size. One
//   turned 90 or 270, or stretched, is baked into one that keeps it, below
//   the texture's own pixels.
//   Rotations in quarter turns, on any of the axes (Blockbench turns x, then
//   y, then z) through the cube's pivot, exact on half units: baked into the
//   cube. 22.5 and 45 degrees are skipped.
//   Planes (a cube with no thickness) show their two faces.
//   An animated texture (frames stacked down it, as Blockbench has them:
//   taller than its uv space) plays at its fps over frame_time.
//   A cube named lightSource, or lightSource_<n>, makes the model a light
//   (world/lights.h): reach n tiles (8 without one: a torch's 40 ft), bright
//   to half of it, coloured by the cube's own pixels; it's drawn unlit.
//   bounding_box elements are what bodies collide with (world.h GridSolids).
// What breaks them goes in warnings, with the cube's name.
// A character/ (or characters/) folder holds rigs (world/rig.h), not these.
//
// The texture: the file its relative_path names when it's there (the art
// as the user saved it), else the copy embedded in the model.
#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/vec.h"
#include "engine/world/scale.h"
#include "engine/world/lights.h"

namespace bxbe {

class World;


// Face directions, in this order everywhere: +x, -x, +y, -y, +z, -z.
inline constexpr std::array<std::array<int, 3>, 6> kFaceDirs{{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};

// A face's pixel along one of its axes: pixel = o + d * m[axis], m the
// texel's integer coordinate (the texel [m, m + 1)).
struct AxisMap {
  int axis = 0, o = 0, d = 1;
};
struct ModelFace {
  AxisMap u, v;
  bool baked = false;  // resampled below the texture: shows the first frame only
  int wrap = 0;        // >0: the pixel taken mod this along both axes (a tiling texture: a tree's bark)
};
struct ModelCube {
  std::string name;
  std::array<int, 3> min{}, max{};
  std::array<std::optional<ModelFace>, 6> faces;  // by kFaceDirs; empty shows nothing
  bool light = false;                             // a lightSource cube: drawn unlit
  std::vector<std::array<int, 4>> rects;          // the pixel rectangles its faces show
};
struct ModelBox {
  std::array<int, 3> min{}, max{};
  // 0: solid cubes. Above 0, a medium (a tree's leaf cell): what it lets
  // through along a box light cell, any way (render/boxlight.h addModelCells).
  double medium = 0;
  // A solid cube's model's mean albedo, a leaf cell's its species' leaves' (linear RGB8 | render/field.h
  // kKnownAlbedo; 0 none): GI's surface cache.
  uint32_t albedo = 0;
};
// What a leaf cell lets through a quarter-metre box light cell: 0.7 through
// its half metre (WebBXB's leaf strength, 0.36 optical depth a box).
inline constexpr double kLeafPass = 0.8367;
// A generated tree's leaf cell drawn (world/trees.h ShownLeaf): its centre in
// units, the faces that show (+x -x +y -y +z -z bits), its height in the crown.
struct ModelLeaf {
  std::array<int, 3> centre{};
  int faces = 0;
  float height = 0;
  bool operator==(const ModelLeaf&) const = default;
};
// A species' leaves' mean albedo (linear RGB8 | render/field.h kKnownAlbedo; 0 none): GI's.
uint32_t leafAlbedo(int species);

struct Model {
  std::string name;
  std::string path;  // under the models' folder, without .bbmodel: decor/torch (ModelLibrary)
  std::vector<ModelCube> cubes;
  std::vector<ModelBox> bounds;
  std::vector<std::string> warnings;
  // The texture, sRGB, rows top-down: every frame, then any baked faces.
  std::vector<uint8_t> rgba;
  // Its LabPBR normal map and specular (render/textures.h), the same size and
  // layout (linear); empty where it has none: flat, a rough dielectric.
  std::vector<uint8_t> normals, specular;
  int width = 0, height = 0;
  int frames = 1, frameHeight = 0;  // an animated texture's frames, stacked down it
  double frameSeconds = 0;          // how long each shows
  // A light (its lightSource cubes): reach in tiles, colour (linear), and
  // where, in model units.
  std::optional<int> lightTiles;
  Vec3 lightColour{1, 1, 1};
  Vec3 lightAt;
  // Whose texture it draws with, when not its own (a grown tree: its
  // species', "tree_oak", ModelLibrary::trees()).
  std::string texture;
  // A generated tree's leaves (world/trees.h): the cells drawn, and every leaf
  // cell's centre (what shades), in units; the species' index (treeSpecies()).
  std::vector<ModelLeaf> leaves;
  std::vector<std::array<int, 3>> leafCells;
  int leafSpecies = -1;
};

// Reads a .bbmodel's text. dir: where its textures' relative paths start.
// nullopt with the error when it can't be read at all.
std::optional<Model> parseBBModel(std::string_view text, const std::string& name, const std::filesystem::path& dir,
                                  std::string* error);
std::optional<Model> loadBBModel(const std::filesystem::path& file, const std::string& name, std::string* error);

// A parsed .bbmodel's albedo texture (the first not named _n, _s or _e: its
// file, else the copy embedded) and its LabPBR _n / _s (the texture of that
// name in the model, else the file beside the albedo's; its size, or empty).
// White 1 x 1 when it can't be read. albedo points into json. Shared with
// world/rig.h.
struct JsonValue;
struct BBTextures {
  std::vector<uint8_t> rgba, normals, specular;
  int width = 0, height = 0;
  const JsonValue* albedo = nullptr;
  int albedoIndex = -1;
};
BBTextures readBBTextures(const JsonValue& json, const std::filesystem::path& dir, std::vector<std::string>& warnings);

// --- Moving a cube: a signed axis permutation and a shift ---
// Target coordinate axisOf[a][0] = p[that] + axisOf[a][1] x source coordinate a.
struct CubeTransform {
  std::array<std::array<int, 2>, 3> axisOf{{{0, 1}, {1, 1}, {2, 1}}};
  std::array<int, 3> p{};
};
// Quarter turns about `axis` through `pivot`, right-handed (+1 about y takes x to -z).
// The pivot needn't be on the unit grid: one on half units on both turned
// axes still turns the grid onto itself. When it doesn't, the shift is
// rounded and *exact is cleared.
CubeTransform quarterTurn(int axis, int turns, const std::array<double, 3>& pivot = {}, bool* exact = nullptr);
ModelCube transformCube(const ModelCube& cube, const CubeTransform& t);
ModelBox transformBox(const ModelBox& box, const CubeTransform& t);

// What using a model does (assets/objects/interact.json, world/interact.h):
// it becomes another model (the torch lit, a door open), and the prompt
// says so ("Light"). {"decor_torch": {"becomes": "decor_torch_lit", "prompt": "Light"}, ...}
struct ModelUse {
  std::string becomes, prompt;
};

// --- Every model in the assets ---
// decor/torch.bbmodel is decor_torch: the folders and the name, joined by _.
class ModelLibrary {
 public:
  void load(const std::filesystem::path& dir);
  const Model* find(std::string_view name) const;
  const std::map<std::string, Model, std::less<>>& all() const { return models_; }
  // The tree species' textures (their bark, textures/terrain/<bark>.png), as
  // models with no cubes named tree_<species>: grown trees draw with them.
  const std::map<std::string, Model, std::less<>>& trees() const { return trees_; }
  const std::vector<std::string>& errors() const { return errors_; }
  // What using the model does; null when it can't be used.
  const ModelUse* use(std::string_view name) const;
  const std::map<std::string, ModelUse, std::less<>>& uses() const { return uses_; }
  // Changes with every load.
  uint64_t generation() const { return generation_; }

 private:
  std::map<std::string, Model, std::less<>> models_, trees_;
  std::map<std::string, ModelUse, std::less<>> uses_;
  std::vector<std::string> errors_;
  uint64_t generation_ = 0;
};

// --- Models placed in the world ---
// Standing on block (x, y, z) at Grid column n (0..26, 10 the middle), its
// origin the column's centre on the surface there; or hung on a wall: its
// origin the floor of Grid cell n of block (x, y, z), its north to the wall.
// Cubes and bounds in world texels (metres / kModelTexelMetres; a block's
// centre at 24 x its index).
struct PlacedModel {
  std::string name;
  const Model* model = nullptr;
  std::array<int, 3> block{};
  int yaw = 0;
  std::optional<char> wall;  // N, E, S, W
  int n = 10;
  size_t row = 0;  // its row in the world's model rows
  std::array<int, 3> origin{};
  std::vector<ModelCube> cubes;
  std::vector<ModelBox> bounds;
  // A tree's leaf cells drawn and all of them, turned and placed: centres in world texels.
  std::vector<ModelLeaf> leaves;
  std::vector<std::array<int, 3>> leafCells;
};
// Where a model sits when its row names no Grid cell: the middle column at
// the floor (10 on a Grid of 3), or on an even Grid, which has none, -1: the
// tile's centre.
int modelCentre();
std::array<int, 3> standOrigin(const World& world, int x, int y, int z, int n = modelCentre());
std::array<int, 3> wallOrigin(int x, int y, int z, char wall, int n = modelCentre());
PlacedModel placeModel(const Model& model, const std::array<int, 3>& origin, int yaw);

// The world's model rows ([name, x, y, z, yaw], [name, x, y, z, 0, wall],
// Grid cell n last when not the middle) placed with the library's models.
// A tree row (tree_<species>#<seed>@<age>, world/trees.h) is grown there,
// in its block's middle column, round what is there: a block's solid at a
// cell's centre, or another model's cube in the cell (not another tree's:
// crowns mingle). Its answers are kept; a rebuild grows a tree again only
// when one of them changed (an edit beside it).
struct ModelPlacements {
  std::vector<PlacedModel> placed;
  std::vector<std::string> missing;  // names the library hasn't (yet): skipped
  uint64_t revision = 0;             // changes with every rebuild

  void rebuild(World& world, const ModelLibrary& library);
  // How many trees the last rebuild grew (the rest were kept).
  int treesGrown() const { return treesGrown_; }
  // The lights the placed models give (their lightSource cubes).
  std::vector<Light> lights() const;
  // Every placed cube but the lights (and a light's cards), in world texels:
  // what the box light and the field see. Made once a rebuild.
  const std::vector<ModelBox>& boxes() const { return boxes_; }

 private:
  struct GrownEntry {
    std::string name;
    std::array<int, 3> origin{};
    int yaw = 0;
    std::unique_ptr<Model> model;
    std::vector<std::pair<std::array<int, 3>, bool>> answers;  // every cell the growth asked about
  };
  std::vector<GrownEntry> grown_;
  int treesGrown_ = 0;
  std::vector<ModelBox> boxes_;
  std::vector<ModelBox> makeBoxes() const;
};

// --- Leaves placed as blocks (materials.h kLeavesMaterial) ---
// Each Grid cell a leaves part fills is a leaf cell as a tree's: drawn by the
// leaves' pass (the cells a clump shows, its height in the clump, oak's
// colours), in the field and box light from the block itself. Centres in
// world texels, as PlacedModel's leaves.
inline constexpr int kBlockLeafSpecies = 0;  // treeSpecies(): the oak
struct BlockLeaves {
  std::vector<ModelLeaf> shown;
  size_t cells = 0;
  bool operator==(const BlockLeaves&) const = default;
};
BlockLeaves blockLeaves(const World& world);

}  // namespace bxbe
