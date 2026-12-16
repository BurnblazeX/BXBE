#pragma once

// --- Editing the world (WebBXB tools/editor.js; core/world.js "Building on the Grid") ---
//
// What the editor needs that isn't drawing or input: a part added to a tile
// beside the parts there (withPart) or taken out (withoutPart), where a click
// puts a part on the Grid (gridAt), what a ray meets - which part of which
// tile, or which placed model's cube (raycastWorld) - whether a model's cubes
// fit where no other model's are (ModelOccupancy), a model's states, and the
// edit history that undoes and redoes whole edits.
#include <functional>
#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "engine/vec.h"
#include "engine/world/block.h"
#include "engine/world/model.h"
#include "engine/world/world.h"

namespace bxbe {

// --- Parts on the Grid ---

// The tile with a part added, each part made canonical: nullopt when it
// won't fit (a Grid cell already taken by a part or, in modelCells, a
// model's cubes; out of its tile; or kMaxParts there already). block:
// what's there, nullptr for none.
std::optional<Block> withPart(const Block* block, const Part& part, const GridCells& modelCells = {});
// The tile with part i taken out; nullopt when that was its last.
std::optional<Block> withoutPart(const Block& block, int i);
// A part's Grid cell for a click in Grid cell g (x, y, z of the tile): as
// near g as the part goes and still stays in its tile - a slab at g's
// height, a pane at its column, a slope or steps as high as there's room.
int gridAt(const Part& part, const std::array<int, 3>& g);
// The shape's state after this one, round to the first (F).
inline int nextShapeState(Shape s, int state) { return (state + 1) % stateCount(s); }

// --- Model states: one .bbmodel each, named category_name_state ---
// decor_torch_lit is decor_torch's lit state; decor_chair has one state.
std::string_view modelBase(std::string_view name);
// The library's next state of the model name is, round to the first; itself if it has one.
std::string nextModelState(const ModelLibrary& library, const std::string& name);

// --- What a ray meets ---
struct WorldHit {
  double t = 0;                   // metres along the ray
  Vec3 point;                     // where, in world metres
  std::array<int, 3> normal{};    // the face it went in through, an axis unit
  Cell block;                     // the tile hit (for a model, the tile the point is in)
  int part = -1;                  // the tile's part hit, or -1 for a model
  int model = -1;                 // the placed model hit (ModelPlacements::placed), or -1
};
// The first part box or model cube (not a light) the ray enters within
// maxMetres, smoke parts too (World::rawBlock: part indexes the raw block). Part boxes are the tile's boxes (partBoxes: a slope its
// staircase); cubes in world texels. skip: tiles passed through, and the
// models' cubes in them (an interior's lifted ones).
std::optional<WorldHit> raycastWorld(const World& world, const ModelPlacements* models, const Vec3& origin,
                                     const Vec3& dir, double maxMetres = 400,
                                     const std::function<bool(int x, int y, int z)>& skip = {});

// --- Where models are: the Grid cells their cubes take ---
//
// A Grid cell is 0.5 m: world Grid cell g along an axis is tile floor(g / 3)'s
// cell g mod 3. Cubes (lights left out) take every cell they reach into.
class ModelOccupancy {
 public:
  void build(const ModelPlacements& placements);
  // The Grid cells cubes take.
  static std::vector<std::array<int, 3>> cellsOf(const std::vector<ModelCube>& cubes);
  // Whether a model's cubes are in the tile.
  bool tileHas(int x, int y, int z) const;
  // The Grid cells of the tile cubes take (block.h cellAt).
  GridCells tileCells(int x, int y, int z) const;
  // Whether cubes go where no other model's are (except the placed one
  // numbered `except`) and no part fills (block.h partSolidCells).
  bool fits(const World& world, const std::vector<ModelCube>& cubes, int except = -1) const;

 private:
  static int64_t key(int x, int y, int z) {
    return (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
           static_cast<int64_t>(y + (1 << 20));
  }
  std::unordered_map<int64_t, int> cells_;  // Grid cell -> the first placed model there
  std::unordered_map<int64_t, int> tiles_;  // tile -> how many cells
};

// --- Undo ---
//
// An edit is every block it changed (before and after) and, if it touched
// the model rows or the markers, those before and after. begin() starts one, set() and
// setModels() change the world through it, commit() keeps it if anything
// changed. Undo puts the befores back, redo the afters; a new edit drops
// what could be redone. Rows are replaced, never changed in place, so a
// copy of the list is a snapshot.
class EditHistory {
 public:
  static constexpr size_t kMaxEdits = 500;

  void begin(std::string what);
  // A cell set to a block, or emptied (nullopt). Whether it changed.
  bool set(World& world, int x, int y, int z, const std::optional<Block>& block);
  // The model rows replaced.
  void setModels(World& world, JsonValue::Array rows);
  // The zone's markers (spawns and exits) replaced.
  void setMarkers(World& world, std::vector<Spawn> spawns, std::vector<Exit> exits);
  // The edit kept, if it changed anything: how many cells it changed.
  size_t commit();
  // The last edit undone, or the last undone redone: its name, nullopt if none.
  std::optional<std::string> undo(World& world);
  std::optional<std::string> redo(World& world);
  void clear();
  size_t undoCount() const { return done_.size(); }
  size_t redoCount() const { return undone_.size(); }

 private:
  struct BlockChange {
    Cell at;
    std::optional<Block> before, after;
  };
  struct Edit {
    std::string what;
    std::vector<BlockChange> blocks;
    std::unordered_map<int64_t, size_t> index;  // cell -> its change, while recording
    std::optional<JsonValue::Array> modelsBefore, modelsAfter;
    struct Markers {
      std::vector<Spawn> spawns;
      std::vector<Exit> exits;
      bool operator==(const Markers&) const = default;
    };
    std::optional<Markers> markersBefore, markersAfter;
  };
  static void apply(World& world, const Cell& at, const std::optional<Block>& block);

  std::optional<Edit> open_;
  std::deque<Edit> done_, undone_;
};

}  // namespace bxbe
