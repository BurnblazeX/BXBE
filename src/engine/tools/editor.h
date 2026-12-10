#pragma once

// --- The level editor (F1, `editor`; WebBXB tools/editor.js) ---
//
// While it's on, the camera flies free, the player stands still, and the
// mouse edits:
//
//   left click          place the selection on the face under the cursor, in
//                       the Grid cell against it: a part stacks into a tile
//                       beside the parts already there (withPart)
//   left drag           a rectangle of the part (one wide: a row) in the plane
//                       of the face the drag starts on, a copy each part's
//                       size on the Grid (cubes a cell apart, blocks a tile),
//                       packed into tiles where it fits; each outlined
//   R (while dragging)  turn the drag's plane: floor, then either wall
//   X                   the eraser, on or off: the left button removes - a
//                       click as a right click does, a drag a rectangle
//   right click         remove what's under the cursor (a model, or one part of a tile)
//   right drag          look round
//   Shift + left drag   fill the box between two copies with the selection
//   Shift + right drag  clear every part in the box, in steps of the part hit
//   middle click        pick up what's under the cursor as the selection
//   W A S D, Space      fly (Shift faster, the wheel the speed); C or Left Ctrl down
//   Q / E               turn the selection (slopes, steps, panes, models)
//   F                   the selection's next state (a shape's, a model's)
//   Shift + F           the next state of the placed model under the cursor
//   Ctrl + Z, Ctrl + Y  undo, redo (Ctrl + Shift + Z redoes too)
//   Ctrl + S            save the zone
//
// With Exit or Spawn picked (the panel's Markers, or `edit select exit|spawn`),
// clicks place those on the top face under the cursor instead:
//
//   left click          an exit of one cell, to the zone and spawn named in
//                       the panel; or the spawn of the name there (moved if
//                       it's elsewhere)
//   Shift + left drag   an exit over the box of cells
//   right click         removes the exits and spawns on that cell
//
// They're drawn while editing (exits cyan, two blocks tall; spawns a yellow
// post with the name) and saved in the zone's header (world/exits.h).
//
// A model placed on a top face stands on it, in the Grid column under the
// cursor; on a side face it hangs on that wall in the Grid cell under the
// cursor, its north side against it. Not where another model's cubes are.
// Removing a block takes the models standing on it or hanging from it.
//
// Every edit goes through the history (world/edit.h): one click, drag or
// box is one undo. The selection is picked in the side panel's Editor tab
// (engine/tools/panel.h: materials, the tile's shape, objects), by the middle click
// or by `edit select`. `edit` drives it all from the console, by pixels of
// the picture, for tests.
#include <SDL3/SDL.h>

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "engine/render/camera.h"
#include "engine/world/edit.h"

namespace bxbe {

class Console;
class ModelSet;
class PanelIcons;
struct Host;
struct TerrainArt;

class Editor {
 public:
  Editor(Host& host, World& world, ModelSet& models, const CameraRig& rig);
  Editor(const Editor&) = delete;
  Editor& operator=(const Editor&) = delete;

  bool on() const { return on_; }
  // Into the editor from where the camera is, or out (the mouse let go).
  void set(bool on);

  // A mouse or key event while it's on (F1 aside).
  void handleEvent(const SDL_Event& e);
  // The frame: flying by the keys, the target under the pointer.
  void update(double dt);
  // The cursor's outline over the picture (windowed).
  void drawUi();
  // The side panel's Editor tab (inside its window): materials, the tile's
  // shapes, objects by folder, and the details.
  void drawPanel(PanelIcons& icons, const TerrainArt& art, uint64_t artGeneration);
  // A zone loaded: the history was the last zone's.
  void zoneLoaded();

  FlyCam fly;
  bool looking = false;  // the right button drags the view

 private:
  enum class Kind { Block, Model, Exit, Spawn };
  bool marking() const { return kind_ == Kind::Exit || kind_ == Kind::Spawn; }
  // What's under a point of the picture.
  struct Target {
    WorldHit hit;
    std::array<int, 3> place{};  // the cell across the face hit (beside a model: the cell the point is in)
    std::array<int, 3> gcell{};  // the tile of the Grid cell against the face
    std::array<int, 3> gat{};    // and that Grid cell in it
    std::array<int, 3> key() const { return {hit.block.x, hit.block.y, hit.block.z}; }
  };
  // What a left click on a target would place.
  struct Plan {
    bool model = false;
    std::array<int, 3> cell{};  // a block's tile; a model's row cell (the block stood on, or the air hung in)
    Part part;
    Block block;
    std::optional<char> wall;
    int yaw = 0, n = -2;  // set by plan()
    PlacedModel placed;
  };
  // A drag repeats or clears in world Grid cells (tile x kGrid + cell): its
  // start part's lowest cell, size, and the step its copies take (its size,
  // or a tile where that doesn't tile).
  struct Drag {
    int button = 0;  // SDL's: 1 left, 3 right
    double sx = 0, sy = 0;  // where it started, 0..1 of the picture
    bool moved = false, shift = false, erase = false;
    std::optional<Target> start;
    bool grid = false;  // the start gave a part to repeat (placing) or a size to clear by
    Part part;
    std::array<int, 3> origin{}, size{}, step{};
    std::optional<std::array<int, 3>> end;  // the far copy, in steps from the start
    std::array<int, 2> axes{};
    int plane = -1;  // a row's plane, by its normal axis
    bool removing() const { return erase || button == 3; }
  };
  // What a drag does: each tile it changes, and the parts placed or cleared.
  struct DragPlan {
    std::vector<std::pair<std::array<int, 3>, Part>> parts;
    std::vector<std::pair<std::array<int, 3>, std::optional<Block>>> tiles;
    std::array<int, 3> lo{}, hi{};  // the Grid cells it spans, [lo, hi)
    size_t copies = 0;
    bool tooBig = false;
  };

  void addCommands(Console& console);
  std::pair<double, double> windowPoint(float x, float y) const;
  Vec3 rayThrough(double sx, double sy) const;
  std::optional<Target> targetAt(double sx, double sy);
  Part selectedPart(const std::array<int, 3>& g) const;
  std::optional<Plan> blockPlan(const Target& t);
  std::optional<Plan> plan(const Target& t);
  bool dragBegin(Drag& d);
  std::array<int, 3> dragSteps(const Drag& d, const std::array<int, 3>& g) const;
  std::array<int, 3> dragCell(const Drag& d, const Target& t);
  void dragTo(Drag& d, double sx, double sy);
  DragPlan dragPlan(const Drag& d);
  const DragPlan& heldPlan();
  size_t applyDrag(const DragPlan& plan, bool removing);
  const ModelOccupancy& occupancy();

  // Edits: begin, change, then end, which keeps it as one undo.
  void beginEdit(std::string what);
  size_t endEdit();
  bool removeBlockAt(const std::array<int, 3>& c);
  bool removePart(const std::array<int, 3>& c, int i);
  void removeModelsOn(const std::array<int, 3>& c);
  bool placeAt(const Target& t);
  bool removeAt(const Target& t);

  // The mouse's actions, also the `edit` command's.
  void press(int button, double sx, double sy, bool shift);
  void moveTo(double sx, double sy, bool moved);
  void release(int button, double sx, double sy);
  bool markerRelease(const Drag& d, const std::optional<Target>& target);
  // The ground cell a marker goes on: the block whose top is under the
  // cursor, or the one a standing model is on.
  std::optional<std::array<int, 3>> groundOf(const std::optional<Target>& t) const;
  void placeExit(const std::array<int, 6>& cells);
  void placeSpawn(const std::array<int, 3>& cell);
  void removeMarkersAt(const std::array<int, 3>& cell);
  std::vector<std::string> zoneNames() const;  // the zones on disk, for an exit's target
  void pickUp(const std::optional<Target>& t);
  void cycleModelState(const std::optional<Target>& t);
  void cycleSelectionState();
  // R: a segment through its three axes (along x, along z, upright), anything
  // else that turns a quarter (as E).
  void rotateSelection();
  void undo();
  void redo();
  void save();

  std::string selectionText() const;
  std::string hoverText() const;  // what's under the cursor

  Host& host_;
  World& world_;
  ModelSet& models_;
  const CameraRig& rig_;
  bool on_ = false;

  Kind kind_ = Kind::Block;
  Part part_;           // the selected block part (its material, shape, state)
  int facing_ = 0;      // N, E, S, W: the selection's turn
  std::string model_;   // the selected model
  bool erase_ = false;  // X
  // Markers: where an exit leads (a zone, a spawn in it), a spawn's name.
  std::array<char, 64> exitTarget_{}, exitSpawn_{"start"}, spawnName_{"start"};

  EditHistory history_;
  JsonValue::Array rows_;  // the model rows, while an edit is open
  bool rowsChanged_ = false;
  ModelOccupancy occupancy_;
  uint64_t occupancyRevision_ = UINT64_MAX;

  std::pair<double, double> pointer_{0.5, 0.5};  // 0..1 of the picture
  std::optional<Target> hover_;
  std::optional<Drag> drag_;
  std::optional<DragPlan> heldPlan_;  // drag_'s, for heldEnd_
  std::array<int, 3> heldEnd_{};
  bool scripted_ = false;  // drag_ is held by `edit ... hold`
  std::pair<float, float> pressPx_{};  // where the button went down, in window coordinates
  std::string status_;
};

}  // namespace bxbe
