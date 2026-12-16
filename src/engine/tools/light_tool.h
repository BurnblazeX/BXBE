#pragma once

// --- The light tool (the Debug tab's "Place lights"): coloured lights on the Grid ---
//
// While it's on (and the Debug tab showing), the mouse over the picture:
//
//   left click   puts a light in the Grid cell against the face under the
//                cursor; on a placed light, picks it: the controls are then
//                that light's, changing it as they move
//   right click  takes the light under the cursor away
//
// A light has a colour (a picker, with its hex), the size of its source
// (Tier B's shadows soften by it; Tier C's lights are points), how far it's
// bright and how far it reaches (world/lights.h's bands). For trying lights
// out: they aren't saved, and a zone load takes them away. `light` does the
// same from the console, by pixels of the picture or Grid cells.
#include <array>
#include <functional>
#include <optional>
#include <string>
#include <utility>

#include "engine/mat.h"
#include "engine/vec.h"
#include "engine/world/lights.h"

namespace bxbe {

class Console;
class ModelSet;
struct Host;

class LightTool {
 public:
  using GridCell = std::array<int, 3>;  // of the world's Grid: tile x kGrid + cell
  // The camera's ray through a point of the picture (0..1 from its top left), and what an interior has lifted.
  using Ray = std::function<std::pair<Vec3, Vec3>(double sx, double sy)>;
  using Lifted = std::function<bool(int x, int y, int z)>;

  LightTool(Host& host, const World& world, const ModelSet& models, Lights& lights, Ray ray, Lifted lifted);
  LightTool(const LightTool&) = delete;
  LightTool& operator=(const LightTool&) = delete;

  bool on = false;  // the panel's checkbox

  // The mouse's buttons, at a point of the picture; what it did.
  std::string press(double sx, double sy);
  std::string removeAt(double sx, double sy);
  void drawPanel();
  // The placed lights' sources as rings in their colours, and what a click would
  // take; pointer: the mouse on the picture, if it's there.
  void drawUi(const Mat4& viewProjection, const std::optional<std::pair<double, double>>& pointer);
  void zoneLoaded();

 private:
  struct Target {
    GridCell cell{};
    bool light = false;  // a placed light is there
  };
  std::optional<Target> targetAt(double sx, double sy) const;
  Light lightIn(const GridCell& cell) const;  // with the controls' settings
  std::string put(const GridCell& cell);
  std::string take(const GridCell& cell);
  void pick(const GridCell& cell);  // its settings into the controls
  bool drawPicker();                // true when the colour moved
  void setColour(const std::array<float, 3>& srgb);
  void changed();                   // the controls moved: the picked light takes them
  void addCommand(Console& console);

  Host& host_;
  const World& world_;
  const ModelSet& models_;
  Lights& lights_;
  Ray ray_;
  Lifted lifted_;
  std::array<float, 3> srgb_{1.0f, 0.25f, 0.25f};
  std::array<float, 3> hsv_{0.0f, 0.75f, 1.0f};  // the picker's: the hue kept while the colour is a grey
  std::array<char, 10> hex_{};
  bool hexTyping_ = false;
  float size_ = 0.2f;  // across, metres (a torch's flame's)
  float brightFeet_ = 20, reachFeet_ = 40;
  std::optional<GridCell> picked_;
};

}  // namespace bxbe
