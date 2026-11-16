#pragma once

// --- The editor (F1, `editor`): a fly cam, the player left standing ---
//
// The right button held looks round, WASD moves, Space/E up, Ctrl/Q down,
// Shift faster, the wheel sets the speed. `fly` places it for headless
// shots. Editing tools come next (plan B3).
#include <string>
#include <vector>

#include "engine/render/camera.h"

namespace bxbe {

class Console;
class ModelLibrary;
struct ModelPlacements;

class Editor {
 public:
  Editor(Console& console, const CameraRig& rig);
  Editor(const Editor&) = delete;
  Editor& operator=(const Editor&) = delete;

  bool on() const { return on_; }
  // Into the editor from where the camera is, or out (the mouse let go).
  void set(bool on);

  // A frame of flying by the keyboard's state.
  void flyByKeys(double dt);
  // The panel's lines: the fly cam and the models.
  std::vector<std::string> panel(const ModelLibrary& library, const ModelPlacements& placements, size_t faces) const;

  FlyCam fly;
  bool looking = false;  // the right button is held

 private:
  const CameraRig& rig_;
  bool on_ = false;
};

}  // namespace bxbe
