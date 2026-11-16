#include "game/editor.h"

#include <SDL3/SDL.h>

#include <format>
#include <numbers>

#include "engine/console.h"
#include "engine/world/model.h"
#include "game/common.h"

namespace bxbe {

Editor::Editor(Console& console, const CameraRig& rig) : rig_(rig) {
  console.addCommand("editor", "editor [0|1]",
                     "the editor: a fly cam (hold the right button to look, WASD, Space/E up, Ctrl/Q down, Shift faster, "
                     "the wheel its speed); F1 in the window",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: editor [0|1]");
                       set(a.size() == 2 ? a[1] != "0" : !on_);
                       out.print(on_ ? "editor" : "playing");
                     });
  console.addCommand(
      "fly", "fly [at <x> <y> <z> [yaw pitch]] | fly speed <m/s>",
      "the editor's fly cam: alone, where it is; at puts it there (metres; degrees, yaw 0 looking north)",
      [this](const CommandArgs& a, CommandOutput& out) {
        constexpr double kDeg = std::numbers::pi / 180;
        if (a.size() == 3 && a[1] == "speed") {
          double v = 0;
          if (!parseNumber(a[2], &v) || v <= 0) return out.fail("usage: fly speed <m/s>");
          fly.speed = v;
        } else if (a.size() >= 5 && a[1] == "at") {
          double x = 0, y = 0, z = 0, yaw = fly.yaw / kDeg, pitch = fly.pitch / kDeg;
          if (!parseNumber(a[2], &x) || !parseNumber(a[3], &y) || !parseNumber(a[4], &z) ||
              (a.size() >= 6 && !parseNumber(a[5], &yaw)) || (a.size() == 7 && !parseNumber(a[6], &pitch)) || a.size() > 7) {
            return out.fail("usage: fly at <x> <y> <z> [yaw pitch]");
          }
          fly.position = {x, y, z};
          fly.yaw = 0, fly.pitch = 0;
          fly.look(yaw * kDeg, pitch * kDeg);
        } else if (a.size() != 1) {
          return out.fail("usage: fly [at <x> <y> <z> [yaw pitch]] | fly speed <m/s>");
        }
        out.print(std::format("fly cam at {:.2f} {:.2f} {:.2f}, yaw {:.1f}, pitch {:.1f}, {:.1f} m/s{}", fly.position.x,
                              fly.position.y, fly.position.z, fly.yaw / kDeg, fly.pitch / kDeg, fly.speed,
                              on_ ? "" : " (editor off)"));
      });
}

void Editor::set(bool on) {
  if (on && !on_) fly.lookFrom(rig_.eye(), rig_.pivot);  // from where the camera is
  if (!on) looking = false;  // the frame lets the mouse go
  on_ = on;
}

void Editor::flyByKeys(double dt) {
  const bool* k = SDL_GetKeyboardState(nullptr);
  fly.fly(dt, k[SDL_SCANCODE_W] - k[SDL_SCANCODE_S], k[SDL_SCANCODE_D] - k[SDL_SCANCODE_A],
          (k[SDL_SCANCODE_SPACE] || k[SDL_SCANCODE_E]) - (k[SDL_SCANCODE_LCTRL] || k[SDL_SCANCODE_Q]),
          k[SDL_SCANCODE_LSHIFT] || k[SDL_SCANCODE_RSHIFT]);
}

std::vector<std::string> Editor::panel(const ModelLibrary& library, const ModelPlacements& placements, size_t faces) const {
  constexpr double kDeg = 180 / std::numbers::pi;
  std::vector<std::string> lines = {
      "Editor (F1 to play)",
      std::format("camera {:.1f} {:.1f} {:.1f}, yaw {:.0f}, pitch {:.0f}", fly.position.x, fly.position.y, fly.position.z,
                  fly.yaw * kDeg, fly.pitch * kDeg),
      std::format("speed {:.1f} m/s (wheel; Shift x{:.0f})", fly.speed, kFlyFast),
      "right button: look   WASD: move   Space/E up   Ctrl/Q down",
      "",
      std::format("models: {} in assets, {} placed, {} faces", library.all().size(), placements.placed.size(), faces)};
  for (const auto& [name, m] : library.all()) {
    lines.push_back(std::format("  {}{}", name, m.warnings.empty() ? "" : std::format(" ({} warnings)", m.warnings.size())));
  }
  if (!placements.missing.empty()) lines.push_back(std::format("  {} names not in assets yet", placements.missing.size()));
  return lines;
}

}  // namespace bxbe
