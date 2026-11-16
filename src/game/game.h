#pragma once

// --- BoxBlade: the game on the engine (plan §6) ---
//
// The world and what's in it: the zone, the player, the camera, game time,
// the art and models, smoke and lights, interiors and the editor. The
// program (main.cpp) owns the window, the device and the frame loop, and
// lends the game what it needs (GameHost). Each frame it calls, in order:
//   handleEvent()  for each mouse and key event the dev UI didn't take
//   drawUi()       the editor's panel and the touch buttons, windowed
//   reload()       art changed on disk, a zone that loaded (the player spawns)
//   update()       the keys, the 60 Hz ticks (the player steps in them), the camera
//   scene()        the frame's view, sprites, interior, smoke and lights to the renderer
//
// Game time (sim/clock.h): 60 Hz ticks, and the world clock's hour. The day
// cycle starts stopped, as WebBXB's does. Headless, each frame is one tick
// (times timescale), so a run comes out the same every time.
//
// The camera (render/camera.h): it follows the player, or flies in free cam
// until there's one; a zone that loads puts its pivot on the zone's start.
#include <SDL3/SDL.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>

#include "engine/render/camera.h"
#include "engine/sim/clock.h"
#include "engine/world/world.h"
#include "game/art.h"
#include "game/common.h"
#include "game/editor.h"
#include "game/interior_lift.h"
#include "game/models.h"
#include "game/player.h"
#include "game/spells.h"
#include "game/torches.h"

namespace bxbe {

class Console;
class Cvar;
class CvarRegistry;
class DevUi;
class Renderer;
class Store;

// What the program lends the game. window and targetSize are filled in once
// the window exists; the game reads them only from its frame calls and commands.
struct GameHost {
  CvarRegistry& cvars;
  Console& console;
  Renderer& renderer;
  DevUi& devui;  // drawn and asked only windowed
  const Store& store;
  std::filesystem::path programDir;  // the shipped levels/ beside the program
  std::filesystem::path assetsDir;   // the art
  bool windowed = false;
  SDL_Window* window = nullptr;                              // null headless
  std::function<std::pair<uint32_t, uint32_t>()> targetSize;  // the picture's pixels
};

class Game {
 public:
  // Registers the game's cvars and commands (before the config is read),
  // loads the art and models.
  explicit Game(GameHost& host);
  Game(const Game&) = delete;
  Game& operator=(const Game&) = delete;

  // The zone to load at start (start_zone; empty for none).
  std::string startZone() const;

  void handleEvent(const SDL_Event& e);
  void drawUi();
  void reload(long long frame);
  void update(double frameSeconds);
  void scene(double frameSeconds);

 private:
  std::optional<Cell> pickAt(double sx, double sy) const;
  // The camera's pivot (and the player) on a column, on block y if given, else the top.
  void standRig(int x, int z, std::optional<int> level = std::nullopt);
  // The mouse as a point of the picture, while it's over the window.
  std::optional<std::pair<double, double>> mousePoint() const;
  bool following() const { return player_.present && !player_.freeCam; }

  GameHost& host_;
  World world_;
  Cvar& startZone_;
  CameraRig rig_;
  uint64_t rigLoads_ = 0;
  TickClock ticks_;
  WorldClock worldClock_{9};
  Cvar& timeScale_;
  Cvar& dayCycle_;
  Cvar& interiorsOn_;
  Cvar& interiorDark_;
  Cvar& torchLight_;
  Cvar& touchButtons_;
  TilePicker pick_;
  GameArt art_;
  Editor editor_;
  InteriorLift lift_;
  Torches torches_;
  SmokeSpells smoke_;
  Player player_;
  GameModels models_;
};

}  // namespace bxbe
