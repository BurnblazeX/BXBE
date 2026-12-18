#pragma once

// --- BoxBlade: the game on the engine (plan §6) ---
//
// The world and what's in it: the zone, the player, the camera, game time,
// the art and models, smoke and lights, interiors and the editor. The
// program (main.cpp) owns the window, the device and the frame loop, and
// lends the game what it needs (Host). Each frame it calls, in order:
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

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "engine/render/camera.h"
#include "engine/render/skylight.h"
#include "engine/sim/clock.h"
#include "engine/world/world.h"
#include "game/art.h"
#include "game/body.h"
#include "game/effects.h"
#include "engine/common.h"
#include "engine/tools/editor.h"
#include "engine/tools/light_tool.h"
#include "engine/host.h"
#include "game/interior_lift.h"
#include "engine/models.h"
#include "engine/tools/panel.h"
#include "engine/tools/panel_icons.h"
#include "engine/tools/debug_views.h"
#include "engine/world/scale.h"
#include "game/npcs.h"
#include "game/player.h"
#include "game/sheets.h"
#include "game/spells.h"
#include "game/torches.h"
#include "game/interactions.h"

namespace bxbe {

// BoxBlade's world scale (engine/world/scale.h): a 1.5 m block (a D&D 5 ft
// square), a Grid of 3 (0.5 m), 24 texels a block. The engine's default.
inline constexpr WorldScale kGameScale = kBoxBladeScale;

class Cvar;

class Game {
 public:
  // Registers the game's cvars and commands (before the config is read),
  // loads the art and models.
  explicit Game(Host& host);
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
  std::optional<Cell> pickAt(double sx, double sy, Vec3* hit = nullptr) const;
  std::optional<GridSpot> pickSpotAt(double sx, double sy) const;
  // The camera's pivot (and the player) on a column, on block y if given, else the top.
  void standRig(int x, int z, std::optional<int> level = std::nullopt);
  // The mouse as a point of the picture, while it's over the window.
  std::optional<std::pair<double, double>> mousePoint() const;
  bool following() const { return player_.present && !player_.freeCam; }
  // The light tool has the mouse: it's on, its tab showing.
  bool placingLights() const { return lightTool_.on && !editor_.on() && panel_.open() && panel_.tab() == SidePanel::Tab::Debug; }
  void addDebugSections();  // the side panel's Debug tab (debug_panel.cpp)

  Host& host_;
  World world_;
  Cvar& startZone_;
  CameraRig rig_;
  uint64_t rigLoads_ = 0;
  bool touchPointer_ = false;  // the pointer's last move was a finger's
  // `bodytrace`: each drawn frame's joints (world metres) to a CSV, for so many frames.
  std::ofstream bodyTrace_;
  int bodyTraceFrames_ = 0;
  double lastDt_ = 0;
  void traceBody(const RigDraw& d);
  // Pinch zoom: the fingers down (window pixels), off the touch buttons and panel.
  struct Finger {
    SDL_FingerID id;
    float x, y;
  };
  std::vector<Finger> fingers_;
  double pinchSpan_ = 0;   // the first two fingers' distance at the last move, 0 with fewer
  bool pinching_ = false;  // two fingers went down: no taps until all are up
  void fingerEvent(const SDL_Event& e);
  std::string exitSpawn_ = "start";  // where the next zone's player stands (an exit's spawn)
  const Exit* exitHere() const;
  void use();
  // The loading screen (windowed): an exit's zone loads the frame after the
  // screen is first shown, so it's what stays up while the load holds the
  // frame; any load (the console's too) keeps it up until the zone's light
  // is built and kLoadingHold has passed, then it fades over kLoadingFade.
  static constexpr double kLoadingHold = 0.3, kLoadingFade = 0.4;
  std::string pendingLoad_, loadingZone_;
  int loadingShown_ = 0;       // frames it's been drawn while a load waits
  double loadingAlpha_ = 0, loadingSettled_ = 0;  // seconds since the zone settled
  uint64_t loadingLoads_ = 0;  // the world's loads the screen was last put up for
  void beginLoad(const std::string& zone, const std::string& spawn);
  void updateLoading(double dt);
  static constexpr uint64_t kHeldRepathMs = 120;  // the held button's re-path, at most this often
  uint64_t heldRepathAt_ = 0;
  TickClock ticks_;
  WorldClock worldClock_{9};
  Cvar& timeScale_;
  Cvar& dayCycle_;
  Cvar& interiorsOn_;
  Cvar& interiorDark_;
  Cvar& torchLight_;
  Cvar& torchLightField_;
  Cvar& skyOcclusion_;
  Cvar& skyView_;
  Cvar& touchButtons_;
  // The explore camera's close end (CameraClose, in its order) and the wheel's step.
  std::array<Cvar*, 5> camClose_{};
  Cvar* zoomStep_ = nullptr;
  TilePicker pick_;
  GameArt art_;
  InteriorLift lift_;
  Torches torches_;
  SmokeSpells smoke_;
  Player player_;
  Sheets sheets_;  // the rules and the player's sheet (game/sheets.h)
  Body body_;  // the player's rig, posed (game/body.h)
  Effects effects_;  // the material numbers, the particles, running dust (game/effects.h)
  ModelSet models_;
  Interactions interactions_;
  Npcs npcs_;  // the zone's other characters (game/npcs.h)
  Editor editor_;
  LightTool lightTool_;
  PanelIcons icons_;
  SidePanel panel_;
  DebugViews views_;
  SkyLight sky_;  // the atmosphere: the sun's colour, the ambient, the sky
};

}  // namespace bxbe
