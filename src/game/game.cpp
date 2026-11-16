#include "game/game.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>

#include "engine/console.h"
#include "engine/cvar.h"
#include "engine/devui.h"
#include "engine/log.h"
#include "engine/render/sky.h"
#include "engine/renderer.h"
#include "engine/store.h"
#include "engine/world/ground.h"
#include "engine/world/interior.h"
#include "engine/world/movement.h"
#include "engine/world/world_commands.h"
#include "game/build.h"

namespace bxbe {

Game::Game(GameHost& host)
    : host_(host),
      startZone_(host.cvars.addString("start_zone", "dev_level", "the zone loaded at start (empty: none)")),
      timeScale_(host.cvars.addFloat("timescale", 1, 0, 10, "game speed: real seconds to game seconds", CvarSession)),
      dayCycle_(host.cvars.addBool("daycycle", false, "whether the world clock's hour moves")),
      interiorsOn_(host.cvars.addBool("interiors", true, "under a roof, the roof and the walls facing the camera lift away")),
      interiorDark_(host.cvars.addFloat("interior_dark", kOutsideDark, 0, 1,
                                        "how far outside the building darkens under a lifted roof")),
      torchLight_(host.cvars.addFloat("torch_light", 1.2, 0, 8, "a light's bright light (dim is half of it), as the sun's 1.2")),
      touchButtons_(host.cvars.addBool("touch_buttons", kTouch, "Q, E, Cast and the console key as buttons, bottom left (phones)")),
      pick_{[this](double sx, double sy) { return pickAt(sx, sy); }, [this] { return host_.targetSize(); }},
      art_(host.assetsDir, host.renderer, host.cvars, host.console),
      editor_(host.console, rig_),
      torches_(world_, host.console, pick_),
      smoke_(world_, host.renderer, host.console, ticks_, pick_),
      player_(world_, art_, ticks_, host.console, pick_),
      models_(host.assetsDir, world_, torches_.lights, host.renderer, host.console, pick_) {
  Console& console = host.console;
  // The world: empty until a zone loads (load dev_level).
  addWorldCommands(console, world_, {host.store.dir() / "levels", host.programDir / "levels"});

  ticks_.every(1, [this](double, int64_t) { worldClock_.tick(); });
  worldClock_.running = dayCycle_.getBool();
  dayCycle_.onChange([this](Cvar& c) { worldClock_.running = c.getBool(); });
  console.addCommand("time", "time [hour]", "the world clock: the day and hour, or set the hour (0-24)",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: time [hour]");
                       if (a.size() == 2) {
                         double h = 0;
                         if (!parseNumber(a[1], &h)) return out.fail("usage: time [hour]");
                         worldClock_.setHour(h);
                       }
                       const double h = worldClock_.hour();
                       const int minutes = static_cast<int>(h * 60);
                       out.print(std::format("day {}, {:02}:{:02} (tick {}), the day cycle {}", worldClock_.day(), minutes / 60,
                                             minutes % 60, ticks_.tick(), worldClock_.running ? "running" : "stopped"));
                     });
  console.addCommand("cam", "cam [turn <quarters> | at <x> <z> [y]]",
                     "the camera: where it looks, or turn it (Q/E) or stand its pivot (and the player) on a column, settled at once",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       int v[3] = {};
                       if (a.size() == 3 && a[1] == "turn" && parseInt(a[2], &v[0])) {
                         rig_.rotationStep = v[0];
                       } else if ((a.size() == 4 || a.size() == 5) && a[1] == "at" && parseInt(a[2], &v[0]) &&
                                  parseInt(a[3], &v[1])) {
                         standRig(v[0], v[1], a.size() == 5 && parseInt(a[4], &v[2]) ? std::optional<int>(v[2]) : std::nullopt);
                       } else if (a.size() != 1) {
                         return out.fail("usage: cam [turn <quarters> | at <x> <z> [y]]");
                       }
                       if (a.size() > 1) rig_.settle();
                       out.print(std::format("pivot {:.2f} {:.2f} {:.2f}, turn {} (heading {:.1f} deg), {:.1f} m at {:.1f} deg",
                                             rig_.pivot.x, rig_.pivot.y, rig_.pivot.z, rig_.rotationStep,
                                             rig_.heading * 180 / std::numbers::pi, rig_.distance,
                                             rig_.pitch * 180 / std::numbers::pi));
                     });
}

std::string Game::startZone() const { return startZone_.getString(); }

std::optional<Cell> Game::pickAt(double sx, double sy) const {
  const auto [w, h] = host_.targetSize();
  const double aspect = h ? static_cast<double>(w) / h : 1.0;
  const auto lifted = [this](int x, int y, int z) { return lift_.liftedAt(x, y, z); };
  if (editor_.on()) {
    return pickTile(world_, editor_.fly.position, editor_.fly.rayThrough(sx * 2 - 1, 1 - sy * 2, aspect), 400, lifted);
  }
  return pickTile(world_, rig_.eye(), rig_.rayThrough(sx * 2 - 1, 1 - sy * 2, aspect), 400, lifted);
}

void Game::standRig(int x, int z, std::optional<int> level) {
  const auto y = level && world_.block(x, *level, z) ? level : columnTop(world_, x, z);
  rig_.pivot = y ? standPosition(world_, {x, *y, z}) : Vec3{x * kBlockMetres, 0, z * kBlockMetres};
  if (y && player_.present) player_.spawn({x, *y, z});
}

std::optional<std::pair<double, double>> Game::mousePoint() const {
  float mx = 0, my = 0;
  int ww = 0, wh = 0;
  SDL_GetMouseState(&mx, &my);
  SDL_GetWindowSize(host_.window, &ww, &wh);
  if (ww <= 0 || wh <= 0) return std::nullopt;
  return std::pair<double, double>{mx / ww, my / wh};
}

void Game::handleEvent(const SDL_Event& e) {
  DevUi& devui = host_.devui;
  SDL_Window* window = host_.window;
  switch (e.type) {
    case SDL_EVENT_MOUSE_BUTTON_DOWN: {
      // The editor: the right button held looks round; the left is for editing (to come).
      if (editor_.on()) {
        if (e.button.button == SDL_BUTTON_RIGHT && !devui.wantsMouse()) {
          editor_.looking = true;
          SDL_SetWindowRelativeMouseMode(window, true);
        }
        break;
      }
      // A finger leaves no hover, so ImGui's "wants the mouse" is still last tap's
      // (on a button): a touch is the UI's only on the buttons, or with the console open.
      if (e.button.button != SDL_BUTTON_LEFT ||
          !(e.button.which == SDL_TOUCH_MOUSEID && !devui.consoleOpen() ? true : !devui.wantsMouse()) ||
          (touchButtons_.getBool() && devui.overTouchButtons(e.button.x, e.button.y))) {
        break;
      }
      int ww = 0, wh = 0;
      SDL_GetWindowSize(window, &ww, &wh);
      if (smoke_.takeArmed()) {  // a readied cast goes where it's tapped, instead of a walk
        if (ww > 0 && wh > 0) {
          if (const std::optional<Cell> tile = pickAt(e.button.x / ww, e.button.y / wh)) {
            log::info("smoke: {}", smoke_.cast(*tile));
          }
        }
        break;
      }
      player_.mouseHeld = true;
      player_.clickRun = e.button.clicks >= 2;
      if (ww > 0 && wh > 0) player_.clickAt(e.button.x / ww, e.button.y / wh, player_.clickRun);
      break;
    }
    case SDL_EVENT_MOUSE_BUTTON_UP:
      if (e.button.button == SDL_BUTTON_LEFT) player_.mouseHeld = false;
      if (e.button.button == SDL_BUTTON_RIGHT && editor_.looking) {
        editor_.looking = false;
        SDL_SetWindowRelativeMouseMode(window, false);
      }
      break;
    case SDL_EVENT_MOUSE_MOTION:
      player_.hoverPoint.reset();
      if (editor_.looking) editor_.fly.look(-e.motion.xrel * kFlyLookPerPixel, -e.motion.yrel * kFlyLookPerPixel);
      break;
    case SDL_EVENT_MOUSE_WHEEL:
      if (editor_.on() && !devui.wantsMouse()) {
        editor_.fly.speed = std::clamp(editor_.fly.speed * std::pow(1.25, e.wheel.y), 1.0, 200.0);
      }
      break;
    case SDL_EVENT_KEY_DOWN:
      if (e.key.repeat) break;
      // Q/E turn the camera a quarter (as WebBXB's do).
      if (!editor_.on() && e.key.scancode == SDL_SCANCODE_Q) rig_.turn(1);
      if (!editor_.on() && e.key.scancode == SDL_SCANCODE_E) rig_.turn(-1);
      if (e.key.scancode == SDL_SCANCODE_F1) editor_.set(!editor_.on());
      // T lights or puts out the player's torch.
      if (e.key.scancode == SDL_SCANCODE_T) torches_.holding = !torches_.holding;
      // F casts the chosen cloud spell on the tile under the pointer; Shift+F clears.
      if (e.key.scancode == SDL_SCANCODE_F) {
        if (e.key.mod & SDL_KMOD_SHIFT) {
          smoke_.clear();
        } else if (const auto p = mousePoint()) {
          if (const std::optional<Cell> tile = pickAt(p->first, p->second)) log::info("smoke: {}", smoke_.cast(*tile));
        }
      }
      break;
    default: break;
  }
}

void Game::drawUi() {
  DevUi& devui = host_.devui;
  if (editor_.on()) {
    devui.drawEditor(editor_.panel(models_.library(), models_.placements(), host_.renderer.modelFaces()));
  }
  if (touchButtons_.getBool()) {
    const char tapped = devui.drawTouchButtons(smoke_.armed(), torches_.holding);
    if (tapped == 't') torches_.holding = !torches_.holding;
    if (tapped == 'q') rig_.turn(1);
    if (tapped == 'e') rig_.turn(-1);
    if (tapped == '`') devui.setConsoleOpen(!devui.consoleOpen());
    // Cast readies the chosen spell for the next tap on the world (or puts it away);
    // tapped twice quickly, it clears the smoke.
    if (tapped == 'c') smoke_.tapCast(SDL_GetTicks() / 1000.0);
  }
}

void Game::reload(long long frame) {
  // The art again if a file changed (twice a second).
  if (art_.watching() && frame % 30 == 0) {
    if (art_.terrainChanged()) art_.loadTerrain();
    if (models_.filesChanged()) models_.load();
    if (art_.spritesChanged()) art_.loadSprites();
  }
  if (world_.loads() != rigLoads_) {
    rigLoads_ = world_.loads();
    smoke_.clear();  // its cells were the last zone's
    player_.remove();
    if (const Spawn* start = world_.spawn()) {
      const Cell at{start->at[0], start->at[1], start->at[2]};
      rig_.pivot = standPosition(world_, at);
      player_.spawn(at);
    } else if (world_.bounds) {
      standRig(((*world_.bounds)[0] + (*world_.bounds)[1]) / 2, ((*world_.bounds)[2] + (*world_.bounds)[3]) / 2);
    }
    rig_.settle();
  }
}

void Game::update(double frameSeconds) {
  const bool windowed = host_.windowed;
  DevUi& devui = host_.devui;
  WalkKeys keys = player_.heldKeys();
  if (windowed && !devui.wantsKeyboard()) {
    const bool* k = SDL_GetKeyboardState(nullptr);
    keys.w = keys.w || k[SDL_SCANCODE_W];
    keys.a = keys.a || k[SDL_SCANCODE_A];
    keys.s = keys.s || k[SDL_SCANCODE_S];
    keys.d = keys.d || k[SDL_SCANCODE_D];
    keys.run = k[SDL_SCANCODE_LSHIFT] || k[SDL_SCANCODE_RSHIFT];
  }
  keys.run = keys.run || player_.sprint;
  // Held, the button paths to the tile under the pointer as it moves.
  if (windowed && player_.mouseHeld && !devui.wantsMouse() && !editor_.on()) {
    if (const auto p = mousePoint()) player_.clickAt(p->first, p->second, player_.clickRun);
  }
  const double dt = std::min(frameSeconds, 0.1);
  // The editor flies the camera; the player takes no keys.
  if (windowed && !editor_.looking && SDL_GetWindowRelativeMouseMode(host_.window)) {
    SDL_SetWindowRelativeMouseMode(host_.window, false);
  }
  if (editor_.on()) {
    if (windowed && !devui.consoleOpen()) editor_.flyByKeys(dt);
    keys = WalkKeys{};
  }
  const bool follow = following();
  player_.begin(keys, rig_.settledHeading(), follow);
  ticks_.advance(frameSeconds * timeScale_.getFloat());
  player_.end(ticks_.alpha());
  // Following, the pivot eases after the player as WebBXB's does; free cam, WASD flies it.
  rig_.update(dt, follow || editor_.on() ? CameraKeys{} : CameraKeys{keys.w, keys.a, keys.s, keys.d},
              follow ? &player_.character.walker.position : nullptr);
}

void Game::scene(double frameSeconds) {
  Renderer& renderer = host_.renderer;
  const Character& bob = player_.character;
  const double dt = std::min(frameSeconds, 0.1);
  const auto [w, h] = host_.targetSize();
  const double aspect = h ? static_cast<double>(w) / h : 1.0;
  TerrainFrame view;
  view.viewProjection = rig_.viewProjection(aspect);
  const double settled = rig_.settledHeading(), pitch = CameraRig::framing(rig_.mode).pitch;
  view.forward = Vec3{-std::sin(settled) * std::cos(pitch), -std::sin(pitch), -std::cos(settled) * std::cos(pitch)};
  view.heading = rig_.heading;
  if (editor_.on()) {
    view.viewProjection = editor_.fly.viewProjection(aspect);
    view.forward = editor_.fly.forward();
    view.heading = editor_.fly.yaw;
  }
  // The hover border: the click's pop, else the tile under the pointer.
  player_.pop = std::max(0.0, player_.pop - dt * 4);
  std::optional<std::pair<double, double>> pointer = player_.hoverPoint;
  if (!pointer && host_.windowed && SDL_GetMouseFocus() == host_.window && !host_.devui.wantsMouse()) pointer = mousePoint();
  const std::optional<Cell> hovered = player_.pop > 0             ? std::optional<Cell>(player_.popTile)
                                      : pointer && following() ? pickAt(pointer->first, pointer->second)
                                                               : std::nullopt;
  if (hovered && world_.block(hovered->x, hovered->y, hovered->z)) {
    constexpr double kHalf = 0.475;  // of a block: WebBXB's 0.95 across
    TileMarker m;
    m.centre = {hovered->x * kBlockMetres, 0, hovered->z * kBlockMetres};
    m.heights = outlineHeights(world_, *hovered, kHalf);
    m.half = kHalf * kBlockMetres * (1 + std::sin(player_.pop * std::numbers::pi) * 0.15);
    m.colour = player_.pop > 0 ? Vec3{1, 1, 0} : Vec3{0, 0.246, 1};  // 0xffff00, 0x0088ff
    view.marker = m;
  }
  view.sunDir = sunForHour(worldClock_.hour(ticks_.alpha()));
  view.sun = 1.2 * sunAboveHorizon(view.sunDir);
  view.lampLight = torchLight_.getFloat();
  // The quarter the sun looks from, as a camera turn: its shadow cards show that row.
  const int sunTurn = static_cast<int>(std::lround(std::atan2(view.sunDir.x, view.sunDir.z) / (std::numbers::pi / 2)));
  if (player_.present) {
    if (const SpriteAnim* anim = art_.anim(bob)) {
      SpriteDraw s;
      s.feet = bob.walker.position;
      s.layer = anim->layer;
      s.column = animFrame(bob.animTime, art_.fps(*anim), anim->frames, anim->name == "walk");
      s.row = anim->rows >= 4 ? lpcRow(bob.facing, rig_.rotationStep) : 0;
      s.shadowRow = anim->rows >= 4 ? lpcRow(bob.facing, sunTurn) : 0;
      s.facing = anim->rows >= 4 ? bob.facing : -1;
      view.sprites.push_back(s);
    }
  }
  // The interior round the player: found again when it moves a cell or the world changes.
  const bool interiors = interiorsOn_.getBool() && player_.present && !player_.freeCam && !editor_.on();
  const std::optional<Cell> cell = interiors ? std::optional<Cell>(interiorCell(bob.walker.position)) : std::nullopt;
  renderer.setInterior(lift_.update(world_, cell, rig_.heading, interiorDark_.getFloat(), dt));
  // The smoke round the bodies in it (the player's turned silhouette), on its clock.
  SmokeCells bodies;
  if (player_.present && !art_.profile().radii.empty()) profileCells(art_.profile(), bob.walker.position, bodies);
  smoke_.update(bodies);
  torches_.lights.setCarried(player_.present && torches_.holding ? std::optional<Light>(torchHeld(bob.walker.position, bob.facing))
                                                                 : std::nullopt);
  if (models_.zoneChanged()) models_.place();
  renderer.setLights(&torches_.lights);
  renderer.setScene(&world_, view);
}

}  // namespace bxbe
