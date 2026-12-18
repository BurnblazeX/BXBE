#include "game/game.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>

#include "engine/console.h"
#include "engine/cvar.h"
#include "engine/devui.h"
#include "engine/hitch.h"
#include "engine/log.h"
#include "engine/render/sky.h"
#include "engine/renderer.h"
#include "engine/store.h"
#include "engine/world/ground.h"
#include "engine/world/exits.h"
#include "engine/world/gridwalk.h"
#include "engine/world/interior.h"
#include "engine/world/movement.h"
#include "engine/world/world_commands.h"
#include "game/build.h"

namespace bxbe {

Game::Game(Host& host)
    : host_(host),
      startZone_(host.cvars.addString("start_zone", "dev_level", "the zone loaded at start (empty: none)")),
      timeScale_(host.cvars.addFloat("timescale", 1, 0, 10, "game speed: real seconds to game seconds", CvarSession)),
      dayCycle_(host.cvars.addBool("daycycle", false, "whether the world clock's hour moves")),
      interiorsOn_(host.cvars.addBool("interiors", true, "under a roof, the roof and the walls facing the camera lift away")),
      interiorDark_(host.cvars.addFloat("interior_dark", kOutsideDark, 0, 1,
                                        "how far outside the building darkens under a lifted roof")),
      torchLight_(host.cvars.addFloat("torch_light", 1.2, 0, 8, "a light's bright light (dim is half of it), as the sun's 1.2")),
      torchLightField_(host.cvars.addFloat("torch_light_b", 2.4, 0, 16,
                                           "Tier B and up: a light's irradiance at the flame (its falloff to its reach)")),
      skyOcclusion_(host.cvars.addBool("sky_occlusion", true,
                                       "Tier B: the texel cache's sky rays (the AO, and the sky only where it's seen); off, the sky open")),
      skyView_(host.cvars.addEnum("sky_view", "off", {"off", "sky", "ao", "ground"},
                                  "debug view (Tier B, the texel cache): how much sky each texel sees, its AO, or how much of the ground it sees is lit, as grey",
                                  CvarSession)),
      touchButtons_(host.cvars.addBool("touch_buttons", kTouch, "Q, E, Cast and the console key as buttons, bottom left (phones)")),
      pick_{[this](double sx, double sy) { return pickAt(sx, sy); }, [this] { return host_.targetSize(); },
            [this](double sx, double sy) { return pickSpotAt(sx, sy); }},
      art_(host.assetsDir, host.renderer, host.cvars, host.console),
      torches_(world_, host.console, pick_),
      smoke_(world_, host.renderer, host.console, ticks_, pick_),
      player_(world_, art_, ticks_, host.console, pick_),
      sheets_(host.assetsDir, host.console),
      body_(world_, host.cvars),
      effects_(host.assetsDir, world_, host.renderer, host.cvars, host.console),
      models_(host.assetsDir, world_, torches_.lights, host.renderer, host.console, pick_),
      interactions_(world_, models_, host.cvars, host.console, pick_),
      npcs_(host.assetsDir, world_, sheets_, body_, interactions_, ticks_, host.cvars, host.console),
      editor_(host, world_, models_, rig_),
      lightTool_(
          host, world_, models_, torches_.lights,
          [this](double sx, double sy) {
            const auto [w, h] = host_.targetSize();
            const double aspect = h ? static_cast<double>(w) / h : 1.0;
            return editor_.on() ? std::pair(editor_.fly.position, editor_.fly.rayThrough(sx * 2 - 1, 1 - sy * 2, aspect))
                                : std::pair(rig_.eye(), rig_.rayThrough(sx * 2 - 1, 1 - sy * 2, aspect));
          },
          [this](int x, int y, int z) { return lift_.liftedAt(x, y, z); }),
      icons_(host.assetsDir),
      panel_(host, editor_, touchButtons_),
      views_(host.cvars, world_, models_.placements()),
      sky_(host.cvars, host.console) {
  Console& console = host.console;
  {
    const CameraClose c;
    camClose_ = {&host.cvars.addFloat("cam_close_fov", c.fovDegrees, 20, 100, "the camera zoomed all the way in: its field of view"),
                 &host.cvars.addFloat("cam_close_distance", c.distance, 1, 22, "zoomed in: metres from the point it looks at"),
                 &host.cvars.addFloat("cam_close_pitch", c.pitchDegrees, 5, 60, "zoomed in: degrees above the horizon"),
                 &host.cvars.addFloat("cam_close_ahead", c.ahead, 0, 10, "zoomed in: metres it looks past the player"),
                 &host.cvars.addFloat("cam_close_up", c.up, 0, 5, "zoomed in: metres it looks above the player's feet")};
    zoomStep_ = &host.cvars.addFloat("cam_zoom_step", 0.125, 0.02, 1, "how far a notch of the wheel zooms (of the whole way)");
  }
  addDebugSections();
  // In the window a zone's field builds behind the loading screen; headless (and tests) wait for it.
  host.renderer.setAsyncZoneLoads(host.windowed && !host.hidden);
  // The world: empty until a zone loads (load dev_level).
  addWorldCommands(console, world_, {host.levelsDir, host.programDir / "levels"});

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
  console.addCommand("use", "use", "what F does (Use on phones): the exit the player stands on, else the thing in reach",
                     [this](const CommandArgs&, CommandOutput& out) {
                       if (!exitHere() && !interactions_.target()) return out.fail("no exit here and nothing in reach");
                       use();
                     });
  console.addCommand("bodytrace", "bodytrace <frames> <file.csv>",
                     "writes the player's rig's joints each drawn frame (world metres), its speed and gait, for so many "
                     "frames (tests: finding snaps in the animation)",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       int frames = 0;
                       if (a.size() != 3 || !parseInt(a[1], &frames) || frames <= 0) {
                         return out.fail("usage: bodytrace <frames> <file.csv>");
                       }
                       bodyTrace_ = std::ofstream(a[2], std::ios::trunc);
                       if (!bodyTrace_) return out.fail("can't write " + a[2]);
                       bodyTrace_ << "frame,dt,speed,weight,phase,yaw,downR,downL,settled";
                       for (const char* j : {"root", "Torso", "Chest", "Head", "Hand_R", "Hand_L", "LowerLeg_R",
                                             "LowerLeg_L", "Foot_R", "Foot_L"}) {
                         bodyTrace_ << std::format(",{0}_x,{0}_y,{0}_z", j);
                       }
                       bodyTrace_ << "\n";
                       bodyTraceFrames_ = frames;
                       out.print(std::format("tracing {} frames to {}", frames, a[2]));
                     });
  console.addCommand("interior", "interior", "the room the player is in: its roof, walls and inside (world/interior.h)",
                     [this](const CommandArgs&, CommandOutput& out) { out.print(lift_.describe()); });
  console.addCommand("cam", "cam [turn <quarters> | ease <quarters> | at <x> <z> [y] | fov <degrees> | pitch <degrees> | zoom <0-1>]",
                     "the camera: where it looks, or turn it (Q/E) or stand its pivot (and the player) on a column, settled at "
                     "once; fov sets its field of view, pitch its angle above the ground (tests: a close or side-on look; 0 the "
                     "framing's again); zoom from the explore framing (0) to close behind the player (1), as the wheel does",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       int v[3] = {};
                       double fov = 0;
                       if (a.size() == 3 && a[1] == "fov" && parseNumber(a[2], &fov) && fov >= 0 && fov <= 120) {
                         rig_.fovOverride = fov;
                         rig_.settle();
                       } else if (a.size() == 3 && a[1] == "pitch" && parseNumber(a[2], &fov) && fov >= 0 && fov <= 89) {
                         rig_.pitchOverride = fov;
                       } else if (a.size() == 3 && a[1] == "zoom" && parseNumber(a[2], &fov) && fov >= 0 && fov <= 1) {
                         rig_.zoom = fov;
                       } else if (a.size() == 3 && a[1] == "turn" && parseInt(a[2], &v[0])) {
                         rig_.rotationStep = v[0];
                       } else if (a.size() == 3 && a[1] == "ease" && parseInt(a[2], &v[0])) {
                         rig_.rotationStep = v[0];  // eased there as Q/E turns it (tests of a picture in motion)
                       } else if ((a.size() == 4 || a.size() == 5) && a[1] == "at" && parseInt(a[2], &v[0]) &&
                                  parseInt(a[3], &v[1])) {
                         standRig(v[0], v[1], a.size() == 5 && parseInt(a[4], &v[2]) ? std::optional<int>(v[2]) : std::nullopt);
                       } else if (a.size() != 1) {
                         return out.fail("usage: cam [turn <quarters> | ease <quarters> | at <x> <z> [y] | fov <degrees> | pitch <degrees> | zoom <0-1>]");
                       }
                       if (a.size() > 1 && a[1] != "ease") rig_.settle();
                       out.print(std::format("pivot {:.2f} {:.2f} {:.2f}, turn {} (heading {:.1f} deg), {:.1f} m at {:.1f} deg, fov {:.0f}, zoom {:.2f}",
                                             rig_.pivot.x, rig_.pivot.y, rig_.pivot.z, rig_.rotationStep,
                                             rig_.heading * 180 / std::numbers::pi, rig_.distance,
                                             rig_.pitch * 180 / std::numbers::pi, rig_.fov, rig_.zoom));
                     });
}

std::string Game::startZone() const { return startZone_.getString(); }

// The exit the player stands on, if any (WebBXB: F takes it, before anything else).
const Exit* Game::exitHere() const {
  if (!player_.present || editor_.on()) return nullptr;
  const Cell at = spotTile(player_.character.walker.spot);
  return exitAt(world_.exits, at.x, at.y, at.z);
}

// F, or Use on phones: through the exit stood on, else the thing in reach.
void Game::use() {
  if (const Exit* e = exitHere()) {
    log::info("exit: to {} ({})", e->target, e->spawn);
    beginLoad(e->target, e->spawn);
    return;
  }
  if (interactions_.target()) log::info("interact: {}", interactions_.useTarget());
}

void Game::beginLoad(const std::string& zone, const std::string& spawn) {
  exitSpawn_ = spawn;
  if (!host_.windowed || host_.hidden) {
    host_.console.exec("load " + zone);
    return;
  }
  pendingLoad_ = loadingZone_ = zone;
  loadingShown_ = 0;
  loadingAlpha_ = 1;
}

void Game::updateLoading(double dt) {
  // Any load (the console's, the start zone) puts the screen up for its first frames.
  if (world_.loads() != loadingLoads_) {
    loadingLoads_ = world_.loads();
    if (!host_.windowed || host_.hidden) return;  // tests: no screen
    if (pendingLoad_.empty() && loadingAlpha_ <= 0) loadingZone_ = world_.name.value_or("");
    loadingAlpha_ = 1;
    loadingSettled_ = 0;
  }
  if (!pendingLoad_.empty() || loadingAlpha_ <= 0) return;
  if (!host_.renderer.zoneSettled()) {
    loadingSettled_ = 0;
    return;
  }
  loadingSettled_ += dt;
  if (loadingSettled_ > kLoadingHold) loadingAlpha_ = std::max(0.0, loadingAlpha_ - dt / kLoadingFade);
}

std::optional<Cell> Game::pickAt(double sx, double sy, Vec3* hit) const {
  const auto [w, h] = host_.targetSize();
  const double aspect = h ? static_cast<double>(w) / h : 1.0;
  const auto lifted = [this](int x, int y, int z) { return lift_.liftedAt(x, y, z); };
  if (editor_.on()) {
    return pickTile(world_, editor_.fly.position, editor_.fly.rayThrough(sx * 2 - 1, 1 - sy * 2, aspect), 400, lifted, hit);
  }
  return pickTile(world_, rig_.eye(), rig_.rayThrough(sx * 2 - 1, 1 - sy * 2, aspect), 400, lifted, hit);
}

std::optional<GridSpot> Game::pickSpotAt(double sx, double sy) const {
  Vec3 hit;
  if (!pickAt(sx, sy, &hit)) return std::nullopt;
  return spotAt(world_, hit, Player::kId);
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

void Game::traceBody(const RigDraw& d) {
  static int frame = 0;
  const Rig& rig = *d.rig;
  const std::vector<Mat4> bones = boneMatrices(rig, d.pose);
  const GaitState& g = body_.gait();
  bodyTrace_ << std::format("{},{:.5f},{:.4f},{:.4f},{:.4f},{:.4f},{:d},{:d},{:d}", frame++, lastDt_, g.speed, g.weight, g.phase,
                            body_.yaw(), g.feet[0].down, g.feet[1].down, g.settled);
  const auto put = [&](const Vec3& p) {
    const auto w = d.place.apply(p.x, p.y, p.z);
    bodyTrace_ << std::format(",{:.5f},{:.5f},{:.5f}", w[0], w[1], w[2]);
  };
  put({0, 0, 0});
  for (const char* j : {"Torso", "Chest", "Head", "Hand_R", "Hand_L", "LowerLeg_R", "LowerLeg_L", "Foot_R", "Foot_L"}) {
    const int b = rig.bone(j);
    put(b >= 0 ? posedPoint(rig, b, rig.bones[b].pivot, bones) : Vec3{});
  }
  bodyTrace_ << "\n";
  if (--bodyTraceFrames_ == 0) bodyTrace_.close();
}

// Two fingers pinch the explore camera's zoom (the wheel's on phones). SDL
// already made the first finger a tap, which set off a walk: a second stops
// it, and nothing taps until both are up.
void Game::fingerEvent(const SDL_Event& e) {
  int ww = 0, wh = 0;
  SDL_GetWindowSize(host_.window, &ww, &wh);
  const float px = e.tfinger.x * ww, py = e.tfinger.y * wh;
  const auto it = std::find_if(fingers_.begin(), fingers_.end(), [&](const Finger& f) { return f.id == e.tfinger.fingerID; });
  const auto span = [this] { return std::hypot(fingers_[0].x - fingers_[1].x, fingers_[0].y - fingers_[1].y); };
  switch (e.type) {
    case SDL_EVENT_FINGER_DOWN:
      if (it != fingers_.end() || host_.devui.consoleOpen() ||
          (touchButtons_.getBool() && (host_.devui.overTouchButtons(px, py) || panel_.covers(px, py)))) {
        break;
      }
      fingers_.push_back({e.tfinger.fingerID, px, py});
      if (fingers_.size() == 2) {
        pinching_ = true;
        pinchSpan_ = span();
        player_.mouseHeld = false;
        player_.pop = 0;
        std::deque<GridSpot>& path = player_.character.path;
        if (path.size() > 1) path.resize(1);  // the step it's on finished, then still
      }
      break;
    case SDL_EVENT_FINGER_MOTION:
      if (it == fingers_.end()) break;
      it->x = px, it->y = py;
      if (fingers_.size() >= 2 && it - fingers_.begin() < 2) {
        const double now = span();
        if (pinchSpan_ > 1 && now > 1) rig_.pinch(now / pinchSpan_);
        pinchSpan_ = now;
      }
      break;
    default:  // up or cancelled
      if (it == fingers_.end()) break;
      fingers_.erase(it);
      pinchSpan_ = fingers_.size() >= 2 ? span() : 0;
      if (fingers_.empty()) pinching_ = false;
      break;
  }
}

void Game::handleEvent(const SDL_Event& e) {
  DevUi& devui = host_.devui;
  SDL_Window* window = host_.window;
  // F1 and F2 open and close the side panel (F1 the editor); while the editor's
  // on, it takes the mouse and keys.
  if (panel_.handleEvent(e)) return;
  if (editor_.on()) {
    editor_.handleEvent(e);
    return;
  }
  switch (e.type) {
    case SDL_EVENT_FINGER_DOWN:
    case SDL_EVENT_FINGER_MOTION:
    case SDL_EVENT_FINGER_UP:
    case SDL_EVENT_FINGER_CANCELED:
      fingerEvent(e);
      break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN: {
      if (e.button.which == SDL_TOUCH_MOUSEID && pinching_) break;  // a pinch's finger taps nothing
      if (e.button.button == SDL_BUTTON_RIGHT && placingLights() && !devui.wantsMouse() &&
          !panel_.covers(e.button.x, e.button.y)) {
        int w = 0, h = 0;
        SDL_GetWindowSize(window, &w, &h);
        if (w > 0 && h > 0) log::info("{}", lightTool_.removeAt(e.button.x / w, e.button.y / h));
        break;
      }
      // A finger leaves no hover, so ImGui's "wants the mouse" is still last tap's
      // (on a button): a touch is the UI's only on the buttons, or with the console open.
      if (e.button.button != SDL_BUTTON_LEFT ||
          !(e.button.which == SDL_TOUCH_MOUSEID && !devui.consoleOpen() ? true : !devui.wantsMouse()) ||
          (touchButtons_.getBool() &&
           (devui.overTouchButtons(e.button.x, e.button.y) || panel_.covers(e.button.x, e.button.y)))) {
        break;
      }
      int ww = 0, wh = 0;
      SDL_GetWindowSize(window, &ww, &wh);
      if (placingLights() && panel_.covers(e.button.x, e.button.y)) break;  // the pointer only just got there
      if (placingLights()) {  // a light goes there (or the one there is picked), instead of a walk
        if (ww > 0 && wh > 0) log::info("{}", lightTool_.press(e.button.x / ww, e.button.y / wh));
        break;
      }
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
      touchPointer_ = e.button.which == SDL_TOUCH_MOUSEID;
      heldRepathAt_ = SDL_GetTicks() + kHeldRepathMs;
      if (ww > 0 && wh > 0) player_.clickAt(e.button.x / ww, e.button.y / wh, player_.clickRun);
      break;
    }
    case SDL_EVENT_MOUSE_BUTTON_UP:
      if (e.button.button == SDL_BUTTON_LEFT) player_.mouseHeld = false;
      break;
    case SDL_EVENT_MOUSE_WHEEL:  // the explore camera's zoom: up closer
      if (!devui.wantsMouse()) rig_.zoom = std::clamp(rig_.zoom + e.wheel.y * zoomStep_->getFloat(), 0.0, 1.0);
      break;
    case SDL_EVENT_MOUSE_MOTION:
      player_.hoverPoint.reset();
      touchPointer_ = e.motion.which == SDL_TOUCH_MOUSEID;
      break;
    case SDL_EVENT_KEY_DOWN:
      // Typing in the console (or any text field) takes the keys.
      if (e.key.repeat || devui.wantsKeyboard()) break;
      // Q/E turn the camera a quarter (as WebBXB's do).
      if (e.key.scancode == SDL_SCANCODE_Q) rig_.turn(1);
      if (e.key.scancode == SDL_SCANCODE_E) rig_.turn(-1);
      // T lights or puts out the player's torch.
      if (e.key.scancode == SDL_SCANCODE_T) torches_.holding = !torches_.holding;
      // C opens and closes the character screen, Shift+C the sheet that rolls.
      if (e.key.scancode == SDL_SCANCODE_C) {
        bool& open = e.key.mod & SDL_KMOD_SHIFT ? sheets_.window : sheets_.screen;
        open = !open;
      }
      // F uses what's in reach (the prompt over it), else casts the chosen
      // cloud spell on the tile under the pointer; Shift+F clears the smoke.
      if (e.key.scancode == SDL_SCANCODE_F) {
        if (!(e.key.mod & SDL_KMOD_SHIFT) && (exitHere() || interactions_.target())) {
          use();
        } else if (e.key.mod & SDL_KMOD_SHIFT) {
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
  updateLoading(0);  // a load the console just ran: the screen up this frame
  if (views_.any()) {  // under the panel and the editor's cursor
    int ww = 0, wh = 0;
    SDL_GetWindowSize(host_.window, &ww, &wh);
    const auto [w, h] = host_.targetSize();
    const double aspect = h ? static_cast<double>(w) / h : 1.0;
    const Mat4 vp = editor_.on() ? editor_.fly.viewProjection(aspect) : rig_.viewProjection(aspect);
    std::vector<const Character*> shown;
    if (player_.present) shown.push_back(&player_.character);
    npcs_.show(shown);
    views_.draw(devui, vp, static_cast<float>(ww), static_cast<float>(wh), shown);
  }
  // On phones the Use button, while there's something in reach (outlined).
  // Standing on an exit: the way on, offered (F; the Use button reads Exit on phones).
  const bool onExit = exitHere() && !editor_.on() && !devui.consoleOpen();
  if (onExit && !touchButtons_.getBool()) devui.drawPrompt("F", "to exit");
  if (touchButtons_.getBool() &&
      devui.drawUseButton(onExit ? "Exit" : interactions_.target() && !editor_.on() ? "Use" : "")) {
    use();
  }
  if (loadingAlpha_ > 0) {
    devui.drawLoading(loadingZone_, static_cast<float>(loadingAlpha_));
    if (!pendingLoad_.empty()) ++loadingShown_;
  }
  if (placingLights()) {
    const auto [w, h] = host_.targetSize();
    lightTool_.drawUi(rig_.viewProjection(h ? static_cast<double>(w) / h : 1.0),
                      !touchPointer_ && SDL_GetMouseFocus() == host_.window && !devui.wantsMouse() ? mousePoint() : std::nullopt);
  }
  panel_.draw([this] { editor_.drawPanel(icons_, art_.terrain(), art_.terrainGeneration()); });
  editor_.drawUi();
  if (!editor_.on()) {
    sheets_.drawScreen(devui);
    sheets_.draw();
  }
  if (touchButtons_.getBool()) {
    const char tapped = devui.drawTouchButtons(smoke_.armed(), torches_.holding, panel_.open() ? panel_.right() : 0);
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
  // An exit's zone, once its loading screen has been drawn in a frame before this one (so it's on screen).
  if (!pendingLoad_.empty() && loadingShown_ >= 2) {
    const std::string zone = std::exchange(pendingLoad_, {});
    host_.console.exec("load " + zone);
  }
  // The art again if a file changed (twice a second).
  if (art_.watching() && frame % 30 == 0) {
    if (art_.terrainChanged()) art_.loadTerrain();
    if (models_.filesChanged()) models_.load();
    if (art_.spritesChanged()) art_.loadSprites();
    icons_.checkFiles();
    effects_.checkFiles();
  }
  if (frame % 30 == 0 && art_.rigChanged()) art_.loadRig();  // player_rig set, or its file saved
  if (world_.loads() != rigLoads_) {
    rigLoads_ = world_.loads();
    smoke_.clear();  // its cells were the last zone's
    editor_.zoneLoaded();
    lightTool_.zoneLoaded();
    player_.remove();
    const std::string spawnName = std::exchange(exitSpawn_, "start");
    if (const Spawn* start = world_.spawn(spawnName)) {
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
  // Held, the button paths to the tile under the pointer as it moves - a
  // few times a second, not every frame (a long path's search is the cost).
  if (windowed && player_.mouseHeld && !devui.wantsMouse() && !editor_.on() && SDL_GetTicks() >= heldRepathAt_) {
    heldRepathAt_ = SDL_GetTicks() + kHeldRepathMs;
    if (const auto p = mousePoint()) player_.clickAt(p->first, p->second, player_.clickRun, true);
  }
  const double dt = std::min(frameSeconds, 0.1);
  updateLoading(dt);
  // The editor flies the camera; the player takes no keys.
  if (windowed && !editor_.looking && SDL_GetWindowRelativeMouseMode(host_.window)) {
    SDL_SetWindowRelativeMouseMode(host_.window, false);
  }
  if (editor_.on()) {
    editor_.update(dt);
    keys = WalkKeys{};
  }
  const bool follow = following();
  player_.begin(keys, rig_.settledHeading(), follow && !editor_.on());  // the editor holds the player still
  npcs_.begin(!editor_.on());
  ticks_.advance(frameSeconds * timeScale_.getFloat());
  player_.end(ticks_.alpha());
  lastDt_ = dt * timeScale_.getFloat();
  if (player_.present) {
    body_.setHolding(torches_.holding && art_.torch());
    body_.update(player_.character, lastDt_, art_.rig());
    effects_.update(player_.character, art_.rig() ? &body_.gait() : nullptr, lastDt_);
  }
  npcs_.end(ticks_.alpha(), lastDt_, art_);
  // Following, the pivot eases after the player as WebBXB's does; free cam, WASD flies it.
  rig_.close = {camClose_[0]->getFloat(), camClose_[1]->getFloat(), camClose_[2]->getFloat(), camClose_[3]->getFloat(),
                camClose_[4]->getFloat()};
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
  const double settled = rig_.settledHeading(), pitch = rig_.target().pitch;
  view.forward = Vec3{-std::sin(settled) * std::cos(pitch), -std::sin(pitch), -std::cos(settled) * std::cos(pitch)};
  view.heading = rig_.heading;
  if (editor_.on()) {
    view.viewProjection = editor_.fly.viewProjection(aspect);
    view.forward = editor_.fly.forward();
    view.heading = editor_.fly.yaw;
  }
  // The hover border: the click's pop, else the pointer's - round the whole tile of the Grid cell there.
  player_.pop = std::max(0.0, player_.pop - dt * 4);
  std::optional<std::pair<double, double>> pointer = player_.hoverPoint;
  // A finger leaves the mouse where it lifted: no hover from it (the border would stay on that bit of the screen).
  if (!pointer && host_.windowed && !touchPointer_ && !placingLights() && SDL_GetMouseFocus() == host_.window && !host_.devui.wantsMouse()) {
    pointer = mousePoint();
  }
  const std::optional<GridSpot> hovered = player_.pop > 0             ? std::optional<GridSpot>(player_.popSpot)
                                          : pointer && following() ? pickSpotAt(pointer->first, pointer->second)
                                                                   : std::nullopt;
  const std::optional<Cell> hoveredTile = hovered ? std::optional<Cell>(spotTile(*hovered)) : std::nullopt;
  if (hoveredTile && world_.block(hoveredTile->x, hoveredTile->y, hoveredTile->z)) {
    constexpr double kHalf = 0.475;  // of a block: WebBXB's 0.95 across
    TileMarker m;
    m.centre = {hoveredTile->x * kBlockMetres, 0, hoveredTile->z * kBlockMetres};
    m.heights = outlineHeights(world_, *hoveredTile, kHalf);
    m.half = kHalf * kBlockMetres * (1 + std::sin(player_.pop * std::numbers::pi) * 0.15);
    m.colour = player_.pop > 0 ? Vec3{1, 1, 0} : Vec3{0, 0.246, 1};  // 0xffff00, 0x0088ff
    view.marker = m;
  }
  // A clicked walk shown, as BG3 does: its destination tile's border and the
  // path still to walk as a line on the ground, pale cyan, from clear of the
  // player's feet to the border's edge, its opacity pulsing 50-85% a second.
  if (player_.present && !bob.path.empty() && !editor_.on()) {
    const Cell goal = spotTile(bob.path.back());
    constexpr double kHalf = 0.475;  // of a block, as the hover border
    const double half = kHalf * kBlockMetres, cx = goal.x * kBlockMetres, cz = goal.z * kBlockMetres;
    if (player_.pop <= 0 && !(hoveredTile && *hoveredTile == goal) && world_.block(goal.x, goal.y, goal.z)) {
      TileMarker m;
      m.centre = {cx, 0, cz};
      m.heights = outlineHeights(world_, goal, kHalf);
      m.half = half;
      m.colour = view.pathColour;
      view.goal = m;
    }
    const auto inGoal = [&](const Vec3& p) { return std::abs(p.x - cx) <= half && std::abs(p.z - cz) <= half; };
    const std::vector<Vec3> line = pathOnGround(world_, bob.walker, bob.path);
    constexpr double kClear = 0.35;  // metres: none under the player's feet
    double walked = 0;
    for (size_t i = 0; i + 1 < line.size(); ++i) {
      Vec3 a = line[i], b = line[i + 1];
      const double len = std::hypot(b.x - a.x, b.z - a.z);
      if (walked + len <= kClear) {
        walked += len;
        continue;
      }
      if (walked < kClear) a = a + (b - a) * ((kClear - walked) / len);  // starts clear of the feet
      walked += len;
      if (inGoal(a)) break;
      bool ends = false;
      if (inGoal(b)) {  // to the border's edge: where the piece crosses it
        double lo = 0, hi = 1;
        for (int k = 0; k < 12; ++k) (inGoal(a + (b - a) * ((lo + hi) / 2)) ? hi : lo) = (lo + hi) / 2;
        b = a + (b - a) * lo;
        ends = true;
      }
      if (view.pathLine.empty()) view.pathLine.push_back(a);
      // One piece a straight run: a point the line goes on through, the
      // same way and level, is dropped (a long path, far fewer draws).
      const size_t n = view.pathLine.size();
      if (n >= 2) {
        const Vec3 &p = view.pathLine[n - 2], &q = view.pathLine[n - 1];
        const double cross = (q.x - p.x) * (b.z - q.z) - (q.z - p.z) * (b.x - q.x);
        const double dot = (q.x - p.x) * (b.x - q.x) + (q.z - p.z) * (b.z - q.z);
        if (std::abs(cross) < 1e-9 && dot > 0 && std::abs(q.y - p.y) < 1e-6 && std::abs(b.y - q.y) < 1e-6) {
          view.pathLine.back() = b;
          if (ends) break;
          continue;
        }
      }
      view.pathLine.push_back(b);
      if (ends) break;
    }
    const double t = SDL_GetTicks() / 1000.0;
    view.pathAlpha = 0.5 + 0.35 * (0.5 + 0.5 * std::sin(t * 2 * std::numbers::pi));
  }
  // The sky's light: the sun, or the moon at night, in the one slot the shading reads.
  {
    const Vec3 eye = editor_.on() ? editor_.fly.position : rig_.eye();
    const double focus = editor_.on() ? 0 : rig_.distance;
    Vec3 lo{-200, 0, -200}, hi{200, 64, 200};
    if (world_.bounds) {
      const auto& b = *world_.bounds;
      lo = Vec3{static_cast<double>(b[0]), 0, static_cast<double>(b[2])} * kBlockMetres;
      hi = Vec3{static_cast<double>(b[1] + 1), 48, static_cast<double>(b[3] + 1)} * kBlockMetres;
    }
    view.sky = sky_.update(sunForHour(worldClock_.hour(ticks_.alpha())), eye, focus, lo, hi);
    view.eye = eye;
    view.sunDir = view.sky.lightDir;
    view.tick = ticks_.tick();
    view.sun = view.sky.light;
    view.ambient = view.sky.ambient;
  }
  view.lampLight = torchLight_.getFloat();
  view.lampLightField = torchLightField_.getFloat();
  view.skyOcclusion = skyOcclusion_.getBool();
  const std::string& skyView = skyView_.getString();
  view.skyView = skyView == "sky" ? 1 : skyView == "ao" ? 2 : skyView == "ground" ? 3 : 0;
  const double windAngle = world_.wind.heading * std::numbers::pi / 180;
  view.wind = {std::cos(windAngle), 0, std::sin(windAngle)};
  view.windStrength = world_.wind.strength;
  if (player_.present && !editor_.on()) view.focus = bob.walker.position + Vec3{0, 0.9, 0};
  // The quarter the sun looks from, as a camera turn: its shadow cards show that row.
  std::optional<Vec3> heldFlame;  // the held torch's flame, when the rig holds one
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
      s.hidden = art_.rig() != nullptr;  // the rig stands there and casts with its boxes (render/rigs.h)
      view.sprites.push_back(s);
    }
    if (const Rig* rig = art_.rig()) {
      view.rigs.push_back(body_.draw(*rig));
      if (bodyTraceFrames_ > 0) traceBody(view.rigs.back());
      // The torch in his right hand, its light at its flame.
      if (torches_.holding && art_.torch()) {
        if (const std::optional<RigDraw> t = body_.held(*rig, *art_.torch())) {
          view.rigs.push_back(*t);
          heldFlame = Body::heldLight(*t);
        }
      }
    }
  }
  npcs_.draw(art_, view.rigs);
  // The interior round the player: found again when it moves a Grid column or the world changes.
  const bool interiors = interiorsOn_.getBool() && player_.present && !player_.freeCam && !editor_.on();
  const std::optional<Cell> cell = interiors ? std::optional<Cell>(interiorCell(bob.walker.position)) : std::nullopt;
  {
    HITCH_SCOPE("game: interior");
    renderer.setInterior(
        lift_.update(world_, cell, interiorSpot(bob.walker.position), rig_.heading, interiorDark_.getFloat(), dt));
  }
  // The smoke round the bodies in it (the player's turned silhouette), on its clock.
  SmokeCells bodies;
  if (player_.present && !art_.profile().radii.empty()) profileCells(art_.profile(), bob.walker.position, bodies);
  {
    HITCH_SCOPE("game: smoke");
    smoke_.update(bodies);
  }
  std::optional<Light> carried;
  if (player_.present && torches_.holding) {
    carried = torchHeld(bob.walker.position, bob.facing);
    if (heldFlame) carried->at = *heldFlame;  // the rig's torch: at its flame
  }
  torches_.lights.setCarried(carried);
  if (models_.zoneChanged()) models_.place();
  interactions_.update(player_.present && !editor_.on() && !player_.freeCam
                   ? std::optional<Vec3>(bob.walker.position + Vec3{0, kChestHeight, 0})
                   : std::nullopt);
  view.outline = interactions_.outline(dt);
  if (view.outline) view.outline->eye = rig_.eye();
  renderer.setLights(&torches_.lights);
  effects_.scene();
  renderer.setScene(&world_, view);
}

}  // namespace bxbe
