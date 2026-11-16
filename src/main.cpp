// --- BoxBlade: the program on BXBE ---
//
// A00//04: the window (or --headless), the hardware check, the tier and the
// device; the console, cvars and modules; the renderer under the dev UI; the
// control channel, screenshots, RenderDoc captures and Tracy traces.
// Options come first, then console lines:
//   --frames N        run N frames, then exit
//   --headless        no window: draw offscreen (screenshots), no dev UI
//   --size WxH        the offscreen size for --headless (1280x720)
//   --hidden          a window that isn't shown (tests that need the dev UI)
//   --renderdoc       load RenderDoc, so `capture` can save frames
//   --tier a|b|c      the tier for this run (A hardware RT, B software, C neither); never saved
//   --store DIR       where the tier, the config, the crash guard and the log live
//   --validation / --no-validation   (on by default in debug builds)
//   +set gi 0 +exec bench.cfg ...    console lines, run once the game is up
// Exit codes: 0 fine, 1 failed to start, 2 bad arguments, 3 validation errors.
#include <volk.h>
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#ifdef __ANDROID__
#include <SDL3/SDL_main.h>  // main becomes SDL_main, which SDL's Java activity calls
#endif

#include <array>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <ctime>
#include <deque>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <tracy/Tracy.hpp>

#include "engine/caps.h"
#include "engine/console.h"
#include "engine/control.h"
#include "engine/cvar.h"
#include "engine/devui.h"
#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/module.h"
#include "engine/offscreen.h"
#include "engine/perf.h"
#include "engine/perfhint.h"
#include "engine/renderdoc.h"
#include "engine/renderer.h"
#include "engine/render/camera.h"
#include "engine/render/sky.h"
#include "engine/render/sprites.h"
#include "engine/render/textures.h"
#include "engine/sim/clock.h"
#include "engine/store.h"
#include "engine/swapchain.h"
#include "engine/tier.h"
#include "engine/world/world.h"
#include "engine/world/character.h"
#include "engine/world/ground.h"
#include "engine/world/interior.h"
#include "engine/world/movement.h"
#include "engine/world/lights.h"
#include "engine/world/model.h"
#include "engine/world/smoke.h"
#include "engine/world/world_commands.h"
#include "version.h"

namespace {

using namespace bxbe;

#ifdef BXBE_DEV
constexpr bool kDevBuild = true;
#else
constexpr bool kDevBuild = false;
#endif

struct Args {
  long long frames = -1;
  bool headless = false;
  uint32_t width = 1280, height = 720;
  bool hidden = false;
  bool renderdoc = false;
  std::optional<Tier> tier;
  std::optional<std::string_view> store;
  std::optional<std::string_view> assets;  // the art's folder, in place of the usual one
#ifdef NDEBUG
  bool validation = false;
#else
  bool validation = true;
#endif
  std::vector<std::string> consoleLines;  // from the + arguments
};

std::filesystem::path utf8Path(std::string_view s) {
  return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

std::optional<Args> parseArgs(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg = argv[i];
    if (arg.starts_with("+")) {  // the rest is console lines
      a.consoleLines = Console::fromCommandLine(std::vector<std::string>(argv + i, argv + argc));
      break;
    }
    auto value = [&]() -> std::optional<std::string_view> {
      if (i + 1 >= argc) return std::nullopt;
      return std::string_view(argv[++i]);
    };
    if (arg == "--frames") {
      auto v = value();
      if (!v || std::from_chars(v->data(), v->data() + v->size(), a.frames).ec != std::errc{} || a.frames < 0) {
        log::error("--frames takes a count");
        return std::nullopt;
      }
    } else if (arg == "--headless") {
      a.headless = true;
    } else if (arg == "--size") {
      auto v = value();
      const size_t x = v ? v->find('x') : std::string_view::npos;
      const bool ok = x != std::string_view::npos &&
                      std::from_chars(v->data(), v->data() + x, a.width).ec == std::errc{} &&
                      std::from_chars(v->data() + x + 1, v->data() + v->size(), a.height).ec == std::errc{} &&
                      a.width >= 16 && a.height >= 16 && a.width <= 8192 && a.height <= 8192;
      if (!ok) {
        log::error("--size takes WxH, e.g. 1920x1080");
        return std::nullopt;
      }
    } else if (arg == "--hidden") {
      a.hidden = true;
    } else if (arg == "--renderdoc") {
      a.renderdoc = true;
    } else if (arg == "--tier") {
      auto v = value();
      a.tier = v ? parseTier(*v) : std::nullopt;
      if (!a.tier) {
        log::error("--tier takes a, b or c");
        return std::nullopt;
      }
    } else if (arg == "--store") {
      a.store = value();
      if (!a.store) {
        log::error("--store takes a directory");
        return std::nullopt;
      }
    } else if (arg == "--assets") {
      a.assets = value();
      if (!a.assets) {
        log::error("--assets takes a directory");
        return std::nullopt;
      }
    } else if (arg == "--validation") {
      a.validation = true;
    } else if (arg == "--no-validation") {
      a.validation = false;
    } else {
      log::error("unknown argument {}", arg);
      return std::nullopt;
    }
  }
  return a;
}

// For file names: 20261114-151303, in local time. (Not std::chrono's time
// zones: Android's C++ library has no time zone database.)
std::string localStamp() {
  const std::time_t now = std::time(nullptr);
  std::tm t{};
#ifdef _WIN32
  localtime_s(&t, &now);
#else
  localtime_r(&now, &t);
#endif
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", &t);
  return buf;
}

// Where the shaders, levels and art are: beside the program, or on Android
// the APK's copied out (unpackApk). Set in main.
std::filesystem::path g_programDir;

#ifdef __ANDROID__
// The APK's assets - shaders/, levels/, assets/, listed in files.txt after a
// stamp line - copied to internal storage when the build changes, so the
// rest reads them as ordinary files.
std::filesystem::path unpackApk() {
  const char* internal = SDL_GetAndroidInternalStoragePath();
  const std::filesystem::path dir = utf8Path(internal ? internal : ".") / "apk";
  size_t size = 0;
  void* list = SDL_LoadFile("files.txt", &size);
  if (!list) {
    log::error("the APK has no files.txt: {}", SDL_GetError());
    return dir;
  }
  const std::string text(static_cast<const char*>(list), size);
  SDL_free(list);
  {
    std::ifstream old(dir / "files.txt", std::ios::binary);
    const std::string last((std::istreambuf_iterator<char>(old)), std::istreambuf_iterator<char>());
    if (last == text) return dir;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  size_t count = 0, start = text.find('\n');  // the first line is the stamp
  while (start != std::string::npos && start + 1 < text.size()) {
    const size_t end = text.find('\n', start + 1);
    std::string name = text.substr(start + 1, end == std::string::npos ? std::string::npos : end - start - 1);
    start = end;
    if (!name.empty() && name.back() == '\r') name.pop_back();
    if (name.empty()) continue;
    void* data = SDL_LoadFile(name.c_str(), &size);
    if (!data) {
      log::warn("APK: can't read {}: {}", name, SDL_GetError());
      continue;
    }
    const std::filesystem::path file = dir / utf8Path(name);
    std::filesystem::create_directories(file.parent_path(), ec);
    std::ofstream(file, std::ios::binary).write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    SDL_free(data);
    ++count;
  }
  std::ofstream(dir / "files.txt", std::ios::binary) << text;
  log::info("APK: unpacked {} files to {}", count, dir.string());
  return dir;
}
#endif

std::string joined(const std::vector<std::string>& words) {
  std::string out;
  for (size_t i = 0; i < words.size(); ++i) out += (i ? ", " : "") + words[i];
  return out;
}

// The version label, bottom right, as a module: off means none (perf_graph
// has the rest: fps, the device and tier, the GPU's passes).
class OverlayModule : public Module {
 public:
  std::string_view name() const override { return "overlay"; }
  std::string_view help() const override { return "the version label, bottom right"; }
  std::string_view fallback() const override { return "no label"; }
#ifdef NDEBUG
  bool onByDefault() const override { return false; }
#else
  bool onByDefault() const override { return true; }
#endif
};

// The built shaders sit next to the program. Dev builds also know the source
// folder and slangc, for hot reload; shipped builds don't.
ShaderLibrary::Paths shaderPaths() {
  ShaderLibrary::Paths p;
  p.spirvDir = g_programDir / "shaders";
#ifdef BXBE_DEV
  p.sourceDir = BXBE_SHADER_SOURCE_DIR;
  p.slangc = BXBE_SLANGC;
  std::error_code ec;
  if (!std::filesystem::exists(p.sourceDir, ec) || !std::filesystem::exists(p.slangc, ec)) p.sourceDir.clear();
#endif
  return p;
}

// Everything the GPU side owns, rebuilt together when the tier changes.
// Windowed: the swapchain and the dev UI. Headless: an offscreen target only.
struct GpuStack {
  Gpu& gpu;
  Swapchain* swapchain;      // null headless
  OffscreenTarget* offscreen;  // null windowed
  DevUi* devui;              // null headless
  ModuleRegistry& modules;
  Renderer& renderer;
  ShaderLibrary::Paths shaderPaths;
  std::filesystem::path storeDir;
  VkSurfaceKHR surface;
  size_t device;

  RenderTarget& target() { return swapchain ? static_cast<RenderTarget&>(*swapchain) : *offscreen; }

  bool build(Tier tier, uint32_t w, uint32_t h) {
    if (!gpu.createDevice(device, tier)) return false;
    if (swapchain ? !swapchain->create(gpu, surface, w, h) : !offscreen->create(gpu, w, h)) return false;
    if (devui && !devui->initGpu(gpu, target())) return false;
    if (!renderer.create(gpu, target(), shaderPaths, storeDir)) return false;
    modules.resolve(tier, gpu.caps);
    return true;
  }
  void tearDown() {
    modules.disableAll();
    if (gpu.device) vkDeviceWaitIdle(gpu.device);
    renderer.destroy();
    if (devui) devui->shutdownGpu();
    target().destroy();
    gpu.destroyDevice();
  }
};

int run(const Args& args, const Store& store) {
  log::info("BXBE {}{}", VERSION, args.headless ? ", headless" : "");
  const bool crashed = store.beginSession();
  if (crashed) log::warn("the last run didn't exit cleanly");
  const bool windowed = !args.headless;

  // Cvars, commands and modules exist before the config is read.
  CvarRegistry cvars;
  Console console(cvars);
  console.scriptDir = store.dir();
  // The world: empty until a zone loads (load dev_level).
  World world;
  addWorldCommands(console, world, {store.dir() / "levels", g_programDir / "levels"});
  // The zone loaded at start, before the command line's + lines (which can
  // load another); empty for none.
  Cvar& startZone = cvars.addString("start_zone", "dev_level", "the zone loaded at start (empty: none)");
  // Game time (sim/clock.h): 60 Hz ticks, and the world clock's hour. The day
  // cycle starts stopped, as WebBXB's does. Headless, each frame is one tick
  // (times timescale), so a run comes out the same every time.
  // The camera (render/camera.h): free cam until there's a character. A zone
  // that loads puts its pivot on the zone's start.
  CameraRig rig;
  uint64_t rigLoads = 0;
  // The player's character (world/character.h): spawned on a zone's start
  // once there are sprites for it, walked by WASD, followed by the camera.
  // Free cam flies the pivot instead.
  constexpr EntityId kPlayerId = 1;
  Character player;
  bool hasPlayer = false;
  bool freeCam = false;
  // The editor (F1, `editor`): the fly cam, and the player left standing.
  bool editorMode = false, flyLooking = false;
  FlyCam fly;
  // Interiors (world/interior.h): under a roof, the roof and the walls facing
  // the camera lift away and outside the building darkens. Clicks pass
  // through what's lifted.
  std::optional<Interior> interior;
  std::optional<Cell> interiorAt;
  uint64_t interiorWorld = UINT64_MAX;
  double underRoof = 0, outside = 0;  // seconds under it; how dark outside has eased in
  Cell maskAt = maskOrigin({0, 0, 0});
  std::unordered_map<int, double> lifting;
  std::vector<uint8_t> liftMask(static_cast<size_t>(kInteriorDims[0]) * kInteriorDims[1] * kInteriorDims[2] +
                                static_cast<size_t>(kInteriorDims[0]) * kInteriorDims[2]);
  std::vector<std::array<int, 2>> insideCols;  // kept while the dark eases out
  std::vector<std::array<int, 3>> interiorCells;  // world cells this room's roof and walls take
  std::vector<std::array<int, 3>> liftable;       // and the last room's, until they've grown back
  uint64_t liftRevision = 1, liftableRevision = 1;
  std::unordered_map<int, double> liftTargets;  // this frame's, kept while nothing they depend on changes
  int targetsFacing = -1;
  bool targetsLifted = false, liftSettled = false, liftingWasEmpty = true;
  auto liftedAt = [&](int x, int y, int z) {
    const int i = maskIndex(maskAt, x, y, z);
    const auto it = i >= 0 ? lifting.find(i) : lifting.end();
    return it != lifting.end() && it->second > 0.5;
  };
  auto standRig = [&](int x, int z, std::optional<int> level = std::nullopt) {
    const auto y = level && world.block(x, *level, z) ? level : columnTop(world, x, z);
    rig.pivot = y ? standPosition(world, {x, *y, z}) : Vec3{x * kBlockMetres, 0, z * kBlockMetres};
    if (y && hasPlayer) spawnCharacter(world, player, {x, *y, z}, kPlayerId);
  };
  console.addCommand("cam", "cam [turn <quarters> | at <x> <z> [y]]",
                     "the camera: where it looks, or turn it (Q/E) or stand its pivot (and the player) on a column, settled at once",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       int v[3] = {};
                       auto num = [](const std::string& s, int* r) {
                         const auto res = std::from_chars(s.data(), s.data() + s.size(), *r);
                         return res.ec == std::errc{} && res.ptr == s.data() + s.size();
                       };
                       if (a.size() == 3 && a[1] == "turn" && num(a[2], &v[0])) {
                         rig.rotationStep = v[0];
                       } else if ((a.size() == 4 || a.size() == 5) && a[1] == "at" && num(a[2], &v[0]) && num(a[3], &v[1])) {
                         standRig(v[0], v[1], a.size() == 5 && num(a[4], &v[2]) ? std::optional<int>(v[2]) : std::nullopt);
                       } else if (a.size() != 1) {
                         return out.fail("usage: cam [turn <quarters> | at <x> <z> [y]]");
                       }
                       if (a.size() > 1) rig.settle();
                       out.print(std::format("pivot {:.2f} {:.2f} {:.2f}, turn {} (heading {:.1f} deg), {:.1f} m at {:.1f} deg",
                                             rig.pivot.x, rig.pivot.y, rig.pivot.z, rig.rotationStep,
                                             rig.heading * 180 / std::numbers::pi, rig.distance,
                                             rig.pitch * 180 / std::numbers::pi));
                     });
  TickClock ticks;
  WorldClock worldClock(9);
  ticks.every(1, [&](double, int64_t) { worldClock.tick(); });
  // The player steps in the tick, as WebBXB's did (walking, paths, the ground),
  // with the keys the frame read; it's drawn between its last two tick
  // positions. capture() runs every tick, so a player that stops (free cam,
  // the editor) settles where it is.
  WalkKeys tickKeys;
  double tickHeading = 0;
  bool tickFollowing = false;
  TickSmoothing playerSmoothing({&player.walker.position});
  ticks.every(1, [&](double dt, int64_t) {
    playerSmoothing.capture();
    if (tickFollowing) updateCharacter(world, player, tickKeys, tickHeading, dt);
  });
  Cvar& timeScale = cvars.addFloat("timescale", 1, 0, 10, "game speed: real seconds to game seconds", CvarSession);
  Cvar& dayCycle = cvars.addBool("daycycle", false, "whether the world clock's hour moves");
  worldClock.running = dayCycle.getBool();
  dayCycle.onChange([&](Cvar& c) { worldClock.running = c.getBool(); });
  console.addCommand("time", "time [hour]", "the world clock: the day and hour, or set the hour (0-24)",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: time [hour]");
                       if (a.size() == 2) {
                         double h = 0;
                         const auto r = std::from_chars(a[1].data(), a[1].data() + a[1].size(), h);
                         if (r.ec != std::errc{} || r.ptr != a[1].data() + a[1].size()) return out.fail("usage: time [hour]");
                         worldClock.setHour(h);
                       }
                       const double h = worldClock.hour();
                       const int minutes = static_cast<int>(h * 60);
                       out.print(std::format("day {}, {:02}:{:02} (tick {}), the day cycle {}", worldClock.day(), minutes / 60,
                                             minutes % 60, ticks.tick(), worldClock.running ? "running" : "stopped"));
                     });
  ModuleRegistry modules(cvars);
  modules.add(std::make_unique<OverlayModule>());
  // The frame time graph (engine/perf.h, WebBXB tools/perf.js): sampled every
  // frame, shown with perf_graph; `perf` prints the window's numbers (headless too).
  PerfGraph perfGraph;
  Cvar& perfGraphOn = cvars.addBool("perf_graph", kDevBuild,
                                    "the perf panel, top right: the frame time graph, device, tier and GPU passes");
  console.addCommand("perf", "perf [0|1|stats]",
                     "toggles the perf panel (or sets it); stats prints the last 3 s: fps, the CPU's sections, the wait, the GPU",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() == 2 && a[1] == "stats") return out.print(perfGraph.report());
                       if (a.size() > 2 || (a.size() == 2 && a[1] != "0" && a[1] != "1")) {
                         return out.fail("usage: perf [0|1|stats]");
                       }
                       perfGraphOn.set(a.size() == 2 ? a[1] : (perfGraphOn.getBool() ? "0" : "1"));
                       out.print(perfGraphOn.getBool() ? "perf panel on" : "perf panel off");
                     });
  DevUi devui;
  Renderer renderer(modules, [&devui](VkCommandBuffer cmd, const PassContext&) { devui.render(cmd); });
  Cvar& shaderWatch =
      cvars.addBool("shader_watch", true, "recompile shaders as their sources change (dev builds; reload does it by hand)");
  // Off headless (+set control 1 turns it on), so a test run can't take the open game's port.
  Cvar& controlOn = cvars.addBool("control", kDevBuild && windowed,
                                  "the control channel on 127.0.0.1, for bxbe-ctl (plan 7.2); off headless");
  Cvar& controlPort = cvars.addInt("control_port", kDefaultControlPort, 1024, 65535, "the control channel's port");
  Cvar& devuiTheme = cvars.addEnum("devui_theme", "faded", {"faded", "dark"},
                                   "the dev UI's look: faded grey-blue, or ImGui's dark");
  devuiTheme.onChange([&](Cvar& c) { devui.setTheme(c.getString() == "faded"); });

  // The art (render/textures.h, render/sprites.h): the terrain textures and
  // the player's sprite sheets, from --assets, else the source tree's assets
  // (dev builds), else the folder next to the program. Watched while
  // asset_watch is on, so a saved texture shows at once.
  const std::filesystem::path assetsDir = [&] {
    if (args.assets) return utf8Path(*args.assets);
#ifdef BXBE_ASSETS_SOURCE_DIR
    std::error_code ec;
    if (std::filesystem::exists(BXBE_ASSETS_SOURCE_DIR, ec)) return std::filesystem::path(BXBE_ASSETS_SOURCE_DIR);
#endif
    return g_programDir / "assets";
  }();
  const std::filesystem::path terrainDir = assetsDir / "textures" / "terrain";
  const std::filesystem::path charactersDir = assetsDir / "sprites" / "character";
  TerrainArt art;
  SpriteSet playerSprites;
  uint64_t artGeneration = 0, spriteGeneration = 0;
  std::string terrainStamp, spriteStamp;
  auto playerDir = [&]() -> std::filesystem::path {
    std::error_code ec;
    if (std::filesystem::is_directory(charactersDir / "Bob", ec)) return charactersDir / "Bob";
    std::vector<std::filesystem::path> dirs;
    for (const auto& e : std::filesystem::directory_iterator(charactersDir, ec)) {
      if (e.is_directory()) dirs.push_back(e.path());
    }
    std::sort(dirs.begin(), dirs.end());
    return dirs.empty() ? std::filesystem::path{} : dirs.front();
  };
  auto loadArt = [&] {
    art = loadTerrainArt(terrainDir);
    applyLooks(art);
    terrainStamp = folderStamp(terrainDir);
    for (const std::string& p : art.problems) log::warn("textures: {}", p);
    log::info("textures: {} layers from {}", art.layers - 1, terrainDir.string());
    renderer.setArt(&art, ++artGeneration);
  };
  // The player as a body in smoke (world/smoke.h): its idle frame facing the
  // camera, turned about its upright axis.
  SpriteProfile playerProfile;
  auto loadSprites = [&] {
    const auto dir = playerDir();
    playerSprites = dir.empty() ? SpriteSet{} : loadSpriteSet(dir);
    spriteStamp = dir.empty() ? std::string{} : bxbe::spriteStamp(dir);
    for (const std::string& p : playerSprites.problems) log::warn("sprites: {}", p);
    playerProfile = {};
    if (!playerSprites.empty()) {
      log::info("sprites: {}, {} animations, feet at row {}", playerSprites.name, playerSprites.anims.size(),
                playerSprites.feetRow);
      const SpriteAnim* idle = playerSprites.anim("idle");
      if (!idle) idle = &playerSprites.anims.front();
      const int row = idle->rows >= 4 ? lpcRow(kFaceS, 0) : 0;
      const size_t stride = static_cast<size_t>(playerSprites.width) * 4;
      const uint8_t* frame = playerSprites.rgba.data() +
                             static_cast<size_t>(idle->layer) * playerSprites.height * stride +
                             static_cast<size_t>(row) * kSpriteFrame * stride;
      const int rows = std::clamp(playerSprites.feetRow + 1, 1, kSpriteFrame);
      constexpr double kPixelMetres = 1.0 / 16;  // shaders/sprite.slang: 16 a metre
      playerProfile = silhouetteRadii(frame, kSpriteFrame, rows, static_cast<int>(stride), kSpriteFrame * kPixelMetres,
                                      rows * kPixelMetres);
    }
    renderer.setSprites(&playerSprites, ++spriteGeneration);
  };
  loadArt();
  loadSprites();
  Cvar& assetWatch = cvars.addBool("asset_watch", kDevBuild, "reload textures and sprites as their files change");
  Cvar& spriteFps = cvars.addFloat("sprite_fps", 8, 1, 30,
                                   "frames a second of sprite animations that animations.json (or the built-in idle's 2) doesn't set");
  console.addCommand("textures", "textures [reload]", "the terrain art: which materials have textures, and their looks",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() == 2 && a[1] == "reload") {
                         loadArt();
                         loadSprites();
                       } else if (a.size() != 1) {
                         return out.fail("usage: textures [reload]");
                       }
                       out.print(std::format("{} layers from {}; no art shows {}", art.layers - 1, terrainDir.string(),
                                             art.missingArt ? std::string(kMissingTexture) + ".png" : "white"));
                       for (size_t id = 0; id < art.materials.size(); ++id) {
                         const MaterialArt& m = art.materials[id];
                         if (!m.side) continue;
                         const char* look = m.look == Look::Opaque ? "opaque" : m.look == Look::Cutout ? "cut out" : "translucent";
                         out.print(std::format("  {}: {}{}{}", materialName(static_cast<MaterialId>(id)), look,
                                               m.top != m.side ? ", own top" : "", m.bottom != m.side ? ", own bottom" : ""));
                       }
                       for (const std::string& p : art.problems) out.print("  left out: " + p);
                     });
  // Keys held for a number of frames, for tests: hold d 30.
  WalkKeys heldKeys;
  long long heldFrames = 0;
  console.addCommand("hold", "hold <wasd keys> <frames>", "holds the movement keys for that many frames (tests)",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       long long frames = 0;
                       if (a.size() != 3 || std::from_chars(a[2].data(), a[2].data() + a[2].size(), frames).ec != std::errc{} ||
                           a[1].find_first_not_of("wasd") != std::string::npos) {
                         return out.fail("usage: hold <wasd keys> <frames>");
                       }
                       heldKeys = {a[1].find('w') != std::string::npos, a[1].find('a') != std::string::npos,
                                   a[1].find('s') != std::string::npos, a[1].find('d') != std::string::npos};
                       heldFrames = frames;
                     });
  console.addCommand("freecam", "freecam [0|1]", "fly the camera (WASD) instead of walking the player",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: freecam [0|1]");
                       freeCam = a.size() == 2 ? a[1] != "0" : !freeCam;
                       out.print(freeCam ? "free cam" : "following the player");
                     });
  auto setEditor = [&](bool on) {
    if (on && !editorMode) fly.lookFrom(rig.eye(), rig.pivot);  // from where the camera is
    if (!on) flyLooking = false;  // the frame lets the mouse go
    editorMode = on;
  };
  console.addCommand("editor", "editor [0|1]",
                     "the editor: a fly cam (hold the right button to look, WASD, Space/E up, Ctrl/Q down, Shift faster, "
                     "the wheel its speed); F1 in the window",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: editor [0|1]");
                       setEditor(a.size() == 2 ? a[1] != "0" : !editorMode);
                       out.print(editorMode ? "editor" : "playing");
                     });
  console.addCommand(
      "fly", "fly [at <x> <y> <z> [yaw pitch]] | fly speed <m/s>",
      "the editor's fly cam: alone, where it is; at puts it there (metres; degrees, yaw 0 looking north)",
      [&](const CommandArgs& a, CommandOutput& out) {
        const auto number = [](const std::string& t, double* v) {
          const auto res = std::from_chars(t.data(), t.data() + t.size(), *v);
          return res.ec == std::errc{} && res.ptr == t.data() + t.size();
        };
        constexpr double kDeg = std::numbers::pi / 180;
        if (a.size() == 3 && a[1] == "speed") {
          double v = 0;
          if (!number(a[2], &v) || v <= 0) return out.fail("usage: fly speed <m/s>");
          fly.speed = v;
        } else if (a.size() >= 5 && a[1] == "at") {
          double x = 0, y = 0, z = 0, yaw = fly.yaw / kDeg, pitch = fly.pitch / kDeg;
          if (!number(a[2], &x) || !number(a[3], &y) || !number(a[4], &z) || (a.size() >= 6 && !number(a[5], &yaw)) ||
              (a.size() == 7 && !number(a[6], &pitch)) || a.size() > 7) {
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
                              editorMode ? "" : " (editor off)"));
      });
  // Sprinting: toggled from the console or Shift held (a double click sprints a path, phones included).
  bool sprint = false;
  console.addCommand("sprint", "sprint [0|1]", "the player runs (kRunSpeed, the run animation) instead of walking",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: sprint [0|1]");
                       sprint = a.size() == 2 ? a[1] != "0" : !sprint;
                       out.print(sprint ? "sprinting" : "walking");
                     });
  // The player's animation: animName's, else walk, else the first there is.
  auto playerAnim = [&]() -> const SpriteAnim* {
    const SpriteAnim* anim = playerSprites.anim(animName(player));
    if (!anim) anim = playerSprites.anim("walk");
    if (!anim && !playerSprites.anims.empty()) anim = &playerSprites.anims.front();
    return anim;
  };
  static constexpr const char* kFacingNames[4] = {"N", "E", "S", "W"};
  console.addCommand("char", "char", "the player: where it stands, its facing and animation",
                     [&](const CommandArgs&, CommandOutput& out) {
                       if (!hasPlayer) return out.fail(playerSprites.empty() ? "no sprites for a player" : "no zone loaded");
                       const Walker& w = player.walker;
                       const char* doing = player.running ? "running" : player.moving ? "walking" : "standing";
                       out.print(std::format("{} at {:.2f} {:.2f} {:.2f} on cell {} {} {}, facing {}, {} ({:.2f} s), "
                                             "sprint {:.2f} ({:.1f} m/s)",
                                             playerSprites.name, w.position.x, w.position.y, w.position.z, w.at.x, w.at.y,
                                             w.at.z, kFacingNames[player.facing], doing, player.animTime, player.sprint,
                                             sprintSpeed(player.sprint)));
                       if (const SpriteAnim* anim = playerAnim()) {
                         const double fps = anim->fps > 0 ? anim->fps : spriteFps.getFloat();
                         out.print(std::format("  {}: frame {} of {}, {} fps", anim->name,
                                               animFrame(player.animTime, fps, anim->frames, anim->name == "walk"),
                                               anim->frames, fps));
                       }
                     });

#ifdef __ANDROID__
  constexpr bool kTouch = true;
#else
  constexpr bool kTouch = false;
#endif
  Cvar& interiorsOn = cvars.addBool("interiors", true, "under a roof, the roof and the walls facing the camera lift away");
  Cvar& interiorDark = cvars.addFloat("interior_dark", kOutsideDark, 0, 1, "how far outside the building darkens under a lifted roof");
  Cvar& torchLight = cvars.addFloat("torch_light", 1.2, 0, 8, "a light's bright light (dim is half of it), as the sun's 1.2");
  Cvar& touchButtons = cvars.addBool("touch_buttons", kTouch, "Q, E, Cast and the console key as buttons, bottom left (phones)");
  // The scene's resolution, a fraction of the picture's a side: phones start at half.
  Cvar& renderScale = cvars.addFloat("render_scale", kTouch ? 0.5 : 1.0, 0.25, 1.0,
                                     "the scene's resolution, a fraction of the screen's a side (0.5: a texel 2 x 2 pixels)");
  renderScale.onChange([&](Cvar& c) { renderer.setRenderScale(c.getFloat()); });
  Cvar& terrainSkip = cvars.addInt("terrain_skip", 0, 0, 31,
                                   "profiling: leave out parts of the terrain's shading (1 sprite shadows, 2 glass tint, "
                                   "4 box light, 8 textures, 16 the cards against lights only; add them), then read gpuprofile",
                                   CvarSession);
  terrainSkip.onChange([&](Cvar& c) { renderer.setTerrainSkip(static_cast<uint32_t>(c.getInt())); });

  const std::filesystem::path configFile = store.dir() / "config.cfg";
  if (std::filesystem::exists(configFile)) console.execFile(configFile);
  cvars.clearDirty();

  if (!SDL_Init(windowed ? SDL_INIT_VIDEO : SDL_INIT_EVENTS)) {
    log::error("SDL_Init: {}", SDL_GetError());
    return 1;
  }
  SDL_Window* window = nullptr;
  std::vector<const char*> instanceExtensions;
  if (windowed) {
    SDL_WindowFlags flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
#ifdef __ANDROID__
    flags |= SDL_WINDOW_FULLSCREEN;
#endif
    if (args.hidden) flags |= SDL_WINDOW_HIDDEN;
    window = SDL_CreateWindow("BoxBlade", 1280, 720, flags);
    if (!window) {
      log::error("SDL_CreateWindow: {}", SDL_GetError());
      return 1;
    }
    // volk loads through SDL's loader, so both use the same Vulkan.
    volkInitializeCustom(reinterpret_cast<PFN_vkGetInstanceProcAddr>(SDL_Vulkan_GetVkGetInstanceProcAddr()));
    Uint32 extCount = 0;
    const char* const* sdlExts = SDL_Vulkan_GetInstanceExtensions(&extCount);
    instanceExtensions.assign(sdlExts, sdlExts + extCount);
  } else if (volkInitialize() != VK_SUCCESS) {
    log::error("no Vulkan loader found");
    return 1;
  }

  RenderDoc renderdoc;
  renderdoc.load(args.renderdoc);  // before the instance, or its layer misses it
  Gpu gpu;
  if (!gpu.createInstance(instanceExtensions, args.validation)) return 1;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  if (windowed && !SDL_Vulkan_CreateSurface(window, gpu.instance, nullptr, &surface)) {
    log::error("SDL_Vulkan_CreateSurface: {}", SDL_GetError());
    return 1;
  }

  // The hardware check: every device, every launch (plan §2.0).
  const std::vector<DeviceCaps> devices = gpu.probeAll(surface);
  for (size_t i = 0; i < devices.size(); ++i) {
    const DeviceCaps& d = devices[i];
    const auto ceiling = tierCeiling(d);
    log::info("device {}: {} ({}), Vulkan {}, driver {} {}, ceiling {}", i, d.name, d.type,
              apiVersionText(d.apiVersion), d.driverName,
              d.driverInfo.empty() ? driverVersionText(d.vendorId, d.driverVersion) : d.driverInfo,
              ceiling ? tierName(*ceiling) : "none");
    if (ceiling && *ceiling != Tier::A) log::info("  no Tier A: needs {}", joined(missingFor(Tier::A, d)));
  }
  const auto picked = pickDevice(devices, windowed);
  if (!picked) {
    log::error("no device can run BoxBlade (it needs Vulkan 1.1 with graphics and compute{})",
               windowed ? ", presenting to the window" : "");
    return 1;
  }
  const DeviceCaps& caps = devices[*picked];
  store.saveText("device.json", caps.toJson());

  TierInputs in;
  in.ceiling = *tierCeiling(caps);
  in.saved = store.loadTier();
  in.lastRunCrashed = crashed;
  in.override = args.tier;
  const TierChoice choice = chooseTier(in);
  if (!in.saved || *in.saved != choice.save) store.saveTier(choice.save);
  log::info("running on {}, {} ({})", caps.name, tierName(choice.tier), choice.why);

  // The tier as a cvar: the player's way up. It's remembered in tier.txt (with
  // the crash guard), not the config, and a change rebuilds the device.
  Cvar& tierCvar = cvars.addEnum("tier", "c", {"c", "b", "a"},
                                 "the tier: a hardware RT, b software, c neither; up to what the device can run",
                                 CvarSession);
  tierCvar.set(tierKey(choice.tier));
  tierCvar.setValidator([&](const Cvar&, std::string_view text, std::string* error) {
    const Tier t = *parseTier(text);
    if (t <= in.ceiling) return true;
    if (error) *error = std::format("this device can't run {}: it needs {}", tierName(t), joined(missingFor(t, caps)));
    return false;
  });
  std::optional<Tier> pendingTier;
  tierCvar.onChange([&](Cvar& c) {
    const Tier t = *parseTier(c.getString());
    store.saveTier(t);
    pendingTier = t;  // rebuilt between frames
  });

  if (windowed && !devui.init(window, store.dir() / "imgui.ini")) {
    log::error("the dev UI didn't start");
    return 1;
  }
  devui.setTheme(devuiTheme.getString() == "faded");
  // Android's performance hints (engine/perfhint.h): each frame's CPU and GPU
  // time against the display's refresh, so the clocks rise without a finger
  // on the screen.
  PerfHint perfHint;
  const auto refreshMs = [&] {
    const SDL_DisplayMode* mode = window ? SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(window)) : nullptr;
    return mode && mode->refresh_rate > 0 ? 1000.0 / mode->refresh_rate : 1000.0 / 60.0;
  };
  Cvar& perfHintOn = cvars.addBool("perf_hint", true,
                                   "Android: tell the system each frame's CPU and GPU time, so it raises the clocks "
                                   "to hold the refresh (off: the governors guess, and a still screen runs slow)");
  const auto applyPerfHint = [&] {
    if (perfHintOn.getBool() && windowed) {
      perfHint.start(refreshMs());
      void* native = SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, nullptr);
      if (native) log::info("frame rate {:.0f} asked of the display: {}", 1000.0 / refreshMs(),
                            PerfHint::requestFrameRate(native, static_cast<float>(1000.0 / refreshMs())) ? "taken" : "refused");
    } else {
      perfHint.stop();
    }
    log::info("{}", perfHint.describe());
  };
  applyPerfHint();
  perfHintOn.onChange([&](const Cvar&) { applyPerfHint(); });
  Swapchain swapchain;
  // Vsync, or uncapped for benchmarks (WebBXB's pacing 'uncapped'). Saved; a
  // change rebuilds the swapchain.
  Cvar& vsync = cvars.addBool("vsync", true, "wait for the display's refresh; 0 uncaps the frame rate (benchmarks)");
  swapchain.setVsync(vsync.getBool());
  bool presentChanged = false;  // the frame loop rebuilds the swapchain
  vsync.onChange([&](Cvar& c) {
    swapchain.setVsync(c.getBool());
    presentChanged = true;
  });
  OffscreenTarget offscreen;
  GpuStack stack{gpu,      windowed ? &swapchain : nullptr, windowed ? nullptr : &offscreen,
                 windowed ? &devui : nullptr, modules, renderer, shaderPaths(), store.dir(), surface, *picked};
  auto targetSize = [&]() -> std::pair<uint32_t, uint32_t> {
    if (!windowed) return {args.width, args.height};
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(window, &w, &h);
    return {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
  };
  renderer.setRenderScale(renderScale.getFloat());  // the default too, not only a change
  if (auto [w, h] = targetSize(); !stack.build(choice.tier, w, h)) return 1;

  // Click to move (WebBXB game/input.js clickToMove): the left button walks
  // the player to the tile under the pointer; held, it paths again whenever
  // the pointer is over another tile. A tile it found no way to from here
  // isn't searched again until one of them changes. sx, sy: the point of the
  // picture, 0..1 from its top left.
  std::optional<Cell> clickedTile;
  std::optional<std::pair<Cell, Cell>> failedClick;
  bool mouseHeld = false;
  bool clickRun = false;  // the press is a double click: its paths are sprinted, held too
  // The hover border (WebBXB render/markers.js): blue on the tile under the
  // pointer while clicks walk the player; yellow with a short pop (a quarter
  // of a second) on a tile just clicked to walk to. `hover` points it for tests.
  std::optional<std::pair<double, double>> hoverPoint;  // `hover`'s, until the mouse moves
  double pop = 0;  // 1 on a click, down to 0
  Cell popTile{};
  auto pickAt = [&](double sx, double sy) -> std::optional<Cell> {
    const auto [w, h] = targetSize();
    const double aspect = h ? static_cast<double>(w) / h : 1.0;
    if (editorMode) return pickTile(world, fly.position, fly.rayThrough(sx * 2 - 1, 1 - sy * 2, aspect), 400, liftedAt);
    const Vec3 dir = rig.rayThrough(sx * 2 - 1, 1 - sy * 2, aspect);
    return pickTile(world, rig.eye(), dir, 400, liftedAt);
  };
  // run: a double click's, sprinting there.
  auto clickAt = [&](double sx, double sy, bool run) -> std::optional<Cell> {
    const std::optional<Cell> tile = pickAt(sx, sy);
    if (!tile || !hasPlayer || freeCam) return tile;
    if (tile == clickedTile && !player.path.empty()) {  // still walking there; a double click sprints on
      player.pathRun = run;
      return tile;
    }
    const std::pair<Cell, Cell> attempt{player.walker.at, *tile};
    if (failedClick == attempt) return tile;
    if (walkTo(world, player, *tile, run)) {
      if (tile != clickedTile || pop <= 0) {
        pop = 1;
        popTile = *tile;
      }
      clickedTile = tile;
      failedClick.reset();
    } else {
      failedClick = attempt;
    }
    return tile;
  };
  console.addCommand("click", "click <x> <y> [2]",
                     "a left click at that pixel of the picture: walks the player to the tile there (2: a double click, sprinting)",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       const auto [w, h] = targetSize();
                       double px = 0, py = 0;
                       const auto num = [](const std::string& t, double* r) {
                         const auto res = std::from_chars(t.data(), t.data() + t.size(), *r);
                         return res.ec == std::errc{} && res.ptr == t.data() + t.size();
                       };
                       if (a.size() < 3 || a.size() > 4 || (a.size() == 4 && a[3] != "1" && a[3] != "2") ||
                           !num(a[1], &px) || !num(a[2], &py) || w == 0 || h == 0) {
                         return out.fail("usage: click <x> <y> [2] (pixels of the picture; 2: a double click)");
                       }
                       const bool twice = a.size() == 4 && a[3] == "2";
                       const std::optional<Cell> tile = clickAt((px + 0.5) / w, (py + 0.5) / h, twice);
                       if (!tile) return out.fail("nothing to stand on there");
                       if (!hasPlayer || freeCam) {
                         return out.print(std::format("tile {} {} {} (no player to walk)", tile->x, tile->y, tile->z));
                       }
                       const std::string what = *tile == player.walker.at ? std::string("where it stands")
                                                : player.path.empty() || player.path.back() != *tile
                                                    ? std::string("no way there")
                                                    : std::format("a path of {}{}", player.path.size(),
                                                                  player.pathRun ? ", sprinting" : "");
                       out.print(std::format("tile {} {} {}: {}", tile->x, tile->y, tile->z, what));
                     });

  console.addCommand("hover", "hover <x> <y> | hover off",
                     "points the hover border at that pixel of the picture, as the mouse would (tests); moving the mouse ends it",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       const auto [w, h] = targetSize();
                       if (a.size() == 2 && a[1] == "off") {
                         hoverPoint.reset();
                         return;
                       }
                       double px = 0, py = 0;
                       const auto num = [](const std::string& t, double* r) {
                         const auto res = std::from_chars(t.data(), t.data() + t.size(), *r);
                         return res.ec == std::errc{} && res.ptr == t.data() + t.size();
                       };
                       if (a.size() != 3 || !num(a[1], &px) || !num(a[2], &py) || w == 0 || h == 0) {
                         return out.fail("usage: hover <x> <y> (pixels of the picture) | hover off");
                       }
                       hoverPoint = {(px + 0.5) / w, (py + 0.5) / h};
                       const std::optional<Cell> tile = pickAt(hoverPoint->first, hoverPoint->second);
                       out.print(tile ? std::format("tile {} {} {}", tile->x, tile->y, tile->z) : "nothing to stand on there");
                     });

  // The cloud spells (world/smoke.h, WebBXB render/features/smoke.js): F
  // casts the chosen spell on the tile under the pointer, Shift+F clears.
  // The smoke's clock is game time (headless, a frame is a tick).
  SmokeClouds smoke;
  const CloudSpell* smokeSpell = &kCloudSpells[0];
  int smokeLevel = 1;
  auto smokeNow = [&] { return (static_cast<double>(ticks.tick()) + ticks.alpha()) * kTickSeconds; };
  // The phones' Cast button: readied for the next tap on the world; two quick taps clear.
  bool castArmed = false;
  double castTappedAt = -1;
  constexpr double kDoubleTap = 0.35;  // seconds
  auto castSmoke = [&](const Cell& tile, const CloudSpell& spell, int level) {
    return smoke.cast(world, tile, spell, level, smokeNow());
  };
  console.addCommand(
      "smoke", "smoke [cast <x> <z> | at <px> <py> | clear | <spell> | level <n> | block <x> <y> <z>]",
      "cloud spells: cast the chosen one on a column's ground or the tile at a pixel of the picture (F in the window, "
      "Shift+F clears), choose the spell or the level it's cast at, or how much of a block is smoke; alone, the clouds",
      [&](const CommandArgs& a, CommandOutput& out) {
        const auto integer = [](const std::string& t, int* r) {
          const auto res = std::from_chars(t.data(), t.data() + t.size(), *r);
          return res.ec == std::errc{} && res.ptr == t.data() + t.size();
        };
        if (a.size() == 1) {
          out.print(std::format("F casts {} at level {}", smokeSpell->name, std::max(smokeLevel, smokeSpell->level)));
          for (const auto& s : smoke.slots()) {
            if (!s.cloud) continue;
            const SmokeCloud& c = *s.cloud;
            out.print(std::format("  {} (level {}) on block {} {} {}: {} cubes, cast at {:.2f} s", c.spell->name, c.level,
                                  c.tile.x, c.tile.y, c.tile.z, c.cubes.size(), s.castAt));
          }
          out.print(std::format("  {} cubes drawn", renderer.smokeCubes()));
          return;
        }
        if (a[1] == "clear") {
          smoke.clear();
          return out.print("smoke cleared");
        }
        if (a[1] == "level") {
          int n = 0;
          if (a.size() != 3 || !integer(a[2], &n)) return out.fail("usage: smoke level <1-9>");
          smokeLevel = std::clamp(n, 1, kMaxCastLevel);
          return out.print(std::format("F casts {} at level {}: radius {} cubes", smokeSpell->name,
                                       std::max(smokeLevel, smokeSpell->level), smokeRadius(*smokeSpell, smokeLevel)));
        }
        if (a[1] == "block") {
          int x = 0, y = 0, z = 0;
          if (a.size() != 5 || !integer(a[2], &x) || !integer(a[3], &y) || !integer(a[4], &z)) {
            return out.fail("usage: smoke block <x> <y> <z>");
          }
          return out.print(std::format("block {} {} {}: {:.0f}% smoke", x, y, z, smoke.at(x, y, z) * 100));
        }
        if (a[1] == "cast" || a[1] == "at") {
          int u = 0, v = 0;
          if (a.size() < 4 || a.size() > 6 || !integer(a[2], &u) || !integer(a[3], &v)) {
            return out.fail("usage: smoke cast <x> <z> [spell] [level] | smoke at <px> <py> [spell] [level]");
          }
          const CloudSpell* spell = a.size() >= 5 ? cloudSpell(a[4]) : smokeSpell;
          int level = smokeLevel;
          if (!spell || (a.size() == 6 && !integer(a[5], &level))) return out.fail("no such spell or level");
          std::optional<Cell> tile;
          if (a[1] == "cast") {
            if (const auto y = columnTop(world, u, v)) tile = Cell{u, *y, v};
          } else {
            const auto [w, h] = targetSize();
            if (w && h) tile = pickAt((u + 0.5) / w, (v + 0.5) / h);
          }
          if (!tile) return out.fail("nothing to cast on there");
          return out.print(castSmoke(*tile, *spell, level));
        }
        const CloudSpell* spell = cloudSpell(a[1]);
        if (!spell || a.size() != 2) {
          std::string names;
          for (const CloudSpell& s : kCloudSpells) names += std::string(names.empty() ? "" : ", ") + std::string(s.key);
          return out.fail("cloud spells: " + names);
        }
        smokeSpell = spell;
        out.print(std::format("F casts {}", spell->name));
      });

  // The lights (world/lights.h): T lights or puts out the torch the player
  // holds (the Torch button on phones); `torch` places others, for testing.
  Lights lights;
  bool holdingTorch = false;
  auto toggleTorch = [&](const Cell& tile) -> std::string {
    if (lights.removeOn(tile)) return std::format("torch taken off block {} {} {}", tile.x, tile.y, tile.z);
    const Light t = torchOn(world, tile);
    if (!lights.add(t)) return std::format("no more lights: {} is the most", Lights::kMax);
    return std::format("torch on block {} {} {}: bright to {:.0f} ft, dim to {:.0f} ft ({} lights)", tile.x, tile.y,
                       tile.z, t.brightFeet, t.reachFeet, lights.all().size());
  };
  console.addCommand(
      "torch", "torch [hold [0|1] | <x> <z> | at <px> <py> | clear]",
      "the player's held torch (T in the window), or a torch put on a column's ground or the tile at a pixel of the "
      "picture (or the one there taken away); clear takes the placed ones away; alone, the lights",
      [&](const CommandArgs& a, CommandOutput& out) {
        const auto integer = [](const std::string& t, int* r) {
          const auto res = std::from_chars(t.data(), t.data() + t.size(), *r);
          return res.ec == std::errc{} && res.ptr == t.data() + t.size();
        };
        if (a.size() == 1) {
          out.print(std::format("{} light{}", lights.all().size(), lights.all().size() == 1 ? "" : "s"));
          for (const Light& l : lights.all()) {
            out.print(std::format("  {} on block {} {} {} at {:.2f} {:.2f} {:.2f}: bright {:.0f} ft, dim to {:.0f} ft",
                                  l.kind, l.tile.x, l.tile.y, l.tile.z, l.at.x, l.at.y, l.at.z, l.brightFeet,
                                  l.reachFeet));
          }
          return;
        }
        if (a[1] == "hold" && a.size() <= 3) {
          holdingTorch = a.size() == 3 ? a[2] != "0" : !holdingTorch;
          return out.print(holdingTorch ? "the player holds a torch" : "the player's torch is out");
        }
        if (a[1] == "clear" && a.size() == 2) {
          lights.clear();
          return out.print("lights cleared");
        }
        const bool at = a[1] == "at";
        int u = 0, v = 0;
        if (a.size() != (at ? 4u : 3u) || !integer(a[at ? 2 : 1], &u) || !integer(a[at ? 3 : 2], &v)) {
          return out.fail("usage: torch <x> <z> | torch at <px> <py> | torch clear");
        }
        std::optional<Cell> tile;
        if (!at) {
          if (const auto y = columnTop(world, u, v)) tile = Cell{u, *y, v};
        } else {
          const auto [w, h] = targetSize();
          if (w && h) tile = pickAt((u + 0.5) / w, (v + 0.5) / h);
        }
        if (!tile) return out.fail("nothing to stand a torch on there");
        out.print(toggleTorch(*tile));
      });

  // Models (world/model.h): every .bbmodel under assets/objects, placed from
  // the zone's rows when a zone loads, reloaded as their files change.
  const std::filesystem::path objectsDir = assetsDir / "objects";
  ModelLibrary modelLibrary;
  ModelPlacements placements;
  std::string modelStamp;
  uint64_t modelLoads = UINT64_MAX;
  auto modelFilesStamp = [&] {
    std::string out;
    std::error_code ec;
    for (const auto& dir : {objectsDir, assetsDir / "textures" / "objects"}) {
      for (auto it = std::filesystem::recursive_directory_iterator(dir, ec);
           !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file()) continue;
        out += it->path().string() + std::to_string(it->file_size(ec)) +
               std::to_string(static_cast<long long>(it->last_write_time(ec).time_since_epoch().count())) + ";";
      }
    }
    return out;
  };
  auto placeModels = [&] {
    placements.rebuild(world, modelLibrary);
    lights.setModelLights(placements.lights());
    modelLoads = world.loads();
    if (!placements.missing.empty()) {
      std::string names;
      for (const auto& n : placements.missing) names += (names.empty() ? "" : ", ") + n;
      log::info("models: {} placed; not in assets/objects (skipped): {}", placements.placed.size(), names);
    }
  };
  auto loadModels = [&] {
    modelLibrary.load(objectsDir);
    modelStamp = modelFilesStamp();
    for (const auto& e : modelLibrary.errors()) log::warn("models: {}", e);
    for (const auto& [name, m] : modelLibrary.all()) {
      for (const auto& w : m.warnings) log::warn("models: {}: {}", name, w);
    }
    log::info("models: {} from {}", modelLibrary.all().size(), objectsDir.string());
    placeModels();
  };
  loadModels();
  renderer.setModels(&placements, &modelLibrary);
  console.addCommand(
      "models", "models [reload]", "the models in assets/objects (cubes, frames, light, warnings) and how many are placed",
      [&](const CommandArgs& a, CommandOutput& out) {
        if (a.size() == 2 && a[1] == "reload") loadModels();
        for (const auto& [name, m] : modelLibrary.all()) {
          out.print(std::format("{}: {} cubes, {} x {} texture{}{}{}", name, m.cubes.size(), m.width, m.height,
                                m.frames > 1 ? std::format(", {} frames at {:.2f} s", m.frames, m.frameSeconds) : "",
                                m.lightTiles ? std::format(", a light of {} tiles", *m.lightTiles) : "",
                                m.warnings.empty() ? "" : std::format(", {} warnings", m.warnings.size())));
          for (const auto& w : m.warnings) out.print("  " + w);
        }
        std::string missing;
        for (const auto& n : placements.missing) missing += (missing.empty() ? "" : ", ") + n;
        out.print(std::format("{} placed ({} faces drawn){}", placements.placed.size(), renderer.modelFaces(),
                              missing.empty() ? "" : "; not drawn yet: " + missing));
      });
  console.addCommand(
      "model", "model place <name> <x> <z> [yaw] | model at <px> <py> <name> [yaw] | model remove <x> <y> <z>",
      "puts a model on a column's ground or the tile at a pixel of the picture (a row of the zone: it saves with it), "
      "or takes away the models on a block",
      [&](const CommandArgs& a, CommandOutput& out) {
        const auto integer = [](const std::string& t, int* v) {
          const auto res = std::from_chars(t.data(), t.data() + t.size(), *v);
          return res.ec == std::errc{} && res.ptr == t.data() + t.size();
        };
        const char* usage = "usage: model place <name> <x> <z> [yaw] | model at <px> <py> <name> [yaw] | model remove <x> <y> <z>";
        if (a.size() >= 2 && a[1] == "remove") {
          int x = 0, y = 0, z = 0;
          if (a.size() != 5 || !integer(a[2], &x) || !integer(a[3], &y) || !integer(a[4], &z)) return out.fail(usage);
          auto& rows = world.models.asArray();
          const size_t before = rows.size();
          std::erase_if(rows, [&](const JsonValue& row) {
            const auto& r = row.asArray();
            return r.size() >= 4 && r[1].asNumber() == x && r[2].asNumber() == y && r[3].asNumber() == z;
          });
          placeModels();
          return out.print(std::format("{} taken off block {} {} {}", before - rows.size(), x, y, z));
        }
        const bool at = a.size() >= 2 && a[1] == "at";
        if (a.size() < 5 || a.size() > 6 || (a[1] != "place" && !at)) return out.fail(usage);
        const std::string& name = at ? a[4] : a[2];
        int u = 0, v = 0, yaw = 0;
        if (!integer(at ? a[2] : a[3], &u) || !integer(at ? a[3] : a[4], &v) || (a.size() == 6 && !integer(a[5], &yaw))) {
          return out.fail(usage);
        }
        if (!modelLibrary.find(name)) return out.fail(std::format("no model {} (models lists them)", name));
        std::optional<Cell> tile;
        if (!at) {
          if (const auto y = columnTop(world, u, v)) tile = Cell{u, *y, v};
        } else {
          const auto [w, h] = targetSize();
          if (w && h) tile = pickAt((u + 0.5) / w, (v + 0.5) / h);
        }
        if (!tile) return out.fail("nothing to stand it on there");
        world.models.asArray().push_back(JsonValue::array({name, tile->x, tile->y, tile->z, ((yaw % 4) + 4) % 4}));
        placeModels();
        out.print(std::format("{} on block {} {} {}, turned {}", name, tile->x, tile->y, tile->z, ((yaw % 4) + 4) % 4));
      });

  bool running = true;
  console.addCommand("quit", "quit", "exits", [&](const CommandArgs&, CommandOutput&) { running = false; });
  console.addCommand("console", "console [0|1]", "opens or closes the console (also the key under Esc)",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (!windowed) return out.fail("there's no window (headless)");
                       if (a.size() > 2) return out.fail("usage: console [0|1]");
                       devui.setConsoleOpen(a.size() == 2 ? a[1] != "0" : !devui.consoleOpen());
                     });
  console.addCommand("modules", "modules", "lists modules, whether each runs, and why not",
                     [&](const CommandArgs&, CommandOutput& out) {
                       for (const auto& m : modules.status()) {
                         out.print(m.active ? std::format("{}: on", m.name)
                                            : std::format("{}: off ({}); {}", m.name, m.why, m.fallback));
                       }
                     });
  console.addCommand("boxlight_stats", "boxlight_stats", "the box light's region and surface cells (off: boxlight 0)",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() != 1) return out.fail("usage: boxlight_stats");
                       out.print(renderer.boxLightStats());
                     });
  console.addCommand("boxlight_bench", "boxlight_bench off|sun|sky",
                     "walks the box light's sun (or sky and sun) every frame, so gpuprofile's terrain time includes them",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       const int which = a.size() != 2 ? -1 : a[1] == "off" ? 0 : a[1] == "sun" ? 1 : a[1] == "sky" ? 2 : -1;
                       if (which < 0) return out.fail("usage: boxlight_bench off|sun|sky");
                       renderer.boxLightWalkEveryFrame(which);
                       out.print(std::format("box light: walking {}", a[1] == "off" ? "when needed" : a[1] + " every frame"));
                     });
  console.addCommand("tiers", "tiers", "lists the tiers this device can run", [&](const CommandArgs&, CommandOutput& out) {
    for (Tier t : {Tier::C, Tier::B, Tier::A}) {
      const auto missing = missingFor(t, caps);
      const char* current = t == *parseTier(tierCvar.getString()) ? " (current)" : "";
      out.print(missing.empty() ? std::format("{}: yes{}", tierName(t), current)
                                : std::format("{}: no, needs {}", tierName(t), joined(missing)));
    }
  });
  console.addCommand("reload", "reload", "recompiles every shader (dev builds)", [&](const CommandArgs&, CommandOutput& out) {
    if (!renderer.canReloadShaders()) return out.fail("this build can't recompile shaders");
    if (!renderer.reloadShaders()) out.fail("some shaders didn't compile; they keep their last good version");
  });
  console.addCommand("gpuprofile", "gpuprofile", "GPU time per pass, averaged over half a second",
                     [&](const CommandArgs&, CommandOutput& out) {
                       if (renderer.timings().empty()) return out.fail("no GPU timers on this device (yet)");
                       for (const auto& t : renderer.timings()) out.print(std::format("{:>12}  {:.3f} ms", t.name, t.ms));
                     });
  console.addCommand("device", "device", "prints the device's capabilities record",
                     [&](const CommandArgs&, CommandOutput& out) {
                       const std::string text = caps.toJson();
                       std::string_view json = text;
                       while (!json.empty()) {
                         const size_t nl = json.find('\n');
                         out.print(std::string(json.substr(0, nl)));
                         json = nl == std::string_view::npos ? std::string_view{} : json.substr(nl + 1);
                       }
                     });
  int shotNumber = 0;
  console.addCommand(
      "screenshot", "screenshot [file.png]",
      "saves the next frame as a PNG; a relative name goes in the store's screenshots folder",
      [&](const CommandArgs& a, CommandOutput& out) {
        if (a.size() > 2) return out.fail("usage: screenshot [file.png]");
        std::filesystem::path file;
        if (a.size() == 2) {
          file = utf8Path(a[1]);
        } else {
          file = std::format("shot-{}-{}.png", localStamp(), ++shotNumber);
        }
        if (file.is_relative()) file = store.dir() / "screenshots" / file;
        if (file.extension() != ".png") file += ".png";
        auto deferred = std::make_shared<Deferred>();
        out.deferred = deferred;
        stack.target().requestCapture(file, [deferred](bool ok, const std::string& message) {
          if (ok) {
            log::info("{}", message);
          } else {
            log::warn("{}", message);
          }
          deferred->finish(ok, message);
        });
      });

  // RenderDoc: the next frame as an .rdc (with --renderdoc, or launched from RenderDoc).
  struct PendingCapture {
    std::filesystem::path pathTemplate;
    std::shared_ptr<Deferred> deferred;
  };
  std::optional<PendingCapture> pendingCapture;
  console.addCommand("capture", "capture [name]",
                     "saves the next frame as a RenderDoc capture, in the store's captures folder",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (!renderdoc.available()) return out.fail("RenderDoc isn't loaded: start with --renderdoc");
                       if (a.size() > 2) return out.fail("usage: capture [name]");
                       std::filesystem::path name = a.size() == 2 ? utf8Path(a[1]) : std::filesystem::path("bxbe");
                       if (name.is_relative()) name = store.dir() / "captures" / name;
                       pendingCapture = PendingCapture{name.replace_extension(), std::make_shared<Deferred>()};
                       out.deferred = pendingCapture->deferred;
                     });

  // Tracy: records the next seconds with tracy-capture into a .tracy file
  // (dev builds, where vcpkg built the tool). Open it in Tracy's profiler.
  struct RunningTrace {
    SDL_Process* process = nullptr;
    std::filesystem::path file;
    std::shared_ptr<Deferred> deferred;
  };
  std::optional<RunningTrace> runningTrace;
  console.addCommand(
      "trace", "trace <seconds> [file.tracy]",
      "records a Tracy trace of the next seconds; a relative name goes in the store's traces folder",
      [&](const CommandArgs& a, CommandOutput& out) {
#ifdef BXBE_TRACY_CAPTURE
        int seconds = 0;
        if (a.size() < 2 || a.size() > 3 ||
            std::from_chars(a[1].data(), a[1].data() + a[1].size(), seconds).ec != std::errc{} || seconds <= 0) {
          return out.fail("usage: trace <seconds> [file.tracy]");
        }
        if (runningTrace) return out.fail("a trace is already recording");
        std::filesystem::path file;
        if (a.size() == 3) {
          file = utf8Path(a[2]);
        } else {
          file = std::format("trace-{}.tracy", localStamp());
        }
        if (file.is_relative()) file = store.dir() / "traces" / file;
        if (file.extension() != ".tracy") file += ".tracy";
        std::error_code ec;
        std::filesystem::create_directories(file.parent_path(), ec);
        const std::string tool = BXBE_TRACY_CAPTURE, path = file.string(), secs = std::to_string(seconds);
        const char* argv[] = {tool.c_str(), "-o", path.c_str(), "-a", "127.0.0.1", "-s", secs.c_str(), "-f", nullptr};
        SDL_PropertiesID props = SDL_CreateProperties();
        SDL_SetPointerProperty(props, SDL_PROP_PROCESS_CREATE_ARGS_POINTER, argv);
        SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDOUT_NUMBER, SDL_PROCESS_STDIO_NULL);
        SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDERR_NUMBER, SDL_PROCESS_STDIO_NULL);
        SDL_Process* process = SDL_CreateProcessWithProperties(props);
        SDL_DestroyProperties(props);
        if (!process) return out.fail(std::format("can't start tracy-capture: {}", SDL_GetError()));
        runningTrace = RunningTrace{process, file, std::make_shared<Deferred>()};
        out.deferred = runningTrace->deferred;
        log::info("trace: recording {} s to {}", seconds, file.string());
#else
        (void)a;
        out.fail("this build has no tracy-capture (a dev build with vcpkg's tracy[cli-tools])");
#endif
      });

  // Warm-up: `warmup` builds every pipeline again behind the progress screen;
  // warmup_delay slows each one down so the screen can be seen on a fast GPU.
  console.addCommand("warmup", "warmup", "rebuilds every pipeline behind the progress screen",
                     [&](const CommandArgs&, CommandOutput&) { renderer.restartWarmup(); });
  Cvar& warmupDelay = cvars.addInt("warmup_delay", 0, 0, 2000, "ms added to each pipeline build, to see the warm-up screen",
                                   CvarSession);
  warmupDelay.onChange([&](Cvar& c) { renderer.setWarmupDelay(static_cast<int>(c.getInt())); });

  // Scripted input for tests: `after` delays a line by frames, and `type`
  // sends text and Enter through SDL as if typed, so it takes the keyboard's path.
  long long drawn = 0;
  std::vector<std::pair<long long, std::string>> scheduled;
  std::deque<std::string> typedText;  // SDL keeps the pointer until the event is read
  console.addCommand("after", "after <frames> <line>", "runs a console line that many frames from now",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       long long frames = 0;
                       if (a.size() < 3 || std::from_chars(a[1].data(), a[1].data() + a[1].size(), frames).ec !=
                                               std::errc{}) {
                         return out.fail("usage: after <frames> <line>");
                       }
                       // after 5 "type tier a" and after 5 echo hi both work.
                       std::string line = a[2];
                       for (size_t i = 3; i < a.size(); ++i) line += " " + quoteForConsole(a[i]);
                       scheduled.emplace_back(drawn + frames, std::move(line));
                     });
  console.addCommand("type", "type <text>", "types text and Enter into the window, through SDL",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (!windowed) return out.fail("there's no window (headless)");
                       if (a.size() < 2) return out.fail("usage: type <text>");
                       std::string text;
                       for (size_t i = 1; i < a.size(); ++i) text += (i > 1 ? " " : "") + a[i];
                       typedText.push_back(std::move(text));
                       if (typedText.size() > 64) typedText.pop_front();
                       SDL_Event ev{};
                       ev.text.type = SDL_EVENT_TEXT_INPUT;
                       ev.text.windowID = SDL_GetWindowID(window);
                       ev.text.text = typedText.back().c_str();
                       SDL_PushEvent(&ev);
                       for (const bool down : {true, false}) {
                         SDL_Event key{};
                         key.key.type = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
                         key.key.windowID = SDL_GetWindowID(window);
                         key.key.scancode = SDL_SCANCODE_RETURN;
                         key.key.key = SDLK_RETURN;
                         key.key.down = down;
                         SDL_PushEvent(&key);
                       }
                     });

  if (!startZone.getString().empty()) console.exec("load " + quoteForConsole(startZone.getString()));
  for (const std::string& line : args.consoleLines) console.exec(line);

  // The control channel starts after the command line, so +set control_port works.
  ControlServer control;
  auto applyControl = [&]() {
    if (!controlOn.getBool()) {
      control.stop();
      return;
    }
    std::string error;
    if (!control.start(static_cast<uint16_t>(controlPort.getInt()), &error)) log::warn("control channel: {}", error);
  };
  applyControl();
  controlOn.onChange([&](Cvar&) { applyControl(); });
  controlPort.onChange([&](Cvar&) { applyControl(); });

  const std::array<float, 4> clear{0.06f, 0.07f, 0.09f, 1.0f};
  bool minimised = false, stale = false;
  int exitCode = 0;
  const double ticksPerSecond = static_cast<double>(SDL_GetPerformanceFrequency());
  PerfGraphInfo perfInfo;
  perfInfo.device = caps.name;

  Uint64 lastFrame = SDL_GetPerformanceCounter();
  Uint64 lastFrameEnd = lastFrame;
  uint64_t gpuFramesSeen = 0;
  while (running && (args.frames < 0 || drawn < args.frames)) {
    ZoneScopedN("frame");
    // The perf graph's sections: each lap() adds the time since the last to one.
    std::array<double, PerfGraph::kSections> sectionMs{};
    Uint64 lapAt = SDL_GetPerformanceCounter();
    auto lap = [&](PerfGraph::Section section) {
      const Uint64 t = SDL_GetPerformanceCounter();
      sectionMs[section] += 1000.0 * static_cast<double>(t - lapAt) / ticksPerSecond;
      lapAt = t;
    };
    control.poll(console);
    if (runningTrace) {
      int code = -1;
      if (SDL_WaitProcess(runningTrace->process, false, &code)) {
        std::error_code ec;
        const bool ok = code == 0 && std::filesystem::exists(runningTrace->file, ec);
        const std::string message = ok ? std::format("saved {} ({} KB)", runningTrace->file.string(),
                                                     std::filesystem::file_size(runningTrace->file, ec) / 1024)
                                       : std::format("trace failed (tracy-capture exited with {})", code);
        if (ok) {
          log::info("trace: {}", message);
        } else {
          log::warn("trace: {}", message);
        }
        runningTrace->deferred->finish(ok, message);
        SDL_DestroyProcess(runningTrace->process);
        runningTrace.reset();
      }
    }
    for (size_t i = 0; i < scheduled.size();) {
      if (scheduled[i].first > drawn) {
        ++i;
        continue;
      }
      const std::string line = std::move(scheduled[i].second);
      scheduled.erase(scheduled.begin() + static_cast<std::ptrdiff_t>(i));
      console.exec(line);
    }
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
      if (windowed && devui.processEvent(e)) continue;
      switch (e.type) {
        case SDL_EVENT_QUIT: running = false; break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
          // The editor: the right button held looks round; the left is for editing (to come).
          if (editorMode) {
            if (e.button.button == SDL_BUTTON_RIGHT && !devui.wantsMouse()) {
              flyLooking = true;
              SDL_SetWindowRelativeMouseMode(window, true);
            }
            break;
          }
          // A finger leaves no hover, so ImGui's "wants the mouse" is still last tap's
          // (on a button): a touch is the UI's only on the buttons, or with the console open.
          if (e.button.button == SDL_BUTTON_LEFT &&
              (e.button.which == SDL_TOUCH_MOUSEID && !devui.consoleOpen() ? true : !devui.wantsMouse()) &&
              !(touchButtons.getBool() && devui.overTouchButtons(e.button.x, e.button.y))) {
            if (castArmed) {  // a readied cast goes where it's tapped, instead of a walk
              castArmed = false;
              int ww = 0, wh = 0;
              SDL_GetWindowSize(window, &ww, &wh);
              if (ww > 0 && wh > 0) {
                if (const std::optional<Cell> tile = pickAt(e.button.x / ww, e.button.y / wh)) {
                  log::info("smoke: {}", castSmoke(*tile, *smokeSpell, smokeLevel));
                }
              }
              break;
            }
            mouseHeld = true;
            clickRun = e.button.clicks >= 2;
            int ww = 0, wh = 0;
            SDL_GetWindowSize(window, &ww, &wh);
            if (ww > 0 && wh > 0) clickAt(e.button.x / ww, e.button.y / wh, clickRun);
          }
          break;
        case SDL_EVENT_MOUSE_BUTTON_UP:
          if (e.button.button == SDL_BUTTON_LEFT) mouseHeld = false;
          if (e.button.button == SDL_BUTTON_RIGHT && flyLooking) {
            flyLooking = false;
            SDL_SetWindowRelativeMouseMode(window, false);
          }
          break;
        case SDL_EVENT_MOUSE_MOTION:
          hoverPoint.reset();
          if (flyLooking) fly.look(-e.motion.xrel * kFlyLookPerPixel, -e.motion.yrel * kFlyLookPerPixel);
          break;
        case SDL_EVENT_MOUSE_WHEEL:
          if (editorMode && !devui.wantsMouse()) fly.speed = std::clamp(fly.speed * std::pow(1.25, e.wheel.y), 1.0, 200.0);
          break;
        case SDL_EVENT_KEY_DOWN:
          // Q/E turn the camera a quarter (as WebBXB's do).
          if (!editorMode && !e.key.repeat && e.key.scancode == SDL_SCANCODE_Q) rig.turn(1);
          if (!editorMode && !e.key.repeat && e.key.scancode == SDL_SCANCODE_E) rig.turn(-1);
          if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_F1) setEditor(!editorMode);
          // T lights or puts out the player's torch.
          if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_T) holdingTorch = !holdingTorch;
          // F casts the chosen cloud spell on the tile under the pointer; Shift+F clears.
          if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_F) {
            if (e.key.mod & SDL_KMOD_SHIFT) {
              smoke.clear();
            } else {
              float mx = 0, my = 0;
              int ww = 0, wh = 0;
              SDL_GetMouseState(&mx, &my);
              SDL_GetWindowSize(window, &ww, &wh);
              if (ww > 0 && wh > 0) {
                if (const std::optional<Cell> tile = pickAt(mx / ww, my / wh)) {
                  log::info("smoke: {}", castSmoke(*tile, *smokeSpell, smokeLevel));
                }
              }
            }
          }
          break;
        case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
          // SDL also sends this as the window first appears; rebuild only
          // when the size really differs.
          stale = stale || static_cast<uint32_t>(e.window.data1) != swapchain.extent().width ||
                  static_cast<uint32_t>(e.window.data2) != swapchain.extent().height;
          break;
        case SDL_EVENT_WINDOW_MINIMIZED: minimised = true; break;
        case SDL_EVENT_WINDOW_RESTORED: minimised = false; stale = true; break;
        default: break;
      }
    }
    if (!running) break;
    if (cvars.dirty()) {
      store.saveText("config.cfg", cvars.configText());
      cvars.clearDirty();
    }
    if (pendingTier) {
      const Tier t = *pendingTier;
      pendingTier.reset();
      log::info("{}: rebuilding the device", tierName(t));
      stack.tearDown();
      if (auto [w, h] = targetSize(); !stack.build(t, w, h)) {
        exitCode = 1;
        break;
      }
    }
    if (minimised) {
      SDL_WaitEventTimeout(nullptr, 100);
      continue;
    }
    if (presentChanged) {
      presentChanged = false;
      stale = stale || windowed;  // built again with the new present mode
    }
    if (stale) {
      auto [w, h] = targetSize();
      if (!stack.target().recreate(w, h)) {
        exitCode = 1;
        break;
      }
      if (windowed) devui.swapchainRebuilt(stack.target());
      renderer.swapchainChanged(stack.target());
      stale = false;
    }

    const Uint64 now = SDL_GetPerformanceCounter();
    const double frameSeconds = windowed ? static_cast<double>(now - lastFrame) / ticksPerSecond : kTickSeconds;
    lastFrame = now;

    lap(PerfGraph::Logic);
    if (windowed) {
      devui.newFrame();
      if (!renderer.ready()) devui.drawProgress(renderer.pipelinesBuilt(), renderer.pipelineCount());
      devui.drawConsole(console);
      if (editorMode) {
        constexpr double kDeg = 180 / std::numbers::pi;
        std::vector<std::string> lines = {
            "Editor (F1 to play)",
            std::format("camera {:.1f} {:.1f} {:.1f}, yaw {:.0f}, pitch {:.0f}", fly.position.x, fly.position.y,
                        fly.position.z, fly.yaw * kDeg, fly.pitch * kDeg),
            std::format("speed {:.1f} m/s (wheel; Shift x{:.0f})", fly.speed, kFlyFast),
            "right button: look   WASD: move   Space/E up   Ctrl/Q down",
            "",
            std::format("models: {} in assets, {} placed, {} faces", modelLibrary.all().size(), placements.placed.size(),
                        renderer.modelFaces())};
        for (const auto& [name, m] : modelLibrary.all()) {
          lines.push_back(std::format("  {}{}", name, m.warnings.empty() ? "" : std::format(" ({} warnings)", m.warnings.size())));
        }
        if (!placements.missing.empty()) lines.push_back(std::format("  {} names not in assets yet", placements.missing.size()));
        devui.drawEditor(lines);
      }
      if (modules.active("overlay")) devui.drawVersion(VERSION);
      if (touchButtons.getBool()) {
        const char tapped = devui.drawTouchButtons(castArmed, holdingTorch);
        if (tapped == 't') holdingTorch = !holdingTorch;
        if (tapped == 'q') rig.turn(1);
        if (tapped == 'e') rig.turn(-1);
        if (tapped == '`') devui.setConsoleOpen(!devui.consoleOpen());
        // Cast readies the chosen spell for the next tap on the world (or puts it away);
        // tapped twice quickly, it clears the smoke.
        if (tapped == 'c') {
          const double at = SDL_GetTicks() / 1000.0;
          if (at - castTappedAt < kDoubleTap) {
            smoke.clear();
            castArmed = false;
            castTappedAt = -1;
          } else {
            castArmed = !castArmed;
            castTappedAt = at;
          }
        }
      }
      if (perfGraphOn.getBool()) {
        perfInfo.width = renderer.sceneExtent().width;
        perfInfo.height = renderer.sceneExtent().height;
        perfInfo.renderScale = static_cast<float>(renderScale.getFloat());
        perfInfo.displayScale = SDL_GetWindowDisplayScale(window);
        perfInfo.triangles = renderer.terrainTriangles();
        perfInfo.tier = tierName(*parseTier(tierCvar.getString()));
        perfInfo.passes.clear();
        // The passes that ran (not fallbacks, "x (off)"), without the frame's total: the legend has it.
        for (const auto& t : renderer.timings()) {
          if (t.name != "gpu" && !t.name.ends_with(" (off)")) perfInfo.passes.emplace_back(t.name, t.ms);
        }
        devui.drawPerfGraph(perfGraph, perfInfo);
      }
    }
    lap(PerfGraph::Ui);
    if (!renderer.ready()) {
      if (!windowed) log::info("pipelines: {} / {}", renderer.pipelinesBuilt() + 1, renderer.pipelineCount());
      renderer.warmupStep();
    }
    // The view: the camera (flown by WASD while no text field has the keys)
    // and the sun from the world clock's hour.
    // The art again if a file changed (twice a second).
    if (assetWatch.getBool() && drawn % 30 == 0) {
      if (folderStamp(terrainDir) != terrainStamp) loadArt();
      if (modelFilesStamp() != modelStamp) loadModels();
      const auto dir = playerDir();
      if ((dir.empty() ? std::string{} : bxbe::spriteStamp(dir)) != spriteStamp) loadSprites();
    }
    if (world.loads() != rigLoads) {
      rigLoads = world.loads();
      smoke.clear();  // its cells were the last zone's
      hasPlayer = false;
      if (const Spawn* start = world.spawn()) {
        const Cell at{start->at[0], start->at[1], start->at[2]};
        rig.pivot = standPosition(world, at);
        if (!playerSprites.empty()) {
          spawnCharacter(world, player, at, kPlayerId);
          hasPlayer = true;
        }
      } else if (world.bounds) {
        standRig(((*world.bounds)[0] + (*world.bounds)[1]) / 2, ((*world.bounds)[2] + (*world.bounds)[3]) / 2);
      }
      rig.settle();
    }
    lap(PerfGraph::Scene);

    WalkKeys keys = heldFrames > 0 ? heldKeys : WalkKeys{};
    if (heldFrames > 0) --heldFrames;
    if (windowed && !devui.wantsKeyboard()) {
      const bool* k = SDL_GetKeyboardState(nullptr);
      keys.w = keys.w || k[SDL_SCANCODE_W];
      keys.a = keys.a || k[SDL_SCANCODE_A];
      keys.s = keys.s || k[SDL_SCANCODE_S];
      keys.d = keys.d || k[SDL_SCANCODE_D];
      keys.run = k[SDL_SCANCODE_LSHIFT] || k[SDL_SCANCODE_RSHIFT];
    }
    keys.run = keys.run || sprint;
    // Held, the button paths to the tile under the pointer as it moves.
    if (windowed && mouseHeld && !devui.wantsMouse() && !editorMode) {
      float mx = 0, my = 0;
      int ww = 0, wh = 0;
      SDL_GetMouseState(&mx, &my);
      SDL_GetWindowSize(window, &ww, &wh);
      if (ww > 0 && wh > 0) clickAt(mx / ww, my / wh, clickRun);
    }
    const double dt = std::min(frameSeconds, 0.1);
    // The editor flies the camera; the player takes no keys.
    if (windowed && !flyLooking && SDL_GetWindowRelativeMouseMode(window)) SDL_SetWindowRelativeMouseMode(window, false);
    if (editorMode) {
      if (windowed && !devui.consoleOpen()) {
        const bool* k = SDL_GetKeyboardState(nullptr);
        fly.fly(dt, k[SDL_SCANCODE_W] - k[SDL_SCANCODE_S], k[SDL_SCANCODE_D] - k[SDL_SCANCODE_A],
                (k[SDL_SCANCODE_SPACE] || k[SDL_SCANCODE_E]) - (k[SDL_SCANCODE_LCTRL] || k[SDL_SCANCODE_Q]),
                k[SDL_SCANCODE_LSHIFT] || k[SDL_SCANCODE_RSHIFT]);
      }
      keys = WalkKeys{};
    }
    const bool following = hasPlayer && !freeCam;
    tickKeys = keys;
    tickHeading = rig.settledHeading();
    tickFollowing = following;
    playerSmoothing.restore();  // a teleport (a load, stand) since the last frame jumps, not slides
    ticks.advance(frameSeconds * timeScale.getFloat());
    playerSmoothing.show(ticks.alpha());
    // Following, the pivot eases after the player as WebBXB's does; free cam, WASD flies it.
    rig.update(dt, following || editorMode ? CameraKeys{} : CameraKeys{keys.w, keys.a, keys.s, keys.d},
               following ? &player.walker.position : nullptr);
    lap(PerfGraph::Logic);
    {
      const auto [w, h] = targetSize();
      TerrainFrame view;
      view.viewProjection = rig.viewProjection(h ? static_cast<double>(w) / h : 1.0);
      const double settled = rig.settledHeading(), pitch = CameraRig::framing(rig.mode).pitch;
      view.forward = Vec3{-std::sin(settled) * std::cos(pitch), -std::sin(pitch), -std::cos(settled) * std::cos(pitch)};
      view.heading = rig.heading;
      if (editorMode) {
        view.viewProjection = fly.viewProjection(h ? static_cast<double>(w) / h : 1.0);
        view.forward = fly.forward();
        view.heading = fly.yaw;
      }
      // The hover border: the click's pop, else the tile under the pointer.
      pop = std::max(0.0, pop - dt * 4);
      std::optional<std::pair<double, double>> pointer = hoverPoint;
      if (!pointer && windowed && SDL_GetMouseFocus() == window && !devui.wantsMouse()) {
        float mx = 0, my = 0;
        int ww = 0, wh = 0;
        SDL_GetMouseState(&mx, &my);
        SDL_GetWindowSize(window, &ww, &wh);
        if (ww > 0 && wh > 0) pointer = {mx / ww, my / wh};
      }
      const std::optional<Cell> hovered = pop > 0 ? std::optional<Cell>(popTile)
                                          : pointer && following ? pickAt(pointer->first, pointer->second)
                                                                 : std::nullopt;
      if (hovered && world.block(hovered->x, hovered->y, hovered->z)) {
        constexpr double kHalf = 0.475;  // of a block: WebBXB's 0.95 across
        TileMarker m;
        m.centre = {hovered->x * kBlockMetres, 0, hovered->z * kBlockMetres};
        m.heights = outlineHeights(world, *hovered, kHalf);
        m.half = kHalf * kBlockMetres * (1 + std::sin(pop * std::numbers::pi) * 0.15);
        m.colour = pop > 0 ? Vec3{1, 1, 0} : Vec3{0, 0.246, 1};  // 0xffff00, 0x0088ff
        view.marker = m;
      }
      view.sunDir = sunForHour(worldClock.hour(ticks.alpha()));
      view.sun = 1.2 * sunAboveHorizon(view.sunDir);
      view.lampLight = torchLight.getFloat();
      // The quarter the sun looks from, as a camera turn: its shadow cards show that row.
      const int sunTurn = static_cast<int>(std::lround(std::atan2(view.sunDir.x, view.sunDir.z) / (std::numbers::pi / 2)));
      if (hasPlayer) {
        if (const SpriteAnim* anim = playerAnim()) {
          SpriteDraw s;
          s.feet = player.walker.position;
          s.layer = anim->layer;
          const double fps = anim->fps > 0 ? anim->fps : spriteFps.getFloat();
          s.column = animFrame(player.animTime, fps, anim->frames, anim->name == "walk");
          s.row = anim->rows >= 4 ? lpcRow(player.facing, rig.rotationStep) : 0;
          s.shadowRow = anim->rows >= 4 ? lpcRow(player.facing, sunTurn) : 0;
          s.facing = anim->rows >= 4 ? player.facing : -1;
          view.sprites.push_back(s);
        }
      }
      // The interior round the player: found again when it moves a cell or the world
      // changes, lifted after kRoofDelay under the roof, each cell eased.
      {
        const double realDt = std::min(frameSeconds, 0.1);
        const bool on = interiorsOn.getBool() && hasPlayer && !freeCam && !editorMode;
        const std::optional<Cell> cell = on ? std::optional<Cell>(interiorCell(player.walker.position)) : std::nullopt;
        // The mask's bytes are relative to its origin: written again whenever it or the room moves.
        bool rewrite = false;
        if (cell != interiorAt || world.blocks().revision() != interiorWorld) {
          rewrite = true;
          interiorAt = cell;
          interiorWorld = world.blocks().revision();
          interior = cell ? buildInterior(world, *cell) : std::nullopt;
          if (cell && maskOrigin(*cell) != maskAt) {
            const Cell next = maskOrigin(*cell);
            lifting = rekeyCells(lifting, maskAt, next);
            maskAt = next;
            ++liftRevision;
          }
          std::vector<std::array<int, 3>> cells;
          if (interior) {
            const auto [W, H, D] = kInteriorDims;
            const auto add = [&](int i) { cells.push_back({maskAt.x + i % W, maskAt.y + (i / W) % H, maskAt.z + i / (W * H)}); };
            for (int i : interior->roof) add(i);
            for (const auto& wall : interior->walls) add(wall.i);
            std::sort(cells.begin(), cells.end());
            insideCols = interior->inside;
          }
          interiorCells = std::move(cells);
        }
        underRoof = interior ? underRoof + realDt : 0;
        const bool lifted = interior && underRoof >= kRoofDelay;
        // The targets again only when the room, the side the camera faces or the lift changes;
        // the cells eased only until they've settled.
        const double aheadX = -std::sin(rig.heading), aheadZ = -std::cos(rig.heading);
        int facing = 0;
        for (int bit = 0; bit < 4; ++bit) {
          if (-(kSideDirs[bit][0] * aheadX + kSideDirs[bit][1] * aheadZ) > kFacingCos) facing |= 1 << bit;
        }
        if (rewrite || facing != targetsFacing || lifted != targetsLifted) {
          liftTargets = lifted ? interiorTargets(&*interior, aheadX, aheadZ) : std::unordered_map<int, double>{};
          targetsFacing = facing;
          targetsLifted = lifted;
          liftSettled = false;
        }
        bool changed = rewrite;
        if (!liftSettled) {
          if (easeCells(lifting, liftTargets, realDt)) {
            changed = true;
          } else {
            liftSettled = true;
          }
        }
        // The faces lifted blocks hide: this room's cells, and the last room's
        // too until every cell has grown back (else they'd go before the blocks
        // are whole, and the room shows through). Again when the room changes
        // or the last cell has grown back.
        if (rewrite || lifting.empty() != liftingWasEmpty) {
          liftingWasEmpty = lifting.empty();
          std::vector<std::array<int, 3>> want = interiorCells;
          if (!lifting.empty()) {
            want.insert(want.end(), liftable.begin(), liftable.end());
            std::sort(want.begin(), want.end());
            want.erase(std::unique(want.begin(), want.end()), want.end());
          }
          if (want != liftable) liftable = std::move(want), ++liftableRevision;
        }
        const double wantDark = lifted ? 1.0 : 0.0;
        if (outside != wantDark) {
          outside = wantDark > outside ? std::min(1.0, outside + realDt / kCellEase) : std::max(0.0, outside - realDt / kCellEase);
          changed = true;
        }
        if (changed) {
          std::fill(liftMask.begin(), liftMask.end(), 0);
          for (const auto& [i, v] : lifting) liftMask[i] = static_cast<uint8_t>(std::lround(std::clamp(v, 0.0, 1.0) * 255));
          const size_t cols = static_cast<size_t>(kInteriorDims[0]) * kInteriorDims[1] * kInteriorDims[2];
          for (const auto& [x, z] : insideCols) {
            const int i = x - maskAt.x, k = z - maskAt.z;
            if (i >= 0 && k >= 0 && i < kInteriorDims[0] && k < kInteriorDims[2]) liftMask[cols + i + kInteriorDims[0] * k] = 255;
          }
          ++liftRevision;
        }
        InteriorFrame f;
        f.origin = {maskAt.x, maskAt.y, maskAt.z};
        f.dark = interiorDark.getFloat() * outside;
        f.mask = &liftMask;
        f.maskRevision = liftRevision;
        f.liftable = &liftable;
        f.liftableRevision = liftableRevision;
        f.active = interior.has_value() || outside > 0;
        if (interior) f.floorY = interiorAt->y, f.roofY = interior->roofY;
        f.dt = realDt;
        renderer.setInterior(f);
      }
      // The smoke round the bodies in it (the player's turned silhouette), on its clock.
      {
        SmokeCells bodies;
        if (hasPlayer && !playerProfile.radii.empty()) profileCells(playerProfile, player.walker.position, bodies);
        smoke.update(bodies, smokeNow());
        renderer.setSmoke(&smoke, smokeNow());
        lights.setCarried(hasPlayer && holdingTorch ? std::optional<Light>(torchHeld(player.walker.position, player.facing)) : std::nullopt);
        if (world.loads() != modelLoads) placeModels();
        renderer.setLights(&lights);
      }
      renderer.setScene(&world, view);
    }
    renderer.update(shaderWatch.getBool());
    lap(PerfGraph::Scene);
    const auto before = [&](VkCommandBuffer cmd, uint32_t f) { renderer.recordOffscreen(cmd, f); };
    const auto inPass = [&](VkCommandBuffer cmd, uint32_t f) { renderer.recordInPass(cmd, f); };
    const bool capturing = pendingCapture && renderdoc.available() && renderer.ready();
    if (capturing) renderdoc.startFrame(gpu.instance, pendingCapture->pathTemplate);
    RenderTarget::Frame result;
    {
      ZoneScopedN("draw");
      result = stack.target().draw(clear, before, inPass);
    }
    if (capturing) {
      const std::string file = renderdoc.endFrame(gpu.instance);
      const bool ok = !file.empty();
      const std::string message = ok ? std::format("saved {}", file) : "RenderDoc captured nothing";
      if (ok) {
        log::info("capture: {}", message);
      } else {
        log::warn("capture: {}", message);
      }
      pendingCapture->deferred->finish(ok, message);
      pendingCapture.reset();
    }
    lap(PerfGraph::Record);
    if (result == RenderTarget::Frame::Drawn) {
      // The frame: from the last one's end to this one's, its sections, and
      // what draw() spent waiting (taken out of its recording).
      const Uint64 end = SDL_GetPerformanceCounter();
      const double wait = std::min(stack.target().lastWaitMs(), sectionMs[PerfGraph::Record]);
      sectionMs[PerfGraph::Record] -= wait;
      const double nowMs = 1000.0 * static_cast<double>(end) / ticksPerSecond;
      perfGraph.push(1000.0 * static_cast<double>(end - lastFrameEnd) / ticksPerSecond, sectionMs, wait, nowMs);
      lastFrameEnd = end;
      if (renderer.gpuFramesRead() != gpuFramesSeen) {
        gpuFramesSeen = renderer.gpuFramesRead();
        perfGraph.pushGpu(renderer.lastGpuMs(), nowMs);
      }
      if (perfHint.active()) {
        double cpu = 0;
        for (double v : sectionMs) cpu += v;
        const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch()).count();
        perfHint.report(cpu, renderer.lastGpuMs(), now - static_cast<int64_t>((cpu + wait) * 1e6));
      }
    }
    switch (result) {
      case RenderTarget::Frame::Drawn: ++drawn; break;
      case RenderTarget::Frame::Stale: stale = true; break;
      case RenderTarget::Frame::Failed: running = false; exitCode = 1; break;
    }
    stack.target().pollCaptures();
    FrameMark;
  }
  log::info("{} frames drawn", drawn);
  if (cvars.dirty()) store.saveText("config.cfg", cvars.configText());

  if (runningTrace) log::info("trace: still recording; tracy-capture saves it when this process ends");
  if (pendingCapture) pendingCapture->deferred->finish(false, "the game stopped before the frame was captured");
  stack.tearDown();  // finishes any screenshot still in flight
  control.poll(console);  // and sends its reply
  control.stop();
  if (windowed) devui.shutdown();
  if (surface) SDL_Vulkan_DestroySurface(gpu.instance, surface, nullptr);
  const uint32_t errors = gpu.validationErrors();
  gpu.destroyInstance();
  if (window) SDL_DestroyWindow(window);
  SDL_Quit();

  if (errors) {
    log::error("{} validation errors", errors);
    if (exitCode == 0) exitCode = 3;
  }
  return exitCode;
}

}  // namespace

int main(int argc, char** argv) {
  const std::optional<Args> args = parseArgs(argc, argv);
  if (!args) return 2;
#ifdef __ANDROID__
  SDL_SetHint(SDL_HINT_ORIENTATIONS, "LandscapeLeft LandscapeRight");
  g_programDir = unpackApk();
#else
  const char* base = SDL_GetBasePath();
  g_programDir = utf8Path(base ? base : "");
#endif
  const Store store(args->store ? utf8Path(*args->store) : defaultStoreDir("BoxBlade", "BXBE"));
  log::open(store.dir() / "bxbe.log");
  const int code = run(*args, store);
  // Any return here is a clean exit, a failed start included; only a crash
  // leaves the crash guard's lock behind.
  store.endSession();
  log::close();
  return code;
}
