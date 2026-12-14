// --- BoxBlade: the program on BXBE ---
//
// The window (or --headless), the hardware check, the tier and the device;
// the console, cvars and modules; the renderer under the dev UI; the control
// channel, screenshots, RenderDoc captures and Tracy traces; the frame loop.
// The game itself is game/game.h.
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
#include <ctime>
#include <deque>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <tracy/Tracy.hpp>
#ifdef TRACY_ENABLE
#include <tracy/client/TracyProfiler.hpp>
#endif

#include "engine/caps.h"
#include "engine/console.h"
#include "engine/control.h"
#include "engine/hitch.h"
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
#include "engine/gpu_zone.h"
#include "engine/store.h"
#include "engine/swapchain.h"
#include "engine/tier.h"
#include "game/build.h"
#include "game/game.h"
#include "version.h"

namespace {

using namespace bxbe;

struct Args {
  long long frames = -1;
  bool headless = false;
  uint32_t width = 1280, height = 720;
  bool hidden = false;
  bool renderdoc = false;
  std::optional<Tier> tier;
  std::optional<std::string_view> store;
  std::optional<std::string_view> assets;  // the art's folder, in place of the usual one
  WorldScale scale = kGameScale;           // --scale overrides the game's (tests)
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
    } else if (arg == "--scale") {
      const auto v = value();
      const auto s = v ? WorldScale::parse(*v) : std::nullopt;
      if (!s) {
        log::error("--scale takes block/grid/art[/shade[/field]]: 1/1/16");
        return std::nullopt;
      }
      a.scale = *s;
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
  // On in every build (Release too: the phone and the .deb), for bug reports.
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
  ModuleRegistry modules(cvars);
  modules.add(std::make_unique<OverlayModule>());
  // The frame time graph (engine/perf.h, WebBXB tools/perf.js): sampled every
  // frame, shown with perf_graph; `perf` prints the window's numbers (headless too).
  PerfGraph perfGraph;
  cvars.addFloat("hitch_ms", 0.0, 0.0, 1000.0, "logs any probed frame step (engine/hitch.h) that takes this long (ms); 0, off")
      .onChange([](Cvar& c) { g_hitchMs = c.getFloat(); });
  Cvar& perfGraphOn = cvars.addBool("perf_graph", kDevBuild,
                                    "the perf panel, top right: the frame time graph, device, tier and GPU passes");
  Cvar& perfSize = cvars.addFloat("perf_size", kTouch ? 0.6 : 1.0, 0.3, 2, "the perf panel's size, text and all");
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

  // The art: from --assets, else the source tree's assets (dev builds), else
  // the folder next to the program. Watched while asset_watch is on, so a
  // saved texture shows at once.
  const std::filesystem::path assetsDir = [&] {
    if (args.assets) return utf8Path(*args.assets);
#ifdef BXBE_ASSETS_SOURCE_DIR
    std::error_code ec;
    if (std::filesystem::exists(BXBE_ASSETS_SOURCE_DIR, ec)) return std::filesystem::path(BXBE_ASSETS_SOURCE_DIR);
#endif
    return g_programDir / "assets";
  }();

  // The game (game/game.h): its cvars and commands, the art and the models.
  // Zones save to the source tree's levels/ in dev builds (BXBE is where levels
  // are built), else to the store's.
  const std::filesystem::path levelsDir = [&] {
#ifdef BXBE_LEVELS_SOURCE_DIR
    std::error_code ec;
    if (std::filesystem::exists(BXBE_LEVELS_SOURCE_DIR, ec)) return std::filesystem::path(BXBE_LEVELS_SOURCE_DIR);
#endif
    return store.dir() / "levels";
  }();
  Host host{cvars, console, renderer, devui, store, g_programDir, assetsDir, levelsDir, windowed};
  host.hidden = args.hidden;
  host.targetSize = [] { return std::pair<uint32_t, uint32_t>{0, 0}; };  // until there's a picture
  Game game(host);

  Cvar& renderScale = cvars.addFloat("render_scale", kTouch ? 0.5 : 1.0, 0.25, 1.0,
                                     "the scene's resolution, a fraction of the screen's a side (0.5: a texel 2 x 2 pixels)");
  renderScale.onChange([&](Cvar& c) { renderer.setRenderScale(c.getFloat()); });
  Cvar& terrainSkip = cvars.addInt("terrain_skip", 0, 0, 524287,
                                   "profiling: leave out parts of the terrain's shading (1 sprite shadows, 2 glass tint, "
                                   "4 box light, 8 textures, 16 the cards against lights only, 32 shadow edge smoothing, 64 the leaves' faces (none drawn), 128 the leaves' noise and cut-outs, 256 the trees' wood, 512/1024/2048 the texel cache's key, insert and shade passes, 4096 the art's far filtering, 8192 PBR's maps and highlights, 16384 its reflection rays, 32768 the glass's sun and lights a texel's once (each pixel works them out instead), 65536 the mirror light, 131072 glass's traced view (the forward blend instead), 262144 the texel cache's coarse keys far off (a key a texel); add them), then read gpuprofile",
                                   CvarSession);
  terrainSkip.onChange([&](Cvar& c) { renderer.setTerrainSkip(static_cast<uint32_t>(c.getInt())); });
  Cvar& fieldView = cvars.addEnum("field_view", "off", {"off", "voxels", "overlay", "bricks", "steps"},
                                  "debug view: Tier B's field, a ray a pixel (voxels alone, half over the picture, "
                                  "each brick a colour, or the march's steps); needs tier b or a",
                                  CvarSession);
  // Tone mapping (Tier B and up): AgX's look and the exposure (WebBXB's defaults).
  Cvar& agxLook = cvars.addEnum("agx_look", "punchy", {"punchy", "base", "custom"},
                                "AgX's look: punchy (contrast 1.1, saturation 1.05), base (1, 1), custom (the sliders)");
  Cvar& agxContrast = cvars.addFloat("agx_contrast", 1.1, 0.5, 2.0, "AgX's contrast (its power)");
  Cvar& agxSaturation = cvars.addFloat("agx_saturation", 1.05, 0.0, 2.0, "AgX's saturation");
  auto agxChanged = [&](Cvar&) { renderer.setAgX(agxContrast.getFloat(), agxSaturation.getFloat()); };
  agxContrast.onChange(agxChanged);
  agxSaturation.onChange(agxChanged);
  agxLook.onChange([&](Cvar& c) {
    if (c.getString() == "punchy") agxContrast.set("1.1"), agxSaturation.set("1.05");
    if (c.getString() == "base") agxContrast.set("1"), agxSaturation.set("1");
  });
  Cvar& exposureFixed = cvars.addFloat("exposure", 0.0, -8.0, 8.0, "the exposure in EV when auto exposure is off");
  Cvar& exposureBias = cvars.addFloat("exposure_bias", -0.5, -4.0, 4.0, "auto exposure: EV added to the metered");
  Cvar& exposureMin = cvars.addFloat("exposure_min", -2.0, -8.0, 0.0, "auto exposure: the darkest it goes (EV)");
  Cvar& exposureMax = cvars.addFloat("exposure_max", 5.0, 0.0, 10.0, "auto exposure: the brightest it goes (EV)");
  Cvar& exposureDark = cvars.addFloat("exposure_dark", 1.5, 0.0, 10.0, "auto exposure: seconds to adapt into the dark");
  Cvar& exposureLight = cvars.addFloat("exposure_light", 0.5, 0.0, 10.0, "auto exposure: seconds to adapt into the light");
  Cvar& exposureLow = cvars.addFloat("exposure_low", 0.1, 0.0, 0.9,
                                     "auto exposure: the darkest share of the picture it leaves out of the meter");
  Cvar& exposureHigh = cvars.addFloat("exposure_high", 0.9, 0.1, 1.0,
                                      "auto exposure: the meter's top (the brightest 1 - this left out: the sun on a window, the sky)");
  Cvar& exposureAnchor = cvars.addFloat("exposure_anchor", 1.0, -2.0, 8.0,
                                        "auto exposure: up to this (EV, about daylight's) it adapts in full; a darker scene "
                                        "only by exposure_adapt of the rest");
  Cvar& exposureAdapt = cvars.addFloat("exposure_adapt", 0.4, 0.0, 1.0,
                                       "auto exposure: the share it adapts past exposure_anchor (0 a dark room stays as dark, "
                                       "1 lit to middle grey)");
  auto exposureChanged = [&](Cvar&) {
    renderer.setExposure({exposureFixed.getFloat(), exposureBias.getFloat(), exposureMin.getFloat(), exposureMax.getFloat(),
                          exposureDark.getFloat(), exposureLight.getFloat(), exposureLow.getFloat(), exposureHigh.getFloat(),
                          exposureAnchor.getFloat(), exposureAdapt.getFloat(), windowed ? 0.0 : kTickSeconds});
  };
  for (Cvar* c : {&exposureFixed, &exposureBias, &exposureMin, &exposureMax, &exposureDark, &exposureLight, &exposureLow,
                  &exposureHigh, &exposureAnchor, &exposureAdapt}) {
    c->onChange(exposureChanged);
  }
  exposureChanged(exposureFixed);
  Cvar& sunShadow = cvars.addEnum("sun_shadow", "cone", {"cone", "rays", "hard"},
                                  "Tier B's sun: cone (WebBXB's), rays (9, a 3 x 3 grid over the sun's disc and the texel, all a tick), hard (one ray)");
  Cvar& sunSize = cvars.addFloat("sun_size", 0.12, 0.0, 0.5,
                                 "Tier B's sun: its angular diameter in radians, how fast the penumbra widens (a style knob)");
  Cvar& glassSunSize = cvars.addFloat("glass_sun_size", 0.03, 0.0, 0.5,
                                      "Tier B's sun through glass: the disc (radians, at most sun_size) its colour is "
                                      "taken over; smaller keeps a stained window's panes apart further from it");
  auto sunChanged = [&](Cvar&) {
    const std::string& v = sunShadow.getString();
    renderer.setSun(v == "cone" ? SunShadow::Cone : v == "hard" ? SunShadow::Hard : SunShadow::Rays, sunSize.getFloat(), glassSunSize.getFloat());
  };
  Cvar& glassCaustics = cvars.addFloat("glass_caustics", 1.0, 0.0, 4.0,
                                       "Tier B's glass: how strongly its bumps (its normal map) focus the sun and lights "
                                       "through it into caustics, growing with the distance behind it (WebBXB's; 0 none)");
  glassCaustics.onChange([&](Cvar& c) { renderer.setGlassCaustics(c.getFloat()); });
  Cvar& glassGlare = cvars.addEnum("glass_glare", "front", {"off", "front", "back"},
                                   "Tier B's glass in the mirror light (WebBXB's): off, its front face's glare (at its own "
                                   "F0), or its back face's too (a fainter, tinted copy beside it, through the slab twice)");
  Cvar& glassLayers = cvars.addInt("glass_layers", 2, 1, 2,
                                   "Tier B's glass: the panes a view ray refracts through (2: glass seen through glass "
                                   "bends too; 1: the second tints it straight)");
  Cvar& glassDispersion = cvars.addBool("glass_dispersion", false,
                                        "Tier B's glass: red and blue refract at the index x (1 -/+ 0.02), green at it "
                                        "(WebBXB's; stylised, three walks a texel)");
  Cvar& reflectRough = cvars.addBool("reflect_rough", true,
                                     "Tier B's PBR reflections: each texel's ray drawn from its GGX lobe, reused with its "
                                     "neighbours' and kept over frames, up to alpha 0.55 (0: one mirror ray, up to 0.45)");
  reflectRough.onChange([&](Cvar& c) { renderer.setReflectRough(c.getBool()); });
  auto glassViewChanged = [&](Cvar&) { renderer.setGlassView(static_cast<int>(glassLayers.getInt()), glassDispersion.getBool()); };
  glassLayers.onChange(glassViewChanged);
  glassDispersion.onChange(glassViewChanged);
  glassGlare.onChange([&](Cvar& c) {
    const std::string& v = c.getString();
    renderer.setGlassGlare(v == "off" ? 0 : v == "back" ? 2 : 1);
  });
  sunShadow.onChange(sunChanged);
  sunSize.onChange(sunChanged);
  glassSunSize.onChange(sunChanged);
  Cvar& sunMap = cvars.addEnum("sun_map", "8", {"off", "hard", "4", "6", "8"},
                               "Tier B's far sun shadow, past the field (a depth map from the sun, WebBXB's): off (the "
                               "march goes all the way), hard (one tap), or softened over a grid this wide at most");
  auto sunMapChanged = [&](Cvar&) {
    const std::string& v = sunMap.getString();
    renderer.setSunMap(v == "off" ? -1 : v == "hard" ? 0 : std::stoi(v));
  };
  sunMap.onChange(sunMapChanged);
  Cvar& sunSlices = cvars.addInt("sun_slices", 8, 1, 64,
                                 "Tier B's texel cache: a texel whose kept sun went stale (the sun turned, the world changed) "
                                 "is marched again a frame in this many (newly seen ones at once)");
  Cvar& skySlices = cvars.addInt("sky_slices", 4, 1, 64,
                                 "Tier B's texel cache: a texel's sky rays fire a frame in this many (every frame while it has "
                                 "few: newly seen, or the world changed)");
  auto slicesChanged = [&](Cvar&) {
    renderer.setTexelSlices(static_cast<int>(sunSlices.getInt()), static_cast<int>(skySlices.getInt()));
  };
  sunSlices.onChange(slicesChanged);
  skySlices.onChange(slicesChanged);
  Cvar& giStrength = cvars.addFloat("gi_strength", 1, 0, 8,
                                  "Tier B's GI: a gain on the bounce you see (the light that goes round stays physical)");
  Cvar& giFloor = cvars.addFloat("gi_floor", 0.05, 0, 0.5,
                               "Tier B's GI: a share of the sky's ambient left however shut in (GI off has 0.1)");
  Cvar& giSlices = cvars.addInt("gi_slices", 2, 1, 64,
                                "Tier B's GI: a surface cache entry is lit a frame in at least this many (new ones at once)");
  Cvar& giHz = cvars.addFloat("gi_hz", 30, 0, 1000,
                              "Tier B's GI: about how often a second an entry is lit, so a high frame rate spreads it over "
                              "more frames (up to 8); 0 keeps gi_slices");
  Cvar& giView = cvars.addEnum("gi_view", "off", {"off", "bounce", "entries"},
                               "debug view (Tier B's GI): the bounce alone on a grey surface, or the light leaving the "
                               "surface cache's entries (the half-metre faces the bounce comes from)",
                               CvarSession);
  auto giChanged = [&](Cvar&) {
    const std::string& v = giView.getString();
    renderer.setGI(giStrength.getFloat(), giFloor.getFloat(), static_cast<int>(giSlices.getInt()), v == "bounce" ? 1 : v == "entries" ? 2 : 0,
                   giHz.getFloat());
  };
  giStrength.onChange(giChanged);
  giFloor.onChange(giChanged);
  giSlices.onChange(giChanged);
  giHz.onChange(giChanged);
  giView.onChange(giChanged);
  giChanged(giView);
  Cvar& giLevelPx = cvars.addFloat("gi_level_px", 16, 0, 256,
                                   "Tier B's GI: far off its entries go a level coarser (a tile's face, then three tiles') "
                                   "where a half-metre one would show fewer pixels high than this; 0 keeps them all half a metre");
  giLevelPx.onChange([&](Cvar& c) { renderer.setGILevelPixels(c.getFloat()); });
  renderer.setGILevelPixels(giLevelPx.getFloat());
  Cvar& giCascades = cvars.addBool("gi_cascades", false,
                                   "Tier B's GI, experimental: radiance cascades on its levels: each entry's rays march only "
                                   "their own interval (2 m, then 6 m), and the next level's light per direction comes in past "
                                   "it (smoother, but about 10% darker and dark on small faces such as a stair's risers)");
  giCascades.onChange([&](Cvar& c) { renderer.setGICascades(c.getBool()); });
  renderer.setGICascades(giCascades.getBool());
  Cvar& texelQuality = cvars.addEnum("texel_quality", "high", {"high", "medium", "low"},
                                     "Tier B's texel quality: the light (sun, sky, lights, GI, reflections, mirrors, "
                                     "glass) worked out a texel at a time (high), or for blocks of 2 x 2 (medium) or "
                                     "3 x 3 texels (low); the art stays each pixel's");
  auto texelQualityChanged = [&](Cvar& c) {
    const std::string& v = c.getString();
    renderer.setTexelQuality(v == "low" ? 3 : v == "medium" ? 2 : 1);
  };
  texelQuality.onChange(texelQualityChanged);
  Cvar& gpuSerial = cvars.addBool("gpu_serial", false,
                                  "profiling: a full barrier round every GPU zone outside a render pass, so trace's "
                                  "zones are each pass's own time (slower: measure with it, never judge fps by it)",
                                  CvarSession);
  gpuSerial.onChange([](Cvar& c) { setGpuSerial(c.getBool()); });
  Cvar& texelRelight = cvars.addFloat("texel_relight_ms", -1, -1, 100,
                                      "Tier B: how long a cached texel keeps its light before it's lit again, in ms "
                                      "(at most 8 frames); -1 the texel quality's own: high 0 (every frame), medium 8, low 12");
  texelRelight.onChange([&](Cvar& c) { renderer.setRelightMs(c.getFloat()); });
  renderer.setRelightMs(texelRelight.getFloat());
  texelQualityChanged(texelQuality);
  Cvar& pbrView = cvars.addEnum("pbr_view", "off", {"off", "normals", "specular", "reflect", "mirror"},
                                "debug view (Tier B's PBR): the bumped normals as colour, the specular (F0 red, roughness "
                                "green, metal blue), the highlights and reflections alone, or the mirror light alone (on grey)",
                                CvarSession);
  auto pbrViewChanged = [&](Cvar& c) {
    const std::string& v = c.getString();
    renderer.setPbrView(v == "normals" ? 1 : v == "specular" ? 2 : v == "reflect" ? 3 : v == "mirror" ? 4 : 0);
  };
  pbrView.onChange(pbrViewChanged);
  Cvar& glassView = cvars.addEnum("glass_view", "off", {"off", "path", "thickness", "through", "reflect", "sun"},
                                  "Tier B's glass (WebBXB's views, the texel cache's): path (how each glass texel's ray "
                                  "through ended: red a frame from inside, green out, blue out after reflecting inside, "
                                  "cyan through two panes, white trapped, grey no glass behind), thickness (metres in "
                                  "glass, white at two blocks), through (what comes through alone), reflect (its "
                                  "reflection alone), sun (every texel's sun times the glass's tint and caustics on its "
                                  "way, grey where it's open); pbr_view mirror shows its glare",
                                  CvarSession);
  glassView.onChange([&](Cvar& c) {
    static const std::vector<std::string> names{"off", "path", "thickness", "through", "reflect", "sun"};
    renderer.setGlassDebugView(static_cast<int>(std::find(names.begin(), names.end(), c.getString()) - names.begin()));
  });
  pbrViewChanged(pbrView);
  fieldView.onChange([&](Cvar& c) {
    const std::string& v = c.getString();
    renderer.setFieldView(v == "voxels"    ? FieldView::Voxels
                          : v == "overlay" ? FieldView::Overlay
                          : v == "bricks"  ? FieldView::Bricks
                          : v == "steps"   ? FieldView::Steps
                                           : FieldView::Off);
  });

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
  host.window = window;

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
  host.targetSize = targetSize;
  renderer.setRenderScale(renderScale.getFloat());  // the default too, not only a change
  if (auto [w, h] = targetSize(); !stack.build(choice.tier, w, h)) return 1;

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
  console.addCommand("mirrors", "mirrors", "Tier B's mirror light: the reflective rectangles, those packed this frame, their texels",
                     [&](const CommandArgs&, CommandOutput& out) { out.print(renderer.mirrorStats()); });
  console.addCommand("sunmap", "sunmap", "Tier B's sun map: its size, texels, softening, reach and redraws",
                     [&](const CommandArgs&, CommandOutput& out) { out.print(renderer.sunMapSummary()); });
  console.addCommand("texelcache", "texelcache", "Tier B's texel cache: its visible-texel table",
                     [&](const CommandArgs&, CommandOutput& out) { out.print(renderer.texelCacheSummary()); });
  console.addCommand("ae", "ae", "auto exposure: the exposure now, where it's easing to and what it metered",
                     [&](const CommandArgs&, CommandOutput& out) { out.print(renderer.exposureSummary()); });
  console.addCommand("gi", "gi [0|1]",
                     "Tier B's GI: the surface cache's entries and those lit a frame; 0 or 1 turns the `gi` module off "
                     "or on",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() == 2 && (a[1] == "0" || a[1] == "1")) {
                         if (Cvar* c = cvars.find("gi")) c->set(a[1]);
                         return;
                       }
                       if (a.size() > 1) return out.print("usage: gi [0|1]");
                       out.print(renderer.giSummary());
                     });
  console.addCommand("field", "field [ray <px> <py>]",
                     "Tier B's field: its window, tiles, bricks, memory and build time; ray: what the CPU march of "
                     "that scene pixel's ray hits",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       double px = 0, py = 0;
                       if (a.size() == 4 && a[1] == "ray" && parseNumber(a[2], &px) && parseNumber(a[3], &py)) {
                         return out.print(renderer.fieldProbe(px, py));
                       }
                       if (a.size() != 1) return out.fail("usage: field [ray <px> <py>]");
                       out.print(renderer.fieldSummary());
                     });
  console.addCommand("rt_stats", "rt_stats", "Tier A's acceleration structures: the field's groups, triangles, memory and builds (module `rt`)",
                     [&](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() != 1) return out.fail("usage: rt_stats");
                       out.print(renderer.rtSummary());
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
        // This process's own port: a second one running listens on the next, and 8086 would be the first's.
#ifdef TRACY_ENABLE
        const uint32_t bound = tracy::GetProfiler().GetPort();
#else
        const uint32_t bound = 0;
#endif
        const std::string port = std::to_string(bound ? bound : 8086);
        const char* argv[] = {tool.c_str(), "-o", path.c_str(), "-a", "127.0.0.1", "-p", port.c_str(), "-s", secs.c_str(), "-f", nullptr};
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

  if (const std::string zone = game.startZone(); !zone.empty()) console.exec("load " + quoteForConsole(zone));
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
#ifdef __ANDROID__
  // The Android window the surface was made on (it changes across the background).
  void* surfaceWindow = windowed ? SDL_GetPointerProperty(SDL_GetWindowProperties(window),
                                                          SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, nullptr)
                                 : nullptr;
#endif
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
        case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
          // SDL also sends this as the window first appears; rebuild only
          // when the size really differs.
          stale = stale || static_cast<uint32_t>(e.window.data1) != swapchain.extent().width ||
                  static_cast<uint32_t>(e.window.data2) != swapchain.extent().height;
          break;
        case SDL_EVENT_WINDOW_MINIMIZED: minimised = true; break;
        case SDL_EVENT_WINDOW_RESTORED: minimised = false; stale = true; break;
        default: game.handleEvent(e); break;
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
#ifdef __ANDROID__
    // A phone: sent to the background (another app, the home screen), the
    // window's surface goes and a new one comes when it's back - the
    // swapchain and Vulkan surface are let go and made on the new one. (SDL's
    // background events don't reach the loop here; the window does.)
    if (windowed) {
      void* native = SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, nullptr);
      if (native != surfaceWindow) {
        if (surface) {
          swapchain.setSurface(VK_NULL_HANDLE);
          SDL_Vulkan_DestroySurface(gpu.instance, surface, nullptr);
          surface = stack.surface = VK_NULL_HANDLE;
          log::info("window: its surface went (the background); let go");
        }
        surfaceWindow = native;
        if (native) {
          if (SDL_Vulkan_CreateSurface(window, gpu.instance, nullptr, &surface)) {
            stack.surface = surface;
            swapchain.setSurface(surface);
            stale = true;
            log::info("window: back, on a new surface");
          } else {
            log::warn("window: no surface ({}); trying again", SDL_GetError());
            surface = VK_NULL_HANDLE;
            surfaceWindow = nullptr;
          }
        }
      }
    }
#endif
    if (minimised || (windowed && !surface)) {
      SDL_WaitEventTimeout(nullptr, 100);
      lastFrame = SDL_GetPerformanceCounter();  // the time away isn't played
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
      if (modules.active("overlay")) devui.drawVersion(VERSION);
      game.drawUi();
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
        devui.drawPerfGraph(perfGraph, perfInfo, static_cast<float>(perfSize.getFloat()));
      }
    }
    lap(PerfGraph::Ui);
    if (!renderer.ready()) {
      if (!windowed) log::info("pipelines: {} / {}", renderer.pipelinesBuilt() + 1, renderer.pipelineCount());
      renderer.warmupStep();
    }
    game.reload(drawn);
    lap(PerfGraph::Scene);
    ++g_hitchFrame;
    {
      HITCH_SCOPE("game: update");
      game.update(frameSeconds);
    }
    lap(PerfGraph::Logic);
    {
      HITCH_SCOPE("game: scene");
      game.scene(frameSeconds);
    }
    {
      HITCH_SCOPE("renderer: update");
      renderer.update(shaderWatch.getBool());
    }
    lap(PerfGraph::Scene);
    const auto before = [&](VkCommandBuffer cmd, uint32_t f) { renderer.recordOffscreen(cmd, f); };
    const auto inPass = [&](VkCommandBuffer cmd, uint32_t f) { renderer.recordInPass(cmd, f); };
    const auto after = [&](VkCommandBuffer cmd, uint32_t f) { renderer.recordAfterPass(cmd, f); };
    const bool capturing = pendingCapture && renderdoc.available() && renderer.ready();
    if (capturing) renderdoc.startFrame(gpu.instance, pendingCapture->pathTemplate);
    RenderTarget::Frame result;
    {
      ZoneScopedN("draw");
      HITCH_SCOPE("draw");
      result = stack.target().draw(clear, before, inPass, after);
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
      renderer.noteFrameMs(1000.0 * static_cast<double>(end - lastFrameEnd) / ticksPerSecond);
      lastFrameEnd = end;
      if (renderer.gpuFramesRead() != gpuFramesSeen) {
        gpuFramesSeen = renderer.gpuFramesRead();
        perfGraph.pushGpu(renderer.lastGpuMs(), nowMs);
      }
      if (perfHint.active()) {
        double cpu = 0;
        for (double v : sectionMs) cpu += v;
        const auto nowNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch()).count();
        perfHint.report(cpu, renderer.lastGpuMs(), nowNs - static_cast<int64_t>((cpu + wait) * 1e6));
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
  // The world scale, before anything is built from it.
  if (std::string error; !setWorldScale(args->scale, &error)) {
    log::error("{}", error);
    log::close();
    return 2;
  }
  if (args->scale != kBoxBladeScale) log::info("world scale: {}", args->scale.text());
  const int code = run(*args, store);
  // Any return here is a clean exit, a failed start included; only a crash
  // leaves the crash guard's lock behind.
  store.endSession();
  log::close();
  return code;
}
