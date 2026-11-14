// --- BoxBlade: the program on BXBE ---
//
// A00//03: the window, the hardware check, the tier and the device; the
// console, cvars and modules; the renderer (frame graph, Slang shaders with
// hot reload, the test pattern) under the dev UI. Options come first, then console lines:
//   --frames N        run N frames, then exit (tests)
//   --hidden          don't show the window (tests)
//   --tier a|b|c      the tier for this run (A hardware RT, B software, C neither); never saved
//   --store DIR       where the tier, the config, the crash guard and the log live
//   --validation / --no-validation   (on by default in debug builds)
//   +set gi 0 +exec bench.cfg ...    console lines, run once the game is up
// Exit codes: 0 fine, 1 failed to start, 2 bad arguments, 3 validation errors.
#include <volk.h>
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <array>
#include <charconv>
#include <deque>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <tracy/Tracy.hpp>

#include "engine/caps.h"
#include "engine/console.h"
#include "engine/cvar.h"
#include "engine/devui.h"
#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/module.h"
#include "engine/renderer.h"
#include "engine/store.h"
#include "engine/swapchain.h"
#include "engine/tier.h"
#include "version.h"

namespace {

using namespace bxbe;

struct Args {
  long long frames = -1;
  bool hidden = false;
  std::optional<Tier> tier;
  std::optional<std::string_view> store;
#ifdef NDEBUG
  bool validation = false;
#else
  bool validation = true;
#endif
  std::vector<std::string> consoleLines;  // from the + arguments
};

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
    } else if (arg == "--hidden") {
      a.hidden = true;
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

std::string joined(const std::vector<std::string>& words) {
  std::string out;
  for (size_t i = 0; i < words.size(); ++i) out += (i ? ", " : "") + words[i];
  return out;
}

// The perf overlay, as a module: off means no overlay.
class OverlayModule : public Module {
 public:
  std::string_view name() const override { return "overlay"; }
  std::string_view help() const override { return "the perf overlay: fps, frame time, device and tier"; }
  std::string_view fallback() const override { return "no overlay"; }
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
  const char* base = SDL_GetBasePath();
  p.spirvDir = std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(base ? base : ""))) / "shaders";
#ifdef BXBE_DEV
  p.sourceDir = BXBE_SHADER_SOURCE_DIR;
  p.slangc = BXBE_SLANGC;
  std::error_code ec;
  if (!std::filesystem::exists(p.sourceDir, ec) || !std::filesystem::exists(p.slangc, ec)) p.sourceDir.clear();
#endif
  return p;
}

// Everything the GPU side owns, rebuilt together when the tier changes.
struct GpuStack {
  Gpu& gpu;
  Swapchain& swapchain;
  DevUi& devui;
  ModuleRegistry& modules;
  Renderer& renderer;
  ShaderLibrary::Paths shaderPaths;
  std::filesystem::path storeDir;
  VkSurfaceKHR surface;
  size_t device;

  bool build(Tier tier, int w, int h) {
    if (!gpu.createDevice(device, tier)) return false;
    if (!swapchain.create(gpu, surface, static_cast<uint32_t>(w), static_cast<uint32_t>(h))) return false;
    if (!devui.initGpu(gpu, swapchain)) return false;
    if (!renderer.create(gpu, swapchain, shaderPaths, storeDir)) return false;
    modules.resolve(tier, gpu.caps);
    return true;
  }
  void tearDown() {
    modules.disableAll();
    if (gpu.device) vkDeviceWaitIdle(gpu.device);
    renderer.destroy();
    devui.shutdownGpu();
    swapchain.destroy();
    gpu.destroyDevice();
  }
};

int run(const Args& args, const Store& store) {
  log::info("BXBE {}", VERSION);
  const bool crashed = store.beginSession();
  if (crashed) log::warn("the last run didn't exit cleanly");

  // Cvars, commands and modules exist before the config is read.
  CvarRegistry cvars;
  Console console(cvars);
  console.scriptDir = store.dir();
  ModuleRegistry modules(cvars);
  modules.add(std::make_unique<OverlayModule>());
  DevUi devui;
  Renderer renderer(modules, [&devui](VkCommandBuffer cmd, const PassContext&) { devui.render(cmd); });
  Cvar& shaderWatch =
      cvars.addBool("shader_watch", true, "recompile shaders as their sources change (dev builds; reload does it by hand)");

  const std::filesystem::path configFile = store.dir() / "config.cfg";
  if (std::filesystem::exists(configFile)) console.execFile(configFile);
  cvars.clearDirty();

  if (!SDL_Init(SDL_INIT_VIDEO)) {
    log::error("SDL_Init: {}", SDL_GetError());
    return 1;
  }
  SDL_WindowFlags flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
  if (args.hidden) flags |= SDL_WINDOW_HIDDEN;
  SDL_Window* window = SDL_CreateWindow("BoxBlade", 1280, 720, flags);
  if (!window) {
    log::error("SDL_CreateWindow: {}", SDL_GetError());
    return 1;
  }
  // volk loads through SDL's loader, so both use the same Vulkan.
  volkInitializeCustom(reinterpret_cast<PFN_vkGetInstanceProcAddr>(SDL_Vulkan_GetVkGetInstanceProcAddr()));

  Uint32 extCount = 0;
  const char* const* sdlExts = SDL_Vulkan_GetInstanceExtensions(&extCount);
  Gpu gpu;
  if (!gpu.createInstance(std::vector<const char*>(sdlExts, sdlExts + extCount), args.validation)) return 1;
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  if (!SDL_Vulkan_CreateSurface(window, gpu.instance, nullptr, &surface)) {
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
  const auto picked = pickDevice(devices, true);
  if (!picked) {
    log::error("no device can run BoxBlade (it needs Vulkan 1.1 with graphics, compute and present)");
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

  if (!devui.init(window, store.dir() / "imgui.ini")) {
    log::error("the dev UI didn't start");
    return 1;
  }
  Swapchain swapchain;
  GpuStack stack{gpu, swapchain, devui, modules, renderer, shaderPaths(), store.dir(), surface, *picked};
  int w = 0, h = 0;
  SDL_GetWindowSizeInPixels(window, &w, &h);
  if (!stack.build(choice.tier, w, h)) return 1;

  bool running = true;
  console.addCommand("quit", "quit", "exits", [&](const CommandArgs&, CommandOutput&) { running = false; });
  console.addCommand("console", "console [0|1]", "opens or closes the console (also the key under Esc)",
                     [&](const CommandArgs& a, CommandOutput& out) {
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
                       std::string_view json = caps.toJson();
                       while (!json.empty()) {
                         const size_t nl = json.find('\n');
                         out.print(std::string(json.substr(0, nl)));
                         json = nl == std::string_view::npos ? std::string_view{} : json.substr(nl + 1);
                       }
                     });

  // Scripted input for headless tests: `after` delays a line by frames, and
  // `type` sends text and Enter through SDL as if typed, so it takes the same
  // path as the keyboard.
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

  for (const std::string& line : args.consoleLines) console.exec(line);

  const std::array<float, 4> clear{0.06f, 0.07f, 0.09f, 1.0f};
  bool minimised = false, stale = false;
  int exitCode = 0;
  const double ticksPerSecond = static_cast<double>(SDL_GetPerformanceFrequency());
  Uint64 statsStart = SDL_GetPerformanceCounter();
  int statsFrames = 0;
  OverlayInfo overlay{VERSION, caps.name, "", 0.0, 0.0};

  while (running && (args.frames < 0 || drawn < args.frames)) {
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
      if (devui.processEvent(e)) continue;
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
      SDL_GetWindowSizeInPixels(window, &w, &h);
      if (!stack.build(t, w, h)) {
        exitCode = 1;
        break;
      }
    }
    if (minimised) {
      SDL_WaitEventTimeout(nullptr, 100);
      continue;
    }
    if (stale) {
      SDL_GetWindowSizeInPixels(window, &w, &h);
      if (!swapchain.recreate(static_cast<uint32_t>(w), static_cast<uint32_t>(h))) {
        exitCode = 1;
        break;
      }
      devui.swapchainRebuilt(swapchain);
      renderer.swapchainChanged(swapchain);
      stale = false;
    }

    const Uint64 now = SDL_GetPerformanceCounter();
    ++statsFrames;
    if (now - statsStart >= static_cast<Uint64>(ticksPerSecond / 2)) {
      const double seconds = static_cast<double>(now - statsStart) / ticksPerSecond;
      overlay.fps = statsFrames / seconds;
      overlay.frameMs = 1000.0 * seconds / statsFrames;
      statsStart = now;
      statsFrames = 0;
    }
    overlay.tier = tierName(*parseTier(tierCvar.getString()));
    overlay.gpu.clear();
    for (const auto& t : renderer.timings()) overlay.gpu.emplace_back(t.name, t.ms);

    devui.newFrame();
    devui.drawConsole(console);
    if (modules.active("overlay")) devui.drawOverlay(overlay);
    renderer.update(shaderWatch.getBool());
    const auto before = [&](VkCommandBuffer cmd, uint32_t f) { renderer.recordOffscreen(cmd, f); };
    const auto inPass = [&](VkCommandBuffer cmd, uint32_t f) { renderer.recordInPass(cmd, f); };
    switch (swapchain.draw(clear, before, inPass)) {
      case Swapchain::Frame::Drawn: ++drawn; break;
      case Swapchain::Frame::Stale: stale = true; break;
      case Swapchain::Frame::Failed: running = false; exitCode = 1; break;
    }
    FrameMark;
  }
  log::info("{} frames drawn", drawn);
  if (cvars.dirty()) store.saveText("config.cfg", cvars.configText());

  stack.tearDown();
  devui.shutdown();
  SDL_Vulkan_DestroySurface(gpu.instance, surface, nullptr);
  const uint32_t errors = gpu.validationErrors();
  gpu.destroyInstance();
  SDL_DestroyWindow(window);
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
  const Store store(args->store ? std::filesystem::path(std::u8string(
                                      reinterpret_cast<const char8_t*>(args->store->data()), args->store->size()))
                                : defaultStoreDir("BoxBlade", "BXBE"));
  log::open(store.dir() / "bxbe.log");
  const int code = run(*args, store);
  // Any return here is a clean exit, a failed start included; only a crash
  // leaves the crash guard's lock behind.
  store.endSession();
  log::close();
  return code;
}
