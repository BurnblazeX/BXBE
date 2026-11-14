// --- BoxBlade: the program on BXBE ---
//
// A00//01: the window, the hardware check, the tier and the device; each
// frame clears the screen. Options:
//   --frames N        run N frames, then exit (tests)
//   --hidden          don't show the window (tests)
//   --tier NAME       potato, software or hardware for this run; never saved
//   --store DIR       where the tier, the crash guard and the log live
//   --validation / --no-validation   (on by default in debug builds)
// Exit codes: 0 fine, 1 failed to start, 2 bad arguments, 3 validation errors.
#include <volk.h>
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <array>
#include <charconv>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/caps.h"
#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/store.h"
#include "engine/swapchain.h"
#include "engine/tier.h"
#include "version.h"

namespace {

struct Args {
  long long frames = -1;
  bool hidden = false;
  std::optional<bxbe::Tier> tier;
  std::optional<std::string_view> store;
#ifdef NDEBUG
  bool validation = false;
#else
  bool validation = true;
#endif
};

std::optional<Args> parseArgs(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg = argv[i];
    auto value = [&]() -> std::optional<std::string_view> {
      if (i + 1 >= argc) return std::nullopt;
      return std::string_view(argv[++i]);
    };
    if (arg == "--frames") {
      auto v = value();
      if (!v || std::from_chars(v->data(), v->data() + v->size(), a.frames).ec != std::errc{} || a.frames < 0) {
        bxbe::log::error("--frames takes a count");
        return std::nullopt;
      }
    } else if (arg == "--hidden") {
      a.hidden = true;
    } else if (arg == "--tier") {
      auto v = value();
      a.tier = v ? bxbe::parseTier(*v) : std::nullopt;
      if (!a.tier) {
        bxbe::log::error("--tier takes potato, software or hardware");
        return std::nullopt;
      }
    } else if (arg == "--store") {
      a.store = value();
      if (!a.store) {
        bxbe::log::error("--store takes a directory");
        return std::nullopt;
      }
    } else if (arg == "--validation") {
      a.validation = true;
    } else if (arg == "--no-validation") {
      a.validation = false;
    } else {
      bxbe::log::error("unknown argument {}", arg);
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

int run(const Args& args, const bxbe::Store& store) {
  using namespace bxbe;
  log::info("BXBE {}", VERSION);
  const bool crashed = store.beginSession();
  if (crashed) log::warn("the last run didn't exit cleanly");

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
  std::vector<const char*> exts(sdlExts, sdlExts + extCount);

  Gpu gpu;
  if (!gpu.createInstance(exts, args.validation)) return 1;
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
              apiVersionText(d.apiVersion), d.driverName.empty() ? "" : d.driverName,
              d.driverInfo.empty() ? driverVersionText(d.vendorId, d.driverVersion) : d.driverInfo,
              ceiling ? tierName(*ceiling) : "none");
    if (ceiling && *ceiling != Tier::Hardware) log::info("  no hardware tier: needs {}", joined(missingFor(Tier::Hardware, d)));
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
  log::info("running on {}, tier {} ({})", caps.name, tierName(choice.tier), choice.why);

  if (!gpu.createDevice(*picked, choice.tier)) return 1;
  int w = 0, h = 0;
  SDL_GetWindowSizeInPixels(window, &w, &h);
  Swapchain swapchain;
  if (!swapchain.create(gpu, surface, static_cast<uint32_t>(w), static_cast<uint32_t>(h))) return 1;

  const std::array<float, 4> clear{0.06f, 0.07f, 0.09f, 1.0f};
  bool running = true, minimised = false, stale = false;
  long long drawn = 0;
  int exitCode = 0;
  while (running && (args.frames < 0 || drawn < args.frames)) {
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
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
      stale = false;
    }
    switch (swapchain.draw(clear)) {
      case Swapchain::Frame::Drawn: ++drawn; break;
      case Swapchain::Frame::Stale: stale = true; break;
      case Swapchain::Frame::Failed: running = false; exitCode = 1; break;
    }
  }
  log::info("{} frames drawn", drawn);

  swapchain.destroy();
  gpu.destroyDevice();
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
  const bxbe::Store store(args->store ? std::filesystem::path(std::u8string(
                                            reinterpret_cast<const char8_t*>(args->store->data()), args->store->size()))
                                      : bxbe::defaultStoreDir("BoxBlade", "BXBE"));
  bxbe::log::open(store.dir() / "bxbe.log");
  const int code = run(*args, store);
  // Any return here is a clean exit, a failed start included; only a crash
  // leaves the crash guard's lock behind.
  store.endSession();
  bxbe::log::close();
  return code;
}
