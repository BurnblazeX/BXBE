#pragma once

// --- Dev UI: Dear ImGui over the frame (plan §8) ---
//
// The console (opened with the key under Esc), and the perf overlay. ImGui's
// context lives for the whole run; its backends (SDL and Vulkan, together) are
// torn down and rebuilt with the device (a tier change).
#include <volk.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "engine/console.h"
#include "engine/log.h"

struct SDL_Window;
union SDL_Event;
struct ImGuiInputTextCallbackData;
struct ImVec4;

namespace bxbe {

class Gpu;
class RenderTarget;

struct OverlayInfo {
  std::string version;
  std::string device;
  std::string tier;
  double frameMs = 0;
  double fps = 0;
  std::vector<std::pair<std::string, double>> gpu;  // pass, ms; "gpu" is the frame
};

class DevUi {
 public:
  bool init(SDL_Window* window, const std::filesystem::path& iniFile);
  bool initGpu(Gpu& gpu, const RenderTarget& swapchain);
  void swapchainRebuilt(const RenderTarget& swapchain);
  void shutdownGpu();
  void shutdown();

  // Returns true when the event was the console key (and is used up).
  bool processEvent(const SDL_Event& event);

  void newFrame();
  void drawConsole(Console& console);
  void drawOverlay(const OverlayInfo& info);
  // The warm-up screen: pipelines being built for this GPU (plan 2.0).
  void drawProgress(size_t done, size_t total);
  void render(VkCommandBuffer cmd);  // inside the frame's render pass

  bool consoleOpen() const { return consoleOpen_; }
  // ImGui has the keyboard (a text field, the console): the game leaves the keys alone.
  bool wantsKeyboard() const;
  // Faded (the default): grey-blue and soft. Dark: ImGui's own dark theme.
  void setTheme(bool faded);
  void setConsoleOpen(bool open);

 private:
  static int inputCallback(ImGuiInputTextCallbackData* data);
  ImVec4 colour(const ImVec4& theme) const;  // the theme's colour, as the target wants it
  void applyTheme();

  SDL_Window* window_ = nullptr;
  bool faded_ = true;   // the faded grey-blue theme (devui_theme)
  bool linear_ = false;  // the target is sRGB: colours go in linear
  bool context_ = false;
  bool gpu_ = false;  // both backends are running
  bool frame_ = false;
  std::string iniFile_;
  VkRenderPass renderPass_ = VK_NULL_HANDLE;

  bool consoleOpen_ = false;
  bool focusInput_ = false;
  bool swallowText_ = false;  // the console key's character
  bool scrollToBottom_ = true;
  char input_[512] = {};
  std::vector<log::Line> lines_;
  uint64_t lastSeq_ = 0;
  std::vector<std::string> history_;
  int historyPos_ = -1;  // -1: editing a new line
  Console* console_ = nullptr;  // for the input callback
};

}  // namespace bxbe
