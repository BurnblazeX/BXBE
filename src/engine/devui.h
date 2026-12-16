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
#include "engine/perf.h"

struct SDL_Window;
union SDL_Event;
struct ImGuiInputTextCallbackData;
struct ImTextureData;
struct ImVec4;

namespace bxbe {

class Gpu;
class PerfGraph;
class RenderTarget;

// What the perf panel shows beside the graph's series.
struct PerfGraphInfo {
  uint32_t width = 0, height = 0;  // the scene, in pixels
  float renderScale = 1;           // of the picture's size, a side
  float displayScale = 1;
  size_t triangles = 0;  // the terrain's
  std::string device, tier;
  std::vector<std::pair<std::string, double>> passes;  // GPU ms a pass, averaged over half a second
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
  void drawVersion(const std::string& version);  // bottom right
  // The side panel's icons: one RGBA8 picture (sRGB, rows top-down) that
  // replaces the last, after waiting for the GPU to be done with it - so set
  // it before anything this frame draws from the old one. The pixels are
  // kept: a new device gets them again.
  void setIconSheet(std::vector<uint8_t> rgba, int width, int height);
  // ImGui's texture for it (ImTextureData::GetTexRef); null until set.
  ImTextureData* iconSheet() const { return icons_; }
  // Over everything, in the window's coordinates: line segments (x0, y0, x1,
  // y1) in a colour (0xRRGGBB), and a label (the editor's cursor and drag size).
  // behindUi: under ImGui's windows (the debug views), else over everything.
  void drawOverlayLines(const std::vector<std::array<float, 4>>& segments, uint32_t rgb, bool behindUi = false);
  void drawOverlayText(float x, float y, const std::string& text);
  // An sRGB colour (0..1) as ImGui draws it on this window's target, for draw lists.
  uint32_t drawColour(float r, float g, float b) const;
  // A prompt low in the middle of the picture: a key in its cap, then what it does ("[F] to exit").
  void drawPrompt(const std::string& key, const std::string& text);
  // Phones: Q, E, Cast and the console key as buttons, bottom left.
  // Returns the one tapped ('q', 'e', 'c' or '`'), else 0. casting lights Cast.
  // left: window coordinates they start right of (a panel open there).
  char drawTouchButtons(bool casting, bool torching = false, float left = 0);
  // Phones: the Use button, bottom right over the version; none (and no
  // rect) when label is empty. Whether
  // it was tapped.
  bool drawUseButton(const std::string& label);
  // Whether a point (window coordinates) is on last frame's buttons: a tap
  // there isn't a click on the world.
  bool overTouchButtons(float x, float y) const;
  // The perf panel, top right: the frame time graph (WebBXB tools/perf.js),
  // the device and tier, and the GPU's time a pass.
  // size: its scale, text and all (perf_size; phones smaller).
  void drawPerfGraph(const PerfGraph& graph, const PerfGraphInfo& info, float size = 1.0f);
  // The warm-up screen: pipelines being built for this GPU (plan 2.0).
  void drawProgress(size_t done, size_t total);
  // The loading screen between zones: black over the scene (under the
  // console), the zone's name and a pulse; alpha fades it out.
  void drawLoading(const std::string& zone, float alpha);
  void render(VkCommandBuffer cmd);  // inside the frame's render pass

  bool consoleOpen() const { return consoleOpen_; }
  // ImGui has the keyboard (a text field, the console): the game leaves the keys alone.
  bool wantsKeyboard() const;
  bool wantsMouse() const;  // over a window of its own
  // Faded (the default): grey-blue and soft. Dark: ImGui's own dark theme.
  void setTheme(bool faded);
  void setConsoleOpen(bool open);
  // An sRGB colour (0xrrggbb) as the target wants it, for ImGui's draw lists (no theme).
  unsigned plain(uint32_t rgb, float alpha = 1) const;

 private:
  static int inputCallback(ImGuiInputTextCallbackData* data);
  ImVec4 colour(const ImVec4& theme) const;  // the theme's colour, as the target wants it
  void applyTheme();
  void makeIconTexture();
  void dropIconTexture();

  SDL_Window* window_ = nullptr;
  bool faded_ = true;   // the faded grey-blue theme (devui_theme)
  bool linear_ = false;  // the target is sRGB: colours go in linear
  bool context_ = false;
  bool gpu_ = false;  // both backends are running
  bool frame_ = false;
  std::string iniFile_;
  VkRenderPass renderPass_ = VK_NULL_HANDLE;
  int quarterTurns_ = 0;  // the swapchain's pre-rotation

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

  // The perf graph's picture, rebuilt at most kRepaintHz a second (every
  // frame is still sampled) and drawn from here in between: working it out
  // every frame was most of the dev UI's CPU time. Rects are in pixels from
  // their graph's top left; runs of equal columns are merged.
  struct PerfRect {
    float x0, y0, x1, y1;
    uint32_t rgb;
  };
  struct PerfPicture {
    double builtAt = -1e9;  // ImGui's clock, seconds
    float width = 0;
    FrameSummary frames;
    PerfGraph::Averages averages;
    double barScale = 0, breakScale = 0;
    std::vector<PerfRect> bars, stack;
    std::vector<std::array<float, 2>> gpuLine;
  };
  void buildPerfPicture(const PerfGraph& graph, float width, float graphH);
  PerfPicture perf_;
  float touchRect_[4] = {};  // x0, y0, x1, y1; empty when not drawn
  float useRect_[4] = {};    // the Use button's

  VkDevice device_ = VK_NULL_HANDLE;
  ImTextureData* icons_ = nullptr;
  std::vector<uint8_t> iconRgba_;
  int iconWidth_ = 0, iconHeight_ = 0;
};

}  // namespace bxbe
