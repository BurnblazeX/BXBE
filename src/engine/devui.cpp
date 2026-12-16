#include "engine/devui.h"

#include <SDL3/SDL.h>
#include <imgui.h>
#include <imgui_internal.h>  // RegisterUserTexture
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>

#include "engine/gpu.h"
#include "engine/perf.h"
#include "engine/rendertarget.h"

namespace bxbe {
namespace {

constexpr size_t kMaxLines = 4000;

void checkVk(VkResult r) {
  if (r < 0) log::error("ImGui's Vulkan backend: VkResult {}", static_cast<int>(r));
}

// ImGui's colours are sRGB values. On an sRGB target the hardware encodes
// what the shader writes, so they go in as linear values or the UI washes out.
float srgbToLinear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
float linearToSrgb(float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f; }

bool isSrgb(VkFormat f) {
  return f == VK_FORMAT_B8G8R8A8_SRGB || f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}

ImVec4 colourFor(const log::Line& line) {
  if (line.level == log::Level::Error) return {1.0f, 0.45f, 0.45f, 1.0f};
  if (line.level == log::Level::Warn) return {1.0f, 0.8f, 0.35f, 1.0f};
  if (line.text.starts_with("> ")) return {0.6f, 0.75f, 0.9f, 1.0f};
  return {0.85f, 0.85f, 0.85f, 1.0f};
}

}  // namespace

bool DevUi::init(SDL_Window* window, const std::filesystem::path& iniFile) {
  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  context_ = true;
  ImGuiIO& io = ImGui::GetIO();
  iniFile_ = iniFile.string();
  io.IniFilename = iniFile_.c_str();

  float scale = SDL_GetWindowDisplayScale(window);
  if (scale <= 0.0f) scale = 1.0f;
  ImGuiStyle& style = ImGui::GetStyle();
  style.ScaleAllSizes(scale);
  style.FontScaleDpi = scale;
  window_ = window;
  return true;
}

bool DevUi::initGpu(Gpu& gpu, const RenderTarget& swapchain) {
  // Both backends start and stop together: the Vulkan backend's shutdown
  // destroys every viewport's platform data, the main window's included, and
  // the SDL backend would then drop all input as belonging to no window.
  if (!ImGui_ImplSDL3_InitForVulkan(window_)) {
    log::error("ImGui's SDL backend didn't start");
    return false;
  }
  linear_ = isSrgb(swapchain.format());
  applyTheme();
  ImGui_ImplVulkan_InitInfo info{};
  info.ApiVersion = gpu.instanceVersion;
  info.Instance = gpu.instance;
  info.PhysicalDevice = gpu.physical;
  info.Device = gpu.device;
  info.QueueFamily = gpu.queueFamily;
  info.Queue = gpu.queue;
  info.DescriptorPoolSize = 16;  // the backend makes its own pool
  info.MinImageCount = swapchain.minImageCount();
  info.ImageCount = std::max(swapchain.imageCount(), swapchain.minImageCount());
  info.PipelineInfoMain.RenderPass = swapchain.renderPass();
  info.PipelineInfoMain.Subpass = 0;
  info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
  info.CheckVkResultFn = checkVk;
  if (!ImGui_ImplVulkan_Init(&info)) {
    log::error("ImGui's Vulkan backend didn't start");
    ImGui_ImplSDL3_Shutdown();
    return false;
  }
  renderPass_ = swapchain.renderPass();
  quarterTurns_ = swapchain.quarterTurns();
  device_ = gpu.device;
  gpu_ = true;
  makeIconTexture();  // the last device's icons, again
  if (!ImGui::GetMainViewport()->PlatformHandle) {
    log::error("ImGui lost the main window: the console won't take input");
    return false;
  }
  return true;
}

ImVec4 DevUi::colour(const ImVec4& theme) const {
  // Faded: ImGui's dark theme with each colour run through the sRGB curve
  // once more, so greys rise and blues soften. It's the look A00//02 had by
  // accident (the colours encoded twice), kept on purpose.
  ImVec4 c = theme;
  if (faded_) c = {linearToSrgb(c.x), linearToSrgb(c.y), linearToSrgb(c.z), c.w};
  if (linear_) c = {srgbToLinear(c.x), srgbToLinear(c.y), srgbToLinear(c.z), c.w};
  return c;
}

void DevUi::setTheme(bool faded) {
  faded_ = faded;
  applyTheme();
}

void DevUi::applyTheme() {
  if (!context_) return;
  ImGuiStyle dark;
  ImGui::StyleColorsDark(&dark);
  ImGuiStyle& style = ImGui::GetStyle();
  for (int i = 0; i < ImGuiCol_COUNT; ++i) style.Colors[i] = colour(dark.Colors[i]);
}

void DevUi::swapchainRebuilt(const RenderTarget& swapchain) {
  if (!gpu_) return;
  quarterTurns_ = swapchain.quarterTurns();
  ImGui_ImplVulkan_SetMinImageCount(swapchain.minImageCount());
  if (swapchain.renderPass() != renderPass_) {  // the surface format changed
    ImGui_ImplVulkan_PipelineInfo pipeline{};
    pipeline.RenderPass = swapchain.renderPass();
    pipeline.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ImGui_ImplVulkan_CreateMainPipeline(&pipeline);
    renderPass_ = swapchain.renderPass();
  }
}

void DevUi::shutdownGpu() {
  if (frame_) {
    ImGui::EndFrame();
    frame_ = false;
  }
  if (gpu_) {
    dropIconTexture();
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplSDL3_Shutdown();
  }
  gpu_ = false;
}

void DevUi::shutdown() {
  shutdownGpu();
  if (context_) ImGui::DestroyContext();
  context_ = false;
}

void DevUi::setConsoleOpen(bool open) {
  if (open && !consoleOpen_) {
    focusInput_ = true;
    scrollToBottom_ = true;
  }
  consoleOpen_ = open;
}

bool DevUi::processEvent(const SDL_Event& e) {
  if ((e.type == SDL_EVENT_KEY_DOWN || e.type == SDL_EVENT_KEY_UP) && e.key.scancode == SDL_SCANCODE_GRAVE) {
    if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat) {
      setConsoleOpen(!consoleOpen_);
      swallowText_ = true;  // its character arrives in the same batch of events
    }
    return true;
  }
  if (e.type == SDL_EVENT_TEXT_INPUT && swallowText_) {
    swallowText_ = false;
    return true;
  }
  if (gpu_) ImGui_ImplSDL3_ProcessEvent(&e);
  return false;
}

void DevUi::newFrame() {
  swallowText_ = false;
  if (frame_) ImGui::EndFrame();  // the last frame wasn't drawn (minimised, stale)
  ImGui_ImplVulkan_NewFrame();
  ImGui_ImplSDL3_NewFrame();
  ImGui::NewFrame();
  frame_ = true;
}

int DevUi::inputCallback(ImGuiInputTextCallbackData* d) {
  auto* self = static_cast<DevUi*>(d->UserData);
  if (d->EventFlag == ImGuiInputTextFlags_CallbackCompletion && self->console_) {
    int start = d->CursorPos;
    while (start > 0 && !std::isspace(static_cast<unsigned char>(d->Buf[start - 1])) && d->Buf[start - 1] != ';') --start;
    const std::string word(d->Buf + start, d->Buf + d->CursorPos);
    const std::vector<std::string> matches = self->console_->complete(word);
    if (matches.empty()) return 0;
    std::string common = matches.front();
    for (const std::string& m : matches) {
      size_t n = 0;
      while (n < common.size() && n < m.size() && common[n] == m[n]) ++n;
      common.resize(n);
    }
    if (matches.size() > 1) {
      std::string list;
      for (size_t i = 0; i < matches.size() && i < 40; ++i) list += "  " + matches[i];
      if (matches.size() > 40) list += "  ...";
      log::info("{}", list);
    }
    const std::string insert = matches.size() == 1 ? matches.front() + " " : common;
    d->DeleteChars(start, d->CursorPos - start);
    d->InsertChars(start, insert.c_str());
  } else if (d->EventFlag == ImGuiInputTextFlags_CallbackHistory && !self->history_.empty()) {
    const int size = static_cast<int>(self->history_.size());
    int& pos = self->historyPos_;
    if (d->EventKey == ImGuiKey_UpArrow) {
      pos = pos == -1 ? size - 1 : std::max(0, pos - 1);
    } else if (d->EventKey == ImGuiKey_DownArrow && pos != -1) {
      pos = pos + 1 >= size ? -1 : pos + 1;
    }
    d->DeleteChars(0, d->BufTextLen);
    if (pos != -1) d->InsertChars(0, self->history_[pos].c_str());
  }
  return 0;
}

void DevUi::drawConsole(Console& console) {
  // Collect the log even while closed, so opening it shows what happened.
  bool newLines = false;
  for (log::Line& l : log::since(lastSeq_)) {
    lastSeq_ = l.seq;
    lines_.push_back(std::move(l));
    newLines = true;
  }
  if (lines_.size() > kMaxLines) lines_.erase(lines_.begin(), lines_.begin() + (lines_.size() - kMaxLines));
  if (!consoleOpen_) return;
  console_ = &console;

  const ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(vp->WorkPos);
  ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x, vp->WorkSize.y * 0.45f));
  ImGui::SetNextWindowBgAlpha(0.92f);
  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                                 ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
                                 ImGuiWindowFlags_NoDocking;
  if (ImGui::Begin("Console", nullptr, flags)) {
    const float inputHeight = ImGui::GetFrameHeightWithSpacing();
    if (ImGui::BeginChild("log", ImVec2(0, -inputHeight), ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar)) {
      const bool atBottom = ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 1.0f;
      ImGuiListClipper clipper;
      clipper.Begin(static_cast<int>(lines_.size()));
      while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
          const log::Line& l = lines_[static_cast<size_t>(i)];
          const ImVec4 c = colour(colourFor(l));
          ImGui::PushStyleColor(ImGuiCol_Text, c);
          ImGui::TextUnformatted(l.text.c_str(), l.text.c_str() + l.text.size());
          ImGui::PopStyleColor();
        }
      }
      if (scrollToBottom_ || (newLines && atBottom)) ImGui::SetScrollHereY(1.0f);
      scrollToBottom_ = false;
    }
    ImGui::EndChild();

    ImGui::PushItemWidth(-1.0f);
    if (focusInput_) {
      ImGui::SetKeyboardFocusHere();
      focusInput_ = false;
    }
    const ImGuiInputTextFlags inputFlags = ImGuiInputTextFlags_EnterReturnsTrue |
                                           ImGuiInputTextFlags_CallbackCompletion |
                                           ImGuiInputTextFlags_CallbackHistory;
    if (ImGui::InputText("##input", input_, sizeof(input_), inputFlags, &DevUi::inputCallback, this)) {
      std::string line = input_;
      line.erase(0, line.find_first_not_of(" \t"));
      line.erase(line.find_last_not_of(" \t") + 1);
      if (!line.empty()) {
        if (history_.empty() || history_.back() != line) history_.push_back(line);
        console.exec(line);
      }
      input_[0] = '\0';
      historyPos_ = -1;
      scrollToBottom_ = true;
      ImGui::SetKeyboardFocusHere(-1);  // keep typing
    }
    ImGui::PopItemWidth();
  }
  ImGui::End();
}

void DevUi::drawVersion(const std::string& version) {
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  const float pad = 10.0f * ImGui::GetStyle().FontScaleDpi;
  ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - pad, vp->WorkPos.y + vp->WorkSize.y - pad),
                          ImGuiCond_Always, ImVec2(1.0f, 1.0f));
  ImGui::SetNextWindowBgAlpha(0.6f);
  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                 ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoDocking;
  if (ImGui::Begin("##version", nullptr, flags)) ImGui::Text("BXBE %s", version.c_str());
  ImGui::End();
}

unsigned DevUi::plain(uint32_t rgb, float alpha) const {
  ImVec4 c{((rgb >> 16) & 255) / 255.0f, ((rgb >> 8) & 255) / 255.0f, (rgb & 255) / 255.0f, alpha};
  if (linear_) c = {srgbToLinear(c.x), srgbToLinear(c.y), srgbToLinear(c.z), c.w};
  return ImGui::ColorConvertFloat4ToU32(c);
}

namespace {

constexpr double kBudget60 = 1000.0 / 60, kBudget30 = 1000.0 / 30;
constexpr double kRepaintHz = 60;
constexpr uint32_t kSectionColours[PerfGraph::kSections] = {0x60a5fa, 0xa78bfa, 0xf472b6, 0xfbbf24};
constexpr uint32_t kGpuColour = 0xf8fafc, kText = 0xe5e7eb, kDim = 0x9ca3af;

uint32_t barColour(double ms) { return ms <= kBudget60 ? 0x4ade80 : ms <= kBudget30 ? 0xfacc15 : 0xf87171; }

}  // namespace

void DevUi::buildPerfPicture(const PerfGraph& g, float width, float graphH) {
  PerfPicture& p = perf_;
  p.width = width;
  p.frames = g.frames.stats();
  p.averages = g.averages();
  p.bars.clear();
  p.stack.clear();
  p.gpuLine.clear();
  const int columns = static_cast<int>(width);
  std::vector<double> v, t;
  g.frames.series(v, t);
  const double end = g.frames.newest().value_or(0), start = end - PerfGraph::kWindowMs;
  const std::vector<int> cols = worstPerColumn(v, t, end, PerfGraph::kWindowMs, columns);
  auto add = [](std::vector<PerfRect>& out, size_t* last, float x, float y0, float y1, uint32_t rgb) {
    if (y1 - y0 < 0.5f) return;
    if (*last < out.size()) {
      PerfRect& r = out[*last];
      if (r.x1 == x && r.y0 == y0 && r.y1 == y1 && r.rgb == rgb) {
        r.x1 = x + 1;
        return;
      }
    }
    *last = out.size();
    out.push_back({x, y0, x + 1, y1, rgb});
  };

  // The frame times, scaled to the 95th percentile (a single long hitch would
  // flatten the rest), never tighter than the 30 fps budget.
  p.barScale = std::max(kBudget30, p.frames.p95);
  size_t lastBar = SIZE_MAX;
  for (int c = 0; c < columns; ++c) {
    const int i = cols[static_cast<size_t>(c)];
    if (i < 0) continue;
    const double ms = v[static_cast<size_t>(i)];
    const float h = std::round(std::min(graphH, static_cast<float>(ms / p.barScale) * graphH));
    add(p.bars, &lastBar, static_cast<float>(c), graphH - h, graphH, barColour(ms));
  }

  // The CPU's sections for the frame each column shows, scaled to the frame's
  // own time so the stages aren't slivers at high rates; the GPU's time a
  // line over them, the worst that landed in each column.
  std::vector<double> gv, gt;
  g.gpu.series(gv, gt);
  std::vector<double> gpuAt(static_cast<size_t>(columns), -1);
  double gpuMax = 0;
  for (size_t i = 0; i < gv.size(); ++i) {
    if (gt[i] < start) continue;
    gpuMax = std::max(gpuMax, gv[i]);
    const int c = std::clamp(static_cast<int>((gt[i] - start) / PerfGraph::kWindowMs * columns), 0, columns - 1);
    gpuAt[static_cast<size_t>(c)] = std::max(gpuAt[static_cast<size_t>(c)], gv[i]);
  }
  p.breakScale = std::max({1.0, p.frames.p95, gpuMax}) * 1.1;
  std::array<std::vector<double>, PerfGraph::kSections> sec;
  for (size_t k = 0; k < PerfGraph::kSections; ++k) sec[k] = g.sections[k].values();
  std::array<size_t, PerfGraph::kSections> lastStack;
  lastStack.fill(SIZE_MAX);
  for (int c = 0; c < columns; ++c) {
    const int i = cols[static_cast<size_t>(c)];
    if (i < 0) continue;
    double acc = 0;
    float below = graphH;
    for (size_t k = 0; k < PerfGraph::kSections; ++k) {
      acc += static_cast<size_t>(i) < sec[k].size() ? sec[k][static_cast<size_t>(i)] : 0.0;
      const float top = graphH - std::round(std::min(graphH, static_cast<float>(acc / p.breakScale) * graphH));
      add(p.stack, &lastStack[k], static_cast<float>(c), top, below, kSectionColours[k]);
      below = top;
    }
  }
  for (int c = 0; c < columns; ++c) {
    const double ms = gpuAt[static_cast<size_t>(c)];
    if (ms < 0) continue;
    p.gpuLine.push_back({c + 0.5f, graphH - std::min(graphH, static_cast<float>(ms / p.breakScale) * graphH)});
  }
}

void DevUi::drawPerfGraph(const PerfGraph& g, const PerfGraphInfo& info, float size) {
  // WebBXB's layout: the frame times as bars (green within 60 fps, yellow
  // within 30, red past it) against the 60 and 30 fps lines; under them the
  // CPU's sections stacked for the same frames, the GPU's time a line over
  // them; the window's averages; then the device, tier and GPU time a pass.
  const float scale = ImGui::GetStyle().FontScaleDpi * size;
  const float width = std::floor(300.0f * scale), graphH = std::floor(64.0f * scale);
  const double now = ImGui::GetTime();
  if (width != perf_.width || now - perf_.builtAt >= 1.0 / kRepaintHz - 0.001) {
    buildPerfPicture(g, width, graphH);
    perf_.builtAt = now;
  }
  const PerfPicture& p = perf_;

  const ImGuiViewport* vp = ImGui::GetMainViewport();
  const float pad = 8.0f * scale;
  const float top = vp->WorkPos.y + pad + (consoleOpen_ ? vp->WorkSize.y * 0.45f : 0.0f);
  ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - pad, top), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                 ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoDocking;
  // Black at 0.65 as WebBXB's, not the theme's grey: its text stays legible
  // over the sky. A browser blends in sRGB; an sRGB target blends in linear,
  // where 0.9 looks as dark.
  ImGui::PushStyleColor(ImGuiCol_WindowBg, plain(0x000000, linear_ ? 0.9f : 0.65f));
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(4.0f * scale, 2.0f * scale));
  const bool open = ImGui::Begin("##perfgraph", nullptr, flags);
  ImGui::PopStyleVar();
  ImGui::PopStyleColor();
  if (!open) {
    ImGui::End();
    return;
  }
  ImGui::SetWindowFontScale(size);
  ImDrawList* dl = ImGui::GetWindowDrawList();
  const FrameSummary& s = p.frames;
  const PerfGraph::Averages& a = p.averages;
  const float left = ImGui::GetCursorPosX();  // in the window
  const float x0 = ImGui::GetCursorScreenPos().x;

  auto put = [&](uint32_t rgb, const char* str) {
    ImGui::PushStyleColor(ImGuiCol_Text, plain(rgb));
    ImGui::TextUnformatted(str);
    ImGui::PopStyleColor();
  };
  auto at = [&](float x, uint32_t rgb, const char* str) {  // on the line before, x from the left
    ImGui::SameLine(left + x);
    put(rgb, str);
  };
  auto right = [&](float end, uint32_t rgb, const char* str) { at(end - ImGui::CalcTextSize(str).x, rgb, str); };
  auto rects = [&](const std::vector<PerfRect>& rs, ImVec2 o) {
    for (const PerfRect& r : rs) dl->AddRectFilled(ImVec2(o.x + r.x0, o.y + r.y0), ImVec2(o.x + r.x1, o.y + r.y1), plain(r.rgb));
  };
  char buf[128];

  std::snprintf(buf, sizeof(buf), "%.0f fps   %.2f ms", s.fps, s.avg);
  put(kText, buf);
  if (info.renderScale < 0.999f) {
    std::snprintf(buf, sizeof(buf), "%ux%u at %.2g", info.width, info.height, info.renderScale);
  } else {
    std::snprintf(buf, sizeof(buf), "%ux%u", info.width, info.height);
  }
  right(width, kDim, buf);
  std::snprintf(buf, sizeof(buf), "1%% low %.0f   max %.1f ms", s.low1, s.max);
  put(kText, buf);
  std::snprintf(buf, sizeof(buf), "scale %.2g", info.displayScale);
  right(width, kDim, buf);

  {
    const ImVec2 o = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(width, graphH));
    for (double budget : {kBudget60, kBudget30}) {
      const float y = o.y + graphH - static_cast<float>(budget / p.barScale) * graphH;
      dl->AddLine(ImVec2(x0, y), ImVec2(x0 + width, y), plain(0xffffff, 0.22f));
    }
    rects(p.bars, o);
  }
  ImGui::Dummy(ImVec2(width, 2.0f * scale));
  std::snprintf(buf, sizeof(buf), "scale %.1f ms", p.breakScale);
  ImGui::SetCursorPosX(left + width - ImGui::CalcTextSize(buf).x);
  put(kDim, buf);
  {
    const ImVec2 o = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(width, graphH));
    rects(p.stack, o);
    if (p.gpuLine.size() > 1) {
      std::vector<ImVec2> line;
      line.reserve(p.gpuLine.size());
      for (const auto& q : p.gpuLine) line.emplace_back(o.x + q[0], o.y + q[1]);
      dl->AddPolyline(line.data(), static_cast<int>(line.size()), plain(kGpuColour), 0, 1.0f);
    }
  }

  // The window's averages: the CPU's sections, then the GPU, the wait and the CPU's sum.
  const float col = std::floor(width / 3);
  for (size_t k = 0; k < PerfGraph::kSections; ++k) {
    std::snprintf(buf, sizeof(buf), "%s %.2f", PerfGraph::kNames[k], a.sections[k]);
    if (k % 3) {
      at(col * static_cast<float>(k % 3), kSectionColours[k], buf);
    } else {
      put(kSectionColours[k], buf);
    }
  }
  if (a.hasGpu) {
    std::snprintf(buf, sizeof(buf), "gpu %.2f", a.gpu);
  } else {
    std::snprintf(buf, sizeof(buf), "gpu n/a");
  }
  put(kGpuColour, buf);
  std::snprintf(buf, sizeof(buf), "wait %.2f", a.wait);
  at(col, kDim, buf);
  std::snprintf(buf, sizeof(buf), "cpu %.2f", a.cpu);
  at(2 * col, kText, buf);
  std::snprintf(buf, sizeof(buf), "tris %zu", info.triangles);
  put(kDim, buf);
  if (a.hasGpu) right(width, kText, frameBound(a.cpu, a.gpu, a.cpu + a.gpu, s.avg));

  // The device and tier, and the GPU's time a pass (half-second averages), three to a row.
  ImGui::Separator();
  std::snprintf(buf, sizeof(buf), "%s, %s", info.device.c_str(), info.tier.c_str());
  put(kText, buf);
  for (size_t i = 0; i < info.passes.size(); ++i) {
    std::snprintf(buf, sizeof(buf), "%s %.3f", info.passes[i].first.c_str(), info.passes[i].second);
    if (i % 3) {
      at(col * static_cast<float>(i % 3), kDim, buf);
    } else {
      put(kDim, buf);
    }
  }
  ImGui::End();
}

char DevUi::drawTouchButtons(bool casting, bool torching, float left) {
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  const float scale = ImGui::GetStyle().FontScaleDpi;
  const float pad = 12.0f * scale, size = 56.0f * scale;
  ImGui::SetNextWindowPos(ImVec2(std::max(vp->WorkPos.x, left) + pad, vp->WorkPos.y + vp->WorkSize.y - pad), ImGuiCond_Always,
                          ImVec2(0.0f, 1.0f));
  ImGui::SetNextWindowBgAlpha(0.35f);
  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                 ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoDocking;
  char tapped = 0;
  if (ImGui::Begin("##touch", nullptr, flags)) {
    for (const auto& [label, key] :
         {std::pair{"Q", 'q'}, std::pair{"E", 'e'}, std::pair{"Cast", 'c'}, std::pair{"Torch", 't'}, std::pair{"~", '`'}}) {
      if (key != 'q') ImGui::SameLine();
      const bool lit = (key == 'c' && casting) || (key == 't' && torching);
      if (lit) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
      if (ImGui::Button(label, ImVec2(size, size))) tapped = key;
      if (lit) ImGui::PopStyleColor();
    }
    const ImVec2 at = ImGui::GetWindowPos(), extent = ImGui::GetWindowSize();
    touchRect_[0] = at.x;
    touchRect_[1] = at.y;
    touchRect_[2] = at.x + extent.x;
    touchRect_[3] = at.y + extent.y;
  }
  ImGui::End();
  return tapped;
}

void DevUi::setIconSheet(std::vector<uint8_t> rgba, int width, int height) {
  iconRgba_ = std::move(rgba);
  iconWidth_ = width;
  iconHeight_ = height;
  if (!gpu_) return;
  dropIconTexture();
  makeIconTexture();
}

void DevUi::makeIconTexture() {
  if (!gpu_ || icons_ || iconRgba_.empty() || iconWidth_ <= 0 || iconHeight_ <= 0) return;
  icons_ = IM_NEW(ImTextureData)();
  icons_->Create(ImTextureFormat_RGBA32, iconWidth_, iconHeight_);
  // ImGui's shader writes what it samples: into an sRGB target the pixels go
  // in linear (as the theme's colours do).
  uint8_t* out = icons_->Pixels;
  const size_t n = std::min(iconRgba_.size(), static_cast<size_t>(iconWidth_) * iconHeight_ * 4);
  for (size_t i = 0; i < n; ++i) {
    const uint8_t v = iconRgba_[i];
    out[i] = linear_ && i % 4 != 3 ? static_cast<uint8_t>(std::lround(srgbToLinear(v / 255.0f) * 255.0f)) : v;
  }
  icons_->UseColors = true;
  icons_->SetStatus(ImTextureStatus_WantCreate);
  ImGui::RegisterUserTexture(icons_);
}

void DevUi::dropIconTexture() {
  if (!icons_) return;
  if (icons_->TexID != ImTextureID_Invalid) {
    // The backend frees it now (not frames later): frames in flight may still read it.
    if (device_) vkDeviceWaitIdle(device_);
    icons_->DestroyPixels();  // so it stays destroyed, not made again
    icons_->UnusedFrames = 1 << 20;
    icons_->SetStatus(ImTextureStatus_WantDestroy);
    ImGui_ImplVulkan_UpdateTexture(icons_);
  }
  ImGui::UnregisterUserTexture(icons_);
  IM_DELETE(icons_);
  icons_ = nullptr;
}

void DevUi::drawOverlayLines(const std::vector<std::array<float, 4>>& segments, uint32_t rgb, bool behindUi) {
  ImDrawList* dl = behindUi ? ImGui::GetBackgroundDrawList() : ImGui::GetForegroundDrawList();
  const ImU32 colour = IM_COL32((rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF, 230);
  const float width = 1.5f * ImGui::GetStyle().FontScaleDpi;
  for (const auto& s : segments) dl->AddLine(ImVec2(s[0], s[1]), ImVec2(s[2], s[3]), colour, width);
}

uint32_t DevUi::drawColour(float r, float g, float b) const {
  const auto c = [this](float v) { return linear_ ? srgbToLinear(v) : v; };
  return ImGui::ColorConvertFloat4ToU32(ImVec4(c(r), c(g), c(b), 1));
}

void DevUi::drawOverlayText(float x, float y, const std::string& text) {
  ImDrawList* dl = ImGui::GetForegroundDrawList();
  const ImVec2 size = ImGui::CalcTextSize(text.c_str());
  const float pad = 3.0f * ImGui::GetStyle().FontScaleDpi;
  dl->AddRectFilled(ImVec2(x - pad, y - pad), ImVec2(x + size.x + pad, y + size.y + pad), IM_COL32(20, 24, 32, 200), pad);
  dl->AddText(ImVec2(x, y), IM_COL32(235, 240, 248, 255), text.c_str());
}

void DevUi::drawPrompt(const std::string& key, const std::string& text) {
  ImDrawList* dl = ImGui::GetForegroundDrawList();
  const ImVec2 view = ImGui::GetMainViewport()->Size;
  const float k = ImGui::GetStyle().FontScaleDpi, pad = 6 * k, gap = 8 * k;
  const ImVec2 ks = ImGui::CalcTextSize(key.c_str()), ts = ImGui::CalcTextSize(text.c_str());
  const float capW = ks.x + 2 * pad, w = capW + gap + ts.x + 2 * pad, h = ts.y + 2 * pad;
  const ImVec2 p(std::floor((view.x - w) * 0.5f), std::floor(view.y * 0.78f));
  dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), IM_COL32(20, 24, 32, 200), pad);
  const ImVec2 cap(p.x + pad * 0.5f, p.y + pad * 0.5f);
  dl->AddRectFilled(cap, ImVec2(cap.x + capW - pad * 0.5f, p.y + h - pad * 0.5f), IM_COL32(235, 240, 248, 235), pad * 0.5f);
  dl->AddText(ImVec2(cap.x + (capW - pad * 0.5f - ks.x) * 0.5f, p.y + pad), IM_COL32(20, 24, 32, 255), key.c_str());
  dl->AddText(ImVec2(p.x + capW + gap, p.y + pad), IM_COL32(235, 240, 248, 255), text.c_str());
}

bool DevUi::overTouchButtons(float x, float y) const {
  return (x >= touchRect_[0] && x < touchRect_[2] && y >= touchRect_[1] && y < touchRect_[3]) ||
         (x >= useRect_[0] && x < useRect_[2] && y >= useRect_[1] && y < useRect_[3]);
}

bool DevUi::drawUseButton(const std::string& label) {
  for (float& v : useRect_) v = 0;
  if (label.empty()) return false;
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  const float scale = ImGui::GetStyle().FontScaleDpi;
  const float pad = 12.0f * scale, size = 72.0f * scale;
  // Over the version label (drawVersion), clear of it.
  const float lift = pad + ImGui::GetFrameHeightWithSpacing() + 10.0f * scale;
  ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - pad, vp->WorkPos.y + vp->WorkSize.y - lift),
                          ImGuiCond_Always, ImVec2(1.0f, 1.0f));
  ImGui::SetNextWindowBgAlpha(0.35f);
  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                 ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoDocking;
  bool tapped = false;
  if (ImGui::Begin("##use", nullptr, flags)) {
    const float width = std::max(size, ImGui::CalcTextSize(label.c_str()).x + 2.0f * pad);
    tapped = ImGui::Button((label + "##use").c_str(), ImVec2(width, size));
    const ImVec2 at = ImGui::GetWindowPos(), extent = ImGui::GetWindowSize();
    useRect_[0] = at.x;
    useRect_[1] = at.y;
    useRect_[2] = at.x + extent.x;
    useRect_[3] = at.y + extent.y;
  }
  ImGui::End();
  return tapped;
}

void DevUi::drawProgress(size_t done, size_t total) {
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  const float scale = ImGui::GetStyle().FontScaleDpi;
  ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f),
                          ImGuiCond_Always, ImVec2(0.5f, 0.5f));
  // A fixed size, not auto-fit: ImGui hides an auto-fit window for its first
  // frame while it measures it, and the warm-up may only last a few frames.
  const ImGuiStyle& style = ImGui::GetStyle();
  const float height = 2.0f * ImGui::GetTextLineHeightWithSpacing() + style.ItemSpacing.y + ImGui::GetFrameHeight() +
                       2.0f * style.WindowPadding.y;
  ImGui::SetNextWindowSize(ImVec2(420.0f * scale, height));
  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings |
                                 ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoDocking;
  if (ImGui::Begin("##warmup", nullptr, flags)) {
    ImGui::TextUnformatted("Preparing shaders for this GPU");
    ImGui::TextDisabled("The first launch, or a new driver: this happens once.");
    ImGui::Spacing();
    const float fraction = total ? static_cast<float>(done) / static_cast<float>(total) : 1.0f;
    char label[32];
    std::snprintf(label, sizeof(label), "%zu / %zu", done, total);
    ImGui::ProgressBar(fraction, ImVec2(-1.0f, 0.0f), label);
  }
  ImGui::End();
}

void DevUi::drawLoading(const std::string& zone, float alpha) {
  if (alpha <= 0.0f) return;
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  ImDrawList* dl = ImGui::GetBackgroundDrawList();
  const ImVec2 lo = vp->Pos, hi(vp->Pos.x + vp->Size.x, vp->Pos.y + vp->Size.y);
  dl->AddRectFilled(lo, hi, IM_COL32(0, 0, 0, static_cast<int>(alpha * 255.0f)));
  const float scale = ImGui::GetStyle().FontScaleDpi;
  const std::string text = zone.empty() ? "Loading" : "Loading " + zone;
  ImFont* font = ImGui::GetFont();
  const float size = ImGui::GetFontSize() * 1.5f;
  const ImVec2 extent = font->CalcTextSizeA(size, FLT_MAX, 0.0f, text.c_str());
  const ImVec2 at(hi.x - extent.x - 48.0f * scale, hi.y - extent.y - 40.0f * scale);
  // A slow pulse, so a long load still reads as working.
  const float pulse = 0.65f + 0.35f * std::sin(static_cast<float>(ImGui::GetTime()) * 3.0f);
  dl->AddText(font, size, at, IM_COL32(220, 220, 220, static_cast<int>(alpha * pulse * 255.0f)), text.c_str());
}

void DevUi::render(VkCommandBuffer cmd) {
  if (!frame_) return;
  ImGui::Render();
  frame_ = false;
  ImDrawData* dd = ImGui::GetDrawData();
  if (quarterTurns_ % 2 && dd->Valid) {
    // Into a pre-rotated image (RenderTarget::quarterTurns): every vertex and
    // clip rectangle turned, the picture's (x, y) the image's (h - y, x) a
    // quarter on, (y, w - x) three.
    const float w = dd->DisplaySize.x, h = dd->DisplaySize.y;
    const bool one = quarterTurns_ == 1;
    const auto turn = [&](ImVec2 p) { return one ? ImVec2(h - p.y, p.x) : ImVec2(p.y, w - p.x); };
    for (ImDrawList* list : dd->CmdLists) {
      for (ImDrawVert& v : list->VtxBuffer) v.pos = turn(ImVec2(v.pos.x - dd->DisplayPos.x, v.pos.y - dd->DisplayPos.y));
      for (ImDrawCmd& c : list->CmdBuffer) {
        const ImVec2 a = turn(ImVec2(c.ClipRect.x - dd->DisplayPos.x, c.ClipRect.y - dd->DisplayPos.y));
        const ImVec2 b = turn(ImVec2(c.ClipRect.z - dd->DisplayPos.x, c.ClipRect.w - dd->DisplayPos.y));
        c.ClipRect = ImVec4(std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x), std::max(a.y, b.y));
      }
    }
    dd->DisplayPos = ImVec2(0, 0);
    dd->DisplaySize = ImVec2(h, w);
  }
  ImGui_ImplVulkan_RenderDrawData(dd, cmd);
}

bool DevUi::wantsKeyboard() const { return context_ && (consoleOpen_ || ImGui::GetIO().WantCaptureKeyboard); }
bool DevUi::wantsMouse() const { return context_ && ImGui::GetIO().WantCaptureMouse; }

}  // namespace bxbe
