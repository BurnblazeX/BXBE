#include "engine/devui.h"

#include <SDL3/SDL.h>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cctype>
#include <cmath>

#include "engine/gpu.h"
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

  ImGui::StyleColorsDark();
  styleColours_.clear();
  for (const ImVec4& c : ImGui::GetStyle().Colors) styleColours_.push_back({c.x, c.y, c.z, c.w});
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
  ImGuiStyle& style = ImGui::GetStyle();
  for (size_t i = 0; i < styleColours_.size(); ++i) style.Colors[i] = colour(styleColours_[i]);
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
  gpu_ = true;
  if (!ImGui::GetMainViewport()->PlatformHandle) {
    log::error("ImGui lost the main window: the console won't take input");
    return false;
  }
  return true;
}

ImVec4 DevUi::colour(const std::array<float, 4>& c) const {
  if (!linear_) return {c[0], c[1], c[2], c[3]};
  return {srgbToLinear(c[0]), srgbToLinear(c[1]), srgbToLinear(c[2]), c[3]};
}

void DevUi::swapchainRebuilt(const RenderTarget& swapchain) {
  if (!gpu_) return;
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
          const ImVec4 c = colourFor(l);
          ImGui::PushStyleColor(ImGuiCol_Text, colour({c.x, c.y, c.z, c.w}));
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

void DevUi::drawOverlay(const OverlayInfo& info) {
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  const float pad = 10.0f * ImGui::GetStyle().FontScaleDpi;
  ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - pad, vp->WorkPos.y + vp->WorkSize.y - pad),
                          ImGuiCond_Always, ImVec2(1.0f, 1.0f));
  ImGui::SetNextWindowBgAlpha(0.6f);
  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                 ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoDocking;
  if (ImGui::Begin("##overlay", nullptr, flags)) {
    ImGui::Text("BXBE %s", info.version.c_str());
    ImGui::Text("%.0f fps  %.2f ms", info.fps, info.frameMs);
    ImGui::Text("%s, %s", info.device.c_str(), info.tier.c_str());
    if (!info.gpu.empty()) ImGui::Separator();
    for (const auto& [name, ms] : info.gpu) ImGui::Text("%-12s %6.3f ms", name.c_str(), ms);
  }
  ImGui::End();
}

void DevUi::render(VkCommandBuffer cmd) {
  if (!frame_) return;
  ImGui::Render();
  frame_ = false;
  ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
}

}  // namespace bxbe
