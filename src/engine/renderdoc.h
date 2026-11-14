#pragma once

// --- RenderDoc captures (plan §7.2) ---
//
// With --renderdoc the game loads RenderDoc's library before Vulkan starts
// (found through RenderDoc's registered Vulkan layer, so no install path is
// written down) and `capture` saves the next frame as an .rdc, windowed or
// headless. Launched from RenderDoc's own UI, it's already loaded and works
// without the flag. RenderDoc's in-game overlay is turned off.
#include <volk.h>

#include <filesystem>
#include <string>

namespace bxbe {

class RenderDoc {
 public:
  // Before vkCreateInstance. `wanted`: --renderdoc was given.
  bool load(bool wanted);
  bool available() const { return api_ != nullptr; }

  // The next frame's capture goes to <pathTemplate>_frame<N>.rdc.
  void startFrame(VkInstance instance, const std::filesystem::path& pathTemplate);
  // Ends it; the .rdc's path, or empty if nothing was captured.
  std::string endFrame(VkInstance instance);

 private:
  struct Api;
  Api* api_ = nullptr;
};

}  // namespace bxbe
