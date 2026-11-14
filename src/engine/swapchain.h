#pragma once

// --- The window's swapchain ---
//
// FIFO (vsync, always available). Images can be copied from for screenshots
// where the surface allows it (nearly everywhere).
#include <volk.h>

#include <array>
#include <vector>

#include "engine/rendertarget.h"

namespace bxbe {

class Swapchain : public RenderTarget {
 public:
  bool create(Gpu& gpu, VkSurfaceKHR surface, uint32_t width, uint32_t height);
  bool recreate(uint32_t width, uint32_t height) override;
  uint32_t minImageCount() const override { return minImageCount_; }

 protected:
  Acquired acquire(uint32_t frame) override;
  Frame present(uint32_t image) override;
  void destroyOwn() override;

 private:
  bool build(uint32_t width, uint32_t height);
  void releaseImages();

  VkSurfaceKHR surface_ = VK_NULL_HANDLE;
  VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
  uint32_t minImageCount_ = 2;
  std::vector<VkSemaphore> rendered_;  // per image: a present may still hold it
  std::array<VkSemaphore, kFramesInFlight> acquired_{};
};

}  // namespace bxbe
