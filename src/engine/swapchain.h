#pragma once

// --- The window's swapchain ---
//
// FIFO (vsync, always available), or uncapped for benchmarks: IMMEDIATE
// where the device has it (a desktop compositor can pace MAILBOX to the
// refresh), else MAILBOX (phones), else FIFO after all.
// Images can be copied from for screenshots where the surface allows it
// (nearly everywhere).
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
  // Takes effect at the next build (recreate).
  void setVsync(bool on) { vsync_ = on; }
  const char* presentModeName() const;
  // A phone's app sent to the background loses its window's surface: the
  // swapchain is let go (null) and built on a new one when it's back
  // (setSurface, then recreate).
  void setSurface(VkSurfaceKHR surface);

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
  bool vsync_ = true;
  VkPresentModeKHR presentMode_ = VK_PRESENT_MODE_FIFO_KHR;
  bool compositorRotates_ = false;  // the surface is turned (a phone) and we don't pre-rotate
  std::vector<VkSemaphore> rendered_;  // per image: a present may still hold it
  std::array<VkSemaphore, kFramesInFlight> acquired_{};
};

}  // namespace bxbe
