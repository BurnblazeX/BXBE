#pragma once

// --- The swapchain and the frame loop's sync ---
//
// FIFO (vsync), two frames in flight. Each frame clears the image in a 1.1
// render pass and presents it; the compute pass arrives in A00//03.
#include <volk.h>

#include <array>
#include <functional>
#include <vector>

#include "engine/gpu.h"

namespace bxbe {

class Swapchain {
 public:
  static constexpr uint32_t kFramesInFlight = 2;

  bool create(Gpu& gpu, VkSurfaceKHR surface, uint32_t width, uint32_t height);
  bool recreate(uint32_t width, uint32_t height);
  void destroy();

  enum class Frame { Drawn, Stale, Failed };  // Stale: recreate, then draw again
  // `before` records ahead of the render pass (compute, barriers); the pass
  // then clears the image and `inPass` records into it. `frame` is the
  // frame-in-flight slot, whose fence has passed when they run.
  using PassFn = std::function<void(VkCommandBuffer cmd, uint32_t frame)>;
  Frame draw(const std::array<float, 4>& clear, const PassFn& before = {}, const PassFn& inPass = {});

  VkExtent2D extent() const { return extent_; }
  VkFormat format() const { return format_; }
  VkRenderPass renderPass() const { return renderPass_; }
  uint32_t imageCount() const { return static_cast<uint32_t>(images_.size()); }
  uint32_t minImageCount() const { return minImageCount_; }

 private:
  bool build(uint32_t width, uint32_t height);
  void releaseImages();

  Gpu* gpu_ = nullptr;
  VkSurfaceKHR surface_ = VK_NULL_HANDLE;
  VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
  VkFormat format_ = VK_FORMAT_UNDEFINED;
  VkColorSpaceKHR colorSpace_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
  VkExtent2D extent_{};
  uint32_t minImageCount_ = 2;
  VkRenderPass renderPass_ = VK_NULL_HANDLE;

  std::vector<VkImage> images_;
  std::vector<VkImageView> views_;
  std::vector<VkFramebuffer> framebuffers_;
  std::vector<VkSemaphore> rendered_;  // per image: a present may still hold it

  VkCommandPool pool_ = VK_NULL_HANDLE;
  std::array<VkCommandBuffer, kFramesInFlight> commands_{};
  std::array<VkSemaphore, kFramesInFlight> acquired_{};
  std::array<VkFence, kFramesInFlight> done_{};
  uint32_t frame_ = 0;
};

}  // namespace bxbe
