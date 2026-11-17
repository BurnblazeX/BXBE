#pragma once

// --- Render targets: what a frame is drawn into ---
//
// The frame loop's sync (two frames in flight), the final render pass and
// screenshots are the same for the window and for headless runs; only where
// the image comes from differs. Swapchain draws to the window (FIFO, vsync);
// OffscreenTarget draws to an image of its own, for --headless.
//
// A screenshot copies the next drawn frame to a buffer and writes a PNG once
// the GPU is done with it, then calls back on the main thread.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <deque>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace bxbe {

class Gpu;

class RenderTarget {
 public:
  static constexpr uint32_t kFramesInFlight = 2;

  virtual ~RenderTarget() = default;

  virtual bool recreate(uint32_t width, uint32_t height) = 0;
  void destroy();

  enum class Frame { Drawn, Stale, Failed };  // Stale: recreate, then draw again
  // `before` records ahead of the render pass (compute, barriers); the pass
  // then clears the image and `inPass` records into it; `after` records once
  // it has ended. `frame` is the frame-in-flight slot, whose fence has passed
  // when they run.
  using PassFn = std::function<void(VkCommandBuffer cmd, uint32_t frame)>;
  Frame draw(const std::array<float, 4>& clear, const PassFn& before = {}, const PassFn& inPass = {},
             const PassFn& after = {});
  // How long the last draw() waited: on its frame's fence, to acquire and to present (ms).
  double lastWaitMs() const { return waitMs_; }

  VkExtent2D extent() const { return extent_; }  // the picture's size, as the game sees it
  // A phone's swapchain pre-rotated to its panel: the picture goes in turned
  // this many quarters clockwise, its images imageExtent() (extent turned).
  int quarterTurns() const { return quarterTurns_; }
  VkExtent2D imageExtent() const { return quarterTurns_ % 2 ? VkExtent2D{extent_.height, extent_.width} : extent_; }
  VkFormat format() const { return format_; }
  VkRenderPass renderPass() const { return renderPass_; }
  uint32_t imageCount() const { return static_cast<uint32_t>(images_.size()); }
  virtual uint32_t minImageCount() const { return 2; }

  using CaptureDone = std::function<void(bool ok, const std::string& message)>;
  // Saves the next drawn frame as a PNG; `done` runs once it's written (or failed).
  void requestCapture(std::filesystem::path file, CaptureDone done);
  void pollCaptures();  // once a frame: finishes captures the GPU is done with
  bool canCapture() const { return canCapture_; }

 protected:
  bool createFrames(Gpu& gpu);
  // The pass clears the image and leaves it in `finalLayout`.
  bool buildRenderPass(VkFormat format, VkImageLayout finalLayout);
  // Views and framebuffers for images_ at extent_.
  bool buildFramebuffers();
  void releaseFramebuffers();

  struct Acquired {
    Frame result = Frame::Drawn;  // Stale or Failed: nothing to draw into
    bool suboptimal = false;      // draw it, then report Stale
    uint32_t image = 0;
    VkSemaphore wait = VK_NULL_HANDLE;    // signalled when the image is free
    VkSemaphore signal = VK_NULL_HANDLE;  // for present to wait on
  };
  virtual Acquired acquire(uint32_t frame) = 0;
  virtual Frame present(uint32_t image) = 0;
  virtual void destroyOwn() = 0;  // the subclass's images, swapchain, semaphores

  Gpu* gpu_ = nullptr;
  VkFormat format_ = VK_FORMAT_UNDEFINED;
  VkImageLayout finalLayout_ = VK_IMAGE_LAYOUT_UNDEFINED;
  VkExtent2D extent_{};
  int quarterTurns_ = 0;
  VkRenderPass renderPass_ = VK_NULL_HANDLE;
  std::vector<VkImage> images_;
  std::vector<VkImageView> views_;
  std::vector<VkFramebuffer> framebuffers_;
  bool canCapture_ = false;  // the images can be copied from

 private:
  double waitMs_ = 0;
  struct Capture {
    std::filesystem::path file;
    CaptureDone done;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkExtent2D extent{};  // the image's
    int turns = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t frame = 0;
    bool recorded = false;
  };
  void recordCapture(VkCommandBuffer cmd, uint32_t frame, uint32_t image);
  void finishCapture();

  VkCommandPool pool_ = VK_NULL_HANDLE;
  std::array<VkCommandBuffer, kFramesInFlight> commands_{};
  std::array<VkFence, kFramesInFlight> done_{};
  uint32_t frame_ = 0;
  std::deque<Capture> captures_;  // the front one is in progress
};

// Writes 8-bit RGBA or BGRA pixels as a PNG; false (with a reason) otherwise.
bool writePng(const std::filesystem::path& file, const uint8_t* pixels, uint32_t width, uint32_t height,
              uint32_t rowBytes, VkFormat format, std::string* error);

}  // namespace bxbe
