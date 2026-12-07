#pragma once

// --- A 2D array texture filled from the CPU once (the terrain art, sprite sheets) ---
//
// create() makes the image and a staging buffer holding its pixels; the copy
// is recorded into the next frame's command buffer (recordUpload), before
// anything samples it, and leaves it read-only for the fragment shader. The
// staging buffer is kept until the image is destroyed. Whoever replaces one
// waits for the device first: frames in flight may still read it.
//
// With mips (RGBA8 sRGB only), the chain is made on the CPU: each level's
// pixel the box of the level above it covers (3 x 3 where 3 halves to 1),
// averaged in linear light, its colour weighted by alpha so a cut-out's
// clear pixels don't darken it. Level 0 is the art as given (Load reads it).
#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>

namespace bxbe {

class Gpu;

class ImageArray {
 public:
  // rgba: layers x width x height x pixelBytes, rows top-down.
  bool create(Gpu& gpu, uint32_t width, uint32_t height, uint32_t layers, VkFormat format, const uint8_t* rgba,
              uint32_t pixelBytes = 4, bool mips = false);
  void destroy();
  // The copy, if it hasn't been made yet. Before the render pass.
  void recordUpload(VkCommandBuffer cmd);
  VkImageView view() const { return view_; }
  bool ready() const { return image_ && !pending_; }

 private:
  Gpu* gpu_ = nullptr;
  VkImage image_ = VK_NULL_HANDLE;
  VmaAllocation memory_ = VK_NULL_HANDLE;
  VkImageView view_ = VK_NULL_HANDLE;
  VkBuffer staging_ = VK_NULL_HANDLE;
  VmaAllocation stagingMemory_ = VK_NULL_HANDLE;
  uint32_t width_ = 0, height_ = 0, layers_ = 0, levels_ = 1;
  bool pending_ = false;
};

}  // namespace bxbe
