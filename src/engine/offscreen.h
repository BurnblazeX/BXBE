#pragma once

// --- An offscreen render target, for --headless ---
//
// One sRGB image the frame is drawn into instead of a window; screenshots
// copy it straight out. No surface, no present, no vsync.
#include <volk.h>
#include <vma/vk_mem_alloc.h>

#include "engine/rendertarget.h"

namespace bxbe {

class OffscreenTarget : public RenderTarget {
 public:
  bool create(Gpu& gpu, uint32_t width, uint32_t height);
  bool recreate(uint32_t width, uint32_t height) override;

 protected:
  Acquired acquire(uint32_t) override { return {}; }
  Frame present(uint32_t) override { return Frame::Drawn; }
  void destroyOwn() override;

 private:
  bool build(uint32_t width, uint32_t height);

  VkImage image_ = VK_NULL_HANDLE;
  VmaAllocation allocation_ = VK_NULL_HANDLE;
};

}  // namespace bxbe
