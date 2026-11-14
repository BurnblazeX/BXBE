#include "engine/offscreen.h"

#include "engine/gpu.h"
#include "engine/log.h"

namespace bxbe {

bool OffscreenTarget::create(Gpu& gpu, uint32_t width, uint32_t height) {
  if (!createFrames(gpu)) return false;
  canCapture_ = true;
  return build(width, height);
}

bool OffscreenTarget::build(uint32_t width, uint32_t height) {
  constexpr VkFormat kFormat = VK_FORMAT_R8G8B8A8_SRGB;
  extent_ = {width, height};
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = kFormat;
  ci.extent = {width, height, 1};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateImage(gpu_->allocator, &ci, &ai, &image_, &allocation_, nullptr) != VK_SUCCESS) {
    log::error("offscreen target: can't allocate {}x{}", width, height);
    return false;
  }
  images_ = {image_};
  if (!buildRenderPass(kFormat, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)) return false;
  if (!buildFramebuffers()) return false;
  log::info("offscreen target {}x{}", width, height);
  return true;
}

bool OffscreenTarget::recreate(uint32_t width, uint32_t height) {
  vkDeviceWaitIdle(gpu_->device);
  releaseFramebuffers();
  destroyOwn();
  return build(width, height);
}

void OffscreenTarget::destroyOwn() {
  if (image_) vmaDestroyImage(gpu_->allocator, image_, allocation_);
  image_ = VK_NULL_HANDLE;
  allocation_ = VK_NULL_HANDLE;
  images_.clear();
}

}  // namespace bxbe
