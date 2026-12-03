#include "engine/render/image_array.h"

#include <cstring>

#include "engine/gpu.h"
#include "engine/log.h"

namespace bxbe {

bool ImageArray::create(Gpu& gpu, uint32_t width, uint32_t height, uint32_t layers, VkFormat format,
                        const uint8_t* rgba, uint32_t pixelBytes) {
  destroy();
  gpu_ = &gpu;
  width_ = width;
  height_ = height;
  layers_ = layers;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = format;
  ci.extent = {width, height, 1};
  ci.mipLevels = 1;
  ci.arrayLayers = layers;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateImage(gpu.allocator, &ci, &ai, &image_, &memory_, nullptr) != VK_SUCCESS) {
    log::error("can't allocate a {} x {} x {} texture", width, height, layers);
    image_ = VK_NULL_HANDLE;
    return false;
  }
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = image_;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
  vi.format = format;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
  if (vkCreateImageView(gpu.device, &vi, nullptr, &view_) != VK_SUCCESS) {
    destroy();
    return false;
  }
  const VkDeviceSize size = static_cast<VkDeviceSize>(width) * height * layers * pixelBytes;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo si{};
  si.usage = VMA_MEMORY_USAGE_AUTO;
  si.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  if (vmaCreateBuffer(gpu.allocator, &bi, &si, &staging_, &stagingMemory_, &info) != VK_SUCCESS) {
    log::error("can't allocate {} bytes to upload a texture", size);
    destroy();
    return false;
  }
  std::memcpy(info.pMappedData, rgba, size);
  vmaFlushAllocation(gpu.allocator, stagingMemory_, 0, VK_WHOLE_SIZE);
  pending_ = true;
  return true;
}

void ImageArray::recordUpload(VkCommandBuffer cmd) {
  if (!pending_ || !image_) return;
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = image_;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers_};
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                       1, &b);
  VkBufferImageCopy copy{};
  copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers_};
  copy.imageExtent = {width_, height_, 1};
  vkCmdCopyBufferToImage(cmd, staging_, image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
  b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &b);
  pending_ = false;
}

void ImageArray::destroy() {
  if (!gpu_) return;
  if (view_) vkDestroyImageView(gpu_->device, view_, nullptr);
  if (image_) vmaDestroyImage(gpu_->allocator, image_, memory_);
  if (staging_) vmaDestroyBuffer(gpu_->allocator, staging_, stagingMemory_);
  view_ = VK_NULL_HANDLE;
  image_ = VK_NULL_HANDLE;
  memory_ = VK_NULL_HANDLE;
  staging_ = VK_NULL_HANDLE;
  stagingMemory_ = VK_NULL_HANDLE;
  pending_ = false;
}

}  // namespace bxbe
