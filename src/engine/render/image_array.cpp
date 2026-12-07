#include "engine/render/image_array.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "engine/gpu.h"
#include "engine/log.h"

namespace bxbe {
namespace {

uint32_t levelCount(uint32_t w, uint32_t h) {
  uint32_t n = 1;
  while (w > 1 || h > 1) w = std::max(1u, w / 2), h = std::max(1u, h / 2), ++n;
  return n;
}

// The level below src (w x h x layers, RGBA8 sRGB): see the header.
std::vector<uint8_t> nextLevel(const std::vector<uint8_t>& src, uint32_t w, uint32_t h, uint32_t layers) {
  static float decode[256];
  static const bool once = [] {
    for (int i = 0; i < 256; ++i) {
      const float c = i / 255.0f;
      decode[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }
    return true;
  }();
  (void)once;
  auto encode = [](float l) {
    const float c = l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f;
    return static_cast<uint8_t>(std::clamp(std::lround(c * 255.0f), 0L, 255L));
  };
  const uint32_t nw = std::max(1u, w / 2), nh = std::max(1u, h / 2);
  std::vector<uint8_t> out(size_t{nw} * nh * layers * 4);
  for (uint32_t l = 0; l < layers; ++l) {
    for (uint32_t y = 0; y < nh; ++y) {
      for (uint32_t x = 0; x < nw; ++x) {
        float rgb[3] = {}, plain[3] = {}, a = 0;
        uint32_t n = 0;
        for (uint32_t sy = y * h / nh; sy < (y + 1) * h / nh; ++sy) {
          for (uint32_t sx = x * w / nw; sx < (x + 1) * w / nw; ++sx, ++n) {
            const uint8_t* p = &src[((size_t{l} * h + sy) * w + sx) * 4];
            const float pa = p[3] / 255.0f;
            for (int k = 0; k < 3; ++k) rgb[k] += decode[p[k]] * pa, plain[k] += decode[p[k]];
            a += pa;
          }
        }
        uint8_t* q = &out[((size_t{l} * nh + y) * nw + x) * 4];
        for (int k = 0; k < 3; ++k) q[k] = encode(a > 0 ? rgb[k] / a : plain[k] / n);
        q[3] = static_cast<uint8_t>(std::lround(a / n * 255.0f));
      }
    }
  }
  return out;
}

}  // namespace

bool ImageArray::create(Gpu& gpu, uint32_t width, uint32_t height, uint32_t layers, VkFormat format,
                        const uint8_t* rgba, uint32_t pixelBytes, bool mips) {
  destroy();
  gpu_ = &gpu;
  width_ = width;
  height_ = height;
  layers_ = layers;
  if (mips && (format != VK_FORMAT_R8G8B8A8_SRGB || pixelBytes != 4)) {
    log::error("ImageArray: mips are made for RGBA8 sRGB only");
    mips = false;
  }
  levels_ = mips ? levelCount(width, height) : 1;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = format;
  ci.extent = {width, height, 1};
  ci.mipLevels = levels_;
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
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels_, 0, layers};
  if (vkCreateImageView(gpu.device, &vi, nullptr, &view_) != VK_SUCCESS) {
    destroy();
    return false;
  }
  // The levels one after another in the staging buffer.
  std::vector<std::vector<uint8_t>> below;
  VkDeviceSize size = static_cast<VkDeviceSize>(width) * height * layers * pixelBytes;
  for (uint32_t i = 1, w = width, h = height; i < levels_; ++i) {
    below.push_back(nextLevel(i == 1 ? std::vector<uint8_t>(rgba, rgba + size) : below.back(), w, h, layers));
    w = std::max(1u, w / 2), h = std::max(1u, h / 2);
    size += below.back().size();
  }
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
  uint8_t* to = static_cast<uint8_t*>(info.pMappedData);
  const size_t top = static_cast<size_t>(width) * height * layers * pixelBytes;
  std::memcpy(to, rgba, top);
  to += top;
  for (const std::vector<uint8_t>& level : below) std::memcpy(to, level.data(), level.size()), to += level.size();
  vmaFlushAllocation(gpu.allocator, stagingMemory_, 0, VK_WHOLE_SIZE);
  pending_ = true;
  return true;
}

void ImageArray::recordUpload(VkCommandBuffer cmd) {
  if (!pending_ || !image_) return;
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = image_;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels_, 0, layers_};
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                       1, &b);
  VkBufferImageCopy copies[16] = {};
  VkDeviceSize offset = 0;
  const VkDeviceSize pixelBytes = levels_ > 1 ? 4 : 0;  // only needed past level 0
  for (uint32_t i = 0, w = width_, h = height_; i < levels_ && i < 16; ++i) {
    copies[i].bufferOffset = offset;
    copies[i].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, layers_};
    copies[i].imageExtent = {w, h, 1};
    offset += VkDeviceSize{w} * h * layers_ * pixelBytes;
    w = std::max(1u, w / 2), h = std::max(1u, h / 2);
  }
  vkCmdCopyBufferToImage(cmd, staging_, image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, std::min(levels_, 16u), copies);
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
