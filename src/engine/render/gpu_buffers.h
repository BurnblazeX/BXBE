#pragma once
// --- Small GPU resources: made filled, freed once no frame in flight reads them ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstring>

#include "engine/gpu.h"

namespace bxbe {

// An image of its own with its view.
struct GpuImage {
  VkImage image = VK_NULL_HANDLE;
  VmaAllocation memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
};

// A buffer the CPU writes, made with its contents.
inline bool makeBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage, const void* data, VkBuffer* buffer,
                       VmaAllocation* memory) {
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size;
  bi.usage = usage;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO;
  ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  if (vmaCreateBuffer(allocator, &bi, &ai, buffer, memory, &info) != VK_SUCCESS) return false;
  std::memcpy(info.pMappedData, data, size);
  vmaFlushAllocation(allocator, *memory, 0, VK_WHOLE_SIZE);
  return true;
}

// Handed to the engine's queue (engine/retire.h): freed a few frames on.
inline void retireImage(Gpu& gpu, VkImage image, VmaAllocation memory, VkImageView view) {
  if (!image && !view) return;
  gpu.retire.add([gpu = &gpu, image, memory, view] {
    if (view) vkDestroyImageView(gpu->device, view, nullptr);
    if (image) vmaDestroyImage(gpu->allocator, image, memory);
  });
}
inline void retireBuffer(Gpu& gpu, VkBuffer buffer, VmaAllocation memory) {
  if (buffer) gpu.retire.add([gpu = &gpu, buffer, memory] { vmaDestroyBuffer(gpu->allocator, buffer, memory); });
}

}  // namespace bxbe
