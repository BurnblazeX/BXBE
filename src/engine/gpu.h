#pragma once

// --- The GPU: Vulkan instance, device, queue and allocator ---
//
// One graphics+compute queue. The base path is Vulkan 1.1 core (render passes,
// pipeline barriers, binary semaphores and fences): the Adreno 610 has nothing
// newer on every driver (plan §2.2). Tier A enables the ray-query features.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <vector>

#include "engine/async_queue.h"
#include "engine/caps.h"
#include "engine/retire.h"
#include "engine/tier.h"

namespace bxbe {

class Gpu {
 public:
  // `extensions`: the instance extensions the window needs (none headless).
  bool createInstance(const std::vector<const char*>& extensions, bool validation);
  std::vector<DeviceCaps> probeAll(VkSurfaceKHR surface);
  bool createDevice(size_t index, Tier tier);
  bool rayQuery = false;  // the device was made with acceleration structures and ray queries (Tier A)
  bool independentBlend = false;  // targets blended apart (BXSS's codes beside the colour)
  void destroyDevice();
  void destroyInstance();

  uint32_t validationErrors() const;

  VkInstance instance = VK_NULL_HANDLE;
  uint32_t instanceVersion = 0;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  DeviceCaps caps;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queueFamily = 0;
  AsyncQueue async;  // the compute-only family's, where there's one
  VmaAllocator allocator = VK_NULL_HANDLE;
  // What frames in flight may still read, freed a few frames on (retire.h).
  RetireQueue retire;

 private:
  VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
  std::vector<VkPhysicalDevice> physicals_;
  std::vector<DeviceCaps> probes_;
};

}  // namespace bxbe
