#pragma once
// --- The sky on the GPU: its parameters, its view, its draw (world_sky.cpp has the why) ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>

#include "engine/mat.h"
#include "engine/vec.h"

namespace bxbe {

class Gpu;
struct SkyFrame;

class WorldSky {
 public:
  bool create(Gpu& gpu, VkSampler linear);
  void destroy();
  // Bindings 19 and 20 of a set (the draws', the texel cache's kernels').
  void write(VkDescriptorSet set);
  void recordUploads(VkCommandBuffer cmd, const SkyFrame& sky, const Vec3& eye, const Mat4& viewProjection);  // outside a render pass
  void recordDraw(VkCommandBuffer cmd);

  VkPipeline pipeline = VK_NULL_HANDLE;  // TerrainPass::buildPipeline makes it

 private:
  // The staging ring the view is copied through: a slot a frame in flight and one more.
  static constexpr uint32_t kStagingSlots = 3;
  Gpu* gpu_ = nullptr;
  VkSampler linear_ = VK_NULL_HANDLE;
  VkBuffer params_ = VK_NULL_HANDLE;
  VmaAllocation paramsMemory_ = VK_NULL_HANDLE;
  VkImage view_ = VK_NULL_HANDLE;
  VmaAllocation viewMemory_ = VK_NULL_HANDLE;
  VkImageView viewView_ = VK_NULL_HANDLE;
  VkBuffer staging_ = VK_NULL_HANDLE;
  VmaAllocation stagingMemory_ = VK_NULL_HANDLE;
  void* stagingMapped_ = nullptr;
  uint32_t stagingSlot_ = 0;
  uint64_t viewGeneration_ = UINT64_MAX;
  bool viewReady_ = false;  // in its read layout (it's undefined until the first copy)
};

}  // namespace bxbe
