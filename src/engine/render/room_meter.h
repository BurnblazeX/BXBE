#pragma once
// --- The room meter: the mean light in the room Bob is in, for the faces lifted blocks hid ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>

namespace bxbe {

class Gpu;
class LightVolume;
struct InteriorFrame;
struct TerrainFrame;
struct WorldSets;

class RoomMeter {
 public:
  bool create(Gpu& gpu, WorldSets& sets);  // binding 8
  void destroy();
  // Tier C's from the box light's cells, Tier B's (field) from the room's air.
  void record(VkCommandBuffer cmd, const TerrainFrame& frame, const InteriorFrame& interior, bool field,
              const LightVolume& box, uint32_t smokeCubes,
              bool aside = false);  // aside: in a job on the compute queue
  VkBuffer buffer() const { return buffer_; }

  // Its pipelines (TerrainPass::buildPipeline makes them): the sum and the ease, Tier C's then Tier B's.
  VkPipeline pipeline = VK_NULL_HANDLE, easePipeline = VK_NULL_HANDLE;
  VkPipeline fieldPipeline = VK_NULL_HANDLE, fieldEasePipeline = VK_NULL_HANDLE;

 private:
  // The draws' stage, where the queue has one.
  VkPipelineStageFlags fragments() const { return aside_ ? 0 : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT; }
  bool aside_ = false;
  void recordField(VkCommandBuffer cmd, const TerrainFrame& frame, const InteriorFrame& interior);

  static constexpr int kLevels = 8;  // block levels of a room's air sampled, at most
  Gpu* gpu_ = nullptr;
  WorldSets* sets_ = nullptr;
  VkBuffer buffer_ = VK_NULL_HANDLE;  // sums, a count, the eased mean
  VmaAllocation memory_ = VK_NULL_HANDLE;
  bool primed_ = true;  // so the first frame clears it
  uint32_t frameCount_ = 0;
};

}  // namespace bxbe
