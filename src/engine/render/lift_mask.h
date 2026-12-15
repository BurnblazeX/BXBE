#pragma once
// --- Interiors on the GPU: the lift mask, and the faces lifted blocks hide (lift_mask.cpp has the why) ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>

namespace bxbe {

class Gpu;
class World;
struct InteriorFrame;
struct TerrainArt;

class LiftMask {
 public:
  bool create(Gpu& gpu, VkDescriptorSet drawSet);  // binding 7
  void destroy();
  void recordUpload(VkCommandBuffer cmd, const InteriorFrame& interior);
  // The faces the blocks that can lift hide, made again when those change.
  void update(const World* world, const TerrainArt* art, const InteriorFrame& interior);
  // Those faces drawn, with a pipeline and push constants bound already.
  uint32_t revealedCount() const { return count_; }
  void drawRevealed(VkCommandBuffer cmd) const;
  VkBuffer buffer() const { return mask_; }  // the walks read it too

 private:
  void buildRevealed(const World* world, const TerrainArt* art, const InteriorFrame& interior);

  Gpu* gpu_ = nullptr;
  VkBuffer mask_ = VK_NULL_HANDLE;
  VmaAllocation maskMemory_ = VK_NULL_HANDLE;
  uint64_t uploaded_ = UINT64_MAX, revealedFor_ = 0;
  VkBuffer vertices_ = VK_NULL_HANDLE, indices_ = VK_NULL_HANDLE;
  VmaAllocation vertexMemory_ = VK_NULL_HANDLE, indexMemory_ = VK_NULL_HANDLE;
  uint32_t count_ = 0;
};

}  // namespace bxbe
