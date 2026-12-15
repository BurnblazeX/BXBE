#pragma once
// --- The leaves on the GPU: the trees' and the blocks', their order, wind and light ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "engine/vec.h"
#include "engine/world/model.h"

namespace bxbe {

class Gpu;
class World;
class WorldModels;
struct TerrainFrame;
struct WorldSets;

class WorldLeaves {
 public:
  // What their light is worked out from this frame.
  struct Light {
    bool field = false;  // through the field (Tier B), else the box light
    uint64_t fieldChanges = 0, lampUploads = 0;
    bool boxMade = false;                        // there's a box light to read
    bool walked = false, lampsChanged = false;  // it was walked, its lights changed
    uint32_t skip = 0;                           // terrain_skip
  };
  bool create(Gpu& gpu, WorldSets& sets);
  void destroy();
  // The leaves placed as blocks, found again when the blocks change.
  void updateBlocks(const World* world, uint64_t revision, const WorldModels& models);
  // The trees', when the models placed or the library changed.
  void updateTrees(const WorldModels& models) { build(false, models); }
  // The wind and the player (windcommon.slang's head), and the cubes' order when the view has turned.
  void recordWind(VkCommandBuffer cmd, const TerrainFrame& frame);
  void recordLight(VkCommandBuffer cmd, const TerrainFrame& frame, const Light& in);
  void relight();  // a new kernel: all of them again
  uint32_t count() const { return count_; }
  bool asks() const { return asks_; }  // the texel cache's kernels hold them (GI's leaf asks)
  uint64_t facesLit() const { return facesLit_; }

  // Their pipelines (TerrainPass::buildPipeline makes them): the draw, and leaflight.slang.
  VkPipeline pipeline = VK_NULL_HANDLE, lightPipeline = VK_NULL_HANDLE;

 private:
  void build(bool blocksChanged, const WorldModels& models);
  bool write(const std::vector<float>& cubes);
  void recordSlice(VkCommandBuffer cmd, const TerrainFrame& frame, const Light& in);
  void dispatch(VkCommandBuffer cmd, const TerrainFrame& frame, const Light& in, uint32_t first, uint32_t n, float mode);

  Gpu* gpu_ = nullptr;
  WorldSets* sets_ = nullptr;
  // The cubes (shaders/windcommon.slang has the layout): the wind's head, then the cubes, then their order.
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VmaAllocation memory_ = VK_NULL_HANDLE;
  uint32_t count_ = 0;
  // Their light (shaders/leaflight.slang), lit when what it reads changes.
  VkBuffer light_ = VK_NULL_HANDLE;
  VmaAllocation lightMemory_ = VK_NULL_HANDLE;
  uint32_t cursor_ = 0, left_ = 0, litSkip_ = 0;
  bool full_ = true, litWithBox_ = true;
  bool sunOnly_ = false;            // the relight under way is the sun's alone (Tier B: the sun turned)
  uint64_t lampsLit_ = UINT64_MAX;  // the uploads of Tier B's lights' list they were lit for
  uint64_t litField_ = UINT64_MAX;  // the field's changes, and the sun, they were lit for
  Vec3 litSun_{};
  uint64_t facesLit_ = 0;  // boxlight_stats
  bool asks_ = false;
  // The cubes as written, and the view they're sorted for (nearest first:
  // hidden layers fail the depth test before they're shaded).
  std::vector<float> cubes_;
  Vec3 sortedFor_{0, 0, 0};
  // The trees the merged leaves were built for, and the library's generation.
  std::vector<std::pair<const void*, std::array<int, 3>>> builtFor_;
  uint64_t generation_ = UINT64_MAX;
  // The leaves placed as blocks (world/model.h), and the world and blocks' revision they were found in.
  BlockLeaves blockLeaves_;
  const World* world_ = nullptr;
  uint64_t revision_ = UINT64_MAX;
};

}  // namespace bxbe
