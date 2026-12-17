#pragma once
// --- Tier C's GI on the GPU: the flood's grid round the player (render/flood.h has the light) ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/render/flood.h"
#include "engine/render/gpu_buffers.h"
#include "engine/vec.h"

namespace bxbe {

class LightVolume;
class World;
struct TerrainArt;
struct TerrainFrame;
struct WorldSets;

// A grid of metre (or half metre) cells that follows the player, its geometry
// made off the main thread from the box light's masks and swapped in whole: an
// edit or a move keeps the light already there (shiftMain). It's updated some
// times a second, not each frame, so its cost doesn't follow the frame rate.
class WorldFlood {
 public:
  static constexpr int kWide = 64, kHigh = 32;  // its cells across, and up
  ~WorldFlood();
  bool create(Gpu& gpu, WorldSets& sets, VkDescriptorSetLayout drawLayout);
  void destroy();
  VkPipelineLayout layout() const { return layout_; }

  // strength: the gain on the bounce; hz: updates a second; halfCells: half metre cells.
  void set(double strength, double hz, bool halfCells) { strength_ = strength, hz_ = hz, halfCells_ = halfCells; }
  // Before recording: a build landed taken up, another started where one's due.
  void update(bool on, const World* world, const TerrainArt* art, uint64_t artGeneration, const LightVolume& box,
              const TerrainFrame& frame);
  // After the box light's walks: the updates due.
  void record(VkCommandBuffer cmd, const TerrainFrame& frame);
  bool ready() const { return on_ && cells_ != VK_NULL_HANDLE; }

  std::string stats() const;
  // Compares the GPU's light with the CPU's of the same grid, settled (dev): the answer is logged some frames on.
  void check() { check_ = kCheckFrames; }

  VkPipeline shiftPipeline = VK_NULL_HANDLE, injectPipeline = VK_NULL_HANDLE, stepPipeline = VK_NULL_HANDLE;

 private:
  struct Built {
    std::vector<uint32_t> words;  // the header's room, then packFlood's
    std::array<int, 3> lo{};      // its low corner, Grid cells of the world
    std::array<int, 3> dims{};
    int grids = 2;
    uint64_t of = 0;  // the box light's build it was made from
    uint64_t art = 0;
    double ms = 0;
    std::shared_ptr<Flood> flood;  // kept for check()
  };
  bool install(Built b);
  void free();
  bool makeImage(GpuImage& out, const std::array<int, 3>& dims);
  void writeSets();
  std::array<uint32_t, 16> header() const;
  void copyForCheck(VkCommandBuffer cmd);
  void answer();

  static constexpr int kCheckFrames = 6;
  Gpu* gpu_ = nullptr;
  WorldSets* sets_ = nullptr;
  VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet set_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  // A header of nothing and a texel, bound while there's no grid.
  VkBuffer none_ = VK_NULL_HANDLE;
  VmaAllocation noneMemory_ = VK_NULL_HANDLE;
  GpuImage empty_;
  bool emptyReady_ = false;

  std::future<Built> job_;
  std::optional<Built> grid_;  // the one installed (its words dropped)
  VkBuffer cells_ = VK_NULL_HANDLE, inject_ = VK_NULL_HANDLE, readback_ = VK_NULL_HANDLE;
  VmaAllocation cellsMemory_ = VK_NULL_HANDLE, injectMemory_ = VK_NULL_HANDLE, readbackMemory_ = VK_NULL_HANDLE;
  GpuImage light_, old_;                // old_: what light_ is filled from (shift_)
  bool shift_ = false, fresh_ = false;  // light_ to be filled from old_; or from nothing
  std::array<int, 3> moved_{};          // cells, from old_ to light_
  bool on_ = false;
  double strength_ = 1, hz_ = 30, due_ = 0;
  bool halfCells_ = false;
  uint32_t slice_ = 0;
  int piece_ = 0;  // of the update under way
  std::array<uint32_t, 16> header_{};  // as uploaded
  std::vector<Vec3> albedos_;          // by material, linear
  uint64_t albedosOf_ = UINT64_MAX;
  uint64_t updates_ = 0, builds_ = 0;
  int check_ = 0;
  bool checkCopied_ = false;
};

}  // namespace bxbe
