#pragma once
// --- Particles on the GPU (world/particles.h has the kinds and the emit list; shaders/particles.slang the work) ---
//
// The pool and its lists live on the GPU: the CPU hands over each frame's
// emits and never reads the particles back (stats copy the counters a few
// frames late, only while asked). Each frame, in the "particles" pass after
// the frame's push constants: emit, simulate (move, collide, age, light), and
// size the draw, which goes inside the terrain's draw after the rigs: one
// indirect draw, six vertices a particle, alpha tested, writing depth.
//
// Collision is against a grid of Grid cells round the player, built here on
// the CPU from each tile's parts' solid cells (the same on every tier: Tier B
// has no box light), rebuilt when the world changes or the player has gone
// kMoveTiles from its middle.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/render/gpu_buffers.h"
#include "engine/render/world_sets.h"
#include "engine/vec.h"

namespace bxbe {

class Gpu;
class ParticleSystem;
class World;
struct TerrainArt;
struct TerrainFrame;

class WorldParticles {
 public:
  static constexpr uint32_t kTierC = 2048, kTierBPhone = 4096, kTierB = 16384, kTierA = 65536;  // the pools by tier
  // Collision grid: tiles across and up round the player, and how far he goes before it follows.
  static constexpr int kGridTiles = 24, kGridTilesUp = 12, kMoveTiles = 4;

  bool create(Gpu& gpu, WorldSets& sets, VkDescriptorSetLayout drawLayout, VkDescriptorSetLayout smokeLayout);
  void destroy();
  VkPipelineLayout layout() const { return drawLayout_; }         // the draws' (sets 0-1 as the terrain's)
  VkPipelineLayout computeLayout() const { return computeLayout_; }

  // What to run: the system (null: none), its pool's size (0: the tier's), on or off, the debug view (0 off, 1 kind, 2 light, 3 rest),
  // and the material view (0 off, 1 flammability, 2 porosity, 3 hardness, 4 dust).
  void set(ParticleSystem* system, uint32_t poolSize, bool enabled, int view, int materialView) {
    system_ = system, wantedPool_ = poolSize, enabled_ = enabled, view_ = view, materialView_ = materialView;
  }
  int materialView() const { return materialView_; }
  // Before recording: the pool's size, the kinds and their art, the materials, the collision grid.
  // tierPool: the pool a size of 0 asks for.
  void update(const World* world, const TerrainArt* art, uint64_t artGeneration, const TerrainFrame& frame, uint32_t tierPool);
  uint32_t poolSize() const { return poolSize_; }
  // The "particles" pass: emit, simulate, size the draw.
  void recordSim(VkCommandBuffer cmd, const WorldPush& push, const TerrainFrame& frame);
  // Inside the main pass: the cards.
  void recordDraw(VkCommandBuffer cmd, const WorldPush& push);
  // The material view's overlay: binds its pipeline and set; the caller draws the terrain's groups.
  bool beginMaterialView(VkCommandBuffer cmd, const WorldPush& push);
  bool running() const { return enabled_ && pool_.buffer && system_; }

  std::string stats() const;  // the counters (a few frames old), the pool, the grid
  void askStats() { statsFrames_ = 240; }

  // An image's pixels on their way: copied in the next frame's commands.
  struct Upload {
    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation memory = VK_NULL_HANDLE;
  };

  VkPipeline argsPipeline = VK_NULL_HANDLE, emitPipeline = VK_NULL_HANDLE, simPipeline = VK_NULL_HANDLE;
  VkPipeline drawPipeline = VK_NULL_HANDLE, materialPipeline = VK_NULL_HANDLE;

 private:
  struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize bytes = 0;
  };
  bool makeBuffer(Buffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage, bool host);
  void retire(Buffer& b);
  void write(uint32_t binding, const Buffer& b, VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
  void writeImage(uint32_t binding, VkImageView view, VkSampler sampler);
  bool makePool(uint32_t size);
  bool uploadArt();
  void uploadMaterials(const TerrainArt* art, uint64_t artGeneration);
  void buildGrid(const World& world, const Vec3& centre);
  void barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags src, VkPipelineStageFlags to, VkAccessFlags dst);
  void dispatchArgs(VkCommandBuffer cmd, WorldPush push, uint32_t step, uint32_t groups);

  Gpu* gpu_ = nullptr;
  WorldSets* sets_ = nullptr;
  VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
  VkDescriptorSet set_ = VK_NULL_HANDLE;
  VkPipelineLayout drawLayout_ = VK_NULL_HANDLE, computeLayout_ = VK_NULL_HANDLE;
  VkSampler curlSampler_ = VK_NULL_HANDLE;
  GpuImage curl_, atlas_, glow_;
  Upload curlUp_, atlasUp_, glowUp_;
  uint32_t atlasLayers_ = 1;

  ParticleSystem* system_ = nullptr;
  uint32_t wantedPool_ = 0, poolSize_ = 0;
  bool enabled_ = true, needsInit_ = false;
  int view_ = 0, materialView_ = 0;
  // The pool's buffers; the frame's; the readback (stats).
  Buffer pool_, dead_, alive_, events_, counters_, emits_, frame_, kinds_, materials_, layerProps_, grid_;
  static constexpr int kReadbacks = 3;
  std::array<Buffer, kReadbacks> readback_;
  uint64_t frames_ = 0;
  int statsFrames_ = 0;
  uint32_t parity_ = 0;     // which alive list is this frame's
  uint32_t emitCount_ = 0;  // this frame's CPU emits
  uint64_t kindsGeneration_ = UINT64_MAX, kindsUploaded_ = UINT64_MAX, materialsGeneration_ = UINT64_MAX, artGeneration_ = UINT64_MAX;
  uint32_t kindCount_ = 0;
  // The collision grid: its low corner (metres), its cells, the tile it's centred on, and what it was built from.
  Vec3 gridMin_;
  std::array<int, 3> gridDims_{}, gridCentre_{};
  uint64_t gridRevision_ = UINT64_MAX, gridLoads_ = UINT64_MAX;
  const World* gridWorld_ = nullptr;
  bool hasGrid_ = false;
  double gridMs_ = 0;
  double time_ = 0;
};

}  // namespace bxbe
