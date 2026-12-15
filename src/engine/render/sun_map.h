#pragma once
// --- The sun map: Tier B's far sun shadow (sun_map.cpp has the why) ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/render/gpu_buffers.h"
#include "engine/vec.h"

namespace bxbe {

class DescriptorCopies;
class World;
class WorldMesh;
struct ModelBox;

class SunMap {
 public:
  // What a frame's map is drawn from.
  struct Scene {
    bool on = false;  // the field's sun runs (Tier B)
    Vec3 sunDir, around;  // toward the sun; what a window follows in a wide zone
    const WorldMesh* mesh = nullptr;
    const std::vector<ModelBox>* modelBoxes = nullptr;
    uint64_t models = 0;  // counts the models' builds
    uint32_t modelSolidCount = 0;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSet drawSet = VK_NULL_HANDLE;  // the master
  };
  bool create(Gpu& gpu, VkFormat depthFormat);
  void destroy();
  // Bindings 21 and 22 of these sets (the draws', the kernels') from now on; null for none.
  void bindTo(VkDescriptorSet draw, VkDescriptorSet kernel);
  // side -1 off, 0 one hard tap, else the softening grid's widest (4, 6, 8).
  void setSide(int side);
  // Before anything reads it: cleared once into its read layout, then drawn
  // again when stale, and its numbers updated.
  void record(VkCommandBuffer cmd, const Scene& scene, DescriptorCopies& sets);
  std::string summary(bool fieldSun) const;

  VkRenderPass renderPass() const { return renderPass_; }
  int side() const { return side_; }
  const std::array<double, 2>& centre() const { return centre_; }
  // Its pipelines (TerrainPass::buildPipeline makes them).
  VkPipeline pipeline = VK_NULL_HANDLE, modelPipeline = VK_NULL_HANDLE;

 private:
  bool makeImage(uint32_t size);
  void freeImage(bool later);  // later: retired, for a frame in flight
  void write();

  static constexpr size_t kWords = 32;  // shaders/fieldcommon.slang sunMapParams
  Gpu* gpu_ = nullptr;
  VkFormat depthFormat_ = VK_FORMAT_UNDEFINED;
  VkDescriptorSet drawSet_ = VK_NULL_HANDLE, kernelSet_ = VK_NULL_HANDLE;
  VkRenderPass renderPass_ = VK_NULL_HANDLE;
  VkSampler sampler_ = VK_NULL_HANDLE;
  GpuImage colour_, depth_;
  VkFramebuffer framebuffer_ = VK_NULL_HANDLE;
  VkBuffer params_ = VK_NULL_HANDLE;
  VmaAllocation paramsMemory_ = VK_NULL_HANDLE;
  std::array<uint32_t, kWords> words_{};
  uint32_t size_ = 0, draws_ = 0;
  int side_ = 8;
  bool on_ = false, cleared_ = false, dirty_ = true;
  Vec3 sun_{0, -2, 0}, lo_{0, 0, 0}, hi_{0, 0, 0};
  std::array<double, 2> centre_{};
  const World* world_ = nullptr;
  uint64_t mesh_ = UINT64_MAX, models_ = UINT64_MAX;
  uint64_t boundsMesh_ = UINT64_MAX, boundsModels_ = UINT64_MAX;
};

}  // namespace bxbe
