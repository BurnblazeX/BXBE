#pragma once
// --- The posed characters on the GPU: skins, faces, their texels' light (world_rigs.cpp has the why) ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "engine/render/image_array.h"
#include "engine/render/rigs.h"

namespace bxbe {

class Gpu;

class WorldRigs {
 public:
  // The rigs whose textures the frame's rigs draw from, a layer each (a rig
  // not in it isn't drawn), and a count that changes when they do.
  void setSkins(std::vector<const Rig*> rigs, uint64_t generation) { rigs_ = std::move(rigs), generation_ = generation; }
  bool create(Gpu& gpu, VkDescriptorSet drawSet, VkDescriptorSet kernelSet);
  void destroy();
  void update();  // the skins' image made again when they changed
  // Bindings 35 and 36 of the texel cache's kernels' set (texelgi.slang: rays that hit a rig read its texel).
  void writeKernelSet(VkDescriptorSet kernelSet);
  void recordUpload(VkCommandBuffer cmd) { skins_.recordUpload(cmd); }
  // This frame's posed faces; lit: their texels' light is worked out in compute (Tier B).
  void recordFaces(VkCommandBuffer cmd, std::span<const RigDraw> draws, bool lit);
  // Tier B: the rigs' texels lit (rig.slang lightMain), with the draw's push.
  void recordLight(VkCommandBuffer cmd, VkPipelineLayout layout, const VkDescriptorSet sets[2], const void* push, uint32_t pushSize, bool aside);
  // The rigs' boxes after the sprites' shadow cards (shaders/rigshadow.slang): cards [0].zw and on.
  void appendShadows(std::span<const RigDraw> draws, std::vector<float>& cards);
  uint32_t faceCount() const { return faceCount_; }
  // Last frame's faces kept for BXSS-T (shaders/bxss.slang rigFacesWas), and whether this frame's are the same, moved.
  void setKeepLast(bool on) { keepLast_ = on; }
  VkBuffer lastFaces() const { return last_; }
  bool sameFaces() const { return same_; }

  // Its pipelines (TerrainPass::buildPipeline makes them): the draw, and rig.slang lightMain.
  VkPipeline pipeline = VK_NULL_HANDLE, lightPipeline = VK_NULL_HANDLE;

 private:
  void uploadSkins();

  Gpu* gpu_ = nullptr;
  VkDescriptorSet drawSet_ = VK_NULL_HANDLE, kernelSet_ = VK_NULL_HANDLE;
  std::vector<const Rig*> rigs_;
  uint64_t generation_ = 0, uploaded_ = UINT64_MAX;
  ImageArray skins_;                        // a layer a rig (binding 31)
  VkBuffer faces_ = VK_NULL_HANDLE;         // the posed faces (binding 30), then their texels' light
  VmaAllocation facesMemory_ = VK_NULL_HANDLE;
  VkBuffer last_ = VK_NULL_HANDLE;
  VmaAllocation lastMemory_ = VK_NULL_HANDLE;
  bool keepLast_ = false, same_ = false;
  uint32_t faceCount_ = 0;
  uint32_t faceTexelsMost_ = 0;  // the lit faces' most texels (recordLight's groups along y)
  bool lit_ = false;             // this frame's faces have their texels' light
  // Each skin's rig's cubes' mean albedo (rigs.h rigCubeAlbedo), for their boxes; of generation albedoOf_.
  std::vector<std::vector<float>> albedo_;
  uint64_t albedoOf_ = UINT64_MAX;
  std::vector<std::vector<RigCubeFaces>> cubeFaces_;  // this frame's, by rig: where each cube's faces went
};

}  // namespace bxbe
