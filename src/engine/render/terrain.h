#pragma once

// --- The terrain pass: the world's blocks, drawn (Tier C) ---
//
// The terrain mesh (terrain_mesh.h) in one vertex and index buffer, rebuilt
// when the world changes, drawn into the scene image with a depth buffer of
// its own (reversed Z). Until the art is in, every surface is white: the
// whiteworld. Its light is WebBXB's basic material: the ambient darkened by
// the voxel AO and the box light's sky, the sun by N.L and the box light's
// shadow, both irradiance / pi as three.js counts it.
//
// The box light (render/boxlight.h): rebuilt with the mesh, its masks and
// surface cells go up to the GPU, where two kernels walk them - the sky's
// when the world changes, the sun's when it has turned a hundredth of a
// radian - into the bricks of one 3D texture the fragment reads filtered.
// Only the blocks with surface cells have a brick: their n x n x n cells
// with a cell of their neighbours' all round, so the filter never needs
// another brick. A buffer holds each block's brick.
#include <volk.h>
#include <vma/vk_mem_alloc.h>

#include <cstdint>
#include <string>

#include "engine/mat.h"
#include "engine/render/boxlight.h"
#include "engine/vec.h"

namespace bxbe {

class Gpu;
class PipelineCache;
class ShaderLibrary;
class World;

// What a frame draws the terrain with.
struct TerrainFrame {
  Mat4 viewProjection;
  Vec3 sunDir{0, 1, 0};  // toward the sun
  double sun = 1.2;       // the sun's light (WebBXB's DirectionalLight)
  double ambient = 0.6;   // the ambient's (its AmbientLight)
  double skyFloor = 0.1;  // the ambient left where a box sees no sky
  bool boxLight = true;   // off: the sun unshadowed, the sky open
  Vec3 sky{0.47, 0.66, 0.85};  // the clear colour, linear
};

class TerrainPass {
 public:
  bool create(Gpu& gpu);
  void destroy();
  // Built beside the old one: a shader that fails keeps the last good pipeline.
  bool buildPipeline(const ShaderLibrary& shaders, const PipelineCache& cache);
  // The scene image to draw into, at its size.
  bool resize(VkExtent2D extent, VkImageView scene);

  void setWorld(const World* world) { world_ = world; }
  void setFrame(const TerrainFrame& frame) { frame_ = frame; }
  // Before recording: remeshes and uploads if the world changed.
  void update();
  void record(VkCommandBuffer cmd, VkExtent2D extent);

  size_t triangles() const { return indexCount_ / 3; }
  // "box light: 285 x 120 x 177 boxes (23.9 MB), 75601 surface cells, ..."
  std::string boxLightStats() const;

 private:
  void freeTarget();
  void freeMesh();
  void freeLight();
  bool buildLight();
  void recordWalks(VkCommandBuffer cmd);

  Gpu* gpu_ = nullptr;
  const World* world_ = nullptr;
  TerrainFrame frame_;
  VkFormat depthFormat_ = VK_FORMAT_UNDEFINED;
  VkRenderPass renderPass_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  // The box light: its texture, what the walks read, and their pipelines.
  VkDescriptorSetLayout drawSetLayout_ = VK_NULL_HANDLE, walkSetLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet drawSet_ = VK_NULL_HANDLE, walkSet_ = VK_NULL_HANDLE;
  VkSampler linear_ = VK_NULL_HANDLE;
  VkPipelineLayout walkLayout_ = VK_NULL_HANDLE;
  VkPipeline skyPipeline_ = VK_NULL_HANDLE, sunPipeline_ = VK_NULL_HANDLE;
  VkImage light_ = VK_NULL_HANDLE;
  VmaAllocation lightMemory_ = VK_NULL_HANDLE;
  VkImageView lightView_ = VK_NULL_HANDLE;
  VkBuffer blockBuffer_ = VK_NULL_HANDLE, cellBuffer_ = VK_NULL_HANDLE, skyBuffer_ = VK_NULL_HANDLE;
  VkBuffer brickBuffer_ = VK_NULL_HANDLE, gridBuffer_ = VK_NULL_HANDLE;
  VmaAllocation blockMemory_ = VK_NULL_HANDLE, cellMemory_ = VK_NULL_HANDLE, skyMemory_ = VK_NULL_HANDLE;
  VmaAllocation brickMemory_ = VK_NULL_HANDLE, gridMemory_ = VK_NULL_HANDLE;
  BoxRegion region_;
  std::array<int, 3> atlasBricks_{1, 1, 1};  // bricks along the texture's axes
  uint32_t cellCount_ = 0, brickCount_ = 0;
  int top_ = 0;
  double buildMs_ = 0;
  bool lightReady_ = false;  // the texture has been walked at least once
  bool walkSky_ = false, walkSun_ = false;
  uint64_t sunWalks_ = 0;  // since the world was built
  Vec3 walkedSun_{0, -2, 0};
  VkImage depth_ = VK_NULL_HANDLE;
  VmaAllocation depthMemory_ = VK_NULL_HANDLE;
  VkImageView depthView_ = VK_NULL_HANDLE;
  VkFramebuffer framebuffer_ = VK_NULL_HANDLE;
  VkBuffer vertices_ = VK_NULL_HANDLE, indices_ = VK_NULL_HANDLE;
  VmaAllocation vertexMemory_ = VK_NULL_HANDLE, indexMemory_ = VK_NULL_HANDLE;
  uint32_t indexCount_ = 0;
  const World* meshedWorld_ = nullptr;
  uint64_t meshedRevision_ = UINT64_MAX;
};

}  // namespace bxbe
