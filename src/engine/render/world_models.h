#pragma once
// --- The placed models on the GPU: their faces, their textures' atlas, their index for reflections ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "engine/render/boxlight.h"
#include "engine/render/image_array.h"
#include "engine/vec.h"

namespace bxbe {

class Gpu;
class ModelLibrary;
struct ModelPlacements;
struct WorldSets;

class WorldModels {
 public:
  // The placed models and the library they come from (world/model.h); null for none.
  void set(const ModelPlacements* placed, const ModelLibrary* library) { placed_ = placed, library_ = library; }
  bool create(Gpu& gpu, WorldSets& sets);
  void destroy();
  // Built again when the models placed or the library changed (true).
  bool update(const Vec3& forward);
  // The translucent faces again, farthest first, once the view has turned.
  void sortFor(const Vec3& forward);
  void recordUpload(VkCommandBuffer cmd) { atlas_.recordUpload(cmd), maps_.recordUpload(cmd); }

  const ModelPlacements* placed() const { return placed_; }
  uint64_t libraryGeneration() const;
  uint64_t revision() const;                       // the placements' now ...
  uint64_t built() const { return built_; }        // ... and what's built
  const std::vector<ModelBox>& boxes() const { return boxes_; }  // the cubes the box light walks round
  uint32_t solidCount() const { return solidCount_; }            // faces: the solid ones first ...
  uint32_t quadCount() const { return quadCount_; }              // ... then the translucent, all told
  // The translucent, in the order drawn, in runs all lights' (flames: flamePipeline) or none.
  struct BlendRun {
    uint32_t first = 0, count = 0;
    bool flames = false;
  };
  const std::vector<BlendRun>& blendRuns() const { return blendRuns_; }
  VkBuffer quads() const { return quads_; }
  VkBuffer hits() const { return hits_; }  // the solid faces by tile (texelgi.slang modelHitFace)
  VkImageView atlasView() const { return atlas_.view(); }
  VkImageView mapsView() const { return maps_.view(); }  // its normals, then specular

  // Their pipelines (TerrainPass::buildPipeline makes them).
  VkPipeline pipeline = VK_NULL_HANDLE, blendPipeline = VK_NULL_HANDLE, flamePipeline = VK_NULL_HANDLE;

 private:
  void build(bool atlas, const Vec3& forward);
  void sortBlend(const Vec3& forward);
  void writeHits(const std::vector<int32_t>& quads);

  Gpu* gpu_ = nullptr;
  WorldSets* sets_ = nullptr;
  const ModelPlacements* placed_ = nullptr;
  const ModelLibrary* library_ = nullptr;
  uint64_t built_ = UINT64_MAX, atlasBuilt_ = UINT64_MAX;
  ImageArray atlas_, maps_;
  std::vector<std::pair<std::string, std::array<int, 2>>> atlasAt_;  // each model's texture in the atlas
  VkBuffer quads_ = VK_NULL_HANDLE;
  VmaAllocation quadsMemory_ = VK_NULL_HANDLE;
  std::vector<int32_t> quadsCpu_;  // the solid first, the translucent as built (sortBlend orders them)
  uint32_t quadCount_ = 0, solidCount_ = 0;
  std::vector<BlendRun> blendRuns_;
  VkBuffer hits_ = VK_NULL_HANDLE;
  VmaAllocation hitsMemory_ = VK_NULL_HANDLE;
  std::vector<int32_t> blendQuads_;                 // the translucent faces (16 ints each), as built
  std::vector<std::array<float, 3>> blendCentres_;  // and their centres, metres
  Vec3 sortedFor_{0, 0, 0};
  // Whether a face's texels are part-clear, by its texture and pixel ranges,
  // of library generation_: a model swapped (a torch lit) works out the rest only.
  std::map<std::array<intptr_t, 6>, bool> translucent_;
  uint64_t generation_ = UINT64_MAX;
  std::vector<ModelBox> boxes_;
};

}  // namespace bxbe
