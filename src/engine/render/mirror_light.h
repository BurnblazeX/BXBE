#pragma once
// --- Mirror light's rectangles and the frame's list on the GPU (render/mirrors.h has the light) ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "engine/render/mirrors.h"
#include "engine/render/world_mesh.h"

namespace bxbe {

class FieldLights;
struct TerrainFrame;

class Mirrors {
 public:
  // The chunks meshed again (or all): their quads taken again, and the rectangles from everyone's.
  void refresh(const WorldMesh& mesh, const TerrainArt* art, uint64_t artGeneration, const std::set<WorldMesh::ChunkKey>* chunks);
  void clear();  // no mesh
  // glass_glare: 0 none, 1 its front face in the mirror light, 2 its back face too.
  void setGlare(int glare, const WorldMesh& mesh, const TerrainArt* art, uint64_t artGeneration);

  // The list and the mirror texels' cache, for the texel cache's life; bound at 37 and 38 of both sets.
  bool createBuffers(Gpu& gpu, VkDescriptorSet draw, VkDescriptorSet kernel);
  void destroyBuffers();

  // The frame's list up, after the lights' list (it names lights in it); none packed unless on.
  void record(VkCommandBuffer cmd, bool on, const TerrainFrame& frame, const FieldLights& lightList,
              const std::array<double, 6>& fieldBox, uint64_t fieldChanges);
  uint64_t artGeneration() const { return artGeneration_; }
  VkBuffer list() const { return list_; }
  static constexpr VkDeviceSize listBytes() { return VkDeviceSize{4 * 4} * (kMirrorHeader + kMaxMirrors * kMirrorRectFloat4s); }
  bool made() const { return list_ != VK_NULL_HANDLE; }  // the texel cache is on
  bool empty() const { return rects_.empty(); }
  uint32_t texels() const { return texels_; }  // packed this frame
  std::string stats() const;

 private:
  Gpu* gpu_ = nullptr;
  std::vector<uint8_t> layers_;
  int glare_ = 1;
  uint64_t artGeneration_ = UINT64_MAX;
  std::map<WorldMesh::ChunkKey, std::vector<MirrorQuad>> chunks_;
  std::vector<MirrorRect> rects_;
  std::vector<float> packed_;
  uint32_t count_ = 0, texels_ = 0;
  // The mirror texels' sun terms are kept and redone a kSlices'th a frame, all
  // of them when the list's rectangles (kept_: what places their texels) or the field change.
  static constexpr int kSlices = 4;
  std::vector<float> kept_;
  std::array<MirrorLane, kMirrorLights> lanes_{};  // the mirrored lights' lanes, fading (easeMirrorLanes)
  std::set<std::string> seen_;                     // the lights' keys last frame: one not in it was just lit
  double lanesAt_ = -1;                            // the wall clock at the last frame, seconds
  uint64_t fieldChanges_ = UINT64_MAX;
  VkBuffer list_ = VK_NULL_HANDLE, cache_ = VK_NULL_HANDLE;
  VmaAllocation listMemory_ = VK_NULL_HANDLE, cacheMemory_ = VK_NULL_HANDLE;
};

}  // namespace bxbe
