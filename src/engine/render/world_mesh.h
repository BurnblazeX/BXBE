#pragma once
// --- The terrain's mesh on the GPU ---
//
// Each chunk's mesh (terrain_mesh.h) is kept on the CPU and drawn from groups
// of kGroup x kGroup chunks, each its own buffers (its opaque faces, then its
// cut-out ones), so an edit meshes its chunks again and remakes their groups,
// not the world's mesh. The translucent faces of every chunk are in a buffer
// of their own, sorted farthest first. What's replaced is retired: no waits.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "engine/render/terrain_mesh.h"
#include "engine/vec.h"

namespace bxbe {

class Gpu;
class World;
struct TerrainArt;

class WorldMesh {
 public:
  static constexpr int kGroup = 4;
  struct Group {
    VkBuffer vertices = VK_NULL_HANDLE, indices = VK_NULL_HANDLE;
    VmaAllocation vertexMemory = VK_NULL_HANDLE, indexMemory = VK_NULL_HANDLE;
    uint32_t indexCount = 0, opaqueCount = 0;  // the first opaqueCount indices are opaque
    uint32_t sunMapCount = 0;  // then the cut-outs up to this, then the glass's solid texels (not in the sun map)
    Vec3 lo{0, 0, 0}, hi{0, 0, 0};
  };
  using ChunkKey = std::pair<int, int>;

  void create(Gpu& gpu);
  void destroy();  // what it holds retired
  // The blocks changed: the chunks the changes reach (a tile round each, for
  // the faces they bury and the AO they shade) meshed again and their groups
  // remade; everything when the change log doesn't reach back (a load).
  // The chunks meshed again, or nothing for all of them.
  std::optional<std::set<ChunkKey>> remesh(const World* world, const TerrainArt* art, const Vec3& forward);
  void invalidate() { revision_ = UINT64_MAX; }  // meshed again at the next look (new art)
  void free();  // nothing drawn; the world and revision it was of are kept
  // The translucent faces again, farthest first, once the camera has turned.
  void sortFor(const Vec3& forward);

  const World* world() const { return world_; }  // what it was last meshed from
  uint64_t revision() const { return revision_; }
  const std::map<ChunkKey, TerrainMesh>& chunks() const { return chunks_; }
  const std::map<ChunkKey, Group>& groups() const { return groups_; }
  uint32_t indexCount() const { return indexCount_; }  // every group's
  const Vec3& lo() const { return lo_; }               // its bounds, metres
  const Vec3& hi() const { return hi_; }
  VkBuffer blendVertices() const { return blendVertices_; }
  VkBuffer blendIndices() const { return blendBuffer_; }
  uint32_t blendCount() const { return blendCount_; }
  // A vertex buffer to have bound where a pipeline's input needs one (the fullscreen read).
  VkBuffer anyVertices() const;

 private:
  void buildGroup(const ChunkKey& key);
  void buildBlend(const Vec3& forward);
  void sortBlend(const Vec3& forward);

  Gpu* gpu_ = nullptr;
  const World* world_ = nullptr;
  uint64_t revision_ = UINT64_MAX;
  std::map<ChunkKey, TerrainMesh> chunks_;
  std::map<ChunkKey, Group> groups_;
  bool whole_ = false;  // chunks_ hold every chunk of world_
  uint32_t indexCount_ = 0, blendCount_ = 0;
  Vec3 lo_{0, 0, 0}, hi_{0, 0, 0};
  VkBuffer blendVertices_ = VK_NULL_HANDLE, blendBuffer_ = VK_NULL_HANDLE;
  VmaAllocation blendVertexMemory_ = VK_NULL_HANDLE, blendMemory_ = VK_NULL_HANDLE;
  // The translucent faces, kept to re-sort them, and the view they're sorted for.
  std::vector<uint32_t> blendIndices_;
  std::vector<std::array<float, 4>> blendFaces_;  // centre xyz, first index (as a float's bits)
  std::vector<uint32_t> blendFaceCounts_;
  Vec3 sortedFor_{0, 0, 0};
};

}  // namespace bxbe
