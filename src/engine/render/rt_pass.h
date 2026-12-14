#pragma once

// --- Tier A's acceleration structures (the `rt` module; render/rt_scene.h) ---
//
// A BLAS a tile group of the field (its rectangles as triangles, 7
// geometries: the six faces' ways opaque, the leaves' and glass's not) and
// one TLAS over the groups, identity transforms: the field's local voxels.
// The field pass hands over its rectangles as a whole build lands or an edit
// does (RtChange); record() builds the changed groups' BLAS (in batches of
// scratch) and the TLAS again, before the passes that read it, in the frame's
// command buffer. Replaced BLAS and their memory are freed once the frames in
// flight are done with them; the build inputs too. The TLAS is made bigger
// (a new one: tlasGeneration() moves on, its descriptors written again) when
// the groups outgrow it, else built again in place.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "engine/render/rt_scene.h"

namespace bxbe {

class Gpu;

class RtPass {
 public:
  bool create(Gpu& gpu);
  void destroy();
  // The field's scene changed: kept for the next record(). A whole change may
  // make the TLAS again (bigger): tlasGeneration() moves on, before the frame.
  void apply(RtChange change);
  // Every group dropped (the field released): an empty TLAS from the next record().
  void clear();
  // Each frame before the passes that read the TLAS (its first builds it, empty).
  void record(VkCommandBuffer cmd);
  VkAccelerationStructureKHR tlas() const { return tlas_.as; }
  uint64_t tlasGeneration() const { return tlasGeneration_; }
  std::string summary() const;

 private:
  struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
    VkDeviceAddress address = 0;
  };
  struct Accel {
    VkAccelerationStructureKHR as = VK_NULL_HANDLE;
    Buffer buffer;
    VkDeviceAddress address = 0;
  };
  struct Group {
    Accel blas;
    uint32_t triangles = 0;
  };
  bool makeBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host, Buffer& out, VkDeviceSize align = 0);
  bool makeAccel(VkAccelerationStructureTypeKHR type, VkDeviceSize size, Accel& out);
  void retire(Buffer b);
  void retire(Accel a);
  void freeRetired(bool all);
  void buildGroups(VkCommandBuffer cmd);
  bool ensureRoom(uint32_t instances);
  bool buildTlas(VkCommandBuffer cmd);

  Gpu* gpu_ = nullptr;
  VkDeviceSize scratchAlign_ = 256;
  int groupsX_ = 0, groupsZ_ = 0;
  std::vector<Group> groups_;
  std::vector<std::pair<int, std::vector<RtRect>>> pending_;
  bool tlasDirty_ = true;
  Buffer scratch_;
  Accel tlas_;
  uint32_t tlasCapacity_ = 0;
  Buffer tlasScratch_;
  static constexpr uint32_t kInstanceRing = 3;  // the frames in flight and one
  std::array<Buffer, kInstanceRing> instances_{};
  uint32_t instanceCapacity_ = 0;
  uint64_t tlasGeneration_ = 0;
  uint64_t frame_ = 0;
  struct Retired {
    std::function<void()> free;
    uint64_t at = 0;
  };
  std::vector<Retired> retired_;
  // For the summary: the last build's groups and time on the CPU.
  uint32_t lastBuilt_ = 0;
  double lastFillMs_ = 0;
  uint64_t builds_ = 0;
};

}  // namespace bxbe
