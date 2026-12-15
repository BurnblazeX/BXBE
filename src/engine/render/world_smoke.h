#pragma once
// --- The cloud spells' smoke on the GPU (world/smoke.h has the clouds, world_smoke.cpp the uploads) ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>

#include "engine/vec.h"

namespace bxbe {

class Gpu;
class LightVolume;
class SmokeClouds;
struct TerrainFrame;
struct WorldSets;

class WorldSmoke {
 public:
  // The clouds, and the smoke's clock now (seconds); null for none.
  void set(const SmokeClouds* clouds, double now) { clouds_ = clouds, now_ = now; }
  bool create(Gpu& gpu, WorldSets& sets);
  void destroy();
  // The clouds' cells, uniforms and the list of cubes to draw, when they
  // changed; true when the list did. lifted: a roof is (their tops show).
  bool recordUploads(VkCommandBuffer cmd, bool lifted);
  // The cubes' light. Tier B's through the field (smokefield.slang); bounce: GI ran.
  void recordFieldLight(VkCommandBuffer cmd, const TerrainFrame& frame, bool newList, uint64_t fieldChanges,
                        uint64_t lampUploads, bool bounce);
  // Tier C's from the box light's walks: every cube, or this frame's slice.
  void recordBoxLight(VkCommandBuffer cmd, const LightVolume& box, const Vec3& sunDir, bool full);
  void relight() { fieldDue_ = true; }  // a new kernel

  const SmokeClouds* clouds() const { return clouds_; }
  double now() const { return now_; }
  bool growing() const;
  uint64_t revision() const;
  uint32_t count() const { return count_; }  // cubes listed to draw
  // Light that changes only as the smoke grows changes at game time: a frame
  // relights its share of a tick's worth (half of it each frame at 120 fps).
  void beginSlice();
  uint32_t slice(uint32_t total) const;

  // Its pipelines (TerrainPass::buildPipeline makes them): the draw, Tier B's light, Tier C's.
  VkPipeline pipeline = VK_NULL_HANDLE, fieldPipeline = VK_NULL_HANDLE, boxPipeline = VK_NULL_HANDLE;

 private:
  bool grow(uint32_t cubes);

  Gpu* gpu_ = nullptr;
  WorldSets* sets_ = nullptr;
  const SmokeClouds* clouds_ = nullptr;
  double now_ = 0;
  // Set 1: the atlas, the clouds' uniforms, the cubes listed and their light.
  VkBuffer atlas_ = VK_NULL_HANDLE, uniforms_ = VK_NULL_HANDLE;
  VkBuffer cubes_ = VK_NULL_HANDLE, light_ = VK_NULL_HANDLE;
  VmaAllocation atlasMemory_ = VK_NULL_HANDLE, uniformsMemory_ = VK_NULL_HANDLE;
  VmaAllocation cubesMemory_ = VK_NULL_HANDLE, lightMemory_ = VK_NULL_HANDLE;
  uint32_t capacity_ = 0, count_ = 0;
  std::array<uint64_t, 16> slotRevision_{};         // SmokeClouds::kSlots (world_smoke.cpp checks)
  std::array<std::array<float, 6>, 16> bounds_{};  // each slot's tight bounds, min then max
  uint64_t listRevision_ = 0;
  bool listLifted_ = false;  // the list drew the pressed cubes: a roof was lifted
  // Tier B's light: what it was lit for.
  bool fieldDue_ = true;
  uint64_t litField_ = UINT64_MAX, lampsLit_ = UINT64_MAX;
  Vec3 litSun_{};
  uint32_t cursor_ = 0, bounceCursor_ = 0;  // where the slices go on from
  double share_ = 1, slicedAt_ = 0;
};

}  // namespace bxbe
