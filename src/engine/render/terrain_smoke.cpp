// --- The terrain pass's smoke: the cloud spells' cells and cubes, up to the GPU ---
//
// render/terrain.h has the why. The atlas (sixteen slots of 64^3 bytes) and
// the clouds' uniforms live as long as the pass; the cube list and its light
// grow to fit. Everything goes up inline with vkCmdUpdateBuffer, so it's
// ordered with the frames that read it: a slot's cells when its cloud
// changes, the list when any cloud's drawn cubes do, the uniforms every frame
// (the clock moves).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/render/terrain.h"
#include "engine/world/smoke.h"

namespace bxbe {
namespace {

constexpr uint32_t kSlotBytes = kSmokeBox * kSmokeBox * kSmokeBox;
constexpr uint32_t kSlots = SmokeClouds::kSlots;
static_assert(kSlots == 16, "shaders/smokecommon.slang kSmokeSlots and terrain.h's smoke arrays");
constexpr uint32_t kCubeFloats = 12;  // three float4 a cube
constexpr uint32_t kLightFloats = 16; // its light: four float4 (smoke.slang)
constexpr uint32_t kUpdateMost = 65536;  // vkCmdUpdateBuffer's limit

// shaders/smokecommon.slang's SmokeClouds (std140).
struct SlotRows {
  float box[4], colour[4], lo[4], hi[4];
};
struct CloudsBlock {
  float head[4];
  SlotRows slot[kSlots];
};

bool deviceBuffer(Gpu& gpu, VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer* buffer, VmaAllocation* memory) {
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size;
  bi.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  return vmaCreateBuffer(gpu.allocator, &bi, &ai, buffer, memory, nullptr) == VK_SUCCESS;
}

void freeBuffer(Gpu& gpu, VkBuffer* buffer, VmaAllocation* memory) {
  if (*buffer) vmaDestroyBuffer(gpu.allocator, *buffer, *memory);
  *buffer = VK_NULL_HANDLE;
  *memory = VK_NULL_HANDLE;
}

// Bytes into a buffer from the command stream, in pieces vkCmdUpdateBuffer takes.
void updateBuffer(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, const void* data, size_t size) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  for (size_t at = 0; at < size; at += kUpdateMost) {
    vkCmdUpdateBuffer(cmd, buffer, offset + at, std::min<size_t>(kUpdateMost, size - at), bytes + at);
  }
}

// The barrier round an update: the frames' reads before it, the transfer before the reads after.
void aroundUpdate(VkCommandBuffer cmd, VkBuffer buffer, bool before) {
  constexpr VkPipelineStageFlags kReaders =
      VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = buffer;
  b.size = VK_WHOLE_SIZE;
  b.srcAccessMask = before ? 0 : VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = before ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
  vkCmdPipelineBarrier(cmd, before ? kReaders : VK_PIPELINE_STAGE_TRANSFER_BIT,
                       before ? VK_PIPELINE_STAGE_TRANSFER_BIT : kReaders, 0, 0, nullptr, 1, &b, 0, nullptr);
}

}  // namespace

bool TerrainPass::createSmoke() {
  if (!deviceBuffer(*gpu_, kSlotBytes * kSlots, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &smokeAtlas_, &smokeAtlasMemory_) ||
      !deviceBuffer(*gpu_, sizeof(CloudsBlock), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &smokeClouds_, &smokeCloudsMemory_)) {
    log::error("smoke: can't allocate its atlas");
    return false;
  }
  smokeSlotRevision_.fill(0);
  smokeListRevision_ = 0;
  smokeCount_ = 0;
  const VkDescriptorBufferInfo infos[2] = {{smokeAtlas_, 0, VK_WHOLE_SIZE}, {smokeClouds_, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  for (uint32_t i = 0; i < 2; ++i) {
    w[i].dstSet = smokeSet_;
    w[i].dstBinding = i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = i ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  return growSmoke(1024);
}

bool TerrainPass::growSmoke(uint32_t cubes) {
  if (cubes <= smokeCapacity_) return true;
  // The old ones may be in a frame in flight: retired, no wait. (Grown at the
  // record's start, before the smoke's set is first bound: this frame's copy has the new ones.)
  retireBuffer(smokeCubes_, smokeCubesMemory_);
  retireBuffer(smokeLight_, smokeLightMemory_);
  smokeCubes_ = VK_NULL_HANDLE, smokeCubesMemory_ = VK_NULL_HANDLE;
  smokeLight_ = VK_NULL_HANDLE, smokeLightMemory_ = VK_NULL_HANDLE;
  uint32_t capacity = std::max<uint32_t>(smokeCapacity_, 1024);
  while (capacity < cubes) capacity *= 2;
  const VkDeviceSize bytes = VkDeviceSize{capacity} * kCubeFloats * sizeof(float);
  const VkDeviceSize lightBytes = VkDeviceSize{capacity} * kLightFloats * sizeof(float);
  if (!deviceBuffer(*gpu_, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &smokeCubes_, &smokeCubesMemory_) ||
      !deviceBuffer(*gpu_, lightBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &smokeLight_, &smokeLightMemory_)) {
    log::error("smoke: can't allocate room for {} cubes", capacity);
    smokeCapacity_ = 0;
    return false;
  }
  smokeCapacity_ = capacity;
  const VkDescriptorBufferInfo infos[2] = {{smokeCubes_, 0, VK_WHOLE_SIZE}, {smokeLight_, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  for (uint32_t i = 0; i < 2; ++i) {
    w[i].dstSet = smokeSet_;
    w[i].dstBinding = 2 + i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  return true;
}

void TerrainPass::destroySmoke() {
  if (!gpu_) return;
  freeBuffer(*gpu_, &smokeAtlas_, &smokeAtlasMemory_);
  freeBuffer(*gpu_, &smokeClouds_, &smokeCloudsMemory_);
  freeBuffer(*gpu_, &smokeCubes_, &smokeCubesMemory_);
  freeBuffer(*gpu_, &smokeLight_, &smokeLightMemory_);
  smokeCapacity_ = smokeCount_ = 0;
}

void TerrainPass::recordSmokeUploads(VkCommandBuffer cmd) {
  if (!smokeAtlas_) return;
  static const std::array<SmokeClouds::Slot, kSlots> kNone{};
  const auto& slots = smoke_ ? smoke_->slots() : kNone;
  // Each slot whose cloud changed: its cells, as how far the smoke went to each.
  std::vector<uint8_t> bytes;
  for (uint32_t k = 0; k < kSlots; ++k) {
    const SmokeClouds::Slot& s = slots[k];
    if (!smoke_ || s.revision == smokeSlotRevision_[k]) continue;
    smokeSlotRevision_[k] = s.revision;
    if (!s.cloud) continue;  // no longer live: the uniforms say so
    const SmokeCloud& c = *s.cloud;
    bytes.assign(kSlotBytes, 0);
    std::array<float, 6> bounds{1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f};
    for (const SmokeCube& q : c.cubes) {
      const int x = q.bx - c.box[0], y = q.by - c.box[1], z = q.bz - c.box[2];
      const double share = std::min(q.travel / std::max(c.gMax, 1e-6), 1.0);
      bytes[x + kSmokeBox * (y + kSmokeBox * z)] = static_cast<uint8_t>(1 + std::lround(share * 254));
      const float p[3] = {static_cast<float>(q.centre.x), static_cast<float>(q.centre.y), static_cast<float>(q.centre.z)};
      for (int a = 0; a < 3; ++a) {
        bounds[a] = std::min(bounds[a], p[a] - 0.25f);
        bounds[3 + a] = std::max(bounds[3 + a], p[a] + 0.25f);
      }
    }
    smokeBounds_[k] = bounds;
    aroundUpdate(cmd, smokeAtlas_, true);
    updateBuffer(cmd, smokeAtlas_, VkDeviceSize{k} * kSlotBytes, bytes.data(), bytes.size());
    aroundUpdate(cmd, smokeAtlas_, false);
  }
  // The cubes to draw: each cloud's open to air, then (while it rolls out)
  // the pressed and the inside, shown until enclosed, and any kept seen
  // while covered; then those shrinking out. Under a lifted roof the pressed
  // ones stay: a cloud filling the room meets the roof, and with it lifted
  // they're the cloud's top.
  const uint64_t listRevision = smoke_ ? smoke_->revision() : 0;
  const bool lifted = interior_.active;
  if (listRevision != smokeListRevision_ || lifted != smokeListLifted_) {
    smokeListRevision_ = listRevision;
    smokeListLifted_ = lifted;
    std::vector<float> list;
    const auto put = [&](const SmokeCube& q, const SmokeCloud& c, uint32_t k, double died, bool open = false) {
      const double far = std::max(c.gMax, 1e-6);
      const float row[kCubeFloats] = {static_cast<float>(q.centre.x), static_cast<float>(q.centre.y),
                                      static_cast<float>(q.centre.z), static_cast<float>(k),
                                      static_cast<float>(std::min(q.travel / far, 1.0)),
                                      q.enclosed == kNever || open ? 1e9f : static_cast<float>(q.enclosed / far),
                                      static_cast<float>(q.born), static_cast<float>(died),
                                      static_cast<float>(q.coveredUntil), 0, 0, 0};
      list.insert(list.end(), row, row + kCubeFloats);
    };
    for (int pass = 0; pass < 3; ++pass) {
      for (uint32_t k = 0; k < kSlots; ++k) {
        if (!slots[k].cloud) continue;
        for (const SmokeCube& q : slots[k].cloud->cubes) {
          const int kind = q.air ? 0 : q.against ? 1 : 2;
          const bool hidden = slots[k].compact && q.coveredUntil == 0 && !(pass == 1 && lifted);
          if (kind != pass || (pass > 0 && hidden)) continue;
          put(q, *slots[k].cloud, k, 1e6, pass == 1 && lifted);  // never enclosed: the roof's gone
        }
      }
    }
    for (uint32_t k = 0; k < kSlots; ++k) {
      if (!slots[k].cloud) continue;
      for (const SmokeCloud::Fading& f : slots[k].cloud->fading) put(f.cube, *slots[k].cloud, k, f.died);
    }
    const uint32_t count = static_cast<uint32_t>(list.size() / kCubeFloats);
    smokeCount_ = growSmoke(count) ? count : 0;
    if (smokeCount_) {
      aroundUpdate(cmd, smokeCubes_, true);
      updateBuffer(cmd, smokeCubes_, 0, list.data(), list.size() * sizeof(float));
      aroundUpdate(cmd, smokeCubes_, false);
    }
  }
  // The uniforms: the clock and every slot.
  CloudsBlock block{};
  block.head[0] = static_cast<float>(smokeNow_);
  int live = 0;
  for (uint32_t k = 0; k < kSlots; ++k) {
    if (!smoke_ || !slots[k].cloud) continue;
    const SmokeCloud& c = *slots[k].cloud;
    SlotRows& r = block.slot[k];
    for (int a = 0; a < 3; ++a) {
      r.box[a] = static_cast<float>((c.box[a] - 0.5) * kBoxMetres);
      r.lo[a] = smokeBounds_[k][a];
      r.hi[a] = smokeBounds_[k][3 + a];
    }
    r.box[3] = 1;
    r.colour[0] = static_cast<float>(c.spell->colour.x);
    r.colour[1] = static_cast<float>(c.spell->colour.y);
    r.colour[2] = static_cast<float>(c.spell->colour.z);
    r.colour[3] = static_cast<float>(c.spell->density);
    r.lo[3] = static_cast<float>(slots[k].castAt);
    r.hi[3] = static_cast<float>(c.growSeconds);
    ++live;
  }
  block.head[1] = static_cast<float>(live);
  aroundUpdate(cmd, smokeClouds_, true);
  vkCmdUpdateBuffer(cmd, smokeClouds_, 0, sizeof block, &block);
  aroundUpdate(cmd, smokeClouds_, false);
}

}  // namespace bxbe
