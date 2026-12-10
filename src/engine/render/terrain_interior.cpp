// --- The terrain pass's interiors: the lift mask, and the faces lifted blocks hide ---
//
// render/terrain.h has the why. The mask goes up inline (vkCmdUpdateBuffer)
// whenever it changes - every frame a cell eases, never otherwise. The faces
// a lifted block hid are the world meshed without the cells that can lift,
// in the chunks round them, kept where they face one of those cells, and
// marked (look bit 15) to be lit as revealed.
#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>

#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/hitch.h"
#include "engine/render/terrain.h"
#include "engine/render/terrain_mesh.h"
#include "engine/render/textures.h"
#include "engine/world/faces.h"
#include "engine/world/grid.h"
#include "engine/world/interior.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

constexpr VkDeviceSize kMaskBytes = static_cast<VkDeviceSize>(kInteriorDims[0]) * kInteriorDims[1] * kInteriorDims[2] +
                                    static_cast<VkDeviceSize>(kInteriorDims[0]) * kInteriorDims[2];
constexpr uint32_t kRevealedFlag = 0x8000;

bool hostBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage, const void* data, VkBuffer* buffer,
                VmaAllocation* memory) {
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size;
  bi.usage = usage;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO;
  ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  if (vmaCreateBuffer(allocator, &bi, &ai, buffer, memory, &info) != VK_SUCCESS) return false;
  std::memcpy(info.pMappedData, data, size);
  vmaFlushAllocation(allocator, *memory, 0, VK_WHOLE_SIZE);
  return true;
}

}  // namespace

bool TerrainPass::createLift() {
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = kMaskBytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &liftBuffer_, &liftMemory_, nullptr) != VK_SUCCESS) {
    log::error("interiors: can't allocate the lift mask");
    return false;
  }
  liftUploaded_ = UINT64_MAX;  // cleared on the first frame
  bi.size = 8 * sizeof(uint32_t);
  if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &roomBuffer_, &roomMemory_, nullptr) != VK_SUCCESS) {
    log::error("interiors: can't allocate the room meter");
    return false;
  }
  roomPrimed_ = true;  // cleared on the first frame
  const VkDescriptorBufferInfo infos[2] = {{liftBuffer_, 0, VK_WHOLE_SIZE}, {roomBuffer_, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  for (uint32_t k = 0; k < 2; ++k) {
    w[k].dstSet = drawSet_;
    w[k].dstBinding = 7 + k;
    w[k].descriptorCount = 1;
    w[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[k].pBufferInfo = &infos[k];
  }
  vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  return true;
}

void TerrainPass::destroyLift() {
  if (!gpu_) return;
  for (auto [buffer, memory] : {std::pair{&liftBuffer_, &liftMemory_}, std::pair{&roomBuffer_, &roomMemory_},
                                std::pair{&revealedVertices_, &revealedVertexMemory_},
                                std::pair{&revealedIndices_, &revealedIndexMemory_}}) {
    if (*buffer) vmaDestroyBuffer(gpu_->allocator, *buffer, *memory);
    *buffer = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
  }
  revealedCount_ = 0;
  for (const Retired& r : retired_) vmaDestroyBuffer(gpu_->allocator, r.buffer, r.memory);
  retired_.clear();
  freeRetired(true);
}

void TerrainPass::retire(std::function<void()> free) { retiredFrees_.push_back({std::move(free), retireFrame_ + kRetireFrames}); }

void TerrainPass::retireImage(VkImage image, VmaAllocation memory, VkImageView view) {
  if (!image && !view) return;
  retire([gpu = gpu_, image, memory, view] {
    if (view) vkDestroyImageView(gpu->device, view, nullptr);
    if (image) vmaDestroyImage(gpu->allocator, image, memory);
  });
}

void TerrainPass::retireBuffer(VkBuffer buffer, VmaAllocation memory) {
  if (buffer) retired_.push_back({buffer, memory, retireFrame_ + kRetireFrames});
}

void TerrainPass::freeRetired(bool all) {
  // Run in order (a view before its image), and only once nothing may read them.
  auto it = retiredFrees_.begin();
  for (; it != retiredFrees_.end() && (all || it->at <= retireFrame_); ++it) it->free();
  retiredFrees_.erase(retiredFrees_.begin(), it);
}

bool TerrainPass::addSetCopies(VkDescriptorPool pool, VkDescriptorSetLayout layout, VkDescriptorSet master,
                               const VkDescriptorSetLayoutBinding* bindings, uint32_t count) {
  SetCopies c;
  std::array<VkDescriptorSetLayout, kSetCopies> layouts;
  layouts.fill(layout);
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = pool;
  da.descriptorSetCount = kSetCopies;
  da.pSetLayouts = layouts.data();
  if (vkAllocateDescriptorSets(gpu_->device, &da, c.copy.data()) != VK_SUCCESS) return false;
  for (uint32_t i = 0; i < count; ++i) c.bindings.emplace_back(bindings[i].binding, bindings[i].descriptorCount);
  setCopies_[master] = std::move(c);
  return true;
}

void TerrainPass::syncSets() { setSlot_ = static_cast<int>(recordCount_ % kSetCopies); }

VkDescriptorSet TerrainPass::bound(VkDescriptorSet master) {
  const auto it = setCopies_.find(master);
  if (it == setCopies_.end()) return master;
  SetCopies& c = it->second;
  const VkDescriptorSet copy = c.copy[setSlot_];
  if (c.syncedAt != recordCount_) {
    c.syncedAt = recordCount_;
    std::vector<VkCopyDescriptorSet> copies;
    copies.reserve(c.bindings.size());
    for (const auto& [binding, count] : c.bindings) {
      VkCopyDescriptorSet cp{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
      cp.srcSet = master;
      cp.srcBinding = binding;
      cp.dstSet = copy;
      cp.dstBinding = binding;
      cp.descriptorCount = count;
      copies.push_back(cp);
    }
    vkUpdateDescriptorSets(gpu_->device, 0, nullptr, static_cast<uint32_t>(copies.size()), copies.data());
  }
  return copy;
}

void TerrainPass::recordLiftUpload(VkCommandBuffer cmd) {
  // Buffers retired long enough ago that no frame in flight still reads them.
  ++retireFrame_;
  freeRetired(false);
  std::erase_if(retired_, [&](const Retired& r) {
    if (r.at > retireFrame_) return false;
    vmaDestroyBuffer(gpu_->allocator, r.buffer, r.memory);
    return true;
  });
  if (!liftBuffer_) return;
  const bool have = interior_.mask && interior_.mask->size() == kMaskBytes;
  const uint64_t revision = have ? interior_.maskRevision : 0;
  if (revision == liftUploaded_) return;
  constexpr VkPipelineStageFlags kReaders = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = liftBuffer_;
  b.size = VK_WHOLE_SIZE;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, kReaders, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  if (have) {
    const uint8_t* bytes = interior_.mask->data();
    for (VkDeviceSize at = 0; at < kMaskBytes; at += 65536) {
      vkCmdUpdateBuffer(cmd, liftBuffer_, at, std::min<VkDeviceSize>(65536, kMaskBytes - at), bytes + at);
    }
  } else {
    vkCmdFillBuffer(cmd, liftBuffer_, 0, VK_WHOLE_SIZE, 0);
  }
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kReaders, 0, 0, nullptr, 1, &b, 0, nullptr);
  liftUploaded_ = revision;
}

void TerrainPass::buildRevealed() {
  HITCH_SCOPE("terrain: revealed faces");
  revealedFor_ = interior_.liftableRevision;
  // The old mesh may be in a frame in flight: freed a few frames on (no wait).
  for (auto [buffer, memory] : {std::pair{&revealedVertices_, &revealedVertexMemory_},
                                std::pair{&revealedIndices_, &revealedIndexMemory_}}) {
    if (*buffer) retired_.push_back({*buffer, *memory, retireFrame_ + kRetireFrames});
    *buffer = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
  }
  revealedCount_ = 0;
  if (!world_ || !interior_.liftable || interior_.liftable->empty()) return;
  // Each block beside a cell that can lift, its boxes' faces on the plane
  // they share with it, where that block buries them: what shows when it
  // lifts. The block's own texture; corners open (no AO); it shrinks with its
  // own block if that lifts too (a side wall, a pillar).
  const std::vector<std::array<int, 3>>& lifts = *interior_.liftable;  // sorted, each once
  std::unordered_map<int64_t, std::vector<Box36>> opaque;
  opaque.reserve(lifts.size() * 8);
  const BoxesAt boxesAt = [&](int x, int y, int z) -> const std::vector<Box36>& {
    const int64_t key = (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
                        static_cast<int64_t>(y + (1 << 20));
    auto [it, fresh] = opaque.try_emplace(key);
    if (fresh) it->second = opaqueBoxes(world_->block(x, y, z));
    return it->second;
  };
  TerrainMesh mesh;
  std::vector<uint32_t> kept;
  for (const auto& b : lifts) {
    for (int f = 0; f < 6; ++f) {
      const int ax = b[0] + kFaceSteps[f][0], ay = b[1] + kFaceSteps[f][1], az = b[2] + kFaceSteps[f][2];
      const Block* block = world_->block(ax, ay, az);
      if (!block) continue;
      const int d = f ^ 1;  // the face of the block beside, toward the lifting cell
      const int axis = d / 2;
      const bool plus = (d & 1) == 0;
      const int t1 = axis == 0 ? 1 : 0, t2 = axis == 2 ? 1 : 2;
      for (const Part& part : block->view()) {
        if (art_ && art_->lookOf(part.material) == Look::Translucent) continue;
        for (const Box36& box : drawnBoxes(part)) {
          if (box[2 * axis + (plus ? 1 : 0)] != (plus ? 36 : 0)) continue;  // not on the shared plane
          if (exposedFaceMask(ax, ay, az, box, isSlope(part), boxesAt) & (1 << d)) continue;  // already drawn
          const uint32_t layer = art_ ? art_->layerFor(part.material, d) : 0;
          const auto snorm = [](int v) { return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v * 127))); };
          int n[3] = {0, 0, 0};
          n[axis] = plus ? 1 : -1;
          const uint32_t packed = snorm(n[0]) | (snorm(n[1]) << 8) | (snorm(n[2]) << 16) | 0xFF000000u;
          const auto base = static_cast<uint32_t>(mesh.vertices.size());
          const int cell[3] = {ax, ay, az};
          const int uv[4][2] = {{box[2 * t1], box[2 * t2]}, {box[2 * t1 + 1], box[2 * t2]},
                                {box[2 * t1 + 1], box[2 * t2 + 1]}, {box[2 * t1], box[2 * t2 + 1]}};
          for (const auto& q : uv) {
            TerrainVertex v{};
            int c36[3];
            c36[axis] = plus ? 36 : 0;
            c36[t1] = q[0];
            c36[t2] = q[1];
            for (int k = 0; k < 3; ++k) v.pos[k] = static_cast<float>((cell[k] - 0.5 + c36[k] / 36.0) * kBlockMetres);
            v.ab[0] = q[0] / 36.0f;
            v.ab[1] = q[1] / 36.0f;
            v.packed = packed;
            v.look = packLook(layer, d) | kRevealedFlag;
            mesh.vertices.push_back(v);
          }
          // Counter-clockwise from outside: (t1 x t2) is +x, -y, +z.
          const bool ccw = (axis == 1) ? !plus : plus;
          if (ccw) {
            kept.insert(kept.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
          } else {
            kept.insert(kept.end(), {base, base + 2, base + 1, base, base + 3, base + 2});
          }
        }
      }
    }
  }
  if (kept.empty()) return;
  if (!hostBuffer(gpu_->allocator, mesh.vertices.size() * sizeof(TerrainVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                  mesh.vertices.data(), &revealedVertices_, &revealedVertexMemory_) ||
      !hostBuffer(gpu_->allocator, kept.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, kept.data(),
                  &revealedIndices_, &revealedIndexMemory_)) {
    log::error("interiors: can't allocate the revealed faces");
    return;
  }
  revealedCount_ = static_cast<uint32_t>(kept.size());
}

}  // namespace bxbe
