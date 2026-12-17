// --- Interiors on the GPU: the lift mask, and the faces lifted blocks hide ---
//
// The mask (world_frame.h InteriorFrame) goes up inline (vkCmdUpdateBuffer)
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
#include "engine/render/gpu_buffers.h"
#include "engine/render/lift_mask.h"
#include "engine/render/terrain_mesh.h"
#include "engine/render/textures.h"
#include "engine/render/world_frame.h"
#include "engine/world/faces.h"
#include "engine/world/grid.h"
#include "engine/world/interior.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

constexpr VkDeviceSize kMaskBytes = static_cast<VkDeviceSize>(kInteriorDims[0]) * kInteriorDims[1] * kInteriorDims[2] +
                                    static_cast<VkDeviceSize>(kInteriorDims[0]) * kInteriorDims[2];
constexpr uint32_t kRevealedFlag = 0x8000;
constexpr uint32_t kRevealedCut = 0x2000000;  // over the normal: its art has holes (terrain.slang bxssCode)

}  // namespace

bool LiftMask::create(Gpu& gpu, VkDescriptorSet drawSet) {
  gpu_ = &gpu;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = kMaskBytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateBuffer(gpu.allocator, &bi, &ai, &mask_, &maskMemory_, nullptr) != VK_SUCCESS) {
    log::error("interiors: can't allocate the lift mask");
    return false;
  }
  uploaded_ = UINT64_MAX;  // cleared on the first frame
  const VkDescriptorBufferInfo info{mask_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = drawSet;
  w.dstBinding = 7;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  w.pBufferInfo = &info;
  vkUpdateDescriptorSets(gpu.device, 1, &w, 0, nullptr);
  return true;
}

void LiftMask::destroy() {
  if (!gpu_) return;
  for (auto [buffer, memory] : {std::pair{&mask_, &maskMemory_}, std::pair{&vertices_, &vertexMemory_},
                                std::pair{&indices_, &indexMemory_}}) {
    if (*buffer) vmaDestroyBuffer(gpu_->allocator, *buffer, *memory);
    *buffer = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
  }
  count_ = 0;
  gpu_ = nullptr;
}

void LiftMask::update(const World* world, const TerrainArt* art, const InteriorFrame& interior) {
  if (interior.liftableRevision != revealedFor_) buildRevealed(world, art, interior);
}

void LiftMask::drawRevealed(VkCommandBuffer cmd) const {
  const VkDeviceSize offset = 0;
  vkCmdBindVertexBuffers(cmd, 0, 1, &vertices_, &offset);
  vkCmdBindIndexBuffer(cmd, indices_, 0, VK_INDEX_TYPE_UINT32);
  vkCmdDrawIndexed(cmd, count_, 1, 0, 0, 0);
}

void LiftMask::recordUpload(VkCommandBuffer cmd, const InteriorFrame& interior) {
  if (!mask_) return;
  const bool have = interior.mask && interior.mask->size() == kMaskBytes;
  const uint64_t revision = have ? interior.maskRevision : 0;
  if (revision == uploaded_) return;
  constexpr VkPipelineStageFlags kReaders = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = mask_;
  b.size = VK_WHOLE_SIZE;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, kReaders, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  if (have) {
    const uint8_t* bytes = interior.mask->data();
    for (VkDeviceSize at = 0; at < kMaskBytes; at += 65536) {
      vkCmdUpdateBuffer(cmd, mask_, at, std::min<VkDeviceSize>(65536, kMaskBytes - at), bytes + at);
    }
  } else {
    vkCmdFillBuffer(cmd, mask_, 0, VK_WHOLE_SIZE, 0);
  }
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kReaders, 0, 0, nullptr, 1, &b, 0, nullptr);
  uploaded_ = revision;
}

void LiftMask::buildRevealed(const World* world, const TerrainArt* art, const InteriorFrame& interior) {
  HITCH_SCOPE("terrain: revealed faces");
  revealedFor_ = interior.liftableRevision;
  // The old mesh may be in a frame in flight: freed a few frames on (no wait).
  for (auto [buffer, memory] : {std::pair{&vertices_, &vertexMemory_},
                                std::pair{&indices_, &indexMemory_}}) {
    retireBuffer(*gpu_, *buffer, *memory);
    *buffer = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
  }
  count_ = 0;
  if (!world || !interior.liftable || interior.liftable->empty()) return;
  // Each block beside a cell that can lift, its boxes' faces on the plane
  // they share with it, where that block buries them: what shows when it
  // lifts. The block's own texture; corners open (no AO); it shrinks with its
  // own block if that lifts too (a side wall, a pillar).
  const std::vector<std::array<int, 3>>& lifts = *interior.liftable;  // sorted, each once
  std::unordered_map<int64_t, std::vector<Box36>> opaque;
  opaque.reserve(lifts.size() * 8);
  const BoxesAt boxesAt = [&](int x, int y, int z) -> const std::vector<Box36>& {
    const int64_t key = (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
                        static_cast<int64_t>(y + (1 << 20));
    auto [it, fresh] = opaque.try_emplace(key);
    if (fresh) it->second = opaqueBoxes(world->block(x, y, z));
    return it->second;
  };
  TerrainMesh mesh;
  std::vector<uint32_t> kept;
  for (const auto& b : lifts) {
    for (int f = 0; f < 6; ++f) {
      const int ax = b[0] + kFaceSteps[f][0], ay = b[1] + kFaceSteps[f][1], az = b[2] + kFaceSteps[f][2];
      const Block* block = world->block(ax, ay, az);
      if (!block) continue;
      const int d = f ^ 1;  // the face of the block beside, toward the lifting cell
      const int axis = d / 2;
      const bool plus = (d & 1) == 0;
      const int t1 = axis == 0 ? 1 : 0, t2 = axis == 2 ? 1 : 2;
      for (const Part& part : block->view()) {
        if (art && art->lookOf(part.material) == Look::Translucent) continue;
        for (const Box36& box : drawnBoxes(part)) {
          if (box[2 * axis + (plus ? 1 : 0)] != (plus ? 36 : 0)) continue;  // not on the shared plane
          if (exposedFaceMask(ax, ay, az, box, isSlope(part), boxesAt) & (1 << d)) continue;  // already drawn
          const uint32_t layer = art ? art->layerFor(part.material, d) : 0;
          const auto snorm = [](int v) { return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v * 127))); };
          int n[3] = {0, 0, 0};
          n[axis] = plus ? 1 : -1;
          const uint32_t packed = snorm(n[0]) | (snorm(n[1]) << 8) | (snorm(n[2]) << 16) |
                                  (!art || art->lookOf(part.material) == Look::Cutout ? kRevealedCut : 0u);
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
            v.look = packLook(layer, d) | kRevealedFlag |
                     (isSlope(part) ? 0u : packRect(box[2 * t1], box[2 * t1 + 1], box[2 * t2], box[2 * t2 + 1]));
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
  if (!makeBuffer(gpu_->allocator, mesh.vertices.size() * sizeof(TerrainVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                  mesh.vertices.data(), &vertices_, &vertexMemory_) ||
      !makeBuffer(gpu_->allocator, kept.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, kept.data(),
                  &indices_, &indexMemory_)) {
    log::error("interiors: can't allocate the revealed faces");
    return;
  }
  count_ = static_cast<uint32_t>(kept.size());
}

}  // namespace bxbe
