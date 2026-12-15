#include "engine/render/room_meter.h"

#include <algorithm>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/hitch.h"
#include "engine/log.h"
#include "engine/render/light_volume.h"
#include "engine/render/world_frame.h"
#include "engine/render/world_sets.h"

namespace bxbe {

void RoomMeter::destroy() {
  if (buffer_) vmaDestroyBuffer(gpu_->allocator, buffer_, memory_);
  buffer_ = VK_NULL_HANDLE, memory_ = VK_NULL_HANDLE;
}

bool RoomMeter::create(Gpu& gpu, WorldSets& sets) {
  gpu_ = &gpu;
  sets_ = &sets;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = 8 * sizeof(uint32_t);
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &buffer_, &memory_, nullptr) != VK_SUCCESS) {
    log::error("interiors: can't allocate the room meter");
    return false;
  }
  primed_ = true;  // cleared on the first frame
  const VkDescriptorBufferInfo info{buffer_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = sets_->draw;
  w.dstBinding = 8;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  w.pBufferInfo = &info;
  vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
  return true;
}

// The room meter (shaders/boxlight.slang roomMain, roomEase): the mean light
// on the room's surface cells, eased, for the faces lifted blocks hid. Tier
// B has no box light: the room's air lit through the field (fieldroom.slang).
void RoomMeter::record(VkCommandBuffer cmd, const TerrainFrame& frame, const InteriorFrame& interior, bool tierB,
                       const LightVolume& box, uint32_t smokeCubes) {
  if (!buffer_) return;
  const bool field = tierB && fieldPipeline && fieldEasePipeline;
  // Out of a room: cleared, so the next room's mean is taken at once.
  if (!interior.active || (!field && (!box.made() || !pipeline || !easePipeline || !box.cells()))) {
    if (primed_) {
      vkCmdFillBuffer(cmd, buffer_, 0, VK_WHOLE_SIZE, 0);
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
      primed_ = false;
    }
    return;
  }
  if (field) {
    recordField(cmd, frame, interior);
    return;
  }
  WalkPush push = box.walkPush(frame.sunDir, smokeCubes);
  for (int a = 0; a < 3; ++a) push.room0[a] = static_cast<float>(interior.origin[a]);
  push.room0[3] = static_cast<float>(interior.floorY);
  push.room1[0] = static_cast<float>(interior.roofY);
  push.room1[1] = static_cast<float>(frame.ambient);
  push.room1[2] = static_cast<float>(frame.sun);
  push.room1[3] = static_cast<float>(frame.skyFloor);
  push.glass[2] = frame.boxLight ? 0 : 1;  // the lights not walked (Tier B): each sampled cell takes them itself
  const VkDescriptorSet walkSets[2] = {sets_->bound(sets_->walk), sets_->bound(sets_->smoke)};
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  // Last frame's reads (the fragments) are done, and this frame's walks are in.
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sets_->walkLayout, 0, 2, walkSets, 0, nullptr);
  vkCmdPushConstants(cmd, sets_->walkLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  const uint32_t samples = (box.cells() + 6) / 7;
  vkCmdDispatch(cmd, (samples + kWalkGroup - 1) / kWalkGroup, 1, 1);
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                       nullptr, 0, nullptr);
  push.room0[0] = static_cast<float>(interior.dt);
  vkCmdPushConstants(cmd, sets_->walkLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, easePipeline);
  vkCmdDispatch(cmd, 1, 1, 1);
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &mb, 0,
                       nullptr, 0, nullptr);
  primed_ = true;
}

// Tier B's room meter: a thread a block of the room's air (an inside column
// of the lift mask, a level from the floor to under the roof), then the ease.
void RoomMeter::recordField(VkCommandBuffer cmd, const TerrainFrame& frame, const InteriorFrame& interior) {
  const int levels = std::clamp(interior.roofY - interior.floorY, 0, kLevels);
  WorldPush push{};
  for (int a = 0; a < 3; ++a) push.rows[0][a] = static_cast<float>(interior.origin[a]);
  push.rows[0][3] = static_cast<float>(interior.floorY);
  push.rows[1][0] = static_cast<float>(interior.floorY + levels);
  push.rows[1][1] = static_cast<float>(frame.ambient);
  push.rows[1][2] = static_cast<float>(frame.sun);
  push.rows[1][3] = static_cast<float>(frame.skyFloor);
  push.rows[2][0] = static_cast<float>(frameCount_++ & 0xFFFFFu);  // the samples' jitter
  push.rows[2][1] = static_cast<float>(interior.dt);
  push.sun[0] = static_cast<float>(frame.sunDir.x);
  push.sun[1] = static_cast<float>(frame.sunDir.y);
  push.sun[2] = static_cast<float>(frame.sunDir.z);
  push.sun[3] = static_cast<float>(frame.sun);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  // Last frame's reads (the fragments) done, and this frame's lift mask and field in.
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  const VkDescriptorSet sets[2] = {sets_->bound(sets_->draw), sets_->bound(sets_->smoke)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sets_->computeLayout, 0, 2, sets, 0, nullptr);
  vkCmdPushConstants(cmd, sets_->computeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  if (levels > 0) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fieldPipeline);
    vkCmdDispatch(cmd, 64 * 64 / 64 / 8, static_cast<uint32_t>(levels), 1);  // a thread a run of 8 columns (fieldroom.slang kRoomShare)
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fieldEasePipeline);
  vkCmdDispatch(cmd, 1, 1, 1);
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &mb, 0,
                       nullptr, 0, nullptr);
  primed_ = true;
}

}  // namespace bxbe
