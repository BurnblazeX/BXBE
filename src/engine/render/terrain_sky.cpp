// --- TerrainPass: the sky (plan §3.5, render/skylight.h, shaders/skycommon.slang) ---
// Its parameters each frame (binding 19), its view when a build lands (20),
// and its draw: a full-screen triangle where the depth is still far.
#include <cstring>

#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/render/terrain.h"

namespace bxbe {

namespace {

constexpr VkFormat kSkyViewFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkDeviceSize kSkyViewBytes = VkDeviceSize{Atmosphere::kViewW} * Atmosphere::kViewH * 8;

// shaders/skycommon.slang's SkyParams (std140: float4s).
struct SkyParams {
  float tint[4];
  float sh[9][4];
  float camera[4];
  float extinction[4];
  float rayleigh[4];
  float mie[4];
  float light[4];
  float ms[4];
  float lightDir[4];
  float sunDisc[4];
  float sunDir[4];
  float moonDisc[4];
  float moonDir[4];
  float night[4];
  float ground[4];
  float inverse[4][4];
};
static_assert(sizeof(SkyParams) == 27 * 16);

void put(float* to, const Vec3& v, double w = 0) {
  to[0] = static_cast<float>(v.x);
  to[1] = static_cast<float>(v.y);
  to[2] = static_cast<float>(v.z);
  to[3] = static_cast<float>(w);
}

}  // namespace

bool TerrainPass::createSky() {
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = sizeof(SkyParams);
  bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &skyParams_, &skyParamsMemory_, nullptr) != VK_SUCCESS) return false;

  bi.size = kSkyViewBytes * kSkyStagingSlots;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo si{};
  si.usage = VMA_MEMORY_USAGE_AUTO;
  si.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  if (vmaCreateBuffer(gpu_->allocator, &bi, &si, &skyStaging_, &skyStagingMemory_, &info) != VK_SUCCESS) return false;
  skyStagingMapped_ = info.pMappedData;

  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = kSkyViewFormat;
  ci.extent = {static_cast<uint32_t>(Atmosphere::kViewW), static_cast<uint32_t>(Atmosphere::kViewH), 1};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  if (vmaCreateImage(gpu_->allocator, &ci, &ai, &skyView_, &skyViewMemory_, nullptr) != VK_SUCCESS) {
    log::error("sky: can't allocate its view");
    return false;
  }
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = skyView_;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = kSkyViewFormat;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(gpu_->device, &vi, nullptr, &skyViewView_) != VK_SUCCESS) return false;
  skyViewReady_ = false;
  skyViewGeneration_ = UINT64_MAX;

  const VkDescriptorBufferInfo bufferInfo{skyParams_, 0, VK_WHOLE_SIZE};
  const VkDescriptorImageInfo imageInfo{linear_, skyViewView_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  w[0].dstSet = drawSet_;
  w[0].dstBinding = 19;
  w[0].descriptorCount = 1;
  w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  w[0].pBufferInfo = &bufferInfo;
  w[1].dstSet = drawSet_;
  w[1].dstBinding = 20;
  w[1].descriptorCount = 1;
  w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  w[1].pImageInfo = &imageInfo;
  vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  if (sunSet_) {  // the texel cache's blend adds the sky's share (texelsun.slang); its reflections see the view
    w[0].dstSet = w[1].dstSet = sunSet_;
    vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  }
  return true;
}

void TerrainPass::destroySky() {
  if (!gpu_) return;
  if (skyDrawPipeline_) vkDestroyPipeline(gpu_->device, skyDrawPipeline_, nullptr);
  if (skyViewView_) vkDestroyImageView(gpu_->device, skyViewView_, nullptr);
  if (skyView_) vmaDestroyImage(gpu_->allocator, skyView_, skyViewMemory_);
  if (skyStaging_) vmaDestroyBuffer(gpu_->allocator, skyStaging_, skyStagingMemory_);
  if (skyParams_) vmaDestroyBuffer(gpu_->allocator, skyParams_, skyParamsMemory_);
  skyDrawPipeline_ = VK_NULL_HANDLE;
  skyViewView_ = VK_NULL_HANDLE;
  skyView_ = VK_NULL_HANDLE;
  skyStaging_ = skyParams_ = VK_NULL_HANDLE;
  skyStagingMapped_ = nullptr;
  skyViewReady_ = false;
  skyViewGeneration_ = UINT64_MAX;
}

void TerrainPass::recordSkyUploads(VkCommandBuffer cmd) {
  if (!skyParams_) return;
  const SkyFrame& f = frame_.sky;
  SkyParams p{};
  put(p.tint, f.lightTint, f.aerial ? 1 : 0);
  for (int k = 0; k < 9; ++k) put(p.sh[k], f.irradiance[k]);
  put(p.camera, frame_.eye, f.aerialFrom);
  put(p.extinction, f.aerialExtinction, f.aerialG);
  put(p.rayleigh, f.aerialRayleigh);
  put(p.mie, f.aerialMie);
  put(p.light, f.aerialLight);
  put(p.ms, f.aerialMs);
  put(p.lightDir, f.lightDir);
  put(p.sunDisc, f.sunDisc, std::cos(f.discRadius));
  put(p.sunDir, f.sunDir);
  put(p.moonDisc, f.moonDisc);
  put(p.moonDir, f.moonDir);
  put(p.night, f.nightSky, f.skyGain);
  put(p.ground, f.groundLights);
  const Mat4 inv = inverse(frame_.viewProjection);
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) p.inverse[r][c] = inv.m[r][c];
  }
  constexpr VkPipelineStageFlags kReaders =
      VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcAccessMask = VK_ACCESS_UNIFORM_READ_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = skyParams_;
  b.size = VK_WHOLE_SIZE;
  vkCmdPipelineBarrier(cmd, kReaders, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  vkCmdUpdateBuffer(cmd, skyParams_, 0, sizeof p, &p);
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kReaders, 0, 0, nullptr, 1, &b, 0, nullptr);

  // The view, when a build landed (or zeros, before the first).
  const uint64_t generation = f.view ? f.viewGeneration : 0;
  if (skyViewReady_ && generation == skyViewGeneration_) return;
  const VkDeviceSize at = kSkyViewBytes * skyStagingSlot_;
  skyStagingSlot_ = (skyStagingSlot_ + 1) % kSkyStagingSlots;
  uint8_t* to = static_cast<uint8_t*>(skyStagingMapped_) + at;
  if (f.view && f.view->size() * sizeof(uint16_t) == kSkyViewBytes) {
    std::memcpy(to, f.view->data(), kSkyViewBytes);
  } else {
    std::memset(to, 0, kSkyViewBytes);
  }
  vmaFlushAllocation(gpu_->allocator, skyStagingMemory_, at, kSkyViewBytes);
  VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  ib.srcAccessMask = skyViewReady_ ? VK_ACCESS_SHADER_READ_BIT : 0;
  ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  ib.oldLayout = skyViewReady_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
  ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  ib.image = skyView_;
  ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdPipelineBarrier(cmd, skyViewReady_ ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
  VkBufferImageCopy copy{};
  copy.bufferOffset = at;
  copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  copy.imageExtent = {static_cast<uint32_t>(Atmosphere::kViewW), static_cast<uint32_t>(Atmosphere::kViewH), 1};
  vkCmdCopyBufferToImage(cmd, skyStaging_, skyView_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
  ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &ib);
  skyViewReady_ = true;
  skyViewGeneration_ = generation;
}

void TerrainPass::recordSkyDraw(VkCommandBuffer cmd) {
  if (!skyDrawPipeline_ || !skyViewReady_) return;
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, skyDrawPipeline_);
  vkCmdDraw(cmd, 3, 1, 0, 0);
}

}  // namespace bxbe
