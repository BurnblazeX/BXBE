// --- The terrain pass's rigs: posed characters, up to the GPU ---
//
// render/rigs.h has the why. The skins are one image, a layer a rig (the
// widest and tallest of them; each in its layer's top left), remade when the
// rigs change; the faces go up every frame with vkCmdUpdateBuffer, ordered
// with the frames that read them.
#include <algorithm>
#include <cmath>
#include <vector>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/log.h"
#include "engine/render/terrain.h"

namespace bxbe {
namespace {

constexpr VkFormat kSkinFormat = VK_FORMAT_R8G8B8A8_SRGB;  // the art's (terrain.cpp kArtFormat)
constexpr VkDeviceSize kFaceBytes = kMaxRigFaces * kRigFaceFloats * sizeof(float);
constexpr VkDeviceSize kLightBytes = kMaxRigTexels * 4 * sizeof(float);  // rig.slang kRigLightAt on
constexpr size_t kUpdateMost = 65536;  // vkCmdUpdateBuffer's limit

void writeBinding(Gpu& gpu, VkDescriptorSet set, uint32_t binding, const VkDescriptorBufferInfo* buffer,
                  const VkDescriptorImageInfo* image) {
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = set;
  w.dstBinding = binding;
  w.descriptorCount = 1;
  w.descriptorType = buffer ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  w.pBufferInfo = buffer;
  w.pImageInfo = image;
  vkUpdateDescriptorSets(gpu.device, 1, &w, 0, nullptr);
}

}  // namespace

bool TerrainPass::createRigs(Gpu& gpu) {
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = kFaceBytes + kLightBytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateBuffer(gpu.allocator, &bi, &ai, &rigFaces_, &rigFacesMemory_, nullptr) != VK_SUCCESS) return false;
  const VkDescriptorBufferInfo info{rigFaces_, 0, VK_WHOLE_SIZE};
  writeBinding(gpu, drawSet_, 30, &info, nullptr);
  rigFaceCount_ = 0;
  uploadedRigs_ = UINT64_MAX;
  const uint8_t clear[4] = {0, 0, 0, 0};
  if (!skins_.create(gpu, 1, 1, 1, kSkinFormat, clear)) return false;
  const VkDescriptorImageInfo image{VK_NULL_HANDLE, skins_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  writeBinding(gpu, drawSet_, 31, nullptr, &image);
  writeRigKernelSet();
  return true;
}

// The texel cache's kernels' set (texelgi.slang: reflections and GI's rays that
// hit a rig read its texel): the faces and their light (35), the skins (36).
void TerrainPass::writeRigKernelSet() {
  if (!sunSet_ || !rigFaces_ || !skins_.view()) return;
  const VkDescriptorBufferInfo info{rigFaces_, 0, VK_WHOLE_SIZE};
  writeBinding(*gpu_, sunSet_, 35, &info, nullptr);
  const VkDescriptorImageInfo image{VK_NULL_HANDLE, skins_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  writeBinding(*gpu_, sunSet_, 36, nullptr, &image);
}

void TerrainPass::destroyRigs() {
  skins_.destroy();
  if (rigFaces_) vmaDestroyBuffer(gpu_->allocator, rigFaces_, rigFacesMemory_);
  rigFaces_ = VK_NULL_HANDLE;
  rigFaceCount_ = 0;
}

void TerrainPass::uploadRigSkins() {
  uint32_t w = 1, h = 1;
  for (const Rig* r : rigSkins_) {
    w = std::max<uint32_t>(w, static_cast<uint32_t>(std::max(r->width, 0)));
    h = std::max<uint32_t>(h, static_cast<uint32_t>(std::max(r->height, 0)));
  }
  const uint32_t layers = std::max<uint32_t>(1, static_cast<uint32_t>(rigSkins_.size()));
  std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 4 * layers, 0);
  for (size_t l = 0; l < rigSkins_.size(); ++l) {
    const Rig& r = *rigSkins_[l];
    if (r.rgba.size() < static_cast<size_t>(r.width) * r.height * 4) continue;
    for (int y = 0; y < r.height; ++y) {
      std::copy_n(&r.rgba[static_cast<size_t>(y) * r.width * 4], static_cast<size_t>(r.width) * 4,
                  &pixels[((l * h + y) * w) * 4]);
    }
  }
  if (!skins_.create(*gpu_, w, h, layers, kSkinFormat, pixels.data())) {
    log::error("rigs: the skins' image didn't make");
    return;
  }
  const VkDescriptorImageInfo image{VK_NULL_HANDLE, skins_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  writeBinding(*gpu_, drawSet_, 31, nullptr, &image);
  writeRigKernelSet();
}

void TerrainPass::recordRigFaces(VkCommandBuffer cmd) {
  std::vector<float> faces;
  rigCubeFaces_.assign(frame_.rigs.size(), {});
  for (size_t i = 0; i < frame_.rigs.size(); ++i) {
    const RigDraw& d = frame_.rigs[i];
    const auto it = std::find(rigSkins_.begin(), rigSkins_.end(), d.rig);
    if (!d.rig || it == rigSkins_.end()) continue;
    appendRigFaces(*d.rig, d.pose, d.place, static_cast<int>(it - rigSkins_.begin()), faces, &rigCubeFaces_[i], d.frame, d.feet);
  }
  rigFaceCount_ = static_cast<uint32_t>(faces.size() / kRigFaceFloats);
  if (!rigFaceCount_) return;
  // Tier B: where each face's texels' light goes (f5.w), and that it's there (f4.w), while they fit.
  rigLit_ = fieldSun_ && rigLightPipeline_;
  uint32_t texels = 0;
  rigFaceTexelsMost_ = 0;
  for (uint32_t f = 0; rigLit_ && f < rigFaceCount_; ++f) {
    float* q = &faces[f * kRigFaceFloats];
    if (q[19] > 1.5f) continue;  // a light's: unlit
    const uint32_t sx = static_cast<uint32_t>(std::max({std::abs(q[12]), std::abs(q[13]), 1.0f}));
    const uint32_t sy = static_cast<uint32_t>(std::max({std::abs(q[14]), std::abs(q[15]), 1.0f}));
    if (texels + sx * sy > kMaxRigTexels) break;
    q[19] = 1.0f;
    q[23] = static_cast<float>(texels);
    texels += sx * sy;
    rigFaceTexelsMost_ = std::max(rigFaceTexelsMost_, sx * sy);
  }
  GPU_ZONE("rig faces");
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = rigFaces_;
  b.size = VK_WHOLE_SIZE;
  b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  constexpr VkPipelineStageFlags kReads = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  vkCmdPipelineBarrier(cmd, kReads, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  const size_t bytes = faces.size() * sizeof(float);
  for (size_t at = 0; at < bytes; at += kUpdateMost) {
    vkCmdUpdateBuffer(cmd, rigFaces_, at, std::min(kUpdateMost, bytes - at), reinterpret_cast<const uint8_t*>(faces.data()) + at);
  }
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kReads | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1,
                       &b, 0, nullptr);
}

// Tier B: the rigs' texels lit (rig.slang lightMain, a group a face's 64 texels), with the draw's push,
// after last frame's fragments read them and before this frame's do.
void TerrainPass::recordRigLight(VkCommandBuffer cmd, const void* push, uint32_t pushSize) {
  if (!rigFaceCount_ || !rigLit_ || !rigLightPipeline_) return;
  GPU_ZONE("rig light");
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = rigFaces_;
  b.offset = kFaceBytes;
  b.size = kLightBytes;
  b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  // After the fragments and the kernels (reflections, GI's rays) that read them.
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  const VkDescriptorSet sets[2] = {bound(drawSet_), bound(smokeSet_)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, leafLightLayout_, 0, 2, sets, 0, nullptr);
  vkCmdPushConstants(cmd, leafLightLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize, push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rigLightPipeline_);
  // A group a face's 64 texels (y), not a group a face looping over them: a group a face kept
  // ~100 groups busy for a whole frame's worth of serial texels (2-3.6 ms for Bob at 1440p).
  vkCmdDispatch(cmd, rigFaceCount_, std::max((rigFaceTexelsMost_ + 63) / 64, 1u), 1);
}

void TerrainPass::finishRigLight(VkCommandBuffer cmd) {
  if (!rigFaceCount_ || !rigLit_ || !rigLightPipeline_) return;
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = rigFaces_;
  b.offset = kFaceBytes;
  b.size = kLightBytes;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
}

}  // namespace bxbe
