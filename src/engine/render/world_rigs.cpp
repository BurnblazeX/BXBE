// --- The rigs: posed characters, up to the GPU ---
//
// render/rigs.h has the why. The skins are one image, a layer a rig (the
// widest and tallest of them; each in its layer's top left), remade when the
// rigs change; the faces go up every frame with vkCmdUpdateBuffer, ordered
// with the frames that read them.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/log.h"
#include "engine/render/world_rigs.h"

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

bool WorldRigs::create(Gpu& gpu, VkDescriptorSet drawSet, VkDescriptorSet kernelSet) {
  gpu_ = &gpu;
  drawSet_ = drawSet;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = kFaceBytes + kLightBytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateBuffer(gpu.allocator, &bi, &ai, &faces_, &facesMemory_, nullptr) != VK_SUCCESS) return false;
  bi.size = kFaceBytes;
  if (vmaCreateBuffer(gpu.allocator, &bi, &ai, &last_, &lastMemory_, nullptr) != VK_SUCCESS) return false;
  const VkDescriptorBufferInfo info{faces_, 0, VK_WHOLE_SIZE};
  writeBinding(gpu, drawSet_, 30, &info, nullptr);
  faceCount_ = 0;
  uploaded_ = UINT64_MAX;
  const uint8_t clear[4] = {0, 0, 0, 0};
  if (!skins_.create(gpu, 1, 1, 1, kSkinFormat, clear)) return false;
  const VkDescriptorImageInfo image{VK_NULL_HANDLE, skins_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  writeBinding(gpu, drawSet_, 31, nullptr, &image);
  writeKernelSet(kernelSet);
  return true;
}

// The texel cache's kernels' set (texelgi.slang: reflections and GI's rays that
// hit a rig read its texel): the faces and their light (35), the skins (36).
void WorldRigs::writeKernelSet(VkDescriptorSet kernelSet) {
  kernelSet_ = kernelSet;
  if (!kernelSet_ || !faces_ || !skins_.view()) return;
  const VkDescriptorBufferInfo info{faces_, 0, VK_WHOLE_SIZE};
  writeBinding(*gpu_, kernelSet_, 35, &info, nullptr);
  const VkDescriptorImageInfo image{VK_NULL_HANDLE, skins_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  writeBinding(*gpu_, kernelSet_, 36, nullptr, &image);
}

void WorldRigs::destroy() {
  skins_.destroy();
  for (VkPipeline* p : {&pipeline, &lightPipeline}) {
    if (*p) vkDestroyPipeline(gpu_->device, *p, nullptr);
    *p = VK_NULL_HANDLE;
  }
  if (faces_) vmaDestroyBuffer(gpu_->allocator, faces_, facesMemory_);
  if (last_) vmaDestroyBuffer(gpu_->allocator, last_, lastMemory_);
  faces_ = last_ = VK_NULL_HANDLE;
  faceCount_ = 0;
}

void WorldRigs::update() {
  if (!gpu_ || generation_ == uploaded_) return;
  vkDeviceWaitIdle(gpu_->device);
  uploaded_ = generation_;
  uploadSkins();
}

void WorldRigs::uploadSkins() {
  uint32_t w = 1, h = 1;
  for (const Rig* r : rigs_) {
    w = std::max<uint32_t>(w, static_cast<uint32_t>(std::max(r->width, 0)));
    h = std::max<uint32_t>(h, static_cast<uint32_t>(std::max(r->height, 0)));
  }
  const uint32_t layers = std::max<uint32_t>(1, static_cast<uint32_t>(rigs_.size()));
  std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 4 * layers, 0);
  for (size_t l = 0; l < rigs_.size(); ++l) {
    const Rig& r = *rigs_[l];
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
  writeKernelSet(kernelSet_);
}

void WorldRigs::recordFaces(VkCommandBuffer cmd, std::span<const RigDraw> draws, bool lit) {
  std::vector<float> faces;
  cubeFaces_.assign(draws.size(), {});
  for (size_t i = 0; i < draws.size(); ++i) {
    const RigDraw& d = draws[i];
    const auto it = std::find(rigs_.begin(), rigs_.end(), d.rig);
    if (!d.rig || it == rigs_.end()) continue;
    appendRigFaces(*d.rig, d.pose, d.place, static_cast<int>(it - rigs_.begin()), faces, &cubeFaces_[i], d.frame, d.feet);
  }
  const uint32_t before = faceCount_;
  faceCount_ = static_cast<uint32_t>(faces.size() / kRigFaceFloats);
  same_ = keepLast_ && before == faceCount_;
  if (!faceCount_) return;
  // Tier B: where each face's texels' light goes (f5.w), and that it's there (f4.w), while they fit.
  lit_ = lit && lightPipeline;
  uint32_t texels = 0;
  faceTexelsMost_ = 0;
  for (uint32_t f = 0; lit_ && f < faceCount_; ++f) {
    float* q = &faces[f * kRigFaceFloats];
    if (q[19] > 1.5f) continue;  // a light's: unlit
    const uint32_t sx = static_cast<uint32_t>(std::max({std::abs(q[12]), std::abs(q[13]), 1.0f}));
    const uint32_t sy = static_cast<uint32_t>(std::max({std::abs(q[14]), std::abs(q[15]), 1.0f}));
    if (texels + sx * sy > kMaxRigTexels) break;
    q[19] = 1.0f;
    q[23] = static_cast<float>(texels);
    texels += sx * sy;
    faceTexelsMost_ = std::max(faceTexelsMost_, sx * sy);
  }
  GPU_ZONE("rig faces");
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = faces_;
  b.size = VK_WHOLE_SIZE;
  b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  constexpr VkPipelineStageFlags kReads = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  vkCmdPipelineBarrier(cmd, kReads, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  const size_t bytes = faces.size() * sizeof(float);
  if (same_) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, kReads | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    const VkBufferCopy copy{0, 0, bytes};
    vkCmdCopyBuffer(cmd, faces_, last_, 1, &copy);
    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | kReads, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }
  for (size_t at = 0; at < bytes; at += kUpdateMost) {
    vkCmdUpdateBuffer(cmd, faces_, at, std::min(kUpdateMost, bytes - at), reinterpret_cast<const uint8_t*>(faces.data()) + at);
  }
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kReads | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1,
                       &b, 0, nullptr);
}

// Tier B: the rigs' texels lit (rig.slang lightMain, a group a face's 64 texels), with the draw's push,
// after last frame's fragments read them and before this frame's do.
void WorldRigs::recordLight(VkCommandBuffer cmd, VkPipelineLayout layout, const VkDescriptorSet sets[2], const void* push,
                            uint32_t pushSize, bool aside) {
  if (!faceCount_ || !lit_ || !lightPipeline) return;
  GPU_ZONE("rig light");
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = faces_;
  b.offset = kFaceBytes;
  b.size = kLightBytes;
  b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  // After the fragments and the kernels (reflections, GI's rays) that read them.
  // (On the compute queue, aside, the job starts after its frame's.)
  if (!aside)
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 2, sets, 0, nullptr);
  vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize, push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lightPipeline);
  // A group a face's 64 texels (y), not a group a face looping over them: a group a face kept
  // ~100 groups busy for a whole frame's worth of serial texels (2-3.6 ms for Bob at 1440p).
  vkCmdDispatch(cmd, faceCount_, std::max((faceTexelsMost_ + 63) / 64, 1u), 1);
}

void WorldRigs::appendShadows(std::span<const RigDraw> draws, std::vector<float>& cards) {
  // The rigs' boxes (shaders/rigshadow.slang): [0].z rigs from float4 [0].w,
  // two float4 each (sphere; first box's float4, boxes), then the boxes.
  if (albedoOf_ != generation_ || albedo_.size() != rigs_.size()) {
    albedo_.clear();
    for (const Rig* r : rigs_) albedo_.push_back(r ? rigCubeAlbedo(*r) : std::vector<float>{});
    albedoOf_ = generation_;
  }
  {
    std::vector<float> boxes;
    std::vector<std::array<float, 8>> rigs;
    for (size_t ri = 0; ri < draws.size(); ++ri) {
      const RigDraw& d = draws[ri];
      const auto it = std::find(rigs_.begin(), rigs_.end(), d.rig);
      if (!d.rig || it == rigs_.end() || rigs.size() >= kMaxShadowRigs) continue;
      const size_t had = boxes.size() / kRigBoxFloats;
      Vec3 centre;
      double radius = 0;
      const size_t n = appendRigBoxes(*d.rig, d.pose, d.place, albedo_[it - rigs_.begin()],
                                      ri < cubeFaces_.size() ? cubeFaces_[ri] : std::vector<RigCubeFaces>{},
                                      kMaxRigBoxes - had, boxes, centre, radius);
      if (!n) continue;
      rigs.push_back({static_cast<float>(centre.x), static_cast<float>(centre.y), static_cast<float>(centre.z),
                      static_cast<float>(radius), static_cast<float>(had), static_cast<float>(n), 0.0f, 0.0f});
    }
    const size_t rigAt = cards.size() / 4, boxAt = rigAt + 2 * rigs.size();
    cards[2] = static_cast<float>(rigs.size());
    cards[3] = static_cast<float>(rigAt);
    for (auto& r : rigs) {
      r[4] = static_cast<float>(boxAt + 5 * static_cast<size_t>(r[4]));  // the first box's float4
      cards.insert(cards.end(), r.begin(), r.end());
    }
    cards.insert(cards.end(), boxes.begin(), boxes.end());
  }
}

}  // namespace bxbe
