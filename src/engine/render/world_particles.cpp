// --- Particles on the GPU (world_particles.h has the why; shaders/particles.slang the work) ---
#include "engine/render/world_particles.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/log.h"
#include "engine/render/textures.h"
#include "engine/render/world_frame.h"
#include "engine/sim/rng.h"
#include "engine/world/block.h"
#include "engine/world/particles.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

// shaders/particles.slang's Frame (std140: float4s and uint4s).
struct FrameBlock {
  float right[4], up[4], forward[4], eye[4], wind[4], gridMin[4];
  uint32_t gridDims[4], counts[4], view[4];
};
static_assert(sizeof(FrameBlock) == 144);

constexpr uint32_t kWords = 12;            // a particle's
constexpr uint32_t kEventWords = 8;
constexpr uint32_t kKindRows = 7;          // float4s a kind
constexpr uint32_t kCounterWords = 64;     // particles.slang kDead.. and the indirect arguments
constexpr uint32_t kSimArgs = 8, kDrawArgs = 12, kEmitArgs = 16;
constexpr uint32_t kStepEmitArgs = 0, kStepSimArgs = 1, kStepDrawArgs = 2, kStepInit = 3;
constexpr int kCurlSide = 32;
constexpr VkPipelineStageFlags kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags kDraw =
    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;

uint32_t eventRoom(uint32_t pool) { return std::max(64u, pool / 4); }

double linear(double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }

using Upload = WorldParticles::Upload;

bool makeImage(Gpu& gpu, GpuImage& out, Upload& up, VkImageType type, VkFormat format, uint32_t w, uint32_t h, uint32_t d,
               uint32_t layers, const uint8_t* data, size_t bytes) {
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = type;
  ci.format = format;
  ci.extent = {w, h, d};
  ci.mipLevels = 1;
  ci.arrayLayers = layers;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateImage(gpu.allocator, &ci, &ai, &out.image, &out.memory, nullptr) != VK_SUCCESS) return false;
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = out.image;
  vi.viewType = type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
  vi.format = format;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
  if (vkCreateImageView(gpu.device, &vi, nullptr, &out.view) != VK_SUCCESS) return false;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = bytes;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo si{};
  si.usage = VMA_MEMORY_USAGE_AUTO;
  si.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  if (vmaCreateBuffer(gpu.allocator, &bi, &si, &up.staging, &up.memory, &info) != VK_SUCCESS) return false;
  std::memcpy(info.pMappedData, data, bytes);
  vmaFlushAllocation(gpu.allocator, up.memory, 0, VK_WHOLE_SIZE);
  return true;
}

void recordImageUpload(Gpu& gpu, VkCommandBuffer cmd, const GpuImage& image, Upload& up, uint32_t w, uint32_t h, uint32_t d,
                       uint32_t layers) {
  if (!up.staging) return;
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = image.image;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
  VkBufferImageCopy copy{};
  copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
  copy.imageExtent = {w, h, d};
  vkCmdCopyBufferToImage(cmd, up.staging, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
  b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
  retireBuffer(gpu, up.staging, up.memory);
  up = {};
}

}  // namespace

bool WorldParticles::makeBuffer(Buffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage, bool host) {
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = std::max<VkDeviceSize>(bytes, 16);
  bi.usage = usage;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO;
  if (host) ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  else ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  VmaAllocationInfo info{};
  if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &b.buffer, &b.memory, &info) != VK_SUCCESS) {
    log::error("particles: can't allocate a buffer of {} bytes", bi.size);
    b = {};
    return false;
  }
  b.mapped = host ? info.pMappedData : nullptr;
  b.bytes = bi.size;
  return true;
}

void WorldParticles::retire(Buffer& b) {
  retireBuffer(*gpu_, b.buffer, b.memory);
  b = {};
}

void WorldParticles::write(uint32_t binding, const Buffer& b, VkDescriptorType type) {
  const VkDescriptorBufferInfo info{b.buffer, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = set_, w.dstBinding = binding, w.descriptorCount = 1, w.descriptorType = type, w.pBufferInfo = &info;
  vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
}

void WorldParticles::writeImage(uint32_t binding, VkImageView view, VkSampler sampler) {
  const VkDescriptorImageInfo info{sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = set_, w.dstBinding = binding, w.descriptorCount = 1;
  w.descriptorType = sampler ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  w.pImageInfo = &info;
  vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
}

bool WorldParticles::create(Gpu& gpu, WorldSets& sets, VkDescriptorSetLayout drawLayout, VkDescriptorSetLayout smokeLayout) {
  gpu_ = &gpu;
  sets_ = &sets;
  VkDevice dev = gpu.device;
  constexpr VkShaderStageFlags kAll = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
  VkDescriptorSetLayoutBinding bindings[14] = {};
  for (uint32_t i = 0; i < 14; ++i) {
    bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kAll, nullptr};
  }
  bindings[8].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  bindings[9].descriptorType = bindings[10].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  bindings[11].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  sl.bindingCount = 14;
  sl.pBindings = bindings;
  if (vkCreateDescriptorSetLayout(dev, &sl, nullptr, &setLayout_) != VK_SUCCESS) return false;
  constexpr uint32_t kAllCopies = 1 + DescriptorCopies::kCopies;
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kAllCopies}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = kAllCopies;
  dp.poolSizeCount = 4;
  dp.pPoolSizes = sizes;
  if (vkCreateDescriptorPool(dev, &dp, nullptr, &descriptorPool_) != VK_SUCCESS) return false;
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = descriptorPool_;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &setLayout_;
  if (vkAllocateDescriptorSets(dev, &da, &set_) != VK_SUCCESS) return false;
  if (!sets.copies.add(dev, descriptorPool_, setLayout_, set_, bindings, 14)) return false;
  // The draws' layout: sets 0 and 1 as the terrain's and the same push range, so binding set 2 keeps them.
  const VkDescriptorSetLayout layouts[3] = {drawLayout, smokeLayout, setLayout_};
  VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(WorldPush)};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 3;
  pl.pSetLayouts = layouts;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &push;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &drawLayout_) != VK_SUCCESS) return false;
  push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &computeLayout_) != VK_SUCCESS) return false;
  // The curl noise: three potentials, random, fixed (the same swirl every run).
  {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    if (vkCreateSampler(dev, &si, nullptr, &curlSampler_) != VK_SUCCESS) return false;
    std::vector<uint8_t> noise(static_cast<size_t>(kCurlSide) * kCurlSide * kCurlSide * 4);
    Rng rng = Rng::seeded(0xC0C1);
    for (uint8_t& b : noise) b = static_cast<uint8_t>(rng.below(256));
    if (!makeImage(gpu, curl_, curlUp_, VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, kCurlSide, kCurlSide, kCurlSide, 1,
                   noise.data(), noise.size())) {
      return false;
    }
    writeImage(11, curl_.view, curlSampler_);
  }
  // The frame's block, the counters, the emits, the kinds, the materials, the layers' props, the grid.
  constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (!makeBuffer(frame_, sizeof(FrameBlock), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false) ||
      !makeBuffer(counters_, kCounterWords * 4,
                  kStorage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false) ||
      !makeBuffer(emits_, ParticleSystem::kMaxEmits * sizeof(ParticleEmit), kStorage, false) ||
      !makeBuffer(kinds_, sizeof(float) * 4 * kKindRows * kMaxParticleKinds, kStorage, false) ||
      !makeBuffer(materials_, 8 * 256, kStorage, true) || !makeBuffer(layerProps_, 4 * 256, kStorage, true) ||
      !makeBuffer(grid_, 16, kStorage, true)) {
    return false;
  }
  for (Buffer& r : readback_) {
    if (!makeBuffer(r, kCounterWords * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true)) return false;
    std::memset(r.mapped, 0, kCounterWords * 4);
  }
  std::memset(materials_.mapped, 0, materials_.bytes);
  std::memset(layerProps_.mapped, 0, layerProps_.bytes);
  std::memset(grid_.mapped, 0, grid_.bytes);
  write(8, frame_, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
  write(3, counters_);
  write(4, emits_);
  write(6, kinds_);
  write(7, materials_);
  write(13, layerProps_);
  write(12, grid_);
  // Until there's art: one white texel.
  ParticleArt none;
  none.rgba.assign(static_cast<size_t>(ParticleArt::kSide) * ParticleArt::kSide * 4, 0);
  none.emissive = none.rgba;
  for (int i = 0; i < 4; ++i) none.rgba[i] = 255;
  atlasLayers_ = 1;
  if (!makeImage(gpu, atlas_, atlasUp_, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_SRGB, ParticleArt::kSide, ParticleArt::kSide, 1, 1,
                 none.rgba.data(), none.rgba.size()) ||
      !makeImage(gpu, glow_, glowUp_, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, ParticleArt::kSide, ParticleArt::kSide, 1, 1,
                 none.emissive.data(), none.emissive.size())) {
    return false;
  }
  writeImage(9, atlas_.view, VK_NULL_HANDLE);
  writeImage(10, glow_.view, VK_NULL_HANDLE);
  return true;  // the pool: made by the first update(), at the tier's size
}

bool WorldParticles::makePool(uint32_t size) {
  constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  for (Buffer* b : {&pool_, &dead_, &alive_, &events_}) retire(*b);
  if (!makeBuffer(pool_, VkDeviceSize{size} * kWords * 4, kStorage, false) || !makeBuffer(dead_, VkDeviceSize{size} * 4, kStorage, false) ||
      !makeBuffer(alive_, VkDeviceSize{size} * 8, kStorage, false) ||
      !makeBuffer(events_, VkDeviceSize{eventRoom(size)} * 2 * kEventWords * 4, kStorage, false)) {
    poolSize_ = 0;
    return false;
  }
  write(0, pool_);
  write(1, dead_);
  write(2, alive_);
  write(5, events_);
  poolSize_ = size;
  needsInit_ = true;
  parity_ = 0;
  log::info("particles: a pool of {} ({:.1f} MB)", size,
            static_cast<double>(pool_.bytes + dead_.bytes + alive_.bytes + events_.bytes) / (1024.0 * 1024.0));
  return true;
}

void WorldParticles::destroy() {
  if (!gpu_) return;
  VkDevice dev = gpu_->device;
  for (Buffer* b : {&pool_, &dead_, &alive_, &events_, &counters_, &emits_, &frame_, &kinds_, &materials_, &layerProps_, &grid_}) {
    if (b->buffer) vmaDestroyBuffer(gpu_->allocator, b->buffer, b->memory);
    *b = {};
  }
  for (Buffer& r : readback_) {
    if (r.buffer) vmaDestroyBuffer(gpu_->allocator, r.buffer, r.memory);
    r = {};
  }
  for (Upload* u : {&curlUp_, &atlasUp_, &glowUp_}) {
    if (u->staging) vmaDestroyBuffer(gpu_->allocator, u->staging, u->memory);
    *u = {};
  }
  for (GpuImage* i : {&curl_, &atlas_, &glow_}) {
    if (i->view) vkDestroyImageView(dev, i->view, nullptr);
    if (i->image) vmaDestroyImage(gpu_->allocator, i->image, i->memory);
    *i = {};
  }
  for (VkPipeline* p : {&argsPipeline, &emitPipeline, &simPipeline, &drawPipeline, &materialPipeline}) {
    if (*p) vkDestroyPipeline(dev, *p, nullptr);
    *p = VK_NULL_HANDLE;
  }
  if (curlSampler_) vkDestroySampler(dev, curlSampler_, nullptr);
  if (drawLayout_) vkDestroyPipelineLayout(dev, drawLayout_, nullptr);
  if (computeLayout_) vkDestroyPipelineLayout(dev, computeLayout_, nullptr);
  if (descriptorPool_) vkDestroyDescriptorPool(dev, descriptorPool_, nullptr);
  if (setLayout_) vkDestroyDescriptorSetLayout(dev, setLayout_, nullptr);
  curlSampler_ = VK_NULL_HANDLE, drawLayout_ = computeLayout_ = VK_NULL_HANDLE, descriptorPool_ = VK_NULL_HANDLE;
  setLayout_ = VK_NULL_HANDLE, set_ = VK_NULL_HANDLE;
  poolSize_ = 0;
  gpu_ = nullptr;
}

bool WorldParticles::uploadArt() {
  if (!system_) return false;
  const ParticleArt& art = system_->art();
  if (art.rgba.empty()) return false;
  // The old images go once no frame reads them.
  retireImage(*gpu_, atlas_.image, atlas_.memory, atlas_.view);
  retireImage(*gpu_, glow_.image, glow_.memory, glow_.view);
  atlas_ = glow_ = {};
  for (Upload* u : {&atlasUp_, &glowUp_}) retireBuffer(*gpu_, u->staging, u->memory), *u = {};
  const uint32_t layers = static_cast<uint32_t>(art.layers);
  if (!makeImage(*gpu_, atlas_, atlasUp_, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_SRGB, ParticleArt::kSide, ParticleArt::kSide, 1, layers,
                 art.rgba.data(), art.rgba.size()) ||
      !makeImage(*gpu_, glow_, glowUp_, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, ParticleArt::kSide, ParticleArt::kSide, 1, layers,
                 art.emissive.data(), art.emissive.size())) {
    log::error("particles: can't make the art's {} layers", layers);
    return false;
  }
  atlasLayers_ = layers;
  writeImage(9, atlas_.view, VK_NULL_HANDLE);
  writeImage(10, glow_.view, VK_NULL_HANDLE);
  return true;
}

// The materials (uvec2 each: the props word, the mean top colour | dust << 24) and the art layers' props
// (the material view), rewritten as either changes.
void WorldParticles::uploadMaterials(const TerrainArt* art, uint64_t artGeneration) {
  const uint64_t gen = materialPropsGeneration();
  const size_t count = std::max<size_t>(materialCount(), 1);
  if (gen == materialsGeneration_ && artGeneration == artGeneration_ && materials_.bytes >= count * 8) return;
  materialsGeneration_ = gen;
  artGeneration_ = artGeneration;
  if (materials_.bytes < count * 8) {
    retire(materials_);
    if (!makeBuffer(materials_, std::max<VkDeviceSize>(count * 2 * 8, 2048), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)) return;
    write(7, materials_);
  }
  // A frame in flight may read the words being written: at worst it sees a new material's colour a frame early.
  auto* m = static_cast<uint32_t*>(materials_.mapped);
  for (size_t id = 0; id < count; ++id) {
    const MaterialProps p = materialProps(static_cast<MaterialId>(id));
    m[2 * id] = packMaterialProps(p);
    m[2 * id + 1] = materialTopColour(static_cast<MaterialId>(id)) | static_cast<uint32_t>(p.dustLevel()) << 24;
  }
  vmaFlushAllocation(gpu_->allocator, materials_.memory, 0, VK_WHOLE_SIZE);
  if (art && art->layers > 0) {
    const size_t layers = static_cast<size_t>(art->layers);
    if (layerProps_.bytes < layers * 4) {
      retire(layerProps_);
      if (!makeBuffer(layerProps_, std::max<VkDeviceSize>(layers * 2 * 4, 1024), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)) return;
      write(13, layerProps_);
    }
    auto* l = static_cast<uint32_t*>(layerProps_.mapped);
    std::fill_n(l, layerProps_.bytes / 4, packMaterialProps(materialProps(kNoMaterial)));
    for (size_t id = 0; id < art->materials.size(); ++id) {
      const MaterialArt& a = art->materials[id];
      if (!a.side) continue;
      const uint32_t word = packMaterialProps(materialProps(static_cast<MaterialId>(id)));
      for (const uint16_t layer : {a.side, a.top, a.bottom}) {
        if (layer < layerProps_.bytes / 4) l[layer] = word;
      }
    }
    vmaFlushAllocation(gpu_->allocator, layerProps_.memory, 0, VK_WHOLE_SIZE);
  }
}

// Every Grid cell in the window round the centre tile that a part fills: a bit each.
void WorldParticles::buildGrid(const World& world, const Vec3& centre) {
  const auto t0 = std::chrono::steady_clock::now();
  const int G = kGrid;
  const int cx = static_cast<int>(std::floor(centre.x / kBlockMetres + 0.5));
  const int cy = static_cast<int>(std::floor(centre.y / kBlockMetres + 0.5));
  const int cz = static_cast<int>(std::floor(centre.z / kBlockMetres + 0.5));
  const int x0 = cx - kGridTiles / 2, y0 = cy - kGridTilesUp / 2, z0 = cz - kGridTiles / 2;
  gridDims_ = {kGridTiles * G, kGridTilesUp * G, kGridTiles * G};
  gridCentre_ = {cx, cy, cz};
  // A tile's Grid cells run from its middle less half a block.
  gridMin_ = {x0 * kBlockMetres - kBlockMetres / 2, y0 * kBlockMetres - kBlockMetres / 2, z0 * kBlockMetres - kBlockMetres / 2};
  const size_t cells = static_cast<size_t>(gridDims_[0]) * gridDims_[1] * gridDims_[2];
  std::vector<uint32_t> bits((cells + 31) / 32, 0);
  for (int tz = 0; tz < kGridTiles; ++tz) {
    for (int ty = 0; ty < kGridTilesUp; ++ty) {
      for (int tx = 0; tx < kGridTiles; ++tx) {
        const Block* b = world.block(x0 + tx, y0 + ty, z0 + tz);
        if (!b) continue;
        GridCells solid;
        for (const Part& p : b->view()) solid |= partSolidCells(p);
        if (solid.none()) continue;
        for (int c = 0; c < G * G * G; ++c) {
          if (!solid.test(static_cast<size_t>(c))) continue;
          const auto [gx, gy, gz] = atCell(c);
          const size_t i = static_cast<size_t>(tx * G + gx) +
                           static_cast<size_t>(gridDims_[0]) * (static_cast<size_t>(ty * G + gy) + static_cast<size_t>(gridDims_[1]) * (tz * G + gz));
          bits[i >> 5] |= 1u << (i & 31);
        }
      }
    }
  }
  if (grid_.bytes < bits.size() * 4) {
    retire(grid_);
    if (!makeBuffer(grid_, bits.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)) {
      hasGrid_ = false;
      return;
    }
    write(12, grid_);
  } else {
    // In use by a frame in flight: a new one, the old retired (a rebuild is rare: an edit, a move of kMoveTiles).
    Buffer old = grid_;
    grid_ = {};
    if (!makeBuffer(grid_, bits.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)) {
      grid_ = old;
      return;
    }
    retire(old);
    write(12, grid_);
  }
  std::memcpy(grid_.mapped, bits.data(), bits.size() * 4);
  vmaFlushAllocation(gpu_->allocator, grid_.memory, 0, VK_WHOLE_SIZE);
  hasGrid_ = true;
  gridMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void WorldParticles::update(const World* world, const TerrainArt* art, uint64_t artGeneration, const TerrainFrame& frame,
                            uint32_t tierPool) {
  if (!gpu_) return;
  const uint32_t want = wantedPool_ ? wantedPool_ : tierPool;
  if (want != poolSize_ && want > 0) makePool(want);
  if (system_ && system_->kindsGeneration() != kindsGeneration_) {
    kindsGeneration_ = system_->kindsGeneration();
    uploadArt();
  }
  uploadMaterials(art, artGeneration);
  // The grid round the player (or the camera's focus), rebuilt as the world changes or he leaves its middle.
  if (world) {
    const Vec3 at = frame.focus ? *frame.focus : frame.eye;
    const int tx = static_cast<int>(std::floor(at.x / kBlockMetres + 0.5)), ty = static_cast<int>(std::floor(at.y / kBlockMetres + 0.5)),
              tz = static_cast<int>(std::floor(at.z / kBlockMetres + 0.5));
    const bool moved = std::abs(tx - gridCentre_[0]) > kMoveTiles || std::abs(ty - gridCentre_[1]) > kMoveTiles / 2 ||
                       std::abs(tz - gridCentre_[2]) > kMoveTiles;
    if (!hasGrid_ || moved || world != gridWorld_ || world->blocks().revision() != gridRevision_ || world->loads() != gridLoads_) {
      gridWorld_ = world;
      gridRevision_ = world->blocks().revision();
      gridLoads_ = world->loads();
      if (running()) buildGrid(*world, at);
    }
  }
}

void WorldParticles::barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags src, VkPipelineStageFlags to,
                             VkAccessFlags dst) {
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  b.srcAccessMask = src;
  b.dstAccessMask = dst;
  vkCmdPipelineBarrier(cmd, from, to, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void WorldParticles::dispatchArgs(VkCommandBuffer cmd, WorldPush push, uint32_t step, uint32_t groups) {
  push.debug[1] = static_cast<float>(step);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, argsPipeline);
  vkCmdPushConstants(cmd, computeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdDispatch(cmd, groups, 1, 1);
}

void WorldParticles::recordSim(VkCommandBuffer cmd, const WorldPush& push, const TerrainFrame& f) {
  if (!gpu_ || !argsPipeline || !emitPipeline || !simPipeline) return;
  ++frames_;
  recordImageUpload(*gpu_, cmd, curl_, curlUp_, kCurlSide, kCurlSide, kCurlSide, 1);
  recordImageUpload(*gpu_, cmd, atlas_, atlasUp_, ParticleArt::kSide, ParticleArt::kSide, 1, atlasLayers_);
  recordImageUpload(*gpu_, cmd, glow_, glowUp_, ParticleArt::kSide, ParticleArt::kSide, 1, atlasLayers_);
  if (!running()) return;
  GPU_ZONE("particles");
  // What the last frame's draw read is written now.
  barrier(cmd, kDraw | kCompute, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT | kCompute, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  // The kinds, when they changed (or a new pool).
  const ParticleKinds& kinds = system_->kinds();
  const ParticleArt& art = system_->art();
  // (the kinds' buffer is the device's: written in the commands, as kindAt reads them)
  if (needsInit_ || system_->kindsGeneration() != kindsUploaded_) {
    kindsUploaded_ = system_->kindsGeneration();
    std::vector<float> rows(static_cast<size_t>(kKindRows) * 4 * std::max<size_t>(kinds.list.size(), 1), 0.0f);
    for (size_t i = 0; i < kinds.list.size(); ++i) {
      const ParticleKind& k = kinds.list[i];
      const ParticleArt::Kind a = i < art.kinds.size() ? art.kinds[i] : ParticleArt::Kind{};
      float* r = rows.data() + i * kKindRows * 4;
      const float values[kKindRows * 4] = {
          static_cast<float>(k.gravity), static_cast<float>(k.drag), static_cast<float>(k.wind), static_cast<float>(k.curl),
          static_cast<float>(k.collide), static_cast<float>(k.bounce), static_cast<float>(k.friction), static_cast<float>(k.tint),
          static_cast<float>(k.fadeOut), static_cast<float>(k.glow), static_cast<float>(k.spin), static_cast<float>(k.tumble),
          static_cast<float>(k.facing), static_cast<float>(k.fps), static_cast<float>(a.frames), static_cast<float>(a.side),
          static_cast<float>(a.firstLayer), static_cast<float>((k.framesOverLife ? 1 : 0) | (a.glow ? 2 : 0)), static_cast<float>(k.pulse),
          static_cast<float>(k.onHitKind),
          static_cast<float>(k.onDeathKind), static_cast<float>(k.onHitCount), static_cast<float>(k.life[0]), static_cast<float>(k.life[1]),
          static_cast<float>(linear(k.colour.x)), static_cast<float>(linear(k.colour.y)), static_cast<float>(linear(k.colour.z)), 0.08f};
      std::copy(values, values + kKindRows * 4, r);
    }
    vkCmdUpdateBuffer(cmd, kinds_.buffer, 0, rows.size() * sizeof(float), rows.data());
    kindCount_ = static_cast<uint32_t>(kinds.list.size());
  }
  // The frame's emits.
  std::vector<ParticleEmit> list = system_->takeEmits();
  emitCount_ = static_cast<uint32_t>(list.size());
  if (!list.empty()) vkCmdUpdateBuffer(cmd, emits_.buffer, 0, list.size() * sizeof(ParticleEmit), list.data());
  // The frame's block.
  time_ += f.dt;
  FrameBlock fb{};
  const Vec3 fw = f.forward.normalized();
  Vec3 right = Vec3{-fw.z, 0, fw.x}.normalized();  // the camera's right: the forward turned a quarter about up
  if (right.length() < 1e-6) right = {std::cos(f.heading), 0, -std::sin(f.heading)};
  const Vec3 up{right.y * fw.z - right.z * fw.y, right.z * fw.x - right.x * fw.z, right.x * fw.y - right.y * fw.x};
  const auto put = [](float* to, const Vec3& v, double w) {
    to[0] = static_cast<float>(v.x), to[1] = static_cast<float>(v.y), to[2] = static_cast<float>(v.z), to[3] = static_cast<float>(w);
  };
  put(fb.right, right, std::clamp(f.dt, 0.0, 0.1));
  put(fb.up, up, time_);
  put(fb.forward, fw, f.heading);
  put(fb.eye, f.eye, 0);
  put(fb.wind, f.wind * f.windStrength, 0);
  put(fb.gridMin, gridMin_, kBlockMetres / kGrid);
  fb.gridDims[0] = static_cast<uint32_t>(gridDims_[0]), fb.gridDims[1] = static_cast<uint32_t>(gridDims_[1]);
  fb.gridDims[2] = static_cast<uint32_t>(gridDims_[2]), fb.gridDims[3] = hasGrid_ ? 1 : 0;
  fb.counts[0] = poolSize_, fb.counts[1] = emitCount_, fb.counts[2] = eventRoom(poolSize_), fb.counts[3] = parity_;
  fb.view[0] = static_cast<uint32_t>(std::max(view_, 0)), fb.view[1] = static_cast<uint32_t>(frames_), fb.view[2] = kindCount_;
  vkCmdUpdateBuffer(cmd, frame_.buffer, 0, sizeof fb, &fb);
  barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, kCompute | kDraw,
          VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
  const VkDescriptorSet sets[3] = {sets_->bound(sets_->draw), sets_->bound(sets_->smoke), sets_->bound(set_)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, computeLayout_, 0, 3, sets, 0, nullptr);
  constexpr VkAccessFlags kRW = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  if (needsInit_) {
    dispatchArgs(cmd, push, kStepInit, (poolSize_ + 63) / 64);
    barrier(cmd, kCompute, kRW, kCompute, kRW);
    needsInit_ = false;
  }
  dispatchArgs(cmd, push, kStepEmitArgs, 1);
  barrier(cmd, kCompute, kRW, kCompute | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, kRW | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, emitPipeline);
  vkCmdPushConstants(cmd, computeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdDispatchIndirect(cmd, counters_.buffer, kEmitArgs * 4);
  barrier(cmd, kCompute, kRW, kCompute, kRW);
  dispatchArgs(cmd, push, kStepSimArgs, 1);
  barrier(cmd, kCompute, kRW, kCompute | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, kRW | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, simPipeline);
  vkCmdPushConstants(cmd, computeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdDispatchIndirect(cmd, counters_.buffer, kSimArgs * 4);
  barrier(cmd, kCompute, kRW, kCompute, kRW);
  dispatchArgs(cmd, push, kStepDrawArgs, 1);
  barrier(cmd, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kDraw | VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
  // The counters for `particles`, while it's asked: a copy a frame, read kReadbacks frames on.
  if (statsFrames_ > 0) {
    --statsFrames_;
    const VkBufferCopy copy{0, 0, kCounterWords * 4};
    vkCmdCopyBuffer(cmd, counters_.buffer, readback_[frames_ % kReadbacks].buffer, 1, &copy);
  }
  parity_ = 1 - parity_;  // the next frame's list is this frame's survivors
  // The draw this frame reads the list the sim wrote: the parity before the flip (vsMain takes 1 - counts.w).
}

void WorldParticles::recordDraw(VkCommandBuffer cmd, const WorldPush& push) {
  if (!running() || !drawPipeline) return;
  GPU_ZONE("draw: particles");
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, drawPipeline);
  const VkDescriptorSet set = sets_->bound(set_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, drawLayout_, 2, 1, &set, 0, nullptr);
  vkCmdPushConstants(cmd, drawLayout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
  vkCmdDrawIndirect(cmd, counters_.buffer, kDrawArgs * 4, 1, 0);
}

bool WorldParticles::beginMaterialView(VkCommandBuffer cmd, const WorldPush& push) {
  if (materialView_ <= 0 || !materialPipeline || !gpu_) return false;
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, materialPipeline);
  const VkDescriptorSet set = sets_->bound(set_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, drawLayout_, 2, 1, &set, 0, nullptr);
  WorldPush p = push;
  p.debug[2] = static_cast<float>(materialView_);
  vkCmdPushConstants(cmd, drawLayout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(p), &p);
  return true;
}

std::string WorldParticles::stats() const {
  if (!gpu_) return "particles: no GPU";
  // The copy kReadbacks - 1 frames old: done by now.
  const Buffer& r = readback_[(frames_ + 1) % kReadbacks];
  vmaInvalidateAllocation(gpu_->allocator, r.memory, 0, VK_WHOLE_SIZE);
  const auto* c = static_cast<const uint32_t*>(r.mapped);
  // The list the draw read: its count is in the draw's arguments (6 a particle).
  const uint32_t live = c[kDrawArgs] / 6;
  return std::format("particles: {} of {} alive ({} resting), {} free; dropped {} (pool full) {} (frame's room); {} hits this frame; "
                     "{} kinds; grid {} x {} x {} cells{} ({:.2f} ms to build); {}",
                     live, poolSize_, c[6], c[0], c[5], system_ ? system_->dropped() : 0, c[7], kindCount_, gridDims_[0], gridDims_[1],
                     gridDims_[2], hasGrid_ ? "" : " (none yet)", gridMs_, enabled_ ? "on" : "off");
}

}  // namespace bxbe
