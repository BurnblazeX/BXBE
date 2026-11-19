#include "engine/render/field_pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/pipecache.h"
#include "engine/render/scale_spec.h"
#include "engine/shaders.h"
#include "engine/world/model.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

struct ViewPush {
  float inverseViewProjection[4][4];
  float origin[4];
  int32_t tiles[4];
  int32_t extent[4];
};
static_assert(sizeof(ViewPush) == 112);

// Rebuilt whole once edits have left this share of the pool behind.
constexpr double kLeakedShare = 0.5;
constexpr int kViewSteps = 1024;

}  // namespace

bool FieldPass::create(Gpu& gpu) {
  gpu_ = &gpu;
  VkDevice dev = gpu.device;
  const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dsl.bindingCount = 3;
  dsl.pBindings = bindings;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &setLayout_) != VK_SUCCESS) return false;
  const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ViewPush)};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &setLayout_;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &push;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &layout_) != VK_SUCCESS) return false;
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = 1;
  dp.poolSizeCount = 2;
  dp.pPoolSizes = sizes;
  if (vkCreateDescriptorPool(dev, &dp, nullptr, &pool_) != VK_SUCCESS) return false;
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = pool_;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &setLayout_;
  return vkAllocateDescriptorSets(dev, &da, &set_) == VK_SUCCESS;
}

void FieldPass::destroy() {
  if (!gpu_) return;
  VkDevice dev = gpu_->device;
  vkDeviceWaitIdle(dev);
  freeBuffers();
  if (pipeline_) vkDestroyPipeline(dev, pipeline_, nullptr);
  if (layout_) vkDestroyPipelineLayout(dev, layout_, nullptr);
  if (setLayout_) vkDestroyDescriptorSetLayout(dev, setLayout_, nullptr);
  if (pool_) vkDestroyDescriptorPool(dev, pool_, nullptr);
  pipeline_ = VK_NULL_HANDLE, layout_ = VK_NULL_HANDLE, setLayout_ = VK_NULL_HANDLE, pool_ = VK_NULL_HANDLE;
  set_ = VK_NULL_HANDLE, scene_ = VK_NULL_HANDLE;
  field_ = Field{};
  built_ = false;
  gpu_ = nullptr;
}

bool FieldPass::buildPipeline(const ShaderLibrary& shaders, const PipelineCache& cache) {
  VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cp.stage.module = shaders.module("field.view");
  cp.stage.pName = "main";
  cp.stage.pSpecializationInfo = scaleSpecialization();
  cp.layout = layout_;
  VkPipeline built = VK_NULL_HANDLE;
  if (!cp.stage.module || vkCreateComputePipelines(gpu_->device, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
    log::error("the field view's pipeline didn't build");
    return pipeline_ != VK_NULL_HANDLE;
  }
  if (pipeline_) vkDestroyPipeline(gpu_->device, pipeline_, nullptr);
  pipeline_ = built;
  return true;
}

void FieldPass::resize(VkImageView scene) {
  scene_ = scene;
  if (!set_ || !scene) return;
  const VkDescriptorImageInfo image{VK_NULL_HANDLE, scene, VK_IMAGE_LAYOUT_GENERAL};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = set_;
  w.dstBinding = 0;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  w.pImageInfo = &image;
  vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
}

void FieldPass::rebuild(const std::array<int, 2>* centre) {
  std::array<int, 2> keep{};
  if (!centre && built_ && builtWorld_ == world_ && world_->loads() == loads_ && field_.region.clipped) {
    // The window stays where it was.
    keep = {field_.region.lo[0] + field_.region.size[0] / 2, field_.region.lo[2] + field_.region.size[2] / 2};
    centre = &keep;
  }
  std::array<int, 2> focus{};
  if (!centre && focus_) {
    focus = {static_cast<int>(std::lround(focus_->x / kBlockMetres)), static_cast<int>(std::lround(focus_->z / kBlockMetres))};
    centre = &focus;
  }
  field_ = buildField(*world_, boxes_, centre);
  ++rebuilds_;
  built_ = dirty_ = true;
}

void FieldPass::update() {
  if (!gpu_) return;
  if (!world_) {
    release();
    return;
  }
  const uint64_t modelRevision = models_ ? models_->revision : 0;
  std::vector<std::array<int, 3>> tiles;
  bool whole = !built_ || builtWorld_ != world_ || world_->loads() != loads_;
  if (modelRevision != modelRevision_) {
    std::vector<ModelBox> boxes = models_ ? models_->boxes() : std::vector<ModelBox>{};
    if (!whole) tiles = modelTilesChanged(boxes_, boxes);
    boxes_ = std::move(boxes);
    modelRevision_ = modelRevision;
  }
  const uint64_t revision = world_->blocks().revision();
  if (!whole && revision != revision_) {
    std::vector<std::array<int, 3>> changed;
    if (world_->blocks().changesSince(revision_, changed)) {
      tiles.insert(tiles.end(), changed.begin(), changed.end());
    } else {
      whole = true;
    }
  }
  if (!whole && !tiles.empty()) {
    if (updateField(field_, *world_, boxes_, tiles)) {
      ++edits_;
      dirty_ = true;
      if (field_.leaked > kLeakedShare * static_cast<double>(field_.bricks.size() / kBrickWords)) whole = true;
    } else {
      whole = true;
    }
  }
  if (whole) {
    rebuild(nullptr);
  } else if (focus_) {
    // The player near a side the world goes on past: the window moves.
    if (const auto centre = boxRegionMove(field_.region, focus_->x / kBlockMetres, focus_->z / kBlockMetres)) rebuild(&*centre);
  }
  builtWorld_ = world_;
  loads_ = world_->loads();
  revision_ = revision;
  if (dirty_ && upload()) dirty_ = false;
}

void FieldPass::release() {
  if (!built_ && !tiles_.buffer) return;
  if (gpu_) vkDeviceWaitIdle(gpu_->device);
  freeBuffers();
  field_ = Field{};
  boxes_.clear();
  built_ = false;
  builtWorld_ = nullptr;
  loads_ = modelRevision_ = UINT64_MAX;
}

void FieldPass::freeBuffers() {
  for (Buffer* b : {&tiles_, &bricks_}) {
    if (b->buffer) vmaDestroyBuffer(gpu_->allocator, b->buffer, b->memory);
    *b = Buffer{};
  }
}

bool FieldPass::upload() {
  // A frame in flight may be reading them.
  vkDeviceWaitIdle(gpu_->device);
  const VkDeviceSize tileBytes = std::max<VkDeviceSize>(16, field_.tiles.size() * sizeof(uint32_t));
  const VkDeviceSize brickBytes = std::max<VkDeviceSize>(64, field_.bricks.size() * sizeof(uint32_t));
  bool rewrite = false;
  for (auto [b, bytes] : {std::pair{&tiles_, tileBytes}, std::pair{&bricks_, brickBytes}}) {
    if (b->buffer && b->size >= bytes) continue;
    if (b->buffer) vmaDestroyBuffer(gpu_->allocator, b->buffer, b->memory);
    *b = Buffer{};
    // Room to grow by edits without making it again.
    const VkDeviceSize size = bytes + bytes / 4;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info{};
    if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &b->buffer, &b->memory, &info) != VK_SUCCESS) {
      log::error("field: no memory for {} bytes", size);
      freeBuffers();
      built_ = false;
      return false;
    }
    b->mapped = info.pMappedData;
    b->size = size;
    rewrite = true;
  }
  if (!field_.tiles.empty()) std::memcpy(tiles_.mapped, field_.tiles.data(), field_.tiles.size() * sizeof(uint32_t));
  if (!field_.bricks.empty()) std::memcpy(bricks_.mapped, field_.bricks.data(), field_.bricks.size() * sizeof(uint32_t));
  vmaFlushAllocation(gpu_->allocator, tiles_.memory, 0, VK_WHOLE_SIZE);
  vmaFlushAllocation(gpu_->allocator, bricks_.memory, 0, VK_WHOLE_SIZE);
  if (rewrite) writeBuffers();
  return true;
}

void FieldPass::writeBuffers() {
  const VkDescriptorBufferInfo infos[2] = {{tiles_.buffer, 0, VK_WHOLE_SIZE}, {bricks_.buffer, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  for (int i = 0; i < 2; ++i) {
    w[i].dstSet = set_;
    w[i].dstBinding = static_cast<uint32_t>(1 + i);
    w[i].descriptorCount = 1;
    w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
}

void FieldPass::record(VkCommandBuffer cmd, VkExtent2D extent) {
  if (!viewing() || !tiles_.buffer || !scene_) return;
  ViewPush push{};
  const Mat4 inv = inverse(viewProjection_);
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) push.inverseViewProjection[r][c] = inv.m[r][c];
  }
  const Vec3 o = field_.origin();
  push.origin[0] = static_cast<float>(o.x), push.origin[1] = static_cast<float>(o.y), push.origin[2] = static_cast<float>(o.z);
  push.origin[3] = static_cast<float>(field_.layout.voxelMetres());
  for (int a = 0; a < 3; ++a) push.tiles[a] = field_.region.size[a];
  push.tiles[3] = static_cast<int32_t>(view_);
  push.extent[0] = static_cast<int32_t>(extent.width), push.extent[1] = static_cast<int32_t>(extent.height);
  push.extent[2] = kViewSteps;
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set_, 0, nullptr);
  vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdDispatch(cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
}

std::string FieldPass::summary() const {
  if (!built_) return "field: not built (it runs on Tier B and A: `tier b`)";
  return std::format("{}; {} rebuilds, {} edits", fieldSummary(field_), rebuilds_, edits_);
}

}  // namespace bxbe
