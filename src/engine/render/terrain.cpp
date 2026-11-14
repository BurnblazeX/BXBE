#include "engine/render/terrain.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>
#include <vector>

#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/pipecache.h"
#include "engine/render/terrain_mesh.h"
#include "engine/shaders.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

constexpr VkFormat kSceneFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

struct Push {
  float rows[4][4];
  float sun[4];    // xyz toward the sun, w its light
  float light[4];  // x the ambient's light, y the sky floor, z 1 with the box light on
};
static_assert(sizeof(Push) <= 128);

// shaders/terrain.slang's LightGrid (std140).
struct LightGrid {
  float origin[4];    // xyz the light cell coordinate of world 0 (minus), w cells a metre
  int32_t blocks[4];  // xyz the region in blocks, w cells a block
  int32_t atlas[4];   // xyz bricks along the texture's axes, w a brick's texels a side
  float atlasInv[4];  // xyz one over the texture's size in texels
};

// shaders/boxlight.slang's Params.
struct WalkPush {
  int32_t dims[4];  // the region in cells; w the top
  int32_t size[4];  // in blocks; w the surface cells
  float sun[4];     // xyz toward the sun, w the sky's reach in cells
  int32_t grid[4];  // cells a block, bricks along x and y, u32s of a block's mask
};

constexpr VkFormat kLightFormat = VK_FORMAT_R8G8B8A8_UNORM;
// How far the sun turns before its walks run again: a hundredth of a radian
// moves a shadow's edge a box only 50 boxes from its caster (WebBXB SUN_STEP).
const double kSunStep = std::cos(0.01);
constexpr uint32_t kWalkGroup = 64;  // the kernels' numthreads

VkFormat pickDepthFormat(VkPhysicalDevice pd) {
  for (VkFormat f : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D16_UNORM}) {
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(pd, f, &props);
    if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) return f;
  }
  return VK_FORMAT_D16_UNORM;  // required by the spec
}

bool makeBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage, const void* data, VkBuffer* buffer,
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

bool TerrainPass::create(Gpu& gpu) {
  gpu_ = &gpu;
  VkDevice dev = gpu.device;
  depthFormat_ = pickDepthFormat(gpu.physical);

  VkAttachmentDescription attachments[2] = {};
  attachments[0].format = kSceneFormat;
  attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
  attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  // The frame graph moves the scene image in and out of this layout.
  attachments[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  attachments[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  attachments[1].format = depthFormat_;
  attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
  attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  const VkAttachmentReference colourRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  const VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
  VkSubpassDescription sub{};
  sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  sub.colorAttachmentCount = 1;
  sub.pColorAttachments = &colourRef;
  sub.pDepthStencilAttachment = &depthRef;
  // The last frame's depth writes are done before this one clears.
  VkSubpassDependency dep{};
  dep.srcSubpass = VK_SUBPASS_EXTERNAL;
  dep.dstSubpass = 0;
  dep.srcStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  dep.dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  dep.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  dep.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  rp.attachmentCount = 2;
  rp.pAttachments = attachments;
  rp.subpassCount = 1;
  rp.pSubpasses = &sub;
  rp.dependencyCount = 1;
  rp.pDependencies = &dep;
  if (vkCreateRenderPass(dev, &rp, nullptr, &renderPass_) != VK_SUCCESS) return false;

  // The box light: the fragment's texture, its bricks and their layout, and
  // what the walks read and write (masks, cells, sky, texture, bricks).
  const VkDescriptorSetLayoutBinding drawBindings[3] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
  VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dsl.bindingCount = 3;
  dsl.pBindings = drawBindings;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &drawSetLayout_) != VK_SUCCESS) return false;
  VkDescriptorSetLayoutBinding walkBindings[5] = {};
  for (uint32_t i = 0; i < 5; ++i) {
    walkBindings[i] = {i, i == 3 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                       VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  dsl.bindingCount = 5;
  dsl.pBindings = walkBindings;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &walkSetLayout_) != VK_SUCCESS) return false;
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = 2;
  dp.poolSizeCount = 4;
  dp.pPoolSizes = sizes;
  if (vkCreateDescriptorPool(dev, &dp, nullptr, &pool_) != VK_SUCCESS) return false;
  const VkDescriptorSetLayout setLayouts[2] = {drawSetLayout_, walkSetLayout_};
  VkDescriptorSet sets[2];
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = pool_;
  da.descriptorSetCount = 2;
  da.pSetLayouts = setLayouts;
  if (vkAllocateDescriptorSets(dev, &da, sets) != VK_SUCCESS) return false;
  drawSet_ = sets[0];
  walkSet_ = sets[1];
  VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = VK_FILTER_LINEAR;
  si.minFilter = VK_FILTER_LINEAR;
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (vkCreateSampler(dev, &si, nullptr, &linear_) != VK_SUCCESS) return false;

  const VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &drawSetLayout_;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &push;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &layout_) != VK_SUCCESS) return false;
  const VkPushConstantRange walkPush{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(WalkPush)};
  pl.pSetLayouts = &walkSetLayout_;
  pl.pPushConstantRanges = &walkPush;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &walkLayout_) != VK_SUCCESS) return false;
  meshedWorld_ = nullptr;
  meshedRevision_ = UINT64_MAX;
  return true;
}

bool TerrainPass::buildPipeline(const ShaderLibrary& shaders, const PipelineCache& cache) {
  VkDevice dev = gpu_->device;
  VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                               {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = shaders.module("terrain.vert");
  stages[0].pName = "main";
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = shaders.module("terrain.frag");
  stages[1].pName = "main";
  const VkVertexInputBindingDescription binding{0, sizeof(TerrainVertex), VK_VERTEX_INPUT_RATE_VERTEX};
  const VkVertexInputAttributeDescription attributes[3] = {
      {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(TerrainVertex, pos)},
      {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(TerrainVertex, ab)},
      {2, 0, VK_FORMAT_R32_UINT, offsetof(TerrainVertex, packed)}};
  VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  vertexInput.vertexBindingDescriptionCount = 1;
  vertexInput.pVertexBindingDescriptions = &binding;
  vertexInput.vertexAttributeDescriptionCount = 3;
  vertexInput.pVertexAttributeDescriptions = attributes;
  VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport.viewportCount = 1;
  viewport.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.cullMode = VK_CULL_MODE_BACK_BIT;
  // Counter-clockwise outside in world space; the projection's flipped y keeps it so on screen.
  raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  raster.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  depth.depthTestEnable = VK_TRUE;
  depth.depthWriteEnable = VK_TRUE;
  depth.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;  // reversed Z
  VkPipelineColorBlendAttachmentState attachment{};
  attachment.colorWriteMask =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  blend.attachmentCount = 1;
  blend.pAttachments = &attachment;
  const VkDynamicState dynamics[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = 2;
  dynamic.pDynamicStates = dynamics;

  VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  gp.stageCount = 2;
  gp.pStages = stages;
  gp.pVertexInputState = &vertexInput;
  gp.pInputAssemblyState = &assembly;
  gp.pViewportState = &viewport;
  gp.pRasterizationState = &raster;
  gp.pMultisampleState = &multisample;
  gp.pDepthStencilState = &depth;
  gp.pColorBlendState = &blend;
  gp.pDynamicState = &dynamic;
  gp.layout = layout_;
  gp.renderPass = renderPass_;
  VkPipeline pipeline = VK_NULL_HANDLE;
  if (vkCreateGraphicsPipelines(dev, cache.handle(), 1, &gp, nullptr, &pipeline) != VK_SUCCESS) {
    log::error("the terrain pipeline didn't build");
    return pipeline_ != VK_NULL_HANDLE;
  }
  if (pipeline_) vkDestroyPipeline(dev, pipeline_, nullptr);
  pipeline_ = pipeline;

  // The box light's walks.
  bool ok = true;
  for (auto [name, slot] : {std::pair{"boxlight.sky", &skyPipeline_}, std::pair{"boxlight.sun", &sunPipeline_}}) {
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = shaders.module(name);
    cp.stage.pName = "main";
    cp.layout = walkLayout_;
    VkPipeline built = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(dev, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
      log::error("the {} pipeline didn't build", name);
      ok = ok && *slot != VK_NULL_HANDLE;
      continue;
    }
    if (*slot) vkDestroyPipeline(dev, *slot, nullptr);
    *slot = built;
  }
  // A new walk (a reloaded shader) shows at once.
  walkSky_ = walkSun_ = true;
  return ok;
}

bool TerrainPass::resize(VkExtent2D extent, VkImageView scene) {
  freeTarget();
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = depthFormat_;
  ci.extent = {extent.width, extent.height, 1};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateImage(gpu_->allocator, &ci, &ai, &depth_, &depthMemory_, nullptr) != VK_SUCCESS) {
    log::error("terrain: can't allocate the depth buffer ({}x{})", extent.width, extent.height);
    return false;
  }
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = depth_;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = depthFormat_;
  vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(gpu_->device, &vi, nullptr, &depthView_) != VK_SUCCESS) return false;
  const VkImageView views[2] = {scene, depthView_};
  VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  fb.renderPass = renderPass_;
  fb.attachmentCount = 2;
  fb.pAttachments = views;
  fb.width = extent.width;
  fb.height = extent.height;
  fb.layers = 1;
  return vkCreateFramebuffer(gpu_->device, &fb, nullptr, &framebuffer_) == VK_SUCCESS;
}

void TerrainPass::update() {
  const uint64_t revision = world_ ? world_->blocks().revision() : 0;
  if (world_ != meshedWorld_ || revision != meshedRevision_) {
    meshedWorld_ = world_;
    meshedRevision_ = revision;
    const TerrainMesh mesh = world_ ? meshWorld(*world_) : TerrainMesh{};
    // The old buffers may still be in a frame in flight.
    vkDeviceWaitIdle(gpu_->device);
    freeMesh();
    if (!mesh.indices.empty()) {
      if (makeBuffer(gpu_->allocator, mesh.vertices.size() * sizeof(TerrainVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     mesh.vertices.data(), &vertices_, &vertexMemory_) &&
          makeBuffer(gpu_->allocator, mesh.indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     mesh.indices.data(), &indices_, &indexMemory_)) {
        indexCount_ = static_cast<uint32_t>(mesh.indices.size());
        log::info("terrain: {} triangles, {} vertices", indexCount_ / 3, mesh.vertices.size());
      } else {
        log::error("terrain: can't allocate the mesh ({} vertices)", mesh.vertices.size());
        freeMesh();
      }
    }
    if (!buildLight()) freeMesh();  // no light to read: nothing drawn
  }
  // The sun's walks again once it has turned a hundredth of a radian.
  const Vec3& s = frame_.sunDir;
  if (walkSun_ || s.x * walkedSun_.x + s.y * walkedSun_.y + s.z * walkedSun_.z < kSunStep) {
    walkedSun_ = s;
    walkSun_ = true;
  }
}

bool TerrainPass::buildLight() {
  freeLight();
  if (!world_) return true;
  BoxLightBuild b = buildBoxLight(*world_);
  // The bricks: n cells a side and one of the neighbours' all round, laid out
  // up to 32 along x and y (256 texels at 6 cells, what every GPU takes),
  // then in layers along z.
  const int side = b.region.n + 2;
  const int most = static_cast<int>(gpu_->caps.maxImageDimension3D) / side;
  const int count = static_cast<int>(std::max<uint32_t>(b.bricks.count, 1));
  const int across = std::min(32, most);
  std::array<int, 3> atlas{std::min(count, across), 1, 1};
  atlas[1] = std::min((count + atlas[0] - 1) / atlas[0], across);
  atlas[2] = (count + atlas[0] * atlas[1] - 1) / (atlas[0] * atlas[1]);
  // Too many for a 3D texture here: everything reads open, unshadowed.
  bool open = false;
  if (atlas[2] > most) {
    log::warn("box light: {} bricks is past this GPU's 3D textures ({} texels): the sun goes unshadowed", count,
              gpu_->caps.maxImageDimension3D);
    open = true;
    atlas = {1, 1, 1};
    b.cells.cells.clear();
    b.bricks.of.assign(b.bricks.of.size(), kNoBrick);
    b.bricks.count = 0;
  }
  if (b.region.clipped) {
    log::info("box light: the world is wider than {} x {} blocks; past them the sun goes unshadowed",
              b.region.size[0], b.region.size[2]);
  }
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_3D;
  ci.format = kLightFormat;
  ci.extent = {static_cast<uint32_t>(atlas[0] * side), static_cast<uint32_t>(atlas[1] * side),
               static_cast<uint32_t>(atlas[2] * side)};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateImage(gpu_->allocator, &ci, &ai, &light_, &lightMemory_, nullptr) != VK_SUCCESS) {
    log::error("box light: can't allocate {} x {} x {} texels", ci.extent.width, ci.extent.height, ci.extent.depth);
    light_ = VK_NULL_HANDLE;
    lightMemory_ = VK_NULL_HANDLE;
    return false;
  }
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = light_;
  vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
  vi.format = kLightFormat;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(gpu_->device, &vi, nullptr, &lightView_) != VK_SUCCESS) {
    freeLight();
    return false;
  }
  // At least one cell's room: an empty buffer can't be bound.
  const size_t cells = std::max<size_t>(b.cells.cells.size(), 1);
  std::vector<uint32_t> cellData(cells, 0);
  std::copy(b.cells.cells.begin(), b.cells.cells.end(), cellData.begin());
  const std::vector<float> sky(cells, 0.0f);
  LightGrid grid{};
  const double perMetre = 1 / b.region.cellMetres();
  for (int a = 0; a < 3; ++a) {
    grid.origin[a] = open ? -1e9f : static_cast<float>(b.region.box0[a] + b.region.offset());
    grid.blocks[a] = b.region.size[a];
    grid.atlas[a] = atlas[a];
    grid.atlasInv[a] = 1.0f / static_cast<float>(atlas[a] * side);
  }
  grid.origin[3] = static_cast<float>(perMetre);
  grid.blocks[3] = b.region.n;
  grid.atlas[3] = side;
  if (!makeBuffer(gpu_->allocator, b.masks.solid.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  b.masks.solid.data(), &blockBuffer_, &blockMemory_) ||
      !makeBuffer(gpu_->allocator, cells * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cellData.data(),
                  &cellBuffer_, &cellMemory_) ||
      !makeBuffer(gpu_->allocator, cells * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, sky.data(), &skyBuffer_,
                  &skyMemory_) ||
      !makeBuffer(gpu_->allocator, b.bricks.of.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  b.bricks.of.data(), &brickBuffer_, &brickMemory_) ||
      !makeBuffer(gpu_->allocator, sizeof(grid), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &grid, &gridBuffer_,
                  &gridMemory_)) {
    log::error("box light: can't allocate its buffers ({} surface cells)", cells);
    freeLight();
    return false;
  }
  const VkDescriptorImageInfo sampled{linear_, lightView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo storage{VK_NULL_HANDLE, lightView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo bricks{brickBuffer_, 0, VK_WHOLE_SIZE};
  const VkDescriptorBufferInfo gridInfo{gridBuffer_, 0, VK_WHOLE_SIZE};
  const VkDescriptorBufferInfo walkBuffers[5] = {{blockBuffer_, 0, VK_WHOLE_SIZE},
                                                 {cellBuffer_, 0, VK_WHOLE_SIZE},
                                                 {skyBuffer_, 0, VK_WHOLE_SIZE},
                                                 {},
                                                 {brickBuffer_, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet writes[8] = {};
  for (auto& w : writes) {
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.descriptorCount = 1;
  }
  writes[0].dstSet = drawSet_;
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[0].pImageInfo = &sampled;
  writes[1].dstSet = drawSet_;
  writes[1].dstBinding = 1;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[1].pBufferInfo = &bricks;
  writes[2].dstSet = drawSet_;
  writes[2].dstBinding = 2;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  writes[2].pBufferInfo = &gridInfo;
  for (uint32_t i = 0, w = 3; i < 5; ++i, ++w) {
    writes[w].dstSet = walkSet_;
    writes[w].dstBinding = i;
    if (i == 3) {
      writes[w].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      writes[w].pImageInfo = &storage;
    } else {
      writes[w].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[w].pBufferInfo = &walkBuffers[i];
    }
  }
  vkUpdateDescriptorSets(gpu_->device, 8, writes, 0, nullptr);

  region_ = b.region;
  atlasBricks_ = atlas;
  cellCount_ = static_cast<uint32_t>(b.cells.cells.size());
  brickCount_ = b.bricks.count;
  top_ = b.cells.top;
  buildMs_ = b.ms;
  walkSky_ = walkSun_ = true;
  lightReady_ = false;
  sunWalks_ = 0;
  log::info("{}", boxLightStats());
  return true;
}

void TerrainPass::recordWalks(VkCommandBuffer cmd) {
  const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  auto imageBarrier = [&](VkImageLayout from, VkImageLayout to, VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                          VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = to;
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = light_;
    b.subresourceRange = range;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
  };
  WalkPush push{};
  for (int a = 0; a < 3; ++a) {
    push.dims[a] = region_.dims[a];
    push.size[a] = region_.size[a];
  }
  push.dims[3] = top_;
  push.size[3] = static_cast<int32_t>(cellCount_);
  push.sun[0] = static_cast<float>(walkedSun_.x);
  push.sun[1] = static_cast<float>(walkedSun_.y);
  push.sun[2] = static_cast<float>(walkedSun_.z);
  push.sun[3] = static_cast<float>(kSkyReachMetres / region_.cellMetres());
  push.grid[0] = region_.n;
  push.grid[1] = atlasBricks_[0];
  push.grid[2] = atlasBricks_[1];
  push.grid[3] = region_.words();
  const uint32_t groups = (cellCount_ + kWalkGroup - 1) / kWalkGroup;
  constexpr VkPipelineStageFlags kReaders = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, walkLayout_, 0, 1, &walkSet_, 0, nullptr);
  vkCmdPushConstants(cmd, walkLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  if (walkSky_ || !lightReady_) {
    // Everything that isn't a surface cell reads 0.
    imageBarrier(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, kReaders, 0,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    const VkClearColorValue zero{};
    vkCmdClearColorImage(cmd, light_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
    imageBarrier(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    if (groups) {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skyPipeline_);
      vkCmdDispatch(cmd, groups, 1, 1);
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    }
  } else {
    // The last frames' reads are done before the sun writes over them.
    imageBarrier(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
  }
  if (groups) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sunPipeline_);
    vkCmdDispatch(cmd, groups, 1, 1);
  }
  imageBarrier(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
               VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
  walkSky_ = walkSun_ = false;
  lightReady_ = true;
  ++sunWalks_;
}

std::string TerrainPass::boxLightStats() const {
  if (!light_) return "box light: not built (no world)";
  const auto& d = region_.dims;
  const int side = region_.n + 2;
  const double mb = static_cast<double>(atlasBricks_[0] * atlasBricks_[1] * atlasBricks_[2]) * side * side * side * 4 /
                    1048576;
  return std::format(
      "box light: {} cells a block, {} x {} x {} cells, {} surface cells in {} bricks ({:.1f} MB), built in {:.0f} ms, "
      "the sun walked {} times{}",
      region_.n, d[0], d[1], d[2], cellCount_, brickCount_, mb, buildMs_, sunWalks_,
      region_.clipped ? " (the world is wider: cut to the middle)" : "");
}

void TerrainPass::record(VkCommandBuffer cmd, VkExtent2D extent) {
  if (light_ && skyPipeline_ && sunPipeline_ && (walkSky_ || walkSun_ || !lightReady_)) recordWalks(cmd);
  VkClearValue clears[2]{};
  clears[0].color = {{static_cast<float>(frame_.sky.x), static_cast<float>(frame_.sky.y),
                      static_cast<float>(frame_.sky.z), 1.0f}};
  clears[1].depthStencil = {0.0f, 0};  // reversed Z: far is 0
  VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  rb.renderPass = renderPass_;
  rb.framebuffer = framebuffer_;
  rb.renderArea = {{0, 0}, extent};
  rb.clearValueCount = 2;
  rb.pClearValues = clears;
  vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
  if (pipeline_ && indexCount_ && lightReady_) {
    const VkViewport viewport{0, 0, static_cast<float>(extent.width), static_cast<float>(extent.height), 0, 1};
    const VkRect2D scissor{{0, 0}, extent};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
    Push push{};
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) push.rows[r][c] = frame_.viewProjection.m[r][c];
    }
    push.sun[0] = static_cast<float>(frame_.sunDir.x);
    push.sun[1] = static_cast<float>(frame_.sunDir.y);
    push.sun[2] = static_cast<float>(frame_.sunDir.z);
    push.sun[3] = static_cast<float>(frame_.sun);
    push.light[0] = static_cast<float>(frame_.ambient);
    push.light[1] = static_cast<float>(frame_.skyFloor);
    push.light[2] = frame_.boxLight ? 1.0f : 0.0f;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &drawSet_, 0, nullptr);
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertices_, &offset);
    vkCmdBindIndexBuffer(cmd, indices_, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(cmd, indexCount_, 1, 0, 0, 0);
  }
  vkCmdEndRenderPass(cmd);
}

void TerrainPass::freeTarget() {
  if (!gpu_) return;
  if (framebuffer_) vkDestroyFramebuffer(gpu_->device, framebuffer_, nullptr);
  if (depthView_) vkDestroyImageView(gpu_->device, depthView_, nullptr);
  if (depth_) vmaDestroyImage(gpu_->allocator, depth_, depthMemory_);
  framebuffer_ = VK_NULL_HANDLE;
  depthView_ = VK_NULL_HANDLE;
  depth_ = VK_NULL_HANDLE;
  depthMemory_ = VK_NULL_HANDLE;
}

void TerrainPass::freeMesh() {
  if (vertices_) vmaDestroyBuffer(gpu_->allocator, vertices_, vertexMemory_);
  if (indices_) vmaDestroyBuffer(gpu_->allocator, indices_, indexMemory_);
  vertices_ = indices_ = VK_NULL_HANDLE;
  vertexMemory_ = indexMemory_ = VK_NULL_HANDLE;
  indexCount_ = 0;
}

void TerrainPass::freeLight() {
  if (lightView_) vkDestroyImageView(gpu_->device, lightView_, nullptr);
  if (light_) vmaDestroyImage(gpu_->allocator, light_, lightMemory_);
  for (auto [buffer, memory] : {std::pair{&blockBuffer_, &blockMemory_}, std::pair{&cellBuffer_, &cellMemory_},
                                std::pair{&skyBuffer_, &skyMemory_}, std::pair{&brickBuffer_, &brickMemory_},
                                std::pair{&gridBuffer_, &gridMemory_}}) {
    if (*buffer) vmaDestroyBuffer(gpu_->allocator, *buffer, *memory);
    *buffer = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
  }
  lightView_ = VK_NULL_HANDLE;
  light_ = VK_NULL_HANDLE;
  lightMemory_ = VK_NULL_HANDLE;
  cellCount_ = brickCount_ = 0;
  lightReady_ = false;
}

void TerrainPass::destroy() {
  if (!gpu_) return;
  VkDevice dev = gpu_->device;
  freeTarget();
  freeMesh();
  freeLight();
  for (VkPipeline* p : {&pipeline_, &skyPipeline_, &sunPipeline_}) {
    if (*p) vkDestroyPipeline(dev, *p, nullptr);
    *p = VK_NULL_HANDLE;
  }
  for (VkPipelineLayout* l : {&layout_, &walkLayout_}) {
    if (*l) vkDestroyPipelineLayout(dev, *l, nullptr);
    *l = VK_NULL_HANDLE;
  }
  for (VkDescriptorSetLayout* l : {&drawSetLayout_, &walkSetLayout_}) {
    if (*l) vkDestroyDescriptorSetLayout(dev, *l, nullptr);
    *l = VK_NULL_HANDLE;
  }
  if (pool_) vkDestroyDescriptorPool(dev, pool_, nullptr);
  if (linear_) vkDestroySampler(dev, linear_, nullptr);
  pool_ = VK_NULL_HANDLE;
  linear_ = VK_NULL_HANDLE;
  drawSet_ = walkSet_ = VK_NULL_HANDLE;
  walkedSun_ = {0, -2, 0};
  walkSky_ = walkSun_ = false;
  if (renderPass_) vkDestroyRenderPass(dev, renderPass_, nullptr);
  renderPass_ = VK_NULL_HANDLE;
  meshedWorld_ = nullptr;
  meshedRevision_ = UINT64_MAX;
  gpu_ = nullptr;
}

}  // namespace bxbe
