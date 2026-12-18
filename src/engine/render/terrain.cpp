#include "engine/render/terrain.h"
#include "engine/render/scale_spec.h"

#include <algorithm>
#include <chrono>
#include <set>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <span>
#include <memory>
#include <future>
#include <numbers>
#include <vector>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/hitch.h"
#include "engine/jobs.h"
#include "engine/log.h"
#include "engine/pipecache.h"
#include "engine/render/sprites.h"
#include "engine/render/terrain_mesh.h"
#include "engine/render/textures.h"
#include "engine/shaders.h"
#include "engine/sim/clock.h"
#include "engine/world/lights.h"
#include "engine/world/model.h"
#include "engine/world/smoke.h"
#include "engine/world/trees.h"
#include "engine/world/world.h"

namespace bxbe {

namespace {

constexpr VkFormat kSceneFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

// shaders/sprite.slang's Params.
struct SpritePush {
  float rows[4][4];
  float sun[4];
  float light[4];
  float card[4];   // the feet xyz, the camera's heading
  float frame[4];  // layer, column, row, the feet's pixel row
};
static_assert(sizeof(SpritePush) == 128);

// shaders/marker.slang's Params.
struct MarkerPush {
  float rows[4][4];
  float colour[4];
  float centre[4];  // x, unused, z, the half-size
  float heights[8];
};
static_assert(sizeof(MarkerPush) == 128);
constexpr uint32_t kPushBytes = 128;  // the layout's range: the terrain's and the sprites' pushes

VkFormat pickDepthFormat(VkPhysicalDevice pd) {
  for (VkFormat f : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D16_UNORM}) {
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(pd, f, &props);
    if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) return f;
  }
  return VK_FORMAT_D16_UNORM;  // required by the spec
}

}  // namespace

static constexpr VkFormat kCodesFormat = VK_FORMAT_R32_UINT;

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
  {  // BXSS's: the codes between the two, and the depth kept, both read by the output pass.
    VkAttachmentDescription with[3] = {attachments[0], attachments[0], attachments[1]};
    with[1].format = kCodesFormat;
    with[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    with[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    with[1].finalLayout = with[2].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    with[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    const VkAttachmentReference colours[2] = {colourRef, {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
    const VkAttachmentReference depth{2, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription two = sub;
    two.colorAttachmentCount = 2;
    two.pColorAttachments = colours;
    two.pDepthStencilAttachment = &depth;
    VkSubpassDependency deps[2] = {dep, {}};
    deps[0].srcStageMask |= VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;  // last frame's output pass read them
    deps[0].srcStageMask |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;  // the key pass wrote them
    deps[0].srcAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[0].dstStageMask |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[0].dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;  // the tiles' sort
    deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    VkRenderPassCreateInfo cp = rp;
    cp.attachmentCount = 3;
    cp.pAttachments = with;
    cp.pSubpasses = &two;
    cp.dependencyCount = 2;
    cp.pDependencies = deps;
    if (vkCreateRenderPass(dev, &cp, nullptr, &codesPass_) != VK_SUCCESS) return false;
    with[1].loadOp = with[2].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;  // the texel cache's key pass made both
    with[1].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    with[2].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    if (vkCreateRenderPass(dev, &cp, nullptr, &codesLoadPass_) != VK_SUCCESS) return false;
  }

  // The box light (read by the fragments, and the leaves' corners): the texture, its bricks and their layout, and
  // what the walks read and write (masks, cells, sky, texture, bricks, the
  // tint texture and the glass's tints).
  constexpr VkShaderStageFlags kLightStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
  constexpr uint32_t kDrawBindings = 36;
  const VkDescriptorSetLayoutBinding drawBindings[kDrawBindings] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, kLightStages, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kLightStages, nullptr},
      {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, kLightStages, nullptr},
      {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},   // the terrain art
      {4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},   // the sprite sheets
      {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},   // the shadow cards and rigs' boxes (rig.slang lightMain too)
      {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, kLightStages, nullptr},   // the sun's tint
      {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kLightStages, nullptr},  // the lift
      {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // the room meter (Tier B lights it: fieldroom.slang)
      {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kLightStages, nullptr},   // the lights' list
      {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, kLightStages, nullptr},  // their light
      {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // model quads
      {12, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // the model atlas
      {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kLightStages, nullptr},  // wind, leaves
      {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kLightStages, nullptr},  // the field's tiles (sprites' sky: vertex; the leaves' light)
      {15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kLightStages, nullptr},  // its bricks
      {16, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // visible texel table
      {17, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // pixels' table slots
      {18, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // texels for the sun kernel
      {19, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // the sky's light
      {20, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // its view
      {21, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // the sun map
      {22, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // its numbers
      {23, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // the sheets' silhouette distances
      {24, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kLightStages, nullptr},  // Tier B's lights (the leaves' vertices: the smoke on their way)
      {25, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kLightStages, nullptr},  // GI's cache (read: gicommon.slang GI_READ)
      {26, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // the art, filtered far off
      {27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // the key pass's far filtering, for the read
      {28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // the art's normals and specular (pbr.slang)
      {29, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // the model atlas's
      {30, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // the rigs' posed faces; Tier B their texels' light (rig.slang lightMain)
      {31, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},  // their skins
      {32, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, kLightStages, nullptr},  // Tier C's GI: the flood's light (floodread.slang)
      {33, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kLightStages, nullptr},  // its grid
      {37, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // the mirror light's list (rig.slang lightMain: mirrorcommon.slang)
      {38, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};  // its mirror texels' cache
  // Tier A: 39 the field's scene, the TLAS (render/rt_pass.h; fieldcommon.slang's ray queries).
  std::vector<VkDescriptorSetLayoutBinding> drawList(drawBindings, drawBindings + kDrawBindings);
  if (gpu.rayQuery) drawList.push_back({39, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, kLightStages, nullptr});
  VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dsl.bindingCount = static_cast<uint32_t>(drawList.size());
  dsl.pBindings = drawList.data();
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &drawSetLayout_) != VK_SUCCESS) return false;
  VkDescriptorSetLayoutBinding walkBindings[kWalkBindings] = {};
  for (uint32_t i = 0; i < kWalkBindings; ++i) {
    walkBindings[i] = {i, walkImage(i) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                          : walkSampled(i) ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                       VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  dsl.bindingCount = kWalkBindings;
  dsl.pBindings = walkBindings;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &walkSetLayout_) != VK_SUCCESS) return false;
  // The smoke, set 1 of the draws and the walks: the atlas, the clouds, the cubes and their light.
  constexpr VkShaderStageFlags kAll = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
  // ... and the leaves' light (shaders/leaflight.slang).
  const VkDescriptorSetLayoutBinding smokeBindings[5] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kAll, nullptr},
                                                         {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, kAll, nullptr},
                                                         {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kAll, nullptr},
                                                         {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kAll, nullptr},
                                                         {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, kAll, nullptr}};
  dsl.bindingCount = 5;
  dsl.pBindings = smokeBindings;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &smokeSetLayout_) != VK_SUCCESS) return false;
  // Each set and its frames' copies (set_copies.h).
  constexpr uint32_t kAllCopies = 1 + DescriptorCopies::kCopies;
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 7 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 37 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 11 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kAllCopies}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = 3 * kAllCopies;
  dp.poolSizeCount = gpu.rayQuery ? 6 : 5;
  dp.pPoolSizes = sizes;
  if (vkCreateDescriptorPool(dev, &dp, nullptr, &pool_) != VK_SUCCESS) return false;
  const VkDescriptorSetLayout setLayouts[3] = {drawSetLayout_, walkSetLayout_, smokeSetLayout_};
  VkDescriptorSet sets[3];
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = pool_;
  da.descriptorSetCount = 3;
  da.pSetLayouts = setLayouts;
  if (vkAllocateDescriptorSets(dev, &da, sets) != VK_SUCCESS) return false;
  {
    // Bindings 14 and 15 until there's a field: a buffer of zeros.
    const uint32_t zeros[16] = {};
    if (!makeBuffer(gpu.allocator, sizeof zeros, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, zeros, &fieldDummy_, &fieldDummyMemory_)) {
      return false;
    }
  }
  sets_.draw = sets[0];
  writeField();
  // The texel cache's pass, and a texel of target until it's on (bindings 16, 17).
  if (!texels_.create(gpu, sets_,
                      {.mesh = &mesh_, .models = &models_, .leaves = &leaves_, .lights = &fieldLights_, .sunMap = &sunMap_,
                       .mirrors = &mirrors_, .frame = &frame_},
                      smokeSetLayout_, depthFormat_)) {
    return false;
  }
  fitCache();
  if (!texels_.made()) return false;
  sets_.walk = sets[1];
  sets_.smoke = sets[2];
  if (!sets_.copies.add(dev, pool_, drawSetLayout_, sets_.draw, drawList.data(), static_cast<uint32_t>(drawList.size())) ||
      !sets_.copies.add(dev, pool_, walkSetLayout_, sets_.walk, walkBindings, kWalkBindings) ||
      !sets_.copies.add(dev, pool_, smokeSetLayout_, sets_.smoke, smokeBindings, 5)) {
    return false;
  }
  VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = VK_FILTER_LINEAR;
  si.minFilter = VK_FILTER_LINEAR;
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (vkCreateSampler(dev, &si, nullptr, &sets_.linear) != VK_SUCCESS) return false;
  // The art far off (terrain.slang artFiltered): trilinear, as anisotropic as the device goes (to 16), tiling.
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  si.anisotropyEnable = gpu.caps.samplerAnisotropy ? VK_TRUE : VK_FALSE;
  si.maxAnisotropy = std::min(16.0f, gpu.caps.maxSamplerAnisotropy);
  si.maxLod = VK_LOD_CLAMP_NONE;
  if (vkCreateSampler(dev, &si, nullptr, &artSampler_) != VK_SUCCESS) return false;

  const VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, kPushBytes};
  const VkDescriptorSetLayout drawLayouts[2] = {drawSetLayout_, smokeSetLayout_};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 2;
  pl.pSetLayouts = drawLayouts;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &push;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &sets_.drawLayout) != VK_SUCCESS) return false;
  const VkPushConstantRange walkPush{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(WalkPush)};
  const VkDescriptorSetLayout walkLayouts[2] = {walkSetLayout_, smokeSetLayout_};
  pl.pSetLayouts = walkLayouts;
  pl.pPushConstantRanges = &walkPush;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &sets_.walkLayout) != VK_SUCCESS) return false;
  // The leaves' light: the draws' sets, from compute.
  const VkPushConstantRange leafPush{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(WorldPush)};
  pl.pSetLayouts = drawLayouts;
  pl.pPushConstantRanges = &leafPush;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &sets_.computeLayout) != VK_SUCCESS) return false;
  if (!box_.create(gpu, sets_) || !smoke_.create(gpu, sets_) || !lift_.create(gpu, sets_.draw) || !room_.create(gpu, sets_) ||
      !leaves_.create(gpu, sets_) || !flood_.create(gpu, sets_, drawSetLayout_) ||
      !particles_.create(gpu, sets_, drawSetLayout_, smokeSetLayout_)) {
    return false;
  }
  mesh_.create(gpu);
  uploadedArt_ = uploadedSprites_ = UINT64_MAX;
  // Until the art and sheets are in: white, and no sprite.
  const std::vector<uint8_t> white(static_cast<size_t>(kTextureTexels) * kTextureTexels * 4, 255);
  const std::vector<uint8_t> clear(static_cast<size_t>(kSpriteFrame) * kSpriteFrame * 4, 0);
  if (!albedo_.create(gpu, kTextureTexels, kTextureTexels, 1, kArtFormat, white.data(), 4, true) ||
      !sheets_.create(gpu, kSpriteFrame, kSpriteFrame, 1, kArtFormat, clear.data()) ||
      !sheetDist_.create(gpu, kSpriteFrame, kSpriteFrame, 1, VK_FORMAT_R8_UNORM,
                         std::vector<uint8_t>(kSpriteFrame * kSpriteFrame, 255).data(), 1) ||
      !createFlatMaps(gpu) || !models_.create(gpu, sets_)) {
    return false;
  }
  writeImages();
  leaves_.updateTrees(models_);
  if (!sky_.create(gpu, sets_.linear)) return false;
  sky_.write(sets_.draw);
  sky_.write(sets_.kernel);
  sunMap_.bindTo(sets_.draw, sets_.kernel);
  if (!sunMap_.create(gpu, depthFormat_)) return false;
  if (!rigs_.create(gpu, sets_.draw, sets_.kernel)) return false;
  // The shadow cards: a header (x the count) and two vec4 a card, then the
  // rigs' boxes (rigs.h appendRigBoxes), filled each frame by vkCmdUpdateBuffer.
  {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sizeof(float) * 4 * (1 + 2 * kMaxSpriteCards + 2 * kMaxShadowRigs) + sizeof(float) * kRigBoxFloats * kMaxRigBoxes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    cardBytes_ = bi.size;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateBuffer(gpu.allocator, &bi, &ai, &cardBuffer_, &cardMemory_, nullptr) != VK_SUCCESS) return false;
    const VkDescriptorBufferInfo info{cardBuffer_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = sets_.draw;
    w.dstBinding = 5;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &info;
    VkWriteDescriptorSet both[2] = {w, w};
    both[1].dstSet = sets_.walk;  // the card walk's
    both[1].dstBinding = 15;
    vkUpdateDescriptorSets(dev, 2, both, 0, nullptr);
  }
  if (!fieldLights_.create(gpu, sets_.draw)) return false;
  return true;
}

void TerrainPass::writeImages() {
  const VkDescriptorImageInfo distInfo{VK_NULL_HANDLE, sheetDist_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet distWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  distWrite.dstSet = sets_.draw, distWrite.dstBinding = 23, distWrite.descriptorCount = 1;
  distWrite.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, distWrite.pImageInfo = &distInfo;
  vkUpdateDescriptorSets(gpu_->device, 1, &distWrite, 0, nullptr);
  writeLampSet();
  const VkDescriptorImageInfo images[5] = {{VK_NULL_HANDLE, albedo_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, sheets_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, models_.atlasView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, pbrMaps_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, models_.mapsView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
  // The draws' art, sheets, model atlas and PBR maps; the card walk's sheets too.
  constexpr uint32_t kBindings[6] = {3, 4, 12, 28, 29, 16};
  VkWriteDescriptorSet writes[6] = {};
  for (uint32_t i = 0; i < 6; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = i < 5 ? sets_.draw : sets_.walk;
    writes[i].dstBinding = kBindings[i];
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[i].pImageInfo = &images[i < 5 ? i : 1];
  }
  vkUpdateDescriptorSets(gpu_->device, 6, writes, 0, nullptr);
  // The art again, its mips through the anisotropic sampler (26).
  const VkDescriptorImageInfo farArt{artSampler_, albedo_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet farWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  farWrite.dstSet = sets_.draw, farWrite.dstBinding = 26, farWrite.descriptorCount = 1;
  farWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, farWrite.pImageInfo = &farArt;
  vkUpdateDescriptorSets(gpu_->device, 1, &farWrite, 0, nullptr);
  writeReflectSet();  // the reflections read the art too
}

// The PBR maps before any art: a flat normal and a rough dielectric (textures.h).
bool TerrainPass::createFlatMaps(Gpu& gpu) {
  std::vector<uint8_t> maps;
  for (const uint8_t* t : {kFlatNormal, kRoughSpecular}) {
    for (int i = 0; i < kTextureTexels * kTextureTexels; ++i) maps.insert(maps.end(), t, t + 4);
  }
  return pbrMaps_.create(gpu, kTextureTexels, kTextureTexels, 2, VK_FORMAT_R8G8B8A8_UNORM, maps.data());
}

// The art: with PBR (Tier B's `pbr` module) the shaded albedo (its _a); and
// its maps, each layer's normals at 2 x layer, its specular after (binding 28).
void TerrainPass::uploadArt() {
  pbrArt_ = frame_.pbr;
  if (art_ && art_->layers > 0) {
    const bool shaded = frame_.pbr && art_->shaded.size() == art_->rgba.size();
    albedo_.create(*gpu_, kTextureTexels, kTextureTexels, static_cast<uint32_t>(art_->layers), kArtFormat,
                   (shaded ? art_->shaded : art_->rgba).data(), 4, true);
    if (art_->normals.size() == art_->rgba.size() && art_->specular.size() == art_->rgba.size()) {
      const size_t layer = static_cast<size_t>(kTextureTexels) * kTextureTexels * 4;
      std::vector<uint8_t> maps;
      maps.reserve(2 * art_->normals.size());
      for (size_t at = 0; at < art_->normals.size(); at += layer) {
        maps.insert(maps.end(), art_->normals.begin() + at, art_->normals.begin() + at + layer);
        maps.insert(maps.end(), art_->specular.begin() + at, art_->specular.begin() + at + layer);
      }
      pbrMaps_.create(*gpu_, kTextureTexels, kTextureTexels, static_cast<uint32_t>(2 * art_->layers),
                      VK_FORMAT_R8G8B8A8_UNORM, maps.data());
    }
  } else {
    const std::vector<uint8_t> white(static_cast<size_t>(kTextureTexels) * kTextureTexels * 4, 255);
    albedo_.create(*gpu_, kTextureTexels, kTextureTexels, 1, kArtFormat, white.data(), 4, true);
  }
  writeImages();
}

void TerrainPass::uploadSprites() {
  if (sprites_ && !sprites_->empty()) {
    sheets_.create(*gpu_, static_cast<uint32_t>(sprites_->width), static_cast<uint32_t>(sprites_->height),
                   static_cast<uint32_t>(sprites_->layers), kArtFormat, sprites_->rgba.data());
    sheetDist_.create(*gpu_, static_cast<uint32_t>(sprites_->width), static_cast<uint32_t>(sprites_->height),
                      static_cast<uint32_t>(sprites_->layers), VK_FORMAT_R8_UNORM, sprites_->dist.data(), 1);
    spriteFeetRow_ = sprites_->feetRow;
    spriteHalfWidth_ = sprites_->halfWidth;
  } else {
    const std::vector<uint8_t> clear(static_cast<size_t>(kSpriteFrame) * kSpriteFrame * 4, 0);
    sheets_.create(*gpu_, kSpriteFrame, kSpriteFrame, 1, kArtFormat, clear.data());
    const std::vector<uint8_t> far(static_cast<size_t>(kSpriteFrame) * kSpriteFrame, 255);
    sheetDist_.create(*gpu_, kSpriteFrame, kSpriteFrame, 1, VK_FORMAT_R8_UNORM, far.data(), 1);
  }
  writeImages();
}

void TerrainPass::setField(VkBuffer tiles, VkBuffer bricks) {
  if (tiles == fieldTiles_ && bricks == fieldBricks_) return;
  // The master set, no wait (the frames in flight bind copies); the
  // pipelines made again only when the field comes or goes.
  fieldTiles_ = tiles, fieldBricks_ = bricks;
  fieldSun_ = tiles != VK_NULL_HANDLE;
  writeField();
  if (fieldSun_ != builtFieldSun_ && shaders_ && cache_) {
    vkDeviceWaitIdle(gpu_->device);
    buildPipeline(*shaders_, *cache_);
  }
}

void TerrainPass::setScene(VkAccelerationStructureKHR tlas) {
  if (!gpu_->rayQuery || !tlas) return;
  // The master sets (the frames in flight bind copies): the draws' and the kernels'.
  VkWriteDescriptorSetAccelerationStructureKHR as{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
  as.accelerationStructureCount = 1;
  as.pAccelerationStructures = &tlas;
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  for (int i = 0; i < 2; ++i) {
    w[i].pNext = &as;
    w[i].dstSet = i ? sets_.kernel : sets_.draw;
    w[i].dstBinding = 39;
    w[i].descriptorCount = 1;
    w[i].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
  }
  vkUpdateDescriptorSets(gpu_->device, sets_.kernel ? 2 : 1, w, 0, nullptr);
}

void TerrainPass::writeField() {
  const VkDescriptorBufferInfo infos[2] = {{fieldTiles_ ? fieldTiles_ : fieldDummy_, 0, VK_WHOLE_SIZE},
                                           {fieldBricks_ ? fieldBricks_ : fieldDummy_, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  for (uint32_t i = 0; i < 2; ++i) {
    w[i].dstSet = sets_.draw;
    w[i].dstBinding = 14 + i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  if (sets_.kernel) {  // the texel cache's sun kernel: bindings 2, 3
    for (uint32_t i = 0; i < 2; ++i) w[i].dstSet = sets_.kernel, w[i].dstBinding = 2 + i;
    vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  }
}

void TerrainPass::writeLampSet() {
  if (!sets_.kernel || !fieldLights_.buffer() || !cardBuffer_ || !sheetDist_.view() || !sheets_.view()) return;
  const VkDescriptorBufferInfo infos[2] = {{fieldLights_.buffer(), 0, VK_WHOLE_SIZE}, {cardBuffer_, 0, VK_WHOLE_SIZE}};
  const VkDescriptorImageInfo images[2] = {{VK_NULL_HANDLE, sheetDist_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, sheets_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
  VkWriteDescriptorSet w[4] = {};
  for (uint32_t i = 0; i < 4; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = sets_.kernel;
    w[i].dstBinding = i < 3 ? 24 + i : 28;  // the lights, the cards, the sheets' distances; the sheets (GI)
    w[i].descriptorCount = 1;
    w[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    if (i < 2) w[i].pBufferInfo = &infos[i];
    else w[i].pImageInfo = &images[i - 2];
  }
  vkUpdateDescriptorSets(gpu_->device, 4, w, 0, nullptr);
}

bool TerrainPass::buildPipeline(const ShaderLibrary& shaders, const PipelineCache& cache) {
  VkDevice dev = gpu_->device;
  shaders_ = &shaders, cache_ = &cache;
  builtFieldSun_ = fieldSun_;
  texels_.markBuilt();
  const VkVertexInputBindingDescription binding{0, sizeof(TerrainVertex), VK_VERTEX_INPUT_RATE_VERTEX};
  const VkVertexInputAttributeDescription attributes[5] = {
      {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(TerrainVertex, pos)},
      {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(TerrainVertex, ab)},
      {2, 0, VK_FORMAT_R32_UINT, offsetof(TerrainVertex, packed)},
      {3, 0, VK_FORMAT_R32_UINT, offsetof(TerrainVertex, look)},
      {4, 0, VK_FORMAT_R32G32B32A32_UINT, offsetof(TerrainVertex, ao)}};
  enum class Kind { Solid, Blend, Sprite, Marker, Smoke, Model, ModelBlend, Leaves, Outline, Path,
                    Key, KeyModel, Shade, ShadeModel, Read, Sky, SunMap, SunMapModel, Rig, GlassKey, GlassShade,
                    GlassDraw, GlassCode, Particle, MaterialView };  // Particle: the cards (alpha tested, depth written);
                    // MaterialView: the terrain again, blended over itself, biased forward (particles.slang fsMatView)  // GlassCode: GlassDraw with BXSS's word, not blended
  //  // GlassDraw: Blend writing depth (the traced glass, drawn opaque)
  // One of the four: the terrain's solid and cut-out faces, its translucent
  // ones (blended, not writing depth), the sprites (no vertex buffer, both
  // sides), the hover border (no vertex buffer, both sides, blended).
  auto build = [&](const char* vs, const char* fs, Kind kind, VkPipeline* slot, VkPipelineLayout layout = VK_NULL_HANDLE) {
    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = shaders.module(vs);
    stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = shaders.module(fs);
    stages[1].pName = "main";
    stages[0].pSpecializationInfo = stages[1].pSpecializationInfo = scaleSpecialization(fieldSun_);
    VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const bool key = kind == Kind::Key || kind == Kind::KeyModel;
    const bool shade = kind == Kind::Shade || kind == Kind::ShadeModel || kind == Kind::GlassShade;
    const bool glassKey = kind == Kind::GlassKey;  // one target, depth tested not written
    const bool read = kind == Kind::Read;
    const bool skyDraw = kind == Kind::Sky;  // a full-screen triangle where the depth is still far
    const bool sunMap = kind == Kind::SunMap || kind == Kind::SunMapModel;  // sun_map.cpp
    const bool terrain = kind == Kind::Solid || kind == Kind::Blend || kind == Kind::MaterialView || kind == Kind::GlassDraw || kind == Kind::GlassCode || kind == Kind::Key || kind == Kind::Shade ||
                         kind == Kind::SunMap || glassKey || kind == Kind::GlassShade;
    if (terrain) {
      vertexInput.vertexBindingDescriptionCount = 1;
      vertexInput.pVertexBindingDescriptions = &binding;
      vertexInput.vertexAttributeDescriptionCount = kind == Kind::SunMap ? 1 : 5;  // the sun map's reads the position alone
      vertexInput.pVertexAttributeDescriptions = attributes;
    }
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = kind == Kind::Sprite || kind == Kind::Particle || kind == Kind::Marker || kind == Kind::Leaves || kind == Kind::Path || read || skyDraw || sunMap ? VK_CULL_MODE_NONE
                                                                                         : VK_CULL_MODE_BACK_BIT;
    // Counter-clockwise outside in world space; the projection's flipped y keeps it so on screen.
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    if (kind == Kind::MaterialView) {  // over the terrain's own depth (reversed: forward is up)
      raster.depthBiasEnable = VK_TRUE;
      raster.depthBiasConstantFactor = 8.0f;
      raster.depthBiasSlopeFactor = 2.0f;
    }
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = !read;  // the shade pass: against the key pass's depth, not writing
    const bool blended =
        kind == Kind::Blend || kind == Kind::GlassDraw || kind == Kind::Marker || kind == Kind::ModelBlend || kind == Kind::Outline ||
        kind == Kind::Path || kind == Kind::MaterialView;
    depth.depthWriteEnable =
        shade || read || skyDraw || glassKey ? VK_FALSE : (blended && kind != Kind::GlassDraw ? VK_FALSE : VK_TRUE);
    // Reversed Z.
    depth.depthCompareOp = sunMap ? VK_COMPARE_OP_GREATER : VK_COMPARE_OP_GREATER_OR_EQUAL;
    VkPipelineColorBlendAttachmentState attachment{};
    attachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    if (blended) {
      attachment.blendEnable = VK_TRUE;
      attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
      attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      attachment.colorBlendOp = VK_BLEND_OP_ADD;
      attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
      attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
      attachment.alphaBlendOp = VK_BLEND_OP_ADD;
    }
    // One target each: the key pass's the keys, the shade pass's the pixels' own (the glass's shade draw writes none).
    if (kind == Kind::GlassShade) attachment.colorWriteMask = 0;
    // BXSS's words beside the main draw's colour; what's blended over a face takes its share of the alpha that
    // says the pixel is one.
    const bool main = !key && !glassKey && !shade && !sunMap;
    VkPipelineColorBlendAttachmentState targets[2] = {attachment, {}};
    if (main && codesOn_) {
      targets[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      if (kind == Kind::Solid || kind == Kind::Model || kind == Kind::Rig || kind == Kind::Leaves || kind == Kind::Sprite ||
          kind == Kind::GlassCode)
        targets[1].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
    }
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    if (key) targets[1].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
    blend.attachmentCount = (main || key) && codesOn_ ? 2 : 1;
    blend.pAttachments = targets;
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
    gp.layout = layout ? layout : sets_.drawLayout;
    gp.renderPass = key ? texels_.keyPass() : glassKey ? texels_.glassKeyPass() : shade ? texels_.shadePass() : read ? (codesOn_ ? codesLoadPass_ : texels_.mainPass()) : sunMap ? sunMap_.renderPass() : codesOn_ ? codesPass_ : renderPass_;
    VkPipeline built = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(dev, cache.handle(), 1, &gp, nullptr, &built) != VK_SUCCESS) {
      log::error("the {} pipeline didn't build", fs);
      return *slot != VK_NULL_HANDLE;
    }
    if (*slot) vkDestroyPipeline(dev, *slot, nullptr);
    *slot = built;
    return true;
  };
  bool ok = build("terrain.vert", codesOn_ ? "terrain.cutcode" : "terrain.frag", Kind::Solid, &pipeline_);
  ok = build("terrain.vert", codesOn_ ? "terrain.opaquecode" : "terrain.opaque", Kind::Solid, &opaquePipeline_) && ok;
  ok = build("terrain.vert", "terrain.blend", Kind::Blend, &blendPipeline_) && ok;
  ok = build("terrain.vert", "terrain.blend", Kind::GlassDraw, &glassDrawPipeline_) && ok;
  if (fieldSun_) ok = build("terrain.vert", codesOn_ ? "terrain.blendtracedcode" : "terrain.blendtraced", codesOn_ ? Kind::GlassCode : Kind::GlassDraw, &glassTracedPipeline_) && ok;
  ok = build("sprite.vert", codesOn_ ? "sprite.code" : "sprite.frag", Kind::Sprite, &spritePipeline_) && ok;
  ok = build("marker.vert", "marker.frag", Kind::Marker, &markerPipeline_) && ok;
  ok = build("outline.vert", "outline.frag", Kind::Outline, &outlinePipeline_) && ok;
  ok = build("path.vert", "path.frag", Kind::Path, &pathPipeline_) && ok;
  ok = build("smoke.vert", "smoke.frag", Kind::Smoke, &smoke_.pipeline) && ok;
  ok = build("leaves.vert", codesOn_ ? "leaves.code" : "leaves.frag", Kind::Leaves, &leaves_.pipeline) && ok;
  ok = build("model.vert", codesOn_ ? "model.code" : "model.frag", Kind::Model, &models_.pipeline) && ok;
  ok = build("model.vert", "model.blend", Kind::ModelBlend, &models_.blendPipeline) && ok;
  ok = build("model.vert", "model.flame", Kind::ModelBlend, &models_.flamePipeline) && ok;
  ok = build("rig.vert", codesOn_ ? "rig.code" : "rig.frag", Kind::Rig, &rigs_.pipeline) && ok;
  ok = build("sky.vert", "sky.frag", Kind::Sky, &sky_.pipeline) && ok;
  ok = build("particles.vert", "particles.frag", Kind::Particle, &particles_.drawPipeline, particles_.layout()) && ok;
  ok = build("particles.matview.vert", "particles.matview.frag", Kind::MaterialView, &particles_.materialPipeline,
             particles_.layout()) && ok;
  // The particles' kernels (particles.slang): the sim lights them through the field on Tier B.
  for (auto [name, slot] : {std::pair{"particles.args", &particles_.argsPipeline}, std::pair{"particles.emit", &particles_.emitPipeline},
                            std::pair{"particles.sim", &particles_.simPipeline}}) {
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = shaders.module(name);
    cp.stage.pName = "main";
    cp.stage.pSpecializationInfo = scaleSpecialization(fieldSun_);
    cp.layout = particles_.computeLayout();
    VkPipeline made = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(dev, cache.handle(), 1, &cp, nullptr, &made) != VK_SUCCESS) {
      log::error("the {} pipeline didn't build", name);
      ok = ok && *slot != VK_NULL_HANDLE;
      continue;
    }
    if (*slot) vkDestroyPipeline(dev, *slot, nullptr);
    *slot = made;
  }
  if (texels_.on()) {
    ok = build("terrain.vert", codesOn_ ? "terrain.keycode" : "terrain.key", Kind::Key, &texels_.keyPipeline) && ok;
    ok = build("terrain.vert", codesOn_ ? "terrain.keycutcode" : "terrain.keycut", Kind::Key, &texels_.keyCutPipeline) && ok;
    ok = build("model.vert", codesOn_ ? "model.keycode" : "model.key", Kind::KeyModel, &texels_.keyModelPipeline) && ok;
    ok = build("terrain.vert", "terrain.shade", Kind::Shade, &texels_.shadePipeline) && ok;
    ok = build("terrain.vert", "terrain.shadecut", Kind::Shade, &texels_.shadeCutPipeline) && ok;  // the cut-outs: keyed a texel each
    if (fieldSun_) {  // the glass's sun and lights, a texel's once (Tier B)
      ok = build("terrain.vert", "terrain.keyglass", Kind::GlassKey, &texels_.glassKeyPipeline) && ok;
      ok = build("terrain.vert", "terrain.shadeglass", Kind::GlassShade, &texels_.glassShadePipeline) && ok;
    }
    ok = build("model.vert", "model.shade", Kind::ShadeModel, &texels_.shadeModelPipeline) && ok;
    ok = build("texel.read.vert", "texel.read.frag", Kind::Read, &texels_.readPipeline) && ok;
    ok = texels_.buildKernels(shaders, cache) && ok;
  }
  if (fieldSun_) {
    ok = build("terrain.sunmap.vert", "terrain.sunmap.frag", Kind::SunMap, &sunMap_.pipeline) && ok;
    ok = build("model.vert", "model.sunmap.frag", Kind::SunMapModel, &sunMap_.modelPipeline) && ok;
  }

  {
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = shaders.module("leaves.light");
    cp.stage.pName = "main";
    cp.stage.pSpecializationInfo = scaleSpecialization(fieldSun_);  // Tier B: lit through the field
    cp.layout = sets_.computeLayout;
    VkPipeline built = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(dev, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
      log::error("the leaves.light pipeline didn't build");
      ok = ok && leaves_.lightPipeline != VK_NULL_HANDLE;
    } else {
      if (leaves_.lightPipeline) vkDestroyPipeline(dev, leaves_.lightPipeline, nullptr);
      leaves_.lightPipeline = built;
      leaves_.relight();
    }
  }
  // Tier B's smoke light (smokefield.slang), on the leaves' layout: the draw's sets.
  if (fieldSun_) {
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = shaders.module("smoke.field");
    cp.stage.pName = "main";
    cp.stage.pSpecializationInfo = scaleSpecialization(true);
    cp.layout = sets_.computeLayout;
    VkPipeline built = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(dev, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
      log::error("the smoke.field pipeline didn't build");
      ok = ok && smoke_.fieldPipeline != VK_NULL_HANDLE;
    } else {
      if (smoke_.fieldPipeline) vkDestroyPipeline(dev, smoke_.fieldPipeline, nullptr);
      smoke_.fieldPipeline = built;
      smoke_.relight();
    }
    // The room meter, from the field (fieldroom.slang); the rigs' texels' light (rig.slang).
    for (auto [name, slot] : {std::pair{"room.field", &room_.fieldPipeline}, std::pair{"room.fieldease", &room_.fieldEasePipeline},
                              std::pair{"rig.light", &rigs_.lightPipeline}}) {
      if (kPhoneTierB && slot == &rigs_.lightPipeline) continue;  // too big for Mali's compiler: the rigs light themselves as they draw
      cp.stage.module = shaders.module(name);
      VkPipeline made = VK_NULL_HANDLE;
      if (vkCreateComputePipelines(dev, cache.handle(), 1, &cp, nullptr, &made) != VK_SUCCESS) {
        log::error("the {} pipeline didn't build", name);
        ok = ok && *slot != VK_NULL_HANDLE;
        continue;
      }
      if (*slot) vkDestroyPipeline(dev, *slot, nullptr);
      *slot = made;
    }
  }
  // The box light's walks, and the smoke cubes' light.
  for (auto [name, slot] : {std::pair{"boxlight.sky", &box_.skyPipeline}, std::pair{"boxlight.sun", &box_.sunPipeline},
                            std::pair{"boxlight.compose", &box_.composePipeline},
                            std::pair{"boxlight.smoke", &smoke_.boxPipeline},
                            std::pair{"boxlight.room", &room_.pipeline}, std::pair{"boxlight.roomease", &room_.easePipeline},
                            std::pair{"boxlight.lamp", &box_.lampPipeline}, std::pair{"boxlight.card", &box_.cardPipeline},
                            std::pair{"boxlight.lampcard", &box_.lampCardPipeline}}) {
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = shaders.module(name);
    cp.stage.pName = "main";
    cp.stage.pSpecializationInfo = scaleSpecialization();
    cp.layout = sets_.walkLayout;
    VkPipeline built = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(dev, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
      log::error("the {} pipeline didn't build", name);
      ok = ok && *slot != VK_NULL_HANDLE;
      continue;
    }
    if (*slot) vkDestroyPipeline(dev, *slot, nullptr);
    *slot = built;
  }
  // Tier C's GI: without its kernels it stays off.
  for (auto [name, slot] : {std::pair{"flood.shift", &flood_.shiftPipeline}, std::pair{"flood.inject", &flood_.injectPipeline},
                            std::pair{"flood.step", &flood_.stepPipeline}}) {
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = shaders.module(name);
    cp.stage.pName = "main";
    cp.stage.pSpecializationInfo = scaleSpecialization();
    cp.layout = flood_.layout();
    VkPipeline built = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(dev, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
      log::error("the {} pipeline didn't build", name);
      continue;
    }
    if (*slot) vkDestroyPipeline(dev, *slot, nullptr);
    *slot = built;
  }
  // The carry's kernels: without them a moved window is walked whole.
  for (auto [name, slot] : {std::pair{"boxcarry.bricks", &box_.carryBricksPipeline}, std::pair{"boxcarry.runs", &box_.carryRunsPipeline}}) {
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = shaders.module(name);
    cp.stage.pName = "main";
    cp.layout = box_.carryLayout();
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
  box_.walkAll();
  return ok;
}

bool TerrainPass::resize(VkExtent2D extent, VkImageView scene) {
  texels_.dropDepth();
  freeTarget();
  sceneExtent_ = extent;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = depthFormat_;
  ci.extent = {extent.width, extent.height, 1};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | (codesOn_ ? VK_IMAGE_USAGE_SAMPLED_BIT : 0u);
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
  if (codesOn_) {
    ci.format = vi.format = kCodesFormat;
    ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (vmaCreateImage(gpu_->allocator, &ci, &ai, &codes_, &codesMemory_, nullptr) != VK_SUCCESS) {
      log::error("terrain: can't allocate BXSS's codes ({}x{})", extent.width, extent.height);
      return false;
    }
    vi.image = codes_;
    vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    if (vkCreateImageView(gpu_->device, &vi, nullptr, &codesView_) != VK_SUCCESS) return false;
  }
  const VkImageView views[3] = {scene, codesOn_ ? codesView_ : depthView_, depthView_};
  VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  fb.renderPass = codesOn_ ? codesPass_ : renderPass_;
  fb.attachmentCount = codesOn_ ? 3 : 2;
  fb.pAttachments = views;
  fb.width = extent.width;
  fb.height = extent.height;
  fb.layers = 1;
  if (vkCreateFramebuffer(gpu_->device, &fb, nullptr, &framebuffer_) != VK_SUCCESS) return false;
  fitCache();
  return true;
}

void TerrainPass::setTexelCache(bool on) {
  if (on == texels_.on()) return;
  vkDeviceWaitIdle(gpu_->device);
  texels_.setOn(on);
  if (on && !texels_.built() && shaders_ && cache_) buildPipeline(*shaders_, *cache_);
}

void TerrainPass::fitCache() {
  if (!texels_.fit(sceneExtent_, depthView_, codesView_)) return;
  writeField();  // the sun kernel's field
  sunMap_.bindTo(sets_.draw, sets_.kernel);  // and the sun map
  writeLampSet();  // and the lamp kernel's lights and cards
  writeReflectSet();  // and the reflections' art and model faces
}

void TerrainPass::update() {
  fitCache();
  box_.beginUpdate(boxScene());
  // New art (a reload): uploaded, and the mesh and light made again, since
  // the layers and looks (see-through faces, light through glass) may differ.
  if (artGeneration_ != uploadedArt_) {
    box_.invalidate();
    vkDeviceWaitIdle(gpu_->device);
    uploadedArt_ = artGeneration_;
    uploadArt();
    mesh_.invalidate();
  }
  if (frame_.pbr != pbrArt_) {  // the `pbr` module turned: the other albedo
    vkDeviceWaitIdle(gpu_->device);
    uploadArt();
  }
  if (spriteGeneration_ != uploadedSprites_) {
    vkDeviceWaitIdle(gpu_->device);
    uploadedSprites_ = spriteGeneration_;
    uploadSprites();
  }
  rigs_.update();
  particles_.update(world_, art_, artGeneration_, frame_,
                    gpu_->rayQuery && fieldSun_ ? WorldParticles::kTierA
                    : fieldSun_                 ? (kPhoneTierB ? WorldParticles::kTierBPhone : WorldParticles::kTierB)
                                                : WorldParticles::kTierC);
  const uint64_t atlasOf = models_.libraryGeneration();
  const bool modelsChanged = models_.update(frame_.forward);
  if (modelsChanged) {
    if (atlasOf != atlasWritten_) {  // a new atlas: its views
      atlasWritten_ = atlasOf;
      writeImages();
    }
    leaves_.updateTrees(models_);
    writeReflectSet();
  }
  const uint64_t revision = world_ ? world_->blocks().revision() : 0;
  leaves_.updateBlocks(world_, revision, models_);
  // What a light that can't be made leaves undrawn is retired, as an edit's (no wait).
  if (modelsChanged && world_ && world_ == mesh_.world() && revision == mesh_.revision() && !box_.updateModels()) freeMesh();
  if (world_ && world_ == mesh_.world() && !box_.updateTier()) freeMesh();
  if (world_ != mesh_.world() || revision != mesh_.revision()) {
    const auto chunks = mesh_.remesh(world_, art_, frame_.forward);
    mirrors_.refresh(mesh_, art_, artGeneration_, chunks ? &*chunks : nullptr);
    if (!box_.build()) freeMesh();  // no light to read: nothing drawn
  }
  {
    HITCH_SCOPE("terrain: move window");
    if (!box_.moveWindow(revision)) freeMesh();
  }
  lift_.update(world_, art_, interior_);
  // The translucent faces again, farthest first, once the camera has turned.
  const Vec3& f = frame_.forward;
  mesh_.sortFor(f);  // the old order retired, no wait
  models_.sortFor(f);
  box_.update();
  flood_.update(floodOn_ && frame_.boxLight, world_, art_, artGeneration_, box_, frame_);
}

// The reflections' bindings in the texel cache's kernel set (texelgi.slang
// reflectMain): the model faces (29) and their index (30), the terrain art
// (31) and its maps (32), the model atlas (33) and its maps (34).
void TerrainPass::writeReflectSet() {
  rigs_.writeKernelSet(sets_.kernel);
  // Before the images are made (and after they're gone): written once they are.
  if (!sets_.kernel || !albedo_.view() || !pbrMaps_.view() || !models_.atlasView() || !models_.mapsView()) return;
  if (!models_.hits()) return;
  const VkDescriptorBufferInfo buffers[2] = {{models_.quads() ? models_.quads() : models_.hits(), 0, VK_WHOLE_SIZE},
                                             {models_.hits(), 0, VK_WHOLE_SIZE}};
  const VkDescriptorImageInfo images[4] = {{VK_NULL_HANDLE, albedo_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, pbrMaps_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, models_.atlasView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, models_.mapsView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
  VkWriteDescriptorSet w[6] = {};
  for (uint32_t i = 0; i < 6; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = sets_.kernel;
    w[i].dstBinding = 29 + i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    if (i < 2) w[i].pBufferInfo = &buffers[i];
    else w[i].pImageInfo = &images[i - 2];
  }
  vkUpdateDescriptorSets(gpu_->device, 6, w, 0, nullptr);
}

void TerrainPass::recordBegin(VkCommandBuffer cmd) {
  ++recordCount_;
  box_.beginFrame();
  sets_.copies.begin(recordCount_);  // the sets written since, into this frame's copies
  drawing_ = false;  // till recordFrame says
  texels_.beginFrame(cmd);
}

void TerrainPass::recordSunMap(VkCommandBuffer cmd) {
  if (!lighting_) return;  // a job is reading it
  sunMap_.record(cmd,
                 {.on = fieldSun_, .sunDir = frame_.sunDir, .around = frame_.focus ? *frame_.focus : frame_.eye, .mesh = &mesh_,
                  .modelBoxes = &models_.boxes(), .models = models_.built(), .modelSolidCount = models_.solidCount(), .layout = sets_.drawLayout,
                  .drawSet = sets_.draw},
                 sets_.copies);
}

void TerrainPass::recordArtUploads(VkCommandBuffer cmd) {
  albedo_.recordUpload(cmd);
  sheets_.recordUpload(cmd);
  sheetDist_.recordUpload(cmd);
  rigs_.recordUpload(cmd);
  models_.recordUpload(cmd);
  pbrMaps_.recordUpload(cmd);
}

void TerrainPass::recordLight(VkCommandBuffer cmd) {
  HITCH_SCOPE("terrain: light");
  box_.setScene(boxScene());
  smoke_.beginSlice();
  {
    GPU_ZONE("smoke and lift uploads");
    newList_ = smoke_.recordUploads(cmd, interior_.active);  // the walks march the smoke
    lift_.recordUpload(cmd, interior_);
  }
  walked_ = box_.record(cmd, newList_, interior_.active);
  flood_.record(cmd, frame_);
  // Tier B's lights' list, before the leaves' and the smoke's light read it.
  {
    GPU_ZONE("field lamps");
    fieldLights_.record(cmd, lights_, fieldSun_, frame_.focus ? *frame_.focus : frame_.eye,
                        static_cast<float>(frame_.lampLightField), fieldChanges_);
  }
}

// What the box light is made of and lit by, as it stands.
LightVolume::Scene TerrainPass::boxScene() const {
  return {.world = world_, .art = art_, .models = &models_, .lights = lights_, .smoke = &smoke_, .frame = &frame_,
          .lift = lift_.buffer(), .room = room_.buffer(), .cards = cardBuffer_};
}

// The leaves' and the smoke's light, after the lights' lists.
void TerrainPass::recordLeavesSmoke(VkCommandBuffer cmd) {
  leaves_.recordLight(cmd, frame_,
                      {.field = fieldSun_, .fieldChanges = fieldChanges_, .lampUploads = fieldLights_.uploads(), .boxMade = box_.made(),
                       .walked = walked_.walked, .lampsChanged = walked_.lampsWalked, .skip = skip_});
  if (fieldSun_) {
    GPU_ZONE("smoke light");
    smoke_.recordFieldLight(cmd, frame_, newList_, fieldChanges_, fieldLights_.uploads(), texels_.giRan());
  } else if (walked_.relight) {
    GPU_ZONE("smoke light");
    // The cubes' light changes only with the walks, the list, the lights, or a cloud rolling out.
    smoke_.recordBoxLight(cmd, box_, frame_.sunDir, walked_.full);
  }
}

void TerrainPass::recordRoomPass(VkCommandBuffer cmd) {
  roomDt_ += interior_.dt;
  if (aside_ && fieldSun_) return;  // the job's (recordRays): its rays are as long as any
  InteriorFrame interior = interior_;
  interior.dt = std::exchange(roomDt_, 0.0);
  room_.record(cmd, frame_, interior, fieldSun_, box_, smoke_.count());
}

std::string TerrainPass::boxLightStats() const {
  return box_.stats() + (box_.made() && !box_.stub() ? std::format("; {} leaf faces lit", leaves_.facesLit()) : std::string{});
}

// The wind and the player for the leaves and the smoke, the rigs' faces, this frame's shadow cards.
void TerrainPass::recordCards(VkCommandBuffer cmd) {
  leaves_.recordWind(cmd, frame_);
  rigs_.recordFaces(cmd, frame_.rigs, fieldSun_);
  // This frame's shadow cards, after the last frames' reads of them.
  {
    GPU_ZONE("cards");
    // A sprite a rig stands in casts no card: the rig's boxes do.
    std::vector<const SpriteDraw*> carded;
    for (const SpriteDraw& s : frame_.sprites) {
      if (!s.hidden && carded.size() < static_cast<size_t>(kMaxSpriteCards)) carded.push_back(&s);
    }
    const size_t count = carded.size();
    std::vector<float> cards(4 * (1 + 2 * count), 0.0f);
    cards[0] = static_cast<float>(count);
    cards[1] = spriteHalfWidth_;  // the contact discs' radius, in pixels (cardshadow.slang spriteContact)
    for (size_t i = 0; i < count; ++i) {
      const SpriteDraw& s = *carded[i];
      float* c = &cards[4 * (1 + 2 * i)];
      c[0] = static_cast<float>(s.feet.x);
      c[1] = static_cast<float>(s.feet.y);
      c[2] = static_cast<float>(s.feet.z);
      c[3] = static_cast<float>(s.facing);
      c[4] = static_cast<float>(s.layer);
      c[5] = static_cast<float>(s.column);
      c[6] = static_cast<float>(s.shadowRow);
      c[7] = static_cast<float>(spriteFeetRow_);
    }
    rigs_.appendShadows(frame_.rigs, cards);
    VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = cardBuffer_;
    b.size = VK_WHOLE_SIZE;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b,
                         0, nullptr);
    vkCmdUpdateBuffer(cmd, cardBuffer_, 0, cards.size() * sizeof(float), cards.data());
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &b,
                         0, nullptr);
    box_.recordCards(cmd, cards, count, spriteFeetRow_);  // over the light cells (Tier C)
    box_.recordLampCards(cmd, cards, count, spriteFeetRow_);
  }
}

// What the cache's steps and the draws share this frame (their push
// constants, whether they run), the sky's uploads, and the mirrors packed.
void TerrainPass::recordFrame(VkCommandBuffer cmd, VkExtent2D extent) {
  drawing_ = pipeline_ && mesh_.anyVertices() && box_.ready();
  texels_.begin({.extent = extent, .push = &framePush_, .drawing = drawing_, .fieldSun = fieldSun_, .fieldChanges = fieldChanges_,
                 .blocks = world_ ? world_->blocks().revision() : 0, .skip = skip_, .lighting = lighting_, .aside = aside_, .sparse = sparse_});
  WorldPush push{};
  push.misc[1] = texels_.widthWord();
  push.misc[2] = texels_.dataWord();
  // GI's gain for a texel the cache has no slot for (it reads the bounce itself), 0 with no GI this frame.
  push.misc[3] = texels_.giRan() ? static_cast<float>(frame_.giStrength) : 0.0f;
  auto pushFrame = [&] {
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) push.rows[r][c] = frame_.viewProjection.m[r][c];
    }
    push.sun[0] = static_cast<float>(frame_.sunDir.x);
    push.sun[1] = static_cast<float>(frame_.sunDir.y);
    push.sun[2] = static_cast<float>(frame_.sunDir.z);
    push.sun[3] = static_cast<float>(frame_.sun);
    push.light[0] = static_cast<float>(frame_.ambient);
    // With Tier C's GI what gets in is worked out: less is left for free.
    push.light[1] = static_cast<float>(flood_.ready() ? std::min(frame_.skyFloor, frame_.giFloor) : frame_.skyFloor);
    // bits: box light, voxel AO, PBR (pbr.slang; 8 / 16 / 24 its debug views), glass_view's glassMain views (bits 5-7)
    push.light[2] = (frame_.boxLight ? 1.0f : 0.0f) + (frame_.voxelAO ? 2.0f : 0.0f) + (frame_.pbr ? 4.0f : 0.0f) +
                    static_cast<float>(8 * (frame_.pbrView <= 3 ? std::max(frame_.pbrView, 0) : 0)) +  // the mirror view: the texel cache's only
                    static_cast<float>(32 * (frame_.glassView >= 1 && frame_.glassView <= 4 ? frame_.glassView : 0));
    push.light[2] += static_cast<float>(256 * std::clamp(static_cast<int>(std::lround(pictureShare_)), 1, 15));  // terrain.slang terrainKeyLevel
    if (pictureArt_) push.light[2] += 4096.0f;  // terrain.slang artFarAt
    push.light[3] = static_cast<float>(interior_.dark);
    push.debug[0] = static_cast<float>(skip_);
    push.misc[0] = static_cast<float>(smoke_.now());
    for (int a = 0; a < 3; ++a) push.debug[1 + a] = static_cast<float>(interior_.origin[a]);
  };
  pushFrame();
  {
    GPU_ZONE("sky uploads");
    sky_.recordUploads(cmd, frame_.sky, frame_.eye, frame_.viewProjection);  // outside the render pass
  }
  if (mirrors_.made() && art_ && artGeneration_ != mirrors_.artGeneration()) {
    mirrors_.refresh(mesh_, art_, artGeneration_, nullptr);  // the art changed with no new mesh
  }
  // Tier B's, with PBR (its maps say what reflects); terrain_skip 8192 (PBR's maps) or 65536 turns it off.
  // after the lights' list (it names lights in it); none packed when the cache doesn't run (nothing writes their texels)
  // Only as the rays run (they alone read it): the list a job is given is whole, and its "all this frame" isn't missed.
  if (lighting_)
    mirrors_.record(cmd,
                  texels_.runs() && fieldSun_ && frame_.pbr && (skip_ & (8192u | 65536u)) == 0 && texels_.takesMirrors() && !mirrors_.empty(),
                  frame_, fieldLights_, fieldBox_, fieldChanges_);
  framePush_ = push;
}

void TerrainPass::recordParticles(VkCommandBuffer cmd) {
  if (!drawing_) return;
  particles_.recordSim(cmd, framePush_, frame_);
}

// The frame's rays as a job on the compute queue. What the frames after it
// write over (the casters, the lights, the mirrors) is copied for it first, in
// this frame's commands.
void TerrainPass::recordRays(VkCommandBuffer frame, VkCommandBuffer job) {
  struct Input {
    VkBuffer from;
    VkDeviceSize bytes;
    uint32_t drawBinding, kernelBinding;
  };
  const Input inputs[kRayInputs] = {{cardBuffer_, cardBytes_, 5, 25},
                                    {fieldLights_.buffer(), FieldLights::bytes(), 24, 24},
                                    {mirrors_.list(), Mirrors::listBytes(), 37, 37}};
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(frame, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  std::vector<DescriptorCopies::Swap> swaps;
  for (int i = 0; i < kRayInputs; ++i) {
    if (!inputs[i].from) continue;
    if (!rayInputs_[i]) {
      VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      bi.size = inputs[i].bytes;
      bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      VmaAllocationCreateInfo ai{};
      ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
      if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &rayInputs_[i], &rayInputMemory_[i], nullptr) != VK_SUCCESS) continue;
    }
    const VkBufferCopy copy{0, 0, inputs[i].bytes};
    vkCmdCopyBuffer(frame, inputs[i].from, rayInputs_[i], 1, &copy);
    swaps.push_back({sets_.draw, inputs[i].drawBinding, rayInputs_[i]});
    swaps.push_back({sets_.kernel, inputs[i].kernelBinding, rayInputs_[i]});
  }
  sets_.copies.job(std::move(swaps));
  recordRigLightPass(job, true);
  InteriorFrame interior = interior_;
  interior.dt = std::exchange(roomDt_, 0.0);
  if (fieldSun_) room_.record(job, frame_, interior, true, box_, smoke_.count(), true);
  texels_.recordJob(job);
  sets_.copies.jobEnd();
}

// The rigs' light before the cache (its marches' latency beside the key and shade passes), waited for
// only before the main pass draws them (the graph's barrier); the mirror texels it reads are last frame's.
void TerrainPass::recordRigLightPass(VkCommandBuffer cmd, bool aside) {
  if (!drawing_) return;
  const VkDescriptorSet sets[2] = {sets_.bound(sets_.draw), sets_.bound(sets_.smoke)};
  rigs_.recordLight(cmd, sets_.computeLayout, sets, &framePush_, sizeof framePush_, aside);
}

void TerrainPass::recordDraw(VkCommandBuffer cmd, VkExtent2D extent) {
  HITCH_SCOPE("terrain: draw");
  const bool drawing = drawing_, cached = texels_.runs();
  const WorldPush& push = framePush_;
  // The rigs' light: the graph's barrier (renderer.cpp, before GI so the main pass doesn't wait for it).
  VkClearValue clears[3]{};
  clears[0].color = {{static_cast<float>(frame_.sky.horizon.x), static_cast<float>(frame_.sky.horizon.y),
                      static_cast<float>(frame_.sky.horizon.z), 1.0f}};
  clears[codesOn_ ? 2 : 1].depthStencil = {0.0f, 0};  // reversed Z: far is 0
  VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  rb.renderPass = cached ? (codesOn_ ? codesLoadPass_ : texels_.mainPass()) : codesOn_ ? codesPass_ : renderPass_;
  rb.framebuffer = framebuffer_;
  rb.renderArea = {{0, 0}, extent};
  rb.clearValueCount = codesOn_ ? 3 : 2;
  rb.pClearValues = clears;
  GPU_ZONE("draw");
  vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
  if (drawing) {
    const VkViewport viewport{0, 0, static_cast<float>(extent.width), static_cast<float>(extent.height), 0, 1};
    const VkRect2D scissor{{0, 0}, extent};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkDescriptorSet drawSets[2] = {sets_.bound(sets_.draw), sets_.bound(sets_.smoke)};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sets_.drawLayout, 0, 2, drawSets, 0, nullptr);
    const VkDeviceSize offset = 0;
    const VkBuffer bound0 = mesh_.anyVertices();
    vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &offset);
    if (cached) {
      GPU_ZONE("draw: texel read");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, texels_.readPipeline);
      const VkDescriptorSet drawSet = sets_.bound(sets_.draw);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sets_.drawLayout, 0, 1, &drawSet, 0, nullptr);
      vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 3, 1, 0, 0);
    }
    // 1. The terrain, unless the visible-texel table filled its pixels.
    if (mesh_.indexCount() && !cached) {
      if (opaquePipeline_) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaquePipeline_);
        vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(push), &push);
        for (const auto& [key, g] : mesh_.groups()) {
          if (!g.opaqueCount) continue;
          vkCmdBindVertexBuffers(cmd, 0, 1, &g.vertices, &offset);
          vkCmdBindIndexBuffer(cmd, g.indices, 0, VK_INDEX_TYPE_UINT32);
          vkCmdDrawIndexed(cmd, g.opaqueCount, 1, 0, 0, 0);
        }
      }
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
      vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(push), &push);
      for (const auto& [key, g] : mesh_.groups()) {
        const uint32_t from = opaquePipeline_ ? g.opaqueCount : 0;
        if (g.indexCount <= from) continue;
        vkCmdBindVertexBuffers(cmd, 0, 1, &g.vertices, &offset);
        vkCmdBindIndexBuffer(cmd, g.indices, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, g.indexCount - from, 1, from, 0, 0);
      }
      vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &offset);
    }
    // ... and the faces lifted blocks hid.
    if (lift_.revealedCount()) {
      GPU_ZONE("draw: revealed");
      // Their own pipeline (the cut faces'): after the read, the bound one is a fullscreen triangle's.
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
      vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(push), &push);
      lift_.drawRevealed(cmd);
      vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &offset);
    }
    // ... and the placed models.
    if (models_.pipeline && models_.solidCount() && !cached) {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, models_.pipeline);
      vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 6 * models_.solidCount(), 1, 0, 0);
    }
    // ... and the trees' leaves.
    if (leaves_.pipeline && leaves_.count()) {
      GPU_ZONE("draw: leaves");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, leaves_.pipeline);
      vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 6, leaves_.count(), 0, 0);
    }
    // 2. The sprites, each its own card.
    if (spritePipeline_ && !frame_.sprites.empty()) {
      GPU_ZONE("draw: sprites");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, spritePipeline_);
      SpritePush sp{};
      std::memcpy(sp.rows, push.rows, sizeof sp.rows);
      std::memcpy(sp.sun, push.sun, sizeof sp.sun);
      std::memcpy(sp.light, push.light, sizeof sp.light);
      if (frame_.skyOcclusion) sp.light[2] += 4.0f;  // bit 4: the sky's occlusion (Tier B, sprite.slang)
      for (const SpriteDraw& s : frame_.sprites) {
        if (s.hidden) continue;
        const size_t number = static_cast<size_t>(&s - frame_.sprites.data()) + 1;
        sp.light[3] = number <= 8 ? static_cast<float>(number) : 0.0f;  // BXSS's word (bxss.slang kSprites)
        sp.card[0] = static_cast<float>(s.feet.x);
        sp.card[1] = static_cast<float>(s.feet.y);
        sp.card[2] = static_cast<float>(s.feet.z);
        sp.card[3] = static_cast<float>(frame_.heading);
        sp.frame[0] = static_cast<float>(s.layer);
        sp.frame[1] = static_cast<float>(s.column);
        sp.frame[2] = static_cast<float>(s.row);
        sp.frame[3] = static_cast<float>(spriteFeetRow_);
        vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(sp), &sp);
        vkCmdDraw(cmd, 6, 1, 0, 0);
      }
    }
    // ... and the rigs (render/rigs.h): every posed face at once.
    if (rigs_.pipeline && rigs_.faceCount()) {
      GPU_ZONE("draw: rigs");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rigs_.pipeline);
      vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 6 * rigs_.faceCount(), 1, 0, 0);
    }
    // ... and the particles: cards, alpha tested, writing depth (render/world_particles.h).
    particles_.recordDraw(cmd, push);
    // The material view (material_view): the terrain tinted by a property of each face's material.
    if (mesh_.indexCount() && particles_.beginMaterialView(cmd, push)) {
      for (const auto& [key, g] : mesh_.groups()) {
        if (!g.indexCount) continue;
        vkCmdBindVertexBuffers(cmd, 0, 1, &g.vertices, &offset);
        vkCmdBindIndexBuffer(cmd, g.indices, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, g.indexCount, 1, 0, 0, 0);
      }
      vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &offset);
    }
    // ... and the sky, where nothing opaque is (the translucent go over it).
    {
      GPU_ZONE("draw: sky");
      sky_.recordDraw(cmd);
    }
    // The translucent faces, farthest first, writing depth when traced (TexelCache::glassTraced: drawn opaque,
    // before what's blended over them), else after the hover border (5).
    const VkBuffer blendVertices = mesh_.blendVertices();
    const auto drawTranslucent = [&](VkPipeline pipeline) {
      GPU_ZONE("draw: translucent");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(push), &push);
      vkCmdBindVertexBuffers(cmd, 0, 1, &blendVertices, &offset);
      vkCmdBindIndexBuffer(cmd, mesh_.blendIndices(), 0, VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexed(cmd, mesh_.blendCount(), 1, 0, 0, 0);
      vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &offset);
    };
    const bool translucent = blendPipeline_ && mesh_.blendCount() && mesh_.blendVertices();
    const bool traced = texels_.glassTraced() && glassDrawPipeline_;
    const bool plain = glassTracedPipeline_ && frame_.glassView == 0 && frame_.pbrView == 0;  // no debug view: fsBlendTraced
    if (translucent && traced) drawTranslucent(plain ? glassTracedPipeline_ : glassDrawPipeline_);
    // 3. The smoke's cubes.
    if (smoke_.pipeline && smoke_.count()) {
      GPU_ZONE("draw: smoke");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, smoke_.pipeline);
      vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 36, smoke_.count(), 0, 0);
    }
    // 4. The hover border, and a clicked walk's destination's.
    // (With BXSS's codes, the resolve draws these three at the picture's size: bxss.slang overlayAt; not bxss_lite's.)
    for (const auto* marker : {&frame_.marker, &frame_.goal}) {
      if (!markerPipeline_ || !*marker || overlaysAside_) continue;
      const TileMarker& m = **marker;
      MarkerPush mp{};
      std::memcpy(mp.rows, push.rows, sizeof mp.rows);
      mp.colour[0] = static_cast<float>(m.colour.x);
      mp.colour[1] = static_cast<float>(m.colour.y);
      mp.colour[2] = static_cast<float>(m.colour.z);
      mp.colour[3] = static_cast<float>(m.alpha);
      mp.centre[0] = static_cast<float>(m.centre.x);
      mp.centre[1] = 2.0f / static_cast<float>(std::max(sceneExtent_.height, 1u));  // marker.slang's smoothing
      mp.centre[2] = static_cast<float>(m.centre.z);
      mp.centre[3] = static_cast<float>(m.half);
      for (int i = 0; i < 8; ++i) mp.heights[i] = static_cast<float>(m.heights[i]);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, markerPipeline_);
      vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(mp), &mp);
      vkCmdDraw(cmd, 48, 1, 0, 0);
    }
    // ... and its path, a draw a piece, each cut at its bends' mitres (path.slang), so they don't overlap.
    if (pathPipeline_ && frame_.pathLine.size() >= 2 && !overlaysAside_) {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pathPipeline_);
      const Vec3& c = frame_.pathColour;
      const std::vector<Vec3>& line = frame_.pathLine;
      const auto way = [&](size_t i) {  // piece i's way over the ground (x, z)
        const double x = line[i + 1].x - line[i].x, z = line[i + 1].z - line[i].z, l = std::hypot(x, z);
        return l > 1e-6 ? std::array<double, 2>{x / l, z / l} : std::array<double, 2>{0, 0};
      };
      const auto mitre = [&](size_t i, float* out) {  // between pieces i - 1 and i
        const auto p = way(i - 1), q = way(i);
        const double x = p[0] + q[0], z = p[1] + q[1], l = std::hypot(x, z);
        out[0] = l > 1e-6 ? static_cast<float>(x / l) : static_cast<float>(q[0]);
        out[1] = l > 1e-6 ? static_cast<float>(z / l) : static_cast<float>(q[1]);
      };
      for (size_t i = 0; i + 1 < line.size(); ++i) {
        const Vec3& a = line[i];
        const Vec3& b = line[i + 1];
        float pp[32] = {};
        if (i > 0) mitre(i, pp + 28);
        if (i + 2 < line.size()) mitre(i + 1, pp + 30);
        std::memcpy(pp, push.rows, sizeof(float) * 16);
        const float values[12] = {static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z),
                                  static_cast<float>(frame_.pathAlpha), static_cast<float>(a.x), static_cast<float>(a.y),
                                  static_cast<float>(a.z), static_cast<float>(frame_.pathWidth), static_cast<float>(b.x),
                                  static_cast<float>(b.y), static_cast<float>(b.z),
                                  2.0f / static_cast<float>(std::max(sceneExtent_.height, 1u))};  // path.slang's smoothing
        std::memcpy(pp + 16, values, sizeof values);
        vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof pp, pp);
        vkCmdDraw(cmd, 6, 1, 0, 0);
      }
    }
    // 5. The translucent faces, farthest first (unless drawn opaque before the smoke).
    if (translucent && !traced) drawTranslucent(blendPipeline_);
    // ... and the models' translucent faces, farthest first (after the solid quads in their buffer).
    if (models_.blendPipeline && models_.flamePipeline && models_.quadCount() > models_.solidCount()) {
      GPU_ZONE("draw: model translucent");
      vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof(push), &push);
      for (const WorldModels::BlendRun& r : models_.blendRuns()) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.flames ? models_.flamePipeline : models_.blendPipeline);
        vkCmdDraw(cmd, 6 * r.count, 1, 6 * r.first, 0);
      }
    }
    // 6. The outline round what's in reach to use, over everything (a lit
    // torch's flames too), a draw a box: only its rim (shaders/outline.slang).
    if (outlinePipeline_ && frame_.outline && !overlaysAside_) {
      const ObjectOutline& o = *frame_.outline;
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, outlinePipeline_);
      for (const auto& [lo, hi] : o.boxes) {
        float op[32] = {};
        std::memcpy(op, push.rows, sizeof(float) * 16);
        const float values[12] = {static_cast<float>(o.colour.x), static_cast<float>(o.colour.y),
                                  static_cast<float>(o.colour.z), static_cast<float>(o.alpha),
                                  static_cast<float>(lo.x),       static_cast<float>(lo.y),
                                  static_cast<float>(lo.z),       static_cast<float>(o.grow),
                                  static_cast<float>(hi.x),       static_cast<float>(hi.y),
                                  static_cast<float>(hi.z),       0.0f};
        const float eye[4] = {static_cast<float>(o.eye.x), static_cast<float>(o.eye.y), static_cast<float>(o.eye.z),
                               2.0f / static_cast<float>(std::max(sceneExtent_.height, 1u))};  // outline.slang's smoothing
        std::memcpy(op + 16, values, sizeof values);
        std::memcpy(op + 28, eye, sizeof eye);
        vkCmdPushConstants(cmd, sets_.drawLayout, kStages, 0, sizeof op, op);
        vkCmdDraw(cmd, 36, 1, 0, 0);
      }
    }
  }
  vkCmdEndRenderPass(cmd);
  texels_.endFrame(cmd);
}

void TerrainPass::freeTarget() {
  if (!gpu_) return;
  if (framebuffer_) vkDestroyFramebuffer(gpu_->device, framebuffer_, nullptr);
  if (depthView_) vkDestroyImageView(gpu_->device, depthView_, nullptr);
  if (depth_) vmaDestroyImage(gpu_->allocator, depth_, depthMemory_);
  if (codesView_) vkDestroyImageView(gpu_->device, codesView_, nullptr);
  if (codes_) vmaDestroyImage(gpu_->allocator, codes_, codesMemory_);
  codesView_ = VK_NULL_HANDLE;
  codes_ = VK_NULL_HANDLE;
  codesMemory_ = VK_NULL_HANDLE;
  framebuffer_ = VK_NULL_HANDLE;
  depthView_ = VK_NULL_HANDLE;
  depth_ = VK_NULL_HANDLE;
  depthMemory_ = VK_NULL_HANDLE;
}

void TerrainPass::freeMesh() {
  mesh_.free();
  mirrors_.clear();
}

void TerrainPass::destroy() {
  if (!gpu_) return;
  if (fieldDummy_) {
    vkDeviceWaitIdle(gpu_->device);
    vmaDestroyBuffer(gpu_->allocator, fieldDummy_, fieldDummyMemory_);
  }
  fieldDummy_ = VK_NULL_HANDLE, fieldDummyMemory_ = VK_NULL_HANDLE;
  fieldTiles_ = fieldBricks_ = VK_NULL_HANDLE;
  fieldSun_ = builtFieldSun_ = false;
  VkDevice dev = gpu_->device;
  freeTarget();
  freeMesh();
  mesh_.destroy();
  box_.destroy();
  flood_.destroy();
  albedo_.destroy();
  sheets_.destroy();
  sheetDist_.destroy();
  rigs_.destroy();
  models_.destroy();
  pbrMaps_.destroy();
  leaves_.destroy();
  if (cardBuffer_) vmaDestroyBuffer(gpu_->allocator, cardBuffer_, cardMemory_);
  cardBuffer_ = VK_NULL_HANDLE;
  cardMemory_ = VK_NULL_HANDLE;
  for (int i = 0; i < kRayInputs; ++i) {
    if (rayInputs_[i]) vmaDestroyBuffer(gpu_->allocator, rayInputs_[i], rayInputMemory_[i]);
    rayInputs_[i] = VK_NULL_HANDLE, rayInputMemory_[i] = VK_NULL_HANDLE;
  }
  fieldLights_.destroy();
  smoke_.destroy();
  particles_.destroy();
  room_.destroy();
  lift_.destroy();
  vkDeviceWaitIdle(gpu_->device);
  gpu_->retire.flush();  // what was retired, freed while the allocator's still here
  sky_.destroy();
  sunMap_.destroy();
  for (VkPipeline* p : {&pipeline_, &opaquePipeline_, &blendPipeline_, &glassDrawPipeline_, &glassTracedPipeline_, &spritePipeline_, &markerPipeline_, &outlinePipeline_, &pathPipeline_, &smoke_.pipeline, &box_.skyPipeline,
                        &box_.sunPipeline, &box_.composePipeline, &smoke_.boxPipeline, &room_.pipeline, &room_.easePipeline,
                        &room_.fieldPipeline, &room_.fieldEasePipeline,
                        &box_.lampPipeline, &box_.cardPipeline, &box_.lampCardPipeline, &models_.pipeline, &models_.blendPipeline, &models_.flamePipeline, &leaves_.pipeline, &leaves_.lightPipeline,
                        &smoke_.fieldPipeline,
                        &box_.carryBricksPipeline, &box_.carryRunsPipeline}) {
    if (*p) vkDestroyPipeline(dev, *p, nullptr);
    *p = VK_NULL_HANDLE;
  }
  texels_.destroy();
  for (VkPipelineLayout* l : {&sets_.drawLayout, &sets_.walkLayout, &sets_.computeLayout}) {
    if (*l) vkDestroyPipelineLayout(dev, *l, nullptr);
    *l = VK_NULL_HANDLE;
  }
  for (VkDescriptorSetLayout* l : {&drawSetLayout_, &walkSetLayout_, &smokeSetLayout_}) {
    if (*l) vkDestroyDescriptorSetLayout(dev, *l, nullptr);
    *l = VK_NULL_HANDLE;
  }
  if (pool_) vkDestroyDescriptorPool(dev, pool_, nullptr);
  if (sets_.linear) vkDestroySampler(dev, sets_.linear, nullptr);
  if (artSampler_) vkDestroySampler(dev, artSampler_, nullptr);
  artSampler_ = VK_NULL_HANDLE;
  pool_ = VK_NULL_HANDLE;
  sets_.linear = VK_NULL_HANDLE;
  sets_.draw = sets_.walk = sets_.smoke = VK_NULL_HANDLE;
  if (renderPass_) vkDestroyRenderPass(dev, renderPass_, nullptr);
  if (codesPass_) vkDestroyRenderPass(dev, codesPass_, nullptr);
  if (codesLoadPass_) vkDestroyRenderPass(dev, codesLoadPass_, nullptr);
  codesPass_ = codesLoadPass_ = VK_NULL_HANDLE;
  renderPass_ = VK_NULL_HANDLE;
  // A new device (a tier change) has none of the art: built again.
  atlasWritten_ = uploadedArt_ = uploadedSprites_ = UINT64_MAX;
  sets_.copies.clear();
  gpu_ = nullptr;
}

}  // namespace bxbe
