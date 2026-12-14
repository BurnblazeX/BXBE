#include "engine/render/terrain.h"
#include "engine/render/scale_spec.h"

#include <algorithm>
#include <chrono>
#include <set>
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
bool modelCellsChanged(std::vector<ModelBox> before, std::vector<ModelBox> after, int n);
}  // namespace
namespace {

constexpr VkFormat kSceneFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

struct Push {
  float rows[4][4];
  float sun[4];    // xyz toward the sun, w its light
  float light[4];  // x the ambient's light, y the sky floor, z 1 with the box light on
  float debug[4];  // x the parts of the shading left out (profiling)
  float misc[4];   // x seconds (the models' animated textures)
};
static_assert(sizeof(Push) <= 128);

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

constexpr VkFormat kArtFormat = VK_FORMAT_R8G8B8A8_SRGB;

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
  int32_t glass[4];  // x 1 when the world has glass, y the smoke cubes listed
  float world[4];    // xyz the light cell coordinate of world 0 (minus), w metres a cell
  float room0[4];    // the room meter: the mask's origin, the floor (or the frame's seconds, to ease)
  float room1[4];    // the roof, the ambient's light, the sun's, the sky floor
};
static_assert(sizeof(WalkPush) <= 128);

constexpr VkFormat kLightFormat = VK_FORMAT_R8G8B8A8_UNORM;
// How far the sun turns before its walks run again: a hundredth of a radian
// moves a shadow's edge a box only 50 boxes from its caster (WebBXB SUN_STEP).
const double kSunStep = std::cos(0.01);
// A turn's walks spread over this many frames, so no frame walks every cell.
// A pass ends long before the sun turns another step (every ~5 s of a 48 minute day).
constexpr uint32_t kRollFrames = 30;
// A moved window's walks (the sky's too) spread over this many: its cells
// carried across meanwhile, the new ones off the view's side.
constexpr uint32_t kMoveRollFrames = 60;
// A sprite frame's side in pixels (boxlight.slang cardShades).
constexpr double kCardFramePixels = 32;
// The per-cell buffers a moved window copies (recordCarry).
constexpr VkBufferUsageFlags kCellBufferUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr uint32_t kWalkGroup = 64;  // the kernels' numthreads
// A moved window's old light is freed this many records after the frame that
// copies from it: by then that frame's fence has passed (two in flight).
constexpr uint64_t kCarryFrames = 3;
constexpr uint32_t kCarryBindings = 14;  // shaders/boxcarry.slang's
constexpr uint32_t kCarryGroups = 4096;  // its groups at most: they loop over the rest
struct CarryPush {
  uint32_t atlas[4];  // xy the old atlas's bricks along x and y, zw the new's
  uint32_t misc[4];   // x a brick's side, y the count, z 1 to copy the tint, w the groups
};
constexpr uint32_t kWalkBindings = 18;  // shaders/boxlight.slang's
constexpr bool walkImage(uint32_t i) { return i == 3 || i == 6 || i == 12; }  // its storage images
constexpr bool walkSampled(uint32_t i) { return i == 16; }                     // and sampled ones (the sprite sheets)
// The lights' list: a header, then two float4 a light.
constexpr VkDeviceSize kLampsBytes = sizeof(float) * 4 * (1 + 2 * Lights::kMax);

// A 3D light texture and its view: sampled by the fragments, written by the walks.
// Any thread (VMA's allocator is shared; a moved window's are made on its build thread).
bool makeLightImage(VmaAllocator allocator, VkDevice device, VkExtent3D extent, VkImage* image, VmaAllocation* memory,
                    VkImageView* view) {
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_3D;
  ci.format = kLightFormat;
  ci.extent = extent;
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  // Copied from too: a moved window carries the cells it shares (TerrainPass::recordCarry).
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
             VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateImage(allocator, &ci, &ai, image, memory, nullptr) != VK_SUCCESS) {
    log::error("box light: can't allocate {} x {} x {} texels", extent.width, extent.height, extent.depth);
    *image = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
    return false;
  }
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = *image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
  vi.format = kLightFormat;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(device, &vi, nullptr, view) != VK_SUCCESS) {
    vmaDestroyImage(allocator, *image, *memory);
    *image = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
    *view = VK_NULL_HANDLE;
    return false;
  }
  return true;
}
bool makeLightImage(Gpu* gpu, VkExtent3D extent, VkImage* image, VmaAllocation* memory, VkImageView* view) {
  return makeLightImage(gpu->allocator, gpu->device, extent, image, memory, view);
}

// The light texture's bricks laid out: n + 2 cells a side, up to 32 along x
// and y (256 texels at 6 cells, what every GPU takes), then in layers along
// z; false when they're past the GPU's 3D textures (most: its largest side).
bool lightAtlas(int n, uint32_t bricks, uint32_t most3D, std::array<int, 3>& atlas) {
  const int side = n + 2;
  const int most = static_cast<int>(most3D) / side;
  const int count = static_cast<int>(std::max<uint32_t>(bricks, 1));
  const int across = std::min(32, most);
  atlas = {std::min(count, across), 1, 1};
  atlas[1] = std::min((count + atlas[0] - 1) / atlas[0], across);
  atlas[2] = (count + atlas[0] * atlas[1] - 1) / (atlas[0] * atlas[1]);
  return atlas[2] <= most;
}

VkFormat pickDepthFormat(VkPhysicalDevice pd) {
  for (VkFormat f : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D16_UNORM}) {
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(pd, f, &props);
    if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) return f;
  }
  return VK_FORMAT_D16_UNORM;  // required by the spec
}

// What the walks are pushed: the region, the sun, the bricks, glass and the smoke cubes.
WalkPush walkPushFor(const BoxRegion& region, int top, uint32_t cells, const Vec3& sun, const std::array<int, 3>& atlas,
                     bool glassy, bool tints, uint32_t smokeCubes) {
  WalkPush push{};
  for (int a = 0; a < 3; ++a) {
    push.dims[a] = region.dims[a];
    push.size[a] = region.size[a];
    push.world[a] = static_cast<float>(region.box0[a] + region.offset());
  }
  push.dims[3] = top;
  push.size[3] = static_cast<int32_t>(cells);
  push.sun[0] = static_cast<float>(sun.x);
  push.sun[1] = static_cast<float>(sun.y);
  push.sun[2] = static_cast<float>(sun.z);
  push.sun[3] = static_cast<float>(kSkyReachMetres / region.cellMetres());
  push.grid[0] = region.n;
  push.grid[1] = atlas[0];
  push.grid[2] = atlas[1];
  push.grid[3] = region.words();
  push.glass[0] = (tints ? 1 : 0) | (glassy ? 2 : 0);
  push.glass[1] = static_cast<int32_t>(smokeCubes);
  push.glass[3] = static_cast<int32_t>(cells);  // the cells a sun or card pass goes over, from glass[2]
  push.world[3] = static_cast<float>(region.cellMetres());
  return push;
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

  // The box light (read by the fragments, and the leaves' corners): the texture, its bricks and their layout, and
  // what the walks read and write (masks, cells, sky, texture, bricks, the
  // tint texture and the glass's tints).
  constexpr VkShaderStageFlags kLightStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
  constexpr uint32_t kDrawBindings = 34;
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
  // Each set and its frames' copies (addSetCopies).
  constexpr uint32_t kAllCopies = 1 + kSetCopies;
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 36 * kAllCopies},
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
  drawSet_ = sets[0];
  writeField();
  // The texel cache's pass, and a texel of target until it's on (bindings 16, 17).
  if (!createCachePass() || !makeCacheTarget({1, 1})) return false;
  walkSet_ = sets[1];
  smokeSet_ = sets[2];
  if (!addSetCopies(pool_, drawSetLayout_, drawSet_, drawList.data(), static_cast<uint32_t>(drawList.size())) ||
      !addSetCopies(pool_, walkSetLayout_, walkSet_, walkBindings, kWalkBindings) ||
      !addSetCopies(pool_, smokeSetLayout_, smokeSet_, smokeBindings, 5)) {
    return false;
  }
  VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = VK_FILTER_LINEAR;
  si.minFilter = VK_FILTER_LINEAR;
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (vkCreateSampler(dev, &si, nullptr, &linear_) != VK_SUCCESS) return false;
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
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &layout_) != VK_SUCCESS) return false;
  const VkPushConstantRange walkPush{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(WalkPush)};
  const VkDescriptorSetLayout walkLayouts[2] = {walkSetLayout_, smokeSetLayout_};
  pl.pSetLayouts = walkLayouts;
  pl.pPushConstantRanges = &walkPush;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &walkLayout_) != VK_SUCCESS) return false;
  // The leaves' light: the draws' sets, from compute.
  const VkPushConstantRange leafPush{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
  pl.pSetLayouts = drawLayouts;
  pl.pPushConstantRanges = &leafPush;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &leafLightLayout_) != VK_SUCCESS) return false;
  // A moved window's carry (shaders/boxcarry.slang): the old and new light and
  // tint, the bricks' and runs' lists, the old and new per-cell buffers.
  {
    VkDescriptorSetLayoutBinding carryBindings[kCarryBindings];
    for (uint32_t i = 0; i < kCarryBindings; ++i) {
      carryBindings[i] = {i, i < 4 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                          VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo cl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    cl.bindingCount = kCarryBindings;
    cl.pBindings = carryBindings;
    if (vkCreateDescriptorSetLayout(dev, &cl, nullptr, &carrySetLayout_) != VK_SUCCESS) return false;
    const VkDescriptorPoolSize carrySizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4 * (1 + kSetCopies)},
                                                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (kCarryBindings - 4) * (1 + kSetCopies)}};
    VkDescriptorPoolCreateInfo cp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    cp.maxSets = 1 + kSetCopies;
    cp.poolSizeCount = 2;
    cp.pPoolSizes = carrySizes;
    if (vkCreateDescriptorPool(dev, &cp, nullptr, &carryPool_) != VK_SUCCESS) return false;
    VkDescriptorSetAllocateInfo ca{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ca.descriptorPool = carryPool_;
    ca.descriptorSetCount = 1;
    ca.pSetLayouts = &carrySetLayout_;
    if (vkAllocateDescriptorSets(dev, &ca, &carrySet_) != VK_SUCCESS) return false;
    if (!addSetCopies(carryPool_, carrySetLayout_, carrySet_, carryBindings, kCarryBindings)) return false;
    const VkPushConstantRange carryPush{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CarryPush)};
    VkPipelineLayoutCreateInfo cpl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    cpl.setLayoutCount = 1;
    cpl.pSetLayouts = &carrySetLayout_;
    cpl.pushConstantRangeCount = 1;
    cpl.pPushConstantRanges = &carryPush;
    if (vkCreatePipelineLayout(dev, &cpl, nullptr, &carryLayout_) != VK_SUCCESS) return false;
  }
  if (!createSmoke() || !createLift() || !writeLeaves({})) return false;
  meshedWorld_ = nullptr;
  meshedRevision_ = UINT64_MAX;
  uploadedArt_ = uploadedSprites_ = UINT64_MAX;
  // Until the art and sheets are in: white, and no sprite.
  const std::vector<uint8_t> white(static_cast<size_t>(kTextureTexels) * kTextureTexels * 4, 255);
  const std::vector<uint8_t> clear(static_cast<size_t>(kSpriteFrame) * kSpriteFrame * 4, 0);
  const uint8_t whitePixel[4] = {255, 255, 255, 255};
  if (!albedo_.create(gpu, kTextureTexels, kTextureTexels, 1, kArtFormat, white.data(), 4, true) ||
      !sheets_.create(gpu, kSpriteFrame, kSpriteFrame, 1, kArtFormat, clear.data()) ||
      !sheetDist_.create(gpu, kSpriteFrame, kSpriteFrame, 1, VK_FORMAT_R8_UNORM,
                         std::vector<uint8_t>(kSpriteFrame * kSpriteFrame, 255).data(), 1) ||
      !modelAtlas_.create(gpu, 1, 1, 1, kArtFormat, whitePixel) || !createFlatMaps(gpu)) {
    return false;
  }
  writeImages();
  buildModels(false);  // no models yet: a quad's room, bound
  if (!createSky()) return false;
  if (!createSunMap()) return false;
  if (!createRigs(gpu)) return false;
  // The shadow cards: a header (x the count) and two vec4 a card, then the
  // rigs' boxes (rigs.h appendRigBoxes), filled each frame by vkCmdUpdateBuffer.
  {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sizeof(float) * 4 * (1 + 2 * kMaxSpriteCards + 2 * kMaxShadowRigs) + sizeof(float) * kRigBoxFloats * kMaxRigBoxes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateBuffer(gpu.allocator, &bi, &ai, &cardBuffer_, &cardMemory_, nullptr) != VK_SUCCESS) return false;
    const VkDescriptorBufferInfo info{cardBuffer_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = drawSet_;
    w.dstBinding = 5;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &info;
    VkWriteDescriptorSet both[2] = {w, w};
    both[1].dstSet = walkSet_;  // the card walk's
    both[1].dstBinding = 15;
    vkUpdateDescriptorSets(dev, 2, both, 0, nullptr);
  }
  // The lights' list, updated inline when they change.
  {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = kLampsBytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateBuffer(gpu.allocator, &bi, &ai, &lampsBuffer_, &lampsMemory_, nullptr) != VK_SUCCESS) return false;
    const VkDescriptorBufferInfo info{lampsBuffer_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = drawSet_;
    w.dstBinding = 9;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &info;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    lampsUploaded_ = UINT64_MAX;
  }
  // Tier B's lights' list (recordFieldLamps), every tier: the draws declare it.
  {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sizeof(float) * 4 * (1 + 3 * kFieldLampSlots);
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateBuffer(gpu.allocator, &bi, &ai, &fieldLampsBuffer_, &fieldLampsMemory_, nullptr) != VK_SUCCESS) return false;
    const VkDescriptorBufferInfo info{fieldLampsBuffer_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = drawSet_;
    w.dstBinding = 24;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &info;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    fieldLampsRevision_ = UINT64_MAX;
    fieldLamps_.clear();
    fieldLampSeen_.clear();
    fieldLampsAt_ = -1;
  }
  return true;
}

void TerrainPass::writeImages() {
  const VkDescriptorImageInfo distInfo{VK_NULL_HANDLE, sheetDist_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet distWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  distWrite.dstSet = drawSet_, distWrite.dstBinding = 23, distWrite.descriptorCount = 1;
  distWrite.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, distWrite.pImageInfo = &distInfo;
  vkUpdateDescriptorSets(gpu_->device, 1, &distWrite, 0, nullptr);
  writeLampSet();
  const VkDescriptorImageInfo images[5] = {{VK_NULL_HANDLE, albedo_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, sheets_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, modelAtlas_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, pbrMaps_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, modelPbr_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
  // The draws' art, sheets, model atlas and PBR maps; the card walk's sheets too.
  constexpr uint32_t kBindings[6] = {3, 4, 12, 28, 29, 16};
  VkWriteDescriptorSet writes[6] = {};
  for (uint32_t i = 0; i < 6; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = i < 5 ? drawSet_ : walkSet_;
    writes[i].dstBinding = kBindings[i];
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[i].pImageInfo = &images[i < 5 ? i : 1];
  }
  vkUpdateDescriptorSets(gpu_->device, 6, writes, 0, nullptr);
  // The art again, its mips through the anisotropic sampler (26).
  const VkDescriptorImageInfo farArt{artSampler_, albedo_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet farWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  farWrite.dstSet = drawSet_, farWrite.dstBinding = 26, farWrite.descriptorCount = 1;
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
  uint8_t model[8];
  std::copy_n(kFlatNormal, 4, model);
  std::copy_n(kRoughSpecular, 4, model + 4);
  return pbrMaps_.create(gpu, kTextureTexels, kTextureTexels, 2, VK_FORMAT_R8G8B8A8_UNORM, maps.data()) &&
         modelPbr_.create(gpu, 1, 1, 2, VK_FORMAT_R8G8B8A8_UNORM, model);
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

// The model quads (modelQuads_ on the CPU), the translucent ones farthest
// first, into a new buffer; the old one retired, so no frame in flight's is
// written over and nothing waits for them (a turn drained the GPU).
void TerrainPass::sortModelBlend() {
  modelSortedFor_ = frame_.forward;
  std::vector<int32_t> quads = modelQuadsCpu_;
  const size_t n = modelBlendCentres_.size();
  if (n && modelQuadCount_ == modelSolidCount_ + n && quads.size() >= static_cast<size_t>(modelQuadCount_) * 16) {
    const float f[3] = {static_cast<float>(modelSortedFor_.x), static_cast<float>(modelSortedFor_.y),
                        static_cast<float>(modelSortedFor_.z)};
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    const auto depth = [&](uint32_t i) {
      const auto& c = modelBlendCentres_[i];
      return c[0] * f[0] + c[1] * f[1] + c[2] * f[2];
    };
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return depth(a) > depth(b); });
    int32_t* out = quads.data() + static_cast<size_t>(modelSolidCount_) * 16;
    for (uint32_t i = 0; i < n; ++i) std::memcpy(out + i * 16, &modelBlendQuads_[order[i] * 16], 16 * sizeof(int32_t));
  }
  VkBuffer buffer = VK_NULL_HANDLE;
  VmaAllocation memory = VK_NULL_HANDLE;
  if (!makeBuffer(gpu_->allocator, quads.size() * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, quads.data(), &buffer,
                  &memory)) {
    log::error("models: can't allocate {} faces", modelQuadCount_);
    if (!modelQuads_) modelQuadCount_ = modelSolidCount_ = 0;
    return;
  }
  retireBuffer(modelQuads_, modelQuadsMemory_);
  modelQuads_ = buffer, modelQuadsMemory_ = memory;
  // The draws' set (11) and the kernels' (29: reflections' model hits), as masters.
  const VkDescriptorBufferInfo info{modelQuads_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  uint32_t count = 0;
  for (auto [set, binding] : {std::pair{drawSet_, 11u}, std::pair{sunSet_, 29u}}) {
    if (!set || (binding == 29 && !modelHits_)) continue;  // 29 is written with the rest of its set (writeReflectSet)
    w[count].dstSet = set;
    w[count].dstBinding = binding;
    w[count].descriptorCount = 1;
    w[count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[count].pBufferInfo = &info;
    ++count;
  }
  if (count) vkUpdateDescriptorSets(gpu_->device, count, w, 0, nullptr);
}

void TerrainPass::sortBlend() {
  retireBuffer(blendBuffer_, blendMemory_);
  blendBuffer_ = VK_NULL_HANDLE;
  blendMemory_ = VK_NULL_HANDLE;
  blendCount_ = 0;
  sortedFor_ = frame_.forward;
  if (blendIndices_.empty()) return;
  const float f[3] = {static_cast<float>(sortedFor_.x), static_cast<float>(sortedFor_.y),
                      static_cast<float>(sortedFor_.z)};
  std::vector<uint32_t> order(blendFaces_.size());
  for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
  auto depth = [&](uint32_t i) { return blendFaces_[i][0] * f[0] + blendFaces_[i][1] * f[1] + blendFaces_[i][2] * f[2]; };
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return depth(a) > depth(b); });
  std::vector<uint32_t> sorted;
  sorted.reserve(blendIndices_.size());
  for (uint32_t i : order) {
    uint32_t first = 0;
    std::memcpy(&first, &blendFaces_[i][3], sizeof first);
    sorted.insert(sorted.end(), blendIndices_.begin() + first, blendIndices_.begin() + first + blendFaceCounts_[i]);
  }
  if (makeBuffer(gpu_->allocator, sorted.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, sorted.data(),
                 &blendBuffer_, &blendMemory_)) {
    blendCount_ = static_cast<uint32_t>(sorted.size());
  }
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
    w[i].dstSet = i ? sunSet_ : drawSet_;
    w[i].dstBinding = 39;
    w[i].descriptorCount = 1;
    w[i].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
  }
  vkUpdateDescriptorSets(gpu_->device, sunSet_ ? 2 : 1, w, 0, nullptr);
}

void TerrainPass::writeField() {
  const VkDescriptorBufferInfo infos[2] = {{fieldTiles_ ? fieldTiles_ : fieldDummy_, 0, VK_WHOLE_SIZE},
                                           {fieldBricks_ ? fieldBricks_ : fieldDummy_, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  for (uint32_t i = 0; i < 2; ++i) {
    w[i].dstSet = drawSet_;
    w[i].dstBinding = 14 + i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  if (sunSet_) {  // the texel cache's sun kernel: bindings 2, 3
    for (uint32_t i = 0; i < 2; ++i) w[i].dstSet = sunSet_, w[i].dstBinding = 2 + i;
    vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  }
}

void TerrainPass::writeLampSet() {
  if (!sunSet_ || !fieldLampsBuffer_ || !cardBuffer_ || !sheetDist_.view() || !sheets_.view()) return;
  const VkDescriptorBufferInfo infos[2] = {{fieldLampsBuffer_, 0, VK_WHOLE_SIZE}, {cardBuffer_, 0, VK_WHOLE_SIZE}};
  const VkDescriptorImageInfo images[2] = {{VK_NULL_HANDLE, sheetDist_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, sheets_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
  VkWriteDescriptorSet w[4] = {};
  for (uint32_t i = 0; i < 4; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = sunSet_;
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
  builtCache_ = cacheWanted_;
  const VkVertexInputBindingDescription binding{0, sizeof(TerrainVertex), VK_VERTEX_INPUT_RATE_VERTEX};
  const VkVertexInputAttributeDescription attributes[5] = {
      {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(TerrainVertex, pos)},
      {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(TerrainVertex, ab)},
      {2, 0, VK_FORMAT_R32_UINT, offsetof(TerrainVertex, packed)},
      {3, 0, VK_FORMAT_R32_UINT, offsetof(TerrainVertex, look)},
      {4, 0, VK_FORMAT_R32G32B32A32_UINT, offsetof(TerrainVertex, ao)}};
  enum class Kind { Solid, Blend, Sprite, Marker, Smoke, Model, ModelBlend, Leaves, Outline, Path,
                    Key, KeyModel, Shade, ShadeModel, Read, Sky, SunMap, SunMapModel, Rig, GlassKey, GlassShade,
                    GlassDraw };  // GlassDraw: Blend writing depth (the traced glass, drawn opaque)
  // One of the four: the terrain's solid and cut-out faces, its translucent
  // ones (blended, not writing depth), the sprites (no vertex buffer, both
  // sides), the hover border (no vertex buffer, both sides, blended).
  auto build = [&](const char* vs, const char* fs, Kind kind, VkPipeline* slot) {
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
    const bool sunMap = kind == Kind::SunMap || kind == Kind::SunMapModel;  // terrain_sunmap.cpp
    const bool terrain = kind == Kind::Solid || kind == Kind::Blend || kind == Kind::GlassDraw || kind == Kind::Key || kind == Kind::Shade ||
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
    raster.cullMode = kind == Kind::Sprite || kind == Kind::Marker || kind == Kind::Leaves || kind == Kind::Path || read || skyDraw || sunMap ? VK_CULL_MODE_NONE
                                                                                         : VK_CULL_MODE_BACK_BIT;
    // Counter-clockwise outside in world space; the projection's flipped y keeps it so on screen.
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = !read;  // the shade pass: against the key pass's depth, not writing
    const bool blended =
        kind == Kind::Blend || kind == Kind::GlassDraw || kind == Kind::Marker || kind == Kind::ModelBlend || kind == Kind::Outline ||
        kind == Kind::Path;
    depth.depthWriteEnable =
        shade || read || skyDraw || glassKey ? VK_FALSE : (blended && kind != Kind::Path && kind != Kind::GlassDraw ? VK_FALSE : VK_TRUE);
    // Reversed Z; the path strictly, so a pixel it's drawn once stays drawn once.
    depth.depthCompareOp = kind == Kind::Path || sunMap ? VK_COMPARE_OP_GREATER : VK_COMPARE_OP_GREATER_OR_EQUAL;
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
    // Alike (no independentBlend on 1.1 devices): the id's missing channels aren't written. The key
    // pass has two targets (the keys, the far filtering), neither blended.
    const VkPipelineColorBlendAttachmentState attachments[2] = {attachment, attachment};
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = shade ? 0 : key ? 2 : 1;
    blend.pAttachments = shade ? nullptr : attachments;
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
    gp.renderPass = key ? keyRenderPass_ : glassKey ? glassKeyRenderPass_ : shade ? shadeRenderPass_ : read ? loadRenderPass_ : sunMap ? sunMapRenderPass_ : renderPass_;
    VkPipeline built = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(dev, cache.handle(), 1, &gp, nullptr, &built) != VK_SUCCESS) {
      log::error("the {} pipeline didn't build", fs);
      return *slot != VK_NULL_HANDLE;
    }
    if (*slot) vkDestroyPipeline(dev, *slot, nullptr);
    *slot = built;
    return true;
  };
  bool ok = build("terrain.vert", "terrain.frag", Kind::Solid, &pipeline_);
  ok = build("terrain.vert", "terrain.opaque", Kind::Solid, &opaquePipeline_) && ok;
  ok = build("terrain.vert", "terrain.blend", Kind::Blend, &blendPipeline_) && ok;
  ok = build("terrain.vert", "terrain.blend", Kind::GlassDraw, &glassDrawPipeline_) && ok;
  ok = build("sprite.vert", "sprite.frag", Kind::Sprite, &spritePipeline_) && ok;
  ok = build("marker.vert", "marker.frag", Kind::Marker, &markerPipeline_) && ok;
  ok = build("outline.vert", "outline.frag", Kind::Outline, &outlinePipeline_) && ok;
  ok = build("path.vert", "path.frag", Kind::Path, &pathPipeline_) && ok;
  ok = build("smoke.vert", "smoke.frag", Kind::Smoke, &smokePipeline_) && ok;
  ok = build("leaves.vert", "leaves.frag", Kind::Leaves, &leafPipeline_) && ok;
  ok = build("model.vert", "model.frag", Kind::Model, &modelPipeline_) && ok;
  ok = build("model.vert", "model.blend", Kind::ModelBlend, &modelBlendPipeline_) && ok;
  ok = build("rig.vert", "rig.frag", Kind::Rig, &rigPipeline_) && ok;
  ok = build("sky.vert", "sky.frag", Kind::Sky, &skyDrawPipeline_) && ok;
  if (cacheWanted_) {
    ok = build("terrain.vert", "terrain.key", Kind::Key, &keyPipeline_) && ok;
    ok = build("terrain.vert", "terrain.keycut", Kind::Key, &keyCutPipeline_) && ok;
    ok = build("model.vert", "model.key", Kind::KeyModel, &keyModelPipeline_) && ok;
    ok = build("terrain.vert", "terrain.shade", Kind::Shade, &shadePipeline_) && ok;
    ok = build("terrain.vert", "terrain.shadecut", Kind::Shade, &shadeCutPipeline_) && ok;  // the cut-outs: keyed a texel each
    if (fieldSun_) {  // the glass's sun and lights, a texel's once (Tier B)
      ok = build("terrain.vert", "terrain.keyglass", Kind::GlassKey, &glassKeyPipeline_) && ok;
      ok = build("terrain.vert", "terrain.shadeglass", Kind::GlassShade, &glassShadePipeline_) && ok;
    }
    ok = build("model.vert", "model.shade", Kind::ShadeModel, &shadeModelPipeline_) && ok;
    ok = build("texel.read.vert", "texel.read.frag", Kind::Read, &readPipeline_) && ok;
    ok = buildInsertPipeline(shaders, cache) && ok;
  }
  if (fieldSun_) {
    ok = build("terrain.sunmap.vert", "terrain.sunmap.frag", Kind::SunMap, &sunMapPipeline_) && ok;
    ok = build("model.vert", "model.sunmap.frag", Kind::SunMapModel, &sunMapModelPipeline_) && ok;
  }

  {
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = shaders.module("leaves.light");
    cp.stage.pName = "main";
    cp.stage.pSpecializationInfo = scaleSpecialization(fieldSun_);  // Tier B: lit through the field
    cp.layout = leafLightLayout_;
    VkPipeline built = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(dev, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
      log::error("the leaves.light pipeline didn't build");
      ok = ok && leafLightPipeline_ != VK_NULL_HANDLE;
    } else {
      if (leafLightPipeline_) vkDestroyPipeline(dev, leafLightPipeline_, nullptr);
      leafLightPipeline_ = built;
      leafLightLeft_ = leafCount_;
      leafSunOnly_ = false;
      leafLampsLit_ = UINT64_MAX;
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
    cp.layout = leafLightLayout_;
    VkPipeline built = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(dev, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
      log::error("the smoke.field pipeline didn't build");
      ok = ok && smokeFieldPipeline_ != VK_NULL_HANDLE;
    } else {
      if (smokeFieldPipeline_) vkDestroyPipeline(dev, smokeFieldPipeline_, nullptr);
      smokeFieldPipeline_ = built;
      smokeFieldDue_ = true;
    }
    // The room meter, from the field (fieldroom.slang); the rigs' texels' light (rig.slang).
    for (auto [name, slot] : {std::pair{"room.field", &fieldRoomPipeline_}, std::pair{"room.fieldease", &fieldRoomEasePipeline_},
                              std::pair{"rig.light", &rigLightPipeline_}}) {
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
  for (auto [name, slot] : {std::pair{"boxlight.sky", &skyPipeline_}, std::pair{"boxlight.sun", &sunPipeline_},
                            std::pair{"boxlight.compose", &composePipeline_},
                            std::pair{"boxlight.smoke", &smokeLightPipeline_},
                            std::pair{"boxlight.room", &roomPipeline_}, std::pair{"boxlight.roomease", &roomEasePipeline_},
                            std::pair{"boxlight.lamp", &lampPipeline_}, std::pair{"boxlight.card", &cardPipeline_}}) {
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = shaders.module(name);
    cp.stage.pName = "main";
    cp.stage.pSpecializationInfo = scaleSpecialization();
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
  // The carry's kernels: without them a moved window is walked whole.
  for (auto [name, slot] : {std::pair{"boxcarry.bricks", &carryBricksPipeline_}, std::pair{"boxcarry.runs", &carryRunsPipeline_}}) {
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = shaders.module(name);
    cp.stage.pName = "main";
    cp.layout = carryLayout_;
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
  walkSky_ = walkSun_ = walkLamps_ = true;
  return ok;
}

bool TerrainPass::resize(VkExtent2D extent, VkImageView scene) {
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
  if (vkCreateFramebuffer(gpu_->device, &fb, nullptr, &framebuffer_) != VK_SUCCESS) return false;
  updateCacheTarget();
  return true;
}

void TerrainPass::update() {
  updateCacheTarget();
  // New art (a reload): uploaded, and the mesh and light made again, since
  // the layers and looks (see-through faces, light through glass) may differ.
  // The old light of a moved window, copied from a few frames ago: done with
  // (that frame's fence has passed, so no wait).
  if (carry_ && carry_->recorded && recordCount_ >= carry_->recordedAt + kCarryFrames) freeCarry();
  if (artGeneration_ != uploadedArt_) {
    if (lightJob_) {  // it reads the art; the next build is whole anyway
      lightJob_->result.wait();
      lightJob_.reset();
    }
    vkDeviceWaitIdle(gpu_->device);
    uploadedArt_ = artGeneration_;
    uploadArt();
    meshedRevision_ = UINT64_MAX;
    lightFull_ = true;  // glass tints and see-through looks may differ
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
  if (rigGeneration_ != uploadedRigs_) {
    vkDeviceWaitIdle(gpu_->device);
    uploadedRigs_ = rigGeneration_;
    uploadRigSkins();
  }
  const uint64_t modelRevision = models_ ? models_->revision : 0, libraryGeneration = library_ ? library_->generation() : 0;
  const bool modelsChanged = modelRevision != modelsBuilt_ || libraryGeneration != atlasBuilt_;
  if (modelsChanged) {
    buildModels(libraryGeneration != atlasBuilt_);  // the device idle only for what it remakes
    modelsBuilt_ = modelRevision;
    atlasBuilt_ = libraryGeneration;
  }
  const uint64_t revision = world_ ? world_->blocks().revision() : 0;
  // The leaves placed as blocks: found again when the blocks change, drawn again when they did.
  if (world_ != leafWorld_ || revision != leafRevision_) {
    // An edit away from leaves (none in or round its tiles, none shown there before) leaves them be.
    std::vector<std::array<int, 3>> changed;
    bool near = true;
    if (world_ && world_ == leafWorld_ && world_->blocks().changesSince(leafRevision_, changed)) {
      std::set<std::array<int, 3>> shownTiles;
      const auto floorDiv = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
      const int g = kModelUnits / kGrid;
      for (const ModelLeaf& l : blockLeaves_.shown) {
        std::array<int, 3> t{};
        for (int a = 0; a < 3; ++a) t[a] = floorDiv((l.centre[a] + kModelUnits / 2 - g / 2) / g, kGrid);
        shownTiles.insert(t);
      }
      const auto leafy = [&](int x, int y, int z) {
        const Block* b = world_->block(x, y, z);
        if (!b) return false;
        for (const Part& p : b->view()) {
          if (isLeavesMaterial(p.material)) return true;
        }
        return false;
      };
      near = false;
      for (const auto& c : changed) {
        if (shownTiles.contains(c)) near = true;
        for (int dx = -1; dx <= 1 && !near; ++dx) {
          for (int dy = -1; dy <= 1 && !near; ++dy) {
            for (int dz = -1; dz <= 1 && !near; ++dz) near = leafy(c[0] + dx, c[1] + dy, c[2] + dz);
          }
        }
        if (near) break;
      }
    }
    leafWorld_ = world_;
    leafRevision_ = revision;
    BlockLeaves found = !near ? blockLeaves_ : world_ ? blockLeaves(*world_) : BlockLeaves{};
    if (!(found == blockLeaves_)) {
      blockLeaves_ = std::move(found);
      buildLeaves(true);
    }
  }
  if (modelsChanged && world_ == meshedWorld_ && revision == meshedRevision_ && world_) {
    // Only when the cells they take changed: a model swapped for one the same
    // but a texel or two (a torch lit) leaves the box light be.
    if (lightStub_ && noBoxLight_ && lightBuilt_ && lightWorld_ == world_) {
      // Tier B: no box light to redo.
    } else if (!lightBuilt_ || lightWorld_ != world_ || modelCellsChanged(lightModels_, modelBoxes_, region_.n)) {
      if (!buildLight()) freeMesh();  // what it replaces retired, as an edit's (no wait)  // the cells round the models walked
    }
  }
  // The tier switched (Tier B's sun on or off): the box light built whole, or the stand-in.
  if (world_ && world_ == meshedWorld_ && lightBuilt_ && lightStub_ != noBoxLight_) {
    lightFull_ = true;
    if (!buildLight()) freeMesh();
  }
  if (world_ != meshedWorld_ || revision != meshedRevision_) {
    remesh();
    if (!buildLight()) freeMesh();  // no light to read: nothing drawn
  }
  {
    HITCH_SCOPE("terrain: move window");
    moveWindow(revision);
  }
  if (interior_.liftableRevision != revealedFor_) buildRevealed();
  // The translucent faces again, farthest first, once the camera has turned.
  const Vec3& f = frame_.forward;
  const bool terrainTurned = !blendIndices_.empty() && f.x * sortedFor_.x + f.y * sortedFor_.y + f.z * sortedFor_.z < 0.9999;
  const bool modelsTurned =
      !modelBlendQuads_.empty() && f.x * modelSortedFor_.x + f.y * modelSortedFor_.y + f.z * modelSortedFor_.z < 0.9999;
  if (terrainTurned) sortBlend();  // the old order retired, no wait
  if (modelsTurned) sortModelBlend();  // the old order retired, no wait
  // The lights' texture, full size once there's a light (then kept till the world changes).
  if (light_ && lights_ && !lights_->empty() && !lampFull_ && !lampGrowFailed_ && cellCount_) {
    if (!makeLampImage(true)) {
      lampGrowFailed_ = true;  // not again until the world changes
      makeLampImage(false);
    }
  }
  // The sun's walks again once it has turned a hundredth of a radian: rolled
  // over frames, unless everything is walked anyway (a new or changed world).
  const Vec3& s = frame_.sunDir;
  const bool turned = s.x * walkedSun_.x + s.y * walkedSun_.y + s.z * walkedSun_.z < kSunStep;
  if (carry_ && !carry_->recorded) {
    // A moved window: its light carried across and walked over frames (recordWalks).
  } else if (walkSun_ || !lightReady_) {
    walkedSun_ = s;
    walkSun_ = true;
    rolling_ = false;
  } else if (turned && !rolling_) {
    walkedSun_ = s;
    rolling_ = true;
    rollCursor_ = 0;
  }
  // ... and when the smoke changes, and every frame while a cloud rolls out (its shadow growing).
  // A change (a cast, a clear, a reshape) is laid over every cell at once; only growth is spread over frames.
  const uint64_t smokeRevision = smoke_ ? smoke_->revision() : 0;
  if (smokeRevision != smokeWalkedRevision_) composeFull_ = true;
  if (smokeRevision != smokeWalkedRevision_ || (smoke_ && smoke_->growing(smokeNow_))) {
    smokeWalkedRevision_ = smokeRevision;
    composeSun_ = true;  // the walks kept, the smoke laid over them again
  }
}

namespace {

// The blocks model boxes in one list and not the other reach (a block out
// all round, for the cells round their faces): where a model change needs
// the box light again.
// Whether the box light cells (n a block) model boxes take, and what the
// leaves among them let through, differ between the lists.
bool modelCellsChanged(std::vector<ModelBox> before, std::vector<ModelBox> after, int n) {
  const auto less = [](const ModelBox& a, const ModelBox& b) { return std::tie(a.min, a.max, a.medium) < std::tie(b.min, b.max, b.medium); };
  std::sort(before.begin(), before.end(), less);
  std::sort(after.begin(), after.end(), less);
  std::vector<ModelBox> gone, came;
  std::set_difference(before.begin(), before.end(), after.begin(), after.end(), std::back_inserter(gone), less);
  std::set_difference(after.begin(), after.end(), before.begin(), before.end(), std::back_inserter(came), less);
  if (gone.empty() && came.empty()) return false;
  // Cell g spans texels g per + off .. (as addModelCells has it).
  const int per = kModelUnits / n, off = (n / 2) * per - kModelUnits / 2;
  const auto floorDiv = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  const auto cells = [&](const std::vector<ModelBox>& boxes) {
    std::set<std::tuple<int, int, int, double>> out;
    for (const ModelBox& m : boxes) {
      // Planes shadow nothing: a flame lit beside the cells already round the
      // stick reads them (its own cells come with the next whole build).
      if (m.min[0] >= m.max[0] || m.min[1] >= m.max[1] || m.min[2] >= m.max[2]) continue;
      std::array<int, 3> lo{}, hi{};
      for (int a = 0; a < 3; ++a) {
        lo[a] = floorDiv(m.min[a] - off, per);
        hi[a] = floorDiv(m.max[a] - 1 - off, per);
      }
      if ((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1) > 4096) return std::set<std::tuple<int, int, int, double>>{};
      for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
          for (int x = lo[0]; x <= hi[0]; ++x) out.insert({x, y, z, m.medium});
    }
    return out;
  };
  const auto a = cells(gone), b = cells(came);
  return a != b;
}

void modelBlocksChanged(std::vector<ModelBox> before, std::vector<ModelBox> after,
                        std::vector<std::array<int, 3>>& out) {
  const auto less = [](const ModelBox& a, const ModelBox& b) {
    return std::tie(a.min, a.max) < std::tie(b.min, b.max);
  };
  std::sort(before.begin(), before.end(), less);
  std::sort(after.begin(), after.end(), less);
  std::vector<ModelBox> diff;
  std::set_symmetric_difference(before.begin(), before.end(), after.begin(), after.end(), std::back_inserter(diff), less);
  const auto block = [](int t) {  // the block a texel is in (block b spans 24 b - 12 .. 24 b + 12)
    t += kModelUnits / 2;
    return t >= 0 ? t / kModelUnits : -((-t + kModelUnits - 1) / kModelUnits);
  };
  for (const ModelBox& m : diff) {
    std::array<int, 3> lo{}, hi{};
    for (int a = 0; a < 3; ++a) {
      lo[a] = block(m.min[a]) - 1;
      hi[a] = block(std::max(m.max[a] - 1, m.min[a])) + 1;
    }
    for (int z = lo[2]; z <= hi[2]; ++z) {
      for (int y = lo[1]; y <= hi[1]; ++y) {
        for (int x = lo[0]; x <= hi[0]; ++x) out.push_back({x, y, z});
      }
    }
  }
}

}  // namespace

bool TerrainPass::buildLight() {
  if (!world_) {
    freeLight();
    freeCarry();
    lightBuilt_ = false;
    return true;
  }
  // Tier B: no box light (the field lights everything, the room meter is
  // fieldroom.slang's): a stand-in a brick of nothing, so its bindings stay
  // valid; not built, moved or walked.
  if (noBoxLight_) {
    if (lightJob_) {
      lightJob_->result.wait();
      lightJob_.reset();
    }
    if (lightStub_ && lightBuilt_ && light_ && lightWorld_ == world_) {
      lightRevision_ = world_->blocks().revision();
      lightModels_ = modelBoxes_;
      return true;
    }
    lightStub_ = true;
    return installLight(stubBoxLight(), world_->blocks().revision(), false);
  }
  const bool wasStub = lightStub_;
  lightStub_ = false;
  // A new zone: on a world wider than the window, the window round where the player is.
  if (wasStub || world_->loads() != lightLoads_ || lightWorld_ != world_) {
    lightLoads_ = world_->loads();
    lightCentre_.reset();
    if (frame_.focus) {
      lightCentre_ = std::array<int, 2>{static_cast<int>(std::lround(frame_.focus->x / kBlockMetres)),
                                        static_cast<int>(std::lround(frame_.focus->z / kBlockMetres))};
    }
  }
  // After an edit, the last build brought up to date; else built whole.
  const uint64_t revision = world_->blocks().revision();
  BoxLightBuild b;
  bool updated = false;
  std::vector<std::array<int, 3>> changed;
  if (lightBuilt_ && !lightFull_ && !wasStub && lightWorld_ == world_ && world_->blocks().changesSince(lightRevision_, changed)) {
    modelBlocksChanged(lightModels_, modelBoxes_, changed);
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    HITCH_SCOPE("terrain: box light edit");
    // A window on a wider world: edits off its sides leave it be.
    const BoxRegion& r = lightBuild_->region;
    const bool outside = r.clipped && std::ranges::all_of(changed, [&](const std::array<int, 3>& c) {
      return c[0] < r.lo[0] || c[2] < r.lo[2] || c[0] >= r.lo[0] + r.size[0] || c[2] >= r.lo[2] + r.size[2];
    });
    if (outside) {
      lightRevision_ = revision;
      lightModels_ = modelBoxes_;
      return true;
    }
    // Updated in place unless a move's thread is reading it (its own copy then).
    if (lightBuild_.use_count() == 1) {
      b = std::move(*lightBuild_);
    } else {
      b = *lightBuild_;
    }
    updated = updateBoxLight(b, *world_, changed, art_, &modelBoxes_);
  }
  if (!updated) {
    HITCH_SCOPE("terrain: box light build");
    const auto t0 = std::chrono::steady_clock::now();
    b = buildBoxLight(*world_, boxLightRegion(*world_, kLightCells, lightCentre_ ? &*lightCentre_ : nullptr), art_,
                      &modelBoxes_);
    b.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  HITCH_SCOPE("terrain: box light install");
  return installLight(std::move(b), revision, false);
}

bool TerrainPass::installLight(BoxLightBuild build, uint64_t revision, bool carry, LightPrep* prep) {
  // A moved window: the old light kept to copy its shared cells from, with
  // what maps them (its cells and bricks to the new build's: the build
  // thread's, if it started from this light).
  freeCarry();
  std::optional<LightCarry> keep;
  if (carry && carryBricksPipeline_ && carryRunsPipeline_ && light_ && lightReady_ && lightBuilt_ && lightBuild_ &&
      cellCount_ && brickCount_ == lightBuild_->bricks.count) {
    LightCarry c;
    c.light = light_, c.lightMemory = lightMemory_, c.lightView = lightView_;
    c.tint = tint_, c.tintMemory = tintMemory_, c.tintView = tintView_;
    c.buffers = {skyBuffer_, sunWalkedBuffer_, lampWalkedBuffer_, cardedBuffer_};
    c.memory = {skyMemory_, sunWalkedMemory_, lampWalkedMemory_, cardedMemory_};
    c.atlas = atlasBricks_;
    c.glassy = glassy_;
    HITCH_SCOPE("terrain: box carry map");
    bool listsMade = false;
    if (prep && prep->carry && prep->from == lightBuild_) {
      c.carry = std::move(*prep->carry);
      // The kernels' lists too, if the thread made them.
      listsMade = prep->made.take(PreBuffers::Pairs, &c.pairs, &c.pairsMemory);
      if (listsMade && !prep->made.take(PreBuffers::Runs, &c.runs, &c.runsMemory)) {
        vmaDestroyBuffer(gpu_->allocator, c.pairs, c.pairsMemory);
        c.pairs = VK_NULL_HANDLE;
        listsMade = false;
      }
    } else {
      HITCH_SCOPE("terrain: box carry map");
      c.carry = boxCarry(region_, lightBuild_->cells, lightBuild_->bricks, build.region, build.cells, build.bricks);
    }
    // The kernels' lists (at least an entry: an empty buffer can't be bound).
    std::vector<uint32_t> pairs, runs;
    if (!listsMade) {
      pairs.reserve(c.carry.bricks.size() * 2 + 2);
      for (const auto& [from, to] : c.carry.bricks) pairs.insert(pairs.end(), {from, to});
      runs.reserve(c.carry.runs.size() * 3 + 3);
      for (const auto& [from, to, count] : c.carry.runs) runs.insert(runs.end(), {from, to, count});
      if (pairs.empty()) pairs.assign(2, 0);
      if (runs.empty()) runs.assign(3, 0);
    }
    if (!listsMade &&
        (!makeBuffer(gpu_->allocator, pairs.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, pairs.data(),
                     &c.pairs, &c.pairsMemory) ||
         !makeBuffer(gpu_->allocator, runs.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, runs.data(),
                     &c.runs, &c.runsMemory))) {
      log::warn("box light: no room for the carry's lists: the moved window is walked whole");
      if (c.pairs) vmaDestroyBuffer(gpu_->allocator, c.pairs, c.pairsMemory);
      c.pairs = VK_NULL_HANDLE;
      carry = false;
    }
    light_ = tint_ = VK_NULL_HANDLE;
    lightMemory_ = tintMemory_ = VK_NULL_HANDLE;
    lightView_ = tintView_ = VK_NULL_HANDLE;
    skyBuffer_ = sunWalkedBuffer_ = lampWalkedBuffer_ = cardedBuffer_ = VK_NULL_HANDLE;
    skyMemory_ = sunWalkedMemory_ = lampWalkedMemory_ = cardedMemory_ = VK_NULL_HANDLE;
    keep = std::move(c);
  }
  // The old light freed (a carry keeps its images and buffers: freed with it).
  if (keep && !carry) {
    carry_ = std::move(keep);
    freeCarry();
    keep.reset();
  }
  freeLight();
  // Kept shared (no copy), for edits to update and the next move's thread to carry from.
  lightBuild_ = std::make_shared<BoxLightBuild>(std::move(build));
  BoxLightBuild opened;  // too many bricks: a copy with none
  const BoxLightBuild* use = lightBuild_.get();
  lightBuilt_ = true;
  lightFull_ = false;
  lightWorld_ = world_;
  lightRevision_ = revision;
  lightModels_ = modelBoxes_;
  // The bricks: n cells a side and one of the neighbours' all round, laid out
  // up to 32 along x and y (256 texels at 6 cells, what every GPU takes),
  // then in layers along z.
  const int side = use->region.n + 2;
  std::array<int, 3> atlas{};
  // Too many for a 3D texture here: everything reads open, unshadowed.
  bool open = false;
  if (!lightAtlas(use->region.n, use->bricks.count, gpu_->caps.maxImageDimension3D, atlas)) {
    log::warn("box light: {} bricks is past this GPU's 3D textures ({} texels): the sun goes unshadowed",
              use->bricks.count, gpu_->caps.maxImageDimension3D);
    open = true;
    atlas = {1, 1, 1};
    opened = *use;
    opened.cells.cells.clear();
    opened.bricks.of.assign(opened.bricks.of.size(), kNoBrick);
    opened.bricks.count = 0;
    use = &opened;
  }
  const BoxLightBuild& b = *use;
  if (b.region.clipped && !keep) {
    log::info("box light: the world is wider than {} x {} blocks: a window round the player", b.region.size[0],
              b.region.size[2]);
  }
  const VkExtent3D extent{static_cast<uint32_t>(atlas[0] * side), static_cast<uint32_t>(atlas[1] * side),
                          static_cast<uint32_t>(atlas[2] * side)};
  glassy_ = !open && b.masks.hasGlass();
  walkTints_ = !open && b.masks.hasTints();
  lightExtent_ = extent;
  // Made on the move's thread if it could (not for an opened build: its sizes differ).
  PreBuffers none;
  PreBuffers& made = prep && !open ? prep->made : none;
  using P = PreBuffers;
  const VkExtent3D tintExtent = glassy_ ? extent : VkExtent3D{1, 1, 1};
  if (!(made.takeImage(P::Light, extent, &light_, &lightMemory_, &lightView_) ||
        makeLightImage(gpu_, extent, &light_, &lightMemory_, &lightView_)) ||
      !(made.takeImage(P::Tint, tintExtent, &tint_, &tintMemory_, &tintView_) ||
        makeLightImage(gpu_, tintExtent, &tint_, &tintMemory_, &tintView_))) {
    freeLight();
    return false;
  }
  // At least one cell's room: an empty buffer can't be bound.
  const size_t cells = std::max<size_t>(b.cells.cells.size(), 1);
  const std::vector<uint32_t> oneCell(1, 0);
  const std::vector<uint32_t>& cellData = b.cells.cells.empty() ? oneCell : b.cells.cells;
  const std::vector<uint32_t> solidBits =
      prep && !prep->solidBits.empty() ? std::move(prep->solidBits) : blockSolidBits(b.region, b.masks);
  LightGrid grid{};
  const double perMetre = 1 / b.region.cellMetres();
  for (int a = 0; a < 3; ++a) {
    grid.origin[a] = open || lightStub_ ? -1e9f : static_cast<float>(b.region.box0[a] + b.region.offset());
    grid.blocks[a] = b.region.size[a];
    grid.atlas[a] = atlas[a];
    grid.atlasInv[a] = 1.0f / static_cast<float>(atlas[a] * side);
  }
  grid.origin[3] = static_cast<float>(perMetre);
  grid.blocks[3] = b.region.n;
  grid.atlas[3] = side;
  grid.atlasInv[3] = glassy_ ? 1.0f : 0.0f;
  const std::vector<uint32_t> noGlass(1, 0);
  const std::vector<uint32_t>& glassAt = b.masks.glassAt.empty() ? noGlass : b.masks.glassAt;
  if (!(made.take(P::Block, &blockBuffer_, &blockMemory_) ||
        makeBuffer(gpu_->allocator, b.masks.solid.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   b.masks.solid.data(), &blockBuffer_, &blockMemory_)) ||
      !(made.take(P::Cell, &cellBuffer_, &cellMemory_) ||
        makeBuffer(gpu_->allocator, cells * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cellData.data(),
                   &cellBuffer_, &cellMemory_)) ||
      !(made.take(P::Sky, &skyBuffer_, &skyMemory_) ||
        makeBuffer(gpu_->allocator, cells * sizeof(float), kCellBufferUsage, std::vector<float>(cells, 0.0f).data(),
                   &skyBuffer_, &skyMemory_)) ||
      !(made.take(P::Brick, &brickBuffer_, &brickMemory_) ||
        makeBuffer(gpu_->allocator, b.bricks.of.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   b.bricks.of.data(), &brickBuffer_, &brickMemory_)) ||
      !(made.take(P::Solid, &solidBuffer_, &solidMemory_) ||
        makeBuffer(gpu_->allocator, solidBits.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   solidBits.data(), &solidBuffer_, &solidMemory_)) ||
      !(made.take(P::GlassAt, &glassAtBuffer_, &glassAtMemory_) ||
        makeBuffer(gpu_->allocator, glassAt.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   glassAt.data(), &glassAtBuffer_, &glassAtMemory_)) ||
      !(made.take(P::Tints, &tintsBuffer_, &tintsMemory_) ||
        makeBuffer(gpu_->allocator, b.masks.tints.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   b.masks.tints.data(), &tintsBuffer_, &tintsMemory_)) ||
      !makeBuffer(gpu_->allocator, sizeof(grid), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &grid, &gridBuffer_,
                  &gridMemory_)) {
    log::error("box light: can't allocate its buffers ({} surface cells)", cells);
    freeLight();
    return false;
  }
  {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = cells * sizeof(uint32_t);
    bi.usage = kCellBufferUsage;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (!(made.take(P::SunWalked, &sunWalkedBuffer_, &sunWalkedMemory_) ||
          vmaCreateBuffer(gpu_->allocator, &bi, &ai, &sunWalkedBuffer_, &sunWalkedMemory_, nullptr) == VK_SUCCESS) ||
        !(made.take(P::LampWalked, &lampWalkedBuffer_, &lampWalkedMemory_) ||
          vmaCreateBuffer(gpu_->allocator, &bi, &ai, &lampWalkedBuffer_, &lampWalkedMemory_, nullptr) == VK_SUCCESS) ||
        !(made.take(P::Carded, &cardedBuffer_, &cardedMemory_) ||
          makeBuffer(gpu_->allocator, cells * sizeof(uint32_t), kCellBufferUsage, std::vector<uint32_t>(cells, 0).data(),
                     &cardedBuffer_, &cardedMemory_))) {
      log::error("box light: can't allocate the sun's walks ({} cells)", cells);
      freeLight();
      return false;
    }
  }
  const VkDescriptorImageInfo sampled{linear_, lightView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo storage{VK_NULL_HANDLE, lightView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo tintSampled{linear_, tintView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo tintStorage{VK_NULL_HANDLE, tintView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo bricks{brickBuffer_, 0, VK_WHOLE_SIZE};
  const VkDescriptorBufferInfo gridInfo{gridBuffer_, 0, VK_WHOLE_SIZE};
  const VkDescriptorBufferInfo walkBuffers[kWalkBindings] = {{blockBuffer_, 0, VK_WHOLE_SIZE},
                                                             {cellBuffer_, 0, VK_WHOLE_SIZE},
                                                             {skyBuffer_, 0, VK_WHOLE_SIZE},
                                                             {},
                                                             {brickBuffer_, 0, VK_WHOLE_SIZE},
                                                             {solidBuffer_, 0, VK_WHOLE_SIZE},
                                                             {},
                                                             {glassAtBuffer_, 0, VK_WHOLE_SIZE},
                                                             {tintsBuffer_, 0, VK_WHOLE_SIZE},
                                                             {sunWalkedBuffer_, 0, VK_WHOLE_SIZE},
                                                             {liftBuffer_, 0, VK_WHOLE_SIZE},
                                                             {roomBuffer_, 0, VK_WHOLE_SIZE},
                                                             {},
                                                             {lampsBuffer_, 0, VK_WHOLE_SIZE},
                                                             {lampWalkedBuffer_, 0, VK_WHOLE_SIZE},
                                                             {cardBuffer_, 0, VK_WHOLE_SIZE},
                                                             {},
                                                             {cardedBuffer_, 0, VK_WHOLE_SIZE}};
  constexpr uint32_t kWrites = 4 + kWalkBindings;
  VkWriteDescriptorSet writes[kWrites] = {};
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
  writes[3].dstSet = drawSet_;
  writes[3].dstBinding = 6;
  writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[3].pImageInfo = &tintSampled;
  for (uint32_t i = 0, w = 4; i < kWalkBindings; ++i, ++w) {
    writes[w].dstSet = walkSet_;
    writes[w].dstBinding = i;
    if (i == 12 || walkSampled(i)) {
      writes[w].dstSet = VK_NULL_HANDLE;  // the lights' texture (makeLampImage) and the sheets (writeImages) are written there
    } else if (walkImage(i)) {
      writes[w].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      writes[w].pImageInfo = i == 3 ? &storage : &tintStorage;
    } else {
      writes[w].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[w].pBufferInfo = &walkBuffers[i];
    }
  }
  VkWriteDescriptorSet kept[kWrites];
  uint32_t written = 0;
  for (const auto& w : writes) {
    if (w.dstSet) kept[written++] = w;
  }
  vkUpdateDescriptorSets(gpu_->device, written, kept, 0, nullptr);
  // The carry's set: the old light and buffers into the new (the device is idle here).
  if (keep) {
    const LightCarry& c = *keep;
    const VkDescriptorImageInfo images[4] = {{VK_NULL_HANDLE, c.lightView, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, lightView_, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, c.tintView, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, tintView_, VK_IMAGE_LAYOUT_GENERAL}};
    const VkBuffer buffers[kCarryBindings - 4] = {c.pairs,      c.runs,          c.buffers[0],       c.buffers[1],
                                                  c.buffers[2], c.buffers[3],    skyBuffer_,         sunWalkedBuffer_,
                                                  lampWalkedBuffer_, cardedBuffer_};
    VkDescriptorBufferInfo infos[kCarryBindings - 4];
    VkWriteDescriptorSet cw[kCarryBindings] = {};
    for (uint32_t i = 0; i < kCarryBindings; ++i) {
      cw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      cw[i].dstSet = carrySet_;
      cw[i].dstBinding = i;
      cw[i].descriptorCount = 1;
      if (i < 4) {
        cw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        cw[i].pImageInfo = &images[i];
      } else {
        infos[i - 4] = {buffers[i - 4], 0, VK_WHOLE_SIZE};
        cw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        cw[i].pBufferInfo = &infos[i - 4];
      }
    }
    vkUpdateDescriptorSets(gpu_->device, kCarryBindings, cw, 0, nullptr);
  }

  region_ = b.region;
  atlasBricks_ = atlas;
  cellCount_ = static_cast<uint32_t>(b.cells.cells.size());
  brickCount_ = b.bricks.count;
  top_ = b.cells.top;
  buildMs_ = b.ms;
  zStarts_ = prep && !open && !prep->zStarts.empty() ? std::move(prep->zStarts) : boxZStarts(b.region, b.cells);
  // A moved window: carried and walked over frames (recordWalks); else walked whole.
  carry_ = std::move(keep);
  if (carry_ && open) freeCarry();
  walkSky_ = walkSun_ = !carry_ && !lightStub_;
  rolling_ = rollSky_ = false;
  lightReady_ = lightStub_;  // the stand-in: nothing to walk
  stubCleared_ = VK_NULL_HANDLE;  // its images new (a handle may come round again)
  if (!carry_) {
    sunWalks_ = 0;
    cardBox_.reset();  // the cards' cells start unshaded
  }
  // The lights' texture: full size when there are lights (and cells to light), a texel until then.
  if (!makeLampImage(!open && cellCount_ && lights_ && !lights_->empty(), &made) && !makeLampImage(false)) {
    freeLight();
    return false;
  }
  lampsUploaded_ = UINT64_MAX;  // their cells are this region's
  lampGrowFailed_ = false;
  if (!lightStub_) log::info("{}", boxLightStats());
  return true;
}

BoxLightBuild TerrainPass::stubBoxLight() {
  BoxLightBuild b;
  BoxRegion& r = b.region;
  r.n = kLightCells;
  r.size = {1, 1, 1};
  r.dims = {r.n, r.n, r.n};
  const size_t words = static_cast<size_t>(r.words());
  b.masks.solid.assign(words, 0);
  b.masks.glass.assign(words, 0);
  b.masks.touch.assign(words, 0);
  b.masks.glassAt.assign(1, 0);
  b.masks.tints.assign(1, 0);
  b.bricks.of.assign(1, kNoBrick);
  return b;
}

void TerrainPass::freeCarry() {
  if (!carry_) return;
  LightCarry& c = *carry_;
  retireImage(c.light, c.lightMemory, c.lightView);
  retireImage(c.tint, c.tintMemory, c.tintView);
  for (size_t i = 0; i < c.buffers.size(); ++i) retireBuffer(c.buffers[i], c.memory[i]);
  retireBuffer(c.pairs, c.pairsMemory);
  retireBuffer(c.runs, c.runsMemory);
  carry_.reset();
}

void TerrainPass::recordCarry(VkCommandBuffer cmd) {
  const LightCarry& c = *carry_;
  const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  // The old light's last writes done before the kernels read it; the new
  // images cleared (a cell not carried reads as none till it's walked).
  std::vector<VkImageMemoryBarrier> bars;
  const auto bar = [&](VkImage image, VkImageLayout from, VkAccessFlags src, VkAccessFlags dst) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcAccessMask = src;
    b.dstAccessMask = dst;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = range;
    bars.push_back(b);
  };
  bar(c.light, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
  bar(c.tint, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
  bar(light_, VK_IMAGE_LAYOUT_UNDEFINED, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
  bar(tint_, VK_IMAGE_LAYOUT_UNDEFINED, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
  VkMemoryBarrier cellsIn{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  cellsIn.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  cellsIn.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cellsIn, 0, nullptr,
                       static_cast<uint32_t>(bars.size()), bars.data());
  const VkClearColorValue zero{};
  vkCmdClearColorImage(cmd, light_, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
  vkCmdClearColorImage(cmd, tint_, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
  // The new walks' buffers start at nothing (sky and carded are made zeroed).
  vkCmdFillBuffer(cmd, sunWalkedBuffer_, 0, VK_WHOLE_SIZE, 0);
  vkCmdFillBuffer(cmd, lampWalkedBuffer_, 0, VK_WHOLE_SIZE, 0);
  VkMemoryBarrier cleared{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  cleared.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  cleared.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cleared, 0, nullptr,
                       0, nullptr);
  // Each shared block's brick, border and all (its neighbours are the same
  // blocks), and the shared surface cells' walks: the sky, the sun, the
  // lights, the cards' shade (shaders/boxcarry.slang).
  CarryPush push{};
  push.atlas[0] = static_cast<uint32_t>(c.atlas[0]), push.atlas[1] = static_cast<uint32_t>(c.atlas[1]);
  push.atlas[2] = static_cast<uint32_t>(atlasBricks_[0]), push.atlas[3] = static_cast<uint32_t>(atlasBricks_[1]);
  push.misc[0] = static_cast<uint32_t>(region_.n + 2);
  push.misc[2] = c.glassy && glassy_ ? 1u : 0u;  // both full size: the sun's colour through glass
  const VkDescriptorSet carrySet = bound(carrySet_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, carryLayout_, 0, 1, &carrySet, 0, nullptr);
  for (auto [pipeline, count] : {std::pair{carryBricksPipeline_, c.carry.bricks.size()}, std::pair{carryRunsPipeline_, c.carry.runs.size()}}) {
    if (!count) continue;
    push.misc[1] = static_cast<uint32_t>(count);
    push.misc[3] = static_cast<uint32_t>(std::min<size_t>(count, kCarryGroups));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdPushConstants(cmd, carryLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
    vkCmdDispatch(cmd, push.misc[3], 1, 1);
  }
  VkMemoryBarrier done{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  done.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  done.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &done, 0,
                       nullptr, 0, nullptr);
}

void TerrainPass::moveWindow(uint64_t revision) {
  // A build finished: taken up if the world, its blocks and models are still
  // what it was of (else dropped; the next frame starts another).
  if (lightJob_ && lightJob_->result.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    auto [b, prep] = lightJob_->result.get();
    const LightJob& job = *lightJob_;
    const bool fresh = lightBuilt_ && light_ && world_ == job.world && lightWorld_ == world_ &&
                       revision == job.revision && lightRevision_ == job.revision && modelsBuilt_ == job.models;
    const std::array<int, 2> centre = job.centre;
    lightJob_.reset();
    if (fresh) {
      // No wait for the frames in flight: they bind copies of the sets, and
      // what they read is freed kRetireFrames on (retire).
      HITCH_SCOPE("terrain: install moved light");
      lightCentre_ = centre;
      ++windowMoves_;
      moveMs_ = b.ms;
      if (!installLight(std::move(b), revision, true, &prep)) freeMesh();
    }
    // What's left of the job (the old window's build, which prep held on to,
    // and anything not taken) freed off the main thread: ~1 ms on a big zone.
    if (lightDropping_.valid()) lightDropping_.wait();
    lightDropping_ = std::async(std::launch::async, [old = std::move(prep), build = std::move(b)]() mutable {
      old = LightPrep{};
      build = BoxLightBuild{};
    });
    return;
  }
  if (lightJob_ || !lightBuilt_ || !light_ || !frame_.focus || !region_.clipped || lightWorld_ != world_ ||
      lightRevision_ != revision || modelsBuilt_ != (models_ ? models_->revision : 0)) {
    return;
  }
  const auto centre = boxRegionMove(region_, frame_.focus->x / kBlockMetres, frame_.focus->z / kBlockMetres);
  if (!centre) return;
  const BoxRegion next = boxRegionAt(region_, *centre);
  // The build reads a copy of the window's chunks (and a block round), so the
  // world can change meanwhile; whole chunks, as they're stored.
  auto blocks = std::make_shared<World>();
  const int x0 = next.lo[0] - 1, x1 = next.lo[0] + next.size[0], z0 = next.lo[2] - 1, z1 = next.lo[2] + next.size[2];
  if (!blocks->blocks().copyChunks(world_->blocks(), x0, x1, z0, z1)) {
    const int size = world_->blocks().shape().size;
    std::vector<std::optional<Block>> palette;
    world_->blocks().forEachChunk([&](int cx, int cz, std::span<const uint16_t> cells, std::span<const Block> types) {
      if ((cx + 1) * size - 1 < x0 || cx * size > x1 || (cz + 1) * size - 1 < z0 || cz * size > z1) return;
      palette.assign(types.size(), std::nullopt);
      for (size_t i = 1; i < types.size(); ++i) palette[i] = types[i];
      blocks->blocks().putChunk(cx, cz, cells, palette);
    });
  }
  LightJob job;
  job.world = world_;
  job.revision = revision;
  job.models = modelsBuilt_;
  job.centre = *centre;
  // The thread also maps what carries from the light installed now (if it's
  // still the one when this lands) and makes the walks' tables.
  job.result = std::async(std::launch::async, [blocks, next, art = art_, models = modelBoxes_, from = lightBuild_,
                                               allocator = gpu_->allocator, device = gpu_->device,
                                               most3D = gpu_->caps.maxImageDimension3D,
                                               lamps = lights_ && !lights_->empty()]() {
    std::pair<BoxLightBuild, LightPrep> out{buildBoxLight(*blocks, next, art, &models), LightPrep{}};
    const BoxLightBuild& b = out.first;
    LightPrep& prep = out.second;
    prep.from = from;
    if (from) prep.carry = boxCarry(from->region, from->cells, from->bricks, b.region, b.cells, b.bricks);
    prep.solidBits = blockSolidBits(b.region, b.masks);
    prep.zStarts = boxZStarts(b.region, b.cells);
    // Its buffers, as installLight makes them (any it can't is made there).
    PreBuffers& m = prep.made;
    m.allocator = allocator;
    const size_t cells = std::max<size_t>(b.cells.cells.size(), 1);
    const std::vector<uint32_t> zeros(cells, 0), oneCell(1, 0), noGlass(1, 0);
    const std::vector<uint32_t>& cellData = b.cells.cells.empty() ? oneCell : b.cells.cells;
    const std::vector<uint32_t>& glassAt = b.masks.glassAt.empty() ? noGlass : b.masks.glassAt;
    constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const auto make = [&](int i, size_t words, VkBufferUsageFlags usage, const void* data) {
      if (words && !makeBuffer(allocator, words * sizeof(uint32_t), usage, data, &m.buffer[i], &m.memory[i])) {
        m.buffer[i] = VK_NULL_HANDLE;
      }
    };
    make(PreBuffers::Block, b.masks.solid.size(), kStorage, b.masks.solid.data());
    make(PreBuffers::Cell, cells, kStorage, cellData.data());
    make(PreBuffers::Sky, cells, kCellBufferUsage, zeros.data());  // floats, zero
    make(PreBuffers::Brick, b.bricks.of.size(), kStorage, b.bricks.of.data());
    make(PreBuffers::Solid, prep.solidBits.size(), kStorage, prep.solidBits.data());
    make(PreBuffers::GlassAt, glassAt.size(), kStorage, glassAt.data());
    make(PreBuffers::Tints, b.masks.tints.size(), kStorage, b.masks.tints.data());
    make(PreBuffers::Carded, cells, kCellBufferUsage, zeros.data());
    {
      VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      bi.size = cells * sizeof(uint32_t);
      bi.usage = kCellBufferUsage;
      VmaAllocationCreateInfo ai{};
      ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
      for (int i : {int(PreBuffers::SunWalked), int(PreBuffers::LampWalked)}) {
        if (vmaCreateBuffer(allocator, &bi, &ai, &m.buffer[i], &m.memory[i], nullptr) != VK_SUCCESS) m.buffer[i] = VK_NULL_HANDLE;
      }
    }
    // The carry kernels' lists (installLight's, at least an entry each).
    if (prep.carry) {
      std::vector<uint32_t> pairs, runs;
      for (const auto& [f, t] : prep.carry->bricks) pairs.insert(pairs.end(), {f, t});
      for (const auto& [f, t, n] : prep.carry->runs) runs.insert(runs.end(), {f, t, n});
      if (pairs.empty()) pairs.assign(2, 0);
      if (runs.empty()) runs.assign(3, 0);
      make(PreBuffers::Pairs, pairs.size(), kStorage, pairs.data());
      make(PreBuffers::Runs, runs.size(), kStorage, runs.data());
    }
    // The light, tint and lamp textures, the sizes installLight wants.
    m.device = device;
    std::array<int, 3> atlas{};
    if (lightAtlas(b.region.n, b.bricks.count, most3D, atlas)) {
      const uint32_t side = static_cast<uint32_t>(b.region.n + 2);
      const VkExtent3D full{atlas[0] * side, atlas[1] * side, atlas[2] * side}, texel{1, 1, 1};
      const VkExtent3D sizes[PreBuffers::kImages] = {full, b.masks.hasGlass() ? full : texel,
                                                     lamps && !b.cells.cells.empty() ? full : texel};
      for (int i = 0; i < PreBuffers::kImages; ++i) {
        if (makeLightImage(allocator, device, sizes[i], &m.image[i], &m.imageMemory[i], &m.view[i])) m.extent[i] = sizes[i];
      }
    }
    return out;
  });
  lightJob_ = std::move(job);
}

void TerrainPass::recordWalks(VkCommandBuffer cmd) {
  const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  auto imageBarrier = [&](VkImageLayout from, VkImageLayout to, VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                          VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    VkImageMemoryBarrier b[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}, {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
    for (int i = 0; i < 2; ++i) {
      b[i].oldLayout = from;
      b[i].newLayout = to;
      b[i].srcAccessMask = srcAccess;
      b[i].dstAccessMask = dstAccess;
      b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b[i].image = i ? tint_ : light_;
      b[i].subresourceRange = range;
    }
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 2, b);
  };
  // A moved window: the old light's shared cells copied across, the light
  // ready at once, and every cell walked again (sky and sun) over frames.
  if (carry_ && !carry_->recorded) {
    recordCarry(cmd);
    carry_->recorded = true;
    carry_->recordedAt = recordCount_;
    lightReady_ = true;
    rolling_ = rollSky_ = true;
    rollCursor_ = 0;
    walkedSun_ = frame_.sunDir;
  }
  const WalkPush push = walkPushFor(region_, top_, cellCount_, walkedSun_, atlasBricks_, glassy_, walkTints_, smokeCount_);
  const uint32_t groups = (cellCount_ + kWalkGroup - 1) / kWalkGroup;
  constexpr VkPipelineStageFlags kReaders = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const VkDescriptorSet walkSets[2] = {bound(walkSet_), bound(smokeSet_)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, walkLayout_, 0, 2, walkSets, 0, nullptr);
  vkCmdPushConstants(cmd, walkLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  if (walkSky_ || !lightReady_) {
    // Everything that isn't a surface cell reads 0.
    imageBarrier(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, kReaders, 0,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    const VkClearColorValue zero{};
    vkCmdClearColorImage(cmd, light_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
    vkCmdClearColorImage(cmd, tint_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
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
  // The sun walked (when it moved), then laid into the texels through the smoke.
  if (groups && (walkSun_ || !lightReady_)) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sunPipeline_);
    vkCmdDispatch(cmd, groups, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }
  // A turning sun's share of the cells: walked and laid with this frame's sun.
  rollCount_ = 0;
  if (rolling_ && !walkSun_ && cellCount_) {
    const uint32_t frames = rollSky_ ? kMoveRollFrames : kRollFrames;
    const uint32_t n = std::min(cellCount_ - std::min(rollCursor_, cellCount_),
                                std::max(kWalkGroup, (cellCount_ + frames - 1) / frames));
    WalkPush p = walkPushFor(region_, top_, cellCount_, frame_.sunDir, atlasBricks_, glassy_, walkTints_, smokeCount_);
    p.glass[2] = static_cast<int32_t>(rollCursor_);
    p.glass[3] = static_cast<int32_t>(n);
    vkCmdPushConstants(cmd, walkLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
    if (rollSky_) {  // a moved window: the sky's walks too, before compose reads them
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skyPipeline_);
      vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sunPipeline_);
    vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, composePipeline_);
    vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
    rollFrom_ = rollCursor_;
    rollCount_ = n;
    rollCursor_ += n;
    if (rollCursor_ >= cellCount_) rolling_ = rollSky_ = false;
    vkCmdPushConstants(cmd, walkLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  }
  // All of it after a walk; only the smoke growing, this frame's share of a tick's worth.
  const bool rollOnly = !(walkSun_ || walkSky_ || composeSun_ || composeFull_ || !lightReady_);
  if (cellCount_ && !rollOnly) {
    const bool full = walkSun_ || walkSky_ || composeFull_ || !lightReady_;
    const uint32_t n = full ? cellCount_ : slice(cellCount_);
    WalkPush p = push;
    p.glass[2] = static_cast<int32_t>(full ? 0 : composeCursor_);
    p.glass[3] = static_cast<int32_t>(n);
    composeCursor_ = full ? 0 : (composeCursor_ + n) % cellCount_;
    vkCmdPushConstants(cmd, walkLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, composePipeline_);
    vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
  }
  imageBarrier(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
               VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
  walkSky_ = walkSun_ = composeSun_ = composeFull_ = false;
  lightReady_ = true;
  if (!rollOnly) {
    cardsDirty_ = true;  // the walks laid the sun without the cards' shadows
    ++sunWalks_;
  }
}

// Tier B's smoke light (smokefield.slang): all of it when the list or the
// field changed; a slice a frame while a cloud rolls out or the sun turns;
// the lamps alone, all of them, when Tier B's lights' list changed.
void TerrainPass::recordSmokeField(VkCommandBuffer cmd, bool newList) {
  if (!smokeCount_ || !smokeFieldPipeline_) return;
  const Vec3& L = frame_.sunDir;
  const bool turned = L.x * smokeLitSun_.x + L.y * smokeLitSun_.y + L.z * smokeLitSun_.z < std::cos(0.001);
  const bool full = newList || smokeFieldDue_ || fieldChanges_ != smokeLitField_;
  const bool part = turned || (smoke_ && smoke_->growing(smokeNow_));
  if (smokeCursor_ >= smokeCount_) smokeCursor_ = 0;
  // Last frame's draw has read the light before this writes it.
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = smokeLight_;
  b.size = VK_WHOLE_SIZE;
  const auto run = [&](uint32_t first, uint32_t n, float mode) {
    Push push{};
    push.sun[0] = static_cast<float>(L.x);
    push.sun[1] = static_cast<float>(L.y);
    push.sun[2] = static_cast<float>(L.z);
    push.sun[3] = static_cast<float>(frame_.sun);
    push.misc[0] = static_cast<float>(first);
    push.misc[1] = static_cast<float>(n);
    push.misc[2] = static_cast<float>(smokeCount_);
    push.misc[3] = mode;
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
    const VkDescriptorSet sets[2] = {bound(drawSet_), bound(smokeSet_)};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, leafLightLayout_, 0, 2, sets, 0, nullptr);
    vkCmdPushConstants(cmd, leafLightLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, smokeFieldPipeline_);
    vkCmdDispatch(cmd, (n + 63) / 64, 1, 1);
  };
  bool ran = false;
  if (full || part) {
    const uint32_t n = full ? smokeCount_ : slice(smokeCount_);
    run(full ? 0 : smokeCursor_, n, 0.0f);
    smokeCursor_ = full ? 0 : (smokeCursor_ + n) % smokeCount_;
    if (full) smokeLampsLit_ = fieldLampUploads_;
    smokeFieldDue_ = false;
    smokeLitField_ = fieldChanges_;
    if (turned) smokeLitSun_ = L;
    ran = true;
  }
  if (smokeLampsLit_ != fieldLampUploads_) {
    smokeLampsLit_ = fieldLampUploads_;
    run(0, smokeCount_, 2.0f);
    ran = true;
  }
  if (giRan_ && !full) {
    // GI's bounce, a slice a frame (it settles as the entries do).
    if (smokeBounceCursor_ >= smokeCount_) smokeBounceCursor_ = 0;
    const uint32_t n = slice(smokeCount_);
    run(smokeBounceCursor_, n, 3.0f);
    smokeBounceCursor_ = (smokeBounceCursor_ + n) % smokeCount_;
    ran = true;
  }
  if (!ran) return;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 0, nullptr, 1, &b,
                       0, nullptr);
}

uint32_t TerrainPass::slice(uint32_t total) const {
  const double share = std::clamp(sliceShare_, 0.0, 1.0);
  return std::clamp<uint32_t>(static_cast<uint32_t>(std::ceil(total * share)), std::min(total, kWalkGroup), total);
}

void TerrainPass::recordSmokeLight(VkCommandBuffer cmd, bool full) {
  if (!smokeCount_ || !smokeLightPipeline_ || !light_) return;
  WalkPush push = walkPushFor(region_, top_, cellCount_, frame_.sunDir, atlasBricks_, glassy_, walkTints_, smokeCount_);
  if (smokeCursor_ >= smokeCount_) smokeCursor_ = 0;
  const uint32_t n = full ? smokeCount_ : slice(smokeCount_);
  push.glass[2] = static_cast<int32_t>(full ? 0 : smokeCursor_);
  push.glass[3] = static_cast<int32_t>(n);
  smokeCursor_ = full ? 0 : (smokeCursor_ + n) % smokeCount_;
  const VkDescriptorSet walkSets[2] = {bound(walkSet_), bound(smokeSet_)};
  // Last frame's draw has read the light before this writes it.
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = smokeLight_;
  b.size = VK_WHOLE_SIZE;
  b.srcAccessMask = 0;
  b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &b,
                       0, nullptr);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, walkLayout_, 0, 2, walkSets, 0, nullptr);
  vkCmdPushConstants(cmd, walkLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, smokeLightPipeline_);
  vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 0, nullptr, 1, &b,
                       0, nullptr);
}

// The leaves' light (shaders/leaflight.slang): the cubes left to light,
// all of them when leafLightFull_, else a slice of kLeafSlice a frame round
// the list. After the walks and the lights; before the draw reads it.
void TerrainPass::recordLeafLight(VkCommandBuffer cmd) {
  constexpr uint32_t kLeafSlice = 2048;  // faces
  if (!leafLightPipeline_ || !leafCount_ || !leafLightLeft_) return;
  const uint32_t n = leafLightFull_ ? leafLightLeft_ : std::min(leafLightLeft_, kLeafSlice);
  const uint32_t first = leafLightCursor_;
  leafLightCursor_ = (leafLightCursor_ + n) % leafCount_;
  leafFacesLit_ += n;
  leafLightLeft_ -= n;
  if (!leafLightLeft_) leafLightFull_ = false;
  dispatchLeafLight(cmd, first, n, leafSunOnly_ ? 1.0f : 0.0f);
}

// The leaves' kernel over n faces from `first`; mode 0 all, 1 the sun alone, 2 Tier B's lamps alone.
void TerrainPass::dispatchLeafLight(VkCommandBuffer cmd, uint32_t first, uint32_t n, float mode) {
  Push push{};
  push.light[2] = frame_.boxLight && light_ ? 1.0f : 0.0f;
  push.debug[0] = static_cast<float>(skip_);
  push.sun[0] = static_cast<float>(frame_.sunDir.x);
  push.sun[1] = static_cast<float>(frame_.sunDir.y);
  push.sun[2] = static_cast<float>(frame_.sunDir.z);
  push.sun[3] = static_cast<float>(frame_.sun);
  push.misc[0] = static_cast<float>(first);
  push.misc[1] = static_cast<float>(n);
  push.misc[2] = static_cast<float>(leafCount_);
  push.misc[3] = mode;
  // The walks' writes before the reads; last frame's draw before the writes.
  VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  m.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &m, 0, nullptr, 0, nullptr);
  const VkDescriptorSet sets[2] = {bound(drawSet_), bound(smokeSet_)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, leafLightLayout_, 0, 2, sets, 0, nullptr);
  vkCmdPushConstants(cmd, leafLightLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, leafLightPipeline_);
  vkCmdDispatch(cmd, (n * 4 + 63) / 64, 1, 1);
  m.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 1, &m, 0, nullptr, 0,
                       nullptr);
}

// The leaf buffer made again: the head (the wind's, written each frame, and
// the species' ramps), then the cubes. Its binding written. The device is idle.
bool TerrainPass::writeLeaves(const std::vector<float>& cubes) {
  constexpr size_t kHead = 20;  // windcommon.slang kLeafHead
  std::vector<float> data(kHead * 4, 0.0f);
  data[0] = 1;  // the wind along +x, a breeze
  data[1] = 1;
  const auto species = treeSpecies();
  for (size_t s = 0; s < std::min<size_t>(species.size(), 4); ++s) {
    const auto& ramp = species[s].ramp;
    if (ramp.empty()) continue;
    for (size_t k = 0; k < 4; ++k) {
      const auto& c = ramp[std::min(ramp.size() - 1, k * (ramp.size() - 1) / 3)];
      for (int a = 0; a < 3; ++a) {
        const double v = c[a] / 255.0;
        data[(4 + s * 4 + k) * 4 + a] = static_cast<float>(v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4));
      }
    }
  }
  const uint32_t count = static_cast<uint32_t>(cubes.size() / 8);
  data[3 * 4] = static_cast<float>(count);
  data.insert(data.end(), cubes.begin(), cubes.end());
  // The order, until the first sort: as listed.
  const size_t orderAt = data.size();
  data.resize(orderAt + (count + 3) / 4 * 4, 0.0f);
  for (uint32_t i = 0; i < count; ++i) std::memcpy(&data[orderAt + i], &i, sizeof i);
  leafCubes_ = cubes;
  leafSortedFor_ = {0, 0, 0};  // sorted again on the next frame
  retireBuffer(leafBuffer_, leafMemory_);  // a frame in flight may read the old ones: no wait
  leafBuffer_ = VK_NULL_HANDLE;
  leafCount_ = 0;
  if (!makeBuffer(gpu_->allocator, data.size() * sizeof(float),
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, data.data(), &leafBuffer_, &leafMemory_)) {
    log::error("trees: can't allocate {} leaf quads", count);
    return false;
  }
  // The light: 8 float4 a face (leaflight.slang), lit in full on the next frame.
  retireBuffer(leafLight_, leafLightMemory_);
  leafLight_ = VK_NULL_HANDLE;
  const std::vector<float> dark(std::max<size_t>(count, 1) * 8 * 4, 0.0f);
  if (!makeBuffer(gpu_->allocator, dark.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dark.data(), &leafLight_,
                  &leafLightMemory_)) {
    log::error("trees: can't allocate the light of {} leaf cubes", count);
    return false;
  }
  {
    const VkDescriptorBufferInfo lightInfo{leafLight_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet lw{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    lw.dstSet = smokeSet_;
    lw.dstBinding = 4;
    lw.descriptorCount = 1;
    lw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    lw.pBufferInfo = &lightInfo;
    vkUpdateDescriptorSets(gpu_->device, 1, &lw, 0, nullptr);
  }
  leafCount_ = count;
  leafLightCursor_ = 0;
  leafLightLeft_ = count;
  leafLampsLit_ = UINT64_MAX;
  leafSunOnly_ = false;
  leafLightFull_ = true;
  const VkDescriptorBufferInfo info{leafBuffer_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = drawSet_;
  w.dstBinding = 13;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  w.pBufferInfo = &info;
  vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
  if (sunSet_) {  // GI's leaf asks (texelgi.slang leafAskMain)
    w.dstSet = sunSet_;
    vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
    leafAskSet_ = true;
  }
  return true;
}

// Whether a model face shows any part-clear texel (alpha 16-239, as the
// terrain's art sorts: textures.h), in any frame it shows: it's blended.
static bool translucentFace(const Model& m, const ModelCube& c, const ModelFace& f, int frames) {
  const auto range = [&](const AxisMap& a) {
    if (f.wrap > 0) return std::array<int, 2>{0, f.wrap - 1};  // tiled: every pixel of the tile
    const int p0 = a.o + a.d * c.min[a.axis], p1 = a.o + a.d * (c.max[a.axis] - 1);
    return std::array<int, 2>{std::min(p0, p1), std::max(p0, p1)};
  };
  const auto [x0, x1] = range(f.u);
  const auto [y0, y1] = range(f.v);
  for (int k = 0; k < std::max(frames, 1); ++k) {
    for (int y = y0; y <= y1; ++y) {
      const int row = y + k * m.frameHeight;
      if (row < 0 || row >= m.height) continue;
      for (int x = std::max(x0, 0); x <= std::min(x1, m.width - 1); ++x) {
        const uint8_t a = m.rgba[(static_cast<size_t>(row) * m.width + x) * 4 + 3];
        if (a >= 16 && a <= 239) return true;
      }
    }
  }
  return false;
}

// The most cells a side a merged leaf quad takes: 4 (2 m) cut the big oak's
// faces 3.1x; its light is read at its corners.
constexpr int kLeafSpan = 4;

// The leaf faces drawn - the trees' and the leaves placed as blocks - merged
// into quads (world/trees.h mergeLeafFaces), two float4 each
// (shaders/windcommon.slang): centre (metres), face x 4 + species + its
// bottom's height; half sizes, its top's. Kept unless the trees placed, the
// library or (blocksChanged) the blocks' leaves changed.
void TerrainPass::buildLeaves(bool blocksChanged) {
  std::vector<float> leaves;
  std::vector<std::pair<const void*, std::array<int, 3>>> leafy;
  if (models_) {
    for (const PlacedModel& p : models_->placed) {
      if (!p.leaves.empty()) leafy.push_back({p.model, p.origin});
    }
  }
  const bool leavesKept = !blocksChanged && leafy == leavesFor_ && cachedGeneration_ == (library_ ? library_->generation() : 0);
  // Each set of leaf cells (a tree's, the blocks') merged into quads.
  const int kCellUnits = kModelUnits / kGrid;
  const auto addQuads = [&](const std::vector<ModelLeaf>& shown, int species) {
    if (shown.empty()) return;
    // The cells on their lattice, from the first.
    const auto ref = shown[0].centre;
    std::vector<ShownLeaf> cells;
    cells.reserve(shown.size());
    for (const ModelLeaf& l : shown) {
      ShownLeaf s;
      for (int a = 0; a < 3; ++a) s.at[a] = (l.centre[a] - ref[a]) / kCellUnits;
      s.height = l.height;
      s.faces = l.faces;
      cells.push_back(s);
    }
    for (const LeafQuad& q : mergeLeafFaces(cells, kLeafSpan)) {
      float c[3];
      for (int a = 0; a < 3; ++a) c[a] = static_cast<float>((ref[a] + q.centre[a] * kCellUnits) * kModelTexelMetres);
      const float cell = static_cast<float>(kCellUnits * kModelTexelMetres);
      leaves.insert(leaves.end(), {c[0], c[1], c[2],
                                   static_cast<float>(q.face * 4 + std::max(species, 0)) +
                                       std::min(static_cast<float>(q.hLo), 0.999f),
                                   static_cast<float>(q.half1) * cell, static_cast<float>(q.half2) * cell,
                                   std::min(static_cast<float>(q.hHi), 0.999f), 0.0f});
    }
  };
  if (!leavesKept) {
    if (models_) {
      for (const PlacedModel& p : models_->placed) addQuads(p.leaves, p.model->leafSpecies);
    }
    addQuads(blockLeaves_.shown, kBlockLeafSpecies);
    leavesFor_ = std::move(leafy);
    writeLeaves(leaves);
  }
}

// The placed models' faces as quads (shaders/model.slang has the layout),
// and with `atlas` every library model's texture shelf-packed into one
// image (the device idle for that only). With no faces, one quad's room so the binding holds.
void TerrainPass::buildModels(bool atlas) {
  if (atlas) {
    vkDeviceWaitIdle(gpu_->device);
    atlasAt_.clear();
    int width = 256, x = 0, y = 0, shelf = 0;
    if (library_) {
      for (const auto* set : {&library_->all(), &library_->trees()}) {
        for (const auto& [name, m] : *set) width = std::max(width, m.width);
      }
      for (const auto* set : {&library_->all(), &library_->trees()}) {
        for (const auto& [name, m] : *set) {
          if (x + m.width > width) x = 0, y += shelf, shelf = 0;
          atlasAt_.push_back({name, {x, y}});
          x += m.width;
          shelf = std::max(shelf, m.height);
        }
      }
    }
    const int height = std::max(y + shelf, 1);
    std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4, 255);
    if (library_) {
      for (const auto& [name, at] : atlasAt_) {
        const Model* found = library_->find(name);
        const Model& m = found ? *found : library_->trees().find(name)->second;
        for (int r = 0; r < m.height; ++r) {
          std::copy_n(&m.rgba[static_cast<size_t>(r) * m.width * 4], static_cast<size_t>(m.width) * 4,
                      &pixels[(static_cast<size_t>(at[1] + r) * width + at[0]) * 4]);
        }
      }
    }
    modelAtlas_.create(*gpu_, static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1, kArtFormat, pixels.data());
    // Their maps, the same packing: a layer of normals, then one of specular (flat, rough where a model has none).
    const size_t layer = static_cast<size_t>(width) * height * 4;
    std::vector<uint8_t> maps(2 * layer);
    for (size_t i = 0; i < 2 * layer; i += 4) std::copy_n(i < layer ? kFlatNormal : kRoughSpecular, 4, &maps[i]);
    if (library_) {
      for (const auto& [name, at] : atlasAt_) {
        const Model* found = library_->find(name);
        const Model& m = found ? *found : library_->trees().find(name)->second;
        for (int k = 0; k < 2; ++k) {
          const std::vector<uint8_t>& src = k == 0 ? m.normals : m.specular;
          if (src.size() != m.rgba.size()) continue;
          for (int r = 0; r < m.height; ++r) {
            std::copy_n(&src[static_cast<size_t>(r) * m.width * 4], static_cast<size_t>(m.width) * 4,
                        &maps[k * layer + (static_cast<size_t>(at[1] + r) * width + at[0]) * 4]);
          }
        }
      }
    }
    modelPbr_.create(*gpu_, static_cast<uint32_t>(width), static_cast<uint32_t>(height), 2, VK_FORMAT_R8G8B8A8_UNORM,
                     maps.data());
    writeImages();
  }
  const uint64_t generation = library_ ? library_->generation() : 0;
  if (generation != cachedGeneration_) translucent_.clear(), leavesFor_.clear();
  std::vector<int32_t> quads;
  modelBlendQuads_.clear();
  modelBlendCentres_.clear();
  modelBoxes_.clear();
  if (models_) {
    modelBoxes_ = models_->boxes();
    for (const PlacedModel& p : models_->placed) {
      std::array<int, 2> at{0, 0};
      const std::string& textureName = p.model->texture.empty() ? p.name : p.model->texture;
      for (const auto& [name, a] : atlasAt_) {
        if (name == textureName) at = a;
      }
      // The texture's owner: a grown tree draws with its species'.
      const Model* owner = p.model;
      if (!p.model->texture.empty() && library_) {
        const auto it = library_->trees().find(p.model->texture);
        if (it == library_->trees().end()) continue;
        owner = &it->second;
      }
      const Model& m = *owner;
      const int frameMs = m.frames > 1 ? static_cast<int>(std::lround(m.frameSeconds * 1000)) : 0;
      for (const ModelCube& c : p.cubes) {
        for (int d = 0; d < 6; ++d) {
          if (!c.faces[d]) continue;
          const ModelFace& f = *c.faces[d];
          const int frames = f.baked ? 1 : m.frames;  // a baked face is the first frame's
          const int32_t q[16] = {c.min[0], c.min[1], c.min[2], d | (c.light ? 8 : 0) | ((frames > 1 ? frameMs : 0) << 4),
                                 c.max[0], c.max[1], c.max[2], (frames & 255) | ((m.frameHeight & 0xFFFF) << 8) | (f.wrap << 24),
                                 f.u.axis, f.u.o, f.u.d, f.v.axis,
                                 f.v.o, f.v.d, at[0], at[1]};
          const auto range = [&](const AxisMap& a) {
            return f.wrap > 0 ? -f.wrap : a.o + a.d * c.min[a.axis] + 4096 * (a.o + a.d * (c.max[a.axis] - 1));
          };
          const std::array<intptr_t, 6> key{reinterpret_cast<intptr_t>(&m), range(f.u), range(f.v), frames,
                                            f.u.axis * 4 + f.v.axis, f.u.d * 4 + f.v.d};
          auto found = translucent_.find(key);
          if (found == translucent_.end()) found = translucent_.emplace(key, translucentFace(m, c, f, frames)).first;
          if (found->second) {
            modelBlendQuads_.insert(modelBlendQuads_.end(), q, q + 16);
            modelBlendCentres_.push_back({static_cast<float>((c.min[0] + c.max[0]) * 0.5 * kModelTexelMetres),
                                          static_cast<float>((c.min[1] + c.max[1]) * 0.5 * kModelTexelMetres),
                                          static_cast<float>((c.min[2] + c.max[2]) * 0.5 * kModelTexelMetres)});
          } else {
            quads.insert(quads.end(), q, q + 16);
          }
        }
      }
    }
  }
  buildLeaves(false);
  cachedGeneration_ = generation;
  modelSolidCount_ = static_cast<uint32_t>(quads.size() / 16);
  quads.insert(quads.end(), modelBlendQuads_.begin(), modelBlendQuads_.end());  // sorted into place below
  modelQuadCount_ = static_cast<uint32_t>(quads.size() / 16);
  if (quads.empty()) quads.assign(16, 0);
  // A new buffer (sortModelBlend), the old retired: no wait for the frames in flight.
  modelQuadsCpu_ = std::move(quads);
  sortModelBlend();
  writeModelHits(modelQuadsCpu_);
}

// The model hits' table's hash of a tile (texelgi.slang modelHitHash, the same).
static uint32_t modelHitHash(int x, int y, int z) {
  return (static_cast<uint32_t>(x) * 73856093u) ^ (static_cast<uint32_t>(y) * 19349663u) ^ (static_cast<uint32_t>(z) * 83492791u);
}

// The model faces' index for reflections (texelgi.slang modelHitFace): a hash
// table by tile of the solid faces (quads' first modelSolidCount_) whose cube
// reaches into it. Its first word the table's size (a power of two; 0 none),
// then 4 words an entry: (x, z) and y + 32768 as u16s (y's top bit set: taken),
// where its list starts and how long it is; then the lists, quad numbers.
void TerrainPass::writeModelHits(const std::vector<int32_t>& quads) {
  std::unordered_map<int64_t, std::vector<uint32_t>> byTile;
  const int U = kModelUnits;
  const auto tileOf = [U](int texel) { return static_cast<int>(std::floor((texel + U / 2.0) / U)); };
  for (uint32_t q = 0; q < modelSolidCount_ && 16 * q + 7 < quads.size(); ++q) {
    const int32_t* f = &quads[16 * static_cast<size_t>(q)];
    if ((f[3] >> 3) & 1) continue;  // a light's cube: drawn unlit, not lit in a mirror either
    int lo[3], hi[3];
    for (int a = 0; a < 3; ++a) lo[a] = tileOf(f[a]), hi[a] = tileOf(f[4 + a] - 1);
    for (int z = lo[2]; z <= hi[2]; ++z) {
      for (int y = lo[1]; y <= hi[1]; ++y) {
        for (int x = lo[0]; x <= hi[0]; ++x) {
          const int64_t k = (static_cast<int64_t>(x & 0xFFFF) << 32) | (static_cast<int64_t>(y & 0xFFFF) << 16) | (z & 0xFFFF);
          byTile[k].push_back(q);
        }
      }
    }
  }
  uint32_t cap = byTile.empty() ? 0 : 16;
  while (cap && cap < 2 * byTile.size()) cap *= 2;
  std::vector<uint32_t> words(1 + 4 * static_cast<size_t>(cap), 0u);
  words[0] = cap;
  for (const auto& [k, list] : byTile) {
    const auto x = static_cast<int16_t>(k >> 32), y = static_cast<int16_t>(k >> 16), z = static_cast<int16_t>(k);
    const uint32_t key0 = static_cast<uint32_t>(static_cast<uint16_t>(x + 32768)) | (static_cast<uint32_t>(static_cast<uint16_t>(z + 32768)) << 16);
    const uint32_t key1 = static_cast<uint32_t>(static_cast<uint16_t>(y + 32768)) | 0x80000000u;
    uint32_t h = modelHitHash(x, y, z) & (cap - 1);
    while (words[1 + 4 * static_cast<size_t>(h) + 1]) h = (h + 1) & (cap - 1);
    uint32_t* e = &words[1 + 4 * static_cast<size_t>(h)];
    e[0] = key0, e[1] = key1, e[2] = static_cast<uint32_t>(words.size()), e[3] = static_cast<uint32_t>(list.size());
    words.insert(words.end(), list.begin(), list.end());
  }
  retireBuffer(modelHits_, modelHitsMemory_);
  modelHits_ = VK_NULL_HANDLE, modelHitsMemory_ = VK_NULL_HANDLE;
  if (!makeBuffer(gpu_->allocator, words.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, words.data(),
                  &modelHits_, &modelHitsMemory_)) {
    log::error("models: no memory for the reflections' index");
    modelHits_ = VK_NULL_HANDLE, modelHitsMemory_ = VK_NULL_HANDLE;
  }
  writeReflectSet();
}

// The reflections' bindings in the texel cache's kernel set (texelgi.slang
// reflectMain): the model faces (29) and their index (30), the terrain art
// (31) and its maps (32), the model atlas (33) and its maps (34).
void TerrainPass::writeReflectSet() {
  writeRigKernelSet();
  // Before the images are made (and after they're gone): written once they are.
  if (!sunSet_ || !albedo_.view() || !pbrMaps_.view() || !modelAtlas_.view() || !modelPbr_.view()) return;
  if (!modelHits_) {
    const uint32_t none[4] = {};
    if (!makeBuffer(gpu_->allocator, sizeof none, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, none, &modelHits_, &modelHitsMemory_)) {
      modelHits_ = VK_NULL_HANDLE, modelHitsMemory_ = VK_NULL_HANDLE;
      return;
    }
  }
  const VkDescriptorBufferInfo buffers[2] = {{modelQuads_ ? modelQuads_ : modelHits_, 0, VK_WHOLE_SIZE},
                                             {modelHits_, 0, VK_WHOLE_SIZE}};
  const VkDescriptorImageInfo images[4] = {{VK_NULL_HANDLE, albedo_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, pbrMaps_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, modelAtlas_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                           {VK_NULL_HANDLE, modelPbr_.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
  VkWriteDescriptorSet w[6] = {};
  for (uint32_t i = 0; i < 6; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = sunSet_;
    w[i].dstBinding = 29 + i;
    w[i].descriptorCount = 1;
    w[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    if (i < 2) w[i].pBufferInfo = &buffers[i];
    else w[i].pImageInfo = &images[i - 2];
  }
  vkUpdateDescriptorSets(gpu_->device, 6, w, 0, nullptr);
}

// The lights' texture, laid out as light_ (full) or a texel (until there's a
// light), cleared before its first use; the draws' and walks' descriptors
// written. The device is idle.
bool TerrainPass::makeLampImage(bool full, PreBuffers* made) {
  retireImage(lamp_, lampMemory_, lampView_);
  lampView_ = VK_NULL_HANDLE;
  lamp_ = VK_NULL_HANDLE;
  lampMemory_ = VK_NULL_HANDLE;
  lampFull_ = false;
  const VkExtent3D extent = full ? lightExtent_ : VkExtent3D{1, 1, 1};
  if (!(made && made->takeImage(PreBuffers::Lamp, extent, &lamp_, &lampMemory_, &lampView_)) &&
      !makeLightImage(gpu_, extent, &lamp_, &lampMemory_, &lampView_)) {
    return false;
  }
  lampFull_ = full;
  lampFresh_ = walkLamps_ = true;
  const VkDescriptorImageInfo sampled{linear_, lampView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo storage{VK_NULL_HANDLE, lampView_, VK_IMAGE_LAYOUT_GENERAL};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  w[0].dstSet = drawSet_;
  w[0].dstBinding = 10;
  w[0].descriptorCount = 1;
  w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  w[0].pImageInfo = &sampled;
  w[1].dstSet = walkSet_;
  w[1].dstBinding = 12;
  w[1].descriptorCount = 1;
  w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  w[1].pImageInfo = &storage;
  vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  return true;
}

// The lights (shaders/boxlight.slang lampMain): their list up when they or
// their strength change; walked when they or the world do, or the smoke is
// cast or cleared, and a slice a frame (a tick's worth) while it rolls out.
bool TerrainPass::recordFieldLamps(VkCommandBuffer cmd) {
  if (!fieldLampsBuffer_) return false;
  const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const bool first = fieldLampsAt_ < 0;
  const double step = first ? 1.0 : std::min(now - fieldLampsAt_, 0.1) / kFieldLampFade;
  fieldLampsAt_ = now;
  const uint64_t revision = lights_ ? lights_->revision() : 0;
  const float strength = static_cast<float>(frame_.lampLightField);
  const bool easing = std::any_of(fieldLamps_.begin(), fieldLamps_.end(), [](const FieldLamp& f) { return f.weight < 1; });
  if (!first && revision == fieldLampsRevision_ && strength == fieldLampsStrength_ && !easing &&
      fieldChanges_ == fieldLampsChanges_) {
    return false;
  }
  // Those that give the player (else the camera) most: their brightness over (1 + (d / reach)^2).
  std::vector<std::pair<double, FieldLamp>> now_;
  if (fieldSun_ && lights_) {
    const Vec3 at = frame_.focus ? *frame_.focus : frame_.eye;
    const Light* carried = lights_->carried();
    for (const Light& l : lights_->all()) {
      FieldLamp f;
      f.key = &l == carried ? std::string("carried")
                            : std::format("{} {} {} {}", l.kind, l.tile.x, l.tile.y, l.tile.z);
      f.light = l;
      const Vec3 d = l.at - at;
      const double r = std::max(l.reachMetres(), 1e-3);
      const double score = (0.2126 * l.colour.x + 0.7152 * l.colour.y + 0.0722 * l.colour.z) / (1 + (d.x * d.x + d.y * d.y + d.z * d.z) / (r * r));
      now_.emplace_back(score, std::move(f));
    }
    std::sort(now_.begin(), now_.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  }
  // A light lit (new, among the most) shows at once, one put out goes at
  // once; only those joining or leaving the most fade.
  std::vector<FieldLamp> next;
  for (size_t i = 0; i < now_.size(); ++i) {
    FieldLamp& f = now_[i].second;
    const auto was = std::find_if(fieldLamps_.begin(), fieldLamps_.end(), [&](const FieldLamp& o) { return o.key == f.key; });
    const bool known = was != fieldLamps_.end() || fieldLampSeen_.contains(f.key);
    const double w = was != fieldLamps_.end() ? was->weight : 0.0;
    if (was != fieldLamps_.end()) f.lane = was->lane, f.marched = was->marched, f.marchedRadius = was->marchedRadius;
    f.weight = i < kFieldLampMax ? (known ? std::min(w + step, 1.0) : 1.0) : w - step;
    if (f.weight > 0) next.push_back(std::move(f));
  }
  fieldLampSeen_.clear();
  for (const auto& [score, f] : now_) fieldLampSeen_.insert(f.key);
  std::stable_sort(next.begin(), next.end(), [](const FieldLamp& a, const FieldLamp& b) { return a.weight > b.weight; });
  if (next.size() > kFieldLampSlots) next.resize(kFieldLampSlots);
  // The texel cache's lanes: the first of the list keep theirs or take a
  // free one; a lane's generation moves on (once a frame at most) when its
  // light is new to it or has moved, and every lane's when the field changed.
  std::array<bool, kFieldLampLanes> taken{}, moved{};
  const auto moveOn = [&](int lane) {
    if (std::exchange(moved[lane], true)) return;
    uint8_t& g = fieldLampGen_[lane];
    g = g == 255 ? 1 : g + 1;  // 0 is a texel's "none kept"
  };
  const size_t laned = std::min<size_t>(next.size(), kFieldLampLanes);
  for (size_t i = laned; i < next.size(); ++i) next[i].lane = -1;
  for (size_t i = 0; i < laned; ++i) {
    if (next[i].lane >= 0) taken[next[i].lane] = true;
  }
  for (size_t i = 0; i < laned; ++i) {
    FieldLamp& f = next[i];
    const Vec3 d = f.light.at - f.marched;
    const double far = f.key == "carried" ? kFieldLampCarriedStep : 1e-4;
    if (f.lane < 0) {
      f.lane = static_cast<int>(std::find(taken.begin(), taken.end(), false) - taken.begin());
      taken[f.lane] = true;
    } else if (d.x * d.x + d.y * d.y + d.z * d.z < far * far && f.light.radius == f.marchedRadius) {
      continue;
    }
    moveOn(f.lane);
    f.marched = f.light.at;
    f.marchedRadius = f.light.radius;
  }
  if (fieldChanges_ != fieldLampsChanges_) {
    for (int lane = 0; lane < kFieldLampLanes; ++lane) moveOn(lane);
  }
  fieldLamps_ = std::move(next);
  fieldLampsRevision_ = revision;
  fieldLampsStrength_ = strength;
  fieldLampsChanges_ = fieldChanges_;
  std::vector<float> data(4 * (1 + 3 * fieldLamps_.size()), 0.0f);
  data[0] = static_cast<float>(fieldLamps_.size());
  data[1] = strength;
  for (size_t i = 0; i < fieldLamps_.size(); ++i) {
    const Light& l = fieldLamps_[i].light;
    const float w = static_cast<float>(fieldLamps_[i].weight);
    float* a = &data[4 * (1 + 3 * i)];
    a[0] = static_cast<float>(l.at.x), a[1] = static_cast<float>(l.at.y), a[2] = static_cast<float>(l.at.z);
    a[3] = static_cast<float>(l.radius);
    a[4] = static_cast<float>(l.colour.x) * w, a[5] = static_cast<float>(l.colour.y) * w, a[6] = static_cast<float>(l.colour.z) * w;
    a[7] = static_cast<float>(l.reachMetres());
    const int lane = fieldLamps_[i].lane;
    a[8] = static_cast<float>(lane);
    a[9] = lane >= 0 ? static_cast<float>(fieldLampGen_[lane]) : 0.0f;
  }
  // GI's entries keep the sum of every light but the carried one (taken
  // fresh, texelgi.slang): its stamp moves on when any of the rest changes
  // (FNV-1a over their where, radius, colour and reach), the strength or the field.
  uint64_t hash = 1469598103934665603ull;
  const auto mix = [&](const void* p, size_t n) {
    for (size_t k = 0; k < n; ++k) hash = (hash ^ static_cast<const uint8_t*>(p)[k]) * 1099511628211ull;
  };
  int carriedAt = -1;
  for (size_t i = 0; i < fieldLamps_.size(); ++i) {
    if (fieldLamps_[i].key == "carried") {
      carriedAt = static_cast<int>(i);
      continue;
    }
    mix(&data[4 * (1 + 3 * i)], 8 * sizeof(float));
  }
  mix(&strength, sizeof(strength));
  mix(&fieldChanges_, sizeof(fieldChanges_));
  if (hash != fieldLampStaticHash_) fieldLampStaticHash_ = hash, ++fieldLampStamp_;
  data[2] = static_cast<float>(fieldLampStamp_ % 65535 + 1);  // 1-65535: GI's entries keep their lights' sum while it holds
  data[3] = static_cast<float>(carriedAt + 1);
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = fieldLampsBuffer_;
  b.size = VK_WHOLE_SIZE;
  b.srcAccessMask = 0;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd,
                       VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  vkCmdUpdateBuffer(cmd, fieldLampsBuffer_, 0, data.size() * sizeof(float), data.data());
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       0, 0, nullptr, 1, &b, 0, nullptr);
  ++fieldLampUploads_;
  return true;
}

bool TerrainPass::recordLamps(VkCommandBuffer cmd) {
  if (!light_ || !lamp_ || !lampsBuffer_) return false;
  bool changed = false;
  constexpr VkPipelineStageFlags kReaders = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const uint64_t revision = lights_ ? lights_->revision() : 0;
  const uint64_t walkRevision = lights_ ? lights_->walkRevision() : 0;
  const float strength = static_cast<float>(frame_.lampLight);
  if (revision != lampsUploaded_ || strength != lampStrength_) {
    const size_t count = lights_ && cellCount_ ? std::min(lights_->all().size(), Lights::kMax) : 0;
    std::vector<float> data(4 * (1 + 2 * count), 0.0f);
    data[0] = static_cast<float>(count);
    data[1] = strength;
    data[2] = static_cast<float>(kBandBlendFeet * kMetresPerFoot / region_.cellMetres());
    data[3] = static_cast<float>(kEdgeFadeFeet * kMetresPerFoot / region_.cellMetres());
    const double m = region_.cellMetres();
    for (size_t i = 0; i < count; ++i) {
      const Light& l = lights_->all()[i];
      float* a = &data[4 * (1 + 2 * i)];
      a[0] = static_cast<float>(l.at.x / m - region_.box0[0] - region_.offset());
      a[1] = static_cast<float>(l.at.y / m - region_.box0[1] - region_.offset());
      a[2] = static_cast<float>(l.at.z / m - region_.box0[2] - region_.offset());
      a[3] = static_cast<float>(l.brightMetres() / m);
      a[4] = static_cast<float>(l.colour.x);
      a[5] = static_cast<float>(l.colour.y);
      a[6] = static_cast<float>(l.colour.z);
      a[7] = static_cast<float>(l.reachMetres() / m);
    }
    VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = lampsBuffer_;
    b.size = VK_WHOLE_SIZE;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, kReaders, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
    vkCmdUpdateBuffer(cmd, lampsBuffer_, 0, data.size() * sizeof(float), data.data());
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kReaders, 0, 0, nullptr, 1, &b, 0, nullptr);
    // A new list (a new region) or lights added, taken away or moved a light cell: walked again.
    if (lampsUploaded_ == UINT64_MAX || walkRevision != lampsWalked_) walkLamps_ = true;
    lampsWalked_ = walkRevision;
    lampsUploaded_ = revision;
    changed = true;
    lampStrength_ = strength;
    lampCount_ = count;
  }
  const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  ib.image = lamp_;
  ib.subresourceRange = range;
  if (lampFresh_) {
    // Everything that isn't a surface cell reads 0.
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    ib.srcAccessMask = 0;
    ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, kReaders, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
    const VkClearColorValue zero{};
    vkCmdClearColorImage(cmd, lamp_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
    ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kReaders, 0, 0, nullptr, 0, nullptr, 1, &ib);
    lampFresh_ = false;
  }
  const uint64_t smokeRevision = smoke_ ? smoke_->revision() : 0;
  if (smokeRevision != lampSmoke_) {
    if (lampCount_) walkLamps_ = true;
    lampSmoke_ = smokeRevision;
  }
  const bool grow = !walkLamps_ && lampCount_ && smoke_ && smoke_->growing(smokeNow_);
  // Only the box light's reads take the walked light (Tier C): Tier B's
  // lights are the field's (fieldlamp.slang), so it waits, still due, until
  // the box light is on.
  if ((!walkLamps_ && !grow) || !lampPipeline_ || !cellCount_ || !frame_.boxLight) return changed;
  const uint32_t n = walkLamps_ ? cellCount_ : slice(cellCount_);
  // The last frames' reads (the draws, the room meter) are done before the walk writes over them.
  ib.oldLayout = ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  ib.srcAccessMask = 0;
  ib.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, kReaders, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
  WalkPush push = walkPushFor(region_, top_, cellCount_, frame_.sunDir, atlasBricks_, glassy_, walkTints_, smokeCount_);
  push.glass[1] = lampFull_ ? 1 : 0;  // the texture is there to write
  push.glass[2] = static_cast<int32_t>(walkLamps_ ? 0 : lampCursor_ % cellCount_);
  push.glass[3] = static_cast<int32_t>(n);
  lampCursor_ = walkLamps_ ? 0 : (lampCursor_ + n) % cellCount_;
  const VkDescriptorSet walkSets[2] = {bound(walkSet_), bound(smokeSet_)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, walkLayout_, 0, 2, walkSets, 0, nullptr);
  vkCmdPushConstants(cmd, walkLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lampPipeline_);
  vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kReaders, 0, 1, &mb, 0, nullptr, 0, nullptr);
  const bool walked = walkLamps_;
  walkLamps_ = false;
  return changed || walked;
}

// The room meter (shaders/boxlight.slang roomMain, roomEase): the mean light
// on the room's surface cells, eased, for the faces lifted blocks hid. Tier
// B has no box light: the room's air lit through the field (fieldroom.slang).
void TerrainPass::recordRoom(VkCommandBuffer cmd) {
  if (!roomBuffer_) return;
  const bool field = fieldSun_ && fieldRoomPipeline_ && fieldRoomEasePipeline_;
  // Out of a room: cleared, so the next room's mean is taken at once.
  if (!interior_.active || (!field && (!light_ || !roomPipeline_ || !roomEasePipeline_ || !cellCount_))) {
    if (roomPrimed_) {
      vkCmdFillBuffer(cmd, roomBuffer_, 0, VK_WHOLE_SIZE, 0);
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
      roomPrimed_ = false;
    }
    return;
  }
  if (field) {
    recordFieldRoom(cmd);
    return;
  }
  WalkPush push = walkPushFor(region_, top_, cellCount_, frame_.sunDir, atlasBricks_, glassy_, walkTints_, smokeCount_);
  for (int a = 0; a < 3; ++a) push.room0[a] = static_cast<float>(interior_.origin[a]);
  push.room0[3] = static_cast<float>(interior_.floorY);
  push.room1[0] = static_cast<float>(interior_.roofY);
  push.room1[1] = static_cast<float>(frame_.ambient);
  push.room1[2] = static_cast<float>(frame_.sun);
  push.room1[3] = static_cast<float>(frame_.skyFloor);
  push.glass[2] = frame_.boxLight ? 0 : 1;  // the lights not walked (Tier B): each sampled cell takes them itself
  const VkDescriptorSet walkSets[2] = {bound(walkSet_), bound(smokeSet_)};
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  // Last frame's reads (the fragments) are done, and this frame's walks are in.
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, walkLayout_, 0, 2, walkSets, 0, nullptr);
  vkCmdPushConstants(cmd, walkLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, roomPipeline_);
  const uint32_t samples = (cellCount_ + 6) / 7;
  vkCmdDispatch(cmd, (samples + kWalkGroup - 1) / kWalkGroup, 1, 1);
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                       nullptr, 0, nullptr);
  push.room0[0] = static_cast<float>(interior_.dt);
  vkCmdPushConstants(cmd, walkLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, roomEasePipeline_);
  vkCmdDispatch(cmd, 1, 1, 1);
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &mb, 0,
                       nullptr, 0, nullptr);
  roomPrimed_ = true;
}

// Tier B's room meter: a thread a block of the room's air (an inside column
// of the lift mask, a level from the floor to under the roof), then the ease.
void TerrainPass::recordFieldRoom(VkCommandBuffer cmd) {
  const int levels = std::clamp(interior_.roofY - interior_.floorY, 0, kRoomLevels);
  Push push{};
  for (int a = 0; a < 3; ++a) push.rows[0][a] = static_cast<float>(interior_.origin[a]);
  push.rows[0][3] = static_cast<float>(interior_.floorY);
  push.rows[1][0] = static_cast<float>(interior_.floorY + levels);
  push.rows[1][1] = static_cast<float>(frame_.ambient);
  push.rows[1][2] = static_cast<float>(frame_.sun);
  push.rows[1][3] = static_cast<float>(frame_.skyFloor);
  push.rows[2][0] = static_cast<float>(roomFrame_++ & 0xFFFFFu);  // the samples' jitter
  push.rows[2][1] = static_cast<float>(interior_.dt);
  push.sun[0] = static_cast<float>(frame_.sunDir.x);
  push.sun[1] = static_cast<float>(frame_.sunDir.y);
  push.sun[2] = static_cast<float>(frame_.sunDir.z);
  push.sun[3] = static_cast<float>(frame_.sun);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  // Last frame's reads (the fragments) done, and this frame's lift mask and field in.
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  const VkDescriptorSet sets[2] = {bound(drawSet_), bound(smokeSet_)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, leafLightLayout_, 0, 2, sets, 0, nullptr);
  vkCmdPushConstants(cmd, leafLightLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  if (levels > 0) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fieldRoomPipeline_);
    vkCmdDispatch(cmd, 64 * 64 / 64 / 8, static_cast<uint32_t>(levels), 1);  // a thread a run of 8 columns (fieldroom.slang kRoomShare)
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fieldRoomEasePipeline_);
  vkCmdDispatch(cmd, 1, 1, 1);
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &mb, 0,
                       nullptr, 0, nullptr);
  roomPrimed_ = true;
}

std::string TerrainPass::boxLightStats() const {
  if (!light_) return "box light: not built (no world)";
  if (lightStub_) return "box light: off in Tier B (the field lights it; the room meter is fieldroom.slang's)";
  const auto& d = region_.dims;
  const int side = region_.n + 2;
  const double mb = static_cast<double>(atlasBricks_[0] * atlasBricks_[1] * atlasBricks_[2]) * side * side * side * 4 /
                    1048576;
  return std::format(
      "box light: {} cells a block, {} x {} x {} cells, {} surface cells in {} bricks ({:.1f} MB), built in {:.0f} ms, "
      "the sun walked {} times; {} card passes over {} cells, {} leaf faces lit{}{}{}",
      region_.n, d[0], d[1], d[2], cellCount_, brickCount_, mb * (1 + glassy_ + lampFull_), buildMs_, sunWalks_,
      cardPasses_, cardCells_, leafFacesLit_,
      glassy_ ? ", glass tints the sun" : "",
      lampCount_ ? std::format(", {} light{}", lampCount_, lampCount_ == 1 ? "" : "s") : "",
      region_.clipped ? std::format("; the world is wider: a window of blocks x {}..{}, z {}..{}, moved {} times{}",
                                    region_.lo[0], region_.lo[0] + region_.size[0] - 1, region_.lo[2],
                                    region_.lo[2] + region_.size[2] - 1, windowMoves_,
                                    windowMoves_ ? std::format(" (the last built in {:.0f} ms, off the main thread)", moveMs_)
                                                 : std::string{})
                      : std::string{});
}

void TerrainPass::record(VkCommandBuffer cmd, VkExtent2D extent) {
  HITCH_SCOPE("terrain: record");
  ++recordCount_;
  syncSets();  // the sets written since, into this frame's copies
  if (cacheWanted_) beginSteps(cmd);
  {
    GPU_ZONE("sun map");
    recordSunMap(cmd);
  }
  {
    GPU_ZONE("art uploads");
    albedo_.recordUpload(cmd);
  sheets_.recordUpload(cmd);
  sheetDist_.recordUpload(cmd);
  skins_.recordUpload(cmd);
  modelAtlas_.recordUpload(cmd);
  pbrMaps_.recordUpload(cmd);
  modelPbr_.recordUpload(cmd);
  }
  if (walkEveryFrame_ == 2) walkSky_ = true;
  if (walkEveryFrame_) walkSun_ = true;
  // Light that changes only as the smoke grows changes at game time: a frame
  // relights its share of a tick's worth (half of it each frame at 120 fps).
  sliceShare_ = (smokeNow_ - slicedAt_) / kTickSeconds;
  slicedAt_ = smokeNow_;
  const uint64_t listed = smokeListRevision_;
  {
    GPU_ZONE("smoke and lift uploads");
    recordSmokeUploads(cmd);  // the walks march the smoke
    recordLiftUpload(cmd);
  }
  const bool newList = listed != smokeListRevision_;
  bool relight = newList || (smoke_ && smoke_->growing(smokeNow_)), fullLight = newList;
  // With the box light off (Tier B) only the room meter reads the walks.
  // Out of a room what's due is rolled over frames (the sky and the sun, a
  // slice a frame), and a moved window's carry recorded, so they're current
  // when Bob goes in: walked whole as he went in, they held that frame up.
  bool walksRead = frame_.boxLight || interior_.active || !lightReady_;
  if (!walksRead && light_ && cellCount_) {
    if (walkSky_ || walkSun_ || composeFull_) {
      rolling_ = rollSky_ = true;
      rollCursor_ = 0;
      walkedSun_ = frame_.sunDir;
      walkSky_ = walkSun_ = composeFull_ = false;
    }
    walksRead = rolling_ || (carry_ && !carry_->recorded);
  }
  if (lightStub_ && light_ && stubCleared_ != light_) {
    // Tier B's stand-in: never walked, so its images are cleared into GENERAL here.
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageMemoryBarrier b[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}, {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
    for (int i = 0; i < 2; ++i) {
      b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
      b[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b[i].image = i ? tint_ : light_;
      b[i].subresourceRange = range;
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         2, b);
    const VkClearColorValue zero{};
    vkCmdClearColorImage(cmd, light_, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    vkCmdClearColorImage(cmd, tint_, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    for (auto& x : b) {
      x.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      x.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      x.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 2, b);
    stubCleared_ = light_;
  }
  if (!lightStub_ && light_ && skyPipeline_ && sunPipeline_ && composePipeline_ && walksRead &&
      (walkSky_ || walkSun_ || composeSun_ || !lightReady_ || rolling_)) {
    fullLight = fullLight || walkSun_ || walkSky_ || composeFull_ || !lightReady_;
    GPU_ZONE("walks");
    recordWalks(cmd);
    relight = true;
  }
  const bool walked = relight;
  // The lights first: the cubes' light reads their list.
  bool lampsChanged = false;
  {
    GPU_ZONE("lamps");
    lampsChanged = recordLamps(cmd);
  }
  if (lampsChanged) relight = fullLight = true;
  // Tier B's lights' list, before the leaves' and the smoke's light read it.
  {
    GPU_ZONE("field lamps");
    recordFieldLamps(cmd);
  }
  // The leaves' light, when what it reads changed: all of it when the
  // lights did, else (the sun rolling round) a slice a frame.
  const uint32_t leafSkip = skip_ & 4u;
  // Tier B's: through the field, when it changes or the sun turns (a slice a frame).
  // The sun turning relights their sun alone (their sky doesn't move with
  // it), unless a whole relight is under way.
  if (fieldSun_) {
    const bool turned = frame_.sunDir.x * leafLitSun_.x + frame_.sunDir.y * leafLitSun_.y + frame_.sunDir.z * leafLitSun_.z < std::cos(0.001);
    if (fieldChanges_ != leafLitField_) {
      leafSunOnly_ = false;
      leafLightLeft_ = leafCount_;
    } else if (turned) {
      leafSunOnly_ = leafSunOnly_ || !leafLightLeft_;
      leafLightLeft_ = leafCount_;
    }
    if (fieldChanges_ != leafLitField_ || turned) leafLitField_ = fieldChanges_, leafLitSun_ = frame_.sunDir;
  }
  // Tier B's leaves read neither the box light nor its lights: only the skip mask relights them here.
  const bool leafBox = !fieldSun_ && (walked || lampsChanged || frame_.boxLight != leafLitWithBox_);
  if (leafBox || leafSkip != leafLitSkip_) {
    leafSunOnly_ = false;
    if ((!fieldSun_ && (lampsChanged || frame_.boxLight != leafLitWithBox_)) || leafSkip != leafLitSkip_) leafLightFull_ = true;
    leafLightLeft_ = leafCount_;
    leafLitWithBox_ = frame_.boxLight;
    leafLitSkip_ = leafSkip;
  }
  {
    GPU_ZONE("leaf light");
    recordLeafLight(cmd);
  }
  // Tier B's lights on the leaves, all of them whenever the list changes.
  if (fieldSun_ && leafLampsLit_ != fieldLampUploads_ && leafCount_) {
    GPU_ZONE("leaf lamps");
    leafLampsLit_ = fieldLampUploads_;
    dispatchLeafLight(cmd, 0, leafCount_, 2.0f);
  }
  if (fieldSun_) {
    GPU_ZONE("smoke light");
    recordSmokeField(cmd, newList);
  } else if (relight) {
    GPU_ZONE("smoke light");
    // The cubes' light changes only with the walks, the list, the lights, or a cloud rolling out.
    recordSmokeLight(cmd, fullLight);
  }
  {
    GPU_ZONE("room");
    recordRoom(cmd);
  }
  // The wind and the player, for the leaves and the smoke (windcommon.slang's head).
  {
    GPU_ZONE("leaf order");
    const double wl = std::hypot(frame_.wind.x, frame_.wind.z);
    const float fx = frame_.focus ? static_cast<float>(frame_.focus->x) : 0.0f;
    const float fy = frame_.focus ? static_cast<float>(frame_.focus->y) : 0.0f;
    const float fz = frame_.focus ? static_cast<float>(frame_.focus->z) : 0.0f;
    const float head[12] = {static_cast<float>(wl > 0 ? frame_.wind.x / wl : 1), static_cast<float>(frame_.windStrength),
                            static_cast<float>(wl > 0 ? frame_.wind.z / wl : 0), 0,
                            fx, fy, fz, frame_.focus ? 1.0f : 0.0f,
                            static_cast<float>(frame_.forward.x), static_cast<float>(frame_.forward.y),
                            static_cast<float>(frame_.forward.z), 0};
    static_assert(sizeof head == 12 * sizeof(float));  // [3] (the count) stays as written
    // The cubes nearest the camera first, when the view has turned.
    std::vector<uint32_t> sorted;
    const Vec3& f = frame_.forward;
    if (leafCount_ && f.x * leafSortedFor_.x + f.y * leafSortedFor_.y + f.z * leafSortedFor_.z < 0.995) {
      leafSortedFor_ = f;
      std::vector<std::pair<float, uint32_t>> order(leafCount_);
      for (uint32_t i = 0; i < leafCount_; ++i) {
        const float* c = &leafCubes_[8 * i];
        order[i] = {static_cast<float>(c[0] * f.x + c[1] * f.y + c[2] * f.z), i};
      }
      std::sort(order.begin(), order.end());
      sorted.reserve(leafCount_);
      for (const auto& [d, i] : order) sorted.push_back(i);
    }
    VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = leafBuffer_;
    b.size = VK_WHOLE_SIZE;
    b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
    vkCmdUpdateBuffer(cmd, leafBuffer_, 0, sizeof head, head);
    constexpr VkDeviceSize kHeadBytes = 20 * 4 * sizeof(float);  // windcommon.slang kLeafHead
    const size_t bytes = sorted.size() * sizeof(uint32_t), orderAt = kHeadBytes + leafCubes_.size() * sizeof(float);
    for (size_t at = 0; at < bytes; at += 65536) {
      vkCmdUpdateBuffer(cmd, leafBuffer_, orderAt + at, std::min<size_t>(65536, bytes - at),
                        reinterpret_cast<const uint8_t*>(sorted.data()) + at);
    }
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 1, &b,
                         0, nullptr);
  }
  recordRigFaces(cmd);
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
    // The rigs' boxes (shaders/rigshadow.slang): [0].z rigs from float4 [0].w,
    // two float4 each (sphere; first box's float4, boxes), then the boxes.
    if (albedoRigs_ != rigGeneration_ || rigAlbedo_.size() != rigSkins_.size()) {
      rigAlbedo_.clear();
      for (const Rig* r : rigSkins_) rigAlbedo_.push_back(r ? rigCubeAlbedo(*r) : std::vector<float>{});
      albedoRigs_ = rigGeneration_;
    }
    {
      std::vector<float> boxes;
      std::vector<std::array<float, 8>> rigs;
      for (size_t ri = 0; ri < frame_.rigs.size(); ++ri) {
        const RigDraw& d = frame_.rigs[ri];
        const auto it = std::find(rigSkins_.begin(), rigSkins_.end(), d.rig);
        if (!d.rig || it == rigSkins_.end() || rigs.size() >= kMaxShadowRigs) continue;
        const size_t had = boxes.size() / kRigBoxFloats;
        Vec3 centre;
        double radius = 0;
        const size_t n = appendRigBoxes(*d.rig, d.pose, d.place, rigAlbedo_[it - rigSkins_.begin()],
                                        ri < rigCubeFaces_.size() ? rigCubeFaces_[ri] : std::vector<RigCubeFaces>{},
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
    // The cards' sun shadows into the light cells (boxlight.slang cardMain):
    // when they moved, or the walks laid the sun over them again.
    // After a rolled slice of the sun's walks, the cards over just those cells.
    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    // Moved: the cards, or the rigs' boxes by a centimetre or so (a breath
    // shouldn't redo the cells every frame).
    std::vector<float> moved = cards;
    for (size_t i = 4 * (1 + 2 * count); i < moved.size(); ++i) moved[i] = std::round(moved[i] * 64.0f) / 64.0f;
    if (cardsDirty_ || moved != lastCards_) cardsMovedAt_ = now;
    // Every cell while they move and for the fade after (the shadows easing).
    const bool cardsAll = cardsDirty_ || moved != lastCards_ || now - cardsMovedAt_ <= kCardFade + 0.05;
    // Only the cells the shadows can reach: each card swept away from the sun
    // to the floor (boxlight.h cardShadowBox), however long the shadow, with
    // the last pass's box so a shadow moved off its cells clears. Global light
    // cells, so a moved window keeps it.
    using CellBox = std::array<std::array<int, 3>, 2>;
    std::optional<CellBox> shadows;
    const auto grow = [](std::optional<CellBox>& box, const std::array<int, 3>& lo, const std::array<int, 3>& hi) {
      if (!box) {
        box = CellBox{lo, hi};
        return;
      }
      for (int a = 0; a < 3; ++a) (*box)[0][a] = std::min((*box)[0][a], lo[a]), (*box)[1][a] = std::max((*box)[1][a], hi[a]);
    };
    if (light_) {
      // Every sprite, a rig's hidden one too: its frame is as tall and wide as the rig.
      for (size_t i = 0; i < std::min<size_t>(frame_.sprites.size(), kMaxSpriteCards); ++i) {
        std::array<int, 3> lo{}, hi{};
        if (!cardShadowBox(region_, frame_.sprites[i].feet, spriteFeetRow_, kCardFramePixels, frame_.sunDir, lo, hi)) continue;
        for (int a = 0; a < 3; ++a) lo[a] += region_.box0[a], hi[a] += region_.box0[a];
        grow(shadows, lo, hi);
      }
    }
    std::optional<CellBox> box = shadows;
    if (cardBox_) grow(box, (*cardBox_)[0], (*cardBox_)[1]);
    if (cardPipeline_ && light_ && lightReady_ && cellCount_ && (cardsAll || rollCount_)) {
      // The box's z rows are one run of the cells (they ascend by z): that run,
      // or its share of a rolled slice; the shader skips the rest of the box's outside.
      std::array<int, 3> lo{}, hi{};
      uint32_t from = 0, n = 0;
      if (box) {
        bool any = true;
        for (int a = 0; a < 3; ++a) {
          lo[a] = std::max(0, (*box)[0][a] - region_.box0[a]);
          hi[a] = std::min(region_.dims[a] - 1, (*box)[1][a] - region_.box0[a]);
          any = any && lo[a] <= hi[a];
        }
        if (any && zStarts_.size() == static_cast<size_t>(region_.dims[2]) + 1) {
          from = zStarts_[lo[2]];
          uint32_t to = zStarts_[hi[2] + 1];
          if (!cardsAll) from = std::max(from, rollFrom_), to = std::min(to, rollFrom_ + rollCount_);
          n = to > from ? to - from : 0;
        }
      }
      // The cells left shaded: this pass's box when it went over all of the
      // last one's, else (a rolled slice) both.
      cardBox_ = cardsAll ? shadows : box;
      lastCards_ = moved;
      cardsDirty_ = false;
      if (n) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        WalkPush push = walkPushFor(region_, top_, cellCount_, frame_.sunDir, atlasBricks_, glassy_, walkTints_, smokeCount_);
        ++cardPasses_;
        cardCells_ += n;
        push.glass[2] = static_cast<int32_t>(from);
        push.glass[3] = static_cast<int32_t>(n);
        for (int a = 0; a < 3; ++a) {
          push.room0[1 + a] = static_cast<float>(lo[a]);
          push.room1[a] = static_cast<float>(hi[a]);
      }
      // The fade's share this frame (cardMain; room0 isn't read there otherwise). A
      // rolled slice (the sun's walks laid again) shades at once.
      push.room0[0] = cardsAll ? static_cast<float>(std::clamp(now - cardPassAt_, 0.0, kCardFade / 2) / kCardFade) : 1.0f;
      cardPassAt_ = now;
      const VkDescriptorSet walkSets[2] = {bound(walkSet_), bound(smokeSet_)};
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, walkLayout_, 0, 2, walkSets, 0, nullptr);
      vkCmdPushConstants(cmd, walkLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cardPipeline_);
      vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
      }
    }
  }
  VkClearValue clears[2]{};
  clears[0].color = {{static_cast<float>(frame_.sky.horizon.x), static_cast<float>(frame_.sky.horizon.y),
                      static_cast<float>(frame_.sky.horizon.z), 1.0f}};
  clears[1].depthStencil = {0.0f, 0};  // reversed Z: far is 0
  const bool drawing = pipeline_ && anyVertices() && lightReady_;
  // The texel cache, when it's on and built for this picture.
  const bool cached = drawing && cacheWanted_ && builtCache_ && keyPipeline_ && shadePipeline_ && shadeCutPipeline_ && insertPipeline_ &&
                      readPipeline_ && keyFramebuffer_ && shadeFramebuffer_ && table_ && pixelSlots_ &&
                      cacheExtent_.width == extent.width && cacheExtent_.height == extent.height;
  Push push{};
  // The picture's width, and over it (from bit 13) the frame's tag the insert claims slots with
  // (texeltable.slang texelClaim; recordCache counts the frame on, hence the + 1).
  // Bit 22: this frame's glass texels are claimed, their sun and lights worked out once
  // (terrain.slang fsShadeGlass), while the picture fits the claims' 2^23 (a glass pixel claims by its
  // own index, texeltable.slang insertBlock: offsetting it by 2 x slots lost the glass past ~2 M pixels).
  glassClaimed_ = cached && (skip_ & 32768u) == 0 && blendCount_ && blendVertices_ && glassKeyPipeline_ &&
                  glassShadePipeline_ && glassKeyFramebuffer_ && uint64_t{extent.width} * extent.height < (uint64_t{1} << 23);
  // Bit 23: the table has a slot a pixel (terrain.slang kKeyPixels: blocks only past a texel a pixel).
  push.misc[1] = static_cast<float>(extent.width + (((cacheFrame_ + 1) & kClaimTagMask) << 13) + (glassClaimed_ ? 1u << 22 : 0u) +
                                    (uint64_t{slots_} >= uint64_t{extent.width} * extent.height ? 1u << 23 : 0u));
  push.misc[2] = static_cast<float>(4 * slots_);  // where the texel table's data start
  // GI's gain for a texel the cache has no slot for (it reads the bounce itself), 0 with no GI this frame.
  push.misc[3] = giRan_ ? static_cast<float>(frame_.giStrength) : 0.0f;
  constexpr VkShaderStageFlags kPushStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
  auto pushFrame = [&] {
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) push.rows[r][c] = frame_.viewProjection.m[r][c];
    }
    push.sun[0] = static_cast<float>(frame_.sunDir.x);
    push.sun[1] = static_cast<float>(frame_.sunDir.y);
    push.sun[2] = static_cast<float>(frame_.sunDir.z);
    push.sun[3] = static_cast<float>(frame_.sun);
    push.light[0] = static_cast<float>(frame_.ambient);
    push.light[1] = static_cast<float>(frame_.skyFloor);
    // bits: box light, voxel AO, PBR (pbr.slang; 8 / 16 / 24 its debug views), glass_view's glassMain views (bits 5-7)
    push.light[2] = (frame_.boxLight ? 1.0f : 0.0f) + (frame_.voxelAO ? 2.0f : 0.0f) + (frame_.pbr ? 4.0f : 0.0f) +
                    static_cast<float>(8 * (frame_.pbrView <= 3 ? std::max(frame_.pbrView, 0) : 0)) +  // the mirror view: the texel cache's only
                    static_cast<float>(32 * (frame_.glassView >= 1 && frame_.glassView <= 4 ? frame_.glassView : 0));
    push.light[3] = static_cast<float>(interior_.dark);
    push.debug[0] = static_cast<float>(skip_);
    push.misc[0] = static_cast<float>(smokeNow_);
    for (int a = 0; a < 3; ++a) push.debug[1 + a] = static_cast<float>(interior_.origin[a]);
  };
  pushFrame();
  {
    GPU_ZONE("sky uploads");
    recordSkyUploads(cmd);  // outside the render pass
  }
  recordMirrors(cmd, cached);  // after the lights' list (it names lights in it); none packed when the cache doesn't run (nothing writes their texels)
  glassTraced_ = false;  // recordCache sets it
  // The rigs' light before the cache (its marches' latency beside the key and shade passes), waited for
  // only before the main pass draws them (finishRigLight); the mirror texels it reads are last frame's.
  if (drawing) recordRigLight(cmd, &push, sizeof(push));
  if (cached) recordCache(cmd, extent, &push, sizeof(push), kPushStages);
  if (drawing) finishRigLight(cmd);
  VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  rb.renderPass = cached ? loadRenderPass_ : renderPass_;
  rb.framebuffer = framebuffer_;
  rb.renderArea = {{0, 0}, extent};
  rb.clearValueCount = 2;
  rb.pClearValues = clears;
  GPU_ZONE("draw");
  vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
  if (drawing) {
    const VkViewport viewport{0, 0, static_cast<float>(extent.width), static_cast<float>(extent.height), 0, 1};
    const VkRect2D scissor{{0, 0}, extent};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkDescriptorSet drawSets[2] = {bound(drawSet_), bound(smokeSet_)};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 2, drawSets, 0, nullptr);
    const VkDeviceSize offset = 0;
    const VkBuffer bound0 = anyVertices();
    vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &offset);
    if (cached) {
      GPU_ZONE("draw: texel read");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, readPipeline_);
      const VkDescriptorSet drawSet = bound(drawSet_);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &drawSet, 0, nullptr);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 3, 1, 0, 0);
    }
    // 1. The terrain, unless the visible-texel table filled its pixels.
    if (indexCount_ && !cached) {
      if (opaquePipeline_) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaquePipeline_);
        vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(push), &push);
        for (const auto& [key, g] : meshGroups_) {
          if (!g.opaqueCount) continue;
          vkCmdBindVertexBuffers(cmd, 0, 1, &g.vertices, &offset);
          vkCmdBindIndexBuffer(cmd, g.indices, 0, VK_INDEX_TYPE_UINT32);
          vkCmdDrawIndexed(cmd, g.opaqueCount, 1, 0, 0, 0);
        }
      }
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(push), &push);
      for (const auto& [key, g] : meshGroups_) {
        const uint32_t from = opaquePipeline_ ? g.opaqueCount : 0;
        if (g.indexCount <= from) continue;
        vkCmdBindVertexBuffers(cmd, 0, 1, &g.vertices, &offset);
        vkCmdBindIndexBuffer(cmd, g.indices, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, g.indexCount - from, 1, from, 0, 0);
      }
      vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &offset);
    }
    // ... and the faces lifted blocks hid.
    if (revealedCount_) {
      GPU_ZONE("draw: revealed");
      // Their own pipeline (the cut faces'): after the read, the bound one is a fullscreen triangle's.
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(push), &push);
      vkCmdBindVertexBuffers(cmd, 0, 1, &revealedVertices_, &offset);
      vkCmdBindIndexBuffer(cmd, revealedIndices_, 0, VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexed(cmd, revealedCount_, 1, 0, 0, 0);
      vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &offset);
    }
    // ... and the placed models.
    if (modelPipeline_ && modelSolidCount_ && !cached) {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, modelPipeline_);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 6 * modelSolidCount_, 1, 0, 0);
    }
    // ... and the trees' leaves.
    if (leafPipeline_ && leafCount_) {
      GPU_ZONE("draw: leaves");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, leafPipeline_);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 6, leafCount_, 0, 0);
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
        sp.card[0] = static_cast<float>(s.feet.x);
        sp.card[1] = static_cast<float>(s.feet.y);
        sp.card[2] = static_cast<float>(s.feet.z);
        sp.card[3] = static_cast<float>(frame_.heading);
        sp.frame[0] = static_cast<float>(s.layer);
        sp.frame[1] = static_cast<float>(s.column);
        sp.frame[2] = static_cast<float>(s.row);
        sp.frame[3] = static_cast<float>(spriteFeetRow_);
        vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(sp), &sp);
        vkCmdDraw(cmd, 6, 1, 0, 0);
      }
    }
    // ... and the rigs (render/rigs.h): every posed face at once.
    if (rigPipeline_ && rigFaceCount_) {
      GPU_ZONE("draw: rigs");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rigPipeline_);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 6 * rigFaceCount_, 1, 0, 0);
    }
    // ... and the sky, where nothing opaque is (the translucent go over it).
    {
      GPU_ZONE("draw: sky");
      recordSkyDraw(cmd);
    }
    // The translucent faces, farthest first, writing depth when traced (glassTraced_: drawn opaque,
    // before what's blended over them), else after the hover border (5).
    const auto drawTranslucent = [&](VkPipeline pipeline) {
      GPU_ZONE("draw: translucent");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(push), &push);
      vkCmdBindVertexBuffers(cmd, 0, 1, &blendVertices_, &offset);
      vkCmdBindIndexBuffer(cmd, blendBuffer_, 0, VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexed(cmd, blendCount_, 1, 0, 0, 0);
      vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &offset);
    };
    const bool translucent = blendPipeline_ && blendCount_ && blendVertices_;
    if (translucent && glassTraced_) drawTranslucent(glassDrawPipeline_);
    // 3. The smoke's cubes.
    if (smokePipeline_ && smokeCount_) {
      GPU_ZONE("draw: smoke");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, smokePipeline_);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 36, smokeCount_, 0, 0);
    }
    // 4. The hover border, and a clicked walk's destination's.
    for (const auto* marker : {&frame_.marker, &frame_.goal}) {
      if (!markerPipeline_ || !*marker) continue;
      const TileMarker& m = **marker;
      MarkerPush mp{};
      std::memcpy(mp.rows, push.rows, sizeof mp.rows);
      mp.colour[0] = static_cast<float>(m.colour.x);
      mp.colour[1] = static_cast<float>(m.colour.y);
      mp.colour[2] = static_cast<float>(m.colour.z);
      mp.colour[3] = static_cast<float>(m.alpha);
      mp.centre[0] = static_cast<float>(m.centre.x);
      mp.centre[2] = static_cast<float>(m.centre.z);
      mp.centre[3] = static_cast<float>(m.half);
      for (int i = 0; i < 8; ++i) mp.heights[i] = static_cast<float>(m.heights[i]);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, markerPipeline_);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(mp), &mp);
      vkCmdDraw(cmd, 48, 1, 0, 0);
    }
    // ... and its path, a draw a piece (writing depth, tested strictly, so
    // where pieces overlap at a bend it isn't blended twice).
    if (pathPipeline_ && frame_.pathLine.size() >= 2) {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pathPipeline_);
      const Vec3& c = frame_.pathColour;
      for (size_t i = 0; i + 1 < frame_.pathLine.size(); ++i) {
        const Vec3& a = frame_.pathLine[i];
        const Vec3& b = frame_.pathLine[i + 1];
        float pp[28] = {};
        std::memcpy(pp, push.rows, sizeof(float) * 16);
        const float values[12] = {static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z),
                                  static_cast<float>(frame_.pathAlpha), static_cast<float>(a.x), static_cast<float>(a.y),
                                  static_cast<float>(a.z), static_cast<float>(frame_.pathWidth), static_cast<float>(b.x),
                                  static_cast<float>(b.y), static_cast<float>(b.z), 0.0f};
        std::memcpy(pp + 16, values, sizeof values);
        vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof pp, pp);
        vkCmdDraw(cmd, 6, 1, 0, 0);
      }
    }
    // 5. The translucent faces, farthest first (unless drawn opaque before the smoke).
    if (translucent && !glassTraced_) drawTranslucent(blendPipeline_);
    // ... and the models' translucent faces, farthest first (after the solid quads in their buffer).
    if (modelBlendPipeline_ && modelQuadCount_ > modelSolidCount_) {
      GPU_ZONE("draw: model translucent");
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, modelBlendPipeline_);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof(push), &push);
      vkCmdDraw(cmd, 6 * (modelQuadCount_ - modelSolidCount_), 1, 6 * modelSolidCount_, 0);
    }
    // 6. The outline round what's in reach to use, over everything (a lit
    // torch's flames too), a draw a box: only its rim (shaders/outline.slang).
    if (outlinePipeline_ && frame_.outline) {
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
        const float eye[4] = {static_cast<float>(o.eye.x), static_cast<float>(o.eye.y), static_cast<float>(o.eye.z), 0.0f};
        std::memcpy(op + 16, values, sizeof values);
        std::memcpy(op + 28, eye, sizeof eye);
        vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof op, op);
        vkCmdDraw(cmd, 36, 1, 0, 0);
      }
    }
  }
  vkCmdEndRenderPass(cmd);
  if (cacheWanted_) endSteps(cmd);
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
  // Freed once no frame in flight reads them.
  for (auto& [key, g] : meshGroups_) {
    retireBuffer(g.vertices, g.vertexMemory);
    retireBuffer(g.indices, g.indexMemory);
  }
  meshGroups_.clear();
  chunkMeshes_.clear();
  chunkMirrors_.clear();
  mirrorRects_.clear();
  meshWhole_ = false;
  retireBuffer(blendVertices_, blendVertexMemory_);
  retireBuffer(blendBuffer_, blendMemory_);
  blendVertices_ = blendBuffer_ = VK_NULL_HANDLE;
  blendVertexMemory_ = blendMemory_ = VK_NULL_HANDLE;
  indexCount_ = blendCount_ = 0;
  blendIndices_.clear();
  blendFaces_.clear();
  blendFaceCounts_.clear();
}

VkBuffer TerrainPass::anyVertices() const {
  for (const auto& [key, g] : meshGroups_) {
    if (g.vertices) return g.vertices;
  }
  return blendVertices_;
}

// The blocks changed: the chunks the changes reach (a tile round each, for
// the faces they bury and the AO they shade) meshed again and their groups
// remade; everything when the change log doesn't reach back (a load).
void TerrainPass::remesh() {
  HITCH_SCOPE("terrain: mesh");
  std::vector<std::array<int, 3>> changed;
  const bool partial = world_ && meshWhole_ && world_ == meshedWorld_ &&
                       world_->blocks().changesSince(meshedRevision_, changed);
  meshedWorld_ = world_;
  meshedRevision_ = world_ ? world_->blocks().revision() : 0;
  const int size = world_ ? world_->blocks().shape().size : 12;
  const auto floorDiv = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  std::set<std::pair<int, int>> chunks, groups;
  if (partial) {
    for (const auto& c : changed) {
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dz = -1; dz <= 1; ++dz) chunks.insert({floorDiv(c[0] + dx, size), floorDiv(c[2] + dz, size)});
      }
    }
  } else {
    for (const auto& [key, g] : meshGroups_) groups.insert(key);  // the old ones go
    chunkMeshes_.clear();
    if (world_) {
      world_->blocks().forEachChunk(
          [&](int cx, int cz, std::span<const uint16_t>, std::span<const Block>) { chunks.insert({cx, cz}); });
    }
  }
  for (const auto& c : chunks) {
    TerrainMesh m;
    if (world_) meshChunk(*world_, c.first, c.second, m, art_);
    if (m.vertices.empty()) {
      chunkMeshes_.erase(c);
    } else {
      chunkMeshes_[c] = std::move(m);
    }
    groups.insert({floorDiv(c.first, kMeshGroup), floorDiv(c.second, kMeshGroup)});
  }
  meshWhole_ = world_ != nullptr;
  refreshMirrors(partial ? &chunks : nullptr);
  for (const auto& g : groups) buildGroup(g);
  indexCount_ = 0;
  meshLo_ = {1e30, 1e30, 1e30}, meshHi_ = {-1e30, -1e30, -1e30};
  for (const auto& [key, g] : meshGroups_) {
    indexCount_ += g.indexCount;
    meshLo_ = {std::min(meshLo_.x, g.lo.x), std::min(meshLo_.y, g.lo.y), std::min(meshLo_.z, g.lo.z)};
    meshHi_ = {std::max(meshHi_.x, g.hi.x), std::max(meshHi_.y, g.hi.y), std::max(meshHi_.z, g.hi.z)};
  }
  if (meshGroups_.empty()) meshLo_ = meshHi_ = {0, 0, 0};
  buildBlendMesh();
  if (!partial) log::info("terrain: {} triangles ({} translucent) in {} groups", (indexCount_ + blendCount_) / 3, blendCount_ / 3, meshGroups_.size());
}

void TerrainPass::buildGroup(const std::pair<int, int>& key) {
  if (const auto it = meshGroups_.find(key); it != meshGroups_.end()) {
    retireBuffer(it->second.vertices, it->second.vertexMemory);
    retireBuffer(it->second.indices, it->second.indexMemory);
    meshGroups_.erase(it);
  }
  std::vector<TerrainVertex> vertices;
  std::vector<uint32_t> indices, cut;
  std::vector<std::pair<const TerrainMesh*, uint32_t>> glassCut;  // a chunk's mesh and its vertices' base
  for (int cx = key.first * kMeshGroup; cx < (key.first + 1) * kMeshGroup; ++cx) {
    for (int cz = key.second * kMeshGroup; cz < (key.second + 1) * kMeshGroup; ++cz) {
      const auto it = chunkMeshes_.find({cx, cz});
      if (it == chunkMeshes_.end() ||
          (it->second.indices.empty() && it->second.cutIndices.empty() && it->second.glassCutIndices.empty())) {
        continue;
      }
      const TerrainMesh& m = it->second;
      const auto base = static_cast<uint32_t>(vertices.size());
      vertices.insert(vertices.end(), m.vertices.begin(), m.vertices.end());
      for (uint32_t i : m.indices) indices.push_back(base + i);
      for (uint32_t i : m.cutIndices) cut.push_back(base + i);
      if (!m.glassCutIndices.empty()) glassCut.emplace_back(&m, base);
    }
  }
  // The glass's solid texels after the cut-outs: drawn with them, not into the sun map.
  const auto sunMapCut = cut.size();
  for (const auto& [m, base] : glassCut) {
    for (uint32_t i : m->glassCutIndices) cut.push_back(base + i);
  }
  if (indices.empty() && cut.empty()) return;
  MeshGroup g;
  g.opaqueCount = static_cast<uint32_t>(indices.size());
  g.sunMapCount = g.opaqueCount + static_cast<uint32_t>(sunMapCut);
  indices.insert(indices.end(), cut.begin(), cut.end());
  g.indexCount = static_cast<uint32_t>(indices.size());
  if (!makeBuffer(gpu_->allocator, indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices.data(),
                  &g.indices, &g.indexMemory) ||
      !makeBuffer(gpu_->allocator, vertices.size() * sizeof(TerrainVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                  vertices.data(), &g.vertices, &g.vertexMemory)) {
    log::error("terrain: can't allocate a mesh group ({} vertices)", vertices.size());
    retireBuffer(g.indices, g.indexMemory);
    return;
  }
  g.lo = {1e30, 1e30, 1e30}, g.hi = {-1e30, -1e30, -1e30};
  for (const TerrainVertex& v : vertices) {
    g.lo = {std::min<double>(g.lo.x, v.pos[0]), std::min<double>(g.lo.y, v.pos[1]), std::min<double>(g.lo.z, v.pos[2])};
    g.hi = {std::max<double>(g.hi.x, v.pos[0]), std::max<double>(g.hi.y, v.pos[1]), std::max<double>(g.hi.z, v.pos[2])};
  }
  meshGroups_[key] = g;
}

// Every chunk's translucent faces in one buffer, so they sort together.
void TerrainPass::buildBlendMesh() {
  retireBuffer(blendVertices_, blendVertexMemory_);
  blendVertices_ = VK_NULL_HANDLE;
  blendVertexMemory_ = VK_NULL_HANDLE;
  blendIndices_.clear();
  blendFaces_.clear();
  blendFaceCounts_.clear();
  std::vector<TerrainVertex> vertices;
  std::unordered_map<uint32_t, uint32_t> remap;
  for (const auto& [key, m] : chunkMeshes_) {
    if (m.blendIndices.empty()) continue;
    remap.clear();
    for (const auto& f : m.blendFaces) {
      const auto first = static_cast<uint32_t>(blendIndices_.size());
      for (uint32_t k = f.first; k < f.first + f.count; ++k) {
        const uint32_t i = m.blendIndices[k];
        auto [it, fresh] = remap.try_emplace(i, static_cast<uint32_t>(vertices.size()));
        if (fresh) vertices.push_back(m.vertices[i]);
        blendIndices_.push_back(it->second);
      }
      std::array<float, 4> c{f.centre[0], f.centre[1], f.centre[2], 0};
      std::memcpy(&c[3], &first, sizeof first);
      blendFaces_.push_back(c);
      blendFaceCounts_.push_back(f.count);
    }
  }
  if (!vertices.empty() && !makeBuffer(gpu_->allocator, vertices.size() * sizeof(TerrainVertex),
                                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices.data(), &blendVertices_,
                                       &blendVertexMemory_)) {
    log::error("terrain: can't allocate the translucent faces ({} vertices)", vertices.size());
    blendIndices_.clear();
    blendFaces_.clear();
    blendFaceCounts_.clear();
  }
  sortBlend();
}

void TerrainPass::freeLight() {
  // Freed once no frame in flight reads them (their sets' copies may).
  retireImage(light_, lightMemory_, lightView_);
  retireImage(tint_, tintMemory_, tintView_);
  tintView_ = VK_NULL_HANDLE;
  tint_ = VK_NULL_HANDLE;
  tintMemory_ = VK_NULL_HANDLE;
  glassy_ = false;
  walkTints_ = false;
  retireImage(lamp_, lampMemory_, lampView_);
  lampView_ = VK_NULL_HANDLE;
  lamp_ = VK_NULL_HANDLE;
  lampMemory_ = VK_NULL_HANDLE;
  lampFull_ = false;
  for (auto [buffer, memory] : {std::pair{&blockBuffer_, &blockMemory_}, std::pair{&cellBuffer_, &cellMemory_},
                                std::pair{&skyBuffer_, &skyMemory_}, std::pair{&brickBuffer_, &brickMemory_},
                                std::pair{&gridBuffer_, &gridMemory_}, std::pair{&solidBuffer_, &solidMemory_},
                                std::pair{&glassAtBuffer_, &glassAtMemory_}, std::pair{&tintsBuffer_, &tintsMemory_},
                                std::pair{&sunWalkedBuffer_, &sunWalkedMemory_},
                                std::pair{&lampWalkedBuffer_, &lampWalkedMemory_},
                                std::pair{&cardedBuffer_, &cardedMemory_}}) {
    retireBuffer(*buffer, *memory);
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
  if (fieldDummy_) {
    vkDeviceWaitIdle(gpu_->device);
    vmaDestroyBuffer(gpu_->allocator, fieldDummy_, fieldDummyMemory_);
  }
  fieldDummy_ = VK_NULL_HANDLE, fieldDummyMemory_ = VK_NULL_HANDLE;
  fieldTiles_ = fieldBricks_ = VK_NULL_HANDLE;
  fieldSun_ = builtFieldSun_ = false;
  if (lightJob_) {
    lightJob_->result.wait();
    lightJob_.reset();
  }
  if (lightDropping_.valid()) lightDropping_.wait();  // it may hold buffers
  freeCarry();
  VkDevice dev = gpu_->device;
  freeTarget();
  freeMesh();
  freeLight();
  albedo_.destroy();
  sheets_.destroy();
  sheetDist_.destroy();
  destroyRigs();
  modelAtlas_.destroy();
  pbrMaps_.destroy();
  modelPbr_.destroy();
  if (leafLight_) vmaDestroyBuffer(gpu_->allocator, leafLight_, leafLightMemory_);
  leafLight_ = VK_NULL_HANDLE;
  if (leafBuffer_) vmaDestroyBuffer(gpu_->allocator, leafBuffer_, leafMemory_);
  leafBuffer_ = VK_NULL_HANDLE;
  if (modelQuads_) vmaDestroyBuffer(gpu_->allocator, modelQuads_, modelQuadsMemory_);
  modelQuads_ = VK_NULL_HANDLE;
  modelQuadsCpu_.clear();
  modelQuadsMemory_ = VK_NULL_HANDLE;
  if (modelHits_) vmaDestroyBuffer(gpu_->allocator, modelHits_, modelHitsMemory_);
  modelHits_ = VK_NULL_HANDLE;
  modelHitsMemory_ = VK_NULL_HANDLE;
  if (cardBuffer_) vmaDestroyBuffer(gpu_->allocator, cardBuffer_, cardMemory_);
  cardBuffer_ = VK_NULL_HANDLE;
  cardMemory_ = VK_NULL_HANDLE;
  if (lampsBuffer_) vmaDestroyBuffer(gpu_->allocator, lampsBuffer_, lampsMemory_);
  lampsBuffer_ = VK_NULL_HANDLE;
  lampsMemory_ = VK_NULL_HANDLE;
  if (fieldLampsBuffer_) vmaDestroyBuffer(gpu_->allocator, fieldLampsBuffer_, fieldLampsMemory_);
  fieldLampsBuffer_ = VK_NULL_HANDLE;
  fieldLampsMemory_ = VK_NULL_HANDLE;
  destroySmoke();
  destroyLift();
  vkDeviceWaitIdle(gpu_->device);
  gpu_->retire.flush();  // what was retired, freed while the allocator's still here
  destroySky();
  destroySunMap();
  for (VkPipeline* p : {&pipeline_, &opaquePipeline_, &blendPipeline_, &glassDrawPipeline_, &spritePipeline_, &markerPipeline_, &outlinePipeline_, &pathPipeline_, &smokePipeline_, &skyPipeline_,
                        &sunPipeline_, &composePipeline_, &smokeLightPipeline_, &roomPipeline_, &roomEasePipeline_,
                        &fieldRoomPipeline_, &fieldRoomEasePipeline_, &rigLightPipeline_,
                        &lampPipeline_, &cardPipeline_, &modelPipeline_, &modelBlendPipeline_, &rigPipeline_, &leafPipeline_, &leafLightPipeline_,
                        &smokeFieldPipeline_, &keyPipeline_, &keyCutPipeline_, &keyModelPipeline_, &shadePipeline_, &shadeCutPipeline_, &glassKeyPipeline_, &glassShadePipeline_, &shadeModelPipeline_, &readPipeline_,
                        &carryBricksPipeline_, &carryRunsPipeline_}) {
    if (*p) vkDestroyPipeline(dev, *p, nullptr);
    *p = VK_NULL_HANDLE;
  }
  destroyCache();
  for (VkPipelineLayout* l : {&layout_, &walkLayout_, &leafLightLayout_, &carryLayout_}) {
    if (*l) vkDestroyPipelineLayout(dev, *l, nullptr);
    *l = VK_NULL_HANDLE;
  }
  for (VkDescriptorSetLayout* l : {&drawSetLayout_, &walkSetLayout_, &smokeSetLayout_, &carrySetLayout_}) {
    if (*l) vkDestroyDescriptorSetLayout(dev, *l, nullptr);
    *l = VK_NULL_HANDLE;
  }
  if (pool_) vkDestroyDescriptorPool(dev, pool_, nullptr);
  if (carryPool_) vkDestroyDescriptorPool(dev, carryPool_, nullptr);
  if (linear_) vkDestroySampler(dev, linear_, nullptr);
  if (artSampler_) vkDestroySampler(dev, artSampler_, nullptr);
  artSampler_ = VK_NULL_HANDLE;
  pool_ = carryPool_ = VK_NULL_HANDLE;
  carrySet_ = VK_NULL_HANDLE;
  linear_ = VK_NULL_HANDLE;
  drawSet_ = walkSet_ = smokeSet_ = VK_NULL_HANDLE;
  walkedSun_ = {0, -2, 0};
  walkSky_ = walkSun_ = false;
  if (renderPass_) vkDestroyRenderPass(dev, renderPass_, nullptr);
  renderPass_ = VK_NULL_HANDLE;
  meshedWorld_ = nullptr;
  meshedRevision_ = UINT64_MAX;
  // A new device (a tier change) has none of the models or art: built again.
  modelsBuilt_ = atlasBuilt_ = cachedGeneration_ = UINT64_MAX;
  uploadedArt_ = uploadedSprites_ = UINT64_MAX;
  gpu_ = nullptr;
}

}  // namespace bxbe
