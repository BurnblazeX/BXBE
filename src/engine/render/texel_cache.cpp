// --- The texel cache: the visible-texel table, and GI (Tier B; texel_cache.h, shaders/texelcache.slang) ---
#include "engine/render/texel_cache.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/log.h"
#include "engine/pipecache.h"
#include "engine/render/scale_spec.h"
#include "engine/render/field_lights.h"
#include "engine/render/mirror_light.h"
#include "engine/render/sun_map.h"
#include "engine/render/world_frame.h"
#include "engine/render/world_leaves.h"
#include "engine/render/world_mesh.h"
#include "engine/render/world_models.h"
#include "engine/render/world_sets.h"
#include "engine/shaders.h"

namespace bxbe {
namespace {

constexpr VkFormat kKeyFormat = VK_FORMAT_R32G32_UINT;
// The key pass's second target: per pixel, the art's far filtering on its
// texel's colour (R11G11B10 in a word: terrain.slang artFarRatio; texelread.slang).
constexpr VkFormat kFarFormat = VK_FORMAT_R32G32B32A32_UINT;

// texeltable.slang's (insert and evict).
struct InsertPush {
  uint32_t width, height, mask, frame, keep, restart, lamps[2], full, first, glass, missAt;
};
// texelsun.slang's.
constexpr int kSunEditBoxes = 4;  // more are one box round them all
struct SunPush {
  float sun[4];  // w the sky's floor
  uint32_t data, frame, epoch, mask, skyAt, slices, flags, tintAt, fieldEpoch, boxCount, workAt, lampAt;
  float sunLight;  // GI (texelparams.slang): the sun's luminance, the cache's slots less one, its flags, the gain
  uint32_t giMask, giFlags;
  float giStrength, giFloor;
  uint32_t giPad;
  uint32_t drawn, pad;  // the frames drawn (frame counts the lighting)
  uint32_t boxes[kSunEditBoxes][2];  // the edits' tiles, packed (texelsun.slang editBox)
};
static_assert(sizeof(SunPush) <= 128);
constexpr VkDeviceSize kGiWords = 17;  // a surface cache slot's (gicommon.slang)
constexpr VkDeviceSize kGiHeader = 32;  // its header's words (gicommon.slang kGiHeader)
// GI's cascade probes (texelgi.slang): a slot an eighth of the entries' at level 1, a 32nd at
// level 2 (a probe a plane's patch: they don't thin out by 9 a level); 4 words and two a direction (8 x 8, 16 x 16); then each level's list.
constexpr VkDeviceSize kCasWords1 = 4 + 2 * 64, kCasWords2 = 4 + 2 * 256;
constexpr VkDeviceSize kGiCards = 8;   // the sprites' cards' light after the slots, two words each (gicommon.slang)
// 4 key words (check, claim, seen, the sun's rays), 4 data words, 4 of the
// lights' shadows (fieldlamp.slang), 4 of the sky (texelsun.slang skyMain),
// the glass's tint, 2 of the lights' part (texellamp.slang), the sky through
// the smoke (texelsun.slang blendMain), the texel's light (what GI's rays
// read), 2 of the view's parts, GI's bounce eased, then 4 more of the lights'
// shadows (lanes 4-7: 32 bits a lane, its colour through glass), 4 of PBR's
// surface (pbr.slang), 4 of reflect_rough's lobe (texelgi.slang), what its lobe's rays hit, and
// Tier A's traced mirror light's five (texelslot.slang texelMirrorAt; after the block's ten below)
constexpr VkDeviceSize kSlotBytes = 148 + 20;
// ... and with texel_quality medium and low, the ten a key's block is drawn at its texels' scale with.
constexpr VkDeviceSize kBlockSlotBytes = kSlotBytes + 40;
constexpr uint32_t kKeepFrames = 600;    // a slot unseen this long is emptied (its rays forgotten); 30 until 2026-12-08
// While the table is too full (last frame's pixels went without a slot: the
// sky through them), a slot unseen this long is emptied, every slot aged each
// frame: the view taking over the table from the ones before it at once.
constexpr uint32_t kPressureKeepFrames = 4;
// A sun this far from last frame's is a jump (a time set, a zone): every texel's rays fired again.
const double kSunJumpCos = std::cos(3.0 * 3.14159265358979 / 180);
// The sun store's epoch moves on when the sun turns this far (radians; the sun map's redraw too).
const double kSunStoreCos = std::cos(0.001);

// colours: the first attachments (at most 2), then the depth's.
VkRenderPass makeRenderPass(VkDevice dev, std::span<const VkAttachmentDescription> a, uint32_t colours, bool depth,
                            std::span<const VkSubpassDependency> deps) {
  const VkAttachmentReference colourRefs[2] = {{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                                               {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
  const VkAttachmentReference depthRef{colours, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
  VkSubpassDescription sub{};
  sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  sub.colorAttachmentCount = colours;
  sub.pColorAttachments = colours ? colourRefs : nullptr;
  sub.pDepthStencilAttachment = depth ? &depthRef : nullptr;
  VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  rp.attachmentCount = static_cast<uint32_t>(a.size());
  rp.pAttachments = a.data();
  rp.subpassCount = 1;
  rp.pSubpasses = &sub;
  rp.dependencyCount = static_cast<uint32_t>(deps.size());
  rp.pDependencies = deps.data();
  VkRenderPass out = VK_NULL_HANDLE;
  return vkCreateRenderPass(dev, &rp, nullptr, &out) == VK_SUCCESS ? out : VK_NULL_HANDLE;
}

}  // namespace

// The key pass (keys, the art's far filtering, depth), the shade pass (no targets), the main pass
// loading the key pass's depth; the insert kernel's layout.
bool TexelCache::create(Gpu& gpu, WorldSets& sets, const Pieces& pieces, VkDescriptorSetLayout smokeLayout, VkFormat depthFormat) {
  gpu_ = &gpu;
  sets_ = &sets;
  p_ = pieces;
  VkDevice dev = gpu_->device;
  VkAttachmentDescription a[3] = {};
  for (VkAttachmentDescription& d : a) {
    d.samples = VK_SAMPLE_COUNT_1_BIT;
    d.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    d.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    d.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    d.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    d.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  }
  a[0].format = kKeyFormat;
  a[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  a[1].format = kFarFormat;
  a[1].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;  // read only where a key was written
  a[1].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  a[2].format = depthFormat;
  a[2].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  VkSubpassDependency deps[2] = {};
  deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;  // last frame's insert read the keys, its read the far filtering, its passes the depth
  deps[0].srcStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
  deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;  // the insert reads the keys, the main pass's read the far filtering
  deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  deps[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  {
    const VkAttachmentDescription k[2] = {a[0], a[2]};
    keyRenderPass_ = makeRenderPass(dev, k, 1, true, deps);
    VkAttachmentDescription kc[3] = {a[0], a[0], a[2]};  // with BXSS's words, which the main pass goes on with
    kc[1].format = VK_FORMAT_R32_UINT;
    kc[1].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    keyCodesRenderPass_ = makeRenderPass(dev, kc, 2, true, deps);
  }
  // The glass key pass: the nearest glass's keys over the key pass's depth (loaded, tested).
  {
    VkAttachmentDescription g[2] = {a[0], a[2]};
    g[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    g[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkSubpassDependency gd[2] = {deps[0], deps[1]};
    glassKeyRenderPass_ = makeRenderPass(dev, g, 1, true, gd);
  }
  // The shade pass: the key pass's depth, tested (not written) so hidden faces stop early; the pixels' own out
  // (texelcache.slang PixelOut), which the main pass's read takes.
  VkAttachmentDescription sd[2] = {a[1], a[2]};
  sd[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  sd[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  shadeRenderPass_ = makeRenderPass(dev, sd, 1, true, deps);
  // The main pass, its depth the key pass's.
  VkAttachmentDescription m[2] = {};
  for (VkAttachmentDescription& d : m) {
    d.samples = VK_SAMPLE_COUNT_1_BIT;
    d.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    d.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  }
  m[0].format = VK_FORMAT_R16G16B16A16_SFLOAT;
  m[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  m[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  m[0].initialLayout = m[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  m[1].format = depthFormat;
  m[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  m[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  m[1].initialLayout = m[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  VkSubpassDependency md{};
  md.srcSubpass = VK_SUBPASS_EXTERNAL;
  md.srcStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  md.dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
  md.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  md.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  loadRenderPass_ = makeRenderPass(dev, m, 1, true, {&md, 1});
  // The insert kernel: the keys, the table, the pixels' slots.
  const VkDescriptorSetLayoutBinding b[4] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};  // the glass's keys
  VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dsl.bindingCount = 4;
  dsl.pBindings = b;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &insertSetLayout_) != VK_SUCCESS) return false;
  const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(InsertPush)};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &insertSetLayout_;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &push;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &insertLayout_) != VK_SUCCESS) return false;
  // The sun kernel: the table, the list, the field's tiles and bricks.
  // And the sun map (sun_map.cpp): 21 the map, 22 its numbers; the
  // sky's (19, world_sky.cpp) for the sky's share; the lamp kernel's
  // lights (24), cards (25) and the sheets' distances (26: writeLampSet);
  // GI's surface cache (27, gicommon.slang); the sheets (28: GI's rays that hit a card, writeLampSet);
  // the leaf quads (13: GI's leaf asks, writeLeaves); the sky's view (20: PBR's reflections that get out, texelgi.slang reflectMain);
  // what a reflection hits (writeReflectSet): the model faces (29) and their index (30), the art (31), its maps (32), the model atlas (33), its maps (34);
  // the rigs' faces and their texels' light (35) and skins (36): reflections and GI's rays that hit one (writeRigKernelSet);
  // the mirror light's list (37) and its mirror texels' cache (38: mirrorcommon.slang).
  // Tier A: 39 the field's scene (the TLAS: TerrainPass::setScene).
  VkDescriptorSetLayoutBinding sb[25] = {};
  const uint32_t sunBindings = gpu_->rayQuery ? 25 : 24;
  for (uint32_t i = 0; i < 6; ++i) {
    sb[i] = {i < 4 ? i : 17 + i, i == 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
             VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  sb[6] = {19, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[7] = {24, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[8] = {25, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[9] = {26, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[10] = {27, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[11] = {28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[12] = {13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[13] = {20, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  for (uint32_t i = 0; i < 6; ++i) {
    sb[14 + i] = {29 + i, i < 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                  nullptr};
  }
  sb[20] = {35, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[21] = {36, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[22] = {37, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[23] = {38, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  sb[24] = {39, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  dsl.bindingCount = sunBindings;
  dsl.pBindings = sb;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &sunSetLayout_) != VK_SUCCESS) return false;
  const VkPushConstantRange sunPush{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SunPush)};
  // Set 1 the smoke's (smokecommon.slang): the blend takes the clouds' shadow.
  const VkDescriptorSetLayout sunLayouts[2] = {sunSetLayout_, smokeLayout};
  pl.setLayoutCount = 2;
  pl.pSetLayouts = sunLayouts;
  pl.pPushConstantRanges = &sunPush;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &sunLayout_) != VK_SUCCESS) return false;
  constexpr uint32_t kAllCopies = 1 + DescriptorCopies::kCopies;  // each set and its frames' copies
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 9 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 * kAllCopies},
                                        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kAllCopies}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = 2 * kAllCopies;
  dp.poolSizeCount = gpu_->rayQuery ? 5 : 4;
  dp.pPoolSizes = sizes;
  if (vkCreateDescriptorPool(dev, &dp, nullptr, &insertPool_) != VK_SUCCESS) return false;
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = insertPool_;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &insertSetLayout_;
  if (!keyRenderPass_ || !keyCodesRenderPass_ || !glassKeyRenderPass_ || !shadeRenderPass_ || !loadRenderPass_ || vkAllocateDescriptorSets(dev, &da, &insertSet_) != VK_SUCCESS) {
    return false;
  }
  da.pSetLayouts = &sunSetLayout_;
  return vkAllocateDescriptorSets(dev, &da, &sets_->kernel) == VK_SUCCESS && sets_->copies.add(dev, insertPool_, insertSetLayout_, insertSet_, b, 4) &&
         sets_->copies.add(dev, insertPool_, sunSetLayout_, sets_->kernel, sb, sunBindings);
}

bool TexelCache::buildKernels(const ShaderLibrary& shaders, const PipelineCache& cache) {
  VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cp.stage.module = shaders.module("texel.insert");
  cp.stage.pName = "main";
  cp.layout = insertLayout_;
  VkPipeline built = VK_NULL_HANDLE;
  if (!cp.stage.module || vkCreateComputePipelines(gpu_->device, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
    log::error("the texel table's insert didn't build");
    return insertPipeline_ != VK_NULL_HANDLE;
  }
  if (insertPipeline_) vkDestroyPipeline(gpu_->device, insertPipeline_, nullptr);
  insertPipeline_ = built;
  bool ok = true;
  cp.stage.module = shaders.module("texel.evict");
  if (!cp.stage.module || vkCreateComputePipelines(gpu_->device, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
    log::error("the texel table's evict didn't build");
    ok = evictPipeline_ != VK_NULL_HANDLE;
  } else {
    if (evictPipeline_) vkDestroyPipeline(gpu_->device, evictPipeline_, nullptr);
    evictPipeline_ = built;
  }
  for (auto [name, slot] : {std::pair{"texel.args", &argsPipeline_}, std::pair{"texel.pick", &texelPickPipeline_},
                            std::pair{"texel.work", &workArgsPipeline_}, std::pair{"texel.lamp", &texelLampPipeline_}, std::pair{"texel.glasslamp", &texelGlassLampPipeline_},
                            std::pair{"texel.sun", &texelSunPipeline_},
                            std::pair{"texel.blend", &texelBlendPipeline_}, std::pair{"texel.sky", &texelSkyPipeline_},
                            std::pair{"texel.gipick", &giPickPipeline_}, std::pair{"texel.giargs", &giArgsPipeline_},
                            std::pair{"texel.gileaf", &giLeafPipeline_}, std::pair{"texel.reflect", &texelReflectPipeline_},
                            std::pair{"texel.reflectresolve", &texelReflectResolvePipeline_},
                            std::pair{"texel.glass", &texelGlassPipeline_},
                            std::pair{"texel.mirror", &texelMirrorPipeline_},
                            std::pair{"texel.mirrorsplat", &texelMirrorSplatPipeline_},
                            std::pair{"texel.caspick", &casPickPipeline_}, std::pair{"texel.cas1", &cas1Pipeline_},
                            std::pair{"texel.cas2", &cas2Pipeline_}, std::pair{"texel.gilight", &giLightPipeline_},
                            std::pair{"texel.gi", &giPipeline_}}) {
    // Phones: no traced reflections nor traced glass (TexelCache::kPhoneTierB).
    if (kPhoneTierB && (slot == &texelReflectPipeline_ || slot == &texelReflectResolvePipeline_ || slot == &texelGlassPipeline_)) continue;
    cp.stage.module = shaders.module(name);
    cp.stage.pSpecializationInfo = scaleSpecialization();
    cp.layout = sunLayout_;
    VkPipeline p = VK_NULL_HANDLE;
    if (!cp.stage.module || vkCreateComputePipelines(gpu_->device, cache.handle(), 1, &cp, nullptr, &p) != VK_SUCCESS) {
      log::error("the {} pipeline didn't build", name);
      ok = ok && *slot != VK_NULL_HANDLE;
      continue;
    }
    if (*slot) vkDestroyPipeline(gpu_->device, *slot, nullptr);
    *slot = p;
  }
  return ok;
}

// The key target, the table and the pixels' slots, for a picture this big
// (a texel of each until the cache is on: bindings 16 and 17 are always written).
bool TexelCache::makeTarget(VkExtent2D extent) {
  freeTarget();
  VkDevice dev = gpu_->device;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = kKeyFormat;
  ci.extent = {extent.width, extent.height, 1};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateImage(gpu_->allocator, &ci, &ai, &keyImage_.image, &keyImage_.memory, nullptr) != VK_SUCCESS) return false;
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = keyImage_.image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = kKeyFormat;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(dev, &vi, nullptr, &keyImage_.view) != VK_SUCCESS) return false;
  if (vmaCreateImage(gpu_->allocator, &ci, &ai, &glassKeyImage_.image, &glassKeyImage_.memory, nullptr) != VK_SUCCESS) return false;
  vi.image = glassKeyImage_.image;
  if (vkCreateImageView(dev, &vi, nullptr, &glassKeyImage_.view) != VK_SUCCESS) return false;
  ci.format = vi.format = kFarFormat;
  if (vmaCreateImage(gpu_->allocator, &ci, &ai, &farImage_.image, &farImage_.memory, nullptr) != VK_SUCCESS) return false;
  vi.image = farImage_.image;
  if (vkCreateImageView(dev, &vi, nullptr, &farImage_.view) != VK_SUCCESS) return false;
  // A slot for every pixel, a power of two. At small sizes a lot of projected
  // texels are smaller than a pixel, so half a slot per pixel can overflow.
  const uint64_t pixelCount = uint64_t{extent.width} * extent.height;
  if (pixelCount > UINT32_MAX || pixelCount * 4 > gpu_->caps.maxStorageBufferRange) {
    log::warn("texel cache: storage buffers are too small for {} x {} pixels", extent.width, extent.height);
    return false;
  }
  const uint32_t pixels = static_cast<uint32_t>(pixelCount);
  // A slot a pixel where the device's buffers allow (far off, keys are blocks of
  // texels a pixel or more: terrain.slang kKeyPixels, so about half full at
  // most), else one for two pixels and blocks of 4 pixels (2-4 wide: visible).
  slotBytes_ = texelBlockSetting() > 1 ? kBlockSlotBytes : kSlotBytes;
  const VkDeviceSize slotBytes = slotBytes_;
  const uint32_t maxSlots = std::bit_floor(static_cast<uint32_t>(
      std::min<uint64_t>(gpu_->caps.maxStorageBufferRange / slotBytes, UINT32_MAX)));
  uint32_t wantedSlots = std::bit_ceil(std::max(pixels, 1u));
  if (wantedSlots > maxSlots) wantedSlots = std::bit_ceil(std::max(pixels / 2, 1u));
  if (maxSlots < 1024u || wantedSlots > maxSlots) {
    log::warn("texel cache: storage buffers cannot hold one slot per pixel at {} x {}", extent.width, extent.height);
    return false;
  }
  slots_ = std::max(1024u, wantedSlots);
  if (VkDeviceSize{slots_} * slotBytes > gpu_->caps.maxStorageBufferRange) return false;
  auto buffer = [&](VkDeviceSize size, VkBufferUsageFlags extra, VkBuffer* out, VmaAllocation* mem) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extra;
    return vmaCreateBuffer(gpu_->allocator, &bi, &ai, out, mem, nullptr) == VK_SUCCESS;
  };
  if (!buffer(VkDeviceSize{slots_} * slotBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &table_, &tableMemory_) ||
      !buffer((2 * VkDeviceSize{slots_} + pixels + 1) * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
              &pixelSlots_, &pixelSlotMemory_) ||  // the glass's from 2 x slots, then the insert's misses (missAt)
      !buffer((glassAt() + 8 + 5 * VkDeviceSize{kGlassMost} + 4 * VkDeviceSize{kLobeRing} + 12 + slots_) * 4,
              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
              &lists_[0], &listMemory_[0]) ||
      !buffer((glassAt() + 8 + 5 * VkDeviceSize{kGlassMost} + 4 * VkDeviceSize{kLobeRing} + 12 + slots_) * 4,
              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &lists_[1], &listMemory_[1])) {
    log::error("texel cache: no memory for {} slots", slots_);
    return false;
  }
  // GI's surface cache: a slot an eighth of the table's (an entry a Grid face is about 64 texels).
  giSlots_ = std::max(1024u, slots_ / 8);
  const VkDeviceSize cas1 = giSlots_ / 8, cas2 = giSlots_ / 32;
  if (!buffer((kGiHeader + giSlots_ + VkDeviceSize{giSlots_} * kGiWords + 2 * kGiCards + cas1 * (kCasWords1 + 1) + cas2 * (kCasWords2 + 1)) * 4,
              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &gi_,
              &giMemory_)) {
    log::error("texel cache: no memory for GI's {} slots", giSlots_);
    return false;
  }
  // The mirror light's list and its mirror texels' cache (render/mirror_light.h).
  if (!p_.mirrors->createBuffers(*gpu_, sets_->draw, sets_->kernel)) {
    log::error("texel cache: no memory for the mirror light");
    return false;
  }
  {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = 4 * kGiHeader + 4;  // GI's counters, then the insert's misses
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ri{};
    ri.usage = VMA_MEMORY_USAGE_AUTO;
    ri.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info{};
    if (vmaCreateBuffer(gpu_->allocator, &bi, &ri, &giRead_, &giReadMemory_, &info) != VK_SUCCESS) return false;
    giReadMapped_ = static_cast<const uint32_t*>(info.pMappedData);
    giRan_ = false;
  }
  VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  fb.width = extent.width;
  fb.height = extent.height;
  fb.layers = 1;
  cacheExtent_ = extent;
  tableFresh_ = true;
  // Bindings: the draws' 16, 17; the insert's keys, table, slots.
  const VkDescriptorBufferInfo tableInfo{table_, 0, VK_WHOLE_SIZE}, slotInfo{pixelSlots_, 0, VK_WHOLE_SIZE},
      listInfo{list(), 0, VK_WHOLE_SIZE};
  const VkDescriptorImageInfo keyInfo{VK_NULL_HANDLE, keyImage_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet w[8] = {};
  const std::pair<VkDescriptorSet, uint32_t> where[8] = {{sets_->draw, 16}, {sets_->draw, 17}, {sets_->draw, 18},
                                                         {insertSet_, 0}, {insertSet_, 1}, {insertSet_, 2},
                                                         {sets_->kernel, 0},    {sets_->kernel, 1}};
  const VkDescriptorBufferInfo* infos[8] = {&tableInfo, &slotInfo, &listInfo, nullptr, &tableInfo, &slotInfo, &tableInfo, &listInfo};
  for (int i = 0; i < 8; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = where[i].first;
    w[i].dstBinding = where[i].second;
    w[i].descriptorCount = 1;
    w[i].descriptorType = i == 3 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if (i == 3) w[i].pImageInfo = &keyInfo;
    else w[i].pBufferInfo = infos[i];
  }
  vkUpdateDescriptorSets(dev, 8, w, 0, nullptr);
  const VkDescriptorImageInfo glassInfo{VK_NULL_HANDLE, glassKeyImage_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet gk{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  gk.dstSet = insertSet_;
  gk.dstBinding = 3;
  gk.descriptorCount = 1;
  gk.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  gk.pImageInfo = &glassInfo;
  vkUpdateDescriptorSets(dev, 1, &gk, 0, nullptr);
  // The draws' 27: the far filtering, for the read.
  const VkDescriptorImageInfo farInfo{VK_NULL_HANDLE, farImage_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet fw{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  fw.dstSet = sets_->draw, fw.dstBinding = 27, fw.descriptorCount = 1;
  fw.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fw.pImageInfo = &farInfo;
  vkUpdateDescriptorSets(dev, 1, &fw, 0, nullptr);
  // GI's cache: the kernels' 27, and the draws' 25 (read: a texel the cache has no slot for takes its bounce).
  const VkDescriptorBufferInfo giInfo{gi_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet gw[2] = {};
  for (int i = 0; i < 2; ++i) {
    gw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    gw[i].dstSet = i == 0 ? sets_->kernel : sets_->draw;
    gw[i].dstBinding = i == 0 ? 27 : 25;
    gw[i].descriptorCount = 1;
    gw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    gw[i].pBufferInfo = &giInfo;
  }
  vkUpdateDescriptorSets(dev, 2, gw, 0, nullptr);
  return makeKeyFramebuffer();
}

// The key pass's framebuffer: the keys and the scene's depth (made again when either is).
bool TexelCache::makeKeyFramebuffer() {
  if (keyFramebuffer_) vkDestroyFramebuffer(gpu_->device, keyFramebuffer_, nullptr);
  if (shadeFramebuffer_) vkDestroyFramebuffer(gpu_->device, shadeFramebuffer_, nullptr);
  if (glassKeyFramebuffer_) vkDestroyFramebuffer(gpu_->device, glassKeyFramebuffer_, nullptr);
  shadeFramebuffer_ = glassKeyFramebuffer_ = VK_NULL_HANDLE;
  keyFramebuffer_ = VK_NULL_HANDLE;
  if (!depthView_ || !keyImage_.view || !farImage_.view || cacheExtent_.width != sceneExtent_.width ||
      cacheExtent_.height != sceneExtent_.height) {
    return true;  // not for this picture yet
  }
  const bool codes = codesOn_ && codesView_;
  if (codesOn_ && !codes) return true;
  const VkImageView views[3] = {keyImage_.view, codes ? codesView_ : depthView_, depthView_};
  VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  fb.renderPass = keyPass();
  fb.attachmentCount = codes ? 3 : 2;
  fb.pAttachments = views;
  fb.width = cacheExtent_.width;
  fb.height = cacheExtent_.height;
  fb.layers = 1;
  if (vkCreateFramebuffer(gpu_->device, &fb, nullptr, &keyFramebuffer_) != VK_SUCCESS) return false;
  if (glassKeyImage_.view) {
    const VkImageView glassViews[2] = {glassKeyImage_.view, depthView_};
    fb.renderPass = glassKeyRenderPass_;
    fb.attachmentCount = 2;
    fb.pAttachments = glassViews;
    if (vkCreateFramebuffer(gpu_->device, &fb, nullptr, &glassKeyFramebuffer_) != VK_SUCCESS) return false;
  }
  const VkImageView shadeViews[2] = {farImage_.view, depthView_};
  fb.renderPass = shadeRenderPass_;
  fb.attachmentCount = 2;
  fb.pAttachments = shadeViews;
  return vkCreateFramebuffer(gpu_->device, &fb, nullptr, &shadeFramebuffer_) == VK_SUCCESS;
}

void TexelCache::freeTarget() {
  if (!gpu_) return;
  VkDevice dev = gpu_->device;
  for (VkFramebuffer* f : {&keyFramebuffer_, &shadeFramebuffer_, &glassKeyFramebuffer_}) {
    if (*f) vkDestroyFramebuffer(dev, *f, nullptr);
    *f = VK_NULL_HANDLE;
  }
  if (glassKeyImage_.view) vkDestroyImageView(dev, glassKeyImage_.view, nullptr);
  if (glassKeyImage_.image) vmaDestroyImage(gpu_->allocator, glassKeyImage_.image, glassKeyImage_.memory);
  glassKeyImage_ = GpuImage{};
  if (keyImage_.view) vkDestroyImageView(dev, keyImage_.view, nullptr);
  if (keyImage_.image) vmaDestroyImage(gpu_->allocator, keyImage_.image, keyImage_.memory);
  keyImage_ = GpuImage{};
  if (farImage_.view) vkDestroyImageView(dev, farImage_.view, nullptr);
  if (farImage_.image) vmaDestroyImage(gpu_->allocator, farImage_.image, farImage_.memory);
  farImage_ = GpuImage{};
  if (table_) vmaDestroyBuffer(gpu_->allocator, table_, tableMemory_);
  if (pixelSlots_) vmaDestroyBuffer(gpu_->allocator, pixelSlots_, pixelSlotMemory_);
  for (int i = 0; i < 2; ++i) {
    if (lists_[i]) vmaDestroyBuffer(gpu_->allocator, lists_[i], listMemory_[i]);
    lists_[i] = VK_NULL_HANDLE, listMemory_[i] = VK_NULL_HANDLE;
  }
  if (gi_) vmaDestroyBuffer(gpu_->allocator, gi_, giMemory_);
  if (giRead_) vmaDestroyBuffer(gpu_->allocator, giRead_, giReadMemory_);
  gi_ = giRead_ = VK_NULL_HANDLE, giMemory_ = giReadMemory_ = VK_NULL_HANDLE;
  p_.mirrors->destroyBuffers();
  giReadMapped_ = nullptr;
  giSlots_ = 0;
  table_ = pixelSlots_ = VK_NULL_HANDLE;
  tableMemory_ = pixelSlotMemory_ = VK_NULL_HANDLE;
  cacheExtent_ = {};
}

void TexelCache::destroy() {
  if (!gpu_) return;
  freeTarget();
  VkDevice dev = gpu_->device;
  if (stepQueries_) vkDestroyQueryPool(dev, stepQueries_, nullptr);
  stepQueries_ = VK_NULL_HANDLE;
  stepsWritten_ = 0;
  for (VkRenderPass* r : {&keyRenderPass_, &keyCodesRenderPass_, &glassKeyRenderPass_, &shadeRenderPass_, &loadRenderPass_}) {
    if (*r) vkDestroyRenderPass(dev, *r, nullptr);
    *r = VK_NULL_HANDLE;
  }
  if (insertPipeline_) vkDestroyPipeline(dev, insertPipeline_, nullptr);
  for (VkPipeline* p : {&evictPipeline_, &argsPipeline_, &texelPickPipeline_, &workArgsPipeline_, &texelSunPipeline_,
                        &texelBlendPipeline_, &texelSkyPipeline_, &texelLampPipeline_, &texelGlassLampPipeline_, &giPickPipeline_, &giArgsPipeline_,
                        &giPipeline_, &giLeafPipeline_, &casPickPipeline_, &cas1Pipeline_, &cas2Pipeline_, &giLightPipeline_, &texelReflectPipeline_, &texelReflectResolvePipeline_, &texelGlassPipeline_, &texelMirrorPipeline_, &texelMirrorSplatPipeline_}) {
    if (*p) vkDestroyPipeline(dev, *p, nullptr);
    *p = VK_NULL_HANDLE;
  }
  if (sunLayout_) vkDestroyPipelineLayout(dev, sunLayout_, nullptr);
  if (sunSetLayout_) vkDestroyDescriptorSetLayout(dev, sunSetLayout_, nullptr);
  sunLayout_ = VK_NULL_HANDLE, sunSetLayout_ = VK_NULL_HANDLE, sets_->kernel = VK_NULL_HANDLE;
  if (insertLayout_) vkDestroyPipelineLayout(dev, insertLayout_, nullptr);
  if (insertSetLayout_) vkDestroyDescriptorSetLayout(dev, insertSetLayout_, nullptr);
  if (insertPool_) vkDestroyDescriptorPool(dev, insertPool_, nullptr);
  insertPipeline_ = VK_NULL_HANDLE, insertLayout_ = VK_NULL_HANDLE;
  insertSetLayout_ = VK_NULL_HANDLE, insertPool_ = VK_NULL_HANDLE, insertSet_ = VK_NULL_HANDLE;
  for (VkPipeline* p : {&keyPipeline, &keyCutPipeline, &keyModelPipeline, &shadePipeline, &shadeCutPipeline, &shadeModelPipeline,
                        &readPipeline, &glassKeyPipeline, &glassShadePipeline}) {
    if (*p) vkDestroyPipeline(dev, *p, nullptr);
    *p = VK_NULL_HANDLE;
  }
  wanted_ = built_ = false;
  cached_ = false;
  gpu_ = nullptr;
}

// The table sized for this picture (a texel's worth while off).
bool TexelCache::fit(VkExtent2D scene, VkImageView depth, VkImageView codes) {
  const bool newDepth = depth != depthView_ || codes != codesView_;
  sceneExtent_ = scene, depthView_ = depth, codesView_ = codes;
  const VkExtent2D want = wanted_ && scene.width ? scene : VkExtent2D{1, 1};
  const bool sized = !table_ || slotBytes_ == (texelBlockSetting() > 1 ? kBlockSlotBytes : kSlotBytes);
  if (want.width == cacheExtent_.width && want.height == cacheExtent_.height && sized) {
    if (newDepth && table_) makeKeyFramebuffer();
    return false;
  }
  vkDeviceWaitIdle(gpu_->device);
  if (!makeTarget(want)) {
    freeTarget();
    cacheExtent_ = want;  // don't retry the same unsupported size every frame
  }
  return true;
}

// The scene's depth is going (a resize): the framebuffers on it first.
void TexelCache::dropDepth() {
  if (!gpu_) return;
  for (VkFramebuffer* f : {&keyFramebuffer_, &shadeFramebuffer_, &glassKeyFramebuffer_}) {
    if (*f) vkDestroyFramebuffer(gpu_->device, *f, nullptr);
    *f = VK_NULL_HANDLE;
  }
  depthView_ = codesView_ = VK_NULL_HANDLE;
}

void TexelCache::beginFrame(VkCommandBuffer cmd) {
  cached_ = cf_.field = false;  // till begin and the shade pass say
  if (listTaken_ && list()) {  // last frame's job reads the list: this one fills the other
    listTaken_ = false;
    listNow_ ^= 1;
    const VkDescriptorBufferInfo info{list(), 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[2] = {};
    for (int i = 0; i < 2; ++i) {
      w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w[i].dstSet = i == 0 ? sets_->draw : sets_->kernel;
      w[i].dstBinding = i == 0 ? 18 : 1;
      w[i].descriptorCount = 1;
      w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      w[i].pBufferInfo = &info;
    }
    vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  }
  if (wanted_) beginSteps(cmd);
}

// Whether it runs this frame: on, and built for this picture; and whether the glass's texels are claimed.
void TexelCache::begin(const Frame& in) {
  in_ = in;
  cached_ = in.drawing && wanted_ && built_ && keyPipeline && shadePipeline && shadeCutPipeline && insertPipeline_ && readPipeline &&
            keyFramebuffer_ && shadeFramebuffer_ && table_ && pixelSlots_ && cacheExtent_.width == in.extent.width &&
            cacheExtent_.height == in.extent.height;
  // The glass's, while the picture fits the claims' 2^23 (a glass pixel claims by its own index,
  // texeltable.slang insertBlock: offsetting it by 2 x slots lost the glass past ~2 M pixels).
  glassClaimed_ = cached_ && (in.skip & 32768u) == 0 && p_.mesh->blendCount() && p_.mesh->blendVertices() && glassKeyPipeline &&
                  glassShadePipeline && glassKeyFramebuffer_ && uint64_t{in.extent.width} * in.extent.height < (uint64_t{1} << 23);
  glassTraced_ = false;  // recordGlass sets it
}

// The draws' misc.y: the picture's width, and over it (from bit 13) the frame's tag the insert
// claims slots with (texeltable.slang texelClaim; recordInsert counts the frame on, hence the + 1).
// Bit 22: this frame's glass texels are claimed, their sun and lights worked out once (terrain.slang fsShadeGlass).
// Bit 23: the table has a slot a pixel (terrain.slang kKeyPixels: blocks only past a texel a pixel).
float TexelCache::widthWord() const {
  const VkExtent2D& e = in_.extent;
  return static_cast<float>(e.width + (((cacheFrame_ + 1) & kClaimTagMask) << 13) + (glassClaimed_ ? 1u << 22 : 0u) +
                            (uint64_t{slots_} >= uint64_t{e.width} * e.height ? 1u << 23 : 0u));
}

// The texel cache's steps, each a pass of the frame graph (renderer.cpp): the
// graph puts in the barriers between them (each names the cache's buffers
// and how it uses them); a step's own barriers, inside it, stay here.

void TexelCache::drawFaces(VkCommandBuffer cmd, VkPipeline terrain, VkPipeline cut, VkPipeline model) {
  constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
  const VkDeviceSize zero = 0;
  const VkExtent2D extent = in_.extent;
  const VkDescriptorSet sets[2] = {sets_->bound(sets_->draw), sets_->bound(sets_->smoke)};
  const VkViewport viewport{0, 0, static_cast<float>(extent.width), static_cast<float>(extent.height), 0, 1};
  const VkRect2D scissor{{0, 0}, extent};
  const WorldPush* push = in_.push;
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  vkCmdSetScissor(cmd, 0, 1, &scissor);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sets_->drawLayout, 0, 2, sets, 0, nullptr);
  const VkBuffer bound0 = p_.mesh->anyVertices();
  vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &zero);
  if (p_.mesh->indexCount()) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, terrain);
    vkCmdPushConstants(cmd, sets_->drawLayout, kStages, 0, sizeof(WorldPush), push);
    for (const auto& [key, g] : p_.mesh->groups()) {
      if (!g.opaqueCount) continue;
      vkCmdBindVertexBuffers(cmd, 0, 1, &g.vertices, &zero);
      vkCmdBindIndexBuffer(cmd, g.indices, 0, VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexed(cmd, g.opaqueCount, 1, 0, 0, 0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, cut);
    vkCmdPushConstants(cmd, sets_->drawLayout, kStages, 0, sizeof(WorldPush), push);
    for (const auto& [key, g] : p_.mesh->groups()) {
      if (g.indexCount <= g.opaqueCount) continue;
      vkCmdBindVertexBuffers(cmd, 0, 1, &g.vertices, &zero);
      vkCmdBindIndexBuffer(cmd, g.indices, 0, VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexed(cmd, g.indexCount - g.opaqueCount, 1, g.opaqueCount, 0, 0);
    }
    vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &zero);
  }
  if (p_.models->solidCount()) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, model);
    vkCmdPushConstants(cmd, sets_->drawLayout, kStages, 0, sizeof(WorldPush), push);
    vkCmdDraw(cmd, 6 * p_.models->solidCount(), 1, 0, 0);
  }
}

// The translucent faces (farthest first): the glass's key and shade passes.
void TexelCache::drawGlass(VkCommandBuffer cmd, VkPipeline pipeline) {
  constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
  const VkDeviceSize zero = 0;
  const VkExtent2D extent = in_.extent;
  const VkDescriptorSet sets[2] = {sets_->bound(sets_->draw), sets_->bound(sets_->smoke)};
  const VkViewport viewport{0, 0, static_cast<float>(extent.width), static_cast<float>(extent.height), 0, 1};
  const VkRect2D scissor{{0, 0}, extent};
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  vkCmdSetScissor(cmd, 0, 1, &scissor);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sets_->drawLayout, 0, 2, sets, 0, nullptr);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
  vkCmdPushConstants(cmd, sets_->drawLayout, kStages, 0, sizeof(WorldPush), in_.push);
  const VkBuffer blendVertices = p_.mesh->blendVertices();
  vkCmdBindVertexBuffers(cmd, 0, 1, &blendVertices, &zero);
  vkCmdBindIndexBuffer(cmd, p_.mesh->blendIndices(), 0, VK_INDEX_TYPE_UINT32);
  vkCmdDrawIndexed(cmd, p_.mesh->blendCount(), 1, 0, 0, 0);
  const VkBuffer bound0 = p_.mesh->anyVertices();
  vkCmdBindVertexBuffers(cmd, 0, 1, &bound0, &zero);
}

// 1. The keys and depth.
void TexelCache::recordKeys(VkCommandBuffer cmd) {
  if (!cached_) return;
  const VkExtent2D extent = in_.extent;
  // Timestamps a step (texelcache prints the last ones read; beginSteps): profiling.
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stepQueries_, stepBase_ + 0);
  VkClearValue clears[3]{};  // (reversed Z: 0 is far; no keys, no words)
  VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  rb.renderPass = keyPass();
  rb.framebuffer = keyFramebuffer_;
  rb.renderArea = {{0, 0}, extent};
  rb.clearValueCount = codesOn_ ? 3 : 2;
  rb.pClearValues = clears;
  vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
  if ((in_.skip & 512u) == 0) drawFaces(cmd, keyPipeline, keyCutPipeline, keyModelPipeline);  // terrain_skip 512: no keys
  vkCmdEndRenderPass(cmd);
  // ... and the nearest glass's.
  if (glassClaimed_) {
    VkClearValue glassClear[2]{};
    VkRenderPassBeginInfo gb = rb;
    gb.renderPass = glassKeyRenderPass_;
    gb.framebuffer = glassKeyFramebuffer_;
    gb.clearValueCount = 2;
    gb.pClearValues = glassClear;
    vkCmdBeginRenderPass(cmd, &gb, VK_SUBPASS_CONTENTS_INLINE);
    drawGlass(cmd, glassKeyPipeline);
    vkCmdEndRenderPass(cmd);
  }
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 1);
}

// 2. The table's claims emptied (after last frame's read), and slots long
// unseen; the pixels put in it. The sun's rays restart when it jumps.
void TexelCache::recordInsert(VkCommandBuffer cmd) {
  if (!cached_) return;
  const VkExtent2D extent = in_.extent;
  const Vec3 &s = p_.frame->sunDir, &l = lastSun_;
  const bool sunJumped = sunSeen_ && s.x * l.x + s.y * l.y + s.z * l.z < kSunJumpCos;
  lastSun_ = p_.frame->sunDir;
  sunSeen_ = true;
  ++cacheFrame_;
  if (in_.lighting) ++lightFrame_;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cmd,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  if (tableFresh_) {
    vkCmdFillBuffer(cmd, table_, 0, VK_WHOLE_SIZE, 0u);
    vkCmdFillBuffer(cmd, gi_, 0, VK_WHOLE_SIZE, 0u);
    giRan_ = false;
  } else if (giRead_) {
    const VkBufferCopy copy{0, 0, 4 * kGiHeader};  // GI's counters, last frame's (giSummary)
    vkCmdCopyBuffer(cmd, gi_, giRead_, 1, &copy);
    const VkBufferCopy misses{missAt() * 4, 4 * kGiHeader, 4};  // the insert's misses, last frame's
    vkCmdCopyBuffer(cmd, pixelSlots_, giRead_, 1, &misses);
  }
  // The copies (and a fresh table's zeros) in before the fills over them.
  mb.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  vkCmdFillBuffer(cmd, pixelSlots_, missAt() * 4, 4, 0u);
  tableFresh_ = false;
  // GI's update list and counters: a job's own till the next one is due.
  if (in_.lighting) vkCmdFillBuffer(cmd, gi_, 0, 4 * kGiHeader, 0u);
  vkCmdFillBuffer(cmd, list(), 0, 16, 0u);
  if (in_.aside && in_.lighting) {
    // The last job's list keeps the lobes' cameras (texelgi.slang lobeRingAt): into this one's.
    const VkDeviceSize ring = VkDeviceSize{glassAt() + 8 + 5 * kGlassMost} * 4;
    const VkBufferCopy copy{ring, ring, VkDeviceSize{4} * 4 * kLobeRing};
    vkCmdCopyBuffer(cmd, lists_[listNow_ ^ 1], list(), 1, &copy);
  }
  // The zeros in before the words written over them (transfers may run in any order).
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  {
    // The bounce's gain the draws give it (gicommon.slang giGain, header
    // word 12): gi_strength while GI runs this frame (as below), else 0.
    const bool giNow = in_.fieldSun && p_.frame->gi && argsPipeline_ && texelPickPipeline_ && workArgsPipeline_ &&
                       texelSunPipeline_ && texelBlendPipeline_ && texelSkyPipeline_ && giPickPipeline_ &&
                       giArgsPipeline_ && giPipeline_;
    const float gain = giNow ? static_cast<float>(p_.frame->giStrength) : 0.0f;
    vkCmdFillBuffer(cmd, gi_, 44, 4, giSlots_ - 1);
    vkCmdFillBuffer(cmd, gi_, 48, 4, std::bit_cast<uint32_t>(gain));
    // GI's levels (gicommon.slang giLevelAt): where level 1 starts, metres from the camera (word
    // 7): where a Grid cell shows gi_level_px pixels high (the projection's y row over its w row:
    // a cell of g metres d off is g x py / (pw d) x height / 2 pixels); 0, no levels, without a
    // perspective or with gi_level_px 0. The camera at 13-15.
    const auto& m = p_.frame->viewProjection.m;
    const double py = std::hypot(m[1][0], m[1][1], m[1][2]), pw = std::hypot(m[3][0], m[3][1], m[3][2]);
    const double d1 = p_.frame->giLevelPx > 0 && pw > 0.5 && py > 0
                          ? kGridMetres * py * cacheExtent_.height / (2 * p_.frame->giLevelPx * pw)
                          : 0.0;
    vkCmdFillBuffer(cmd, gi_, 28, 4, std::bit_cast<uint32_t>(static_cast<float>(d1)));
    const float eye[3] = {static_cast<float>(p_.frame->eye.x), static_cast<float>(p_.frame->eye.y), static_cast<float>(p_.frame->eye.z)};
    for (int i = 0; i < 3; ++i) vkCmdFillBuffer(cmd, gi_, 52 + 4 * i, 4, std::bit_cast<uint32_t>(eye[i]));
  }
  if (newOnly()) vkCmdFillBuffer(cmd, list(), 4, 4, 1u);                         // texelcache.slang texelFresh
  vkCmdFillBuffer(cmd, list(), VkDeviceSize{workAt()} * 4, 16, 0u);              // the sun's work list
  vkCmdFillBuffer(cmd, list(), (VkDeviceSize{workAt()} + 8 + slots_) * 4, 16, 0u);  // the sky's
  vkCmdFillBuffer(cmd, list(), VkDeviceSize{glassAt()} * 4, 16, 0u);                // the glass's
  vkCmdFillBuffer(cmd, list(), VkDeviceSize{reflectAt()} * 4, 16, 0u);              // the reflections'
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                       0, 1, &mb, 0, nullptr, 0, nullptr);
  // A slot out of view is kept kKeepFrames (a turn back, a roof put back, finds it lit), but
  // not past a change to the world: what it kept may have changed there, and only the texels
  // in view hear of it (the sun's edit boxes, the sky's cut).
  const std::array<uint64_t, 3> worldNow{in_.fieldChanges, in_.blocks,
                                         p_.models->revision()};
  // The insert's misses a frame or two back (giRead_ after GI's counters): the table too full.
  lastMisses_ = giReadMapped_ ? giReadMapped_[kGiHeader] : 0u;
  const bool pressed = lastMisses_ > 0;
  // (Those a job under way may be writing stay: it lists only texels its own frame saw.)
  if (worldNow != keptWorld_) changedAt_ = cacheFrame_;
  const uint32_t jobFrames = in_.aside ? static_cast<uint32_t>(AsyncQueue::kMostFrames) + 1 : 1u;
  const uint32_t keep = cacheFrame_ - changedAt_ < jobFrames ? jobFrames : pressed ? std::max(kPressureKeepFrames, jobFrames) : kKeepFrames;
  keptWorld_ = worldNow;
  // Every slot's claim emptied and every slot aged when the claims' tag comes round, the world
  // changed (keep 1) or the rays restart; else only a slice ages (the claims' tags do the rest).
  const bool fullEvict = (cacheFrame_ & kClaimTagMask) == 0 || keep != kKeepFrames || sunJumped ||
                         slots_ < kEvictSlices * 256 || uint64_t{extent.width} * extent.height >= (1u << 23);
  const uint32_t sliceSlots = fullEvict ? slots_ : slots_ / kEvictSlices;
  const InsertPush ip{extent.width, extent.height, slots_ - 1, cacheFrame_, keep, sunJumped ? 1u : 0u,
                      {8 * slots_, 24 * slots_}, fullEvict ? 1u : 0u,
                      fullEvict ? 0u : (cacheFrame_ % kEvictSlices) * sliceSlots, glassClaimed_ ? 1u : 0u,
                      static_cast<uint32_t>(missAt())};
  const VkDescriptorSet insertSet = sets_->bound(insertSet_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, insertLayout_, 0, 1, &insertSet, 0, nullptr);
  vkCmdPushConstants(cmd, insertLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof ip, &ip);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, evictPipeline_);
  {
    GPU_ZONE("texel: claims cleared");
    vkCmdDispatch(cmd, (sliceSlots + 255) / 256, 1, 1);
  }
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr,
                       0, nullptr);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, insertPipeline_);
  if ((in_.skip & 1024u) == 0) {
    GPU_ZONE("texel: insert");
    vkCmdDispatch(cmd, (extent.width + 15) / 16, (extent.height + 15) / 16, 1);
  }  // a thread a 2 x 2 block; terrain_skip 1024: none
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 2);
}

// 3. Each texel shaded by the pixel that claimed it; then, for the field's
// steps, what they share worked out (their push constants, which run).
void TexelCache::recordShade(VkCommandBuffer cmd) {
  if (!cached_) return;
  const VkExtent2D extent = in_.extent;
  VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  rb.renderPass = shadeRenderPass_;
  rb.framebuffer = shadeFramebuffer_;
  rb.renderArea = {{0, 0}, extent};
  vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
  if ((in_.skip & 2048u) == 0) drawFaces(cmd, shadePipeline, shadeCutPipeline, shadeModelPipeline);  // terrain_skip 2048: no shading
  if (glassClaimed_ && !newOnly()) drawGlass(cmd, glassShadePipeline);  // the glass's claiming pixels: its sun and lights
  vkCmdEndRenderPass(cmd);
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 3);
  // The field's sun, a thread a listed texel (Tier B's field sun only).
  cf_ = CacheFrame{};
  cf_.field = in_.fieldSun && argsPipeline_ && texelPickPipeline_ && workArgsPipeline_ && texelSunPipeline_ && texelBlendPipeline_ &&
              texelSkyPipeline_;
  if (!cf_.field) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 8);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 4);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 5);
    giRan_ = false;
    return;
  }
  const Vec3& s = p_.frame->sunDir;
  SunPush sp{};
  sp.sun[0] = static_cast<float>(p_.frame->sunDir.x);
  sp.sun[1] = static_cast<float>(p_.frame->sunDir.y);
  sp.sun[2] = static_cast<float>(p_.frame->sunDir.z);
  sp.sun[3] = static_cast<float>(p_.frame->skyFloor);
  sp.data = 4 * slots_;
  // The sun store's epoch: on when what the stored sun depends on changed
  // (texelsun.slang sunMain): the field, the sun map, the sun's way.
  // An edit's tiles also go to the pass, so the texels whose way to the
  // sun goes by them are marched again at once (the rest in their slice).
  const Vec3& es = epochSun_;
  if (in_.lighting && (fieldWhole_ || !fieldBoxes_.empty() || p_.sunMap->centre() != epochMapCentre_ || p_.sunMap->side() != epochMapSide_ ||
      s.x * es.x + s.y * es.y + s.z * es.z < kSunStoreCos)) {
    sunEpoch_ = (sunEpoch_ + 1) & 0x7FFFu;
    if (fieldWhole_) fieldEpoch_ = sunEpoch_;
    epochMapCentre_ = p_.sunMap->centre(), epochMapSide_ = p_.sunMap->side(), epochSun_ = s;
  }
  if (fieldBoxes_.size() > kSunEditBoxes) {
    std::array<int, 6> all = fieldBoxes_[0];
    for (const auto& b : fieldBoxes_) {
      for (int a = 0; a < 3; ++a) all[a] = std::min(all[a], b[a]), all[3 + a] = std::max(all[3 + a], b[3 + a]);
    }
    fieldBoxes_ = {all};
  }
  const auto pack = [](int x, int y, int z) {
    return static_cast<uint32_t>(std::clamp(x + 1024, 0, 2047)) | (static_cast<uint32_t>(std::clamp(y + 512, 0, 1023)) << 11) |
           (static_cast<uint32_t>(std::clamp(z + 1024, 0, 2047)) << 21);
  };
  sp.boxCount = static_cast<uint32_t>(fieldBoxes_.size());
  sp.workAt = workAt();
  for (size_t i = 0; i < fieldBoxes_.size(); ++i) {
    const auto& b = fieldBoxes_[i];
    sp.boxes[i][0] = pack(b[0], b[1], b[2]);
    sp.boxes[i][1] = pack(b[3], b[4], b[5]);
  }
  if (in_.lighting) {  // the rays take them now
    fieldWhole_ = false;
    fieldBoxes_.clear();
  }
  sp.frame = lightFrame_;
  sp.drawn = cacheFrame_;
  sp.mask = slots_ - 1;
  sp.epoch = sunEpoch_;
  sp.fieldEpoch = fieldEpoch_;
  sp.skyAt = 12 * slots_;
  sp.tintAt = 16 * slots_;
  sp.lampAt = 17 * slots_;
  sp.slices = static_cast<uint32_t>(sunSlices_) | (static_cast<uint32_t>(skySlices_) << 8);
  const bool gi = p_.frame->gi && giPickPipeline_ && giArgsPipeline_ && giPipeline_ && gi_;
  sp.sunLight = static_cast<float>(p_.frame->sun);
  sp.giMask = giSlots_ - 1;
  sp.giFlags = gi ? 1u | (p_.frame->giView == 1 ? 2u : p_.frame->giView == 2 ? 4u : 0u) |
                        (static_cast<uint32_t>(std::clamp(p_.frame->giSlices, 1, 255)) << 8) | (cascadesNow() ? 8u : 0u)
                  : 0u;
  sp.giStrength = static_cast<float>(p_.frame->giStrength);
  sp.giFloor = static_cast<float>(p_.frame->giFloor);
  sp.giPad = glassAt();
  const bool pbr = p_.frame->pbr && (in_.skip & 8192u) == 0;  // terrain_skip 8192: PBR's maps and highlights
  sp.flags = (p_.frame->skyOcclusion ? 1u : 0u) | (in_.fieldChanges != skyChanges_ ? 2u : 0u) |
             (p_.frame->skyView == 1 ? 4u : p_.frame->skyView == 2 ? 8u : p_.frame->skyView == 3 ? 16u : 0u) |
             (pbr ? 32u | (static_cast<uint32_t>(p_.frame->pbrView <= 3 ? std::max(p_.frame->pbrView, 0) : 0) << 6) : 0u) |
             (pbr && p_.frame->pbrView == 4 ? 256u : 0u) |  // pbr_view mirror (mirrorcommon.slang kMirrorViewFlag)
             (glassLayers_ > 1 ? 512u : 0u) | (glassDispersion_ ? 1024u : 0u) |  // texelgi.slang glassMain
             (static_cast<uint32_t>(std::clamp(p_.frame->glassView, 0, 5)) << 11) |  // glass_view
             (static_cast<uint32_t>(std::clamp(p_.frame->traceView, 0, 4)) << 19) |  // trace_view
             (reflectLobe_ && texelReflectResolvePipeline_ ? 16384u : 0u);         // reflect_rough
  if (in_.lighting) skyChanges_ = in_.fieldChanges;
  cf_.pbr = pbr;
  cf_.gi = gi;
  cf_.mirrors = pbr && p_.mirrors->texels() > 0 && texelMirrorPipeline_;
  cf_.reflect = pbr && texelReflectPipeline_ && (in_.skip & 16384u) == 0;
  cf_.lobe = (sp.flags & 16384u) != 0u && p_.frame->traceView < 2;  // trace_view's hits: a ray a texel, as it is
  cf_.lamps = (!p_.lights->list().empty() || cf_.mirrors || (sp.flags & 256u) != 0u) && texelLampPipeline_;
  if ((in_.skip & (1u | 16u)) == 0) sp.flags |= 32768u;  // the cards shadow the lights (terrain.slang kSkipSpriteShadow, kSkipLampCards)
  if (cf_.lamps) sp.flags |= 65536u;
  if (cf_.reflect) sp.flags |= 131072u;
  if (in_.sparse && in_.aside) sp.flags |= 262144u;
  cf_.glass = pbr && glassClaimed_ && texelGlassPipeline_ && (in_.skip & (16384u | 131072u)) == 0;
  glassTraced_ = cf_.glass;
  std::memcpy(cf_.sunPush.data(), &sp, sizeof sp);
}

// The field's steps bind the kernels' sets and the frame's push constants.
namespace {
void bindSun(VkCommandBuffer cmd, VkPipelineLayout layout, const VkDescriptorSet* sets, const void* push, VkPipeline pipeline) {
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 2, sets, 0, nullptr);
  vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SunPush), push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
}
}  // namespace

// The listed texels' dispatch, the blend's; then the rays' (recordWork) unless they're a job's.
void TexelCache::recordLists(VkCommandBuffer cmd) {
  if (!cached_ || !cf_.field) return;
  const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
  bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), argsPipeline_);
  vkCmdDispatch(cmd, 1, 1, 1);
  if (in_.aside) return;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                       nullptr);
  recordWork(cmd);
}

// The mirror texels' own terms (texelgi.slang mirrorCacheMain), before the lamp
// pass gathers them; and the texels with sun or sky work onto their lists.
void TexelCache::recordWork(VkCommandBuffer cmd) {
  const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
  if (cf_.mirrors) {
    bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelMirrorPipeline_);
    vkCmdDispatch(cmd, (p_.mirrors->texels() + 63) / 64, 1, 1);
  }
  // The texels with sun or sky work onto their lists, then those marched
  // (the sun's and the sky's: other words of the slots, no barrier between them).
  bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelPickPipeline_);
  vkCmdDispatchIndirect(cmd, list(), 16);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                       nullptr);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, workArgsPipeline_);
  vkCmdDispatch(cmd, 1, 1, 1);
}

void TexelCache::recordSun(VkCommandBuffer cmd) {
  if (!cached_ || !cf_.field) return;
  const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
  // Tier A: the sun off the mirrors, traced into the slots it lands on (texelgi.slang mirrorSplatMain;
  // nothing on Tier B, whose lamp pass gathers it). Atomics only: the lamp pass takes what's there.
  if (cf_.mirrors && texelMirrorSplatPipeline_) {
    bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelMirrorSplatPipeline_);
    vkCmdDispatch(cmd, (p_.mirrors->texels() * 4 + 63) / 64, 1, 1);  // texelgi.slang kMirrorSplatRays
  }
  bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelSunPipeline_);
  vkCmdDispatchIndirect(cmd, list(), (VkDeviceSize{workAt()} + 4) * 4);
}

void TexelCache::recordSky(VkCommandBuffer cmd) {
  if (!cached_ || !cf_.field) return;
  const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
  bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelSkyPipeline_);
  vkCmdDispatchIndirect(cmd, list(), (VkDeviceSize{workAt()} + 8 + slots_ + 4) * 4);
}

// The lights (texellamp.slang), every listed texel, while there are any, and the mirror light (or its view).
void TexelCache::recordLamps(VkCommandBuffer cmd) {
  if (!cached_ || !cf_.field || !cf_.lamps) return;
  const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
  bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelLampPipeline_);
  vkCmdDispatchIndirect(cmd, list(), 16);
}

// ... and the glass's listed texels' lights and sun (texellamp.slang glassLampMain), for its draw.
void TexelCache::recordGlassLamps(VkCommandBuffer cmd) {
  if (!cached_ || !cf_.field || !glassClaimed_ || !texelGlassLampPipeline_) return;
  const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
  bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelGlassLampPipeline_);
  vkCmdDispatch(cmd, kGlassMost / 64, 1, 1);
}

// PBR's reflection rays (texelgi.slang reflectMain) and glass's traced view
// (glassMain): beside the sun's, sky's and lights' rays, not after the
// blend. Each is a few long serial chains (a march, the hit lit, a second
// surface; a pane walked), so its time was its latency, stacked after the
// rest; here it overlaps them. What they read where they hit (the texels'
// light words, GI's entries) is then last frame's.
void TexelCache::recordReflect(VkCommandBuffer cmd) {
  if (!cached_ || !cf_.field || !cf_.reflect) return;
  const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
  bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelReflectPipeline_);
  vkCmdDispatchIndirect(cmd, list(), (VkDeviceSize{reflectAt()} + 4) * 4);
}

void TexelCache::recordGlass(VkCommandBuffer cmd) {
  if (!cached_ || !cf_.field || !cf_.glass) return;
  const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
  bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelGlassPipeline_);
  vkCmdDispatch(cmd, 2 * kGlassMost / 64, 1, 1);  // two lanes a texel (texelgi.slang glassMain)
}

// The frame's rays as a job on the compute queue (async_queue.h): the frames
// after it draw on, their blend taking what the last job to end left.
void TexelCache::recordJob(VkCommandBuffer cmd) {
  if (!cached_ || !cf_.field) return;
  inJob_ = true;
  listTaken_ = true;
  recordWork(cmd);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                       nullptr);
  recordSun(cmd);
  recordSky(cmd);
  recordLamps(cmd);
  recordGlassLamps(cmd);
  recordReflect(cmd);
  recordGlass(cmd);
  recordGi(cmd);
  recordResolve(cmd);
  inJob_ = false;
}

// reflect_rough's rays (all fired first) taken with their neighbours' into the kept reflections.
void TexelCache::recordResolve(VkCommandBuffer cmd) {
  if (!cf_.reflect || !cf_.lobe) return;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                       nullptr);
  const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
  bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelReflectResolvePipeline_);
  vkCmdDispatchIndirect(cmd, list(), (VkDeviceSize{reflectAt()} + 8) * 4);
}

// The texels' light put together from what their rays left (this frame's, or the last job's to
// end): each one's shadow blended with its neighbours' (texelsun.slang blendMain).
void TexelCache::recordBlend(VkCommandBuffer cmd) {
  if (!cached_ || !cf_.field) return;
  if (!in_.aside) {
    recordResolve(cmd);
    if (cf_.reflect && cf_.lobe) {
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr,
                           0, nullptr);
    }
  }
  const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
  bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), texelBlendPipeline_);
  vkCmdDispatchIndirect(cmd, list(), 16);
  if (in_.aside) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 5);  // GI's: a job's
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 8);
  giRan_ = cf_.gi;
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 4);
}

// GI's surface cache (texelgi.slang): the entries due listed, then lit,
// after the blend asked for them and wrote the texels' light. Beside the
// main pass (the graph puts the main pass's barrier in before it), so the
// main pass doesn't wait for it: a few of its threads march far, and they'd
// hold the frame up; the next frame's blend reads it. (Its time can't be
// stamped apart: texelcache's GI is ~0, the frame's total says.)
void TexelCache::recordGi(VkCommandBuffer cmd) {
  if (!cached_ || !cf_.field) return;
  if (giRan_) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    const VkDescriptorSet sunSets[2] = {sets_->bound(sets_->kernel), sets_->bound(sets_->smoke)};
    bindSun(cmd, sunLayout_, sunSets, cf_.sunPush.data(), giPickPipeline_);
    if (giLeafPipeline_ && p_.leaves->count() > 0 && p_.leaves->asks()) {
      // The leaves near the player ask for their faces' entries (leaves.slang reads them).
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, giLeafPipeline_);
      vkCmdDispatch(cmd, (p_.leaves->count() + 63) / 64, 1, 1);
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, giPickPipeline_);
    vkCmdDispatch(cmd, (giSlots_ + 255) / 256, 1, 1);
    const bool cascades = cascadesNow();
    if (cascades) {  // the cascade probes due, listed (texelgi.slang casPickMain)
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, casPickPipeline_);
      vkCmdDispatch(cmd, (giSlots_ / 8 + giSlots_ / 32 + 255) / 256, 1, 1);
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, giArgsPipeline_);
    vkCmdDispatch(cmd, 1, 1, 1);
    mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr,
                         0, nullptr);
    if (cascades) {
      // Level 2's probes, then level 1's (which take level 2's past their interval), then the
      // entries (which take level 1's, or level 2's at level 1).
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cas2Pipeline_);
      vkCmdDispatchIndirect(cmd, gi_, 80);
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cas1Pipeline_);
      vkCmdDispatchIndirect(cmd, gi_, 96);
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, giPipeline_);
    vkCmdDispatchIndirect(cmd, gi_, 16);
    if (giLightPipeline_) {  // the settled entries, 4 rays each, 16 a group (header words 29-31)
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, giLightPipeline_);
      vkCmdDispatchIndirect(cmd, gi_, 116);
    }
  }
  if (!inJob_) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 5);
}

// Profiling the terrain's steps: the last frame's times read, the queries
// reset, the frame's start stamped (6; the cache's steps 0-5, the main
// pass's end 7, the blend's end 8). texelcache prints them.
void TexelCache::beginSteps(VkCommandBuffer cmd) {
  // A set of queries for each of the last kRetireFrames frames: the set
  // written that many frames ago is done with, so read before it's reused.
  if (!stepQueries_) {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 9 * kRetireFrames;
    if (vkCreateQueryPool(gpu_->device, &qi, nullptr, &stepQueries_) != VK_SUCCESS) return;
    stepsWritten_ = 0;
  }
  stepBase_ = static_cast<uint32_t>(9 * (stepFrame_++ % kRetireFrames));
  if (stepsWritten_ & (1u << (stepBase_ / 9))) {
    uint64_t t[18] = {};  // each with its availability
    vkGetQueryPoolResults(gpu_->device, stepQueries_, stepBase_, 9, sizeof t, t, 2 * sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    bool ready = true;  // a step not run that frame (no cache) keeps the last times
    for (int i = 0; i < 9; ++i) ready = ready && t[2 * i + 1] != 0;
    auto ms = [&](int a, int b) { return static_cast<double>(t[2 * b] - t[2 * a]) * gpu_->caps.timestampPeriod / 1e6; };
    if (ready) {
      stepMs_[0] = ms(6, 0);
      for (int i = 0; i < 3; ++i) stepMs_[1 + i] = ms(i, i + 1);
      stepMs_[4] = ms(3, 8);  // the sun, the sky, the lights and the blend
      stepMs_[5] = ms(4, 7);
    }
  }
  vkCmdResetQueryPool(cmd, stepQueries_, stepBase_, 9);
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stepQueries_, stepBase_ + 6);
  stepsWritten_ |= 1u << (stepBase_ / 9);
}

void TexelCache::endSteps(VkCommandBuffer cmd) {
  if (stepQueries_) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stepQueries_, stepBase_ + 7);
}

bool TexelCache::cascadesOn() const { return p_.frame->giCascades; }

std::string TexelCache::summary() const {
  if (!wanted_) return "texel cache: off (Tier B and A: the `texelcache` module)";
  return std::format("texel cache: before it {:.2f} ms; keys {:.2f}, insert {:.2f}, shade {:.2f}, sun {:.2f}; the main pass {:.2f}; the visible-texel table, {} slots for {} x {} pixels; {} pixels without a slot lately", stepMs_[0], stepMs_[1], stepMs_[2], stepMs_[3], stepMs_[4], stepMs_[5], slots_, cacheExtent_.width,
                     cacheExtent_.height, lastMisses_);
}

bool TexelCache::giCounts(uint32_t& entries, uint32_t& full, uint32_t& light) const {
  if (!wanted_ || !gi_ || !p_.frame->gi || !giRan_ || !giReadMapped_) return false;
  vmaInvalidateAllocation(gpu_->allocator, giReadMemory_, 0, 4 * 32);
  entries = giReadMapped_[8], full = giReadMapped_[0], light = giReadMapped_[28];
  return true;
}

std::string TexelCache::giSummary() const {
  if (!wanted_ || !gi_) return "gi: off (Tier B and A: the `gi` module, with the texel cache and the field's sun)";
  if (!p_.frame->gi) return "gi: off (`gi 0` or a module it needs is off)";
  if (!giRan_ || !giReadMapped_) return std::format("gi: starting ({} slots)", giSlots_);
  vmaInvalidateAllocation(gpu_->allocator, giReadMemory_, 0, 64);
  const uint32_t* c = giReadMapped_;
  const std::string cascades =
      cascadesNow() ? std::format("cascade probes: level 1 {} of {}, level 2 {} of {}, {} lit a frame, {} asks out of probes", c[18],
                                  giSlots_ / 8, c[19], giSlots_ / 32, c[16] + c[17], c[27])
                    : std::string("cascades off");
  return std::format("gi: {} entries of {} slots ({:.0f}%; levels 0/1/2: {}/{}/{}, level 1 from {:.1f} m), {} lit a frame ({} on 4 rays), "
                     "{} asks out of probes; {} (it runs beside the main pass: `gi 0` against `gi 1` in perf stats is its cost); gi_strength {:.2f}, "
                     "gi_floor {:.2f}, gi_slices {}, gi_level_px {:.0f}",
                     c[8], giSlots_, 100.0 * c[8] / giSlots_, c[1], c[2], c[3], std::bit_cast<float>(c[7]), c[9], c[28], c[10], cascades,
                     p_.frame->giStrength, p_.frame->giFloor, p_.frame->giSlices, p_.frame->giLevelPx);
}

}  // namespace bxbe
