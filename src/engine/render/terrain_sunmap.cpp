// --- The sun map: Tier B's far sun shadow (WebBXB core/sunmap.js, gpu/sunmap.js) ---
//
// The field's march carries the sun's shadow as far as the ray stays in the
// field (WebBXB's sunSoftReach); past it this map does: a depth map from the sun, each texel how far along
// the sun (s, metres over a base) the first surface it meets is, 0 nothing.
// Orthographic, square, fitted to the zone, or a window of kFollowHalf round
// the player in a bigger one, its centre snapped to whole texels so a move
// doesn't swim the edges. Drawn again when the sun turns, the world or the
// models change, or the player leaves the middle of the window. The terrain's
// solid and cut-out faces and the models' solid ones, unlifted (a lifted roof
// still shadows); not the leaves (the field's march dims through them).
// shaders/fieldcommon.slang sunMapFar reads it, softened as WebBXB's.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/render/field.h"
#include "engine/render/terrain.h"
#include "engine/world/scale.h"

namespace bxbe {
namespace {

constexpr VkFormat kSunMapFormat = VK_FORMAT_R32_SFLOAT;
constexpr double kFollowHalf = 48;      // metres: the window round the player in a bigger zone
constexpr double kMargin = 1;           // metres round the zone's bounds
constexpr double kTurn = 0.001;         // radians the sun turns before a redraw
constexpr double kFadeStart = 0.97;     // the march's fade starts at this share of the reach (WebBXB's SHADOW_FADE_START)
constexpr uint32_t kMaxSize = 4096;

// shaders/terrain.slang's Params, as terrain.cpp's Push.
struct SunMapPush {
  float rows[4][4];
  float sun[4];  // xyz toward the sun, w the base
  float light[4];
  float debug[4];
  float misc[4];
};
static_assert(sizeof(SunMapPush) == 128);

double dot3(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross3(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
Vec3 unit(const Vec3& v) {
  const double l = std::sqrt(dot3(v, v));
  return l > 0 ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, 1, 0};
}
uint32_t bitsOf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  return u;
}

}  // namespace

// A texel, metres: two of the field's voxels (12.5 cm at BoxBlade's scale),
// near enough the march's that the two halves of a shadow look alike.
static double sunMapTexel(int) { return 2 * fieldLayout().voxelMetres(); }

bool TerrainPass::createSunMap() {
  VkDevice dev = gpu_->device;
  const VkAttachmentDescription attachments[2] = {
      {0, kSunMapFormat, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
       VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {0, depthFormat_, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
       VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL}};
  const VkAttachmentReference colour{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  const VkAttachmentReference depth{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
  VkSubpassDescription sub{};
  sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  sub.colorAttachmentCount = 1;
  sub.pColorAttachments = &colour;
  sub.pDepthStencilAttachment = &depth;
  // After the last frame's reads; before this frame's.
  constexpr VkPipelineStageFlags kReads = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const VkSubpassDependency deps[2] = {
      {VK_SUBPASS_EXTERNAL, 0, kReads,
       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0,
       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, 0},
      {0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, kReads,
       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, 0}};
  VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  rp.attachmentCount = 2;
  rp.pAttachments = attachments;
  rp.subpassCount = 1;
  rp.pSubpasses = &sub;
  rp.dependencyCount = 2;
  rp.pDependencies = deps;
  if (vkCreateRenderPass(dev, &rp, nullptr, &sunMapRenderPass_) != VK_SUCCESS) return false;
  // Nearest, clamped: the shader gathers and blends the texels itself (a depth isn't to be filtered).
  VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = si.minFilter = VK_FILTER_NEAREST;
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  si.maxLod = 0;
  if (vkCreateSampler(dev, &si, nullptr, &sunMapSampler_) != VK_SUCCESS) return false;
  // Its numbers (fieldcommon.slang sunMapParams), updated in the command buffer.
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = sizeof sunMapWords_;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO;
  ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &sunMapParams_, &sunMapParamsMemory_, &info) != VK_SUCCESS) return false;
  sunMapWords_.fill(0);
  std::memcpy(info.pMappedData, sunMapWords_.data(), sizeof sunMapWords_);
  vmaFlushAllocation(gpu_->allocator, sunMapParamsMemory_, 0, VK_WHOLE_SIZE);
  return makeSunMapImage(1);
}

bool TerrainPass::makeSunMapImage(uint32_t size) {
  VkDevice dev = gpu_->device;
  freeSunMapImage(true);
  for (int i = 0; i < 2; ++i) {
    CacheImage& img = i == 0 ? sunMapColour_ : sunMapDepth_;
    const VkFormat format = i == 0 ? kSunMapFormat : depthFormat_;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {size, size, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = i == 0 ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
                      : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(gpu_->allocator, &ci, &ai, &img.image, &img.memory, nullptr) != VK_SUCCESS) {
      log::error("sun map: can't allocate {} x {}", size, size);
      return false;
    }
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {static_cast<VkImageAspectFlags>(i == 0 ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT),
                           0, 1, 0, 1};
    if (vkCreateImageView(dev, &vi, nullptr, &img.view) != VK_SUCCESS) return false;
  }
  const VkImageView views[2] = {sunMapColour_.view, sunMapDepth_.view};
  VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  fb.renderPass = sunMapRenderPass_;
  fb.attachmentCount = 2;
  fb.pAttachments = views;
  fb.width = fb.height = size;
  fb.layers = 1;
  if (vkCreateFramebuffer(dev, &fb, nullptr, &sunMapFramebuffer_) != VK_SUCCESS) return false;
  sunMapSize_ = size;
  sunMapCleared_ = false;  // in its read layout once cleared (recordSunMap)
  writeSunMap();
  return true;
}

void TerrainPass::freeSunMapImage(bool later) {
  VkDevice dev = gpu_->device;
  if (later) {  // a frame in flight may read them: freed a few frames on
    if (sunMapFramebuffer_) retire([dev, fb = sunMapFramebuffer_] { vkDestroyFramebuffer(dev, fb, nullptr); });
    for (CacheImage* img : {&sunMapColour_, &sunMapDepth_}) retireImage(img->image, img->memory, img->view);
  } else {
    if (sunMapFramebuffer_) vkDestroyFramebuffer(dev, sunMapFramebuffer_, nullptr);
    for (CacheImage* img : {&sunMapColour_, &sunMapDepth_}) {
      if (img->view) vkDestroyImageView(dev, img->view, nullptr);
      if (img->image) vmaDestroyImage(gpu_->allocator, img->image, img->memory);
    }
  }
  sunMapFramebuffer_ = VK_NULL_HANDLE;
  for (CacheImage* img : {&sunMapColour_, &sunMapDepth_}) *img = {};
  sunMapSize_ = 0;
}

void TerrainPass::destroySunMap() {
  if (!gpu_) return;
  VkDevice dev = gpu_->device;
  freeSunMapImage();
  if (sunMapParams_) vmaDestroyBuffer(gpu_->allocator, sunMapParams_, sunMapParamsMemory_);
  sunMapParams_ = VK_NULL_HANDLE, sunMapParamsMemory_ = VK_NULL_HANDLE;
  if (sunMapSampler_) vkDestroySampler(dev, sunMapSampler_, nullptr);
  sunMapSampler_ = VK_NULL_HANDLE;
  if (sunMapRenderPass_) vkDestroyRenderPass(dev, sunMapRenderPass_, nullptr);
  sunMapRenderPass_ = VK_NULL_HANDLE;
  for (VkPipeline* p : {&sunMapPipeline_, &sunMapModelPipeline_}) {
    if (*p) vkDestroyPipeline(dev, *p, nullptr);
    *p = VK_NULL_HANDLE;
  }
}

// Bindings 21 and 22 of the draws' set and the sun kernel's.
void TerrainPass::writeSunMap() {
  if (!sunMapColour_.view || !sunMapParams_) return;
  const VkDescriptorImageInfo image{sunMapSampler_, sunMapColour_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  const VkDescriptorBufferInfo buffer{sunMapParams_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w[4] = {};
  uint32_t n = 0;
  for (VkDescriptorSet set : {drawSet_, sunSet_}) {
    if (!set) continue;
    w[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[n].dstSet = set, w[n].dstBinding = 21, w[n].descriptorCount = 1;
    w[n].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, w[n].pImageInfo = &image;
    ++n;
    w[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[n].dstSet = set, w[n].dstBinding = 22, w[n].descriptorCount = 1;
    w[n].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, w[n].pBufferInfo = &buffer;
    ++n;
  }
  vkUpdateDescriptorSets(gpu_->device, n, w, 0, nullptr);
}

void TerrainPass::setSunMap(int side) {
  side = side < 0 ? -1 : std::clamp(side, 0, 8);
  if (side == sunMapSide_) return;
  sunMapSide_ = side;
  sunMapDirty_ = true;
}

// Before anything reads it: cleared once into its read layout, then drawn
// again when stale, and its numbers updated.
void TerrainPass::recordSunMap(VkCommandBuffer cmd) {
  if (!sunMapRenderPass_) return;
  const bool want = fieldSun_ && sunMapSide_ >= 0 && sunMapPipeline_ && indexCount_ > 0;
  const double texel = sunMapTexel(std::max(sunMapSide_, 0));
  // The frame: the sun's plane (right, up) and how far along it (s).
  const Vec3 L = unit(frame_.sunDir);
  const Vec3 hint = std::abs(L.y) > 0.999 ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
  const Vec3 right = unit(cross3(hint, L)), up = cross3(L, right);
  if (want && (meshedRevision_ != sunMapBoundsMesh_ || meshedWorld_ != sunMapWorld_ || modelsBuilt_ != sunMapBoundsModels_)) {
    // The bounds it's fitted to: the mesh's (worked out as it's uploaded) and the models'.
    sunMapLo_ = meshLo_, sunMapHi_ = meshHi_;
    const double unitM = kBlockMetres / kModelUnits;
    for (const ModelBox& m : modelBoxes_) {
      if (m.medium > 0) continue;
      sunMapLo_ = {std::min(sunMapLo_.x, m.min[0] * unitM), std::min(sunMapLo_.y, m.min[1] * unitM),
                   std::min(sunMapLo_.z, m.min[2] * unitM)};
      sunMapHi_ = {std::max(sunMapHi_.x, m.max[0] * unitM), std::max(sunMapHi_.y, m.max[1] * unitM),
                   std::max(sunMapHi_.z, m.max[2] * unitM)};
    }
    sunMapBoundsMesh_ = meshedRevision_, sunMapBoundsModels_ = modelsBuilt_;
  }
  double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
  if (want) {
    const Vec3 b[2] = {sunMapLo_, sunMapHi_};
    for (int c = 0; c < 8; ++c) {
      const Vec3 p{b[c & 1].x, b[(c >> 1) & 1].y, b[(c >> 2) & 1].z};
      const double q[3] = {dot3(p, right), dot3(p, up), dot3(p, L)};
      for (int a = 0; a < 3; ++a) lo[a] = std::min(lo[a], q[a]), hi[a] = std::max(hi[a], q[a]);
    }
  }
  double half = std::max(hi[0] - lo[0], hi[1] - lo[1]) / 2 + kMargin;
  double cr = (lo[0] + hi[0]) / 2, cu = (lo[1] + hi[1]) / 2;
  const bool follow = half > kFollowHalf;
  if (follow) {
    half = kFollowHalf;
    const Vec3 f = frame_.focus ? *frame_.focus : frame_.eye;
    cr = dot3(f, right), cu = dot3(f, up);
  }
  const uint32_t size = want ? std::min<uint32_t>(kMaxSize, static_cast<uint32_t>(std::ceil(2 * half / texel))) : 1;
  half = size * texel / 2;
  // Stale?
  bool redraw = want && (sunMapDirty_ || !sunMapOn_ || size != sunMapSize_ || meshedRevision_ != sunMapMesh_ ||
                         meshedWorld_ != sunMapWorld_ || modelsBuilt_ != sunMapModels_ ||
                         dot3(L, sunMapSun_) < std::cos(kTurn));
  if (want && !redraw && follow) {
    redraw = std::abs(cr - sunMapCentre_[0]) > half / 4 || std::abs(cu - sunMapCentre_[1]) > half / 4;
  }
  if (!want && sunMapOn_) redraw = true;  // only its numbers: off
  if (size != sunMapSize_) {
    if (!makeSunMapImage(size)) {  // the old one retired (a frame in flight may read it): no wait
      sunMapSide_ = -1;
      return;
    }
  }
  if (!redraw && sunMapCleared_) return;
  std::array<uint32_t, kSunMapWords> words{};
  SunMapPush push{};
  if (want && redraw) {
    // Whole texels: the edges stay put as the window moves.
    cr = std::round(cr / texel) * texel, cu = std::round(cu / texel) * texel;
    const double sLo = lo[2] - kMargin, sHi = hi[2] + kMargin, base = sLo - 1;
    const double rows[4][4] = {{right.x / half, right.y / half, right.z / half, -cr / half},
                               {up.x / half, up.y / half, up.z / half, -cu / half},
                               {L.x / (sHi - sLo), L.y / (sHi - sLo), L.z / (sHi - sLo), -sLo / (sHi - sLo)},
                               {0, 0, 0, 1}};
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        push.rows[r][c] = static_cast<float>(rows[r][c]);
        words[r * 4 + c] = bitsOf(push.rows[r][c]);
      }
    }
    push.sun[0] = static_cast<float>(L.x), push.sun[1] = static_cast<float>(L.y), push.sun[2] = static_cast<float>(L.z);
    push.sun[3] = static_cast<float>(base);
    for (int i = 0; i < 4; ++i) words[16 + i] = bitsOf(push.sun[i]);
    words[20] = bitsOf(static_cast<float>(size));
    words[21] = bitsOf(static_cast<float>(texel));
    words[22] = bitsOf(static_cast<float>(half));
    words[23] = 1;
    words[24] = static_cast<uint32_t>(sunMapSide_);
    words[25] = bitsOf(static_cast<float>(kFadeStart));
    words[26] = bitsOf(static_cast<float>(kSunPenumbraCap));
    sunMapSun_ = L;
    sunMapCentre_ = {cr, cu};
    sunMapMesh_ = meshedRevision_, sunMapWorld_ = meshedWorld_, sunMapModels_ = modelsBuilt_;
    sunMapDirty_ = false;
    ++sunMapDraws_;
  }
  sunMapOn_ = want && redraw;
  if (!redraw && sunMapCleared_) return;
  // Its numbers: after the last frame's reads, before this frame's.
  if (redraw || !sunMapCleared_) {
    sunMapWords_ = words;
    VkBufferMemoryBarrier bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    bb.srcQueueFamilyIndex = bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = sunMapParams_;
    bb.size = VK_WHOLE_SIZE;
    bb.srcAccessMask = 0;
    bb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    constexpr VkPipelineStageFlags kReads =
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    vkCmdPipelineBarrier(cmd, kReads, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &bb, 0, nullptr);
    vkCmdUpdateBuffer(cmd, sunMapParams_, 0, sizeof words, words.data());
    bb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kReads, 0, 0, nullptr, 1, &bb, 0, nullptr);
  }
  // The map: cleared to 0 (nothing), the nearest surface to the sun kept.
  VkClearValue clears[2]{};
  clears[1].depthStencil = {0, 0};
  VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  rb.renderPass = sunMapRenderPass_;
  rb.framebuffer = sunMapFramebuffer_;
  rb.renderArea.extent = {sunMapSize_, sunMapSize_};
  rb.clearValueCount = 2;
  rb.pClearValues = clears;
  vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
  if (sunMapOn_) {
    const VkViewport vp{0, 0, static_cast<float>(sunMapSize_), static_cast<float>(sunMapSize_), 0, 1};
    const VkRect2D scissor{{0, 0}, {sunMapSize_, sunMapSize_}};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkDescriptorSet drawSet = bound(drawSet_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &drawSet, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sunMapPipeline_);
    vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof push, &push);
    const VkDeviceSize offset = 0;
    for (const auto& [key, g] : meshGroups_) {
      if (!g.sunMapCount) continue;
      vkCmdBindVertexBuffers(cmd, 0, 1, &g.vertices, &offset);
      vkCmdBindIndexBuffer(cmd, g.indices, 0, VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexed(cmd, g.sunMapCount, 1, 0, 0, 0);
    }
    if (sunMapModelPipeline_ && modelSolidCount_) {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sunMapModelPipeline_);
      vkCmdPushConstants(cmd, layout_, kStages, 0, sizeof push, &push);
      vkCmdDraw(cmd, 6 * modelSolidCount_, 1, 0, 0);
    }
  }
  vkCmdEndRenderPass(cmd);
  sunMapCleared_ = true;
}

std::string TerrainPass::sunMapSummary() const {
  if (sunMapSide_ < 0) return "sun map: off";
  if (!fieldSun_) return "sun map: Tier B only (the field's sun)";
  const double texel = sunMapTexel(sunMapSide_);
  return std::format("sun map: {} x {} ({:.3f} m texels, {:.1f} m across), {}, drawn {} times{}",
                     sunMapSize_, sunMapSize_, texel, sunMapSize_ * texel,
                     sunMapSide_ == 0 ? std::string("hard") : std::format("soft {0} x {0}", sunMapSide_),
                     sunMapDraws_, sunMapOn_ ? "" : " (not on)");
}

}  // namespace bxbe
