#include "engine/hitch.h"
#include "engine/framegraph.h"
#include "engine/gpu_zone.h"

#include <SDL3/SDL.h>
#include <tracy/TracyVulkan.hpp>

#include <algorithm>

#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/module.h"

namespace bxbe {

namespace {
tracy::VkCtx* g_gpuTracy = nullptr;  // the graph's, for GPU_ZONE inside its passes
}

bool g_zonesOff = false;
tracy::VkCtx* gpuTracy() { return g_zonesOff ? nullptr : g_gpuTracy; }
GpuZonesOff::GpuZonesOff() { g_zonesOff = true; }
GpuZonesOff::~GpuZonesOff() { g_zonesOff = false; }

// gpu_serial: the render passes are told apart by wrapping volk's begin and end
// (no barrier may go inside one; a zone there stays as it was).
namespace {
bool g_serial = false;
thread_local int g_inRenderPass = 0;
PFN_vkCmdBeginRenderPass g_begin = nullptr;
PFN_vkCmdEndRenderPass g_end = nullptr;
void VKAPI_PTR serialBegin(VkCommandBuffer cmd, const VkRenderPassBeginInfo* info, VkSubpassContents c) {
  ++g_inRenderPass;
  g_begin(cmd, info, c);
}
void VKAPI_PTR serialEnd(VkCommandBuffer cmd) {
  g_end(cmd);
  --g_inRenderPass;
}
}  // namespace

void setGpuSerial(bool on) {
  if (on && !g_begin && vkCmdBeginRenderPass) {
    g_begin = vkCmdBeginRenderPass, g_end = vkCmdEndRenderPass;
    vkCmdBeginRenderPass = serialBegin, vkCmdEndRenderPass = serialEnd;
  }
  g_serial = on;
}

void gpuSerialBarrier(VkCommandBuffer cmd) {
  if (!g_serial || g_inRenderPass > 0) return;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0,
                       nullptr);
}
namespace {

struct AccessInfo {
  VkImageLayout layout;
  VkPipelineStageFlags stage;
  VkAccessFlags access;
  bool write;
};

AccessInfo info(Access a) {
  switch (a) {
    case Access::ComputeWrite:
      return {VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, true};
    case Access::ComputeRead:
      return {VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT, false};
    case Access::ComputeReadWrite:
      return {VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, true};
    case Access::ComputeSample:
      return {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT, false};
    case Access::FragmentSample:
      return {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
              VK_ACCESS_SHADER_READ_BIT, false};
    case Access::ColourWrite:
      return {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, true};
    default:
      return {VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, true};
  }
}

constexpr uint64_t kAverageMs = 500;

}  // namespace

ImageHandle FrameGraph::addImage(std::string name, VkFormat format, VkImageUsageFlags usage) {
  Image img;
  img.name = std::move(name);
  img.format = format;
  img.usage = usage;
  images_.push_back(std::move(img));
  return ImageHandle{static_cast<uint32_t>(images_.size() - 1)};
}

void FrameGraph::addPass(PassDesc pass) { passes_.push_back(std::move(pass)); }

ResourceHandle FrameGraph::addResource(std::string name) {
  resources_.push_back(Resource{std::move(name)});
  return ResourceHandle{static_cast<uint32_t>(resources_.size() - 1)};
}

void FrameGraph::need(Resource& r, const Sync& s, Barrier& b) {
  if (s.write) {
    if (s.shared && r.sharedRun) {  // beside the run's other shared uses
      r.writeStages |= s.stages;
      r.writeAccess |= s.access & (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
      return;
    }
    // After the last writes (and what read since: an execution dependency suffices for those).
    const VkPipelineStageFlags after = r.writeStages | r.readStages;
    if (after) {
      b.src |= after;
      b.srcAccess |= r.writeAccess;
      b.dst |= s.stages;
      b.dstAccess |= s.access;
    }
    r.writeStages = s.stages;
    r.writeAccess = s.access & (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    r.readStages = 0;
    r.visibleStages = 0, r.visibleAccess = 0;
    r.sharedRun = s.shared;
    return;
  }
  r.sharedRun = false;
  if (r.writeStages && ((s.stages & ~r.visibleStages) || (s.access & ~r.visibleAccess))) {
    b.src |= r.writeStages;
    b.srcAccess |= r.writeAccess;
    b.dst |= s.stages;
    b.dstAccess |= s.access;
    r.visibleStages |= s.stages;
    r.visibleAccess |= s.access;
  }
  r.readStages |= s.stages;
}

void FrameGraph::syncPass(VkCommandBuffer cmd, size_t at) {
  const Chosen& c = chosen_[at];
  Barrier b;
  if (!c.fallback) {
    // Beside: the later passes' needs on what's recorded already, before it.
    if (c.pass->beside) {
      std::vector<bool> written(resources_.size(), false);  // by it or a pass between
      for (size_t k = at; k < chosen_.size(); ++k) {
        const Chosen& l = chosen_[k];
        if (l.fallback || l.pass->stage != Stage::Offscreen) continue;
        for (const auto& [h, s] : l.pass->syncs) {
          if (k > at && !s.write && !written[h.index]) need(resources_[h.index], s, b);
        }
        for (const auto& [h, s] : l.pass->syncs) {
          if (s.write) written[h.index] = true;
        }
      }
    }
    for (const auto& [h, s] : c.pass->syncs) need(resources_[h.index], s, b);
  }
  if (!b.src) return;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = b.srcAccess;
  mb.dstAccessMask = b.dstAccess;
  vkCmdPipelineBarrier(cmd, b.src, b.dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

bool FrameGraph::createGpu(Gpu& gpu, uint32_t framesInFlight) {
  gpu_ = &gpu;
  queries_.clear();
  sums_.clear();
  timings_.clear();
  if (gpu.caps.timestampValidBits == 0 || gpu.caps.timestampPeriod <= 0) {
    log::info("frame graph: this queue has no timestamps; no GPU timers");
    return true;
  }
  tickMs_ = static_cast<double>(gpu.caps.timestampPeriod) / 1e6;
  timestampMask_ = gpu.caps.timestampValidBits >= 64 ? ~0ull : (1ull << gpu.caps.timestampValidBits) - 1;
  queryCapacity_ = 2 + 2 * static_cast<uint32_t>(passes_.size());
  queries_.resize(framesInFlight);
  for (FrameQueries& q : queries_) {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = queryCapacity_;
    if (vkCreateQueryPool(gpu.device, &qi, nullptr, &q.pool) != VK_SUCCESS) return false;
  }

  // Tracy's GPU context calibrates with one command buffer of its own.
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;  // Tracy records it more than once
  pi.queueFamilyIndex = gpu.queueFamily;
  VkCommandPool pool = VK_NULL_HANDLE;
  if (vkCreateCommandPool(gpu.device, &pi, nullptr, &pool) == VK_SUCCESS) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(gpu.device, &ai, &cmd) == VK_SUCCESS) {
      tracy_ = TracyVkContext(gpu.physical, gpu.device, gpu.queue, cmd);
      const char name[] = "BXBE";
      TracyVkContextName(tracy_, name, sizeof(name) - 1);
      g_gpuTracy = tracy_;
    }
    vkDestroyCommandPool(gpu.device, pool, nullptr);
  }
  return true;
}

bool FrameGraph::resize(VkExtent2D extent, VkExtent2D target) {
  target_ = target.width && target.height ? target : extent;
  if (extent.width == 0 || extent.height == 0) return true;
  if (extent.width == extent_.width && extent.height == extent_.height && !images_.empty() && images_.front().image) {
    return true;
  }
  vkDeviceWaitIdle(gpu_->device);
  freeImages();
  extent_ = extent;
  for (Image& img : images_) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = img.format;
    ci.extent = {extent.width, extent.height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = img.usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(gpu_->allocator, &ci, &ai, &img.image, &img.allocation, nullptr) != VK_SUCCESS) {
      log::error("frame graph: can't allocate {} ({}x{})", img.name, extent.width, extent.height);
      return false;
    }
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = img.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(gpu_->device, &vi, nullptr, &img.view) != VK_SUCCESS) return false;
    img.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    img.stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    img.access = 0;
  }
  ++imageGeneration_;
  return true;
}

void FrameGraph::freeImages() {
  for (Image& img : images_) {
    if (img.view) vkDestroyImageView(gpu_->device, img.view, nullptr);
    if (img.image) vmaDestroyImage(gpu_->allocator, img.image, img.allocation);
    img.view = VK_NULL_HANDLE;
    img.image = VK_NULL_HANDLE;
    img.allocation = VK_NULL_HANDLE;
  }
  extent_ = {};
}

void FrameGraph::destroyGpu() {
  if (!gpu_) return;
  if (tracy_) TracyVkDestroy(tracy_);
  if (g_gpuTracy == tracy_) g_gpuTracy = nullptr;
  tracy_ = nullptr;
  for (FrameQueries& q : queries_) {
    if (q.pool) vkDestroyQueryPool(gpu_->device, q.pool, nullptr);
  }
  queries_.clear();
  freeImages();
  gpu_ = nullptr;
}

void FrameGraph::transition(VkCommandBuffer cmd, ImageHandle h, Access access) {
  Image& img = images_[h.index];
  const AccessInfo to = info(access);
  const bool readAfterRead = img.layout == to.layout && !to.write &&
                             !(img.access & (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT));
  if (readAfterRead) {
    img.stage |= to.stage;
    img.access |= to.access;
    return;
  }
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = img.access;
  b.dstAccessMask = to.access;
  b.oldLayout = img.layout;
  b.newLayout = to.layout;
  b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img.image;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdPipelineBarrier(cmd, img.stage, to.stage, 0, 0, nullptr, 0, nullptr, 1, &b);
  img.layout = to.layout;
  img.stage = to.stage;
  img.access = to.access;
}

void FrameGraph::readTimers(FrameQueries& q) {
  if (!q.pending || q.written < 2) return;
  q.pending = false;
  std::vector<uint64_t> t(q.written);
  if (vkGetQueryPoolResults(gpu_->device, q.pool, 0, q.written, t.size() * sizeof(uint64_t), t.data(),
                            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
    return;
  }
  auto ms = [&](uint32_t a, uint32_t b) {
    return static_cast<double>(((t[b] & timestampMask_) - (t[a] & timestampMask_)) & timestampMask_) * tickMs_;
  };
  for (size_t i = 0; i < q.names.size(); ++i) {
    auto& [sum, count] = sums_[q.names[i]];
    sum += ms(static_cast<uint32_t>(1 + 2 * i), static_cast<uint32_t>(2 + 2 * i));
    ++count;
  }
  auto& [sum, count] = sums_["gpu"];
  lastGpuMs_ = ms(0, q.written - 1);
  ++gpuFramesRead_;
  sum += lastGpuMs_;
  ++count;
  if (q.timed) order_ = q.names;

  const uint64_t now = SDL_GetTicks();
  if (now - sumsStartMs_ >= kAverageMs && q.timed) {
    timings_.clear();
    for (const std::string& name : order_) {
      const auto& [s, c] = sums_[name];
      if (c) timings_.push_back({name, s / c});
    }
    const auto& [s, c] = sums_["gpu"];
    if (c) timings_.push_back({"gpu", s / c});
    sums_.clear();
    sumsStartMs_ = now;
  }
}

void FrameGraph::runPass(VkCommandBuffer cmd, const Chosen& c, const PassContext& ctx, FrameQueries* q) {
  const uint32_t first = q ? 1 + 2 * static_cast<uint32_t>(q->names.size()) : 0;
  if (q) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, q->pool, first);
    q->names.push_back(c.fallback ? c.pass->name + " (off)" : c.pass->name);
  }
  {
    TracyVkZoneTransient(tracy_, zone, cmd, c.pass->name.c_str(), tracy_ != nullptr);
    (*c.record)(cmd, ctx);
  }
  if (q) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, q->pool, first + 1);
    q->written = first + 2;
  }
}

void FrameGraph::recordOffscreen(VkCommandBuffer cmd, uint32_t frame, double time, const ModuleRegistry& modules) {
  FrameQueries* q = queries_.empty() ? nullptr : &queries_[frame];
  if (q) {
    readTimers(*q);  // this slot's fence has passed, so last time's results are in
    vkCmdResetQueryPool(cmd, q->pool, 0, queryCapacity_);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, q->pool, 0);
    q->names.clear();
    q->written = 1;
    q->timed = frames_++ % kTimedEvery == 0;
    q->pending = true;
  }
  if (tracy_) TracyVkCollect(tracy_, cmd);

  chosen_.clear();
  for (const PassDesc& p : passes_) {
    if (p.module.empty() || modules.active(p.module)) {
      // An offscreen pass's `when` is asked as it comes up (an earlier pass may decide it).
      if (p.stage != Stage::Offscreen && p.when && !p.when()) continue;
      chosen_.push_back({&p, &p.uses, &p.record, false});
    } else if (p.fallback && (!p.fallbackWhen || p.fallbackWhen())) {
      chosen_.push_back({&p, &p.fallbackUses, &p.fallback, true});
    }
  }

  // Each frame starts with its resources synced: what reads last frame's work
  // waits for it itself (a pass's own first barrier), as the frames' order on
  // the one queue lets it.
  for (Resource& r : resources_) r = Resource{std::move(r.name)};
  const PassContext ctx{extent_, time, frame};
  for (size_t i = 0; i < chosen_.size(); ++i) {
    const Chosen& c = chosen_[i];
    if (c.pass->stage != Stage::Offscreen) continue;
    if (!c.fallback && c.pass->when && !c.pass->when()) continue;
    for (const auto& [h, a] : *c.uses) transition(cmd, h, a);
    syncPass(cmd, i);
    HITCH_SCOPE(c.pass->name.c_str());
    runPass(cmd, c, ctx, q && q->timed ? q : nullptr);
  }
  // Barriers can't go inside the render pass: move the swapchain passes'
  // images into place now.
  for (const Chosen& c : chosen_) {
    if (c.pass->stage != Stage::Swapchain) continue;
    for (const auto& [h, a] : *c.uses) transition(cmd, h, a);
  }
  // The swapchain passes share one render pass, timed as one from outside it:
  // a tiled GPU (every phone) runs a render pass's draws together, so a
  // timestamp inside one only marks its start or end (on a Mali, output and
  // devui both read the whole pass), and may cost a split of the pass.
  if (q) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, q->pool, q->written);
    q->names.push_back("output+ui");
    q->swapchainOpen = true;
  }
}

void FrameGraph::recordSwapchain(VkCommandBuffer cmd, uint32_t frame, double time) {
  const PassContext ctx{target_, time, frame};
  for (const Chosen& c : chosen_) {
    if (c.pass->stage == Stage::Swapchain) runPass(cmd, c, ctx, nullptr);
  }
}

void FrameGraph::recordAfterSwapchain(VkCommandBuffer cmd, uint32_t frame) {
  FrameQueries* q = queries_.empty() ? nullptr : &queries_[frame];
  if (!q || !q->swapchainOpen) return;
  q->swapchainOpen = false;
  // The pass's end, which is also the frame's (readTimers: the last query).
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, q->pool, q->written + 1);
  q->written += 2;
}

}  // namespace bxbe
