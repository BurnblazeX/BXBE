#include "engine/hitch.h"
#include "engine/rendertarget.h"

#include <tracy/Tracy.hpp>
#include <stb_image_write.h>

#include <algorithm>
#include <chrono>
#include <format>
#include <fstream>

#include "engine/gpu.h"
#include "engine/log.h"

namespace bxbe {

bool RenderTarget::createFrames(Gpu& gpu) {
  gpu_ = &gpu;
  VkDevice dev = gpu.device;
  VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  poolInfo.queueFamilyIndex = gpu.queueFamily;
  if (vkCreateCommandPool(dev, &poolInfo, nullptr, &pool_) != VK_SUCCESS) return false;
  VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  alloc.commandPool = pool_;
  alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc.commandBufferCount = kFramesInFlight;
  if (vkAllocateCommandBuffers(dev, &alloc, commands_.data()) != VK_SUCCESS) return false;
  VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
  for (VkFence& f : done_) {
    if (vkCreateFence(dev, &fenceInfo, nullptr, &f) != VK_SUCCESS) return false;
  }
  return true;
}

bool RenderTarget::buildRenderPass(VkFormat format, VkImageLayout finalLayout) {
  if (renderPass_ && format == format_ && finalLayout == finalLayout_) return true;
  VkDevice dev = gpu_->device;
  if (renderPass_) vkDestroyRenderPass(dev, renderPass_, nullptr);
  format_ = format;
  finalLayout_ = finalLayout;

  VkAttachmentDescription color{};
  color.format = format_;
  color.samples = VK_SAMPLE_COUNT_1_BIT;
  color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  color.finalLayout = finalLayout_;
  VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  VkSubpassDescription subpass{};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = 1;
  subpass.pColorAttachments = &ref;
  // The acquire semaphore is waited on at colour output, and the last frame
  // may still be writing this image (offscreen) or copying it (a
  // screenshot): the clear comes after all of them.
  VkSubpassDependency dep{};
  dep.srcSubpass = VK_SUBPASS_EXTERNAL;
  dep.dstSubpass = 0;
  dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
  dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  rp.attachmentCount = 1;
  rp.pAttachments = &color;
  rp.subpassCount = 1;
  rp.pSubpasses = &subpass;
  // ... and on to a screenshot's copy (the target's last layout is a transition at the pass's end).
  VkSubpassDependency out{};
  out.srcSubpass = 0;
  out.dstSubpass = VK_SUBPASS_EXTERNAL;
  out.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  out.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  out.dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
  out.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  const VkSubpassDependency both[2] = {dep, out};
  rp.dependencyCount = 2;
  rp.pDependencies = both;
  return vkCreateRenderPass(dev, &rp, nullptr, &renderPass_) == VK_SUCCESS;
}

bool RenderTarget::buildFramebuffers() {
  VkDevice dev = gpu_->device;
  for (VkImage image : images_) {
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format_;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView v = VK_NULL_HANDLE;
    if (vkCreateImageView(dev, &view, nullptr, &v) != VK_SUCCESS) return false;
    views_.push_back(v);

    VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fb.renderPass = renderPass_;
    fb.attachmentCount = 1;
    fb.pAttachments = &v;
    fb.width = imageExtent().width;
    fb.height = imageExtent().height;
    fb.layers = 1;
    VkFramebuffer f = VK_NULL_HANDLE;
    if (vkCreateFramebuffer(dev, &fb, nullptr, &f) != VK_SUCCESS) return false;
    framebuffers_.push_back(f);
  }
  return true;
}

void RenderTarget::releaseFramebuffers() {
  VkDevice dev = gpu_->device;
  for (VkFramebuffer f : framebuffers_) vkDestroyFramebuffer(dev, f, nullptr);
  for (VkImageView v : views_) vkDestroyImageView(dev, v, nullptr);
  framebuffers_.clear();
  views_.clear();
}

void RenderTarget::destroy() {
  if (!gpu_) return;
  VkDevice dev = gpu_->device;
  vkDeviceWaitIdle(dev);
  if (!captures_.empty() && captures_.front().recorded) finishCapture();
  for (Capture& c : captures_) {
    if (c.done) c.done(false, "the frame was never drawn: the renderer stopped first");
  }
  captures_.clear();
  releaseFramebuffers();
  destroyOwn();
  images_.clear();
  if (renderPass_) vkDestroyRenderPass(dev, renderPass_, nullptr);
  for (VkFence& f : done_) {
    if (f) vkDestroyFence(dev, f, nullptr);
    f = VK_NULL_HANDLE;
  }
  if (pool_) vkDestroyCommandPool(dev, pool_, nullptr);
  renderPass_ = VK_NULL_HANDLE;
  pool_ = VK_NULL_HANDLE;
  format_ = VK_FORMAT_UNDEFINED;
  gpu_ = nullptr;
}

RenderTarget::Frame RenderTarget::draw(const std::array<float, 4>& clear, const PassFn& before, const PassFn& inPass,
                                       const PassFn& after) {
  if (images_.empty()) return Frame::Stale;  // minimised
  VkDevice dev = gpu_->device;
  const uint32_t f = frame_;
  using Clock = std::chrono::steady_clock;
  const auto msSince = [](Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
  };

  auto waited = Clock::now();
  {
    ZoneScopedN("draw: the frame's fence");
    HITCH_SCOPE("draw: the frame's fence");
    vkWaitForFences(dev, 1, &done_[f], VK_TRUE, UINT64_MAX);
  }
  waitMs_ = msSince(waited);
  if (!captures_.empty() && captures_.front().recorded && captures_.front().frame == f) finishCapture();
  waited = Clock::now();
  Acquired a;
  {
    ZoneScopedN("draw: acquire");
    HITCH_SCOPE("draw: acquire");
    a = acquire(f);
  }
  waitMs_ += msSince(waited);
  if (a.result != Frame::Drawn) return a.result;
  vkResetFences(dev, 1, &done_[f]);

  VkCommandBuffer cmd = commands_[f];
  {
    ZoneScopedN("draw: record");
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);
    if (before) before(cmd, f);
    VkClearValue value{};
    std::copy(clear.begin(), clear.end(), value.color.float32);
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = renderPass_;
    pass.framebuffer = framebuffers_[a.image];
    pass.renderArea.extent = imageExtent();
    pass.clearValueCount = 1;
    pass.pClearValues = &value;
    vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);
    if (inPass) inPass(cmd, f);
    vkCmdEndRenderPass(cmd);
    if (after) after(cmd, f);
    if (!captures_.empty() && !captures_.front().recorded) recordCapture(cmd, f, a.image);
    vkEndCommandBuffer(cmd);
  }

  const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.waitSemaphoreCount = a.wait ? 1u : 0u;
  submit.pWaitSemaphores = &a.wait;
  submit.pWaitDstStageMask = &waitStage;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  VkSemaphore signals[2];
  if (a.signal) signals[submit.signalSemaphoreCount++] = a.signal;
  if (VkSemaphore job = gpu_->async.semaphore()) signals[submit.signalSemaphoreCount++] = job;  // this frame's job on the compute queue
  submit.pSignalSemaphores = signals;
  VkResult submitted;
  {
    ZoneScopedN("draw: submit");
    HITCH_SCOPE("draw: submit");
    submitted = vkQueueSubmit(gpu_->queue, 1, &submit, done_[f]);
  }
  if (VkResult s = submitted; s != VK_SUCCESS) {
    log::error("vkQueueSubmit failed ({})", static_cast<int>(s));
    return Frame::Failed;
  }
  if (!gpu_->async.submit()) return Frame::Failed;
  frame_ = (frame_ + 1) % kFramesInFlight;
  waited = Clock::now();
  Frame p;
  {
    ZoneScopedN("draw: present");
    HITCH_SCOPE("draw: present");
    p = present(a.image);
  }
  waitMs_ += msSince(waited);
  return p == Frame::Drawn && a.suboptimal ? Frame::Stale : p;
}

// --- Screenshots ---

void RenderTarget::requestCapture(std::filesystem::path file, CaptureDone done) {
  if (!canCapture_) {
    if (done) done(false, "this target's images can't be copied (no transfer-source use on this surface)");
    return;
  }
  Capture c;
  c.file = std::move(file);
  c.done = std::move(done);
  captures_.push_back(std::move(c));
}

void RenderTarget::recordCapture(VkCommandBuffer cmd, uint32_t frame, uint32_t image) {
  Capture& c = captures_.front();
  c.extent = imageExtent();
  c.turns = quarterTurns_;
  c.format = format_;
  c.frame = frame;

  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = static_cast<VkDeviceSize>(c.extent.width) * c.extent.height * 4;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
  ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
  if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &c.buffer, &c.allocation, nullptr) != VK_SUCCESS) {
    if (c.done) c.done(false, "no memory for the screenshot");
    captures_.pop_front();
    return;
  }

  const VkImage img = images_[image];
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b.oldLayout = finalLayout_;
  b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                       nullptr, 0, nullptr, 1, &b);
  VkBufferImageCopy region{};
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageExtent = {c.extent.width, c.extent.height, 1};
  vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, c.buffer, 1, &region);
  if (finalLayout_ != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
    b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b.dstAccessMask = 0;
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.newLayout = finalLayout_;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
  }
  c.recorded = true;
}

void RenderTarget::finishCapture() {
  Capture c = std::move(captures_.front());
  captures_.pop_front();
  std::string error;
  void* data = nullptr;
  bool ok = vmaMapMemory(gpu_->allocator, c.allocation, &data) == VK_SUCCESS;
  if (ok) {
    vmaInvalidateAllocation(gpu_->allocator, c.allocation, 0, VK_WHOLE_SIZE);
    std::error_code ec;
    if (c.file.has_parent_path()) std::filesystem::create_directories(c.file.parent_path(), ec);
    // A pre-rotated image turned back: logical (x, y) is image (h - 1 - y, x) a quarter on, (y, w - 1 - x) three.
    const uint32_t iw = c.extent.width, ih = c.extent.height;
    const uint32_t* src = static_cast<const uint32_t*>(data);
    std::vector<uint32_t> turned;
    if (c.turns % 2) {
      const uint32_t w = ih, h = iw;  // the picture's
      turned.resize(static_cast<size_t>(w) * h);
      for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
          const uint32_t bx = c.turns == 1 ? iw - 1 - y : y, by = c.turns == 1 ? x : ih - 1 - x;
          turned[static_cast<size_t>(y) * w + x] = src[static_cast<size_t>(by) * iw + bx];
        }
      }
      c.extent = {w, h};
    }
    ok = writePng(c.file, turned.empty() ? static_cast<const uint8_t*>(data) : reinterpret_cast<const uint8_t*>(turned.data()),
                  c.extent.width, c.extent.height, c.extent.width * 4, c.format, &error);
    vmaUnmapMemory(gpu_->allocator, c.allocation);
  } else {
    error = "couldn't read the screenshot back";
  }
  vmaDestroyBuffer(gpu_->allocator, c.buffer, c.allocation);
  const std::string message = ok ? std::format("saved {} ({}x{})", c.file.string(), c.extent.width, c.extent.height)
                                 : std::format("screenshot failed: {}", error);
  if (c.done) c.done(ok, message);
}

void RenderTarget::pollCaptures() {
  if (captures_.empty() || !captures_.front().recorded) return;
  if (vkGetFenceStatus(gpu_->device, done_[captures_.front().frame]) == VK_SUCCESS) finishCapture();
}

bool writePng(const std::filesystem::path& file, const uint8_t* pixels, uint32_t width, uint32_t height,
              uint32_t rowBytes, VkFormat format, std::string* error) {
  bool bgra = false;
  switch (format) {
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM: bgra = true; break;
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_R8G8B8A8_UNORM: break;
    default:
      if (error) *error = std::format("can't save format {} as PNG", static_cast<int>(format));
      return false;
  }
  std::vector<uint8_t> rgba(static_cast<size_t>(width) * height * 4);
  for (uint32_t y = 0; y < height; ++y) {
    const uint8_t* src = pixels + static_cast<size_t>(y) * rowBytes;
    uint8_t* dst = rgba.data() + static_cast<size_t>(y) * width * 4;
    for (uint32_t x = 0; x < width; ++x) {
      dst[4 * x + 0] = src[4 * x + (bgra ? 2 : 0)];
      dst[4 * x + 1] = src[4 * x + 1];
      dst[4 * x + 2] = src[4 * x + (bgra ? 0 : 2)];
      dst[4 * x + 3] = 255;  // the frame is opaque, whatever the alpha holds
    }
  }
  std::ofstream out(file, std::ios::binary | std::ios::trunc);
  if (!out) {
    if (error) *error = std::format("can't write {}", file.string());
    return false;
  }
  auto sink = [](void* context, void* data, int size) {
    static_cast<std::ofstream*>(context)->write(static_cast<const char*>(data), size);
  };
  const int ok = stbi_write_png_to_func(sink, &out, static_cast<int>(width), static_cast<int>(height), 4, rgba.data(),
                                        static_cast<int>(width * 4));
  if (!ok || !out) {
    if (error) *error = std::format("writing {} failed", file.string());
    return false;
  }
  return true;
}

}  // namespace bxbe
