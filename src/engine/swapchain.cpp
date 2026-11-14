#include "engine/swapchain.h"

#include <algorithm>

#include "engine/log.h"

namespace bxbe {
namespace {

VkSurfaceFormatKHR chooseFormat(const std::vector<VkSurfaceFormatKHR>& formats) {
  for (VkFormat want : {VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB}) {
    for (const auto& f : formats) {
      if (f.format == want && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return f;
    }
  }
  return formats.front();
}

}  // namespace

bool Swapchain::create(Gpu& gpu, VkSurfaceKHR surface, uint32_t width, uint32_t height) {
  gpu_ = &gpu;
  surface_ = surface;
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

  VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
  for (uint32_t i = 0; i < kFramesInFlight; ++i) {
    if (vkCreateSemaphore(dev, &semInfo, nullptr, &acquired_[i]) != VK_SUCCESS) return false;
    if (vkCreateFence(dev, &fenceInfo, nullptr, &done_[i]) != VK_SUCCESS) return false;
  }
  return build(width, height);
}

bool Swapchain::build(uint32_t width, uint32_t height) {
  VkDevice dev = gpu_->device;
  VkPhysicalDevice pd = gpu_->physical;

  VkSurfaceCapabilitiesKHR caps{};
  vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surface_, &caps);
  uint32_t n = 0;
  vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface_, &n, nullptr);
  std::vector<VkSurfaceFormatKHR> formats(n);
  vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface_, &n, formats.data());
  if (formats.empty()) {
    log::error("the surface offers no formats");
    return false;
  }
  const VkSurfaceFormatKHR format = chooseFormat(formats);

  if (caps.currentExtent.width != UINT32_MAX) {
    extent_ = caps.currentExtent;
  } else {
    extent_.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
    extent_.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
  }
  if (extent_.width == 0 || extent_.height == 0) return true;  // minimised: build on restore

  uint32_t imageCount = caps.minImageCount + 1;
  if (caps.maxImageCount) imageCount = std::min(imageCount, caps.maxImageCount);
  minImageCount_ = std::max(2u, caps.minImageCount);

  VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  if (!(caps.supportedCompositeAlpha & alpha)) {
    for (VkCompositeAlphaFlagBitsKHR a : {VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
                                          VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR}) {
      if (caps.supportedCompositeAlpha & a) {
        alpha = a;
        break;
      }
    }
  }

  VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
  info.surface = surface_;
  info.minImageCount = imageCount;
  info.imageFormat = format.format;
  info.imageColorSpace = format.colorSpace;
  info.imageExtent = extent_;
  info.imageArrayLayers = 1;
  info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  info.preTransform = caps.currentTransform;  // phones: rotation handled by the compositor for now
  info.compositeAlpha = alpha;
  info.presentMode = VK_PRESENT_MODE_FIFO_KHR;  // always there
  info.clipped = VK_TRUE;
  info.oldSwapchain = swapchain_;
  VkSwapchainKHR next = VK_NULL_HANDLE;
  if (VkResult r = vkCreateSwapchainKHR(dev, &info, nullptr, &next); r != VK_SUCCESS) {
    log::error("vkCreateSwapchainKHR failed ({})", static_cast<int>(r));
    return false;
  }
  if (swapchain_) vkDestroySwapchainKHR(dev, swapchain_, nullptr);
  swapchain_ = next;

  if (format.format != format_ || !renderPass_) {
    if (renderPass_) vkDestroyRenderPass(dev, renderPass_, nullptr);
    format_ = format.format;
    colorSpace_ = format.colorSpace;
    VkAttachmentDescription color{};
    color.format = format_;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &ref;
    // The acquire semaphore is waited on at colour output; the layout change
    // and the clear must come after it.
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rp.attachmentCount = 1;
    rp.pAttachments = &color;
    rp.subpassCount = 1;
    rp.pSubpasses = &subpass;
    rp.dependencyCount = 1;
    rp.pDependencies = &dep;
    if (vkCreateRenderPass(dev, &rp, nullptr, &renderPass_) != VK_SUCCESS) return false;
  }

  n = 0;
  vkGetSwapchainImagesKHR(dev, swapchain_, &n, nullptr);
  images_.resize(n);
  vkGetSwapchainImagesKHR(dev, swapchain_, &n, images_.data());
  VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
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
    fb.width = extent_.width;
    fb.height = extent_.height;
    fb.layers = 1;
    VkFramebuffer f = VK_NULL_HANDLE;
    if (vkCreateFramebuffer(dev, &fb, nullptr, &f) != VK_SUCCESS) return false;
    framebuffers_.push_back(f);

    VkSemaphore s = VK_NULL_HANDLE;
    if (vkCreateSemaphore(dev, &semInfo, nullptr, &s) != VK_SUCCESS) return false;
    rendered_.push_back(s);
  }
  log::info("swapchain {}x{}, {} images, format {}", extent_.width, extent_.height, images_.size(),
            static_cast<int>(format_));
  return true;
}

void Swapchain::releaseImages() {
  VkDevice dev = gpu_->device;
  for (VkFramebuffer f : framebuffers_) vkDestroyFramebuffer(dev, f, nullptr);
  for (VkImageView v : views_) vkDestroyImageView(dev, v, nullptr);
  for (VkSemaphore s : rendered_) vkDestroySemaphore(dev, s, nullptr);
  framebuffers_.clear();
  views_.clear();
  rendered_.clear();
  images_.clear();
}

bool Swapchain::recreate(uint32_t width, uint32_t height) {
  vkDeviceWaitIdle(gpu_->device);
  releaseImages();
  return build(width, height);
}

void Swapchain::destroy() {
  if (!gpu_) return;
  VkDevice dev = gpu_->device;
  vkDeviceWaitIdle(dev);
  releaseImages();
  if (swapchain_) vkDestroySwapchainKHR(dev, swapchain_, nullptr);
  if (renderPass_) vkDestroyRenderPass(dev, renderPass_, nullptr);
  for (uint32_t i = 0; i < kFramesInFlight; ++i) {
    if (acquired_[i]) vkDestroySemaphore(dev, acquired_[i], nullptr);
    if (done_[i]) vkDestroyFence(dev, done_[i], nullptr);
  }
  if (pool_) vkDestroyCommandPool(dev, pool_, nullptr);
  swapchain_ = VK_NULL_HANDLE;
  renderPass_ = VK_NULL_HANDLE;
  pool_ = VK_NULL_HANDLE;
  acquired_ = {};
  done_ = {};
  gpu_ = nullptr;
}

Swapchain::Frame Swapchain::draw(const std::array<float, 4>& clear, const PassFn& before, const PassFn& inPass) {
  if (images_.empty()) return Frame::Stale;  // minimised
  VkDevice dev = gpu_->device;
  const uint32_t f = frame_;

  vkWaitForFences(dev, 1, &done_[f], VK_TRUE, UINT64_MAX);
  uint32_t image = 0;
  VkResult r = vkAcquireNextImageKHR(dev, swapchain_, UINT64_MAX, acquired_[f], VK_NULL_HANDLE, &image);
  if (r == VK_ERROR_OUT_OF_DATE_KHR) return Frame::Stale;
  if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
    log::error("vkAcquireNextImageKHR failed ({})", static_cast<int>(r));
    return Frame::Failed;
  }
  vkResetFences(dev, 1, &done_[f]);

  VkCommandBuffer cmd = commands_[f];
  vkResetCommandBuffer(cmd, 0);
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &begin);
  if (before) before(cmd, f);
  VkClearValue value{};
  std::copy(clear.begin(), clear.end(), value.color.float32);
  VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  pass.renderPass = renderPass_;
  pass.framebuffer = framebuffers_[image];
  pass.renderArea.extent = extent_;
  pass.clearValueCount = 1;
  pass.pClearValues = &value;
  vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);
  if (inPass) inPass(cmd, f);
  vkCmdEndRenderPass(cmd);
  vkEndCommandBuffer(cmd);

  const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.waitSemaphoreCount = 1;
  submit.pWaitSemaphores = &acquired_[f];
  submit.pWaitDstStageMask = &waitStage;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  submit.signalSemaphoreCount = 1;
  submit.pSignalSemaphores = &rendered_[image];
  if (VkResult s = vkQueueSubmit(gpu_->queue, 1, &submit, done_[f]); s != VK_SUCCESS) {
    log::error("vkQueueSubmit failed ({})", static_cast<int>(s));
    return Frame::Failed;
  }

  VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
  present.waitSemaphoreCount = 1;
  present.pWaitSemaphores = &rendered_[image];
  present.swapchainCount = 1;
  present.pSwapchains = &swapchain_;
  present.pImageIndices = &image;
  VkResult p = vkQueuePresentKHR(gpu_->queue, &present);
  frame_ = (frame_ + 1) % kFramesInFlight;
  if (p == VK_ERROR_OUT_OF_DATE_KHR || p == VK_SUBOPTIMAL_KHR || r == VK_SUBOPTIMAL_KHR) return Frame::Stale;
  if (p != VK_SUCCESS) {
    log::error("vkQueuePresentKHR failed ({})", static_cast<int>(p));
    return Frame::Failed;
  }
  return Frame::Drawn;
}

}  // namespace bxbe
