#include "engine/swapchain.h"

#include <algorithm>

#include "engine/gpu.h"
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
  surface_ = surface;
  if (!createFrames(gpu)) return false;
  VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  for (VkSemaphore& s : acquired_) {
    if (vkCreateSemaphore(gpu.device, &semInfo, nullptr, &s) != VK_SUCCESS) return false;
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
  canCapture_ = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;

  VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
  info.surface = surface_;
  info.minImageCount = imageCount;
  info.imageFormat = format.format;
  info.imageColorSpace = format.colorSpace;
  info.imageExtent = extent_;
  info.imageArrayLayers = 1;
  info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (canCapture_ ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
  info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  // Phones: a landscape picture on a portrait panel. Left to the compositor,
  // turning it costs the GPU about half a millisecond a frame (Mali-G615), so
  // a quarter or three-quarter turn is pre-rotated: the images are the
  // panel's way up and the output pass and dev UI draw into them turned
  // (quarterTurns). Anything else (a half turn) is left to the compositor,
  // which then calls every frame suboptimal: no reason to rebuild.
  const VkSurfaceTransformFlagBitsKHR t = caps.currentTransform;
  const bool turnable = (t == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR || t == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR) &&
                        (caps.supportedTransforms & t);
  const bool identity = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) != 0;
  info.preTransform = turnable ? t : identity ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : t;
  quarterTurns_ = turnable ? (t == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ? 1 : 3) : 0;
  // The picture is the screen's way up (the surface may give its size the panel's).
  if (turnable && extent_.width < extent_.height) std::swap(extent_.width, extent_.height);
  info.imageExtent = imageExtent();
  compositorRotates_ = info.preTransform != caps.currentTransform;
  info.compositeAlpha = alpha;
  presentMode_ = VK_PRESENT_MODE_FIFO_KHR;
  std::vector<VkPresentModeKHR> modes;
  if (!vsync_) {
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface_, &n, nullptr);
    modes.resize(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface_, &n, modes.data());
    // IMMEDIATE first: in a desktop window the compositor can pace MAILBOX to
    // the refresh (NVIDIA on Windows held it at 240 on a 240 Hz screen).
    // Phones rarely have IMMEDIATE; they get MAILBOX.
    for (VkPresentModeKHR want : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR}) {
      if (std::find(modes.begin(), modes.end(), want) != modes.end()) {
        presentMode_ = want;
        break;
      }
    }
  }
  info.presentMode = presentMode_;
  info.clipped = VK_TRUE;
  info.oldSwapchain = swapchain_;
  VkSwapchainKHR next = VK_NULL_HANDLE;
  if (VkResult r = vkCreateSwapchainKHR(dev, &info, nullptr, &next); r != VK_SUCCESS) {
    log::error("vkCreateSwapchainKHR failed ({})", static_cast<int>(r));
    return false;
  }
  if (swapchain_) vkDestroySwapchainKHR(dev, swapchain_, nullptr);
  swapchain_ = next;

  if (!buildRenderPass(format.format, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)) return false;

  n = 0;
  vkGetSwapchainImagesKHR(dev, swapchain_, &n, nullptr);
  images_.resize(n);
  vkGetSwapchainImagesKHR(dev, swapchain_, &n, images_.data());
  if (!buildFramebuffers()) return false;
  VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  for (size_t i = 0; i < images_.size(); ++i) {
    VkSemaphore s = VK_NULL_HANDLE;
    if (vkCreateSemaphore(dev, &semInfo, nullptr, &s) != VK_SUCCESS) return false;
    rendered_.push_back(s);
  }
  log::info("swapchain {}x{}, {} images, format {}, {}{}", extent_.width, extent_.height, images_.size(),
            static_cast<int>(format_), presentModeName(), quarterTurns_ ? std::format(", pre-rotated {} deg", 90 * quarterTurns_) : "");
  if (!vsync_) {
    std::string offered;
    for (VkPresentModeKHR m : modes) {
      offered += m == VK_PRESENT_MODE_IMMEDIATE_KHR  ? " immediate"
                 : m == VK_PRESENT_MODE_MAILBOX_KHR  ? " mailbox"
                 : m == VK_PRESENT_MODE_FIFO_KHR     ? " fifo"
                 : m == VK_PRESENT_MODE_FIFO_RELAXED_KHR ? " fifo-relaxed"
                                                     : " other";
    }
    log::info("  present modes offered:{}", offered);
  }
  return true;
}

void Swapchain::releaseImages() {
  releaseFramebuffers();
  for (VkSemaphore s : rendered_) vkDestroySemaphore(gpu_->device, s, nullptr);
  rendered_.clear();
  images_.clear();
}

bool Swapchain::recreate(uint32_t width, uint32_t height) {
  vkDeviceWaitIdle(gpu_->device);
  releaseImages();
  return build(width, height);
}

void Swapchain::setSurface(VkSurfaceKHR surface) {
  vkDeviceWaitIdle(gpu_->device);
  releaseImages();
  if (swapchain_) vkDestroySwapchainKHR(gpu_->device, swapchain_, nullptr);
  swapchain_ = VK_NULL_HANDLE;
  surface_ = surface;
}

void Swapchain::destroyOwn() {
  VkDevice dev = gpu_->device;
  for (VkSemaphore s : rendered_) vkDestroySemaphore(dev, s, nullptr);
  rendered_.clear();
  if (swapchain_) vkDestroySwapchainKHR(dev, swapchain_, nullptr);
  swapchain_ = VK_NULL_HANDLE;
  for (VkSemaphore& s : acquired_) {
    if (s) vkDestroySemaphore(dev, s, nullptr);
    s = VK_NULL_HANDLE;
  }
}

const char* Swapchain::presentModeName() const {
  switch (presentMode_) {
    case VK_PRESENT_MODE_MAILBOX_KHR: return "uncapped (mailbox)";
    case VK_PRESENT_MODE_IMMEDIATE_KHR: return "uncapped (immediate)";
    default: return vsync_ ? "vsync" : "vsync (the device can't go uncapped)";
  }
}

RenderTarget::Acquired Swapchain::acquire(uint32_t frame) {
  Acquired a;
  VkResult r = vkAcquireNextImageKHR(gpu_->device, swapchain_, UINT64_MAX, acquired_[frame], VK_NULL_HANDLE, &a.image);
  if (r == VK_ERROR_OUT_OF_DATE_KHR) {
    a.result = Frame::Stale;
  } else if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
    log::error("vkAcquireNextImageKHR failed ({})", static_cast<int>(r));
    a.result = Frame::Failed;
  } else {
    a.suboptimal = r == VK_SUBOPTIMAL_KHR && !compositorRotates_;
    a.wait = acquired_[frame];
    a.signal = rendered_[a.image];
  }
  return a;
}

RenderTarget::Frame Swapchain::present(uint32_t image) {
  VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
  present.waitSemaphoreCount = 1;
  present.pWaitSemaphores = &rendered_[image];
  present.swapchainCount = 1;
  present.pSwapchains = &swapchain_;
  present.pImageIndices = &image;
  const VkResult p = vkQueuePresentKHR(gpu_->queue, &present);
  if (p == VK_SUBOPTIMAL_KHR) return compositorRotates_ ? Frame::Drawn : Frame::Stale;
  if (p == VK_ERROR_OUT_OF_DATE_KHR) return Frame::Stale;
  if (p != VK_SUCCESS) {
    log::error("vkQueuePresentKHR failed ({})", static_cast<int>(p));
    return Frame::Failed;
  }
  return Frame::Drawn;
}

}  // namespace bxbe
