#include "engine/async_queue.h"

#include "engine/log.h"

namespace bxbe {

bool AsyncQueue::create(VkDevice device, uint32_t family, uint32_t queueIndex) {
  device_ = device;
  vkGetDeviceQueue(device, family, queueIndex, &queue_);
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pi.queueFamilyIndex = family;
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  const VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  const VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  bool ok = queue_ && vkCreateCommandPool(device, &pi, nullptr, &pool_) == VK_SUCCESS;
  ai.commandPool = pool_;
  ok = ok && vkAllocateCommandBuffers(device, &ai, &cmd_) == VK_SUCCESS && vkCreateFence(device, &fi, nullptr, &done_) == VK_SUCCESS &&
       vkCreateSemaphore(device, &si, nullptr, &start_) == VK_SUCCESS;
  if (!ok) {
    log::warn("the GPU's compute queue couldn't be set up: the rays run with the frame");
    destroy();
  }
  return ok;
}

void AsyncQueue::destroy() {
  if (!device_) return;
  wait();
  if (start_) vkDestroySemaphore(device_, start_, nullptr);
  if (done_) vkDestroyFence(device_, done_, nullptr);
  if (pool_) vkDestroyCommandPool(device_, pool_, nullptr);
  *this = AsyncQueue{};
}

void AsyncQueue::wait() {
  if (!running_) return;
  vkWaitForFences(device_, 1, &done_, VK_TRUE, UINT64_MAX);
  running_ = false;
}

void AsyncQueue::frame() {
  ++frame_;
  if (!running_) return;
  if (frame_ - jobFrame_ >= kMostFrames) wait();
  else if (vkGetFenceStatus(device_, done_) == VK_SUCCESS) running_ = false;
}

VkCommandBuffer AsyncQueue::begin() {
  if (!queue_ || running_ || recording_) return VK_NULL_HANDLE;
  vkResetCommandBuffer(cmd_, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(cmd_, &bi) != VK_SUCCESS) return VK_NULL_HANDLE;
  recording_ = true;
  jobFrame_ = frame_;
  return cmd_;
}

bool AsyncQueue::submit() {
  if (!recording_) return true;
  recording_ = false;
  vkEndCommandBuffer(cmd_);
  vkResetFences(device_, 1, &done_);
  const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.waitSemaphoreCount = 1;
  si.pWaitSemaphores = &start_;
  si.pWaitDstStageMask = &stage;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  if (VkResult r = vkQueueSubmit(queue_, 1, &si, done_); r != VK_SUCCESS) {
    log::error("the compute queue's vkQueueSubmit failed ({})", static_cast<int>(r));
    return false;
  }
  running_ = true;
  ++jobs_;
  return true;
}

}  // namespace bxbe
