#pragma once
// --- The GPU's second queue: long compute work beside the frames ---
//
// A compute-only queue family's queue, where the device has one. A job is
// recorded with a frame (begin, between that frame's own commands), starts
// once the frame's commands are done (a semaphore the frame signals) and runs
// on beside the next frames' drawing: the rays' latency (a march is a few
// hundred memory reads in a row) no longer adds to every frame. One job at a
// time: a frame that finds it still running goes without. What a job reads and
// writes is its caller's to keep apart from the frames it overlaps: at most
// kMostFrames - 1 after its own.
#include <volk.h>

#include <cstdint>

namespace bxbe {

class AsyncQueue {
 public:
  // A job has ended before the frame this many after its own is recorded: what it reads is kept
  // that long (retire.h kFrames, the texel cache's slots). Frames much shorter than a job overlap many.
  static constexpr uint64_t kMostFrames = 8;

  bool create(VkDevice device, uint32_t family, uint32_t queueIndex = 0);
  void destroy();
  bool ready() const { return queue_ != VK_NULL_HANDLE; }

  // A frame's recording begins: whether the last job has ended (waits for one kMostFrames old).
  void frame();
  bool idle() const { return !running_; }
  // This frame's job: its command buffer, or null while the last one runs.
  VkCommandBuffer begin();
  // For the frame's submit to signal, when it has a job; null otherwise.
  VkSemaphore semaphore() const { return recording_ ? start_ : VK_NULL_HANDLE; }
  // After the frame's submit: the job's.
  bool submit();
  void wait();  // for the job running, if there's one

  uint64_t jobs() const { return jobs_; }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkFence done_ = VK_NULL_HANDLE;
  VkSemaphore start_ = VK_NULL_HANDLE;
  bool recording_ = false, running_ = false;
  uint64_t frame_ = 0, jobFrame_ = 0, jobs_ = 0;
};

}  // namespace bxbe
