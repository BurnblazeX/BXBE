#pragma once
// --- Descriptor sets written any time, with no wait for the frames in flight ---
//
// The sets the frames bind: each written as a master (never bound, so it can
// be written whenever) and copied into the copy of the frame's slot as the
// frame first binds it (so what the recording writes before then is in).
// kCopies slots: the one written was last bound two frames before any in flight.
// A job on the compute queue (async_queue.h) has a copy of its own (job): the
// master's, but for the buffers the frames after it write over, which it reads
// from copies taken as it was recorded.
#include <volk.h>

#include <array>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bxbe {

class DescriptorCopies {
 public:
  static constexpr int kCopies = 4;  // the frames' three, the job's
  static constexpr int kFrames = 3;
  // A master and its copies, from a pool with room for them.
  bool add(VkDevice device, VkDescriptorPool pool, VkDescriptorSetLayout layout, VkDescriptorSet master,
           const VkDescriptorSetLayoutBinding* bindings, uint32_t count);
  // A frame's recording begins: its number.
  void begin(uint64_t frame) { frame_ = frame; }
  // While a job is recorded: bound() gives the job's copy, with these buffers in place of the master's.
  struct Swap {
    VkDescriptorSet master = VK_NULL_HANDLE;
    uint32_t binding = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
  };
  void job(std::vector<Swap> swaps) { job_ = true, swaps_ = std::move(swaps), ++jobs_; }
  void jobEnd() { job_ = false, swaps_.clear(); }
  // This frame's copy of a master (the master itself when it has none).
  VkDescriptorSet bound(VkDescriptorSet master);
  void clear() { copies_.clear(); }  // their pools destroyed

 private:
  struct Copies {
    std::array<VkDescriptorSet, kCopies> copy{};
    std::vector<std::pair<uint32_t, uint32_t>> bindings;  // binding, count
    uint64_t syncedAt = 0;  // the frame it was last copied for
    uint64_t jobAt = 0;     // the job
  };
  VkDevice device_ = VK_NULL_HANDLE;
  std::unordered_map<VkDescriptorSet, Copies> copies_;
  uint64_t frame_ = 0, jobs_ = 0;
  bool job_ = false;
  std::vector<Swap> swaps_;
};

}  // namespace bxbe
