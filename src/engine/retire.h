#pragma once
// --- Freeing what a frame in flight may still read, without waiting ---
//
// A GPU resource replaced while frames in flight may read it is handed here
// and freed kFrames frames on, once their fences have passed: no
// vkDeviceWaitIdle in play. One queue for the engine (Gpu::retire); the
// renderer ticks it once a frame before recording. Frees run in the order
// they were added (a view before its image, an AS before its buffer).

#include <cstdint>
#include <functional>
#include <iterator>
#include <utility>
#include <vector>

namespace bxbe {

class RetireQueue {
 public:
  // The frames in flight (rendertarget.h kFramesInFlight, 2), those a job on the
  // compute queue may overlap (async_queue.h kMostFrames, 8) and room over.
  static constexpr uint64_t kFrames = 11;

  void add(std::function<void()> free) { list_.push_back({std::move(free), frame_ + kFrames}); }
  // A frame begun: what was retired kFrames ago freed.
  void tick() {
    ++frame_;
    run(false);
  }
  // Everything freed now: only once the device is idle.
  void flush() { run(true); }
  size_t size() const { return list_.size(); }

 private:
  void run(bool all) {
    size_t n = 0;
    while (n < list_.size() && (all || list_[n].at <= frame_)) ++n;
    // Moved out first: a free may retire more (they wait their turn).
    std::vector<Entry> due(std::make_move_iterator(list_.begin()), std::make_move_iterator(list_.begin() + n));
    list_.erase(list_.begin(), list_.begin() + n);
    for (Entry& e : due) e.free();
  }
  struct Entry {
    std::function<void()> free;
    uint64_t at = 0;
  };
  std::vector<Entry> list_;
  uint64_t frame_ = 0;
};

}  // namespace bxbe
