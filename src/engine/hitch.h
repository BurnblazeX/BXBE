#pragma once

// --- Hitch probes: a scope that logs itself when it runs long ---
//
// `HITCH_SCOPE("field: upload");` at the top of a block logs "hitch: frame
// 1862: field: upload 104.2 ms" when the block took longer than the cvar
// hitch_ms (0, off). For finding which call a stutter is in (a window moving,
// a field landing): cheap enough to leave on the per-frame paths. A slow GPU
// frame shows as the next use of its slot waiting ("draw: the frame's fence").
#include <chrono>
#include <cstdint>

#include "engine/log.h"

namespace bxbe {

inline double g_hitchMs = 0;
inline uint64_t g_hitchFrame = 0;  // the frame loop counts it, for the log

class HitchScope {
 public:
  explicit HitchScope(const char* name) : name_(name), start_(g_hitchMs > 0 ? Clock::now() : Clock::time_point{}) {}
  ~HitchScope() {
    if (g_hitchMs <= 0 || start_ == Clock::time_point{}) return;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
    if (ms >= g_hitchMs) log::warn("hitch: frame {}: {} {:.1f} ms", g_hitchFrame, name_, ms);
  }
  HitchScope(const HitchScope&) = delete;
  HitchScope& operator=(const HitchScope&) = delete;

 private:
  using Clock = std::chrono::steady_clock;
  const char* name_;
  Clock::time_point start_;
};

#define BXBE_HITCH_CAT2(a, b) a##b
#define BXBE_HITCH_CAT(a, b) BXBE_HITCH_CAT2(a, b)
#define HITCH_SCOPE(name) ::bxbe::HitchScope BXBE_HITCH_CAT(hitchScope_, __LINE__)(name)

}  // namespace bxbe
