#pragma once

// --- Telling Android how long frames take (ADPF performance hints) ---
//
// A phone's governors set its clocks by how busy the CPU and GPU look. A game
// held to vsync looks half idle, so with no finger on the screen (no touch
// boost) the GPU settles where a frame takes just over the refresh, and vsync
// halves the frame rate (Mali-G615: 60 fps standing still, 120 with a finger
// down). A hint session gives the system the frame's target and each frame's
// CPU and GPU time, and it raises the clocks to meet it. API 33 for CPU time,
// 35 for GPU time; looked up at run time (the APK runs from 28). Elsewhere,
// or without the API, nothing happens.
#include <cstdint>
#include <string>

namespace bxbe {

class PerfHint {
 public:
  ~PerfHint();
  // On the thread that runs the frames; target: the refresh period.
  bool start(double targetMs);
  void stop();
  void setTarget(double targetMs);
  // One frame's work: its CPU time (waits left out) and the GPU's, from startNs (steady clock).
  void report(double cpuMs, double gpuMs, int64_t startNs);
  bool active() const { return session_ != nullptr; }
  std::string describe() const;
  // Asks the display for this frame rate on an ANativeWindow (API 30): the
  // vendor's frame governor (MediaTek FPSGO) aims its clocks at it.
  static bool requestFrameRate(void* nativeWindow, float hz);

 private:
  void* session_ = nullptr;
  bool gpu_ = false;  // GPU time reported too (API 35)
  double targetMs_ = 0;
};

}  // namespace bxbe
