#pragma once

// --- Frame times: the perf graph's numbers (WebBXB tools/perf.js) ---
//
// Split as WebBXB's is: FrameSeries is a plain ring buffer with no drawing,
// so the statistics are tested headless; DevUi::drawPerfGraph draws them.
// The graph's window is a span of TIME (3 s), not a count of frames, so it
// scrolls at the same speed at 60 fps and at 240. A window counts back from
// the NEWEST sample, not the clock, so a stall freezes the picture rather
// than emptying it.
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace bxbe {

struct FrameSummary {
  double last = 0, avg = 0, min = 0, max = 0;
  double low1 = 0;  // "1% low": the fps of the 99th percentile frame
  double p95 = 0;   // ms
  double fps = 0;
  size_t count = 0;
};

class FrameSeries {
 public:
  explicit FrameSeries(size_t capacity = 180, double windowMs = std::numeric_limits<double>::infinity());

  void push(double ms, double t);
  // How many of the newest samples lie inside the window (all, with none).
  size_t count() const;
  // Values and their times, oldest first, inside the window.
  void series(std::vector<double>& v, std::vector<double>& t) const;
  std::vector<double> values() const;
  std::optional<double> newest() const;  // the newest sample's time
  void reset() { count_ = head_ = 0; }
  // Over the newest `last` samples in the window.
  FrameSummary stats(size_t last = SIZE_MAX) const;

 private:
  std::vector<double> samples_, times_;
  double windowMs_;
  size_t count_ = 0, head_ = 0;
};

// Per pixel column, the index of the worst frame whose span overlaps it, or
// -1 where none does. A frame spans (t - ms, t], so a steady run leaves no
// gaps and a hitch is drawn as wide as it lasted; the worst, not the
// average, so one spike among fast frames still shows.
std::vector<int> worstPerColumn(const std::vector<double>& v, const std::vector<double>& t, double end,
                                double windowMs, int columns);

// What limits the frame: "paced" when it took well under its interval to
// make (it waited on vsync), else the larger of the CPU and the GPU (they
// overlap: the CPU records frame N+1 while the GPU draws N).
const char* frameBound(double cpu, double gpu, double made, double interval);

// The graph's series, on one time axis: each frame's interval, its CPU
// sections and its wait (the fence, acquire and present), pushed together so
// they line up index for index; the GPU's time as it's read back, a frame or
// two late, on its own.
class PerfGraph {
 public:
  static constexpr double kWindowMs = 3000;
  static constexpr size_t kCapacity = 8192;  // 3 s at over 2,700 fps
  enum Section { Logic, Ui, Scene, Record, kSections };
  static constexpr std::array<const char*, kSections> kNames{"logic", "ui", "scene", "record"};

  PerfGraph();
  void push(double frameMs, const std::array<double, kSections>& sections, double waitMs, double now);
  void pushGpu(double ms, double now) { gpu.push(ms, now); }

  // Window averages: each section's, their sum (cpu), the wait's and the GPU's (0 without timers).
  struct Averages {
    std::array<double, kSections> sections{};
    double cpu = 0, wait = 0, gpu = 0;
    bool hasGpu = false;
  };
  Averages averages() const;
  // "60 fps, 16.67 ms (1% low 58, max 17.9 ms); logic 0.21, ..." for the console.
  std::string report() const;

  FrameSeries frames;
  std::array<FrameSeries, kSections> sections;
  FrameSeries wait;
  FrameSeries gpu;  // counted, not windowed; cut to the window when drawn
};

}  // namespace bxbe
