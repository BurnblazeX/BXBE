// --- The perf graph's numbers, against WebBXB's tools/perf.test.mjs ---
#include <doctest/doctest.h>

#include <algorithm>

#include "engine/perf.h"

using namespace bxbe;

namespace {

std::string joined(const std::vector<double>& v) {
  std::string s;
  for (double x : v) s += (s.empty() ? "" : ",") + std::to_string(static_cast<int>(x));
  return s;
}

// fps * 5 frames at that rate, in a 3 s window.
FrameSeries windowed(int fps) {
  FrameSeries w(8192, PerfGraph::kWindowMs);
  for (int i = 1; i <= fps * 5; ++i) w.push(1000.0 / fps, i * 1000.0 / fps);
  return w;
}

}  // namespace

TEST_CASE("perf: the ring buffer keeps the newest samples, oldest first") {
  FrameSeries s(4);
  CHECK(s.count() == 0);
  CHECK(s.stats().fps == 0);
  for (int i = 1; i <= 3; ++i) s.push(10.0 * i, i);
  CHECK(joined(s.values()) == "10,20,30");
  s.push(40, 4);
  s.push(50, 5);
  CHECK(s.count() == 4);
  CHECK(joined(s.values()) == "20,30,40,50");
  s.reset();
  CHECK(s.count() == 0);
  CHECK(s.stats().max == 0);
}

TEST_CASE("perf: statistics, and a hitch doesn't set the graph's scale") {
  FrameSeries t(100);
  int i = 0;
  for (double ms : {16.0, 16.0, 16.0, 16.0, 32.0}) t.push(ms, ++i);
  const FrameSummary st = t.stats();
  CHECK(st.last == 32);
  CHECK(st.min == 16);
  CHECK(st.max == 32);
  CHECK(st.avg == doctest::Approx((16 * 4 + 32) / 5.0));
  CHECK(st.fps == doctest::Approx(1000 / st.avg));
  CHECK(st.low1 <= st.fps);
  CHECK(st.p95 >= st.avg);

  FrameSeries h(100);
  for (int k = 0; k < 99; ++k) h.push(16, k);
  h.push(4560, 99);  // a rebuild, not a frame
  CHECK(h.stats().max == 4560);
  CHECK(h.stats().p95 < 100);

  FrameSeries g(8192);
  for (int k = 0; k < 1000; ++k) g.push(k < 900 ? 10 : 2, k);
  CHECK(g.stats(100).count == 100);
  CHECK(g.stats(100).avg == doctest::Approx(2));
  CHECK(g.stats().count == 1000);
}

TEST_CASE("perf: the window is a span of time") {
  CHECK(windowed(60).count() == 181);  // both ends
  CHECK(windowed(240).count() == 721);
  CHECK(windowed(240).stats().fps == doctest::Approx(240).epsilon(1e-3));
  FrameSeries stall(8192, PerfGraph::kWindowMs);
  for (int i = 1; i <= 600; ++i) stall.push(16.7, i * 16.7);
  CHECK(stall.count() == 180);  // a stall freezes the picture, it doesn't empty it
  CHECK(*stall.newest() == doctest::Approx(600 * 16.7));
  FrameSeries hitch(8192, PerfGraph::kWindowMs);
  hitch.push(16, 1000);
  hitch.push(4000, 5000);
  hitch.push(16, 5016);
  CHECK(hitch.count() == 2);
}

TEST_CASE("perf: columns show the worst frame over their time") {
  constexpr int W = 240;
  std::vector<double> v, t;
  for (int i = 1; i <= 180; ++i) {
    v.push_back(i == 90 ? 50 : 16.7);
    t.push_back(i * 16.7);
  }
  const std::vector<int> cols = worstPerColumn(v, t, t.back(), PerfGraph::kWindowMs, W);
  CHECK(std::all_of(cols.begin() + 1, cols.end(), [](int i) { return i >= 0; }));
  const auto spike = std::count_if(cols.begin(), cols.end(), [&](int i) { return i >= 0 && v[i] == 50; });
  CHECK((spike == 4 || spike == 5));  // 12.5 ms a column
  CHECK(cols[W - 1] == 179);

  std::vector<double> fast, ft;
  for (int i = 1; i <= 720; ++i) {
    fast.push_back(i == 400 ? 30 : 4.17);
    ft.push_back(i * 4.17);
  }
  const std::vector<int> fcols = worstPerColumn(fast, ft, ft.back(), PerfGraph::kWindowMs, W);
  CHECK(std::any_of(fcols.begin(), fcols.end(), [&](int i) { return i >= 0 && fast[i] == 30; }));
  const std::vector<int> longer = worstPerColumn({4000}, {5000}, 5000, PerfGraph::kWindowMs, W);
  CHECK(std::all_of(longer.begin(), longer.end(), [](int i) { return i == 0; }));
}

TEST_CASE("perf: what bounds the frame") {
  CHECK(std::string(frameBound(3, 4, 4.1, 4.1)) == "gpu-bound");
  CHECK(std::string(frameBound(5, 4, 5.2, 5.2)) == "cpu-bound");
  CHECK(std::string(frameBound(3, 4, 6, 16.7)) == "paced");
  CHECK(std::string(frameBound(3, 4, 0, 16.7)) == "gpu-bound");
}

TEST_CASE("perf: the graph's series line up, and the GPU's is cut to the window") {
  PerfGraph g;
  for (int i = 1; i <= 400; ++i) g.push(16.7, {1, 2, 3, 4}, 6, i * 16.7);
  g.pushGpu(99, 10);  // long before the window
  g.pushGpu(5, 400 * 16.7);
  const PerfGraph::Averages a = g.averages();
  CHECK(g.frames.count() == g.sections[PerfGraph::Record].count());
  CHECK(a.cpu == doctest::Approx(10));
  CHECK(a.wait == doctest::Approx(6));
  CHECK(a.hasGpu);
  CHECK(a.gpu == doctest::Approx(5));
  CHECK(g.report().find("60 fps") == 0);
}
