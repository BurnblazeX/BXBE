#include "engine/perf.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace bxbe {

FrameSeries::FrameSeries(size_t capacity, double windowMs)
    : samples_(capacity), times_(capacity), windowMs_(windowMs) {}

void FrameSeries::push(double ms, double t) {
  samples_[head_] = ms;
  times_[head_] = t;
  head_ = (head_ + 1) % samples_.size();
  if (count_ < samples_.size()) ++count_;
}

size_t FrameSeries::count() const {
  if (count_ == 0 || !std::isfinite(windowMs_)) return count_;
  const size_t cap = samples_.size();
  const double newest = times_[(head_ + cap - 1) % cap];
  size_t n = 0;
  while (n < count_ && newest - times_[(head_ + 2 * cap - 1 - n) % cap] <= windowMs_) ++n;
  return n;
}

void FrameSeries::series(std::vector<double>& v, std::vector<double>& t) const {
  const size_t n = count(), cap = samples_.size();
  v.resize(n);
  t.resize(n);
  const size_t start = (head_ + cap - n) % cap;
  for (size_t i = 0; i < n; ++i) {
    v[i] = samples_[(start + i) % cap];
    t[i] = times_[(start + i) % cap];
  }
}

std::vector<double> FrameSeries::values() const {
  std::vector<double> v, t;
  series(v, t);
  return v;
}

std::optional<double> FrameSeries::newest() const {
  if (!count_) return std::nullopt;
  return times_[(head_ + samples_.size() - 1) % samples_.size()];
}

FrameSummary FrameSeries::stats(size_t last) const {
  std::vector<double> all = values();
  if (all.size() > last) all.erase(all.begin(), all.end() - static_cast<std::ptrdiff_t>(last));
  FrameSummary s;
  if (all.empty()) return s;
  double sum = 0;
  s.min = all.front();
  s.max = all.front();
  for (double v : all) {
    sum += v;
    s.min = std::min(s.min, v);
    s.max = std::max(s.max, v);
  }
  s.last = all.back();
  s.count = all.size();
  s.avg = sum / static_cast<double>(all.size());
  std::sort(all.begin(), all.end());
  auto at = [&](double q) {
    return all[std::min(all.size() - 1, static_cast<size_t>(std::floor(static_cast<double>(all.size()) * q)))];
  };
  const double p99 = at(0.99);
  s.p95 = at(0.95);
  s.low1 = p99 > 0 ? 1000 / p99 : 0;
  s.fps = s.avg > 0 ? 1000 / s.avg : 0;
  return s;
}

std::vector<int> worstPerColumn(const std::vector<double>& v, const std::vector<double>& t, double end,
                                double windowMs, int columns) {
  std::vector<int> out(static_cast<size_t>(std::max(columns, 0)), -1);
  const double start = end - windowMs, colMs = windowMs / columns;
  for (size_t i = 0; i < v.size(); ++i) {
    const int c0 = std::max(0, static_cast<int>(std::floor((t[i] - v[i] - start) / colMs)));
    const int c1 = std::min(columns - 1, static_cast<int>(std::floor((t[i] - start) / colMs)));
    for (int c = c0; c <= c1; ++c) {
      int& o = out[static_cast<size_t>(c)];
      if (o < 0 || v[i] > v[static_cast<size_t>(o)]) o = static_cast<int>(i);
    }
  }
  return out;
}

const char* frameBound(double cpu, double gpu, double made, double interval) {
  constexpr double kPacedSlack = 0.85;
  if (made > 0 && made < interval * kPacedSlack) return "paced";
  return gpu > cpu ? "gpu-bound" : "cpu-bound";
}

PerfGraph::PerfGraph()
    : frames(kCapacity, kWindowMs),
      sections{FrameSeries(kCapacity, kWindowMs), FrameSeries(kCapacity, kWindowMs), FrameSeries(kCapacity, kWindowMs),
               FrameSeries(kCapacity, kWindowMs)},
      wait(kCapacity, kWindowMs),
      gpu(kCapacity) {}

void PerfGraph::push(double frameMs, const std::array<double, kSections>& s, double waitMs, double now) {
  frames.push(frameMs, now);
  for (size_t i = 0; i < kSections; ++i) sections[i].push(s[i], now);
  wait.push(waitMs, now);
}

PerfGraph::Averages PerfGraph::averages() const {
  Averages a;
  auto avg = [](const std::vector<double>& v) {
    double sum = 0;
    for (double x : v) sum += x;
    return v.empty() ? 0.0 : sum / static_cast<double>(v.size());
  };
  for (size_t i = 0; i < kSections; ++i) {
    a.sections[i] = avg(sections[i].values());
    a.cpu += a.sections[i];
  }
  a.wait = avg(wait.values());
  if (const auto end = frames.newest()) {
    std::vector<double> v, t, kept;
    gpu.series(v, t);
    for (size_t i = 0; i < v.size(); ++i) {
      if (t[i] >= *end - kWindowMs) kept.push_back(v[i]);
    }
    a.hasGpu = !kept.empty();
    a.gpu = avg(kept);
  }
  return a;
}

std::string PerfGraph::report() const {
  const FrameSummary s = frames.stats();
  const Averages a = averages();
  std::string out = std::format("{:.0f} fps, {:.2f} ms (1% low {:.0f}, max {:.1f} ms) over {} frames;", s.fps, s.avg,
                                s.low1, s.max, s.count);
  for (size_t i = 0; i < kSections; ++i) out += std::format(" {} {:.2f}", kNames[i], a.sections[i]);
  out += std::format(", cpu {:.2f}, wait {:.2f}", a.cpu, a.wait);
  out += a.hasGpu ? std::format(", gpu {:.2f}; {}", a.gpu, frameBound(a.cpu, a.gpu, a.cpu + a.gpu, s.avg))
                  : std::string(", gpu n/a");
  return out;
}

}  // namespace bxbe
