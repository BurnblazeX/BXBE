#include "engine/sim/clock.h"

#include <algorithm>
#include <limits>
#include <numeric>

namespace bxbe {

int quietestPhase(int n, std::span<const SystemPhase> systems) {
  int best = 0;
  double bestLoad = std::numeric_limits<double>::infinity();
  for (int p = 0; p < n; ++p) {
    double load = 0;
    for (const SystemPhase& s : systems) {
      if (s.n == 1) continue;
      if ((p - s.phase) % std::gcd(n, s.n) == 0) load += 1.0 / s.n;
    }
    if (load < bestLoad) {
      best = p;
      bestLoad = load;
    }
  }
  return best;
}

std::function<void()> TickClock::every(int n, SystemFn fn, int phase) {
  if (n < 1) n = 1;
  if (phase < 0) {
    std::vector<SystemPhase> phases;
    for (const auto& s : systems_) phases.push_back(s->when);
    phase = quietestPhase(n, phases);
  }
  auto s = std::make_shared<System>(System{{n, phase % n}, std::move(fn)});
  systems_.push_back(s);
  std::weak_ptr<System> weak = s;
  return [this, weak] {
    if (auto locked = weak.lock()) std::erase(systems_, locked);
  };
}

std::function<void()> TickClock::after(double ticks, std::function<void()> fn) {
  auto t = std::make_shared<Timer>(Timer{tick_ + std::max<int64_t>(1, static_cast<int64_t>(std::floor(ticks + 0.5))),
                                         std::move(fn)});
  timers_.push_back(t);
  std::weak_ptr<Timer> weak = t;
  return [weak] {
    if (auto locked = weak.lock()) locked->fn = nullptr;
  };
}

void TickClock::step() {
  ++tick_;
  // A copy: a system may remove itself, or another, as it runs.
  const auto systems = systems_;
  for (const auto& s : systems) {
    if (tick_ % s->when.n == s->when.phase) s->fn(s->when.n * kTickSeconds, tick_);
  }
  if (!timers_.empty()) {
    // Taken out before they run: one may schedule another.
    std::vector<std::shared_ptr<Timer>> due;
    std::erase_if(timers_, [&](const auto& t) {
      if (t->at > tick_) return false;
      due.push_back(t);
      return true;
    });
    for (const auto& t : due) {
      if (t->fn) t->fn();
    }
  }
}

int TickClock::advance(double seconds) {
  acc_ += std::max(0.0, seconds);
  int n = 0;
  while (acc_ >= kTickSeconds && n < kMaxTicksPerFrame) {
    step();
    acc_ -= kTickSeconds;
    ++n;
  }
  // Past the cap: the whole ticks still owed are dropped, the fraction kept.
  if (acc_ >= kTickSeconds) acc_ = std::fmod(acc_, kTickSeconds);
  return n;
}

double WorldClock::hour(double alpha) const {
  const double t = static_cast<double>(ticks_) + (live && running ? alpha : 0);
  return (t - std::floor(t / kDayTicks) * kDayTicks) / kHourTicks;
}

void WorldClock::setHour(double h) {
  const double hh = std::fmod(std::fmod(h, 24) + 24, 24);
  ticks_ = floorDiv(ticks_, kDayTicks) * kDayTicks + static_cast<int64_t>(std::floor(hh * kHourTicks + 0.5));
}

TickSmoothing::TickSmoothing(std::vector<Vec3*> positions) {
  for (Vec3* p : positions) items_.push_back({p, *p, *p, *p});
}

void TickSmoothing::restore() {
  for (Item& it : items_) {
    if (*it.p == it.shown) {
      *it.p = it.cur;
    } else {
      it.cur = *it.p;
      it.prev = *it.p;
    }
    it.shown = it.cur;  // so a second restore is harmless
  }
}

void TickSmoothing::capture() {
  for (Item& it : items_) it.prev = *it.p;
}

void TickSmoothing::show(double alpha) {
  for (Item& it : items_) {
    it.cur = *it.p;
    it.p->x = it.prev.x + (it.cur.x - it.prev.x) * alpha;
    it.p->y = it.prev.y + (it.cur.y - it.prev.y) * alpha;
    it.p->z = it.prev.z + (it.cur.z - it.prev.z) * alpha;
    it.shown = *it.p;
  }
}

}  // namespace bxbe
