#pragma once

// --- Game time: the 60 Hz tick and the world clock (WebBXB core/clock.js) ---
//
// The simulation steps in fixed ticks of 1/60 s, whatever the frame rate.
// Each frame hands advance() the real time that passed and it runs as many
// whole ticks as that covers - two at 30 fps, none or one at 144 - so game
// speed never depends on the frame rate. The remainder is alpha, the fraction
// of a tick the frame sits past the last one; moving things are drawn between
// their last two tick positions by it (TickSmoothing).
//
// A frame runs at most kMaxTicksPerFrame (0.1 s): after a stall the backlog
// is dropped, not caught up, or a slow frame would owe more than the next
// could run.
//
// Slower systems run every n ticks, n dividing into 60, and are handed
// dt = n / 60. Each takes the phase within its n that collides least with the
// slower systems already there, so a half-, a quarter- and a sixth-rate
// system don't all land on tick 0.
//
// The world clock is game time: the hour, how long a spell lasts. It counts
// ticks too but isn't the tick: in explore it advances one a tick, in battle
// it holds still and each round adds kRoundTicks.
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "engine/vec.h"

namespace bxbe {

inline constexpr int kTickRate = 60;
inline constexpr double kTickSeconds = 1.0 / kTickRate;
inline constexpr int kMaxTicksPerFrame = 6;

// A 48-minute day: 2 s a game minute, 30x real time; a game second is 2 ticks.
inline constexpr int kDayRealMinutes = 48;
inline constexpr int64_t kDayTicks = int64_t{kDayRealMinutes} * 60 * kTickRate;  // 172,800
inline constexpr int64_t kHourTicks = kDayTicks / 24;                          // 7,200
inline constexpr double kGameSecondsPerTick = 86400.0 / kDayTicks;             // 0.5
inline int64_t ticksForGameSeconds(double s) { return static_cast<int64_t>(std::floor(s / kGameSecondsPerTick + 0.5)); }
// A D&D round is 6 s of game time.
inline constexpr int64_t kRoundTicks = 12;

struct SystemPhase {
  int n = 1;
  int phase = 0;
};
// The phase in 0..n-1 the systems already scheduled share least. Two systems
// meet when their phases agree modulo gcd(n, m), each meeting weighted by how
// often the other runs. Every-tick systems meet every phase alike.
int quietestPhase(int n, std::span<const SystemPhase> systems);

class TickClock {
 public:
  using SystemFn = std::function<void(double dt, int64_t tick)>;

  // fn(dt, tick) every n ticks, at the quietest phase unless one is given.
  // Returns a function that removes it.
  std::function<void()> every(int n, SystemFn fn, int phase = -1);
  // fn() once, `ticks` ticks from now (at least the next). Returns a cancel.
  std::function<void()> after(double ticks, std::function<void()> fn);

  void step();
  // Real seconds since the last frame; returns how many ticks ran.
  int advance(double seconds);

  int64_t tick() const { return tick_; }
  // 0..1: how far this frame is past the last tick.
  double alpha() const { return acc_ / kTickSeconds; }

 private:
  struct System {
    SystemPhase when;
    SystemFn fn;
  };
  struct Timer {
    int64_t at;
    std::function<void()> fn;
  };
  int64_t tick_ = 0;
  double acc_ = 0;
  std::vector<std::shared_ptr<System>> systems_;
  std::vector<std::shared_ptr<Timer>> timers_;
};

// Game time in ticks, hours running 0-24.
//   live     advances with the tick (explore), or only by advance() (a battle's rounds)
//   running  whether game time passes at all; stopped, neither moves it (the day cycle off)
class WorldClock {
 public:
  explicit WorldClock(double startHour = 0) : ticks_(static_cast<int64_t>(std::floor(startHour * kHourTicks + 0.5))) {}

  bool live = true;
  bool running = true;

  int64_t ticks() const { return ticks_; }
  int64_t day() const { return floorDiv(ticks_, kDayTicks); }
  // alpha: the tick clock's, so a running clock reads smoothly between ticks.
  double hour(double alpha = 0) const;
  void tick() {
    if (live && running) ++ticks_;
  }
  void advance(int64_t n) {
    if (running) ticks_ += n;
  }
  // To that hour of the current day.
  void setHour(double h);

 private:
  static int64_t floorDiv(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
  int64_t ticks_;
};

// Positions moved by the ticks, drawn between their last two tick values. Per frame:
//   restore()     before the ticks: each back to where the last tick left it
//   capture()     at the start of each tick: that tick's starting point
//   show(alpha)   after the ticks: drawn alpha of the way from the last tick's start to its end
// Something else may move a position between frames (a teleport): restore()
// sees it isn't where show() put it and takes the new place as both ends, so
// it jumps there rather than sliding.
class TickSmoothing {
 public:
  explicit TickSmoothing(std::vector<Vec3*> positions);
  void restore();
  void capture();
  void show(double alpha);

 private:
  struct Item {
    Vec3* p;
    Vec3 prev, cur, shown;
  };
  std::vector<Item> items_;
};

}  // namespace bxbe
