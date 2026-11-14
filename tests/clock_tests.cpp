// --- The 60 Hz tick, slower systems, the world clock (WebBXB clock.test.mjs) ---
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "engine/sim/clock.h"

using namespace bxbe;

TEST_CASE("ticks follow real time, not frames") {
  auto run = [](int fps) {
    TickClock c;
    for (int i = 0; i < fps; ++i) c.advance(1.0 / fps);
    return c.tick();
  };
  CHECK(run(30) == 60);
  CHECK(std::abs(run(60) - 60) <= 1);
  CHECK(std::abs(run(144) - 60) <= 1);
  TickClock c;
  c.advance(kTickSeconds * 0.25);
  CHECK(c.tick() == 0);  // a quarter tick: none run
  CHECK(std::abs(c.alpha() - 0.25) < 1e-9);
  CHECK(c.advance(1) == kMaxTicksPerFrame);  // a stall runs only the cap
  CHECK(c.advance(0) == 0);                   // ... and drops the rest
}

TEST_CASE("slower systems spread their phases") {
  CHECK(quietestPhase(2, {}) == 0);
  const SystemPhase half[] = {{2, 0}};
  CHECK(quietestPhase(2, half) == 1);
  CHECK(quietestPhase(4, half) % 2 == 1);
  TickClock c;
  std::map<std::string, std::vector<int64_t>> runs;
  std::map<std::string, double> dts;
  c.every(2, [&](double dt, int64_t t) { runs["half"].push_back(t), dts["half"] = dt; });
  c.every(4, [&](double dt, int64_t t) { runs["quarter"].push_back(t), dts["quarter"] = dt; });
  c.every(6, [&](double dt, int64_t t) { runs["sixth"].push_back(t), dts["sixth"] = dt; });
  c.every(1, [](double, int64_t) {});
  for (int i = 0; i < 120; ++i) c.step();
  CHECK(runs["half"].size() == 60);
  CHECK(runs["quarter"].size() == 30);
  CHECK(runs["sixth"].size() == 20);
  CHECK(std::lround(dts["half"] * 60) == 2);
  CHECK(std::lround(dts["quarter"] * 60) == 4);
  CHECK(std::lround(dts["sixth"] * 60) == 6);
  std::map<int64_t, int> perTick;
  for (const auto& [name, ticks] : runs) {
    for (int64_t t : ticks) ++perTick[t];
  }
  CHECK(std::all_of(perTick.begin(), perTick.end(), [](const auto& p) { return p.second < 3; }));  // never all three
  int extra = 0;
  auto stop = c.every(3, [&](double, int64_t) { ++extra; });
  c.step();
  c.step();
  c.step();
  stop();
  c.step();
  c.step();
  c.step();
  CHECK(extra == 1);  // a removed system stops
}

TEST_CASE("after runs on its tick, chains and cancels") {
  TickClock c;
  std::vector<std::string> seen;
  c.after(3, [&] { seen.push_back(std::to_string(c.tick())); });
  auto cancel = c.after(2, [&] { seen.push_back("cancelled"); });
  c.after(1, [&] { c.after(1, [&] { seen.push_back("chained " + std::to_string(c.tick())); }); });
  cancel();
  for (int i = 0; i < 5; ++i) c.step();
  CHECK(seen == std::vector<std::string>{"chained 2", "3"});
}

TEST_CASE("the world clock: a 48-minute day, rounds of 12 ticks") {
  CHECK(ticksForGameSeconds(1) == 2);
  CHECK(ticksForGameSeconds(60) * kTickSeconds == doctest::Approx(2));
  CHECK(kRoundTicks == 12);
  CHECK(ticksForGameSeconds(60) / kRoundTicks == 10);  // a 1-minute spell is 10 rounds
  CHECK(kDayTicks * kTickSeconds / 60 == doctest::Approx(48));
  WorldClock w(9);
  CHECK(w.hour() == 9);
  for (int64_t i = 0; i < kHourTicks; ++i) w.tick();
  CHECK(w.hour() == 10);
  CHECK(w.hour(0.5) == 10 + 0.5 / kHourTicks);
  w.live = false;
  w.tick();
  CHECK(w.hour() == 10);     // not live: ticks leave it
  CHECK(w.hour(0.5) == 10);  // ... and alpha too
  w.advance(kRoundTicks);
  CHECK(w.ticks() - 10 * kHourTicks == 12);
  w.live = true;
  w.advance(kDayTicks);
  CHECK(w.day() == 1);
  w.setHour(23.5);
  CHECK(w.day() == 1);
  CHECK(w.hour() == 23.5);
  w.running = false;
  w.tick();
  w.advance(kRoundTicks);
  CHECK(w.hour(0.5) == 23.5);  // stopped: nothing moves it
  w.setHour(-1);
  CHECK(w.hour() == 23);
}

TEST_CASE("positions are drawn between their last two ticks") {
  Vec3 p;
  TickSmoothing sm({&p});
  auto frame = [&](double dx, int n, double alpha) {
    sm.restore();
    for (int i = 0; i < n; ++i) {
      sm.capture();
      p.x += dx;
    }
    sm.show(alpha);
    return p.x;
  };
  CHECK(frame(1, 1, 0.25) == 0.25);
  sm.restore();
  CHECK(p.x == 1);                   // restored before the next ticks
  CHECK(frame(1, 0, 0.75) == 0.75);  // no tick this frame: further along the same one
  CHECK(frame(1, 2, 0.5) == 2.5);    // two ticks: between the last two
  p.x = 10;                          // moved outside the ticks
  CHECK(frame(0, 1, 0.5) == 10);     // a jump isn't slid across
}
