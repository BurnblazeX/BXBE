#pragma once
// --- The job system: one pool of worker threads for the engine's CPU work ---
//
// Builds (the field, the box light, the sky, meshing) and wide loops run here
// as small tasks instead of each starting threads of its own. One pool for the
// process, started on first use (or jobs::start), as many workers as the CPU
// has threads less one for the main thread, at most kMaxWorkers.
//
//   jobs::async(fn)              fn on a worker; a std::future of its result.
//   jobs::parallelFor(n, g, fn)  fn(begin, end) over [0, n) in ranges of about
//                                g, the calling thread working too.
//
// Rules:
// - A job never waits on another job's future: with every worker waiting the
//   pool stalls. Inside a job split work with parallelFor, which is safe
//   anywhere (its caller does whatever no worker took).
// - jobs::async's future does NOT wait in its destructor (std::async's does):
//   an owner whose job reads its members waits for it before they go.
// - A job's exception comes back through its future; parallelFor rethrows the
//   first one on its caller once every range has finished.

#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <type_traits>
#include <utility>

namespace bxbe::jobs {

inline constexpr int kMaxWorkers = 31;

// Starts the pool with this many workers (0: the CPU's threads less one, at
// least 1). Does nothing once it runs; it starts itself on first use.
void start(int workers = 0);
// Waits for the queued jobs and joins the workers (at exit; start again after).
void stop();
// The workers (starts the pool).
int workers();
// Whether this thread is one of the pool's.
bool onWorker();
// Jobs queued, not yet taken (for `jobs` and tests).
size_t queued();

// A task on the queue; `front` puts it ahead of the rest (parallelFor's helpers).
void post(std::function<void()> task, bool front = false);

template <class F>
auto async(F&& fn) -> std::future<std::invoke_result_t<std::decay_t<F>>> {
  using R = std::invoke_result_t<std::decay_t<F>>;
  // packaged_task isn't copyable and std::function wants copies: held by pointer.
  auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(fn));
  std::future<R> done = task->get_future();
  post([task] { (*task)(); });
  return done;
}

// fn(begin, end) over [0, n) in ranges of `grain` (0: n split about 4 ways a
// worker). Returns once every range has run. Serial when n fits one range or
// the pool has one worker.
void parallelFor(size_t n, size_t grain, const std::function<void(size_t, size_t)>& fn);

}  // namespace bxbe::jobs
