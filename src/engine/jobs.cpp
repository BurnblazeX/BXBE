// --- The job system (jobs.h) ---
#include "engine/jobs.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace bxbe::jobs {
namespace {

thread_local bool tOnWorker = false;

class Pool {
 public:
  ~Pool() { stop(); }

  void start(int count) {
    std::lock_guard lock(mutex_);
    if (!threads_.empty()) return;
    if (count <= 0) count = static_cast<int>(std::thread::hardware_concurrency()) - 1;
    count = std::clamp(count, 1, kMaxWorkers);
    stopping_ = false;
    for (int i = 0; i < count; ++i) threads_.emplace_back([this] { run(); });
    count_.store(count);
  }

  void stop() {
    std::vector<std::thread> threads;
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      threads.swap(threads_);
    }
    wake_.notify_all();
    for (std::thread& t : threads) t.join();
    count_.store(0);
  }

  int workers() {
    if (count_.load() == 0) start(0);
    return count_.load();
  }

  size_t queued() {
    std::lock_guard lock(mutex_);
    return tasks_.size();
  }

  void post(std::function<void()> task, bool front) {
    if (count_.load() == 0) start(0);
    {
      std::lock_guard lock(mutex_);
      if (front) tasks_.push_front(std::move(task));
      else tasks_.push_back(std::move(task));
    }
    wake_.notify_one();
  }

 private:
  // Takes tasks until stopped and the queue is empty (the queued ones still run).
  void run() {
    tOnWorker = true;
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
        if (tasks_.empty()) return;
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }
      task();  // async's packaged_task keeps its own exception; parallelFor's helpers catch theirs
    }
  }

  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<std::function<void()>> tasks_;
  std::vector<std::thread> threads_;
  std::atomic<int> count_{0};
  bool stopping_ = false;
};

Pool& pool() {
  static Pool p;
  return p;
}

// One parallelFor: the ranges handed out by `next`; `active` counts the
// threads inside run(). Helpers hold it shared: one that starts after the
// loop ended finds nothing left and never touches fn.
struct Loop {
  std::atomic<size_t> next{0};
  size_t n = 0, grain = 1;
  std::atomic<int> active{0};
  const std::function<void(size_t, size_t)>* fn = nullptr;
  std::mutex errorMutex;
  std::exception_ptr error;

  void run() {
    for (;;) {
      const size_t i = next.fetch_add(grain);
      if (i >= n) return;
      try {
        (*fn)(i, std::min(n, i + grain));
      } catch (...) {
        std::lock_guard lock(errorMutex);
        if (!error) error = std::current_exception();
        next.store(n);  // the ranges not yet taken are dropped
      }
    }
  }
};

}  // namespace

void start(int workers) { pool().start(workers); }
void stop() { pool().stop(); }
int workers() { return pool().workers(); }
bool onWorker() { return tOnWorker; }
size_t queued() { return pool().queued(); }
void post(std::function<void()> task, bool front) { pool().post(std::move(task), front); }

void parallelFor(size_t n, size_t grain, const std::function<void(size_t, size_t)>& fn) {
  if (n == 0) return;
  const size_t count = static_cast<size_t>(workers());
  if (grain == 0) grain = std::max<size_t>(1, n / ((count + 1) * 4));
  const size_t ranges = (n + grain - 1) / grain;
  if (ranges <= 1 || count <= 1) {
    for (size_t i = 0; i < n; i += grain) fn(i, std::min(n, i + grain));
    return;
  }
  auto loop = std::make_shared<Loop>();
  loop->n = n;
  loop->grain = grain;
  loop->fn = &fn;
  const size_t helpers = std::min(count, ranges - 1);
  for (size_t h = 0; h < helpers; ++h) {
    post(
        [loop] {
          loop->active.fetch_add(1);
          loop->run();
          if (loop->active.fetch_sub(1) == 1) loop->active.notify_all();
        },
        true);
  }
  loop->run();
  // next is past n: a helper still inside is finishing its last range.
  for (int a; (a = loop->active.load()) != 0;) loop->active.wait(a);
  if (loop->error) std::rethrow_exception(loop->error);
}

}  // namespace bxbe::jobs
