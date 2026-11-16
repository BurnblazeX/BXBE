#include "engine/perfhint.h"

#include <format>

#ifdef __ANDROID__
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace bxbe {

#ifdef __ANDROID__
namespace {

// The NDK's performance_hint.h, by hand: its calls are newer than the APK's minimum.
struct Api {
  void* (*getManager)() = nullptr;
  void* (*createSession)(void*, const int32_t*, size_t, int64_t) = nullptr;
  int (*updateTarget)(void*, int64_t) = nullptr;
  int (*report)(void*, int64_t) = nullptr;
  void (*close)(void*) = nullptr;
  void* (*durationCreate)() = nullptr;
  void (*durationRelease)(void*) = nullptr;
  void (*setStart)(void*, int64_t) = nullptr;
  void (*setTotal)(void*, int64_t) = nullptr;
  void (*setCpu)(void*, int64_t) = nullptr;
  void (*setGpu)(void*, int64_t) = nullptr;
  int (*report2)(void*, void*) = nullptr;
  bool loaded = false;
};

const Api& api() {
  static Api a = [] {
    Api r;
    void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return r;
    const auto get = [&](auto& fn, const char* name) { fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(lib, name)); };
    get(r.getManager, "APerformanceHint_getManager");
    get(r.createSession, "APerformanceHint_createSession");
    get(r.updateTarget, "APerformanceHint_updateTargetWorkDuration");
    get(r.report, "APerformanceHint_reportActualWorkDuration");
    get(r.close, "APerformanceHint_closeSession");
    get(r.durationCreate, "AWorkDuration_create");
    get(r.durationRelease, "AWorkDuration_release");
    get(r.setStart, "AWorkDuration_setWorkPeriodStartTimestampNanos");
    get(r.setTotal, "AWorkDuration_setActualTotalDurationNanos");
    get(r.setCpu, "AWorkDuration_setActualCpuDurationNanos");
    get(r.setGpu, "AWorkDuration_setActualGpuDurationNanos");
    get(r.report2, "APerformanceHint_reportActualWorkDuration2");
    r.loaded = r.getManager && r.createSession && r.updateTarget && r.report && r.close;
    return r;
  }();
  return a;
}

bool hasGpuApi(const Api& a) {
  return a.durationCreate && a.durationRelease && a.setStart && a.setTotal && a.setCpu && a.setGpu && a.report2;
}

int64_t ns(double ms) { return static_cast<int64_t>(ms * 1e6); }

}  // namespace

bool PerfHint::start(double targetMs) {
  stop();
  const Api& a = api();
  if (!a.loaded || targetMs <= 0) return false;
  void* manager = a.getManager();
  if (!manager) return false;
  const int32_t tid = static_cast<int32_t>(gettid());
  session_ = a.createSession(manager, &tid, 1, ns(targetMs));
  gpu_ = session_ && hasGpuApi(a);
  targetMs_ = targetMs;
  return session_ != nullptr;
}

void PerfHint::stop() {
  if (session_) api().close(session_);
  session_ = nullptr;
}

void PerfHint::setTarget(double targetMs) {
  if (!session_ || targetMs <= 0 || targetMs == targetMs_) return;
  api().updateTarget(session_, ns(targetMs));
  targetMs_ = targetMs;
}

void PerfHint::report(double cpuMs, double gpuMs, int64_t startNs) {
  if (!session_ || cpuMs <= 0) return;
  const Api& a = api();
  if (!gpu_ || gpuMs <= 0) {
    a.report(session_, ns(cpuMs));
    return;
  }
  void* d = a.durationCreate();
  if (!d) return;
  a.setStart(d, startNs > 0 ? startNs : 1);
  a.setTotal(d, ns(cpuMs + gpuMs));  // the CPU's recording, then the GPU's drawing
  a.setCpu(d, ns(cpuMs));
  a.setGpu(d, ns(gpuMs));
  a.report2(session_, d);
  a.durationRelease(d);
}

bool PerfHint::requestFrameRate(void* nativeWindow, float hz) {
  using SetFrameRate = int32_t (*)(void*, float, int8_t);
  static const SetFrameRate set = [] {
    void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    return lib ? reinterpret_cast<SetFrameRate>(dlsym(lib, "ANativeWindow_setFrameRate")) : nullptr;
  }();
  return nativeWindow && set && set(nativeWindow, hz, 1 /* fixed source: the game's own rate */) == 0;
}

#else

bool PerfHint::requestFrameRate(void*, float) { return false; }
bool PerfHint::start(double) { return false; }
void PerfHint::stop() {}
void PerfHint::setTarget(double) {}
void PerfHint::report(double, double, int64_t) {}

#endif

PerfHint::~PerfHint() { stop(); }

std::string PerfHint::describe() const {
  if (!session_) return "perf hint: off (not on Android 13+, or turned off)";
  return std::format("perf hint: on, target {:.2f} ms, {}", targetMs_, gpu_ ? "CPU and GPU time" : "CPU time only");
}

}  // namespace bxbe
