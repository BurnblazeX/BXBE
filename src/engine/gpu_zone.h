#pragma once

// A Tracy GPU zone round the commands recorded in its scope, on the frame
// graph's Tracy context (none: nothing). For the steps inside a pass: the
// graph already times each pass whole. Needs `cmd` in scope.
#include <volk.h>

#include <tracy/TracyVulkan.hpp>

namespace tracy {
class VkCtx;
}

namespace bxbe {
tracy::VkCtx* gpuTracy();

// Profiling (cvar `gpu_serial`): a full barrier before and after every
// GPU_ZONE outside a render pass, so a zone's time is its own work alone (the
// driver writes a zone's stamps without waiting for the work before them, so
// overlapped zones took in their neighbours'). Slower; for measuring only.
void setGpuSerial(bool on);
void gpuSerialBarrier(VkCommandBuffer cmd);
// No zones while it lives: commands for another queue than the graph's.
struct GpuZonesOff {
  GpuZonesOff();
  ~GpuZonesOff();
};
struct GpuSerialScope {
  VkCommandBuffer cmd;
  ~GpuSerialScope() { gpuSerialBarrier(cmd); }
};
}  // namespace bxbe

#define BXBE_GPU_CAT2(a, b) a##b
#define BXBE_GPU_CAT(a, b) BXBE_GPU_CAT2(a, b)
// The barriers: one before the zone's first stamp, one (the scope's, destroyed first) before its last.
#define GPU_ZONE(name)                                                                                                     \
  ::bxbe::gpuSerialBarrier(cmd);                                                                                           \
  TracyVkZoneTransient(::bxbe::gpuTracy(), BXBE_GPU_CAT(gpuZone_, __LINE__), cmd, name, ::bxbe::gpuTracy() != nullptr); \
  ::bxbe::GpuSerialScope BXBE_GPU_CAT(gpuSerial_, __LINE__) { cmd }
