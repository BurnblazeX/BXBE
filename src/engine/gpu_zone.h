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
}

#define BXBE_GPU_CAT2(a, b) a##b
#define BXBE_GPU_CAT(a, b) BXBE_GPU_CAT2(a, b)
#define GPU_ZONE(name) \
  TracyVkZoneTransient(::bxbe::gpuTracy(), BXBE_GPU_CAT(gpuZone_, __LINE__), cmd, name, ::bxbe::gpuTracy() != nullptr)
