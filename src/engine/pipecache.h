#pragma once

// --- The pipeline cache on disk (plan §2.0) ---
//
// Turning SPIR-V into the GPU's own code is the slow part of a first launch,
// most of all on phones. The driver keeps what it built in a VkPipelineCache,
// saved per device; a later launch hands it back and skips the work. A file
// from another device or driver is ignored (the header names both).
#include <volk.h>

#include <cstdint>
#include <filesystem>
#include <span>

#include "engine/caps.h"

namespace bxbe {

// True when `data` is a pipeline cache this device and driver can use.
bool pipelineCacheMatches(std::span<const uint8_t> data, const DeviceCaps& caps);

// The cache's file for a device: pipelines-<vendor>-<device>.bin.
std::filesystem::path pipelineCacheFile(const std::filesystem::path& dir, const DeviceCaps& caps);

class PipelineCache {
 public:
  bool create(VkDevice device, const DeviceCaps& caps, std::filesystem::path file);
  void save() const;
  void destroy();

  VkPipelineCache handle() const { return cache_; }
  bool warm() const { return warm_; }  // it started from this device's saved cache

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkPipelineCache cache_ = VK_NULL_HANDLE;
  std::filesystem::path file_;
  bool warm_ = false;
};

}  // namespace bxbe
