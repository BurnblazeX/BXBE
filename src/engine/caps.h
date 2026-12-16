#pragma once

// --- The hardware check (plan §2.0) ---
//
// Every launch probes each Vulkan device into a DeviceCaps record: name,
// driver, API version, extensions, the optional features BXBE cares about and
// the limits that shape its passes. Tiers and modules decide from the record,
// never from the platform, so a device that gains a feature gets it with no
// code change. The record is logged and saved (toJson).
#include <volk.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace bxbe {

struct DeviceCaps {
  std::string name;
  std::string type;  // "discrete", "integrated", "virtual", "cpu", "other"
  bool discrete = false;
  uint32_t vendorId = 0;
  uint32_t deviceId = 0;
  uint32_t apiVersion = 0;
  uint32_t driverVersion = 0;
  std::string driverName;  // from VkPhysicalDeviceDriverProperties, when the device has it
  std::string driverInfo;

  // The queue family with graphics and compute (-1: none), and whether it can
  // present to the surface the probe was given.
  int queueFamily = -1;
  int computeFamily = -1;  // one with compute and no graphics (async_queue.h)
  bool present = false;

  // Optional features: the extension (or core version) and its feature bit.
  bool synchronization2 = false;
  bool dynamicRendering = false;
  bool timelineSemaphore = false;
  bool descriptorIndexing = false;  // runtime arrays, partially bound
  bool bufferDeviceAddress = false;
  bool accelerationStructure = false;
  bool rayQuery = false;
  bool deferredHostOperations = false;
  bool integerDotProduct = false;
  bool cooperativeMatrix = false;
  bool pushDescriptor = false;
  bool shaderFloat16 = false;
  bool shaderInt8 = false;
  bool shaderInt16 = false;
  bool shaderInt64 = false;
  bool storageImageWriteWithoutFormat = false;
  bool fragmentStoresAndAtomics = false;  // fragment shaders may write storage buffers
  bool samplerAnisotropy = false;

  // Limits.
  uint32_t subgroupSize = 0;
  uint32_t subgroupOps = 0;  // VkSubgroupFeatureFlags, in compute
  uint32_t maxComputeSharedMemory = 0;
  uint32_t maxComputeInvocations = 0;
  uint32_t maxStorageBufferRange = 0;
  uint32_t maxImageDimension3D = 0;
  float maxSamplerAnisotropy = 1;  // 1 without samplerAnisotropy
  uint64_t deviceLocalBytes = 0;

  // GPU timers: valid bits on the queue family (0: none) and ns per tick.
  uint32_t timestampValidBits = 0;
  float timestampPeriod = 0;
  // Identifies the driver's pipeline cache format; a new driver changes it.
  std::array<uint8_t, 16> pipelineCacheUuid{};

  std::vector<std::string> extensions;  // sorted

  bool hasExtension(std::string_view ext) const;
  std::string toJson() const;
};

// Probes one device. `surface` may be null (headless); then `present` stays false.
DeviceCaps probeDevice(VkPhysicalDevice device, VkSurfaceKHR surface);

// The device to run on: one that can run a tier (and present, if asked),
// discrete before integrated, then the highest tier, then the most memory.
std::optional<size_t> pickDevice(const std::vector<DeviceCaps>& devices, bool needPresent);

std::string apiVersionText(uint32_t version);
std::string driverVersionText(uint32_t vendorId, uint32_t version);

}  // namespace bxbe
