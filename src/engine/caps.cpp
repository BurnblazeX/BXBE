#include "engine/caps.h"

#include <algorithm>
#include <format>
#include <tuple>

#include "engine/json.h"
#include "engine/tier.h"

namespace bxbe {
namespace {

const char* typeName(VkPhysicalDeviceType t) {
  switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
  }
}

const char* jsonBool(bool b) { return b ? "true" : "false"; }

}  // namespace

bool DeviceCaps::hasExtension(std::string_view ext) const {
  return std::binary_search(extensions.begin(), extensions.end(), ext,
                            [](std::string_view a, std::string_view b) { return a < b; });
}

std::string apiVersionText(uint32_t v) {
  return std::format("{}.{}.{}", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
}

std::string driverVersionText(uint32_t vendorId, uint32_t v) {
  if (vendorId == 0x10DE) {  // NVIDIA packs 10.8.8.6 bits
    return std::format("{}.{}.{}.{}", (v >> 22) & 0x3ff, (v >> 14) & 0xff, (v >> 6) & 0xff, v & 0x3f);
  }
#ifdef _WIN32
  if (vendorId == 0x8086) {  // Intel on Windows packs 18.14 bits
    return std::format("{}.{}", v >> 14, v & 0x3fff);
  }
#endif
  return apiVersionText(v);
}

DeviceCaps probeDevice(VkPhysicalDevice pd, VkSurfaceKHR surface) {
  DeviceCaps c;

  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(pd, &props);
  c.name = props.deviceName;
  c.type = typeName(props.deviceType);
  c.discrete = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  c.vendorId = props.vendorID;
  c.deviceId = props.deviceID;
  c.apiVersion = props.apiVersion;
  c.driverVersion = props.driverVersion;
  c.maxComputeSharedMemory = props.limits.maxComputeSharedMemorySize;
  c.maxComputeInvocations = props.limits.maxComputeWorkGroupInvocations;
  c.maxStorageBufferRange = props.limits.maxStorageBufferRange;
  c.maxSamplerAnisotropy = props.limits.maxSamplerAnisotropy;
  c.maxImageDimension3D = props.limits.maxImageDimension3D;
  c.timestampPeriod = props.limits.timestampPeriod;
  std::copy(std::begin(props.pipelineCacheUUID), std::end(props.pipelineCacheUUID), c.pipelineCacheUuid.begin());

  uint32_t count = 0;
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, nullptr);
  std::vector<VkExtensionProperties> exts(count);
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, exts.data());
  for (const auto& e : exts) c.extensions.emplace_back(e.extensionName);
  std::sort(c.extensions.begin(), c.extensions.end());

  VkPhysicalDeviceMemoryProperties mem{};
  vkGetPhysicalDeviceMemoryProperties(pd, &mem);
  for (uint32_t i = 0; i < mem.memoryHeapCount; ++i) {
    if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) c.deviceLocalBytes += mem.memoryHeaps[i].size;
  }

  count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, families.data());
  constexpr VkQueueFlags kGraphicsCompute = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
  for (uint32_t i = 0; i < count; ++i) {
    if (c.computeFamily < 0 && (families[i].queueFlags & kGraphicsCompute) == VK_QUEUE_COMPUTE_BIT) c.computeFamily = static_cast<int>(i);
    if ((families[i].queueFlags & kGraphicsCompute) != kGraphicsCompute) continue;
    VkBool32 canPresent = VK_FALSE;
    if (surface) vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface, &canPresent);
    if (c.queueFamily < 0 || (canPresent && !c.present)) {
      c.queueFamily = static_cast<int>(i);
      c.present = canPresent == VK_TRUE;
      c.timestampValidBits = families[i].timestampValidBits;
    }
  }

  // The 1.1 queries below need a 1.1 device; a 1.0 device can't run any tier.
  if (c.apiVersion < VK_API_VERSION_1_1) return c;
  const bool v12 = c.apiVersion >= VK_API_VERSION_1_2;
  const bool v13 = c.apiVersion >= VK_API_VERSION_1_3;
  auto ext = [&](const char* name) { return c.hasExtension(name); };

  VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  const bool hasDriver = v12 || ext(VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME);
  if (hasDriver) subgroup.pNext = &driver;
  VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props2.pNext = &subgroup;
  vkGetPhysicalDeviceProperties2(pd, &props2);
  c.subgroupSize = subgroup.subgroupSize;
  if (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) c.subgroupOps = subgroup.supportedOperations;
  if (hasDriver) {
    c.driverName = driver.driverName;
    c.driverInfo = driver.driverInfo;
  }

  // Each feature struct is chained only when its extension or core version is
  // there; the driver must not see a struct it doesn't know.
  void* chain = nullptr;
  auto link = [&](auto& s) {
    s.pNext = chain;
    chain = &s;
  };
  VkPhysicalDeviceTimelineSemaphoreFeatures timeline{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
  VkPhysicalDeviceDescriptorIndexingFeatures indexing{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
  VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
  VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
  VkPhysicalDeviceSynchronization2Features sync2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
  VkPhysicalDeviceDynamicRenderingFeatures dynRender{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
  VkPhysicalDeviceShaderIntegerDotProductFeatures dot{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
  VkPhysicalDeviceAccelerationStructureFeaturesKHR accel{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  VkPhysicalDeviceRayQueryFeaturesKHR rayQuery{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};

  const bool hasTimeline = v12 || ext(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  const bool hasIndexing = v12 || ext(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
  const bool hasBda = v12 || ext(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
  const bool hasF16 = v12 || ext(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
  const bool hasSync2 = v13 || ext(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
  const bool hasDynRender = v13 || ext(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
  const bool hasDot = v13 || ext(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
  const bool hasAccel = ext(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
  const bool hasRayQuery = ext(VK_KHR_RAY_QUERY_EXTENSION_NAME);
  const bool hasCoop = ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  if (hasTimeline) link(timeline);
  if (hasIndexing) link(indexing);
  if (hasBda) link(bda);
  if (hasF16) link(f16);
  if (hasSync2) link(sync2);
  if (hasDynRender) link(dynRender);
  if (hasDot) link(dot);
  if (hasAccel) link(accel);
  if (hasRayQuery) link(rayQuery);
  if (hasCoop) link(coop);

  VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  features.pNext = chain;
  vkGetPhysicalDeviceFeatures2(pd, &features);

  c.timelineSemaphore = hasTimeline && timeline.timelineSemaphore;
  c.descriptorIndexing = hasIndexing && indexing.runtimeDescriptorArray && indexing.descriptorBindingPartiallyBound;
  c.bufferDeviceAddress = hasBda && bda.bufferDeviceAddress;
  c.shaderFloat16 = hasF16 && f16.shaderFloat16;
  c.shaderInt8 = hasF16 && f16.shaderInt8;
  c.synchronization2 = hasSync2 && sync2.synchronization2;
  c.dynamicRendering = hasDynRender && dynRender.dynamicRendering;
  c.integerDotProduct = hasDot && dot.shaderIntegerDotProduct;
  c.accelerationStructure = hasAccel && accel.accelerationStructure;
  c.rayQuery = hasRayQuery && rayQuery.rayQuery;
  c.cooperativeMatrix = hasCoop && coop.cooperativeMatrix;
  c.deferredHostOperations = ext(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
  c.pushDescriptor = ext(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
  c.shaderInt16 = features.features.shaderInt16;
  c.shaderInt64 = features.features.shaderInt64;
  c.storageImageWriteWithoutFormat = features.features.shaderStorageImageWriteWithoutFormat;
  c.fragmentStoresAndAtomics = features.features.fragmentStoresAndAtomics;
  c.samplerAnisotropy = features.features.samplerAnisotropy;
  if (!c.samplerAnisotropy) c.maxSamplerAnisotropy = 1;
  return c;
}

std::optional<size_t> pickDevice(const std::vector<DeviceCaps>& devices, bool needPresent) {
  std::optional<size_t> best;
  auto key = [&](size_t i) {
    const DeviceCaps& d = devices[i];
    return std::make_tuple(d.discrete, static_cast<int>(*tierCeiling(d)), d.deviceLocalBytes);
  };
  for (size_t i = 0; i < devices.size(); ++i) {
    if (!tierCeiling(devices[i])) continue;
    if (needPresent && !devices[i].present) continue;
    if (!best || key(i) > key(*best)) best = i;
  }
  return best;
}

std::string DeviceCaps::toJson() const {
  std::string j = "{\n";
  j += std::format("  \"name\": {},\n", jsonString(name));
  j += std::format("  \"type\": {},\n", jsonString(type));
  j += std::format("  \"vendorId\": \"0x{:04X}\",\n  \"deviceId\": \"0x{:04X}\",\n", vendorId, deviceId);
  j += std::format("  \"apiVersion\": \"{}\",\n", apiVersionText(apiVersion));
  j += std::format("  \"driverVersion\": \"{}\",\n", driverVersionText(vendorId, driverVersion));
  j += std::format("  \"driverName\": {},\n  \"driverInfo\": {},\n", jsonString(driverName), jsonString(driverInfo));
  j += std::format("  \"queueFamily\": {},\n  \"present\": {},\n", queueFamily, jsonBool(present));
  j += "  \"features\": {\n";
  const std::pair<const char*, bool> flags[] = {
      {"synchronization2", synchronization2},
      {"dynamicRendering", dynamicRendering},
      {"timelineSemaphore", timelineSemaphore},
      {"descriptorIndexing", descriptorIndexing},
      {"bufferDeviceAddress", bufferDeviceAddress},
      {"accelerationStructure", accelerationStructure},
      {"rayQuery", rayQuery},
      {"deferredHostOperations", deferredHostOperations},
      {"integerDotProduct", integerDotProduct},
      {"cooperativeMatrix", cooperativeMatrix},
      {"pushDescriptor", pushDescriptor},
      {"shaderFloat16", shaderFloat16},
      {"shaderInt8", shaderInt8},
      {"shaderInt16", shaderInt16},
      {"shaderInt64", shaderInt64},
      {"storageImageWriteWithoutFormat", storageImageWriteWithoutFormat},
      {"fragmentStoresAndAtomics", fragmentStoresAndAtomics},
      {"samplerAnisotropy", samplerAnisotropy},
  };
  for (size_t i = 0; i < std::size(flags); ++i) {
    j += std::format("    \"{}\": {}{}\n", flags[i].first, jsonBool(flags[i].second), i + 1 < std::size(flags) ? "," : "");
  }
  j += "  },\n  \"limits\": {\n";
  j += std::format("    \"subgroupSize\": {},\n    \"subgroupOps\": \"0x{:X}\",\n", subgroupSize, subgroupOps);
  j += std::format("    \"maxComputeSharedMemory\": {},\n    \"maxComputeInvocations\": {},\n", maxComputeSharedMemory,
                   maxComputeInvocations);
  j += std::format("    \"maxStorageBufferRange\": {},\n    \"maxImageDimension3D\": {},\n", maxStorageBufferRange,
                   maxImageDimension3D);
  j += std::format("    \"maxSamplerAnisotropy\": {},\n", maxSamplerAnisotropy);
  j += std::format("    \"deviceLocalBytes\": {},\n", deviceLocalBytes);
  j += std::format("    \"timestampValidBits\": {},\n    \"timestampPeriod\": {}\n  }},\n", timestampValidBits,
                   timestampPeriod);
  j += "  \"extensions\": [";
  for (size_t i = 0; i < extensions.size(); ++i) j += (i ? ", " : "") + jsonString(extensions[i]);
  j += "]\n}\n";
  return j;
}

}  // namespace bxbe
