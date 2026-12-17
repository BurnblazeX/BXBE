#include "engine/gpu.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

#include "engine/log.h"

namespace bxbe {
namespace {

std::atomic<uint32_t> g_validationErrors{0};

VKAPI_ATTR VkBool32 VKAPI_CALL onValidation(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                            VkDebugUtilsMessageTypeFlagsEXT,
                                            const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
  if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
    ++g_validationErrors;
    log::error("vulkan: {}", data->pMessage);
  } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
    log::warn("vulkan: {}", data->pMessage);
  }
  return VK_FALSE;
}

bool hasLayer(const char* name) {
  uint32_t n = 0;
  vkEnumerateInstanceLayerProperties(&n, nullptr);
  std::vector<VkLayerProperties> layers(n);
  vkEnumerateInstanceLayerProperties(&n, layers.data());
  return std::any_of(layers.begin(), layers.end(), [&](const auto& l) { return std::strcmp(l.layerName, name) == 0; });
}

bool hasInstanceExtension(const char* name) {
  uint32_t n = 0;
  vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> exts(n);
  vkEnumerateInstanceExtensionProperties(nullptr, &n, exts.data());
  return std::any_of(exts.begin(), exts.end(), [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
}

uint32_t majorMinor(uint32_t v) { return VK_MAKE_API_VERSION(0, VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), 0); }

void setProcessEnv(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value);  // the CRT's copy and the process environment the loader reads
#else
  setenv(name, value, 1);
#endif
}

// Implicit layers the loader would inject into BXBE that were written for an
// older Vulkan than the instance asks for. Each is switched off with its own
// manifest's disable variable, in this process only; the program stays installed.
struct OutdatedLayer {
  const char* name;
  const char* disableEnv;
};
constexpr OutdatedLayer kOutdatedLayers[] = {
    {"VK_LAYER_OW_OVERLAY", "DISABLE_VULKAN_OW_OVERLAY_LAYER"},  // Overwolf, Vulkan 1.2.131
    {"VK_LAYER_OW_OBS_HOOK", "DISABLE_VULKAN_OW_OBS_CAPTURE"},   // Overwolf, Vulkan 1.2.131
};

}  // namespace

uint32_t Gpu::validationErrors() const { return g_validationErrors.load(); }

bool Gpu::createInstance(const std::vector<const char*>& extensions, bool validation) {
  const uint32_t loader = volkGetInstanceVersion();
  if (loader < VK_API_VERSION_1_1) {
    log::error("the Vulkan loader is {}; BXBE needs 1.1", apiVersionText(loader));
    return false;
  }
  instanceVersion = std::min(majorMinor(loader), VK_API_VERSION_1_3);

  // Before any layer is loaded: the loader reads these at vkCreateInstance.
  for (const OutdatedLayer& l : kOutdatedLayers) {
    if (!hasLayer(l.name)) continue;
    setProcessEnv(l.disableEnv, "1");
    log::info("turned off {} for this process (written for an older Vulkan)", l.name);
  }

  std::vector<const char*> exts = extensions;
  std::vector<const char*> layers;
  if (validation) {
    if (hasLayer("VK_LAYER_KHRONOS_validation") && hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
      layers.push_back("VK_LAYER_KHRONOS_validation");
      exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    } else {
      log::warn("validation asked for, but the Khronos validation layer isn't installed");
      validation = false;
    }
  }

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "BoxBlade";
  app.pEngineName = "BXBE";
  app.apiVersion = instanceVersion;

  VkDebugUtilsMessengerCreateInfoEXT debug{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
  debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                      VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
  debug.pfnUserCallback = onValidation;

  VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  info.pNext = validation ? &debug : nullptr;  // also catches create/destroy
  info.pApplicationInfo = &app;
  info.enabledLayerCount = static_cast<uint32_t>(layers.size());
  info.ppEnabledLayerNames = layers.data();
  info.enabledExtensionCount = static_cast<uint32_t>(exts.size());
  info.ppEnabledExtensionNames = exts.data();
  if (VkResult r = vkCreateInstance(&info, nullptr, &instance); r != VK_SUCCESS) {
    log::error("vkCreateInstance failed ({})", static_cast<int>(r));
    return false;
  }
  volkLoadInstance(instance);
  if (validation) vkCreateDebugUtilsMessengerEXT(instance, &debug, nullptr, &messenger_);
  log::info("Vulkan instance {}{}", apiVersionText(instanceVersion), validation ? ", validation on" : "");
  return true;
}

std::vector<DeviceCaps> Gpu::probeAll(VkSurfaceKHR surface) {
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(instance, &n, nullptr);
  physicals_.resize(n);
  vkEnumeratePhysicalDevices(instance, &n, physicals_.data());
  probes_.clear();
  for (VkPhysicalDevice pd : physicals_) probes_.push_back(probeDevice(pd, surface));
  return probes_;
}

namespace {
// With a second queue family in use, what VMA makes is shared between the two
// (no ownership to hand over: a job reads what the frames wrote and back).
uint32_t g_families[2];
VKAPI_ATTR VkResult VKAPI_CALL createSharedBuffer(VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* a,
                                                  VkBuffer* out) {
  VkBufferCreateInfo shared = *info;
  shared.sharingMode = VK_SHARING_MODE_CONCURRENT;
  shared.queueFamilyIndexCount = 2;
  shared.pQueueFamilyIndices = g_families;
  return vkCreateBuffer(device, &shared, a, out);
}
VKAPI_ATTR VkResult VKAPI_CALL createSharedImage(VkDevice device, const VkImageCreateInfo* info, const VkAllocationCallbacks* a,
                                                 VkImage* out) {
  VkImageCreateInfo shared = *info;
  shared.sharingMode = VK_SHARING_MODE_CONCURRENT;
  shared.queueFamilyIndexCount = 2;
  shared.pQueueFamilyIndices = g_families;
  return vkCreateImage(device, &shared, a, out);
}
}  // namespace

bool Gpu::createDevice(size_t index, Tier tier) {
  physical = physicals_.at(index);
  caps = probes_.at(index);
  queueFamily = static_cast<uint32_t>(caps.queueFamily);

  const float priority = 1.0f;
  VkDeviceQueueCreateInfo queueInfos[2] = {};
  for (VkDeviceQueueCreateInfo& q : queueInfos) {
    q.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q.queueFamilyIndex = queueFamily;
    q.queueCount = 1;
    q.pQueuePriorities = &priority;
  }
  // Tier B and A: the rays on a compute-only family's queue (async_queue.h), where there's one.
  const bool second = tier != Tier::C && caps.computeFamily >= 0;
  if (second) queueInfos[1].queueFamilyIndex = static_cast<uint32_t>(caps.computeFamily);

  std::vector<const char*> exts;
  if (caps.present) exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);

  VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  features.features.fragmentStoresAndAtomics = caps.fragmentStoresAndAtomics ? VK_TRUE : VK_FALSE;
  VkPhysicalDeviceFeatures has{};
  vkGetPhysicalDeviceFeatures(physical, &has);
  independentBlend = has.independentBlend == VK_TRUE;
  features.features.independentBlend = has.independentBlend;  // BXSS: the world's draws, a blended and a code target
  features.features.samplerAnisotropy = caps.samplerAnisotropy ? VK_TRUE : VK_FALSE;  // the art's far filtering
  VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceAccelerationStructureFeaturesKHR accel{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  const bool hardware = tier == Tier::A;  // hardware ray tracing
  rayQuery = hardware;
  if (hardware) {  // the ceiling guarantees 1.3 and these features
    v12.bufferDeviceAddress = VK_TRUE;
    accel.accelerationStructure = VK_TRUE;
    rayQueryFeatures.rayQuery = VK_TRUE;
    features.pNext = &v12;
    v12.pNext = &accel;
    accel.pNext = &rayQueryFeatures;
    exts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    exts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
    exts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
  }

  VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  info.pNext = &features;
  info.queueCreateInfoCount = second ? 2u : 1u;
  info.pQueueCreateInfos = queueInfos;
  info.enabledExtensionCount = static_cast<uint32_t>(exts.size());
  info.ppEnabledExtensionNames = exts.data();
  if (VkResult r = vkCreateDevice(physical, &info, nullptr, &device); r != VK_SUCCESS) {
    log::error("vkCreateDevice failed ({})", static_cast<int>(r));
    return false;
  }
  volkLoadDevice(device);
  vkGetDeviceQueue(device, queueFamily, 0, &queue);
  const bool shared = second && async.create(device, queueInfos[1].queueFamilyIndex);

  VmaVulkanFunctions functions{};
  functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
  functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
  if (shared) {
    g_families[0] = queueFamily, g_families[1] = queueInfos[1].queueFamilyIndex;
    functions.vkCreateBuffer = createSharedBuffer;
    functions.vkCreateImage = createSharedImage;
  }
  VmaAllocatorCreateInfo allocInfo{};
  allocInfo.instance = instance;
  allocInfo.physicalDevice = physical;
  allocInfo.device = device;
  allocInfo.vulkanApiVersion = std::min(instanceVersion, majorMinor(caps.apiVersion));
  allocInfo.pVulkanFunctions = &functions;
  if (hardware) allocInfo.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
  if (VkResult r = vmaCreateAllocator(&allocInfo, &allocator); r != VK_SUCCESS) {
    log::error("vmaCreateAllocator failed ({})", static_cast<int>(r));
    return false;
  }
  return true;
}

void Gpu::destroyDevice() {
  if (device) vkDeviceWaitIdle(device);
  async.destroy();
  retire.flush();
  if (allocator) vmaDestroyAllocator(allocator);
  if (device) vkDestroyDevice(device, nullptr);
  allocator = VK_NULL_HANDLE;
  device = VK_NULL_HANDLE;
}

void Gpu::destroyInstance() {
  if (messenger_) vkDestroyDebugUtilsMessengerEXT(instance, messenger_, nullptr);
  if (instance) vkDestroyInstance(instance, nullptr);
  messenger_ = VK_NULL_HANDLE;
  instance = VK_NULL_HANDLE;
}

}  // namespace bxbe
