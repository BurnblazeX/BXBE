// --- VMA's implementation, in one file ---
//
// Functions come through vkGetInstanceProcAddr/vkGetDeviceProcAddr (from volk),
// passed in at vmaCreateAllocator; nothing is linked statically.
#include <volk.h>

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#define VMA_IMPLEMENTATION
#include <vma/vk_mem_alloc.h>
