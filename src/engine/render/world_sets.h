#pragma once
// --- What the world's pieces share on the GPU: the descriptor sets, their layouts, the draws' push constants ---
#include <volk.h>

#include "engine/render/set_copies.h"

namespace bxbe {

// The sets are masters, written any time; a command buffer binds bound()'s
// copy of one (set_copies.h). TerrainPass makes them.
struct WorldSets {
  VkDescriptorSet draw = VK_NULL_HANDLE;    // set 0 of the draws (and of the kernels on computeLayout)
  VkDescriptorSet walk = VK_NULL_HANDLE;    // set 0 of the box light's walks (shaders/boxlight.slang)
  VkDescriptorSet smoke = VK_NULL_HANDLE;   // set 1 of all of them: the smoke, the leaves' light
  VkDescriptorSet kernel = VK_NULL_HANDLE;  // set 0 of the texel cache's kernels; null without one
  VkPipelineLayout drawLayout = VK_NULL_HANDLE;
  VkPipelineLayout walkLayout = VK_NULL_HANDLE;
  VkPipelineLayout computeLayout = VK_NULL_HANDLE;  // the draws' sets and push, from compute
  VkSampler linear = VK_NULL_HANDLE;
  DescriptorCopies copies;
  VkDescriptorSet bound(VkDescriptorSet master) { return copies.bound(master); }
};

// shaders/terrain.slang's Params, the draws' and computeLayout's.
struct WorldPush {
  float rows[4][4];
  float sun[4];    // xyz toward the sun, w its light
  float light[4];  // x the ambient's light, y the sky floor, z 1 with the box light on
  float debug[4];  // x the parts of the shading left out (profiling)
  float misc[4];   // x seconds (the models' animated textures)
};
static_assert(sizeof(WorldPush) <= 128);

inline constexpr VkFormat kArtFormat = VK_FORMAT_R8G8B8A8_SRGB;

}  // namespace bxbe
