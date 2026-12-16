#pragma once
// --- Tier B's lights: the list the field's light reads (shaders/fieldlamp.slang; draw set binding 24) ---
//
// The kMax that give the player most, each faded in or out over kFade as it
// joins or leaves them (the list holds the ones fading out too, up to
// kSlots); one lit or put out shows at once. The texel cache keeps each
// texel's shadow from the first kLanes lights of the list: a lane each, its
// generation (1 to 255) moved on when the light moves (the carried one every
// kCarriedStep metres), joins the lane, or the field changes; a texel marches
// a light again when its lane's generation isn't the one it kept.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "engine/vec.h"
#include "engine/world/lights.h"

namespace bxbe {

class Gpu;

class FieldLights {
 public:
  struct Entry {
    std::string key;  // which light: the carried one, or its kind and tile
    Light light;      // as last seen (a light taken away fades from there)
    double weight = 0;
    int lane = -1;    // its lane in the texel cache, or none
    Vec3 marched;     // where it was when its lane's generation last moved on
    double marchedRadius = 0;
  };
  bool create(Gpu& gpu, VkDescriptorSet drawSet);
  void destroy();
  // The list up when it changed (true). on: the field lights (Tier B), else an
  // empty list; at: the player, else the camera.
  bool record(VkCommandBuffer cmd, const Lights* lights, bool on, const Vec3& at, float strength, uint64_t fieldChanges);

  const std::vector<Entry>& list() const { return list_; }  // row i of the GPU's is list()[i]
  VkBuffer buffer() const { return buffer_; }
  static constexpr VkDeviceSize bytes() { return sizeof(float) * 4 * (1 + 3 * kSlots); }
  uint64_t uploads() const { return uploads_; }  // counted: the leaves and smoke relight their lamps on one

 private:
  static constexpr size_t kMax = 32, kSlots = 40;
  static constexpr double kFade = 0.25;
  static constexpr int kLanes = 8;
  static constexpr double kCarriedStep = 0.125;
  Gpu* gpu_ = nullptr;
  std::array<uint8_t, kLanes> generation_{};
  uint64_t changes_ = UINT64_MAX;
  std::vector<Entry> list_;
  std::set<std::string> seen_;  // every light's key last time: one not in it was just lit
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VmaAllocation memory_ = VK_NULL_HANDLE;
  uint64_t revision_ = UINT64_MAX;
  float strength_ = -1;
  double at_ = -1;  // the wall clock at the last update, seconds
  uint64_t staticHash_ = 0, stamp_ = 0;  // GI's stamp: the list but the carried light
  uint64_t uploads_ = 0;
};

}  // namespace bxbe
