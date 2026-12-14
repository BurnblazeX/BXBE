#pragma once

// --- The world scale for shaders: specialization constants (shaders/scale.slang) ---
#include <volk.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "engine/render/field.h"
#include "engine/world/scale.h"

namespace bxbe {

// Tier B's texel quality (constant 12, shaders/scale.slang kTexelQuality): the
// least block side, in texels, the texel cache keys opaque terrain and glass
// at: 1 high, 2 medium, 3 low. Set before the pipelines are (re)built.
inline int& texelBlockSetting() {
  static int block = 1;
  return block;
}

// Every pipeline's specialization: the scale set at startup (world/scale.h),
// whether the sun is marched through the field (Tier B, constant 11) and the
// texel quality (12). IDs a shader doesn't declare are ignored.
inline const VkSpecializationInfo* scaleSpecialization(bool fieldSun = false) {
  struct Data {
    float block, texels;
    int32_t grid;
    float texelMetres, gridMetres, pixelsPerMetre;
    int32_t texelCount;
    int32_t fieldVoxels, fieldBrick, fieldBricks, fieldWords;
    int32_t fieldSun;
    int32_t texelBlock;
  };
  static const FieldLayout field = fieldLayout();
  static Data data{static_cast<float>(kBlockMetres),      static_cast<float>(kModelUnits),
                         static_cast<int32_t>(kGrid),           static_cast<float>(kModelTexelMetres),
                         static_cast<float>(kGridMetres),       static_cast<float>(kSpritePixelsPerMetre),
                         static_cast<int32_t>(kModelUnits),     field.voxels,
                         field.brick,                           field.bricks,
                         field.words,                           0,
                         1};
  static Data sunData = [] {
    Data d = data;
    d.fieldSun = 1;
    return d;
  }();
  data.texelBlock = sunData.texelBlock = texelBlockSetting();
  static const std::array<VkSpecializationMapEntry, 13> entries{{
      {0, offsetof(Data, block), sizeof(float)},
      {1, offsetof(Data, texels), sizeof(float)},
      {2, offsetof(Data, grid), sizeof(int32_t)},
      {3, offsetof(Data, texelMetres), sizeof(float)},
      {4, offsetof(Data, gridMetres), sizeof(float)},
      {5, offsetof(Data, pixelsPerMetre), sizeof(float)},
      {6, offsetof(Data, texelCount), sizeof(int32_t)},
      {7, offsetof(Data, fieldVoxels), sizeof(int32_t)},
      {8, offsetof(Data, fieldBrick), sizeof(int32_t)},
      {9, offsetof(Data, fieldBricks), sizeof(int32_t)},
      {10, offsetof(Data, fieldWords), sizeof(int32_t)},
      {11, offsetof(Data, fieldSun), sizeof(int32_t)},
      {12, offsetof(Data, texelBlock), sizeof(int32_t)},
  }};
  static const VkSpecializationInfo info{static_cast<uint32_t>(entries.size()), entries.data(), sizeof(Data), &data};
  static const VkSpecializationInfo sunInfo{static_cast<uint32_t>(entries.size()), entries.data(), sizeof(Data),
                                            &sunData};
  return fieldSun ? &sunInfo : &info;
}

}  // namespace bxbe
