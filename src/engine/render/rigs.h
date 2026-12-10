#pragma once

// --- Rigs drawn: a posed rig's faces as quads for shaders/rig.slang ---
//
// A rig (world/rig.h) is posed on the CPU each frame - its bones' matrices,
// then each cube's - and every face it draws goes up as one quad: a corner,
// its two edges in world metres, its pixel map and its normal. The shader
// makes the six vertices and finds the texel by the quad's own (s, t), so a
// cube turned to any angle keeps square texels: its own, not the world's.
//
// A face's (s, t): s runs right and t down across it seen from outside, as
// Blockbench's uv does (world/model.cpp kBBFaces: north's u runs toward -x,
// up's v toward +z, ...), and a face's turns go round the texture clockwise.
#include <cstdint>
#include <vector>

#include "engine/mat.h"
#include "engine/world/rig.h"

namespace bxbe {

inline constexpr uint32_t kRigFaceFloats = 24;  // six float4 (rig.slang)
inline constexpr uint32_t kMaxRigFaces = 1024;  // a frame's, every rig together

// A rig this frame: its pose and where it stands (model units to world
// metres: the feet's spot, its turn about y, kBlockMetres / kModelUnits).
struct RigDraw {
  const Rig* rig = nullptr;
  RigPose pose;
  Mat4 place = Mat4::identity();
};

// place for a rig standing at feet (metres), turned yaw radians about y
// (0: the model's front, -z, faces north; a quarter turn left faces west).
Mat4 rigPlacement(const Vec3& feet, double yaw);

// Appends the faces of a posed rig, its skin (texture) in layer `skin` of the
// skins' image (its pixels in the layer's top left), up to kMaxRigFaces in all.
// Per face: (corner xyz, skin), (s edge xyz, pixel u at the corner),
// (t edge xyz, pixel v there), (pixel step along s xy, along t xy), (normal xyz, 0),
// (the feet: place's origin, where Tier C's box light is read for the whole rig, 0).
void appendRigFaces(const Rig& rig, const RigPose& pose, const Mat4& place, int skin, std::vector<float>& out);

}  // namespace bxbe
