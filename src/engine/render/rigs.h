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
#include <optional>
#include <vector>

#include "engine/mat.h"
#include "engine/world/rig.h"

namespace bxbe {

inline constexpr uint32_t kRigFaceFloats = 24;  // six float4 (rig.slang)
inline constexpr uint32_t kMaxRigFaces = 1024;  // a frame's, every rig together
// Tier B lights each face's texels once a frame (rig.slang lightMain) into a float4
// a texel after the faces; past this many texels a frame the rest are lit per pixel.
inline constexpr uint32_t kMaxRigTexels = 65536;

// A rig this frame: its pose and where it stands (model units to world
// metres: the feet's spot, its turn about y, kBlockMetres / kModelUnits).
struct RigDraw {
  const Rig* rig = nullptr;
  RigPose pose;
  Mat4 place = Mat4::identity();
  int frame = 0;  // its animated texture's frame (Rig::frames)
  // Where Tier C's box light is read for it (its bricks are only near
  // surfaces): its feet, place's origin, unless set (a held torch: its holder's).
  std::optional<Vec3> feet;
};

// place for a rig standing at feet (metres), turned yaw radians about y
// (0: the model's front, -z, faces north; a quarter turn left faces west).
Mat4 rigPlacement(const Vec3& feet, double yaw);

// --- Their shadows: each cube a box (shaders/rigshadow.slang) ---
//
// The cubes are solid, so a ray is tested against each as a box turned any
// way: the sun's and the lights' soft shadows, Tier C's cells and taps, GI's
// rays and the sky's cover (AO). They go up after the sprites' cards, in
// the cards' buffer, which every pass that shadows already reads.
inline constexpr uint32_t kRigBoxFloats = 20;  // five float4 (rigshadow.slang)
inline constexpr uint32_t kMaxRigBoxes = 256;  // a frame's, every rig together
inline constexpr uint32_t kMaxShadowRigs = 16;

// Each cube's mean albedo over its faces' pixels (linear, 0-255 a channel,
// as r 65536 + g 256 + b: whole in a float), for GI's rays that hit it.
std::vector<float> rigCubeAlbedo(const Rig& rig);

// Where a cube's faces went in the frame's faces (appendRigFaces): the first's
// index and a bit a face drawn (+x -x +y -y +z -z), so a ray's hit on a box
// finds its texel (reflections, GI). mask 0: none.
struct RigCubeFaces {
  uint32_t first = 0, mask = 0;
};

// A lightSource cube (world/model.h's): drawn unlit, casts no shadow.
bool rigCubeIsLight(const RigCube& cube);

// Appends a posed rig's cubes as boxes, at most `room` of them: per box the
// three rows taking a world point into its frame (axis, -axis . centre),
// (half sides in metres, its albedo from rigCubeAlbedo), (its faces' first,
// their mask (faces: cubeFaces, by cube), 1 when it casts no shadow (a light),
// 0). A flat cube (a flame's card) isn't a box. The sphere round them in
// centre and radius. Returns the boxes added.
size_t appendRigBoxes(const Rig& rig, const RigPose& pose, const Mat4& place, const std::vector<float>& albedo,
                      const std::vector<RigCubeFaces>& faces, size_t room, std::vector<float>& out, Vec3& centre, double& radius);

// Appends the faces of a posed rig, its skin (texture) in layer `skin` of the
// skins' image (its pixels in the layer's top left), up to kMaxRigFaces in all.
// Per face: (corner xyz, skin), (s edge xyz, pixel u at the corner),
// (t edge xyz, pixel v there), (pixel step along s xy, along t xy), (normal xyz, 0),
// (the feet: place's origin, where Tier C's box light is read for the whole rig, 0).
// The normal's w is 2 for a light cube's face (drawn unlit), else 0 (Tier B
// makes it 1 when its texels are lit). cubeFaces, if given, gets each cube's.
// frame: an animated texture's (Rig::frames), its pixels that far down.
// feet: where Tier C reads its light (RigDraw::feet), else place's origin.
void appendRigFaces(const Rig& rig, const RigPose& pose, const Mat4& place, int skin, std::vector<float>& out,
                    std::vector<RigCubeFaces>* cubeFaces = nullptr, int frame = 0, const std::optional<Vec3>& feet = std::nullopt);

}  // namespace bxbe
