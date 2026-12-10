#pragma once

// --- Rigs: jointed .bbmodel characters (bones, keyframed animations) ---
//
// A rig is a .bbmodel whose groups are bones: each group's pivot is its
// joint, its rest rotation the group's own, its cubes move with it, and its
// child groups hang off it (Blockbench's Generic Model, as the user rigs a
// character: Torso > Chest > Arm_R > Forearm_R > Hand_R ...). Unlike a placed
// model (world/model.h), nothing is snapped: corners, pivots and turns are any
// value, and a cube keeps its own turn (any angle) through its own origin.
// Its texels are its own cubes' (2 pixels a unit for the characters: twice the
// world's art), so they light from the cube, not the world's texel grid.
//
// Blockbench's conventions, kept here:
//   Units are model units (24 a block); the model stands on y 0, centred on x
//   and z. Euler angles in degrees, turned x, then y, then z (three.js 'ZYX').
//   A bone's frame: its parent's, moved to its pivot, turned by its rotation.
//   A pose's rotation is in Bedrock's handedness (x and y negated: the gait's
//   turns are written in it), its position x negated. An animation's rotation
//   keys turn as the groups' own rotations do (so the file's keys are negated
//   into the pose): the user's keyed poses only read that way (a step's thigh
//   forward, a held torch's forearm in front), 2026-12-10. It adds them,
//   and scales it; keyframes linear, smooth (Catmull-Rom), step or bezier, a
//   keyframe with two data points jumping from the first to the second.
//   Loop modes: loop (wraps), once (the bone back at rest after the end), hold
//   (stays on the last frame).
//   Locators and null objects are points on their bone (sockets: where a hand
//   grips).
// What can't be read goes in warnings.
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/mat.h"
#include "engine/vec.h"

namespace bxbe {

struct RigBone {
  std::string name;
  int parent = -1;  // an earlier bone, or -1: the model's own frame
  Vec3 pivot;       // units, in the model's rest frame
  Vec3 rotation;    // its rest rotation, degrees
};

// A face's uv in texture pixels (u0, v0, u1, v1: Blockbench's order, u1 < u0
// mirrored) and its quarter turns on the texture.
struct RigFace {
  std::array<float, 4> uv{};
  int turns = 0;
};
struct RigCube {
  std::string name;
  int bone = -1;      // -1: on the model's own frame
  Vec3 from, to;      // its corners, inflate added, in the rest frame (before its own turn)
  Vec3 origin;        // what it turns about
  Vec3 rotation;      // its own turn, degrees
  std::array<std::optional<RigFace>, 6> faces;  // +x -x +y -y +z -z (world/model.h kFaceDirs)
};
struct RigPoint {
  std::string name;
  int bone = -1;
  Vec3 at;  // units, in the rest frame
};

enum class RigEase : uint8_t { Linear, Smooth, Step, Bezier };
struct RigKey {
  double time = 0;
  Vec3 pre, post;  // the value arriving and leaving (the same unless split)
  RigEase ease = RigEase::Linear;
  // Bezier handles, per axis: seconds and value from the key.
  Vec3 leftTime{-0.1, -0.1, -0.1}, leftValue, rightTime{0.1, 0.1, 0.1}, rightValue;
};
enum class RigChannel : uint8_t { Rotation, Position, Scale };
struct RigTrack {
  int bone = 0;
  std::array<std::vector<RigKey>, 3> keys;  // by RigChannel, sorted by time
};
enum class RigLoop : uint8_t { Once, Loop, Hold };
struct RigAnimation {
  std::string name;
  double length = 0;  // seconds; 0 in the file: its last key's time
  RigLoop loop = RigLoop::Once;
  std::vector<RigTrack> tracks;
};

struct Rig {
  std::string name;
  std::vector<RigBone> bones;  // parents before their children
  std::vector<RigCube> cubes;
  std::vector<RigPoint> points;
  std::vector<RigAnimation> animations;
  // The texture, sRGB, rows top-down, and its LabPBR maps (empty: none).
  std::vector<uint8_t> rgba, normals, specular;
  int width = 0, height = 0;
  double pixelsPerUnit = 1;  // the texture's pixels a uv unit (2 for the characters)
  // An animated texture: frames stacked down it, each frameHeight pixels, frameSeconds each (1: still).
  int frames = 1, frameHeight = 0;
  double frameSeconds = 0;
  std::vector<std::string> warnings;

  int bone(std::string_view name) const;  // -1 when there's none
  const RigAnimation* animation(std::string_view name) const;
};

std::optional<Rig> parseRig(std::string_view text, const std::string& name, const std::filesystem::path& dir,
                            std::string* error);
std::optional<Rig> loadRig(const std::filesystem::path& file, const std::string& name, std::string* error);

// --- Posing ---
// What an animation (or code: the procedural walk, IK) adds to each bone, in
// Blockbench's animator values: degrees, units, scale factors.
struct BonePose {
  Vec3 rotation, position, scale{1, 1, 1};
};
using RigPose = std::vector<BonePose>;  // one a bone
RigPose restPose(const Rig& rig);

// A channel's value at time t (seconds, on the animation's own clock: no
// looping here). nullopt for no keys.
std::optional<Vec3> sampleKeys(const std::vector<RigKey>& keys, double t);
// The animation's clock at t seconds since it began: wrapped, held or past the
// end (nullopt: a once animation that has ended).
std::optional<double> animationTime(const RigAnimation& anim, double t);
// Adds an animation at t seconds since it began to pose, weighted (rotation
// and position scaled by weight, scale eased toward its value).
void applyAnimation(const Rig& rig, const RigAnimation& anim, double t, double weight, RigPose& pose);

// Each bone's frame in the model's (units): a point v of the rest frame on bone
// b goes to bones[b] * (v - b's pivot).
std::vector<Mat4> boneMatrices(const Rig& rig, const RigPose& pose);
// A cube's corners from..to (before its own turn) to the posed model frame.
Mat4 cubeMatrix(const Rig& rig, const RigCube& cube, const std::vector<Mat4>& bones);
// A point of the rest frame on bone b, posed.
Vec3 posedPoint(const Rig& rig, int bone, const Vec3& at, const std::vector<Mat4>& bones);

// --- Turning bones in code (the procedural walk, IK) ---
// Turns a bone about its joint, `degrees` round `axis` (right-handed), an axis
// of the model's frame (y up, the front -z), on top of its pose: the pose's
// rotation becomes the turn's Blockbench angles.
void turnBone(const Rig& rig, RigPose& pose, int bone, const Vec3& axis, double degrees);
// Turns a bone the least way that points the line from its joint through
// `through` (a point of the rest frame on it: a child's joint, a toe) at
// `target` (the model's frame).
void aimBone(const Rig& rig, RigPose& pose, int bone, const Vec3& through, const Vec3& target);

}  // namespace bxbe
