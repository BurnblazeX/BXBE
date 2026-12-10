// --- Bones turned in code, and the procedural gait (world/gait.h) ---
#include <doctest/doctest.h>

#include <cmath>
#include <cstdlib>
#include <numbers>
#include <vector>
#include <array>
#include <optional>
#include <string>

#include "engine/world/gait.h"
#include "engine/world/movement.h"
#include "engine/world/rig.h"

using namespace bxbe;

namespace {

// Hips at 11 on a torso, two legs of a 4 thigh and a 5 shin, ankles at 2, feet
// reaching 3 in front; an arm hanging from a chest.
const char* kBiped = R"json({
  "meta": {"format_version": "5.0", "model_format": "free"},
  "resolution": {"width": 16, "height": 16},
  "elements": [
    {"uuid": "fr", "name": "FootR", "type": "cube", "from": [1, 0, -3], "to": [3, 2, 1], "faces": {}},
    {"uuid": "fl", "name": "FootL", "type": "cube", "from": [-3, 0, -3], "to": [-1, 2, 1], "faces": {}}
  ],
  "groups": [
    {"uuid": "t", "name": "Torso", "origin": [0, 11, 0]},
    {"uuid": "c", "name": "Chest", "origin": [0, 15, 0]},
    {"uuid": "a", "name": "Arm_R", "origin": [4, 20, 0]},
    {"uuid": "f", "name": "Forearm_R", "origin": [4, 15, 0]},
    {"uuid": "lr", "name": "Leg_R", "origin": [2, 11, 0]},
    {"uuid": "sr", "name": "LowerLeg_R", "origin": [2, 7, 0]},
    {"uuid": "ar", "name": "Foot_R", "origin": [2, 2, 0]},
    {"uuid": "ll", "name": "Leg_L", "origin": [-2, 11, 0]},
    {"uuid": "sl", "name": "LowerLeg_L", "origin": [-2, 7, 0]},
    {"uuid": "al", "name": "Foot_L", "origin": [-2, 2, 0]}
  ],
  "outliner": [
    {"uuid": "t", "children": [
      {"uuid": "c", "children": [{"uuid": "a", "children": [{"uuid": "f", "children": []}]}]},
      {"uuid": "lr", "children": [{"uuid": "sr", "children": [{"uuid": "ar", "children": ["fr"]}]}]},
      {"uuid": "ll", "children": [{"uuid": "sl", "children": [{"uuid": "al", "children": ["fl"]}]}]}]}
  ]
})json";

Rig biped() {
  std::string error;
  std::optional<Rig> rig = parseRig(kBiped, "biped", {}, &error);
  REQUIRE_MESSAGE(rig, error);
  return *rig;
}

Vec3 jointOf(const Rig& rig, const RigPose& pose, int bone) {
  return posedPoint(rig, bone, rig.bones[bone].pivot, boneMatrices(rig, pose));
}

void checkNear(const Vec3& a, const Vec3& b, double eps = 1e-3) {
  CHECK(a.x == doctest::Approx(b.x).epsilon(eps).scale(1));
  CHECK(a.y == doctest::Approx(b.y).epsilon(eps).scale(1));
  CHECK(a.z == doctest::Approx(b.z).epsilon(eps).scale(1));
}

}  // namespace

TEST_CASE("a bone turns about an axis of the model's frame, whatever its parent's turn") {
  const Rig rig = biped();
  const int arm = rig.bone("Arm_R"), fore = rig.bone("Forearm_R"), chest = rig.bone("Chest");
  RigPose pose = restPose(rig);
  // A hanging arm turned +90 about x swings forward (-z): its elbow from below the shoulder to in front.
  turnBone(rig, pose, arm, {1, 0, 0}, 90);
  checkNear(jointOf(rig, pose, fore), {4, 20, -5});
  CHECK(pose[arm].rotation.x == doctest::Approx(-90));  // Blockbench's animator negates x

  // The chest turned a quarter about y first: the arm still swings about the model's x.
  pose = restPose(rig);
  turnBone(rig, pose, chest, {0, 1, 0}, 90);
  const Vec3 shoulder = jointOf(rig, pose, arm);
  turnBone(rig, pose, arm, {1, 0, 0}, 90);
  const Vec3 elbow = jointOf(rig, pose, fore);
  checkNear(elbow - shoulder, {0, 0, -5});

  // Aimed: the line to the elbow points where it's told.
  pose = restPose(rig);
  aimBone(rig, pose, arm, rig.bones[fore].pivot, {14, 20, 0});
  checkNear(jointOf(rig, pose, fore), {9, 20, 0});
}

TEST_CASE("the gait's clock: the speed eased in, the stride moving on, faded in and out") {
  GaitParams params;
  GaitState s;
  for (int i = 0; i < 60; ++i) stepGait(s, kWalkSpeed, 1.0 / 60, params);
  CHECK(s.speed == doctest::Approx(kWalkSpeed).epsilon(0.01));
  CHECK(s.weight == doctest::Approx(1));
  // A second at a walk: cadence / 2 strides, less the ease's start.
  const double before = s.phase;
  for (int i = 0; i < 30; ++i) stepGait(s, kWalkSpeed, 1.0 / 60, params);
  CHECK(std::fmod(s.phase - before + 1, 1) == doctest::Approx(std::fmod(params.walk.cadence / 4, 1)).epsilon(0.01));
  for (int i = 0; i < 60; ++i) stepGait(s, 0, 1.0 / 60, params);
  CHECK(s.weight == 0);
  // Between the two speeds, the numbers blend.
  CHECK(gaitShape(params, (kWalkSpeed + kRunSpeed) / 2).cadence ==
        doctest::Approx((params.walk.cadence + params.run.cadence) / 2));
}

TEST_CASE("the gait plants a landing foot in front, knee forward, and swings the other up") {
  const Rig rig = biped();
  const GaitBones b = findGaitBones(rig);
  REQUIRE(b.legs());
  CHECK(b.toe == doctest::Approx(3));
  GaitParams params;
  GaitState s;
  s.speed = kWalkSpeed;
  s.weight = 1;
  s.phase = 0;  // the right foot lands
  RigPose pose = restPose(rig);
  const double unit = 1.5 / 24;
  poseGait(rig, b, s, params, GaitFrame{{}, 0, unit}, pose);
  const double stride = kWalkSpeed * params.walk.stance * (2 / params.walk.cadence) / unit;
  const Vec3 ankle = jointOf(rig, pose, b.foot[0]);
  checkNear(ankle, {2 - params.walk.track, 2, -stride / 2}, 0.02);  // the rest pose's gap, less the track
  // The knee in front of the line from hip to ankle.
  const Vec3 hip = jointOf(rig, pose, b.leg[0]), knee = jointOf(rig, pose, b.shin[0]);
  const double t = (knee.y - hip.y) / (ankle.y - hip.y);
  CHECK(knee.z < hip.z + (ankle.z - hip.z) * t);
  CHECK(hip.y < 11);  // the hips down, so the planted foot is reached
  // The left foot is half a stride on: in the air, above the ground.
  CHECK(jointOf(rig, pose, b.foot[1]).y > 2.5);
  // The arm on the landing foot's side swings back (the other's forward).
  CHECK(jointOf(rig, pose, rig.bone("Forearm_R")).z > 0);
}

TEST_CASE("standing on a slope: each foot on the ground under it, its sole along it, the hips down to the lower") {
  const Rig rig = biped();
  const GaitBones b = findGaitBones(rig);
  GaitState s;  // standing: no gait, only the ground
  // Rising toward +x (to the right foot): half a unit a unit.
  const GaitGround ground = [](double x, double) { return 0.5 * x; };
  RigPose pose = restPose(rig);
  poseGait(rig, b, s, GaitParams{}, GaitFrame{{}, 0, 1.5 / 24}, pose, &ground);
  const std::vector<Mat4> bones = boneMatrices(rig, pose);
  const Vec3 right = posedPoint(rig, b.foot[0], rig.bones[b.foot[0]].pivot, bones);
  const Vec3 left = posedPoint(rig, b.foot[1], rig.bones[b.foot[1]].pivot, bones);
  CHECK(right.y == doctest::Approx(2 + 0.5 * right.x).epsilon(0.02));
  CHECK(left.y == doctest::Approx(2 + 0.5 * left.x).epsilon(0.02));
  // The sole rolled with the ground: the foot's +x side higher than its -x side.
  const Vec3 side = posedPoint(rig, b.foot[0], rig.bones[b.foot[0]].pivot + Vec3{1, 0, 0}, bones);
  CHECK(side.y - right.y == doctest::Approx(0.5 * (side.x - right.x)).epsilon(0.05));
  CHECK(jointOf(rig, pose, b.leg[1]).y < 11);  // the hips down so the lower (left) foot is reached
}

TEST_CASE("a foot whose toes would go into a riser stands back off it on its own tread") {
  const Rig rig = biped();
  const GaitBones b = findGaitBones(rig);
  GaitState s;
  // A step 8 units up from 1 unit in front of the ankles (toes reach 3).
  const GaitGround ground = [](double, double z) { return z < -1 ? 8.0 : 0.0; };
  RigPose pose = restPose(rig);
  poseGait(rig, b, s, GaitParams{}, GaitFrame{{}, 0, 1.5 / 24}, pose, &ground);
  const std::vector<Mat4> bones = boneMatrices(rig, pose);
  for (int i = 0; i < 2; ++i) {
    const Vec3 ankle = posedPoint(rig, b.foot[i], rig.bones[b.foot[i]].pivot, bones);
    const Vec3 toes = posedPoint(rig, b.foot[i], rig.bones[b.foot[i]].pivot + Vec3{0, 0, -b.toe}, bones);
    CHECK(ankle.y == doctest::Approx(2).epsilon(0.02));
    CHECK(toes.z > -1);  // short of the riser
  }
}

namespace {

// A walk along -z (north) at speed for so many 60 Hz frames, then standing:
// each frame's ankles in the world (metres) and whether each foot is planted.
struct Frame {
  std::array<Vec3, 2> ankle;
  std::array<bool, 2> down;
  bool settled;
};
std::vector<Frame> walkThenStand(const Rig& rig, int walking, int standing, double turnAt = -1) {
  const GaitBones b = findGaitBones(rig);
  const GaitParams params;
  const double unit = 1.5 / 24, dt = 1.0 / 60;
  GaitState s;
  Vec3 feet{};
  double yaw = 0;
  std::vector<Frame> out;
  for (int f = 0; f < walking + standing; ++f) {
    const double speed = f < walking ? kWalkSpeed : 0;
    if (f < walking) feet.z -= speed * dt;
    if (turnAt >= 0 && f >= walking) yaw = std::min(turnAt, yaw + 6 * dt);  // turning on the spot
    stepGait(s, speed, dt, params);
    RigPose pose = restPose(rig);
    poseGait(rig, b, s, params, GaitFrame{feet, yaw, unit, dt, Vec3{0, 0, -speed}}, pose);
    const std::vector<Mat4> bones = boneMatrices(rig, pose);
    const Mat4 place = Mat4::identity();
    Frame fr{};
    for (int i = 0; i < 2; ++i) {
      const Vec3 a = posedPoint(rig, b.foot[i], rig.bones[b.foot[i]].pivot, bones);
      // The rig's frame to the world's (rigPlacement's).
      const double c = std::cos(yaw), n = std::sin(yaw);
      fr.ankle[i] = {feet.x + unit * (c * a.x + n * a.z), feet.y + unit * a.y, feet.z + unit * (-n * a.x + c * a.z)};
      fr.down[i] = s.feet[i].down;
    }
    (void)place;
    fr.settled = s.settled;
    out.push_back(fr);
  }
  return out;
}

}  // namespace

TEST_CASE("a planted foot stays where it landed in the world, walking or stopping") {
  const Rig rig = biped();
  const std::vector<Frame> frames = walkThenStand(rig, 90, 90);
  int planted = 0;
  for (size_t f = 1; f < frames.size(); ++f) {
    for (int i = 0; i < 2; ++i) {
      if (!frames[f].down[i] || !frames[f - 1].down[i]) continue;
      ++planted;
      const Vec3 a = frames[f].ankle[i], p = frames[f - 1].ankle[i];
      // Its ankle may roll up off the toes, but never slides.
      CHECK(std::hypot(a.x - p.x, a.z - p.z) < 0.01);
    }
  }
  CHECK(planted > 60);
  // Stopped, it steps the feet back under the body and stops the clock.
  CHECK(frames.back().settled);
  CHECK(frames.back().down[0]);
  CHECK(frames.back().down[1]);
}

TEST_CASE("the feet never jump from one frame to the next, starting, walking or stopping") {
  const Rig rig = biped();
  const std::vector<Frame> frames = walkThenStand(rig, 120, 90);
  double worst = 0;
  for (size_t f = 1; f < frames.size(); ++f) {
    for (int i = 0; i < 2; ++i) {
      const Vec3 d = frames[f].ankle[i] - frames[f - 1].ankle[i];
      worst = std::max(worst, std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z));
    }
  }
  // At a 4 m/s walk a swinging foot goes about twice the body's speed: 0.13 m a frame, not a jump.
  CHECK(worst < 0.2);
}

TEST_CASE("a body turned on the spot steps its feet round under it") {
  const Rig rig = biped();
  const std::vector<Frame> frames = walkThenStand(rig, 1, 150, std::numbers::pi / 2);
  bool stepped = false;
  for (const Frame& f : frames) stepped = stepped || !f.down[0] || !f.down[1];
  CHECK(stepped);
  CHECK(frames.back().settled);
}
