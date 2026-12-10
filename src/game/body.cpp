#include "game/body.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numbers>
#include <string>

#include "engine/cvar.h"
#include "engine/world/ground.h"
#include "engine/world/scale.h"

namespace bxbe {
namespace {

// The yaw that turns the model's front (-z) to a world facing (0 N, 1 E, 2 S, 3 W).
double facingYaw(int facing) { return -facing * std::numbers::pi / 2; }

double wrapAngle(double a) { return std::remainder(a, 2 * std::numbers::pi); }

// GaitShape's numbers, in its order: the cvar's name after walk_ / sprint_, its range and help.
struct ShapeCvar {
  double GaitShape::*field;
  const char* name;
  double min, max;
  const char* help;
};
constexpr ShapeCvar kShape[] = {
    {&GaitShape::cadence, "cadence", 0.5, 12, "steps a second"},
    {&GaitShape::stance, "stance", 0.1, 0.9, "the share of a foot's cycle it's on the ground"},
    {&GaitShape::lift, "lift", 0, 10, "units the swinging foot rises (24 a block)"},
    {&GaitShape::heel, "heel", 0, 60, "degrees the heel rises before the foot leaves"},
    {&GaitShape::crouch, "crouch", 0, 4, "units the hips drop, past what reaching the feet takes"},
    {&GaitShape::bob, "bob", 0, 3, "units the hips rise and fall"},
    {&GaitShape::lean, "lean", -10, 40, "degrees the chest leans forward"},
    {&GaitShape::arms, "arms", 0, 90, "degrees each arm swings either way"},
    {&GaitShape::elbows, "elbows", 0, 120, "degrees the elbows bend"},
    {&GaitShape::twist, "twist", 0, 30, "degrees the hips turn with the legs"},
    {&GaitShape::sway, "sway", 0, 2, "units the hips go over the foot on the ground"},
    {&GaitShape::track, "track", -3, 3, "units each ankle comes in from the T-pose's gap while moving"},
    {&GaitShape::reach, "reach", 0, 2, "the share of the ground's pace a foot leaves and lands at (1 smooth; more, a longer follow-through)"},
    {&GaitShape::kick, "kick", 0, 10, "units the heel kicks up behind, after the foot trails back"},
    {&GaitShape::level, "level", 0, 1, "0 the hips rise over a planted leg (walk), 1 they stay level (run)"},
    {&GaitShape::fold, "fold", 0, 90, "degrees the forearms turn in toward the middle"},
    {&GaitShape::bounce, "bounce", 0, 3, "units the chest gives on each landing"},
};

}  // namespace

const RigAnimation* findAnimation(const Rig& rig, std::string_view name) {
  for (const RigAnimation& a : rig.animations) {
    if (a.name.size() == name.size() &&
        std::equal(a.name.begin(), a.name.end(), name.begin(), [](char x, char y) {
          return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
        })) {
      return &a;
    }
  }
  return nullptr;
}

Body::Body(const World& world, CvarRegistry& cvars)
    : world_(world),
      gaitOn_(cvars.addBool("gait", true, "the player's rig walks and sprints by the procedural gait (world/gait.h)")),
      blend_(cvars.addFloat("gait_blend", GaitParams{}.blendTime, 0.01, 1, "seconds the gait takes to fade in or out")) {
  const GaitParams defaults;
  static constexpr const char* kGait[2] = {"walk", "sprint"};
  for (int g = 0; g < 2; ++g) {
    const GaitShape& shape = g == 0 ? defaults.walk : defaults.run;
    for (const ShapeCvar& c : kShape) {
      shape_[g].push_back(&cvars.addFloat(std::string(kGait[g]) + "_" + c.name, shape.*c.field, c.min, c.max,
                                          std::string(c.help) + (g == 0 ? " (walking)" : " (sprinting)")));
    }
  }
}

GaitParams Body::params() const {
  GaitParams p;
  for (int g = 0; g < 2; ++g) {
    GaitShape& shape = g == 0 ? p.walk : p.run;
    for (size_t i = 0; i < std::size(kShape); ++i) shape.*kShape[i].field = shape_[g][i]->getFloat();
  }
  p.blendTime = blend_.getFloat();
  return p;
}

void Body::reset(const Character& c) {
  feet_ = c.walker.position;
  at_ = c.walker.at;
  facing_ = c.facing;
  yaw_ = target_ = facingYaw(c.facing);
  yawSpeed_ = 0;
  velocity_ = {};
  gait_ = {};
  placed_ = true;
}

void Body::update(const Character& c, double dt, const Rig* rig) {
  const Vec3 feet = c.walker.position;
  const double dx = feet.x - feet_.x, dz = feet.z - feet_.z;
  if (!placed_ || dx * dx + dz * dz > 4) {  // spawned, or put somewhere: no turn or step across it
    reset(c);
  } else {
    if (c.moving && dx * dx + dz * dz > 1e-10) {
      target_ = std::atan2(-dx, -dz);  // the front toward the step
    } else if (c.facing != facing_) {
      target_ = facingYaw(c.facing);  // turned in place (a key into a wall)
    }
    facing_ = c.facing;
    if (dt > 0) velocity_ = c.moving ? Vec3{dx / dt, 0, dz / dt} : Vec3{};
    feet_ = feet;
    at_ = c.walker.at;
    // The turn: a critically damped spring, solved exactly for the step (any dt).
    if (dt > 0) {
      const double x = wrapAngle(yaw_ - target_), q = yawSpeed_ + kTurnRate * x, e = std::exp(-kTurnRate * dt);
      yaw_ = wrapAngle(target_ + (x + q * dt) * e);
      yawSpeed_ = (yawSpeed_ - kTurnRate * q * dt) * e;
    }
    clock_ += dt;
    if (dt > 0) stepGait(gait_, c.moving ? std::sqrt(dx * dx + dz * dz) / dt : 0.0, dt, params());
  }
  if (rig) pose(*rig, dt);
}

RigDraw Body::idle(const Rig& rig) const {
  RigDraw d;
  d.rig = &rig;
  d.pose = restPose(rig);
  const RigAnimation* idle = holding_ ? findAnimation(rig, "idle_heldtorch") : nullptr;
  if (!idle) idle = findAnimation(rig, "idle");
  if (idle) {
    const double t = idle->length > 0 ? std::fmod(clock_, idle->length) : 0;
    applyAnimation(rig, *idle, t, 1, d.pose);
  }
  d.place = rigPlacement(feet_, yaw_);
  return d;
}

void Body::pose(const Rig& rig, double dt) {
  draw_ = idle(rig);
  if (!gaitOn_.getBool()) return;
  // The ground in the rig's frame: a point of it to the world, the ground there, back in units from his feet.
  const double unit = kBlockMetres / kModelUnits;
  const Mat4 place = draw_.place;
  const GaitGround ground = [this, place, unit](double x, double z) {
    const auto p = place.apply(x, 0, z);
    return (groundHeightAt(world_, at_, p[0], p[2]) - feet_.y) / unit;
  };
  GaitBones bones = findGaitBones(rig);
  if (holding_) bones.arm[0] = bones.forearm[0] = -1;  // the torch arm stays as the idle holds it
  poseGait(rig, bones, gait_, params(), GaitFrame{feet_, yaw_, unit, dt, velocity_}, draw_.pose, &ground);
}

std::optional<RigDraw> Body::held(const Rig& rig, const Rig& prop) const {
  const int hand = rig.bone("Hand_R");
  if (hand < 0) return std::nullopt;
  const RigDraw body = draw(rig);
  const std::vector<Mat4> bones = boneMatrices(rig, body.pose);
  const auto point = [](const Mat4& m, const Vec3& v, double w) {
    const auto r = m.apply(v.x, v.y, v.z, w);
    return Vec3{r[0], r[1], r[2]};
  };
  // The socket, in the rig's units.
  std::optional<Vec3> socket;
  for (const RigPoint& p : rig.points) {
    if (p.bone == hand) {
      socket = posedPoint(rig, hand, p.at, bones);
      break;
    }
  }
  for (size_t i = 0; !socket && i < rig.cubes.size(); ++i) {
    const RigCube& c = rig.cubes[i];
    if (c.bone == hand) socket = point(cubeMatrix(rig, c, bones), (c.from + c.to) * 0.5, 1);
  }
  if (!socket) socket = posedPoint(rig, hand, rig.bones[hand].pivot, bones);
  // The grip, in the prop's units.
  Vec3 grip;
  if (!prop.points.empty()) {
    grip = prop.points.front().at;
  } else {
    Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
    for (const RigCube& c : prop.cubes) {
      const Vec3 a = c.from, b = c.to;
      if (rigCubeIsLight(c) || std::abs(b.x - a.x) < 1e-6 || std::abs(b.y - a.y) < 1e-6 || std::abs(b.z - a.z) < 1e-6) continue;
      lo = {std::min({lo.x, a.x, b.x}), std::min({lo.y, a.y, b.y}), std::min({lo.z, a.z, b.z})};
      hi = {std::max({hi.x, a.x, b.x}), std::max({hi.y, a.y, b.y}), std::max({hi.z, a.z, b.z})};
    }
    if (lo.x <= hi.x) grip = {(lo.x + hi.x) / 2, lo.y + (hi.y - lo.y) / 3, (lo.z + hi.z) / 2};
  }
  // The hand's frame: the prop's x along its x, its up along -z, its z along y.
  const auto axis = [&](const Vec3& v) {
    const Vec3 a = point(bones[hand], v, 0);
    const double len = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    return len > 1e-12 ? a * (1 / len) : v;
  };
  const Vec3 px = axis({1, 0, 0}), py = axis({0, 0, -1}), pz = axis({0, 1, 0});
  const Vec3 origin = *socket - (px * grip.x + py * grip.y + pz * grip.z);
  Mat4 m = Mat4::identity();
  const Vec3 cols[4] = {px, py, pz, origin};
  for (int c = 0; c < 4; ++c) {
    m.m[0][c] = static_cast<float>(cols[c].x);
    m.m[1][c] = static_cast<float>(cols[c].y);
    m.m[2][c] = static_cast<float>(cols[c].z);
  }
  RigDraw d;
  d.rig = &prop;
  d.pose = restPose(prop);
  d.place = body.place * m;
  d.feet = Vec3{body.place.m[0][3], body.place.m[1][3], body.place.m[2][3]};  // Tier C lights it as his body
  if (prop.frames > 1 && prop.frameSeconds > 0) d.frame = static_cast<int>(clock_ / prop.frameSeconds);  // its flame flickers
  return d;
}

std::optional<Vec3> Body::heldLight(const RigDraw& prop) {
  if (!prop.rig) return std::nullopt;
  const std::vector<Mat4> bones = boneMatrices(*prop.rig, prop.pose);
  for (const RigCube& c : prop.rig->cubes) {
    if (!rigCubeIsLight(c)) continue;
    const Vec3 mid = (c.from + c.to) * 0.5;
    const auto r = (prop.place * cubeMatrix(*prop.rig, c, bones)).apply(mid.x, mid.y, mid.z, 1);
    return Vec3{r[0], r[1], r[2]};
  }
  return std::nullopt;
}

RigDraw Body::draw(const Rig& rig) const { return draw_.rig == &rig ? draw_ : idle(rig); }

}  // namespace bxbe
