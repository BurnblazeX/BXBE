#include "engine/world/gait.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numbers>
#include <string_view>

#include "engine/world/movement.h"

namespace bxbe {
namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kSpeedEase = 0.03;  // seconds: the speed eased (a tick's steps aren't even; longer and a start's steps lag the body)
constexpr double kMoving = 0.2;      // m/s: slower is standing
constexpr double kStyleEase = 0.2;   // seconds: the speed the style's blended by, eased

int boneNamed(const Rig& rig, std::string_view name) {
  for (size_t i = 0; i < rig.bones.size(); ++i) {
    const std::string& n = rig.bones[i].name;
    if (n.size() == name.size() && std::equal(n.begin(), n.end(), name.begin(), [](char a, char b) {
          return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
        })) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

double smooth(double e0, double e1, double x) {
  const double t = std::clamp((x - e0) / (e1 - e0), 0.0, 1.0);
  return t * t * (3 - 2 * t);
}
double lerp(double a, double b, double t) { return a + (b - a) * t; }
double wrapAngle(double a) { return std::remainder(a, 2 * kPi); }
double frac(double x) { return x - std::floor(x); }
double length(const Vec3& v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(const Vec3& a, const Vec3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec3 normalised(const Vec3& v) {
  const double l = length(v);
  return l > 1e-12 ? v * (1 / l) : Vec3{};
}

constexpr Vec3 kRight{1, 0, 0}, kUp{0, 1, 0}, kFront{0, 0, -1};

}  // namespace

GaitBones findGaitBones(const Rig& rig) {
  GaitBones b;
  b.torso = boneNamed(rig, "Torso");
  b.chest = boneNamed(rig, "Chest");
  b.head = boneNamed(rig, "Head");
  static constexpr const char* kSide[2] = {"_R", "_L"};
  for (int s = 0; s < 2; ++s) {
    const std::string side = kSide[s];
    b.arm[s] = boneNamed(rig, "Arm" + side);
    b.forearm[s] = boneNamed(rig, "Forearm" + side);
    b.leg[s] = boneNamed(rig, "Leg" + side);
    b.shin[s] = boneNamed(rig, "LowerLeg" + side);
    b.foot[s] = boneNamed(rig, "Foot" + side);
  }
  // The toes: the foot's cubes' farthest reach in front of its ankle.
  if (b.foot[0] >= 0) {
    double toe = 0;
    for (const RigCube& c : rig.cubes) {
      if (c.bone == b.foot[0]) toe = std::max(toe, rig.bones[b.foot[0]].pivot.z - std::min(c.from.z, c.to.z));
    }
    if (toe > 0) b.toe = toe;
    double heel = 0;
    for (const RigCube& c : rig.cubes) {
      if (c.bone == b.foot[0]) heel = std::max(heel, std::max(c.from.z, c.to.z) - rig.bones[b.foot[0]].pivot.z);
    }
    if (heel > 0) b.heel = heel;
  }
  return b;
}

GaitShape gaitShape(const GaitParams& p, double speed) {
  const double t = std::clamp((speed - kWalkSpeed) / (kRunSpeed - kWalkSpeed), 0.0, 1.0);
  const GaitShape& a = p.walk;
  const GaitShape& b = p.run;
  return {lerp(a.cadence, b.cadence, t), lerp(a.stance, b.stance, t), lerp(a.lift, b.lift, t),
          lerp(a.heel, b.heel, t),       lerp(a.crouch, b.crouch, t), lerp(a.bob, b.bob, t),
          lerp(a.lean, b.lean, t),       lerp(a.arms, b.arms, t),     lerp(a.elbows, b.elbows, t),
          lerp(a.twist, b.twist, t),     lerp(a.sway, b.sway, t),     lerp(a.track, b.track, t),
          lerp(a.reach, b.reach, t),     lerp(a.kick, b.kick, t),     lerp(a.level, b.level, t),
          lerp(a.fold, b.fold, t),       lerp(a.bounce, b.bounce, t)};
}

namespace {
// From standing: the left foot half way through its stance (it's under the
// body), the right half way through its swing, so the first step is half a
// stride's (from under the body to ahead of it) in half a swing's time.
void unsettle(GaitState& s, double stance) {
  s.settled = false;
  s.phase = 0.5 + stance / 2;
}
}  // namespace

// The steps a second: the gait's, fewer slower than a walk, more on a grade
// (shorter: the stride is the speed's) so a step climbs no more than a leg can. Stopping, the steps that bring the
// feet back under the body go at a walk's.
namespace {
double stepCadence(const GaitState& s, const GaitShape& g, const GaitParams& p, bool moving) {
  if (!moving) return gaitShape(p, kWalkSpeed).cadence;
  const double cadence = g.cadence * std::max(0.5, std::sqrt(std::min(1.0, s.speed / kWalkSpeed)));
  // A step (speed / cadence long) climbs no more than stepRise: stairs one tread a step, never two.
  return std::max(cadence, s.speed * s.grade / std::max(s.stepRise, 0.05));
}
}  // namespace

void stepGait(GaitState& s, double speed, double dt, const GaitParams& p) {
  if (dt <= 0) return;
  s.speed += (speed - s.speed) * (1 - std::exp(-dt / kSpeedEase));
  s.style += (s.speed - s.style) * (1 - std::exp(-dt / kStyleEase));
  const bool moving = s.speed > kMoving;
  const double target = moving ? 1.0 : 0.0;
  const double step = p.blendTime > 0 ? dt / p.blendTime : 1.0;
  s.weight = target > s.weight ? std::min(target, s.weight + step) : std::max(target, s.weight - step);
  // Slower than a walk, fewer steps (and shorter ones: poseGait's stride is the speed's).
  const GaitShape g = gaitShape(p, s.speed);
  if (moving && s.settled) unsettle(s, std::clamp(g.stance, 0.05, 0.95));
  const double cadence = stepCadence(s, g, p, moving);
  if (!s.settled) s.phase = frac(s.phase + cadence / 2 * dt);
}

namespace {

// Where a foot stands: the ground's height under its ankle and the way the
// ground faces, the ankle moved along the front (z) to fit it on one tread.
struct FootPlace {
  double z = 0;
  double height = 0;
  Vec3 normal = kUp;
};

constexpr double kMaxTilt = 0.84;   // tan 40 degrees: steeper between heel and toe is a tread's edge, not a slope
constexpr double kOnPlane = 0.5;    // units the ankle may sit off the heel-to-toe line and still be on a slope
constexpr double kSide = 1.5;       // units to each side of the ankle sampled
constexpr double kEdgeRoom = 0.2;   // units kept between a foot and a riser
constexpr double kRestSlack = 0.6;  // units a standing foot may be off its place under the body (else it steps)
constexpr double kRestTurn = 0.35;  // radians it may point off the body's way
constexpr double kFullStep = 4;     // units of step that get the whole lift (shorter, less)
constexpr double kLandPitch = 10;   // degrees a foot lands toes up
constexpr double kClearSlope = 1;   // units a swinging foot must be over the ground a unit off its path (45 degrees)
constexpr double kClearSpring = 40; // per second: a swinging foot's coming down past an edge (critically damped)
constexpr double kDownEarly = 0.3;  // of a swing: stepping down a whole step, the foot's out over its landing this soon, then comes down
constexpr int kClearSamples = 48;   // the most points along a swing's path its clearance looks at
constexpr double kClearStep = 1;    // units between them
constexpr double kLandSpring = 60;  // per second: a swinging foot's landing's spring (critically damped)
constexpr double kHipSpring = 60;   // per second: the hips' height's spring (critically damped), smoothing kinks
constexpr double kMinDrop = 0.3;    // of a leg's length: a swinging ankle kept at least this far below its hip
constexpr double kStretch = 1;      // units a planted foot may be left short of (hovering) so the hips can rise for that
constexpr double kStepRise = 0.8;     // of the hips' height over the ankles: the most a step climbs (a step taller, they quicken)
constexpr double kGradeSpan = 0.75;    // metres before and behind the body the grade is measured over
constexpr double kGradeEase = 0.15;    // seconds
constexpr double kTiptoe = 0.7071;  // sin 45 degrees: the most a planted foot rises onto its toes to push the hips up a step

double clearance(const GaitGround& g, double x, double z, double toe, double heel) {
  return std::max({g(x, z), g(x, z - toe), g(x, z + heel)});
}

// Where along [0, span] from z (toward -z if ahead) the ground first rises above level.
double edgeAt(const GaitGround& g, double x, double z, double span, double dir, double level) {
  double lo = 0, hi = span;
  for (int k = 0; k < 10; ++k) {
    const double m = (lo + hi) / 2;
    (g(x, z + dir * m) > level ? hi : lo) = m;
  }
  return hi;
}

// fit: moved along the front off a riser onto a tread (a foot about to land);
// else the ground just where it is (a foot planted there already).
FootPlace placeFoot(const GaitGround* ground, double x, double z, double toe, double heel, bool fit = true) {
  if (!ground) return {z, 0, kUp};
  const GaitGround& g = *ground;
  for (int tries = 0; tries < 2; ++tries) {
    const double h0 = g(x, z), ht = g(x, z - toe), hh = g(x, z + heel);
    const double sp = (ht - hh) / (toe + heel);
    const bool slope = std::abs(sp) <= kMaxTilt && std::abs(h0 - (hh + (ht - hh) * heel / (toe + heel))) <= kOnPlane;
    if (fit && !slope && tries == 0 && (ht > h0 + kOnPlane || hh > h0 + kOnPlane)) {
      // A riser where the foot would be: back off it onto this tread, or up past it onto the next, the nearer.
      if (ht > h0 + kOnPlane) {
        const double e = edgeAt(g, x, z, toe, -1, h0 + kOnPlane);
        const double back = toe - e + kEdgeRoom, on = e + heel + kEdgeRoom;
        z += back <= on ? back : -on;
      } else {
        const double e = edgeAt(g, x, z, heel, 1, h0 + kOnPlane);
        const double on = heel - e + kEdgeRoom, back = e + toe + kEdgeRoom;
        z += on <= back ? -on : back;
      }
      continue;
    }
    FootPlace out{z, h0, kUp};
    double pitch = sp;
    if (!slope) pitch = 0, out.height = std::max({h0, ht, hh});  // still off: on the highest under it
    const double hl = g(x - kSide, z), hr = g(x + kSide, z);
    double roll = (hr - hl) / (2 * kSide);
    if (std::abs(roll) > kMaxTilt || std::abs(h0 - (hl + hr) / 2) > kOnPlane) roll = 0, out.height = std::max({out.height, hl, hr});
    out.normal = normalised(Vec3{-roll, 1, pitch});  // the ground rising toward -z by pitch, +x by roll
    return out;
  }
  return {z, 0, kUp};
}

}  // namespace

void poseGait(const Rig& rig, const GaitBones& b, GaitState& s, const GaitParams& params, const GaitFrame& frame,
              RigPose& pose, const GaitGround* ground) {
  const double unitMetres = frame.unitMetres;
  if (!b.legs() || unitMetres <= 0) return;
  const double w = smooth(0, 1, s.weight);
  if (pose.size() < rig.bones.size()) pose.resize(rig.bones.size());
  // The rig's frame and the world's (rigPlacement's turn and scale).
  const double cy = std::cos(frame.yaw), sy = std::sin(frame.yaw);
  const auto toWorld = [&](const Vec3& q) {
    return Vec3{frame.feet.x + unitMetres * (cy * q.x + sy * q.z), frame.feet.y + unitMetres * q.y,
                frame.feet.z + unitMetres * (-sy * q.x + cy * q.z)};
  };
  const auto toRig = [&](const Vec3& q) {
    const double dx = (q.x - frame.feet.x) / unitMetres, dz = (q.z - frame.feet.z) / unitMetres;
    return Vec3{cy * dx - sy * dz, (q.y - frame.feet.y) / unitMetres, sy * dx + cy * dz};
  };
  // The steps by the speed; their style (arms, lean, lift...) by the slower-eased one.
  GaitShape g = gaitShape(params, s.style);
  {
    const GaitShape pace = gaitShape(params, s.speed);
    g.cadence = pace.cadence, g.stance = pace.stance;
  }
  const bool moving = s.speed > kMoving;
  // The ground's grade before and behind him (stairs, a slope), eased: on it
  // the steps quicken, each climbing at most kStepRise of the hips' height.
  s.stepRise = kStepRise * (rig.bones[b.leg[0]].pivot.y - rig.bones[b.foot[0]].pivot.y) * unitMetres;
  if (ground) {
    const double d = kGradeSpan / unitMetres;
    const double want = std::min(1.5, std::abs((*ground)(0, -d) - (*ground)(0, d)) / (2 * d));
    s.grade = frame.dt > 0 ? s.grade + (want - s.grade) * (1 - std::exp(-frame.dt / kGradeEase)) : want;
  } else {
    s.grade = 0;
  }
  const double cadence = stepCadence(s, g, params, moving);  // as stepGait's
  const double stance = std::clamp(g.stance, 0.05, 0.95);
  // The ground a foot covers while it's down: the body's speed for its time there.
  const double cycle = 2 / cadence;  // seconds a stride
  double stride = s.speed * stance * cycle / unitMetres;  // units

  // The pose as it was (the idle): its ankles and hips.
  const std::vector<Mat4> rest = boneMatrices(rig, pose);
  std::array<Vec3, 2> ankle, hip;
  std::array<double, 2> thigh{}, shin{}, reach{};
  for (int i = 0; i < 2; ++i) {
    ankle[i] = posedPoint(rig, b.foot[i], rig.bones[b.foot[i]].pivot, rest);
    hip[i] = posedPoint(rig, b.leg[i], rig.bones[b.leg[i]].pivot, rest);
    thigh[i] = length(rig.bones[b.shin[i]].pivot - rig.bones[b.leg[i]].pivot);
    shin[i] = length(rig.bones[b.foot[i]].pivot - rig.bones[b.shin[i]].pivot);
    reach[i] = (thigh[i] + shin[i]) * 0.995;  // a planted leg: all but straight
    // Moving, the feet land at the T-pose's gap (the idle may stand wider), less the track.
    const double restX = rig.bones[b.foot[i]].pivot.x;
    const double side = restX < 0 ? -1.0 : 1.0;
    ankle[i].x = lerp(ankle[i].x, restX - side * g.track, w);
  }
  const auto heelLift = [&](double pitchDeg) {  // the ankle's rise for the toes turned (heel up) or up (toes up)
    const double r = pitchDeg * kPi / 180;
    return r < 0 ? b.toe * std::sin(-r) : b.heel * std::sin(r);
  };
  stride = std::min(stride, 1.6 * std::min(reach[0], reach[1]));
  const double half = stride / 2;
  const double mid = stance / 2;
  const double sway = g.sway * std::cos(2 * kPi * (s.phase - mid)) * w;  // + over the right foot
  const double twist = g.twist * std::cos(2 * kPi * s.phase) * w;       // the right hip forward as its foot lands

  // The highest the hips can be for leg i's ankle at a: the leg's reach from it.
  const auto allowance = [&](int i, const Vec3& a) {
    const double dx = a.x - (hip[i].x + sway), dz = a.z - hip[i].z;
    return a.y + std::sqrt(std::max(reach[i] * reach[i] - dx * dx - dz * dz, 0.0));
  };
  const auto ankleAt = [&](int i, const FootPlace& f, double lift) {
    return Vec3{ankle[i].x, ankle[i].y + f.height + lift, f.z};
  };

  // Each foot's two steady places: where it lifts (half a stride back) and
  // lands (half ahead); standing, both are its place under the body.
  std::array<FootPlace, 2> from, to;
  std::array<double, 2> phase{}, liftA{}, landA{};
  for (int i = 0; i < 2; ++i) {
    phase[i] = frac(s.phase + 0.5 * i);
    from[i] = placeFoot(ground, ankle[i].x, ankle[i].z + half, b.toe, b.heel);
    to[i] = placeFoot(ground, ankle[i].x, ankle[i].z - half, b.toe, b.heel);
    liftA[i] = allowance(i, ankleAt(i, from[i], heelLift(-g.heel * w)));
    landA[i] = allowance(i, ankleAt(i, to[i], 0));
  }
  const auto stanceK = [&](int i) { return phase[i] / stance; };
  const auto swingK = [&](int i) { return (phase[i] - stance) / (1 - stance); };
  const auto stancePitch = [&](int i, double k) {  // rolling flat off the landing, the heel rising at the end
    return s.feet[i].landPitch * (1 - smooth(0, 0.25, k)) - g.heel * w * smooth(0.7, 1, k);
  };

  // Where a foot leaving now will land: half a stride ahead of where the body
  // will be by then (its velocity for the swing's time left), on a tread.
  // Ahead is the way it's going, which a body turning into a step may not face yet.
  const double going = std::hypot(frame.velocity.x, frame.velocity.z) > 0.1
                           ? std::atan2(-frame.velocity.x, -frame.velocity.z)
                           : frame.yaw;
  const auto foresee = [&](int i) {
    const double ahead = (1 - phase[i]) * cycle;  // seconds of swing left: the stride's rest
    const double cg = std::cos(going), sg = std::sin(going), ox = ankle[i].x, oz = ankle[i].z - half;
    const Vec3 w0 = frame.feet + Vec3{unitMetres * (cg * ox + sg * oz), 0, unitMetres * (-sg * ox + cg * oz)} +
                    frame.velocity * ahead;
    const Vec3 r = toRig(w0);
    const FootPlace fit = placeFoot(ground, r.x, r.z, b.toe, b.heel);
    return toWorld(Vec3{r.x, ankle[i].y + fit.height, fit.z});
  };

  // New feet (a spawn, a test): where a steady gait would have them now.
  if (!s.placed) {
    for (int i = 0; i < 2; ++i) {
      GaitFoot& f = s.feet[i];
      f = {};
      f.yaw = frame.yaw;
      if (!moving || phase[i] < stance) {
        const double z = moving ? -half + stride * stanceK(i) : -half;
        f.at = toWorld(ankleAt(i, placeFoot(ground, ankle[i].x, ankle[i].z + z, b.toe, b.heel), 0));
      } else {
        f.down = false;
        f.lift = ankleAt(i, from[i], 0);
        f.at = toWorld(f.lift);
        f.liftPitch = -g.heel * w;
        f.liftP = stance;  // as if it left as its stance ended
        f.land = foresee(i);
        f.liftHigh = frame.feet.y + unitMetres * allowance(i, f.lift + Vec3{0, heelLift(f.liftPitch), 0});
      }
    }
    s.placed = true;
    s.settled = !moving;
  }

  // A planted foot's distance from its place under the body (standing).
  const auto atRest = [&](int i) {
    const GaitFoot& f = s.feet[i];
    const Vec3 at = toRig(f.at);
    return std::hypot(at.x - ankle[i].x, at.z - to[i].z) <= kRestSlack &&
           std::abs(wrapAngle(f.yaw - frame.yaw)) <= kRestTurn;
  };
  if (s.settled && !(atRest(0) && atRest(1))) {  // turned on the spot: step round
    unsettle(s, stance);
    phase = {frac(s.phase), frac(s.phase + 0.5)};
  }

  // Lift and land: a foot leaves the ground as its swing comes round, unless
  // it's standing where it should already (stopping) or it's too late in the
  // swing to make it; it lands where the swing has brought it.
  for (int i = 0; i < 2; ++i) {
    GaitFoot& f = s.feet[i];
    const bool swinging = phase[i] >= stance;
    if (f.down && swinging) {
      const double k = swingK(i);
      if (!((!moving && atRest(i)) || k > 0.6)) {
        f.down = false;
        f.liftP = phase[i];
        f.liftPitch = k <= 0.1 ? stancePitch(i, 1) : 0;  // off a whole stance, its heel up; else flat
        const Vec3 at = toRig(f.at);
        f.lift = at;
        f.land = foresee(i);
        f.landSpeed = {};
        f.clear = 0, f.clearSpeed = 0;
        const double h = placeFoot(ground, at.x, at.z, b.toe, b.heel, false).height;
        f.liftHigh = frame.feet.y + unitMetres * allowance(i, Vec3{at.x, ankle[i].y + h + heelLift(f.liftPitch), at.z});
      }
    } else if (!f.down && phase[i] < f.liftP) {  // its stride come round
      f.down = true;
      f.at = f.land;
      f.yaw = going;  // pointing the way it's going
      f.landPitch = kLandPitch * w;
    }
  }
  if (!moving && s.feet[0].down && s.feet[1].down && atRest(0) && atRest(1)) s.settled = true;

  // A swinging foot's landing, foreseen again (the body may have stopped or
  // turned), glides there.
  for (int i = 0; i < 2; ++i) {
    GaitFoot& f = s.feet[i];
    if (f.down) continue;
    const Vec3 want = foresee(i);
    if (frame.dt > 0) {
      const Vec3 x = f.land - want, q = f.landSpeed + x * kLandSpring;
      const double e = std::exp(-kLandSpring * frame.dt);
      f.land = want + (x + q * frame.dt) * e;
      f.landSpeed = (f.landSpeed - q * (kLandSpring * frame.dt)) * e;
    } else {
      f.land = want, f.landSpeed = {};
    }
  }

  // Where each foot is now: planted, at its lock; swinging, from its lift to its landing.
  std::array<Vec3, 2> target, normal, front;
  std::array<double, 2> pitch{}, swingU{}, heelUp{};  // heelUp: the planted ankle's rise off its toes (the hips count it)
  std::array<bool, 2> down{};
  for (int i = 0; i < 2; ++i) {
    GaitFoot& f = s.feet[i];
    down[i] = f.down;
    double turn = f.yaw - frame.yaw;  // the foot's way off the body's
    if (f.down) {
      const Vec3 at = toRig(f.at);
      const FootPlace here = placeFoot(ground, at.x, at.z, b.toe, b.heel, false);
      pitch[i] = phase[i] < stance ? stancePitch(i, stanceK(i)) : 0;
      target[i] = Vec3{at.x, ankle[i].y + here.height + heelLift(pitch[i]), at.z};
      heelUp[i] = heelLift(std::min(pitch[i], 0.0)) - heelLift(pitch[i]);  // the toes-up roll left out
      normal[i] = here.normal;
    } else {
      const Vec3 lift{f.lift.x, toRig(f.at).y, f.lift.z};  // its height the world's (the body may climb meanwhile)
      const FootPlace left = placeFoot(ground, toRig(f.at).x, toRig(f.at).z, b.toe, b.heel, false);
      const double u = std::clamp((phase[i] - f.liftP) / std::max(1 - f.liftP, 1e-3), 0.0, 1.0), uu = smooth(0, 1, u);
      swingU[i] = u;
      const Vec3 land = toRig(f.land);  // moving back as the body comes on over it
      const FootPlace landing = placeFoot(ground, land.x, land.z, b.toe, b.heel, false);
      const double span = std::hypot(land.z - lift.z, land.x - lift.x);
      const double full = std::min(1.0, span / kFullStep);  // a short step lifts less
      pitch[i] = lerp(f.liftPitch, kLandPitch * w, uu);
      // Leaving at the ground's pace (the start's tangent: back, units a
      // swing), on back past where it left, then on to its landing, which
      // comes back toward it with the body (so it lands still on the ground).
      // Stepping down, it gets out over the lower tread early and comes down onto it.
      const double over = 1 - kDownEarly * smooth(2, 8, lift.y - land.y);
      const double v = std::min(1.0, u / over);
      const double pace = s.speed * cycle / unitMetres * (1 - f.liftP) * g.reach * over;
      const double v2 = v * v, v3 = v2 * v;
      const double z = (2 * v3 - 3 * v2 + 1) * lift.z + (v3 - 2 * v2 + v) * pace + (3 * v2 - 2 * v3) * land.z;
      const double x = lerp(lift.x, land.x, smooth(0, 1, v));
      const double raise = g.lift * std::sin(kPi * u) * smooth(0, 0.3, u) * full;  // the swing's own lift
      double y = lerp(lift.y - ankle[i].y, land.y - ankle[i].y, uu) + raise +
                 g.kick * w * std::sin(kPi * std::clamp((u - 0.1) / 0.6, 0.0, 1.0)) * full;
      if (ground) {
        // Its lift over the ground under it and over the path ahead less
        // kClearSlope a unit away (a cone, so it rises before a step's edge,
        // never popping over it). Behind its heel, nothing: past an edge it
        // comes straight down, on a spring (not dropped in a frame).
        double need = clearance(*ground, x, z, b.toe, b.heel);
        const double dx = land.x - lift.x, dz = land.z - lift.z, span2 = std::sqrt(dx * dx + dz * dz);
        const double along = span2 > 1e-6 ? std::clamp(((x - lift.x) * dx + (z - lift.z) * dz) / (span2 * span2), 0.0, 1.0) : 1.0;
        const int ahead = std::clamp(static_cast<int>(std::ceil((1 - along) * span2 / kClearStep)), 1, kClearSamples);
        for (int j = 0; j <= ahead; ++j) {
          const double t = along + (1 - along) * j / ahead;
          const double px = lerp(lift.x, land.x, t), pz = lerp(lift.z, land.z, t);
          need = std::max(need, clearance(*ground, px, pz, b.toe, b.heel) - kClearSlope * std::hypot(px - x, pz - z));
        }
        // Faded in off the ground it left and out onto the one it lands on: a toe
        // already under a riser doesn't jerk the foot up the step as it leaves.
        const double want = std::max(0.0, need + raise - y) * smooth(0, 0.25, u);
        if (want >= f.clear || frame.dt <= 0) {
          f.clear = want, f.clearSpeed = 0;
        } else {  // the gap closes as a critically damped spring's
          const double e = f.clear - want, q = f.clearSpeed + kClearSpring * e, k = std::exp(-kClearSpring * frame.dt);
          f.clear = want + (e + q * frame.dt) * k;
          f.clearSpeed = (f.clearSpeed - kClearSpring * q * frame.dt) * k;
          if (f.clear < want) f.clear = want, f.clearSpeed = 0;
        }
        y += f.clear * (1 - smooth(0.85, 1, u));
      }
      target[i] = Vec3{x, ankle[i].y + y + heelLift(pitch[i]), z};
      normal[i] = normalised(left.normal * (1 - uu) + landing.normal * uu);
      turn = wrapAngle(f.yaw - frame.yaw) * (1 - uu);
    }
    front[i] = Vec3{-std::sin(turn), 0, -std::cos(turn)};
  }

  // The hips. A planted leg's reach limits them (hard). A swinging foot
  // takes them, over its swing, from where they were as it left to where its
  // landing will let them, rising over the planted foot mid-swing as a
  // walk's do (soft: the spring follows): so a step up or down (a slope,
  // stairs) is taken across the step, not in the frames both feet are up.
  const auto flat = [&](int i, double dz) { return allowance(i, Vec3{ankle[i].x, ankle[i].y, ankle[i].z + dz}); };
  double swingWant = 1e9, landHeight = -1e9;
  for (int i = 0; i < 2; ++i) {
    if (down[i]) continue;
    const Vec3 land = toRig(s.feet[i].land);
    const double lifted = toRig({0, s.feet[i].liftHigh, 0}).y, uu = smooth(0, 1, swingU[i]);
    swingWant = std::min(swingWant, lerp(lifted, allowance(i, Vec3{land.x, land.y, to[i].z}), uu) +
                                        (flat(i, 0) - flat(i, -half)) * std::sin(kPi * uu));
    landHeight = std::max(landHeight, land.y);
  }
  // Climbing, the leg still on the lower step pushes up onto its toes toward
  // where the hips want to be.
  for (int i = 0; i < 2; ++i) {
    if (!down[i] || swingWant > 1e8) continue;
    const double deficit = swingWant - allowance(i, target[i] + Vec3{0, heelUp[i], 0});
    const double climb = smooth(1, 3, landHeight - (target[i].y - heelLift(pitch[i])));  // a step up ahead of it
    const double up = heelLift(std::min(pitch[i], 0.0));
    const double extra = std::clamp(deficit, 0.0, std::max(0.0, b.toe * kTiptoe - up)) * climb;
    if (extra <= 0) continue;
    pitch[i] = -std::asin(std::min(1.0, (up + extra) / b.toe)) * 180 / kPi;
    target[i].y += extra;
  }
  double high = swingWant, hard = 1e9;
  for (int i = 0; i < 2; ++i) {
    if (!down[i]) continue;
    const double a = allowance(i, target[i] + Vec3{0, heelUp[i], 0});
    high = std::min(high, a);
    hard = std::min(hard, a);
  }
  // A run: no higher than where the legs reach both ends of the stance, level through it.
  const double level = std::min({liftA[0], landA[0], liftA[1], landA[1]});
  high = lerp(high, std::min(high, level), std::clamp(g.level, 0.0, 1.0) * w);
  const double reachAll = std::min(reach[0], reach[1]);
  high = std::clamp(high, hip[0].y - 0.7 * reachAll, hip[0].y + reachAll);
  const double dip = g.bob * 0.5 * (1 + std::cos(4 * kPi * (s.phase - mid))) * w;  // a run's give, a foot under it
  // On a short spring: a kink (a foot left far behind on a turn lifting) a smooth dip, not a frame's.
  double riseTo = high - hip[0].y - g.crouch * w - dip;
  // Each ankle kMinDrop of its leg below the hip (higher folds the leg into
  // the hip, its knee undecided): the hips rise for it, before reaching for
  // a landing below, a planted foot left up to kStretch short of the ground
  // (a push off it). A planted foot as it is (left on the higher ground
  // going down); a swinging one the lower of where it is and where it lands
  // (a step up, never a trailing foot off higher ground).
  double floor = -1e9;
  for (int i = 0; i < 2; ++i) {
    const double y = down[i] ? target[i].y : std::min(target[i].y, toRig(s.feet[i].land).y);
    floor = std::max(floor, y + kMinDrop * (thigh[i] + shin[i]) - hip[i].y);
  }
  riseTo = std::max(riseTo, floor);
  const double cap = hard - hip[0].y + std::clamp(floor - (hard - hip[0].y), 0.0, kStretch);
  if (frame.dt > 0) {
    const double x = s.rise - riseTo, q = s.riseSpeed + kHipSpring * x, e = std::exp(-kHipSpring * frame.dt);
    s.rise = riseTo + (x + q * frame.dt) * e;
    s.riseSpeed = (s.riseSpeed - kHipSpring * q * frame.dt) * e;
  } else {
    s.rise = riseTo, s.riseSpeed = 0;
  }
  if (s.rise > cap) s.rise = cap, s.riseSpeed = std::min(s.riseSpeed, 0.0);  // never past a planted leg's reach
  const double rise = s.rise;
  if (b.torso >= 0) {
    pose[b.torso].position = pose[b.torso].position + Vec3{-sway, rise, 0};  // Blockbench's x negated
    turnBone(rig, pose, b.torso, kUp, twist);
  }
  // The chest's give on a landing: down and forward as the foot takes the
  // weight, back up through the push-off and a little after.
  double give = 0;
  const double giveSpan = std::clamp(stance * 2, 0.1, 0.5);
  for (int i = 0; i < 2; ++i) {
    if (phase[i] < giveSpan) give += std::sin(kPi * phase[i] / giveSpan) * (1 - 0.3 * phase[i] / giveSpan);
  }
  give *= g.bounce * w;
  if (b.chest >= 0) {
    pose[b.chest].position = pose[b.chest].position + Vec3{0, -give, 0};
    turnBone(rig, pose, b.chest, kUp, -twist * 0.8);
    turnBone(rig, pose, b.chest, kRight, -g.lean * w - 6 * give);  // + about x tips the top back
  }
  if (b.head >= 0) turnBone(rig, pose, b.head, kRight, g.lean * 0.6 * w + 3 * give);

  // The arms, each with the other side's thigh: forward as it drives up before
  // its foot lands, back as it trails after the push-off; the elbows bent.
  const double lead = std::max(0.0, 0.5 - stance) * 0.6;  // of a stride, ahead of the foot
  for (int i = 0; i < 2; ++i) {
    const double swing = g.arms * std::cos(2 * kPi * (phase[1 - i] + lead)) * w;
    turnBone(rig, pose, b.arm[i], kRight, swing);  // + about x takes a hanging arm forward
    turnBone(rig, pose, b.forearm[i], kRight, (g.elbows * w + 0.3 * std::max(swing, 0.0)));
    // The hand in toward the middle: + about y takes a forward forearm on the right (+x) side to -x.
    const double in = g.fold * w * (0.6 + 0.4 * std::max(swing, 0.0) / std::max(g.arms, 1.0));
    if (b.forearm[i] >= 0) {
      const double side = rig.bones[b.forearm[i]].pivot.x < 0 ? -1.0 : 1.0;
      turnBone(rig, pose, b.forearm[i], kUp, side * in);
    }
  }

  // The legs: two-bone IK, the knee forward of the line hip to ankle; the foot along the ground.
  for (int i = 0; i < 2; ++i) {
    std::vector<Mat4> bones = boneMatrices(rig, pose);
    const Vec3 h = posedPoint(rig, b.leg[i], rig.bones[b.leg[i]].pivot, bones);
    const double a = thigh[i], c = shin[i];
    // A swinging ankle kept kMinDrop of the leg below the hip where the hips
    // couldn't rise for it (going down, they sink toward the landing): eased
    // in over the swing's start, as it leaves a foot may be nearer.
    if (!down[i]) {
      const double top = h.y - kMinDrop * (a + c);
      if (target[i].y > top) target[i].y = lerp(target[i].y, top, smooth(0, 0.2, swingU[i]));
    }
    const Vec3 d = target[i] - h;
    const double dist = std::clamp(length(d), std::abs(a - c) + 1e-3, a + c - 1e-3);
    const Vec3 dn = length(d) > 1e-9 ? normalised(d) : Vec3{0, -1, 0};
    // The knee in the leg's own plane (front and up), the line to the foot
    // turned a quarter about the leg's side: forward over the toes for a foot
    // below, up for a foot raised level in front (a high step), forward and
    // down for a heel kicked up behind. Never undecided, wherever the foot is.
    const Vec3 side = normalised(cross(front[i], kUp));
    Vec3 bend = normalised(cross(side, dn));
    if (length(bend) < 0.5) bend = front[i];
    const double alpha = std::acos(std::clamp((a * a + dist * dist - c * c) / (2 * a * dist), -1.0, 1.0));
    const Vec3 knee = h + (dn * std::cos(alpha) + bend * std::sin(alpha)) * a;
    const Vec3 reached = h + dn * dist;
    aimBone(rig, pose, b.leg[i], rig.bones[b.shin[i]].pivot, knee);
    aimBone(rig, pose, b.shin[i], rig.bones[b.foot[i]].pivot, reached);
    // The toes along the ground's front, turned up by the pitch; then the sole rolled to the ground.
    const Vec3 n = normal[i];
    const Vec3 ahead = normalised(front[i] - n * dot(front[i], n));
    const double r = pitch[i] * kPi / 180;
    const Vec3 toe = normalised(ahead * std::cos(r) + n * std::sin(r));
    const Vec3 pivot = rig.bones[b.foot[i]].pivot;
    aimBone(rig, pose, b.foot[i], pivot + kFront, reached + toe);
    bones = boneMatrices(rig, pose);
    const Vec3 at = posedPoint(rig, b.foot[i], pivot, bones);
    const Vec3 t = normalised(posedPoint(rig, b.foot[i], pivot + kFront, bones) - at);
    Vec3 up = posedPoint(rig, b.foot[i], pivot + kUp, bones) - at;
    up = up - t * dot(t, up);
    const Vec3 want = n - t * dot(t, n);
    if (length(up) > 1e-6 && length(want) > 1e-6) {
      const Vec3 u = normalised(up), v = normalised(want);
      const Vec3 x{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
      const double angle = std::atan2(dot(x, t), dot(u, v));
      turnBone(rig, pose, b.foot[i], t, angle * 180 / kPi);
    }
  }
}

}  // namespace bxbe
