

#pragma once

// --- A procedural walk and sprint for a biped rig (world/rig.h) ---
//
// No keyed cycle: each foot goes round a loop driven by the speed (see
// Research/BoxBlade_Character_Animation.md). A stride is a cycle of both
// feet, so the right foot's phase is the cycle's and the left's half a cycle
// on. A foot is on the ground for `stance` of its cycle, then swings forward
// in the air, lifted, its heel rising before it leaves. A planted foot is
// locked where it landed in the world (GaitFoot), so it never slides however
// the body speeds up, slows or turns over it; a swing goes from where the
// foot left the ground to where it'll land (foreseen from the body's velocity:
// half a stride ahead of where the body will be, at the T-pose's gap, fitted
// to a tread; foreseen again each frame, the landing gliding to it on a
// spring, so a stop brings it back under the body and another tread's choice
// never jumps it), clearing the ground along
// the way within a 45 degree cone (rising before a step's edge, dropping
// after it), a Hermite curve leaving and landing at the ground's pace (so
// a foot's speed never jumps; at a sprint it follows through behind and
// reaches past its landing, pulling back onto it), landing toes up and
// rolling flat. When the body stops, the
// clock runs on until each foot has stepped back under it (the idle's
// stance), then stops (`settled`); a body turned on the spot steps round. The legs reach
// their feet by two-bone IK (hip and knee, the knee bending forward). The
// hips ride as high as the feet on the ground let them (a planted leg nearly
// straight, so they rise over it and dip as the stride opens, as a walk's do;
// in the air between steps, from the last foot's height to the next's), sway
// over the foot on the ground, and twist with the legs, the chest turning
// back; the chest leans into the speed, the head staying level; each arm
// swings with the opposite leg's thigh (a little ahead of its foot), its
// elbow bent, more in front, a run's hands folding in toward the middle.
// Moving, the feet go back to the T-pose's gap (less `track`); the idle's
// wider stance holds standing. A run's chest gives on each landing. A run's
// swinging foot follows through behind, its heel kicked up, and reaches past
// its landing before it pulls back onto it; its hips stay level, dipping
// over the planted foot, instead of riding up over it.
//
// The ground (GaitGround) is sampled under each foot's heel, ankle and toes
// and to its sides: on a slope the foot lies along it; where they disagree
// more than a slope does (a tread's edge) it stands flat on the highest. A
// swinging foot goes from the ground it left to where it'll land, clearing
// what's under it. Standing still the same holds: a foot on each tread.
//
// Everything's tuned at two speeds (kWalkSpeed's walk, kRunSpeed's sprint)
// and blended between them; below a walk the stride shortens. It goes on over
// a pose already there (the idle), faded in and out by GaitState::weight.
#include <array>
#include <functional>

#include "engine/world/rig.h"

namespace bxbe {

// The bones it moves, found by name ([0] right, [1] left); -1 for none.
struct GaitBones {
  int torso = -1, chest = -1, head = -1;
  std::array<int, 2> arm{-1, -1}, forearm{-1, -1}, leg{-1, -1}, shin{-1, -1}, foot{-1, -1};
  double toe = 3;   // units from the ankle to the toes' tip, along the front
  double heel = 2;  // and to the heel's back
  bool legs() const { return leg[0] >= 0 && leg[1] >= 0 && shin[0] >= 0 && shin[1] >= 0 && foot[0] >= 0 && foot[1] >= 0; }
};
// Torso, Chest, Head, Arm_R, Forearm_R, Leg_R, LowerLeg_R, Foot_R (and _L): the
// user's character. Any case.
GaitBones findGaitBones(const Rig& rig);

// One gait's numbers: a walk's or a sprint's.
struct GaitShape {
  double cadence = 6;    // steps a second (two to a stride)
  double stance = 0.35;  // the share of a foot's cycle it's on the ground
  double lift = 1.5;     // units the swinging foot rises
  double heel = 12;      // degrees the heel rises before it leaves
  double crouch = 0.2;   // units the hips sit lower than the planted leg's reach
  double bob = 0;        // units more the hips dip with a foot under them (a run's give)
  double lean = 3;       // degrees the chest leans forward
  double arms = 14;      // degrees each arm swings either way
  double elbows = 10;    // degrees the elbows bend
  double twist = 3;      // degrees the hips turn with the legs
  double sway = 0.15;    // units the hips go over the foot on the ground
  double track = 0;      // units each ankle comes in from the T-pose's (the rest pose's) while moving
  double reach = 1;      // the share of the ground's pace a swinging foot leaves and lands at (1: no kink; a run's follow-through and reach)
  double kick = 0;       // units the heel kicks up behind, after the foot trails back
  double level = 0;      // 0: the hips rise over a planted leg (a walk); 1: they stay level, dipping (a run)
  double fold = 0;       // degrees the forearms turn in toward the middle (more swung forward)
  double bounce = 0;     // units the chest gives on each landing, nodding forward with it
};
struct GaitParams {
  GaitShape walk;
  GaitShape run{5, 0.18, 2, 20, 0.2, 0.5, 10, 55, 85, 5, 0.1, 0, 1, 3, 1, 30, 0.6};
  double blendTime = 0.25;  // seconds the gait's style takes to fade in or out
};

// A foot: planted, locked in the world, or swinging from where it left the ground.
struct GaitFoot {
  bool down = true;
  Vec3 at;              // world metres: its ankle as planted, sole on the ground, or where the swing left it
  double yaw = 0;       // world: the way it points as planted (rigPlacement's yaw), or as it left
  double liftP = 0;     // its stride's phase as it left the ground: the swing is the rest of the stride, landing
                        // as the stride comes round (so a change of gait's stance never cuts it short)
  double liftPitch = 0; // degrees its toes were turned as it left
  double landPitch = 0; // and as it landed (toes up, rolling flat)
  double liftHigh = 0;  // world metres: as high as the hips could be as it left (they ease from it in the air)
  Vec3 lift;            // the rig's frame (units): where its swing began
  Vec3 land;            // world metres: where its swing will land (foreseen, fitted to a tread), on a spring
  Vec3 landSpeed;       // m/s: its spring's
  double clear = 0, clearSpeed = 0;  // units its swing's held up over the ground: up at once, down on a spring
};

struct GaitState {
  double phase = 0;     // the stride, 0..1: the right foot lands at 0, the left at 0.5
  double weight = 0;    // how much of the gait's style shows (arms, lean, bob...), 0 standing
  double speed = 0;     // m/s, eased: the steps' pace
  double style = 0;     // m/s, eased slower: the gait's style (arms, lean...), which a sudden stop mustn't snap
  bool placed = false;  // the feet have places (else poseGait gives them their steady ones)
  bool settled = true;  // standing with both feet under the body: the clock's stopped
  double rise = 0, riseSpeed = 0;  // the hips' height off the pose's (units), on a short spring
  double grade = 0;     // the ground's steepness where he's going (rise over run), eased: steps shorten and quicken on it
  double stepRise = 0.5;  // metres a step may climb (from the rig's hips): on a grade, the steps quicken to keep to it
  std::array<GaitFoot, 2> feet;
};

// Where the rig stands this frame: the world from its frame, as rigPlacement.
struct GaitFrame {
  Vec3 feet;               // metres: the model's origin
  double yaw = 0;          // radians
  double unitMetres = 0;   // a model unit's metres
  double dt = 0;           // seconds since the last pose (0: the hips straight to their height)
  Vec3 velocity;           // m/s over the ground: where a swinging foot will find the body as it lands
};

// The clock: the speed (m/s, over the ground) eased in, the stride moved on
// (from standing, the right foot stepping first; still once settled).
void stepGait(GaitState& state, double speed, double dt, const GaitParams& params);
// The shape at a speed: below a walk, the walk's; between, blended.
GaitShape gaitShape(const GaitParams& params, double speed);
// The ground under the rig in its own frame: the height (units, from its
// floor) at a point (x, z) of it.
using GaitGround = std::function<double(double x, double z)>;

// The gait on top of pose, the feet moved on (planted, lifted, landed) in
// state. ground: null for a flat floor at 0; given, the feet stand on it.
void poseGait(const Rig& rig, const GaitBones& bones, GaitState& state, const GaitParams& params,
              const GaitFrame& frame, RigPose& pose, const GaitGround* ground = nullptr);

}  // namespace bxbe
