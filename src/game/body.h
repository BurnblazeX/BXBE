#pragma once

// --- Bob's body: his rig (world/rig.h), posed and turned each frame ---
//
// In place of the sprite when the player_rig setting names a rig. It turns
// toward where Bob goes, else the way he faces (pushed into a wall), on a
// critically damped spring (kTurnRate: it eases into a turn and out of it,
// never whipping round), plays the rig's "idle" animation, looped whatever the
// file's loop mode (any case: Blockbench's "Idle"), and walks and sprints by
// the procedural gait (world/gait.h) over it, from his speed over the ground.
// The gait's numbers are cvars, walk_* at a walk and sprint_* at a sprint
// (Debug tab, Walk); `gait 0` turns it off. His feet stand on the ground
// under them (world/ground.h groundHeightAt), walking or standing: slopes and treads.
//
// Holding a torch (T), the idle is the rig's "Idle_HeldTorch" where it has one
// and the gait leaves the right arm as that holds it; the torch (a .bbmodel
// read as a rig, GameArt::torch) is drawn in the right hand (held): its grip
// (a locator on it, else a third of the way up its solid cubes, in their
// middle) at the hand's socket (a locator on Hand_R, else its cube's middle),
// its up along the fist (the hand's -z: x runs along the forearm), and its
// light at its lightSource cube (heldLight).
#include <array>
#include <optional>
#include <vector>

#include "engine/render/rigs.h"
#include "engine/world/character.h"
#include "engine/world/gait.h"

namespace bxbe {

class Cvar;
class CvarRegistry;
class World;

class Body {
 public:
  static constexpr double kTurnRate = 14;  // the yaw's spring, per second (critically damped)

  Body(const World& world, CvarRegistry& cvars);

  // dt: game seconds (timescale counts). rig: posed for this frame (its feet
  // move on, so once a frame), else just turned and moved.
  void update(const Character& c, double dt, const Rig* rig);
  // Back where the character is, turned the way it faces (a spawn, a load).
  void reset(const Character& c);
  // The pose update made (the idle alone if it wasn't of this rig).
  RigDraw draw(const Rig& rig) const;
  void setHolding(bool holding) { holding_ = holding; }
  // The prop in rig's right hand, as this frame's pose has it (none: no Hand_R).
  std::optional<RigDraw> held(const Rig& rig, const Rig& prop) const;
  // Where a placed prop's light is: its lightSource cube's middle, in metres (none: it has none).
  static std::optional<Vec3> heldLight(const RigDraw& prop);

  double yaw() const { return yaw_; }
  const GaitState& gait() const { return gait_; }

 private:
  GaitParams params() const;
  RigDraw idle(const Rig& rig) const;
  void pose(const Rig& rig, double dt);

  double yaw_ = 0, target_ = 0, yawSpeed_ = 0;
  double clock_ = 0;  // seconds of the idle
  const World& world_;
  Vec3 feet_;
  Vec3 velocity_;  // m/s over the ground, this frame's
  Cell at_{};  // the block he stands on: the feet's ground is stepped from it (world/ground.h)
  int facing_ = -1;
  bool placed_ = false;
  bool holding_ = false;
  GaitState gait_;
  RigDraw draw_;
  Cvar& gaitOn_;
  std::array<std::vector<Cvar*>, 2> shape_;  // walk_*, sprint_*: GaitShape's numbers in order
  Cvar& blend_;
};

// An animation by name, any case.
const RigAnimation* findAnimation(const Rig& rig, std::string_view name);

}  // namespace bxbe
