#pragma once

// --- A character the keys move: a Walker with a facing and an animation ---
//
// Keyboard walking is movement.h's walk (screen-relative keys, the camera's
// heading). On top of it: which way the character faces - one of the
// world's four directions, kept when the camera turns, turned to the way the
// keys push (so pushing into a wall faces it) - and whether it's moving and
// running, which pick its animation: run, walk or idle (animName). animTime
// counts from the last switch, at the animation's own rate: it runs faster or
// slower with the speed (so the feet keep up while sprinting builds).
//
// Sprinting (keys.run, or a sprinted path) builds from kWalkSpeed to
// kRunSpeed over kSprintRamp seconds on an ease-out, and falls back down the
// same curve over kSprintRampDown when it stops; standing still drops it at once.
//
// A click sets a path instead (walkTo, WebBXB game/input.js clickToMove):
// A* to a Grid cell (gridwalk.h: explore walks the Grid, battle will walk
// tiles), walked at kWalkSpeed (kRunSpeed sprinting) with its spot following
// the column it's over, the character facing the way it goes. A key pressed
// drops the path. walkTo's run (a double click) sprints the whole path.
#include <deque>

#include "engine/world/gridwalk.h"

namespace bxbe {

inline constexpr double kSprintRamp = 1.0;       // seconds from walking to full sprint
inline constexpr double kSprintRampDown = 0.25;  // seconds from full sprint back to walking

enum WorldFacing : int { kFaceN = 0, kFaceE = 1, kFaceS = 2, kFaceW = 3 };

struct Character {
  Walker walker;
  int facing = kFaceS;
  bool moving = false;
  bool running = false;  // moving, sprinting
  double animTime = 0;  // seconds in the current animation, at its own rate
  double sprint = 0;    // 0..1 along the sprint ramp (sprintSpeed)
  std::deque<GridSpot> path;  // spots still to walk to, from a click
  bool pathRun = false;       // the path is sprinted (a double click), whatever the keys
  int extends = 0;            // extendWalk's in a row since the last whole search
  GridReach reach;            // where it can get to from here, the others aside: they move (gridwalk.h)
};

// Onto the tile (it stands on it, as its occupant), at its middle Grid
// column, or the first of its columns it can stand on.
void spawnCharacter(World& world, Character& c, const Cell& at, EntityId id);
void updateCharacter(World& world, Character& c, const WalkKeys& keys, double heading, double dt);
// A path to the spot round whoever stands in the way now, sprinted if run; false (and the old path kept) when there's none.
bool walkTo(const World& world, Character& c, const GridSpot& target, bool run = false);
// The path it's on, moved to a spot near its end (the button held, the
// pointer moved on a little): cut there when it's on the path, else a short
// search from the end to it added and the whole made straight again - not a
// search from the start. false (the path kept) when the spot isn't near the
// end (kExtendColumns), it's been extended kMostExtends times in a row (a
// whole search then, so it can't wander), or there's no way on.
inline constexpr int kExtendColumns = 6, kMostExtends = 8;
bool extendWalk(const World& world, Character& c, const GridSpot& target);

// The speed at a point of the sprint ramp: kWalkSpeed at 0, kRunSpeed at 1, eased out.
double sprintSpeed(double ramp);

// Its animation's name: "run", "walk" or "idle". A sheet without a run
// walks instead (the caller falls back).
const char* animName(const Character& c);

// The world facing nearest a direction (x, z); on a diagonal, the current
// one if it's either of the two.
int facingToward(double dx, double dz, int current);

// The frame of an animation `frames` long at `fps`, animTime in: LPC's walk
// (9 frames) stands in its first and steps in the other eight.
int animFrame(double animTime, double fps, int frames, bool lpcWalk);

}  // namespace bxbe
