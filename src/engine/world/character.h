#pragma once

// --- A character the keys move: a Walker with a facing and an animation ---
//
// Keyboard walking is movement.h's walk (screen-relative keys, the camera's
// heading). On top of it: which way the character faces - one of the
// world's four directions, kept when the camera turns, turned to the way the
// keys push (so pushing into a wall faces it) - and whether it's moving, which
// picks its animation: walk, else idle. animTime counts from the last switch.
#include "engine/world/movement.h"

namespace bxbe {

enum WorldFacing : int { kFaceN = 0, kFaceE = 1, kFaceS = 2, kFaceW = 3 };

struct Character {
  Walker walker;
  int facing = kFaceS;
  bool moving = false;
  double animTime = 0;  // seconds in the current animation
};

// Onto the cell (it stands on it, as its occupant).
void spawnCharacter(World& world, Character& c, const Cell& at, EntityId id);
void updateCharacter(World& world, Character& c, const WalkKeys& keys, double heading, double dt);

// The world facing nearest a direction (x, z); on a diagonal, the current
// one if it's either of the two.
int facingToward(double dx, double dz, int current);

// The frame of an animation `frames` long at `fps`, animTime in: LPC's walk
// (9 frames) stands in its first and steps in the other eight.
int animFrame(double animTime, double fps, int frames, bool lpcWalk);

}  // namespace bxbe
