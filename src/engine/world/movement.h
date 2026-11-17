#pragma once

// --- Moving characters over the world (WebBXB game/movement.js) ---
//
// One way of moving for the player's path, an enemy's battle path, the
// wander AI and keyboard walking: a character walks across the ground
// (followGround sets its height), and the block it stands on - its cell -
// holds it as the occupant. A character only ever clears an occupant that's
// itself, so two overlapping briefly never erase each other.
//
// A Walker is the moving part of a character: where it is, which cell it
// holds, which way its art faces, and how far its feet are eased onto the
// ground. What draws it (a sprite, a model) reads those.
#include <deque>

#include "engine/vec.h"
#include "engine/world/path.h"

namespace bxbe {

inline constexpr double kWalkSpeed = 4;    // m/s: the player, on foot and along a clicked path
inline constexpr double kRunSpeed = 8;     // m/s: the player sprinting, once up to speed (character.h)
inline constexpr double kEnemySpeed = 5;   // m/s: an enemy wandering and in battle
inline constexpr double kGroundJump = 0.4;  // metres: more than a slope moves in a frame
// Speeds are along the ground, not across it: a step's horizontal part is cut
// by the ground's grade along the way it goes (climbScale), so a climb or a
// descent - a slope, stairs - is walked at the same speed as the flat (WebBXB
// set it across, so a walker sped up on them). The grade is the mean over a
// window round the walker, a BoxGrid cell: on steps of a cell it always spans
// one riser, so stairs read their mean slope, not each step.
inline constexpr double kGradeWindow = 0.5;  // metres
inline constexpr double kMaxGrade = 3;       // past a wall's edge the ground jumps: no slower than this

struct Walker {
  EntityId id = 0;
  Cell at;               // the block it stands on
  Vec3 position;         // its feet, in world metres
  bool facingRight = false;
  // followGround's easing over a jump in the ground (a tread, a slab's edge).
  bool grounded = false;
  double groundY = 0, groundLift = 0;
  bool alongGround = true;  // speeds along the ground (climbScale); false: across it, as WebBXB (its golden replays)
  // Walking the Grid (explore, gridwalk.h): spot is where it stands, at its tile.
  bool onGrid = false;
  GridSpot spot;
};

struct WalkKeys {
  bool w = false, a = false, s = false, d = false;  // up, left, down, right on the screen
  bool run = false;  // sprinting: a Character speeds up toward kRunSpeed (walk itself takes a speed)
};

// Where a character standing on the cell stands, in world metres.
Vec3 standPosition(const World& world, const Cell& at);
// Onto the block its cell names, if there's one; off it, only if it's the occupant.
void occupy(World& world, const Walker& w);
void vacate(World& world, const Walker& w);

// How much of a horizontal step along (dx, dz) to take: 1 / sqrt(1 + grade^2).
double climbScale(const World& world, const Walker& w, double dx, double dz);

// One frame along a path: `speed` m/s toward path.front(), turning to face
// the way it walks as seen from the camera's heading. Reaching it, it snaps
// onto it, the node is taken off the path as its cell, and this returns true
// (the cue for whatever a step costs). continuous: the cell follows the
// column it's over on the way (explore), not only each arrival.
bool followPath(World& world, Walker& w, std::deque<Cell>& path, double speed, double dt, double heading,
                bool continuous = false);

// One frame of keyboard walking, the keys relative to the screen and
// `heading` the camera's. A column is entered at the same level or a step
// (stepLevel) - a full block's rise needs a jump - and not while another
// character holds it. The body goes only where every tile it reaches over is
// one a step from here reaches too, so it neither leans into a wall nor slips
// between two meeting at a corner, and where it meets no model's Grid cell
// (unless it's in one already, so a fence placed on it never traps it).
// Blocked on both axes, it slides along whichever is free. speed: m/s.
void walk(World& world, Walker& w, const WalkKeys& keys, double heading, double dt, double speed = kWalkSpeed);

// Keeps the feet on the ground under them: followed exactly on a slope, a
// jump in it eased out over a few frames rather than snapped.
void followGround(const World& world, Walker& w, double dt);

}  // namespace bxbe
