#include "engine/world/character.h"

#include <algorithm>
#include <cmath>

#include "engine/world/ground.h"

namespace bxbe {

void spawnCharacter(World& world, Character& c, const Cell& at, EntityId id) {
  vacate(world, c.walker);
  c.walker = {};
  c.walker.id = id;
  c.walker.at = at;
  c.walker.onGrid = true;
  c.walker.spot = spotOf(at);
  for (int i = 0; i < kGrid * kGrid && !spotStandable(world, c.walker.spot, id); ++i) {
    c.walker.spot = {at.x * kGrid + i % kGrid, at.z * kGrid + i / kGrid, at.y};
  }
  if (!spotStandable(world, c.walker.spot, id)) c.walker.spot = spotOf(at);
  c.walker.position = {gridCentre(c.walker.spot.x), spotHeight(world, c.walker.spot), gridCentre(c.walker.spot.z)};
  occupy(world, c.walker);
  c.facing = kFaceS;
  c.moving = false;
  c.running = false;
  c.animTime = 0;
  c.sprint = 0;
  c.path.clear();
  c.pathRun = false;
}

bool walkTo(const World& world, Character& c, const GridSpot& target, bool run) {
  // A spot outside where it can get to is turned down without a search.
  const GridSpot from = c.walker.spot;
  if (!c.reach.covers(world, from)) c.reach = GridReach::flood(world, from, kThroughAll);
  if (!c.reach.has(target) || !spotStandable(world, target, c.walker.id)) return false;
  std::vector<GridSpot> path = findGridPath(world, from, target, c.walker.id);
  if (path.empty()) return false;
  pullPath(world, c.walker, path);
  c.path.assign(path.begin(), path.end());
  c.pathRun = run;
  c.extends = 0;
  return true;
}

bool extendWalk(const World& world, Character& c, const GridSpot& target) {
  if (c.path.empty() || c.extends >= kMostExtends) return false;
  // On the path already: cut there.
  for (size_t i = 0; i < c.path.size(); ++i) {
    if (c.path[i] == target) {
      c.path.resize(i + 1);
      ++c.extends;
      return true;
    }
  }
  const GridSpot end = c.path.back();
  if (std::max(std::abs(target.x - end.x), std::abs(target.z - end.z)) > kExtendColumns) return false;
  if (!c.reach.covers(world, c.walker.spot) || !c.reach.has(target)) return false;
  const std::vector<GridSpot> more = findGridPath(world, end, target, c.walker.id);
  if (more.empty()) return false;
  std::vector<GridSpot> path(c.path.begin(), c.path.end());
  path.insert(path.end(), more.begin(), more.end());
  pullPath(world, c.walker, path);
  c.path.assign(path.begin(), path.end());
  ++c.extends;
  return true;
}

int facingToward(double dx, double dz, int current) {
  const int alongX = dx > 0 ? kFaceE : kFaceW, alongZ = dz > 0 ? kFaceS : kFaceN;
  const double ax = std::abs(dx), az = std::abs(dz);
  if (std::abs(ax - az) <= 1e-9 * (ax + az)) {
    if (current == alongX || current == alongZ) return current;
  }
  return ax > az ? alongX : alongZ;
}

void updateCharacter(World& world, Character& c, const WalkKeys& keys, double heading, double dt) {
  // Where the keys push, in the world: movement.h walk's own turn of them.
  const double rawDx = (keys.d ? 1 : 0) - (keys.a ? 1 : 0), rawDz = (keys.s ? 1 : 0) - (keys.w ? 1 : 0);
  const Vec3 before = c.walker.position;
  const bool keyed = rawDx != 0 || rawDz != 0;
  if (keyed) {
    c.path.clear();
    c.pathRun = false;
  }
  const bool run = keys.run || (!c.path.empty() && c.pathRun);
  c.sprint = std::clamp(c.sprint + (run ? dt / kSprintRamp : -dt / kSprintRampDown), 0.0, 1.0);
  const double speed = sprintSpeed(c.sprint);
  if (keyed) {
    const double cosH = std::cos(heading), sinH = std::sin(heading);
    c.facing = facingToward(rawDx * cosH + rawDz * sinH, -rawDx * sinH + rawDz * cosH, c.facing);
    walkGrid(world, c.walker, keys, heading, dt, speed);
  } else if (!c.path.empty()) {
    followGridPath(world, c.walker, c.path, speed, dt, heading);
    if (c.path.empty()) c.pathRun = false;
    const double dx = c.walker.position.x - before.x, dz = c.walker.position.z - before.z;
    if (dx != 0 || dz != 0) c.facing = facingToward(dx, dz, c.facing);
  }
  followGround(world, c.walker, dt);
  const double moved = std::hypot(c.walker.position.x - before.x, c.walker.position.z - before.z);
  const bool moving = moved > 1e-6, running = moving && run;
  if (moving != c.moving || running != c.running) c.animTime = 0;
  c.moving = moving;
  c.running = running;
  if (!moving) c.sprint = 0;
  // The animation keeps pace with the feet: its rate is for kWalkSpeed (walk) or kRunSpeed (run).
  c.animTime += moving ? dt * speed / (running ? kRunSpeed : kWalkSpeed) : dt;
}

double sprintSpeed(double ramp) {
  const double t = std::clamp(ramp, 0.0, 1.0);
  return kWalkSpeed + (kRunSpeed - kWalkSpeed) * (1 - (1 - t) * (1 - t));
}

const char* animName(const Character& c) { return c.running ? "run" : c.moving ? "walk" : "idle"; }

int animFrame(double animTime, double fps, int frames, bool lpcWalk) {
  if (frames <= 0) return 0;
  const auto tick = static_cast<long long>(std::floor(animTime * fps));
  if (lpcWalk && frames == 9) return 1 + static_cast<int>(tick % 8);
  return static_cast<int>(tick % frames);
}

}  // namespace bxbe
