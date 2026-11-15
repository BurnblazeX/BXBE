#include "engine/world/character.h"

#include <cmath>

#include "engine/world/ground.h"

namespace bxbe {

void spawnCharacter(World& world, Character& c, const Cell& at, EntityId id) {
  vacate(world, c.walker);
  c.walker = {};
  c.walker.id = id;
  c.walker.at = at;
  c.walker.position = standPosition(world, at);
  occupy(world, c.walker);
  c.facing = kFaceS;
  c.moving = false;
  c.animTime = 0;
  c.path.clear();
}

bool walkTo(const World& world, Character& c, const Cell& target) {
  // A tile outside where it can get to is turned down without a search.
  if (!c.reach.covers(world, c.walker.at, true)) c.reach = Reach::flood(world, c.walker.at, true);
  if (!c.reach.has(target)) return false;
  std::vector<Cell> path = findPath(world, c.walker.at, target, {.diagonals = true});
  if (path.empty()) return false;
  c.path.assign(path.begin(), path.end());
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
  if (rawDx != 0 || rawDz != 0) {
    c.path.clear();
    const double cosH = std::cos(heading), sinH = std::sin(heading);
    c.facing = facingToward(rawDx * cosH + rawDz * sinH, -rawDx * sinH + rawDz * cosH, c.facing);
    walk(world, c.walker, keys, heading, dt);
  } else if (!c.path.empty()) {
    followPath(world, c.walker, c.path, kWalkSpeed, dt, heading, true);
    const double dx = c.walker.position.x - before.x, dz = c.walker.position.z - before.z;
    if (dx != 0 || dz != 0) c.facing = facingToward(dx, dz, c.facing);
  }
  followGround(world, c.walker, dt);
  const double moved = std::hypot(c.walker.position.x - before.x, c.walker.position.z - before.z);
  const bool moving = moved > 1e-6;
  if (moving != c.moving) c.animTime = 0;
  c.moving = moving;
  c.animTime += dt;
}

int animFrame(double animTime, double fps, int frames, bool lpcWalk) {
  if (frames <= 0) return 0;
  const auto tick = static_cast<long long>(std::floor(animTime * fps));
  if (lpcWalk && frames == 9) return 1 + static_cast<int>(tick % 8);
  return static_cast<int>(tick % frames);
}

}  // namespace bxbe
