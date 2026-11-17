#include "engine/world/movement.h"

#include <cmath>

#include "engine/world/gridwalk.h"

namespace bxbe {
namespace {

constexpr double kEdge = 1e-6;

int jsRound(double v) { return static_cast<int>(std::floor(v + 0.5)); }

// The column the walker now stands over, if it changed, taken at the level a
// step from the current one reaches (the same level when none does).
void trackColumn(World& world, Walker& w) {
  const int x = jsRound(w.position.x / kBlockMetres), z = jsRound(w.position.z / kBlockMetres);
  if (x == w.at.x && z == w.at.z) return;
  vacate(world, w);
  w.at = {x, stepLevel(world, w.at.x, w.at.y, w.at.z, x, z).value_or(w.at.y), z};
  occupy(world, w);
}

}  // namespace

double climbScale(const World& world, const Walker& w, double dx, double dz) {
  const double l = std::sqrt(dx * dx + dz * dz);
  if (!w.alongGround || l < 1e-9) return 1;
  const double h = kGradeWindow / 2 / l;
  auto ground = [&](double wx, double wz) {
    return w.onGrid ? gridGroundAt(world, w, wx, wz) : groundHeightAt(world, w.at, wx, wz);
  };
  const double ahead = ground(w.position.x + dx * h, w.position.z + dz * h);
  const double behind = ground(w.position.x - dx * h, w.position.z - dz * h);
  const double grade = std::min(std::abs(ahead - behind) / kGradeWindow, kMaxGrade);
  return 1 / std::sqrt(1 + grade * grade);
}

Vec3 standPosition(const World& world, const Cell& at) {
  return {at.x * kBlockMetres, surfaceHeight(world, at.x, at.y, at.z), at.z * kBlockMetres};
}

void occupy(World& world, const Walker& w) {
  if (world.block(w.at.x, w.at.y, w.at.z)) world.setOccupant(w.at.x, w.at.y, w.at.z, w.id);
}

void vacate(World& world, const Walker& w) { world.vacate(w.at.x, w.at.y, w.at.z, w.id); }

bool followPath(World& world, Walker& w, std::deque<Cell>& path, double speed, double dt, double heading,
                bool continuous) {
  if (path.empty()) return false;
  const Cell node = path.front();
  // Across the ground only: followGround sets the height.
  const Vec3 target{node.x * kBlockMetres, w.position.y, node.z * kBlockMetres};
  const double step = speed * dt * climbScale(world, w, target.x - w.position.x, target.z - w.position.z);
  if (w.position.distanceTo(target) <= step) {
    w.position = target;
    vacate(world, w);
    w.at = node;
    path.pop_front();
    occupy(world, w);
    return true;
  }
  const Vec3 dir = (target - w.position).normalized();
  const double dot = dir.x * std::cos(heading) - dir.z * std::sin(heading);
  if (std::abs(dot) > 0.05) w.facingRight = dot > 0;
  w.position += dir * step;
  if (continuous) trackColumn(world, w);
  return false;
}

void walk(World& world, Walker& w, const WalkKeys& keys, double heading, double dt, double speed) {
  double rawDx = 0, rawDz = 0;
  if (keys.w) rawDz -= 1;
  if (keys.s) rawDz += 1;
  if (keys.a) rawDx -= 1;
  if (keys.d) rawDx += 1;
  if (rawDx == 0 && rawDz == 0) return;

  if (rawDx != 0) w.facingRight = rawDx > 0;
  if (rawDx != 0 && rawDz != 0) {
    const double invSqrt2 = 1 / std::sqrt(2.0);
    rawDx *= invSqrt2;
    rawDz *= invSqrt2;
  }
  const double cosH = std::cos(heading), sinH = std::sin(heading);
  const double dx = rawDx * cosH + rawDz * sinH;
  const double dz = -rawDx * sinH + rawDz * cosH;
  const double along = speed * dt * climbScale(world, w, dx, dz);
  const double newX = w.position.x + dx * along;
  const double newZ = w.position.z + dz * along;

  const Cell p = w.at;
  auto levelAt = [&](int gx, int gz) -> std::optional<int> {
    if (gx == p.x && gz == p.z) return p.y;
    return stepLevel(world, p.x, p.y, p.z, gx, gz);
  };
  // The tiles the body reaches over at a point: touching a tile's edge isn't reaching over it.
  auto tileLo = [](double m) { return static_cast<int>(std::floor((m - kBodyHalf) / kBlockMetres + 0.5 + kEdge)); };
  auto tileHi = [](double m) { return static_cast<int>(std::ceil((m + kBodyHalf) / kBlockMetres + 0.5 - kEdge)) - 1; };
  // Whether the body fits at (wx, wz), standing on level y of tile (gx, gz).
  auto fits = [&](double wx, double wz, int gx, int y, int gz) {
    for (int tx = tileLo(wx); tx <= tileHi(wx); ++tx) {
      for (int tz = tileLo(wz); tz <= tileHi(wz); ++tz) {
        if ((tx != gx || tz != gz) && !levelAt(tx, tz)) return false;
      }
    }
    return bodyFits(world, wx, surfaceHeight(world, gx, y, gz), wz);
  };
  const bool stuck = !fits(w.position.x, w.position.z, p.x, p.y, p.z);
  auto canWalk = [&](double wx, double wz) {
    const int gx = jsRound(wx / kBlockMetres), gz = jsRound(wz / kBlockMetres);
    const auto y = levelAt(gx, gz);
    if (!y) return false;
    const EntityId o = world.occupant(gx, *y, gz);
    if (o && o != w.id) return false;
    return stuck || fits(wx, wz, gx, *y, gz);
  };

  if (canWalk(newX, newZ)) {
    w.position.x = newX;
    w.position.z = newZ;
  } else {
    if (canWalk(newX, w.position.z)) w.position.x = newX;
    if (canWalk(w.position.x, newZ)) w.position.z = newZ;
  }
  trackColumn(world, w);
}

void followGround(const World& world, Walker& w, double dt) {
  const double g = w.onGrid ? gridGroundAt(world, w, w.position.x, w.position.z)
                            : groundHeightAt(world, w.at, w.position.x, w.position.z);
  if (!w.grounded) {
    w.grounded = true;
    w.groundY = w.position.y;
    w.groundLift = 0;
  }
  if (std::abs(g - w.groundY) > kGroundJump) w.groundLift += w.groundY - g;
  w.groundY = g;
  w.groundLift *= std::exp(-16 * dt);
  if (std::abs(w.groundLift) < 1e-3) w.groundLift = 0;
  w.position.y = g + w.groundLift;
}

}  // namespace bxbe
