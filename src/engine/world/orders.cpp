#include "engine/world/orders.h"

#include <algorithm>
#include <cmath>

namespace bxbe {

bool pathBlocked(const World& world, const Character& c) {
  if (c.path.empty()) return false;
  const EntityId self = c.walker.id;
  if (!spotStandable(world, c.path.front(), kThroughAll)) return true;
  constexpr double kStep = 0.125;
  double x = c.walker.position.x, z = c.walker.position.z, left = kPathLook;
  for (const GridSpot& node : c.path) {
    const double dx = gridCentre(node.x) - x, dz = gridCentre(node.z) - z, length = std::hypot(dx, dz);
    const double look = std::min(length, left);
    for (double d = 0;; d = std::min(d + kStep, look)) {
      const double t = length > 0 ? d / length : 0;
      const int tx = gridTile(gridColumn(x + dx * t)), tz = gridTile(gridColumn(z + dz * t));
      for (int y = node.y - 1; y <= node.y + 1; ++y) {  // a step up or down on the way
        const EntityId o = world.occupant(tx, y, tz);
        if (o && o != self) return true;
      }
      if (d >= look) break;
    }
    left -= look;
    if (left <= 0) break;
    x += dx, z += dz;
  }
  return false;
}

OrderState stepWalk(const World& world, Character& c, WalkOrder& order, double dt) {
  if (order.wait > 0) {
    order.wait -= dt;
    return OrderState::Working;
  }
  if (order.going && !pathBlocked(world, c)) {
    if (!c.path.empty()) return OrderState::Working;
    if (c.walker.spot == order.to) return OrderState::Done;
  } else if (!order.going) {
    if (c.walker.spot == order.to) return OrderState::Done;
    if (walkTo(world, c, order.to, order.run)) {
      order.going = true;
      return OrderState::Working;
    }
  }
  // Someone's in the way, or there's no way for now.
  c.path.clear();
  c.pathRun = false;
  order.going = false;
  if (c.walker.position.distanceTo(order.blockedAt) > kBlockMetres) order.tries = 0;
  order.blockedAt = c.walker.position;
  if (order.tries >= kWalkTries) return OrderState::Failed;
  order.wait = kWalkFirstWait * (1 << order.tries++);
  return OrderState::Working;
}

}  // namespace bxbe
