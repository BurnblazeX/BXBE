#include "game/interactions.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>

#include "engine/console.h"
#include "engine/cvar.h"
#include "engine/models.h"

namespace bxbe {

Interactions::Interactions(World& world, ModelSet& models, CvarRegistry& cvars, Console& console, const TilePicker& pick)
    : world_(world),
      models_(models),
      width_(cvars.addFloat("outline_width", 0.03, 0, 0.2, "the rim round what's in reach to use, metres")),
      pulse_(cvars.addFloat("outline_pulse", 0.02, 0, 0.3, "how far the rim swells out on a use, metres")),
      pulseSeconds_(cvars.addFloat("outline_pulse_time", 0.25, 0.05, 2, "how long a use's pulse takes, seconds")) {
  console.addCommand(
      "interact", "interact [<x> <y> <z> | at <px> <py> | pulse]",
      "uses what's in the player's reach (F, or Use on phones), or the model on a block or the tile at a pixel of the "
      "picture: it becomes what interact.json says (a torch lit), in the zone's row; pulse replays the outline's pulse",
      [this, &pick](const CommandArgs& a, CommandOutput& out) {
        if (a.size() == 2 && a[1] == "pulse") {
          pop = 1;
          return out.print(target_ ? "pulsed" : "pulsed (nothing in reach to show it)");
        }
        std::optional<Cell> block;
        int v[3] = {};
        if (a.size() == 4 && a[1] == "at" && parseInt(a[2], &v[0]) && parseInt(a[3], &v[1])) {
          block = pick.atPixel(v[0], v[1]);
          if (!block) return out.fail("no tile there");
        } else if (a.size() == 4 && parseInt(a[1], &v[0]) && parseInt(a[2], &v[1]) && parseInt(a[3], &v[2])) {
          block = Cell{v[0], v[1], v[2]};
        } else if (a.size() != 1) {
          return out.fail("usage: interact [<x> <y> <z> | at <px> <py> | pulse]");
        }
        if (block) {
          const auto t = usableOn(models_.placements(), models_.library(), *block);
          if (!t) return out.fail(std::format("nothing to use on block {} {} {}", block->x, block->y, block->z));
          return out.print(use(*t));
        }
        update(chest_);
        if (!target_) {
          const auto near = chest_ ? usableNear(models_.placements(), models_.library(), *chest_, 1e9) : std::nullopt;
          return out.fail(near ? std::format("nothing in reach: the nearest, {} on block {} {} {}, is {:.2f} m off (reach {:.1f})",
                                             near->name, near->block.x, near->block.y, near->block.z, near->distance, kInteractReach)
                               : std::string("nothing in reach"));
        }
        out.print(use(*target_));
      });
}

std::optional<ObjectOutline> Interactions::outline(double dt) {
  pop = std::max(0.0, pop - dt / pulseSeconds_.getFloat());
  if (!target_) return std::nullopt;
  ObjectOutline o;
  o.boxes = target_->boxes;
  // As the hover border's pop (game.cpp): yellow, swelling out and back.
  o.grow = width_.getFloat() + pulse_.getFloat() * std::sin(pop * std::numbers::pi);
  if (pop > 0) o.colour = Vec3{1, 1, 0};
  return o;
}

void Interactions::update(const std::optional<Vec3>& chest) {
  chest_ = chest;
  target_ = chest ? usableNear(models_.placements(), models_.library(), *chest) : std::nullopt;
}

std::string Interactions::useTarget() {
  if (!target_) return {};
  return use(*target_);
}

std::optional<InteractTarget> Interactions::on(const Cell& block, const Vec3* chest) const {
  return usableOn(models_.placements(), models_.library(), block, chest);
}

std::optional<GridSpot> Interactions::spotFor(const Cell& block, const Character& c) const {
  return spotToUse(world_, models_.placements(), models_.library(), block, c);
}

bool Interactions::useAs(const InteractTarget& t) {
  if (!useModel(world_, t)) return false;
  models_.place();
  update(chest_);
  return true;
}

std::string Interactions::use(InteractTarget t) {
  if (!useAs(t)) return std::format("{} isn't there any more", t.name);
  pop = 1;
  return std::format("{}: {} is {} now", t.prompt, t.name, t.becomes);
}

}  // namespace bxbe
