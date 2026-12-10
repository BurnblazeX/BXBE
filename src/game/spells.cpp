#include "game/spells.h"

#include <algorithm>
#include <format>

#include "engine/console.h"
#include "engine/log.h"
#include "engine/renderer.h"
#include "engine/sim/clock.h"
#include "engine/world/ground.h"

namespace bxbe {

namespace {
constexpr double kDoubleTap = 0.35;  // seconds
}

SmokeSpells::SmokeSpells(World& world, Renderer& renderer, Console& console, const TickClock& ticks,
                         const TilePicker& pick)
    : world_(world), renderer_(renderer), ticks_(ticks) {
  console.addCommand(
      "smoke", "smoke [cast <x> <z> | at <px> <py> | clear | <spell> | level <n> | block <x> <y> <z>]",
      "cloud spells: cast the chosen one on a column's ground or the tile at a pixel of the picture (F in the window, "
      "Shift+F clears), choose the spell or the level it's cast at, or how much of a block is smoke; alone, the clouds",
      [this, &pick](const CommandArgs& a, CommandOutput& out) {
        if (a.size() == 1) {
          out.print(std::format("F casts {} at level {}", spell_->name, std::max(level_, spell_->level)));
          if (clouds_.placedCells()) {
            out.print(std::format("  placed smoke: {} cells in {} boxes", clouds_.placedCells(), clouds_.placedSlots()));
          }
          for (const auto& s : clouds_.slots()) {
            if (!s.cloud || s.cloud->spell == &kPlacedSmoke) continue;
            const SmokeCloud& c = *s.cloud;
            out.print(std::format("  {} (level {}) on block {} {} {}: {} cubes, cast at {:.2f} s", c.spell->name, c.level,
                                  c.tile.x, c.tile.y, c.tile.z, c.cubes.size(), s.castAt));
          }
          out.print(std::format("  {} cubes drawn", renderer_.smokeCubes()));
          return;
        }
        if (a[1] == "clear") {
          clouds_.clear();
          return out.print("smoke cleared");
        }
        if (a[1] == "level") {
          int n = 0;
          if (a.size() != 3 || !parseInt(a[2], &n)) return out.fail("usage: smoke level <1-9>");
          level_ = std::clamp(n, 1, kMaxCastLevel);
          return out.print(std::format("F casts {} at level {}: radius {} cubes", spell_->name, std::max(level_, spell_->level),
                                       smokeRadius(*spell_, level_)));
        }
        if (a[1] == "block") {
          int x = 0, y = 0, z = 0;
          if (a.size() != 5 || !parseInt(a[2], &x) || !parseInt(a[3], &y) || !parseInt(a[4], &z)) {
            return out.fail("usage: smoke block <x> <y> <z>");
          }
          return out.print(std::format("block {} {} {}: {:.0f}% smoke", x, y, z, clouds_.at(x, y, z) * 100));
        }
        if (a[1] == "cast" || a[1] == "at") {
          int u = 0, v = 0;
          if (a.size() < 4 || a.size() > 6 || !parseInt(a[2], &u) || !parseInt(a[3], &v)) {
            return out.fail("usage: smoke cast <x> <z> [spell] [level] | smoke at <px> <py> [spell] [level]");
          }
          const CloudSpell* spell = a.size() >= 5 ? cloudSpell(a[4]) : spell_;
          int level = level_;
          if (!spell || (a.size() == 6 && !parseInt(a[5], &level))) return out.fail("no such spell or level");
          std::optional<Cell> tile;
          if (a[1] == "cast") {
            if (const auto y = columnTop(world_, u, v)) tile = Cell{u, *y, v};
          } else {
            tile = pick.atPixel(u, v);
          }
          if (!tile) return out.fail("nothing to cast on there");
          return out.print(cast(*tile, *spell, level));
        }
        const CloudSpell* spell = cloudSpell(a[1]);
        if (!spell || a.size() != 2) {
          std::string names;
          for (const CloudSpell& s : kCloudSpells) names += std::string(names.empty() ? "" : ", ") + std::string(s.key);
          return out.fail("cloud spells: " + names);
        }
        spell_ = spell;
        out.print(std::format("F casts {}", spell->name));
      });
}

double SmokeSpells::now() const { return (static_cast<double>(ticks_.tick()) + ticks_.alpha()) * kTickSeconds; }

std::string SmokeSpells::cast(const Cell& tile, const CloudSpell& spell, int level) {
  return clouds_.cast(world_, tile, spell, level, now());
}

void SmokeSpells::tapCast(double seconds) {
  if (seconds - tappedAt_ < kDoubleTap) {
    clouds_.clear();
    armed_ = false;
    tappedAt_ = -1;
  } else {
    armed_ = !armed_;
    tappedAt_ = seconds;
  }
}

void SmokeSpells::update(const SmokeCells& bodies) {
  if (const int left = clouds_.placeFrom(world_); left != placedLeft_) {
    placedLeft_ = left;
    if (left) log::warn("smoke: {} placed smoke cells past the {} boxes it may take (each {} cells a side)", left,
                        SmokeClouds::kSlots - SmokeClouds::kCastSlots, kSmokeBox);
  }
  clouds_.update(bodies, now());
  renderer_.setSmoke(&clouds_, now());
}

}  // namespace bxbe
