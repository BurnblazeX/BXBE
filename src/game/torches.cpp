#include "game/torches.h"

#include <format>

#include "engine/console.h"
#include "engine/world/ground.h"

namespace bxbe {

Torches::Torches(World& world, Console& console, const TilePicker& pick) : world_(world) {
  console.addCommand(
      "torch", "torch [hold [0|1] | <x> <z> | at <px> <py> | clear]",
      "the player's held torch (T in the window), or a torch put on a column's ground or the tile at a pixel of the "
      "picture (or the one there taken away); clear takes the placed ones away; alone, the lights",
      [this, &pick](const CommandArgs& a, CommandOutput& out) {
        if (a.size() == 1) {
          out.print(std::format("{} light{}", lights.all().size(), lights.all().size() == 1 ? "" : "s"));
          for (const Light& l : lights.all()) {
            out.print(std::format("  {} on block {} {} {} at {:.2f} {:.2f} {:.2f}: bright {:.0f} ft, dim to {:.0f} ft",
                                  l.kind, l.tile.x, l.tile.y, l.tile.z, l.at.x, l.at.y, l.at.z, l.brightFeet,
                                  l.reachFeet));
          }
          return;
        }
        if (a[1] == "hold" && a.size() <= 3) {
          holding = a.size() == 3 ? a[2] != "0" : !holding;
          return out.print(holding ? "the player holds a torch" : "the player's torch is out");
        }
        if (a[1] == "clear" && a.size() == 2) {
          lights.clear();
          return out.print("lights cleared");
        }
        const bool at = a[1] == "at";
        int u = 0, v = 0;
        if (a.size() != (at ? 4u : 3u) || !parseInt(a[at ? 2 : 1], &u) || !parseInt(a[at ? 3 : 2], &v)) {
          return out.fail("usage: torch <x> <z> | torch at <px> <py> | torch clear");
        }
        std::optional<Cell> tile;
        if (!at) {
          if (const auto y = columnTop(world_, u, v)) tile = Cell{u, *y, v};
        } else {
          tile = pick.atPixel(u, v);
        }
        if (!tile) return out.fail("nothing to stand a torch on there");
        out.print(toggle(*tile));
      });
}

std::string Torches::toggle(const Cell& tile) {
  if (lights.removeOn(tile)) return std::format("torch taken off block {} {} {}", tile.x, tile.y, tile.z);
  const Light t = torchOn(world_, tile);
  if (!lights.add(t)) return std::format("no more lights: {} is the most", Lights::kMax);
  return std::format("torch on block {} {} {}: bright to {:.0f} ft, dim to {:.0f} ft ({} lights)", tile.x, tile.y,
                     tile.z, t.brightFeet, t.reachFeet, lights.all().size());
}

}  // namespace bxbe
