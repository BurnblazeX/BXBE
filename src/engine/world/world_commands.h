#pragma once

// --- The world's console commands: load, save, zone, stand, path ---
//
//   load <zone|file>   a zone by name, or a .bxz (or v1 .json) by path
//   save [zone|file]   the world as a .bxz: by name into the store's levels
//                      folder (the loaded zone's name if none is given), or to a path
//   zone               what the loaded zone holds
//   stand <x> <z>      a column's top standable level and its surface
//   path <x y z> <x y z> [diag]   A* between two standing cells
//
// A zone by name is looked for in the store's levels folder first (saves),
// then in the levels shipped beside the program.
#include <filesystem>

#include "engine/console.h"
#include "engine/world/world.h"

namespace bxbe {

struct LevelPaths {
  std::filesystem::path saved;    // the store's levels folder
  std::filesystem::path shipped;  // levels beside the program
};

// The file a zone name or path stands for, or "" when there's none.
std::filesystem::path findLevel(const LevelPaths& paths, std::string_view nameOrPath);
// Reads a .bxz, or a v1 .json level. Throws ZoneError.
Level readLevelFile(const std::filesystem::path& file);

void addWorldCommands(Console& console, World& world, LevelPaths paths);

}  // namespace bxbe
