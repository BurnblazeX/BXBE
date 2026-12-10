#include "engine/world/world_commands.h"

#include <charconv>
#include <format>
#include <fstream>
#include <iterator>
#include <cstdlib>
#include <algorithm>

#include "engine/world/path.h"

namespace bxbe {
namespace {
// A number as typed (no trailing text).
bool readNumber(const std::string& s, double* v) {
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), *v);
  return ec == std::errc{} && end == s.data() + s.size();
}

namespace fs = std::filesystem;

fs::path utf8Path(std::string_view s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string pathText(const fs::path& p) {
  const std::u8string s = p.u8string();
  return std::string(reinterpret_cast<const char*>(s.data()), s.size());
}

// A path rather than a zone's name: it has a folder or an extension.
bool isPath(std::string_view s) {
  return s.find_first_of("/\\:") != std::string_view::npos || utf8Path(s).has_extension();
}

bool parseInt(std::string_view s, int* v) {
  const auto r = std::from_chars(s.data(), s.data() + s.size(), *v);
  return r.ec == std::errc() && r.ptr == s.data() + s.size();
}

std::vector<uint8_t> readBytes(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw ZoneError(std::format("can't read {}", pathText(file)));
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace

fs::path findLevel(const LevelPaths& paths, std::string_view nameOrPath) {
  std::error_code ec;
  if (isPath(nameOrPath)) {
    const fs::path p = utf8Path(nameOrPath);
    return fs::exists(p, ec) ? p : fs::path{};
  }
  for (const fs::path& dir : {paths.saved, paths.shipped}) {
    if (dir.empty()) continue;
    const fs::path p = dir / utf8Path(std::string(nameOrPath) + ".bxz");
    if (fs::exists(p, ec)) return p;
  }
  return {};
}

Level readLevelFile(const fs::path& file) {
  const std::vector<uint8_t> bytes = readBytes(file);
  if (file.extension() == ".json") {
    const auto doc = parseJson(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
    if (!doc) throw ZoneError(std::format("{} isn't JSON", pathText(file)));
    return levelFromJson(*doc);
  }
  return decodeZone(bytes);
}

void addWorldCommands(Console& console, World& world, LevelPaths paths) {
  console.addCommand("load", "load <zone|file>",
                     "loads a zone by name (saved, then shipped levels) or a .bxz or v1 .json by path",
                     [&world, paths](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() != 2) return out.fail("usage: load <zone|file>");
                       const fs::path file = findLevel(paths, a[1]);
                       if (file.empty()) return out.fail(std::format("no zone {}", a[1]));
                       try {
                         world.load(readLevelFile(file), pathText(file.stem()));
                       } catch (const ZoneError& e) {
                         return out.fail(std::format("{}: {}", pathText(file), e.what()));
                       }
                       out.print(zoneSummary(world));
                     });
  console.addCommand("save", "save [zone|file]",
                     "saves the world as a .bxz: by name into the store's levels folder, or to a path",
                     [&world, paths](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: save [zone|file]");
                       const std::string target = a.size() == 2 ? a[1] : world.name.value_or("");
                       if (target.empty()) return out.fail("the zone has no name: save <zone|file>");
                       fs::path file = isPath(target) ? utf8Path(target) : paths.saved / utf8Path(target + ".bxz");
                       std::vector<uint8_t> bytes;
                       try {
                         bytes = encodeZone(world.save());
                       } catch (const ZoneError& e) {
                         return out.fail(e.what());
                       }
                       std::error_code ec;
                       if (file.has_parent_path()) fs::create_directories(file.parent_path(), ec);
                       std::ofstream f(file, std::ios::binary | std::ios::trunc);
                       f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                       if (!f) return out.fail(std::format("can't write {}", pathText(file)));
                       out.print(std::format("saved {} ({} bytes)", pathText(file), bytes.size()));
                     });
  console.addCommand("wind", "wind [heading] [strength]",
                     "the wind: heading in degrees round from +x toward +z, strength (1 a breeze, 0 still); leaves sway "
                     "and smoke drifts with it",
                     [&world](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 3) return out.fail("usage: wind [heading] [strength]");
                       double v = 0;
                       if (a.size() >= 2) {
                         if (!readNumber(a[1], &v)) return out.fail("usage: wind [heading] [strength]");
                         world.wind.heading = v;
                       }
                       if (a.size() == 3) {
                         if (!readNumber(a[2], &v) || v < 0) return out.fail("usage: wind [heading] [strength]");
                         world.wind.strength = v;
                       }
                       out.print(std::format("wind toward {:.0f} degrees, strength {:.2f}", world.wind.heading, world.wind.strength));
                     });
  console.addCommand("zone", "zone", "what the loaded zone holds", [&world](const CommandArgs&, CommandOutput& out) {
    out.print(zoneSummary(world));
    if (world.bounds) {
      const Bounds& b = *world.bounds;
      out.print(std::format("  bounds x {}..{}, z {}..{}", b[0], b[1], b[2], b[3]));
    }
    for (const Spawn& s : world.spawns) out.print(std::format("  spawn {} at {} {} {}", s.name, s.at[0], s.at[1], s.at[2]));
    for (const Exit& e : world.exits) {
      out.print(std::format("  exit to {} ({}) over {} {} {} .. {} {} {}", e.target, e.spawn, e.cells[0], e.cells[1],
                            e.cells[2], e.cells[3], e.cells[4], e.cells[5]));
    }
  });
  console.addCommand(
      "fill", "fill <x0> <y0> <z0> <x1> <y1> <z1> <material|air> [shape [state [facing [cell]]]]",
      "sets a box of tiles to one part of a material (tests, any world scale), or empties them; no undo. state "
      "and facing as files spell them (- for the default), cell the Grid cell (block.h cellAt)",
      [&world](const CommandArgs& a, CommandOutput& out) {
        const char* usage = "usage: fill <x0> <y0> <z0> <x1> <y1> <z1> <material|air> [shape [state [facing [cell]]]]";
        int c[6] = {};
        if (a.size() < 8 || a.size() > 12) return out.fail(usage);
        for (int i = 0; i < 6; ++i) {
          if (!parseInt(a[1 + i], &c[i])) return out.fail(usage);
        }
        std::optional<Block> block;
        if (a[7] != "air") {
          Part part;
          for (size_t i = 0; i < materialCount(); ++i) {
            if (materialName(static_cast<MaterialId>(i)) == a[7]) part.material = static_cast<MaterialId>(i);
          }
          if (part.material == kNoMaterial) return out.fail(std::format("no material {}", a[7]));
          if (a.size() >= 9) {
            const auto shape = parseShape(a[8]);
            if (!shape) return out.fail(std::format("no shape {}", a[8]));
            part.shape = *shape;
          }
          if (a.size() >= 10 && a[9] != "-") {
            const int state = parseState(part.shape, a[9]);
            if (state < 0) return out.fail(std::format("{} has no state {}", a[8], a[9]));
            part.state = static_cast<uint8_t>(state);
          }
          if (a.size() >= 11 && a[10] != "-") {
            const auto facing = parseFacing(a[10]);
            if (!facing) return out.fail(std::format("no facing {} (N, E, S, W)", a[10]));
            part.facing = *facing;
          }
          int cell = 0;
          if (a.size() == 12 && (!parseInt(a[11], &cell) || cell < 0 || cell >= kGrid * kGrid * kGrid)) return out.fail(usage);
          part.at = static_cast<uint8_t>(cell);
          if (!partFits(part)) return out.fail("that part doesn't fit its tile at that cell");
          block = makeBlock(std::span<const Part>(&part, 1));
        }
        const long long n = (std::abs(c[3] - c[0]) + 1LL) * (std::abs(c[4] - c[1]) + 1LL) * (std::abs(c[5] - c[2]) + 1LL);
        if (n > 1000000) return out.fail(std::format("{} tiles is over a million", n));
        for (int x = std::min(c[0], c[3]); x <= std::max(c[0], c[3]); ++x) {
          for (int y = std::max(std::min(c[1], c[4]), kYMin); y <= std::min(std::max(c[1], c[4]), kYMax); ++y) {
            for (int z = std::min(c[2], c[5]); z <= std::max(c[2], c[5]); ++z) {
              block ? world.setBlock(x, y, z, *block) : world.eraseBlock(x, y, z);
            }
          }
        }
        out.print(std::format("{} tiles {}", n, block ? "filled with " + std::string(a[7]) : "emptied"));
      });
  console.addCommand("stand", "stand <x> <z>", "where a column is stood on: its top standable level and surface",
                     [&world](const CommandArgs& a, CommandOutput& out) {
                       int x = 0, z = 0;
                       if (a.size() != 3 || !parseInt(a[1], &x) || !parseInt(a[2], &z)) return out.fail("usage: stand <x> <z>");
                       const auto y = columnTop(world, x, z);
                       if (!y) return out.fail(std::format("nothing stands at {} {}", x, z));
                       out.print(std::format("{} {} {}: surface level {:.4g}, {:.4g} m", x, *y, z,
                                             surfaceLevel(world, x, *y, z), surfaceHeight(world, x, *y, z)));
                     });
  console.addCommand("path", "path <x> <y> <z> <x> <y> <z> [diag]",
                     "A* from one standing cell to another; diag allows diagonal steps",
                     [&world](const CommandArgs& a, CommandOutput& out) {
                       int v[6] = {};
                       bool ok = (a.size() == 7 || (a.size() == 8 && a[7] == "diag"));
                       for (int i = 0; ok && i < 6; ++i) ok = parseInt(a[1 + i], &v[i]);
                       if (!ok) return out.fail("usage: path <x> <y> <z> <x> <y> <z> [diag]");
                       PathOptions options;
                       options.diagonals = a.size() == 8;
                       const auto path = findPath(world, {v[0], v[1], v[2]}, {v[3], v[4], v[5]}, options);
                       if (path.empty()) return out.fail("no path");
                       std::string steps;
                       for (const Cell& c : path) steps += std::format(" {},{},{}", c.x, c.y, c.z);
                       out.print(std::format("{} steps:{}", path.size(), steps));
                     });
}

}  // namespace bxbe
