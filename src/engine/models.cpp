#include "engine/models.h"

#include <format>
#include <random>

#include "engine/console.h"
#include "engine/log.h"
#include "engine/renderer.h"
#include "engine/world/ground.h"
#include "engine/world/lights.h"
#include "engine/world/trees.h"

namespace bxbe {

ModelSet::ModelSet(const std::filesystem::path& assetsDir, World& world, Lights& lights, Renderer& renderer,
                       Console& console, const TilePicker& pick)
    : objectsDir_(assetsDir / "objects"), texturesDir_(assetsDir / "textures" / "objects"), world_(world), lights_(lights) {
  load();
  renderer.setModels(&placements_, &library_);
  console.addCommand(
      "models", "models [reload]", "the models in assets/objects (cubes, frames, light, warnings) and how many are placed",
      [this, &renderer](const CommandArgs& a, CommandOutput& out) {
        if (a.size() == 2 && a[1] == "reload") load();
        for (const auto& [name, m] : library_.all()) {
          out.print(std::format("{}: {} cubes, {} x {} texture{}{}{}", name, m.cubes.size(), m.width, m.height,
                                m.frames > 1 ? std::format(", {} frames at {:.2f} s", m.frames, m.frameSeconds) : "",
                                m.lightTiles ? std::format(", a light of {} tiles", *m.lightTiles) : "",
                                m.warnings.empty() ? "" : std::format(", {} warnings", m.warnings.size())));
          for (const auto& w : m.warnings) out.print("  " + w);
        }
        for (const PlacedModel& p : placements_.placed) {
          if (p.model->leafSpecies < 0) continue;
          out.print(std::format("{} on block {} {} {}: {} wood boxes, {} leaf cells ({} drawn)", p.name, p.block[0],
                                p.block[1], p.block[2], p.cubes.size(), p.leafCells.size(), p.leaves.size()));
        }
        std::string missing;
        for (const auto& n : placements_.missing) missing += (missing.empty() ? "" : ", ") + n;
        out.print(std::format("{} placed ({} faces drawn){}", placements_.placed.size(), renderer.modelFaces(),
                              missing.empty() ? "" : "; not drawn yet: " + missing));
      });
  console.addCommand(
      "model", "model place <name> <x> <z> [yaw] | model at <px> <py> <name> [yaw] | model remove <x> <y> <z>",
      "puts a model on a column's ground or the tile at a pixel of the picture (a row of the zone: it saves with it), "
      "or takes away the models on a block",
      [this, &pick](const CommandArgs& a, CommandOutput& out) {
        const char* usage = "usage: model place <name> <x> <z> [yaw] | model at <px> <py> <name> [yaw] | model remove <x> <y> <z>";
        if (a.size() >= 2 && a[1] == "remove") {
          int x = 0, y = 0, z = 0;
          if (a.size() != 5 || !parseInt(a[2], &x) || !parseInt(a[3], &y) || !parseInt(a[4], &z)) return out.fail(usage);
          auto& rows = world_.models.asArray();
          const size_t before = rows.size();
          std::erase_if(rows, [&](const JsonValue& row) {
            const auto& r = row.asArray();
            return r.size() >= 4 && r[1].asNumber() == x && r[2].asNumber() == y && r[3].asNumber() == z;
          });
          place();
          return out.print(std::format("{} taken off block {} {} {}", before - rows.size(), x, y, z));
        }
        const bool at = a.size() >= 2 && a[1] == "at";
        if (a.size() < 5 || a.size() > 6 || (a[1] != "place" && !at)) return out.fail(usage);
        const std::string& name = at ? a[4] : a[2];
        int u = 0, v = 0, yaw = 0;
        if (!parseInt(at ? a[2] : a[3], &u) || !parseInt(at ? a[3] : a[4], &v) || (a.size() == 6 && !parseInt(a[5], &yaw))) {
          return out.fail(usage);
        }
        const auto tree = parseTreeName(name);
        if (!library_.find(name) && !(tree && library_.trees().contains("tree_" + tree->species))) {
          return out.fail(std::format("no model {} (models lists them; a tree is tree_<species>#<seed>@<age>)", name));
        }
        std::optional<Cell> tile;
        if (!at) {
          if (const auto y = columnTop(world_, u, v)) tile = Cell{u, *y, v};
        } else {
          tile = pick.atPixel(u, v);
        }
        if (!tile) return out.fail("nothing to stand it on there");
        world_.models.asArray().push_back(JsonValue::array({name, tile->x, tile->y, tile->z, ((yaw % 4) + 4) % 4}));
        place();
        out.print(std::format("{} on block {} {} {}, turned {}", name, tile->x, tile->y, tile->z, ((yaw % 4) + 4) % 4));
      });
  console.addCommand(
      "tree", "tree <x> <z> [age] [seed] [species] | tree at <px> <py> [age] [seed] [species]",
      "grows a tree on a column's ground or the tile at a pixel of the picture (a zone row, tree_<species>#<seed>@<age>: "
      "it saves); age 1-500 (full size at 160), a random seed if none, an oak if no species",
      [this, &pick](const CommandArgs& a, CommandOutput& out) {
        const char* usage = "usage: tree <x> <z> [age] [seed] [species] | tree at <px> <py> [age] [seed] [species]";
        const bool at = a.size() >= 2 && a[1] == "at";
        const size_t first = at ? 2 : 1;
        int u = 0, v = 0, age = 160;
        if (a.size() < first + 2 || a.size() > first + 5 || !parseInt(a[first], &u) || !parseInt(a[first + 1], &v)) {
          return out.fail(usage);
        }
        if (a.size() > first + 2 && (!parseInt(a[first + 2], &age) || age < 1 || age > 500)) return out.fail(usage);
        int64_t seed = static_cast<int64_t>(std::random_device{}() % 1000000);
        if (a.size() > first + 3) {
          int s = 0;
          if (!parseInt(a[first + 3], &s)) return out.fail(usage);
          seed = s;
        }
        const std::string species = a.size() > first + 4 ? a[first + 4] : "oak";
        if (!findTreeSpecies(species)) return out.fail(std::format("no species {}", species));
        std::optional<Cell> tile;
        if (!at) {
          if (const auto y = columnTop(world_, u, v)) tile = Cell{u, *y, v};
        } else {
          tile = pick.atPixel(u, v);
        }
        if (!tile) return out.fail("nothing to grow it on there");
        const std::string name = treeName(species, seed, age);
        world_.models.asArray().push_back(JsonValue::array({name, tile->x, tile->y, tile->z, 0}));
        place();
        out.print(std::format("{} on block {} {} {}", name, tile->x, tile->y, tile->z));
      });
}

std::string ModelSet::filesStamp() const {
  std::string out;
  std::error_code ec;
  for (const auto& dir : {objectsDir_, texturesDir_}) {
    for (auto it = std::filesystem::recursive_directory_iterator(dir, ec);
         !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
      if (!it->is_regular_file()) continue;
      out += it->path().string() + std::to_string(it->file_size(ec)) +
             std::to_string(static_cast<long long>(it->last_write_time(ec).time_since_epoch().count())) + ";";
    }
  }
  return out;
}

void ModelSet::place() {
  const std::vector<std::string> missingBefore = placements_.missing;
  placements_.rebuild(world_, library_);
  lights_.setModelLights(placements_.lights());
  loads_ = world_.loads();
  if (!placements_.missing.empty() && placements_.missing != missingBefore) {
    std::string names;
    for (const auto& n : placements_.missing) names += (names.empty() ? "" : ", ") + n;
    log::info("models: {} placed; not in assets/objects (skipped): {}", placements_.placed.size(), names);
  }
}

void ModelSet::load() {
  library_.load(objectsDir_);
  stamp_ = filesStamp();
  for (const auto& e : library_.errors()) log::warn("models: {}", e);
  for (const auto& [name, m] : library_.all()) {
    for (const auto& w : m.warnings) log::warn("models: {}: {}", name, w);
  }
  log::info("models: {} from {}", library_.all().size(), objectsDir_.string());
  place();
}

}  // namespace bxbe
