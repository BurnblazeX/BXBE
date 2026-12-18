// --- The game's material numbers (effects.h has the why) ---
#include "game/effects.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

#include "engine/console.h"
#include "engine/json.h"
#include "engine/log.h"
#include "engine/world/materials.h"

namespace bxbe {
namespace {

std::string fileStamp(const std::filesystem::path& p) {
  std::error_code ec;
  const auto t = std::filesystem::last_write_time(p, ec);
  return ec ? std::string("-") : std::format("{}", t.time_since_epoch().count());
}

std::string readText(const std::filesystem::path& p, bool* ok) {
  std::ifstream in(p, std::ios::binary);
  *ok = static_cast<bool>(in);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string describe(const MaterialProps& p) {
  return std::format("flammability {}, porosity {}, friction {}, hardness {}, fuel {}, moisture {}, {}{}dust {}{}, burns to {}",
                     p.flammability, p.porosity, p.friction, p.hardness, p.fuel, p.moisture, p.conductive ? "conductive, " : "",
                     p.reflective ? "reflective, " : "", p.dustLevel(), p.dust < 0 ? " (worked out)" : "",
                     p.burnsTo == kNoMaterial ? std::string("nothing (gone)") : materialName(p.burnsTo));
}

}  // namespace

Effects::Effects(const std::filesystem::path& assetsDir, Console& console) : assetsDir_(assetsDir) {
  loadMaterials();
  stamps_ = fileStamps();
  console.addCommand("material", "material [<name>]", "a material's physical numbers (assets/materials.json), or all of them",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() == 2 && a[1] == "reload") {
                         loadMaterials();
                         return out.print("materials.json read again");
                       }
                       if (a.size() == 2) {
                         const MaterialId id = materialId(a[1]);
                         return out.print(std::format("{}: {}", a[1], describe(materialProps(id))));
                       }
                       if (a.size() != 1) return out.fail("usage: material [<name>|reload]");
                       for (size_t id = 0; id < materialCount(); ++id) {
                         const auto m = static_cast<MaterialId>(id);
                         out.print(std::format("  {}: {}", materialName(m), describe(materialProps(m))));
                       }
                       out.print(std::format("{} model materials named", modelMaterialCount()));
                     });
}

void Effects::loadMaterials() {
  std::string error;
  std::vector<std::string> warnings;
  const std::filesystem::path file = assetsDir_ / "materials.json";
  if (!loadMaterialProps(file, &error, &warnings)) {
    log::warn("materials: {} (the built-in defaults stand)", error);
  } else {
    for (const std::string& w : warnings) log::info("materials: {}", w);
    log::info("materials: read {}", file.string());
  }
  // The model sidecars: assets/objects/<folder>/materials.json, {"<model>": "<material>"}; a model's
  // name is its path's ("decor/chair.bbmodel" is decor_chair), a sidecar names it whole or by its file's stem.
  std::vector<std::pair<std::string, MaterialId>> models;
  std::error_code ec;
  const std::filesystem::path objects = assetsDir_ / "objects";
  for (auto it = std::filesystem::recursive_directory_iterator(objects, ec); !ec && it != std::filesystem::end(it); it.increment(ec)) {
    if (!it->is_regular_file(ec) || it->path().filename() != "materials.json") continue;
    bool ok = false;
    const std::string text = readText(it->path(), &ok);
    const std::optional<JsonValue> json = parseJson(text);
    if (!ok || !json || !json->isObject()) {
      log::warn("materials: {} isn't a JSON object", it->path().string());
      continue;
    }
    std::string folder = std::filesystem::relative(it->path().parent_path(), objects, ec).generic_string();
    std::replace(folder.begin(), folder.end(), '/', '_');
    for (const auto& [name, v] : json->asObject()) {
      if (!v.isString()) continue;
      const std::string full = name.find('_') != std::string::npos || folder.empty() || folder == "." ? name : folder + "_" + name;
      models.push_back({full, materialId(v.asString())});
    }
  }
  setModelMaterials(std::move(models));
}

std::string Effects::fileStamps() const {
  std::string s = fileStamp(assetsDir_ / "materials.json");
  std::error_code ec;
  for (auto it = std::filesystem::recursive_directory_iterator(assetsDir_ / "objects", ec); !ec && it != std::filesystem::end(it);
       it.increment(ec)) {
    if (it->path().filename() == "materials.json") s += "|" + it->path().generic_string() + fileStamp(it->path());
  }
  return s;
}

void Effects::checkFiles() {
  const std::string now = fileStamps();
  if (now == stamps_) return;
  stamps_ = now;
  loadMaterials();
}

}  // namespace bxbe
