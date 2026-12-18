#include "engine/world/materials.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <format>
#include <fstream>
#include <iterator>
#include <mutex>
#include <set>
#include <unordered_map>

#include "engine/json.h"

namespace bxbe {
namespace {

struct Material {
  std::string name;
  bool glass = false;
  bool nature = false;
  bool leaves = false, smoke = false;
  bool seeThrough = false;    // from its art
  bool translucent = false;
};

// Each material's flags, read without the lock: the meshing asks per part from
// every job worker at once, and the lock made a parallel mesh slower than one
// thread's. Written under the lock as the list changes.
enum : uint8_t { kGlass = 1, kNature = 2, kLeaves = 4, kSmoke = 8, kSeeThrough = 16, kTranslucent = 32 };

uint8_t flagsOf(const Material& m) {
  return (m.glass ? kGlass : 0) | (m.nature ? kNature : 0) | (m.leaves ? kLeaves : 0) | (m.smoke ? kSmoke : 0) |
         (m.seeThrough ? kSeeThrough : 0) | (m.translucent ? kTranslucent : 0);
}

// A material's props word: packMaterialProps in the low 32 bits, burnsTo in
// the next 16, kHasRow in bit 48 (else the defaults' word stands).
constexpr uint64_t kHasRow = uint64_t{1} << 48;

struct Table {
  std::mutex lock;
  std::array<std::atomic<uint8_t>, 0x10000> flags{};  // by MaterialId
  std::array<std::atomic<uint64_t>, 0x10000> props{};   // by MaterialId: its row (kHasRow), else 0
  std::array<std::atomic<uint32_t>, 0x10000> top{}, side{};  // mean colours, linear RGB8; 0 none yet
  std::atomic<uint64_t> defaults{0};  // the file's defaults, as a row's word
  std::atomic<uint64_t> generation{0};
  std::unordered_map<std::string, MaterialId> models;  // a model's material, by its name
  std::deque<Material> list;  // a deque: names handed out stay put as it grows
  std::unordered_map<std::string, MaterialId> byName;

  Table() {
    // WebBXB's built-in list, in its order, then BXBE's: append, never reorder.
    for (const Material& m : {Material{"grass", false, true}, Material{"marble"}, Material{"ironPlate"},
                              Material{"glass", true}, Material{"stainedGlass", true}, Material{"frostedGlass", true},
                              Material{std::string(kLeavesMaterial), false, false, true},
                              Material{std::string(kSmokeMaterial), false, false, false, true}}) {
      byName.emplace(m.name, static_cast<MaterialId>(list.size()));
      flags[list.size()].store(flagsOf(m), std::memory_order_relaxed);
      list.push_back(m);
    }
  }
};

Table& table() {
  static Table t;
  return t;
}

bool has(MaterialId id, uint8_t flag) {
  return (table().flags[id].load(std::memory_order_relaxed) & flag) != 0;
}

const Material* find(MaterialId id) {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  return id < t.list.size() ? &t.list[id] : nullptr;
}

}  // namespace

MaterialId materialId(std::string_view name) {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  const std::string key(name);
  if (auto it = t.byName.find(key); it != t.byName.end()) return it->second;
  const auto id = static_cast<MaterialId>(t.list.size());
  t.list.push_back({key});
  t.byName.emplace(key, id);
  return id;
}

const std::string& materialName(MaterialId id) {
  static const std::string none;
  const Material* m = find(id);
  return m ? m->name : none;
}

size_t materialCount() {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  return t.list.size();
}

bool isGlassMaterial(MaterialId id) { return has(id, kGlass); }

bool isNatureMaterial(MaterialId id) { return has(id, kNature); }

bool isLeavesMaterial(MaterialId id) { return has(id, kLeaves); }

bool isSmokeMaterial(MaterialId id) { return has(id, kSmoke); }

void setMaterialSeeThrough(MaterialId id, bool seeThrough, bool translucent) {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  if (id >= t.list.size()) return;
  t.list[id].seeThrough = seeThrough;
  t.list[id].translucent = translucent;
  t.flags[id].store(flagsOf(t.list[id]), std::memory_order_relaxed);
}

void clearMaterialLooks() {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  for (size_t i = 0; i < t.list.size(); ++i) {
    t.list[i].seeThrough = t.list[i].translucent = false;
    t.flags[i].store(flagsOf(t.list[i]), std::memory_order_relaxed);
  }
}

bool isSeeThroughMaterial(MaterialId id) { return has(id, kSeeThrough); }

// --- Props ---

namespace {

uint64_t wordOf(const MaterialProps& p) {
  return packMaterialProps(p) | (static_cast<uint64_t>(p.burnsTo) << 32);
}
MaterialProps propsOf(uint64_t word) {
  MaterialProps p = unpackMaterialProps(static_cast<uint32_t>(word));
  p.burnsTo = static_cast<MaterialId>(word >> 32);
  return p;
}
const MaterialProps kBuiltIn{};
uint64_t defaultsWord() {
  const uint64_t d = table().defaults.load(std::memory_order_acquire);
  return d ? d : wordOf(kBuiltIn);
}

}  // namespace

int MaterialProps::dustLevel() const {
  if (dust >= 0) return std::min<int>(dust, 7);
  return std::clamp((porosity + (7 - hardness)) / 2, 0, 7);
}

uint32_t packMaterialProps(const MaterialProps& p) {
  const auto b = [](int v) { return static_cast<uint32_t>(std::clamp(v, 0, 7)); };
  return b(p.flammability) | b(p.porosity) << 3 | b(p.friction) << 6 | b(p.hardness) << 9 | b(p.fuel) << 12 |
         b(p.moisture) << 15 | b(p.dustLevel()) << 18 | (p.conductive ? 1u << 21 : 0u) | (p.reflective ? 1u << 22 : 0u) |
         (p.dust >= 0 ? 1u << 23 : 0u);
}

MaterialProps unpackMaterialProps(uint32_t w) {
  MaterialProps p;
  p.flammability = w & 7, p.porosity = (w >> 3) & 7, p.friction = (w >> 6) & 7, p.hardness = (w >> 9) & 7;
  p.fuel = (w >> 12) & 7, p.moisture = (w >> 15) & 7;
  p.conductive = (w >> 21) & 1, p.reflective = (w >> 22) & 1;
  p.dust = (w >> 23) & 1 ? static_cast<int8_t>((w >> 18) & 7) : int8_t{-1};
  return p;
}

MaterialProps materialProps(MaterialId id) {
  if (id == kNoMaterial) return propsOf(defaultsWord());
  const uint64_t w = table().props[id].load(std::memory_order_acquire);
  return propsOf(w & kHasRow ? w : defaultsWord());
}

uint64_t materialPropsGeneration() { return table().generation.load(std::memory_order_acquire); }

std::optional<MaterialFile> parseMaterialProps(std::string_view text, std::string* error) {
  const std::optional<JsonValue> json = parseJson(text);
  const auto fail = [&](std::string why) {
    if (error) *error = std::move(why);
    return std::nullopt;
  };
  if (!json || !json->isObject()) return fail("not a JSON object");
  MaterialFile file;
  std::vector<std::pair<std::string, std::string>> burns;  // row, the name it burns to
  // A row's fields over `base`.
  const auto readRow = [&](const std::string& name, const JsonValue& row, MaterialProps base, std::string* burnsTo) -> std::optional<MaterialProps> {
    if (!row.isObject()) {
      fail(std::format("{}: not an object", name));
      return std::nullopt;
    }
    for (const auto& [key, v] : row.asObject()) {
      const auto scale = [&](uint8_t& out) {
        if (!v.isNumber()) return void(file.warnings.push_back(std::format("{}.{}: not a number, left as it was", name, key)));
        const double n = v.asNumber();
        const int c = std::clamp(static_cast<int>(std::lround(n)), 0, 7);
        if (c != n) file.warnings.push_back(std::format("{}.{}: {} taken as {} (0-7)", name, key, jsNumber(n), c));
        out = static_cast<uint8_t>(c);
      };
      const auto flag = [&](bool& out) {
        if (!v.isBool()) return void(file.warnings.push_back(std::format("{}.{}: not true or false, left as it was", name, key)));
        out = v.asBool();
      };
      if (key == "flammability") scale(base.flammability);
      else if (key == "porosity") scale(base.porosity);
      else if (key == "friction") scale(base.friction);
      else if (key == "hardness") scale(base.hardness);
      else if (key == "fuel") scale(base.fuel);
      else if (key == "moisture") scale(base.moisture);
      else if (key == "conductive") flag(base.conductive);
      else if (key == "reflective") flag(base.reflective);
      else if (key == "dust") {
        if (v.isNull()) {
          base.dust = -1;
        } else {
          uint8_t d = 0;
          scale(d);
          base.dust = static_cast<int8_t>(d);
        }
      } else if (key == "burnsTo") {
        if (v.isNull()) {
          *burnsTo = "";
          base.burnsTo = kNoMaterial;
        } else if (v.isString()) {
          *burnsTo = v.asString();
        } else {
          file.warnings.push_back(std::format("{}.burnsTo: not a name or null", name));
        }
      } else if (!key.starts_with("_")) {
        file.warnings.push_back(std::format("{}: {} isn't a field (left out)", name, key));
      }
    }
    return base;
  };
  if (const JsonValue* d = json->get("defaults")) {
    std::string burnsTo;
    auto p = readRow("defaults", *d, MaterialProps{}, &burnsTo);
    if (!p) return std::nullopt;
    file.defaults = *p;
    file.defaults.burnsTo = kNoMaterial;  // a default burning to one thing makes no sense
    if (!burnsTo.empty()) file.warnings.push_back("defaults.burnsTo: left out (a row names it)");
  }
  for (const auto& [name, row] : json->asObject()) {
    if (name == "defaults" || name.starts_with("_")) continue;
    std::string burnsTo;
    auto p = readRow(name, row, file.defaults, &burnsTo);
    if (!p) return std::nullopt;
    file.rows.push_back({name, *p});
    burns.push_back({name, burnsTo});
  }
  // The names: each row's and each burnsTo's, added if new.
  const size_t before = materialCount();
  for (size_t i = 0; i < file.rows.size(); ++i) {
    const std::string& name = file.rows[i].first;
    const size_t had = materialCount();
    materialId(name);
    if (materialCount() > had) file.warnings.push_back(std::format("{}: a new material (no art or zone has it yet)", name));
    if (!burns[i].second.empty()) {
      const size_t had2 = materialCount();
      file.rows[i].second.burnsTo = materialId(burns[i].second);
      if (materialCount() > had2) {
        file.warnings.push_back(std::format("{}.burnsTo: {} is a new material (no art or zone has it yet)", name, burns[i].second));
      }
    }
  }
  (void)before;
  for (const std::string& c : burnCycles(file)) file.warnings.push_back("burnsTo goes round: " + c);
  return file;
}

std::vector<std::string> burnCycles(const MaterialFile& file) {
  std::unordered_map<MaterialId, MaterialId> next;
  for (const auto& [name, p] : file.rows) {
    if (p.burnsTo != kNoMaterial) next[materialId(name)] = p.burnsTo;
  }
  std::vector<std::string> out;
  std::set<MaterialId> reported;
  for (const auto& [name, p] : file.rows) {
    const MaterialId start = materialId(name);
    if (reported.contains(start)) continue;
    std::vector<MaterialId> path{start};
    MaterialId at = start;
    while (true) {
      const auto it = next.find(at);
      if (it == next.end()) break;
      at = it->second;
      const auto seen = std::find(path.begin(), path.end(), at);
      if (seen != path.end()) {
        if (seen == path.begin()) {  // the loop itself, reported once from its first row
          std::string line;
          for (MaterialId m : path) line += materialName(m) + " -> ", reported.insert(m);
          out.push_back(line + materialName(at));
        }
        break;
      }
      path.push_back(at);
    }
  }
  return out;
}

void setMaterialProps(const MaterialFile& file) {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  // Every material there is gets its whole word in one store (its row's, or the
  // defaults'), so a worker reading during a reload sees the old or the new, never a mix.
  std::vector<uint64_t> words(t.list.size(), wordOf(file.defaults) | kHasRow);
  for (const auto& [name, p] : file.rows) {
    const auto it = t.byName.find(name);
    if (it != t.byName.end()) words[it->second] = wordOf(p) | kHasRow;
  }
  t.defaults.store(wordOf(file.defaults), std::memory_order_release);
  for (size_t i = 0; i < words.size(); ++i) t.props[i].store(words[i], std::memory_order_release);
  t.generation.fetch_add(1, std::memory_order_acq_rel);
}

bool loadMaterialProps(const std::filesystem::path& path, std::string* error, std::vector<std::string>* warnings) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error) *error = "can't read " + path.string();
    return false;
  }
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  const std::optional<MaterialFile> file = parseMaterialProps(text, error);
  if (!file) return false;
  setMaterialProps(*file);
  if (warnings) *warnings = file->warnings;
  return true;
}

uint32_t materialTopColour(MaterialId id) {
  const uint32_t c = id == kNoMaterial ? 0 : table().top[id].load(std::memory_order_relaxed);
  return c ? c & 0xFFFFFF : 0x808080;
}
uint32_t materialSideColour(MaterialId id) {
  const uint32_t c = id == kNoMaterial ? 0 : table().side[id].load(std::memory_order_relaxed);
  return c ? c & 0xFFFFFF : 0x808080;
}
void setMaterialColours(MaterialId id, uint32_t top, uint32_t side) {
  if (id == kNoMaterial) return;
  // Bit 24 marks it set (black is a colour too).
  table().top[id].store(top | 0x1000000u, std::memory_order_relaxed);
  table().side[id].store(side | 0x1000000u, std::memory_order_relaxed);
  table().generation.fetch_add(1, std::memory_order_acq_rel);
}

MaterialId modelMaterial(std::string_view model) {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  const auto it = t.models.find(std::string(model));
  return it == t.models.end() ? kNoMaterial : it->second;
}
void setModelMaterials(std::vector<std::pair<std::string, MaterialId>> list) {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  t.models.clear();
  for (auto& [name, id] : list) t.models[std::move(name)] = id;
}
size_t modelMaterialCount() {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  return t.models.size();
}

bool isTranslucentMaterial(MaterialId id) { return has(id, kTranslucent); }

}  // namespace bxbe
