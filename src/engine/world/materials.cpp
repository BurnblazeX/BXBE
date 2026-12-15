#include "engine/world/materials.h"

#include <array>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <deque>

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

struct Table {
  std::mutex lock;
  std::array<std::atomic<uint8_t>, 0x10000> flags{};  // by MaterialId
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

bool isTranslucentMaterial(MaterialId id) { return has(id, kTranslucent); }

}  // namespace bxbe
