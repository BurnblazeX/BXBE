#include "engine/world/materials.h"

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

struct Table {
  std::mutex lock;
  std::deque<Material> list;  // a deque: names handed out stay put as it grows
  std::unordered_map<std::string, MaterialId> byName;

  Table() {
    // WebBXB's built-in list, in its order, then BXBE's: append, never reorder.
    for (const Material& m : {Material{"grass", false, true}, Material{"marble"}, Material{"ironPlate"},
                              Material{"glass", true}, Material{"stainedGlass", true}, Material{"frostedGlass", true},
                              Material{std::string(kLeavesMaterial), false, false, true},
                              Material{std::string(kSmokeMaterial), false, false, false, true}}) {
      byName.emplace(m.name, static_cast<MaterialId>(list.size()));
      list.push_back(m);
    }
  }
};

Table& table() {
  static Table t;
  return t;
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

bool isGlassMaterial(MaterialId id) {
  const Material* m = find(id);
  return m && m->glass;
}

bool isNatureMaterial(MaterialId id) {
  const Material* m = find(id);
  return m && m->nature;
}

bool isLeavesMaterial(MaterialId id) {
  const Material* m = find(id);
  return m && m->leaves;
}

bool isSmokeMaterial(MaterialId id) {
  const Material* m = find(id);
  return m && m->smoke;
}

void setMaterialSeeThrough(MaterialId id, bool seeThrough, bool translucent) {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  if (id >= t.list.size()) return;
  t.list[id].seeThrough = seeThrough;
  t.list[id].translucent = translucent;
}

void clearMaterialLooks() {
  Table& t = table();
  std::scoped_lock guard(t.lock);
  for (Material& m : t.list) m.seeThrough = m.translucent = false;
}

bool isSeeThroughMaterial(MaterialId id) {
  const Material* m = find(id);
  return m && m->seeThrough;
}

bool isTranslucentMaterial(MaterialId id) {
  const Material* m = find(id);
  return m && m->translucent;
}

}  // namespace bxbe
