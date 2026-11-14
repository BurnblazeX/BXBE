#include "engine/world/exits.h"

#include <algorithm>

namespace bxbe {

std::array<int, 6> exitBox(std::array<int, 3> a, std::array<int, 3> b) {
  return {std::min(a[0], b[0]), std::min(a[1], b[1]), std::min(a[2], b[2]),
          std::max(a[0], b[0]), std::max(a[1], b[1]), std::max(a[2], b[2])};
}

bool inExit(const Exit& e, int x, int y, int z) {
  const auto& c = e.cells;
  return x >= c[0] && x <= c[3] && y >= c[1] && y <= c[4] && z >= c[2] && z <= c[5];
}

const Exit* exitAt(std::span<const Exit> exits, int x, int y, int z) {
  for (const Exit& e : exits) {
    if (inExit(e, x, y, z)) return &e;
  }
  return nullptr;
}

std::vector<Exit> exitsWithout(std::span<const Exit> exits, const std::array<int, 6>& b) {
  std::vector<Exit> out;
  for (const Exit& e : exits) {
    const auto& c = e.cells;
    if (c[3] < b[0] || c[0] > b[3] || c[4] < b[1] || c[1] > b[4] || c[5] < b[2] || c[2] > b[5]) out.push_back(e);
  }
  return out;
}

std::optional<Exit> validExit(const JsonValue& e) {
  const JsonValue* cells = e.get("cells");
  if (!cells || !cells->isArray() || cells->asArray().size() != 6) return std::nullopt;
  std::array<int, 6> c{};
  for (size_t i = 0; i < 6; ++i) {
    if (!cells->asArray()[i].isInteger()) return std::nullopt;
    c[i] = static_cast<int>(cells->asArray()[i].asNumber());
  }
  const JsonValue* target = e.get("target");
  if (!target || !target->isString() || target->asString().empty()) return std::nullopt;
  Exit out;
  out.cells = exitBox({c[0], c[1], c[2]}, {c[3], c[4], c[5]});
  out.target = target->asString();
  if (const JsonValue* spawn = e.get("spawn"); spawn && spawn->isString() && !spawn->asString().empty()) {
    out.spawn = spawn->asString();
  }
  return out;
}

JsonValue exitJson(const Exit& e) {
  JsonValue j = JsonValue::object();
  JsonValue cells = JsonValue::array();
  for (int v : e.cells) cells.push(v);
  j.set("cells", cells);
  j.set("target", e.target);
  j.set("spawn", e.spawn);
  return j;
}

const Exit* ExitTracker::update(std::span<const Exit> exits, int x, int y, int z) {
  const Exit* e = exitAt(exits, x, y, z);
  if (!e) {
    armed_ = true;
    return nullptr;
  }
  return armed_ ? e : nullptr;
}

}  // namespace bxbe
