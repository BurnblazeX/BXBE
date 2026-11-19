#include "engine/world/scale.h"

#include <cmath>
#include <format>

#include "engine/common.h"

namespace bxbe {

std::string WorldScale::problem() const {
  if (!(block > 0) || block > 64) return std::format("a block of {} m", block);
  // Shapes are in 36ths of a tile, and a part's Grid cell fits a byte (block.h).
  if (grid < 1 || grid > 6 || 36 % grid) return std::format("a Grid of {} (it divides 36, up to 6: 1, 2, 3, 4 or 6)", grid);
  if (art < 1 || art > 256 || art % grid) return std::format("{} texels a block (a Grid cell is whole texels: a multiple of {})", art, grid);
  if (shade < 1 || art % shade) return std::format("shading at {} (the art's {} a whole multiple of it)", shade, art);
  if (field < 1 || field % grid) return std::format("a field of {} (a multiple of the Grid, {})", field, grid);
  return {};
}

std::string WorldScale::text() const {
  std::string out = std::format("{} m, Grid {}, {} texels", block, grid, art);
  if (shade != art) out += std::format(", shaded at {}", shade);
  if (field != art) out += std::format(", field {}", field);
  return out;
}

std::optional<WorldScale> WorldScale::parse(std::string_view text) {
  std::vector<std::string_view> parts;
  for (size_t at = 0;;) {
    const size_t slash = text.find('/', at);
    parts.push_back(text.substr(at, slash == std::string_view::npos ? std::string_view::npos : slash - at));
    if (slash == std::string_view::npos) break;
    at = slash + 1;
  }
  if (parts.size() < 3 || parts.size() > 5) return std::nullopt;
  WorldScale s;
  if (!parseNumber(parts[0], &s.block) || !parseInt(parts[1], &s.grid) || !parseInt(parts[2], &s.art)) return std::nullopt;
  s.shade = s.field = s.art;
  if (parts.size() >= 4 && !parseInt(parts[3], &s.shade)) return std::nullopt;
  if (parts.size() == 5 && !parseInt(parts[4], &s.field)) return std::nullopt;
  return s;
}

const WorldScale& worldScale() { return scale_detail::current.scale; }

bool setWorldScale(const WorldScale& scale, std::string* error) {
  if (const std::string p = scale.problem(); !p.empty()) {
    if (error) *error = "the world scale can't be " + p;
    return false;
  }
  auto& c = scale_detail::current;
  c.scale = scale;
  c.gridMetres = scale.block / scale.grid;
  c.halfGridMetres = c.gridMetres / 2;
  c.texelMetres = scale.block / scale.art;
  c.spritePixelsPerMetre = scale.art / scale.block;
  return true;
}

JsonValue scaleJson(const WorldScale& s) {
  JsonValue v = JsonValue::object();
  v.set("block", s.block);
  v.set("grid", s.grid);
  v.set("art", s.art);
  return v;
}

std::optional<WorldScale> scaleFromJson(const JsonValue* v) {
  WorldScale s = kBoxBladeScale;
  if (!v) return s;
  if (!v->isObject()) return std::nullopt;
  const JsonValue *b = v->get("block"), *g = v->get("grid"), *a = v->get("art");
  if (!b || !b->isNumber() || !g || !g->isInteger() || !a || !a->isInteger()) return std::nullopt;
  s.block = b->asNumber();
  s.grid = static_cast<int>(g->asNumber());
  s.art = s.shade = s.field = static_cast<int>(a->asNumber());
  if (!s.problem().empty()) return std::nullopt;
  return s;
}

}  // namespace bxbe
