#include "engine/world/block.h"

#include <algorithm>
#include <memory>

namespace bxbe {
namespace {

constexpr int kWebThird = kTile36 / 3;  // WebBXB's shape code is in thirds (shapeCode)

struct ShapeDef {
  std::string_view name;
  std::vector<std::string_view> states;
  bool turns;
  bool axis;   // turned by axis only (a pane)
  bool glass;  // glass may take it
};

const std::array<ShapeDef, kShapeCount>& shapeDefs() {
  static const std::array<ShapeDef, kShapeCount> defs = {{
      {"full", {"full"}, false, false, true},
      {"slab", {"slab"}, false, false, true},
      {"pane", {"pane"}, true, true, true},
      {"slope", {"low", "medium", "high"}, true, false, false},
      {"steps", {"three", "two", "flipped"}, true, false, false},
      {"cube", {"cube"}, false, false, true},
      {"segment", {"flat", "upright"}, true, true, true},
  }};
  return defs;
}
const ShapeDef& def(Shape s) { return shapeDefs()[static_cast<size_t>(s)]; }

// A slope state's rise, in Grid cells: low 1, medium 2, high 3, as far as the Grid has cells.
int slopeRise(int state) { return std::min(state + 1, kGrid); }

// A shape's boxes facing E at Grid cell 0.
std::vector<Box36> baseBoxes(Shape shape, int state) {
  auto box = [](int x0, int x1, int y0, int y1, int z0, int z1) {
    return Box36{static_cast<int8_t>(x0), static_cast<int8_t>(x1), static_cast<int8_t>(y0),
                 static_cast<int8_t>(y1), static_cast<int8_t>(z0), static_cast<int8_t>(z1)};
  };
  // Shapes are in Grid cells (G, in 36ths; n of them a tile): a slab or a
  // pane is one, steps one a step.
  const int T = kTile36, G = gridCell36(), n = kGrid;
  switch (shape) {
    case Shape::Full: return {box(0, T, 0, T, 0, T)};
    case Shape::Slab: return {box(0, T, 0, G, 0, T)};
    case Shape::Pane: return {box(0, G, 0, T, 0, T)};
    case Shape::Cube: return {box(0, G, 0, G, 0, G)};
    case Shape::Segment: return {state == kSegmentUpright ? box(0, G, 0, T, 0, G) : box(0, T, 0, G, 0, G)};
    case Shape::Slope: {
      // Twelve steps a texel (3/36) wide; step k's top is the plane's height
      // at its downhill edge, so the first, of no height, is left out.
      std::vector<Box36> out;
      const int rise = slopeRise(state);
      for (int k = 1; k < 12; ++k) out.push_back(box(3 * k, 3 * k + 3, 0, rise * G * k / 12, 0, T));
      return out;
    }
    case Shape::Steps: {
      // A step a Grid cell: up from the near side (three), the same a cell
      // in (two), or hanging from the top (flipped). A Grid of one is a block.
      std::vector<Box36> out;
      for (int k = state == 1 ? 1 : 0; k < n; ++k) {
        const int y = state == 2 ? n - 1 - k : state == 1 ? k - 1 : k;
        out.push_back(box(k * G, T, y * G, (y + 1) * G, 0, T));
      }
      if (out.empty()) out.push_back(box(0, T, 0, T, 0, T));
      return out;
    }
  }
  return {};
}

// Every shape, state, facing (N E S W) and Grid cell, made once.
struct BoxTable {
  static constexpr int kStates = 3, kFacings = 4, kCells = kMaxGridCells;
  std::vector<Box36> boxes[kShapeCount][kStates][kFacings][kCells];
  int grid = kGrid;  // what it was made for: made again if the scale changes (tests)

  BoxTable() {
    for (int s = 0; s < kShapeCount; ++s) {
      const Shape shape = static_cast<Shape>(s);
      for (int st = 0; st < stateCount(shape); ++st) {
        const std::vector<Box36> base = baseBoxes(shape, st);
        for (int f = 0; f < kFacings; ++f) {
          const Facing facing = static_cast<Facing>(f + 1);
          for (int at = 0; at < kCells; ++at) {
            const auto [cx, cy, cz] = atCell(at);
            auto& out = boxes[s][st][f][at];
            for (const Box36& b : base) {
              const int x0 = b[0], x1 = b[1], y0 = b[2], y1 = b[3], z0 = b[4], z1 = b[5];
              std::array<int, 6> t = {x0, x1, y0, y1, z0, z1};
              if (facing == Facing::W) t = {kTile36 - x1, kTile36 - x0, y0, y1, z0, z1};
              if (facing == Facing::S) t = {z0, z1, y0, y1, x0, x1};
              if (facing == Facing::N) t = {z0, z1, y0, y1, kTile36 - x1, kTile36 - x0};
              const int off[3] = {cx * gridCell36(), cy * gridCell36(), cz * gridCell36()};
              Box36 m{};
              for (int i = 0; i < 6; ++i) m[i] = static_cast<int8_t>(t[i] + off[i / 2]);
              out.push_back(m);
            }
          }
        }
      }
    }
  }
};

const BoxTable& boxTable() {
  static std::unique_ptr<BoxTable> t;
  if (!t || t->grid != kGrid) t = std::make_unique<BoxTable>();
  return *t;
}

// The six spans of thirds a Grid box takes along an axis.
constexpr std::array<std::array<int, 2>, 6> kSpans = {{{0, 3}, {0, 1}, {0, 2}, {1, 2}, {1, 3}, {2, 3}}};
int spanIndex(int lo, int hi) {
  for (size_t i = 0; i < kSpans.size(); ++i) {
    if (kSpans[i][0] == lo && kSpans[i][1] == hi) return static_cast<int>(i);
  }
  return -1;
}
// Math.round(v36 / 12) for v36 >= 0.
int toThirds(int v36) { return (v36 + kWebThird / 2) / kWebThird; }

}  // namespace

size_t BlockHash::operator()(const Block& b) const {
  size_t h = b.count;
  for (int i = 0; i < b.count; ++i) {
    const Part& p = b.parts[i];
    const uint64_t v = (uint64_t{p.material} << 32) | (uint64_t{static_cast<uint8_t>(p.shape)} << 24) |
                       (uint64_t{p.state} << 16) | (uint64_t{static_cast<uint8_t>(p.facing)} << 8) | p.at;
    h = h * 0x9E3779B97F4A7C15ull ^ std::hash<uint64_t>{}(v);
  }
  return h;
}

std::string_view shapeName(Shape s) { return def(s).name; }
std::optional<Shape> parseShape(std::string_view name) {
  if (name == "line") return Shape::Segment;  // its name until 2026-12-08 (zones saved then)
  for (int s = 0; s < kShapeCount; ++s) {
    if (shapeDefs()[s].name == name) return static_cast<Shape>(s);
  }
  return std::nullopt;
}
int stateCount(Shape s) { return static_cast<int>(def(s).states.size()); }
std::string_view stateName(Shape s, int state) {
  const auto& states = def(s).states;
  return state >= 0 && state < static_cast<int>(states.size()) ? states[state] : std::string_view{};
}
int parseState(Shape s, std::string_view name) {
  const auto& states = def(s).states;
  for (size_t i = 0; i < states.size(); ++i) {
    if (states[i] == name) return static_cast<int>(i);
  }
  return -1;
}
std::string_view facingName(Facing f) {
  switch (f) {
    case Facing::N: return "N";
    case Facing::E: return "E";
    case Facing::S: return "S";
    case Facing::W: return "W";
    default: return "";
  }
}
std::optional<Facing> parseFacing(std::string_view name) {
  if (name == "N") return Facing::N;
  if (name == "E") return Facing::E;
  if (name == "S") return Facing::S;
  if (name == "W") return Facing::W;
  return std::nullopt;
}

bool hasFacing(Shape s) { return def(s).turns; }
bool partTurns(const Part& p) {
  const Shape s = partShape(p);
  return hasFacing(s) && !(s == Shape::Segment && partState(p) == kSegmentUpright);
}

Shape partShape(const Part& p) {
  return isGlassMaterial(p.material) && !def(p.shape).glass ? Shape::Full : p.shape;
}
int partState(const Part& p) {
  const Shape s = partShape(p);
  return s == p.shape && p.state < stateCount(s) ? p.state : 0;
}
Facing partFacing(const Part& p) { return p.facing == Facing::None ? Facing::E : p.facing; }
bool isSlope(const Part& p) { return partShape(p) == Shape::Slope; }

std::span<const Box36> partBoxes(const Part& p) {
  const Shape shape = partShape(p);
  Facing facing = partTurns(p) ? partFacing(p) : Facing::E;
  if (def(shape).axis) facing = facing == Facing::W ? Facing::E : facing == Facing::N ? Facing::S : facing;
  const int at = p.at < kGrid * kGrid * kGrid ? p.at : 0;
  return boxTable().boxes[static_cast<int>(shape)][partState(p)][static_cast<int>(facing) - 1][at];
}

bool partFits(const Part& p) {
  if (p.at >= kGrid * kGrid * kGrid) return false;
  for (const Box36& b : partBoxes(p)) {
    for (int8_t c : b) {
      if (c < 0 || c > kTile36) return false;
    }
  }
  return true;
}

std::vector<Box36> blockBoxes(const Block& b) {
  std::vector<Box36> out;
  for (const Part& p : b.view()) {
    const auto boxes = partBoxes(p);
    out.insert(out.end(), boxes.begin(), boxes.end());
  }
  return out;
}

int slopeRiseCells(const Part& p) { return slopeRise(partState(p)); }

int slopeKind(const Part& p) {
  const int rise = slopeRise(partState(p)), y = atCell(p.at)[1];
  for (size_t k = 0; k < kSlopeKinds.size(); ++k) {
    if (kSlopeKinds[k][0] == rise && kSlopeKinds[k][1] == y) return static_cast<int>(k);
  }
  return -1;
}

int shapeCode(const Part& p) {
  if (isSlope(p)) {
    static constexpr int kFacingCode[] = {1, 0, 1, 2, 3};  // None (E), N, E, S, W
    return kSlopeCodeBase + slopeKind(p) * 4 + kFacingCode[static_cast<int>(partFacing(p))];
  }
  const auto boxes = partBoxes(p);
  int code = 0;
  for (int a = 0, m = 1; a < 3; ++a, m *= 6) {
    int lo = kTile36, hi = 0;
    for (const Box36& b : boxes) {
      lo = std::min<int>(lo, b[2 * a]);
      hi = std::max<int>(hi, b[2 * a + 1]);
    }
    code += m * spanIndex(toThirds(lo), toThirds(hi));
  }
  return code;
}

std::array<int, 6> codeBox(int code) {
  if (code >= kSlopeCodeBase) {
    const auto [rise, y] = kSlopeKinds[static_cast<size_t>((code - kSlopeCodeBase) / 4)];
    return {0, 3, y, y + rise, 0, 3};
  }
  const auto& x = kSpans[static_cast<size_t>(code % 6)];
  const auto& y = kSpans[static_cast<size_t>(code / 6 % 6)];
  const auto& z = kSpans[static_cast<size_t>(code / 36)];
  return {x[0], x[1], y[0], y[1], z[0], z[1]};
}

std::array<int, 6> partGridBox(const Part& p) {
  if (isSlope(p)) {
    const int y = atCell(p.at)[1];
    return {0, kGrid, y, std::min(y + slopeRise(partState(p)), kGrid), 0, kGrid};
  }
  const int g = gridCell36();
  std::array<int, 6> out{kGrid, 0, kGrid, 0, kGrid, 0};
  for (const Box36& b : partBoxes(p)) {
    for (int a = 0; a < 3; ++a) {
      out[2 * a] = std::min(out[2 * a], b[2 * a] / g);
      out[2 * a + 1] = std::max(out[2 * a + 1], (b[2 * a + 1] + g - 1) / g);
    }
  }
  return out;
}

GridCells partCells(const Part& p) {
  const auto b = partGridBox(p);
  GridCells cells;
  for (int z = b[4]; z < b[5]; ++z) {
    for (int y = b[2]; y < b[3]; ++y) {
      for (int x = b[0]; x < b[1]; ++x) cells.set(static_cast<size_t>(cellAt(x, y, z)));
    }
  }
  return cells;
}

GridCells partTakenCells(const Part& p) {
  // Every cell a box's inside reaches: exact, since a slope's boxes are its
  // texel steps (a cell over its low side is free).
  const int g = gridCell36();
  GridCells cells;
  for (const Box36& b : partBoxes(p)) {
    int lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
      lo[a] = std::max(0, b[2 * a] / g);
      hi[a] = std::min(kGrid, (b[2 * a + 1] + g - 1) / g);
    }
    for (int z = lo[2]; z < hi[2]; ++z) {
      for (int y = lo[1]; y < hi[1]; ++y) {
        for (int x = lo[0]; x < hi[0]; ++x) cells.set(static_cast<size_t>(cellAt(x, y, z)));
      }
    }
  }
  return cells;
}

GridCells partSolidCells(const Part& p) {
  const int g = gridCell36();
  GridCells cells;
  for (const Box36& b : partBoxes(p)) {
    // The cells whose centres (g/2 + i g, in 36ths) lie inside the box.
    int lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
      lo[a] = std::max(0, (2 * b[2 * a] - g + 2 * g - 1) / (2 * g));       // first centre >= the box's low side
      hi[a] = std::min(kGrid, (2 * b[2 * a + 1] - g + 2 * g - 1) / (2 * g));  // first centre >= its high side
    }
    for (int z = lo[2]; z < hi[2]; ++z) {
      for (int y = lo[1]; y < hi[1]; ++y) {
        for (int x = lo[0]; x < hi[0]; ++x) cells.set(static_cast<size_t>(cellAt(x, y, z)));
      }
    }
  }
  return cells;
}

std::array<int, 2> partSpan(const Part& p) {
  if (isSlope(p)) {
    const int y = atCell(p.at)[1];
    return {y * gridCell36(), (y + slopeRise(partState(p))) * gridCell36()};
  }
  int lo = kTile36, hi = 0;
  for (const Box36& b : partBoxes(p)) {
    lo = std::min<int>(lo, b[2]);
    hi = std::max<int>(hi, b[3]);
  }
  return {lo, hi};
}

std::array<int, 2> blockSpan(const Block& b) {
  int lo = kTile36, hi = 0;
  for (const Part& p : b.view()) {
    const auto [l, h] = partSpan(p);
    lo = std::min(lo, l);
    hi = std::max(hi, h);
  }
  return {lo, hi};
}

namespace {

// WebBXB's cleanPart: the default shape and state left off, a facing only
// on a shape that turns, a pane's facing its axis.
Part canonical(Part p) {
  if (p.state >= stateCount(p.shape)) p.state = 0;
  if (!hasFacing(p.shape) || (p.shape == Shape::Segment && p.state == kSegmentUpright)) {
    p.facing = Facing::None;
  } else if (def(p.shape).axis) {
    if (p.facing == Facing::W) p.facing = Facing::E;
    if (p.facing == Facing::N) p.facing = Facing::S;
  }
  return p;
}

}  // namespace

Part partFromRow(const JsonValue& row) {
  Part p;
  if (!row.isArray()) return p;
  const auto& r = row.asArray();
  auto at = [&](size_t i) -> const JsonValue* { return i < r.size() ? &r[i] : nullptr; };
  if (const JsonValue* m = at(0); m && m->isString()) p.material = materialId(m->asString());
  if (const JsonValue* s = at(1); s && s->isString()) {
    if (auto shape = parseShape(s->asString())) p.shape = *shape;
  }
  if (const JsonValue* f = at(2); f && f->isString()) {
    if (auto facing = parseFacing(f->asString())) p.facing = *facing;
  }
  if (const JsonValue* s = at(3); s && s->isString()) {
    const int state = parseState(p.shape, s->asString());
    if (state > 0) p.state = static_cast<uint8_t>(state);
  }
  if (const JsonValue* a = at(4); a && a->isInteger() && a->asNumber() > 0 && a->asNumber() < kGrid * kGrid * kGrid) {
    p.at = static_cast<uint8_t>(a->asNumber());
  }
  return canonical(p);
}

JsonValue partRow(const Part& p) {
  JsonValue::Array row;
  row.push_back(p.material == kNoMaterial ? JsonValue(nullptr) : JsonValue(materialName(p.material)));
  row.push_back(p.shape == Shape::Full ? JsonValue(nullptr) : JsonValue(shapeName(p.shape)));
  row.push_back(p.facing == Facing::None ? JsonValue(nullptr) : JsonValue(facingName(p.facing)));
  row.push_back(p.state == 0 ? JsonValue(nullptr) : JsonValue(stateName(p.shape, p.state)));
  row.push_back(JsonValue(static_cast<int>(p.at)));
  while (row.size() > 1 && row.back().falsy()) row.pop_back();
  return JsonValue::array(std::move(row));
}

std::optional<Block> blockFromRows(const JsonValue& rows) {
  if (!rows.isArray() || rows.asArray().empty()) return std::nullopt;
  Block b;
  for (const JsonValue& r : rows.asArray()) {
    if (b.count == kMaxParts) break;
    b.parts[b.count++] = partFromRow(r);
  }
  return b;
}

JsonValue blockRows(const Block& b) {
  JsonValue rows = JsonValue::array();
  for (const Part& p : b.view()) rows.push(partRow(p));
  return rows;
}

Block makeBlock(std::span<const Part> parts) {
  Block b;
  for (const Part& p : parts) {
    if (b.count == kMaxParts) break;
    b.parts[b.count++] = canonical(p);
  }
  return b;
}

}  // namespace bxbe
