#include "engine/world/zone.h"

#include <libdeflate.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <unordered_map>

namespace bxbe {
namespace {

constexpr uint8_t kMagic[4] = {0x42, 0x58, 0x5a, 0x00};    // 'BXZ' 0
constexpr uint8_t kMagicV3[4] = {0x42, 0x58, 0x52, 0x00};  // 'BXR' 0, before v4

int floorDiv(int v, int n) { return v >= 0 ? v / n : -((-v + n - 1) / n); }

std::optional<Bounds> boundsFrom(const JsonValue* v) {
  if (!v || !v->isArray() || v->asArray().size() != 4) return std::nullopt;
  Bounds b{};
  for (size_t i = 0; i < 4; ++i) {
    if (!v->asArray()[i].isInteger()) return std::nullopt;
    b[i] = static_cast<int>(v->asArray()[i].asNumber());
  }
  return b;
}

JsonValue boundsJson(const std::optional<Bounds>& b) {
  if (!b) return nullptr;
  return JsonValue::array({(*b)[0], (*b)[1], (*b)[2], (*b)[3]});
}

std::optional<ChunkShape> shapeFrom(const JsonValue* v) {
  if (!v || !v->isObject()) return std::nullopt;
  const JsonValue *size = v->get("size"), *yMin = v->get("yMin"), *height = v->get("height");
  if (!size || !yMin || !height || !size->isInteger() || !yMin->isInteger() || !height->isInteger()) return std::nullopt;
  ChunkShape s{static_cast<int>(size->asNumber()), static_cast<int>(yMin->asNumber()), static_cast<int>(height->asNumber())};
  if (s.size < 1 || s.size > 256 || s.height < 1 || s.height > 1024) return std::nullopt;
  return s;
}

// The header a level writes (zone.js header()): always this version.
JsonValue headerJson(const Level& level) {
  JsonValue h = JsonValue::object();
  h.set("format", kLevelFormat);
  h.set("version", kLevelVersion);
  if (level.scale && *level.scale != kBoxBladeScale) h.set("scale", scaleJson(*level.scale));
  JsonValue zone = JsonValue::object();
  zone.set("name", level.name ? JsonValue(*level.name) : JsonValue(nullptr));
  zone.set("bounds", boundsJson(level.bounds));
  zone.set("seaLevel", level.seaLevel ? JsonValue(*level.seaLevel) : JsonValue(nullptr));
  h.set("zone", zone);
  h.set("spawns", level.spawns);
  h.set("exits", level.exits);
  h.set("models", level.models);
  return h;
}

// A part row from its fields, trailing defaults left off (zone.js partRow).
JsonValue partRowOf(JsonValue material, JsonValue shape, JsonValue facing, JsonValue state, JsonValue at) {
  return trimPartRow(JsonValue::array({std::move(material), std::move(shape), std::move(facing), std::move(state),
                                       std::move(at)}));
}

bool hasChunks(const Level& level) { return level.chunk.has_value() && !level.blocks; }

void put16(std::vector<uint8_t>& out, size_t at, uint16_t v) {
  out[at] = static_cast<uint8_t>(v);
  out[at + 1] = static_cast<uint8_t>(v >> 8);
}
uint16_t get16(std::span<const uint8_t> b, size_t at) {
  return static_cast<uint16_t>(b[at] | (b[at + 1] << 8));
}

}  // namespace

JsonValue trimPartRow(const JsonValue& row) {
  JsonValue::Array in = row.isArray() ? row.asArray() : JsonValue::Array{};
  in.resize(std::max<size_t>(in.size(), 5));
  JsonValue::Array out;
  out.push_back(in[0]);  // materialId ?? null: only null and undefined become null
  for (size_t i = 1; i < 4; ++i) out.push_back(in[i].falsy() ? JsonValue(nullptr) : in[i]);
  out.push_back(in[4].falsy() ? JsonValue(0) : in[4]);
  while (out.size() > 1 && out.back().falsy()) out.pop_back();
  return JsonValue::array(std::move(out));
}

JsonValue legacyParts(const JsonValue& tail) {
  auto item = [&](size_t i) -> JsonValue {
    return tail.isArray() && i < tail.asArray().size() ? tail.asArray()[i] : JsonValue(nullptr);
  };
  const JsonValue m = item(0);
  const JsonValue shapeV = item(1), facingV = item(2), second = item(3);
  const std::string f = facingV.isString() && !facingV.asString().empty() ? facingV.asString() : "E";
  const std::string shape = shapeV.isString() ? shapeV.asString() : "";
  JsonValue out = JsonValue::array();
  auto slab = [&](const JsonValue& mat, int at) { out.push(partRowOf(mat, "slab", nullptr, nullptr, at)); };
  auto pane = [&](const JsonValue& mat, const char* axis, int at) { out.push(partRowOf(mat, "pane", axis, nullptr, at)); };
  auto slope = [&](const char* state, int at) { out.push(partRowOf(m, "slope", f, state, at)); };
  if (shape == "halfBottom") {
    slab(m, 0);
    if (!second.isNull()) {
      slab(second, 3);
      slab(second, 6);
    }
  } else if (shape == "halfTop") {
    slab(m, 6);
    if (!second.isNull()) {
      slab(second, 0);
      slab(second, 3);
    }
  } else if (shape == "halfVertical") {
    // The side the half was on, and the other two thirds.
    struct Side {
      const char* name;
      int at;
      const char* axis;
      int rest[2];
    };
    static constexpr Side kSides[] = {{"E", 2, "E", {0, 1}}, {"W", 0, "E", {1, 2}}, {"S", 18, "S", {0, 9}},
                                      {"N", 0, "S", {9, 18}}};
    const Side* side = &kSides[0];
    for (const Side& s : kSides) {
      if (f == s.name) side = &s;
    }
    pane(m, side->axis, side->at);
    if (!second.isNull()) {
      pane(second, side->axis, side->rest[0]);
      pane(second, side->axis, side->rest[1]);
    }
  } else if (shape == "middleVertical") {
    const bool ns = f == "N" || f == "S";
    pane(m, ns ? "S" : "E", ns ? 9 : 1);
  } else if (shape == "slope") {
    slope("high", 0);
  } else if (shape == "halfSlope") {
    slope("medium", 0);
  } else if (shape == "halfSlopeHigh") {
    slab(m, 0);
    slab(m, 3);
    slope("low", 6);
  } else if (shape == "stairs") {
    out.push(partRowOf(m, "steps", f, nullptr, 0));
  } else {
    out.push(JsonValue::array({m}));
  }
  return out;
}

Level levelFromJson(const JsonValue& doc) {
  const JsonValue* format = doc.get("format");
  if (!format || !format->isString() || format->asString() != kLevelFormat) throw ZoneError("not a BoxBlade level");
  Level level;
  const JsonValue* version = doc.get("version");
  level.version = version && version->isNumber() ? static_cast<int>(version->asNumber()) : 1;
  // Before v4 the zone was under region.
  const JsonValue* zone = doc.get("zone");
  if (!zone || zone->isNull()) zone = doc.get("region");
  if (zone && zone->isObject()) {
    if (const JsonValue* n = zone->get("name"); n && n->isString()) level.name = n->asString();
    level.bounds = boundsFrom(zone->get("bounds"));
    if (const JsonValue* s = zone->get("seaLevel"); s && s->isNumber()) level.seaLevel = s->asNumber();
  }
  if (const JsonValue* s = doc.get("scale")) {
    level.scale = scaleFromJson(s);
    if (!level.scale) throw ZoneError("its world scale can't be read");
  }
  if (const JsonValue* s = doc.get("spawns"); s && s->isObject()) level.spawns = *s;
  if (const JsonValue* e = doc.get("exits"); e && e->isArray()) level.exits = *e;
  if (const JsonValue* m = doc.get("models"); m && m->isArray()) level.models = *m;
  level.chunk = shapeFrom(doc.get("chunk"));
  if (const JsonValue* p = doc.get("palette"); p && p->isArray()) level.palette = p->asArray();
  if (const JsonValue* b = doc.get("blocks"); b && b->isArray()) level.blocks = b->asArray();
  return level;
}

std::vector<JsonValue> levelRows(const Level& level) {
  std::vector<JsonValue> rows;
  if (!level.chunk) return rows;
  const ChunkShape& s = *level.chunk;
  for (const LevelChunk& c : level.chunks) {
    for (size_t i = 0; i < c.cells.size(); ++i) {
      const uint16_t t = c.cells[i];
      if (!t || t >= level.palette.size()) continue;
      const int li = static_cast<int>(i);
      JsonValue row = JsonValue::array({c.cx * s.size + li % s.size, s.yMin + li / (s.size * s.size),
                                        c.cz * s.size + li / s.size % s.size});
      if (level.palette[t].isArray()) {
        for (const JsonValue& v : level.palette[t].asArray()) row.push(v);
      }
      rows.push_back(std::move(row));
    }
  }
  return rows;
}

std::optional<Bounds> chunkBounds(const std::vector<LevelChunk>& chunks, const ChunkShape& shape) {
  std::optional<Bounds> b;
  for (const LevelChunk& c : chunks) {
    for (size_t i = 0; i < c.cells.size(); ++i) {
      if (!c.cells[i]) continue;
      const int li = static_cast<int>(i);
      const int x = c.cx * shape.size + li % shape.size, z = c.cz * shape.size + li / shape.size % shape.size;
      if (!b) {
        b = Bounds{x, x, z, z};
      } else {
        (*b)[0] = std::min((*b)[0], x);
        (*b)[1] = std::max((*b)[1], x);
        (*b)[2] = std::min((*b)[2], z);
        (*b)[3] = std::max((*b)[3], z);
      }
    }
  }
  return b;
}

std::optional<Bounds> unionBounds(const std::optional<Bounds>& a, const std::optional<Bounds>& b) {
  if (!a) return b;
  if (!b) return a;
  return Bounds{std::min((*a)[0], (*b)[0]), std::max((*a)[1], (*b)[1]), std::min((*a)[2], (*b)[2]),
                std::max((*a)[3], (*b)[3])};
}

Level migrateLevel(Level level, const ChunkShape& shape) {
  if (level.version > kLevelVersion) {
    throw ZoneError(std::format("level version {} is newer than this game's {}", level.version, kLevelVersion));
  }
  if (hasChunks(level) && *level.chunk == shape) {
    if (level.version < 3) {
      for (JsonValue& row : level.palette) {
        if (!row.falsy()) row = legacyParts(row);
      }
    }
    level.version = kLevelVersion;
    return level;
  }
  const std::vector<JsonValue> rows = hasChunks(level) ? levelRows(level) : level.blocks.value_or(std::vector<JsonValue>{});
  if (!hasChunks(level) && !level.blocks) throw ZoneError("not a BoxBlade level");

  Level out;
  out.name = level.name;
  out.bounds = level.bounds;
  out.seaLevel = level.seaLevel;
  out.scale = level.scale;
  out.spawns = level.spawns;
  out.exits = level.exits;
  out.models = level.models;
  out.chunk = shape;
  out.palette.push_back(nullptr);
  std::unordered_map<std::string, uint16_t> types;
  std::unordered_map<int64_t, size_t> chunkIndex;
  const size_t cellsPer = static_cast<size_t>(shape.cells());
  for (const JsonValue& r : rows) {
    if (!r.isArray() || r.asArray().size() < 3) throw ZoneError("a block row isn't [x, y, z, ...]");
    const auto& a = r.asArray();
    if (!a[0].isInteger() || !a[1].isInteger() || !a[2].isInteger()) throw ZoneError("a block row isn't [x, y, z, ...]");
    const int x = static_cast<int>(a[0].asNumber()), y = static_cast<int>(a[1].asNumber()),
              z = static_cast<int>(a[2].asNumber());
    if (y < shape.yMin || y > shape.yMax()) {
      throw ZoneError(std::format("block at y {} is outside {}..{}", y, shape.yMin, shape.yMax()));
    }
    const JsonValue tail = JsonValue::array(JsonValue::Array(a.begin() + 3, a.end()));
    JsonValue row;
    if (level.version >= 3) {
      row = JsonValue::array();
      for (const JsonValue& p : tail.asArray()) row.push(trimPartRow(p));
    } else {
      row = legacyParts(tail);
    }
    const std::string sig = writeJson(row);
    auto t = types.find(sig);
    if (t == types.end()) {
      if (out.palette.size() > 65535) throw ZoneError("more than 65535 kinds of block");
      t = types.emplace(sig, static_cast<uint16_t>(out.palette.size())).first;
      out.palette.push_back(std::move(row));
    }
    const int cx = floorDiv(x, shape.size), cz = floorDiv(z, shape.size);
    const int64_t key = (int64_t{cx} << 32) ^ static_cast<uint32_t>(cz);
    auto c = chunkIndex.find(key);
    if (c == chunkIndex.end()) {
      c = chunkIndex.emplace(key, out.chunks.size()).first;
      out.chunks.push_back({cx, cz, std::vector<uint16_t>(cellsPer, 0)});
    }
    const int i = (x - cx * shape.size) + shape.size * ((z - cz * shape.size) + shape.size * (y - shape.yMin));
    out.chunks[c->second].cells[static_cast<size_t>(i)] = t->second;
  }
  out.bounds = unionBounds(out.bounds, chunkBounds(out.chunks, shape));
  return out;
}

std::vector<uint8_t> packZone(const Level& level) {
  if (!level.chunk) throw ZoneError("a level needs its chunk shape to be packed");
  const ChunkShape& s = *level.chunk;
  const size_t cellsPer = static_cast<size_t>(s.cells());
  JsonValue head = headerJson(level);
  JsonValue chunk = JsonValue::object();
  chunk.set("size", s.size);
  chunk.set("yMin", s.yMin);
  chunk.set("height", s.height);
  head.set("chunk", chunk);
  head.set("palette", JsonValue::array(level.palette));
  const std::string text = writeJson(head);

  std::vector<uint8_t> out(8 + text.size());
  std::memcpy(out.data(), kMagic, 4);
  const auto n = static_cast<uint32_t>(text.size());
  for (int i = 0; i < 4; ++i) out[4 + i] = static_cast<uint8_t>(n >> (8 * i));
  std::memcpy(out.data() + 8, text.data(), text.size());
  std::vector<uint16_t> runs;
  for (const LevelChunk& c : level.chunks) {
    if (c.cells.size() != cellsPer) throw ZoneError("chunk cells do not match the chunk shape");
    if (c.cx < INT16_MIN || c.cx > INT16_MAX || c.cz < INT16_MIN || c.cz > INT16_MAX) {
      throw ZoneError("a chunk is too far out for the format");
    }
    runs.clear();
    for (size_t i = 0; i < cellsPer;) {
      const uint16_t t = c.cells[i];
      size_t j = i + 1;
      while (j < cellsPer && c.cells[j] == t && j - i < 65535) ++j;
      runs.push_back(static_cast<uint16_t>(j - i));
      runs.push_back(t);
      i = j;
    }
    if (runs.size() == 2 && runs[1] == 0) continue;  // all empty
    if (runs.size() / 2 > 65535) throw ZoneError("a chunk has too many runs for the format");
    const size_t at = out.size();
    out.resize(at + 6 + runs.size() * 2);
    put16(out, at, static_cast<uint16_t>(static_cast<int16_t>(c.cx)));
    put16(out, at + 2, static_cast<uint16_t>(static_cast<int16_t>(c.cz)));
    put16(out, at + 4, static_cast<uint16_t>(runs.size() / 2));
    for (size_t k = 0; k < runs.size(); ++k) put16(out, at + 6 + 2 * k, runs[k]);
  }
  return out;
}

Level unpackZone(std::span<const uint8_t> bytes) {
  if (bytes.size() < 8 || (std::memcmp(bytes.data(), kMagic, 4) != 0 && std::memcmp(bytes.data(), kMagicV3, 4) != 0)) {
    throw ZoneError("not a BoxBlade zone");
  }
  const uint32_t headLength = bytes[4] | (bytes[5] << 8) | (bytes[6] << 16) | (static_cast<uint32_t>(bytes[7]) << 24);
  if (headLength > bytes.size() - 8) throw ZoneError("zone header is cut short");
  const auto head = parseJson(std::string_view(reinterpret_cast<const char*>(bytes.data() + 8), headLength));
  if (!head) throw ZoneError("zone header isn't JSON");
  const JsonValue* format = head->get("format");
  if (!format || !format->isString() || format->asString() != kLevelFormat) throw ZoneError("not a BoxBlade zone");
  Level level = levelFromJson(*head);
  level.blocks.reset();
  if (!level.chunk) throw ZoneError("zone header has no chunk shape");
  const size_t cellsPer = static_cast<size_t>(level.chunk->cells());
  size_t p = 8 + headLength;
  while (p < bytes.size()) {
    if (p + 6 > bytes.size()) throw ZoneError("zone chunk is corrupt");
    LevelChunk c;
    c.cx = static_cast<int16_t>(get16(bytes, p));
    c.cz = static_cast<int16_t>(get16(bytes, p + 2));
    const uint16_t runs = get16(bytes, p + 4);
    p += 6;
    if (p + size_t{runs} * 4 > bytes.size()) throw ZoneError("zone chunk is corrupt");
    c.cells.assign(cellsPer, 0);
    size_t i = 0;
    for (uint16_t r = 0; r < runs; ++r, p += 4) {
      const uint16_t length = get16(bytes, p), t = get16(bytes, p + 2);
      if (i + length > cellsPer || t >= level.palette.size()) throw ZoneError("zone chunk is corrupt");
      if (t) std::fill_n(c.cells.begin() + static_cast<ptrdiff_t>(i), length, t);
      i += length;
    }
    if (i != cellsPer) throw ZoneError("zone chunk is corrupt");
    level.chunks.push_back(std::move(c));
  }
  return level;
}

// Level 6: several times faster than 9 for nearly the same size (a save hitched).
std::vector<uint8_t> gzipBytes(std::span<const uint8_t> raw) {
  std::unique_ptr<libdeflate_compressor, decltype(&libdeflate_free_compressor)> c(libdeflate_alloc_compressor(6),
                                                                                  libdeflate_free_compressor);
  if (!c) throw std::bad_alloc();
  std::vector<uint8_t> out(libdeflate_gzip_compress_bound(c.get(), raw.size()));
  const size_t n = libdeflate_gzip_compress(c.get(), raw.data(), raw.size(), out.data(), out.size());
  out.resize(n);
  return out;
}

std::vector<uint8_t> gunzipBytes(std::span<const uint8_t> gz) {
  if (gz.size() < 18) throw ZoneError("gzip data is cut short");
  // gzip ends with the inflated size (mod 2^32).
  const size_t n = gz[gz.size() - 4] | (gz[gz.size() - 3] << 8) | (gz[gz.size() - 2] << 16) |
                   (static_cast<size_t>(gz[gz.size() - 1]) << 24);
  if (n > (size_t{1} << 30)) throw ZoneError("gzip data says it's over a gigabyte");
  std::unique_ptr<libdeflate_decompressor, decltype(&libdeflate_free_decompressor)> d(libdeflate_alloc_decompressor(),
                                                                                      libdeflate_free_decompressor);
  if (!d) throw std::bad_alloc();
  std::vector<uint8_t> out(n);
  size_t actual = 0;
  if (libdeflate_gzip_decompress(d.get(), gz.data(), gz.size(), out.data(), out.size(), &actual) != LIBDEFLATE_SUCCESS ||
      actual != n) {
    throw ZoneError("gzip data is corrupt");
  }
  return out;
}

std::vector<uint8_t> encodeZone(const Level& level) { return gzipBytes(packZone(level)); }

Level decodeZone(std::span<const uint8_t> bytes) {
  if (bytes.size() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b) {
    const std::vector<uint8_t> raw = gunzipBytes(bytes);
    return unpackZone(raw);
  }
  return unpackZone(bytes);
}

}  // namespace bxbe
