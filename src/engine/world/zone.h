#pragma once

// --- Zones on disk: level format v4 (WebBXB core/zone.js) ---
//
// A zone is what the player loads, behind a loading screen. On disk it's one
// .bxz file:
//
//   gzip of:
//     'BXZ' 0          magic ('BXR' 0 before v4, still read)
//     u32              header length in bytes
//     header           UTF-8 JSON (below)
//     per chunk:       i16 cx, i16 cz, u16 runs, then runs x (u16 length, u16 type)
//
// all little-endian. The header holds everything but the blocks:
//   { format: 'boxblade-level', version: 4,
//     scale:   { block, grid, art } the world scale it was made at (world/scale.h),
//              left out when it's BoxBlade's (WebBXB's levels stay byte for byte),
//     zone:    { name, bounds: [x0, x1, z0, z1] inclusive, seaLevel } ('region' before v4),
//     spawns:  { name: [x, y, z] },
//     exits:   [{ cells: [x0, y0, z0, x1, y1, z1], target, spawn }] (exits.h),
//     models:  [name, x, y, z, yaw] standing on a block, [name, x, y, z, 0, wall]
//              hung on a wall, and the Grid cell last when not the tile's
//              centre ([name, x, y, z, yaw, null, n] or [..., 0, wall, n]),
//     chunk:   { size, yMin, height },
//     palette: [null, [part, ...], ...] }
// A palette row is a tile's parts (block.h rows). v1 and v2 rows were one
// block, [materialId, shape?, facing?, second?], in halves: legacyParts turns
// them into parts. A chunk's cells run in the chunk store's order (x, then z,
// then y), so whole layers of ground are a run each. Type 0 is empty.
//
// In memory a Level is that header plus chunks of palette indices, as the
// file has them: packZone(unpackZone(bytes)) is the same bytes, and so is
// loading a zone into the world and saving it (world.h), as long as WebBXB
// saved it last. v1's JSON levels, a row per block, still load (levelFromJson).
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/json.h"
#include "engine/world/chunks.h"
#include "engine/world/scale.h"

namespace bxbe {

inline constexpr std::string_view kLevelFormat = "boxblade-level";
inline constexpr int kLevelVersion = 4;

// A zone file that can't be read: its message says why.
struct ZoneError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

using Bounds = std::array<int, 4>;  // x0, x1, z0, z1, inclusive

struct LevelChunk {
  int cx = 0, cz = 0;
  std::vector<uint16_t> cells;
};

struct Level {
  int version = kLevelVersion;
  std::optional<std::string> name;
  std::optional<Bounds> bounds;
  std::optional<double> seaLevel;
  std::optional<WorldScale> scale;  // what it was made at; none for BoxBlade's
  JsonValue spawns = JsonValue::object();  // as the file has them
  JsonValue exits = JsonValue::array();
  JsonValue models = JsonValue::array();
  // v2 on: the chunks, and the palette their cells index ([0] null).
  std::optional<ChunkShape> chunk;
  std::vector<JsonValue> palette;
  std::vector<LevelChunk> chunks;
  // v1, and the readable form: a row per block, [x, y, z, ...tail].
  std::optional<std::vector<JsonValue>> blocks;
};

// A level read from JSON: v1, or the readable form (blocks rows), or a header.
Level levelFromJson(const JsonValue& doc);

// Any level as v4, chunked to `shape`: v1 rows, the readable form, another
// chunk shape, or v2/v3 palettes (halves made parts). Throws ZoneError for a
// newer version, or a block outside the shape's y.
Level migrateLevel(Level level, const ChunkShape& shape);

// The readable form's block rows, [x, y, z, part, ...], chunk by chunk.
std::vector<JsonValue> levelRows(const Level& level);

// A v1/v2 block tail, [materialId, shape?, facing?, second?], as part rows:
// halves become a slab or a pane a Grid cell thick at the side the half was
// on; a dual block's second material fills the other two thirds.
JsonValue legacyParts(const JsonValue& tail);
// A part row with trailing defaults left off, as WebBXB's partRow writes one.
JsonValue trimPartRow(const JsonValue& row);

// Bounds of the cells the chunks hold, or nullopt if none; the union of two.
std::optional<Bounds> chunkBounds(const std::vector<LevelChunk>& chunks, const ChunkShape& shape);
std::optional<Bounds> unionBounds(const std::optional<Bounds>& a, const std::optional<Bounds>& b);

// The file inside the gzip, and back. A level must be v4 with chunks to pack.
std::vector<uint8_t> packZone(const Level& level);
Level unpackZone(std::span<const uint8_t> bytes);

// A .bxz's bytes (gzip), and back. Bytes that aren't gzip are read as unpacked.
std::vector<uint8_t> encodeZone(const Level& level);
Level decodeZone(std::span<const uint8_t> bytes);

// gzip through libdeflate.
std::vector<uint8_t> gzipBytes(std::span<const uint8_t> raw);
std::vector<uint8_t> gunzipBytes(std::span<const uint8_t> gz);  // throws ZoneError

}  // namespace bxbe
