#pragma once

// --- Blocks: parts on the Grid (WebBXB core/world.js, "Block shapes") ---
//
// A tile, one block's cell (1.5 m), is 3 x 3 x 3 Grid cells of 0.5 m. Its
// block is one to three PARTS, each a shape in one of its states, turned to a
// facing and set at a Grid cell of the tile (at = x + 3y + 9z): three slabs
// of three materials stack into a full tile. Only the parts are stored; which
// Grid cells a tile fills is worked out from them.
//
//   full   the tile.
//   slab   one Grid layer; at sets its height. Three stack to a full tile.
//   pane   one Grid column, the tile's height; at sets side or centre. It
//          turns by axis only: E and W are the same pane, N and S too.
//   slope  low, medium or high: rising 1, 2 or 3 Grid cells across the tile.
//          Seen as a plane, baked as a staircase of 12 steps a texel deep
//          inscribed under it, so the plane never shadows itself.
//   steps  three: three treads a Grid cell each. two: the lower two, the
//          first third open. flipped: three, upside down.
//   cube   one Grid cell; at sets which. A tile holds up to kMaxParts.
//   segment  a row of Grid cells across the tile, one cell thick: flat, along
//          x (E, W) or z (N, S), turned by axis only as a pane is; or
//          upright, the tile's height (no facing). at sets the row.
//
// facing (N, E, S, W) is uphill, for steps too. Glass takes only the one-box
// shapes (full, slab, pane, cube, segment): a glass slope or steps is whole.
//
// Every box is axis-aligned on the tile's 36ths - the Grid's thirds and a low
// slope's twelve steps both land on them - so boxes here are whole numbers,
// and a turned or moved face lands exactly on another's.
#include <array>
#include <bitset>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "engine/json.h"
#include "engine/world/materials.h"
#include "engine/world/scale.h"

namespace bxbe {

inline constexpr int kTile36 = 36;   // a tile in 36ths
inline constexpr int kMaxParts = 27;  // parts in a tile: a Grid of 3's cells as cubes
inline constexpr int kMaxGridCells = 6 * 6 * 6;  // a tile's Grid cells at the finest Grid (world/scale.h)
// A Grid cell of the tile, in 36ths.
inline int gridCell36() { return kTile36 / kGrid; }

enum class Shape : uint8_t { Full, Slab, Pane, Slope, Steps, Cube, Segment };
inline constexpr int kShapeCount = 7;
inline constexpr int kSegmentUpright = 1;  // the segment's upright state
// None is a facing left out of the file; it acts as E.
enum class Facing : uint8_t { None, N, E, S, W };

struct Part {
  MaterialId material = kNoMaterial;
  Shape shape = Shape::Full;
  uint8_t state = 0;  // an index into the shape's states; 0 the default
  Facing facing = Facing::None;
  uint8_t at = 0;     // its Grid cell, x + Gy + G²z (G = kGrid)
  bool operator==(const Part&) const = default;
};

// A block type: its parts, the first one its main material.
struct Block {
  std::array<Part, kMaxParts> parts{};
  uint8_t count = 0;

  Block() = default;
  explicit Block(const Part& p) : count(1) { parts[0] = p; }
  std::span<const Part> view() const { return {parts.data(), count}; }
  const Part& first() const { return parts[0]; }
  bool operator==(const Block& o) const {
    if (count != o.count) return false;
    for (int i = 0; i < count; ++i) {
      if (!(parts[i] == o.parts[i])) return false;
    }
    return true;
  }
};

struct BlockHash {
  size_t operator()(const Block& b) const;
};

// A box in 36ths of the tile: x0, x1, y0, y1, z0, z1.
using Box36 = std::array<int8_t, 6>;

// --- Names, as files spell them ---
std::string_view shapeName(Shape s);
std::optional<Shape> parseShape(std::string_view name);
int stateCount(Shape s);
std::string_view stateName(Shape s, int state);
int parseState(Shape s, std::string_view name);  // -1 if it has no such state
std::string_view facingName(Facing f);           // "" for None
std::optional<Facing> parseFacing(std::string_view name);

// A Grid cell of the tile as x, y, z (0..2 each), and back.
inline std::array<int, 3> atCell(int at) { return {at % kGrid, (at / kGrid) % kGrid, at / (kGrid * kGrid)}; }
inline int cellAt(int x, int y, int z) { return x + kGrid * y + kGrid * kGrid * z; }

// A shape that turns with its facing: panes, slopes, steps, segments.
bool hasFacing(Shape s);
// Whether this part turns: its shape does, and it isn't an upright segment.
bool partTurns(const Part& p);
// A part's shape, state and facing made valid: glass takes only the one-box
// shapes, a state the shape lacks is its default, no facing is E.
Shape partShape(const Part& p);
int partState(const Part& p);
Facing partFacing(const Part& p);
bool isSlope(const Part& p);

// A part's boxes, turned and moved to its Grid cell: W mirrors x, S swaps x
// and z, N swaps and mirrors - a pane only swaps.
std::span<const Box36> partBoxes(const Part& p);
// Whether the part stays inside its tile.
bool partFits(const Part& p);
std::vector<Box36> blockBoxes(const Block& b);

// The slopes there are, by rise and starting height in Grid cells; a slope's
// kind is its index (-1 for none of them).
inline constexpr std::array<std::array<int, 2>, 6> kSlopeKinds = {{{3, 0}, {1, 0}, {1, 1}, {1, 2}, {2, 0}, {2, 1}}};
int slopeKind(const Part& p);
// A slope's rise in Grid cells (low 1, medium 2, high 3, at most the Grid's count).
int slopeRiseCells(const Part& p);

// --- What the rays see of a cell ---
//
// WebBXB's byte (its golden tests; a Grid of 3 only): a part: a box on the Grid, its span on each axis one of six
// (lo, hi) pairs of thirds, x + 6y + 36z (0 the whole tile); or a slope,
// kSlopeCodeBase + kind * 4 + facing (N 0, E 1, S 2, W 3). The rays take
// every part as its box: steps and slopes whole over their span.
inline constexpr int kSlopeCodeBase = 216;
int shapeCode(const Part& p);
// The box the rays take for a code, in thirds: x0, x1, y0, y1, z0, z1.
std::array<int, 6> codeBox(int code);
// The box of Grid cells a part covers, any Grid: x0, x1, y0, y1, z0, z1;
// steps and slopes whole over their span.
std::array<int, 6> partGridBox(const Part& p);
// The Grid cells a part takes, as bits cellAt(x, y, z): those its box covers.
using GridCells = std::bitset<kMaxGridCells>;
GridCells partCells(const Part& p);
// The Grid cells a part's volume reaches into (its boxes', a slope's texel
// steps, so a cell over its low side is free). Two parts whose taken cells don't meet don't clip:
// what packing tiles checks (world/edit.h withPart).
GridCells partTakenCells(const Part& p);
// The Grid cells a part fills: those whose centre is inside one of its
// boxes (steps by the step, a slope under its plane). What the voxel AO reads.
GridCells partSolidCells(const Part& p);

// The vertical span a part or block fills, in 36ths from the cell's floor:
// its boxes' bounds, or for a slope its plane's top.
std::array<int, 2> partSpan(const Part& p);
std::array<int, 2> blockSpan(const Block& b);

// --- Rows: a part or block as files hold it ---
//
// A part's row is [materialId, shape?, facing?, state?, at?], trailing
// defaults left off; a block's is its parts' rows. Read back, a row is made
// canonical as WebBXB's newBlock makes it: the default shape and state left
// out, a facing only on a shape that turns, a pane's facing its axis.
Part partFromRow(const JsonValue& row);
JsonValue partRow(const Part& p);
// nullopt when rows isn't a list of at least one part.
std::optional<Block> blockFromRows(const JsonValue& rows);
JsonValue blockRows(const Block& b);
// The block of up to kMaxParts parts, each made canonical.
Block makeBlock(std::span<const Part> parts);

}  // namespace bxbe
