#pragma once

// --- Box light: Tier C's sun and sky, one answer per light cell (WebBXB core/boxlight.js) ---
//
// Tier C has no field to march, so its light is worked out on a grid of
// LIGHT CELLS: kLightCells to a block along each axis (6, a quarter metre;
// WebBXB used the BoxGrid's 3). Every cell of air beside a solid or glass
// one - a SURFACE cell - gets one sun light and one sky openness, and a face
// reads the cells in front of it. A shadow's edge falls on a cell boundary;
// the read is filtered, so it blends over the cell.
//
// Visibility is a straight walk through the cells (Amanatides & Woo) from the
// cell's centre: toward the sun, and along the 13 sky directions for the
// sky. It starts in air, the cell in front of the face, so a face never
// shadows itself.
//
// Here, on the CPU: the region, the per-block masks, the surface cells and
// which blocks hold any (each gets a brick of the light texture), which the
// GPU's walks (shaders/boxlight.slang) read, and the walks themselves as
// their reference. At 3 cells a block every one of them matches WebBXB's
// (the golden data, white glass).
//
// Glass tints what crosses it: each pane entered (a glass cell walked into
// from outside glass) multiplies in its cell's tint, the mean of its share of
// the glass's side texture, each texel letting through its linear colour
// wherever it has any alpha (stained glass colours all the light through it,
// however see-through it's painted) and white where it has none (a hole), so
// stained glass throws its panes' colours (WebBXB took the colour whole, alpha
// ignored). Without art, glass is white.
//
// Placed models shade what's past their cubes, cell by cell: a cell a cube
// reaches into (a MODEL cell) lets through, along each axis, the share of its
// face the cubes leave open seen down that axis (a chair's seat, two texels
// of a cell's four thick, blocks the sun from overhead whole and half of it
// from the side). A walk entering one multiplies in its share along the
// walk's direction (the axes' shares weighted by the direction's parts). A
// cell a cube fills whole is solid. Planes and the lightSource cubes cast
// nothing.
//
// Lights (world/lights.h) are walked to as the sun is: from each surface cell
// to every light in reach, straight at it, stopping at it. What gets through
// is the light's colour at its drawn level (Light::drawnAt), and
// where several reach a cell the brightest wins, channel by channel (D&D
// doesn't add lights up).
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "engine/vec.h"
#include "engine/world/lights.h"
#include "engine/world/model.h"

namespace bxbe {

class World;
struct TerrainArt;

// Light cells along a block.
inline constexpr int kLightCells = 6;
// The lit region's x and z, in blocks: past it a face reads the sun and sky
// unshadowed. A wider world gets a window this wide round the player (the
// view's focus), which moves when the player comes within kBoxLightEdge of a
// side the world goes on past: built again off the main thread, the light of
// the cells both windows hold carried across, the rest walked over frames.
inline constexpr int kBoxLightMaxBlocks = 96;
inline constexpr int kBoxLightEdge = 32;
inline constexpr int kSkyRays = 13;
inline constexpr double kSkyReachMetres = 32;  // WebBXB's 64 boxes
inline constexpr uint32_t kNoBrick = 0xFFFFFFFF;

// Straight up, six at 60 degrees up, six at 30 between them.
Vec3 skyDir(int k);

// Blocks lo .. lo + size - 1: the world's own across with a block of margin,
// up and down the levels it uses with a block of air under and over. n light
// cells a block; box0 is the global index of local cell 0, dims the region in
// cells. Global cell g is centred on (g + offset()) x cellMetres(): block b
// holds cells n b - n/2 .. n b - n/2 + n - 1 (at 3, the BoxGrid's boxes).
struct BoxRegion {
  int n = kLightCells;
  std::array<int, 3> lo{}, size{1, 1, 1}, box0{}, dims{};
  bool clipped = false;
  // The whole world's blocks with the margin (x and z; y as lo, size): what a
  // window cut from it can move over.
  std::array<int, 3> spanLo{}, spanHi{};
  int blocks() const { return size[0] * size[1] * size[2]; }
  int cells() const { return dims[0] * dims[1] * dims[2]; }
  int words() const { return (n * n * n + 31) / 32; }  // u32s of a block's mask
  double cellMetres() const;
  double offset() const { return n % 2 ? 0.0 : 0.5; }
  int block(int x, int y, int z) const { return (z * size[1] + y) * size[0] + x; }
};
// centre: the window's middle block (x, z) when the world is wider than
// kBoxLightMaxBlocks; else the world's middle.
BoxRegion boxLightRegion(const World& world, int n = kLightCells, const std::array<int, 2>* centre = nullptr);
// The same world's region with its window centred on another block (kept inside the span).
BoxRegion boxRegionAt(const BoxRegion& region, const std::array<int, 2>& centre);
// Where the window goes when the focus (block x, z) is within kBoxLightEdge
// of a side the world goes on past: centred on it. nullopt: it stays.
std::optional<std::array<int, 2>> boxRegionMove(const BoxRegion& region, double focusX, double focusZ);

// The bit of cell (i, j, k), each 0..n-1, in its block's mask.
inline int cellBit(int n, int i, int j, int k) { return i + n * (j + n * k); }

// Every block's solid and glass cells (words() u32 each, blocks x fastest,
// then y, then z), and the open cells that are surface cells whatever is
// beside them: a slope's (packed local cells). A block with glass has n^3
// entries in tints from glassAt[block] (0: none): a glass cell's tint, linear
// rgb a byte each, with kGlassFlag set; 0 for any other cell. tints[0] is
// unused. A model cell is in the glass mask too, its entry (packModelCell)
// what it lets through along x, y and z and the box its cubes take in it,
// with kModelFlag set.
inline constexpr uint32_t kGlassFlag = 1u << 24;
inline constexpr uint32_t kModelFlag = 1u << 25;
struct BoxMasks {
  std::vector<uint32_t> solid, glass;
  std::vector<uint32_t> touch;
  std::vector<uint32_t> glassAt, tints;
  bool glassCells = false;
  bool hasGlass() const { return glassCells; }          // the sun can come through coloured
  bool hasTints() const { return tints.size() > 1; }   // walks read tints (glass or model cells)
};
// art: the glass's colours; without it, glass is white.
BoxMasks buildBoxMasks(const BoxRegion& region, const World& world, const TerrainArt* art = nullptr);
// One glass cell's tint from its material's side texture (24 x 24 sRGB,
// rows top-down): column i (k for glass crossed along x), row j from the bottom.
Vec3 glassCellTint(const uint8_t* rgba, int n, int i, int j, int k, bool alongX);
// A texel's tint through a block of it: its alpha is how strong its colour
// is (white at none, its linear colour at kSolidAlpha); a solid texel
// (kSolidAlpha and up, render/textures.h: a stained window's frame) lets none through.
Vec3 glassTexelTint(const uint8_t* texel);
// Local glass cell (x, y, z)'s tint.
Vec3 boxTint(const BoxRegion& region, const BoxMasks& masks, int x, int y, int z);

// Local cell (x, y, z): 0 air, 1 solid, 2 glass, 3 a model cell. Off the region is air.
int boxKind(const BoxRegion& region, const BoxMasks& masks, int x, int y, int z);
// What model cell (x, y, z) lets through along dir (unit).
// A model cell's entry: what it lets through along x, y, z (6 bits each, of
// 63, bits 0-17), and the box its cubes take in it in quarters of the cell,
// the low corner 0-3 (bits 18-23) and the high one less one (bits 26-31).
uint32_t packModelCell(const Vec3& pass, const std::array<int, 3>& lo, const std::array<int, 3>& hi);
// What a ray along dir lets through model cell (x, y, z): its pass along dir,
// or all of it (1) when the ray's way through the cell, from `in` to `out`
// (0..1 across the cell), misses the box its cubes take. No way given: the pass.
double boxModelPass(const BoxRegion& region, const BoxMasks& masks, int x, int y, int z, const Vec3& dir,
                    const Vec3* in = nullptr, const Vec3* out = nullptr);
// The model cells of these cubes (world texels) put into the masks.
// only: if given, only cells in the blocks it accepts (local block coordinates) are written.
void addModelCells(const BoxRegion& region, BoxMasks& masks, const std::vector<ModelBox>& models,
                   const std::function<bool(int, int, int)>& only = {});

inline uint32_t packCell(int x, int y, int z) {
  return static_cast<uint32_t>(x) | (static_cast<uint32_t>(y) << 10) | (static_cast<uint32_t>(z) << 20);
}
inline std::array<int, 3> unpackCell(uint32_t v) {
  return {static_cast<int>(v & 1023), static_cast<int>((v >> 10) & 1023), static_cast<int>(v >> 20)};
}

// The surface cells, packed and ascending, and top: one over the highest
// solid or glass cell's y (local); a sun walk above it has nothing to cross.
struct BoxCells {
  std::vector<uint32_t> cells;
  int top = 0;
};
BoxCells buildBoxCells(const BoxRegion& region, const BoxMasks& masks);

// Each block's brick of the light texture, kNoBrick for one with no surface
// cell (nothing reads it: the cell in front of a face is always a surface
// cell), numbered in block order.
struct BoxBricks {
  std::vector<uint32_t> of;
  uint32_t count = 0;
};
BoxBricks buildBoxBricks(const BoxRegion& region, const BoxCells& cells);

// The walk from local cell c's centre along dir (unit): the light that gets
// through, rgb - 0 at anything solid, each pane of glass entered multiplying
// in its tint (starting in glass, its own), each model cell entered what it
// lets through (not the one it starts in). It ends maxT cells along, at
// y = top, or at the region's edge. WebBXB's walk, and the reference for the
// one below.
Vec3 boxRay(const BoxRegion& region, const BoxMasks& masks, const std::array<int, 3>& c, const Vec3& dir,
              double maxT, int top);

// One bit a block (blocks in order, 32 to a u32): set where it has a solid
// or glass cell. A walk crosses a block without one in a single step.
std::vector<uint32_t> blockSolidBits(const BoxRegion& region, const BoxMasks& masks);
// boxRay, skipping blocks with neither solid nor glass cells: in one, it jumps to where the
// ray leaves it (the first cell past it, the other axes' cells where the ray
// is then); elsewhere it steps cell by cell as boxRay does. It meets the same
// cells in every block that has a solid one, so it gives the same answer (up
// to rounding on a ray through an exact corner). The GPU's walk is this,
// line for line.
Vec3 boxRaySkipping(const BoxRegion& region, const BoxMasks& masks, const std::vector<uint32_t>& solidBlocks,
                      const std::array<int, 3>& c, const Vec3& dir, double maxT, int top);
// The sun on cell c, rgb: 0 in shadow (or the sun under the horizon), the
// glass's colour through glass, 1 lit.
Vec3 boxSun(const BoxRegion& region, const BoxMasks& masks, int top, const std::array<int, 3>& c, const Vec3& sunDir);
// The sky over cell c, 0..1: the share of the sky's walks that get out
// (through glass, its tint's mean).
double boxSky(const BoxRegion& region, const BoxMasks& masks, int top, const std::array<int, 3>& c);

// The lights on cell c: rgb the brightest that reach it, each its colour at
// its drawn level through any glass; level the highest drawn level.
struct BoxLamp {
  Vec3 rgb;
  double level = 0;
};
BoxLamp boxLamp(const BoxRegion& region, const BoxMasks& masks, int top, const std::array<int, 3>& c,
                const std::vector<Light>& lights);

// One world's box light, as the GPU is handed it.
struct BoxLightBuild {
  BoxRegion region;
  BoxMasks masks;
  BoxCells cells;
  BoxBricks bricks;
  double ms = 0;  // how long it took
};
// models: the placed models' cubes (world texels): their model cells, and the
// cells round them walked too, so their faces have light.
BoxLightBuild buildBoxLight(const World& world, int n = kLightCells, const TerrainArt* art = nullptr,
                            const std::vector<ModelBox>* models = nullptr);
// The same, of a region already chosen (a moved window): the world need only
// hold the blocks in it and a block round.
BoxLightBuild buildBoxLight(const World& world, const BoxRegion& region, const TerrainArt* art = nullptr,
                            const std::vector<ModelBox>* models = nullptr);

// What carries from one build's light to the next's (a moved window): the
// surface cells both hold, as runs of consecutive indices (from, to, count),
// and the bricks of the blocks both hold (from, to). Same n.
struct BoxCarry {
  std::vector<std::array<uint32_t, 3>> runs;
  std::vector<std::array<uint32_t, 2>> bricks;
  uint32_t cells = 0;  // carried
};
BoxCarry boxCarry(const BoxRegion& from, const BoxCells& fromCells, const BoxBricks& fromBricks, const BoxRegion& to,
                  const BoxCells& toCells, const BoxBricks& toBricks);

// Where each local z's surface cells start in the list (dims[2] + 1 of them):
// the cells of z0..z1 are zStarts[z0] .. zStarts[z1 + 1].
std::vector<uint32_t> boxZStarts(const BoxRegion& region, const BoxCells& cells);

// The cells (local, inclusive) a sprite's shadow card can shade: its card
// (upright at the feet, facing the sun, as boxlight.slang cardShades has it,
// the frame `framePixels` square at kSpritePixelsPerMetre, the feet on pixel
// row feetRow) swept away from the sun down to the region's floor, a cell
// more all round (cardMain looks at the neighbours), cut to the region.
// false: it shades nothing (no sun, the sun overhead, off the region).
bool cardShadowBox(const BoxRegion& region, const Vec3& feet, double feetRow, double framePixels, const Vec3& sunDir,
                   std::array<int, 3>& lo, std::array<int, 3>& hi);
// The same for a posed rig: the sphere round its boxes (rigs.h appendRigBoxes,
// metres), whose shadow the sun overhead throws too. false: no sun, or off the region.
bool rigShadowBox(const BoxRegion& region, const Vec3& centre, double radius, const Vec3& sunDir, std::array<int, 3>& lo,
                  std::array<int, 3>& hi);

// The cells a light reaches. false: off the region.
bool lampReachBox(const BoxRegion& region, const Vec3& light, double reach, std::array<int, 3>& lo, std::array<int, 3>& hi);
// The cells a caster (the sphere round it, metres) can shade from a light:
// the light's cone past the sphere, to its reach; all its reach with the
// light in the sphere (a torch in the hand). false: out of its reach, or off the region.
bool lampShadowBox(const BoxRegion& region, const Vec3& centre, double radius, const Vec3& light, double reach,
                   std::array<int, 3>& lo, std::array<int, 3>& hi);

// A box of cells, inclusive. Boxes sharing a z row made one, so each row of
// the cells' list (boxZStarts) is gone over once, whatever they're of.
using CellBox = std::array<std::array<int, 3>, 2>;
std::vector<CellBox> mergeByRows(std::vector<CellBox> boxes);
// The build brought up to date after an edit: the blocks (world coordinates)
// whose parts or model cubes changed are masked again, and the surface cells
// found again in them and the blocks round them - the same as a whole build
// of the world as it is now. false, and b untouched, when the edit needs the
// whole build: a block put outside the region's inside.
bool updateBoxLight(BoxLightBuild& b, const World& world, const std::vector<std::array<int, 3>>& blocks,
                    const TerrainArt* art = nullptr, const std::vector<ModelBox>* models = nullptr);

}  // namespace bxbe
