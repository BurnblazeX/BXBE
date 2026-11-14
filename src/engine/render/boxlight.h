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
// (the golden data). Glass passes light untinted until its textures are in;
// lamps and placed models come with their systems.
#include <array>
#include <cstdint>
#include <vector>

#include "engine/vec.h"

namespace bxbe {

class World;

// Light cells along a block.
inline constexpr int kLightCells = 6;
// The lit region's x and z, in blocks: past it a face reads the sun and sky
// unshadowed. A wider world is cut to this, centred, until the region
// follows the player (World plan P2).
inline constexpr int kBoxLightMaxBlocks = 96;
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
  int blocks() const { return size[0] * size[1] * size[2]; }
  int cells() const { return dims[0] * dims[1] * dims[2]; }
  int words() const { return (n * n * n + 31) / 32; }  // u32s of a block's mask
  double cellMetres() const;
  double offset() const { return n % 2 ? 0.0 : 0.5; }
  int block(int x, int y, int z) const { return (z * size[1] + y) * size[0] + x; }
};
BoxRegion boxLightRegion(const World& world, int n = kLightCells);

// The bit of cell (i, j, k), each 0..n-1, in its block's mask.
inline int cellBit(int n, int i, int j, int k) { return i + n * (j + n * k); }

// Every block's solid and glass cells (words() u32 each, blocks x fastest,
// then y, then z), and the open cells that are surface cells whatever is
// beside them: a slope's (packed local cells).
struct BoxMasks {
  std::vector<uint32_t> solid, glass;
  std::vector<uint32_t> touch;
};
BoxMasks buildBoxMasks(const BoxRegion& region, const World& world);

// Local cell (x, y, z): 0 air, 1 solid, 2 glass. Off the region is air.
int boxKind(const BoxRegion& region, const BoxMasks& masks, int x, int y, int z);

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

// The walk from local cell c's centre along dir (unit): 1 if it gets
// through, 0 at anything solid. It ends maxT cells along, at y = top, or at
// the region's edge. WebBXB's walk, and the reference for the one below.
double boxRay(const BoxRegion& region, const BoxMasks& masks, const std::array<int, 3>& c, const Vec3& dir,
              double maxT, int top);

// One bit a block (blocks in order, 32 to a u32): set where it has a solid
// cell. A walk crosses a block without one in a single step.
std::vector<uint32_t> blockSolidBits(const BoxRegion& region, const BoxMasks& masks);
// boxRay, skipping blocks with no solid cell: in one, it jumps to where the
// ray leaves it (the first cell past it, the other axes' cells where the ray
// is then); elsewhere it steps cell by cell as boxRay does. It meets the same
// cells in every block that has a solid one, so it gives the same answer (up
// to rounding on a ray through an exact corner). The GPU's walk is this,
// line for line.
double boxRaySkipping(const BoxRegion& region, const BoxMasks& masks, const std::vector<uint32_t>& solidBlocks,
                      const std::array<int, 3>& c, const Vec3& dir, double maxT, int top);
// The sun on cell c: 0 in shadow (or the sun under the horizon), 1 lit.
double boxSun(const BoxRegion& region, const BoxMasks& masks, int top, const std::array<int, 3>& c, const Vec3& sunDir);
// The sky over cell c, 0..1: the share of the sky's walks that get out.
double boxSky(const BoxRegion& region, const BoxMasks& masks, int top, const std::array<int, 3>& c);

// One world's box light, as the GPU is handed it.
struct BoxLightBuild {
  BoxRegion region;
  BoxMasks masks;
  BoxCells cells;
  BoxBricks bricks;
  double ms = 0;  // how long it took
};
BoxLightBuild buildBoxLight(const World& world, int n = kLightCells);

}  // namespace bxbe
