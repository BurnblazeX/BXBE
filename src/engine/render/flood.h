#pragma once

// --- The flood: cheap GI spread cell to cell (Tier B-, plan §2.1b) ---
//
// The idea is VFFGI's (Voxel Flood Fill Global Illumination, u/azemusic on
// r/GraphicsProgramming, 2026-12): light passed between neighbouring cells of
// air, as a block game's light, but the sky's kept by the way it travels, the
// bounce in colour, and each cell face letting through the share of it that's
// open. Written from the post's description, on the box light (boxlight.h):
// its masks are the geometry, its walks the sun, so only the spreading is new.
//
// A FLOOD CELL is a Grid cell (half a metre), or, in the wider grid round it,
// two a side. Everything built of blocks is at least a Grid cell thick, so no wall
// is thinner than a cell and a cell's air is never two rooms' (VFFGI splits
// such cells in two; only a model's cubes could need it here). In a cell of
// two a wall always lies against one of its faces, so that holds there too.
//
// Geometry, per cell: toward +x, +y and +z the share of the face between it
// and its neighbour that's open (the light cells against the face, both
// sides, a model cell by what it lets through) and the glass's colour through
// it (a pane's tint half at each of its faces, so whole once through); the
// mean colour of what's solid in it.
//
// Light, per cell: six sky fluxes (the sky's light travelling along +-x, +-y
// and +-z, no colour, 1 the open sky's straight down) and the bounce, rgb and
// the same every way. A step takes each cell's new light from its six
// neighbours: what they send through the open share, and what it sent them
// itself, back off the blocked share by its colour. Cells go in two halves as
// a checkerboard (red, black), so each reads only cells the other half wrote:
// in place, and the same in any order. Light nothing sends any more fades by itself.
//
// This is the CPU's, the GPU's reference. Nothing draws it yet.
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "engine/render/boxlight.h"
#include "engine/vec.h"
#include "engine/world/materials.h"

namespace bxbe {

// How light spreads: tuned, not physical (VFFGI's are too): the sky's against
// rays traced in dev_level's church and rooms with a window, a door, a hole in
// the roof and a wall gone (tests/flood_tests.cpp), within about a stop. A
// retention of 1 never settles between white walls.
struct FloodSettings {
  float retention = 0.99f;   // of a cell's sky flux, the share sent on a step
  float spread = 0.075f;     // of that, what turns into each of the four ways across
  float backScatter = 0.5f;  // of sky flux reflected, the share straight back (the rest across)
  float reflect = 0.3f;      // the power a surface's brightness is raised to for the sky it sends back (under 1: more)
  float bounceKeep = 0.95f;  // of the bounce, the share kept a step
  int skyPatch = 3;          // cells each way of the patch of sky that decides what comes straight down
};

// The settings for cells of so many Grid cells: wider ones cross a room in
// fewer steps, so lose less on the way and need to spread more.
FloodSettings floodSettings(int grids);

// The ways light travels: +x, -x, +y, -y, +z, -z. d ^ 1 is d's opposite.
inline constexpr int kFloodDown = 3;

struct FloodLight {
  std::array<float, 6> sky{};
  std::array<float, 3> bounce{};
};

struct Flood {
  FloodSettings settings;
  int grids = 1;                  // Grid cells along a flood cell
  int per = 2;                    // light cells along one
  // Where it starts, in Grid cells of the region (0 at its low corner; it may
  // reach past it: air), and its size in flood cells.
  std::array<int, 3> lo{}, dims{};
  std::vector<std::array<float, 3>> open;                 // per cell: the open share toward +x, +y, +z
  std::vector<std::array<std::array<float, 3>, 3>> tint;  // and the glass's colour there
  std::vector<std::array<float, 3>> albedo;               // of what's solid in it
  std::vector<uint8_t> solid;                             // 1: no air in it
  // Toward each way, how far in from that face (light cells) the surface is
  // that light going that way meets: 0 at the face itself.
  std::vector<std::array<uint8_t, 6>> inset;
  std::vector<float> skyOver;                             // what it gets of the open sky straight down, 0..1 (buildFlood)
  std::vector<float> skyRaw;                              // the same straight up from it alone, before the patch round it counts
  // The blocks it was made from (the world's; those round its cells, the whole
  // of the region's height) as a hash each, and its low corner in the world's
  // Grid cells: what the next build tells by which cells are as they were.
  std::array<int, 3> blockLo{}, blockSize{}, worldLo{};
  std::vector<uint64_t> blocks;
  size_t kept = 0;  // cells taken from the last build
  std::vector<std::array<float, 3>> inject;               // the bounce added each step
  std::vector<FloodLight> light;
  FloodLight outside;  // what the cells past its sides hold: the open sky, as much as the cell inside has over it

  size_t at(int x, int y, int z) const {
    return (static_cast<size_t>(z) * static_cast<size_t>(dims[1]) + static_cast<size_t>(y)) * static_cast<size_t>(dims[0]) +
           static_cast<size_t>(x);
  }
  bool inside(int x, int y, int z) const { return x >= 0 && y >= 0 && z >= 0 && x < dims[0] && y < dims[1] && z < dims[2]; }
  // One update: both halves. The most any value changed.
  float step();
  // Updates until none changes a value by more than `still` (at most `most`): how many it took.
  int settle(float still = 1e-4f, int most = 4000);

 private:
  float half(int colour);
};

// A material's mean colour, linear.
using FloodAlbedo = std::function<Vec3(MaterialId)>;

// dims flood cells from Grid cell lo (of the region's) of a box light's masks,
// dark: the geometry and the sky over each cell. A model's cubes are grey.
// grids: Grid cells along a flood cell. last: the build before, with the same
// albedos: only the cells it hasn't, or whose blocks changed, are worked out.
// alone: on this thread only. A build behind the game's back goes slowly: on
// every core it took them from the game's own threads (stutter as the grid moved).
Flood buildFlood(const BoxLightBuild& box, const World& world, const std::array<int, 3>& lo, const std::array<int, 3>& dims,
                 const FloodAlbedo& albedo, const FloodSettings& settings = {}, int grids = 1, const Flood* last = nullptr,
                 bool alone = false);
// The sun's bounce into each cell off the surfaces against it: the sun on
// them (boxSun's, at the light cells in front), its cosine, their colour.
void injectSun(Flood& flood, const BoxLightBuild& box, const Vec3& sunDir, const Vec3& sunLight);
// What an open sky over nothing settles to: every cell the same.
FloodLight floodOpenSky(const FloodSettings& settings);

// The geometry as the GPU reads it (shaders/floodcells.slang), kFloodWords a cell:
//   0  the open share toward +x, +y, +z, the sky over it, a byte each
//   1  the albedo, a byte each; bit 24 solid, bits 25-30 a face (the ways in
//      order) more shut than open, bit 31 open all
//      round and inside the grid: its neighbours' light is all there is to it
//   2  the glass toward +x, rgb; then the insets toward the first four ways, 2 bits each
//   3  toward +y; then the last two ways' insets
//   4  toward +z; then the brightness its sky comes back at (the albedo's to the power FloodSettings::reflect)
inline constexpr int kFloodWords = 5;
std::vector<uint32_t> packFlood(const Flood& flood);

}  // namespace bxbe
