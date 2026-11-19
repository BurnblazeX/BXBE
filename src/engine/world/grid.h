#pragma once

// --- The world's grids: tiles, the BoxGrid and regions ---
//
// A tile (one block's cell) is 1.5 m. A chunk is 12 x 12 tiles in footprint
// and 48 tall: 8 below ground (y = 0), ground, and 39 above - room for a
// church on its hill, the cliff under it and the riverbed. That's the
// authorable range, not a volume that gets filled: nothing is generated
// underground (WebBXB core/world.js).
//
// The BoxGrid splits every tile into 3 x 3 x 3 boxes of 0.5 m. A tile's
// centre is a box centre, so box i along an axis is centred on i x 0.5 m and
// tile b holds boxes 3b - 1 .. 3b + 1. Smoke, the box light and fluids share
// it (WebBXB core/boxgrid.js). The field the rays march is a separate grid.
//
// Regions are how the world is stored (Minecraft's split): 32 x 32 chunks,
// one file each, r.<rx>.<rz>.bxr, on the terrain master, whose pixel (x, y)
// is chunk (x, y). Nothing reads or writes region files yet: this is the grid
// they'll be on (WebBXB core/region.js).
#include <array>
#include <cmath>
#include <format>
#include <string>

#include "engine/world/chunks.h"
#include "engine/world/scale.h"

namespace bxbe {

inline constexpr int kChunkSize = 12;
inline constexpr int kGroundY = 0;
inline constexpr int kYMin = -8;
inline constexpr int kYMax = 39;
inline constexpr int kChunkHeight = kYMax - kYMin + 1;  // 48
inline constexpr ChunkShape kWorldShape{kChunkSize, kYMin, kChunkHeight};

// --- The BoxGrid ---
inline const int& kBoxCells = kGrid;              // the BoxGrid is the Grid
inline const double& kBoxMetres = kGridMetres;
// The box holding a world coordinate (metres), along one axis.
inline int boxIndex(double v) { return static_cast<int>(std::floor(v / kBoxMetres + 0.5)); }
inline double boxCentre(int i) { return i * kBoxMetres; }
// The tile holding box i.
inline int blockOfBox(int i) { return static_cast<int>(std::floor(static_cast<double>(i) / kBoxCells + 0.5)); }

// --- Regions ---
inline constexpr int kRegionChunks = 32;
inline int floorDivBy(int v, int n) { return v >= 0 ? v / n : -((-v + n - 1) / n); }
// The region a chunk is in. Negative chunks round down.
inline std::array<int, 2> regionOf(int cx, int cz) { return {floorDivBy(cx, kRegionChunks), floorDivBy(cz, kRegionChunks)}; }
// The chunk's slot in its region's offset table, 0 to 32² - 1: x first, then z.
inline int chunkSlot(int cx, int cz) {
  const int x = cx - floorDivBy(cx, kRegionChunks) * kRegionChunks;
  const int z = cz - floorDivBy(cz, kRegionChunks) * kRegionChunks;
  return x + kRegionChunks * z;
}
// The chunks a region covers: cx0, cx1, cz0, cz1, inclusive.
inline std::array<int, 4> regionChunks(int rx, int rz) {
  return {rx * kRegionChunks, rx * kRegionChunks + kRegionChunks - 1, rz * kRegionChunks, rz * kRegionChunks + kRegionChunks - 1};
}
inline std::string regionFile(int rx, int rz) { return std::format("r.{}.{}.bxr", rx, rz); }

}  // namespace bxbe
