#pragma once
// --- The flood's grid, as its kernels and its readers see it (render/flood.h packFlood, render/world_flood.cpp) ---
//
// floodCells: a header of kFloodHeader words, then kFloodWords a cell, x fastest, then y, then z:
//   0      1 when there's a grid to read
//   1-3    its size in cells
//   4-6    its low corner, metres (floats)
//   7      cells a metre
//   8-13   one over the open sky's light each way (+x, -x, +y, -y, +z, -z)
//   14     the gain on the bounce
//   15     the view (flood_view)
// The light itself is one 3D texture, three grids deep: the sky's +x, -x, +y;
// its -y, +z, -z; the bounce's rgb; each one's w 1 in a cell with air, so a
// filtered read can leave the walls out.

static const uint kFloodHeader = 16u;
static const uint kFloodWords = 5u;

float3 floodRgb(uint w) { return float3(float(w & 255u), float((w >> 8) & 255u), float((w >> 16) & 255u)) / 255.0; }
