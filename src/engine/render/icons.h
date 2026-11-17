#pragma once

// --- Icons: the editor panel's pictures of shapes and models ---
//
// Drawn on the CPU, for anything the user hasn't drawn an icon for: a shape
// as the terrain mesher builds one block of it (render/terrain_mesh.h) in a
// material's art, a model as its cubes in its texture. Seen from the south
// east and above, orthographic, with a light by face (tops brightest); 2 x 2
// samples a pixel smooth the outline. Pixels are sRGB, rows top-down.
#include <cstdint>
#include <filesystem>
#include <vector>

#include "engine/world/block.h"

namespace bxbe {

struct Model;
struct TerrainArt;

struct IconImage {
  int width = 0, height = 0;
  std::vector<uint8_t> rgba;
  bool empty() const { return rgba.empty(); }
};

// One block of the part, in its art, fitted as a whole tile would be (a slab
// shows as the slab of a block).
IconImage renderPartIcon(const Part& part, const TerrainArt& art, int size);
// The model, fitted to its cubes; empty if it has none.
IconImage renderModelIcon(const Model& model, int size);

// The image scaled to fit size x size by whole pixels where it can (nearest,
// centred, the rest clear): pixel art stays crisp.
IconImage fitIcon(const IconImage& image, int size);
// A PNG as an icon, fitted; empty if the file can't be read.
IconImage loadIcon(const std::filesystem::path& file, int size);

}  // namespace bxbe
