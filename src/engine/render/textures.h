#pragma once

// --- Terrain textures: the block art (WebBXB render/render.js terrainTextures) ---
//
// Read from assets/textures/terrain: every <id>.png is material <id>'s art,
// 24 x 24 (a block face at 24 texels a block), and <id>_top.png and
// <id>_bottom.png, where they exist, take its top and bottom faces. They're
// stacked into one array, rows top-down as the PNG has them. Layer 0 is
// missingTexture.png (not a material): what a material with no art shows,
// and any face whose file can't be read or isn't 24 x 24. Without that file
// (or with a bad one) layer 0 is plain white, the whiteworld.
//
// Alpha sorts a material into a LOOK, from all its art:
//   opaque       every texel solid.
//   cutout       every texel fully clear or fully solid: the clear ones are
//                discarded, in the same draw as the solid terrain.
//   translucent  any texel part clear: blended, drawn after everything solid.
// A cutout or translucent material hides nothing behind it (faces.h), and a
// translucent one lets the box light through as glass does (applyLooks puts
// the looks in the material table, which both read).
//
// The other suffixes (_a, _n, _s, the slope planes) are for later; slope
// planes take the top art for now.
#include <cstdint>
#include <filesystem>
#include <string>

#include "engine/world/scale.h"
#include <vector>

#include "engine/world/materials.h"

namespace bxbe {

inline const int& kTextureTexels = kModelUnits;  // the world scale's art (world/scale.h)
inline constexpr const char* kMissingTexture = "missingTexture";  // its file's stem

enum class Look : uint8_t { Opaque, Cutout, Translucent };

struct MaterialArt {
  uint16_t side = 0, top = 0, bottom = 0;  // layers
  Look look = Look::Opaque;
};

struct TerrainArt {
  int layers = 1;
  std::vector<uint8_t> rgba;           // layers x 24 x 24 x 4, sRGB, rows top-down
  std::vector<MaterialArt> materials;  // by MaterialId; past the end, white and opaque
  std::vector<std::string> problems;   // files left out, and why
  bool missingArt = false;             // layer 0 is missingTexture.png, not white
  const MaterialArt& of(MaterialId id) const;
  // The layer a face shows: d as faces.h numbers faces (2 the top, 3 the bottom).
  uint16_t layerFor(MaterialId id, int d) const;
  Look lookOf(MaterialId id) const { return of(id).look; }
};

// Reads the folder; missing or empty, the art is white. Each material found
// is registered (materialId), so a texture for a block type no zone uses yet
// is ready when one does.
TerrainArt loadTerrainArt(const std::filesystem::path& dir);
// The looks into the material table (materials.h), replacing the last art's.
void applyLooks(const TerrainArt& art);
// rgba: texels x 4 bytes. Alpha under 16 counts as clear, over 239 as solid.
Look classifyAlpha(const uint8_t* rgba, size_t texels);

// The files in a folder and its subfolders - names, sizes, times - as one
// string: when it changes, something was added, removed or saved.
std::string folderStamp(const std::filesystem::path& dir);

// A PNG as top-down RGBA8; false if it can't be read.
bool readPng(const std::filesystem::path& file, std::vector<uint8_t>* rgba, int* width, int* height);
// The same from a PNG's bytes in memory.
bool decodePng(const uint8_t* bytes, size_t size, std::vector<uint8_t>* rgba, int* width, int* height);
// Top-down RGBA8 to a PNG (tests, tools).
bool writePng(const std::filesystem::path& file, const uint8_t* rgba, int width, int height);

}  // namespace bxbe
