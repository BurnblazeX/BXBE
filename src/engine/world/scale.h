#pragma once

// --- The world scale: a game's block size, Grid and densities (plan §3.2) ---
//
// The engine has no built-in block size or texel density. A game sets one
// scale at startup, before anything is built from it (the world, the art, the
// renderer), and every derived constant comes from it:
//   block       metres a block (a tile): BoxBlade 1.5, a Minecraft-like 1
//   grid        Grid cells a block a side: BoxBlade 3 (0.5 m), halves 2, quarters 4
//   art         texels a block in textures and models: BoxBlade 24
//   shade       the texel cache's texels a block (Tier B): the art's, or a whole fraction of it
//   field       the field's voxels a block (Tier B, plan §3.4): a multiple of the Grid
//
// Shapes are in 36ths of a tile and built of Grid cells (a slab is one), so
// the Grid divides 36; a part's Grid cell fits a byte, so it's at most 6
// (1, 2, 3, 4, 6). A Grid cell is whole texels (art a multiple of the Grid).
//
// The code reads it through the names below (kBlockMetres, kGrid, ...):
// fixed once set, so they read as the constants they were. Shaders get it as
// specialization constants (shaders/scale.slang, scaleSpecialization()).
#include <optional>
#include <string>
#include <string_view>

#include "engine/json.h"

namespace bxbe {

struct WorldScale {
  double block = 1.5;
  int grid = 3;
  int art = 24;
  int shade = 24;
  int field = 24;
  bool operator==(const WorldScale&) const = default;

  // Why it can't be used, or empty.
  std::string problem() const;
  // "1.5 m, Grid 3, 24 texels"
  std::string text() const;
  // "block/grid/art[/shade[/field]]": 1/1/16; shade and field default to the art.
  static std::optional<WorldScale> parse(std::string_view text);
};

// The engine's default, BoxBlade's: what a level without a scale was made at.
inline constexpr WorldScale kBoxBladeScale{};

namespace scale_detail {
struct Current {
  WorldScale scale;
  double gridMetres = 0.5, halfGridMetres = 0.25, texelMetres = 1.5 / 24, spritePixelsPerMetre = 16;
};
inline Current current;
}  // namespace scale_detail

const WorldScale& worldScale();
// Sets the scale; false (and nothing changed) when it can't be used.
bool setWorldScale(const WorldScale& scale, std::string* error = nullptr);

// --- The names the code reads ---
inline const double& kBlockMetres = scale_detail::current.scale.block;       // metres a block
inline const int& kGrid = scale_detail::current.scale.grid;                  // Grid cells along a block
inline const double& kGridMetres = scale_detail::current.gridMetres;          // a Grid cell's side
inline const double& kHalfGridMetres = scale_detail::current.halfGridMetres;
inline const int& kModelUnits = scale_detail::current.scale.art;              // texels (model units) a block
inline const double& kModelTexelMetres = scale_detail::current.texelMetres;   // a texel's side
inline const double& kSpritePixelsPerMetre = scale_detail::current.spritePixelsPerMetre;

// A level's record of the scale it was made at: absent when it's BoxBlade's,
// so WebBXB's levels stay byte for byte. { block, grid, art }.
JsonValue scaleJson(const WorldScale& s);
std::optional<WorldScale> scaleFromJson(const JsonValue* v);  // nullptr or absent: BoxBlade's; nullopt: broken

}  // namespace bxbe
