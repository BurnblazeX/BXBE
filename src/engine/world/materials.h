#pragma once

// --- Block materials, by id (WebBXB core/materials.js) ---
//
// A material is named by its id in files ("grass", "stoneBricks"); in memory
// it's a small number, its index here. The built-in six come first, in
// WebBXB's order, which is also their texture layer. Any other id is added
// the first time it's seen, so a zone's materials always load and save back.
//
// Only what the world needs lives here for now: whether a material is glass
// (it takes only the one-box shapes, world/block.h) and whether plants grow on
// it. The textures, and discovering materials from terrain_<id>.png the way
// WebBXB does, come with the renderer (B2).
#include <cstdint>
#include <string>
#include <string_view>

namespace bxbe {

using MaterialId = uint16_t;
inline constexpr MaterialId kNoMaterial = 0xFFFF;  // a part with no material: null in files

// The id's number, adding it if it's new.
MaterialId materialId(std::string_view name);
// The id's name; "" for kNoMaterial or one never added.
const std::string& materialName(MaterialId id);
// How many there are.
size_t materialCount();

bool isGlassMaterial(MaterialId id);
bool isNatureMaterial(MaterialId id);

// Two built-in materials with no art of their own, placed through any shape:
// leaves, drawn and lit as a tree's leaf cells (each Grid cell the part
// fills one), solid to walk on and into; smoke, each Grid cell a smoke cube
// that stays (world/smoke.h placed clouds), walked through, never picked in
// play (World::block leaves it out; the editor sees it with rawBlock).
inline constexpr std::string_view kLeavesMaterial = "leaves";
inline constexpr std::string_view kSmokeMaterial = "smoke";
bool isLeavesMaterial(MaterialId id);
bool isSmokeMaterial(MaterialId id);

// From the material's art (render/textures.h applyLooks), false until it's
// read: a see-through one (cut out or translucent) hides nothing behind it
// (faces.h); a translucent one lets light through as glass does.
void setMaterialSeeThrough(MaterialId id, bool seeThrough, bool translucent);
void clearMaterialLooks();
bool isSeeThroughMaterial(MaterialId id);
bool isTranslucentMaterial(MaterialId id);

}  // namespace bxbe
