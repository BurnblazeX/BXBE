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
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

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

// --- What a material is made of: assets/materials.json ---
//
// Each material's physical numbers, for the systems that ask (dust kicked up
// by a foot, fire later): six 0-7 scales, two flags, what it burns to and how
// much dust it gives. The file is {"defaults": {...}, "<material>": {...}, ...};
// a row sets what it names, the defaults the rest. A name the file uses that no
// zone or art has yet is added (materialId) and logged. Kept beside the flags,
// one 64-bit word a material read without the lock (the job workers ask).
struct MaterialProps {
  uint8_t flammability = 0;  // how easily it catches (0 never, 7 at once: dry grass)
  uint8_t porosity = 2;      // how open it is: air and water in, dust out
  uint8_t friction = 4;      // how it grips (0 ice, 7 rubber)
  uint8_t hardness = 4;      // how it stands up to blows (0 sand, 7 iron)
  uint8_t fuel = 0;          // how long it burns once caught (kept apart from flammability)
  uint8_t moisture = 0;      // its own wetness (green leaves high, seasoned wood low); rain and water go on top
  bool conductive = false;   // passes heat and current along
  bool reflective = false;
  int8_t dust = -1;          // 0-7, or -1: worked out (dustLevel)
  MaterialId burnsTo = kNoMaterial;  // what it becomes burnt; none: it's gone
  // The dust it gives: its own, else (porosity + 7 - hardness) / 2.
  int dustLevel() const;
  bool operator==(const MaterialProps&) const = default;
};
// The 32 bits the GPU reads (bits: flammability 0-2, porosity 3-5, friction
// 6-8, hardness 9-11, fuel 12-14, moisture 15-17, the dust level 18-20, conductive 21,
// reflective 22, dust given 23); and back (burnsTo isn't in it).
uint32_t packMaterialProps(const MaterialProps& p);
MaterialProps unpackMaterialProps(uint32_t word);

// The material's numbers: its row's, else the file's defaults.
MaterialProps materialProps(MaterialId id);
// Changes with every load (a GPU copy is rewritten when it moves on).
uint64_t materialPropsGeneration();
// The props as a file's text holds them, rows by name; nullopt with what's wrong.
struct MaterialFile {
  MaterialProps defaults;
  std::vector<std::pair<std::string, MaterialProps>> rows;  // burnsTo resolved (materialId)
  std::vector<std::string> warnings;  // values out of range, names added, burnsTo cycles
};
std::optional<MaterialFile> parseMaterialProps(std::string_view text, std::string* error);
// Installs a parsed file: every material not in it takes its defaults.
void setMaterialProps(const MaterialFile& file);
// Reads and installs the file; false (with why) leaves the last one in place.
bool loadMaterialProps(const std::filesystem::path& file, std::string* error, std::vector<std::string>* warnings = nullptr);
// The burnsTo chains that come back round, each as "a -> b -> a".
std::vector<std::string> burnCycles(const MaterialFile& file);

// Each material's mean colour, linear RGB8 (0xBBGGRR), over its top's and its
// sides' solid texels (applyLooks); 0x808080 before any art.
uint32_t materialTopColour(MaterialId id);
uint32_t materialSideColour(MaterialId id);
void setMaterialColours(MaterialId id, uint32_t top, uint32_t side);

// A model's material (assets/objects/<folder>/materials.json: {"<model name>": "<material>"});
// kNoMaterial for one not named.
MaterialId modelMaterial(std::string_view model);
void setModelMaterials(std::vector<std::pair<std::string, MaterialId>> list);
size_t modelMaterialCount();

}  // namespace bxbe
