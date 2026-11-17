#pragma once

// --- The side panel's icons, on one sheet (DevUi::setIconSheet) ---
//
// The user's own icons, where there are any, under assets/ui/icons:
//   materials/<material>.png   (else the material's side art)
//   tiles/<shape state>.png    a shape in each state: full, slab, pane,
//                              slope_low, slope_med, slope_full, steps_3,
//                              steps_2, steps_flipped (else the shape drawn in
//                              the selected material, engine/render/icons.h)
//   objects/<folder>/<model>.png   as the model's path under assets/objects
//                              (else the model drawn)
// Art (a material's, or a PNG) is kept at its own size, to be drawn at whole
// multiples; drawn icons are made at the size they're shown. The sheet is
// made again when anything on it changes.
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "engine/world/block.h"

namespace bxbe {

class DevUi;
class ModelLibrary;
struct TerrainArt;

class PanelIcons {
 public:
  struct Icon {
    float u0 = 0, v0 = 0, u1 = 0, v1 = 0;  // on the sheet
    int width = 0, height = 0;              // its pixels
    bool art = false;                       // pixel art: drawn nearest, at whole multiples
  };

  explicit PanelIcons(const std::filesystem::path& assetsDir) : dir_(assetsDir / "ui" / "icons") {}

  // Whether the icon files changed (asset_watch's twice a second).
  void checkFiles();
  // The sheet for this art, these models and the shapes in this material,
  // drawn at size pixels; made again only when one of them changed.
  void update(DevUi& devui, const TerrainArt& art, uint64_t artGeneration, const ModelLibrary& models,
              MaterialId shapeMaterial, int size);

  const Icon* material(MaterialId id) const { return find(materials_, id); }
  const Icon* shape(Shape s, int state) const { return find(shapes_, static_cast<int>(s) * 4 + state); }
  // A shape's icon file in a state, without .png: slope_med.
  static std::string tileName(Shape s, int state);
  const Icon* model(const std::string& name) const;

 private:
  template <typename Map, typename Key>
  static const Icon* find(const Map& map, const Key& key) {
    const auto it = map.find(key);
    return it == map.end() ? nullptr : &it->second;
  }

  std::filesystem::path dir_;
  std::string stamp_;  // the icon files when last made
  bool filesChanged_ = true;
  uint64_t artGeneration_ = UINT64_MAX, modelsGeneration_ = UINT64_MAX;
  MaterialId shapeMaterial_ = kNoMaterial;
  int size_ = 0;
  std::map<MaterialId, Icon> materials_;
  std::map<int, Icon> shapes_;
  std::map<std::string, Icon, std::less<>> models_;
};

}  // namespace bxbe
