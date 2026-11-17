#pragma once

// --- The models the game places (world/model.h) ---
//
// Every .bbmodel under assets/objects, placed from the zone's rows when a
// zone loads and reloaded as their files (or their textures) change. A
// model's light joins the lights. `models [reload]` lists them; `model`
// places one (a zone row, so it saves with the zone) or takes them off a block.
#include <cstdint>
#include <filesystem>
#include <string>

#include "engine/world/model.h"
#include "engine/common.h"

namespace bxbe {

class Console;
class Lights;
class Renderer;

class ModelSet {
 public:
  ModelSet(const std::filesystem::path& assetsDir, World& world, Lights& lights, Renderer& renderer, Console& console,
             const TilePicker& pick);
  ModelSet(const ModelSet&) = delete;
  ModelSet& operator=(const ModelSet&) = delete;

  // The library again from the files, then placed.
  void load();
  // Placed again from the zone's rows.
  void place();
  bool filesChanged() const { return filesStamp() != stamp_; }
  bool zoneChanged() const { return world_.loads() != loads_; }

  const ModelLibrary& library() const { return library_; }
  const ModelPlacements& placements() const { return placements_; }

 private:
  std::string filesStamp() const;

  std::filesystem::path objectsDir_, texturesDir_;
  World& world_;
  Lights& lights_;
  ModelLibrary library_;
  ModelPlacements placements_;
  std::string stamp_;
  uint64_t loads_ = UINT64_MAX;
};

}  // namespace bxbe
