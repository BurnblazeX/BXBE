#pragma once

// --- The game's material numbers ---
//
// Loads assets/materials.json (each material's physical numbers: world/materials.h)
// and the model sidecars (assets/objects/<folder>/materials.json: a model's
// material by its name), again as the files change (asset_watch).
//
// Console: `material [<name>|reload]`.
#include <filesystem>
#include <string>

namespace bxbe {

class Console;

class Effects {
 public:
  Effects(const std::filesystem::path& assetsDir, Console& console);
  Effects(const Effects&) = delete;
  Effects& operator=(const Effects&) = delete;

  void loadMaterials();
  // The files again where they changed (asset_watch's check).
  void checkFiles();

 private:
  std::string fileStamps() const;

  std::filesystem::path assetsDir_;
  std::string stamps_;
};

}  // namespace bxbe
