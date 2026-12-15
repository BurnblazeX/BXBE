#pragma once

// --- The art the game reads: the terrain textures and the player's sprites ---
//
// From assets/textures/terrain (render/textures.h) and the first character
// folder under assets/sprites/character, Bob's if it's there
// (render/sprites.h). Each load hands the renderer the new art. The player's
// idle frame facing the camera is also its body in smoke (world/smoke.h),
// turned about its upright axis. `textures [reload]` lists or reloads them.
// The player's rig (world/rig.h), drawn in the sprite's place: the
// player_rig setting's .bbmodel under assets/objects ("" for the sprite);
// and the torch it holds (player_torch's, read as a rig: placed by the hand,
// not snapped to the model grid).
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>

#include "engine/render/sprites.h"
#include "engine/render/textures.h"
#include "engine/world/character.h"
#include "engine/world/rig.h"
#include "engine/world/smoke.h"

namespace bxbe {

class Console;
class Cvar;
class CvarRegistry;
class Renderer;

class GameArt {
 public:
  GameArt(const std::filesystem::path& assetsDir, Renderer& renderer, CvarRegistry& cvars, Console& console);
  GameArt(const GameArt&) = delete;
  GameArt& operator=(const GameArt&) = delete;

  void loadTerrain();
  void loadSprites();
  void loadRig();
  // Whether the files changed since they were loaded (asset_watch).
  bool terrainChanged() const;
  bool spritesChanged() const;
  bool rigChanged() const;  // the setting names another, or (asset_watch) its file changed
  bool watching() const;  // asset_watch

  const TerrainArt& terrain() const { return terrain_; }
  uint64_t terrainGeneration() const { return terrainGeneration_; }  // changes with every load
  const SpriteSet& sprites() const { return sprites_; }
  const SpriteProfile& profile() const { return profile_; }
  const Rig* rig() const { return rig_ ? &*rig_ : nullptr; }
  // The player's rig with its texture one flat colour (0xrrggbb), made when first asked for: the NPCs'.
  const Rig* rig(uint32_t colour);
  const Rig* torch() const { return torch_ ? &*torch_ : nullptr; }
  // The character's animation: animName's, else walk, else the first there is.
  const SpriteAnim* anim(const Character& c) const;
  // An animation's rate: animations.json's, else the built-in's, else sprite_fps.
  double fps(const SpriteAnim& anim) const;

 private:
  std::filesystem::path playerDir() const;

  Renderer& renderer_;
  std::filesystem::path terrainDir_, charactersDir_, objectsDir_;
  TerrainArt terrain_;
  SpriteSet sprites_;
  SpriteProfile profile_;
  uint64_t terrainGeneration_ = 0, spriteGeneration_ = 0, rigGeneration_ = 0;
  std::string terrainStamp_, spriteStamp_;
  std::optional<Rig> rig_, torch_;
  std::string rigName_, torchName_, rigStamp_;  // what's loaded: the setting's name, its file's stamp
  std::string rigFileStamp() const;
  std::map<uint32_t, Rig> flatRigs_;  // by colour; a map, so they stay where the skins point
  void sendSkins();
  Cvar& assetWatch_;
  Cvar& spriteFps_;
  Cvar& playerRig_;
  Cvar& playerTorch_;
};

}  // namespace bxbe
