#pragma once

// --- The art the game reads: the terrain textures and the player's sprites ---
//
// From assets/textures/terrain (render/textures.h) and the first character
// folder under assets/sprites/character, Bob's if it's there
// (render/sprites.h). Each load hands the renderer the new art. The player's
// idle frame facing the camera is also its body in smoke (world/smoke.h),
// turned about its upright axis. `textures [reload]` lists or reloads them.
#include <cstdint>
#include <filesystem>
#include <string>

#include "engine/render/sprites.h"
#include "engine/render/textures.h"
#include "engine/world/character.h"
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
  // Whether the files changed since they were loaded (asset_watch).
  bool terrainChanged() const;
  bool spritesChanged() const;
  bool watching() const;  // asset_watch

  const TerrainArt& terrain() const { return terrain_; }
  uint64_t terrainGeneration() const { return terrainGeneration_; }  // changes with every load
  const SpriteSet& sprites() const { return sprites_; }
  const SpriteProfile& profile() const { return profile_; }
  // The character's animation: animName's, else walk, else the first there is.
  const SpriteAnim* anim(const Character& c) const;
  // An animation's rate: animations.json's, else the built-in's, else sprite_fps.
  double fps(const SpriteAnim& anim) const;

 private:
  std::filesystem::path playerDir() const;

  Renderer& renderer_;
  std::filesystem::path terrainDir_, charactersDir_;
  TerrainArt terrain_;
  SpriteSet sprites_;
  SpriteProfile profile_;
  uint64_t terrainGeneration_ = 0, spriteGeneration_ = 0;
  std::string terrainStamp_, spriteStamp_;
  Cvar& assetWatch_;
  Cvar& spriteFps_;
};

}  // namespace bxbe
