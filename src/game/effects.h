#pragma once

// --- The game's particles and material numbers ---
//
// Loads assets/materials.json (each material's physical numbers: world/materials.h),
// the model sidecars (assets/objects/<folder>/materials.json: a model's
// material by its name) and the particle kinds (assets/particles/kinds.json,
// their art in assets/textures/particles), again as the files change
// (asset_watch). Hands the renderer the particle system each frame.
//
// Running dust: each time one of the player's feet lands (the gait plants
// it: world/gait.h), the material of the part under it says how much dust
// it kicks up (its dust level, 0-7), times the speed (a walk 1, a sprint up
// to 2.5 at 8 m/s) and dust_amount: a few texels a walking step on dirt,
// a cloud sprinting on sand, next to none on stone.
//
// Console: `material [<name>]`, `particles [seed <n>]`, `burst <kind> [count]
// [x y z]`; cvars particles_max (0: the tier's pool), particles_enabled,
// particles_view (off, kind, light, rest), material_view (off, flammability,
// porosity, hardness, dust), dust_amount.
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>

#include "engine/world/particles.h"

namespace bxbe {

class Console;
class Cvar;
class CvarRegistry;
class Renderer;
class World;
struct Character;
struct GaitState;

class Effects {
 public:
  Effects(const std::filesystem::path& assetsDir, World& world, Renderer& renderer, CvarRegistry& cvars, Console& console);
  Effects(const Effects&) = delete;
  Effects& operator=(const Effects&) = delete;

  void loadMaterials();
  void loadKinds();
  // The files again where they changed (asset_watch's check).
  void checkFiles();
  // After the player's pose: his feet that landed kick up dust. gait: null without a rig.
  void update(const Character& player, const GaitState* gait, double dt);
  // Each frame before the scene: the system and settings to the renderer.
  void scene();

  ParticleSystem particles;

 private:
  std::string fileStamps() const;
  void landed(const Vec3& foot, double speed, const Vec3& way);

  std::filesystem::path assetsDir_;
  World& world_;
  Renderer& renderer_;
  Console& console_;
  Cvar& max_;
  Cvar& enabled_;
  Cvar& view_;
  Cvar& materialView_;
  Cvar& dustAmount_;
  std::string stamps_;
  std::array<bool, 2> down_{true, true};
  Vec3 player_;  // where he was, for `burst` alone
  Vec3 way_;     // the way he last moved over the ground
  uint32_t dustSeed_ = 0;
};

}  // namespace bxbe
