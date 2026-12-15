#include "game/art.h"

#include <algorithm>
#include <format>
#include <vector>

#include "engine/console.h"
#include "engine/cvar.h"
#include "engine/log.h"
#include "engine/renderer.h"
#include "engine/world/materials.h"
#include "game/build.h"

namespace bxbe {

GameArt::GameArt(const std::filesystem::path& assetsDir, Renderer& renderer, CvarRegistry& cvars, Console& console)
    : renderer_(renderer),
      terrainDir_(assetsDir / "textures" / "terrain"),
      charactersDir_(assetsDir / "sprites" / "character"),
      objectsDir_(assetsDir / "objects"),
      assetWatch_(cvars.addBool("asset_watch", kDevBuild, "reload textures and sprites as their files change")),
      spriteFps_(cvars.addFloat("sprite_fps", 8, 1, 30,
                                "frames a second of sprite animations that animations.json (or the built-in idle's 2) doesn't set")),
      playerRig_(cvars.addString("player_rig", "character/CharacterBase",
                                 "the player's rig: a .bbmodel under assets/objects, drawn in the sprite's place (empty: the sprite)")),
      playerTorch_(cvars.addString("player_torch", "decor/torch_lit",
                                   "the torch the player's rig holds in its right hand (T): a .bbmodel under assets/objects")) {
  loadTerrain();
  loadSprites();
  loadRig();
  console.addCommand("textures", "textures [reload]", "the terrain art: which materials have textures, and their looks",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() == 2 && a[1] == "reload") {
                         loadTerrain();
                         loadSprites();
                       } else if (a.size() != 1) {
                         return out.fail("usage: textures [reload]");
                       }
                       out.print(std::format("{} layers from {}; no art shows {}", terrain_.layers - 1, terrainDir_.string(),
                                             terrain_.missingArt ? std::string(kMissingTexture) + ".png" : "white"));
                       for (size_t id = 0; id < terrain_.materials.size(); ++id) {
                         const MaterialArt& m = terrain_.materials[id];
                         if (!m.side) continue;
                         const char* look = m.look == Look::Opaque ? "opaque" : m.look == Look::Cutout ? "cut out" : "translucent";
                         out.print(std::format("  {}: {}{}{}", materialName(static_cast<MaterialId>(id)), look,
                                               m.top != m.side ? ", own top" : "", m.bottom != m.side ? ", own bottom" : ""));
                       }
                       for (const std::string& p : terrain_.problems) out.print("  left out: " + p);
                     });
}

std::filesystem::path GameArt::playerDir() const {
  std::error_code ec;
  if (std::filesystem::is_directory(charactersDir_ / "Bob", ec)) return charactersDir_ / "Bob";
  std::vector<std::filesystem::path> dirs;
  for (const auto& e : std::filesystem::directory_iterator(charactersDir_, ec)) {
    if (e.is_directory()) dirs.push_back(e.path());
  }
  std::sort(dirs.begin(), dirs.end());
  return dirs.empty() ? std::filesystem::path{} : dirs.front();
}

void GameArt::loadTerrain() {
  terrain_ = loadTerrainArt(terrainDir_);
  applyLooks(terrain_);
  terrainStamp_ = folderStamp(terrainDir_);
  for (const std::string& p : terrain_.problems) log::warn("textures: {}", p);
  log::info("textures: {} layers from {}", terrain_.layers - 1, terrainDir_.string());
  renderer_.setArt(&terrain_, ++terrainGeneration_);
}

void GameArt::loadSprites() {
  const auto dir = playerDir();
  sprites_ = dir.empty() ? SpriteSet{} : loadSpriteSet(dir);
  spriteStamp_ = dir.empty() ? std::string{} : spriteStamp(dir);
  for (const std::string& p : sprites_.problems) log::warn("sprites: {}", p);
  profile_ = {};
  if (!sprites_.empty()) {
    log::info("sprites: {}, {} animations, feet at row {}, {:.1f} px half wide", sprites_.name, sprites_.anims.size(),
              sprites_.feetRow, sprites_.halfWidth);
    const SpriteAnim* idle = sprites_.anim("idle");
    if (!idle) idle = &sprites_.anims.front();
    const int row = idle->rows >= 4 ? lpcRow(kFaceS, 0) : 0;
    const size_t stride = static_cast<size_t>(sprites_.width) * 4;
    const uint8_t* frame = sprites_.rgba.data() + static_cast<size_t>(idle->layer) * sprites_.height * stride +
                           static_cast<size_t>(row) * kSpriteFrame * stride;
    const int rows = std::clamp(sprites_.feetRow + 1, 1, kSpriteFrame);
    constexpr double kPixelMetres = 1.0 / 16;  // shaders/sprite.slang: 16 a metre
    profile_ = silhouetteRadii(frame, kSpriteFrame, rows, static_cast<int>(stride), kSpriteFrame * kPixelMetres,
                               rows * kPixelMetres);
  }
  renderer_.setSprites(&sprites_, ++spriteGeneration_);
}

std::string GameArt::rigFileStamp() const {
  if (rigName_.empty()) return {};
  std::error_code ec;
  const auto stamp = [&](const std::string& name) {
    const auto time = std::filesystem::last_write_time(objectsDir_ / (name + ".bbmodel"), ec);
    return ec ? std::string{} : std::format("{}", time.time_since_epoch().count());
  };
  return stamp(rigName_) + "/" + stamp(torchName_);
}

void GameArt::loadRig() {
  rigName_ = playerRig_.getString();
  rig_.reset();
  flatRigs_.clear();
  if (!rigName_.empty()) {
    std::string error;
    rig_ = bxbe::loadRig(objectsDir_ / (rigName_ + ".bbmodel"), rigName_, &error);
    if (!rig_) {
      log::warn("rig {}: {}", rigName_, error);
    } else {
      for (const std::string& w : rig_->warnings) log::warn("rig {}: {}", rigName_, w);
      log::info("rig: {}, {} bones, {} cubes, {} animations", rigName_, rig_->bones.size(), rig_->cubes.size(),
                rig_->animations.size());
    }
  }
  torchName_ = playerTorch_.getString();
  torch_.reset();
  if (rig_ && !torchName_.empty()) {
    std::string error;
    torch_ = bxbe::loadRig(objectsDir_ / (torchName_ + ".bbmodel"), torchName_, &error);
    if (!torch_) log::warn("torch {}: {}", torchName_, error);
  }
  rigStamp_ = rigFileStamp();
  sendSkins();
}

const Rig* GameArt::rig(uint32_t colour) {
  if (!rig_) return nullptr;
  const auto [it, made] = flatRigs_.try_emplace(colour);
  if (made) {
    Rig& flat = it->second = *rig_;
    for (size_t i = 0; i + 3 < flat.rgba.size(); i += 4) {  // its alpha kept: the same shape
      flat.rgba[i] = static_cast<uint8_t>(colour >> 16);
      flat.rgba[i + 1] = static_cast<uint8_t>(colour >> 8);
      flat.rgba[i + 2] = static_cast<uint8_t>(colour);
    }
    flat.normals.clear();
    flat.specular.clear();
    sendSkins();
  }
  return &it->second;
}

void GameArt::sendSkins() {
  std::vector<const Rig*> skins;
  if (rig_) skins.push_back(&*rig_);
  if (torch_) skins.push_back(&*torch_);
  for (const auto& [colour, flat] : flatRigs_) skins.push_back(&flat);
  renderer_.setRigSkins(std::move(skins), ++rigGeneration_);
}

bool GameArt::rigChanged() const {
  return playerRig_.getString() != rigName_ || playerTorch_.getString() != torchName_ ||
         (watching() && rigFileStamp() != rigStamp_);
}

bool GameArt::terrainChanged() const { return folderStamp(terrainDir_) != terrainStamp_; }

bool GameArt::spritesChanged() const {
  const auto dir = playerDir();
  return (dir.empty() ? std::string{} : spriteStamp(dir)) != spriteStamp_;
}

bool GameArt::watching() const { return assetWatch_.getBool(); }

const SpriteAnim* GameArt::anim(const Character& c) const {
  const SpriteAnim* anim = sprites_.anim(animName(c));
  if (!anim) anim = sprites_.anim("walk");
  if (!anim && !sprites_.anims.empty()) anim = &sprites_.anims.front();
  return anim;
}

double GameArt::fps(const SpriteAnim& anim) const { return anim.fps > 0 ? anim.fps : spriteFps_.getFloat(); }

}  // namespace bxbe
