#pragma once

// --- Character sprites: LPC sheets (assets/sprites/character/<name>/standard) ---
//
// The Liberated Pixel Cup layout, read as its generator writes it: one PNG an
// animation (walk.png, idle.png, ...), frames 32 x 32 - two metres at 16
// pixels a metre, so the art's pixels are the world's texels - up to 13
// across, and a row a direction in LPC's order: N (walking away), W, S
// (toward the viewer), E. A one-row sheet (hurt, climb) faces one way.
// An animation's frame count is how many columns hold anything; the feet are
// the lowest solid row of the idle sheet's frames (else the walk's).
//
// Facing is the world's: a character faces N, E, S or W and keeps it when the
// camera turns, so the row shown follows the camera (lpcRow).
//
// Each animation plays at its own rate. animations.json, in the characters
// folder (every character) and in a character's own (overriding it), gives
// frames a second by name: {"idle": 2, "walk": 8}. One it doesn't name takes
// kDefaultAnimFps's rate, else the sprite_fps setting.
#include <cstdint>
#include <filesystem>
#include <string>

#include "engine/world/scale.h"
#include <string_view>
#include <vector>

namespace bxbe {

inline constexpr int kSpriteFrame = 32;                // pixels a side

struct SpriteAnim {
  std::string name;
  int layer = 0;    // in the set's array
  int rows = 0;     // 4 directions, or 1
  int frames = 0;   // columns in use
  double fps = 0;   // frames a second; 0 for the sprite_fps setting
};

// The rates LPC's animations want where no animations.json says: the idle
// breathes slowly. The rest take sprite_fps.
struct AnimFps {
  const char* name;
  double fps;
};
inline constexpr AnimFps kDefaultAnimFps[] = {{"idle", 2}};

struct SpriteSet {
  std::string name;
  int width = 0, height = 0;  // a layer, in pixels: the widest and tallest sheet
  int layers = 0;
  std::vector<uint8_t> rgba;  // layers x width x height x 4, sRGB, rows top-down
  // The same pixels' distance to their frame's silhouette (WebBXB core/cards.js):
  // pixel centre to the nearest solid pixel's, in quarter pixels, 255 that far
  // or more (or none in the frame). The sun's card shadows soften by it.
  std::vector<uint8_t> dist;
  std::vector<SpriteAnim> anims;
  int feetRow = kSpriteFrame;  // pixel rows from a frame's top to under its feet
  float halfWidth = kSpriteFrame / 2.0f;  // half the body's width, in pixels (the contact disc's radius)
  std::vector<std::string> problems;
  const SpriteAnim* anim(std::string_view name) const;
  bool empty() const { return anims.empty(); }
};

// characterDir: assets/sprites/character/<name>; its sheets are in standard/.
SpriteSet loadSpriteSet(const std::filesystem::path& characterDir);
// The files whose changes should reload a character: its folder and the
// shared animations.json.
std::string spriteStamp(const std::filesystem::path& characterDir);

// The LPC row (0 N, 1 W, 2 S, 3 E) that shows a world facing (0 N, 1 E,
// 2 S, 3 W) from a camera turned `turn` quarters (CameraRig::rotationStep).
int lpcRow(int facing, int turn);

}  // namespace bxbe
