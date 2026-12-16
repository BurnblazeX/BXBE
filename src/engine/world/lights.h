#pragma once

// --- Lights: point sources with D&D's bright and dim light ---
//
// A light lights what it can see in two bands, as D&D 5e has it: BRIGHT out
// to its bright radius, then DIM to its full reach, then nothing; where
// lights overlap, the brightest wins (D&D doesn't add them up). A tile is 5
// feet, so a torch's 20 feet bright and 20 more dim are 4 tiles and 8 (6 m
// and 12 m). The rules (levelAt) take the bands as they are; drawn
// (drawnAt), bright blends into dim across the bright radius and the light
// fades out over the last of its reach, never past it.
//
// The box light (render/boxlight.h) walks from each surface cell to every
// light in reach: a solid cell between them shadows it, glass tints it. The
// distance is straight-line, from the light to the cell's centre.
//
// A light can be CARRIED: the player's torch (T) goes where they go, held
// out ahead of them the way they face and to their right hand (WebBXB held it
// toward the camera whichever way Bob faced), clear of their own card, so
// their shadow falls behind them; a rig's held torch puts it at its flame. It
// moves once it's gone a millimetre (kMoveStep: a held torch's hand casts its
// shadow every frame, so a light left a texel behind its flame put the hand's
// shadow out of step as he eased into the idle), and the box light walks to it again only
// once it's gone a light cell (kWalkStep; walkRevision): a walk is the
// expensive part (1.4 ms a frame on the test phone at a texel).
//
// Placed lights (`torch <x> <z>`) aren't saved with the zone yet. Torches have
// no model yet; their art is the user's to make.
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "engine/vec.h"
#include "engine/world/grid.h"
#include "engine/world/world.h"

namespace bxbe {

inline constexpr double kFeetPerTile = 5;
inline constexpr double kMetresPerFoot = 1.5 / kFeetPerTile;  // BoxBlade's 5 ft square: physical, whatever the block
// A light's level at a point: what D&D calls it.
enum class LightLevel { Dark, Dim, Bright };
inline constexpr double kDimLevel = 0.5;  // dim light's share of bright, drawn
inline constexpr double kBandBlendFeet = 5;  // drawn: bright to dim over this, centred on the bright radius
inline constexpr double kEdgeFadeFeet = 5;   // drawn: out to nothing over this, ending at the reach

struct Light {
  Vec3 at;                  // world metres
  Vec3 colour{1, 1, 1};     // linear
  double brightFeet = 20;   // bright light out to here
  double reachFeet = 40;    // then dim light out to here
  double radius = 0.1;      // the flame's, metres: Tier B's shadows' penumbra (shaders/fieldlamp.slang)
  Cell tile{};              // the tile it was placed on
  std::string kind = "torch";
  std::optional<std::array<int, 3>> grid;  // the world Grid cell it was put in (the light tool's), else on its tile

  double brightMetres() const { return brightFeet * kMetresPerFoot; }
  double reachMetres() const { return reachFeet * kMetresPerFoot; }
  // The level at distance d (metres), unshadowed.
  LightLevel levelAt(double d) const {
    return d <= brightMetres() ? LightLevel::Bright : d <= reachMetres() ? LightLevel::Dim : LightLevel::Dark;
  }
  // How much of it is drawn at distance d (metres): 1 bright, kDimLevel dim, blended between and faded out
  // (shaders/lampcommon.slang lampBand).
  double drawnAt(double d) const;
};

// F8A018, the torch's flame, as linear light.
Vec3 torchColour();
// A torch standing on the tile: its flame a metre over the tile's surface.
Light torchOn(const World& world, const Cell& tile);
// A torch held by someone standing at feet, facing a world facing (character.h:
// 0 north, 1 east, 2 south, 3 west). WebBXB's hold: 1.5 m up, 0.4 ahead, 0.3 to the side.
inline constexpr double kHeldHeight = 1.5, kHeldForward = 0.4, kHeldSide = 0.3;
Light torchHeld(const Vec3& feet, int facing);
inline constexpr double kMoveStep = 0.001;  // how far a carried light goes before it's moved
inline constexpr double kWalkStep = 0.25;      // a light cell: before the box light walks to it again

class Lights {
 public:
  static constexpr size_t kMax = 256;  // what the box light takes

  // Places one (false when full).
  bool add(const Light& light);
  // Takes away the one placed on the tile; false when there's none.
  bool removeOn(const Cell& tile);
  const Light* on(const Cell& tile) const;
  // Takes away the ones placed on tiles (not the carried one, nor the Grid's).
  void clear();
  // The ones placed in Grid cells (Light::grid; engine/tools/light_tool.h), one
  // a cell: put there, or in place of the one there (false when full); the
  // one there; taken away (false when there's none); all of them.
  bool put(const Light& light);
  const Light* in(const std::array<int, 3>& cell) const;
  bool removeIn(const std::array<int, 3>& cell);
  void clearGrid();
  // The carried light: none, or where it is now (moved once it's gone kMoveStep).
  void setCarried(const std::optional<Light>& light);
  const Light* carried() const { return carried_ ? &lights_.back() : nullptr; }
  // The lights placed models give (world/model.h), replacing the last ones.
  void setModelLights(std::vector<Light> lights);
  // Every light: the placed ones, the models', then the carried one.
  const std::vector<Light>& all() const { return lights_; }
  bool empty() const { return lights_.empty(); }
  // Changes with every light added, taken away or moved.
  uint64_t revision() const { return revision_; }
  // Changes with every light added or taken away, and the carried one moving kWalkStep.
  uint64_t walkRevision() const { return walkRevision_; }
  // Changes with the others only: the carried one lit, moved or put out leaves it.
  uint64_t fixedRevision() const { return fixedRevision_; }

 private:
  void refresh();
  void placedChanged();
  std::vector<Light> placed_, models_, lights_;
  std::optional<Light> carried_;
  uint64_t revision_ = 0, walkRevision_ = 0, fixedRevision_ = 0;
  Vec3 walkedAt_;  // the carried light, when walkRevision_ last changed for it
};

const char* levelName(LightLevel level);

}  // namespace bxbe
