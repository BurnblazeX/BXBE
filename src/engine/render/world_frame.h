#pragma once
// --- What a frame draws the world with (TerrainPass::setFrame) and the pieces of it ---
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "engine/mat.h"
#include "engine/render/rigs.h"
#include "engine/render/skylight.h"
#include "engine/vec.h"

namespace bxbe {

// A sprite this frame: its feet, and the frame of its set's sheets.
struct SpriteDraw {
  Vec3 feet;
  int layer = 0, column = 0, row = 0;
  int shadowRow = 0;  // the row the sun sees, for its shadow card
  int facing = -1;    // its world facing, for the rows the lights see (-1: one row)
  bool hidden = false;  // a rig stands there (rigs.h): no card, its boxes cast; only Tier C's cells' reach
};
inline constexpr int kMaxSpriteCards = 64;  // sprites casting shadows in a frame

// The border round a tile (WebBXB render/markers.js): a square ribbon lying
// on the tile's surface, unlit, blended, depth-tested; shaders/marker.slang.
struct TileMarker {
  Vec3 centre;                   // the tile's middle (y unused)
  std::array<double, 8> heights{};  // the surface round it (ground.h outlineHeights)
  double half = 0.7125;          // metres from the middle to the outer edge
  Vec3 colour{0, 0.25, 1};       // linear
  double alpha = 0.8;
};

// The outline round a thing to use (world/interact.h): its cubes (metres)
// drawn again grown by `grow`, last, cut where the camera sees the box
// itself, so only a rim shows round it; unlit, blended, depth-tested;
// shaders/outline.slang. Stacked boxes that fill their bounds are one.
struct ObjectOutline {
  std::vector<std::array<Vec3, 2>> boxes;
  double grow = 0.03;
  Vec3 colour{0, 0.25, 1};  // linear
  double alpha = 0.9;
  Vec3 eye;  // the camera: the rim is cut where its ray meets the box itself
};

// The interiors this frame: the lift mask (world/interior.h's layout: a byte
// a cell, 0..255, then a byte a column, 255 inside), its origin, how dark
// outside goes, and the cells that can lift (for the faces they hide).
struct InteriorFrame {
  std::array<int, 3> origin{};
  double dark = 0;
  const std::vector<uint8_t>* mask = nullptr;
  uint64_t maskRevision = 0;
  bool active = false;        // under a roof (or easing out of one): the room meter runs
  int floorY = 0, roofY = 0;  // the room's block levels, floor in, roof out
  double dt = 0;              // the frame's seconds, for the room meter's ease
  const std::vector<std::array<int, 3>>* liftable = nullptr;
  uint64_t liftableRevision = 0;
};

// What a frame draws the terrain with.
struct TerrainFrame {
  Mat4 viewProjection;
  Vec3 forward{0, -1, 0};  // the camera's settled view direction: the translucent faces' order
  double heading = 0;      // the camera's heading now: the sprites face it
  std::vector<SpriteDraw> sprites;
  std::vector<RigDraw> rigs;  // posed characters (render/rigs.h), their skins setRigSkins's
  std::optional<TileMarker> marker;  // the hover border, when there is one
  std::optional<ObjectOutline> outline;  // round what's in reach to use
  // A clicked walk: its destination tile's border, and the path there as a
  // line on the ground (its points, metres; shaders/path.slang).
  std::optional<TileMarker> goal;
  std::vector<Vec3> pathLine;
  Vec3 pathColour{0.27, 0.79, 0.89};  // pale cyan (8EE6F2), linear
  double pathWidth = 0.08, pathAlpha = 0.85;
  Vec3 sunDir{0, 1, 0};  // toward the sun
  int64_t tick = 0;       // the world's ticks so far: the texel cache's sun fires a ray a tick
  double sun = 1.2;       // the sun's light (WebBXB's DirectionalLight)
  double ambient = 0.6;   // the ambient's (its AmbientLight)
  double skyFloor = 0.1;  // the ambient left where a box sees no sky
  double lampLight = 1.2; // bright light's irradiance (dim is kDimLevel of it)
  double lampLightField = 2.4;  // Tier B's lights' (fieldlamp.slang), at the flame
  int skyView = 0;              // debug: 1 the sky each texel sees, 2 its AO, 3 its lit ground, as grey (texelsun.slang)
  bool skyOcclusion = true;     // Tier B's texel cache: the sky's rays (AO and the sky seen); off, the ambient open
  // Tier B's GI (the `gi` module: shaders/texelgi.slang, gicommon.slang): on, a
  // gain a bounce, its entries lit a frame in so many, and the debug views
  // (1 the bounce on grey, 2 the entries' light).
  bool gi = false;
  double giStrength = 1;
  double giFloor = 0.05;  // the sky's floor with GI on
  int giSlices = 2;
  // The texel cache's relight: a texel lit within this many frames keeps its light
  // (texelcache.slang texelFresh; render/renderer.cpp from texel_relight_ms).
  int relightFrames = 1;
  int giView = 0;
  double giLevelPx = 16;  // gi_level_px: an entry's size on screen past which it goes a level coarser (0: no levels)
  bool giCascades = false;  // gi_cascades (experimental): each level's rays its own interval, the next level's light past it (texelgi.slang)
  // Tier B's PBR (the `pbr` module: shaders/pbr.slang, LabPBR's _n, _s and _a):
  // on, and its debug view (1 the normals, 2 the specular: F0 red, alpha
  // green, metal blue; 3 what the specular adds alone; 4 the mirror light alone, the texel cache's).
  bool pbr = false;
  int pbrView = 0;
  int glassView = 0;  // glass_view: 1 path, 2 thickness, 3 through, 4 reflect (texelgi.slang glassMain), 5 sun (blendMain)
  bool boxLight = true;   // off: the sun unshadowed, the sky open
  bool voxelAO = true;    // the corners' Grid AO (Tier C)
  SkyFrame sky;                // the sky's light, its view and the aerial (render/skylight.h)
  Vec3 eye;                    // the camera, metres (the aerial perspective)
  Vec3 wind{1, 0, 0};          // the way the wind blows (xz, unit) ...
  double windStrength = 1;     // ... and how hard (world.h World::Wind)
  std::optional<Vec3> focus;   // the player, where the trees' crowns thin round the view of them
};

}  // namespace bxbe
