#pragma once

// --- The field: what Tier B's rays march (plan §3.4) ---
//
// Occupancy, not a distance field: a voxel is solid or it isn't, at the
// world scale's field density (scale.h: BoxBlade's 24 a block, 6.25 cm). Its
// geometry is what the blocks' opaque parts take (block.h partBoxes: a
// slope's twelve steps, steps by the step) and the placed models' solid
// cubes; a voxel is solid when its centre is inside one. Leaves are a mask
// of Grid cells a tile: a march through one is dimmed (kLeafPass a box light
// cell), not stopped. Glass and translucent parts are another (glass is
// built of Grid cells: full, slab, pane): a march through it is tinted as
// WebBXB's (glass.js): the colour of the texel it came in by (the face it
// crossed, at the point it did) to the power of the blocks it goes through
// in it (Beer-Lambert), times the two faces' Fresnel loss at that angle. A
// pane is glass entered from outside glass. Each glass material keeps its six
// faces' images in the glass pool (kTextureTexels square each, linear RGB8,
// laid out by the face's tangents as the terrain mesh lays its texels), white
// where it's clear; without art, white. Its solid texels (textures.h
// kSolidAlpha: a stained window's frame) are kGlassSolidTexel: a pane entered
// through one lets nothing through, and a march asked to (glassStops: rays
// that bring back what they meet, GI's and the reflections') stops there, a
// hit on the glass's cell, whose surface (the cell map) is its material's.
// Caustics (WebBXB's): a sun or light march through glass is brightened or
// dimmed by 1 + strength x the metres from the ray's start to the pane x the
// divergence of the entry texel's normal map (its neighbours'), within
// kCausticLow-kCausticHigh: a bump focuses, flat glass casts none.
//
// Stored as a shallow brick map: a tile (block) is n x n x n BRICKS of b x b x b
// voxels (n b = the field density, b at most 8: 3 of 8 at 24, one a Grid
// cell; 2 of 8 at 16; 2 of 6 at 12). A tile's entry is its first brick in the
// pool, then two masks of n³ bits: the bricks stored (some voxels solid),
// the bricks full (every voxel solid, nothing stored); then the Grid cells
// holding leaves, a bit each (block.h cellAt), and those holding glass; then
// the glass's images (its material's number + 1 in the glass pool; 0 none:
// white; with kGlassMapBit, a cell map's word + 1 in the surface pool, a u16
// a Grid cell: each glass cell's material's); after the band's words (below), the albedos GI's surface cache
// lights a face with (texelgi.slang): its block's material's slot in the
// surface pool (its record's word + 1; 0 none) and the mean of its models'
// textures (linear RGB8, the top byte 1; 0 none), its leaves'; then its Grid
// cells' surfaces: 0 when its opaque parts are one material and it has no
// model cubes (the block's slot stands for every cell), else a cell map's
// word + 1 in the surface pool (a u16 a Grid cell, cellAt order: its part's
// material's slot, a glass cell its glass's; 0 none: air, leaves or a model's cube). The surface
// pool: a material's record is kSurfaceWords, its six faces' mean albedo
// (linear RGB8, kKnownAlbedo set) then its six faces' art layers (u16 each,
// TerrainArt::layerFor: a reflection's texel, texelgi.slang reflectMain);
// cell maps, shared by tiles alike, go in after. Only added to. A brick is 16 u32s,
// b³ bits used, voxel (x, y, z) bit x + b (y + b z). An empty tile's masks are
// zero; a tile of full blocks stores nothing.
//
// The distance band (field_band.cpp), for the sun's cone (WebBXB's
// min(d / (R t))): every brick that isn't full and is within kFieldBand
// voxels of a solid one keeps each voxel's distance to the nearest solid
// voxel (centre to centre, in voxels, 4 bits: kFieldBand means that far or
// more). A tile's entry ends with its first band brick in the distance pool
// and a mask of its bricks in the band. Worked out on the CPU, a tile at a
// time with a halo of the band (a separable distance transform), across threads.
//
// Each tile column keeps its top: the highest tile with anything in it
// (-1 for none), and each group of kFieldGroup x kFieldGroup columns the
// highest of theirs. Above a group's top a march leaves the group in one
// step; above a column's, the column.
//
// The march (marchField; shaders/fieldcommon.slang is the same, line for
// line) steps the ray across what it meets: an empty tile in one step, an
// empty brick in one, a stored brick voxel by voxel, ending at the first
// solid voxel (a full brick's first). Each step leaves a box: to the first
// voxel past it, the other axes' voxels where the ray is then.
//
// The field covers the box light's window (boxlight.h BoxRegion, kBoxLight-
// MaxBlocks round the player): built whole when the window moves, the world
// loads or the models change much; an edit rebuilds only its tiles' bricks
// (into their old place if they fit, else at the pool's end).
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/render/boxlight.h"
#include "engine/vec.h"
#include "engine/world/model.h"

namespace bxbe {

class World;

struct FieldLayout {
  int voxels = 24;  // along a tile
  int brick = 8;    // along a brick, in voxels
  int bricks = 3;   // along a tile, in bricks
  int words = 1;    // u32s of a tile's brick mask
  int leafWords = 1;  // u32s of a tile's leaf mask, and of its glass mask (a bit a Grid cell)
  int stride() const { return 7 + 3 * words + 2 * leafWords; }  // u32s of a tile's entry
  // Where in an entry: the leaf mask, the glass mask, the glass's image, the first band brick, the band mask.
  int leafAt() const { return 1 + 2 * words; }
  int glassAt() const { return 1 + 2 * words + leafWords; }
  int imageAt() const { return 1 + 2 * words + 2 * leafWords; }
  int distFirstAt() const { return 2 + 2 * words + 2 * leafWords; }
  int distMaskAt() const { return 3 + 2 * words + 2 * leafWords; }
  int albedoAt() const { return 3 + 3 * words + 2 * leafWords; }  // the block's albedos, the models', the leaves'
  int cellsAt() const { return 6 + 3 * words + 2 * leafWords; }   // its Grid cells' surfaces
  int tileBricks() const { return bricks * bricks * bricks; }
  double voxelMetres() const;
};
// The fewest bricks along a tile that are whole voxels and at most 8 of them.
FieldLayout fieldLayout(int voxels);
FieldLayout fieldLayout();  // the world scale's

inline constexpr int kBrickWords = 16;
inline constexpr int kFieldGroup = 4;
inline constexpr int kFieldBand = 15;  // voxels: the distance band's reach (about a metre at 24)
// The cone's penumbra at its widest, metres (WebBXB's SUN_PENUMBRA_CAP): past
// where R t outgrows the band it stays this wide, rather than the shadow going
// hard (and narrower) there. Never more than the band less a voxel, or open
// air (a band distance of kFieldBand) would read as half shadowed.
inline constexpr double kSunPenumbraCap = 0.75;
double sunPenumbraCapVoxels(double voxelMetres);
inline constexpr int kDistWords = 64;  // u32s of a band brick: 4 bits a voxel  // tile columns a side of a group (its top skips them together)  // u32s of a brick: 512 bits
inline constexpr uint32_t kNoBricks = 0xFFFFFFFF;
inline constexpr uint32_t kKnownAlbedo = 0x01000000;  // an albedo word's top byte: set
// A glass image's texel: linear RGB8, and in its top byte its normal map's
// divergence (signed, kGlassDivScale a unit: the caustics) or kGlassSolidTexel's.
inline constexpr uint32_t kGlassSolidTexel = 0x80000000;  // solid (its RGB 0): the top byte 0x80 alone
inline constexpr double kGlassDivScale = 63;
inline constexpr double kCausticLow = 0.25, kCausticHigh = 2;  // the caustics' range (WebBXB's 0.25-3: 2 fits the kept tints)
inline bool glassTexelSolid(uint32_t c) { return (c >> 24) == 0x80u; }
inline double glassTexelDiv(uint32_t c) { return glassTexelSolid(c) ? 0 : static_cast<int8_t>(c >> 24) / kGlassDivScale; }
inline constexpr uint32_t kGlassMapBit = 0x80000000;      // a tile's glass images word: a cell map's
inline constexpr int kSurfaceWords = 9;  // a material's record in the surface pool: six albedos, six u16 layers
// How much light a metre of leaves lets through, as exp(-k metres): kLeafPass a box light cell.
double leafExtinction();

class Field {
 public:
  FieldLayout layout;
  BoxRegion region;  // its n is the layout's voxels
  std::vector<uint32_t> tiles;   // stride() u32s a tile, in region.block order
  std::vector<uint32_t> bricks;  // kBrickWords a brick
  std::vector<int32_t> tops;     // a tile column's top (local tile y, -1 empty), x fastest
  std::vector<int32_t> groupTops;  // a group's: the highest of its columns', x fastest
  int groupsX() const { return (region.size[0] + kFieldGroup - 1) / kFieldGroup; }
  int groupsZ() const { return (region.size[2] + kFieldGroup - 1) / kFieldGroup; }
  void findGroupTop(int gx, int gz);
  uint32_t leaked = 0;           // bricks no tile points at (left by edits)
  std::vector<uint32_t> dists;   // the band's bricks, kDistWords each
  uint32_t distLeaked = 0;
  // Local voxel (x, y, z)'s distance to the nearest solid voxel, 0 to
  // kFieldBand (that or more: off the band, or off the region).
  int distance(int x, int y, int z) const;
  // The band and its distances for tiles lo .. hi (local, inclusive), from the bricks as they are.
  // reuse: the field this one moved from, of the same blocks and models:
  // tiles a tile in from its sides take its band as it was (their halo's the same).
  void buildBand(const std::array<int, 3>& lo, const std::array<int, 3>& hi, const Field* reuse = nullptr);
  uint32_t bandReused = 0;  // tiles whose band the last build took from the field it moved from
  bool band = true;  // the band is made (Tier A's shaders don't read it: no cone is marched there)
  uint32_t bandBricks() const { return static_cast<uint32_t>(dists.size() / kDistWords) - distLeaked; }
  double ms = 0;                 // how long the last build or update took

  std::array<int, 3> dims() const;  // in voxels
  // The metres of local voxel (0, 0, 0)'s low corner.
  Vec3 origin() const;
  // Local voxel (x, y, z); off the region is air.
  bool solid(int x, int y, int z) const;
  uint32_t storedBricks() const { return static_cast<uint32_t>(bricks.size() / kBrickWords) - leaked; }
  uint32_t fullBricks() const;
  uint32_t usedTiles() const;  // with any solid voxel, leaf or glass
  bool leafy(int x, int y, int z) const;  // local voxel: in a Grid cell of leaves
  bool glassy(int x, int y, int z) const;  // local voxel: in a Grid cell of glass
  std::vector<uint32_t> glass;   // the glass materials' images, imageWords() each
  std::vector<uint32_t> glassSlots;  // by material: its number + 1 in glass (0 white), UINT32_MAX not looked at yet
  bool hasGlass = false;         // a glass cell somewhere (the march reads its tints)
  uint32_t glassImages() const { return static_cast<uint32_t>(glass.size() / imageWords()); }
  static size_t imageWords();    // a material's: six faces of kTextureTexels² u32s (linear RGB8)
  // Material m's images' word, made from the art the first time (0: white, or no art).
  uint32_t glassSlot(MaterialId m, const TerrainArt* art);
  std::vector<uint32_t> albedos;      // the surface pool: materials' records (kSurfaceWords) and cell maps
  std::vector<uint32_t> albedoSlots;  // by material: its record's word + 1 in albedos, UINT32_MAX not looked at yet
  // Material m's record's word + 1, made from the art the first time (0: no art; the surface cache takes grey).
  uint32_t albedoSlot(MaterialId m, const TerrainArt* art);
  // A cell map's word + 1 in the pool (a u16 a Grid cell), one made for each different map.
  uint32_t cellMap(std::span<const uint16_t> cells);
  std::unordered_map<std::string, uint32_t> cellMaps;  // a map's bytes: its word + 1
  void findTop(int lx, int lz);           // a column's top worked out again
};

// A march's end, in local voxels: t along dir (in voxels when dir is unit),
// the voxel hit, the axis of the face it came in through (-1: it started in it).
struct FieldHit {
  bool hit = false;
  double t = 0;
  std::array<int, 3> voxel{};
  int axis = -1;
  int steps = 0;
  double pass = 1;  // what the leaves crossed let through (on a hit, those before it)
  Vec3 tint{1, 1, 1};  // what the glass crossed let through
  double vis = 1;   // the cone's: min (d - 1/2) / (R t) over the band's voxels it crossed
  double visT = 1e30;  // the t it was least at (the blocker, for the penumbra's width there); at a hit, t
};
// From o (local voxels) along dir (unit), at most maxT along it and maxSteps
// steps. coneR: the cone's radius a voxel along (tan of its half angle); 0
// marches the ray alone. The cone reads the band's voxels it crosses while
// R t is inside the band. caustics: their strength (glass_caustics) on a sun
// or light's march; 0 none. glassStops: a pane entered through a solid texel is
// a hit (else it lets nothing through and the march ends there, unhit).
FieldHit marchField(const Field& f, const Vec3& o, const Vec3& dir, double maxT, int maxSteps = 4096, double coneR = 0,
                    bool glassStops = false, double caustics = 0);
// What a march makes of the leaves and glass along a ray, from the faces
// where the ray goes from one kind of Grid cell to another (none, leaves,
// glass) met in order (t, the face's axis), up to end (a solid hit's t, or
// where the ray stops): Tier A's ray query finds those faces (render/rt_scene.h).
// The leaves' pass, the glass's tint (a pane entered: its texel's tint and
// Fresnel loss, caustics), a pane entered through a solid texel a hit with
// glassStops. False: the march would stop there (h holds what it would);
// true: h has the pass and tint up to end. A start in leaves or glass is a
// face at t 0 with axis -1.
bool marchSeeThrough(const Field& f, const Vec3& o, const Vec3& dir, std::span<const std::pair<double, int>> faces,
                     double end, bool glassStops, double caustics, FieldHit& h);
// The same walk a voxel at a time, reading solid(): the reference marchField skips through.
FieldHit marchFieldPlain(const Field& f, const Vec3& o, const Vec3& dir, double maxT, int maxSteps = 1 << 20,
                         bool glassStops = false, double caustics = 0);

// The walk through glass (shaders/fieldcommon.slang fieldGlassWalk, line for
// line; WebBXB boxgrid.js walkThroughGlass): from o (local voxels, in a glass
// cell) along dir (unit, refracted in), Grid cell to Grid cell while they're
// glass. Leaving one for a cell that isn't: the texel of the face it would
// leave by solid ends it there (Frame); else it refracts out (ior, glass to
// air), less that face's Fresnel (f0, Schlick on the air side's angle), or
// past the critical angle reflects back in, up to kGlassBounces times (more:
// Trapped). At most kGlassWalkCells cells.
inline constexpr int kGlassWalkCells = 32;
inline constexpr int kGlassBounces = 4;
struct GlassWalk {
  enum End { Out, Frame, Trapped } end = Trapped;
  Vec3 p;           // where it ended (on the face it left by)
  Vec3 dir;         // its way out, refracted; else the way it was going
  int axis = 0;     // the face's axis
  Vec3 nOut;        // the face's outward normal
  double len = 0;   // voxels walked in the glass
  double pass = 1;  // what the face it left by let through (1 - F)
  int bounces = 0;
};
GlassWalk glassWalk(const Field& f, const Vec3& o, const Vec3& dir, double ior, double f0);

// The world's field: in the region given, else the box light's (round centre,
// block x z). art: the glass's colours; without it, glass is white.
// band false: no distance band (Field::band), nor in its edits.
Field buildField(const World& world, const std::vector<ModelBox>& models, const BoxRegion& region,
                 const TerrainArt* art = nullptr, const Field* reuse = nullptr, bool band = true);
Field buildField(const World& world, const std::vector<ModelBox>& models, const std::array<int, 2>* centre = nullptr,
                 const TerrainArt* art = nullptr);
// The tiles given (world block coordinates) built again from the world as it
// is now. false, and f untouched, when one is outside the region's inside
// (the region would grow: build it whole).
bool updateField(Field& f, const World& world, const std::vector<ModelBox>& models,
                 std::span<const std::array<int, 3>> tiles, const TerrainArt* art = nullptr);
// The tiles the cubes that are in one list but not the other reach into
// (solid cubes and leaf cells: what the field takes).
std::vector<std::array<int, 3>> modelTilesChanged(const std::vector<ModelBox>& before,
                                                  const std::vector<ModelBox>& after);
// "field: 96 x 9 x 96 tiles (24 voxels, bricks 3 x 8), 3021 used, 1402 bricks stored, 50112 full; 1.2 MB; built in 8.1 ms"
std::string fieldSummary(const Field& f);

}  // namespace bxbe
