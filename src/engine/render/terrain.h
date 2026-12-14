#pragma once

// --- The terrain pass: the world's blocks, drawn (Tier C) ---
//
// The terrain mesh (terrain_mesh.h) in one vertex and index buffer, rebuilt
// when the world or its art changes, drawn into the scene image with a depth
// buffer of its own (reversed Z). Each face shows its material's art
// (render/textures.h) at the texel, white where there's none. Its light is
// WebBXB's basic material: the ambient darkened by the voxel AO and the box
// light's sky, the sun by N.L and the box light's shadow, both irradiance /
// pi as three.js counts it.
//
// Four draws in one render pass: the solid and cut-out faces; the sprites
// (camera-facing cards, render/sprites.h), cut out, lit by the box light at
// their feet; the hover border (TileMarker), blended over the ground; then
// the translucent faces, blended, farthest first along the camera's settled
// view (re-sorted when it turns), so glass tints the border behind it.
//
// Sprites cast sun shadows through cards (WebBXB gpu/cards.js): each stands
// upright at the sprite's feet turned to face the sun, showing the frame the
// sun sees (shadowRow), and a face's sun is tested against every card at its
// texel. A hard silhouette in whole texels, moving with the sprite every
// frame; the cards go up with an inline buffer update before the pass.
//
// The cloud spells' smoke (world/smoke.h; terrain_smoke.cpp): each cloud's
// cells go up to an atlas slot when they change, the cubes that can be seen to
// a list. The sun's walks march the smoke (rerun while a cloud rolls out), so
// the ground and sprites under it are in its shadow; a kernel lights each cube
// from the box light's walks (Tier B: through the field, smokefield.slang); the cubes are drawn after the
// sprites (shaders/smoke.slang, smokecommon.slang).
//
// Interiors (world/interior.h; terrain_interior.cpp): a mask round the player
// says how far each cell is lifted (the terrain's vertices shrink lifted
// blocks into their centres) and which columns are inside the building
// (outside darkens). The faces a lifted block hid are a small mesh of their
// own, rebuilt when the cells that can lift change.
//
// The box light (render/boxlight.h): rebuilt with the mesh, its masks and
// surface cells go up to the GPU, where two kernels walk them - the sky's
// when the world changes, the sun's when it has turned a hundredth of a
// radian - into the bricks of one 3D texture the fragment reads filtered.
// Only the blocks with surface cells have a brick: their n x n x n cells
// with a cell of their neighbours' all round, so the filter never needs
// another brick. A buffer holds each block's brick.
//
// The texel cache (Tier B, terrain_cache.cpp, shaders/texelcache.slang): the
// visible-texel table. A key pass writes each pixel's texel key and depth, a
// kernel lists each texel once in a table, a shade pass has each texel's
// claiming pixel shade it, and the main pass (loading that depth) reads each
// pixel's colour from its slot.
//
// The lights (world/lights.h): a third kernel walks every surface cell to
// the lights in reach when they or the world change, into a texture laid out
// as the box light's (made full size once there's a light; a texel until
// then), read with it.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <map>
#include <memory>
#include <cstdint>
#include <functional>
#include <future>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/mat.h"
#include "engine/render/boxlight.h"
#include "engine/render/terrain_mesh.h"
#include "engine/render/image_array.h"
#include "engine/render/mirrors.h"
#include "engine/render/rigs.h"
#include "engine/render/skylight.h"
#include "engine/vec.h"
#include "engine/world/lights.h"

namespace bxbe {

class Gpu;
class PipelineCache;
class ShaderLibrary;
class World;
class SmokeClouds;
class Lights;
class ModelLibrary;
struct ModelPlacements;
struct TerrainArt;
struct SpriteSet;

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

class TerrainPass {
 public:
  bool create(Gpu& gpu);
  void destroy();
  // Built beside the old one: a shader that fails keeps the last good pipeline.
  bool buildPipeline(const ShaderLibrary& shaders, const PipelineCache& cache);
  // The scene image to draw into, at its size.
  bool resize(VkExtent2D extent, VkImageView scene);

  void setWorld(const World* world) { world_ = world; }
  void setFrame(const TerrainFrame& frame) { frame_ = frame; }
  // The art, and a count that changes when it does (a reload); null for none.
  void setArt(const TerrainArt* art, uint64_t generation) { art_ = art, artGeneration_ = generation; }
  void setSprites(const SpriteSet* set, uint64_t generation) { sprites_ = set, spriteGeneration_ = generation; }
  // The rigs whose textures the frame's rigs draw from, a layer each (a rig not
  // in it isn't drawn), and a count that changes when they do.
  void setRigSkins(std::vector<const Rig*> rigs, uint64_t generation) { rigSkins_ = std::move(rigs), rigGeneration_ = generation; }
  // The clouds, and the smoke's clock now (seconds); null for none.
  void setSmoke(const SmokeClouds* smoke, double now) { smoke_ = smoke, smokeNow_ = now; }
  void setInterior(const InteriorFrame& interior) { interior_ = interior; }
  void setLights(const Lights* lights) { lights_ = lights; }
  // The placed models and the library they come from (world/model.h); null for none.
  void setModels(const ModelPlacements* placed, const ModelLibrary* library) { models_ = placed, library_ = library; }
  uint32_t modelFaces() const { return modelQuadCount_; }
  // For measuring: walks again every frame, 1 the sun's, 2 the sky's too (gpuprofile's terrain then includes them).
  void setWalkEveryFrame(int which) { walkEveryFrame_ = which; }
  // For profiling: parts of the shading left out (shaders/terrain.slang kSkip*).
  void setSkip(uint32_t mask) { skip_ = mask; }
  // glass_glare (WebBXB's): 0 glass throws no mirror light, 1 off its front face, 2 off its back face too.
  void setGlassGlare(int glare);
  // glass_layers (1 or 2: glass seen through glass refracted too) and glass_dispersion (WebBXB's).
  void setGlassView(int layers, bool dispersion) { glassLayers_ = layers, glassDispersion_ = dispersion; }
  void setReflectRough(bool on) { reflectLobe_ = on; }
  // Tier B's field (render/field_pass.h): its two buffers, the sun marched
  // through them; null for the box light's sun. The pipelines are built again
  // when it turns on or off.
  void setField(VkBuffer tiles, VkBuffer bricks);
  // Tier A: the field's scene (render/rt_pass.h), binding 39 of the draws' and kernels' sets.
  void setScene(VkAccelerationStructureKHR tlas);
  // Tier B (the fieldsun module on): no box light, a stand-in (stubBoxLight); set before update().
  void setNoBoxLight(bool on) { noBoxLight_ = on; }
  // FieldPass::changes: the lights' shadows cached in the texel cache marched again when it moves.
  void setFieldChanges(uint64_t changes) { fieldChanges_ = changes; }
  // The field's window, metres (min xyz, max xyz): the mirrors packed are those in it.
  void setFieldBox(const std::array<double, 6>& box) { fieldBox_ = box; }
  std::string mirrorStats() const;  // the mirror light: rectangles, packed, texels
  // What the field's edits redid (FieldPass::takeEdits), for the sun store: till the next frame's sun.
  void addFieldEdits(bool whole, const std::vector<std::array<int, 6>>& boxes) {
    fieldWhole_ = fieldWhole_ || whole;
    fieldBoxes_.insert(fieldBoxes_.end(), boxes.begin(), boxes.end());
  }
  // The texel cache (Tier B's `texelcache`): on or off.
  void setTexelCache(bool on);
  std::string cacheSummary() const;
  std::string giSummary() const;  // GI's surface cache: entries, lit, asks that ran out, its time
  // Tier B's far sun shadow (terrain_sunmap.cpp): side -1 off, 0 one hard
  // tap, else the softening grid's widest (4, 6, 8); reach, metres the
  // field's march goes before the map takes over.
  void setSunMap(int side);
  // The texel cache's budgets: a stale texel's sun marched again, and a
  // texel's sky rays fired, a frame in so many (texelsun.slang).
  void setTexelSlices(int sun, int sky) { sunSlices_ = sun, skySlices_ = sky; }
  std::string sunMapSummary() const;
  // Before recording: remeshes and uploads if the world changed.
  void update();
  void record(VkCommandBuffer cmd, VkExtent2D extent);

  size_t triangles() const { return indexCount_ / 3; }
  // Smoke cubes listed to draw.
  uint32_t smokeCubes() const { return smokeCount_; }
  // "box light: 285 x 120 x 177 boxes (23.9 MB), 75601 surface cells, ..."
  std::string boxLightStats() const;

 private:
  void freeTarget();
  void writeField();
  void writeLampSet();  // the texel cache's lamp kernel: the lights, cards, sheets' distances
  bool createCachePass();
  bool makeCacheTarget(VkExtent2D extent);
  bool makeKeyFramebuffer();
  bool buildInsertPipeline(const ShaderLibrary& shaders, const PipelineCache& cache);
  void destroyCache();
  void recordCache(VkCommandBuffer cmd, VkExtent2D extent, const void* push, uint32_t pushSize, VkShaderStageFlags stages);
  void beginSteps(VkCommandBuffer cmd);
  void endSteps(VkCommandBuffer cmd);
  void freeCacheTarget();
  void updateCacheTarget();
  void freeMesh();
  bool createSunMap();
  bool makeSunMapImage(uint32_t size);
  void freeSunMapImage();
  void destroySunMap();
  void writeSunMap();
  void recordSunMap(VkCommandBuffer cmd);
  void freeLight();
  bool buildLight();
  // A build made the light's: uploaded, and walked. carry: a moved window, the
  // old light's cells it shares copied across (recordCarry) and the rest
  // walked over frames.
  // What a moved window's build thread works out besides the build, so the
  // install has less to do on the main thread: the carry from the build it
  // started from (taken only if that's still the one installed), and the walks' tables.
  // A moved window's buffers and images, made (and the buffers filled) on
  // its thread (4.5 ms of uploads and 3-4 ms of image allocations on the
  // main thread otherwise); freed if not taken.
  struct PreBuffers {
    enum { Block, Cell, Sky, Brick, Solid, GlassAt, Tints, Carded, SunWalked, LampWalked, Pairs, Runs, kCount };
    enum { Light, Tint, Lamp, kImages };
    VmaAllocator allocator = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    std::array<VkBuffer, kCount> buffer{};
    std::array<VmaAllocation, kCount> memory{};
    std::array<VkImage, kImages> image{};
    std::array<VmaAllocation, kImages> imageMemory{};
    std::array<VkImageView, kImages> view{};
    std::array<VkExtent3D, kImages> extent{};
    PreBuffers() = default;
    PreBuffers(const PreBuffers&) = delete;
    PreBuffers& operator=(const PreBuffers&) = delete;
    PreBuffers(PreBuffers&& o) noexcept { *this = std::move(o); }
    PreBuffers& operator=(PreBuffers&& o) noexcept {
      if (this != &o) {
        release();
        allocator = o.allocator, device = o.device, buffer = o.buffer, memory = o.memory;
        image = o.image, imageMemory = o.imageMemory, view = o.view, extent = o.extent;
        o.buffer.fill(VK_NULL_HANDLE);
        o.image.fill(VK_NULL_HANDLE);
        o.view.fill(VK_NULL_HANDLE);
      }
      return *this;
    }
    ~PreBuffers() { release(); }
    void release() {
      for (int i = 0; i < kCount; ++i) {
        if (buffer[i]) vmaDestroyBuffer(allocator, buffer[i], memory[i]);
      }
      for (int i = 0; i < kImages; ++i) {
        if (view[i]) vkDestroyImageView(device, view[i], nullptr);
        if (image[i]) vmaDestroyImage(allocator, image[i], imageMemory[i]);
      }
      buffer.fill(VK_NULL_HANDLE);
      image.fill(VK_NULL_HANDLE);
      view.fill(VK_NULL_HANDLE);
    }
    bool take(int i, VkBuffer* b, VmaAllocation* m) {
      if (!buffer[i]) return false;
      *b = buffer[i], *m = memory[i];
      buffer[i] = VK_NULL_HANDLE;
      return true;
    }
    // Only one made the size wanted.
    bool takeImage(int i, VkExtent3D want, VkImage* im, VmaAllocation* m, VkImageView* v) {
      if (!image[i] || !view[i] || extent[i].width != want.width || extent[i].height != want.height ||
          extent[i].depth != want.depth) {
        return false;
      }
      *im = image[i], *m = imageMemory[i], *v = view[i];
      image[i] = VK_NULL_HANDLE;
      view[i] = VK_NULL_HANDLE;
      return true;
    }
  };
  struct LightPrep {
    std::shared_ptr<const BoxLightBuild> from;
    std::optional<BoxCarry> carry;
    std::vector<uint32_t> solidBits, zStarts;
    PreBuffers made;
  };
  bool installLight(BoxLightBuild b, uint64_t revision, bool carry, LightPrep* prep = nullptr);
  void recordCarry(VkCommandBuffer cmd);
  void freeCarry();
  // The window moved when the player nears its side: a build started off the
  // main thread, or one finished taken up.
  void moveWindow(uint64_t revision);
  void recordWalks(VkCommandBuffer cmd);
  void uploadArt();
  bool createFlatMaps(Gpu& gpu);
  void uploadSprites();
  // terrain_rigs.cpp: the skins, and this frame's posed faces into rigFaces_.
  bool createRigs(Gpu& gpu);
  void destroyRigs();
  void uploadRigSkins();
  void recordRigFaces(VkCommandBuffer cmd);
  void recordRigLight(VkCommandBuffer cmd, const void* push, uint32_t pushSize);
  void finishRigLight(VkCommandBuffer cmd);  // its light ready for the main pass's fragments and the kernels
  void sortBlend();
  void sortModelBlend();  // the translucent model faces, farthest first, into their buffer
  void writeImages();
  // terrain_sky.cpp: the sky's parameters (binding 19), its view (20), its draw.
  bool createSky();
  void destroySky();
  void recordSkyUploads(VkCommandBuffer cmd);
  void recordSkyDraw(VkCommandBuffer cmd);
  // terrain_smoke.cpp
  bool createSmoke();
  void destroySmoke();
  bool growSmoke(uint32_t cubes);
  void recordSmokeUploads(VkCommandBuffer cmd);
  void recordSmokeLight(VkCommandBuffer cmd, bool full);
  void recordSmokeField(VkCommandBuffer cmd, bool newList);  // Tier B's (smokefield.slang)
  // terrain_interior.cpp
  bool createLift();
  void destroyLift();
  void buildRevealed();
  void recordLiftUpload(VkCommandBuffer cmd);
  void recordRoom(VkCommandBuffer cmd);
  bool makeLampImage(bool full, PreBuffers* made = nullptr);
  void buildModels(bool atlas);  // terrain_models
  void buildLeaves(bool blocksChanged);
  bool recordLamps(VkCommandBuffer cmd);  // true when the lights were walked or their list changed
  uint32_t slice(uint32_t total) const;

  Gpu* gpu_ = nullptr;
  const World* world_ = nullptr;
  TerrainFrame frame_;
  VkFormat depthFormat_ = VK_FORMAT_UNDEFINED;
  VkRenderPass renderPass_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline opaquePipeline_ = VK_NULL_HANDLE;  // the opaque faces: terrain.slang fsOpaque, no discard
  VkPipeline pipeline_ = VK_NULL_HANDLE, blendPipeline_ = VK_NULL_HANDLE, spritePipeline_ = VK_NULL_HANDLE;
  VkPipeline glassDrawPipeline_ = VK_NULL_HANDLE;  // the translucent faces, writing depth (glassTraced_)
  VkPipeline markerPipeline_ = VK_NULL_HANDLE, smokePipeline_ = VK_NULL_HANDLE, outlinePipeline_ = VK_NULL_HANDLE,
             pathPipeline_ = VK_NULL_HANDLE;
  // The art and the sprite sheets: what's drawn from, and what's uploaded.
  const TerrainArt* art_ = nullptr;
  const SpriteSet* sprites_ = nullptr;
  uint64_t artGeneration_ = 0, spriteGeneration_ = 0;
  uint64_t uploadedArt_ = UINT64_MAX, uploadedSprites_ = UINT64_MAX;
  ImageArray albedo_, sheets_;  // the art with its mips (binding 3, Load; 26 with artSampler_)
  ImageArray pbrMaps_, modelPbr_;  // the art's and the model atlas's normals and specular (28, 29)
  bool pbrArt_ = false;            // the albedo uploaded is the shaded one (PBR's)
  VkSampler artSampler_ = VK_NULL_HANDLE;  // trilinear, anisotropic, repeating: the art far off
  ImageArray sheetDist_;  // the sheets' silhouette distances (SpriteSet::dist), binding 23
  // The rigs (render/rigs.h): their skins, a layer each (binding 31), and the
  // frame's posed faces (binding 30), filled by vkCmdUpdateBuffer.
  std::vector<const Rig*> rigSkins_;
  uint64_t rigGeneration_ = 0, uploadedRigs_ = UINT64_MAX;
  ImageArray skins_;
  VkBuffer rigFaces_ = VK_NULL_HANDLE;
  VmaAllocation rigFacesMemory_ = VK_NULL_HANDLE;
  uint32_t rigFaceCount_ = 0;
  VkPipeline rigPipeline_ = VK_NULL_HANDLE;
  VkPipeline rigLightPipeline_ = VK_NULL_HANDLE;  // Tier B (rig.slang lightMain)
  uint32_t rigFaceTexelsMost_ = 0;  // the lit faces' most texels (recordRigLight's groups along y)
  bool rigLit_ = false;                          // this frame's faces have their texels' light
  // Each skin's rig's cubes' mean albedo (rigs.h rigCubeAlbedo), for their boxes; of rigGeneration_ albedoRigs_.
  std::vector<std::vector<float>> rigAlbedo_;
  uint64_t albedoRigs_ = UINT64_MAX;
  std::vector<std::vector<RigCubeFaces>> rigCubeFaces_;  // this frame's, by frame_.rigs: where each cube's faces went
  int spriteFeetRow_ = 32;
  float spriteHalfWidth_ = 16;  // pixels
  // The box light: its texture, what the walks read, and their pipelines.
  VkDescriptorSetLayout drawSetLayout_ = VK_NULL_HANDLE, walkSetLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet drawSet_ = VK_NULL_HANDLE, walkSet_ = VK_NULL_HANDLE;
  VkSampler linear_ = VK_NULL_HANDLE;
  VkPipelineLayout walkLayout_ = VK_NULL_HANDLE;
  // The sky (terrain_sky.cpp): its parameters, its view and the staging ring
  // it's copied through (a slot a frame in flight and one more).
  static constexpr uint32_t kSkyStagingSlots = 3;
  VkBuffer skyParams_ = VK_NULL_HANDLE;
  VmaAllocation skyParamsMemory_ = VK_NULL_HANDLE;
  VkImage skyView_ = VK_NULL_HANDLE;
  VmaAllocation skyViewMemory_ = VK_NULL_HANDLE;
  VkImageView skyViewView_ = VK_NULL_HANDLE;
  VkBuffer skyStaging_ = VK_NULL_HANDLE;
  VmaAllocation skyStagingMemory_ = VK_NULL_HANDLE;
  void* skyStagingMapped_ = nullptr;
  uint32_t skyStagingSlot_ = 0;
  uint64_t skyViewGeneration_ = UINT64_MAX;
  bool skyViewReady_ = false;  // in its read layout (it's undefined until the first copy)
  VkPipeline skyDrawPipeline_ = VK_NULL_HANDLE;
  VkPipeline skyPipeline_ = VK_NULL_HANDLE, sunPipeline_ = VK_NULL_HANDLE, composePipeline_ = VK_NULL_HANDLE;
  VkPipeline smokeLightPipeline_ = VK_NULL_HANDLE;
  // Tier B's smoke light (smokefield.slang): what it was lit for.
  VkPipeline smokeFieldPipeline_ = VK_NULL_HANDLE;
  bool smokeFieldDue_ = true;
  uint64_t smokeLitField_ = UINT64_MAX, smokeLampsLit_ = UINT64_MAX;
  Vec3 smokeLitSun_{};
  VkBuffer sunWalkedBuffer_ = VK_NULL_HANDLE;  // per surface cell: the sun walk, kept for the smoke
  VmaAllocation sunWalkedMemory_ = VK_NULL_HANDLE;
  // The smoke (set 1 of the draws and the walks): the atlas, the clouds'
  // uniforms, the cubes listed and their light.
  const SmokeClouds* smoke_ = nullptr;
  double smokeNow_ = 0;
  VkDescriptorSetLayout smokeSetLayout_ = VK_NULL_HANDLE;
  VkDescriptorSet smokeSet_ = VK_NULL_HANDLE;
  VkBuffer smokeAtlas_ = VK_NULL_HANDLE, smokeClouds_ = VK_NULL_HANDLE;
  VkBuffer smokeCubes_ = VK_NULL_HANDLE, smokeLight_ = VK_NULL_HANDLE;
  VmaAllocation smokeAtlasMemory_ = VK_NULL_HANDLE, smokeCloudsMemory_ = VK_NULL_HANDLE;
  VmaAllocation smokeCubesMemory_ = VK_NULL_HANDLE, smokeLightMemory_ = VK_NULL_HANDLE;
  uint32_t smokeCapacity_ = 0, smokeCount_ = 0;
  std::array<uint64_t, 16> smokeSlotRevision_{};          // SmokeClouds::kSlots (terrain_smoke.cpp checks)
  std::array<std::array<float, 6>, 16> smokeBounds_{};  // each slot's tight bounds, min then max
  uint64_t smokeListRevision_ = 0, smokeWalkedRevision_ = 0;
  bool smokeListLifted_ = false;  // the list drew the pressed cubes: a roof was lifted
  // The field's buffers (or a dummy), and the pipelines' variant.
  VkBuffer fieldTiles_ = VK_NULL_HANDLE, fieldBricks_ = VK_NULL_HANDLE;
  VkBuffer fieldDummy_ = VK_NULL_HANDLE;
  VmaAllocation fieldDummyMemory_ = VK_NULL_HANDLE;
  bool fieldSun_ = false, builtFieldSun_ = false;
  // Tier B's lights (shaders/fieldlamp.slang; draw set binding 24): the
  // kFieldLampMax that give the player most, each faded in or out over
  // kFieldLampFade as it joins or leaves them (the list holds the ones
  // fading out too, up to kFieldLampSlots); one lit or put out shows at once.
  static constexpr size_t kFieldLampMax = 32, kFieldLampSlots = 40;
  static constexpr double kFieldLampFade = 0.25;
  // The texel cache keeps each texel's shadow from the first kFieldLampLanes
  // lights of the list (fieldlamp.slang): a lane each, its generation (1 to
  // 255) moved on when the light moves (the carried one every
  // kFieldLampCarriedStep metres), joins the lane, or the field changes; a
  // texel marches a light again when its lane's generation isn't the one it kept.
  static constexpr int kFieldLampLanes = 8;
  static constexpr double kFieldLampCarriedStep = 0.125;
  struct FieldLamp {
    std::string key;  // which light: the carried one, or its kind and tile
    Light light;      // as last seen (a light taken away fades from there)
    double weight = 0;
    int lane = -1;    // its lane in the texel cache, or none
    Vec3 marched;     // where it was when its lane's generation last moved on
    double marchedRadius = 0;
  };
  std::array<uint8_t, kFieldLampLanes> fieldLampGen_{};
  uint64_t fieldChanges_ = 0, fieldLampsChanges_ = UINT64_MAX;
  std::vector<FieldLamp> fieldLamps_;
  std::set<std::string> fieldLampSeen_;  // every light's key last time: one not in it was just lit
  VkBuffer fieldLampsBuffer_ = VK_NULL_HANDLE;
  VmaAllocation fieldLampsMemory_ = VK_NULL_HANDLE;
  uint64_t fieldLampsRevision_ = UINT64_MAX;
  float fieldLampsStrength_ = -1;
  double fieldLampsAt_ = -1;  // the wall clock at the last update, seconds
  bool recordFieldLamps(VkCommandBuffer cmd);  // true when the list went up
  uint64_t fieldLampStaticHash_ = 0, fieldLampStamp_ = 0;  // GI's stamp: the list but the carried light (recordFieldLamps)
  uint64_t fieldLampUploads_ = 0;               // counts the uploads: the leaves and smoke relight their lamps on one
  const ShaderLibrary* shaders_ = nullptr;
  const PipelineCache* cache_ = nullptr;
  // The texel cache.
  struct CacheImage {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
  };
  CacheImage keyImage_;
  CacheImage glassKeyImage_;  // Tier B: the nearest glass's texel a pixel (the glass key pass)
  CacheImage farImage_;  // the key pass's far filtering (kFarFormat), binding 27
  VkRenderPass keyRenderPass_ = VK_NULL_HANDLE, shadeRenderPass_ = VK_NULL_HANDLE, loadRenderPass_ = VK_NULL_HANDLE;
  VkFramebuffer keyFramebuffer_ = VK_NULL_HANDLE, shadeFramebuffer_ = VK_NULL_HANDLE;
  // Tier B's glass: the pass keying the nearest glass's texel a pixel (after the key pass, its
  // depth tested not written), and whether this frame's claim them (terrain.slang fsShadeGlass:
  // a texel's sun and lights worked out once, by the pixel that claims it).
  VkRenderPass glassKeyRenderPass_ = VK_NULL_HANDLE;
  VkFramebuffer glassKeyFramebuffer_ = VK_NULL_HANDLE;
  bool glassClaimed_ = false;
  // This frame's glass traced (texelgi.slang glassMain): fsBlend draws it opaque, so it's drawn with
  // glassDrawPipeline_ (writing depth) before the smoke and the models' translucent faces, which
  // otherwise drew over a pane in front of them (a torch's flames behind a window).
  bool glassTraced_ = false;
  VkBuffer table_ = VK_NULL_HANDLE, pixelSlots_ = VK_NULL_HANDLE;
  // The insert's count of keys that found no slot (texeltable.slang), after the pixels' and the glass's slots.
  VkDeviceSize missAt() const { return 2 * VkDeviceSize{slots_} + VkDeviceSize{cacheExtent_.width} * cacheExtent_.height; }
  uint32_t lastMisses_ = 0;  // a frame or two back: past 0, out-of-view slots go after kPressureKeepFrames
  VmaAllocation tableMemory_ = VK_NULL_HANDLE, pixelSlotMemory_ = VK_NULL_HANDLE;
  uint32_t slots_ = 0;
  VkExtent2D cacheExtent_{}, sceneExtent_{};
  bool cacheWanted_ = false, builtCache_ = false;
  VkDescriptorSetLayout insertSetLayout_ = VK_NULL_HANDLE;
  VkPipelineLayout insertLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool insertPool_ = VK_NULL_HANDLE;
  VkDescriptorSet insertSet_ = VK_NULL_HANDLE;
  VkPipeline insertPipeline_ = VK_NULL_HANDLE, evictPipeline_ = VK_NULL_HANDLE, texelSkyPipeline_ = VK_NULL_HANDLE,
             texelLampPipeline_ = VK_NULL_HANDLE, texelGlassLampPipeline_ = VK_NULL_HANDLE;
  VkPipeline texelPickPipeline_ = VK_NULL_HANDLE, workArgsPipeline_ = VK_NULL_HANDLE;  // the sun's and sky's work lists
  // Where in the list the work lists start (texelsun.slang pickMain): after the texels.
  uint32_t workAt() const { return 8 + 5 * slots_; }
  // The glass's list after the work lists (terrain.slang fsShadeGlass, texellamp.slang glassLampMain):
  // [0] the count, 5 words a texel from 8, at most kGlassMost; then reflect_rough's camera of each of
  // the last kLobeRing frames (texelgi.slang lobeRingAt), 4 words each.
  static constexpr uint32_t kGlassMost = 65536;
  static constexpr uint32_t kLobeRing = 1024;
  uint32_t glassAt() const { return workAt() + 2 * (8 + slots_); }
  uint64_t skyChanges_ = UINT64_MAX;    // the field's changes the sky's rays last saw
  bool tableFresh_ = false;     // the table just made: zeroed before its first use
  uint32_t cacheFrame_ = 0;     // frames recorded: when a slot was last seen
  // A slot's claim carries the frame's tag (texeltable.slang texelClaim), so last frame's
  // lose without being emptied; every claim is emptied when the tag comes round to 0.
  static constexpr uint32_t kClaimTagMask = 511;
  static constexpr uint32_t kEvictSlices = 16;  // a frame ages this share of the slots (all of them when it must)
  // The sun store (texelsun.slang sunMain): its epoch and what it last saw.
  uint32_t sunEpoch_ = 0, fieldEpoch_ = 0;
  bool fieldWhole_ = true;                         // the field built again since the sun last saw it
  std::vector<std::array<int, 6>> fieldBoxes_;     // the tiles edits redid since (world blocks)
  std::array<double, 2> epochMapCentre_{};
  int epochMapSide_ = -2;
  Vec3 epochSun_{};
  int sunSlices_ = 8, skySlices_ = 4;  // a stale texel's sun, a texel's sky rays: a frame in so many
  bool sunSeen_ = false;
  Vec3 lastSun_{0, 1, 0};       // last frame's sun: a jump restarts the rays
  // The field's sun a listed texel (shaders/texelsun.slang).
  VkBuffer list_ = VK_NULL_HANDLE;
  VmaAllocation listMemory_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout sunSetLayout_ = VK_NULL_HANDLE;
  VkPipelineLayout sunLayout_ = VK_NULL_HANDLE;
  VkDescriptorSet sunSet_ = VK_NULL_HANDLE;
  VkPipeline argsPipeline_ = VK_NULL_HANDLE, texelSunPipeline_ = VK_NULL_HANDLE, texelBlendPipeline_ = VK_NULL_HANDLE;
  // GI's surface cache (shaders/gicommon.slang): its buffer, a slot an eighth
  // of the texel table's; its counters copied back each frame (giSummary).
  VkBuffer gi_ = VK_NULL_HANDLE, giRead_ = VK_NULL_HANDLE;
  VmaAllocation giMemory_ = VK_NULL_HANDLE, giReadMemory_ = VK_NULL_HANDLE;
  const uint32_t* giReadMapped_ = nullptr;
  uint32_t giSlots_ = 0;
  bool giRan_ = false;  // last frame ran it (its counters mean something)
  VkPipeline giPickPipeline_ = VK_NULL_HANDLE, giArgsPipeline_ = VK_NULL_HANDLE, giPipeline_ = VK_NULL_HANDLE;
  // GI's cascades (texelgi.slang casPickMain, cas1Main, cas2Main): the probes listed, then lit, level 2's first.
  VkPipeline casPickPipeline_ = VK_NULL_HANDLE, cas1Pipeline_ = VK_NULL_HANDLE, cas2Pipeline_ = VK_NULL_HANDLE;
  VkPipeline giLightPipeline_ = VK_NULL_HANDLE;  // settled entries' 4-ray update (texelgi.slang updateLightMain)
  bool cascadesNow() const { return frame_.giCascades && casPickPipeline_ && cas1Pipeline_ && cas2Pipeline_; }
  VkPipeline giLeafPipeline_ = VK_NULL_HANDLE;  // the leaves ask for their entries (texelgi.slang leafAskMain)
  VkPipeline texelReflectPipeline_ = VK_NULL_HANDLE;  // PBR's reflection rays (texelgi.slang reflectMain)
  VkPipeline texelReflectResolvePipeline_ = VK_NULL_HANDLE;  // reflect_rough: the rays reused and kept (reflectResolveMain)
  bool reflectLobe_ = true;  // reflect_rough
  VkPipeline texelGlassPipeline_ = VK_NULL_HANDLE;    // glass's view, traced (texelgi.slang glassMain)
  VkPipeline texelMirrorPipeline_ = VK_NULL_HANDLE;   // the mirror texels' terms (texelgi.slang mirrorCacheMain)
  // Mirror light (render/mirrors.h; Tier B with PBR; terrain_skip 65536 off): the
  // reflective faces' quads by chunk (from chunkMeshes_), their rectangles,
  // the frame's packed list (sun set 37) and the mirror texels' cache (38).
  std::vector<uint8_t> mirrorLayers_;
  int glassGlare_ = 1;  // glass_glare: 0 none, 1 its front face in the mirror light, 2 its back face too
  int glassLayers_ = 2;           // glass_layers: panes a view ray refracts through (texelgi.slang glassMain)
  bool glassDispersion_ = false;  // glass_dispersion
  uint64_t mirrorArtGeneration_ = UINT64_MAX;
  std::map<std::pair<int, int>, std::vector<MirrorQuad>> chunkMirrors_;
  std::vector<MirrorRect> mirrorRects_;
  std::vector<float> mirrorPacked_;
  uint32_t mirrorCount_ = 0, mirrorTexels_ = 0;
  // The mirror texels' sun terms are kept and redone a kMirrorSlices'th a frame, all
  // of them when the list's rectangles (mirrorKept_: what places their texels) or the field change.
  static constexpr int kMirrorSlices = 4;
  std::vector<float> mirrorKept_;
  std::array<MirrorLane, kMirrorLights> mirrorLanes_{};  // the mirrored lights' lanes, fading (easeMirrorLanes)
  std::set<std::string> mirrorSeen_;                     // the lights' keys last frame: one not in it was just lit
  double mirrorLanesAt_ = -1;                             // the wall clock at the last frame, seconds
  uint64_t mirrorFieldChanges_ = UINT64_MAX;
  std::array<double, 6> fieldBox_{};
  VkBuffer mirrorList_ = VK_NULL_HANDLE, mirrorCache_ = VK_NULL_HANDLE;
  VmaAllocation mirrorListMemory_ = VK_NULL_HANDLE, mirrorCacheMemory_ = VK_NULL_HANDLE;
  // The chunks' quads again (those given, or all) and the rectangles from them.
  void refreshMirrors(const std::set<std::pair<int, int>>* chunks);
  void recordMirrors(VkCommandBuffer cmd, bool cached);  // the frame's list up (after the lights' list; none unless cached: the texel cache runs)
  bool leafAskSet_ = false;                     // the sun set's 13 holds the leaf quads
  VkQueryPool stepQueries_ = VK_NULL_HANDLE;  // profiling: the cache's steps
  uint32_t stepsWritten_ = 0;  // a bit a set of queries (kRetireFrames of them)
  uint32_t stepBase_ = 0;      // this frame's set's first query
  uint64_t stepFrame_ = 0;
  std::array<uint64_t, 3> keptWorld_{};  // the field's changes, blocks' and models' revisions the cache last kept slots through
  double stepMs_[7] = {};  // before the cache, its keys, insert, shade, sun; the main pass; GI
  VkPipeline keyPipeline_ = VK_NULL_HANDLE, keyCutPipeline_ = VK_NULL_HANDLE, keyModelPipeline_ = VK_NULL_HANDLE;
  VkPipeline shadePipeline_ = VK_NULL_HANDLE, shadeCutPipeline_ = VK_NULL_HANDLE, shadeModelPipeline_ = VK_NULL_HANDLE,
             readPipeline_ = VK_NULL_HANDLE;
  VkPipeline glassKeyPipeline_ = VK_NULL_HANDLE, glassShadePipeline_ = VK_NULL_HANDLE;
  // Interiors: the lift mask (set 0, binding 7) and the faces lifted blocks hide.
  InteriorFrame interior_;
  VkBuffer liftBuffer_ = VK_NULL_HANDLE;
  VmaAllocation liftMemory_ = VK_NULL_HANDLE;
  uint64_t liftUploaded_ = UINT64_MAX, revealedFor_ = 0;
  VkBuffer revealedVertices_ = VK_NULL_HANDLE, revealedIndices_ = VK_NULL_HANDLE;
  VmaAllocation revealedVertexMemory_ = VK_NULL_HANDLE, revealedIndexMemory_ = VK_NULL_HANDLE;
  uint32_t revealedCount_ = 0;
  // Buffers replaced while a frame in flight may read them, freed kRetireFrames on.
  struct Retired {
    VkBuffer buffer;
    VmaAllocation memory;
    uint64_t at;
  };
  static constexpr uint64_t kRetireFrames = 4;
  std::vector<Retired> retired_;
  uint64_t retireFrame_ = 0;
  // Anything else (images, the box light's buffers) freed the same way: run kRetireFrames on.
  struct RetiredFree {
    std::function<void()> free;
    uint64_t at;
  };
  std::vector<RetiredFree> retiredFrees_;
  void retire(std::function<void()> free);
 public:
  bool lightReady() const { return lightReady_ || !light_; }
 private:
  void retireImage(VkImage image, VmaAllocation memory, VkImageView view);
  void retireBuffer(VkBuffer buffer, VmaAllocation memory);
  void freeRetired(bool all);
  // The sets the frames bind: each written as a master (never bound, so it
  // can be written whenever, with no wait for the frames in flight) and
  // copied into the copy of the frame's slot as the frame first binds it
  // (so what the recording writes before then is in). kSetCopies slots: the
  // one written was last bound two frames before any in flight.
  static constexpr int kSetCopies = 3;
  struct SetCopies {
    std::array<VkDescriptorSet, kSetCopies> copy{};
    std::vector<std::pair<uint32_t, uint32_t>> bindings;  // binding, count
    uint64_t syncedAt = 0;  // the record it was last copied for
  };
  std::unordered_map<VkDescriptorSet, SetCopies> setCopies_;
  int setSlot_ = 0;
  bool addSetCopies(VkDescriptorPool pool, VkDescriptorSetLayout layout, VkDescriptorSet master,
                    const VkDescriptorSetLayoutBinding* bindings, uint32_t count);
  void syncSets();
  VkDescriptorSet bound(VkDescriptorSet master);
  VkPipeline roomPipeline_ = VK_NULL_HANDLE, roomEasePipeline_ = VK_NULL_HANDLE;
  // Tier B's (shaders/fieldroom.slang): the room's air lit through the field, on the leaves' layout.
  VkPipeline fieldRoomPipeline_ = VK_NULL_HANDLE, fieldRoomEasePipeline_ = VK_NULL_HANDLE;
  uint32_t roomFrame_ = 0;
  static constexpr int kRoomLevels = 8;  // block levels of a room's air sampled, at most
  void recordFieldRoom(VkCommandBuffer cmd);
  VkBuffer roomBuffer_ = VK_NULL_HANDLE;  // the room meter: sums, a count, the eased mean
  VmaAllocation roomMemory_ = VK_NULL_HANDLE;
  bool roomPrimed_ = true;  // so the first frame clears it
  // The placed models: their faces as quads (set 0 binding 11), their
  // textures in one atlas (12), and the cubes the box light walks round.
  const ModelPlacements* models_ = nullptr;
  const ModelLibrary* library_ = nullptr;
  uint64_t modelsBuilt_ = UINT64_MAX, atlasBuilt_ = UINT64_MAX;
  ImageArray modelAtlas_;
  VkBuffer modelQuads_ = VK_NULL_HANDLE;
  VmaAllocation modelQuadsMemory_ = VK_NULL_HANDLE;
  VkDeviceSize modelQuadsBytes_ = 0;  // its size: a rebuild that fits writes over it in place
  uint32_t modelQuadCount_ = 0;  // all faces: the solid ones, then the translucent
  uint32_t modelSolidCount_ = 0;
  // The solid faces by tile, for reflections (writeModelHits; texelgi.slang modelHitFace).
  VkBuffer modelHits_ = VK_NULL_HANDLE;
  VmaAllocation modelHitsMemory_ = VK_NULL_HANDLE;
  void writeModelHits(const std::vector<int32_t>& quads);
  void writeReflectSet();
  void writeRigKernelSet();  // the kernels' set's rig faces and skins (35, 36: texelgi.slang)  // the texel cache's kernel set: the art, the model faces and their index
  std::vector<int32_t> modelBlendQuads_;  // the translucent faces (16 ints each), as built
  std::vector<std::array<float, 3>> modelBlendCentres_;  // and their centres, metres
  Vec3 modelSortedFor_{0, 0, 0};
  VkPipeline modelPipeline_ = VK_NULL_HANDLE, modelBlendPipeline_ = VK_NULL_HANDLE;
  // The trees' leaf cubes (shaders/windcommon.slang has the layout): the wind's head, then the cubes.
  VkPipeline leafPipeline_ = VK_NULL_HANDLE;
  VkBuffer leafBuffer_ = VK_NULL_HANDLE;
  VmaAllocation leafMemory_ = VK_NULL_HANDLE;
  uint32_t leafCount_ = 0;
  bool writeLeaves(const std::vector<float>& cubes);
  void recordLeafLight(VkCommandBuffer cmd);
  void dispatchLeafLight(VkCommandBuffer cmd, uint32_t first, uint32_t n, float mode);
  uint64_t leafLampsLit_ = UINT64_MAX;  // fieldLampUploads_ the leaves' Tier B lamps were lit for
  // Their light (shaders/leaflight.slang), lit when what it reads changes.
  VkPipeline leafLightPipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout leafLightLayout_ = VK_NULL_HANDLE;
  VkBuffer leafLight_ = VK_NULL_HANDLE;
  VmaAllocation leafLightMemory_ = VK_NULL_HANDLE;
  uint32_t leafLightCursor_ = 0, leafLightLeft_ = 0, leafLitSkip_ = 0;
  bool leafLightFull_ = true, leafLitWithBox_ = true;
  bool leafSunOnly_ = false;  // the relight under way is the sun's alone (Tier B: the sun turned)
  // Tier B's leaf light (through the field): the field's changes and the sun it was lit for.
  uint64_t leafLitField_ = UINT64_MAX;
  Vec3 leafLitSun_{};
  uint64_t cardPasses_ = 0, cardCells_ = 0, leafFacesLit_ = 0;  // boxlight_stats
  // The cubes as written, and the view they're sorted for (nearest first:
  // hidden layers fail the depth test before they're shaded).
  std::vector<float> leafCubes_;
  // What buildModels keeps between builds: the trees' merged leaves (by the
  // trees placed) and whether a face's texels are part-clear (by its texture
  // and pixel ranges); a model swapped (a torch lit) builds the rest only.
  std::vector<std::pair<const void*, std::array<int, 3>>> leavesFor_;
  // The leaves placed as blocks (world/model.h), and the world and blocks' revision they were found in.
  BlockLeaves blockLeaves_;
  const World* leafWorld_ = nullptr;
  uint64_t leafRevision_ = UINT64_MAX;
  std::map<std::array<intptr_t, 6>, bool> translucent_;
  uint64_t cachedGeneration_ = UINT64_MAX;
  Vec3 leafSortedFor_{0, 0, 0};
  std::vector<ModelBox> modelBoxes_;
  // The last box light build, kept so an edit updates it rather than building
  // it all again (updateBoxLight): the world, revision and model boxes it was of.
  std::shared_ptr<BoxLightBuild> lightBuild_;  // a move's thread reads it (shared const)
  bool lightBuilt_ = false, lightFull_ = true;  // full: the next build is whole (new art)
  bool lightStub_ = false;  // Tier B's stand-in installed (stubBoxLight): no box light built, moved or walked
  VkImage stubCleared_ = VK_NULL_HANDLE;  // the stand-in's images cleared into GENERAL
  bool noBoxLight_ = false;  // Tier B's sun on (the fieldsun module), field built or not: the stand-in
  static BoxLightBuild stubBoxLight();
  const World* lightWorld_ = nullptr;
  uint64_t lightRevision_ = 0;
  std::vector<ModelBox> lightModels_;
  // The window round the player (boxlight.h kBoxLightMaxBlocks) on a world
  // wider than it: the block whole builds centre it on, the zone it's of, and
  // a moved window's build off the main thread (of a copy of its blocks).
  std::optional<std::array<int, 2>> lightCentre_;
  uint64_t lightLoads_ = UINT64_MAX;
  struct LightJob {
    std::future<std::pair<BoxLightBuild, LightPrep>> result;
    const World* world = nullptr;
    uint64_t revision = 0, models = 0;
    std::array<int, 2> centre{};
  };
  std::optional<LightJob> lightJob_;
  std::future<void> lightDropping_;  // a landed move's leftovers (the old build) freed off the main thread
  // The old light while a moved window's takes over: its images and per-cell
  // buffers, copied from in the first frame (recorded, shaders/boxcarry.slang),
  // freed once that frame is surely done (kCarryFrames records on).
  struct LightCarry {
    VkImage light = VK_NULL_HANDLE, tint = VK_NULL_HANDLE;
    VmaAllocation lightMemory = VK_NULL_HANDLE, tintMemory = VK_NULL_HANDLE;
    VkImageView lightView = VK_NULL_HANDLE, tintView = VK_NULL_HANDLE;
    std::array<VkBuffer, 4> buffers{};  // sky, sun walked, lamp walked, carded
    std::array<VmaAllocation, 4> memory{};
    std::array<int, 3> atlas{1, 1, 1};
    bool glassy = false, recorded = false;
    uint64_t recordedAt = 0;  // recordCount_ when it was
    BoxCarry carry;
    VkBuffer pairs = VK_NULL_HANDLE, runs = VK_NULL_HANDLE;  // carry's bricks and runs, for the kernels
    VmaAllocation pairsMemory = VK_NULL_HANDLE, runsMemory = VK_NULL_HANDLE;
  };
  std::optional<LightCarry> carry_;
  bool rollSky_ = false;            // the roll walks the sky too (a moved window)
  uint64_t windowMoves_ = 0;
  double moveMs_ = 0;               // the last move's build, off the main thread
  std::vector<uint32_t> zStarts_;   // boxZStarts: the card pass's cells by z
  // The cells the last card pass may have left shaded (global light cells),
  // gone over again with this frame's so a shadow that moved off clears.
  std::optional<std::array<std::array<int, 3>, 2>> cardBox_;
  std::vector<std::pair<std::string, std::array<int, 2>>> atlasAt_;  // each model's texture in the atlas
  // The lights: their list (set 0 binding 9 of the draws, 13 of the walks),
  // their walk, and its texture and per-cell buffer (for the room meter).
  const Lights* lights_ = nullptr;
  VkPipeline lampPipeline_ = VK_NULL_HANDLE;
  // The carry's kernels (shaders/boxcarry.slang), their set (written as a window moves) and layout.
  VkPipeline carryBricksPipeline_ = VK_NULL_HANDLE, carryRunsPipeline_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout carrySetLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool carryPool_ = VK_NULL_HANDLE;
  VkDescriptorSet carrySet_ = VK_NULL_HANDLE;
  VkPipelineLayout carryLayout_ = VK_NULL_HANDLE;
  uint64_t recordCount_ = 0;  // record() calls: frames recorded
  VkPipeline cardPipeline_ = VK_NULL_HANDLE;  // the cards' sun shadows into the light cells (boxlight.slang cardMain)
  VkBuffer cardedBuffer_ = VK_NULL_HANDLE;    // per cell: 1 where a card shadowed it
  VmaAllocation cardedMemory_ = VK_NULL_HANDLE;
  std::vector<float> lastCards_;              // the cards the light cells were last shaded by
  bool cardsDirty_ = true;                    // the cells need the cards laid over them again
  // The cards' shadows ease cell to cell over kCardFade: the pass runs on
  // that long after they last moved, a step a frame.
  static constexpr double kCardFade = 0.05;
  double cardsMovedAt_ = -1, cardPassAt_ = 0;
  VkBuffer lampsBuffer_ = VK_NULL_HANDLE, lampWalkedBuffer_ = VK_NULL_HANDLE;
  VmaAllocation lampsMemory_ = VK_NULL_HANDLE, lampWalkedMemory_ = VK_NULL_HANDLE;
  VkImage lamp_ = VK_NULL_HANDLE;
  VmaAllocation lampMemory_ = VK_NULL_HANDLE;
  VkImageView lampView_ = VK_NULL_HANDLE;
  VkExtent3D lightExtent_{1, 1, 1};
  bool lampFull_ = false, lampFresh_ = false, walkLamps_ = false, lampGrowFailed_ = false;
  uint64_t lampsUploaded_ = UINT64_MAX, lampsWalked_ = UINT64_MAX, lampSmoke_ = UINT64_MAX;
  uint32_t lampCursor_ = 0;  // where the slices go on from while a cloud rolls out
  float lampStrength_ = -1;
  size_t lampCount_ = 0;
  VkImage light_ = VK_NULL_HANDLE;
  VmaAllocation lightMemory_ = VK_NULL_HANDLE;
  VkImageView lightView_ = VK_NULL_HANDLE;
  // The sun's colour through glass, laid out as light_; a texel when the
  // world has no glass.
  VkImage tint_ = VK_NULL_HANDLE;
  VmaAllocation tintMemory_ = VK_NULL_HANDLE;
  VkImageView tintView_ = VK_NULL_HANDLE;
  VkBuffer glassAtBuffer_ = VK_NULL_HANDLE, tintsBuffer_ = VK_NULL_HANDLE;
  VmaAllocation glassAtMemory_ = VK_NULL_HANDLE, tintsMemory_ = VK_NULL_HANDLE;
  bool glassy_ = false;
  bool walkTints_ = false;  // walks read the tints: glass or model cells
  VkBuffer blockBuffer_ = VK_NULL_HANDLE, cellBuffer_ = VK_NULL_HANDLE, skyBuffer_ = VK_NULL_HANDLE;
  VkBuffer brickBuffer_ = VK_NULL_HANDLE, gridBuffer_ = VK_NULL_HANDLE, solidBuffer_ = VK_NULL_HANDLE;
  VkBuffer cardBuffer_ = VK_NULL_HANDLE;  // the sprites' shadow cards, updated every frame
  VmaAllocation cardMemory_ = VK_NULL_HANDLE;
  VmaAllocation blockMemory_ = VK_NULL_HANDLE, cellMemory_ = VK_NULL_HANDLE, skyMemory_ = VK_NULL_HANDLE;
  VmaAllocation brickMemory_ = VK_NULL_HANDLE, gridMemory_ = VK_NULL_HANDLE, solidMemory_ = VK_NULL_HANDLE;
  BoxRegion region_;
  std::array<int, 3> atlasBricks_{1, 1, 1};  // bricks along the texture's axes
  uint32_t cellCount_ = 0, brickCount_ = 0;
  int top_ = 0;
  double buildMs_ = 0;
  bool lightReady_ = false;  // the texture has been walked at least once
  bool walkSky_ = false, walkSun_ = false, composeSun_ = false, composeFull_ = false;
  // Work spread over frames: where compose and the smoke light go on from, and this frame's share of a tick.
  uint32_t composeCursor_ = 0, smokeCursor_ = 0, smokeBounceCursor_ = 0;
  double sliceShare_ = 1, slicedAt_ = 0;
  uint64_t sunWalks_ = 0;  // since the world was built
  int walkEveryFrame_ = 0;
  uint32_t skip_ = 0;
  Vec3 walkedSun_{0, -2, 0};
  // The sun's walks rolled over frames as it turns (the day cycle) instead of
  // all at once: where the pass is, and the cells walked this frame (the cards go over them).
  bool rolling_ = false;
  uint32_t rollCursor_ = 0, rollFrom_ = 0, rollCount_ = 0;
  VkImage depth_ = VK_NULL_HANDLE;
  VmaAllocation depthMemory_ = VK_NULL_HANDLE;
  VkImageView depthView_ = VK_NULL_HANDLE;
  VkFramebuffer framebuffer_ = VK_NULL_HANDLE;
  // The terrain's mesh: each chunk's kept on the CPU, drawn from groups of
  // kMeshGroup x kMeshGroup chunks, each its own buffers (its opaque faces,
  // then its cut-out ones), so an edit meshes its chunks again and remakes
  // their groups, not the world's mesh (TerrainPass::remesh).
  static constexpr int kMeshGroup = 4;
  struct MeshGroup {
    VkBuffer vertices = VK_NULL_HANDLE, indices = VK_NULL_HANDLE;
    VmaAllocation vertexMemory = VK_NULL_HANDLE, indexMemory = VK_NULL_HANDLE;
    uint32_t indexCount = 0, opaqueCount = 0;  // the first opaqueCount indices are opaque
    uint32_t sunMapCount = 0;  // then the cut-outs up to this, then the glass's solid texels (not in the sun map)
    Vec3 lo{0, 0, 0}, hi{0, 0, 0};
  };
  std::map<std::pair<int, int>, TerrainMesh> chunkMeshes_;
  std::map<std::pair<int, int>, MeshGroup> meshGroups_;
  bool meshWhole_ = false;  // chunkMeshes_ hold every chunk of meshedWorld_
  void remesh();
  void buildGroup(const std::pair<int, int>& group);
  void buildBlendMesh();
  // A vertex buffer to have bound where a pipeline's input needs one (the fullscreen read).
  VkBuffer anyVertices() const;
  // The translucent faces of every chunk, in their own vertex buffer.
  VkBuffer blendVertices_ = VK_NULL_HANDLE, blendBuffer_ = VK_NULL_HANDLE;
  VmaAllocation blendVertexMemory_ = VK_NULL_HANDLE, blendMemory_ = VK_NULL_HANDLE;
  uint32_t indexCount_ = 0, blendCount_ = 0;  // every group's indices
  // The translucent faces, kept to re-sort them, and the view they're sorted for.
  std::vector<uint32_t> blendIndices_;
  std::vector<std::array<float, 4>> blendFaces_;  // centre xyz, first index (as a float's bits)
  std::vector<uint32_t> blendFaceCounts_;
  Vec3 sortedFor_{0, 0, 0};
  const World* meshedWorld_ = nullptr;
  uint64_t meshedRevision_ = UINT64_MAX;
  Vec3 meshLo_{0, 0, 0}, meshHi_{0, 0, 0};  // the mesh's bounds, metres
  // The sun map (terrain_sunmap.cpp; shaders/fieldcommon.slang sunMapParams).
  static constexpr size_t kSunMapWords = 32;
  VkRenderPass sunMapRenderPass_ = VK_NULL_HANDLE;
  VkSampler sunMapSampler_ = VK_NULL_HANDLE;
  VkPipeline sunMapPipeline_ = VK_NULL_HANDLE, sunMapModelPipeline_ = VK_NULL_HANDLE;
  CacheImage sunMapColour_, sunMapDepth_;
  VkFramebuffer sunMapFramebuffer_ = VK_NULL_HANDLE;
  VkBuffer sunMapParams_ = VK_NULL_HANDLE;
  VmaAllocation sunMapParamsMemory_ = VK_NULL_HANDLE;
  std::array<uint32_t, kSunMapWords> sunMapWords_{};
  uint32_t sunMapSize_ = 0, sunMapDraws_ = 0;
  int sunMapSide_ = 8;
  bool sunMapOn_ = false, sunMapCleared_ = false, sunMapDirty_ = true;
  Vec3 sunMapSun_{0, -2, 0}, sunMapLo_{0, 0, 0}, sunMapHi_{0, 0, 0};
  std::array<double, 2> sunMapCentre_{};
  const World* sunMapWorld_ = nullptr;
  uint64_t sunMapMesh_ = UINT64_MAX, sunMapModels_ = UINT64_MAX;
  uint64_t sunMapBoundsMesh_ = UINT64_MAX, sunMapBoundsModels_ = UINT64_MAX;
};

}  // namespace bxbe
