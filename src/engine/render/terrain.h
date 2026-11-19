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
// every frame from the box light's walks; the cubes are drawn after the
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
// The lights (world/lights.h): a third kernel walks every surface cell to
// the lights in reach when they or the world change, into a texture laid out
// as the box light's (made full size once there's a light; a texel until
// then), read with it.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <map>
#include <cstdint>
#include <future>
#include <optional>
#include <string>
#include <vector>

#include "engine/mat.h"
#include "engine/render/boxlight.h"
#include "engine/render/image_array.h"
#include "engine/vec.h"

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
  std::optional<TileMarker> marker;  // the hover border, when there is one
  std::optional<ObjectOutline> outline;  // round what's in reach to use
  // A clicked walk: its destination tile's border, and the path there as a
  // line on the ground (its points, metres; shaders/path.slang).
  std::optional<TileMarker> goal;
  std::vector<Vec3> pathLine;
  Vec3 pathColour{0.27, 0.79, 0.89};  // pale cyan (8EE6F2), linear
  double pathWidth = 0.08, pathAlpha = 0.85;
  Vec3 sunDir{0, 1, 0};  // toward the sun
  double sun = 1.2;       // the sun's light (WebBXB's DirectionalLight)
  double ambient = 0.6;   // the ambient's (its AmbientLight)
  double skyFloor = 0.1;  // the ambient left where a box sees no sky
  double lampLight = 1.2; // bright light's irradiance (dim is kDimLevel of it)
  bool boxLight = true;   // off: the sun unshadowed, the sky open
  Vec3 sky{0.47, 0.66, 0.85};  // the clear colour, linear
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
  void freeMesh();
  void freeLight();
  bool buildLight();
  // A build made the light's: uploaded, and walked. carry: a moved window, the
  // old light's cells it shares copied across (recordCarry) and the rest
  // walked over frames.
  bool installLight(BoxLightBuild b, uint64_t revision, bool carry);
  void recordCarry(VkCommandBuffer cmd);
  void freeCarry();
  // The window moved when the player nears its side: a build started off the
  // main thread, or one finished taken up.
  void moveWindow(uint64_t revision);
  void recordWalks(VkCommandBuffer cmd);
  void uploadArt();
  void uploadSprites();
  void sortBlend();
  void sortModelBlend();  // the translucent model faces, farthest first, into their buffer
  void writeImages();
  // terrain_smoke.cpp
  bool createSmoke();
  void destroySmoke();
  bool growSmoke(uint32_t cubes);
  void recordSmokeUploads(VkCommandBuffer cmd);
  void recordSmokeLight(VkCommandBuffer cmd, bool full);
  // terrain_interior.cpp
  bool createLift();
  void destroyLift();
  void buildRevealed();
  void recordLiftUpload(VkCommandBuffer cmd);
  void recordRoom(VkCommandBuffer cmd);
  bool makeLampImage(bool full);
  void buildModels(bool atlas);  // terrain_models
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
  VkPipeline markerPipeline_ = VK_NULL_HANDLE, smokePipeline_ = VK_NULL_HANDLE, outlinePipeline_ = VK_NULL_HANDLE,
             pathPipeline_ = VK_NULL_HANDLE;
  // The art and the sprite sheets: what's drawn from, and what's uploaded.
  const TerrainArt* art_ = nullptr;
  const SpriteSet* sprites_ = nullptr;
  uint64_t artGeneration_ = 0, spriteGeneration_ = 0;
  uint64_t uploadedArt_ = UINT64_MAX, uploadedSprites_ = UINT64_MAX;
  ImageArray albedo_, sheets_;
  int spriteFeetRow_ = 32;
  float spriteHalfWidth_ = 16;  // pixels
  // The box light: its texture, what the walks read, and their pipelines.
  VkDescriptorSetLayout drawSetLayout_ = VK_NULL_HANDLE, walkSetLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet drawSet_ = VK_NULL_HANDLE, walkSet_ = VK_NULL_HANDLE;
  VkSampler linear_ = VK_NULL_HANDLE;
  VkPipelineLayout walkLayout_ = VK_NULL_HANDLE;
  VkPipeline skyPipeline_ = VK_NULL_HANDLE, sunPipeline_ = VK_NULL_HANDLE, composePipeline_ = VK_NULL_HANDLE;
  VkPipeline smokeLightPipeline_ = VK_NULL_HANDLE;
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
  std::array<uint64_t, 8> smokeSlotRevision_{};
  std::array<std::array<float, 6>, 8> smokeBounds_{};  // each slot's tight bounds, min then max
  uint64_t smokeListRevision_ = 0, smokeWalkedRevision_ = 0;
  bool smokeListLifted_ = false;  // the list drew the pressed cubes: a roof was lifted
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
  VkPipeline roomPipeline_ = VK_NULL_HANDLE, roomEasePipeline_ = VK_NULL_HANDLE;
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
  uint32_t modelQuadCount_ = 0;  // all faces: the solid ones, then the translucent
  uint32_t modelSolidCount_ = 0;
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
  // Their light (shaders/leaflight.slang), lit when what it reads changes.
  VkPipeline leafLightPipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout leafLightLayout_ = VK_NULL_HANDLE;
  VkBuffer leafLight_ = VK_NULL_HANDLE;
  VmaAllocation leafLightMemory_ = VK_NULL_HANDLE;
  uint32_t leafLightCursor_ = 0, leafLightLeft_ = 0, leafLitSkip_ = 0;
  bool leafLightFull_ = true, leafLitWithBox_ = true;
  uint64_t cardPasses_ = 0, cardCells_ = 0, leafFacesLit_ = 0;  // boxlight_stats
  // The cubes as written, and the view they're sorted for (nearest first:
  // hidden layers fail the depth test before they're shaded).
  std::vector<float> leafCubes_;
  // What buildModels keeps between builds: the trees' merged leaves (by the
  // trees placed) and whether a face's texels are part-clear (by its texture
  // and pixel ranges); a model swapped (a torch lit) builds the rest only.
  std::vector<std::pair<const void*, std::array<int, 3>>> leavesFor_;
  std::map<std::array<intptr_t, 6>, bool> translucent_;
  uint64_t cachedGeneration_ = UINT64_MAX;
  Vec3 leafSortedFor_{0, 0, 0};
  std::vector<ModelBox> modelBoxes_;
  // The last box light build, kept so an edit updates it rather than building
  // it all again (updateBoxLight): the world, revision and model boxes it was of.
  BoxLightBuild lightBuild_;
  bool lightBuilt_ = false, lightFull_ = true;  // full: the next build is whole (new art)
  const World* lightWorld_ = nullptr;
  uint64_t lightRevision_ = 0;
  std::vector<ModelBox> lightModels_;
  // The window round the player (boxlight.h kBoxLightMaxBlocks) on a world
  // wider than it: the block whole builds centre it on, the zone it's of, and
  // a moved window's build off the main thread (of a copy of its blocks).
  std::optional<std::array<int, 2>> lightCentre_;
  uint64_t lightLoads_ = UINT64_MAX;
  struct LightJob {
    std::future<BoxLightBuild> result;
    const World* world = nullptr;
    uint64_t revision = 0, models = 0;
    std::array<int, 2> centre{};
  };
  std::optional<LightJob> lightJob_;
  // The old light while a moved window's takes over: its images and per-cell
  // buffers, copied from in the first frame (recorded), freed after it.
  struct LightCarry {
    VkImage light = VK_NULL_HANDLE, tint = VK_NULL_HANDLE;
    VmaAllocation lightMemory = VK_NULL_HANDLE, tintMemory = VK_NULL_HANDLE;
    VkImageView lightView = VK_NULL_HANDLE, tintView = VK_NULL_HANDLE;
    std::array<VkBuffer, 4> buffers{};  // sky, sun walked, lamp walked, carded
    std::array<VmaAllocation, 4> memory{};
    std::array<int, 3> atlas{1, 1, 1};
    bool glassy = false, recorded = false;
    BoxCarry carry;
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
  uint32_t composeCursor_ = 0, smokeCursor_ = 0;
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
  VkBuffer vertices_ = VK_NULL_HANDLE, indices_ = VK_NULL_HANDLE, blendBuffer_ = VK_NULL_HANDLE;
  VmaAllocation vertexMemory_ = VK_NULL_HANDLE, indexMemory_ = VK_NULL_HANDLE, blendMemory_ = VK_NULL_HANDLE;
  uint32_t indexCount_ = 0, opaqueCount_ = 0, blendCount_ = 0;  // the first opaqueCount_ indices are opaque
  // The translucent faces, kept to re-sort them, and the view they're sorted for.
  std::vector<uint32_t> blendIndices_;
  std::vector<std::array<float, 4>> blendFaces_;  // centre xyz, first index (as a float's bits)
  std::vector<uint32_t> blendFaceCounts_;
  Vec3 sortedFor_{0, 0, 0};
  const World* meshedWorld_ = nullptr;
  uint64_t meshedRevision_ = UINT64_MAX;
};

}  // namespace bxbe
