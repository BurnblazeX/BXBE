#pragma once
// --- Tier C's box light on the GPU (light_volume.cpp has the why; render/boxlight.h the light) ---
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "engine/render/boxlight.h"
#include "engine/vec.h"
#include "engine/world/lights.h"

namespace bxbe {

class Gpu;
class World;
class WorldModels;
class WorldSmoke;
struct TerrainArt;
struct TerrainFrame;
struct WorldSets;

// shaders/boxlight.slang's Params.
struct WalkPush {
  int32_t dims[4];  // the region in cells; w the top
  int32_t size[4];  // in blocks; w the surface cells
  float sun[4];     // xyz toward the sun, w the sky's reach in cells
  int32_t grid[4];  // cells a block, bricks along x and y, u32s of a block's mask
  int32_t glass[4];  // x 1 when the world has glass, y the smoke cubes listed
  float world[4];    // xyz the light cell coordinate of world 0 (minus), w metres a cell
  float room0[4];    // the room meter: the mask's origin, the floor (or the frame's seconds, to ease)
  float room1[4];    // the roof, the ambient's light, the sun's, the sky floor
};
static_assert(sizeof(WalkPush) <= 128);

inline constexpr uint32_t kWalkGroup = 64;  // the kernels' numthreads
inline constexpr uint32_t kWalkBindings = 18;  // shaders/boxlight.slang's
inline constexpr bool walkImage(uint32_t i) { return i == 3 || i == 6 || i == 12; }  // its storage images
inline constexpr bool walkSampled(uint32_t i) { return i == 16; }                     // and sampled ones (the sprite sheets)

class LightVolume {
 public:
  // What it's made of and lit by, as it stands this frame.
  struct Scene {
    const World* world = nullptr;
    const TerrainArt* art = nullptr;
    const WorldModels* models = nullptr;
    const Lights* lights = nullptr;
    const WorldSmoke* smoke = nullptr;
    const TerrainFrame* frame = nullptr;
    VkBuffer lift = VK_NULL_HANDLE, room = VK_NULL_HANDLE, cards = VK_NULL_HANDLE;  // the walks' set's
  };
  // What a frame's walks did: what's lit by it lights again (full: all of it, else a slice).
  struct Walked {
    bool relight = false, full = false, walked = false, lampsChanged = false;
    bool lampsWalked = false;  // what the lights' texture gives changed (lampsChanged: or only their list)
  };
  // Waits for its jobs (jobs::async's futures don't as they go).
  ~LightVolume();
  bool create(Gpu& gpu, WorldSets& sets);
  void destroy();
  // Tier B (the fieldsun module on): no box light, a stand-in (stubBoxLight).
  void setOff(bool off) { off_ = off; }
  // For measuring: walks again every frame, 1 the sun's, 2 the sky's too.
  void setWalkEveryFrame(int which) { walkEveryFrame_ = which; }
  void walkAll() { walkSky_ = walkSun_ = walkLamps_ = true; }  // new kernels

  // Before recording, in this order; false: there's no light to read.
  void beginUpdate(const Scene& scene);
  void invalidate();    // new art: glass tints and see-through looks may differ
  bool updateModels();  // the models changed, not the blocks
  bool updateTier();    // turned on or off
  bool build();         // the blocks changed: updated in place, or whole
  // The window moved when the player nears its side: a build started off the
  // main thread, or one finished taken up.
  bool moveWindow(uint64_t revision);
  void update();

  void setScene(const Scene& scene) { scene_ = scene; }
  void beginFrame() { ++recordCount_; }
  Walked record(VkCommandBuffer cmd, bool newList, bool inside);
  void recordCards(VkCommandBuffer cmd, const std::vector<float>& cards, size_t count, int feetRow);
  void recordLampCards(VkCommandBuffer cmd, const std::vector<float>& cards, size_t count, int feetRow);

  bool made() const { return light_ != VK_NULL_HANDLE; }
  bool ready() const { return lightReady_; }  // walked at least once
  bool stub() const { return lightStub_; }
  uint32_t cells() const { return cellCount_; }
  // The build installed, for what else is made from it off the main thread (the flood), and which it is.
  std::shared_ptr<const BoxLightBuild> built() const { return lightBuild_; }
  uint64_t builds() const { return installs_; }
  // What the walks are pushed: the region, the sun, the bricks, glass and the smoke cubes.
  WalkPush walkPush(const Vec3& sun, uint32_t smokeCubes) const;
  VkPipelineLayout carryLayout() const { return carryLayout_; }
  std::string stats() const;  // "box light: 285 x 120 x 177 boxes (23.9 MB), 75601 surface cells, ..."

  // Its kernels (TerrainPass::buildPipeline makes them); the carry's: without them a moved window is walked whole.
  VkPipeline skyPipeline = VK_NULL_HANDLE, sunPipeline = VK_NULL_HANDLE, composePipeline = VK_NULL_HANDLE;
  VkPipeline lampPipeline = VK_NULL_HANDLE, cardPipeline = VK_NULL_HANDLE, lampCardPipeline = VK_NULL_HANDLE;
  VkPipeline carryBricksPipeline = VK_NULL_HANDLE, carryRunsPipeline = VK_NULL_HANDLE;

 private:
  void freeLight();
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
  void recordWalks(VkCommandBuffer cmd);
  bool makeLampImage(bool full, PreBuffers* made = nullptr);
  bool recordLamps(VkCommandBuffer cmd);  // true when the lights were walked or their list changed
  // The bound kernel over a box's cells (its z rows are a run of the list; the
  // shader skips those outside it): how many it goes through.
  uint32_t dispatchBox(VkCommandBuffer cmd, WalkPush push, const CellBox& box);

  Gpu* gpu_ = nullptr;
  WorldSets* sets_ = nullptr;
  Scene scene_;
  // The last box light build, kept so an edit updates it rather than building
  // it all again (updateBoxLight): the world, revision and model boxes it was of.
  uint64_t installs_ = 0;
  std::shared_ptr<BoxLightBuild> lightBuild_;  // a move's thread reads it (shared const)
  bool lightBuilt_ = false, lightFull_ = true;  // full: the next build is whole (new art)
  bool lightStub_ = false;  // Tier B's stand-in installed (stubBoxLight): no box light built, moved or walked
  VkImage stubCleared_ = VK_NULL_HANDLE;  // the stand-in's images cleared into GENERAL
  bool off_ = false;  // Tier B's sun on (the fieldsun module), field built or not: the stand-in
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
  void waitLightJobs();  // the build and the leftovers' freeing, done (destroy, ~TerrainPass)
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
  std::vector<CellBox> cardBoxes_;
  // The lights: their list (set 0 binding 9 of the draws, 13 of the walks),
  // their walk, and its texture and per-cell buffer (for the room meter).
  // The carry's kernels' set (shaders/boxcarry.slang; written as a window moves) and layout.
  VkDescriptorSetLayout carrySetLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool carryPool_ = VK_NULL_HANDLE;
  VkDescriptorSet carrySet_ = VK_NULL_HANDLE;
  VkPipelineLayout carryLayout_ = VK_NULL_HANDLE;
  uint64_t recordCount_ = 0;  // record() calls: frames recorded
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
  // The carried light moved alone: only its walks, over the cells it reaches
  // now and those it did (lampCarriedBox_, global light cells).
  uint64_t lampsFixed_ = UINT64_MAX;
  bool walkCarried_ = false, lampsWalkedNow_ = false;
  std::optional<CellBox> lampCarriedBox_;
  // The casters' shadows from the lights (recordLampCards): what they were
  // last laid by, the cells that may be shaded (global), and whether a walk
  // has laid the light without them since.
  std::vector<float> lastLampCards_;
  std::vector<CellBox> lampBoxes_;
  bool lampCardsDirty_ = true;
  uint64_t lampWalks_ = 0, lampWalkCells_ = 0, lampCardPasses_ = 0, lampCardCells_ = 0;  // boxlight_stats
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
  VmaAllocation blockMemory_ = VK_NULL_HANDLE, cellMemory_ = VK_NULL_HANDLE, skyMemory_ = VK_NULL_HANDLE;
  VmaAllocation brickMemory_ = VK_NULL_HANDLE, gridMemory_ = VK_NULL_HANDLE, solidMemory_ = VK_NULL_HANDLE;
  BoxRegion region_;
  std::array<int, 3> atlasBricks_{1, 1, 1};  // bricks along the texture's axes
  uint32_t cellCount_ = 0, brickCount_ = 0;
  int top_ = 0;
  double buildMs_ = 0;
  bool lightReady_ = false;  // the texture has been walked at least once
  bool walkSky_ = false, walkSun_ = false, composeSun_ = false, composeFull_ = false;
  // Where compose goes on from while a cloud rolls out, a slice a frame.
  uint32_t composeCursor_ = 0;
  uint64_t sunWalks_ = 0;  // since the world was built
  int walkEveryFrame_ = 0;
  Vec3 walkedSun_{0, -2, 0};
  // The sun's walks rolled over frames as it turns (the day cycle) instead of
  // all at once: where the pass is, and the cells walked this frame (the cards go over them).
  bool rolling_ = false;
  uint32_t rollCursor_ = 0, rollFrom_ = 0, rollCount_ = 0;
  uint64_t smokeWalkedRevision_ = 0;
  uint64_t cardPasses_ = 0, cardCells_ = 0;    // boxlight_stats
  VkBuffer sunWalkedBuffer_ = VK_NULL_HANDLE;  // per surface cell: the sun walk, kept for the smoke
  VmaAllocation sunWalkedMemory_ = VK_NULL_HANDLE;
};

}  // namespace bxbe
