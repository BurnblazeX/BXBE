#pragma once
// --- The texel cache: the visible-texel table, and GI's surface cache (Tier B) ---
//
// texel_cache.cpp, shaders/texelcache.slang. A key pass writes each pixel's texel key and depth, a
// kernel lists each texel once in a table, a shade pass has each texel's
// claiming pixel shade it, and the main pass (loading that depth) reads each
// pixel's colour from its slot.
// The field's steps then light the listed texels, and GI's entries beside the
// main pass. Each step is a pass of the frame graph (renderer.cpp).
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/render/gpu_buffers.h"
#include "engine/retire.h"
#include "engine/vec.h"

namespace bxbe {

class FieldLights;
class Gpu;
class Mirrors;
class PipelineCache;
class ShaderLibrary;
class SunMap;
class WorldLeaves;
class WorldMesh;
class WorldModels;
struct TerrainFrame;
struct WorldPush;
struct WorldSets;

// Phones run Tier B cut down (Tier B-): without the traced glass (it draws
// blended) or the traced reflections. Mali's compiler (G615, r44p1) runs out of
// memory on the glass's kernel and takes the game down, and the reflections'
// rays fault the GPU every frame (a black screen). TerrainPass leaves out the
// rigs' compute light too, for the compiler.
#ifdef __ANDROID__
inline constexpr bool kPhoneTierB = true;
#else
inline constexpr bool kPhoneTierB = false;
#endif

class TexelCache {
 public:
  // The pieces it reads, TerrainPass's, for its life.
  struct Pieces {
    const WorldMesh* mesh = nullptr;
    const WorldModels* models = nullptr;
    const WorldLeaves* leaves = nullptr;
    const FieldLights* lights = nullptr;
    const SunMap* sunMap = nullptr;
    Mirrors* mirrors = nullptr;  // its buffers are the cache's to make
    const TerrainFrame* frame = nullptr;
  };
  // This frame's.
  struct Frame {
    VkExtent2D extent{};
    const WorldPush* push = nullptr;  // the draws'; filled in before the steps record
    bool drawing = false;             // there's a mesh to draw
    bool fieldSun = false;
    uint64_t fieldChanges = 0, blocks = 0;  // the field's changes, the blocks' revision
    uint32_t skip = 0;                      // terrain_skip
    bool aside = false;     // the rays are a job on the compute queue (recordJob), not the frame's
    bool lighting = true;   // they run with this frame (aside: the last job has ended)
    bool sparse = false;    // a texel's light is put together only in those frames (texelcache.slang texelFresh)
  };
  // Makes the kernels' set too (WorldSets::kernel).
  bool create(Gpu& gpu, WorldSets& sets, const Pieces& pieces, VkDescriptorSetLayout smokeLayout, VkFormat depthFormat);
  void destroy();
  bool buildKernels(const ShaderLibrary& shaders, const PipelineCache& cache);
  void setOn(bool on) { wanted_ = on; }
  bool on() const { return wanted_; }
  void markBuilt() { built_ = wanted_; }  // the pipelines were made with it as it is
  bool built() const { return built_; }
  // Sized for the picture, on its depth; true when made again (what others write in the kernels' set is due).
  bool fit(VkExtent2D scene, VkImageView depth, VkImageView codes);
  // BXSS's words beside the keys (terrain.slang fsKeyCode): before the pipelines are built and it's fitted.
  void setCodes(bool on) { codesOn_ = on; }
  void dropDepth();
  bool made() const { return table_ != VK_NULL_HANDLE; }

  // The budgets: a stale texel's sun marched again, and a texel's sky rays fired, a frame in so many (texelsun.slang).
  void setSlices(int sun, int sky) { sunSlices_ = sun, skySlices_ = sky; }
  // glass_layers (1 or 2: glass seen through glass refracted too) and glass_dispersion (WebBXB's).
  void setGlassView(int layers, bool dispersion) { glassLayers_ = layers, glassDispersion_ = dispersion; }
  void setReflectRough(bool on) { reflectLobe_ = on; }
  // What the field's edits redid (FieldPass::takeEdits), for the sun store: till the next frame's sun.
  void addFieldEdits(bool whole, const std::vector<std::array<int, 6>>& boxes) {
    fieldWhole_ = fieldWhole_ || whole;
    fieldBoxes_.insert(fieldBoxes_.end(), boxes.begin(), boxes.end());
  }

  // The frame: its timers; whether it runs; the steps, in this order; the main pass's end.
  void beginFrame(VkCommandBuffer cmd);
  void begin(const Frame& in);
  void recordKeys(VkCommandBuffer cmd);
  void recordInsert(VkCommandBuffer cmd);
  void recordShade(VkCommandBuffer cmd);
  void recordLists(VkCommandBuffer cmd);  // the field's from here on (fieldRuns())
  void recordSun(VkCommandBuffer cmd);
  void recordSky(VkCommandBuffer cmd);
  void recordLamps(VkCommandBuffer cmd);
  void recordGlassLamps(VkCommandBuffer cmd);
  void recordReflect(VkCommandBuffer cmd);
  void recordGlass(VkCommandBuffer cmd);
  void recordBlend(VkCommandBuffer cmd);  // and, in the frame, reflect_rough's resolve
  void recordGi(VkCommandBuffer cmd);
  void recordJob(VkCommandBuffer cmd);     // the rays, aside (their lists, marches and the resolve)
  void endFrame(VkCommandBuffer cmd) {
    if (wanted_) endSteps(cmd);
  }
  bool runs() const { return cached_; }
  bool fieldRuns() const { return cached_ && cf_.field; }
  bool giRan() const { return giRan_; }
  bool glassTraced() const { return glassTraced_; }
  bool takesMirrors() const { return texelMirrorPipeline_ != VK_NULL_HANDLE; }
  // What the draws are pushed of it: misc.y, and where the table's data start (misc.z).
  float widthWord() const;
  float dataWord() const { return static_cast<float>(4 * slots_); }

  std::string summary() const;
  // GI's counters as last copied back (a frame or few late): the entries kept, those lit a frame on all of
  // their rays and on 4. False while GI hasn't run.
  bool giCounts(uint32_t& entries, uint32_t& full, uint32_t& light) const;
  std::string giSummary() const;  // GI's surface cache: entries, lit, asks that ran out, its time

  VkRenderPass keyPass() const { return codesOn_ ? keyCodesRenderPass_ : keyRenderPass_; }
  VkRenderPass glassKeyPass() const { return glassKeyRenderPass_; }
  VkRenderPass shadePass() const { return shadeRenderPass_; }
  VkRenderPass mainPass() const { return loadRenderPass_; }  // the main pass, loading the key pass's depth
  // Its draws' pipelines (TerrainPass::buildPipeline makes them).
  VkPipeline keyPipeline = VK_NULL_HANDLE, keyCutPipeline = VK_NULL_HANDLE, keyModelPipeline = VK_NULL_HANDLE;
  VkPipeline shadePipeline = VK_NULL_HANDLE, shadeCutPipeline = VK_NULL_HANDLE, shadeModelPipeline = VK_NULL_HANDLE;
  VkPipeline readPipeline = VK_NULL_HANDLE, glassKeyPipeline = VK_NULL_HANDLE, glassShadePipeline = VK_NULL_HANDLE;

 private:
  bool makeTarget(VkExtent2D extent);
  void freeTarget();
  bool makeKeyFramebuffer();
  // The draws of the faces and of the translucent ones (the key and shade passes).
  void drawFaces(VkCommandBuffer cmd, VkPipeline terrain, VkPipeline cut, VkPipeline model);
  void drawGlass(VkCommandBuffer cmd, VkPipeline pipeline);
  void beginSteps(VkCommandBuffer cmd);
  void endSteps(VkCommandBuffer cmd);
  // This frame shades only the texels new to it.
  bool newOnly() const { return in_.sparse && in_.aside && !in_.lighting; }
  bool cascadesOn() const;  // gi_cascades
  void recordWork(VkCommandBuffer cmd);
  void recordResolve(VkCommandBuffer cmd);
  // The step queries keep a set for each of the last kRetireFrames frames.
  static constexpr uint64_t kRetireFrames = 4;

  Gpu* gpu_ = nullptr;
  WorldSets* sets_ = nullptr;
  Pieces p_;
  Frame in_;
  bool cached_ = false;  // it runs this frame
  // What the steps share this frame (recordShade on).
  struct CacheFrame {
    bool field = false;  // the field's sun, sky, lights (Tier B's), blend
    bool pbr = false, mirrors = false, reflect = false, lobe = false, gi = false, lamps = false, glass = false;
    std::array<uint8_t, 128> sunPush{};  // texel_cache.cpp SunPush
  } cf_;
  VkImageView depthView_ = VK_NULL_HANDLE;  // the scene's
  bool codesOn_ = false;
  VkImageView codesView_ = VK_NULL_HANDLE;  // BXSS's words, TerrainPass's
  VkRenderPass keyCodesRenderPass_ = VK_NULL_HANDLE;
  GpuImage keyImage_;
  GpuImage glassKeyImage_;  // Tier B: the nearest glass's texel a pixel (the glass key pass)
  GpuImage farImage_;  // the key pass's far filtering (kFarFormat), binding 27
  VkRenderPass keyRenderPass_ = VK_NULL_HANDLE, shadeRenderPass_ = VK_NULL_HANDLE, loadRenderPass_ = VK_NULL_HANDLE;
  VkFramebuffer keyFramebuffer_ = VK_NULL_HANDLE, shadeFramebuffer_ = VK_NULL_HANDLE;
  // Tier B's glass: the pass keying the nearest glass's texel a pixel (after the key pass, its
  // depth tested not written), and whether this frame's claim them (terrain.slang fsShadeGlass:
  // a texel's sun and lights worked out once, by the pixel that claims it).
  VkRenderPass glassKeyRenderPass_ = VK_NULL_HANDLE;
  VkFramebuffer glassKeyFramebuffer_ = VK_NULL_HANDLE;
  bool glassClaimed_ = false;
  // This frame's glass traced (texelgi.slang glassMain): fsBlend draws it opaque, so it's drawn
  // writing depth, before the smoke and the models' translucent faces, which
  // otherwise drew over a pane in front of them (a torch's flames behind a window).
  bool glassTraced_ = false;
  VkBuffer table_ = VK_NULL_HANDLE, pixelSlots_ = VK_NULL_HANDLE;
  // The insert's count of keys that found no slot (texeltable.slang), after the pixels' and the glass's slots.
  VkDeviceSize missAt() const { return 2 * VkDeviceSize{slots_} + VkDeviceSize{cacheExtent_.width} * cacheExtent_.height; }
  uint32_t lastMisses_ = 0;  // a frame or two back: past 0, out-of-view slots go after kPressureKeepFrames
  VmaAllocation tableMemory_ = VK_NULL_HANDLE, pixelSlotMemory_ = VK_NULL_HANDLE;
  uint32_t slots_ = 0;
  VkDeviceSize slotBytes_ = 0;  // a slot's, as the table was made (texel_quality)
  VkExtent2D cacheExtent_{}, sceneExtent_{};
  bool wanted_ = false, built_ = false;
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
  // The reflections' work list after those (texelparams.slang reflectWorkAt): 12 words, then a word a texel.
  uint32_t reflectAt() const { return glassAt() + 8 + 5 * kGlassMost + 4 * kLobeRing; }
  uint64_t skyChanges_ = UINT64_MAX;    // the field's changes the sky's rays last saw
  bool tableFresh_ = false;     // the table just made: zeroed before its first use
  uint32_t cacheFrame_ = 0;     // frames recorded: when a slot was last seen
  uint32_t lightFrame_ = 0;     // those whose rays ran: their slices, sequences and tags
  uint32_t changedAt_ = 0;      // the frame the world last changed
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
  // The texels' list: two, a job on the compute queue (async_queue.h) reading one while the frames fill the other.
  VkBuffer lists_[2] = {};
  VmaAllocation listMemory_[2] = {};
  int listNow_ = 0;
  bool listTaken_ = false;  // this frame's went to a job
  VkBuffer list() const { return lists_[listNow_]; }
  bool inJob_ = false;      // recording one: none of the graphics queue's stamps
  VkDescriptorSetLayout sunSetLayout_ = VK_NULL_HANDLE;
  VkPipelineLayout sunLayout_ = VK_NULL_HANDLE;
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
  bool cascadesNow() const { return cascadesOn() && casPickPipeline_ && cas1Pipeline_ && cas2Pipeline_; }
  VkPipeline giLeafPipeline_ = VK_NULL_HANDLE;  // the leaves ask for their entries (texelgi.slang leafAskMain)
  VkPipeline texelReflectPipeline_ = VK_NULL_HANDLE;  // PBR's reflection rays (texelgi.slang reflectMain)
  VkPipeline texelReflectResolvePipeline_ = VK_NULL_HANDLE;  // reflect_rough: the rays reused and kept (reflectResolveMain)
  bool reflectLobe_ = true;  // reflect_rough
  VkPipeline texelGlassPipeline_ = VK_NULL_HANDLE;    // glass's view, traced (texelgi.slang glassMain)
  VkPipeline texelMirrorPipeline_ = VK_NULL_HANDLE;   // the mirror texels' terms (texelgi.slang mirrorCacheMain)
  VkPipeline texelMirrorSplatPipeline_ = VK_NULL_HANDLE;  // Tier A: the sun off them, traced (mirrorSplatMain)
  int glassLayers_ = 2;           // glass_layers: panes a view ray refracts through (texelgi.slang glassMain)
  bool glassDispersion_ = false;  // glass_dispersion
  VkQueryPool stepQueries_ = VK_NULL_HANDLE;  // profiling: the cache's steps
  uint32_t stepsWritten_ = 0;  // a bit a set of queries (kRetireFrames of them)
  uint32_t stepBase_ = 0;      // this frame's set's first query
  uint64_t stepFrame_ = 0;
  std::array<uint64_t, 3> keptWorld_{};  // the field's changes, blocks' and models' revisions the cache last kept slots through
  double stepMs_[7] = {};  // before the cache, its keys, insert, shade, sun; the main pass; GI
};

}  // namespace bxbe
