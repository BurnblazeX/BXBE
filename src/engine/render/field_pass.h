#pragma once

// --- The field on the GPU, and its debug view (the `field` module, Tier B) ---
//
// Keeps the world's field (render/field.h) up to date: built whole, off the
// main thread, when the zone loads, the window moves (round the player, as
// the box light's) or edits have left too many bricks behind, into a spare
// pair of buffers filled there too and swapped in as it lands (the old pair
// the next spare: the CPU's first touch of new mapped pages held the GPU up
// as long, so the zone's load touches a spare's); an edit rebuilds its tiles' bricks
// only (the blocks changed, the tiles model cubes come into or leave), off
// the main thread too, on a copy of their chunks. The tile entries and the
// bricks go up as two storage buffers, host-visible, copied again whole when
// they change: by an edit's thread straight into them when they have the
// room (a frame in flight may read a changed tile mid-copy: a frame of it
// wrong at worst, as the model quads' sort risks), else here, the device idle.
//
// The view (cvar field_view, shaders/field.slang) marches a ray a pixel
// through it over the scene: voxels, overlay, bricks or steps. Off, the pass
// doesn't run.
#include <utility>
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <cstdint>
#include <future>
#include <optional>
#include <string>
#include <vector>

#include "engine/mat.h"
#include "engine/render/field.h"
#include "engine/render/rt_scene.h"

namespace bxbe {

class Gpu;
class PipelineCache;
class ShaderLibrary;
class World;
struct ModelPlacements;

enum class FieldView : int { Off, Voxels, Overlay, Bricks, Steps };

// Tier B's sun shadow (fieldcommon.slang fieldSun; the header's word 8):
// one hard ray, WebBXB's cone over the sun's disc, or hard rays jittered over
// the disc and averaged (the texel cache fires them a world tick, kept for the frames between).
enum class SunShadow : uint32_t { Hard = 0, Cone = 1, Rays = 2 };

class FieldPass {
 public:
  FieldPass() = default;
  FieldPass(const FieldPass&) = delete;
  FieldPass& operator=(const FieldPass&) = delete;
  ~FieldPass();
  bool create(Gpu& gpu);
  void destroy();
  bool buildPipeline(const ShaderLibrary& shaders, const PipelineCache& cache);
  void resize(VkImageView scene);

  void setWorld(const World* world) { world_ = world; }
  void setModels(const ModelPlacements* placed) { models_ = placed; }
  // The terrain's art (the glass's tints), and a count that changes when it does: the field built again.
  void setArt(const TerrainArt* art, uint64_t generation) { art_ = art, artGeneration_ = generation; }
  void setFrame(const Mat4& viewProjection, const std::optional<Vec3>& focus) { viewProjection_ = viewProjection, focus_ = focus; }
  void setView(FieldView view) { view_ = view; }
  // How the sun's shadow is marched (fieldcommon.slang fieldSun) and its
  // angular diameter (radians, a style knob: WebBXB's 0.12), into the tiles buffer's header.
  // angular: the sun's disc (radians); glassAngular: the disc its colour through
  // glass is taken over (fieldSunRay's tint rays; at most the sun's).
  void setSun(SunShadow mode, double angular, double glassAngular);
  // glass_caustics: how strongly glass's bumps focus the sun and lights through it (0 none).
  void setCaustics(double strength);
  // Tier A (the `rt` module): the field's scene for the RT cores (render/rt_scene.h),
  // made on the build's and edits' threads; turning it on builds the field again.
  // The header's word 17 says the shaders may ask the TLAS (it holds this field).
  void setRt(bool on);
  // What changed in the scene since the last call (the RT pass builds it).
  RtChange takeRt() { return std::exchange(rtChange_, RtChange{}); }
  // Tier A: the TLAS, binding 39 of the view's set.
  void setScene(VkAccelerationStructureKHR tlas);
  VkBuffer tilesBuffer() const { return built_ ? tiles_.buffer : VK_NULL_HANDLE; }
  VkBuffer bricksBuffer() const { return built_ ? bricks_.buffer : VK_NULL_HANDLE; }
  // A count of the buffers' contents changing: what was marched through them before may differ.
  uint64_t changes() const { return changes_; }
  // What changed since the last call (the texel cache's sun store): whole
  // (built again, the sun's mode: anything may differ), and the boxes of the
  // tiles edits redo (world blocks, inclusive: x0 y0 z0 x1 y1 z1), as an
  // edit starts, each frame till it lands, and as it does.
  struct Edits {
    bool whole = false;
    std::vector<std::array<int, 6>> boxes;
  };
  Edits takeEdits() { return std::exchange(editsSince_, Edits{}); }
  bool viewing() const { return view_ != FieldView::Off && built_ && pipeline_; }
  // A zone's first build: waited for as it loads (tests, headless), or, with
  // a loading screen over it (asyncLoad), left to land while that's up.
  bool asyncLoad = false;
  bool loading() const { return job_ && !built_; }

  // Once a frame while the module runs: the field brought up to date and uploaded.
  void update();
  // The module off: the field and its buffers freed.
  void release();
  void record(VkCommandBuffer cmd, VkExtent2D extent);

  std::string summary() const;
  // The CPU march of the ray through scene pixel (px, py) of a picture extent big: what it hits.
  std::string probe(double px, double py, VkExtent2D extent) const;
  const Field* field() const {
    waitEdit();
    return built_ ? &field_ : nullptr;
  }
  // The built field's box in metres (lo xyz, hi xyz), without waiting for an
  // edit: only a whole build moves it, and that lands on the main thread.
  std::optional<std::array<double, 6>> box() const {
    if (!built_) return std::nullopt;
    return box_;
  }

 private:
  struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
  };
  // A whole build's field and, if there was the memory, its buffers filled
  // (all but the header); a load's also makes the first spare.
  struct Built {
    Field field;
    Buffer tiles, bricks;
    Buffer spareTiles, spareBricks;
    std::vector<std::vector<RtRect>> rt;  // Tier A's rectangles, every group's
    bool hasRt = false;
  };
  void rebuild(const std::array<int, 2>* centre);
  void dropJob();  // a whole build waited for and thrown away, its buffers freed
  static VkDeviceSize tileBytes(const Field& f);
  static VkDeviceSize brickBytes(const Field& f);
  static bool makeMapped(VmaAllocator allocator, VkDeviceSize bytes, Buffer& b);  // with room to grow by edits
  static void fill(VmaAllocator allocator, const Field& f, const Buffer& tiles, const Buffer& bricks);  // all but the header
  bool upload();
  bool fits() const;     // the buffers have room for the field as it is
  void copyIn();         // the field into the mapped buffers
  void waitEdit() const;
  void freeBuffers();  // and the spare
  void writeBuffers();

  Gpu* gpu_ = nullptr;
  const World* world_ = nullptr;
  const ModelPlacements* models_ = nullptr;
  const TerrainArt* art_ = nullptr;
  uint64_t artGeneration_ = 0, fieldArt_ = 0;  // the art now, and what the field's glass is of
  Mat4 viewProjection_;
  std::optional<Vec3> focus_;
  FieldView view_ = FieldView::Off;
  SunShadow sunMode_ = SunShadow::Cone;
  double sunAngular_ = 0.12;
  double glassAngular_ = 0.03;  // glass_sun_size's default
  double caustics_ = 1.0;       // glass_caustics' default
  void writeHeader();

  Field field_;
  std::array<double, 6> box_{};  // field_'s box, kept as a build lands (box())
  bool built_ = false, dirty_ = false;
  const World* builtWorld_ = nullptr;
  uint64_t loads_ = UINT64_MAX, revision_ = 0, modelRevision_ = UINT64_MAX;
  std::vector<ModelBox> boxes_, fieldBoxes_;  // the models' cubes now, and those the field holds
  struct Job {
    std::future<Built> result;
    const World* world = nullptr;
    uint64_t loads = 0, revision = 0;
    std::vector<ModelBox> boxes;
    uint64_t models = 0;  // the models' revision its boxes are of
    uint64_t art = 0;     // the art's generation
    bool reuses = false;  // it reads field_ (a moved window's band): no edit touches it till it lands
    bool rt = false;      // it makes Tier A's rectangles
  };
  uint64_t fieldModels_ = UINT64_MAX;  // the models' revision fieldBoxes_ is of
  std::optional<Job> job_;  // a whole build off the main thread
  // An edit off the main thread: its tiles redone in field_, which nothing
  // else touches until it lands.
  enum class Edited { Copied, Upload, Whole };
  std::optional<std::future<Edited>> edit_;
  bool editWhole_ = false;  // the last edit asked for a whole build
  // Tier A: on, the TLAS holds this field (rtReady_), the change not taken yet,
  // and the groups an edit's thread remade.
  bool rt_ = false, rtReady_ = false;
  RtChange rtChange_;
  std::vector<std::pair<int, std::vector<RtRect>>> rtEdited_;
  std::array<int, 6> editBox_{};  // the running edit's tiles
  Edits editsSince_;  // since takeEdits
  uint32_t edits_ = 0, rebuilds_ = 0;
  uint64_t changes_ = 0;  // the buffers' contents changed (edits landed, uploads)

  VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet set_ = VK_NULL_HANDLE;
  VkImageView scene_ = VK_NULL_HANDLE;
  Buffer tiles_, bricks_;
  Buffer spareTiles_, spareBricks_;  // the next whole build's, in no frame's sets
  // Frames updated; the spare (the last field's buffers) may be read by the
  // frames in flight (the terrain's sets' copies) until spareFreeAt_.
  uint64_t frames_ = 0, spareFreeAt_ = 0, viewedAt_ = 0;
  std::future<void> dropping_;  // (jobs::async) the last field's memory freed off the main thread (~150 MB took 7 ms)
  static constexpr uint64_t kSpareFrames = 5;
};

}  // namespace bxbe
