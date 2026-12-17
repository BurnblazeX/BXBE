#pragma once

// --- The frame graph (plan §6) ---
//
// Passes declare the images they use and how; the graph orders the barriers
// between them (Vulkan 1.1 pipeline barriers) and owns the screen-sized
// images. A pass may belong to a module: when the module is off, its fallback
// runs in its place (or nothing does), so its outputs are still defined.
// Offscreen passes record before the frame's render pass; swapchain passes
// record inside it, after the graph has moved their images into place.
// Every pass gets a GPU timer and a Tracy zone.
//
// Resources the graph doesn't own (buffers, images whose layouts their passes
// keep) are synchronised through it too: a pass names each with how it uses it
// (Sync: stages, access, read or write), and before the pass the graph puts
// in one memory barrier covering what it needs since the last writer (and,
// for a write, the readers since). A shared use reads and writes parts no
// other shared use in its run touches (the texel cache's ray passes, each
// its own words of a slot): no barrier between them. A pass that runs beside
// later ones (`beside`, GI: a few of its threads march far) has the barriers
// those later passes need from work already recorded put in before it, so
// they don't wait for it.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace tracy {
class VkCtx;
}

namespace bxbe {

class Gpu;
class ModuleRegistry;

enum class Stage { Offscreen, Swapchain };
enum class Access { ComputeWrite, ComputeRead, ComputeReadWrite, ComputeSample, FragmentSample, TransferWrite, ColourWrite };

struct ImageHandle {
  uint32_t index = UINT32_MAX;
};
struct ResourceHandle {
  uint32_t index = UINT32_MAX;
};

// How a pass uses a resource the graph syncs (not owns).
struct Sync {
  VkPipelineStageFlags stages = 0;
  VkAccessFlags access = 0;
  bool write = false;
  bool shared = false;  // reads and writes parts the other shared uses in its run don't
};
namespace sync {
inline constexpr VkPipelineStageFlags kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
inline constexpr VkPipelineStageFlags kFragment = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
inline constexpr VkPipelineStageFlags kDraw = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
inline constexpr VkAccessFlags kRead = VK_ACCESS_SHADER_READ_BIT;
inline constexpr VkAccessFlags kReadWrite = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
inline constexpr Sync computeRead{kCompute, kRead, false, false};
inline constexpr Sync computeWrite{kCompute, kReadWrite, true, false};
inline constexpr Sync computeShared{kCompute, kReadWrite, true, true};
// Indirect arguments and the shader: a list's dispatches.
inline constexpr Sync computeIndirect{kCompute | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                      kReadWrite | VK_ACCESS_INDIRECT_COMMAND_READ_BIT, true, true};
// ... by a pass that isn't one of a shared run.
inline constexpr Sync computeIndirectWrite{kCompute | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                           kReadWrite | VK_ACCESS_INDIRECT_COMMAND_READ_BIT, true, false};
inline constexpr Sync fragmentWrite{kFragment, kReadWrite, true, false};
inline constexpr Sync drawRead{kDraw, kRead, false, false};
}  // namespace sync

struct PassContext {
  VkExtent2D extent{};
  double time = 0;  // seconds since start
  uint32_t frame = 0;
};
using RecordFn = std::function<void(VkCommandBuffer cmd, const PassContext& ctx)>;
using Uses = std::vector<std::pair<ImageHandle, Access>>;

using Syncs = std::vector<std::pair<ResourceHandle, Sync>>;

struct PassDesc {
  std::string name;
  std::string module;  // empty: always runs
  Stage stage = Stage::Offscreen;
  Uses uses;
  Syncs syncs;          // the resources it syncs through the graph (its fallback syncs none)
  bool beside = false;  // later passes' barriers on work already recorded go in before it
  RecordFn record;
  Uses fallbackUses;
  RecordFn fallback;  // in its place when the module is off; empty: nothing
  std::function<bool()> fallbackWhen;  // when set, the fallback runs only while this says so
  std::function<bool()> when;          // when set, the pass (not its fallback) runs only while this says so (offscreen: asked as it comes up)
};

class FrameGraph {
 public:
  ImageHandle addImage(std::string name, VkFormat format, VkImageUsageFlags usage);  // screen-sized
  ResourceHandle addResource(std::string name);  // synced, not owned
  void addPass(PassDesc pass);

  bool createGpu(Gpu& gpu, uint32_t framesInFlight);
  // (Re)allocates the images at `extent` (the render scale's); swapchain
  // passes get `target`, the picture's own size (default: the same).
  bool resize(VkExtent2D extent, VkExtent2D target = {});
  void destroyGpu();

  VkImage image(ImageHandle h) const { return images_[h.index].image; }
  VkImageView view(ImageHandle h) const { return images_[h.index].view; }
  VkExtent2D extent() const { return extent_; }
  VkExtent2D targetExtent() const { return target_; }
  uint64_t imageGeneration() const { return imageGeneration_; }

  void recordOffscreen(VkCommandBuffer cmd, uint32_t frame, double time, const ModuleRegistry& modules);
  void recordSwapchain(VkCommandBuffer cmd, uint32_t frame, double time);
  // After the swapchain's render pass: its timer's end and the frame's.
  void recordAfterSwapchain(VkCommandBuffer cmd, uint32_t frame);

  struct Timing {
    std::string name;
    double ms = 0;
  };
  // Each pass that ran, then "gpu" for the frame, averaged over half a second. The passes are
  // timed a frame in kTimedEvery: two timestamps round each of them hold their overlap back (0.2 ms
  // a frame in Tier B, half a millisecond in some views). The whole frame is timed every frame.
  static constexpr uint64_t kTimedEvery = 16;
  const std::vector<Timing>& timings() const { return timings_; }
  // The GPU's time for the last frame read back, and how many have been (the perf graph's line).
  double lastGpuMs() const { return lastGpuMs_; }
  uint64_t gpuFramesRead() const { return gpuFramesRead_; }
  bool hasTimers() const { return !queries_.empty(); }

 private:
  struct Image {
    std::string name;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageUsageFlags usage = 0;
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkAccessFlags access = 0;
  };
  struct Chosen {
    const PassDesc* pass = nullptr;
    const Uses* uses = nullptr;
    const RecordFn* record = nullptr;
    bool fallback = false;
  };
  struct FrameQueries {
    VkQueryPool pool = VK_NULL_HANDLE;
    std::vector<std::string> names;  // pass i used queries 1 + 2i and 2 + 2i
    uint32_t written = 0;
    bool pending = false;
    bool timed = false;  // its passes were (kTimedEvery), not the frame alone
    bool swapchainOpen = false;  // the swapchain pass's start is written, its end not yet
  };

  void transition(VkCommandBuffer cmd, ImageHandle h, Access access);
  // What a resource's state needs before a use, added to the barrier's masks; the state moved on.
  struct Resource {
    std::string name;
    VkPipelineStageFlags writeStages = 0;  // the last writes (a shared run's together)
    VkAccessFlags writeAccess = 0;
    VkPipelineStageFlags readStages = 0;   // read since them
    VkPipelineStageFlags visibleStages = 0;  // the writes made visible to these
    VkAccessFlags visibleAccess = 0;
    bool sharedRun = false;  // the last writes were a run of shared uses
  };
  struct Barrier {
    VkPipelineStageFlags src = 0, dst = 0;
    VkAccessFlags srcAccess = 0, dstAccess = 0;
  };
  static void need(Resource& r, const Sync& s, Barrier& b);
  void syncPass(VkCommandBuffer cmd, size_t at);  // the barrier chosen_[at] needs (and a beside pass's lookahead)
  void runPass(VkCommandBuffer cmd, const Chosen& c, const PassContext& ctx, FrameQueries* q);
  void readTimers(FrameQueries& q);
  void freeImages();

  Gpu* gpu_ = nullptr;
  std::vector<Image> images_;
  std::vector<Resource> resources_;
  std::vector<PassDesc> passes_;
  std::vector<Chosen> chosen_;  // this frame's passes
  VkExtent2D extent_{}, target_{};
  uint64_t imageGeneration_ = 0;

  std::vector<FrameQueries> queries_;
  uint32_t queryCapacity_ = 0;
  double tickMs_ = 0;
  uint64_t timestampMask_ = 0;
  std::map<std::string, std::pair<double, int>> sums_;
  std::vector<std::string> order_;  // pass names as they last ran
  uint64_t sumsStartMs_ = 0;
  std::vector<Timing> timings_;
  double lastGpuMs_ = 0;
  uint64_t gpuFramesRead_ = 0;
  uint64_t frames_ = 0;  // recorded with timers
  tracy::VkCtx* tracy_ = nullptr;
};

}  // namespace bxbe
