// --- Tier C's box light on the GPU: its walks, its window round the player, its lights ---
//
// render/boxlight.h has the light. Its masks and surface cells go up, where two
// kernels walk them (the sky's when the world changes, the sun's when it has
// turned a hundredth of a radian) into the bricks of one 3D texture the fragments
// read filtered. Only the blocks with surface cells have a brick: their n x n x n
// cells with a cell of their neighbours' all round, so the filter never needs
// another brick. A third kernel walks every cell to the lights in reach when they
// or the world change, into a texture laid out alike (a texel until there's one).
#include "engine/render/light_volume.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>
#include <set>
#include <span>
#include <tuple>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/hitch.h"
#include "engine/log.h"
#include "engine/jobs.h"
#include "engine/render/gpu_buffers.h"
#include "engine/render/textures.h"
#include "engine/render/world_frame.h"
#include "engine/render/world_models.h"
#include "engine/render/world_sets.h"
#include "engine/render/world_smoke.h"
#include "engine/world/model.h"
#include "engine/world/smoke.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

// shaders/terrain.slang's LightGrid (std140).
struct LightGrid {
  float origin[4];    // xyz the light cell coordinate of world 0 (minus), w cells a metre
  int32_t blocks[4];  // xyz the region in blocks, w cells a block
  int32_t atlas[4];   // xyz bricks along the texture's axes, w a brick's texels a side
  float atlasInv[4];  // xyz one over the texture's size in texels
};

constexpr VkFormat kLightFormat = VK_FORMAT_R8G8B8A8_UNORM;
// How far the sun turns before its walks run again: a hundredth of a radian
// moves a shadow's edge a box only 50 boxes from its caster (WebBXB SUN_STEP).
const double kSunStep = std::cos(0.01);
// A turn's walks spread over this many frames, so no frame walks every cell.
// A pass ends long before the sun turns another step (every ~5 s of a 48 minute day).
constexpr uint32_t kRollFrames = 30;
// A moved window's walks (the sky's too) spread over this many: its cells
// carried across meanwhile, the new ones off the view's side.
constexpr uint32_t kMoveRollFrames = 60;
// A sprite frame's side in pixels (boxlight.slang cardShades).
constexpr double kCardFramePixels = 32;
// The per-cell buffers a moved window copies (recordCarry).
constexpr VkBufferUsageFlags kCellBufferUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
// A moved window's old light is freed this many records after the frame that
// copies from it: by then that frame's fence has passed (two in flight).
constexpr uint64_t kCarryFrames = 3;
constexpr uint32_t kCarryBindings = 14;  // shaders/boxcarry.slang's
constexpr uint32_t kCarryGroups = 4096;  // its groups at most: they loop over the rest
struct CarryPush {
  uint32_t atlas[4];  // xy the old atlas's bricks along x and y, zw the new's
  uint32_t misc[4];   // x a brick's side, y the count, z 1 to copy the tint, w the groups
};
// The lights' list: a header, then two float4 a light.
constexpr VkDeviceSize kLampsBytes = sizeof(float) * 4 * (1 + 2 * Lights::kMax);

// A 3D light texture and its view: sampled by the fragments, written by the walks.
// Any thread (VMA's allocator is shared; a moved window's are made on its build thread).
bool makeLightImage(VmaAllocator allocator, VkDevice device, VkExtent3D extent, VkImage* image, VmaAllocation* memory,
                    VkImageView* view) {
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_3D;
  ci.format = kLightFormat;
  ci.extent = extent;
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  // Copied from too: a moved window carries the cells it shares (LightVolume::recordCarry).
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
             VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateImage(allocator, &ci, &ai, image, memory, nullptr) != VK_SUCCESS) {
    log::error("box light: can't allocate {} x {} x {} texels", extent.width, extent.height, extent.depth);
    *image = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
    return false;
  }
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = *image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
  vi.format = kLightFormat;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(device, &vi, nullptr, view) != VK_SUCCESS) {
    vmaDestroyImage(allocator, *image, *memory);
    *image = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
    *view = VK_NULL_HANDLE;
    return false;
  }
  return true;
}
bool makeLightImage(Gpu* gpu, VkExtent3D extent, VkImage* image, VmaAllocation* memory, VkImageView* view) {
  return makeLightImage(gpu->allocator, gpu->device, extent, image, memory, view);
}

// The light texture's bricks laid out: n + 2 cells a side, up to 32 along x
// and y (256 texels at 6 cells, what every GPU takes), then in layers along
// z; false when they're past the GPU's 3D textures (most: its largest side).
bool lightAtlas(int n, uint32_t bricks, uint32_t most3D, std::array<int, 3>& atlas) {
  const int side = n + 2;
  const int most = static_cast<int>(most3D) / side;
  const int count = static_cast<int>(std::max<uint32_t>(bricks, 1));
  const int across = std::min(32, most);
  atlas = {std::min(count, across), 1, 1};
  atlas[1] = std::min((count + atlas[0] - 1) / atlas[0], across);
  atlas[2] = (count + atlas[0] * atlas[1] - 1) / (atlas[0] * atlas[1]);
  return atlas[2] <= most;
}

// The blocks model boxes in one list and not the other reach (a block out
// all round, for the cells round their faces): where a model change needs
// the box light again.
// Whether the box light cells (n a block) model boxes take, and what the
// leaves among them let through, differ between the lists.
bool modelCellsChanged(std::vector<ModelBox> before, std::vector<ModelBox> after, int n) {
  const auto less = [](const ModelBox& a, const ModelBox& b) { return std::tie(a.min, a.max, a.medium) < std::tie(b.min, b.max, b.medium); };
  std::sort(before.begin(), before.end(), less);
  std::sort(after.begin(), after.end(), less);
  std::vector<ModelBox> gone, came;
  std::set_difference(before.begin(), before.end(), after.begin(), after.end(), std::back_inserter(gone), less);
  std::set_difference(after.begin(), after.end(), before.begin(), before.end(), std::back_inserter(came), less);
  if (gone.empty() && came.empty()) return false;
  // Cell g spans texels g per + off .. (as addModelCells has it).
  const int per = kModelUnits / n, off = (n / 2) * per - kModelUnits / 2;
  const auto floorDiv = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  const auto cells = [&](const std::vector<ModelBox>& boxes) {
    std::set<std::tuple<int, int, int, double>> out;
    for (const ModelBox& m : boxes) {
      // Planes shadow nothing: a flame lit beside the cells already round the
      // stick reads them (its own cells come with the next whole build).
      if (m.min[0] >= m.max[0] || m.min[1] >= m.max[1] || m.min[2] >= m.max[2]) continue;
      std::array<int, 3> lo{}, hi{};
      for (int a = 0; a < 3; ++a) {
        lo[a] = floorDiv(m.min[a] - off, per);
        hi[a] = floorDiv(m.max[a] - 1 - off, per);
      }
      if ((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1) > 4096) return std::set<std::tuple<int, int, int, double>>{};
      for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
          for (int x = lo[0]; x <= hi[0]; ++x) out.insert({x, y, z, m.medium});
    }
    return out;
  };
  const auto a = cells(gone), b = cells(came);
  return a != b;
}

void modelBlocksChanged(std::vector<ModelBox> before, std::vector<ModelBox> after,
                        std::vector<std::array<int, 3>>& out) {
  const auto less = [](const ModelBox& a, const ModelBox& b) {
    return std::tie(a.min, a.max) < std::tie(b.min, b.max);
  };
  std::sort(before.begin(), before.end(), less);
  std::sort(after.begin(), after.end(), less);
  std::vector<ModelBox> diff;
  std::set_symmetric_difference(before.begin(), before.end(), after.begin(), after.end(), std::back_inserter(diff), less);
  const auto block = [](int t) {  // the block a texel is in (block b spans 24 b - 12 .. 24 b + 12)
    t += kModelUnits / 2;
    return t >= 0 ? t / kModelUnits : -((-t + kModelUnits - 1) / kModelUnits);
  };
  for (const ModelBox& m : diff) {
    std::array<int, 3> lo{}, hi{};
    for (int a = 0; a < 3; ++a) {
      lo[a] = block(m.min[a]) - 1;
      hi[a] = block(std::max(m.max[a] - 1, m.min[a])) + 1;
    }
    for (int z = lo[2]; z <= hi[2]; ++z) {
      for (int y = lo[1]; y <= hi[1]; ++y) {
        for (int x = lo[0]; x <= hi[0]; ++x) out.push_back({x, y, z});
      }
    }
  }
}

}  // namespace

LightVolume::~LightVolume() { waitLightJobs(); }

bool LightVolume::create(Gpu& gpu, WorldSets& sets) {
  gpu_ = &gpu;
  sets_ = &sets;
  VkDevice dev = gpu.device;
  // A moved window's carry (shaders/boxcarry.slang): the old and new light and
  // tint, the bricks' and runs' lists, the old and new per-cell buffers.
  {
    VkDescriptorSetLayoutBinding carryBindings[kCarryBindings];
    for (uint32_t i = 0; i < kCarryBindings; ++i) {
      carryBindings[i] = {i, i < 4 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                          VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo cl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    cl.bindingCount = kCarryBindings;
    cl.pBindings = carryBindings;
    if (vkCreateDescriptorSetLayout(dev, &cl, nullptr, &carrySetLayout_) != VK_SUCCESS) return false;
    const VkDescriptorPoolSize carrySizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4 * (1 + DescriptorCopies::kCopies)},
                                                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (kCarryBindings - 4) * (1 + DescriptorCopies::kCopies)}};
    VkDescriptorPoolCreateInfo cp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    cp.maxSets = 1 + DescriptorCopies::kCopies;
    cp.poolSizeCount = 2;
    cp.pPoolSizes = carrySizes;
    if (vkCreateDescriptorPool(dev, &cp, nullptr, &carryPool_) != VK_SUCCESS) return false;
    VkDescriptorSetAllocateInfo ca{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ca.descriptorPool = carryPool_;
    ca.descriptorSetCount = 1;
    ca.pSetLayouts = &carrySetLayout_;
    if (vkAllocateDescriptorSets(dev, &ca, &carrySet_) != VK_SUCCESS) return false;
    if (!sets_->copies.add(dev, carryPool_, carrySetLayout_, carrySet_, carryBindings, kCarryBindings)) return false;
    const VkPushConstantRange carryPush{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CarryPush)};
    VkPipelineLayoutCreateInfo cpl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    cpl.setLayoutCount = 1;
    cpl.pSetLayouts = &carrySetLayout_;
    cpl.pushConstantRangeCount = 1;
    cpl.pPushConstantRanges = &carryPush;
    if (vkCreatePipelineLayout(dev, &cpl, nullptr, &carryLayout_) != VK_SUCCESS) return false;
  }
  // The lights' list, updated inline when they change.
  {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = kLampsBytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateBuffer(gpu.allocator, &bi, &ai, &lampsBuffer_, &lampsMemory_, nullptr) != VK_SUCCESS) return false;
    const VkDescriptorBufferInfo info{lampsBuffer_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = sets_->draw;
    w.dstBinding = 9;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &info;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    lampsUploaded_ = UINT64_MAX;
  }
  return true;
}

void LightVolume::destroy() {
  if (!gpu_) return;
  waitLightJobs();
  freeCarry();
  freeLight();
  if (lampsBuffer_) vmaDestroyBuffer(gpu_->allocator, lampsBuffer_, lampsMemory_);
  lampsBuffer_ = VK_NULL_HANDLE, lampsMemory_ = VK_NULL_HANDLE;
  if (carryLayout_) vkDestroyPipelineLayout(gpu_->device, carryLayout_, nullptr);
  if (carrySetLayout_) vkDestroyDescriptorSetLayout(gpu_->device, carrySetLayout_, nullptr);
  if (carryPool_) vkDestroyDescriptorPool(gpu_->device, carryPool_, nullptr);
  carryLayout_ = VK_NULL_HANDLE, carrySetLayout_ = VK_NULL_HANDLE, carryPool_ = VK_NULL_HANDLE, carrySet_ = VK_NULL_HANDLE;
  walkedSun_ = {0, -2, 0};
  walkSky_ = walkSun_ = false;
  gpu_ = nullptr;
}

void LightVolume::beginUpdate(const Scene& scene) {
  scene_ = scene;
  // The old light of a moved window, copied from a few frames ago: done with
  // (that frame's fence has passed, so no wait).
  if (carry_ && carry_->recorded && recordCount_ >= carry_->recordedAt + kCarryFrames) freeCarry();
}

void LightVolume::invalidate() {
  if (lightJob_) {  // it reads the art; the next build is whole anyway
    lightJob_->result.wait();
    lightJob_.reset();
  }
  lightFull_ = true;
}

// Only when the cells they take changed: a model swapped for one the same but
// a texel or two (a torch lit) leaves the box light be.
bool LightVolume::updateModels() {
  if (lightStub_ && off_ && lightBuilt_ && lightWorld_ == scene_.world) return true;  // Tier B: no box light to redo
  if (lightBuilt_ && lightWorld_ == scene_.world && !modelCellsChanged(lightModels_, scene_.models->boxes(), region_.n)) return true;
  return build();  // the cells round the models walked
}

bool LightVolume::updateTier() {
  if (!lightBuilt_ || lightStub_ == off_) return true;
  lightFull_ = true;
  return build();
}

// What the walks are pushed: the region, the sun, the bricks, glass and the smoke cubes.
WalkPush LightVolume::walkPush(const Vec3& sun, uint32_t smokeCubes) const {
  WalkPush push{};
  for (int a = 0; a < 3; ++a) {
    push.dims[a] = region_.dims[a];
    push.size[a] = region_.size[a];
    push.world[a] = static_cast<float>(region_.box0[a] + region_.offset());
  }
  push.dims[3] = top_;
  push.size[3] = static_cast<int32_t>(cellCount_);
  push.sun[0] = static_cast<float>(sun.x);
  push.sun[1] = static_cast<float>(sun.y);
  push.sun[2] = static_cast<float>(sun.z);
  push.sun[3] = static_cast<float>(kSkyReachMetres / region_.cellMetres());
  push.grid[0] = region_.n;
  push.grid[1] = atlasBricks_[0];
  push.grid[2] = atlasBricks_[1];
  push.grid[3] = region_.words();
  push.glass[0] = (walkTints_ ? 1 : 0) | (glassy_ ? 2 : 0);
  push.glass[1] = static_cast<int32_t>(smokeCubes);
  push.glass[3] = static_cast<int32_t>(cellCount_);  // the cells a sun or card pass goes over, from glass[2]
  push.world[3] = static_cast<float>(region_.cellMetres());
  return push;
}

bool LightVolume::build() {
  if (!scene_.world) {
    freeLight();
    freeCarry();
    lightBuilt_ = false;
    return true;
  }
  // Tier B: no box light (the field lights everything, the room meter is
  // fieldroom.slang's): a stand-in a brick of nothing, so its bindings stay
  // valid; not built, moved or walked.
  if (off_) {
    if (lightJob_) {
      lightJob_->result.wait();
      lightJob_.reset();
    }
    if (lightStub_ && lightBuilt_ && light_ && lightWorld_ == scene_.world) {
      lightRevision_ = scene_.world->blocks().revision();
      lightModels_ = scene_.models->boxes();
      return true;
    }
    lightStub_ = true;
    return installLight(stubBoxLight(), scene_.world->blocks().revision(), false);
  }
  const bool wasStub = lightStub_;
  lightStub_ = false;
  // A new zone: on a world wider than the window, the window round where the player is.
  if (wasStub || scene_.world->loads() != lightLoads_ || lightWorld_ != scene_.world) {
    lightLoads_ = scene_.world->loads();
    lightCentre_.reset();
    if (scene_.frame->focus) {
      lightCentre_ = std::array<int, 2>{static_cast<int>(std::lround(scene_.frame->focus->x / kBlockMetres)),
                                        static_cast<int>(std::lround(scene_.frame->focus->z / kBlockMetres))};
    }
  }
  // After an edit, the last build brought up to date; else built whole.
  const uint64_t revision = scene_.world->blocks().revision();
  BoxLightBuild b;
  bool updated = false;
  std::vector<std::array<int, 3>> changed;
  if (lightBuilt_ && !lightFull_ && !wasStub && lightWorld_ == scene_.world && scene_.world->blocks().changesSince(lightRevision_, changed)) {
    modelBlocksChanged(lightModels_, scene_.models->boxes(), changed);
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    HITCH_SCOPE("terrain: box light edit");
    // A window on a wider world: edits off its sides leave it be.
    const BoxRegion& r = lightBuild_->region;
    const bool outside = r.clipped && std::ranges::all_of(changed, [&](const std::array<int, 3>& c) {
      return c[0] < r.lo[0] || c[2] < r.lo[2] || c[0] >= r.lo[0] + r.size[0] || c[2] >= r.lo[2] + r.size[2];
    });
    if (outside) {
      lightRevision_ = revision;
      lightModels_ = scene_.models->boxes();
      return true;
    }
    // Updated in place unless a move's thread is reading it (its own copy then).
    if (lightBuild_.use_count() == 1) {
      b = std::move(*lightBuild_);
    } else {
      b = *lightBuild_;
    }
    updated = updateBoxLight(b, *scene_.world, changed, scene_.art, &scene_.models->boxes());
  }
  if (!updated) {
    HITCH_SCOPE("terrain: box light build");
    const auto t0 = std::chrono::steady_clock::now();
    b = buildBoxLight(*scene_.world, boxLightRegion(*scene_.world, kLightCells, lightCentre_ ? &*lightCentre_ : nullptr), scene_.art,
                      &scene_.models->boxes());
    b.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  HITCH_SCOPE("terrain: box light install");
  return installLight(std::move(b), revision, false);
}

bool LightVolume::installLight(BoxLightBuild build, uint64_t revision, bool carry, LightPrep* prep) {
  // A moved window: the old light kept to copy its shared cells from, with
  // what maps them (its cells and bricks to the new build's: the build
  // thread's, if it started from this light).
  freeCarry();
  std::optional<LightCarry> keep;
  if (carry && carryBricksPipeline && carryRunsPipeline && light_ && lightReady_ && lightBuilt_ && lightBuild_ &&
      cellCount_ && brickCount_ == lightBuild_->bricks.count) {
    LightCarry c;
    c.light = light_, c.lightMemory = lightMemory_, c.lightView = lightView_;
    c.tint = tint_, c.tintMemory = tintMemory_, c.tintView = tintView_;
    c.buffers = {skyBuffer_, sunWalkedBuffer_, lampWalkedBuffer_, cardedBuffer_};
    c.memory = {skyMemory_, sunWalkedMemory_, lampWalkedMemory_, cardedMemory_};
    c.atlas = atlasBricks_;
    c.glassy = glassy_;
    HITCH_SCOPE("terrain: box carry map");
    bool listsMade = false;
    if (prep && prep->carry && prep->from == lightBuild_) {
      c.carry = std::move(*prep->carry);
      // The kernels' lists too, if the thread made them.
      listsMade = prep->made.take(PreBuffers::Pairs, &c.pairs, &c.pairsMemory);
      if (listsMade && !prep->made.take(PreBuffers::Runs, &c.runs, &c.runsMemory)) {
        vmaDestroyBuffer(gpu_->allocator, c.pairs, c.pairsMemory);
        c.pairs = VK_NULL_HANDLE;
        listsMade = false;
      }
    } else {
      HITCH_SCOPE("terrain: box carry map");
      c.carry = boxCarry(region_, lightBuild_->cells, lightBuild_->bricks, build.region, build.cells, build.bricks);
    }
    // The kernels' lists (at least an entry: an empty buffer can't be bound).
    std::vector<uint32_t> pairs, runs;
    if (!listsMade) {
      pairs.reserve(c.carry.bricks.size() * 2 + 2);
      for (const auto& [from, to] : c.carry.bricks) pairs.insert(pairs.end(), {from, to});
      runs.reserve(c.carry.runs.size() * 3 + 3);
      for (const auto& [from, to, count] : c.carry.runs) runs.insert(runs.end(), {from, to, count});
      if (pairs.empty()) pairs.assign(2, 0);
      if (runs.empty()) runs.assign(3, 0);
    }
    if (!listsMade &&
        (!makeBuffer(gpu_->allocator, pairs.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, pairs.data(),
                     &c.pairs, &c.pairsMemory) ||
         !makeBuffer(gpu_->allocator, runs.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, runs.data(),
                     &c.runs, &c.runsMemory))) {
      log::warn("box light: no room for the carry's lists: the moved window is walked whole");
      if (c.pairs) vmaDestroyBuffer(gpu_->allocator, c.pairs, c.pairsMemory);
      c.pairs = VK_NULL_HANDLE;
      carry = false;
    }
    light_ = tint_ = VK_NULL_HANDLE;
    lightMemory_ = tintMemory_ = VK_NULL_HANDLE;
    lightView_ = tintView_ = VK_NULL_HANDLE;
    skyBuffer_ = sunWalkedBuffer_ = lampWalkedBuffer_ = cardedBuffer_ = VK_NULL_HANDLE;
    skyMemory_ = sunWalkedMemory_ = lampWalkedMemory_ = cardedMemory_ = VK_NULL_HANDLE;
    keep = std::move(c);
  }
  // The old light freed (a carry keeps its images and buffers: freed with it).
  if (keep && !carry) {
    carry_ = std::move(keep);
    freeCarry();
    keep.reset();
  }
  freeLight();
  // Kept shared (no copy), for edits to update and the next move's thread to carry from.
  lightBuild_ = std::make_shared<BoxLightBuild>(std::move(build));
  ++installs_;
  BoxLightBuild opened;  // too many bricks: a copy with none
  const BoxLightBuild* use = lightBuild_.get();
  lightBuilt_ = true;
  lightFull_ = false;
  lightWorld_ = scene_.world;
  lightRevision_ = revision;
  lightModels_ = scene_.models->boxes();
  // The bricks: n cells a side and one of the neighbours' all round, laid out
  // up to 32 along x and y (256 texels at 6 cells, what every GPU takes),
  // then in layers along z.
  const int side = use->region.n + 2;
  std::array<int, 3> atlas{};
  // Too many for a 3D texture here: everything reads open, unshadowed.
  bool open = false;
  if (!lightAtlas(use->region.n, use->bricks.count, gpu_->caps.maxImageDimension3D, atlas)) {
    log::warn("box light: {} bricks is past this GPU's 3D textures ({} texels): the sun goes unshadowed",
              use->bricks.count, gpu_->caps.maxImageDimension3D);
    open = true;
    atlas = {1, 1, 1};
    opened = *use;
    opened.cells.cells.clear();
    opened.bricks.of.assign(opened.bricks.of.size(), kNoBrick);
    opened.bricks.count = 0;
    use = &opened;
  }
  const BoxLightBuild& b = *use;
  if (b.region.clipped && !keep) {
    log::info("box light: the world is wider than {} x {} blocks: a window round the player", b.region.size[0],
              b.region.size[2]);
  }
  const VkExtent3D extent{static_cast<uint32_t>(atlas[0] * side), static_cast<uint32_t>(atlas[1] * side),
                          static_cast<uint32_t>(atlas[2] * side)};
  glassy_ = !open && b.masks.hasGlass();
  walkTints_ = !open && b.masks.hasTints();
  lightExtent_ = extent;
  // Made on the move's thread if it could (not for an opened build: its sizes differ).
  PreBuffers none;
  PreBuffers& made = prep && !open ? prep->made : none;
  using P = PreBuffers;
  const VkExtent3D tintExtent = glassy_ ? extent : VkExtent3D{1, 1, 1};
  if (!(made.takeImage(P::Light, extent, &light_, &lightMemory_, &lightView_) ||
        makeLightImage(gpu_, extent, &light_, &lightMemory_, &lightView_)) ||
      !(made.takeImage(P::Tint, tintExtent, &tint_, &tintMemory_, &tintView_) ||
        makeLightImage(gpu_, tintExtent, &tint_, &tintMemory_, &tintView_))) {
    freeLight();
    return false;
  }
  // At least one cell's room: an empty buffer can't be bound.
  const size_t cells = std::max<size_t>(b.cells.cells.size(), 1);
  const std::vector<uint32_t> oneCell(1, 0);
  const std::vector<uint32_t>& cellData = b.cells.cells.empty() ? oneCell : b.cells.cells;
  const std::vector<uint32_t> solidBits =
      prep && !prep->solidBits.empty() ? std::move(prep->solidBits) : blockSolidBits(b.region, b.masks);
  LightGrid grid{};
  const double perMetre = 1 / b.region.cellMetres();
  for (int a = 0; a < 3; ++a) {
    grid.origin[a] = open || lightStub_ ? -1e9f : static_cast<float>(b.region.box0[a] + b.region.offset());
    grid.blocks[a] = b.region.size[a];
    grid.atlas[a] = atlas[a];
    grid.atlasInv[a] = 1.0f / static_cast<float>(atlas[a] * side);
  }
  grid.origin[3] = static_cast<float>(perMetre);
  grid.blocks[3] = b.region.n;
  grid.atlas[3] = side;
  grid.atlasInv[3] = glassy_ ? 1.0f : 0.0f;
  const std::vector<uint32_t> noGlass(1, 0);
  const std::vector<uint32_t>& glassAt = b.masks.glassAt.empty() ? noGlass : b.masks.glassAt;
  if (!(made.take(P::Block, &blockBuffer_, &blockMemory_) ||
        makeBuffer(gpu_->allocator, b.masks.solid.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   b.masks.solid.data(), &blockBuffer_, &blockMemory_)) ||
      !(made.take(P::Cell, &cellBuffer_, &cellMemory_) ||
        makeBuffer(gpu_->allocator, cells * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cellData.data(),
                   &cellBuffer_, &cellMemory_)) ||
      !(made.take(P::Sky, &skyBuffer_, &skyMemory_) ||
        makeBuffer(gpu_->allocator, cells * sizeof(float), kCellBufferUsage, std::vector<float>(cells, 0.0f).data(),
                   &skyBuffer_, &skyMemory_)) ||
      !(made.take(P::Brick, &brickBuffer_, &brickMemory_) ||
        makeBuffer(gpu_->allocator, b.bricks.of.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   b.bricks.of.data(), &brickBuffer_, &brickMemory_)) ||
      !(made.take(P::Solid, &solidBuffer_, &solidMemory_) ||
        makeBuffer(gpu_->allocator, solidBits.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   solidBits.data(), &solidBuffer_, &solidMemory_)) ||
      !(made.take(P::GlassAt, &glassAtBuffer_, &glassAtMemory_) ||
        makeBuffer(gpu_->allocator, glassAt.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   glassAt.data(), &glassAtBuffer_, &glassAtMemory_)) ||
      !(made.take(P::Tints, &tintsBuffer_, &tintsMemory_) ||
        makeBuffer(gpu_->allocator, b.masks.tints.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   b.masks.tints.data(), &tintsBuffer_, &tintsMemory_)) ||
      !makeBuffer(gpu_->allocator, sizeof(grid), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &grid, &gridBuffer_,
                  &gridMemory_)) {
    log::error("box light: can't allocate its buffers ({} surface cells)", cells);
    freeLight();
    return false;
  }
  {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = cells * sizeof(uint32_t);
    bi.usage = kCellBufferUsage;
    VkBufferCreateInfo twice = bi;  // the lights': all of them, then without the carried one
    twice.size = 2 * bi.size;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (!(made.take(P::SunWalked, &sunWalkedBuffer_, &sunWalkedMemory_) ||
          vmaCreateBuffer(gpu_->allocator, &bi, &ai, &sunWalkedBuffer_, &sunWalkedMemory_, nullptr) == VK_SUCCESS) ||
        !(made.take(P::LampWalked, &lampWalkedBuffer_, &lampWalkedMemory_) ||
          vmaCreateBuffer(gpu_->allocator, &twice, &ai, &lampWalkedBuffer_, &lampWalkedMemory_, nullptr) == VK_SUCCESS) ||
        !(made.take(P::Carded, &cardedBuffer_, &cardedMemory_) ||
          makeBuffer(gpu_->allocator, cells * sizeof(uint32_t), kCellBufferUsage, std::vector<uint32_t>(cells, 0).data(),
                     &cardedBuffer_, &cardedMemory_))) {
      log::error("box light: can't allocate the sun's walks ({} cells)", cells);
      freeLight();
      return false;
    }
  }
  const VkDescriptorImageInfo sampled{sets_->linear, lightView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo storage{VK_NULL_HANDLE, lightView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo tintSampled{sets_->linear, tintView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo tintStorage{VK_NULL_HANDLE, tintView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo bricks{brickBuffer_, 0, VK_WHOLE_SIZE};
  const VkDescriptorBufferInfo gridInfo{gridBuffer_, 0, VK_WHOLE_SIZE};
  const VkDescriptorBufferInfo walkBuffers[kWalkBindings] = {{blockBuffer_, 0, VK_WHOLE_SIZE},
                                                             {cellBuffer_, 0, VK_WHOLE_SIZE},
                                                             {skyBuffer_, 0, VK_WHOLE_SIZE},
                                                             {},
                                                             {brickBuffer_, 0, VK_WHOLE_SIZE},
                                                             {solidBuffer_, 0, VK_WHOLE_SIZE},
                                                             {},
                                                             {glassAtBuffer_, 0, VK_WHOLE_SIZE},
                                                             {tintsBuffer_, 0, VK_WHOLE_SIZE},
                                                             {sunWalkedBuffer_, 0, VK_WHOLE_SIZE},
                                                             {scene_.lift, 0, VK_WHOLE_SIZE},
                                                             {scene_.room, 0, VK_WHOLE_SIZE},
                                                             {},
                                                             {lampsBuffer_, 0, VK_WHOLE_SIZE},
                                                             {lampWalkedBuffer_, 0, VK_WHOLE_SIZE},
                                                             {scene_.cards, 0, VK_WHOLE_SIZE},
                                                             {},
                                                             {cardedBuffer_, 0, VK_WHOLE_SIZE}};
  constexpr uint32_t kWrites = 4 + kWalkBindings;
  VkWriteDescriptorSet writes[kWrites] = {};
  for (auto& w : writes) {
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.descriptorCount = 1;
  }
  writes[0].dstSet = sets_->draw;
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[0].pImageInfo = &sampled;
  writes[1].dstSet = sets_->draw;
  writes[1].dstBinding = 1;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  writes[1].pBufferInfo = &bricks;
  writes[2].dstSet = sets_->draw;
  writes[2].dstBinding = 2;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  writes[2].pBufferInfo = &gridInfo;
  writes[3].dstSet = sets_->draw;
  writes[3].dstBinding = 6;
  writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[3].pImageInfo = &tintSampled;
  for (uint32_t i = 0, w = 4; i < kWalkBindings; ++i, ++w) {
    writes[w].dstSet = sets_->walk;
    writes[w].dstBinding = i;
    if (i == 12 || walkSampled(i)) {
      writes[w].dstSet = VK_NULL_HANDLE;  // the lights' texture (makeLampImage) and the sheets (writeImages) are written there
    } else if (walkImage(i)) {
      writes[w].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      writes[w].pImageInfo = i == 3 ? &storage : &tintStorage;
    } else {
      writes[w].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[w].pBufferInfo = &walkBuffers[i];
    }
  }
  VkWriteDescriptorSet kept[kWrites];
  uint32_t written = 0;
  for (const auto& w : writes) {
    if (w.dstSet) kept[written++] = w;
  }
  vkUpdateDescriptorSets(gpu_->device, written, kept, 0, nullptr);
  // The carry's set: the old light and buffers into the new (the device is idle here).
  if (keep) {
    const LightCarry& c = *keep;
    const VkDescriptorImageInfo images[4] = {{VK_NULL_HANDLE, c.lightView, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, lightView_, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, c.tintView, VK_IMAGE_LAYOUT_GENERAL},
                                             {VK_NULL_HANDLE, tintView_, VK_IMAGE_LAYOUT_GENERAL}};
    const VkBuffer buffers[kCarryBindings - 4] = {c.pairs,      c.runs,          c.buffers[0],       c.buffers[1],
                                                  c.buffers[2], c.buffers[3],    skyBuffer_,         sunWalkedBuffer_,
                                                  lampWalkedBuffer_, cardedBuffer_};
    VkDescriptorBufferInfo infos[kCarryBindings - 4];
    VkWriteDescriptorSet cw[kCarryBindings] = {};
    for (uint32_t i = 0; i < kCarryBindings; ++i) {
      cw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      cw[i].dstSet = carrySet_;
      cw[i].dstBinding = i;
      cw[i].descriptorCount = 1;
      if (i < 4) {
        cw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        cw[i].pImageInfo = &images[i];
      } else {
        infos[i - 4] = {buffers[i - 4], 0, VK_WHOLE_SIZE};
        cw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        cw[i].pBufferInfo = &infos[i - 4];
      }
    }
    vkUpdateDescriptorSets(gpu_->device, kCarryBindings, cw, 0, nullptr);
  }

  region_ = b.region;
  atlasBricks_ = atlas;
  cellCount_ = static_cast<uint32_t>(b.cells.cells.size());
  brickCount_ = b.bricks.count;
  top_ = b.cells.top;
  buildMs_ = b.ms;
  zStarts_ = prep && !open && !prep->zStarts.empty() ? std::move(prep->zStarts) : boxZStarts(b.region, b.cells);
  // A moved window: carried and walked over frames (recordWalks); else walked whole.
  carry_ = std::move(keep);
  if (carry_ && open) freeCarry();
  walkSky_ = walkSun_ = !carry_ && !lightStub_;
  rolling_ = rollSky_ = false;
  lightReady_ = lightStub_;  // the stand-in: nothing to walk
  stubCleared_ = VK_NULL_HANDLE;  // its images new (a handle may come round again)
  if (!carry_) {
    sunWalks_ = 0;
    cardBoxes_.clear();  // the cards' cells start unshaded
  }
  // The lights' texture: full size when there are lights (and cells to light), a texel until then.
  if (!makeLampImage(!open && cellCount_ && scene_.lights && !scene_.lights->empty(), &made) && !makeLampImage(false)) {
    freeLight();
    return false;
  }
  lampsUploaded_ = UINT64_MAX;  // their cells are this region's
  lampGrowFailed_ = false;
  if (!lightStub_) log::info("{}", stats());
  return true;
}

BoxLightBuild LightVolume::stubBoxLight() {
  BoxLightBuild b;
  BoxRegion& r = b.region;
  r.n = kLightCells;
  r.size = {1, 1, 1};
  r.dims = {r.n, r.n, r.n};
  const size_t words = static_cast<size_t>(r.words());
  b.masks.solid.assign(words, 0);
  b.masks.glass.assign(words, 0);
  b.masks.touch.assign(words, 0);
  b.masks.glassAt.assign(1, 0);
  b.masks.tints.assign(1, 0);
  b.bricks.of.assign(1, kNoBrick);
  return b;
}

void LightVolume::freeCarry() {
  if (!carry_) return;
  LightCarry& c = *carry_;
  retireImage(*gpu_, c.light, c.lightMemory, c.lightView);
  retireImage(*gpu_, c.tint, c.tintMemory, c.tintView);
  for (size_t i = 0; i < c.buffers.size(); ++i) retireBuffer(*gpu_, c.buffers[i], c.memory[i]);
  retireBuffer(*gpu_, c.pairs, c.pairsMemory);
  retireBuffer(*gpu_, c.runs, c.runsMemory);
  carry_.reset();
}

void LightVolume::recordCarry(VkCommandBuffer cmd) {
  const LightCarry& c = *carry_;
  const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  // The old light's last writes done before the kernels read it; the new
  // images cleared (a cell not carried reads as none till it's walked).
  std::vector<VkImageMemoryBarrier> bars;
  const auto bar = [&](VkImage image, VkImageLayout from, VkAccessFlags src, VkAccessFlags dst) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcAccessMask = src;
    b.dstAccessMask = dst;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = range;
    bars.push_back(b);
  };
  bar(c.light, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
  bar(c.tint, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
  bar(light_, VK_IMAGE_LAYOUT_UNDEFINED, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
  bar(tint_, VK_IMAGE_LAYOUT_UNDEFINED, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
  VkMemoryBarrier cellsIn{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  cellsIn.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  cellsIn.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cellsIn, 0, nullptr,
                       static_cast<uint32_t>(bars.size()), bars.data());
  const VkClearColorValue zero{};
  vkCmdClearColorImage(cmd, light_, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
  vkCmdClearColorImage(cmd, tint_, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
  // The new walks' buffers start at nothing (sky and carded are made zeroed).
  vkCmdFillBuffer(cmd, sunWalkedBuffer_, 0, VK_WHOLE_SIZE, 0);
  vkCmdFillBuffer(cmd, lampWalkedBuffer_, 0, VK_WHOLE_SIZE, 0);
  VkMemoryBarrier cleared{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  cleared.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  cleared.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cleared, 0, nullptr,
                       0, nullptr);
  // Each shared block's brick, border and all (its neighbours are the same
  // blocks), and the shared surface cells' walks: the sky, the sun, the
  // lights, the cards' shade (shaders/boxcarry.slang).
  CarryPush push{};
  push.atlas[0] = static_cast<uint32_t>(c.atlas[0]), push.atlas[1] = static_cast<uint32_t>(c.atlas[1]);
  push.atlas[2] = static_cast<uint32_t>(atlasBricks_[0]), push.atlas[3] = static_cast<uint32_t>(atlasBricks_[1]);
  push.misc[0] = static_cast<uint32_t>(region_.n + 2);
  push.misc[2] = c.glassy && glassy_ ? 1u : 0u;  // both full size: the sun's colour through glass
  const VkDescriptorSet carrySet = sets_->bound(carrySet_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, carryLayout_, 0, 1, &carrySet, 0, nullptr);
  for (auto [pipeline, count] : {std::pair{carryBricksPipeline, c.carry.bricks.size()}, std::pair{carryRunsPipeline, c.carry.runs.size()}}) {
    if (!count) continue;
    push.misc[1] = static_cast<uint32_t>(count);
    push.misc[3] = static_cast<uint32_t>(std::min<size_t>(count, kCarryGroups));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdPushConstants(cmd, carryLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
    vkCmdDispatch(cmd, push.misc[3], 1, 1);
  }
  VkMemoryBarrier done{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  done.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  done.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &done, 0,
                       nullptr, 0, nullptr);
}

bool LightVolume::moveWindow(uint64_t revision) {
  // A build finished: taken up if the world, its blocks and models are still
  // what it was of (else dropped; the next frame starts another).
  bool ok = true;
  if (lightJob_ && lightJob_->result.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    auto [b, prep] = lightJob_->result.get();
    const LightJob& job = *lightJob_;
    const bool fresh = lightBuilt_ && light_ && scene_.world == job.world && lightWorld_ == scene_.world &&
                       revision == job.revision && lightRevision_ == job.revision && scene_.models->built() == job.models;
    const std::array<int, 2> centre = job.centre;
    lightJob_.reset();
    if (fresh) {
      // No wait for the frames in flight: they bind copies of the sets, and
      // what they read is freed kRetireFrames on (retire).
      HITCH_SCOPE("terrain: install moved light");
      lightCentre_ = centre;
      ++windowMoves_;
      moveMs_ = b.ms;
      ok = installLight(std::move(b), revision, true, &prep);
    }
    // What's left of the job (the old window's build, which prep held on to,
    // and anything not taken) freed off the main thread: ~1 ms on a big zone.
    if (lightDropping_.valid()) lightDropping_.wait();
    lightDropping_ = jobs::async([old = std::move(prep), build = std::move(b)]() mutable {
      old = LightPrep{};
      build = BoxLightBuild{};
    });
    return ok;
  }
  if (lightJob_ || !lightBuilt_ || !light_ || !scene_.frame->focus || !region_.clipped || lightWorld_ != scene_.world ||
      lightRevision_ != revision || scene_.models->built() != scene_.models->revision()) {
    return true;
  }
  const auto centre = boxRegionMove(region_, scene_.frame->focus->x / kBlockMetres, scene_.frame->focus->z / kBlockMetres);
  if (!centre) return true;
  const BoxRegion next = boxRegionAt(region_, *centre);
  // The build reads a copy of the window's chunks (and a block round), so the
  // world can change meanwhile; whole chunks, as they're stored.
  auto blocks = std::make_shared<World>();
  const int x0 = next.lo[0] - 1, x1 = next.lo[0] + next.size[0], z0 = next.lo[2] - 1, z1 = next.lo[2] + next.size[2];
  if (!blocks->blocks().copyChunks(scene_.world->blocks(), x0, x1, z0, z1)) {
    const int size = scene_.world->blocks().shape().size;
    std::vector<std::optional<Block>> palette;
    scene_.world->blocks().forEachChunk([&](int cx, int cz, std::span<const uint16_t> cells, std::span<const Block> types) {
      if ((cx + 1) * size - 1 < x0 || cx * size > x1 || (cz + 1) * size - 1 < z0 || cz * size > z1) return;
      palette.assign(types.size(), std::nullopt);
      for (size_t i = 1; i < types.size(); ++i) palette[i] = types[i];
      blocks->blocks().putChunk(cx, cz, cells, palette);
    });
  }
  LightJob job;
  job.world = scene_.world;
  job.revision = revision;
  job.models = scene_.models->built();
  job.centre = *centre;
  // The thread also maps what carries from the light installed now (if it's
  // still the one when this lands) and makes the walks' tables.
  job.result = jobs::async([blocks, next, art = scene_.art, models = scene_.models->boxes(), from = lightBuild_,
                                               allocator = gpu_->allocator, device = gpu_->device,
                                               most3D = gpu_->caps.maxImageDimension3D,
                                               lamps = scene_.lights && !scene_.lights->empty()]() {
    std::pair<BoxLightBuild, LightPrep> out{buildBoxLight(*blocks, next, art, &models), LightPrep{}};
    const BoxLightBuild& b = out.first;
    LightPrep& prep = out.second;
    prep.from = from;
    if (from) prep.carry = boxCarry(from->region, from->cells, from->bricks, b.region, b.cells, b.bricks);
    prep.solidBits = blockSolidBits(b.region, b.masks);
    prep.zStarts = boxZStarts(b.region, b.cells);
    // Its buffers, as installLight makes them (any it can't is made there).
    PreBuffers& m = prep.made;
    m.allocator = allocator;
    const size_t cells = std::max<size_t>(b.cells.cells.size(), 1);
    const std::vector<uint32_t> zeros(cells, 0), oneCell(1, 0), noGlass(1, 0);
    const std::vector<uint32_t>& cellData = b.cells.cells.empty() ? oneCell : b.cells.cells;
    const std::vector<uint32_t>& glassAt = b.masks.glassAt.empty() ? noGlass : b.masks.glassAt;
    constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const auto make = [&](int i, size_t words, VkBufferUsageFlags usage, const void* data) {
      if (words && !makeBuffer(allocator, words * sizeof(uint32_t), usage, data, &m.buffer[i], &m.memory[i])) {
        m.buffer[i] = VK_NULL_HANDLE;
      }
    };
    make(PreBuffers::Block, b.masks.solid.size(), kStorage, b.masks.solid.data());
    make(PreBuffers::Cell, cells, kStorage, cellData.data());
    make(PreBuffers::Sky, cells, kCellBufferUsage, zeros.data());  // floats, zero
    make(PreBuffers::Brick, b.bricks.of.size(), kStorage, b.bricks.of.data());
    make(PreBuffers::Solid, prep.solidBits.size(), kStorage, prep.solidBits.data());
    make(PreBuffers::GlassAt, glassAt.size(), kStorage, glassAt.data());
    make(PreBuffers::Tints, b.masks.tints.size(), kStorage, b.masks.tints.data());
    make(PreBuffers::Carded, cells, kCellBufferUsage, zeros.data());
    {
      VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      bi.usage = kCellBufferUsage;
      VmaAllocationCreateInfo ai{};
      ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
      for (int i : {int(PreBuffers::SunWalked), int(PreBuffers::LampWalked)}) {
        bi.size = (i == PreBuffers::LampWalked ? 2 : 1) * cells * sizeof(uint32_t);  // as installLight's
        if (vmaCreateBuffer(allocator, &bi, &ai, &m.buffer[i], &m.memory[i], nullptr) != VK_SUCCESS) m.buffer[i] = VK_NULL_HANDLE;
      }
    }
    // The carry kernels' lists (installLight's, at least an entry each).
    if (prep.carry) {
      std::vector<uint32_t> pairs, runs;
      for (const auto& [f, t] : prep.carry->bricks) pairs.insert(pairs.end(), {f, t});
      for (const auto& [f, t, n] : prep.carry->runs) runs.insert(runs.end(), {f, t, n});
      if (pairs.empty()) pairs.assign(2, 0);
      if (runs.empty()) runs.assign(3, 0);
      make(PreBuffers::Pairs, pairs.size(), kStorage, pairs.data());
      make(PreBuffers::Runs, runs.size(), kStorage, runs.data());
    }
    // The light, tint and lamp textures, the sizes installLight wants.
    m.device = device;
    std::array<int, 3> atlas{};
    if (lightAtlas(b.region.n, b.bricks.count, most3D, atlas)) {
      const uint32_t side = static_cast<uint32_t>(b.region.n + 2);
      const VkExtent3D full{atlas[0] * side, atlas[1] * side, atlas[2] * side}, texel{1, 1, 1},
          twice{full.width, full.height, 2 * full.depth};  // makeLampImage's
      const VkExtent3D sizes[PreBuffers::kImages] = {full, b.masks.hasGlass() ? full : texel,
                                                     lamps && !b.cells.cells.empty() && twice.depth <= most3D ? twice : texel};
      for (int i = 0; i < PreBuffers::kImages; ++i) {
        if (makeLightImage(allocator, device, sizes[i], &m.image[i], &m.imageMemory[i], &m.view[i])) m.extent[i] = sizes[i];
      }
    }
    return out;
  });
  lightJob_ = std::move(job);
  return true;
}

// The frame's part of the lights' texture, the sun's walks due and the smoke's.
void LightVolume::update() {
  // The lights' texture, full size once there's a light (then kept till the world changes).
  if (light_ && scene_.lights && !scene_.lights->empty() && !lampFull_ && !lampGrowFailed_ && cellCount_) {
    if (!makeLampImage(true)) {
      lampGrowFailed_ = true;  // not again until the world changes
      makeLampImage(false);
    }
  }
  // The sun's walks again once it has turned a hundredth of a radian: rolled
  // over frames, unless everything is walked anyway (a new or changed world).
  const Vec3& s = scene_.frame->sunDir;
  const bool turned = s.x * walkedSun_.x + s.y * walkedSun_.y + s.z * walkedSun_.z < kSunStep;
  if (carry_ && !carry_->recorded) {
    // A moved window: its light carried across and walked over frames (recordWalks).
  } else if (walkSun_ || !lightReady_) {
    walkedSun_ = s;
    walkSun_ = true;
    rolling_ = false;
  } else if (turned && !rolling_) {
    walkedSun_ = s;
    rolling_ = true;
    rollCursor_ = 0;
  }
  // ... and when the smoke changes, and every frame while a cloud rolls out (its shadow growing).
  // A change (a cast, a clear, a reshape) is laid over every cell at once; only growth is spread over frames.
  const uint64_t smokeRevision = scene_.smoke->clouds() ? scene_.smoke->clouds()->revision() : 0;
  if (smokeRevision != smokeWalkedRevision_) composeFull_ = true;
  if (smokeRevision != smokeWalkedRevision_ || (scene_.smoke->clouds() && scene_.smoke->clouds()->growing(scene_.smoke->now()))) {
    smokeWalkedRevision_ = smokeRevision;
    composeSun_ = true;  // the walks kept, the smoke laid over them again
  }
}

// The sun's, sky's and lights' walks due this frame. inside: the room meter reads them.
LightVolume::Walked LightVolume::record(VkCommandBuffer cmd, bool newList, bool inside) {
  if (walkEveryFrame_ == 2) walkSky_ = true;
  if (walkEveryFrame_) walkSun_ = true;
  bool relight = newList || scene_.smoke->growing(), fullLight = newList;
  // With the box light off (Tier B) only the room meter reads the walks.
  // Out of a room what's due is rolled over frames (the sky and the sun, a
  // slice a frame), and a moved window's carry recorded, so they're current
  // when Bob goes in: walked whole as he went in, they held that frame up.
  bool walksRead = scene_.frame->boxLight || inside || !lightReady_;
  if (!walksRead && light_ && cellCount_) {
    if (walkSky_ || walkSun_ || composeFull_) {
      rolling_ = rollSky_ = true;
      rollCursor_ = 0;
      walkedSun_ = scene_.frame->sunDir;
      walkSky_ = walkSun_ = composeFull_ = false;
    }
    walksRead = rolling_ || (carry_ && !carry_->recorded);
  }
  if (lightStub_ && light_ && stubCleared_ != light_) {
    // Tier B's stand-in: never walked, so its images are cleared into GENERAL here.
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageMemoryBarrier b[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}, {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
    for (int i = 0; i < 2; ++i) {
      b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
      b[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b[i].image = i ? tint_ : light_;
      b[i].subresourceRange = range;
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         2, b);
    const VkClearColorValue zero{};
    vkCmdClearColorImage(cmd, light_, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    vkCmdClearColorImage(cmd, tint_, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    for (auto& x : b) {
      x.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      x.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      x.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 2, b);
    stubCleared_ = light_;
  }
  if (!lightStub_ && light_ && skyPipeline && sunPipeline && composePipeline && walksRead &&
      (walkSky_ || walkSun_ || composeSun_ || !lightReady_ || rolling_)) {
    fullLight = fullLight || walkSun_ || walkSky_ || composeFull_ || !lightReady_;
    GPU_ZONE("walks");
    recordWalks(cmd);
    relight = true;
  }
  const bool walked = relight;
  // The lights first: the cubes' light reads their list.
  bool lampsChanged = false;
  {
    GPU_ZONE("lamps");
    lampsChanged = recordLamps(cmd);
  }
  if (lampsChanged) relight = fullLight = true;
  return {relight, fullLight, walked, lampsChanged, lampsWalkedNow_};
}

void LightVolume::recordWalks(VkCommandBuffer cmd) {
  const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  auto imageBarrier = [&](VkImageLayout from, VkImageLayout to, VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                          VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    VkImageMemoryBarrier b[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}, {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
    for (int i = 0; i < 2; ++i) {
      b[i].oldLayout = from;
      b[i].newLayout = to;
      b[i].srcAccessMask = srcAccess;
      b[i].dstAccessMask = dstAccess;
      b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b[i].image = i ? tint_ : light_;
      b[i].subresourceRange = range;
    }
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 2, b);
  };
  // A moved window: the old light's shared cells copied across, the light
  // ready at once, and every cell walked again (sky and sun) over frames.
  if (carry_ && !carry_->recorded) {
    recordCarry(cmd);
    carry_->recorded = true;
    carry_->recordedAt = recordCount_;
    lightReady_ = true;
    rolling_ = rollSky_ = true;
    rollCursor_ = 0;
    walkedSun_ = scene_.frame->sunDir;
  }
  const WalkPush push = walkPush(walkedSun_, scene_.smoke->count());
  const uint32_t groups = (cellCount_ + kWalkGroup - 1) / kWalkGroup;
  constexpr VkPipelineStageFlags kReaders = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const VkDescriptorSet walkSets[2] = {sets_->bound(sets_->walk), sets_->bound(sets_->smoke)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sets_->walkLayout, 0, 2, walkSets, 0, nullptr);
  vkCmdPushConstants(cmd, sets_->walkLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  if (walkSky_ || !lightReady_) {
    // Everything that isn't a surface cell reads 0.
    imageBarrier(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, kReaders, 0,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    const VkClearColorValue zero{};
    vkCmdClearColorImage(cmd, light_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
    vkCmdClearColorImage(cmd, tint_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
    imageBarrier(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    if (groups) {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skyPipeline);
      vkCmdDispatch(cmd, groups, 1, 1);
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    }
  } else {
    // The last frames' reads are done before the sun writes over them.
    imageBarrier(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
  }
  // The sun walked (when it moved), then laid into the texels through the smoke.
  if (groups && (walkSun_ || !lightReady_)) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sunPipeline);
    vkCmdDispatch(cmd, groups, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }
  // A turning sun's share of the cells: walked and laid with this frame's sun.
  rollCount_ = 0;
  if (rolling_ && !walkSun_ && cellCount_) {
    const uint32_t frames = rollSky_ ? kMoveRollFrames : kRollFrames;
    const uint32_t n = std::min(cellCount_ - std::min(rollCursor_, cellCount_),
                                std::max(kWalkGroup, (cellCount_ + frames - 1) / frames));
    WalkPush p = walkPush(scene_.frame->sunDir, scene_.smoke->count());
    p.glass[2] = static_cast<int32_t>(rollCursor_);
    p.glass[3] = static_cast<int32_t>(n);
    vkCmdPushConstants(cmd, sets_->walkLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
    if (rollSky_) {  // a moved window: the sky's walks too, before compose reads them
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skyPipeline);
      vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sunPipeline);
    vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, composePipeline);
    vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
    rollFrom_ = rollCursor_;
    rollCount_ = n;
    rollCursor_ += n;
    if (rollCursor_ >= cellCount_) rolling_ = rollSky_ = false;
    vkCmdPushConstants(cmd, sets_->walkLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  }
  // All of it after a walk; only the smoke growing, this frame's share of a tick's worth.
  const bool rollOnly = !(walkSun_ || walkSky_ || composeSun_ || composeFull_ || !lightReady_);
  if (cellCount_ && !rollOnly) {
    const bool full = walkSun_ || walkSky_ || composeFull_ || !lightReady_;
    const uint32_t n = full ? cellCount_ : scene_.smoke->slice(cellCount_);
    WalkPush p = push;
    p.glass[2] = static_cast<int32_t>(full ? 0 : composeCursor_);
    p.glass[3] = static_cast<int32_t>(n);
    composeCursor_ = full ? 0 : (composeCursor_ + n) % cellCount_;
    vkCmdPushConstants(cmd, sets_->walkLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, composePipeline);
    vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
  }
  imageBarrier(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
               VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
  walkSky_ = walkSun_ = composeSun_ = composeFull_ = false;
  lightReady_ = true;
  if (!rollOnly) {
    cardsDirty_ = true;  // the walks laid the sun without the cards' shadows
    ++sunWalks_;
  }
}

// The lights' texture, laid out as light_ (full) or a texel (until there's a
// light), cleared before its first use; the draws' and walks' descriptors
// written. The device is idle.
bool LightVolume::makeLampImage(bool full, PreBuffers* made) {
  retireImage(*gpu_, lamp_, lampMemory_, lampView_);
  lampView_ = VK_NULL_HANDLE;
  lamp_ = VK_NULL_HANDLE;
  lampMemory_ = VK_NULL_HANDLE;
  lampFull_ = false;
  // Twice as deep: the lights past the blocks, then past the sprites and rigs too (boxlight.slang storeLamp).
  const VkExtent3D extent = full ? VkExtent3D{lightExtent_.width, lightExtent_.height, 2 * lightExtent_.depth} : VkExtent3D{1, 1, 1};
  if (extent.depth > gpu_->caps.maxImageDimension3D) return false;
  if (!(made && made->takeImage(PreBuffers::Lamp, extent, &lamp_, &lampMemory_, &lampView_)) &&
      !makeLightImage(gpu_, extent, &lamp_, &lampMemory_, &lampView_)) {
    return false;
  }
  lampFull_ = full;
  lampFresh_ = walkLamps_ = true;
  const VkDescriptorImageInfo sampled{sets_->linear, lampView_, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo storage{VK_NULL_HANDLE, lampView_, VK_IMAGE_LAYOUT_GENERAL};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  w[0].dstSet = sets_->draw;
  w[0].dstBinding = 10;
  w[0].descriptorCount = 1;
  w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  w[0].pImageInfo = &sampled;
  w[1].dstSet = sets_->walk;
  w[1].dstBinding = 12;
  w[1].descriptorCount = 1;
  w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  w[1].pImageInfo = &storage;
  vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
  return true;
}

// The lights (shaders/boxlight.slang lampMain): their list up when they or
// their strength change; walked when they or the world do, or the smoke is
// cast or cleared, and a slice a frame (a tick's worth) while it rolls out.
bool LightVolume::recordLamps(VkCommandBuffer cmd) {
  lampsWalkedNow_ = false;
  if (!light_ || !lamp_ || !lampsBuffer_) return false;
  bool changed = false;
  constexpr VkPipelineStageFlags kReaders = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const uint64_t revision = scene_.lights ? scene_.lights->revision() : 0;
  const uint64_t walkRevision = scene_.lights ? scene_.lights->walkRevision() : 0;
  const float strength = static_cast<float>(scene_.frame->lampLight);
  if (revision != lampsUploaded_ || strength != lampStrength_) {
    const size_t count = scene_.lights && cellCount_ ? std::min(scene_.lights->all().size(), Lights::kMax) : 0;
    std::vector<float> data(4 * (1 + 2 * count), 0.0f);
    data[0] = static_cast<float>(count);
    data[1] = strength;
    data[2] = static_cast<float>(kBandBlendFeet * kMetresPerFoot / region_.cellMetres());
    data[3] = static_cast<float>(kEdgeFadeFeet * kMetresPerFoot / region_.cellMetres());
    const double m = region_.cellMetres();
    for (size_t i = 0; i < count; ++i) {
      const Light& l = scene_.lights->all()[i];
      float* a = &data[4 * (1 + 2 * i)];
      a[0] = static_cast<float>(l.at.x / m - region_.box0[0] - region_.offset());
      a[1] = static_cast<float>(l.at.y / m - region_.box0[1] - region_.offset());
      a[2] = static_cast<float>(l.at.z / m - region_.box0[2] - region_.offset());
      a[3] = static_cast<float>(l.brightMetres() / m);
      a[4] = static_cast<float>(l.colour.x);
      a[5] = static_cast<float>(l.colour.y);
      a[6] = static_cast<float>(l.colour.z);
      a[7] = static_cast<float>(l.reachMetres() / m);
    }
    VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = lampsBuffer_;
    b.size = VK_WHOLE_SIZE;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, kReaders, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
    vkCmdUpdateBuffer(cmd, lampsBuffer_, 0, data.size() * sizeof(float), data.data());
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kReaders, 0, 0, nullptr, 1, &b, 0, nullptr);
    // A new list (a new region) or lights added or taken away: all walked
    // again; the carried one lit, put out or moved a light cell: its own walks.
    const uint64_t fixedRevision = scene_.lights ? scene_.lights->fixedRevision() : 0;
    if (lampsUploaded_ == UINT64_MAX || fixedRevision != lampsFixed_) walkLamps_ = true;
    else if (walkRevision != lampsWalked_) walkCarried_ = true;
    lampsWalked_ = walkRevision;
    lampsFixed_ = fixedRevision;
    if (strength != lampStrength_) lampsWalkedNow_ = true;
    lampsUploaded_ = revision;
    changed = true;
    lampStrength_ = strength;
    lampCount_ = count;
  }
  const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  ib.image = lamp_;
  ib.subresourceRange = range;
  if (lampFresh_) {
    // Everything that isn't a surface cell reads 0.
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    ib.srcAccessMask = 0;
    ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, kReaders, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
    const VkClearColorValue zero{};
    vkCmdClearColorImage(cmd, lamp_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
    ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kReaders, 0, 0, nullptr, 0, nullptr, 1, &ib);
    lampFresh_ = false;
  }
  const uint64_t smokeRevision = scene_.smoke->clouds() ? scene_.smoke->clouds()->revision() : 0;
  if (smokeRevision != lampSmoke_) {
    if (lampCount_) walkLamps_ = true;
    lampSmoke_ = smokeRevision;
  }
  const bool grow = !walkLamps_ && !walkCarried_ && lampCount_ && scene_.smoke->clouds() && scene_.smoke->clouds()->growing(scene_.smoke->now());
  // Only the box light's reads take the walked light (Tier C): Tier B's
  // lights are the field's (fieldlamp.slang), so it waits, still due, until
  // the box light is on.
  if ((!walkLamps_ && !walkCarried_ && !grow) || !lampPipeline || !cellCount_ || !scene_.frame->boxLight) return changed;
  // The last frames' reads (the draws, the room meter) are done before the walk writes over them.
  ib.oldLayout = ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  ib.srcAccessMask = 0;
  ib.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, kReaders, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
  const Light* carried = scene_.lights ? scene_.lights->carried() : nullptr;
  std::optional<CellBox> reach;  // the cells the carried one reaches
  if (CellBox b{}; carried && lampReachBox(region_, carried->at, carried->reachMetres(), b[0], b[1])) {
    for (auto& end : b) {
      for (int a = 0; a < 3; ++a) end[a] += region_.box0[a];
    }
    reach = b;
  }
  WalkPush push = walkPush(scene_.frame->sunDir, scene_.smoke->count());
  push.glass[1] = lampFull_ ? static_cast<int32_t>(lightExtent_.depth) : 0;  // the texture is there to write
  push.room0[0] = carried ? 1.0f : 0.0f;
  const VkDescriptorSet walkSets[2] = {sets_->bound(sets_->walk), sets_->bound(sets_->smoke)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sets_->walkLayout, 0, 2, walkSets, 0, nullptr);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lampPipeline);
  const bool walked = walkLamps_ || walkCarried_;
  if (walkCarried_ && !walkLamps_) {
    // Its cells now, and those it lit when last walked.
    std::vector<CellBox> boxes;
    if (reach) boxes.push_back(*reach);
    if (lampCarriedBox_) boxes.push_back(*lampCarriedBox_);
    push.room1[3] = 1.0f;
    for (const CellBox& box : mergeByRows(std::move(boxes))) lampWalkCells_ += dispatchBox(cmd, push, box);
    lampCarriedBox_ = reach;
  } else {
    const uint32_t n = walkLamps_ ? cellCount_ : scene_.smoke->slice(cellCount_);
    push.glass[2] = static_cast<int32_t>(walkLamps_ ? 0 : lampCursor_ % cellCount_);
    push.glass[3] = static_cast<int32_t>(n);
    lampCursor_ = walkLamps_ ? 0 : (lampCursor_ + n) % cellCount_;
    vkCmdPushConstants(cmd, sets_->walkLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
    lampWalkCells_ += n;
    // A slice leaves the other cells lit from where the carried one was.
    if (walkLamps_ || !lampCarriedBox_) {
      lampCarriedBox_ = reach;
    } else if (reach) {
      for (int a = 0; a < 3; ++a) {
        (*lampCarriedBox_)[0][a] = std::min((*lampCarriedBox_)[0][a], (*reach)[0][a]);
        (*lampCarriedBox_)[1][a] = std::max((*lampCarriedBox_)[1][a], (*reach)[1][a]);
      }
    }
  }
  ++lampWalks_;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kReaders, 0, 1, &mb, 0, nullptr, 0, nullptr);
  lampsWalkedNow_ = true;
  lampCardsDirty_ = true;  // laid without the casters' shadows
  walkLamps_ = walkCarried_ = false;
  return changed || walked;
}

uint32_t LightVolume::dispatchBox(VkCommandBuffer cmd, WalkPush push, const CellBox& box) {
  if (zStarts_.size() != static_cast<size_t>(region_.dims[2]) + 1) return 0;
  std::array<int, 3> lo{}, hi{};
  for (int a = 0; a < 3; ++a) {
    lo[a] = std::max(0, box[0][a] - region_.box0[a]);
    hi[a] = std::min(region_.dims[a] - 1, box[1][a] - region_.box0[a]);
    if (lo[a] > hi[a]) return 0;
  }
  const uint32_t from = zStarts_[lo[2]], to = zStarts_[hi[2] + 1];
  if (to <= from) return 0;
  push.glass[2] = static_cast<int32_t>(from);
  push.glass[3] = static_cast<int32_t>(to - from);
  for (int a = 0; a < 3; ++a) {
    push.room0[1 + a] = static_cast<float>(lo[a]);
    push.room1[a] = static_cast<float>(hi[a]);
  }
  vkCmdPushConstants(cmd, sets_->walkLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdDispatch(cmd, (to - from + kWalkGroup - 1) / kWalkGroup, 1, 1);
  return to - from;
}

// The cards' and rigs' shadows from the lights over the light cells
// (boxlight.slang lampCardMain), when one of them or a light moved, or a walk
// laid the light without them: over the cells they can shade, and those the
// last pass may have left shaded. (In the pixel it was four segments against
// every box for each one a torch in the hand lit: most of a Tier C frame.)
void LightVolume::recordLampCards(VkCommandBuffer cmd, const std::vector<float>& cards, size_t count, int feetRow) {
  if (!lampCardPipeline || !light_ || !lampFull_ || lampFresh_ || !cellCount_ || !scene_.frame->boxLight || !scene_.lights) return;
  const std::vector<Light>& lights = scene_.lights->all();
  // What the shadows hang on, to a 64th of a metre: a breath doesn't redo them every frame.
  const auto near = [](double v) { return static_cast<float>(std::round(v * 64.0) / 64.0); };
  std::vector<float> now;
  now.reserve(cards.size() + 4 * lights.size());
  for (const float v : cards) now.push_back(near(v));
  for (const Light& l : lights) now.insert(now.end(), {near(l.at.x), near(l.at.y), near(l.at.z), near(l.reachMetres())});
  if (!lampCardsDirty_ && now == lastLampCards_) return;

  std::vector<CellBox> shadows;
  const auto cast = [&](const Vec3& centre, double radius) {
    for (const Light& l : lights) {
      CellBox b{};
      if (!lampShadowBox(region_, centre, radius, l.at, l.reachMetres(), b[0], b[1])) continue;
      for (auto& end : b) {
        for (int a = 0; a < 3; ++a) end[a] += region_.box0[a];
      }
      shadows.push_back(b);
    }
  };
  const double side = kCardFramePixels / kSpritePixelsPerMetre;
  for (size_t i = 0; i < count; ++i) {  // a card, whichever way it's turned
    const float* c = &cards[4 * (1 + 2 * i)];
    cast({c[0], c[1] - (kCardFramePixels - feetRow) / kSpritePixelsPerMetre + side / 2, c[2]}, side * std::numbers::sqrt2 / 2);
  }
  const size_t rigs = static_cast<size_t>(cards[2]), rigAt = static_cast<size_t>(cards[3]);
  for (size_t i = 0; i < rigs; ++i) {
    const float* c = &cards[4 * (rigAt + 2 * i)];
    cast({c[0], c[1], c[2]}, c[3]);
  }
  shadows = mergeByRows(std::move(shadows));
  std::vector<CellBox> boxes = shadows;
  boxes.insert(boxes.end(), lampBoxes_.begin(), lampBoxes_.end());
  boxes = mergeByRows(std::move(boxes));
  lampBoxes_ = std::move(shadows);
  lastLampCards_ = std::move(now);
  lampCardsDirty_ = false;
  if (boxes.empty()) return;

  GPU_ZONE("lamp cards");
  constexpr VkPipelineStageFlags kReaders = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, kReaders, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  const VkDescriptorSet walkSets[2] = {sets_->bound(sets_->walk), sets_->bound(sets_->smoke)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sets_->walkLayout, 0, 2, walkSets, 0, nullptr);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lampCardPipeline);
  WalkPush push = walkPush(scene_.frame->sunDir, scene_.smoke->count());
  push.room0[0] = scene_.lights->carried() ? 1.0f : 0.0f;
  push.glass[1] = static_cast<int32_t>(lightExtent_.depth);
  for (const CellBox& box : boxes) lampCardCells_ += dispatchBox(cmd, push, box);
  ++lampCardPasses_;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kReaders, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

// The cards' and rigs' sun shadows over the light cells; count: the sprites' cards at cards' front.
void LightVolume::recordCards(VkCommandBuffer cmd, const std::vector<float>& cards, size_t count, int feetRow) {
  // The cards' sun shadows into the light cells (boxlight.slang cardMain):
  // when they moved, or the walks laid the sun over them again.
  // After a rolled slice of the sun's walks, the cards over just those cells.
  const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  // Moved: the cards, or the rigs' boxes by a centimetre or so (a breath
  // shouldn't redo the cells every frame).
  std::vector<float> moved = cards;
  for (size_t i = 4 * (1 + 2 * count); i < moved.size(); ++i) moved[i] = std::round(moved[i] * 64.0f) / 64.0f;
  if (cardsDirty_ || moved != lastCards_) cardsMovedAt_ = now;
  // Every cell while they move and for the fade after (the shadows easing).
  const bool cardsAll = cardsDirty_ || moved != lastCards_ || now - cardsMovedAt_ <= kCardFade + 0.05;
  // Only the cells the shadows can reach: each caster swept away from the sun
  // to the floor (boxlight.h cardShadowBox, rigShadowBox), however long the
  // shadow, with the last pass's boxes so a shadow moved off its cells clears.
  // Global light cells, so a moved window keeps them. Casters apart are boxes
  // apart: an NPC across the zone doesn't take in the cells between.
  std::vector<CellBox> shadows;
  const auto take = [&](std::array<int, 3> lo, std::array<int, 3> hi) {
    for (int a = 0; a < 3; ++a) lo[a] += region_.box0[a], hi[a] += region_.box0[a];
    shadows.push_back({lo, hi});
  };
  if (light_) {
    std::array<int, 3> lo{}, hi{};
    const Vec3& sun = scene_.frame->sunDir;
    for (size_t i = 0; i < count; ++i) {
      const float* c = &cards[4 * (1 + 2 * i)];
      if (cardShadowBox(region_, {c[0], c[1], c[2]}, feetRow, kCardFramePixels, sun, lo, hi)) take(lo, hi);
    }
    // The rigs' spheres, two float4 each (shaders/rigshadow.slang).
    const size_t rigs = static_cast<size_t>(cards[2]), rigAt = static_cast<size_t>(cards[3]);
    for (size_t i = 0; i < rigs; ++i) {
      const float* c = &cards[4 * (rigAt + 2 * i)];
      if (rigShadowBox(region_, {c[0], c[1], c[2]}, c[3], sun, lo, hi)) take(lo, hi);
    }
  }
  std::vector<CellBox> boxes = shadows;
  boxes.insert(boxes.end(), cardBoxes_.begin(), cardBoxes_.end());
  boxes = mergeByRows(std::move(boxes));
  if (!cardPipeline || !light_ || !lightReady_ || !cellCount_ || !(cardsAll || rollCount_)) return;
  // The cells left shaded: this pass's boxes when it went over all of the
  // last one's, else (a rolled slice) both.
  cardBoxes_ = cardsAll ? mergeByRows(std::move(shadows)) : boxes;
  lastCards_ = moved;
  cardsDirty_ = false;
  // The fade's share this frame (cardMain; room0 isn't read there otherwise). A
  // rolled slice (the sun's walks laid again) shades at once.
  const float fade = cardsAll ? static_cast<float>(std::clamp(now - cardPassAt_, 0.0, kCardFade / 2) / kCardFade) : 1.0f;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  bool any = false;
  for (const CellBox& box : boxes) {
    // The box's z rows are one run of the cells (they ascend by z): that run,
    // or its share of a rolled slice; the shader skips the rest of the box's outside.
    std::array<int, 3> lo{}, hi{};
    bool inside = zStarts_.size() == static_cast<size_t>(region_.dims[2]) + 1;
    for (int a = 0; a < 3; ++a) {
      lo[a] = std::max(0, box[0][a] - region_.box0[a]);
      hi[a] = std::min(region_.dims[a] - 1, box[1][a] - region_.box0[a]);
      inside = inside && lo[a] <= hi[a];
    }
    if (!inside) continue;
    uint32_t from = zStarts_[lo[2]], to = zStarts_[hi[2] + 1];
    if (!cardsAll) from = std::max(from, rollFrom_), to = std::min(to, rollFrom_ + rollCount_);
    if (to <= from) continue;
    const uint32_t n = to - from;
    if (!any) {  // no cell is in two boxes: one barrier for them all
      any = true;
      cardPassAt_ = now;
      ++cardPasses_;
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
      const VkDescriptorSet walkSets[2] = {sets_->bound(sets_->walk), sets_->bound(sets_->smoke)};
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sets_->walkLayout, 0, 2, walkSets, 0, nullptr);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cardPipeline);
    }
    cardCells_ += n;
    WalkPush push = walkPush(scene_.frame->sunDir, scene_.smoke->count());
    push.glass[2] = static_cast<int32_t>(from);
    push.glass[3] = static_cast<int32_t>(n);
    for (int a = 0; a < 3; ++a) {
      push.room0[1 + a] = static_cast<float>(lo[a]);
      push.room1[a] = static_cast<float>(hi[a]);
    }
    push.room0[0] = fade;
    vkCmdPushConstants(cmd, sets_->walkLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (n + kWalkGroup - 1) / kWalkGroup, 1, 1);
  }
  if (!any) return;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &mb, 0,
                       nullptr, 0, nullptr);
}

void LightVolume::freeLight() {
  // Freed once no frame in flight reads them (their sets' copies may).
  retireImage(*gpu_, light_, lightMemory_, lightView_);
  retireImage(*gpu_, tint_, tintMemory_, tintView_);
  tintView_ = VK_NULL_HANDLE;
  tint_ = VK_NULL_HANDLE;
  tintMemory_ = VK_NULL_HANDLE;
  glassy_ = false;
  walkTints_ = false;
  retireImage(*gpu_, lamp_, lampMemory_, lampView_);
  lampView_ = VK_NULL_HANDLE;
  lamp_ = VK_NULL_HANDLE;
  lampMemory_ = VK_NULL_HANDLE;
  lampFull_ = false;
  for (auto [buffer, memory] : {std::pair{&blockBuffer_, &blockMemory_}, std::pair{&cellBuffer_, &cellMemory_},
                                std::pair{&skyBuffer_, &skyMemory_}, std::pair{&brickBuffer_, &brickMemory_},
                                std::pair{&gridBuffer_, &gridMemory_}, std::pair{&solidBuffer_, &solidMemory_},
                                std::pair{&glassAtBuffer_, &glassAtMemory_}, std::pair{&tintsBuffer_, &tintsMemory_},
                                std::pair{&sunWalkedBuffer_, &sunWalkedMemory_},
                                std::pair{&lampWalkedBuffer_, &lampWalkedMemory_},
                                std::pair{&cardedBuffer_, &cardedMemory_}}) {
    retireBuffer(*gpu_, *buffer, *memory);
    *buffer = VK_NULL_HANDLE;
    *memory = VK_NULL_HANDLE;
  }
  lightView_ = VK_NULL_HANDLE;
  light_ = VK_NULL_HANDLE;
  lightMemory_ = VK_NULL_HANDLE;
  cellCount_ = brickCount_ = 0;
  lightReady_ = false;
}

// jobs::async's futures don't wait as they go (std::async's did): the build
// reads the art through scene_.art and the leftovers hold buffers of the allocator.
void LightVolume::waitLightJobs() {
  if (lightJob_) {
    if (lightJob_->result.valid()) lightJob_->result.wait();
    lightJob_.reset();
  }
  if (lightDropping_.valid()) lightDropping_.wait();  // it may hold buffers
}

std::string LightVolume::stats() const {
  if (!light_) return "box light: not built (no world)";
  if (lightStub_) return "box light: off in Tier B (the field lights it; the room meter is fieldroom.slang's)";
  const auto& d = region_.dims;
  const int side = region_.n + 2;
  const double mb = static_cast<double>(atlasBricks_[0] * atlasBricks_[1] * atlasBricks_[2]) * side * side * side * 4 /
                    1048576;
  return std::format(
      "box light: {} cells a block, {} x {} x {} cells, {} surface cells in {} bricks ({:.1f} MB), built in {:.0f} ms, "
      "the sun walked {} times; {} card passes over {} cells; the lights walked {} times over {} cells, {} of their card passes "
      "over {}{}{}{}",
      region_.n, d[0], d[1], d[2], cellCount_, brickCount_, mb * (1 + glassy_ + 2 * lampFull_), buildMs_, sunWalks_,
      cardPasses_, cardCells_, lampWalks_, lampWalkCells_, lampCardPasses_, lampCardCells_,
      glassy_ ? ", glass tints the sun" : "",
      lampCount_ ? std::format(", {} light{}", lampCount_, lampCount_ == 1 ? "" : "s") : "",
      region_.clipped ? std::format("; the world is wider: a window of blocks x {}..{}, z {}..{}, moved {} times{}",
                                    region_.lo[0], region_.lo[0] + region_.size[0] - 1, region_.lo[2],
                                    region_.lo[2] + region_.size[2] - 1, windowMoves_,
                                    windowMoves_ ? std::format(" (the last built in {:.0f} ms, off the main thread)", moveMs_)
                                                 : std::string{})
                      : std::string{});
}

}  // namespace bxbe
