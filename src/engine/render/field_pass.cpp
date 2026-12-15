#include "engine/render/field_pass.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <chrono>
#include <format>
#include <memory>
#include <utility>

#include "engine/gpu.h"
#include "engine/hitch.h"
#include "engine/jobs.h"
#include "engine/log.h"
#include "engine/pipecache.h"
#include "engine/render/scale_spec.h"
#include "engine/shaders.h"
#include "engine/world/model.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

struct ViewPush {
  float inverseViewProjection[4][4];
  float origin[4];
  int32_t tiles[4];
  int32_t extent[4];
};
static_assert(sizeof(ViewPush) == 112);

// Rebuilt whole once edits have left this share of the pool behind.
constexpr double kLeakedShare = 0.5;
constexpr int kViewSteps = 1024;
constexpr size_t kHeaderWords = 20;  // fieldcommon.slang kFieldHeader

}  // namespace

bool FieldPass::create(Gpu& gpu) {
  gpu_ = &gpu;
  VkDevice dev = gpu.device;
  const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {39, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // Tier A: the TLAS
  };
  VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dsl.bindingCount = gpu.rayQuery ? 4 : 3;
  dsl.pBindings = bindings;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &setLayout_) != VK_SUCCESS) return false;
  const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ViewPush)};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &setLayout_;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &push;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &layout_) != VK_SUCCESS) return false;
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
                                        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = 1;
  dp.poolSizeCount = gpu.rayQuery ? 3 : 2;
  dp.pPoolSizes = sizes;
  if (vkCreateDescriptorPool(dev, &dp, nullptr, &pool_) != VK_SUCCESS) return false;
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = pool_;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &setLayout_;
  return vkAllocateDescriptorSets(dev, &da, &set_) == VK_SUCCESS;
}

namespace {
// jobs::async's futures don't wait as they go (std::async's did): waited for
// where the old code's would have.
template <class T>
void waitFor(const std::future<T>& f) {
  if (f.valid()) f.wait();
}
}  // namespace

// The jobs read field_ (an edit writes it, through this; a moved window's
// build reads its band) or hold the last one: done before the members go.
FieldPass::~FieldPass() {
  waitEdit();
  if (job_) waitFor(job_->result);
  waitFor(dropping_);
}

void FieldPass::destroy() {
  if (!gpu_) return;
  waitEdit();
  edit_.reset();
  dropJob();
  waitFor(dropping_);
  VkDevice dev = gpu_->device;
  vkDeviceWaitIdle(dev);
  freeBuffers();
  if (pipeline_) vkDestroyPipeline(dev, pipeline_, nullptr);
  if (layout_) vkDestroyPipelineLayout(dev, layout_, nullptr);
  if (setLayout_) vkDestroyDescriptorSetLayout(dev, setLayout_, nullptr);
  if (pool_) vkDestroyDescriptorPool(dev, pool_, nullptr);
  pipeline_ = VK_NULL_HANDLE, layout_ = VK_NULL_HANDLE, setLayout_ = VK_NULL_HANDLE, pool_ = VK_NULL_HANDLE;
  set_ = VK_NULL_HANDLE, scene_ = VK_NULL_HANDLE;
  field_ = Field{};
  built_ = false;
  gpu_ = nullptr;
}

bool FieldPass::buildPipeline(const ShaderLibrary& shaders, const PipelineCache& cache) {
  VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cp.stage.module = shaders.module("field.view");
  cp.stage.pName = "main";
  cp.stage.pSpecializationInfo = scaleSpecialization();
  cp.layout = layout_;
  VkPipeline built = VK_NULL_HANDLE;
  if (!cp.stage.module || vkCreateComputePipelines(gpu_->device, cache.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
    log::error("the field view's pipeline didn't build");
    return pipeline_ != VK_NULL_HANDLE;
  }
  if (pipeline_) vkDestroyPipeline(gpu_->device, pipeline_, nullptr);
  pipeline_ = built;
  return true;
}

void FieldPass::setScene(VkAccelerationStructureKHR tlas) {
  if (!set_ || !tlas || !gpu_->rayQuery) return;
  VkWriteDescriptorSetAccelerationStructureKHR as{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
  as.accelerationStructureCount = 1;
  as.pAccelerationStructures = &tlas;
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.pNext = &as;
  w.dstSet = set_;
  w.dstBinding = 39;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
  vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
}

void FieldPass::setRt(bool on) {
  if (on == rt_) return;
  waitEdit();  // its thread fills rtEdited_
  rt_ = on;
  rtReady_ = false;
  rtEdited_.clear();
  rtChange_ = RtChange{true, 0, 0, {}};  // the TLAS emptied; on, the build below fills it
  if (on && built_) editWhole_ = true;  // a whole build, which makes its rectangles
  if (built_ && tiles_.mapped) writeHeader();
}

void FieldPass::resize(VkImageView scene) {
  scene_ = scene;
  if (!set_ || !scene) return;
  const VkDescriptorImageInfo image{VK_NULL_HANDLE, scene, VK_IMAGE_LAYOUT_GENERAL};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = set_;
  w.dstBinding = 0;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  w.pImageInfo = &image;
  vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
}

// The chunks holding blocks x0..x1, z0..z1, copied: what a thread builds from.
static std::shared_ptr<World> copyChunks(const World& world, int x0, int x1, int z0, int z1) {
  auto copy = std::make_shared<World>();
  if (copy->blocks().copyChunks(world.blocks(), x0, x1, z0, z1)) return copy;
  const int size = world.blocks().shape().size;
  std::vector<std::optional<Block>> palette;
  world.blocks().forEachChunk([&](int cx, int cz, std::span<const uint16_t> cells, std::span<const Block> types) {
    if ((cx + 1) * size - 1 < x0 || cx * size > x1 || (cz + 1) * size - 1 < z0 || cz * size > z1) return;
    palette.assign(types.size(), std::nullopt);
    for (size_t i = 1; i < types.size(); ++i) palette[i] = types[i];
    copy->blocks().putChunk(cx, cz, cells, palette);
  });
  return copy;
}

// A whole build, off the main thread on a copy of the window's chunks (the
// distance band takes most of a second on a big zone), and its buffers made
// and filled there (a 100 MB copy held the frame up 20 ms as it landed).
// Until it lands the old field stays (a moved window), or there's none (a
// load: the box light's sun stands in). Edits made meanwhile are applied to it after, from the log.
void FieldPass::rebuild(const std::array<int, 2>* centre) {
  std::array<int, 2> keep{};
  if (!centre && built_ && builtWorld_ == world_ && world_->loads() == loads_ && field_.region.clipped) {
    keep = {field_.region.lo[0] + field_.region.size[0] / 2, field_.region.lo[2] + field_.region.size[2] / 2};
    centre = &keep;
  }
  std::array<int, 2> focus{};
  if (!centre && focus_) {
    focus = {static_cast<int>(std::lround(focus_->x / kBlockMetres)), static_cast<int>(std::lround(focus_->z / kBlockMetres))};
    centre = &focus;
  }
  HITCH_SCOPE("field: rebuild (copy chunks)");
  // The same blocks as the last build (a moved window): its span stands, so
  // no walk over the whole world for it (1.1 ms on a big zone).
  const bool sameBlocks = built_ && builtWorld_ == world_ && world_->loads() == loads_ &&
                          revision_ == world_->blocks().revision() && field_.region.clipped &&
                          field_.region.n == fieldLayout().voxels;
  const BoxRegion region = sameBlocks && centre ? boxRegionAt(field_.region, *centre)
                                                : boxLightRegion(*world_, fieldLayout().voxels, centre);
  // A moved window over the same blocks and models: the tiles both cover
  // keep their band (most of a build's time), read from field_ on the thread.
  const bool reuses = built_ && builtWorld_ == world_ && world_->loads() == loads_ && !edit_ && !editWhole_ &&
                      revision_ == world_->blocks().revision() && fieldModels_ == modelRevision_ &&
                      fieldArt_ == artGeneration_ && field_.region.lo != region.lo;
  const Field* reuse = reuses ? &field_ : nullptr;
  auto copy = copyChunks(*world_, region.lo[0] - 1, region.lo[0] + region.size[0], region.lo[2] - 1, region.lo[2] + region.size[2]);
  Job job;
  job.world = world_;
  job.loads = world_->loads();
  job.revision = world_->blocks().revision();
  job.boxes = boxes_;
  job.models = modelRevision_;
  job.art = artGeneration_;
  job.reuses = reuses;
  job.rt = rt_;
  // The spare given to the thread (no frame reads it); none, and none in use: a load.
  const bool load = !tiles_.buffer;
  // (Still in the frames in flight just after a landing: new ones made instead.)
  const bool spareFree = frames_ >= spareFreeAt_;
  Buffer spareTiles = spareFree ? std::exchange(spareTiles_, Buffer{}) : Buffer{};
  Buffer spareBricks = spareFree ? std::exchange(spareBricks_, Buffer{}) : Buffer{};
  job.result = jobs::async([copy, boxes = boxes_, region, art = art_, allocator = gpu_->allocator, load,
                                 spareTiles, spareBricks, reuse, rt = rt_]() mutable {
    Built b{buildField(*copy, boxes, region, art, reuse, !rt), {}, {}, {}, {}, {}, false};
    if (rt) {
      HITCH_SCOPE("field thread: rt rectangles");
      b.rt = rtFieldRects(b.field);
      b.hasRt = true;
    }
    const VkDeviceSize tb = tileBytes(b.field), bb = brickBytes(b.field);
    const auto drop = [&](Buffer& x) {
      if (x.buffer) vmaDestroyBuffer(allocator, x.buffer, x.memory);
      x = Buffer{};
    };
    // The spare if it has the room, else new ones.
    const auto take = [&](Buffer& spare, VkDeviceSize bytes, Buffer& to) {
      if (spare.buffer && spare.size >= bytes) {
        to = std::exchange(spare, Buffer{});
        return true;
      }
      drop(spare);
      return makeMapped(allocator, bytes, to);
    };
    const bool made = take(spareTiles, tb, b.tiles) && take(spareBricks, bb, b.bricks);
    drop(spareTiles), drop(spareBricks);
    if (made) {
      HITCH_SCOPE("field thread: fill");
      fill(allocator, b.field, b.tiles, b.bricks);
    } else {  // uploaded on the main thread as it lands, into the old buffers if they fit
      drop(b.tiles), drop(b.bricks);
    }
    // A load (behind its loading screen): the first spare made and its pages touched.
    if (made && load) {
      if (makeMapped(allocator, tb, b.spareTiles) && makeMapped(allocator, bb, b.spareBricks)) {
        std::memset(b.spareTiles.mapped, 0, b.spareTiles.size);
        std::memset(b.spareBricks.mapped, 0, b.spareBricks.size);
      } else {
        drop(b.spareTiles), drop(b.spareBricks);
      }
    }
    return b;
  });
  job_ = std::move(job);
  ++rebuilds_;
}

void FieldPass::update() {
  if (!gpu_) return;
  ++frames_;
  if (!world_) {
    release();
    return;
  }
  // An edit landing; until it does, the field is its thread's.
  if (edit_) {
    if (edit_->wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
      editsSince_.boxes.push_back(editBox_);
      return;
    }
    const Edited e = edit_->get();
    edit_.reset();
    ++edits_;
    ++changes_;
    if (rtReady_ && e != Edited::Whole) {
      for (auto& g : rtEdited_) rtChange_.groups.push_back(std::move(g));
    }
    rtEdited_.clear();
    if (e == Edited::Upload) dirty_ = true;
    if (e == Edited::Whole) editWhole_ = true;
    else editsSince_.boxes.push_back(editBox_);
  }
  const uint64_t modelRevision = models_ ? models_->revision : 0;
  if (modelRevision != modelRevision_) {
    boxes_ = models_ ? models_->boxes() : std::vector<ModelBox>{};
    modelRevision_ = modelRevision;
  }
  // A whole build landed: the field it was of, brought up to date below.
  if (job_ && job_->result.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    HITCH_SCOPE("field: build landed");
    Job job = std::move(*job_);
    job_.reset();
    Built b = job.result.get();
    if (job.world == world_ && job.loads == world_->loads()) {
      waitFor(dropping_);
      dropping_ = jobs::async([old = std::move(field_)]() mutable { old = Field{}; });
      field_ = std::move(b.field);
      {
        const Vec3 o = field_.origin();
        const auto d = field_.dims();
        const double v = field_.layout.voxelMetres();
        box_ = {o.x, o.y, o.z, o.x + d[0] * v, o.y + d[1] * v, o.z + d[2] * v};
      }
      fieldBoxes_ = std::move(job.boxes);
      fieldModels_ = job.models;
      fieldArt_ = job.art;
      builtWorld_ = world_;
      loads_ = job.loads;
      revision_ = job.revision;
      built_ = dirty_ = true;
      editsSince_.whole = true;
      // Tier A: the TLAS made of this field this frame, or (made without) asked again.
      rtReady_ = rt_ && b.hasRt;
      rtChange_ = RtChange{true, rtReady_ ? field_.groupsX() : 0, rtReady_ ? field_.groupsZ() : 0, {}};
      if (rtReady_) {
        for (size_t i = 0; i < b.rt.size(); ++i) rtChange_.groups.emplace_back(static_cast<int>(i), std::move(b.rt[i]));
      } else if (rt_) {
        editWhole_ = true;
      }
      if (b.tiles.buffer) {
        // Its buffers swapped in, no wait: the terrain's frames in flight
        // bind copies of its sets, so the old pair stays theirs a few frames,
        // then is the next spare (spareFreeAt_). Only the field's own view
        // binds its set itself.
        if (frames_ <= viewedAt_ + kSpareFrames) vkDeviceWaitIdle(gpu_->device);
        spareFreeAt_ = frames_ + kSpareFrames;
        for (Buffer* x : {&spareTiles_, &spareBricks_}) {
          if (x->buffer) vmaDestroyBuffer(gpu_->allocator, x->buffer, x->memory);
          *x = Buffer{};
        }
        spareTiles_ = std::exchange(tiles_, b.tiles), spareBricks_ = std::exchange(bricks_, b.bricks);
        if (!spareTiles_.buffer || !spareBricks_.buffer) {
          for (Buffer* x : {&spareTiles_, &spareBricks_}) {
            if (x->buffer) vmaDestroyBuffer(gpu_->allocator, x->buffer, x->memory);
          }
          spareTiles_ = std::exchange(b.spareTiles, Buffer{}), spareBricks_ = std::exchange(b.spareBricks, Buffer{});
        }
        b.tiles = b.bricks = Buffer{};
        writeHeader();
        writeBuffers();
        ++changes_;
        dirty_ = false;
      }
    }
    for (Buffer* x : {&b.tiles, &b.bricks, &b.spareTiles, &b.spareBricks}) {
      if (x->buffer) vmaDestroyBuffer(gpu_->allocator, x->buffer, x->memory);
    }
  }
  const bool stale = !built_ || builtWorld_ != world_ || world_->loads() != loads_;
  // A moved window's build reading field_: edits wait till it lands (they're
  // found then, against the blocks' revision; then applied to the new field).
  if (!stale && job_ && job_->reuses) {
    if (dirty_ && upload()) dirty_ = false;
    return;
  }
  if (stale) {
    if (!job_ || job_->world != world_ || job_->loads != world_->loads()) {
      dropJob();  // its world may be going away
      if (built_) release();
      rebuild(nullptr);
      // A zone loading: waited for, unless a loading screen is up meanwhile.
      if (!asyncLoad) {
        job_->result.wait();
        update();
      }
    }
    return;
  }
  // Edits: the blocks changed since, the tiles cubes came into or left.
  // (Only when they changed: a tree is thousands of cubes, sorted to compare.)
  std::vector<std::array<int, 3>> tiles;
  if (fieldModels_ != modelRevision_) {
    tiles = modelTilesChanged(fieldBoxes_, boxes_);
    fieldBoxes_ = boxes_;
    fieldModels_ = modelRevision_;
  }
  bool whole = std::exchange(editWhole_, false);
  // New art: the glass's images made again.
  if (fieldArt_ != artGeneration_ && (!job_ || job_->art != artGeneration_)) whole = true;
  const uint64_t revision = world_->blocks().revision();
  if (revision != revision_) {
    std::vector<std::array<int, 3>> changed;
    if (world_->blocks().changesSince(revision_, changed)) {
      tiles.insert(tiles.end(), changed.begin(), changed.end());
    } else {
      whole = true;
    }
    revision_ = revision;
  }
  if (!whole && !tiles.empty()) {
    // Their chunks copied (the world may change meanwhile), the tiles redone there.
    int x0 = INT_MAX, x1 = INT_MIN, z0 = INT_MAX, z1 = INT_MIN;
    for (const auto& t : tiles) x0 = std::min(x0, t[0] - 1), x1 = std::max(x1, t[0] + 1), z0 = std::min(z0, t[2] - 1), z1 = std::max(z1, t[2] + 1);
    editBox_ = {INT_MAX, INT_MAX, INT_MAX, INT_MIN, INT_MIN, INT_MIN};
    for (const auto& t : tiles) {
      for (int a = 0; a < 3; ++a) editBox_[a] = std::min(editBox_[a], t[a]), editBox_[3 + a] = std::max(editBox_[3 + a], t[a]);
    }
    // Its thread writes the mapped buffers as it goes: the frames till it
    // lands may see any of it, so it's an edit from now (and again as it lands).
    editsSince_.boxes.push_back(editBox_);
    rtEdited_.clear();
    edit_ = jobs::async([this, copy = copyChunks(*world_, x0, x1, z0, z1), boxes = boxes_,
                         tiles = std::move(tiles), upload = dirty_, art = art_, rt = rt_ && rtReady_]() {
      if (!updateField(field_, *copy, boxes, tiles, art)) return Edited::Whole;
      if (rt) {  // Tier A: the edit's groups' rectangles made again
        const auto& lo = field_.region.lo;
        const std::array<int, 3> a{editBox_[0] - lo[0], editBox_[1] - lo[1], editBox_[2] - lo[2]};
        const std::array<int, 3> b{editBox_[3] - lo[0], editBox_[4] - lo[1], editBox_[5] - lo[2]};
        for (int g : rtGroupsOf(field_, a, b)) rtEdited_.emplace_back(g, rtGroupRects(field_, g % field_.groupsX(), g / field_.groupsX()));
      }
      if (field_.leaked > kLeakedShare * static_cast<double>(field_.bricks.size() / kBrickWords) ||
          field_.distLeaked > kLeakedShare * static_cast<double>(field_.dists.size() / kDistWords)) {
        return Edited::Whole;
      }
      if (upload || !fits()) return Edited::Upload;
      copyIn();
      return Edited::Copied;
    });
    return;
  }
  if (!job_) {
    if (whole) {
      rebuild(nullptr);
    } else if (focus_ && frames_ >= spareFreeAt_) {
      // The player near a side the world goes on past: the window moves
      // (once the spare it builds into is out of the frames in flight).
      if (const auto centre = boxRegionMove(field_.region, focus_->x / kBlockMetres, focus_->z / kBlockMetres)) rebuild(&*centre);
    }
  }
  if (dirty_ && upload()) dirty_ = false;
}

void FieldPass::waitEdit() const {
  if (edit_) edit_->wait();
}

void FieldPass::release() {
  waitEdit();
  edit_.reset();
  editWhole_ = false;
  editsSince_.whole = true;
  dropJob();
  if (!built_ && !tiles_.buffer) return;
  if (gpu_) vkDeviceWaitIdle(gpu_->device);
  freeBuffers();
  field_ = Field{};
  rtReady_ = false;
  rtEdited_.clear();
  rtChange_ = RtChange{true, 0, 0, {}};
  boxes_.clear();
  fieldBoxes_.clear();
  built_ = false;
  builtWorld_ = nullptr;
  loads_ = modelRevision_ = UINT64_MAX;
}

void FieldPass::freeBuffers() {
  for (Buffer* b : {&tiles_, &bricks_, &spareTiles_, &spareBricks_}) {
    if (b->buffer) vmaDestroyBuffer(gpu_->allocator, b->buffer, b->memory);
    *b = Buffer{};
  }
}

void FieldPass::dropJob() {
  if (!job_) return;
  Built b = job_->result.get();
  for (Buffer* x : {&b.tiles, &b.bricks, &b.spareTiles, &b.spareBricks}) {
    if (x->buffer) vmaDestroyBuffer(gpu_->allocator, x->buffer, x->memory);
  }
  job_.reset();
}

VkDeviceSize FieldPass::tileBytes(const Field& f) {
  return (kHeaderWords + f.tiles.size() + f.tops.size() + f.groupTops.size()) * sizeof(uint32_t);
}

VkDeviceSize FieldPass::brickBytes(const Field& f) {
  return std::max<VkDeviceSize>(64, (f.bricks.size() + f.dists.size() + f.glass.size() + f.albedos.size()) * sizeof(uint32_t));
}

bool FieldPass::makeMapped(VmaAllocator allocator, VkDeviceSize bytes, Buffer& b) {
  // Room to grow by edits without making it again.
  const VkDeviceSize size = bytes + bytes / 4;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO;
  ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  if (vmaCreateBuffer(allocator, &bi, &ai, &b.buffer, &b.memory, &info) != VK_SUCCESS) {
    log::error("field: no memory for {} bytes", size);
    b = Buffer{};
    return false;
  }
  b.mapped = info.pMappedData;
  b.size = size;
  return true;
}

bool FieldPass::upload() {
  HITCH_SCOPE("field: upload");
  ++changes_;
  // Written over in place where they're big enough (as an edit's thread
  // does); outgrown, new ones and the old retired (Gpu::retire): the terrain's
  // frames in flight bind copies of its sets, so nothing waits for them. Only
  // the field's own view binds its set itself.
  if (!fits() && frames_ <= viewedAt_ + kSpareFrames) vkDeviceWaitIdle(gpu_->device);
  bool rewrite = false;
  for (auto [b, bytes] : {std::pair{&tiles_, tileBytes(field_)}, std::pair{&bricks_, brickBytes(field_)}}) {
    if (b->buffer && b->size >= bytes) continue;
    if (b->buffer) {
      gpu_->retire.add([gpu = gpu_, buffer = b->buffer, memory = b->memory] { vmaDestroyBuffer(gpu->allocator, buffer, memory); });
    }
    *b = Buffer{};
    if (!makeMapped(gpu_->allocator, bytes, *b)) {
      freeBuffers();
      built_ = false;
      return false;
    }
    rewrite = true;
  }
  copyIn();
  if (rewrite) writeBuffers();
  return true;
}

bool FieldPass::fits() const {
  return tiles_.buffer && bricks_.buffer && tiles_.size >= tileBytes(field_) && bricks_.size >= brickBytes(field_);
}

void FieldPass::fill(VmaAllocator allocator, const Field& f, const Buffer& tiles, const Buffer& bricks) {
  uint32_t* t = static_cast<uint32_t*>(tiles.mapped) + kHeaderWords;
  if (!f.tiles.empty()) {
    std::memcpy(t, f.tiles.data(), f.tiles.size() * sizeof(uint32_t));
    std::memcpy(t + f.tiles.size(), f.tops.data(), f.tops.size() * sizeof(int32_t));
    std::memcpy(t + f.tiles.size() + f.tops.size(), f.groupTops.data(), f.groupTops.size() * sizeof(int32_t));
  }
  uint32_t* b = static_cast<uint32_t*>(bricks.mapped);
  if (!f.bricks.empty()) std::memcpy(b, f.bricks.data(), f.bricks.size() * sizeof(uint32_t));
  b += f.bricks.size();
  if (!f.dists.empty()) std::memcpy(b, f.dists.data(), f.dists.size() * sizeof(uint32_t));
  b += f.dists.size();
  if (!f.glass.empty()) std::memcpy(b, f.glass.data(), f.glass.size() * sizeof(uint32_t));
  b += f.glass.size();
  if (!f.albedos.empty()) std::memcpy(b, f.albedos.data(), f.albedos.size() * sizeof(uint32_t));
  vmaFlushAllocation(allocator, tiles.memory, 0, VK_WHOLE_SIZE);
  vmaFlushAllocation(allocator, bricks.memory, 0, VK_WHOLE_SIZE);
}

void FieldPass::copyIn() {
  fill(gpu_->allocator, field_, tiles_, bricks_);
  writeHeader();
}

void FieldPass::setCaustics(double strength) {
  if (strength == caustics_) return;
  waitEdit();  // its thread may be writing the header
  caustics_ = strength;
  ++changes_;  // what a march answers changed (the texel cache's sun store)
  editsSince_.whole = true;
  if (!tiles_.buffer) return;
  vkDeviceWaitIdle(gpu_->device);  // a frame in flight may be reading it
  writeHeader();
}

void FieldPass::setSun(SunShadow mode, double angular, double glassAngular) {
  glassAngular = std::min(glassAngular, angular);
  if (mode == sunMode_ && angular == sunAngular_ && glassAngular == glassAngular_) return;
  waitEdit();  // its thread may be writing the header
  sunMode_ = mode, sunAngular_ = angular, glassAngular_ = glassAngular;
  ++changes_;  // what a march answers changed (the texel cache's sun store)
  editsSince_.whole = true;
  if (!tiles_.buffer) return;
  vkDeviceWaitIdle(gpu_->device);  // a frame in flight may be reading it
  writeHeader();
}

// fieldcommon.slang's header: origin and voxel, tiles, leaves, the sun.
void FieldPass::writeHeader() {
  uint32_t h[kHeaderWords] = {};
  auto f = [&](size_t i, double v) {
    const float x = static_cast<float>(v);
    std::memcpy(&h[i], &x, sizeof x);
  };
  const Vec3 o = field_.origin();
  f(0, o.x), f(1, o.y), f(2, o.z), f(3, field_.layout.voxelMetres());
  for (int a = 0; a < 3; ++a) h[4 + a] = static_cast<uint32_t>(field_.region.size[a]);
  f(7, leafExtinction() * field_.layout.voxelMetres());
  h[8] = static_cast<uint32_t>(sunMode_);
  f(9, std::tan(sunAngular_ / 2));
  h[10] = static_cast<uint32_t>(field_.bricks.size());  // where the band's bricks start
  f(11, sunPenumbraCapVoxels(field_.layout.voxelMetres()));  // the penumbra's widest, voxels
  h[12] = static_cast<uint32_t>(field_.bricks.size() + field_.dists.size());  // where the glass's images start
  h[13] = field_.hasGlass ? 1u : 0u;
  h[14] = static_cast<uint32_t>(field_.bricks.size() + field_.dists.size() + field_.glass.size());  // where the albedos start
  f(15, std::tan(glassAngular_ / 2));  // the disc the glass's colour is taken over (fieldSunRay)
  f(16, caustics_);  // glass_caustics: the caustics' strength (fieldPaneEntered)
  h[17] = rt_ && rtReady_ ? 1u : 0u;  // Tier A: the TLAS holds this field (fieldcommon.slang FIELD_RT)
  std::memcpy(tiles_.mapped, h, sizeof h);
  vmaFlushAllocation(gpu_->allocator, tiles_.memory, 0, sizeof h);
}

void FieldPass::writeBuffers() {
  const VkDescriptorBufferInfo infos[2] = {{tiles_.buffer, 0, VK_WHOLE_SIZE}, {bricks_.buffer, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  for (int i = 0; i < 2; ++i) {
    w[i].dstSet = set_;
    w[i].dstBinding = static_cast<uint32_t>(1 + i);
    w[i].descriptorCount = 1;
    w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
}

void FieldPass::record(VkCommandBuffer cmd, VkExtent2D extent) {
  if (!viewing() || !tiles_.buffer || !scene_) return;
  viewedAt_ = frames_;
  ViewPush push{};
  const Mat4 inv = inverse(viewProjection_);
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) push.inverseViewProjection[r][c] = inv.m[r][c];
  }
  const Vec3 o = field_.origin();
  push.origin[0] = static_cast<float>(o.x), push.origin[1] = static_cast<float>(o.y), push.origin[2] = static_cast<float>(o.z);
  push.origin[3] = static_cast<float>(field_.layout.voxelMetres());
  for (int a = 0; a < 3; ++a) push.tiles[a] = field_.region.size[a];
  push.tiles[3] = static_cast<int32_t>(view_);
  push.extent[0] = static_cast<int32_t>(extent.width), push.extent[1] = static_cast<int32_t>(extent.height);
  push.extent[2] = kViewSteps;
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set_, 0, nullptr);
  vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdDispatch(cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
}

std::string FieldPass::probe(double px, double py, VkExtent2D extent) const {
  waitEdit();
  if (!built_) return "field: not built";
  const Mat4 inv = inverse(viewProjection_);
  const double nx = (px + 0.5) / extent.width * 2 - 1, ny = (py + 0.5) / extent.height * 2 - 1;
  auto unproject = [&](double depth) {
    const auto p = inv.apply(nx, ny, depth, 1);
    return Vec3{p[0] / p[3], p[1] / p[3], p[2] / p[3]};
  };
  const Vec3 nearP = unproject(1.0), farP = unproject(0.5);
  const Vec3 d = (farP - nearP).normalized();
  const double vm = field_.layout.voxelMetres();
  const Vec3 o = (nearP - field_.origin()) * (1 / vm);
  const FieldHit hit = marchField(field_, o, d, 1e6);
  if (!hit.hit) return std::format("field ray: no hit ({} steps)", hit.steps);
  const int F = field_.layout.voxels;
  const Vec3 at = field_.origin() + (o + d * hit.t) * vm;
  return std::format("field ray: voxel {} {} {} (tile {} {} {}), axis {}, {} steps, at {:.3f} {:.3f} {:.3f} m",
                     hit.voxel[0], hit.voxel[1], hit.voxel[2], field_.region.lo[0] + hit.voxel[0] / F,
                     field_.region.lo[1] + hit.voxel[1] / F, field_.region.lo[2] + hit.voxel[2] / F, hit.axis, hit.steps,
                     at.x, at.y, at.z);
}

std::string FieldPass::summary() const {
  waitEdit();
  if (!built_) return "field: not built (it runs on Tier B and A: `tier b`)";
  return std::format("{}; {} rebuilds, {} edits", fieldSummary(field_), rebuilds_, edits_);
}

}  // namespace bxbe
