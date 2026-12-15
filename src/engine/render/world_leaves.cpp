#include "engine/render/world_leaves.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/hitch.h"
#include "engine/log.h"
#include "engine/render/gpu_buffers.h"
#include "engine/render/world_frame.h"
#include "engine/render/world_models.h"
#include "engine/render/world_sets.h"
#include "engine/world/trees.h"
#include "engine/world/world.h"

namespace bxbe {

bool WorldLeaves::create(Gpu& gpu, WorldSets& sets) {
  gpu_ = &gpu;
  sets_ = &sets;
  return write({});
}

void WorldLeaves::destroy() {
  if (!gpu_) return;
  if (light_) vmaDestroyBuffer(gpu_->allocator, light_, lightMemory_);
  if (buffer_) vmaDestroyBuffer(gpu_->allocator, buffer_, memory_);
  light_ = buffer_ = VK_NULL_HANDLE, lightMemory_ = memory_ = VK_NULL_HANDLE;
  generation_ = UINT64_MAX;  // written again on a new device
  asks_ = false;
  gpu_ = nullptr;
}

void WorldLeaves::relight() {
  left_ = count_;
  sunOnly_ = false;
  lampsLit_ = UINT64_MAX;
}

void WorldLeaves::updateBlocks(const World* world, uint64_t revision, const WorldModels& models) {
  // The leaves placed as blocks: found again when the blocks change, drawn again when they did.
  if (world != world_ || revision != revision_) {
    // An edit away from leaves (none in or round its tiles, none shown there before) leaves them be.
    std::vector<std::array<int, 3>> changed;
    bool near = true;
    if (world && world == world_ && world->blocks().changesSince(revision_, changed)) {
      std::set<std::array<int, 3>> shownTiles;
      const auto floorDiv = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
      const int g = kModelUnits / kGrid;
      for (const ModelLeaf& l : blockLeaves_.shown) {
        std::array<int, 3> t{};
        for (int a = 0; a < 3; ++a) t[a] = floorDiv((l.centre[a] + kModelUnits / 2 - g / 2) / g, kGrid);
        shownTiles.insert(t);
      }
      const auto leafy = [&](int x, int y, int z) {
        const Block* b = world->block(x, y, z);
        if (!b) return false;
        for (const Part& p : b->view()) {
          if (isLeavesMaterial(p.material)) return true;
        }
        return false;
      };
      near = false;
      for (const auto& c : changed) {
        if (shownTiles.contains(c)) near = true;
        for (int dx = -1; dx <= 1 && !near; ++dx) {
          for (int dy = -1; dy <= 1 && !near; ++dy) {
            for (int dz = -1; dz <= 1 && !near; ++dz) near = leafy(c[0] + dx, c[1] + dy, c[2] + dz);
          }
        }
        if (near) break;
      }
    }
    world_ = world;
    revision_ = revision;
    BlockLeaves found = !near ? blockLeaves_ : world ? blockLeaves(*world) : BlockLeaves{};
    if (!(found == blockLeaves_)) {
      blockLeaves_ = std::move(found);
      build(true, models);
    }
  }
}

// The most cells a side a merged leaf quad takes: 4 (2 m) cut the big oak's
// faces 3.1x; its light is read at its corners.
constexpr int kLeafSpan = 4;

// The leaf faces drawn - the trees' and the leaves placed as blocks - merged
// into quads (world/trees.h mergeLeafFaces), two float4 each
// (shaders/windcommon.slang): centre (metres), face x 4 + species + its
// bottom's height; half sizes, its top's. Kept unless the trees placed, the
// library or (blocksChanged) the blocks' leaves changed.
void WorldLeaves::build(bool blocksChanged, const WorldModels& models) {
  std::vector<float> leaves;
  std::vector<std::pair<const void*, std::array<int, 3>>> leafy;
  if (models.placed()) {
    for (const PlacedModel& p : models.placed()->placed) {
      if (!p.leaves.empty()) leafy.push_back({p.model, p.origin});
    }
  }
  const bool leavesKept = !blocksChanged && leafy == builtFor_ && generation_ == models.libraryGeneration();
  // Each set of leaf cells (a tree's, the blocks') merged into quads.
  const int kCellUnits = kModelUnits / kGrid;
  const auto addQuads = [&](const std::vector<ModelLeaf>& shown, int species) {
    if (shown.empty()) return;
    // The cells on their lattice, from the first.
    const auto ref = shown[0].centre;
    std::vector<ShownLeaf> cells;
    cells.reserve(shown.size());
    for (const ModelLeaf& l : shown) {
      ShownLeaf s;
      for (int a = 0; a < 3; ++a) s.at[a] = (l.centre[a] - ref[a]) / kCellUnits;
      s.height = l.height;
      s.faces = l.faces;
      cells.push_back(s);
    }
    for (const LeafQuad& q : mergeLeafFaces(cells, kLeafSpan)) {
      float c[3];
      for (int a = 0; a < 3; ++a) c[a] = static_cast<float>((ref[a] + q.centre[a] * kCellUnits) * kModelTexelMetres);
      const float cell = static_cast<float>(kCellUnits * kModelTexelMetres);
      leaves.insert(leaves.end(), {c[0], c[1], c[2],
                                   static_cast<float>(q.face * 4 + std::max(species, 0)) +
                                       std::min(static_cast<float>(q.hLo), 0.999f),
                                   static_cast<float>(q.half1) * cell, static_cast<float>(q.half2) * cell,
                                   std::min(static_cast<float>(q.hHi), 0.999f), 0.0f});
    }
  };
  if (!leavesKept) {
    if (models.placed()) {
      for (const PlacedModel& p : models.placed()->placed) addQuads(p.leaves, p.model->leafSpecies);
    }
    addQuads(blockLeaves_.shown, kBlockLeafSpecies);
    builtFor_ = std::move(leafy);
    write(leaves);
  }
  generation_ = models.libraryGeneration();
}

// The leaf buffer made again: the head (the wind's, written each frame, and
// the species' ramps), then the cubes. Its binding written. The device is idle.
bool WorldLeaves::write(const std::vector<float>& cubes) {
  constexpr size_t kHead = 20;  // windcommon.slang kLeafHead
  std::vector<float> data(kHead * 4, 0.0f);
  data[0] = 1;  // the wind along +x, a breeze
  data[1] = 1;
  const auto species = treeSpecies();
  for (size_t s = 0; s < std::min<size_t>(species.size(), 4); ++s) {
    const auto& ramp = species[s].ramp;
    if (ramp.empty()) continue;
    for (size_t k = 0; k < 4; ++k) {
      const auto& c = ramp[std::min(ramp.size() - 1, k * (ramp.size() - 1) / 3)];
      for (int a = 0; a < 3; ++a) {
        const double v = c[a] / 255.0;
        data[(4 + s * 4 + k) * 4 + a] = static_cast<float>(v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4));
      }
    }
  }
  const uint32_t count = static_cast<uint32_t>(cubes.size() / 8);
  data[3 * 4] = static_cast<float>(count);
  data.insert(data.end(), cubes.begin(), cubes.end());
  // The order, until the first sort: as listed.
  const size_t orderAt = data.size();
  data.resize(orderAt + (count + 3) / 4 * 4, 0.0f);
  for (uint32_t i = 0; i < count; ++i) std::memcpy(&data[orderAt + i], &i, sizeof i);
  cubes_ = cubes;
  sortedFor_ = {0, 0, 0};  // sorted again on the next frame
  retireBuffer(*gpu_, buffer_, memory_);  // a frame in flight may read the old ones: no wait
  buffer_ = VK_NULL_HANDLE;
  count_ = 0;
  if (!makeBuffer(gpu_->allocator, data.size() * sizeof(float),
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, data.data(), &buffer_, &memory_)) {
    log::error("trees: can't allocate {} leaf quads", count);
    return false;
  }
  // The light: 8 float4 a face (leaflight.slang), lit in full on the next frame.
  retireBuffer(*gpu_, light_, lightMemory_);
  light_ = VK_NULL_HANDLE;
  const std::vector<float> dark(std::max<size_t>(count, 1) * 8 * 4, 0.0f);
  if (!makeBuffer(gpu_->allocator, dark.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dark.data(), &light_,
                  &lightMemory_)) {
    log::error("trees: can't allocate the light of {} leaf cubes", count);
    return false;
  }
  {
    const VkDescriptorBufferInfo lightInfo{light_, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet lw{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    lw.dstSet = sets_->smoke;
    lw.dstBinding = 4;
    lw.descriptorCount = 1;
    lw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    lw.pBufferInfo = &lightInfo;
    vkUpdateDescriptorSets(gpu_->device, 1, &lw, 0, nullptr);
  }
  count_ = count;
  cursor_ = 0;
  left_ = count;
  lampsLit_ = UINT64_MAX;
  sunOnly_ = false;
  full_ = true;
  const VkDescriptorBufferInfo info{buffer_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = sets_->draw;
  w.dstBinding = 13;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  w.pBufferInfo = &info;
  vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
  if (sets_->kernel) {  // GI's leaf asks (texelgi.slang leafAskMain)
    w.dstSet = sets_->kernel;
    vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
    asks_ = true;
  }
  return true;
}

void WorldLeaves::recordWind(VkCommandBuffer cmd, const TerrainFrame& frame) {
  GPU_ZONE("leaf order");
  const double wl = std::hypot(frame.wind.x, frame.wind.z);
  const float fx = frame.focus ? static_cast<float>(frame.focus->x) : 0.0f;
  const float fy = frame.focus ? static_cast<float>(frame.focus->y) : 0.0f;
  const float fz = frame.focus ? static_cast<float>(frame.focus->z) : 0.0f;
  const float head[12] = {static_cast<float>(wl > 0 ? frame.wind.x / wl : 1), static_cast<float>(frame.windStrength),
                          static_cast<float>(wl > 0 ? frame.wind.z / wl : 0), 0,
                          fx, fy, fz, frame.focus ? 1.0f : 0.0f,
                          static_cast<float>(frame.forward.x), static_cast<float>(frame.forward.y),
                          static_cast<float>(frame.forward.z), 0};
  static_assert(sizeof head == 12 * sizeof(float));  // [3] (the count) stays as written
  // The cubes nearest the camera first, when the view has turned.
  std::vector<uint32_t> sorted;
  const Vec3& f = frame.forward;
  if (count_ && f.x * sortedFor_.x + f.y * sortedFor_.y + f.z * sortedFor_.z < 0.995) {
    sortedFor_ = f;
    std::vector<std::pair<float, uint32_t>> order(count_);
    for (uint32_t i = 0; i < count_; ++i) {
      const float* c = &cubes_[8 * i];
      order[i] = {static_cast<float>(c[0] * f.x + c[1] * f.y + c[2] * f.z), i};
    }
    std::sort(order.begin(), order.end());
    sorted.reserve(count_);
    for (const auto& [d, i] : order) sorted.push_back(i);
  }
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = buffer_;
  b.size = VK_WHOLE_SIZE;
  b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  vkCmdUpdateBuffer(cmd, buffer_, 0, sizeof head, head);
  constexpr VkDeviceSize kHeadBytes = 20 * 4 * sizeof(float);  // windcommon.slang kLeafHead
  const size_t bytes = sorted.size() * sizeof(uint32_t), orderAt = kHeadBytes + cubes_.size() * sizeof(float);
  for (size_t at = 0; at < bytes; at += 65536) {
    vkCmdUpdateBuffer(cmd, buffer_, orderAt + at, std::min<size_t>(65536, bytes - at),
                      reinterpret_cast<const uint8_t*>(sorted.data()) + at);
  }
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 1, &b,
                       0, nullptr);
}

void WorldLeaves::recordLight(VkCommandBuffer cmd, const TerrainFrame& frame, const Light& in) {
  // The leaves' light, when what it reads changed: all of it when the
  // lights did, else (the sun rolling round) a slice a frame.
  const uint32_t leafSkip = in.skip & 4u;
  // Tier B's: through the field, when it changes or the sun turns (a slice a frame).
  // The sun turning relights their sun alone (their sky doesn't move with
  // it), unless a whole relight is under way.
  if (in.field) {
    const bool turned = frame.sunDir.x * litSun_.x + frame.sunDir.y * litSun_.y + frame.sunDir.z * litSun_.z < std::cos(0.001);
    if (in.fieldChanges != litField_) {
      sunOnly_ = false;
      left_ = count_;
    } else if (turned) {
      sunOnly_ = sunOnly_ || !left_;
      left_ = count_;
    }
    if (in.fieldChanges != litField_ || turned) litField_ = in.fieldChanges, litSun_ = frame.sunDir;
  }
  // Tier B's leaves read neither the box light nor its lights: only the skip mask relights them here.
  const bool leafBox = !in.field && (in.walked || in.lampsChanged || frame.boxLight != litWithBox_);
  if (leafBox || leafSkip != litSkip_) {
    sunOnly_ = false;
    if ((!in.field && (in.lampsChanged || frame.boxLight != litWithBox_)) || leafSkip != litSkip_) full_ = true;
    left_ = count_;
    litWithBox_ = frame.boxLight;
    litSkip_ = leafSkip;
  }
  {
    GPU_ZONE("leaf light");
    recordSlice(cmd, frame, in);
  }
  // Tier B's lights on the leaves, all of them whenever the list changes.
  if (in.field && lampsLit_ != in.lampUploads && count_) {
    GPU_ZONE("leaf lamps");
    lampsLit_ = in.lampUploads;
    dispatch(cmd, frame, in, 0, count_, 2.0f);
  }
}

// The leaves' light (shaders/leaflight.slang): the cubes left to light,
// all of them when full_, else a slice of kLeafSlice a frame round
// the list. After the walks and the lights; before the draw reads it.
void WorldLeaves::recordSlice(VkCommandBuffer cmd, const TerrainFrame& frame, const Light& in) {
  constexpr uint32_t kLeafSlice = 2048;  // faces
  if (!lightPipeline || !count_ || !left_) return;
  const uint32_t n = full_ ? left_ : std::min(left_, kLeafSlice);
  const uint32_t first = cursor_;
  cursor_ = (cursor_ + n) % count_;
  facesLit_ += n;
  left_ -= n;
  if (!left_) full_ = false;
  dispatch(cmd, frame, in, first, n, sunOnly_ ? 1.0f : 0.0f);
}

// The leaves' kernel over n faces from `first`; mode 0 all, 1 the sun alone, 2 Tier B's lamps alone.
void WorldLeaves::dispatch(VkCommandBuffer cmd, const TerrainFrame& frame, const Light& in, uint32_t first, uint32_t n,
                           float mode) {
  WorldPush push{};
  push.light[2] = frame.boxLight && in.boxMade ? 1.0f : 0.0f;
  push.debug[0] = static_cast<float>(in.skip);
  push.sun[0] = static_cast<float>(frame.sunDir.x);
  push.sun[1] = static_cast<float>(frame.sunDir.y);
  push.sun[2] = static_cast<float>(frame.sunDir.z);
  push.sun[3] = static_cast<float>(frame.sun);
  push.misc[0] = static_cast<float>(first);
  push.misc[1] = static_cast<float>(n);
  push.misc[2] = static_cast<float>(count_);
  push.misc[3] = mode;
  // The walks' writes before the reads; last frame's draw before the writes.
  VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  m.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &m, 0, nullptr, 0, nullptr);
  const VkDescriptorSet sets[2] = {sets_->bound(sets_->draw), sets_->bound(sets_->smoke)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sets_->computeLayout, 0, 2, sets, 0, nullptr);
  vkCmdPushConstants(cmd, sets_->computeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lightPipeline);
  vkCmdDispatch(cmd, (n * 4 + 63) / 64, 1, 1);
  m.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 1, &m, 0, nullptr, 0,
                       nullptr);
}

}  // namespace bxbe
