#include "engine/render/rt_pass.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <format>

#include "engine/gpu.h"
#include "engine/hitch.h"
#include "engine/log.h"

namespace bxbe {
namespace {

constexpr VkDeviceSize kScratchBatch = 64ull << 20;  // the most scratch a batch of BLAS builds takes
constexpr uint64_t kRetireFrames = 3;                 // the frames in flight and one
constexpr uint32_t kMinInstances = 256;

VkDeviceSize alignUp(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1) / a * a; }

}  // namespace

bool RtPass::create(Gpu& gpu) {
  gpu_ = &gpu;
  VkPhysicalDeviceAccelerationStructurePropertiesKHR props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  p2.pNext = &props;
  vkGetPhysicalDeviceProperties2(gpu.physical, &p2);
  scratchAlign_ = std::max<VkDeviceSize>(props.minAccelerationStructureScratchOffsetAlignment, 1);
  tlasDirty_ = true;
  return ensureRoom(kMinInstances);  // a TLAS from the start: its descriptors are written once made
}

void RtPass::destroy() {
  if (!gpu_) return;
  for (Group& g : groups_) retire(g.blas);
  groups_.clear();
  retire(tlas_);
  tlas_ = {};
  retire(scratch_);
  scratch_ = {};
  retire(tlasScratch_);
  tlasScratch_ = {};
  for (Buffer& b : instances_) retire(b), b = {};
  freeRetired(true);
  pending_.clear();
  tlasCapacity_ = instanceCapacity_ = 0;
  gpu_ = nullptr;
}

bool RtPass::makeBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host, Buffer& out, VkDeviceSize align) {
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = std::max<VkDeviceSize>(size, 16);
  bi.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO;
  if (host) ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  const VkResult r = align ? vmaCreateBufferWithAlignment(gpu_->allocator, &bi, &ai, align, &out.buffer, &out.memory, &info)
                           : vmaCreateBuffer(gpu_->allocator, &bi, &ai, &out.buffer, &out.memory, &info);
  if (r != VK_SUCCESS) {
    log::error("rt: a buffer of {} bytes failed ({})", bi.size, static_cast<int>(r));
    out = {};
    return false;
  }
  out.mapped = info.pMappedData;
  out.size = bi.size;
  VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  da.buffer = out.buffer;
  out.address = vkGetBufferDeviceAddress(gpu_->device, &da);
  return true;
}

bool RtPass::makeAccel(VkAccelerationStructureTypeKHR type, VkDeviceSize size, Accel& out) {
  if (!makeBuffer(size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false, out.buffer)) return false;
  VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
  ci.buffer = out.buffer.buffer;
  ci.size = size;
  ci.type = type;
  if (vkCreateAccelerationStructureKHR(gpu_->device, &ci, nullptr, &out.as) != VK_SUCCESS) {
    log::error("rt: vkCreateAccelerationStructureKHR failed");
    retire(out.buffer);
    out = {};
    return false;
  }
  VkAccelerationStructureDeviceAddressInfoKHR da{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
  da.accelerationStructure = out.as;
  out.address = vkGetAccelerationStructureDeviceAddressKHR(gpu_->device, &da);
  return true;
}

void RtPass::retire(Buffer b) {
  if (!b.buffer) return;
  retired_.push_back({[gpu = gpu_, b] { vmaDestroyBuffer(gpu->allocator, b.buffer, b.memory); }, frame_ + kRetireFrames});
}

void RtPass::retire(Accel a) {
  if (a.as) {
    retired_.push_back({[gpu = gpu_, as = a.as] { vkDestroyAccelerationStructureKHR(gpu->device, as, nullptr); },
                        frame_ + kRetireFrames});
  }
  retire(a.buffer);
}

void RtPass::freeRetired(bool all) {
  // In order: an AS before its buffer.
  auto it = retired_.begin();
  for (; it != retired_.end() && (all || it->at <= frame_); ++it) it->free();
  retired_.erase(retired_.begin(), it);
}

void RtPass::apply(RtChange change) {
  if (change.whole) {
    for (Group& g : groups_) retire(g.blas);
    groupsX_ = change.groupsX, groupsZ_ = change.groupsZ;
    groups_.assign(static_cast<size_t>(groupsX_) * groupsZ_, Group{});
    pending_.clear();
    tlasDirty_ = true;
    ensureRoom(static_cast<uint32_t>(groups_.size()));  // here, not in record(): its descriptors are written before the frame
  }
  for (auto& [index, rects] : change.groups) {
    if (index < 0 || index >= static_cast<int>(groups_.size())) continue;
    // A later change to the same group replaces one still waiting.
    std::erase_if(pending_, [&](const auto& p) { return p.first == index; });
    pending_.emplace_back(index, std::move(rects));
  }
}

void RtPass::clear() { apply(RtChange{true, 0, 0, {}}); }

void RtPass::record(VkCommandBuffer cmd) {
  if (!gpu_) return;
  ++frame_;
  freeRetired(false);
  if (pending_.empty() && !tlasDirty_ && tlas_.as) return;
  HITCH_SCOPE("rt: builds");
  // The frames before may still read the TLAS this rebuilds (WAR), and the BLAS builds come first.
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  constexpr VkPipelineStageFlags kReaders =
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
  if (!pending_.empty()) buildGroups(cmd);
  mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
  mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
  vkCmdPipelineBarrier(cmd, kReaders | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &mb, 0, nullptr, 0, nullptr);
  if (!buildTlas(cmd)) return;
  mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
  mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, kReaders, 0, 1, &mb, 0, nullptr, 0,
                       nullptr);
  tlasDirty_ = false;
}

void RtPass::buildGroups(VkCommandBuffer cmd) {
  const auto t0 = std::chrono::steady_clock::now();
  struct Build {
    int index = 0;
    Buffer input;
    std::array<VkAccelerationStructureGeometryKHR, kRtGeometries> geometries{};
    std::array<VkAccelerationStructureBuildRangeInfoKHR, kRtGeometries> ranges{};
    VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    VkDeviceSize scratch = 0;
  };
  std::vector<Build> builds;
  builds.reserve(pending_.size());
  for (auto& [index, rects] : pending_) {
    Group& g = groups_[static_cast<size_t>(index)];
    retire(g.blas);
    g = Group{};
    if (rects.empty()) continue;
    std::array<uint32_t, kRtGeometries> count{};
    for (const RtRect& r : rects) ++count[r.geometry];
    std::array<uint32_t, kRtGeometries> first{};  // each geometry's first rectangle
    for (int i = 1; i < kRtGeometries; ++i) first[i] = first[i - 1] + count[i - 1];
    const VkDeviceSize quads = rects.size(), vertexBytes = quads * 4 * 3 * sizeof(float);
    Build b;
    b.index = index;
    if (!makeBuffer(vertexBytes + quads * 6 * sizeof(uint32_t),
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true, b.input, 16)) {
      continue;
    }
    float* vertices = static_cast<float*>(b.input.mapped);
    uint32_t* indices = reinterpret_cast<uint32_t*>(static_cast<char*>(b.input.mapped) + vertexBytes);
    std::array<uint32_t, kRtGeometries> at = first;
    for (const RtRect& r : rects) {
      const uint32_t q = at[r.geometry]++, local = q - first[r.geometry];
      const auto c = rtQuadCorners(r);
      for (int i = 0; i < 4; ++i) {
        vertices[(q * 4 + i) * 3 + 0] = static_cast<float>(c[i].x);
        vertices[(q * 4 + i) * 3 + 1] = static_cast<float>(c[i].y);
        vertices[(q * 4 + i) * 3 + 2] = static_cast<float>(c[i].z);
      }
      // Indices from the geometry's own first vertex: corners 0 1 2, 0 2 3 (rt_scene.h).
      const uint32_t v = local * 4, tri[6] = {v, v + 1, v + 2, v, v + 2, v + 3};
      std::memcpy(&indices[q * 6], tri, sizeof tri);
    }
    vmaFlushAllocation(gpu_->allocator, b.input.memory, 0, VK_WHOLE_SIZE);
    std::array<uint32_t, kRtGeometries> prims{};
    for (int i = 0; i < kRtGeometries; ++i) {
      VkAccelerationStructureGeometryKHR& geo = b.geometries[i];
      geo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      geo.flags = i >= kRtSeeThrough ? 0 : VK_GEOMETRY_OPAQUE_BIT_KHR;
      auto& tr = geo.geometry.triangles;
      tr.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
      tr.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
      tr.vertexData.deviceAddress = b.input.address + static_cast<VkDeviceSize>(first[i]) * 4 * 3 * sizeof(float);
      tr.vertexStride = 3 * sizeof(float);
      tr.maxVertex = std::max(count[i] * 4, 1u) - 1;
      tr.indexType = VK_INDEX_TYPE_UINT32;
      tr.indexData.deviceAddress = b.input.address + vertexBytes + static_cast<VkDeviceSize>(first[i]) * 6 * sizeof(uint32_t);
      prims[i] = count[i] * 2;
      b.ranges[i] = {prims[i], 0, 0, 0};
    }
    b.info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    b.info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    b.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    b.info.geometryCount = kRtGeometries;
    b.info.pGeometries = b.geometries.data();
    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(gpu_->device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &b.info,
                                            prims.data(), &sizes);
    if (!makeAccel(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, sizes.accelerationStructureSize, g.blas)) {
      retire(b.input);
      continue;
    }
    g.triangles = static_cast<uint32_t>(quads * 2);
    b.info.dstAccelerationStructure = g.blas.as;
    b.scratch = alignUp(sizes.buildScratchSize, scratchAlign_);
    builds.push_back(std::move(b));
  }
  pending_.clear();
  lastBuilt_ = static_cast<uint32_t>(builds.size());
  if (builds.empty()) return;
  // In batches of at most kScratchBatch of scratch (one build larger than that alone).
  VkDeviceSize most = 0;
  for (const Build& b : builds) most = std::max(most, b.scratch);
  const VkDeviceSize want = std::max(most, std::min(kScratchBatch, [&] {
                                       VkDeviceSize s = 0;
                                       for (const Build& b : builds) s += b.scratch;
                                       return s;
                                     }()));
  if (scratch_.size < want) {
    retire(scratch_);
    scratch_ = {};
    if (!makeBuffer(want, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, scratch_, scratchAlign_)) return;
  }
  size_t i = 0;
  bool firstBatch = true;
  while (i < builds.size()) {
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
    VkDeviceSize used = 0;
    while (i < builds.size() && (infos.empty() || used + builds[i].scratch <= scratch_.size)) {
      Build& b = builds[i++];
      b.info.pGeometries = b.geometries.data();
      b.info.scratchData.deviceAddress = scratch_.address + used;
      used += b.scratch;
      infos.push_back(b.info);
      ranges.push_back(b.ranges.data());
    }
    if (!firstBatch) {  // the scratch again: the batch before done with it
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
      mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                           VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    firstBatch = false;
    vkCmdBuildAccelerationStructuresKHR(cmd, static_cast<uint32_t>(infos.size()), infos.data(), ranges.data());
  }
  for (Build& b : builds) retire(b.input);
  tlasDirty_ = true;
  ++builds_;
  lastFillMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool RtPass::ensureRoom(uint32_t n) {
  if (n <= instanceCapacity_ && instances_[0].buffer && tlas_.as) return true;
  // Room for the instances: the ring of host buffers, and the TLAS itself (a new one: its descriptors written again).
  const uint32_t cap = std::max({kMinInstances, std::bit_ceil(std::max(n, 1u)), instanceCapacity_});
  for (Buffer& b : instances_) {
    retire(b);
    b = {};
    if (!makeBuffer(cap * sizeof(VkAccelerationStructureInstanceKHR),
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true, b, 16)) {
      return false;
    }
  }
  instanceCapacity_ = cap;
  VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
  geo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
  geo.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
  VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
  info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  info.geometryCount = 1;
  info.pGeometries = &geo;
  VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  vkGetAccelerationStructureBuildSizesKHR(gpu_->device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &cap,
                                          &sizes);
  retire(tlas_);
  tlas_ = {};
  retire(tlasScratch_);
  tlasScratch_ = {};
  if (!makeAccel(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, sizes.accelerationStructureSize, tlas_) ||
      !makeBuffer(sizes.buildScratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, tlasScratch_, scratchAlign_)) {
    return false;
  }
  tlasCapacity_ = cap;
  ++tlasGeneration_;
  tlasDirty_ = true;
  return true;
}

bool RtPass::buildTlas(VkCommandBuffer cmd) {
  if (!tlas_.as) return false;
  Buffer& inst = instances_[frame_ % kInstanceRing];
  auto* out = static_cast<VkAccelerationStructureInstanceKHR*>(inst.mapped);
  uint32_t k = 0;
  for (size_t i = 0; i < groups_.size() && k < instanceCapacity_; ++i) {
    const Group& g = groups_[i];
    if (!g.blas.as) continue;
    VkAccelerationStructureInstanceKHR in{};
    in.transform.matrix[0][0] = in.transform.matrix[1][1] = in.transform.matrix[2][2] = 1.0f;
    in.instanceCustomIndex = static_cast<uint32_t>(i);
    in.mask = 0xFF;
    in.instanceShaderBindingTableRecordOffset = 0;
    in.flags = 0;
    in.accelerationStructureReference = g.blas.address;
    out[k++] = in;
  }
  vmaFlushAllocation(gpu_->allocator, inst.memory, 0, VK_WHOLE_SIZE);

  VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
  geo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
  geo.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
  geo.geometry.instances.arrayOfPointers = VK_FALSE;
  geo.geometry.instances.data.deviceAddress = inst.address;
  VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
  info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  info.geometryCount = 1;
  info.pGeometries = &geo;
  info.dstAccelerationStructure = tlas_.as;
  info.scratchData.deviceAddress = tlasScratch_.address;
  const VkAccelerationStructureBuildRangeInfoKHR range{k, 0, 0, 0};
  const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
  vkCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &ranges);
  return true;
}

std::string RtPass::summary() const {
  uint32_t used = 0;
  uint64_t triangles = 0, bytes = 0;
  for (const Group& g : groups_) {
    if (!g.blas.as) continue;
    ++used;
    triangles += g.triangles;
    bytes += g.blas.buffer.size;
  }
  return std::format("rt: {} x {} groups, {} with a BLAS, {} triangles, BLAS {:.1f} MB, TLAS {} instances (room {}), "
                     "{} builds, the last {} groups filled in {:.1f} ms",
                     groupsX_, groupsZ_, used, triangles, bytes / 1048576.0, used, tlasCapacity_, builds_, lastBuilt_,
                     lastFillMs_);
}

}  // namespace bxbe
