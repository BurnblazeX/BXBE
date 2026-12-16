// --- The mirror light's rectangles and the frame's list (render/mirrors.h) ---
//
// The rectangles come from the terrain mesh kept per chunk (mesh.chunks()):
// a chunk meshed again has its reflective quads taken again, and the
// rectangles are merged from every chunk's (few: only reflective faces). Each
// frame the nearest that reflect anything go up (sun set 37) for the mirror
// texels' pass (texelgi.slang mirrorCacheMain) and the texels' gather
// (texellamp.slang mirrorLightAt); only when the list changed.
#include <algorithm>
#include <chrono>
#include <format>
#include <vector>

#include "engine/gpu.h"
#include "engine/hitch.h"
#include "engine/render/field_lights.h"
#include "engine/render/mirror_light.h"
#include "engine/render/world_frame.h"

namespace bxbe {

void Mirrors::refresh(const WorldMesh& mesh, const TerrainArt* art, uint64_t artGeneration,
                      const std::set<WorldMesh::ChunkKey>* chunks) {
  HITCH_SCOPE("terrain: mirrors");
  if (!art) {
    chunks_.clear();
    rects_.clear();
    return;
  }
  if (artGeneration != artGeneration_) {
    layers_ = reflectiveLayers(*art);
    artGeneration_ = artGeneration;
    chunks = nullptr;  // new art: every chunk again
  }
  if (!chunks) chunks_.clear();
  const auto redo = [&](const std::pair<int, int>& c) {
    chunks_.erase(c);
    const auto m = mesh.chunks().find(c);
    if (m == mesh.chunks().end()) return;
    std::vector<MirrorQuad> quads;
    mirrorQuads(m->second, layers_, quads, glare_ > 0);
    if (!quads.empty()) chunks_[c] = std::move(quads);
  };
  if (chunks) {
    for (const auto& c : *chunks) redo(c);
  } else {
    for (const auto& [c, m] : mesh.chunks()) redo(c);
  }
  std::vector<MirrorQuad> all;
  for (const auto& [c, quads] : chunks_) all.insert(all.end(), quads.begin(), quads.end());
  rects_ = mergeMirrors(all);
}

void Mirrors::clear() {
  chunks_.clear();
  rects_.clear();
}

void Mirrors::setGlare(int glare, const WorldMesh& mesh, const TerrainArt* art, uint64_t artGeneration) {
  if (glare == glare_) return;
  const bool rects = (glare > 0) != (glare_ > 0);
  glare_ = glare;
  if (rects && art) refresh(mesh, art, artGeneration, nullptr);
}

// Tier B with PBR only. The buffers are the texel cache's kernels' 37 and 38, and the draws' (rig.slang lightMain).
bool Mirrors::createBuffers(Gpu& gpu, VkDescriptorSet draw, VkDescriptorSet kernel) {
  gpu_ = &gpu;
  const auto buffer = [&](VkDeviceSize size, VkBufferUsageFlags extra, VkBuffer* out, VmaAllocation* memory) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extra;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    return vmaCreateBuffer(gpu.allocator, &bi, &ai, out, memory, nullptr) == VK_SUCCESS;
  };
  if (!buffer(VkDeviceSize{4 * 4} * (kMirrorHeader + kMaxMirrors * kMirrorRectFloat4s), VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &list_,
              &listMemory_) ||
      !buffer(VkDeviceSize{4} * kMirrorTexels * kMirrorWords, 0, &cache_, &cacheMemory_)) {
    return false;
  }
  packed_.clear(), kept_.clear();  // the new list goes up, and every mirror texel is worked out
  const VkDescriptorBufferInfo infos[2] = {{list_, 0, VK_WHOLE_SIZE}, {cache_, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[4] = {};
  for (int i = 0; i < 4; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].dstSet = i < 2 ? kernel : draw;
    w[i].dstBinding = 37 + static_cast<uint32_t>(i % 2);
    w[i].descriptorCount = 1;
    w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[i].pBufferInfo = &infos[i % 2];
  }
  vkUpdateDescriptorSets(gpu.device, 4, w, 0, nullptr);
  return true;
}

void Mirrors::destroyBuffers() {
  if (list_) vmaDestroyBuffer(gpu_->allocator, list_, listMemory_);
  if (cache_) vmaDestroyBuffer(gpu_->allocator, cache_, cacheMemory_);
  list_ = cache_ = VK_NULL_HANDLE, listMemory_ = cacheMemory_ = VK_NULL_HANDLE;
  count_ = texels_ = 0;
}

void Mirrors::record(VkCommandBuffer cmd, bool on, const TerrainFrame& frame, const FieldLights& lightList,
                     const std::array<double, 6>& fieldBox, uint64_t fieldChanges) {
  if (!list_) return;
  std::vector<float> packed(4 * (kMirrorHeader + kMaxMirrors * kMirrorRectFloat4s), 0.0f);
  MirrorPack p;
  const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const double step = lanesAt_ < 0 ? 1.0 : std::min(now - lanesAt_, 0.1) / kMirrorFade;
  lanesAt_ = now;
  if (!on) lanes_ = {}, seen_.clear();  // back on, the lights show at once
  if (on) {
    const Vec3 focus = frame.focus ? *frame.focus : frame.eye;
    // Tier B's lights as listed this frame (FieldLights): row i is lightList.list()[i].
    std::vector<MirrorLight> lights;
    for (size_t i = 0; i < lightList.list().size(); ++i) {
      const FieldLights::Entry& f = lightList.list()[i];
      if (f.weight <= 0) continue;
      const Vec3& c = f.light.colour;
      lights.push_back({f.light.at, f.light.radius, f.light.reachMetres(),
                        (0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z) * f.weight, static_cast<int>(i)});
    }
    // The lanes (WebBXB's mirrorWeight): the picked ease in, those dropped out, so walking past a lamp
    // doesn't pop its glare on and off. A light just lit (not listed last frame) shows at once.
    std::vector<std::string> picked;
    for (const int k : pickMirrored(lights, rects_, focus, kMirrorPicked)) picked.push_back(lightList.list()[static_cast<size_t>(lights[static_cast<size_t>(k)].index)].key);
    std::set<std::string> present;
    for (const MirrorLight& l : lights) present.insert(lightList.list()[static_cast<size_t>(l.index)].key);
    easeMirrorLanes(lanes_, picked, present, seen_, step);
    seen_ = std::move(present);
    std::vector<MirrorLight> mirrored(kMirrorLights);  // by lane
    for (int j = 0; j < kMirrorLights; ++j) {
      const MirrorLane& lane = lanes_[static_cast<size_t>(j)];
      const auto l = std::find_if(lights.begin(), lights.end(),
                                  [&](const MirrorLight& m) { return lightList.list()[static_cast<size_t>(m.index)].key == lane.key; });
      if (lane.key.empty() || l == lights.end()) continue;
      mirrored[static_cast<size_t>(j)] = *l;
      mirrored[static_cast<size_t>(j)].weight = lane.weight;
    }
    const Vec3& sun = frame.sunDir;
    const auto sides = viewSides(frame.viewProjection.m);
    p = packMirrors(rects_, focus, sun, frame.sun > 0 && sun.y > 0, mirrored, fieldBox, kMirrorTexels, packed, sides);
  }
  count_ = p.count, texels_ = p.texels;
  // What places the mirror texels and whether the sun's terms are there: each rectangle's plane, extent, first
  // texel, texels along u and sun bit (its sun box turns with the sun: the slices keep up with that).
  std::vector<float> kept;
  for (uint32_t r = 0; r < p.count; ++r) {
    const float* f = &packed[4 * (kMirrorHeader + r * kMirrorRectFloat4s)];
    kept.insert(kept.end(), {f[0], f[1], f[2], float(uint32_t(f[3]) & kMirrorSunBit), f[4], f[5], f[6], f[7], f[11], f[15]});
  }
  const bool all = kept != kept_ || fieldChanges != fieldChanges_;
  kept_ = std::move(kept);
  fieldChanges_ = fieldChanges;
  packed[2] = all ? 1.0f : static_cast<float>(kSlices);
  packed[3] = glare_ > 1 ? 1.0f : 0.0f;  // the back faces' glare (mirrorcommon.slang mirrorBackGlare)
  if (packed == packed_) return;
  packed_ = packed;
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = list_;
  b.size = VK_WHOLE_SIZE;
  b.srcAccessMask = 0;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  vkCmdUpdateBuffer(cmd, list_, 0, packed.size() * sizeof(float), packed.data());
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
}

std::string Mirrors::stats() const {
  double area = 0;
  for (const MirrorRect& r : rects_) area += (r.max[0] - r.min[0]) * (r.max[1] - r.min[1]);
  size_t layers = 0;
  for (const uint8_t l : layers_) layers += l;
  // The lanes: each light's key and weight (fading in or out).
  std::string lanes;
  for (const MirrorLane& l : lanes_) {
    if (!l.key.empty()) lanes += std::format("{}{} {:.2f}", lanes.empty() ? "" : ", ", l.key, l.weight);
  }
  std::string s = std::format("mirrors: {} reflective art layers; {} rectangles ({:.1f} m2); this frame {} packed, {} mirror texels "
                              "(of {}), lights mirrored [{}], their sun terms {}{}",
                              layers, rects_.size(), area, count_, texels_, kMirrorTexels, lanes,
                              packed_.size() > 2 && packed_[2] > 1 ? "a slice a frame" : "all this frame",
                              list_ ? "" : " (no texel cache: off)");
  // The nearest packed, metres: the plane (axis = value, facing), its extent along the plane's axes, what it reflects.
  static constexpr char kAxis[] = "xyz";
  for (uint32_t r = 0; r < std::min<uint32_t>(count_, 8) && packed_.size() >= 4 * (kMirrorHeader + (r + 1) * kMirrorRectFloat4s); ++r) {
    const float* f = &packed_[4 * (kMirrorHeader + r * kMirrorRectFloat4s)];
    const int a = static_cast<int>(f[0]);
    const uint32_t mask = static_cast<uint32_t>(f[3]);
    s += std::format("\n  {}{} = {:.2f}: {} {:.2f}..{:.2f}, {} {:.2f}..{:.2f}{}{}", f[1] > 0 ? '+' : '-', kAxis[a], f[2],
                     kAxis[kMirrorPlaneAxes[a][0]], f[4], f[6], kAxis[kMirrorPlaneAxes[a][1]], f[5], f[7],
                     mask & kMirrorSunBit ? ", sun" : "", (mask & (kMirrorSunBit - 1)) ? std::format(", lights {:#x}", mask & (kMirrorSunBit - 1)) : "");
  }
  return s;
}

}  // namespace bxbe
