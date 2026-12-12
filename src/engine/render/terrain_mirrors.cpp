// --- TerrainPass: the mirror light's rectangles and the frame's list (render/mirrors.h) ---
//
// The rectangles come from the terrain mesh kept per chunk (chunkMeshes_):
// a chunk meshed again has its reflective quads taken again, and the
// rectangles are merged from every chunk's (few: only reflective faces). Each
// frame the nearest that reflect anything go up (sun set 37) for the mirror
// texels' pass (texelgi.slang mirrorCacheMain) and the texels' gather
// (texellamp.slang mirrorLightAt); only when the list changed.
#include <algorithm>
#include <chrono>
#include <format>
#include <vector>

#include "engine/hitch.h"
#include "engine/render/terrain.h"

namespace bxbe {

void TerrainPass::refreshMirrors(const std::set<std::pair<int, int>>* chunks) {
  HITCH_SCOPE("terrain: mirrors");
  if (!art_) {
    chunkMirrors_.clear();
    mirrorRects_.clear();
    return;
  }
  if (artGeneration_ != mirrorArtGeneration_) {
    mirrorLayers_ = reflectiveLayers(*art_);
    mirrorArtGeneration_ = artGeneration_;
    chunks = nullptr;  // new art: every chunk again
  }
  if (!chunks) chunkMirrors_.clear();
  const auto redo = [&](const std::pair<int, int>& c) {
    chunkMirrors_.erase(c);
    const auto m = chunkMeshes_.find(c);
    if (m == chunkMeshes_.end()) return;
    std::vector<MirrorQuad> quads;
    mirrorQuads(m->second, mirrorLayers_, quads, glassGlare_ > 0);
    if (!quads.empty()) chunkMirrors_[c] = std::move(quads);
  };
  if (chunks) {
    for (const auto& c : *chunks) redo(c);
  } else {
    for (const auto& [c, mesh] : chunkMeshes_) redo(c);
  }
  std::vector<MirrorQuad> all;
  for (const auto& [c, quads] : chunkMirrors_) all.insert(all.end(), quads.begin(), quads.end());
  mirrorRects_ = mergeMirrors(all);
}

void TerrainPass::setGlassGlare(int glare) {
  if (glare == glassGlare_) return;
  const bool rects = (glare > 0) != (glassGlare_ > 0);
  glassGlare_ = glare;
  if (rects && art_) refreshMirrors(nullptr);
}

void TerrainPass::recordMirrors(VkCommandBuffer cmd, bool cached) {
  if (!mirrorList_) return;
  if (art_ && artGeneration_ != mirrorArtGeneration_) refreshMirrors(nullptr);  // the art changed with no new mesh
  // Tier B's, with PBR (its maps say what reflects); terrain_skip 8192 (PBR's maps) or 65536 turns it off.
  const bool on = cached && fieldSun_ && frame_.pbr && (skip_ & (8192u | 65536u)) == 0 && texelMirrorPipeline_ && !mirrorRects_.empty();
  std::vector<float> packed(4 * (kMirrorHeader + kMaxMirrors * kMirrorRectFloat4s), 0.0f);
  MirrorPack p;
  const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const double step = mirrorLanesAt_ < 0 ? 1.0 : std::min(now - mirrorLanesAt_, 0.1) / kMirrorFade;
  mirrorLanesAt_ = now;
  if (!on) mirrorLanes_ = {}, mirrorSeen_.clear();  // back on, the lights show at once
  if (on) {
    const Vec3 focus = frame_.focus ? *frame_.focus : frame_.eye;
    // Tier B's lights as listed this frame (recordFieldLamps): row i is fieldLamps_[i].
    std::vector<MirrorLight> lights;
    for (size_t i = 0; i < fieldLamps_.size(); ++i) {
      const FieldLamp& f = fieldLamps_[i];
      if (f.weight <= 0) continue;
      const Vec3& c = f.light.colour;
      lights.push_back({f.light.at, f.light.radius, f.light.reachMetres(),
                        (0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z) * f.weight, static_cast<int>(i)});
    }
    // The lanes (WebBXB's mirrorWeight): the picked ease in, those dropped out, so walking past a lamp
    // doesn't pop its glare on and off. A light just lit (not listed last frame) shows at once.
    std::vector<std::string> picked;
    for (const int k : pickMirrored(lights, mirrorRects_, focus, kMirrorPicked)) picked.push_back(fieldLamps_[static_cast<size_t>(lights[static_cast<size_t>(k)].index)].key);
    std::set<std::string> present;
    for (const MirrorLight& l : lights) present.insert(fieldLamps_[static_cast<size_t>(l.index)].key);
    easeMirrorLanes(mirrorLanes_, picked, present, mirrorSeen_, step);
    mirrorSeen_ = std::move(present);
    std::vector<MirrorLight> mirrored(kMirrorLights);  // by lane
    for (int j = 0; j < kMirrorLights; ++j) {
      const MirrorLane& lane = mirrorLanes_[static_cast<size_t>(j)];
      const auto l = std::find_if(lights.begin(), lights.end(),
                                  [&](const MirrorLight& m) { return fieldLamps_[static_cast<size_t>(m.index)].key == lane.key; });
      if (lane.key.empty() || l == lights.end()) continue;
      mirrored[static_cast<size_t>(j)] = *l;
      mirrored[static_cast<size_t>(j)].weight = lane.weight;
    }
    const Vec3& sun = frame_.sunDir;
    const auto sides = viewSides(frame_.viewProjection.m);
    p = packMirrors(mirrorRects_, focus, sun, frame_.sun > 0 && sun.y > 0, mirrored, fieldBox_, kMirrorTexels, packed, sides);
  }
  mirrorCount_ = p.count, mirrorTexels_ = p.texels;
  // What places the mirror texels and whether the sun's terms are there: each rectangle's plane, extent, first
  // texel, texels along u and sun bit (its sun box turns with the sun: the slices keep up with that).
  std::vector<float> kept;
  for (uint32_t r = 0; r < p.count; ++r) {
    const float* f = &packed[4 * (kMirrorHeader + r * kMirrorRectFloat4s)];
    kept.insert(kept.end(), {f[0], f[1], f[2], float(uint32_t(f[3]) & kMirrorSunBit), f[4], f[5], f[6], f[7], f[11], f[15]});
  }
  const bool all = kept != mirrorKept_ || fieldChanges_ != mirrorFieldChanges_;
  mirrorKept_ = std::move(kept);
  mirrorFieldChanges_ = fieldChanges_;
  packed[2] = all ? 1.0f : static_cast<float>(kMirrorSlices);
  packed[3] = glassGlare_ > 1 ? 1.0f : 0.0f;  // the back faces' glare (mirrorcommon.slang mirrorBackGlare)
  if (packed == mirrorPacked_) return;
  mirrorPacked_ = packed;
  VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer = mirrorList_;
  b.size = VK_WHOLE_SIZE;
  b.srcAccessMask = 0;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
  vkCmdUpdateBuffer(cmd, mirrorList_, 0, packed.size() * sizeof(float), packed.data());
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
}

std::string TerrainPass::mirrorStats() const {
  double area = 0;
  for (const MirrorRect& r : mirrorRects_) area += (r.max[0] - r.min[0]) * (r.max[1] - r.min[1]);
  size_t layers = 0;
  for (const uint8_t l : mirrorLayers_) layers += l;
  // The lanes: each light's key and weight (fading in or out).
  std::string lanes;
  for (const MirrorLane& l : mirrorLanes_) {
    if (!l.key.empty()) lanes += std::format("{}{} {:.2f}", lanes.empty() ? "" : ", ", l.key, l.weight);
  }
  std::string s = std::format("mirrors: {} reflective art layers; {} rectangles ({:.1f} m2); this frame {} packed, {} mirror texels "
                              "(of {}), lights mirrored [{}], their sun terms {}{}",
                              layers, mirrorRects_.size(), area, mirrorCount_, mirrorTexels_, kMirrorTexels, lanes,
                              mirrorPacked_.size() > 2 && mirrorPacked_[2] > 1 ? "a slice a frame" : "all this frame",
                              mirrorList_ ? "" : " (no texel cache: off)");
  // The nearest packed, metres: the plane (axis = value, facing), its extent along the plane's axes, what it reflects.
  static constexpr char kAxis[] = "xyz";
  for (uint32_t r = 0; r < std::min<uint32_t>(mirrorCount_, 8) && mirrorPacked_.size() >= 4 * (kMirrorHeader + (r + 1) * kMirrorRectFloat4s); ++r) {
    const float* f = &mirrorPacked_[4 * (kMirrorHeader + r * kMirrorRectFloat4s)];
    const int a = static_cast<int>(f[0]);
    const uint32_t mask = static_cast<uint32_t>(f[3]);
    s += std::format("\n  {}{} = {:.2f}: {} {:.2f}..{:.2f}, {} {:.2f}..{:.2f}{}{}", f[1] > 0 ? '+' : '-', kAxis[a], f[2],
                     kAxis[kMirrorPlaneAxes[a][0]], f[4], f[6], kAxis[kMirrorPlaneAxes[a][1]], f[5], f[7],
                     mask & kMirrorSunBit ? ", sun" : "", (mask & (kMirrorSunBit - 1)) ? std::format(", lights {:#x}", mask & (kMirrorSunBit - 1)) : "");
  }
  return s;
}

}  // namespace bxbe
