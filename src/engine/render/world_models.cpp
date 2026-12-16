#include "engine/render/world_models.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/hitch.h"
#include "engine/log.h"
#include "engine/render/gpu_buffers.h"
#include "engine/render/textures.h"
#include "engine/render/world_sets.h"
#include "engine/world/model.h"

namespace bxbe {

bool WorldModels::create(Gpu& gpu, WorldSets& sets) {
  gpu_ = &gpu;
  sets_ = &sets;
  const uint8_t white[4] = {255, 255, 255, 255};
  uint8_t flat[8];
  std::copy_n(kFlatNormal, 4, flat);
  std::copy_n(kRoughSpecular, 4, flat + 4);
  if (!atlas_.create(gpu, 1, 1, 1, kArtFormat, white) || !maps_.create(gpu, 1, 1, 2, VK_FORMAT_R8G8B8A8_UNORM, flat)) return false;
  build(false, sortedFor_);  // no models yet: a quad's room, bound
  return true;
}

void WorldModels::destroy() {
  if (!gpu_) return;
  atlas_.destroy();
  maps_.destroy();
  if (quads_) vmaDestroyBuffer(gpu_->allocator, quads_, quadsMemory_);
  if (hits_) vmaDestroyBuffer(gpu_->allocator, hits_, hitsMemory_);
  quads_ = hits_ = VK_NULL_HANDLE, quadsMemory_ = hitsMemory_ = VK_NULL_HANDLE;
  quadsCpu_.clear();
  // A new device (a tier change) has none of them: built again.
  built_ = atlasBuilt_ = generation_ = UINT64_MAX;
  gpu_ = nullptr;
}

uint64_t WorldModels::libraryGeneration() const { return library_ ? library_->generation() : 0; }
uint64_t WorldModels::revision() const { return placed_ ? placed_->revision : 0; }

bool WorldModels::update(const Vec3& forward) {
  if (revision() == built_ && libraryGeneration() == atlasBuilt_) return false;
  build(libraryGeneration() != atlasBuilt_, forward);  // the device idle only for what it remakes
  built_ = revision();
  atlasBuilt_ = libraryGeneration();
  return true;
}

void WorldModels::sortFor(const Vec3& f) {
  if (blendQuads_.empty() || f.x * sortedFor_.x + f.y * sortedFor_.y + f.z * sortedFor_.z >= 0.9999) return;
  sortBlend(f);  // the old order retired, no wait
}

// Whether a model face shows any part-clear texel (alpha 16-239, as the
// terrain's art sorts: textures.h), in any frame it shows: it's blended.
static bool translucentFace(const Model& m, const ModelCube& c, const ModelFace& f, int frames) {
  const auto range = [&](const AxisMap& a) {
    if (f.wrap > 0) return std::array<int, 2>{0, f.wrap - 1};  // tiled: every pixel of the tile
    const int p0 = a.o + a.d * c.min[a.axis], p1 = a.o + a.d * (c.max[a.axis] - 1);
    return std::array<int, 2>{std::min(p0, p1), std::max(p0, p1)};
  };
  const auto [x0, x1] = range(f.u);
  const auto [y0, y1] = range(f.v);
  for (int k = 0; k < std::max(frames, 1); ++k) {
    for (int y = y0; y <= y1; ++y) {
      const int row = y + k * m.frameHeight;
      if (row < 0 || row >= m.height) continue;
      for (int x = std::max(x0, 0); x <= std::min(x1, m.width - 1); ++x) {
        const uint8_t a = m.rgba[(static_cast<size_t>(row) * m.width + x) * 4 + 3];
        if (a >= 16 && a <= 239) return true;
      }
    }
  }
  return false;
}

// The placed models' faces as quads (shaders/model.slang has the layout),
// and with `atlas` every library model's texture shelf-packed into one
// image (the device idle for that only). With no faces, one quad's room so the binding holds.
void WorldModels::build(bool atlas, const Vec3& forward) {
  if (atlas) {
    vkDeviceWaitIdle(gpu_->device);
    atlasAt_.clear();
    int width = 256, x = 0, y = 0, shelf = 0;
    if (library_) {
      for (const auto* set : {&library_->all(), &library_->trees()}) {
        for (const auto& [name, m] : *set) width = std::max(width, m.width);
      }
      for (const auto* set : {&library_->all(), &library_->trees()}) {
        for (const auto& [name, m] : *set) {
          if (x + m.width > width) x = 0, y += shelf, shelf = 0;
          atlasAt_.push_back({name, {x, y}});
          x += m.width;
          shelf = std::max(shelf, m.height);
        }
      }
    }
    const int height = std::max(y + shelf, 1);
    std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4, 255);
    if (library_) {
      for (const auto& [name, at] : atlasAt_) {
        const Model* found = library_->find(name);
        const Model& m = found ? *found : library_->trees().find(name)->second;
        for (int r = 0; r < m.height; ++r) {
          std::copy_n(&m.rgba[static_cast<size_t>(r) * m.width * 4], static_cast<size_t>(m.width) * 4,
                      &pixels[(static_cast<size_t>(at[1] + r) * width + at[0]) * 4]);
        }
      }
    }
    atlas_.create(*gpu_, static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1, kArtFormat, pixels.data());
    // Their maps, the same packing: a layer of normals, then one of specular (flat, rough where a model has none).
    const size_t layer = static_cast<size_t>(width) * height * 4;
    std::vector<uint8_t> maps(2 * layer);
    for (size_t i = 0; i < 2 * layer; i += 4) std::copy_n(i < layer ? kFlatNormal : kRoughSpecular, 4, &maps[i]);
    if (library_) {
      for (const auto& [name, at] : atlasAt_) {
        const Model* found = library_->find(name);
        const Model& m = found ? *found : library_->trees().find(name)->second;
        for (int k = 0; k < 2; ++k) {
          const std::vector<uint8_t>& src = k == 0 ? m.normals : m.specular;
          if (src.size() != m.rgba.size()) continue;
          for (int r = 0; r < m.height; ++r) {
            std::copy_n(&src[static_cast<size_t>(r) * m.width * 4], static_cast<size_t>(m.width) * 4,
                        &maps[k * layer + (static_cast<size_t>(at[1] + r) * width + at[0]) * 4]);
          }
        }
      }
    }
    maps_.create(*gpu_, static_cast<uint32_t>(width), static_cast<uint32_t>(height), 2, VK_FORMAT_R8G8B8A8_UNORM,
                     maps.data());
  }
  const uint64_t generation = library_ ? library_->generation() : 0;
  if (generation != generation_) translucent_.clear();
  std::vector<int32_t> quads;
  blendQuads_.clear();
  blendCentres_.clear();
  boxes_.clear();
  if (placed_) {
    boxes_ = placed_->boxes();
    for (const PlacedModel& p : placed_->placed) {
      std::array<int, 2> at{0, 0};
      const std::string& textureName = p.model->texture.empty() ? p.name : p.model->texture;
      for (const auto& [name, a] : atlasAt_) {
        if (name == textureName) at = a;
      }
      // The texture's owner: a grown tree draws with its species'.
      const Model* owner = p.model;
      if (!p.model->texture.empty() && library_) {
        const auto it = library_->trees().find(p.model->texture);
        if (it == library_->trees().end()) continue;
        owner = &it->second;
      }
      const Model& m = *owner;
      const int frameMs = m.frames > 1 ? static_cast<int>(std::lround(m.frameSeconds * 1000)) : 0;
      for (const ModelCube& c : p.cubes) {
        for (int d = 0; d < 6; ++d) {
          if (!c.faces[d]) continue;
          const ModelFace& f = *c.faces[d];
          const int frames = f.baked ? 1 : m.frames;  // a baked face is the first frame's
          const int32_t q[16] = {c.min[0], c.min[1], c.min[2], d | (c.light ? 8 : 0) | ((frames > 1 ? frameMs : 0) << 4),
                                 c.max[0], c.max[1], c.max[2], (frames & 255) | ((m.frameHeight & 0xFFFF) << 8) | (f.wrap << 24),
                                 f.u.axis, f.u.o, f.u.d, f.v.axis,
                                 f.v.o, f.v.d, at[0], at[1]};
          const auto range = [&](const AxisMap& a) {
            return f.wrap > 0 ? -f.wrap : a.o + a.d * c.min[a.axis] + 4096 * (a.o + a.d * (c.max[a.axis] - 1));
          };
          const std::array<intptr_t, 6> key{reinterpret_cast<intptr_t>(&m), range(f.u), range(f.v), frames,
                                            f.u.axis * 4 + f.v.axis, f.u.d * 4 + f.v.d};
          auto found = translucent_.find(key);
          if (found == translucent_.end()) found = translucent_.emplace(key, translucentFace(m, c, f, frames)).first;
          if (found->second) {
            blendQuads_.insert(blendQuads_.end(), q, q + 16);
            blendCentres_.push_back({static_cast<float>((c.min[0] + c.max[0]) * 0.5 * kModelTexelMetres),
                                          static_cast<float>((c.min[1] + c.max[1]) * 0.5 * kModelTexelMetres),
                                          static_cast<float>((c.min[2] + c.max[2]) * 0.5 * kModelTexelMetres)});
          } else {
            quads.insert(quads.end(), q, q + 16);
          }
        }
      }
    }
  }
  generation_ = generation;
  solidCount_ = static_cast<uint32_t>(quads.size() / 16);
  quads.insert(quads.end(), blendQuads_.begin(), blendQuads_.end());  // sorted into place below
  quadCount_ = static_cast<uint32_t>(quads.size() / 16);
  if (quads.empty()) quads.assign(16, 0);
  // A new buffer (sortBlend), the old retired: no wait for the frames in flight.
  quadsCpu_ = std::move(quads);
  sortBlend(forward);
  writeHits(quadsCpu_);
}

// The model quads (quads_ on the CPU), the translucent ones farthest
// first, into a new buffer; the old one retired, so no frame in flight's is
// written over and nothing waits for them (a turn drained the GPU).
void WorldModels::sortBlend(const Vec3& forward) {
  sortedFor_ = forward;
  std::vector<int32_t> quads = quadsCpu_;
  const size_t n = blendCentres_.size();
  if (n && quadCount_ == solidCount_ + n && quads.size() >= static_cast<size_t>(quadCount_) * 16) {
    const float f[3] = {static_cast<float>(sortedFor_.x), static_cast<float>(sortedFor_.y),
                        static_cast<float>(sortedFor_.z)};
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    const auto depth = [&](uint32_t i) {
      const auto& c = blendCentres_[i];
      return c[0] * f[0] + c[1] * f[1] + c[2] * f[2];
    };
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return depth(a) > depth(b); });
    int32_t* out = quads.data() + static_cast<size_t>(solidCount_) * 16;
    for (uint32_t i = 0; i < n; ++i) std::memcpy(out + i * 16, &blendQuads_[order[i] * 16], 16 * sizeof(int32_t));
  }
  blendRuns_.clear();
  for (uint32_t q = solidCount_; q < quadCount_; ++q) {
    const bool flames = (quads[static_cast<size_t>(q) * 16 + 3] & 8) != 0;
    if (blendRuns_.empty() || blendRuns_.back().flames != flames) blendRuns_.push_back({q, 0, flames});
    ++blendRuns_.back().count;
  }
  VkBuffer buffer = VK_NULL_HANDLE;
  VmaAllocation memory = VK_NULL_HANDLE;
  if (!makeBuffer(gpu_->allocator, quads.size() * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, quads.data(), &buffer,
                  &memory)) {
    log::error("models: can't allocate {} faces", quadCount_);
    if (!quads_) quadCount_ = solidCount_ = 0;
    return;
  }
  retireBuffer(*gpu_, quads_, quadsMemory_);
  quads_ = buffer, quadsMemory_ = memory;
  // The draws' set (11) and the kernels' (29: reflections' model hits), as masters.
  const VkDescriptorBufferInfo info{quads_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  uint32_t count = 0;
  for (auto [set, binding] : {std::pair{sets_->draw, 11u}, std::pair{sets_->kernel, 29u}}) {
    if (!set || (binding == 29 && !hits_)) continue;  // 29 is written with the rest of its set (TerrainPass::writeReflectSet)
    w[count].dstSet = set;
    w[count].dstBinding = binding;
    w[count].descriptorCount = 1;
    w[count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[count].pBufferInfo = &info;
    ++count;
  }
  if (count) vkUpdateDescriptorSets(gpu_->device, count, w, 0, nullptr);
}

// The model hits' table's hash of a tile (texelgi.slang modelHitHash, the same).
static uint32_t modelHitHash(int x, int y, int z) {
  return (static_cast<uint32_t>(x) * 73856093u) ^ (static_cast<uint32_t>(y) * 19349663u) ^ (static_cast<uint32_t>(z) * 83492791u);
}

// The model faces' index for reflections (texelgi.slang modelHitFace): a hash
// table by tile of the solid faces (quads' first solidCount_) whose cube
// reaches into it. Its first word the table's size (a power of two; 0 none),
// then 4 words an entry: (x, z) and y + 32768 as u16s (y's top bit set: taken),
// where its list starts and how long it is; then the lists, quad numbers.
void WorldModels::writeHits(const std::vector<int32_t>& quads) {
  std::unordered_map<int64_t, std::vector<uint32_t>> byTile;
  const int U = kModelUnits;
  const auto tileOf = [U](int texel) { return static_cast<int>(std::floor((texel + U / 2.0) / U)); };
  for (uint32_t q = 0; q < solidCount_ && 16 * q + 7 < quads.size(); ++q) {
    const int32_t* f = &quads[16 * static_cast<size_t>(q)];
    if ((f[3] >> 3) & 1) continue;  // a light's cube: drawn unlit, not lit in a mirror either
    int lo[3], hi[3];
    for (int a = 0; a < 3; ++a) lo[a] = tileOf(f[a]), hi[a] = tileOf(f[4 + a] - 1);
    for (int z = lo[2]; z <= hi[2]; ++z) {
      for (int y = lo[1]; y <= hi[1]; ++y) {
        for (int x = lo[0]; x <= hi[0]; ++x) {
          const int64_t k = (static_cast<int64_t>(x & 0xFFFF) << 32) | (static_cast<int64_t>(y & 0xFFFF) << 16) | (z & 0xFFFF);
          byTile[k].push_back(q);
        }
      }
    }
  }
  uint32_t cap = byTile.empty() ? 0 : 16;
  while (cap && cap < 2 * byTile.size()) cap *= 2;
  std::vector<uint32_t> words(1 + 4 * static_cast<size_t>(cap), 0u);
  words[0] = cap;
  for (const auto& [k, list] : byTile) {
    const auto x = static_cast<int16_t>(k >> 32), y = static_cast<int16_t>(k >> 16), z = static_cast<int16_t>(k);
    const uint32_t key0 = static_cast<uint32_t>(static_cast<uint16_t>(x + 32768)) | (static_cast<uint32_t>(static_cast<uint16_t>(z + 32768)) << 16);
    const uint32_t key1 = static_cast<uint32_t>(static_cast<uint16_t>(y + 32768)) | 0x80000000u;
    uint32_t h = modelHitHash(x, y, z) & (cap - 1);
    while (words[1 + 4 * static_cast<size_t>(h) + 1]) h = (h + 1) & (cap - 1);
    uint32_t* e = &words[1 + 4 * static_cast<size_t>(h)];
    e[0] = key0, e[1] = key1, e[2] = static_cast<uint32_t>(words.size()), e[3] = static_cast<uint32_t>(list.size());
    words.insert(words.end(), list.begin(), list.end());
  }
  retireBuffer(*gpu_, hits_, hitsMemory_);
  hits_ = VK_NULL_HANDLE, hitsMemory_ = VK_NULL_HANDLE;
  if (!makeBuffer(gpu_->allocator, words.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, words.data(),
                  &hits_, &hitsMemory_)) {
    log::error("models: no memory for the reflections' index");
    hits_ = VK_NULL_HANDLE, hitsMemory_ = VK_NULL_HANDLE;
  }
}

}  // namespace bxbe
