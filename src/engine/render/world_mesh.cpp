// --- The terrain's mesh on the GPU (world_mesh.h has the why) ---
#include "engine/render/world_mesh.h"

#include <algorithm>
#include <cstring>
#include <span>
#include <unordered_map>

#include "engine/gpu.h"
#include "engine/hitch.h"
#include "engine/log.h"
#include "engine/render/gpu_buffers.h"
#include "engine/render/textures.h"
#include "engine/world/world.h"

namespace bxbe {

void WorldMesh::create(Gpu& gpu) {
  gpu_ = &gpu;
  world_ = nullptr;
  revision_ = UINT64_MAX;
}

void WorldMesh::destroy() {
  if (!gpu_) return;
  free();
  world_ = nullptr;
  revision_ = UINT64_MAX;
  gpu_ = nullptr;
}

void WorldMesh::sortFor(const Vec3& forward) {
  if (blendIndices_.empty()) return;
  if (forward.x * sortedFor_.x + forward.y * sortedFor_.y + forward.z * sortedFor_.z < 0.9999) sortBlend(forward);
}

void WorldMesh::free() {
  // Freed once no frame in flight reads them.
  for (auto& [key, g] : groups_) {
    retireBuffer(*gpu_, g.vertices, g.vertexMemory);
    retireBuffer(*gpu_, g.indices, g.indexMemory);
  }
  groups_.clear();
  chunks_.clear();
  whole_ = false;
  retireBuffer(*gpu_, blendVertices_, blendVertexMemory_);
  retireBuffer(*gpu_, blendBuffer_, blendMemory_);
  blendVertices_ = blendBuffer_ = VK_NULL_HANDLE;
  blendVertexMemory_ = blendMemory_ = VK_NULL_HANDLE;
  indexCount_ = blendCount_ = 0;
  blendIndices_.clear();
  blendFaces_.clear();
  blendFaceCounts_.clear();
}

VkBuffer WorldMesh::anyVertices() const {
  for (const auto& [key, g] : groups_) {
    if (g.vertices) return g.vertices;
  }
  return blendVertices_;
}

// The blocks changed: the chunks the changes reach (a tile round each, for
// the faces they bury and the AO they shade) meshed again and their groups
// remade; everything when the change log doesn't reach back (a load).
std::optional<std::set<WorldMesh::ChunkKey>> WorldMesh::remesh(const World* world, const TerrainArt* art, const Vec3& forward) {
  HITCH_SCOPE("terrain: mesh");
  std::vector<std::array<int, 3>> changed;
  const bool partial = world && whole_ && world == world_ &&
                       world->blocks().changesSince(revision_, changed);
  world_ = world;
  revision_ = world ? world->blocks().revision() : 0;
  const int size = world ? world->blocks().shape().size : 12;
  const auto floorDiv = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  std::set<std::pair<int, int>> chunks, groups;
  if (partial) {
    for (const auto& c : changed) {
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dz = -1; dz <= 1; ++dz) chunks.insert({floorDiv(c[0] + dx, size), floorDiv(c[2] + dz, size)});
      }
    }
  } else {
    for (const auto& [key, g] : groups_) groups.insert(key);  // the old ones go
    chunks_.clear();
    if (world) {
      world->blocks().forEachChunk(
          [&](int cx, int cz, std::span<const uint16_t>, std::span<const Block>) { chunks.insert({cx, cz}); });
    }
  }
  // Meshed all at once on the job system, then kept in order.
  const std::vector<std::pair<int, int>> chunkList(chunks.begin(), chunks.end());
  std::vector<TerrainMesh> meshes =
      world ? meshChunks(*world, chunkList, art) : std::vector<TerrainMesh>(chunkList.size());
  for (size_t i = 0; i < chunkList.size(); ++i) {
    const auto& c = chunkList[i];
    TerrainMesh& m = meshes[i];
    if (m.vertices.empty()) {
      chunks_.erase(c);
    } else {
      chunks_[c] = std::move(m);
    }
    groups.insert({floorDiv(c.first, kGroup), floorDiv(c.second, kGroup)});
  }
  whole_ = world != nullptr;
  for (const auto& g : groups) buildGroup(g);
  indexCount_ = 0;
  lo_ = {1e30, 1e30, 1e30}, hi_ = {-1e30, -1e30, -1e30};
  for (const auto& [key, g] : groups_) {
    indexCount_ += g.indexCount;
    lo_ = {std::min(lo_.x, g.lo.x), std::min(lo_.y, g.lo.y), std::min(lo_.z, g.lo.z)};
    hi_ = {std::max(hi_.x, g.hi.x), std::max(hi_.y, g.hi.y), std::max(hi_.z, g.hi.z)};
  }
  if (groups_.empty()) lo_ = hi_ = {0, 0, 0};
  buildBlend(forward);
  if (!partial) log::info("terrain: {} triangles ({} translucent) in {} groups", (indexCount_ + blendCount_) / 3, blendCount_ / 3, groups_.size());
  return partial ? std::optional(std::move(chunks)) : std::nullopt;
}

void WorldMesh::buildGroup(const ChunkKey& key) {
  if (const auto it = groups_.find(key); it != groups_.end()) {
    retireBuffer(*gpu_, it->second.vertices, it->second.vertexMemory);
    retireBuffer(*gpu_, it->second.indices, it->second.indexMemory);
    groups_.erase(it);
  }
  std::vector<TerrainVertex> vertices;
  std::vector<uint32_t> indices, cut;
  std::vector<std::pair<const TerrainMesh*, uint32_t>> glassCut;  // a chunk's mesh and its vertices' base
  for (int cx = key.first * kGroup; cx < (key.first + 1) * kGroup; ++cx) {
    for (int cz = key.second * kGroup; cz < (key.second + 1) * kGroup; ++cz) {
      const auto it = chunks_.find({cx, cz});
      if (it == chunks_.end() ||
          (it->second.indices.empty() && it->second.cutIndices.empty() && it->second.glassCutIndices.empty())) {
        continue;
      }
      const TerrainMesh& m = it->second;
      const auto base = static_cast<uint32_t>(vertices.size());
      vertices.insert(vertices.end(), m.vertices.begin(), m.vertices.end());
      for (uint32_t i : m.indices) indices.push_back(base + i);
      for (uint32_t i : m.cutIndices) cut.push_back(base + i);
      if (!m.glassCutIndices.empty()) glassCut.emplace_back(&m, base);
    }
  }
  // The glass's solid texels after the cut-outs: drawn with them, not into the sun map.
  const auto sunMapCut = cut.size();
  for (const auto& [m, base] : glassCut) {
    for (uint32_t i : m->glassCutIndices) cut.push_back(base + i);
  }
  if (indices.empty() && cut.empty()) return;
  Group g;
  g.opaqueCount = static_cast<uint32_t>(indices.size());
  g.sunMapCount = g.opaqueCount + static_cast<uint32_t>(sunMapCut);
  indices.insert(indices.end(), cut.begin(), cut.end());
  g.indexCount = static_cast<uint32_t>(indices.size());
  if (!makeBuffer(gpu_->allocator, indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices.data(),
                  &g.indices, &g.indexMemory) ||
      !makeBuffer(gpu_->allocator, vertices.size() * sizeof(TerrainVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                  vertices.data(), &g.vertices, &g.vertexMemory)) {
    log::error("terrain: can't allocate a mesh group ({} vertices)", vertices.size());
    retireBuffer(*gpu_, g.indices, g.indexMemory);
    return;
  }
  g.lo = {1e30, 1e30, 1e30}, g.hi = {-1e30, -1e30, -1e30};
  for (const TerrainVertex& v : vertices) {
    g.lo = {std::min<double>(g.lo.x, v.pos[0]), std::min<double>(g.lo.y, v.pos[1]), std::min<double>(g.lo.z, v.pos[2])};
    g.hi = {std::max<double>(g.hi.x, v.pos[0]), std::max<double>(g.hi.y, v.pos[1]), std::max<double>(g.hi.z, v.pos[2])};
  }
  groups_[key] = g;
}

// Every chunk's translucent faces in one buffer, so they sort together.
void WorldMesh::buildBlend(const Vec3& forward) {
  retireBuffer(*gpu_, blendVertices_, blendVertexMemory_);
  blendVertices_ = VK_NULL_HANDLE;
  blendVertexMemory_ = VK_NULL_HANDLE;
  blendIndices_.clear();
  blendFaces_.clear();
  blendFaceCounts_.clear();
  std::vector<TerrainVertex> vertices;
  std::unordered_map<uint32_t, uint32_t> remap;
  for (const auto& [key, m] : chunks_) {
    if (m.blendIndices.empty()) continue;
    remap.clear();
    for (const auto& f : m.blendFaces) {
      const auto first = static_cast<uint32_t>(blendIndices_.size());
      for (uint32_t k = f.first; k < f.first + f.count; ++k) {
        const uint32_t i = m.blendIndices[k];
        auto [it, fresh] = remap.try_emplace(i, static_cast<uint32_t>(vertices.size()));
        if (fresh) vertices.push_back(m.vertices[i]);
        blendIndices_.push_back(it->second);
      }
      std::array<float, 4> c{f.centre[0], f.centre[1], f.centre[2], 0};
      std::memcpy(&c[3], &first, sizeof first);
      blendFaces_.push_back(c);
      blendFaceCounts_.push_back(f.count);
    }
  }
  if (!vertices.empty() && !makeBuffer(gpu_->allocator, vertices.size() * sizeof(TerrainVertex),
                                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices.data(), &blendVertices_,
                                       &blendVertexMemory_)) {
    log::error("terrain: can't allocate the translucent faces ({} vertices)", vertices.size());
    blendIndices_.clear();
    blendFaces_.clear();
    blendFaceCounts_.clear();
  }
  sortBlend(forward);
}

void WorldMesh::sortBlend(const Vec3& forward) {
  retireBuffer(*gpu_, blendBuffer_, blendMemory_);
  blendBuffer_ = VK_NULL_HANDLE;
  blendMemory_ = VK_NULL_HANDLE;
  blendCount_ = 0;
  sortedFor_ = forward;
  if (blendIndices_.empty()) return;
  const float f[3] = {static_cast<float>(sortedFor_.x), static_cast<float>(sortedFor_.y),
                      static_cast<float>(sortedFor_.z)};
  std::vector<uint32_t> order(blendFaces_.size());
  for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
  auto depth = [&](uint32_t i) { return blendFaces_[i][0] * f[0] + blendFaces_[i][1] * f[1] + blendFaces_[i][2] * f[2]; };
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return depth(a) > depth(b); });
  std::vector<uint32_t> sorted;
  sorted.reserve(blendIndices_.size());
  for (uint32_t i : order) {
    uint32_t first = 0;
    std::memcpy(&first, &blendFaces_[i][3], sizeof first);
    sorted.insert(sorted.end(), blendIndices_.begin() + first, blendIndices_.begin() + first + blendFaceCounts_[i]);
  }
  if (makeBuffer(gpu_->allocator, sorted.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, sorted.data(),
                 &blendBuffer_, &blendMemory_)) {
    blendCount_ = static_cast<uint32_t>(sorted.size());
  }
}

}  // namespace bxbe
