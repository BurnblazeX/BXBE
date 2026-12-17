#include "engine/render/terrain_mesh.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <tuple>
#include <unordered_map>

#include "engine/jobs.h"
#include "engine/render/textures.h"
#include "engine/world/faces.h"

namespace bxbe {
namespace {

using P36 = std::array<int, 3>;  // a point in the cell, in 36ths

// The face's two tangent axes (WebBXB gpu/ambient.js voxelAOAtTSL).
std::array<int, 2> tangents(const std::array<int, 3>& n) {
  return {n[0] != 0 ? 1 : 0, n[2] != 0 ? 1 : 2};
}

int8_t snorm8(float v) { return static_cast<int8_t>(std::lround(std::clamp(v, -1.0f, 1.0f) * 127.0f)); }

uint32_t pack(const std::array<float, 3>& n) {
  uint32_t p = 0;
  for (int i = 0; i < 3; ++i) p |= static_cast<uint32_t>(static_cast<uint8_t>(snorm8(n[i]))) << (8 * i);
  return p;
}

// The face d whose normal is n (axis-aligned).
int faceOf(const std::array<int, 3>& n) {
  for (int d = 0; d < 6; ++d) {
    if (kFaceSteps[d][0] == n[0] && kFaceSteps[d][1] == n[1] && kFaceSteps[d][2] == n[2]) return d;
  }
  return 2;
}

class Builder {
 public:
  Builder(const World& world, TerrainMesh& out, const TerrainArt* art) : world_(world), out_(out), art_(art) {}

  void block(int x, int y, int z, const Block& b) {
    // A tile's exposed box faces, by material, face and plane: packed parts'
    // faces in one plane merge into as few rectangles as cover them (27 cubes
    // draw as a block does). The art and the AO are the tile face's, so it
    // looks the same.
    faces_.clear();
    for (const Part& part : b.view()) {
      if (isLeavesMaterial(part.material)) continue;  // the leaves' pass draws them (world/model.h BlockLeaves)
      material_ = part.material;  // sameAt_ reads it
      if (isSlope(part)) {
        slope(x, y, z, part);
        continue;
      }
      // Translucent art is hidden by the same material beside it too, so a
      // wall of glass shows its outside, not a pane between every block.
      const bool blend = art_ && art_->lookOf(part.material) == Look::Translucent;
      for (const Box36& box : partBoxes(part)) {
        const int mask = exposedFaceMask(x, y, z, box, false, blend ? sameAt_ : boxesAt_);
        for (int d = 0; d < 6; ++d) {
          if (!(mask & (1 << d))) continue;
          const int a = d / 2, u = a == 0 ? 1 : 0, v = a == 2 ? 1 : 2;
          faces_.push_back({part.material, d, box[2 * a + (kFaceSteps[d][a] > 0 ? 1 : 0)], box[2 * u], box[2 * u + 1],
                            box[2 * v], box[2 * v + 1]});
        }
      }
    }
    if (faces_.size() > 1) {
      std::sort(faces_.begin(), faces_.end(), [](const Face& p, const Face& q) {
        return std::tie(p.material, p.d, p.plane) < std::tie(q.material, q.d, q.plane);
      });
    }
    for (size_t i = 0; i < faces_.size();) {
      size_t j = i + 1;
      while (j < faces_.size() && faces_[j].material == faces_[i].material && faces_[j].d == faces_[i].d &&
             faces_[j].plane == faces_[i].plane) {
        ++j;
      }
      material_ = faces_[i].material;
      if (j - i == 1) {
        face(x, y, z, faces_[i]);
      } else {
        merge(x, y, z, i, j);
      }
      i = j;
    }
  }

 private:
  const std::vector<Box36>& opaqueAt(int x, int y, int z) {
    const int64_t k = (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
                      static_cast<int64_t>(y + (1 << 20));
    auto it = hiding_.find(k);
    if (it == hiding_.end()) it = hiding_.emplace(k, opaqueBoxes(world_.block(x, y, z))).first;
    return it->second;
  }

  // A face in a tile: d as faces.h numbers them, its rectangle in 36ths
  // along the face's u and v axes (x or y, then y or z).
  struct Face {
    MaterialId material;
    int d, plane, u0, u1, v0, v1;
  };
  void face(int x, int y, int z, const Face& f) {
    const int a = f.d / 2;
    const int u = a == 0 ? 1 : 0, v = a == 2 ? 1 : 2;
    P36 c[4];
    const int us[4] = {f.u0, f.u1, f.u1, f.u0};
    const int vs[4] = {f.v0, f.v0, f.v1, f.v1};
    for (int i = 0; i < 4; ++i) {
      c[i][a] = f.plane;
      c[i][u] = us[i];
      c[i][v] = vs[i];
    }
    const std::array<int, 3> n = {kFaceSteps[f.d][0], kFaceSteps[f.d][1], kFaceSteps[f.d][2]};
    polygon(x, y, z, c, 4, {static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2])}, n);
  }

  // faces_[i, j), one plane's: the area they cover, on the grid of their
  // edges, cut greedily into rectangles (along u, then as far along v as
  // the run stays covered).
  void merge(int x, int y, int z, size_t i, size_t j) {
    us_.clear();
    vs_.clear();
    for (size_t k = i; k < j; ++k) {
      us_.insert(us_.end(), {faces_[k].u0, faces_[k].u1});
      vs_.insert(vs_.end(), {faces_[k].v0, faces_[k].v1});
    }
    for (auto* e : {&us_, &vs_}) {
      std::sort(e->begin(), e->end());
      e->erase(std::unique(e->begin(), e->end()), e->end());
    }
    const auto at = [](const std::vector<int>& e, int c) {
      return static_cast<int>(std::lower_bound(e.begin(), e.end(), c) - e.begin());
    };
    const int nu = static_cast<int>(us_.size()) - 1, nv = static_cast<int>(vs_.size()) - 1;
    cover_.assign(static_cast<size_t>(nu * nv), 0);
    for (size_t k = i; k < j; ++k) {
      const Face& f = faces_[k];
      for (int b = at(vs_, f.v0); b < at(vs_, f.v1); ++b) {
        for (int a = at(us_, f.u0); a < at(us_, f.u1); ++a) cover_[static_cast<size_t>(b * nu + a)] = 1;
      }
    }
    const auto on = [&](int a, int b) { return cover_[static_cast<size_t>(b * nu + a)] == 1; };
    for (int b = 0; b < nv; ++b) {
      for (int a = 0; a < nu; ++a) {
        if (!on(a, b)) continue;
        int a1 = a + 1;
        while (a1 < nu && on(a1, b)) ++a1;
        int b1 = b + 1;
        for (; b1 < nv; ++b1) {
          bool row = true;
          for (int k = a; k < a1 && row; ++k) row = on(k, b1);
          if (!row) break;
        }
        for (int q = b; q < b1; ++q) {
          for (int k = a; k < a1; ++k) cover_[static_cast<size_t>(q * nu + k)] = 2;
        }
        Face f = faces_[i];
        f.u0 = us_[static_cast<size_t>(a)], f.u1 = us_[static_cast<size_t>(a1)];
        f.v0 = vs_[static_cast<size_t>(b)], f.v1 = vs_[static_cast<size_t>(b1)];
        face(x, y, z, f);
      }
    }
  }

  // A slope: its plane over its span, the uphill side, the two side
  // triangles and the floor, built facing E and turned as its boxes turn.
  void slope(int x, int y, int z, const Part& part) {
    const Facing f = partFacing(part);
    const auto cell = atCell(part.at);
    const int rise = slopeRiseCells(part), y0 = cell[1] * gridCell36(), y1 = y0 + rise * gridCell36();
    const int ox = cell[0] * gridCell36(), oz = cell[2] * gridCell36();
    auto turn = [&](P36 p) -> P36 {
      const int px = p[0], pz = p[2];
      if (f == Facing::W) p = {kTile36 - px, p[1], pz};
      if (f == Facing::S) p = {pz, p[1], px};
      if (f == Facing::N) p = {pz, p[1], kTile36 - px};
      return {p[0] + ox, p[1], p[2] + oz};
    };
    auto turnDir = [&](int dx, int dz) -> std::array<int, 2> {
      if (f == Facing::W) return {-dx, dz};
      if (f == Facing::S) return {dz, dx};
      if (f == Facing::N) return {dz, -dx};
      return {dx, dz};
    };
    auto faceOf = [](int dx, int dy, int dz) {
      for (int d = 0; d < 6; ++d) {
        if (kFaceSteps[d][0] == dx && kFaceSteps[d][1] == dy && kFaceSteps[d][2] == dz) return d;
      }
      return 0;
    };
    const auto [lo, hi] = partSpan(part);
    const Box36 span{0, kTile36, static_cast<int8_t>(lo), static_cast<int8_t>(hi), 0, kTile36};
    const int mask = exposedFaceMask(x, y, z, span, true, boxesAt_);

    // The plane: its normal leans back from uphill. AO as a top face.
    {
      const auto [ux, uz] = turnDir(1, 0);
      const float k = static_cast<float>(rise) / static_cast<float>(kGrid), len = std::sqrt(k * k + 1);
      P36 c[4] = {turn({0, y0, 0}), turn({0, y0, kTile36}), turn({kTile36, y1, kTile36}), turn({kTile36, y1, 0})};
      const uint32_t facing = ux > 0 ? 0u : ux < 0 ? 1u : uz > 0 ? 2u : 3u;  // bxss.slang's E, W, S, N
      polygon(x, y, z, c, 4, {-k * ux / len, 1 / len, -k * uz / len}, {0, 1, 0},
              kBoxedLook | kLookSlope | (static_cast<uint32_t>(rise) << 17) | (facing << 20));
    }
    // The uphill side, full height.
    {
      const auto [dx, dz] = turnDir(1, 0);
      if (mask & (1 << faceOf(dx, 0, dz))) {
        P36 c[4] = {turn({kTile36, y0, 0}), turn({kTile36, y1, 0}), turn({kTile36, y1, kTile36}), turn({kTile36, y0, kTile36})};
        polygon(x, y, z, c, 4, {static_cast<float>(dx), 0, static_cast<float>(dz)}, {dx, 0, dz});
      }
    }
    // The two sides: triangles under the plane.
    for (const int side : {0, kTile36}) {
      const auto [dx, dz] = turnDir(0, side ? 1 : -1);
      if (!(mask & (1 << faceOf(dx, 0, dz)))) continue;
      P36 c[3] = {turn({0, y0, side}), turn({kTile36, y0, side}), turn({kTile36, y1, side})};
      const auto [ux, uz] = turnDir(1, 0);
      polygon(x, y, z, c, 3, {static_cast<float>(dx), 0, static_cast<float>(dz)}, {dx, 0, dz},
              ux + uz > 0 ? kLookTriUp : kLookTriDown);
    }
    // The floor.
    if (mask & (1 << 3)) {
      P36 c[4] = {turn({0, y0, 0}), turn({kTile36, y0, 0}), turn({kTile36, y0, kTile36}), turn({0, y0, kTile36})};
      polygon(x, y, z, c, 4, {0, -1, 0}, {0, -1, 0});
    }
  }

  // A triangle or quad of cell (x, y, z), wound to face along `normal`.
  // aoNormal is the axis its voxel AO is read along.
  // shape: a slope's side or plane, for BXSS (terrain_mesh.h kLookTriUp on).
  void polygon(int x, int y, int z, P36* c, int count, const std::array<float, 3>& normal,
               const std::array<int, 3>& aoNormal, uint32_t shape = 0) {
    // The face's plane along aoNormal: its corners' farthest out (a slope's plane: its top).
    const int axis = aoNormal[0] ? 0 : aoNormal[1] ? 1 : 2, sign = aoNormal[axis];
    int plane = sign > 0 ? 0 : kTile36;
    for (int i = 0; i < count; ++i) plane = sign > 0 ? std::max(plane, c[i][axis]) : std::min(plane, c[i][axis]);
    const FaceAO ao = faceGridAO(world_, x, y, z, aoNormal, plane, &solid_);
    const uint32_t packed = pack(normal);
    const auto [t1, t2] = tangents(aoNormal);
    const int d = faceOf(aoNormal);
    const uint16_t layer = art_ ? art_->layerFor(material_, d) : 0;
    const bool blend = art_ && art_->lookOf(material_) == Look::Translucent;
    uint32_t look = packLook(layer, d) | (blend ? kGlassLook : 0u);
    if (count == 4 && std::abs(normal[axis]) > 0.999f) {
      const auto [a0, a1] = std::minmax({c[0][t1], c[1][t1], c[2][t1], c[3][t1]});
      const auto [b0, b1] = std::minmax({c[0][t2], c[1][t2], c[2][t2], c[3][t2]});
      look |= packRect(a0, a1, b0, b1);
    } else if (count == 3) {
      const auto [a0, a1] = std::minmax({c[0][t1], c[1][t1], c[2][t1]});
      const auto [b0, b1] = std::minmax({c[0][t2], c[1][t2], c[2][t2]});
      if (const uint32_t rect = packRect(a0, a1, b0, b1)) look |= rect | shape;
    } else {
      look |= shape;
    }
    // No art: whether it's cut out isn't known, so it is.
    const bool cut = !art_ || art_->lookOf(material_) == Look::Cutout;
    std::vector<uint32_t>& indices = blend ? out_.blendIndices : cut ? out_.cutIndices : out_.indices;
    const auto first = static_cast<uint32_t>(indices.size());
    const auto base = static_cast<uint32_t>(out_.vertices.size());
    const int cellXyz[3] = {x, y, z};
    for (int i = 0; i < count; ++i) {
      TerrainVertex v{};
      for (int k = 0; k < 3; ++k) {
        v.pos[k] = static_cast<float>((cellXyz[k] - 0.5 + c[i][k] / 36.0) * kBlockMetres);
      }
      v.ab[0] = c[i][t1] / 36.0f;
      v.ab[1] = c[i][t2] / 36.0f;
      v.packed = packed;
      v.look = look;
      for (int k = 0; k < 4; ++k) v.ao[k] = ao[static_cast<size_t>(k)];
      out_.vertices.push_back(v);
    }
    // Wound counter-clockwise seen from outside: the first triangle's cross
    // product points along the normal.
    const float* p0 = out_.vertices[base].pos;
    const float* p1 = out_.vertices[base + 1].pos;
    const float* p2 = out_.vertices[base + 2].pos;
    const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
    const float cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
    const bool flip = cx * normal[0] + cy * normal[1] + cz * normal[2] < 0;
    auto tri = [&](uint32_t i, uint32_t j, uint32_t k) {
      indices.push_back(base + i);
      indices.push_back(base + (flip ? k : j));
      indices.push_back(base + (flip ? j : k));
    };
    tri(0, 1, 2);
    if (count == 4) tri(0, 2, 3);
    if (blend && art_->hasSolidTexels(layer)) {  // its solid texels again, with the cut-outs
      out_.glassCutIndices.insert(out_.glassCutIndices.end(), indices.begin() + first, indices.end());
    }
    if (blend) {
      TerrainMesh::BlendFace f{{0, 0, 0}, first, static_cast<uint32_t>(indices.size()) - first};
      for (int i = 0; i < count; ++i) {
        for (int k = 0; k < 3; ++k) f.centre[k] += out_.vertices[base + i].pos[k] / count;
      }
      out_.blendFaces.push_back(f);
    }
  }

  // What hides a face of material_: the opaque boxes, and the boxes of parts of material_.
  const std::vector<Box36>& sameMaterialAt(int x, int y, int z) {
    const int64_t k = (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
                      static_cast<int64_t>(y + (1 << 20));
    auto& cache = same_[material_];
    auto it = cache.find(k);
    if (it == cache.end()) {
      const Block* b = world_.block(x, y, z);
      std::vector<Box36> boxes = opaqueBoxes(b);
      if (b) {
        for (const Part& p : b->view()) {
          if (p.material != material_ || isSlope(p)) continue;
          const auto pb = partBoxes(p);
          boxes.insert(boxes.end(), pb.begin(), pb.end());
        }
      }
      it = cache.emplace(k, std::move(boxes)).first;
    }
    return it->second;
  }

  const World& world_;
  TerrainMesh& out_;
  const TerrainArt* art_;
  MaterialId material_ = kNoMaterial;
  std::vector<Face> faces_;  // block()'s, reused
  std::vector<int> us_, vs_;
  std::vector<uint8_t> cover_;
  std::unordered_map<MaterialId, std::unordered_map<int64_t, std::vector<Box36>>> same_;
  BoxesAt sameAt_ = [this](int x, int y, int z) -> const std::vector<Box36>& { return sameMaterialAt(x, y, z); };
  std::unordered_map<int64_t, std::vector<Box36>> hiding_;
  SolidCellCache solid_;  // the voxel AO's tiles
  BoxesAt boxesAt_ = [this](int x, int y, int z) -> const std::vector<Box36>& { return opaqueAt(x, y, z); };
};

}  // namespace

FaceAO faceGridAO(const World& world, int x, int y, int z, const std::array<int, 3>& n, int plane36,
                  SolidCellCache* cache) {
  const int G = kGrid, cell36 = kTile36 / G;
  const auto [t1, t2] = tangents(n);
  const int axis = n[0] ? 0 : n[1] ? 1 : 2;
  const int tile[3] = {x, y, z};
  // The layer of Grid cells in front of the plane, and the face's first cell along each tangent.
  const int layer = tile[axis] * G + (plane36 + cell36 / 2) / cell36 - (n[axis] < 0 ? 1 : 0);
  const int base1 = tile[t1] * G, base2 = tile[t2] * G;
  // Open air in front (most faces: the ground's tops, outer walls): no cell to read.
  {
    int t[3];
    t[axis] = layer >= 0 ? layer / G : -((-layer + G - 1) / G);
    bool empty = true;
    for (int j = -1; j <= 1 && empty; ++j) {
      for (int i = -1; i <= 1 && empty; ++i) {
        t[t1] = tile[t1] + i, t[t2] = tile[t2] + j;
        empty = !world.block(t[0], t[1], t[2]);
      }
    }
    if (empty) {
      FaceAO open{};
      for (int k = 0; k < (G + 1) * (G + 1); ++k) open[static_cast<size_t>(k / 16)] |= 3u << (2 * (k % 16));
      return open;
    }
  }
  // Whether a Grid cell (world Grid coordinates) is taken: the tiles round
  // the face asked once each.
  const auto floorDiv = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  std::array<std::pair<std::array<int, 3>, GridCells>, 9> tiles{};
  int tileCount = 0;
  const auto taken = [&](int g1, int g2) {
    int g[3];
    g[axis] = layer, g[t1] = g1, g[t2] = g2;
    std::array<int, 3> t{floorDiv(g[0], G), floorDiv(g[1], G), floorDiv(g[2], G)};
    const GridCells* cells = nullptr;
    for (int i = 0; i < tileCount && !cells; ++i) {
      if (tiles[static_cast<size_t>(i)].first == t) cells = &tiles[static_cast<size_t>(i)].second;
    }
    if (!cells) {
      const auto fill = [&] {
        GridCells c;
        if (const Block* b = world.block(t[0], t[1], t[2])) {
          for (const Part& p : b->view()) {
            if (!isLeavesMaterial(p.material)) c |= partSolidCells(p);
          }
        }
        return c;
      };
      GridCells c;
      if (cache) {
        const int64_t key = (static_cast<int64_t>(t[0] + (1 << 20)) << 42) | (static_cast<int64_t>(t[2] + (1 << 20)) << 21) |
                            static_cast<int64_t>(t[1] + (1 << 20));
        const auto it = cache->find(key);
        c = it != cache->end() ? it->second : cache->emplace(key, fill()).first->second;
      } else {
        c = fill();
      }
      auto& slot = tiles[static_cast<size_t>(std::min(tileCount, 8))];
      slot = {t, c};
      tileCount = std::min(tileCount + 1, 9);
      cells = &slot.second;
    }
    return cells->test(static_cast<size_t>(cellAt(g[0] - t[0] * G, g[1] - t[1] * G, g[2] - t[2] * G))) ? 1 : 0;
  };
  // The cells round each corner, (G + 2)² of them; a corner's openness from
  // its four: the sides and the diagonal of whichever square is open
  // (classic voxel AO), which comes to the same for every open square.
  std::array<uint8_t, 64> occ{};
  const int w = G + 2;
  for (int j = 0; j < w; ++j) {
    for (int i = 0; i < w; ++i) occ[static_cast<size_t>(i + w * j)] = static_cast<uint8_t>(taken(base1 + i - 1, base2 + j - 1));
  }
  FaceAO out{};
  for (int j = 0; j <= G; ++j) {
    for (int i = 0; i <= G; ++i) {
      const int a = occ[static_cast<size_t>(i + w * j)], b = occ[static_cast<size_t>(i + 1 + w * j)];
      const int c = occ[static_cast<size_t>(i + w * (j + 1))], d = occ[static_cast<size_t>(i + 1 + w * (j + 1))];
      const int count = a + b + c + d;
      // Two taken across from each other are both sides of an open square: shut.
      const int open = count >= 3 || (count == 2 && a == d) ? 0 : 3 - count;
      const int k = i + (G + 1) * j;
      out[static_cast<size_t>(k / 16)] |= static_cast<uint32_t>(open) << (2 * (k % 16));
    }
  }
  return out;
}

void meshChunk(const World& world, int cx, int cz, TerrainMesh& out, const TerrainArt* art) {
  Builder b(world, out, art);
  const int s = world.blocks().shape().size;
  world.blocks().forEachBlockIn(cx * s, cx * s + s - 1, cz * s, cz * s + s - 1,
                                [&](int x, int y, int z, const Block&) {
                                  // Smoke left out; leaves are drawn by the leaves' pass (Builder::block skips them).
                                  if (const Block* solid = world.block(x, y, z)) b.block(x, y, z, *solid);
                                });
}

std::vector<TerrainMesh> meshChunks(const World& world, std::span<const std::pair<int, int>> chunks,
                                    const TerrainArt* art) {
  std::vector<TerrainMesh> out(chunks.size());
  jobs::parallelFor(chunks.size(), 1, [&](size_t from, size_t to) {
    for (size_t i = from; i < to; ++i) meshChunk(world, chunks[i].first, chunks[i].second, out[i], art);
  });
  return out;
}

TerrainMesh meshWorld(const World& world, const TerrainArt* art) {
  TerrainMesh out;
  world.blocks().forEachChunk(
      [&](int cx, int cz, std::span<const uint16_t>, std::span<const Block>) { meshChunk(world, cx, cz, out, art); });
  return out;
}

std::vector<uint32_t> sortedBlendIndices(const TerrainMesh& mesh, const float forward[3]) {
  std::vector<uint32_t> order(mesh.blendFaces.size());
  std::iota(order.begin(), order.end(), 0u);
  auto depth = [&](uint32_t i) {
    const float* c = mesh.blendFaces[i].centre;
    return c[0] * forward[0] + c[1] * forward[1] + c[2] * forward[2];
  };
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return depth(a) > depth(b); });
  std::vector<uint32_t> out;
  out.reserve(mesh.blendIndices.size());
  for (uint32_t i : order) {
    const auto& f = mesh.blendFaces[i];
    out.insert(out.end(), mesh.blendIndices.begin() + f.first, mesh.blendIndices.begin() + f.first + f.count);
  }
  return out;
}

std::array<float, 3> vertexNormal(uint32_t packed) {
  std::array<float, 3> n{};
  for (int i = 0; i < 3; ++i) n[i] = static_cast<int8_t>((packed >> (8 * i)) & 0xFF) / 127.0f;
  return n;
}


}  // namespace bxbe
