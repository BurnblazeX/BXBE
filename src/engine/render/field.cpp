#include "engine/render/field.h"

#include "engine/render/pbr.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <format>
#include <climits>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "engine/render/textures.h"
#include "engine/world/block.h"
#include "engine/world/materials.h"
#include "engine/world/world.h"

namespace bxbe {

double FieldLayout::voxelMetres() const { return kBlockMetres / voxels; }

double sunPenumbraCapVoxels(double voxelMetres) { return std::min(kSunPenumbraCap / voxelMetres, kFieldBand - 1.0); }

FieldLayout fieldLayout(int voxels) {
  FieldLayout l;
  l.voxels = std::max(1, voxels);
  l.bricks = (l.voxels + 7) / 8;
  while (l.voxels % l.bricks) ++l.bricks;
  l.brick = l.voxels / l.bricks;
  l.words = (l.tileBricks() + 31) / 32;
  l.leafWords = (kGrid * kGrid * kGrid + 31) / 32;
  return l;
}

double leafExtinction() { return -std::log(kLeafPass) / (kBlockMetres / kLightCells); }

FieldLayout fieldLayout() { return fieldLayout(worldScale().field); }

namespace {

int64_t ceilDiv(int64_t a, int64_t b) { return a >= 0 ? (a + b - 1) / b : -((-a) / b); }

bool bit(const uint32_t* words, int i) { return (words[i >> 5] >> (i & 31)) & 1u; }
void setBit(uint32_t* words, int i) { words[i >> 5] |= 1u << (i & 31); }

// Sets count bits from start.
void setBits(uint32_t* words, int start, int count) {
  while (count > 0) {
    const int w = start >> 5, s = start & 31, n = std::min(count, 32 - s);
    words[w] |= (n == 32 ? 0xFFFFFFFFu : ((1u << n) - 1)) << s;
    start += n;
    count -= n;
  }
}

// A box of a tile's voxels, the far sides exclusive.
using VoxBox = std::array<int, 6>;  // x0, x1, y0, y1, z0, z1

// A part's box (36ths) as the tile's voxels whose centres are inside it.
VoxBox partVoxels(const Box36& b, int F) {
  VoxBox v{};
  for (int a = 0; a < 6; ++a) v[a] = static_cast<int>(std::clamp<int64_t>(ceilDiv(2 * F * int64_t{b[a]} - 36, 72), 0, F));
  return v;
}

// A model cube (world texels) as the voxels of tile t whose centres are inside it:
// global voxel G's centre is at (2G + 1 - F) / 2F blocks.
VoxBox cubeVoxels(const ModelBox& m, const std::array<int, 3>& tile, int F) {
  const int64_t art = kModelUnits;
  VoxBox v{};
  for (int a = 0; a < 3; ++a) {
    const int64_t lo = ceilDiv(2 * F * int64_t{m.min[a]} + art * (F - 1), 2 * art) - int64_t{F} * tile[a];
    const int64_t hi = ceilDiv(2 * F * int64_t{m.max[a]} + art * (F - 1), 2 * art) - int64_t{F} * tile[a];
    v[2 * a] = static_cast<int>(std::clamp<int64_t>(lo, 0, F));
    v[2 * a + 1] = static_cast<int>(std::clamp<int64_t>(hi, 0, F));
  }
  return v;
}

bool emptyBox(const VoxBox& v) { return v[0] >= v[1] || v[2] >= v[3] || v[4] >= v[5]; }

// The tiles (world) a cube reaches into: x0, x1, y0, y1, z0, z1 inclusive.
std::array<int, 6> cubeTiles(const ModelBox& m) {
  // Tile b spans texels [art b - art/2, art b + art/2).
  std::array<int, 6> r{};
  const double art = kModelUnits;
  for (int a = 0; a < 3; ++a) {
    r[2 * a] = static_cast<int>(std::floor(m.min[a] / art + 0.5));
    r[2 * a + 1] = static_cast<int>(std::ceil(m.max[a] / art + 0.5)) - 1;
  }
  return r;
}

// Builds tiles' bricks from their boxes into the field.
class TileBuilder {
 public:
  explicit TileBuilder(Field& f) : f_(f), L_(f.layout) {
    scratch_.resize(static_cast<size_t>(L_.tileBricks()) * kBrickWords);
    const int b3 = L_.brick * L_.brick * L_.brick;
    fullBrick_.fill(0);
    setBits(fullBrick_.data(), 0, b3);
  }

  Field& field() { return f_; }

  // Tile (local) from its boxes; whole: a part fills it. glass: its glass
  // cells; image: its glass's images' word (Field::glassSlot); albedo, its
  // block's (Field::albedoSlot), its models' and its leaves' (ModelBox::albedo);
  // cells, its Grid cells' surfaces (Field::cellMap; 0, the block's for all).
  void build(int lx, int ly, int lz, std::span<const VoxBox> boxes, bool whole, std::span<const uint32_t> leaves,
             std::span<const uint32_t> glass, uint32_t image, uint32_t albedo, uint32_t modelAlbedo, uint32_t leafAlbedo,
             uint32_t cells) {
    const int n = L_.bricks, nb = L_.tileBricks(), b = L_.brick, W = L_.words;
    uint32_t* entry = &f_.tiles[static_cast<size_t>(f_.region.block(lx, ly, lz)) * L_.stride()];
    // What it had: its stored bricks, given back (reused if the new ones fit).
    uint32_t oldCount = 0;
    for (int w = 0; w < W; ++w) oldCount += std::popcount(entry[1 + w]);
    const uint32_t oldFirst = entry[0];
    std::fill(entry, entry + L_.distFirstAt(), 0u);  // the band's words stay (buildBand redoes them)
    entry[0] = kNoBricks;
    uint32_t* stored = entry + 1;
    uint32_t* full = entry + 1 + W;
    std::copy(leaves.begin(), leaves.end(), entry + L_.leafAt());
    std::copy(glass.begin(), glass.end(), entry + L_.glassAt());
    for (const uint32_t g : glass) f_.hasGlass = f_.hasGlass || g;
    entry[L_.imageAt()] = image;
    entry[L_.albedoAt()] = albedo;
    entry[L_.albedoAt() + 1] = modelAlbedo;
    entry[L_.albedoAt() + 2] = leafAlbedo;
    entry[L_.cellsAt()] = cells;
    std::vector<uint32_t> keep;
    if (whole) {
      setBits(full, 0, nb);
    } else if (!boxes.empty()) {
      std::fill(scratch_.begin(), scratch_.end(), 0u);
      for (const VoxBox& v : boxes) {
        if (emptyBox(v)) continue;
        for (int bz = v[4] / b; bz <= (v[5] - 1) / b; ++bz) {
          for (int by = v[2] / b; by <= (v[3] - 1) / b; ++by) {
            for (int bx = v[0] / b; bx <= (v[1] - 1) / b; ++bx) {
              uint32_t* brick = &scratch_[static_cast<size_t>(bx + n * (by + n * bz)) * kBrickWords];
              const int x0 = std::max(v[0] - bx * b, 0), x1 = std::min(v[1] - bx * b, b);
              const int y0 = std::max(v[2] - by * b, 0), y1 = std::min(v[3] - by * b, b);
              const int z0 = std::max(v[4] - bz * b, 0), z1 = std::min(v[5] - bz * b, b);
              for (int z = z0; z < z1; ++z) {
                for (int y = y0; y < y1; ++y) setBits(brick, x0 + b * (y + b * z), x1 - x0);
              }
            }
          }
        }
      }
      for (int i = 0; i < nb; ++i) {
        const uint32_t* brick = &scratch_[static_cast<size_t>(i) * kBrickWords];
        bool any = false, all = true;
        for (int w = 0; w < kBrickWords; ++w) {
          any = any || brick[w];
          all = all && brick[w] == fullBrick_[static_cast<size_t>(w)];
        }
        if (all) {
          setBit(full, i);
        } else if (any) {
          setBit(stored, i);
          keep.insert(keep.end(), brick, brick + kBrickWords);
        }
      }
    }
    const uint32_t count = static_cast<uint32_t>(keep.size() / kBrickWords);
    if (count == 0) {
      f_.leaked += oldCount;
      return;
    }
    if (oldCount >= count && oldFirst != kNoBricks) {
      entry[0] = oldFirst;
      std::copy(keep.begin(), keep.end(), f_.bricks.begin() + static_cast<ptrdiff_t>(oldFirst) * kBrickWords);
      f_.leaked += oldCount - count;
    } else {
      entry[0] = static_cast<uint32_t>(f_.bricks.size() / kBrickWords);
      f_.bricks.insert(f_.bricks.end(), keep.begin(), keep.end());
      f_.leaked += oldCount;
    }
  }

 private:
  Field& f_;
  const FieldLayout& L_;
  std::vector<uint32_t> scratch_;
  std::array<uint32_t, kBrickWords> fullBrick_{};
};

int64_t tileKey(int x, int y, int z) {
  return (static_cast<int64_t>(x + (1 << 20)) << 42) | (static_cast<int64_t>(z + (1 << 20)) << 21) |
         static_cast<int64_t>(y + (1 << 20));
}
std::array<int, 3> tileOfKey(int64_t k) {
  constexpr int64_t kMask = (int64_t{1} << 21) - 1;
  return {static_cast<int>((k >> 42) - (1 << 20)), static_cast<int>((k & kMask) - (1 << 20)),
          static_cast<int>(((k >> 21) & kMask) - (1 << 20))};
}

// Every solid cube's tiles inside the region: tile key -> the cubes.
std::unordered_map<int64_t, std::vector<const ModelBox*>> cubesByTile(const BoxRegion& r, const std::vector<ModelBox>& models,
                                                                     const std::unordered_set<int64_t>* only) {
  std::unordered_map<int64_t, std::vector<const ModelBox*>> out;
  for (const ModelBox& m : models) {
    const auto t = cubeTiles(m);
    for (int z = std::max(t[4], r.lo[2]); z <= std::min(t[5], r.lo[2] + r.size[2] - 1); ++z) {
      for (int y = std::max(t[2], r.lo[1]); y <= std::min(t[3], r.lo[1] + r.size[1] - 1); ++y) {
        for (int x = std::max(t[0], r.lo[0]); x <= std::min(t[1], r.lo[0] + r.size[0] - 1); ++x) {
          const int64_t k = tileKey(x, y, z);
          if (!only || only->contains(k)) out[k].push_back(&m);
        }
      }
    }
  }
  return out;
}

// One tile (world x, y, z) from its block and cubes.
void buildTile(TileBuilder& tb, const Field& f, const World& world, int x, int y, int z,
               const std::vector<const ModelBox*>* cubes, std::vector<VoxBox>& boxes, const TerrainArt* art) {
  const int F = f.layout.voxels, G = kGrid, c36 = gridCell36();
  boxes.clear();
  bool whole = false;
  uint32_t glass[8] = {};
  std::array<MaterialId, 216> glassOf{};  // a glass cell's material (kGrid at most 6)
  bool anyGlass = false;
  const Block* block = world.block(x, y, z);
  uint32_t albedo = 0;  // the first opaque part's material's
  std::array<uint16_t, 216> cellSlot{};  // each Grid cell's part's material's slot (kGrid at most 6)
  bool mixed = false;  // parts of more than one material: the cells keep their own
  uint32_t leaves[8] = {};
  uint32_t leafAlbedo = 0;   // the first leaf cell's (its species' leaves')
  if (block) {
    for (const Part& p : block->view()) {
      if (isLeavesMaterial(p.material)) {
        // Leaves as a tree's: the Grid cells it fills (world/model.h BlockLeaves).
        const GridCells cells = partSolidCells(p);
        for (int c = 0; c < G * G * G; ++c) {
          if (cells.test(static_cast<size_t>(c))) setBit(leaves, c);
        }
        if (!leafAlbedo) leafAlbedo = bxbe::leafAlbedo(kBlockLeafSpecies);
        continue;
      }
      if (isGlassMaterial(p.material) || isTranslucentMaterial(p.material)) {
        // Light passes, tinted: the Grid cells whose centres it holds.
        for (const Box36& b : partBoxes(p)) {
          for (int k = 0; k < G; ++k) {
            for (int j = 0; j < G; ++j) {
              for (int i = 0; i < G; ++i) {
                const int cx = i * c36 + c36 / 2, cy = j * c36 + c36 / 2, cz = k * c36 + c36 / 2;
                if (cx < b[0] || cx >= b[1] || cy < b[2] || cy >= b[3] || cz < b[4] || cz >= b[5]) continue;
                setBit(glass, cellAt(i, j, k));
                glassOf[static_cast<size_t>(cellAt(i, j, k))] = p.material;
                anyGlass = true;
              }
            }
          }
        }
        continue;
      }
      const uint32_t slot = tb.field().albedoSlot(p.material, art);
      if (!albedo) albedo = slot;
      mixed = mixed || slot != albedo;
      for (const Box36& b : partBoxes(p)) {
        if (b[0] <= 0 && b[2] <= 0 && b[4] <= 0 && b[1] >= kTile36 && b[3] >= kTile36 && b[5] >= kTile36) whole = true;
        boxes.push_back(partVoxels(b, F));
        // The Grid cells it reaches into (a slope's steps too).
        for (int k = 0; k < G; ++k) {
          for (int j = 0; j < G; ++j) {
            for (int i = 0; i < G; ++i) {
              if (b[0] >= (i + 1) * c36 || b[1] <= i * c36 || b[2] >= (j + 1) * c36 || b[3] <= j * c36 ||
                  b[4] >= (k + 1) * c36 || b[5] <= k * c36) {
                continue;
              }
              uint16_t& c = cellSlot[static_cast<size_t>(cellAt(i, j, k))];
              if (!c) c = static_cast<uint16_t>(std::min<uint32_t>(slot, 0xFFFF));
            }
          }
        }
      }
    }
  }
  uint32_t image = 0;
  if (anyGlass) {
    // Each glass cell's images: the tile's word is its material's, or, with
    // more than one, a map of them (kGlassMapBit: a u16 a Grid cell).
    std::array<uint16_t, 216> cellImage{};
    bool several = false;
    for (int c = 0; c < G * G * G; ++c) {
      if (!bit(glass, c)) continue;
      const MaterialId m = glassOf[static_cast<size_t>(c)];
      const uint32_t slot = tb.field().glassSlot(m, art);
      cellImage[static_cast<size_t>(c)] = static_cast<uint16_t>(slot);
      several = several || (image && slot != image);
      if (!image) image = slot;
      // Its surface in the cell map (a march that stops at its solid texels
      // reads them there); the tile's own slot stays its opaque parts' (GI's albedo).
      const uint32_t surface = tb.field().albedoSlot(m, art);
      mixed = mixed || surface != albedo;
      cellSlot[static_cast<size_t>(c)] = static_cast<uint16_t>(std::min<uint32_t>(surface, 0xFFFF));
    }
    if (several) image = kGlassMapBit | tb.field().cellMap(std::span<const uint16_t>(cellImage.data(), static_cast<size_t>(G * G * G)));
  }
  uint32_t modelAlbedo = 0;  // the first solid cube's model's
  if (cubes) {
    const int g = kModelUnits / kGrid;  // a Grid cell's texels
    for (const ModelBox* m : *cubes) {
      if (m->medium <= 0) {
        if (!whole) boxes.push_back(cubeVoxels(*m, {x, y, z}, F));
        if (!modelAlbedo) modelAlbedo = m->albedo;
        continue;
      }
      // A leaf cell: the Grid cell of this tile its centre is in.
      int c[3];
      const int tile[3] = {x, y, z};
      bool in = true;
      for (int a = 0; a < 3; ++a) {
        const int centre = (m->min[a] + m->max[a]) / 2 - (kModelUnits * tile[a] - kModelUnits / 2);
        c[a] = centre >= 0 ? centre / g : -1;
        in = in && c[a] >= 0 && c[a] < kGrid;
      }
      if (in) setBit(leaves, cellAt(c[0], c[1], c[2]));
      if (in && !leafAlbedo) leafAlbedo = m->albedo;
    }
  }
  const auto words = static_cast<size_t>(f.layout.leafWords);
  // A tile of one material and no cubes: its block's slot for every cell; else a map (a reflection tells parts from cubes by it).
  const uint32_t cells = mixed || modelAlbedo ? tb.field().cellMap(std::span<const uint16_t>(cellSlot.data(), static_cast<size_t>(G * G * G))) : 0;
  tb.build(x - f.region.lo[0], y - f.region.lo[1], z - f.region.lo[2], boxes, whole,
           std::span<const uint32_t>(leaves, words), std::span<const uint32_t>(glass, words), image, albedo, modelAlbedo, leafAlbedo,
           cells);
}

bool inside(const BoxRegion& r, int x, int y, int z) {
  return x >= r.lo[0] && y >= r.lo[1] && z >= r.lo[2] && x < r.lo[0] + r.size[0] && y < r.lo[1] + r.size[1] &&
         z < r.lo[2] + r.size[2];
}

double msSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

std::array<int, 3> Field::dims() const {
  return {region.size[0] * layout.voxels, region.size[1] * layout.voxels, region.size[2] * layout.voxels};
}

Vec3 Field::origin() const {
  return {(region.lo[0] - 0.5) * kBlockMetres, (region.lo[1] - 0.5) * kBlockMetres, (region.lo[2] - 0.5) * kBlockMetres};
}

bool Field::solid(int x, int y, int z) const {
  const auto D = dims();
  if (x < 0 || y < 0 || z < 0 || x >= D[0] || y >= D[1] || z >= D[2]) return false;
  const int F = layout.voxels, b = layout.brick, n = layout.bricks, W = layout.words;
  const uint32_t* entry = &tiles[static_cast<size_t>(region.block(x / F, y / F, z / F)) * layout.stride()];
  const int ix = x % F, iy = y % F, iz = z % F;
  const int bi = ix / b + n * (iy / b + n * (iz / b));
  if (bit(entry + 1 + W, bi)) return true;
  if (!bit(entry + 1, bi)) return false;
  uint32_t index = entry[0];
  for (int w = 0; w < bi >> 5; ++w) index += std::popcount(entry[1 + w]);
  index += std::popcount(entry[1 + (bi >> 5)] & ((1u << (bi & 31)) - 1));
  const uint32_t* brick = &bricks[static_cast<size_t>(index) * kBrickWords];
  return bit(brick, ix % b + b * (iy % b + b * (iz % b)));
}

uint32_t Field::fullBricks() const {
  uint32_t n = 0;
  for (size_t t = 0; t < tiles.size(); t += layout.stride()) {
    for (int w = 0; w < layout.words; ++w) n += std::popcount(tiles[t + 1 + layout.words + w]);
  }
  return n;
}

uint32_t Field::usedTiles() const {
  uint32_t n = 0;
  for (size_t t = 0; t < tiles.size(); t += layout.stride()) {
    bool any = false;
    for (int w = 0; w < 2 * layout.words + 2 * layout.leafWords; ++w) any = any || tiles[t + 1 + w];
    n += any;
  }
  return n;
}

void Field::findTop(int lx, int lz) {
  int32_t top = -1;
  for (int y = region.size[1] - 1; y >= 0 && top < 0; --y) {
    const uint32_t* e = &tiles[static_cast<size_t>(region.block(lx, y, lz)) * layout.stride()];
    for (int w = 0; w < 2 * layout.words + 2 * layout.leafWords; ++w) {
      if (e[1 + w]) top = y;
    }
    for (int w = 0; w < layout.words; ++w) {
      if (e[layout.distMaskAt() + w]) top = y;  // the band over the top: the cone reads it
    }
  }
  tops[static_cast<size_t>(lz * region.size[0] + lx)] = top;
}

void Field::findGroupTop(int gx, int gz) {
  int32_t top = -1;
  for (int z = gz * kFieldGroup; z < std::min((gz + 1) * kFieldGroup, region.size[2]); ++z) {
    for (int x = gx * kFieldGroup; x < std::min((gx + 1) * kFieldGroup, region.size[0]); ++x) {
      top = std::max(top, tops[static_cast<size_t>(z * region.size[0] + x)]);
    }
  }
  groupTops[static_cast<size_t>(gz * groupsX() + gx)] = top;
}

bool Field::leafy(int x, int y, int z) const {
  const auto D = dims();
  if (x < 0 || y < 0 || z < 0 || x >= D[0] || y >= D[1] || z >= D[2]) return false;
  const int F = layout.voxels, gs = F / kGrid;
  const uint32_t* entry = &tiles[static_cast<size_t>(region.block(x / F, y / F, z / F)) * layout.stride()];
  return bit(entry + layout.leafAt(), cellAt(x % F / gs, y % F / gs, z % F / gs));
}

size_t Field::imageWords() { return 6 * static_cast<size_t>(kTextureTexels) * kTextureTexels; }

uint32_t Field::glassSlot(MaterialId m, const TerrainArt* art) {
  constexpr uint32_t kUnset = UINT32_MAX;
  if (!art) return 0;
  if (glassSlots.size() <= m) glassSlots.resize(static_cast<size_t>(m) + 1, kUnset);
  if (glassSlots[m] != kUnset) return glassSlots[m];
  const int K = kTextureTexels, last = K - 1;
  std::vector<uint32_t> image(imageWords(), 0xFFFFFFu);
  bool tinted = false;
  for (int face = 0; face < 6; ++face) {
    const uint16_t layer = art->layerFor(m, face);
    if (!layer) continue;
    for (int ty = 0; ty < K; ++ty) {
      for (int tx = 0; tx < K; ++tx) {
        // The art's pixel for texel (tx, ty) on the face (shaders/terrain.slang artPixel).
        int px = tx, py = ty;
        switch (face) {
          case 0: px = last - ty, py = last - tx; break;
          case 1: px = ty, py = last - tx; break;
          case 2: break;
          case 3: case 4: py = last - ty; break;
          default: px = last - tx, py = last - ty; break;
        }
        const uint8_t* texel = &art->rgba[((static_cast<size_t>(layer) * K + py) * K + px) * 4];
        const Vec3 t = glassTexelTint(texel);
        const auto q = [](double v) { return static_cast<uint32_t>(std::clamp(std::lround(v * 255), 0L, 255L)); };
        uint32_t& out = image[static_cast<size_t>((face * K + ty) * K + tx)];
        // Its normal map's divergence, over its neighbours in the art (DirectX green: +y down the rows, as the rows go).
        double div = 0;
        if (art->normals.size() >= art->rgba.size()) {
          const auto n = [&](int x, int y, int c) {
            x = std::clamp(x, 0, last), y = std::clamp(y, 0, last);
            return art->normals[((static_cast<size_t>(layer) * K + y) * K + x) * 4 + c] / 255.0 * 2 - 1;
          };
          div = 0.5 * ((n(px + 1, py, 0) - n(px - 1, py, 0)) + (n(px, py + 1, 1) - n(px, py - 1, 1)));
        }
        const auto d8 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::lround(div * kGlassDivScale), -126L, 126L))));
        out = texel[3] >= kSolidAlpha ? kGlassSolidTexel : q(t.x) | (q(t.y) << 8) | (q(t.z) << 16) | (d8 << 24);
        tinted = tinted || out != 0xFFFFFFu;  // a tint, a solid texel or a bump (the caustics)
      }
    }
  }
  uint32_t slot = 0;
  if (tinted) {
    slot = static_cast<uint32_t>(glass.size() / imageWords()) + 1;
    glass.insert(glass.end(), image.begin(), image.end());
  }
  return glassSlots[m] = slot;
}

uint32_t Field::albedoSlot(MaterialId m, const TerrainArt* art) {
  constexpr uint32_t kUnset = UINT32_MAX;
  if (!art) return 0;
  if (albedoSlots.size() <= m) albedoSlots.resize(static_cast<size_t>(m) + 1, kUnset);
  if (albedoSlots[m] != kUnset) return albedoSlots[m];
  const auto lin = [](uint8_t v) {
    const double c = v / 255.0;
    return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
  };
  const auto at = static_cast<uint32_t>(albedos.size());
  const int K = kTextureTexels;
  // The PBR art's (textures.h shaded) where it has it; a metal texel bounces
  // its F0 (its albedo is that), nothing diffusely (WebBXB lpv.js specularAlbedo).
  const bool pbr = art->shaded.size() == art->rgba.size() && art->specular.size() == art->rgba.size();
  const int solidFrom = art->lookOf(m) == Look::Translucent ? kSolidAlpha : 128;
  for (int face = 0; face < 6; ++face) {
    const uint16_t layer = art->layerFor(m, face);
    double sum[3] = {};
    int n = 0;
    for (int i = 0; i < K * K; ++i) {
      const size_t at = (static_cast<size_t>(layer) * K * K + static_cast<size_t>(i)) * 4;
      const uint8_t* t = &(pbr ? art->shaded : art->rgba)[at];
      if (t[3] < solidFrom) continue;  // a cut-out's holes, a glass's glass
      if (pbr && art->specular[at + 1] >= 230) {
        const LabSpecular s = decodeSpecular(&art->specular[at], {lin(t[0]), lin(t[1]), lin(t[2])});
        for (int c = 0; c < 3; ++c) sum[c] += s.f0[c];
      } else {
        for (int c = 0; c < 3; ++c) sum[c] += lin(t[c]);
      }
      ++n;
    }
    uint32_t w = kKnownAlbedo;
    for (int c = 0; c < 3; ++c) {
      w |= static_cast<uint32_t>(std::clamp(std::lround(n ? sum[c] / n * 255 : 0.0), 0L, 255L)) << (8 * c);
    }
    albedos.push_back(w);
  }
  // Its faces' art layers (a reflection reads the texel it hit, texelgi.slang reflectMain).
  for (int face = 0; face < 6; face += 2) {
    albedos.push_back(static_cast<uint32_t>(art->layerFor(m, face)) | (static_cast<uint32_t>(art->layerFor(m, face + 1)) << 16));
  }
  return albedoSlots[m] = at + 1;
}

uint32_t Field::cellMap(std::span<const uint16_t> cells) {
  std::string key(reinterpret_cast<const char*>(cells.data()), cells.size() * sizeof(uint16_t));
  if (const auto it = cellMaps.find(key); it != cellMaps.end()) return it->second;
  const auto at = static_cast<uint32_t>(albedos.size());
  for (size_t i = 0; i < cells.size(); i += 2) {
    albedos.push_back(cells[i] | (i + 1 < cells.size() ? static_cast<uint32_t>(cells[i + 1]) << 16 : 0u));
  }
  cellMaps.emplace(std::move(key), at + 1);
  return at + 1;
}

bool Field::glassy(int x, int y, int z) const {
  const auto D = dims();
  if (x < 0 || y < 0 || z < 0 || x >= D[0] || y >= D[1] || z >= D[2]) return false;
  const int F = layout.voxels, gs = F / kGrid;
  const uint32_t* entry = &tiles[static_cast<size_t>(region.block(x / F, y / F, z / F)) * layout.stride()];
  return bit(entry + layout.glassAt(), cellAt(x % F / gs, y % F / gs, z % F / gs));
}

namespace {

// A pane a march entered, at t across axis (-1: started inside, so along the
// ray's longest axis) into voxel v: the log of its entry texel's tint (the
// face it came in through, at the point it did) and what the pane's two
// faces let through, (1 - F)^2 at the angle it met them (WebBXB's glass.js:
// faces parallel, the exit meets the same angle; f0 0.04).
struct Pane {
  Vec3 log{};
  double surface = 1;
  bool solid = false;  // its texel is solid: nothing through (surface 0)
};
Pane paneEntered(const Field& f, uint32_t word, const std::array<int, 3>& v, const double o[3], const double d[3],
                 double t, int axis, double caustics = 0) {
  if (word & kGlassMapBit) {  // the glass cell's own material's
    const int gs = f.layout.voxels / kGrid;
    const auto c = static_cast<uint32_t>(cellAt(v[0] % f.layout.voxels / gs, v[1] % f.layout.voxels / gs, v[2] % f.layout.voxels / gs));
    word = (f.albedos[(word & ~kGlassMapBit) - 1 + c / 2] >> (c % 2 * 16)) & 0xFFFFu;
  }
  int a = axis;
  if (a < 0) a = std::abs(d[0]) >= std::abs(d[1]) && std::abs(d[0]) >= std::abs(d[2]) ? 0 : std::abs(d[1]) >= std::abs(d[2]) ? 1 : 2;
  const double cosI = std::abs(d[a]), F0 = 0.04, fr = F0 + (1 - F0) * std::pow(1 - cosI, 5);
  Pane p;
  p.surface = (1 - fr) * (1 - fr);
  if (!word) return p;
  const int F = f.layout.voxels, K = kTextureTexels;
  const int face = 2 * a + (d[a] > 0 ? 1 : 0);  // going +a, it came in by the -a face
  const auto texel = [&](int ax) {  // along tangent axis ax, in its tile, kept in voxel v
    const double q = std::clamp(o[ax] + d[ax] * t, static_cast<double>(v[ax]), v[ax] + 0.999);
    return std::clamp(static_cast<int>(std::floor((q - (v[ax] / F) * F) * K / F)), 0, K - 1);
  };
  const int u = a == 0 ? 1 : 0, w = a == 2 ? 1 : 2;  // the face's tangents (terrain_mesh.h)
  const uint32_t c = f.glass[static_cast<size_t>(word - 1) * Field::imageWords() +
                             static_cast<size_t>((face * K + texel(w)) * K + texel(u))];
  if (glassTexelSolid(c)) {
    p.solid = true;
    p.surface = 0;
    return p;
  }
  if (caustics > 0) {  // focused or spread by the texel's bumps, the more the farther from the ray's start
    p.surface *= std::clamp(1 + caustics * t * f.layout.voxelMetres() * glassTexelDiv(c), kCausticLow, kCausticHigh);
  }
  const auto ln = [](uint32_t b) { return std::log(std::max(b / 255.0, 1e-3)); };
  p.log = {ln(c & 255), ln((c >> 8) & 255), ln((c >> 16) & 255)};
  return p;
}

// Tint through length voxels of the pane (Beer-Lambert: its texel's colour a block).
void absorb(Vec3& tint, const Vec3& log, double length) {
  tint = {tint.x * std::exp(log.x * length), tint.y * std::exp(log.y * length), tint.z * std::exp(log.z * length)};
}

}  // namespace

namespace {

constexpr double kPassGone = 1e-3;  // leaves let so little through the march stops

// The march's set-up: the ray clipped to the region, its first voxel.
struct MarchStart {
  bool ok = false;
  double t = 0;
  std::array<int, 3> v{};
  int axis = -1;
};

MarchStart marchStart(const std::array<int, 3>& D, const double o[3], const double d[3], double maxT) {
  MarchStart s;
  double t0 = 0, t1 = maxT;
  for (int a = 0; a < 3; ++a) {
    if (d[a] == 0) {
      if (o[a] < 0 || o[a] >= D[a]) return s;
      continue;
    }
    double ta = (0 - o[a]) / d[a], tb = (D[a] - o[a]) / d[a];
    if (ta > tb) std::swap(ta, tb);
    if (ta > t0) t0 = ta, s.axis = a;
    t1 = std::min(t1, tb);
  }
  if (t0 > t1) return s;
  for (int a = 0; a < 3; ++a) s.v[a] = std::clamp(static_cast<int>(std::floor(o[a] + d[a] * t0)), 0, D[a] - 1);
  if (s.axis >= 0) s.v[s.axis] = d[s.axis] > 0 ? 0 : D[s.axis] - 1;
  s.t = t0;
  s.ok = true;
  return s;
}

// Leaves the box lo..hi (voxels, inclusive) the ray is in: t, v and axis to the first voxel past it.
void leaveBox(const double o[3], const double d[3], const double inv[3], const int lo[3], const int hi[3], double& t,
              std::array<int, 3>& v, int& axis) {
  double best = std::numeric_limits<double>::infinity();
  int ax = 0;
  for (int a = 0; a < 3; ++a) {
    if (d[a] == 0) continue;
    const double ta = ((d[a] > 0 ? hi[a] + 1 : lo[a]) - o[a]) * inv[a];
    if (ta < best) best = ta, ax = a;
  }
  t = best;
  for (int a = 0; a < 3; ++a) {
    if (a == ax) continue;
    v[a] = std::clamp(static_cast<int>(std::floor(o[a] + d[a] * t)), lo[a], hi[a]);
  }
  v[ax] = d[ax] > 0 ? hi[ax] + 1 : lo[ax] - 1;
  axis = ax;
}

}  // namespace

namespace {
// The band's distance at q (local voxels, continuous), trilinear between the
// voxel centres round it (WebBXB read its field filtered): the cone's room
// varies smoothly along and across the ray, where the voxels' own whole
// distances stepped its penumbra into copies of the silhouette a voxel apart.
double distanceAt(const Field& f, const double q[3]) {
  double g[3], w[3];
  int i[3];
  for (int a = 0; a < 3; ++a) g[a] = q[a] - 0.5, i[a] = static_cast<int>(std::floor(g[a])), w[a] = g[a] - i[a];
  double c[2][2];
  for (int z = 0; z < 2; ++z) {
    for (int y = 0; y < 2; ++y) {
      const double x0 = f.distance(i[0], i[1] + y, i[2] + z), x1 = f.distance(i[0] + 1, i[1] + y, i[2] + z);
      c[z][y] = x0 + (x1 - x0) * w[0];
    }
  }
  const double z0 = c[0][0] + (c[0][1] - c[0][0]) * w[1], z1 = c[1][0] + (c[1][1] - c[1][0]) * w[1];
  return z0 + (z1 - z0) * w[2];
}
}  // namespace

FieldHit marchField(const Field& f, const Vec3& origin, const Vec3& dir, double maxT, int maxSteps, double coneR,
                    bool glassStops, double caustics) {
  const double o[3] = {origin.x, origin.y, origin.z}, d[3] = {dir.x, dir.y, dir.z};
  const double inv[3] = {d[0] ? 1 / d[0] : 0, d[1] ? 1 / d[1] : 0, d[2] ? 1 / d[2] : 0};
  const auto D = f.dims();
  FieldHit h;
  MarchStart s = marchStart(D, o, d, maxT);
  if (!s.ok) return h;
  const int F = f.layout.voxels, b = f.layout.brick, n = f.layout.bricks, W = f.layout.words, S = f.layout.stride();
  const int LW = f.layout.leafWords, gs = F / kGrid, GA = f.layout.glassAt(), IA = f.layout.imageAt();
  const double k = leafExtinction() * f.layout.voxelMetres();  // a voxel's length of leaves
  bool inGlass = false;  // the last voxel was glass: the next glass voxel isn't a pane entered
  Vec3 pane{};           // the pane it's in: its texel's log
  const double perBlock = 1.0 / F;
  const bool cone = coneR > 0;
  const double capR = sunPenumbraCapVoxels(f.layout.voxelMetres());  // the penumbra's widest, voxels
  // How much less than a voxel's own distance the trilinear read can be: its
  // corners are within sqrt 3 of it, each rounded by a half.
  constexpr double kDistSlack = 2.75;
  const int DM = f.layout.distMaskAt();
  double t = s.t;
  std::array<int, 3> v = s.v;
  int axis = s.axis;
  for (; h.steps < maxSteps; ++h.steps) {
    if (t > maxT || v[0] < 0 || v[1] < 0 || v[2] < 0 || v[0] >= D[0] || v[1] >= D[1] || v[2] >= D[2]) return h;
    const int tile[3] = {v[0] / F, v[1] / F, v[2] / F};
    const uint32_t* entry = &f.tiles[static_cast<size_t>(f.region.block(tile[0], tile[1], tile[2])) * S];
    bool any = false, leafTile = false, glassTile = false;
    const bool reading = cone;
    if (reading) {
      for (int w = 0; w < W; ++w) any = any || entry[DM + w];
    }
    for (int w = 0; w < 2 * W; ++w) any = any || entry[1 + w];
    for (int w = 0; w < LW; ++w) leafTile = leafTile || entry[1 + 2 * W + w];
    for (int w = 0; w < LW; ++w) glassTile = glassTile || entry[GA + w];
    if (!any && !leafTile && !glassTile) {
      inGlass = false;
      // Above its group's top: the group, up to the region's, in one step;
      // above its column's, the column.
      const int g[2] = {tile[0] / kFieldGroup, tile[2] / kFieldGroup};
      const int groupTop = f.groupTops[static_cast<size_t>(g[1] * f.groupsX() + g[0])];
      const int top = f.tops[static_cast<size_t>(tile[2] * f.region.size[0] + tile[0])];
      int lo[3] = {tile[0] * F, tile[1] * F, tile[2] * F};
      int hi[3] = {lo[0] + F - 1, lo[1] + F - 1, lo[2] + F - 1};
      if (tile[1] > groupTop) {
        lo[0] = g[0] * kFieldGroup * F, lo[1] = (groupTop + 1) * F, lo[2] = g[1] * kFieldGroup * F;
        hi[0] = std::min(lo[0] + kFieldGroup * F, D[0]) - 1, hi[1] = D[1] - 1;
        hi[2] = std::min(lo[2] + kFieldGroup * F, D[2]) - 1;
      } else if (tile[1] > top) {
        lo[1] = (top + 1) * F, hi[1] = D[1] - 1;
      }
      leaveBox(o, d, inv, lo, hi, t, v, axis);
      continue;
    }
    const int in[3] = {v[0] - tile[0] * F, v[1] - tile[1] * F, v[2] - tile[2] * F};
    const int gc[3] = {in[0] / gs, in[1] / gs, in[2] / gs};
    const bool leafy = leafTile && bit(entry + 1 + 2 * W, cellAt(gc[0], gc[1], gc[2]));
    const bool glassy = glassTile && bit(entry + GA, cellAt(gc[0], gc[1], gc[2]));
    if (glassy && !inGlass) {  // a pane entered: the texel it came in by
      const Pane p = paneEntered(f, entry[IA], v, o, d, t, axis, caustics);
      if (p.solid && glassStops) {
        h.hit = true;
        h.t = t;
        h.voxel = v;
        h.axis = axis;
        h.vis = 0;
        h.visT = t;
        return h;
      }
      pane = p.log;
      h.tint = h.tint * p.surface;
      if (p.solid) return h;  // nothing gets through
    }
    inGlass = glassy;
    const double t0 = t;
    double jump = 0;  // the band's room ahead: sphere traced past it
    const int bc[3] = {in[0] / b, in[1] / b, in[2] / b};
    const int bi = bc[0] + n * (bc[1] + n * bc[2]);
    const bool full = bit(entry + 1 + W, bi);
    bool hit = full;
    const bool band = reading && bit(entry + DM, bi);
    if (!full) {
      if (!bit(entry + 1, bi) && !band) {
        // The brick, and in a tile with leaves or glass the Grid cell too: alike all through.
        int lo[3] = {tile[0] * F + bc[0] * b, tile[1] * F + bc[1] * b, tile[2] * F + bc[2] * b};
        int hi[3] = {lo[0] + b - 1, lo[1] + b - 1, lo[2] + b - 1};
        if (leafTile || glassTile) {
          for (int a = 0; a < 3; ++a) {
            lo[a] = std::max(lo[a], tile[a] * F + gc[a] * gs);
            hi[a] = std::min(hi[a], tile[a] * F + gc[a] * gs + gs - 1);
          }
        }
        leaveBox(o, d, inv, lo, hi, t, v, axis);
        if (glassy) absorb(h.tint, pane, (t - t0) * perBlock);
        if (leafy && (h.pass *= std::exp(-k * (t - t0))) < kPassGone) return h;
        continue;
      }
      const int vb = in[0] % b + b * (in[1] % b + b * (in[2] % b));
      if (bit(entry + 1, bi)) {
        uint32_t index = entry[0];
        for (int w = 0; w < bi >> 5; ++w) index += std::popcount(entry[1 + w]);
        index += std::popcount(entry[1 + (bi >> 5)] & ((1u << (bi & 31)) - 1));
        hit = bit(&f.bricks[static_cast<size_t>(index) * kBrickWords], vb);
      }
      if (band && !hit && t >= 1) {
        // The cone: how much room there is beside the ray here, over its width.
        uint32_t index = entry[DM - 1];
        for (int w = 0; w < bi >> 5; ++w) index += std::popcount(entry[DM + w]);
        index += std::popcount(entry[DM + (bi >> 5)] & ((1u << (bi & 31)) - 1));
        const uint32_t word = f.dists[static_cast<size_t>(index) * kDistWords + static_cast<size_t>(vb >> 3)];
        const double dist = static_cast<double>((word >> ((vb & 7) * 4)) & 15u);
        // Where the voxels round it could make it less (within kDistSlack of
        // this one's), the room read trilinear at the ray's middle through the voxel.
        double room = dist, at = t;
        if ((dist - kDistSlack - 0.5) / std::min(coneR * t, capR) < h.vis) {
          double out = maxT;
          for (int a = 0; a < 3; ++a) {
            if (d[a] != 0) out = std::min(out, (v[a] + (d[a] > 0 ? 1 : 0) - o[a]) * inv[a]);
          }
          at = 0.5 * (t + std::max(out, t));
          const double q[3] = {o[0] + d[0] * at, o[1] + d[1] * at, o[2] + d[2] * at};
          room = distanceAt(f, q);
        }
        const double cv = std::max(room - 0.5, 0.0) / std::min(coneR * at, capR);
        if (cv < h.vis) h.vis = cv, h.visT = at;
        // Nothing solid within dist - 2.5 of anywhere in this voxel (the
        // distance is centre to centre, rounded): jump that far, as WebBXB's
        // sphere trace did. Not through leaves or glass (the distances don't
        // see them), nor into a tile that has any.
        if (dist >= 4 && !leafTile && !glassTile) {
          jump = dist - 2.5;
          int to[3];
          for (int a = 0; a < 3; ++a) to[a] = static_cast<int>(std::floor(o[a] + d[a] * (t + jump))) / F;
          if ((to[0] != tile[0] || to[1] != tile[1] || to[2] != tile[2]) && to[0] >= 0 && to[1] >= 0 && to[2] >= 0 &&
              to[0] < f.region.size[0] && to[1] < f.region.size[1] && to[2] < f.region.size[2]) {
            const uint32_t* there = &f.tiles[static_cast<size_t>(f.region.block(to[0], to[1], to[2])) * S];
            for (int w = 0; w < 2 * LW; ++w) {
              if (there[1 + 2 * W + w]) jump = 0;
            }
          }
        }
        if (h.vis <= 0) {
          h.hit = true, h.t = t, h.voxel = v, h.axis = axis;
          return h;
        }
      }
    }
    if (hit) {
      h.hit = true;
      h.t = t;
      h.voxel = v;
      h.axis = axis;
      h.vis = 0;
      h.visT = t;
      return h;
    }
    if (jump > 0) {
      t += jump;
      for (int a = 0; a < 3; ++a) v[a] = static_cast<int>(std::floor(o[a] + d[a] * t));
      axis = -1;
    } else {
      const int lo[3] = {v[0], v[1], v[2]};
      leaveBox(o, d, inv, lo, lo, t, v, axis);
    }
    if (glassy) absorb(h.tint, pane, (t - t0) * perBlock);
    if (leafy && (h.pass *= std::exp(-k * (t - t0))) < kPassGone) return h;
  }
  return h;
}

bool marchSeeThrough(const Field& f, const Vec3& origin, const Vec3& dir, std::span<const std::pair<double, int>> faces,
                     double end, bool glassStops, double caustics, FieldHit& h) {
  const double o[3] = {origin.x, origin.y, origin.z}, d[3] = {dir.x, dir.y, dir.z};
  const double k = leafExtinction() * f.layout.voxelMetres();
  const int F = f.layout.voxels;
  // The kind of the voxel at t a hair past a face: 0 none, 1 leaves, 2 glass; its voxel.
  const auto kindAt = [&](double t, std::array<int, 3>& v) {
    for (int a = 0; a < 3; ++a) v[a] = static_cast<int>(std::floor(o[a] + d[a] * (t + 1e-4)));
    return f.glassy(v[0], v[1], v[2]) ? 2 : f.leafy(v[0], v[1], v[2]) ? 1 : 0;
  };
  int kind = 0;
  double from = 0;
  Vec3 pane{};
  const auto through = [&](double to) {  // the stretch from `from` to `to` in the kind it's in
    if (kind == 2) absorb(h.tint, pane, (to - from) / F);
    if (kind == 1) h.pass *= std::exp(-k * (to - from));
  };
  for (const auto& [t, axis] : faces) {
    std::array<int, 3> v{};
    const int next = kindAt(t, v);
    through(t);
    if (kind == 1 && h.pass < kPassGone) return false;
    if (next == 2 && kind != 2) {  // a pane entered: the texel it came in by
      const uint32_t* entry = &f.tiles[static_cast<size_t>(f.region.block(v[0] / F, v[1] / F, v[2] / F)) * f.layout.stride()];
      const Pane p = paneEntered(f, entry[f.layout.imageAt()], v, o, d, t, axis, caustics);
      if (p.solid && glassStops) {
        h.hit = true;
        h.t = t;
        h.voxel = v;
        h.axis = axis;
        h.vis = 0;
        h.visT = t;
        return false;
      }
      pane = p.log;
      h.tint = h.tint * p.surface;
      if (p.solid) return false;
    }
    kind = next;
    from = t;
  }
  through(end);
  return !(kind == 1 && h.pass < kPassGone);
}

FieldHit marchFieldPlain(const Field& f, const Vec3& origin, const Vec3& dir, double maxT, int maxSteps, bool glassStops,
                         double caustics) {
  const double o[3] = {origin.x, origin.y, origin.z}, d[3] = {dir.x, dir.y, dir.z};
  const double inv[3] = {d[0] ? 1 / d[0] : 0, d[1] ? 1 / d[1] : 0, d[2] ? 1 / d[2] : 0};
  const auto D = f.dims();
  FieldHit h;
  MarchStart s = marchStart(D, o, d, maxT);
  if (!s.ok) return h;
  const double k = leafExtinction() * f.layout.voxelMetres();
  double t = s.t;
  std::array<int, 3> v = s.v;
  int axis = s.axis;
  bool inGlass = false;
  Vec3 pane{};
  const int F = f.layout.voxels;
  for (; h.steps < maxSteps; ++h.steps) {
    if (t > maxT || v[0] < 0 || v[1] < 0 || v[2] < 0 || v[0] >= D[0] || v[1] >= D[1] || v[2] >= D[2]) return h;
    const bool leafy = f.leafy(v[0], v[1], v[2]);
    const bool glassy = f.glassy(v[0], v[1], v[2]);
    if (glassy && !inGlass) {
      const uint32_t* entry = &f.tiles[static_cast<size_t>(f.region.block(v[0] / F, v[1] / F, v[2] / F)) * f.layout.stride()];
      const Pane p = paneEntered(f, entry[f.layout.imageAt()], v, o, d, t, axis, caustics);
      if (p.solid && glassStops) {
        h.hit = true;
        h.t = t;
        h.voxel = v;
        h.axis = axis;
        return h;
      }
      pane = p.log;
      h.tint = h.tint * p.surface;
      if (p.solid) return h;
    }
    inGlass = glassy;
    const double t0 = t;
    if (f.solid(v[0], v[1], v[2])) {
      h.hit = true;
      h.t = t;
      h.voxel = v;
      h.axis = axis;
      return h;
    }
    const int lo[3] = {v[0], v[1], v[2]};
    leaveBox(o, d, inv, lo, lo, t, v, axis);
    if (glassy) absorb(h.tint, pane, (t - t0) / F);
    if (leafy && (h.pass *= std::exp(-k * (t - t0))) < kPassGone) return h;
  }
  return h;
}

GlassWalk glassWalk(const Field& f, const Vec3& o, const Vec3& dir, double ior, double f0) {
  const int F = f.layout.voxels, gs = F / kGrid;
  const auto glassCell = [&](const std::array<int, 3>& c) { return f.glassy(c[0] * gs, c[1] * gs, c[2] * gs); };
  GlassWalk w;
  w.p = o;
  w.dir = dir;
  double p[3] = {o.x, o.y, o.z}, d[3] = {dir.x, dir.y, dir.z};
  std::array<int, 3> cell{};
  for (int a = 0; a < 3; ++a) cell[a] = static_cast<int>(std::floor(p[a] / gs));
  for (int i = 0; i < kGlassWalkCells; ++i) {
    double best = std::numeric_limits<double>::max();
    int ax = 0;
    for (int a = 0; a < 3; ++a) {
      if (d[a] == 0) continue;
      const double ta = ((cell[a] + (d[a] > 0 ? 1 : 0)) * gs - p[a]) / d[a];
      if (ta < best) best = ta, ax = a;
    }
    best = std::max(best, 0.0);
    for (int a = 0; a < 3; ++a) p[a] += d[a] * best;
    w.len += best;
    std::array<int, 3> next = cell;
    next[ax] += d[ax] > 0 ? 1 : -1;
    if (glassCell(next)) {
      cell = next;
      continue;
    }
    double n[3] = {0, 0, 0};
    n[ax] = d[ax] > 0 ? 1 : -1;
    w.p = {p[0], p[1], p[2]};
    w.axis = ax;
    w.nOut = {n[0], n[1], n[2]};
    // The texel of the face it would leave by (as a ray coming in by it reads it).
    const uint32_t* entry = &f.tiles[static_cast<size_t>(f.region.block(cell[0] * gs / F, cell[1] * gs / F, cell[2] * gs / F)) *
                                     f.layout.stride()];
    std::array<int, 3> v{};
    for (int a = 0; a < 3; ++a) v[a] = std::clamp(static_cast<int>(std::floor(p[a])), cell[a] * gs, cell[a] * gs + gs - 1);
    const double back[3] = {-d[0], -d[1], -d[2]};
    if (paneEntered(f, entry[f.layout.imageAt()], v, p, back, 0, ax).solid) {
      w.end = GlassWalk::Frame;
      w.dir = {d[0], d[1], d[2]};
      return w;
    }
    // Refracted out (HLSL refract, the face's normal against the ray).
    const double eta = ior, cosI = std::abs(d[ax]), k = 1 - eta * eta * (1 - cosI * cosI);
    if (k < 0) {  // past the critical angle: back in, mirrored in the face
      if (++w.bounces > kGlassBounces) {
        w.dir = {d[0], d[1], d[2]};
        return w;
      }
      d[ax] = -d[ax];
      continue;
    }
    double t[3];
    for (int a = 0; a < 3; ++a) t[a] = eta * d[a] + (std::sqrt(k) - eta * cosI) * n[a];
    const double tl = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    const Vec3 out{t[0] / tl, t[1] / tl, t[2] / tl};
    const double fr = f0 + (1 - f0) * std::pow(1 - std::abs(t[ax] / tl), 5);
    w.end = GlassWalk::Out;
    w.dir = out;
    w.pass = 1 - fr;
    return w;
  }
  w.p = {p[0], p[1], p[2]};
  w.dir = {d[0], d[1], d[2]};
  return w;
}

Field buildField(const World& world, const std::vector<ModelBox>& models, const BoxRegion& region, const TerrainArt* art,
                 const Field* reuse, bool band) {
  const auto t0 = std::chrono::steady_clock::now();
  Field f;
  f.band = band;
  if (reuse && !reuse->band) reuse = nullptr;
  f.layout = fieldLayout();
  f.region = region;
  f.tiles.assign(static_cast<size_t>(region.blocks()) * f.layout.stride(), 0u);
  for (size_t t = 0; t < f.tiles.size(); t += f.layout.stride()) {
    f.tiles[t] = kNoBricks;
    f.tiles[t + f.layout.distFirstAt()] = kNoBricks;
  }
  const auto cubes = cubesByTile(region, models, nullptr);
  TileBuilder tb(f);
  std::vector<VoxBox> boxes;
  std::unordered_set<int64_t> done;
  const BoxRegion& r = region;
  world.blocks().forEachBlockIn(r.lo[0], r.lo[0] + r.size[0] - 1, r.lo[2], r.lo[2] + r.size[2] - 1,
                                [&](int x, int y, int z, const Block&) {
                                  if (!inside(r, x, y, z)) return;
                                  const int64_t k = tileKey(x, y, z);
                                  const auto it = cubes.find(k);
                                  buildTile(tb, f, world, x, y, z, it == cubes.end() ? nullptr : &it->second, boxes, art);
                                  if (it != cubes.end()) done.insert(k);
                                });
  // Tiles with cubes and no block.
  for (const auto& [k, list] : cubes) {
    if (done.contains(k)) continue;
    const auto [x, y, z] = tileOfKey(k);
    buildTile(tb, f, world, x, y, z, &list, boxes, art);
  }
  f.buildBand({0, 0, 0}, {region.size[0] - 1, region.size[1] - 1, region.size[2] - 1}, reuse);
  f.tops.assign(static_cast<size_t>(region.size[0] * region.size[2]), -1);
  for (int z = 0; z < region.size[2]; ++z) {
    for (int x = 0; x < region.size[0]; ++x) f.findTop(x, z);
  }
  f.groupTops.assign(static_cast<size_t>(f.groupsX() * f.groupsZ()), -1);
  for (int z = 0; z < f.groupsZ(); ++z) {
    for (int x = 0; x < f.groupsX(); ++x) f.findGroupTop(x, z);
  }
  f.ms = msSince(t0);
  return f;
}

Field buildField(const World& world, const std::vector<ModelBox>& models, const std::array<int, 2>* centre,
                 const TerrainArt* art) {
  return buildField(world, models, boxLightRegion(world, fieldLayout().voxels, centre), art);
}

bool updateField(Field& f, const World& world, const std::vector<ModelBox>& models,
                 std::span<const std::array<int, 3>> tiles, const TerrainArt* art) {
  const auto t0 = std::chrono::steady_clock::now();
  const BoxRegion& r = f.region;
  std::unordered_set<int64_t> wanted;
  std::vector<std::array<int, 3>> build;
  for (const auto& t : tiles) {
    // The region's rim is its margin of air: a tile there (or past it) grows
    // the region. A window's cut sides have no margin: past one is outside it.
    bool skip = false;
    for (int a = 0; a < 3; ++a) {
      const int lo = r.lo[a], hi = r.lo[a] + r.size[a] - 1;
      const bool cutLo = a != 1 && r.clipped && lo > r.spanLo[a];
      const bool cutHi = a != 1 && r.clipped && hi < r.spanHi[a];
      if ((t[a] < lo && cutLo) || (t[a] > hi && cutHi)) skip = true;
      else if ((t[a] <= lo && !cutLo) || (t[a] >= hi && !cutHi)) return false;
    }
    if (skip || !wanted.insert(tileKey(t[0], t[1], t[2])).second) continue;
    build.push_back(t);
  }
  const auto cubes = cubesByTile(r, models, &wanted);
  TileBuilder tb(f);
  std::vector<VoxBox> boxes;
  for (const auto& t : build) {
    const auto it = cubes.find(tileKey(t[0], t[1], t[2]));
    buildTile(tb, f, world, t[0], t[1], t[2], it == cubes.end() ? nullptr : &it->second, boxes, art);
  }
  // The band round them (a tile reaches a band past its side), and the tops of the columns it touched.
  if (!build.empty()) {
    std::array<int, 3> lo{INT_MAX, INT_MAX, INT_MAX}, hi{INT_MIN, INT_MIN, INT_MIN};
    const int reach = (kFieldBand + f.layout.voxels - 1) / f.layout.voxels;
    for (const auto& t : build) {
      for (int a = 0; a < 3; ++a) {
        lo[a] = std::min(lo[a], std::max(t[a] - r.lo[a] - reach, 0));
        hi[a] = std::max(hi[a], std::min(t[a] - r.lo[a] + reach, r.size[a] - 1));
      }
    }
    f.buildBand(lo, hi);
    for (int z = lo[2]; z <= hi[2]; ++z) {
      for (int x = lo[0]; x <= hi[0]; ++x) f.findTop(x, z);
    }
    for (int z = lo[2] / kFieldGroup; z <= hi[2] / kFieldGroup; ++z) {
      for (int x = lo[0] / kFieldGroup; x <= hi[0] / kFieldGroup; ++x) f.findGroupTop(x, z);
    }
  }
  f.ms = msSince(t0);
  return true;
}

std::vector<std::array<int, 3>> modelTilesChanged(const std::vector<ModelBox>& before,
                                                  const std::vector<ModelBox>& after) {
  auto key = [](const ModelBox& m) { return std::tuple(m.min, m.max); };
  // The same at the start and the end (the rows before and after the one
  // that changed, a torch lit) are in both: only the middles sorted.
  size_t head = 0, tail = 0;
  while (head < before.size() && head < after.size() && key(before[head]) == key(after[head])) ++head;
  while (tail < before.size() - head && tail < after.size() - head &&
         key(before[before.size() - 1 - tail]) == key(after[after.size() - 1 - tail])) {
    ++tail;
  }
  auto solids = [&](const std::vector<ModelBox>& list) {
    std::vector<std::tuple<std::array<int, 3>, std::array<int, 3>>> out;
    for (size_t i = head; i < list.size() - tail; ++i) out.push_back(key(list[i]));
    std::sort(out.begin(), out.end());
    return out;
  };
  const auto a = solids(before), b = solids(after);
  std::vector<std::tuple<std::array<int, 3>, std::array<int, 3>>> diff;
  std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(diff));
  std::unordered_set<int64_t> seen;
  std::vector<std::array<int, 3>> out;
  for (const auto& [mn, mx] : diff) {
    ModelBox m;
    m.min = mn, m.max = mx;
    const auto t = cubeTiles(m);
    for (int z = t[4]; z <= t[5]; ++z) {
      for (int y = t[2]; y <= t[3]; ++y) {
        for (int x = t[0]; x <= t[1]; ++x) {
          if (seen.insert(tileKey(x, y, z)).second) out.push_back({x, y, z});
        }
      }
    }
  }
  return out;
}

std::string fieldSummary(const Field& f) {
  const FieldLayout& L = f.layout;
  const double mb =
      static_cast<double>((f.tiles.size() + f.bricks.size() + f.dists.size() + f.glass.size()) * sizeof(uint32_t)) /
      (1024.0 * 1024.0);
  return std::format(
      "field: {} x {} x {} tiles from ({}, {}, {}) ({} voxels a tile, {} x {} bricks of {}), {} used, {} bricks "
      "stored, {} full, {} left by edits, {} in the distance band, {} glass images; {:.2f} MB; last built in {:.1f} ms{}",
      f.region.size[0], f.region.size[1], f.region.size[2], f.region.lo[0], f.region.lo[1], f.region.lo[2], L.voxels,
      L.bricks, L.bricks, L.brick, f.usedTiles(), f.storedBricks(), f.fullBricks(), f.leaked, f.bandBricks(),
      f.glassImages(), mb, f.ms,
      f.bandReused ? std::format(" ({} tiles' band kept from the window it moved from)", f.bandReused) : "");
}

}  // namespace bxbe
