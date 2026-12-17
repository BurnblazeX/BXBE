#include "engine/render/flood.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>

#include "engine/jobs.h"
#include "engine/world/block.h"
#include "engine/world/world.h"

namespace bxbe {

namespace {

using Rgb = std::array<float, 3>;

constexpr std::array<std::array<int, 3>, 6> kWays = {
    {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};

float luminance(const Rgb& c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }

// What cell light sends toward d, of the sky.
float skySent(const FloodLight& l, int d, const FloodSettings& s) {
  float across = 0;
  for (int e = 0; e < 6; ++e) {
    if ((e >> 1) != (d >> 1)) across += l.sky[static_cast<size_t>(e)];
  }
  return s.retention * ((1 - 4 * s.spread) * l.sky[static_cast<size_t>(d)] + s.spread * across);
}

// One light cell along an axis: what it lets through, and its glass.
struct Crossing {
  double pass = 1;
  bool glass = false;
  Vec3 tint{1, 1, 1};
};
Crossing crossingAt(const BoxLightBuild& box, const std::array<int, 3>& c, int axis) {
  Crossing l;
  switch (boxKind(box.region, box.masks, c[0], c[1], c[2])) {
    case 1: l.pass = 0; break;
    case 2:
      l.glass = true;
      l.tint = boxTint(box.region, box.masks, c[0], c[1], c[2]);
      break;
    case 3: l.pass = boxModelPass(box.region, box.masks, c[0], c[1], c[2], {axis == 0 ? 1.0 : 0, axis == 1 ? 1.0 : 0, axis == 2 ? 1.0 : 0}); break;
    default: break;
  }
  return l;
}

constexpr uint64_t kNoBlock = 0;  // air, and what's past the region
uint64_t mix(uint64_t h, uint64_t v) { return (h ^ v) * 0x9E3779B97F4A7C15ull ^ (h >> 29); }

// All of a block's that a flood cell is made from: its light cells and their tints, its parts.
uint64_t blockHash(const BoxLightBuild& box, const World& world, int x, int y, int z) {
  const BoxRegion& r = box.region;
  const size_t b = static_cast<size_t>(r.block(x, y, z)), words = static_cast<size_t>(r.words());
  uint64_t any = 0, h = 0x51ED270B0F1A2C3Dull;
  for (size_t w = 0; w < words; ++w) {
    const uint64_t v = box.masks.solid[b * words + w] | (static_cast<uint64_t>(box.masks.glass[b * words + w]) << 32);
    any |= v;
    h = mix(h, v);
  }
  if (!any) return kNoBlock;
  if (const uint32_t t = box.masks.glassAt.empty() ? 0 : box.masks.glassAt[b]) {
    for (size_t k = 0; k < static_cast<size_t>(r.n * r.n * r.n); ++k) h = mix(h, box.masks.tints[t + k]);
  }
  if (const Block* block = world.block(x + r.lo[0], y + r.lo[1], z + r.lo[2])) {
    for (int p = 0; p < block->count; ++p) {
      const Part& part = block->parts[static_cast<size_t>(p)];
      h = mix(h, static_cast<uint64_t>(part.material) << 32 | static_cast<uint64_t>(part.shape) << 24 |
                     static_cast<uint64_t>(part.state) << 16 | static_cast<uint64_t>(part.facing) << 8 | part.at);
    }
  }
  return h | 1;
}
uint64_t blockOf(const Flood& f, int x, int y, int z) {
  const int i = x - f.blockLo[0], j = y - f.blockLo[1], k = z - f.blockLo[2];
  if (i < 0 || j < 0 || k < 0 || i >= f.blockSize[0] || j >= f.blockSize[1] || k >= f.blockSize[2]) return kNoBlock;
  return f.blocks[static_cast<size_t>((k * f.blockSize[1] + j) * f.blockSize[0] + i)];
}

}  // namespace

FloodSettings floodSettings(int grids) {
  FloodSettings s;
  if (grids > 1) s.spread = 0.11f, s.skyPatch = 2;
  return s;
}

FloodLight floodOpenSky(const FloodSettings& s) {
  FloodLight l;
  for (int i = 0; i < 400; ++i) {
    FloodLight next;
    for (int d = 0; d < 6; ++d) next.sky[static_cast<size_t>(d)] = skySent(l, d, s);
    next.sky[kFloodDown] = std::max(next.sky[kFloodDown], 1.0f);
    l = next;
  }
  return l;
}

Flood buildFlood(const BoxLightBuild& box, const World& world, const std::array<int, 3>& lo, const std::array<int, 3>& dims,
                 const FloodAlbedo& albedo, const FloodSettings& settings, int grids, const Flood* last, bool alone) {
  Flood f;
  f.settings = settings;
  f.lo = lo;
  f.dims = dims;
  f.grids = grids;
  const int n = std::max(box.region.n / kGrid, 1);  // light cells along a Grid cell
  f.per = n * grids;
  f.inset.assign(static_cast<size_t>(dims[0]) * static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[2]), {});
  f.outside = floodOpenSky(settings);
  const size_t count = static_cast<size_t>(dims[0]) * static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[2]);
  f.open.assign(count, Rgb{1, 1, 1});
  f.tint.assign(count, {Rgb{1, 1, 1}, Rgb{1, 1, 1}, Rgb{1, 1, 1}});
  f.albedo.assign(count, Rgb{0, 0, 0});
  f.solid.assign(count, 0);
  f.skyOver.assign(count, 0);
  f.inject.assign(count, Rgb{0, 0, 0});
  f.light.assign(count, {});
  const int per = f.per;
  const auto corner = [&](int x, int y, int z) {
    return std::array<int, 3>{(x * grids + lo[0]) * n, (y * grids + lo[1]) * n, (z * grids + lo[2]) * n};
  };
  // The blocks with anything in them: a cell with none in reach is air, as it starts.
  const BoxRegion& region = box.region;
  const size_t words = static_cast<size_t>(region.words());
  std::vector<uint8_t> filled(static_cast<size_t>(region.blocks()), 0);
  for (size_t b = 0; b < filled.size(); ++b) {
    for (size_t w = 0; w < words; ++w) filled[b] |= (box.masks.solid[b * words + w] | box.masks.glass[b * words + w]) != 0;
  }
  const auto floorDiv = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  const auto anything = [&](const std::array<int, 3>& c) {  // in the cell or a light cell round it
    std::array<int, 3> b0{}, b1{};
    for (size_t a = 0; a < 3; ++a) {
      b0[a] = std::max(floorDiv(c[a] - 1, region.n), 0);
      b1[a] = std::min(floorDiv(c[a] + per, region.n), region.size[a] - 1);
    }
    for (int bz = b0[2]; bz <= b1[2]; ++bz) {
      for (int by = b0[1]; by <= b1[1]; ++by) {
        for (int bx = b0[0]; bx <= b1[0]; ++bx) {
          if (filled[static_cast<size_t>(region.block(bx, by, bz))]) return true;
        }
      }
    }
    return false;
  };

  // What it's made from, and which of it isn't as it was in the last build.
  for (size_t a = 0; a < 3; ++a) {
    f.worldLo[a] = lo[a] + region.lo[a] * kGrid;
    f.blockLo[a] = (a == 1 ? 0 : floorDiv(lo[a] * n - 1, region.n)) + region.lo[a];
    f.blockSize[a] = (a == 1 ? region.size[1] - 1 : floorDiv((lo[a] + dims[a] * grids) * n, region.n)) + region.lo[a] - f.blockLo[a] + 1;
  }
  f.blocks.assign(static_cast<size_t>(f.blockSize[0]) * static_cast<size_t>(f.blockSize[1]) * static_cast<size_t>(f.blockSize[2]), kNoBlock);
  std::array<int, 3> moved{};  // cells, from this grid to the last's
  bool usable = last && last->grids == grids && last->per == per && last->settings.skyPatch == settings.skyPatch;
  for (size_t a = 0; a < 3 && usable; ++a) {
    const int d = f.worldLo[a] - last->worldLo[a];
    usable = d % grids == 0;
    moved[a] = d / grids;
  }
  std::vector<uint8_t> changed(f.blocks.size(), 1);
  std::vector<uint8_t> changedColumn(static_cast<size_t>(f.blockSize[0]) * static_cast<size_t>(f.blockSize[2]), 0);
  for (int bz = 0, i = 0; bz < f.blockSize[2]; ++bz) {
    for (int by = 0; by < f.blockSize[1]; ++by) {
      for (int bx = 0; bx < f.blockSize[0]; ++bx, ++i) {
        const int rx = bx + f.blockLo[0] - region.lo[0], rz = bz + f.blockLo[2] - region.lo[2];
        uint64_t& h = f.blocks[static_cast<size_t>(i)];
        if (rx >= 0 && rz >= 0 && rx < region.size[0] && rz < region.size[2]) h = blockHash(box, world, rx, by, rz);
        if (!usable) continue;
        const bool is = h != blockOf(*last, bx + f.blockLo[0], by + f.blockLo[1], bz + f.blockLo[2]);
        changed[static_cast<size_t>(i)] = is;
        if (is) changedColumn[static_cast<size_t>(bz * f.blockSize[0] + bx)] = 1;
      }
    }
  }
  if (usable) {  // blocks only the last one's region was high or low enough for
    for (int bz = 0; bz < f.blockSize[2]; ++bz) {
      for (int bx = 0; bx < f.blockSize[0]; ++bx) {
        for (int y = last->blockLo[1]; y < last->blockLo[1] + last->blockSize[1]; ++y) {
          if (y >= f.blockLo[1] && y < f.blockLo[1] + f.blockSize[1]) continue;
          if (blockOf(*last, bx + f.blockLo[0], y, bz + f.blockLo[2]) != kNoBlock) usable = false;
        }
      }
    }
  }
  // A cell's blocks, and those a light cell round it, all as they were.
  const auto same = [&](const std::array<int, 3>& c) {
    std::array<int, 3> b0{}, b1{};
    for (size_t a = 0; a < 3; ++a) {
      b0[a] = std::max(floorDiv(c[a] - 1, region.n) + region.lo[a] - f.blockLo[a], 0);
      b1[a] = std::min(floorDiv(c[a] + per, region.n) + region.lo[a] - f.blockLo[a], f.blockSize[a] - 1);
    }
    for (int bz = b0[2]; bz <= b1[2]; ++bz) {
      for (int by = b0[1]; by <= b1[1]; ++by) {
        for (int bx = b0[0]; bx <= b1[0]; ++bx) {
          if (changed[static_cast<size_t>((bz * f.blockSize[1] + by) * f.blockSize[0] + bx)]) return false;
        }
      }
    }
    return true;
  };
  std::atomic<size_t> kept{0};

  const auto slabs = [&](size_t from, size_t to) {
  size_t took = 0;
  for (int z = static_cast<int>(from); z < static_cast<int>(to); ++z) {
    for (int y = 0; y < dims[1]; ++y) {
      for (int x = 0; x < dims[0]; ++x) {
        const size_t i = f.at(x, y, z);
        const std::array<int, 3> c = corner(x, y, z);
        if (usable && last->inside(x + moved[0], y + moved[1], z + moved[2]) && same(c)) {
          const size_t j = last->at(x + moved[0], y + moved[1], z + moved[2]);
          f.open[i] = last->open[j], f.tint[i] = last->tint[j], f.albedo[i] = last->albedo[j];
          f.solid[i] = last->solid[j], f.inset[i] = last->inset[j];
          ++took;
          continue;
        }
        if (!anything(c)) continue;
        // Its air, and the colour of what's solid in it: a block's parts in this Grid cell, else a model's grey.
        int solids = 0, models = 0;
        for (int k = 0; k < per * per * per; ++k) {
          const int kind = boxKind(box.region, box.masks, c[0] + k % per, c[1] + (k / per) % per, c[2] + k / (per * per));
          solids += kind == 1;
          models += kind == 3;
        }
        f.solid[i] = solids == per * per * per;
        if (solids || models) {
          Vec3 sum;
          int parts = 0;
          for (int k = 0; k < grids * grids * grids && solids; ++k) {
            const std::array<int, 3> g{x * grids + lo[0] + k % grids, y * grids + lo[1] + (k / grids) % grids,
                                       z * grids + lo[2] + k / (grids * grids)};
            const std::array<int, 3> b{floorDiv(g[0], kGrid), floorDiv(g[1], kGrid), floorDiv(g[2], kGrid)};
            const Block* block = world.block(b[0] + box.region.lo[0], b[1] + box.region.lo[1], b[2] + box.region.lo[2]);
            if (!block) continue;
            const size_t bit = static_cast<size_t>(cellAt(g[0] - b[0] * kGrid, g[1] - b[1] * kGrid, g[2] - b[2] * kGrid));
            for (int p = 0; p < block->count; ++p) {
              const Part& part = block->parts[static_cast<size_t>(p)];
              if (!partTakenCells(part).test(bit)) continue;
              sum += albedo(part.material);
              ++parts;
            }
          }
          const Vec3 mean = parts ? sum * (1.0 / parts) : Vec3{0.5, 0.5, 0.5};
          f.albedo[i] = {static_cast<float>(mean.x), static_cast<float>(mean.y), static_cast<float>(mean.z)};
        }
        // Its faces toward +x, +y and +z: each column of light cells across one, the last on this side and the first past it.
        for (int a = 0; a < 3; ++a) {
          const int u = (a + 1) % 3, v = (a + 2) % 3;
          double open = 0;
          Vec3 through;
          for (int k = 0; k < per * per; ++k) {
            std::array<int, 3> here = c;
            here[static_cast<size_t>(u)] += k % per;
            here[static_cast<size_t>(v)] += k / per;
            here[static_cast<size_t>(a)] += per - 1;
            std::array<int, 3> there = here;
            ++there[static_cast<size_t>(a)];
            const Crossing p = crossingAt(box, here, a), q = crossingAt(box, there, a);
            const double pass = p.pass * q.pass;
            Vec3 t{1, 1, 1};
            if (p.glass != q.glass) {  // into a pane or out of it: half its tint
              const Vec3 g = p.glass ? p.tint : q.tint;
              t = {std::sqrt(g.x), std::sqrt(g.y), std::sqrt(g.z)};
            }
            open += pass;
            through += t * pass;
          }
          f.open[i][static_cast<size_t>(a)] = static_cast<float>(open / (per * per));
          if (open > 0) {
            f.tint[i][static_cast<size_t>(a)] = {static_cast<float>(through.x / open), static_cast<float>(through.y / open),
                                                 static_cast<float>(through.z / open)};
          }
        }
        // The surfaces light going each way meets, how far in from the face: the least of its columns'.
        for (int d = 0; d < 6 && solids; ++d) {
          const size_t a = static_cast<size_t>(d >> 1), u = (a + 1) % 3, v = (a + 2) % 3;
          const int sign = d & 1 ? -1 : 1;
          int least = per;
          for (int k = 0; k < per * per; ++k) {
            std::array<int, 3> s = c;
            s[u] += k % per, s[v] += k / per;
            if (sign > 0) s[a] += per - 1;
            int in = 0;
            while (in < per && boxKind(box.region, box.masks, s[0], s[1], s[2]) == 1) s[a] -= sign, ++in;
            least = std::min(least, in);
          }
          f.inset[i][static_cast<size_t>(d)] = static_cast<uint8_t>(least < per ? least : 0);
        }
      }
    }
  }
  kept += took;
  };
  if (alone) {
    slabs(0, static_cast<size_t>(dims[2]));
  } else {
    jobs::parallelFor(static_cast<size_t>(dims[2]), 1, slabs);
  }
  f.kept = kept;

  // The sky over each cell, down each column of light cells from the region's
  // top: what's blocked once stays so, each pane entered takes its tint's share.
  std::vector<float> over(static_cast<size_t>(per * per));
  std::vector<uint8_t> inGlass(over.size(), 0);
  const int topY = std::max(box.region.dims[1], corner(0, dims[1], 0)[1]) - 1;  // over the region: open
  for (int z = 0; z < dims[2]; ++z) {
    for (int x = 0; x < dims[0]; ++x) {
      const std::array<int, 3> c = corner(x, 0, z);
      // The blocks over it: at most two each way for cells no wider than one.
      const int bx0 = floorDiv(c[0], region.n), bx1 = floorDiv(c[0] + per - 1, region.n);
      const int bz0 = floorDiv(c[2], region.n), bz1 = floorDiv(c[2] + per - 1, region.n);
      if (usable && moved[1] == 0 && last->inside(x + moved[0], 0, z + moved[2])) {
        bool as = true;
        for (int bz = bz0; bz <= bz1; ++bz) {
          for (int bx = bx0; bx <= bx1; ++bx) {
            as = as && !changedColumn[static_cast<size_t>((bz + region.lo[2] - f.blockLo[2]) * f.blockSize[0] + bx + region.lo[0] - f.blockLo[0])];
          }
        }
        if (as) {
          for (int y = 0; y < dims[1]; ++y) f.skyOver[f.at(x, y, z)] = last->skyRaw[last->at(x + moved[0], y, z + moved[2])];
          continue;
        }
      }
      std::fill(over.begin(), over.end(), 1.0f);
      std::fill(inGlass.begin(), inGlass.end(), uint8_t{0});
      int atBlock = INT_MIN;
      bool empty = false;
      for (int ly = topY; ly >= c[1]; --ly) {
        const int fy = (ly - c[1]) / per;
        if (const int by = floorDiv(ly, region.n); by != atBlock) {
          atBlock = by;
          empty = true;
          for (int bz = std::max(bz0, 0); bz <= std::min(bz1, region.size[2] - 1); ++bz) {
            for (int bx = std::max(bx0, 0); bx <= std::min(bx1, region.size[0] - 1); ++bx) {
              if (by >= 0 && by < region.size[1]) empty = empty && !filled[static_cast<size_t>(region.block(bx, by, bz))];
            }
          }
          if (empty) std::fill(inGlass.begin(), inGlass.end(), uint8_t{0});
        }
        if (empty) {  // air: as it was above
          if (fy >= dims[1]) continue;
          float sum = 0;
          for (const float v : over) sum += v;
          f.skyOver[f.at(x, fy, z)] += sum / static_cast<float>(per * per * per);
          continue;
        }
        for (int k = 0; k < per * per; ++k) {
          const size_t s = static_cast<size_t>(k);
          const Crossing l = crossingAt(box, {c[0] + k % per, ly, c[2] + k / per}, 1);
          if (l.glass && !inGlass[s]) {
            over[s] *= luminance({static_cast<float>(l.tint.x), static_cast<float>(l.tint.y), static_cast<float>(l.tint.z)});
          }
          inGlass[s] = l.glass;
          over[s] *= static_cast<float>(l.pass);
          if (fy < dims[1]) f.skyOver[f.at(x, fy, z)] += over[s] / static_cast<float>(per * per * per);
        }
      }
    }
  }
  // What a cell gets straight down is the share of a patch of sky round it
  // that's open past half of it: all of it in the open, half of it at the
  // foot of a wall, none under a hole smaller than the patch (which is lit by
  // what comes through it, spreading): VFFGI's whole sky under any hole, however
  // small, lit a floor eighteen times too bright.
  f.skyRaw = f.skyOver;
  const int reach = settings.skyPatch;
  std::vector<float> row;
  for (const int axis : {0, 2}) {
    const int along = dims[static_cast<size_t>(axis)], other = dims[static_cast<size_t>(2 - axis)];
    row.resize(static_cast<size_t>(along));
    for (int y = 0; y < dims[1]; ++y) {
      for (int o = 0; o < other; ++o) {
        const auto index = [&](int i) { return axis == 0 ? f.at(i, y, o) : f.at(o, y, i); };
        for (int i = 0; i < along; ++i) {
          float sum = 0;
          for (int k = -reach; k <= reach; ++k) sum += f.skyOver[index(std::clamp(i + k, 0, along - 1))];
          row[static_cast<size_t>(i)] = sum / static_cast<float>(2 * reach + 1);
        }
        for (int i = 0; i < along; ++i) f.skyOver[index(i)] = row[static_cast<size_t>(i)];
      }
    }
  }
  for (float& v : f.skyOver) v = std::clamp(2 * v - 1, 0.0f, 1.0f);
  return f;
}

void injectSun(Flood& f, const BoxLightBuild& box, const Vec3& sunDir, const Vec3& sunLight) {
  const int per = f.per, grid = per / f.grids;
  const double toSun[3] = {sunDir.x, sunDir.y, sunDir.z};
  for (int z = 0; z < f.dims[2]; ++z) {
    for (int y = 0; y < f.dims[1]; ++y) {
      for (int x = 0; x < f.dims[0]; ++x) {
        const size_t i = f.at(x, y, z);
        f.inject[i] = {0, 0, 0};
        if (f.solid[i] || sunDir.y <= 0) continue;
        const std::array<int, 3> cell{x, y, z};
        Vec3 sum;
        for (int d = 0; d < 6; ++d) {
          // The surface d of the cell, facing back into it.
          const size_t a = static_cast<size_t>(d >> 1);
          const int sign = d & 1 ? -1 : 1;
          const double cosine = -sign * toSun[a];
          if (cosine <= 0) continue;
          std::array<int, 3> n = cell;
          n[a] += sign;
          const bool in = f.inside(n[0], n[1], n[2]);
          if (!in && sign < 0) continue;  // the face's share is the neighbour's, not here
          const float blocked = 1 - f.open[sign > 0 ? i : f.at(n[0], n[1], n[2])][a];
          if (blocked <= 0) continue;
          // The sun at the light cells in front of it.
          Vec3 sun;
          int air = 0;
          const size_t u = (a + 1) % 3, v = (a + 2) % 3;
          for (int k = 0; k < per * per; ++k) {
            std::array<int, 3> c{x * per + f.lo[0] * grid, y * per + f.lo[1] * grid, z * per + f.lo[2] * grid};
            c[u] += k % per;
            c[v] += k / per;
            if (sign > 0) c[a] += per - 1;
            // From the face in to the air: a floor half way up a cell is met there.
            int in = 0;
            while (in < per && boxKind(box.region, box.masks, c[0], c[1], c[2]) == 1) c[a] -= sign, ++in;
            if (in == per) continue;
            sun += boxSun(box.region, box.masks, box.cells.top, c, sunDir);
            ++air;
          }
          if (!air) continue;
          const bool theirs = in && !f.inset[i][static_cast<size_t>(d)] && luminance(f.albedo[f.at(n[0], n[1], n[2])]) > 0;
          const Rgb& colour = f.albedo[theirs ? f.at(n[0], n[1], n[2]) : i];
          const double share = cosine * blocked / air;
          sum += Vec3{sun.x * colour[0], sun.y * colour[1], sun.z * colour[2]} * share;
        }
        f.inject[i] = {static_cast<float>(sum.x * sunLight.x), static_cast<float>(sum.y * sunLight.y),
                       static_cast<float>(sum.z * sunLight.z)};
      }
    }
  }
}

std::vector<uint32_t> packFlood(const Flood& f) {
  const auto byte = [](float v) { return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255)); };
  const auto rgb = [&](const Rgb& c) { return byte(c[0]) | (byte(c[1]) << 8) | (byte(c[2]) << 16); };
  const size_t count = f.solid.size();
  std::vector<uint32_t> out(count * kFloodWords);
  for (int z = 0; z < f.dims[2]; ++z) {
    for (int y = 0; y < f.dims[1]; ++y) {
      for (int x = 0; x < f.dims[0]; ++x) {
        const size_t i = f.at(x, y, z);
        uint32_t* w = &out[i * kFloodWords];
        w[0] = rgb(f.open[i]) | (byte(f.skyOver[i]) << 24);
        w[1] = rgb(f.albedo[i]) | (static_cast<uint32_t>(f.solid[i] != 0) << 24);
        bool alone = true;
        for (size_t a = 0; a < 3; ++a) {
          if (f.open[i][a] < 0.5f) w[1] |= 1u << (25 + 2 * a);
          std::array<int, 3> n{x, y, z};
          --n[a];
          if (f.inside(n[0], n[1], n[2]) && f.open[f.at(n[0], n[1], n[2])][a] < 0.5f) w[1] |= 1u << (26 + 2 * a);
          w[2 + a] = rgb(f.tint[i][a]);
          // Open toward +a and from the cell behind, with no glass either way.
          const auto clear = [&](size_t j) {
            return (rgb(f.open[j]) >> (8 * a) & 255) == 255 && rgb(f.tint[j][a]) == 0xFFFFFF;
          };
          alone = alone && n[a] >= 0 && n[a] + 2 < f.dims[a] && clear(i) && clear(f.at(n[0], n[1], n[2]));
        }
        if (alone && !f.solid[i]) w[1] |= 1u << 31;
        for (uint32_t d = 0; d < 6; ++d) {
          const uint32_t in = std::min<uint32_t>(f.inset[i][d], 3);
          w[d < 4 ? 2 : 3] |= in << (24 + 2 * (d & 3));
        }
        const float bright = luminance(f.albedo[i]);
        w[4] |= byte(bright > 0 ? std::pow(bright, f.settings.reflect) : 0) << 24;
      }
    }
  }
  return out;
}

float Flood::half(int colour) {
  const FloodSettings& s = settings;
  const float across = (1 - s.backScatter) / 4;
  float most = 0;
  for (int z = 0; z < dims[2]; ++z) {
    for (int y = 0; y < dims[1]; ++y) {
      for (int x = (y + z + colour) & 1; x < dims[0]; x += 2) {
        const size_t i = at(x, y, z);
        if (solid[i]) continue;
        const FloodLight was = light[i];
        FloodLight now;
        for (int d = 0; d < 6; ++d) {  // the neighbour toward d: it sends along d ^ 1
          const size_t a = static_cast<size_t>(d >> 1);
          const auto& w = kWays[static_cast<size_t>(d)];
          const int nx = x + w[0], ny = y + w[1], nz = z + w[2];
          const bool in = inside(nx, ny, nz);
          const size_t n = in ? at(nx, ny, nz) : 0;
          // The face between is kept by the cell on its low side; past the low sides it's open.
          const bool mine = (d & 1) == 0;
          const float through = mine ? open[i][a] : in ? open[n][a] : 1.0f;
          const Rgb glass = mine ? tint[i][a] : in ? tint[n][a] : Rgb{1, 1, 1};
          const FloodLight& from = in ? light[n] : outside;
          const float skyThere = in ? 1.0f : skyOver[i];  // none past the sides under the ground
          if (through > 0) {
            now.sky[static_cast<size_t>(d ^ 1)] += through * luminance(glass) * skyThere * skySent(from, d ^ 1, s);
            for (size_t k = 0; k < 3; ++k) now.bounce[k] += through * glass[k] * s.bounceKeep * from.bounce[k] / 6;
          }
          if (through < 1) {  // its own, back off what's there
            const Rgb& theirs = in ? albedo[n] : albedo[i];
            const Rgb& surface = luminance(theirs) > 0 ? theirs : albedo[i];
            const float back = (1 - through) * std::pow(luminance(surface), s.reflect) * skySent(was, d, s);
            for (int e = 0; e < 6; ++e) {
              if (e == (d ^ 1)) now.sky[static_cast<size_t>(e)] += back * s.backScatter;
              else if (e != d) now.sky[static_cast<size_t>(e)] += back * across;
            }
            for (size_t k = 0; k < 3; ++k) now.bounce[k] += (1 - through) * surface[k] * s.bounceKeep * was.bounce[k] / 6;
          }
        }
        for (size_t k = 0; k < 3; ++k) now.bounce[k] += inject[i][k];
        now.sky[kFloodDown] = std::max(now.sky[kFloodDown], skyOver[i]);
        for (size_t d = 0; d < 6; ++d) most = std::max(most, std::abs(now.sky[d] - was.sky[d]));
        for (size_t k = 0; k < 3; ++k) most = std::max(most, std::abs(now.bounce[k] - was.bounce[k]));
        light[i] = now;
      }
    }
  }
  return most;
}

float Flood::step() {
  const float red = half(0);
  return std::max(red, half(1));
}

int Flood::settle(float still, int most) {
  for (int i = 1; i <= most; ++i) {
    if (step() <= still) return i;
  }
  return most;
}

}  // namespace bxbe
