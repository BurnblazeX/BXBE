// --- The field's distance band (field.h): which bricks, their slots, the distances ---
#include <algorithm>
#include <bit>
#include <cmath>
#include <thread>
#include <vector>

#include "engine/render/field.h"

namespace bxbe {
namespace {

bool bitAt(const uint32_t* words, int i) { return (words[i >> 5] >> (i & 31)) & 1u; }

// 1D squared distance transform (Felzenszwalb & Huttenlocher): out[q] =
// min over p of (q - p)^2 + f[p]. v, z: scratch of n and n + 1.
void distance1d(const float* f, float* out, int n, int* v, float* z) {
  constexpr float kInf = 1e20f;
  int k = 0;
  v[0] = 0;
  z[0] = -kInf;
  z[1] = kInf;
  for (int q = 1; q < n; ++q) {
    float s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0f * (q - v[k]));
    while (s <= z[k]) {
      --k;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0f * (q - v[k]));
    }
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = kInf;
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < q) ++k;
    const float d = static_cast<float>(q - v[k]);
    out[q] = d * d + f[v[k]];
  }
}

}  // namespace

int Field::distance(int x, int y, int z) const {
  const auto D = dims();
  if (x < 0 || y < 0 || z < 0 || x >= D[0] || y >= D[1] || z >= D[2]) return kFieldBand;
  const int F = layout.voxels, b = layout.brick, n = layout.bricks;
  const uint32_t* e = &tiles[static_cast<size_t>(region.block(x / F, y / F, z / F)) * layout.stride()];
  const int ix = x % F, iy = y % F, iz = z % F;
  const int bi = ix / b + n * (iy / b + n * (iz / b));
  if (bitAt(e + 1 + layout.words, bi)) return 0;
  const uint32_t* mask = e + layout.distMaskAt();
  if (!bitAt(mask, bi)) return solid(x, y, z) ? 0 : kFieldBand;
  uint32_t index = e[layout.distFirstAt()];
  for (int w = 0; w < bi >> 5; ++w) index += std::popcount(mask[w]);
  index += std::popcount(mask[bi >> 5] & ((1u << (bi & 31)) - 1));
  const int vb = ix % b + b * (iy % b + b * (iz % b));
  return static_cast<int>((dists[static_cast<size_t>(index) * kDistWords + static_cast<size_t>(vb >> 3)] >> ((vb & 7) * 4)) & 15u);
}

void Field::buildBand(const std::array<int, 3>& lo, const std::array<int, 3>& hi, const Field* reuse) {
  if (!band) return;
  const FieldLayout& L = layout;
  const int F = L.voxels, b = L.brick, n = L.bricks, W = L.words, S = L.stride();
  const int r = (kFieldBand + b - 1) / b;  // bricks the band reaches
  // 1. Which bricks are near something solid: the solid ones (stored or
  // full) over the tiles and r bricks round, grown by r (a cube), not full.
  std::array<int, 3> b0{}, bn{};
  for (int a = 0; a < 3; ++a) {
    b0[a] = std::max(lo[a] * n - r, 0);
    bn[a] = std::min((hi[a] + 1) * n + r, region.size[a] * n) - b0[a];
  }
  auto at = [&](int x, int y, int z) { return static_cast<size_t>((z * bn[1] + y) * bn[0] + x); };
  std::vector<uint8_t> near(static_cast<size_t>(bn[0]) * bn[1] * bn[2]), grown(near.size());
  for (int z = 0; z < bn[2]; ++z) {
    for (int y = 0; y < bn[1]; ++y) {
      for (int x = 0; x < bn[0]; ++x) {
        const int g[3] = {b0[0] + x, b0[1] + y, b0[2] + z};
        const uint32_t* e = &tiles[static_cast<size_t>(region.block(g[0] / n, g[1] / n, g[2] / n)) * S];
        const int bi = g[0] % n + n * (g[1] % n + n * (g[2] % n));
        near[at(x, y, z)] = bitAt(e + 1, bi) || bitAt(e + 1 + W, bi);
      }
    }
  }
  for (int a = 0; a < 3; ++a) {
    for (int z = 0; z < bn[2]; ++z) {
      for (int y = 0; y < bn[1]; ++y) {
        for (int x = 0; x < bn[0]; ++x) {
          const int p[3] = {x, y, z};
          uint8_t m = 0;
          for (int d = -r; d <= r && !m; ++d) {
            int q[3] = {x, y, z};
            q[a] = p[a] + d;
            if (q[a] >= 0 && q[a] < bn[a]) m = near[at(q[0], q[1], q[2])];
          }
          grown[at(x, y, z)] = m;
        }
      }
    }
    near.swap(grown);
  }
  // The old field's entry for a tile, if its band can be taken as it was:
  // a tile in from the old region's sides in x and z (the band's halo, under
  // a tile, then saw the same blocks), the same levels.
  const bool reusing = reuse && reuse->layout.voxels == F && reuse->region.lo[1] == region.lo[1] &&
                       reuse->region.size[1] == region.size[1];
  bandReused = 0;
  const auto oldEntry = [&](int tx, int ty, int tz) -> const uint32_t* {
    if (!reusing) return nullptr;
    const int ox = region.lo[0] + tx - reuse->region.lo[0], oz = region.lo[2] + tz - reuse->region.lo[2];
    if (ox < 1 || oz < 1 || ox > reuse->region.size[0] - 2 || oz > reuse->region.size[2] - 2) return nullptr;
    return &reuse->tiles[static_cast<size_t>(reuse->region.block(ox, ty, oz)) * S];
  };
  // 2. Each tile's band mask and its slot in the pool (where it was if it still fits).
  std::vector<std::array<int, 3>> work;
  for (int tz = lo[2]; tz <= hi[2]; ++tz) {
    for (int ty = lo[1]; ty <= hi[1]; ++ty) {
      for (int tx = lo[0]; tx <= hi[0]; ++tx) {
        uint32_t* e = &tiles[static_cast<size_t>(region.block(tx, ty, tz)) * S];
        uint32_t* mask = e + L.distMaskAt();
        uint32_t oldCount = 0;
        for (int w = 0; w < W; ++w) oldCount += std::popcount(mask[w]), mask[w] = 0;
        if (const uint32_t* o = oldEntry(tx, ty, tz)) {
          // Taken whole: the mask, and its bricks' distances copied into new slots.
          uint32_t count = 0;
          for (int w = 0; w < W; ++w) mask[w] = o[L.distMaskAt() + w], count += std::popcount(mask[w]);
          uint32_t& first = e[L.distFirstAt()];
          distLeaked += oldCount;
          if (count == 0) {
            first = kNoBricks;
            continue;
          }
          first = static_cast<uint32_t>(dists.size() / kDistWords);
          const size_t from = static_cast<size_t>(o[L.distFirstAt()]) * kDistWords;
          dists.insert(dists.end(), reuse->dists.begin() + static_cast<ptrdiff_t>(from),
                       reuse->dists.begin() + static_cast<ptrdiff_t>(from + size_t{count} * kDistWords));
          ++bandReused;
          continue;
        }
        uint32_t count = 0;
        for (int bi = 0; bi < L.tileBricks(); ++bi) {
          const int g[3] = {tx * n + bi % n, ty * n + (bi / n) % n, tz * n + bi / (n * n)};
          // Not full, near something; not the region's floor (the air under the
          // lowest blocks, which no ray toward the sun crosses).
          if (ty == 0 || bitAt(e + 1 + W, bi) || !near[at(g[0] - b0[0], g[1] - b0[1], g[2] - b0[2])]) continue;
          mask[bi >> 5] |= 1u << (bi & 31);
          ++count;
        }
        uint32_t& first = e[L.distFirstAt()];
        if (count == 0) {
          distLeaked += oldCount;
          first = kNoBricks;
          continue;
        }
        if (oldCount >= count && first != kNoBricks) {
          distLeaked += oldCount - count;
        } else {
          distLeaked += oldCount;
          first = static_cast<uint32_t>(dists.size() / kDistWords);
          dists.resize(dists.size() + static_cast<size_t>(count) * kDistWords);
        }
        work.push_back({tx, ty, tz});
      }
    }
  }
  // 3. The distances, a tile at a time with a halo of the band, across threads.
  const int H = kFieldBand, N = F + 2 * H;
  const auto D = dims();
  auto job = [&](size_t from, size_t to) {
    std::vector<float> occ(static_cast<size_t>(N) * N * N), g1(occ.size()), line(N), out(N), zs(N + 1);
    std::vector<int> vs(N);
    std::vector<uint8_t> rowSolid(static_cast<size_t>(N) * N);
    constexpr float kFar = 1e6f;
    for (size_t j = from; j < to; ++j) {
      const auto [tx, ty, tz] = work[j];
      const int x0 = tx * F - H, y0 = ty * F - H, z0 = tz * F - H;
      // The halo's voxels: 0 solid, far not (off the region is air).
      for (int z = 0; z < N; ++z) {
        for (int y = 0; y < N; ++y) {
          float* row = &occ[static_cast<size_t>((z * N + y) * N)];
          const int gy = y0 + y, gz = z0 + z;
          rowSolid[static_cast<size_t>(z * N + y)] = 0;
          if (gy < 0 || gz < 0 || gy >= D[1] || gz >= D[2]) {
            std::fill(row, row + N, kFar);
            continue;
          }
          for (int x = 0; x < N;) {
            const int gx = x0 + x;
            if (gx < 0 || gx >= D[0]) {
              row[x++] = kFar;
              continue;
            }
            // A brick's run along x at once.
            const int t[3] = {gx / F, gy / F, gz / F};
            const uint32_t* e = &tiles[static_cast<size_t>(region.block(t[0], t[1], t[2])) * S];
            const int in[3] = {gx % F, gy % F, gz % F};
            const int bi = in[0] / b + n * (in[1] / b + n * (in[2] / b));
            const int run = std::min(b - in[0] % b, N - x);
            if (bitAt(e + 1 + W, bi)) {
              std::fill(row + x, row + x + run, 0.0f);
              rowSolid[static_cast<size_t>(z * N + y)] = 1;
            } else if (!bitAt(e + 1, bi)) {
              std::fill(row + x, row + x + run, kFar);
            } else {
              uint32_t index = e[0];
              for (int w = 0; w < bi >> 5; ++w) index += std::popcount(e[1 + w]);
              index += std::popcount(e[1 + (bi >> 5)] & ((1u << (bi & 31)) - 1));
              const uint32_t* brick = &bricks[static_cast<size_t>(index) * kBrickWords];
              const int base = b * (in[1] % b + b * (in[2] % b));
              for (int k = 0; k < run; ++k) row[x + k] = bitAt(brick, in[0] % b + k + base) ? 0.0f : kFar;
              rowSolid[static_cast<size_t>(z * N + y)] = 1;
            }
            x += run;
          }
        }
      }
      // Along x (every row), then y, then z (only what the tile needs next).
      for (int z = 0; z < N; ++z) {
        for (int y = 0; y < N; ++y) {
          const size_t o = static_cast<size_t>((z * N + y) * N);
          if (!rowSolid[static_cast<size_t>(z * N + y)]) {
            std::fill(&g1[o], &g1[o] + N, kFar);  // nothing in the row: far all along it
            continue;
          }
          distance1d(&occ[o], &g1[o], N, vs.data(), zs.data());
        }
      }
      for (int z = 0; z < N; ++z) {
        for (int x = H; x < H + F; ++x) {
          for (int y = 0; y < N; ++y) line[y] = g1[static_cast<size_t>((z * N + y) * N + x)];
          distance1d(line.data(), out.data(), N, vs.data(), zs.data());
          for (int y = 0; y < N; ++y) g1[static_cast<size_t>((z * N + y) * N + x)] = out[y];
        }
      }
      const uint32_t* e = &tiles[static_cast<size_t>(region.block(tx, ty, tz)) * S];
      const uint32_t* mask = e + L.distMaskAt();
      uint32_t slot = e[L.distFirstAt()];
      std::vector<float> column(static_cast<size_t>(F) * F * F);
      for (int y = H; y < H + F; ++y) {
        for (int x = H; x < H + F; ++x) {
          for (int z = 0; z < N; ++z) line[z] = g1[static_cast<size_t>((z * N + y) * N + x)];
          distance1d(line.data(), out.data(), N, vs.data(), zs.data());
          for (int z = H; z < H + F; ++z) column[static_cast<size_t>(((z - H) * F + (y - H)) * F + (x - H))] = out[z];
        }
      }
      for (int bi = 0; bi < L.tileBricks(); ++bi) {
        if (!bitAt(mask, bi)) continue;
        uint32_t* words = &dists[static_cast<size_t>(slot++) * kDistWords];
        std::fill(words, words + kDistWords, 0u);
        const int bx = (bi % n) * b, by = ((bi / n) % n) * b, bz = (bi / (n * n)) * b;
        for (int z = 0; z < b; ++z) {
          for (int y = 0; y < b; ++y) {
            for (int x = 0; x < b; ++x) {
              const float d2 = column[static_cast<size_t>(((bz + z) * F + by + y) * F + bx + x)];
              const int q = std::min(kFieldBand, static_cast<int>(std::lround(std::sqrt(d2))));
              const int vb = x + b * (y + b * z);
              words[vb >> 3] |= static_cast<uint32_t>(q) << ((vb & 7) * 4);
            }
          }
        }
      }
    }
  };
  const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 16);
  if (work.size() < 8 || threads == 1) {
    job(0, work.size());
  } else {
    std::vector<std::thread> pool;
    const size_t per = (work.size() + threads - 1) / threads;
    for (size_t i = 0; i < work.size(); i += per) pool.emplace_back(job, i, std::min(work.size(), i + per));
    for (auto& t : pool) t.join();
  }
}

}  // namespace bxbe
