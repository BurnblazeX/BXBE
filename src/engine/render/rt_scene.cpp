#include "engine/render/rt_scene.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <memory>

#include "engine/jobs.h"
#include "engine/world/block.h"

namespace bxbe {
namespace {

bool bitOf(const uint32_t* words, int i) { return (words[i >> 5] >> (i & 31)) & 1u; }

uint64_t lowBits(int n) { return n >= 64 ? ~0ull : (1ull << n) - 1; }

// What a tile holds, from its entry alone: nothing (off the region too), all solid, or some of it.
enum class TileFill { Air, Solid, Some };
TileFill tileFill(const Field& f, int tx, int ty, int tz) {
  if (tx < 0 || ty < 0 || tz < 0 || tx >= f.region.size[0] || ty >= f.region.size[1] || tz >= f.region.size[2]) return TileFill::Air;
  const int n = f.layout.bricks, W = f.layout.words;
  const uint32_t* entry = &f.tiles[static_cast<size_t>(f.region.block(tx, ty, tz)) * f.layout.stride()];
  bool any = false;
  for (int w = 0; w < 2 * W; ++w) any = any || entry[1 + w];
  if (!any) return TileFill::Air;
  int full = 0;
  for (int w = 0; w < W; ++w) full += std::popcount(entry[1 + W + w]);
  return full == n * n * n ? TileFill::Solid : TileFill::Some;
}

// Such a tile's voxels as rows: rows[y F + z], bit x.
void tileRows(const Field& f, int tx, int ty, int tz, uint64_t* rows) {
  const int F = f.layout.voxels, b = f.layout.brick, n = f.layout.bricks, W = f.layout.words;
  std::fill(rows, rows + F * F, 0ull);
  const uint32_t* entry = &f.tiles[static_cast<size_t>(f.region.block(tx, ty, tz)) * f.layout.stride()];
  const uint64_t run = lowBits(b);
  uint32_t index = entry[0];  // the next stored brick
  for (int bi = 0; bi < n * n * n; ++bi) {
    const int bx = bi % n, by = bi / n % n, bz = bi / (n * n);
    const bool full = bitOf(entry + 1 + W, bi), stored = bitOf(entry + 1, bi);
    if (!full && !stored) continue;
    const uint32_t* brick = stored ? &f.bricks[static_cast<size_t>(index++) * kBrickWords] : nullptr;
    for (int iz = 0; iz < b; ++iz) {
      for (int iy = 0; iy < b; ++iy) {
        uint64_t bits = 0;
        if (full) {
          bits = run;
        } else {
          for (int ix = 0; ix < b; ++ix) bits |= static_cast<uint64_t>(bitOf(brick, ix + b * (iy + b * iz))) << ix;
        }
        rows[(by * b + iy) * F + bz * b + iz] |= bits << (bx * b);
      }
    }
  }
}

// The rows of the tiles round a group (a tile of halo), worked out as they're asked for; a tile of
// air or all solid shares one set. Memory comes in slabs, and the faces' scratch is here too, so a
// tile allocates nothing: every worker doing so at once held the heap's lock, and the main thread
// waited on it (a moved window, Debug: 15 s of it at a few frames a second).
class RowCache {
 public:
  RowCache(const Field& f, int x0, int z0, int x1, int z1)
      : f_(f), F_(f.layout.voxels), x0_(x0 - 1), z0_(z0 - 1), nx_(x1 - x0 + 2), nz_(z1 - z0 + 2), ny_(f.region.size[1] + 2) {
    rows_.assign(static_cast<size_t>(nx_) * ny_ * nz_, nullptr);
    air_.assign(static_cast<size_t>(F_) * F_, 0ull);
    solid_.assign(static_cast<size_t>(F_) * F_, lowBits(F_));
    face.resize(static_cast<size_t>(F_) * F_);
    mask.resize(static_cast<size_t>(F_));
  }
  const uint64_t* air() const { return air_.data(); }
  const uint64_t* solid() const { return solid_.data(); }
  std::vector<uint64_t> face, mask;  // tileFaces' scratch
  const uint64_t* at(int tx, int ty, int tz) {
    const uint64_t*& r = rows_[static_cast<size_t>(((tz - z0_) * ny_ + (ty + 1)) * nx_ + (tx - x0_))];
    if (!r) {
      const TileFill fill = tileFill(f_, tx, ty, tz);
      if (fill == TileFill::Some) {
        const size_t size = static_cast<size_t>(F_) * F_;
        if (used_ == kSlab) {
          slabs_.push_back(std::make_unique<uint64_t[]>(size * kSlab));
          used_ = 0;
        }
        uint64_t* rows = slabs_.back().get() + size * used_++;
        tileRows(f_, tx, ty, tz, rows);
        r = rows;
      } else {
        r = fill == TileFill::Air ? air() : solid();
      }
    }
    return r;
  }

 private:
  const Field& f_;
  int F_, x0_, z0_, nx_, nz_, ny_;
  static constexpr size_t kSlab = 64;  // tiles
  std::vector<const uint64_t*> rows_;
  std::vector<uint64_t> air_, solid_;
  std::vector<std::unique_ptr<uint64_t[]>> slabs_;
  size_t used_ = kSlab;
};

// Merges a plane's faces (mask[v], bit u; F x F) into rectangles, emptying it.
template <typename Emit>
void mergePlane(uint64_t* mask, int F, Emit emit) {
  for (int v = 0; v < F; ++v) {
    while (mask[v]) {
      const int u0 = std::countr_zero(mask[v]);
      const int run = std::countr_one(mask[v] >> u0);
      const uint64_t span = lowBits(run) << u0;
      int v1 = v + 1;
      while (v1 < F && (mask[v1] & span) == span) mask[v1++] &= ~span;
      mask[v] &= ~span;
      emit(u0, v, u0 + run, v1);
    }
  }
}

// Tile (tx, ty, tz)'s solid faces, merged per plane.
void tileFaces(const Field& f, RowCache& cache, int tx, int ty, int tz, std::vector<RtRect>& out) {
  const int F = f.layout.voxels;
  const uint64_t* r = cache.at(tx, ty, tz);
  if (r == cache.air()) return;
  const uint64_t* xLo = cache.at(tx - 1, ty, tz);
  const uint64_t* xHi = cache.at(tx + 1, ty, tz);
  const uint64_t* yLo = cache.at(tx, ty - 1, tz);
  const uint64_t* yHi = cache.at(tx, ty + 1, tz);
  const uint64_t* zLo = cache.at(tx, ty, tz - 1);
  const uint64_t* zHi = cache.at(tx, ty, tz + 1);
  const uint64_t* in = cache.solid();
  if (r == in && xLo == in && xHi == in && yLo == in && yHi == in && zLo == in && zHi == in) return;  // buried
  const uint64_t all = lowBits(F);
  const int base[3] = {tx * F, ty * F, tz * F};
  uint64_t* const face = cache.face.data();  // a sign's faces, rows as r
  uint64_t* const mask = cache.mask.data();
  for (int axis = 0; axis < 3; ++axis) {
    for (int sign = 0; sign < 2; ++sign) {  // 0: looks along +axis
      for (int y = 0; y < F; ++y) {
        for (int z = 0; z < F; ++z) {
          const uint64_t row = r[y * F + z];
          uint64_t next = 0;  // the neighbour along the face's normal, per bit
          if (axis == 0) {
            next = sign == 0 ? (row >> 1) | ((xHi[y * F + z] & 1ull) << (F - 1))
                             : ((row << 1) & all) | ((xLo[y * F + z] >> (F - 1)) & 1ull);
          } else if (axis == 1) {
            next = sign == 0 ? (y + 1 < F ? r[(y + 1) * F + z] : yHi[z]) : (y > 0 ? r[(y - 1) * F + z] : yLo[(F - 1) * F + z]);
          } else {
            next = sign == 0 ? (z + 1 < F ? r[y * F + z + 1] : zHi[y * F]) : (z > 0 ? r[y * F + z - 1] : zLo[y * F + F - 1]);
          }
          face[y * F + z] = row & ~next;
        }
      }
      // Each plane across the axis: mask[v] bit u, u = (axis + 1) % 3, v = (axis + 2) % 3.
      for (int i = 0; i < F; ++i) {
        std::fill(mask, mask + F, 0ull);
        bool some = false;
        if (axis == 0) {  // u y, v z; the plane x = i
          for (int z = 0; z < F; ++z) {
            for (int y = 0; y < F; ++y) mask[z] |= ((face[y * F + z] >> i) & 1ull) << y;
            some = some || mask[z];
          }
        } else if (axis == 1) {  // u z, v x; the plane y = i
          for (int x = 0; x < F; ++x) {
            for (int z = 0; z < F; ++z) mask[x] |= ((face[i * F + z] >> x) & 1ull) << z;
            some = some || mask[x];
          }
        } else {  // u x, v y; the plane z = i
          for (int y = 0; y < F; ++y) {
            mask[y] = face[y * F + i];
            some = some || mask[y];
          }
        }
        if (!some) continue;
        const int ua = (axis + 1) % 3, va = (axis + 2) % 3;
        const int k = base[axis] + i + (sign == 0 ? 1 : 0);
        mergePlane(mask, F, [&](int u0, int v0, int u1, int v1) {
          RtRect rect;
          rect.geometry = static_cast<uint8_t>(2 * axis + sign);
          rect.axis = static_cast<uint8_t>(axis);
          rect.k = k;
          rect.u0 = base[ua] + u0;
          rect.u1 = base[ua] + u1;
          rect.v0 = base[va] + v0;
          rect.v1 = base[va] + v1;
          out.push_back(rect);
        });
      }
    }
  }
}

// A Grid cell's kind (local cell c of tile t): 0 none (off the region too), 1 leaves, 2 glass.
int seeThroughCell(const Field& f, int tx, int ty, int tz, int cx, int cy, int cz) {
  const int G = kGrid;
  auto wrap = [&](int& t, int& c) {
    if (c < 0) c += G, --t;
    if (c >= G) c -= G, ++t;
  };
  wrap(tx, cx);
  wrap(ty, cy);
  wrap(tz, cz);
  if (tx < 0 || ty < 0 || tz < 0 || tx >= f.region.size[0] || ty >= f.region.size[1] || tz >= f.region.size[2]) return false;
  const uint32_t* entry = &f.tiles[static_cast<size_t>(f.region.block(tx, ty, tz)) * f.layout.stride()];
  const int c = cellAt(cx, cy, cz);
  return bitOf(entry + f.layout.glassAt(), c) ? 2 : bitOf(entry + f.layout.leafAt(), c) ? 1 : 0;
}

void tileSeeThrough(const Field& f, int tx, int ty, int tz, std::vector<RtRect>& out) {
  const uint32_t* entry = &f.tiles[static_cast<size_t>(f.region.block(tx, ty, tz)) * f.layout.stride()];
  bool any = false;
  for (int w = 0; w < 2 * f.layout.leafWords; ++w) any = any || entry[f.layout.leafAt() + w];
  if (!any) return;
  const int G = kGrid, gs = f.layout.voxels / G, F = f.layout.voxels;
  for (int cz = 0; cz < G; ++cz) {
    for (int cy = 0; cy < G; ++cy) {
      for (int cx = 0; cx < G; ++cx) {
        const int kind = seeThroughCell(f, tx, ty, tz, cx, cy, cz);
        if (!kind) continue;
        const int c[3] = {cx, cy, cz};
        const int lo[3] = {tx * F + cx * gs, ty * F + cy * gs, tz * F + cz * gs};
        for (int axis = 0; axis < 3; ++axis) {
          for (int sign = 0; sign < 2; ++sign) {
            int n[3] = {c[0], c[1], c[2]};
            n[axis] += sign == 0 ? 1 : -1;
            const int other = seeThroughCell(f, tx, ty, tz, n[0], n[1], n[2]);
            if (other == kind || (other && sign == 1)) continue;  // between two see-through kinds: once, from the lower cell
            const int ua = (axis + 1) % 3, va = (axis + 2) % 3;
            RtRect rect;
            rect.geometry = static_cast<uint8_t>(kRtSeeThrough + axis);
            rect.axis = static_cast<uint8_t>(axis);
            rect.k = lo[axis] + (sign == 0 ? gs : 0);
            rect.u0 = lo[ua];
            rect.u1 = lo[ua] + gs;
            rect.v0 = lo[va];
            rect.v1 = lo[va] + gs;
            out.push_back(rect);
          }
        }
      }
    }
  }
}

}  // namespace

std::vector<RtRect> rtGroupRects(const Field& f, int gx, int gz) {
  std::vector<RtRect> out;
  const int x0 = gx * kFieldGroup, z0 = gz * kFieldGroup;
  const int x1 = std::min(x0 + kFieldGroup, f.region.size[0]), z1 = std::min(z0 + kFieldGroup, f.region.size[2]);
  RowCache cache(f, x0, z0, x1, z1);
  for (int tz = z0; tz < z1; ++tz) {
    for (int tx = x0; tx < x1; ++tx) {
      const int top = f.tops.empty() ? f.region.size[1] - 1 : f.tops[static_cast<size_t>(tz * f.region.size[0] + tx)];
      for (int ty = 0; ty <= top; ++ty) {
        tileFaces(f, cache, tx, ty, tz, out);
        tileSeeThrough(f, tx, ty, tz, out);
      }
    }
  }
  return out;
}

std::vector<std::vector<RtRect>> rtFieldRects(const Field& f) {
  const int n = f.groupsX() * f.groupsZ();
  std::vector<std::vector<RtRect>> groups(static_cast<size_t>(n));
  jobs::parallelFor(static_cast<size_t>(n), 1, [&](size_t from, size_t to) {
    for (size_t i = from; i < to; ++i) {
      const int g = static_cast<int>(i);
      groups[i] = rtGroupRects(f, g % f.groupsX(), g / f.groupsX());
    }
  });
  return groups;
}

std::vector<int> rtGroupsOf(const Field& f, const std::array<int, 3>& lo, const std::array<int, 3>& hi) {
  std::vector<int> out;
  const int gx0 = std::max(0, (lo[0] - 1) / kFieldGroup), gx1 = std::min(f.groupsX() - 1, (hi[0] + 1) / kFieldGroup);
  const int gz0 = std::max(0, (lo[2] - 1) / kFieldGroup), gz1 = std::min(f.groupsZ() - 1, (hi[2] + 1) / kFieldGroup);
  for (int gz = gz0; gz <= gz1; ++gz) {
    for (int gx = gx0; gx <= gx1; ++gx) out.push_back(gz * f.groupsX() + gx);
  }
  return out;
}

std::array<Vec3, 4> rtQuadCorners(const RtRect& r) {
  const int ua = (r.axis + 1) % 3, va = (r.axis + 2) % 3;
  auto at = [&](int u, int v) {
    double p[3] = {};
    p[r.axis] = r.k;
    p[ua] = u;
    p[va] = v;
    return Vec3{p[0], p[1], p[2]};
  };
  return {at(r.u0, r.v0), at(r.u1, r.v0), at(r.u1, r.v1), at(r.u0, r.v1)};
}

RtQuery rtQuery(std::span<const std::vector<RtRect>> groups, const Vec3& o, const Vec3& d, double maxT) {
  RtQuery q;
  q.t = maxT;
  const double O[3] = {o.x, o.y, o.z}, D[3] = {d.x, d.y, d.z};
  for (const auto& g : groups) {
    for (const RtRect& r : g) {
      const int a = r.axis, ua = (a + 1) % 3, va = (a + 2) % 3;
      if (D[a] == 0) continue;
      const double t = (r.k - O[a]) / D[a];
      if (t < 0 || t > maxT) continue;
      const double u = O[ua] + D[ua] * t, v = O[va] + D[va] * t;
      if (u < r.u0 || u > r.u1 || v < r.v0 || v > r.v1) continue;
      if (r.geometry >= kRtSeeThrough) {
        q.seen.emplace_back(t, r.axis);
      } else if (t < q.t || q.geometry < 0) {
        q.t = t;
        q.geometry = r.geometry;
        q.rect = &r;
      }
    }
  }
  std::erase_if(q.seen, [&](const auto& s) { return q.geometry >= 0 && s.first > q.t; });
  std::sort(q.seen.begin(), q.seen.end());
  return q;
}

FieldHit marchFieldRt(const Field& f, std::span<const std::vector<RtRect>> groups, const Vec3& o, const Vec3& d,
                      double maxT, bool glassStops, double caustics) {
  RtQuery q = rtQuery(groups, o, d, maxT);
  // Every leaf and pane face on the way, in order (the shader keeps kRtSeeThroughMost a query and queries again past them).
  FieldHit h;
  // A start in leaves or glass: a face at 0 (the march's pane entered with axis -1).
  const auto dims = f.dims();
  std::array<int, 3> v0{};
  for (int a = 0; a < 3; ++a) v0[a] = static_cast<int>(std::floor(a == 0 ? o.x : a == 1 ? o.y : o.z));
  if (v0[0] >= 0 && v0[1] >= 0 && v0[2] >= 0 && v0[0] < dims[0] && v0[1] < dims[1] && v0[2] < dims[2] &&
      (f.leafy(v0[0], v0[1], v0[2]) || f.glassy(v0[0], v0[1], v0[2]))) {
    q.seen.insert(q.seen.begin(), {0.0, -1});
  }
  const double end = q.geometry >= 0 ? q.t : maxT;
  if (!marchSeeThrough(f, o, d, q.seen, end, glassStops, caustics, h)) return h;
  if (q.geometry < 0) return h;
  h.hit = true;
  h.steps = 1;
  const int a = q.geometry / 2;
  const double sign = q.geometry % 2 ? -1 : 1;  // the face's normal along its axis
  const double D[3] = {d.x, d.y, d.z}, O[3] = {o.x, o.y, o.z};
  if (D[a] * sign > 0) {  // met from behind: it started in a solid voxel
    h.t = 0;
    h.axis = -1;
    for (int i = 0; i < 3; ++i) h.voxel[i] = static_cast<int>(std::floor(O[i]));
    return h;
  }
  h.t = q.t;
  h.axis = a;
  h.visT = q.t;
  const RtRect& r = *q.rect;
  h.voxel[a] = sign > 0 ? r.k - 1 : r.k;
  const int ua = (a + 1) % 3, va = (a + 2) % 3;
  h.voxel[ua] = std::clamp(static_cast<int>(std::floor(O[ua] + D[ua] * q.t)), r.u0, r.u1 - 1);
  h.voxel[va] = std::clamp(static_cast<int>(std::floor(O[va] + D[va] * q.t)), r.v0, r.v1 - 1);
  return h;
}

}  // namespace bxbe
