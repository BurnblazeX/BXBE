#include "engine/world/trees.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <unordered_map>

#include "engine/sim/rng.h"
#include "engine/world/model.h"

namespace bxbe {
namespace {

std::vector<TreeSpecies> makeSpecies() {
  TreeSpecies oak;
  oak.name = "oak";
  // Next to a twig 4; next to a 4, 3 - clumps two cells round the buds; two
  // 3s round a cell, 2, so the clumps round off; one 3 or two 2s, 1, the
  // ragged edge (a 1 is dropped by chance).
  oak.leafRules = {{5, 1, 4}, {4, 1, 3}, {3, 2, 2}, {3, 1, 1}, {2, 2, 1}};
  // The summer ramp, dark to light: the grass's hue and step, a shade under it.
  oak.ramp = {{0x30, 0x78, 0x00}, {0x38, 0x80, 0x00}, {0x40, 0x88, 0x00}, {0x48, 0x90, 0x00}};
  oak.bark = "oakBark";
  return {oak};
}

// JavaScript's Math.round: halves up.
double jsRound(double v) { return std::floor(v + 0.5); }
double jsSign(double v) { return v > 0 ? 1 : (v < 0 ? -1 : 0); }

int64_t code(int x, int y, int z) {
  return ((static_cast<int64_t>(x) + 512) * 1024 + (y + 512)) * 1024 + (z + 512);
}
int64_t code(const TreeCell& c) { return code(c[0], c[1], c[2]); }

// The nodes as WebBXB's Map: in insertion order, found by cell.
struct Nodes {
  std::vector<TreeNode> list;
  std::unordered_map<int64_t, int> at;
  const TreeNode* find(const TreeCell& c) const {
    const auto it = at.find(code(c));
    return it == at.end() ? nullptr : &list[it->second];
  }
  bool has(int x, int y, int z) const { return at.contains(code(x, y, z)); }
  int add(const TreeCell& c, double r, int parent) {
    const int i = static_cast<int>(list.size());
    list.push_back({c, r, parent});
    at[code(c)] = i;
    return i;
  }
};

// A twig one texel wide: no wood box, its cell leaf instead (treeBoxes, growLeaves).
bool hidden(const TreeNode& n) { return jsRound(2 * n.r) < 2; }

constexpr int kAny = -1;                              // a branch's spare: any branch may touch it
constexpr int kNone = std::numeric_limits<int>::min();  // no spare

struct Branch {
  int from = 0;  // node index
  double hx = 0, hz = 0;
  int order = 0, budget = 0;
  std::array<double, 2> rise{};
  int id = 0, spare = kAny, lead = 0, firstRun = 0;
  bool low = false;
};

struct Grown {
  Nodes nodes;
  int fork = 0, clearance = 0;
  TreeEnvelope envelope;
};

// The oak kit (see the top).
Grown growOak(const TreeSpecies& s, Rng& rng, int age, const TreeBlocked& blocked) {
  const double sc = age <= s.fullAge ? std::max(0.2, static_cast<double>(age) / s.fullAge)
                                     : 1 + 0.3 * (1 - static_cast<double>(s.fullAge) / age);
  auto between = [&](const std::array<double, 2>& r) { return r[0] + rng.real() * (r[1] - r[0]); };
  int H = static_cast<int>(std::max(5.0, jsRound(between(s.height) * sc)));
  // Under a roof the trunk stops a cell short of it: a shorter tree.
  if (blocked) {
    for (int y = 1; y < H; ++y) {
      if (blocked(0, y, 0)) {
        H = std::max(2, y);
        break;
      }
    }
  }
  auto free = [&](const TreeCell& p) { return !blocked || !blocked(p[0], p[1], p[2]); };
  // Raised over the clearance (and the skirt's room) where a crown of four
  // cells still fits - on a tree old enough for one.
  const bool grown = age >= s.clearanceAge;
  const int want = grown ? s.clearance : 0;
  int fork = static_cast<int>(std::max(1.0, std::min<double>(H - 4, jsRound(between(s.fork) * sc))));
  const int raised = want + (grown ? static_cast<int>(jsRound(s.skirtRoom * std::min(1.0, sc))) : 0);
  if (H - 1 - raised >= 4) {
    fork = std::max(fork, raised);
  } else if (H - 1 - want >= 4) {
    fork = std::max(fork, want);
  }
  const int clearance = std::min(want, fork);
  const double R = std::max(1.5, H * between(s.crown));
  const int base = fork + 1, top = H - 1;
  const double cy = base + (top - base) * 0.4;
  // The skirt, as far down as the clearance lets it; none under a cell of it.
  double sag = grown ? std::min(s.sag * base, static_cast<double>(base - clearance - 1)) : 0;
  if (sag < 1) sag = 0;
  const TreeEnvelope env = treeEnvelope(R, cy, std::max(0.5, top - cy), std::max(0.5, cy - base), sag);

  Grown out;
  Nodes& nodes = out.nodes;
  std::unordered_map<int64_t, int> owner;
  auto add = [&](const TreeCell& at, int parent, int id) {
    owner[code(at)] = id;
    return nodes.add(at, s.twigRadius, parent);
  };
  // Free for branch `id`: no node there, and no other branch's cell touching
  // it (by a face, an edge or a corner) but `spare`'s.
  auto clear = [&](const TreeCell& at, int id, int spare) {
    if (nodes.find(at)) return false;
    if (spare == kAny) return true;
    for (int a = -1; a <= 1; ++a) {
      for (int b = -1; b <= 1; ++b) {
        for (int c = -1; c <= 1; ++c) {
          const auto it = owner.find(code(at[0] + a, at[1] + b, at[2] + c));
          if (it != owner.end() && it->second != id && it->second != spare) return false;
        }
      }
    }
    return true;
  };
  // In the crown: the dome above its middle; below, its underside counted
  // at 0.6. Under it, anywhere within its radius; never below the
  // underside's lowest.
  auto inCrown = [&](const TreeCell& p) {
    const int x = p[0], y = p[1], z = p[2];
    if (y > top || y < std::max(std::min(static_cast<int>(std::ceil(env.bottom)), fork), clearance)) return false;
    if (y < base) return x * x + z * z <= s.shell * R * R;
    return env.measure(x, y, z, 0.6) <= s.shell;
  };
  // Where branches end, or are about to grow: a new branch heads for room.
  std::vector<std::array<double, 3>> ends;
  auto room = [&](const std::array<double, 3>& p) {
    double m = std::numeric_limits<double>::infinity();
    for (const auto& e : ends) {
      const double dx = p[0] - e[0], dy = p[1] - e[1], dz = p[2] - e[2];
      m = std::min(m, dx * dx + dy * dy + dz * dz);
    }
    return m;
  };

  // The trunk.
  int n = add({0, 0, 0}, -1, 0);
  for (int y = 1; y <= fork; ++y) n = add({0, y, 0}, n, 0);
  const int forkNode = n;

  std::vector<Branch> queue;
  int ids = 1;
  const double S3 = std::sqrt(3.0) / 2;
  auto grow = [&](const Branch b) {
    const double l1 = std::abs(b.hx) + std::abs(b.hz) != 0 ? std::abs(b.hx) + std::abs(b.hz) : 1;
    const double ux = b.hx / l1, uz = b.hz / l1;
    int at = b.from, steps = 0, outs = 0, px = 0, pz = 0;
    double upAcc = 0;
    bool ended = false;
    TreeCell outDir{ux >= 0 ? 1 : -1, 0, 0};
    struct Joint {
      int node, steps;
    };
    std::vector<Joint> joints;
    auto step = [&](const TreeCell& d) {
      const TreeCell& c = nodes.list[at].at;
      const TreeCell next{c[0] + d[0], c[1] + d[1], c[2] + d[2]};
      if (!inCrown(next) || !clear(next, b.id, steps < 2 ? b.spare : kNone) || !free(next)) return false;
      at = add(next, at, b.id);
      ++steps;
      return true;
    };
    for (int i = 0; i < b.lead && !ended; ++i) ended = !step({0, 1, 0});
    while (!ended && steps < b.budget) {
      const TreeCell& c = nodes.list[at].at;
      const double r = std::sqrt(static_cast<double>(c[0] * c[0] + c[2] * c[2]));
      const double rise = b.rise[0] + (b.rise[1] - b.rise[0]) * std::min(1.0, r / (0.75 * R));
      const int len = b.firstRun && !outs ? b.firstRun : static_cast<int>(rng.range(s.run[0], s.run[1]));
      const double dx = (outs + len) * ux - px, dz = (outs + len) * uz - pz;
      if (std::abs(dx) >= std::abs(dz)) {
        outDir = {jsSign(dx) != 0 ? static_cast<int>(jsSign(dx)) : 1, 0, 0};
      } else {
        outDir = {0, 0, jsSign(dz) != 0 ? static_cast<int>(jsSign(dz)) : 1};
      }
      for (int i = 0; i < len && !ended; ++i) {
        if (!step(outDir)) {
          ended = true;
          break;
        }
        ++outs;
        px += outDir[0];
        pz += outDir[2];
      }
      if (ended) break;
      upAcc += len * rise / (1 - std::abs(rise));
      const int upLen = static_cast<int>(std::trunc(upAcc));
      upAcc -= upLen;
      // A negative rise droops: down runs.
      const int dy = upLen > 0 ? 1 : (upLen < 0 ? -1 : 0);
      for (int i = 0; i < std::abs(upLen) && !ended; ++i) ended = !step({0, dy, 0});
      if (!ended) joints.push_back({at, steps});
    }
    {
      const TreeCell& c = nodes.list[at].at;
      ends.push_back({static_cast<double>(c[0]), static_cast<double>(c[1]), static_cast<double>(c[2])});
    }
    // The buds: up, on and to the sides, a twig of a cell or two each.
    const TreeCell sideDir{outDir[2], 0, outDir[0]};
    const TreeCell budDirs[4] = {{0, 1, 0}, outDir, sideDir, {-sideDir[0], 0, -sideDir[2]}};
    for (const TreeCell& d : budDirs) {
      if (!rng.chance(s.buds)) continue;
      int tip = at;
      for (int i = static_cast<int>(rng.range(1, 2)); i > 0; --i) {
        const TreeCell& c = nodes.list[tip].at;
        const TreeCell next{c[0] + d[0], c[1] + d[1], c[2] + d[2]};
        if (!inCrown(next) || !clear(next, b.id, kNone) || !free(next)) break;
        tip = add(next, tip, b.id);
      }
    }
    if (b.order >= s.orders) return;
    // Off the joints (not the tip's), turned 60 or 90 degrees from the
    // branch's heading to the side with the more room, never back in.
    for (size_t ji = 0; ji + 1 < joints.size(); ++ji) {
      const Joint& j = joints[ji];
      if (!rng.chance(s.side[b.order])) continue;
      const int left = b.budget - j.steps;
      const int len = static_cast<int>(std::max(2.0, jsRound(left * s.childScale)));
      struct Best {
        double hx, hz;
        std::array<double, 3> probe;
        double score;
      };
      std::optional<Best> best;
      const double turns[4][2] = {{0.5, S3}, {0.5, -S3}, {0, 1}, {0, -1}};
      for (const auto& [c, sn] : turns) {
        const double hx = b.hx * c - b.hz * sn, hz = b.hx * sn + b.hz * c;
        const TreeCell& p = nodes.list[j.node].at;
        const double x = p[0], y = p[1], z = p[2];
        if (x * hx + z * hz < -0.1 * (std::abs(x) + std::abs(z))) continue;
        const double reach = std::min<double>(len, 0.5 * R);
        const std::array<double, 3> probe{x + hx * reach, y + reach * s.branchRise[0], z + hz * reach};
        const double score = room(probe) - (env.measure(probe[0], probe[1], probe[2]) > 1 ? 1e6 : 0);
        if (!best || score > best->score) best = Best{hx, hz, probe, score};
      }
      if (!best) continue;
      ends.push_back(best->probe);
      Branch child;
      child.from = j.node;
      child.hx = best->hx;
      child.hz = best->hz;
      child.order = b.order + 1;
      child.budget = len;
      child.rise = b.low ? s.lowRise : s.branchRise;
      child.id = ids++;
      child.spare = b.id;
      child.lead = 0;
      child.low = b.low;
      queue.push_back(child);
    }
  };

  // The scaffolds: round the compass from a seeded heading, the first the
  // leader (steeper, on up from the trunk), leaving over a fork zone a cell
  // apart up the trunk.
  auto turnOf = [](int count) -> std::array<double, 2> {
    switch (std::min(count, 4)) {
      case 1: return {1, 0};
      case 2: return {-1, 0};
      case 3: return {-0.5, std::sqrt(3.0) / 2};
      default: return {0, 1};
    }
  };
  const int count = static_cast<int>(
      std::max(1.0, jsRound(static_cast<double>(rng.range(s.scaffolds[0], s.scaffolds[1])) * std::min(1.0, sc + 0.2))));
  const auto turn = turnOf(count);
  std::vector<int> zone{forkNode};
  while (static_cast<int>(zone.size()) < count && nodes.list[zone.back()].at[1] < top - 3) {
    const int t = zone.back();
    zone.push_back(add({0, nodes.list[t].at[1] + 1, 0}, t, 0));
  }
  double hx = 0, hz = 0, hl = 0;
  do {
    hx = rng.real() * 2 - 1;
    hz = rng.real() * 2 - 1;
    hl = hx * hx + hz * hz;
  } while (hl > 1 || hl < 0.05);
  const double h0x = hx, h0z = hz;
  for (int k = 0; k < count; ++k) {
    const bool leader = k == 0 && count > 1;
    const int from = leader ? zone.back() : zone[std::min<size_t>(k - (count > 1 ? 1 : 0), zone.size() - 1)];
    Branch b;
    b.from = from;
    b.hx = hx + (rng.real() - 0.5) * 0.4;
    b.hz = hz + (rng.real() - 0.5) * 0.4;
    b.order = 0;
    b.budget = 3 * H;
    b.rise = leader ? s.leaderRise : s.limbRise;
    b.id = ids++;
    b.spare = leader ? 0 : kAny;
    b.lead = leader ? 2 : 0;
    b.firstRun = leader ? 0 : 2;
    queue.push_back(b);
    const double nx = hx * turn[0] - hz * turn[1], nz = hx * turn[1] + hz * turn[0];
    hx = nx;
    hz = nz;
  }
  // The low limbs: off the fork too, the first a quarter turn from the first
  // scaffold, the rest evenly round; long enough to reach the skirt.
  if (sag > 0) {
    const int low = static_cast<int>(
        std::max(1.0, jsRound(static_cast<double>(rng.range(s.lowLimbs[0], s.lowLimbs[1])) * std::min(1.0, sc))));
    const auto lowTurn = turnOf(low);
    double lx = -h0z, lz = h0x;
    for (int k = 0; k < low; ++k) {
      Branch b;
      b.from = forkNode;
      b.hx = lx + (rng.real() - 0.5) * 0.4;
      b.hz = lz + (rng.real() - 0.5) * 0.4;
      b.order = s.lowOrder;
      b.budget = static_cast<int>(jsRound(s.lowReach * R));
      b.rise = s.lowRise;
      b.id = ids++;
      b.spare = kAny;
      b.lead = 0;
      b.firstRun = 2;
      b.low = true;
      queue.push_back(b);
      const double nx = lx * lowTurn[0] - lz * lowTurn[1], nz = lx * lowTurn[1] + lz * lowTurn[0];
      lx = nx;
      lz = nz;
    }
  }
  for (size_t q = 0; q < queue.size(); ++q) grow(queue[q]);
  out.fork = fork;
  out.envelope = env;
  out.clearance = clearance;
  return out;
}

// The pipe rule, from the tips down: children come after their parents, so
// the nodes in reverse are tips first.
void thicken(const TreeSpecies& s, std::vector<TreeNode>& nodes) {
  std::vector<double> area(nodes.size(), 0);
  std::vector<bool> has(nodes.size(), false);
  for (size_t i = nodes.size(); i-- > 0;) {
    TreeNode& n = nodes[i];
    if (has[i]) n.r = std::min(s.maxRadius, std::max(n.r, std::sqrt(area[i]) + s.taper));
    if (n.parent >= 0) {
      area[n.parent] += n.r * n.r;
      has[n.parent] = true;
    }
  }
}

// Leaves (see the top): the automaton round the twigs, cut to the envelope,
// joined to the wood - on a dense grid round the tree. A hidden twig's own
// cell is leaf (a hydration of 5), so the twig leaves no hole.
std::vector<std::pair<TreeCell, int>> growLeaves(const TreeSpecies& s, Rng& rng, const Nodes& nodes,
                                                 const TreeEnvelope& env, int clearance, const TreeBlocked& blocked) {
  constexpr int M = 4;  // the automaton reaches 3 past a twig
  std::array<int, 3> lo{0, 0, 0}, hi{0, 0, 0};
  for (const TreeNode& n : nodes.list) {
    for (int a = 0; a < 3; ++a) lo[a] = std::min(lo[a], n.at[a]), hi[a] = std::max(hi[a], n.at[a]);
  }
  lo = {lo[0] - M, 0, lo[2] - M};
  hi = {hi[0] + M, hi[1] + M, hi[2] + M};
  // ... and the whole envelope, for the canopy.
  if (s.canopy) {
    const int r = static_cast<int>(std::ceil(env.R)) + 1;
    lo = {std::min(lo[0], -r), 0, std::min(lo[2], -r)};
    hi = {std::max(hi[0], r), std::max(hi[1], static_cast<int>(std::ceil(env.cy + env.up)) + 1), std::max(hi[2], r)};
  }
  const int sx = hi[0] - lo[0] + 1, sy = hi[1] - lo[1] + 1, sz = hi[2] - lo[2] + 1;
  const size_t total = static_cast<size_t>(sx) * sy * sz;
  auto at = [&](int x, int y, int z) { return ((y - lo[1]) * sz + (z - lo[2])) * sx + (x - lo[0]); };
  auto atc = [&](const TreeCell& c) { return at(c[0], c[1], c[2]); };
  const int STEP[6] = {sz * sx, 1, -1, sx, -sx, -sz * sx};  // up, +x, -x, +z, -z, down
  auto xyz = [&](int i) -> TreeCell { return {i % sx + lo[0], i / (sx * sz) + lo[1], (i / sx) % sz + lo[2]}; };
  // Wood: 1 shown, 2 a hidden twig; the twigs (r < 1) hold 5.
  std::vector<uint8_t> wood(total, 0), source(total, 0);
  for (const TreeNode& n : nodes.list) {
    const int i = atc(n.at);
    wood[i] = hidden(n) ? 2 : 1;
    if (n.r < 1) source[i] = 1;
  }
  // The cells the automaton may fill: air within reach of a twig, inside the
  // grid's one-cell rim (so every neighbour is in it).
  std::vector<int> near;
  std::vector<uint8_t> seen(total, 0);
  for (const TreeNode& n : nodes.list) {
    if (n.r >= 1) continue;
    for (int dx = -3; dx <= 3; ++dx) {
      for (int dy = -2; dy <= 3; ++dy) {
        for (int dz = -3; dz <= 3; ++dz) {
          const int x = n.at[0] + dx, y = n.at[1] + dy, z = n.at[2] + dz;
          if (y < 1 || y >= hi[1] || x <= lo[0] || x >= hi[0] || z <= lo[2] || z >= hi[2]) continue;
          const int i = at(x, y, z);
          if (!seen[i] && !wood[i]) {
            seen[i] = 1;
            near.push_back(i);
          }
        }
      }
    }
  }
  std::vector<uint8_t> leaf(total, 0), next(total, 0);
  for (int pass = 0; pass < 8; ++pass) {
    bool changed = false;
    for (const int i : near) {
      int counts[8] = {};
      for (const int d : STEP) {
        const int j = i + d;
        ++counts[source[j] ? 5 : (wood[j] ? 0 : leaf[j])];
      }
      int v = 0;
      for (const auto& [h, c, r] : s.leafRules) {
        if (counts[h] >= c) {
          v = r;
          break;
        }
      }
      next[i] = static_cast<uint8_t>(v);
      if (v != leaf[i]) changed = true;
    }
    std::swap(leaf, next);
    if (!changed) break;
  }
  for (size_t i = 0; i < total; ++i) {
    if (wood[i] == 2) leaf[i] = 5;
  }
  // The envelope, a little past it where the twigs reach its shell, ragged.
  for (const int i : near) {
    if (!leaf[i]) continue;
    const TreeCell c = xyz(i);
    if (env.measure(c[0], c[1], c[2]) > 1.1 + 0.25 * rng.real() || (leaf[i] == 1 && rng.real() < 0.3)) leaf[i] = 0;
  }
  // The crown filled: its outer part (the envelope's measure from `hollow` to
  // 1, ragged) wherever a branch is within 3 cells.
  if (s.hollow) {
    const int floorY = static_cast<int>(std::floor(env.bottom));
    for (const TreeNode& n : nodes.list) {
      if (n.at[1] < floorY) continue;
      for (int dx = -3; dx <= 3; ++dx) {
        for (int dy = -3; dy <= 3; ++dy) {
          for (int dz = -3; dz <= 3; ++dz) {
            if (dx * dx + dy * dy + dz * dz > 9) continue;
            const int x = n.at[0] + dx, y = n.at[1] + dy, z = n.at[2] + dz;
            if (y < 1 || y >= hi[1] || x <= lo[0] || x >= hi[0] || z <= lo[2] || z >= hi[2]) continue;
            const int i = at(x, y, z);
            if (wood[i] || leaf[i]) continue;
            const double m = env.measure(x, y, z);
            if (m < *s.hollow || m > 1 + 0.15 * rng.real()) continue;
            leaf[i] = 2;
            if (!seen[i]) {
              seen[i] = 1;
              near.push_back(i);
            }
          }
        }
      }
    }
  }
  // The canopy: the upper part's outer band, everywhere - an oak's top is one
  // closed layer of leaves catching the sun.
  if (s.canopy) {
    for (int y = std::max(1, static_cast<int>(std::ceil(env.cy - s.canopyDown * env.down))); y < hi[1]; ++y) {
      for (int z = lo[2] + 1; z < hi[2]; ++z) {
        for (int x = lo[0] + 1; x < hi[0]; ++x) {
          const double m = env.measure(x, y, z);
          if (m < *s.canopy || m > 1) continue;
          const int i = at(x, y, z);
          if (wood[i] || leaf[i] || m > 1 - 0.15 * rng.real()) continue;
          leaf[i] = 2;
          if (!seen[i]) {
            seen[i] = 1;
            near.push_back(i);
          }
        }
      }
    }
  }
  // None under the clearance, nor where the tree's place is taken.
  for (const int i : near) {
    if (!leaf[i]) continue;
    const TreeCell c = xyz(i);
    if (c[1] < clearance || (blocked && blocked(c[0], c[1], c[2]))) leaf[i] = 0;
  }
  // Joined: flood from the leaves touching shown wood.
  std::vector<uint8_t> joined(total, 0);
  std::vector<int> queue, cells = near;
  for (const TreeNode& n : nodes.list) {
    if (hidden(n)) cells.push_back(atc(n.at));
  }
  // A hidden twig's cell can be on the grid's floor (a young tree's root is
  // thinner than a cell), so its step down leaves the grid: nothing there, as
  // WebBXB's typed arrays read undefined.
  auto inGrid = [&](int j) { return j >= 0 && static_cast<size_t>(j) < total; };
  for (const int i : cells) {
    if (!leaf[i]) continue;
    bool touches = false;
    for (const int d : STEP) touches = touches || (inGrid(i + d) && wood[i + d] == 1);
    if (touches) {
      joined[i] = 1;
      queue.push_back(i);
    }
  }
  while (!queue.empty()) {
    const int i = queue.back();
    queue.pop_back();
    for (const int d : STEP) {
      const int j = i + d;
      if (inGrid(j) && leaf[j] && !joined[j]) {
        joined[j] = 1;
        queue.push_back(j);
      }
    }
  }
  std::vector<std::pair<TreeCell, int>> leaves;
  for (const int i : cells) {
    if (joined[i]) leaves.push_back({xyz(i), leaf[i]});
  }
  return leaves;
}

// --- As boxes ---

std::array<int, 3> cellCentre(const TreeCell& c) { return {c[0] * kTreeCell, c[1] * kTreeCell + kTreeCell / 2, c[2] * kTreeCell}; }
// JavaScript's Math.floor(w / 2) for a positive w.
std::array<int, 2> around(int c, int w) {
  const int lo = c - w / 2;
  return {lo, lo + w};
}

// Merges boxes that share a cross-section and touch along the third axis,
// and drops boxes inside others.
std::vector<TreeBox> mergeBoxes(std::vector<TreeBox> list) {
  bool merged = true;
  while (merged) {
    merged = false;
    std::vector<TreeBox> kept;
    for (size_t i = 0; i < list.size(); ++i) {
      const TreeBox& b = list[i];
      bool inside = false;
      for (size_t j = 0; j < list.size() && !inside; ++j) {
        if (j == i) continue;
        const TreeBox& o = list[j];
        if (o[0] <= b[0] && o[1] <= b[1] && o[2] <= b[2] && o[3] >= b[3] && o[4] >= b[4] && o[5] >= b[5] &&
            (j < i || o != b)) {
          inside = true;
        }
      }
      if (!inside) kept.push_back(b);
    }
    list = std::move(kept);
    for (size_t i = 0; i < list.size(); ++i) {
      for (size_t j = i + 1; j < list.size(); ++j) {
        TreeBox& a = list[i];
        const TreeBox b = list[j];
        for (int ax = 0; ax < 3; ++ax) {
          const int o1 = (ax + 1) % 3, o2 = (ax + 2) % 3;
          if (a[o1] != b[o1] || a[o1 + 3] != b[o1 + 3] || a[o2] != b[o2] || a[o2 + 3] != b[o2 + 3]) continue;
          if (a[ax + 3] < b[ax] || b[ax + 3] < a[ax]) continue;
          a[ax] = std::min(a[ax], b[ax]);
          a[ax + 3] = std::max(a[ax + 3], b[ax + 3]);
          list.erase(list.begin() + static_cast<std::ptrdiff_t>(j));
          --j;
          merged = true;
          break;
        }
      }
    }
  }
  return list;
}

// Cells as boxes in cells, greedily: from each cell not yet covered, a run
// along x, grown along z while the next row is all free, then along y.
std::vector<TreeBox> mergeCells(const std::vector<TreeCell>& cells) {
  std::unordered_map<int64_t, bool> freeCells;
  for (const TreeCell& c : cells) freeCells[code(c)] = true;
  auto isFree = [&](int x, int y, int z) { return freeCells.contains(code(x, y, z)); };
  std::vector<TreeCell> sorted = cells;
  std::stable_sort(sorted.begin(), sorted.end(), [](const TreeCell& a, const TreeCell& b) {
    if (a[1] != b[1]) return a[1] < b[1];
    if (a[2] != b[2]) return a[2] < b[2];
    return a[0] < b[0];
  });
  auto row = [&](int x0, int x1, int y, int z) {
    for (int x = x0; x < x1; ++x) {
      if (!isFree(x, y, z)) return false;
    }
    return true;
  };
  std::vector<TreeBox> boxes;
  for (const TreeCell& c : sorted) {
    const int x = c[0], y = c[1], z = c[2];
    if (!isFree(x, y, z)) continue;
    int x1 = x + 1, z1 = z + 1, y1 = y + 1;
    while (isFree(x1, y, z)) ++x1;
    while (row(x, x1, y, z1)) ++z1;
    for (;;) {
      bool full = true;
      for (int zz = z; zz < z1 && full; ++zz) full = row(x, x1, y1, zz);
      if (!full) break;
      ++y1;
    }
    for (int yy = y; yy < y1; ++yy) {
      for (int zz = z; zz < z1; ++zz) {
        for (int xx = x; xx < x1; ++xx) freeCells.erase(code(xx, yy, zz));
      }
    }
    boxes.push_back({x, y, z, x1, y1, z1});
  }
  return boxes;
}

// The leaf cells drawn: the crown's shell, kLeafShell cells deep from the
// air - its faces are cut out, so the eye gets a layer or two in and finds
// the branches; past the shell the crown is bare inside, as an oak's is.
// Faces drawn: one to air, one to the bare inside, and between two shell
// cells one, the lower cell's + face (never two on one plane). None on wood.
std::vector<ShownLeaf> shownLeafCells(const std::vector<TreeCell>& cells,
                                      const std::function<bool(const TreeCell&)>& inWood) {
  static constexpr int kDirs[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  std::unordered_map<int64_t, bool> leaf;
  for (const TreeCell& c : cells) leaf[code(c)] = true;
  auto solid = [&](const TreeCell& c) { return leaf.contains(code(c)) || inWood(c); };
  int lo = std::numeric_limits<int>::max(), hi = std::numeric_limits<int>::min();
  for (const TreeCell& c : cells) lo = std::min(lo, c[1]), hi = std::max(hi, c[1]);
  std::unordered_map<int64_t, bool> shell;
  std::vector<TreeCell> front;
  for (const TreeCell& c : cells) {
    for (const auto& d : kDirs) {
      if (!solid({c[0] + d[0], c[1] + d[1], c[2] + d[2]})) {
        front.push_back(c);
        break;
      }
    }
  }
  for (const TreeCell& c : front) shell[code(c)] = true;
  for (int k = 1; k < kLeafShell && !front.empty(); ++k) {
    std::vector<TreeCell> nextFront;
    for (const TreeCell& c : front) {
      for (const auto& d : kDirs) {
        const TreeCell n{c[0] + d[0], c[1] + d[1], c[2] + d[2]};
        if (leaf.contains(code(n)) && !shell.contains(code(n))) {
          shell[code(n)] = true;
          nextFront.push_back(n);
        }
      }
    }
    front = std::move(nextFront);
  }
  std::vector<ShownLeaf> out;
  for (const TreeCell& c : cells) {
    if (!shell.contains(code(c))) continue;
    int faces = 0;
    for (int f = 0; f < 6; ++f) {
      const TreeCell n{c[0] + kDirs[f][0], c[1] + kDirs[f][1], c[2] + kDirs[f][2]};
      const bool isLeaf = leaf.contains(code(n));
      if (!solid(n) || (isLeaf && (!shell.contains(code(n)) || f % 2 == 0))) faces |= 1 << f;
    }
    if (faces) out.push_back({c, static_cast<double>(c[1] - lo) / std::max(1, hi - lo), faces});
  }
  return out;
}

}  // namespace

std::vector<ShownLeaf> leafShell(const std::vector<TreeCell>& cells, const std::function<bool(const TreeCell&)>& inWood) {
  return shownLeafCells(cells, inWood);
}

std::span<const TreeSpecies> treeSpecies() {
  static const std::vector<TreeSpecies> species = makeSpecies();
  return species;
}

const TreeSpecies* findTreeSpecies(std::string_view name) {
  for (const TreeSpecies& s : treeSpecies()) {
    if (s.name == name) return &s;
  }
  return nullptr;
}

double TreeEnvelope::measure(double x, double y, double z, double k) const {
  const double dy = y - cy, q = (x * x + z * z) / (R * R);
  const double semi = dy >= 0 ? up : down + extra * q * q;
  return q + (dy >= 0 ? 1 : k) * (dy * dy) / (semi * semi);
}

TreeEnvelope treeEnvelope(double R, double cy, double up, double down, double sag) {
  auto lowest = [&](double e) {
    double m = 0;
    for (double q = 0; q <= 1; q += 1.0 / 64) m = std::max(m, (down + e * q * q) * std::sqrt(1 - q));
    return m;
  };
  double extra = 0;
  if (sag > 0) {
    double lo = 0, hi = 64 * (down + sag);
    for (int i = 0; i < 40; ++i) {
      const double mid = (lo + hi) / 2;
      if (lowest(mid) < down + sag) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    extra = lo;
  }
  TreeEnvelope e;
  e.R = R;
  e.cy = cy;
  e.up = up;
  e.down = down;
  e.extra = extra;
  e.bottom = cy - lowest(extra);
  return e;
}

GrownTree growTree(const TreeSpecies& species, int64_t seed, int age, const TreeBlocked& blocked) {
  Rng rng = Rng::fromParts({"tree", seed});
  Grown grown = growOak(species, rng, age, blocked);
  thicken(species, grown.nodes.list);
  GrownTree out;
  out.leaves = growLeaves(species, rng, grown.nodes, grown.envelope, grown.clearance, blocked);
  out.nodes = std::move(grown.nodes.list);
  out.fork = grown.fork;
  out.clearance = grown.clearance;
  out.envelope = grown.envelope;
  out.flare = age >= species.flareAge ? species.flareHeight : 0;
  return out;
}

TreeBoxes treeBoxes(const GrownTree& tree) {
  // On the trunk's axis an even width, rounded up: an odd one can't sit
  // centred on the texel grid.
  auto width = [](const TreeNode& n) {
    const int w = static_cast<int>(std::max(1.0, jsRound(2 * n.r)));
    return w > 1 && n.at[0] == 0 && n.at[2] == 0 ? w + (w % 2) : w;
  };
  std::vector<TreeBox> wood, foot;
  for (const TreeNode& n : tree.nodes) {
    if (hidden(n) && n.parent >= 0) continue;
    const auto c = cellCentre(n.at);
    const int w = width(n);
    std::array<std::array<int, 2>, 3> cube{around(c[0], w), around(c[1], w), around(c[2], w)};
    if (n.parent < 0) cube[1][0] = 0;  // down to the ground for the root
    wood.push_back({cube[0][0], cube[1][0], cube[2][0], cube[0][1], cube[1][1], cube[2][1]});
    if (n.parent >= 0) {
      const auto p = cellCentre(tree.nodes[n.parent].at);
      std::array<std::array<int, 2>, 3> span;
      for (int a = 0; a < 3; ++a) {
        const int lo = std::min(c[a], p[a]), hi = std::max(c[a], p[a]);
        span[a] = lo == hi ? around(c[a], w) : std::array<int, 2>{lo, hi};
      }
      wood.push_back({span[0][0], span[1][0], span[2][0], span[0][1], span[1][1], span[2][1]});
    }
    // The root flare: a block under the trunk, a texel a side wider, kept out
    // of the merge (which would drop the trunk's foot inside it).
    if (n.parent < 0 && tree.flare > 0) {
      const auto [lo, hi] = around(0, width(n));
      foot.push_back({lo - 1, 0, lo - 1, hi + 1, tree.flare, hi + 1});
    }
  }
  TreeBoxes out;
  out.wood = mergeBoxes(wood);
  out.wood.insert(out.wood.end(), foot.begin(), foot.end());
  const auto& woodBoxes = out.wood;
  auto inWood = [&](const TreeCell& c) {
    const int lo[3] = {c[0] * kTreeCell - kTreeCell / 2, c[1] * kTreeCell, c[2] * kTreeCell - kTreeCell / 2};
    for (const TreeBox& b : woodBoxes) {
      if (b[0] < lo[0] + kTreeCell && b[3] > lo[0] && b[1] < lo[1] + kTreeCell && b[4] > lo[1] &&
          b[2] < lo[2] + kTreeCell && b[5] > lo[2]) {
        return true;
      }
    }
    return false;
  };
  for (const auto& [c, h] : tree.leaves) {
    if (!inWood(c)) out.all.push_back(c);
  }
  for (const TreeBox& b : mergeCells(out.all)) {
    out.leaves.push_back({b[0] * kTreeCell - kTreeCell / 2, b[1] * kTreeCell, b[2] * kTreeCell - kTreeCell / 2,
                          b[3] * kTreeCell - kTreeCell / 2, b[4] * kTreeCell, b[5] * kTreeCell - kTreeCell / 2});
  }
  out.shown = shownLeafCells(out.all, inWood);
  return out;
}

std::vector<LeafQuad> mergeLeafFaces(const std::vector<ShownLeaf>& cells, int maxSpan) {
  // Each face's tangents, as leafCorner has them.
  static constexpr int kT[6][2] = {{1, 2}, {2, 1}, {2, 0}, {0, 2}, {0, 1}, {1, 0}};
  if (cells.empty()) return {};
  int lo = std::numeric_limits<int>::max(), hi = std::numeric_limits<int>::min();
  for (const ShownLeaf& c : cells) lo = std::min(lo, c.at[1]), hi = std::max(hi, c.at[1]);
  const double den = std::max(1, hi - lo);
  std::vector<LeafQuad> out;
  for (int f = 0; f < 6; ++f) {
    const int n = f / 2, a1 = kT[f][0], a2 = kT[f][1];
    // The faces looking this way, by plane: (plane, u, v) -> taken.
    std::unordered_map<int64_t, bool> open;
    std::vector<TreeCell> list;
    for (const ShownLeaf& c : cells) {
      if (!(c.faces & (1 << f))) continue;
      open[code(c.at)] = true;
      list.push_back(c.at);
    }
    std::sort(list.begin(), list.end(), [&](const TreeCell& p, const TreeCell& q) {
      if (p[n] != q[n]) return p[n] < q[n];
      if (p[a2] != q[a2]) return p[a2] < q[a2];
      return p[a1] < q[a1];
    });
    auto at = [&](TreeCell c, int d1, int d2) {
      c[a1] += d1;
      c[a2] += d2;
      return c;
    };
    auto has = [&](const TreeCell& c) { return open.contains(code(c)); };
    for (const TreeCell& c : list) {
      if (!has(c)) continue;
      int w = 1, h = 1;
      while (w < maxSpan && has(at(c, w, 0))) ++w;
      for (bool full = true; h < maxSpan && full;) {
        for (int i = 0; i < w && full; ++i) full = has(at(c, i, h));
        if (full) ++h;
      }
      for (int j = 0; j < h; ++j) {
        for (int i = 0; i < w; ++i) open.erase(code(at(c, i, j)));
      }
      LeafQuad q;
      q.face = f;
      for (int a = 0; a < 3; ++a) q.centre[a] = c[a];
      q.centre[a1] += (w - 1) / 2.0;
      q.centre[a2] += (h - 1) / 2.0;
      q.half1 = w / 2.0;
      q.half2 = h / 2.0;
      // The height in the crown at the quad's lowest cell and its highest.
      const double y0 = q.centre[1] - (a1 == 1 ? (w - 1) / 2.0 : a2 == 1 ? (h - 1) / 2.0 : 0.0);
      const double y1 = q.centre[1] + (a1 == 1 ? (w - 1) / 2.0 : a2 == 1 ? (h - 1) / 2.0 : 0.0);
      q.hLo = (y0 - lo) / den;
      q.hHi = (y1 - lo) / den;
      out.push_back(q);
    }
  }
  return out;
}

Model treeModel(const TreeSpecies& species, const std::string& name, const GrownTree& tree, int barkSize) {
  // Tree texels (kTreeCell a Grid cell) to model units (kModelUnits / kGrid a Grid cell).
  const int kCell = kModelUnits / kGrid;  // units a Grid cell
  const auto toUnits = [&](int v) { return static_cast<int>(std::lround(static_cast<double>(v) * kCell / kTreeCell)); };
  const TreeBoxes boxes = treeBoxes(tree);
  Model m;
  m.name = name;
  m.texture = "tree_" + species.name;
  // The trunk's root box first: on the ground, the tallest.
  std::vector<TreeBox> wood = boxes.wood;
  int root = -1;
  for (size_t i = 0; i < wood.size(); ++i) {
    if (wood[i][1] <= 0 && (root < 0 || wood[i][4] > wood[root][4])) root = static_cast<int>(i);
  }
  if (root > 0) std::rotate(wood.begin(), wood.begin() + root, wood.begin() + root + 1);
  // A face's (u, v) axes when its box runs across it, as bbmodel.js has them.
  static constexpr int kFaceAxes[6][2] = {{2, 1}, {2, 1}, {0, 2}, {0, 2}, {0, 1}, {0, 1}};
  for (const TreeBox& b : wood) {
    ModelCube c;
    for (int a = 0; a < 3; ++a) c.min[a] = toUnits(b[a]), c.max[a] = toUnits(b[a + 3]);
    // The branch's axis: across only for a limb, a box longer along x or z
    // than both other ways; anything squat (the root flare, a joint) or tied
    // grows up, as the trunk does.
    const int ex = b[3] - b[0], ey = b[4] - b[1], ez = b[5] - b[2];
    const int along = ex > ey && ex > ez ? 0 : (ez > ey && ez > ex ? 2 : 1);
    for (int d = 0; d < 6; ++d) {
      const int normal = d / 2;
      int u = kFaceAxes[d][0], v = kFaceAxes[d][1];
      if (along != normal) v = along, u = 3 - normal - along;
      // Image rows run down: up a face, v runs against y.
      c.faces[d] = ModelFace{{u, 0, 1}, {v, 0, v == 1 ? -1 : 1}, false, barkSize};
    }
    m.cubes.push_back(std::move(c));
  }
  // Where branches join, two boxes' faces can lie in one plane, facing one
  // way, and fight for depth. Only the bigger box (the earlier, if tied)
  // draws the patch they share; the other's face is drawn in pieces round it,
  // as cubes of its box showing that face alone.
  {
    const size_t n = m.cubes.size();
    std::vector<int64_t> volume(n);
    for (size_t i = 0; i < n; ++i) {
      volume[i] = 1;
      for (int a = 0; a < 3; ++a) volume[i] *= m.cubes[i].max[a] - m.cubes[i].min[a];
    }
    std::vector<ModelCube> pieces;
    using Rect = std::array<int, 4>;  // t1 lo, t2 lo, t1 hi, t2 hi
    for (size_t i = 0; i < n; ++i) {
      for (int d = 0; d < 6; ++d) {
        const int axis = d / 2, t1 = (axis + 1) % 3, t2 = (axis + 2) % 3;
        const auto plane = [&](const ModelCube& c) { return d % 2 ? c.min[axis] : c.max[axis]; };
        const ModelCube& ci = m.cubes[i];
        std::vector<Rect> rects{{ci.min[t1], ci.min[t2], ci.max[t1], ci.max[t2]}};
        bool cut = false;
        for (size_t j = 0; j < n && !rects.empty(); ++j) {
          const ModelCube& cj = m.cubes[j];
          if (j == i || plane(cj) != plane(ci) || volume[j] < volume[i] || (volume[j] == volume[i] && j > i)) continue;
          std::vector<Rect> left;
          for (const Rect& r : rects) {
            const Rect o{std::max(r[0], cj.min[t1]), std::max(r[1], cj.min[t2]), std::min(r[2], cj.max[t1]),
                         std::min(r[3], cj.max[t2])};
            if (o[0] >= o[2] || o[1] >= o[3]) {
              left.push_back(r);
              continue;
            }
            cut = true;
            if (r[0] < o[0]) left.push_back({r[0], r[1], o[0], r[3]});
            if (o[2] < r[2]) left.push_back({o[2], r[1], r[2], r[3]});
            if (r[1] < o[1]) left.push_back({o[0], r[1], o[2], o[1]});
            if (o[3] < r[3]) left.push_back({o[0], o[3], o[2], r[3]});
          }
          rects = std::move(left);
        }
        if (!cut) continue;
        for (const Rect& r : rects) {
          ModelCube p;
          p.min = ci.min, p.max = ci.max;
          p.min[t1] = r[0], p.min[t2] = r[1], p.max[t1] = r[2], p.max[t2] = r[3];
          p.faces[d] = ci.faces[d];
          pieces.push_back(std::move(p));
        }
        m.cubes[i].faces[d].reset();
      }
    }
    for (ModelCube& p : pieces) m.cubes.push_back(std::move(p));
  }
  if (!m.cubes.empty()) m.bounds.push_back({m.cubes[0].min, m.cubes[0].max});
  auto centre = [&](const TreeCell& c) { return std::array<int, 3>{c[0] * kCell, c[1] * kCell + kCell / 2, c[2] * kCell}; };
  for (const ShownLeaf& l : boxes.shown) m.leaves.push_back({centre(l.at), l.faces, static_cast<float>(l.height)});
  for (const TreeCell& c : boxes.all) m.leafCells.push_back(centre(c));
  const auto all = treeSpecies();
  for (size_t i = 0; i < all.size(); ++i) {
    if (all[i].name == species.name) m.leafSpecies = static_cast<int>(i);
  }
  return m;
}

std::optional<TreeName> parseTreeName(std::string_view name) {
  if (!name.starts_with("tree_")) return std::nullopt;
  const size_t hash = name.find('#'), at = name.find('@');
  if (hash == std::string_view::npos || at == std::string_view::npos || at < hash) return std::nullopt;
  TreeName t;
  t.species = std::string(name.substr(5, hash - 5));
  if (t.species.empty() || !std::all_of(t.species.begin(), t.species.end(), [](char c) { return std::isalpha(static_cast<unsigned char>(c)); })) {
    return std::nullopt;
  }
  const std::string_view seed = name.substr(hash + 1, at - hash - 1), age = name.substr(at + 1);
  if (seed.empty() || age.empty()) return std::nullopt;
  for (size_t i = 0; i < age.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(age[i]))) return std::nullopt;
  }
  for (size_t i = seed[0] == '-' ? 1 : 0; i < seed.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(seed[i]))) return std::nullopt;
  }
  if (std::from_chars(seed.data(), seed.data() + seed.size(), t.seed).ec != std::errc{}) return std::nullopt;
  if (std::from_chars(age.data(), age.data() + age.size(), t.age).ec != std::errc{}) return std::nullopt;
  return t;
}

std::string treeName(std::string_view species, int64_t seed, int age) {
  return std::format("tree_{}#{}@{}", species, seed, age);
}

}  // namespace bxbe
