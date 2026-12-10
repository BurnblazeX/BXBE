#include "engine/tools/editor.h"
#include "engine/world/trees.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <numbers>
#include <set>

#include "engine/console.h"
#include "engine/devui.h"
#include "engine/log.h"
#include "engine/tools/overlay.h"
#include "engine/world/ground.h"
#include "engine/world/grid.h"
#include "engine/world/materials.h"
#include "engine/common.h"
#include "engine/host.h"
#include "engine/models.h"

namespace bxbe {

namespace {

constexpr double kDragPixels = 4;      // a press that moves less is a click
constexpr size_t kMaxBoxCells = 20000;  // one fill or clear at most
constexpr int kMaxRowCells = 256;      // a drag's reach along each axis, each way, in tiles
constexpr size_t kMaxOutlined = 4000;  // parts a drag outlines one by one; past it, its box
constexpr double kEdgeOn = 0.15;       // a row's plane seen flatter than this: its end stands
constexpr double kGrow = 0.01;         // metres the outline stands off the surface
constexpr uint32_t kPlaceColour = 0x66ff88, kRemoveColour = 0xff6666;
constexpr uint32_t kExitColour = 0x55ccff, kSpawnColour = 0xffd060;  // WebBXB's
constexpr double kExitBlocks = 2, kSpawnBlocks = 1.5, kSpawnInset = 0.35;
constexpr const char* kFacingNames[4] = {"N", "E", "S", "W"};
constexpr Facing kFacings[4] = {Facing::N, Facing::E, Facing::S, Facing::W};
constexpr const char* kPlaneNames[3] = {"N-S wall", "floor", "E-W wall"};  // by normal axis

// A wall's direction from the cell a model hangs in (WebBXB FACINGS), and the
// quarter turns taking a model's north to it.
std::array<int, 2> wallDir(char wall) {
  switch (wall) {
    case 'N': return {0, -1};
    case 'E': return {1, 0};
    case 'S': return {0, 1};
    default: return {-1, 0};
  }
}
int wallYaw(char wall) { return wall == 'N' ? 0 : wall == 'W' ? 1 : wall == 'S' ? 2 : 3; }

int facingIndex(Facing f) {
  switch (f) {
    case Facing::N: return 0;
    case Facing::S: return 2;
    case Facing::W: return 3;
    default: return 1;  // E, and none (which acts as E)
  }
}

std::optional<MaterialId> findMaterial(std::string_view name) {
  for (size_t i = 0; i < materialCount(); ++i) {
    if (materialName(static_cast<MaterialId>(i)) == name) return static_cast<MaterialId>(i);
  }
  return std::nullopt;
}

int toInt(double v) { return static_cast<int>(std::lround(v)); }

// --- The cursor's outline, in world metres ---
using Segment = std::array<Vec3, 2>;

void boxEdges(Vec3 lo, Vec3 hi, std::vector<Segment>& out) {
  lo = lo - Vec3{kGrow, kGrow, kGrow};
  hi = hi + Vec3{kGrow, kGrow, kGrow};
  const Vec3 c[8] = {{lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z}, {lo.x, hi.y, lo.z},
                     {lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z}, {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}};
  static constexpr int kEdges[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
                                        {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
  for (const auto& e : kEdges) out.push_back({c[e[0]], c[e[1]]});
}

// A part's outline in a cell: its boxes, or a slope's wedge - the plane as
// it's drawn, not the staircase it's baked as.
void partEdges(const Part& part, const std::array<int, 3>& cell, std::vector<Segment>& out) {
  const Vec3 base{(cell[0] - 0.5) * kBlockMetres, (cell[1] - 0.5) * kBlockMetres, (cell[2] - 0.5) * kBlockMetres};
  const double kUnit = kBlockMetres / kTile36;
  if (!isSlope(part)) {
    for (const Box36& b : partBoxes(part)) {
      boxEdges(base + Vec3{b[0] * kUnit, b[2] * kUnit, b[4] * kUnit}, base + Vec3{b[1] * kUnit, b[3] * kUnit, b[5] * kUnit},
               out);
    }
    return;
  }
  // The wedge climbing +x (facing E), turned as partBoxes turns boxes.
  const Facing facing = partFacing(part);
  const auto P = [&](double x, double y, double z) {
    double tx = x, tz = z;
    if (facing == Facing::W) tx = 1 - x;
    if (facing == Facing::S) tx = z, tz = x;
    if (facing == Facing::N) tx = z, tz = 1 - x;
    return base + Vec3{tx * kBlockMetres, y * kBlockMetres, tz * kBlockMetres};
  };
  const auto span = partSpan(part);
  const double lo = span[0] / static_cast<double>(kTile36), hi = span[1] / static_cast<double>(kTile36);
  const double prof[4][2] = {{0, lo}, {1, lo}, {1, hi}, {0, lo}};
  const auto seg = [&](const Vec3& p, const Vec3& q) {
    if (std::abs(p.x - q.x) + std::abs(p.y - q.y) + std::abs(p.z - q.z) > 1e-6) out.push_back({p, q});
  };
  for (int i = 0; i < 4; ++i) {
    const double x0 = prof[i][0], y0 = prof[i][1], x1 = prof[(i + 1) % 4][0], y1 = prof[(i + 1) % 4][1];
    seg(P(x0, y0, 0), P(x1, y1, 0));
    seg(P(x0, y0, 1), P(x1, y1, 1));
    seg(P(x0, y0, 0), P(x0, y0, 1));
  }
}

void cubeEdges(const std::vector<ModelCube>& cubes, std::vector<Segment>& out) {
  for (const ModelCube& c : cubes) {
    if (c.light) continue;
    boxEdges(Vec3{c.min[0] * kModelTexelMetres, c.min[1] * kModelTexelMetres, c.min[2] * kModelTexelMetres},
             Vec3{c.max[0] * kModelTexelMetres, c.max[1] * kModelTexelMetres, c.max[2] * kModelTexelMetres}, out);
  }
}

// The room over ground cells c (x0, y0, z0, x1, y1, z1), h blocks tall,
// inset by `inset` of a block each side: an exit, a spawn's post, a tree's trunk.
void standingEdges(const std::array<int, 6>& c, double h, double inset, std::vector<Segment>& out) {
  boxEdges(Vec3{(c[0] - 0.5 + inset) * kBlockMetres, (c[1] + 0.5) * kBlockMetres, (c[2] - 0.5 + inset) * kBlockMetres},
           Vec3{(c[3] + 0.5 - inset) * kBlockMetres, (c[4] + 0.5 + h) * kBlockMetres, (c[5] + 0.5 - inset) * kBlockMetres},
           out);
}
std::array<int, 6> cellBox(const std::array<int, 3>& c) { return {c[0], c[1], c[2], c[0], c[1], c[2]}; }

std::string cellText(const std::array<int, 3>& c) { return std::format("{} {} {}", c[0], c[1], c[2]); }

// "5 x 3 = 15" for the cells a to b along axes.
std::string sizeText(const std::array<int, 3>& a, const std::array<int, 3>& b, const std::vector<int>& axes) {
  std::vector<int> n;
  for (int i : axes) n.push_back(std::abs(b[i] - a[i]) + 1);
  int total = 1, many = 0;
  std::string text;
  for (size_t i = 0; i < n.size(); ++i) {
    total *= n[i];
    many += n[i] > 1;
    text += (i ? " x " : "") + std::to_string(n[i]);
  }
  return many > 1 ? std::format("{} = {}", text, total) : text;
}

int floorDiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
// World Grid cells (tile x kGrid + cell) and metres.
double gridOf(double m) { return (m / kBlockMetres + 0.5) * kGrid; }
double metresOf(double g) { return (g / kGrid - 0.5) * kBlockMetres; }
void gridBoxEdges(const std::array<int, 3>& lo, const std::array<int, 3>& hi, std::vector<Segment>& out) {
  boxEdges(Vec3{metresOf(lo[0]), metresOf(lo[1]), metresOf(lo[2])}, Vec3{metresOf(hi[0]), metresOf(hi[1]), metresOf(hi[2])},
           out);
}

}  // namespace

Editor::Editor(Host& host, World& world, ModelSet& models, const CameraRig& rig)
    : host_(host), world_(world), models_(models), rig_(rig) {
  part_.material = 0;  // the first material, as WebBXB's palette starts
  addCommands(host.console);
}

void Editor::set(bool on) {
  if (on && !on_) {  // from where the camera is, as it sees
    fly.lookFrom(rig_.eye(), rig_.pivot);
    fly.fov = rig_.fov;
  }
  if (!on) {
    looking = false;  // the frame lets the mouse go
    drag_.reset();
    hover_.reset();
  }
  on_ = on;
}

void Editor::zoneLoaded() {
  history_.clear();
  drag_.reset();
  hover_.reset();
}

// --- Targets ---

std::pair<double, double> Editor::windowPoint(float x, float y) const {
  int ww = 0, wh = 0;
  if (host_.window) SDL_GetWindowSize(host_.window, &ww, &wh);
  return {ww > 0 ? x / ww : 0.5, wh > 0 ? y / wh : 0.5};
}

Vec3 Editor::rayThrough(double sx, double sy) const {
  const auto [w, h] = host_.targetSize();
  return fly.rayThrough(sx * 2 - 1, 1 - sy * 2, h ? static_cast<double>(w) / h : 1.0);
}

std::optional<Editor::Target> Editor::targetAt(double sx, double sy) {
  const auto hit = raycastWorld(world_, &models_.placements(), fly.position, rayThrough(sx, sy));
  if (!hit) return std::nullopt;
  Target t;
  t.hit = *hit;
  const double p[3] = {hit->point.x, hit->point.y, hit->point.z};
  for (int a = 0; a < 3; ++a) {
    // The Grid cell against the face: the point nudged off it.
    const double q = p[a] / kBlockMetres + hit->normal[a] * 0.01;
    t.gcell[a] = toInt(q);
    t.gat[a] = std::clamp(static_cast<int>(std::floor((q - t.gcell[a] + 0.5) * kGrid)), 0, kGrid - 1);
    // Beside a block: the next cell along the face. Beside a model: the cell the point is in, nudged off.
    t.place[a] = hit->model >= 0 ? toInt((p[a] + hit->normal[a] * 0.01) / kBlockMetres) : t.key()[a] + hit->normal[a];
  }
  return t;
}

const ModelOccupancy& Editor::occupancy() {
  if (occupancyRevision_ != models_.placements().revision) {
    occupancy_.build(models_.placements());
    occupancyRevision_ = models_.placements().revision;
  }
  return occupancy_;
}

Part Editor::selectedPart(const std::array<int, 3>& g) const {
  Part p = part_;
  p.facing = kFacings[facing_];
  p.at = 0;
  p.at = static_cast<uint8_t>(gridAt(p, g));
  return p;
}

// The tile a part goes in, and the block it makes there: the Grid cell
// against the face, or - full there, or no room - the tile across the face,
// at its near side.
std::optional<Editor::Plan> Editor::blockPlan(const Target& t) {
  std::vector<std::pair<std::array<int, 3>, std::array<int, 3>>> tries = {{t.gcell, t.gat}};
  std::array<int, 3> g = t.gat;
  for (int a = 0; a < 3; ++a) g[a] = t.hit.normal[a] > 0 ? 0 : t.hit.normal[a] < 0 ? kGrid - 1 : g[a];
  if (t.place != t.gcell) tries.push_back({t.place, g});
  for (const auto& [cell, at] : tries) {
    if (cell[1] < kYMin || cell[1] > kYMax) continue;
    const Part part = selectedPart(at);
    const auto block = withPart(world_.rawBlock(cell[0], cell[1], cell[2]), part, occupancy().tileCells(cell[0], cell[1], cell[2]));
    if (!block) continue;
    Plan p;
    p.cell = cell;
    p.part = part;
    p.block = *block;
    return p;
  }
  return std::nullopt;
}

std::optional<Editor::Plan> Editor::plan(const Target& t) {
  if (t.hit.model >= 0) return std::nullopt;
  if (kind_ == Kind::Block) return blockPlan(t);
  if (marking()) return std::nullopt;
  const Model* model = models_.library().find(model_);
  bool tree = false;
  if (!model) {  // a tree (tree_<species>#<seed>@<age>): its species' bark (no cubes) stands in; it's grown once placed
    if (const auto name = parseTreeName(model_)) {
      const auto it = models_.library().trees().find("tree_" + name->species);
      if (it != models_.library().trees().end()) model = &it->second, tree = true;
    }
  }
  if (!model) return std::nullopt;
  const auto [nx, ny, nz] = t.hit.normal;
  const auto [gx, gy, gz] = t.gat;
  Plan p;
  p.model = true;
  if (tree) {  // on a top face only, in its block's middle column (trees.h)
    if (ny <= 0) return std::nullopt;
    p.cell = t.key();
    p.yaw = facing_;
    p.n = modelCentre();
    return p;
  }
  if (ny > 0) {
    // On a top face: stands on that block, in the Grid column under the cursor.
    const auto k = t.key();
    p.cell = k;
    p.n = cellAt(gx, 0, gz);
    p.yaw = facing_;
    p.placed = placeModel(*model, standOrigin(world_, k[0], k[1], k[2], p.n), p.yaw);
  } else if (ny == 0) {
    // On a side face: hangs in the cell in front of it, north to the wall.
    const char wall = nx > 0 ? 'W' : nx < 0 ? 'E' : nz > 0 ? 'N' : 'S';
    const auto c = t.place;
    const auto d = wallDir(wall);
    if (!world_.block(c[0] + d[0], c[1], c[2] + d[1])) return std::nullopt;
    p.cell = c;
    p.wall = wall;
    p.n = cellAt(gx, gy, gz);
    p.yaw = wallYaw(wall);
    p.placed = placeModel(*model, wallOrigin(c[0], c[1], c[2], wall, p.n), p.yaw);
  } else {
    return std::nullopt;
  }
  if (!occupancy().fits(world_, p.placed.cubes)) return std::nullopt;
  return p;
}

// The start's part (placing: what a click would place; clearing: the part
// hit) sets the drag's Grid: copies step by its size.
bool Editor::dragBegin(Drag& d) {
  d.grid = false;
  if (!d.start || d.start->hit.model >= 0 || marking()) return false;
  std::array<int, 3> tile;
  if (d.removing()) {
    tile = d.start->key();
    const Block* b = world_.rawBlock(tile[0], tile[1], tile[2]);
    if (!b) return false;
    d.part = b->parts[std::clamp(d.start->hit.part, 0, b->count - 1)];
  } else {
    if (kind_ != Kind::Block) return false;
    const auto p = blockPlan(*d.start);
    if (!p) return false;
    tile = p->cell;
    d.part = p->part;
  }
  const auto box = partGridBox(d.part);
  for (int a = 0; a < 3; ++a) {
    const int lo = box[2 * a], size = box[2 * a + 1] - lo;
    d.origin[a] = tile[a] * kGrid + lo;
    d.size[a] = size;
    d.step[a] = size > 0 && kGrid % size == 0 && lo % size == 0 ? size : kGrid;
  }
  d.grid = true;
  return true;
}

// The copy whose step holds Grid cell g.
std::array<int, 3> Editor::dragSteps(const Drag& d, const std::array<int, 3>& g) const {
  std::array<int, 3> n;
  for (int a = 0; a < 3; ++a) {
    const int reach = kMaxRowCells * kGrid / d.step[a];
    n[a] = std::clamp(floorDiv(g[a] - d.origin[a], d.step[a]), -reach, reach);
  }
  return n;
}

// The Grid cell a target stands for: placing, where a click would put its
// part (else the cell against the face); clearing, the cell hit.
std::array<int, 3> Editor::dragCell(const Drag& d, const Target& t) {
  if (!d.removing()) {
    if (const auto p = blockPlan(t)) {
      const auto box = partGridBox(p->part);
      return {p->cell[0] * kGrid + box[0], p->cell[1] * kGrid + box[2], p->cell[2] * kGrid + box[4]};
    }
  }
  const double s = d.removing() ? -0.01 : 0.01;
  const double p[3] = {t.hit.point.x, t.hit.point.y, t.hit.point.z};
  std::array<int, 3> g;
  for (int a = 0; a < 3; ++a) g[a] = static_cast<int>(std::floor(gridOf(p[a] + t.hit.normal[a] * s)));
  return g;
}

// A drag fills a rectangle in a plane through the part it starts with: first
// the plane of the face it started on - a floor from the ground, a wall from
// a wall - and R turns it to the next of the three. The rectangle runs out
// to where the cursor's ray meets the plane; one copy wide, it's a row. A
// plane seen nearly edge-on gives no answer, and the last end stands.
void Editor::dragTo(Drag& d, double sx, double sy) {
  const auto& normal = d.start->hit.normal;
  int na = -1;
  for (int a = 0; a < 3; ++a) {
    if (normal[a] != 0) na = a;
  }
  if (d.plane < 0) d.plane = na < 0 ? 1 : na;
  const int c = d.plane;
  int k = 0;
  for (int a : {0, 2, 1}) {
    if (a != c) d.axes[k++] = a;
  }
  const Vec3 dir = rayThrough(sx, sy);
  const double o[3] = {fly.position.x, fly.position.y, fly.position.z}, v[3] = {dir.x, dir.y, dir.z};
  const double hp[3] = {d.start->hit.point.x, d.start->hit.point.y, d.start->hit.point.z};
  // On the face itself when it's the face's plane, so the rectangle stays
  // under the cursor; through the start part's middle otherwise.
  const double plane = c == na ? hp[c] : metresOf(d.origin[c] + d.size[c] * 0.5);
  const double t = std::abs(v[c]) < kEdgeOn ? -1 : (plane - o[c]) / v[c];
  if (t <= 0) {
    if (!d.end) d.end = std::array<int, 3>{};
    return;
  }
  std::array<int, 3> g = d.origin;
  for (int a : d.axes) g[a] = static_cast<int>(std::floor(gridOf(o[a] + t * v[a])));
  d.end = dragSteps(d, g);
  (*d.end)[c] = 0;
}

// Placing: the start part copied at each step, into each tile as it packs
// (block.h partTakenCells), skipped where it doesn't fit. Clearing: every
// part with a Grid cell in the copies' box.
Editor::DragPlan Editor::dragPlan(const Drag& d) {
  DragPlan out;
  if (!d.grid || !d.end) return out;
  std::array<int, 3> nlo, nhi;
  out.copies = 1;
  for (int a = 0; a < 3; ++a) {
    nlo[a] = std::min(0, (*d.end)[a]);
    nhi[a] = std::max(0, (*d.end)[a]);
    out.copies *= static_cast<size_t>(nhi[a] - nlo[a] + 1);
    out.lo[a] = d.origin[a] + nlo[a] * d.step[a];
    out.hi[a] = d.origin[a] + nhi[a] * d.step[a] + d.size[a];
  }
  if (out.copies > kMaxBoxCells) {
    out.tooBig = true;
    return out;
  }
  std::map<std::array<int, 3>, std::optional<Block>> tiles;
  if (!d.removing()) {
    const auto box = partGridBox(d.part);
    const auto at = atCell(d.part.at);
    for (int nx = nlo[0]; nx <= nhi[0]; ++nx) {
      for (int ny = nlo[1]; ny <= nhi[1]; ++ny) {
        for (int nz = nlo[2]; nz <= nhi[2]; ++nz) {
          const int n[3] = {nx, ny, nz};
          std::array<int, 3> tile, cell;
          bool fits = true;
          for (int a = 0; a < 3; ++a) {
            const int g = d.origin[a] + n[a] * d.step[a];
            tile[a] = floorDiv(g, kGrid);
            const int in = g - tile[a] * kGrid;
            cell[a] = at[a] + in - box[2 * a];
            fits = fits && in + d.size[a] <= kGrid && cell[a] >= 0 && cell[a] < kGrid;
          }
          if (!fits || tile[1] < kYMin || tile[1] > kYMax) continue;
          Part part = d.part;
          part.at = static_cast<uint8_t>(cellAt(cell[0], cell[1], cell[2]));
          const auto it = tiles.find(tile);
          const Block* was = it == tiles.end() ? world_.rawBlock(tile[0], tile[1], tile[2]) : it->second ? &*it->second : nullptr;
          auto block = withPart(was, part, occupancy().tileCells(tile[0], tile[1], tile[2]));
          if (!block) continue;
          tiles[tile] = std::move(*block);
          out.parts.push_back({tile, part});
        }
      }
    }
  } else {
    std::array<int, 3> tlo, thi;
    for (int a = 0; a < 3; ++a) tlo[a] = floorDiv(out.lo[a], kGrid), thi[a] = floorDiv(out.hi[a] - 1, kGrid);
    for (int x = tlo[0]; x <= thi[0]; ++x) {
      for (int y = tlo[1]; y <= thi[1]; ++y) {
        for (int z = tlo[2]; z <= thi[2]; ++z) {
          const Block* b = world_.rawBlock(x, y, z);
          if (!b) continue;
          const std::array<int, 3> tile{x, y, z};
          std::vector<Part> keep;
          for (const Part& p : b->view()) {
            const GridCells taken = partTakenCells(p);
            bool cut = false;
            for (int i = 0; i < kGrid * kGrid * kGrid && !cut; ++i) {
              if (!taken.test(static_cast<size_t>(i))) continue;
              const auto c = atCell(i);
              cut = true;
              for (int a = 0; a < 3; ++a) {
                const int g = tile[a] * kGrid + c[a];
                cut = cut && g >= out.lo[a] && g < out.hi[a];
              }
            }
            if (cut) {
              out.parts.push_back({tile, p});
            } else {
              keep.push_back(p);
            }
          }
          if (keep.size() == b->count) continue;
          tiles[tile] = keep.empty() ? std::nullopt : std::optional<Block>(makeBlock(keep));
        }
      }
    }
  }
  out.tiles.assign(tiles.begin(), tiles.end());
  return out;
}

const Editor::DragPlan& Editor::heldPlan() {
  if (!heldPlan_ || heldEnd_ != *drag_->end) {
    heldPlan_ = dragPlan(*drag_);
    heldEnd_ = *drag_->end;
  }
  return *heldPlan_;
}

size_t Editor::applyDrag(const DragPlan& plan, bool removing) {
  for (const auto& [c, block] : plan.tiles) {
    const double top = world_.rawBlock(c[0], c[1], c[2]) ? surfaceLevel(world_, c[0], c[1], c[2]) : 0;
    if (!history_.set(world_, c[0], c[1], c[2], block)) continue;
    if (removing && (!block || surfaceLevel(world_, c[0], c[1], c[2]) != top)) removeModelsOn(c);
  }
  return plan.parts.size();
}

// --- Edits ---

void Editor::beginEdit(std::string what) {
  history_.begin(std::move(what));
  rows_ = world_.models.isArray() ? world_.models.asArray() : JsonValue::Array{};
  rowsChanged_ = false;
}

size_t Editor::endEdit() {
  if (rowsChanged_) history_.setModels(world_, std::move(rows_));
  rows_.clear();
  const size_t n = history_.commit();
  if (n) models_.place();
  return n;
}

void Editor::removeModelsOn(const std::array<int, 3>& c) {
  const size_t before = rows_.size();
  std::erase_if(rows_, [&](const JsonValue& row) {
    if (!row.isArray() || row.asArray().size() < 5) return false;
    const auto& r = row.asArray();
    if (!r[1].isNumber() || !r[2].isNumber() || !r[3].isNumber()) return false;
    std::array<int, 3> at{toInt(r[1].asNumber()), toInt(r[2].asNumber()), toInt(r[3].asNumber())};
    if (r.size() >= 6 && r[5].isString() && !r[5].asString().empty()) {  // hung: on the wall beside its cell
      const auto d = wallDir(r[5].asString()[0]);
      at[0] += d[0], at[2] += d[1];
    }
    return at == c;
  });
  rowsChanged_ = rowsChanged_ || rows_.size() != before;
}

bool Editor::removeBlockAt(const std::array<int, 3>& c) {
  if (!world_.rawBlock(c[0], c[1], c[2])) return false;
  removeModelsOn(c);
  return history_.set(world_, c[0], c[1], c[2], std::nullopt);
}

// Only the part under the cursor goes; models on the tile go when its top drops.
bool Editor::removePart(const std::array<int, 3>& c, int i) {
  const Block* block = world_.rawBlock(c[0], c[1], c[2]);
  if (!block) return false;
  const auto rest = withoutPart(*block, i);
  if (!rest) return removeBlockAt(c);
  const double top = surfaceLevel(world_, c[0], c[1], c[2]);
  history_.set(world_, c[0], c[1], c[2], rest);
  if (surfaceLevel(world_, c[0], c[1], c[2]) != top) removeModelsOn(c);
  return true;
}

bool Editor::placeAt(const Target& t) {
  const auto p = plan(t);
  if (!p) return false;
  if (!p->model) return history_.set(world_, p->cell[0], p->cell[1], p->cell[2], p->block);
  JsonValue row = p->wall ? JsonValue::array({model_, p->cell[0], p->cell[1], p->cell[2], 0, std::string(1, *p->wall)})
                          : JsonValue::array({model_, p->cell[0], p->cell[1], p->cell[2], p->yaw});
  if (p->n != modelCentre()) {  // the Grid cell only when it isn't the middle (WebBXB serializeLevel)
    if (!p->wall) row.push(nullptr);
    row.push(p->n);
  }
  rows_.push_back(std::move(row));
  rowsChanged_ = true;
  return true;
}

bool Editor::removeAt(const Target& t) {
  if (t.hit.model >= 0) {
    const size_t row = models_.placements().placed[t.hit.model].row;
    if (row >= rows_.size()) return false;
    rows_.erase(rows_.begin() + static_cast<std::ptrdiff_t>(row));
    rowsChanged_ = true;
    return true;
  }
  return removePart(t.key(), std::max(t.hit.part, 0));
}

// --- The mouse ---

void Editor::press(int button, double sx, double sy, bool shift) {
  pointer_ = {sx, sy};
  Drag d;
  d.button = button;
  d.sx = sx, d.sy = sy;
  d.shift = shift;
  d.erase = erase_ && button == SDL_BUTTON_LEFT;
  if (shift || button == SDL_BUTTON_LEFT) d.start = targetAt(sx, sy);
  if (dragBegin(d) && shift) d.end = std::array<int, 3>{};  // a box of one till it moves
  drag_ = d;
  heldPlan_.reset();
}

void Editor::moveTo(double sx, double sy, bool moved) {
  pointer_ = {sx, sy};
  if (!drag_) return;
  Drag& d = *drag_;
  d.moved = d.moved || moved;
  if (!d.moved || !d.grid) return;
  if (!d.shift) {
    if (d.button == SDL_BUTTON_LEFT) dragTo(d, sx, sy);
  } else if (const auto t = targetAt(sx, sy)) {
    d.end = dragSteps(d, dragCell(d, *t));
  }
}

void Editor::release(int button, double sx, double sy) {
  pointer_ = {sx, sy};
  auto taken = std::exchange(drag_, std::nullopt);
  if (!taken || taken->button != button) return;
  status_.clear();
  Drag& d = *taken;
  const auto target = targetAt(sx, sy);
  const bool left = button == SDL_BUTTON_LEFT;
  if (markerRelease(d, target)) return;
  if (d.grid && d.shift && target) d.end = dragSteps(d, dragCell(d, *target));
  std::string what;
  size_t n = 0;
  if (d.grid && d.end && (d.moved || d.shift)) {
    const DragPlan plan = dragPlan(d);
    if (plan.tooBig) {
      status_ = std::format("{} copies is over the {} limit", plan.copies, kMaxBoxCells);
      return;
    }
    beginEdit(d.removing() ? "clear" : d.shift ? "fill" : "place a row");
    n = applyDrag(plan, d.removing());
    what = std::format("{} {} part{}", d.removing() ? "cleared" : "placed", n, n == 1 ? "" : "s");
  } else if (!d.moved && !d.shift && target) {
    const bool placing = left && !d.erase;
    beginEdit(placing ? "place" : "remove");
    n = placing ? placeAt(*target) : removeAt(*target);
    what = placing ? "placed" : "removed";
    if (!n) what = placing ? "nothing fits there" : "nothing to remove";
  } else {
    return;
  }
  if (endEdit()) {
    status_ = what;
  } else if (status_.empty()) {  // not over a box's limit
    status_ = what.starts_with("nothing") ? what : "no change";
  }
}

// --- Markers: exits and spawns, in the zone's header ---

std::optional<std::array<int, 3>> Editor::groundOf(const std::optional<Target>& t) const {
  if (!t || t->hit.normal[1] <= 0) return std::nullopt;
  if (t->hit.model < 0) return t->key();
  const PlacedModel& p = models_.placements().placed[t->hit.model];
  if (p.wall) return std::nullopt;
  return p.block;  // a carpet in a doorway: the block it's on
}

void Editor::placeExit(const std::array<int, 6>& cells) {
  const std::string target = exitTarget_.data(), spawn = exitSpawn_[0] ? exitSpawn_.data() : "start";
  if (target.empty()) {
    status_ = "name the zone this exit leads to (Markers)";
    return;
  }
  // One exit a cell: a new one replaces any it overlaps.
  std::vector<Exit> exits = exitsWithout(world_.exits, cells);
  exits.push_back({cells, target, spawn});
  history_.begin("exit");
  history_.setMarkers(world_, world_.spawns, std::move(exits));
  history_.commit();
  status_ = std::format("exit to {} ({}) - Ctrl+S to save", target, spawn);
}

void Editor::placeSpawn(const std::array<int, 3>& cell) {
  const std::string name = spawnName_[0] ? spawnName_.data() : "start";
  std::vector<Spawn> spawns = world_.spawns;
  const auto it = std::find_if(spawns.begin(), spawns.end(), [&](const Spawn& s) { return s.name == name; });
  if (it != spawns.end()) it->at = cell;
  else spawns.push_back({name, cell});
  history_.begin("spawn");
  history_.setMarkers(world_, std::move(spawns), world_.exits);
  status_ = history_.commit() ? std::format("spawn {} at {} - Ctrl+S to save", name, cellText(cell))
                              : std::format("spawn {} is there already", name);
}

void Editor::removeMarkersAt(const std::array<int, 3>& cell) {
  std::vector<Exit> exits = exitsWithout(world_.exits, cellBox(cell));
  std::vector<Spawn> spawns = world_.spawns;
  std::erase_if(spawns, [&](const Spawn& s) { return s.at == cell; });
  const size_t n = world_.exits.size() - exits.size() + world_.spawns.size() - spawns.size();
  history_.begin("remove markers");
  history_.setMarkers(world_, std::move(spawns), std::move(exits));
  history_.commit();
  status_ = n ? std::format("removed {} marker{} - Ctrl+S to save", n, n > 1 ? "s" : "") : "no exit or spawn on that cell";
}

// A marker click or drag, on release: true when it was one.
bool Editor::markerRelease(const Drag& d, const std::optional<Target>& target) {
  if (!marking()) return false;
  const bool left = d.button == SDL_BUTTON_LEFT;
  const bool box = d.shift && left && !d.erase && kind_ == Kind::Exit;
  if (d.moved && !box) return true;
  const auto g = groundOf(target);
  if (!g) {
    status_ = "exits and spawns go on a top face";
    return true;
  }
  if (!left || d.erase) {
    removeMarkersAt(*g);
  } else if (kind_ == Kind::Spawn) {
    placeSpawn(*g);
  } else {
    const auto from = box && d.start ? groundOf(d.start) : std::nullopt;
    placeExit(from ? exitBox(*from, *g) : cellBox(*g));
  }
  return true;
}

std::vector<std::string> Editor::zoneNames() const {
  std::set<std::string> names;
  for (const auto& dir : {host_.levelsDir, host_.programDir / "levels"}) {
    if (dir.empty()) continue;
    std::error_code ec;
    for (auto it = std::filesystem::directory_iterator(dir, ec); !ec && it != std::filesystem::directory_iterator();
         it.increment(ec)) {
      const auto ext = it->path().extension();
      if (it->is_regular_file() && (ext == ".bxz" || ext == ".json")) names.insert(it->path().stem().string());
    }
  }
  return {names.begin(), names.end()};
}

void Editor::pickUp(const std::optional<Target>& t) {
  if (!t) {
    status_ = "nothing there to pick up";
    return;
  }
  if (t->hit.model >= 0) {
    const PlacedModel& p = models_.placements().placed[t->hit.model];
    kind_ = Kind::Model;
    model_ = p.name;
    if (!p.wall) facing_ = ((p.yaw % 4) + 4) % 4;
  } else if (const Block* b = world_.rawBlock(t->hit.block.x, t->hit.block.y, t->hit.block.z)) {
    const Part& p = b->parts[std::clamp(t->hit.part, 0, b->count - 1)];
    kind_ = Kind::Block;
    part_ = p;
    part_.at = 0;
    facing_ = facingIndex(p.facing);
  }
  status_ = "picked up " + selectionText();
}

void Editor::cycleModelState(const std::optional<Target>& t) {
  if (!t || t->hit.model < 0) {
    status_ = "Shift+F: point at a placed model";
    return;
  }
  const PlacedModel& p = models_.placements().placed[t->hit.model];
  const std::string next = nextModelState(models_.library(), p.name);
  const Model* model = models_.library().find(next);
  if (next == p.name || !model) {
    status_ = p.name + " has one state";
    return;
  }
  if (!occupancy().fits(world_, placeModel(*model, p.origin, p.yaw).cubes, t->hit.model)) {
    status_ = next + " doesn't fit here";
    return;
  }
  beginEdit("model state");
  if (p.row < rows_.size() && rows_[p.row].isArray()) {
    JsonValue::Array row = rows_[p.row].asArray();
    row[0] = next;
    rows_[p.row] = JsonValue::array(std::move(row));
    rowsChanged_ = true;
  }
  status_ = endEdit() ? next : "no change";
}

void Editor::cycleSelectionState() {
  if (marking()) {
    status_ = "markers have no states";
    return;
  }
  if (kind_ == Kind::Block) {
    const Shape s = partShape(part_);
    if (stateCount(s) <= 1) {
      status_ = std::format("{} has one state", shapeName(s));
      return;
    }
    part_.shape = s;
    part_.state = static_cast<uint8_t>(nextShapeState(s, partState(part_)));
  } else {
    const std::string next = nextModelState(models_.library(), model_);
    if (next == model_) {
      status_ = model_ + " has one state";
      return;
    }
    model_ = next;
  }
  status_ = selectionText();
}

void Editor::rotateSelection() {
  if (kind_ == Kind::Block && partShape(part_) == Shape::Segment) {
    // Along x (E, W) -> along z (N, S) -> upright -> along x.
    if (part_.state == kSegmentUpright) {
      part_.state = 0;
      facing_ = 1;
    } else if (facing_ == 1 || facing_ == 3) {
      facing_ = 2;
    } else {
      part_.state = kSegmentUpright;
    }
  } else {
    facing_ = (facing_ + 1) % 4;
  }
  status_ = selectionText();
}

void Editor::undo() {
  const auto what = history_.undo(world_);
  if (what) models_.place();
  status_ = what ? "undid " + *what : "nothing to undo";
}

void Editor::redo() {
  const auto what = history_.redo(world_);
  if (what) models_.place();
  status_ = what ? "redid " + *what : "nothing to redo";
}

void Editor::save() {
  const CommandOutput out = host_.console.exec("save", false);
  status_ = out.lines.empty() ? "saved" : out.lines.back().text;
}

// --- Events and the frame ---

void Editor::handleEvent(const SDL_Event& e) {
  DevUi& devui = host_.devui;
  switch (e.type) {
    case SDL_EVENT_MOUSE_BUTTON_DOWN: {
      if (devui.wantsMouse()) break;
      const auto [sx, sy] = windowPoint(e.button.x, e.button.y);
      pressPx_ = {e.button.x, e.button.y};
      if (e.button.button == SDL_BUTTON_MIDDLE) pickUp(targetAt(sx, sy));
      if (e.button.button == SDL_BUTTON_LEFT || e.button.button == SDL_BUTTON_RIGHT) {
        press(e.button.button, sx, sy, (SDL_GetModState() & SDL_KMOD_SHIFT) != 0);
      }
      break;
    }
    case SDL_EVENT_MOUSE_MOTION: {
      const bool moved = std::hypot(e.motion.x - pressPx_.first, e.motion.y - pressPx_.second) > kDragPixels;
      if (drag_ && drag_->button == SDL_BUTTON_RIGHT && !drag_->shift && (moved || looking)) {
        // A right drag looks round.
        if (!looking) {
          looking = true;
          SDL_SetWindowRelativeMouseMode(host_.window, true);
        }
        fly.look(-e.motion.xrel * kFlyLookPerPixel, -e.motion.yrel * kFlyLookPerPixel);
        break;
      }
      const auto [sx, sy] = windowPoint(e.motion.x, e.motion.y);
      moveTo(sx, sy, moved);
      break;
    }
    case SDL_EVENT_MOUSE_BUTTON_UP: {
      if (looking && e.button.button == SDL_BUTTON_RIGHT) {
        looking = false;
        SDL_SetWindowRelativeMouseMode(host_.window, false);
        drag_.reset();
        break;
      }
      const auto [sx, sy] = windowPoint(e.button.x, e.button.y);
      release(e.button.button, sx, sy);
      break;
    }
    case SDL_EVENT_MOUSE_WHEEL:
      if (!devui.wantsMouse()) fly.speed = std::clamp(fly.speed * std::pow(1.25, e.wheel.y), 1.0, 200.0);
      break;
    case SDL_EVENT_KEY_DOWN: {
      if (e.key.repeat || devui.wantsKeyboard()) break;
      const bool ctrl = (e.key.mod & SDL_KMOD_CTRL) != 0, shift = (e.key.mod & SDL_KMOD_SHIFT) != 0;
      const SDL_Scancode k = e.key.scancode;
      if (ctrl) {
        if (k == SDL_SCANCODE_S) save();
        if (k == SDL_SCANCODE_Z) shift ? redo() : undo();
        if (k == SDL_SCANCODE_Y) redo();
        break;
      }
      if (k == SDL_SCANCODE_R && drag_ && drag_->end && !drag_->shift) {
        drag_->plane = (drag_->plane + 1) % 3;
        dragTo(*drag_, pointer_.first, pointer_.second);
      } else if (k == SDL_SCANCODE_R) {
        rotateSelection();
      }
      if (k == SDL_SCANCODE_X) {
        erase_ = !erase_;
        status_ = erase_ ? "eraser on: the left button removes, a drag clears (X: off)" : "eraser off";
      }
      if (k == SDL_SCANCODE_Q) facing_ = (facing_ + 3) % 4;
      if (k == SDL_SCANCODE_E) facing_ = (facing_ + 1) % 4;
      if (k == SDL_SCANCODE_F) shift ? cycleModelState(hover_) : cycleSelectionState();
      break;
    }
    default: break;
  }
}

void Editor::update(double dt) {
  if (!on_) return;
  DevUi& devui = host_.devui;
  if (host_.windowed && !devui.wantsKeyboard()) {
    const bool* k = SDL_GetKeyboardState(nullptr);
    fly.fly(dt, k[SDL_SCANCODE_W] - k[SDL_SCANCODE_S], k[SDL_SCANCODE_D] - k[SDL_SCANCODE_A],
            k[SDL_SCANCODE_SPACE] - (k[SDL_SCANCODE_C] || k[SDL_SCANCODE_LCTRL]),
            k[SDL_SCANCODE_LSHIFT] || k[SDL_SCANCODE_RSHIFT]);
  }
  if (host_.windowed && !looking && !(drag_ && scripted_)) {  // a console's held drag keeps its pointer
    float mx = 0, my = 0;
    SDL_GetMouseState(&mx, &my);
    pointer_ = windowPoint(mx, my);
  }
  const bool overUi = host_.windowed && devui.wantsMouse();
  hover_ = looking || overUi ? std::nullopt : targetAt(pointer_.first, pointer_.second);
  // The camera may have moved under a held row.
  if (drag_ && drag_->moved && drag_->end && !drag_->shift) dragTo(*drag_, pointer_.first, pointer_.second);
}

void Editor::drawUi() {
  if (!on_ || !host_.windowed) return;
  DevUi& devui = host_.devui;
  int ww = 0, wh = 0;
  SDL_GetWindowSize(host_.window, &ww, &wh);
  const auto [w, h] = host_.targetSize();
  const Mat4 vp = fly.viewProjection(h ? static_cast<double>(w) / h : 1.0);
  const auto draw = [&](const std::vector<Segment>& segs, uint32_t colour) {
    if (!segs.empty()) devui.drawOverlayLines(projectLines(vp, segs, static_cast<float>(ww), static_cast<float>(wh)), colour);
  };

  // The zone's markers: exits, and spawns as posts with their names.
  std::vector<Segment> exits, spawns;
  for (const Exit& e : world_.exits) standingEdges(e.cells, kExitBlocks, 0, exits);
  for (const Spawn& s : world_.spawns) {
    standingEdges(cellBox(s.at), kSpawnBlocks, kSpawnInset, spawns);
    const Vec3 top{s.at[0] * kBlockMetres, (s.at[1] + 0.5 + kSpawnBlocks) * kBlockMetres, s.at[2] * kBlockMetres};
    const auto at = projectLines(vp, {{top, top}}, static_cast<float>(ww), static_cast<float>(wh));
    if (!at.empty()) devui.drawOverlayText(at[0][0] + 4, at[0][1] - 18, s.name);
  }
  draw(exits, kExitColour);
  draw(spawns, kSpawnColour);

  // The cursor: the outline of what a click would do.
  std::vector<Segment> segs;
  uint32_t colour = kPlaceColour;
  std::string label;
  const Drag* d = drag_ ? &*drag_ : nullptr;
  if (marking()) {
    // The cell, or the box of cells a Shift drag makes an exit of.
    const bool exit = kind_ == Kind::Exit;
    const bool removing = d ? d->button == SDL_BUTTON_RIGHT || d->erase : erase_;
    if (const auto g = groundOf(hover_)) {
      const auto from = d && d->shift && exit && !removing ? groundOf(d->start) : std::nullopt;
      const auto box = from ? exitBox(*from, *g) : cellBox(*g);
      standingEdges(box, exit ? kExitBlocks : kSpawnBlocks, exit || removing ? 0 : kSpawnInset, segs);
      if (from) label = sizeText({box[0], box[1], box[2]}, {box[3], box[4], box[5]}, {0, 2});
    }
    colour = removing ? kRemoveColour : exit ? kExitColour : kSpawnColour;
  } else if (d && d->grid && d->end) {
    // Every part the drag places or clears; past kMaxOutlined, its box.
    const DragPlan& p = heldPlan();
    colour = d->removing() ? kRemoveColour : kPlaceColour;
    const bool each = !p.tooBig && !p.parts.empty() && p.parts.size() <= kMaxOutlined;
    if (each) {
      for (const auto& [c, part] : p.parts) partEdges(part, c, segs);
    } else {
      gridBoxEdges(p.lo, p.hi, segs);
    }
    const std::string size = d->shift ? sizeText({}, *d->end, {0, 2, 1})
                                      : sizeText({}, *d->end, {d->axes[0], d->axes[1]}) + "  " + kPlaneNames[d->plane];
    label = (p.tooBig ? std::format("{} copies: over {}", p.copies, kMaxBoxCells)
                      : std::format("{} part{} to {}", p.parts.size(), p.parts.size() == 1 ? "" : "s",
                                    d->removing() ? "clear" : "place")) +
            "  " + size;
  } else if (hover_) {
    const bool removing = d ? d->button == SDL_BUTTON_RIGHT || d->erase : erase_;
    colour = removing ? kRemoveColour : kPlaceColour;
    if (removing) {
      if (hover_->hit.model >= 0) {
        cubeEdges(models_.placements().placed[hover_->hit.model].cubes, segs);
      } else if (const Block* b = world_.rawBlock(hover_->hit.block.x, hover_->hit.block.y, hover_->hit.block.z)) {
        partEdges(b->parts[std::clamp(hover_->hit.part, 0, b->count - 1)], hover_->key(), segs);
      }
    } else if (const auto p = plan(*hover_)) {
      if (p->model && p->placed.cubes.empty()) {  // a tree: its trunk's column
        standingEdges(cellBox(p->cell), kExitBlocks, 1.0 / kGrid, segs);
      } else if (p->model) {
        cubeEdges(p->placed.cubes, segs);
      } else {
        partEdges(p->part, p->cell, segs);
      }
    }
  }
  draw(segs, colour);
  if (!segs.empty() && !label.empty()) {
    devui.drawOverlayText(static_cast<float>(pointer_.first * ww) + 18, static_cast<float>(pointer_.second * wh) + 18, label);
  }
}

// --- The stand-in panel (the user designs the real one) ---

std::string Editor::selectionText() const {
  if (kind_ == Kind::Exit) {
    return std::format("exit to {} ({})", exitTarget_[0] ? exitTarget_.data() : "(no zone named)",
                       exitSpawn_[0] ? exitSpawn_.data() : "start");
  }
  if (kind_ == Kind::Spawn) return std::format("spawn {}", spawnName_[0] ? spawnName_.data() : "start");
  if (kind_ == Kind::Model) return std::format("model {}, facing {}", model_.empty() ? "(none)" : model_, kFacingNames[facing_]);
  const Shape s = partShape(part_);
  const std::string state = stateCount(s) > 1 ? std::format(" {}", stateName(s, partState(part_))) : "";
  Part turned = part_;
  turned.facing = kFacings[facing_];
  std::string facing;
  if (s == Shape::Segment && partTurns(turned)) {
    facing = facing_ == 1 || facing_ == 3 ? ", along x" : ", along z";
  } else if (partTurns(turned)) {
    facing = std::format(", facing {}", kFacingNames[facing_]);
  }
  return std::format("block {}, {}{}{}", materialName(part_.material), shapeName(s), state, facing);
}

// --- Commands ---

void Editor::addCommands(Console& console) {
  console.addCommand("editor", "editor [0|1]",
                     "the level editor (F1 in the window): `edit` lists what it does from the console",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: editor [0|1]");
                       set(a.size() == 2 ? a[1] != "0" : !on_);
                       out.print(on_ ? "editor" : "playing");
                     });
  console.addCommand(
      "fly", "fly [at <x> <y> <z> [yaw pitch]] | fly speed <m/s>",
      "the editor's fly cam: alone, where it is; at puts it there (metres; degrees, yaw 0 looking north)",
      [this](const CommandArgs& a, CommandOutput& out) {
        constexpr double kDeg = std::numbers::pi / 180;
        if (a.size() == 3 && a[1] == "speed") {
          double v = 0;
          if (!parseNumber(a[2], &v) || v <= 0) return out.fail("usage: fly speed <m/s>");
          fly.speed = v;
        } else if (a.size() >= 5 && a[1] == "at") {
          double x = 0, y = 0, z = 0, yaw = fly.yaw / kDeg, pitch = fly.pitch / kDeg;
          if (!parseNumber(a[2], &x) || !parseNumber(a[3], &y) || !parseNumber(a[4], &z) ||
              (a.size() >= 6 && !parseNumber(a[5], &yaw)) || (a.size() == 7 && !parseNumber(a[6], &pitch)) || a.size() > 7) {
            return out.fail("usage: fly at <x> <y> <z> [yaw pitch]");
          }
          fly.position = {x, y, z};
          fly.yaw = 0, fly.pitch = 0;
          fly.look(yaw * kDeg, pitch * kDeg);
        } else if (a.size() != 1) {
          return out.fail("usage: fly [at <x> <y> <z> [yaw pitch]] | fly speed <m/s>");
        }
        out.print(std::format("fly cam at {:.2f} {:.2f} {:.2f}, yaw {:.1f}, pitch {:.1f}, {:.1f} m/s{}", fly.position.x,
                              fly.position.y, fly.position.z, fly.yaw / kDeg, fly.pitch / kDeg, fly.speed,
                              on_ ? "" : " (editor off)"));
      });
  console.addCommand(
      "edit",
      "edit [select <material> [shape] [state] | select model <name> | select exit <zone> [spawn] | select spawn [name] | "
      "markers | turn <N|E|S|W> | rotate | state | erase [0|1] | "
      "at|place|remove|pick|cycle <px> <py> | row <px> <py> <px2> <py2> [turns] [hold] | box <px> <py> <px2> <py2> [clear] [hold] | drop | "
      "undo | redo | save]",
      "the editor from the console (tests), by pixels of the picture: what's there, a left click (place), a right "
      "click (remove), a middle click (pick), Shift+F (cycle), a left drag (row, R turns), a Shift drag (box; with an exit "
      "selected, an exit over it); markers lists the exits and spawns; alone, the selection",
      [this](const CommandArgs& a, CommandOutput& out) {
        const auto usage = [&] { out.fail("usage: see `help edit`"); };
        if (a.size() == 1) {
          out.print(selectionText() + (erase_ ? "   [eraser]" : ""));
          out.print("under the cursor: " + hoverText());
          if (!status_.empty()) out.print(status_);
          out.print(std::format("undo {}, redo {}", history_.undoCount(), history_.redoCount()));
          return;
        }
        const std::string& verb = a[1];
        if (verb == "select") {
          const auto copy = [](std::array<char, 64>& to, const std::string& from) {
            to.fill('\0');
            from.copy(to.data(), to.size() - 1);
          };
          if ((a.size() == 4 || a.size() == 5) && a[2] == "exit") {
            kind_ = Kind::Exit;
            copy(exitTarget_, a[3]);
            copy(exitSpawn_, a.size() == 5 ? a[4] : "start");
          } else if ((a.size() == 3 || a.size() == 4) && a[2] == "spawn") {
            kind_ = Kind::Spawn;
            copy(spawnName_, a.size() == 4 ? a[3] : "start");
          } else if (a.size() == 4 && a[2] == "model") {
            if (!models_.library().find(a[3]) && !parseTreeName(a[3])) return out.fail(std::format("no model {} (models lists them)", a[3]));
            kind_ = Kind::Model;
            model_ = a[3];
          } else if (a.size() >= 3 && a.size() <= 5) {
            const auto m = findMaterial(a[2]);
            if (!m) return out.fail(std::format("no material {}", a[2]));
            Part p;
            p.material = *m;
            if (a.size() >= 4) {
              const auto s = parseShape(a[3]);
              if (!s) return out.fail(std::format("no shape {} (full, slab, pane, slope, steps, cube, segment)", a[3]));
              p.shape = *s;
            }
            if (a.size() == 5) {
              const int st = parseState(p.shape, a[4]);
              if (st < 0) return out.fail(std::format("{} has no state {}", a[3], a[4]));
              p.state = static_cast<uint8_t>(st);
            }
            kind_ = Kind::Block;
            part_ = p;
          } else {
            return usage();
          }
          return out.print(selectionText());
        }
        if (verb == "markers" && a.size() == 2) {
          for (const Spawn& s : world_.spawns) out.print(std::format("spawn {} at {}", s.name, cellText(s.at)));
          for (const Exit& e : world_.exits) {
            out.print(std::format("exit {}..{} to {} ({})", cellText({e.cells[0], e.cells[1], e.cells[2]}),
                                  cellText({e.cells[3], e.cells[4], e.cells[5]}), e.target, e.spawn));
          }
          if (world_.spawns.empty() && world_.exits.empty()) out.print("no exits or spawns");
          return;
        }
        if (verb == "turn" && a.size() == 3) {
          const auto f = parseFacing(a[2]);
          if (!f || *f == Facing::None) return out.fail("usage: edit turn <N|E|S|W>");
          facing_ = facingIndex(*f);
          return out.print(selectionText());
        }
        if (verb == "rotate" && a.size() == 2) {
          rotateSelection();
          return out.print(status_);
        }
        if (verb == "state" && a.size() == 2) {
          cycleSelectionState();
          return out.print(status_);
        }
        if (verb == "erase" && a.size() <= 3) {
          erase_ = a.size() == 3 ? a[2] != "0" : !erase_;
          return out.print(erase_ ? "eraser on" : "eraser off");
        }
        if (verb == "undo" || verb == "redo" || verb == "save") {
          if (!on_) return out.fail("the editor is off (editor 1)");
          verb == "undo" ? undo() : verb == "redo" ? redo() : save();
          return out.print(status_);
        }
        if (verb == "drop" && a.size() == 2) {
          if (!drag_) return out.fail("no drag held");
          release(drag_->button, pointer_.first, pointer_.second);
          scripted_ = false;
          return out.print(status_.empty() ? "no change" : status_);
        }
        // The rest point at pixels of the picture.
        const auto [w, h] = host_.targetSize();
        if (!on_) return out.fail("the editor is off (editor 1)");
        if (!w || !h) return out.fail("no picture yet");
        double px[4] = {};
        const size_t points = verb == "row" || verb == "box" ? 4 : 2;
        if (a.size() < 2 + points) return usage();
        for (size_t i = 0; i < points; ++i) {
          if (!parseNumber(a[2 + i], &px[i])) return usage();
        }
        const auto sx = [&](int i) { return (px[i] + 0.5) / w; };
        const auto sy = [&](int i) { return (px[i] + 0.5) / h; };
        status_.clear();
        if (verb == "at" && a.size() == 4) {
          const auto t = targetAt(sx(0), sy(1));
          if (!t) return out.print("nothing there");
          const auto& hit = t->hit;
          if (hit.model >= 0) {
            out.print(std::format("model {} at {} {} {}", models_.placements().placed[hit.model].name, hit.block.x,
                                  hit.block.y, hit.block.z));
          } else {
            const Block* b = world_.rawBlock(hit.block.x, hit.block.y, hit.block.z);
            const Part& p = b->parts[hit.part];
            out.print(std::format("block {} {} {}, part {} of {} ({} {}), face {} {} {}", hit.block.x, hit.block.y,
                                  hit.block.z, hit.part + 1, b->count, materialName(p.material), shapeName(partShape(p)),
                                  hit.normal[0], hit.normal[1], hit.normal[2]));
          }
          const auto p = plan(*t);
          if (!p) return out.print(std::format("  {} doesn't fit there", selectionText()));
          if (p->model) {
            return out.print(std::format("  places {} {} {} {} {}{}", model_, p->wall ? "hung in" : "on block", p->cell[0],
                                         p->cell[1], p->cell[2], p->wall ? std::format(", wall {}", *p->wall) : ""));
          }
          return out.print(std::format("  places {} in {} {} {} at Grid cell {}", selectionText(), p->cell[0], p->cell[1],
                                       p->cell[2], static_cast<int>(p->part.at)));
        }
        if ((verb == "place" || verb == "remove") && a.size() == 4) {
          const int button = verb == "place" ? SDL_BUTTON_LEFT : SDL_BUTTON_RIGHT;
          press(button, sx(0), sy(1), false);
          release(button, sx(0), sy(1));
          return out.print(status_);
        }
        if (verb == "pick" && a.size() == 4) {
          pickUp(targetAt(sx(0), sy(1)));
          return out.print(status_);
        }
        if (verb == "cycle" && a.size() == 4) {
          cycleModelState(targetAt(sx(0), sy(1)));
          return out.print(status_);
        }
        // `hold` keeps the drag held (its outline drawn; `edit drop` lets go).
        const bool hold = a.back() == "hold";
        const size_t na = a.size() - hold;
        const auto held = [&] {
          scripted_ = true;
          const DragPlan& p = heldPlan();
          out.print(std::format("held: {} part{} to {}{}", p.parts.size(), p.parts.size() == 1 ? "" : "s",
                                drag_->removing() ? "clear" : "place", p.tooBig ? " (over the limit)" : ""));
        };
        if (verb == "row" && (na == 6 || na == 7)) {
          int turns = 0;
          if (na == 7 && !parseInt(a[6], &turns)) return usage();
          press(SDL_BUTTON_LEFT, sx(0), sy(1), false);
          moveTo(sx(2), sy(3), true);
          for (int i = 0; i < turns && drag_ && drag_->end; ++i) {
            drag_->plane = (drag_->plane + 1) % 3;
            dragTo(*drag_, sx(2), sy(3));
          }
          if (!drag_ || !drag_->end) {
            drag_.reset();
            return out.fail("that drag makes no row (the start isn't a block face, or the selection isn't a block)");
          }
          const std::string size = sizeText({}, *drag_->end, {drag_->axes[0], drag_->axes[1]});
          const std::string plane = kPlaneNames[drag_->plane];
          if (hold) return held();
          release(SDL_BUTTON_LEFT, sx(2), sy(3));
          return out.print(std::format("{} ({}, {})", status_, size, plane));
        }
        if (verb == "box" && (na == 6 || (na == 7 && a[6] == "clear"))) {
          const int button = na == 7 ? SDL_BUTTON_RIGHT : SDL_BUTTON_LEFT;
          press(button, sx(0), sy(1), true);
          moveTo(sx(2), sy(3), true);
          if (hold && drag_ && drag_->end) return held();
          release(button, sx(2), sy(3));
          return out.print(status_.empty() ? "no box there" : status_);
        }
        usage();
      });
}

}  // namespace bxbe
