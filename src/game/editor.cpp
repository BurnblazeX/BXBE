#include "game/editor.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>

#include "engine/console.h"
#include "engine/devui.h"
#include "engine/log.h"
#include "engine/world/ground.h"
#include "engine/world/grid.h"
#include "engine/world/materials.h"
#include "game/common.h"
#include "game/host.h"
#include "game/models.h"

namespace bxbe {

namespace {

constexpr double kDragPixels = 4;      // a press that moves less is a click
constexpr size_t kMaxBoxCells = 20000;  // one fill or clear at most
constexpr int kMaxRowCells = 256;      // a row's reach along each axis, each way
constexpr double kEdgeOn = 0.15;       // a row's plane seen flatter than this: its end stands
constexpr double kGrow = 0.01;         // metres the outline stands off the surface
constexpr uint32_t kPlaceColour = 0x66ff88, kRemoveColour = 0xff6666;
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

// The box of cells a to b, inclusive.
void cellBoxEdges(const std::array<int, 3>& a, const std::array<int, 3>& b, std::vector<Segment>& out) {
  Vec3 lo, hi;
  double* l[3] = {&lo.x, &lo.y, &lo.z};
  double* h[3] = {&hi.x, &hi.y, &hi.z};
  for (int i = 0; i < 3; ++i) {
    *l[i] = (std::min(a[i], b[i]) - 0.5) * kBlockMetres;
    *h[i] = (std::max(a[i], b[i]) + 0.5) * kBlockMetres;
  }
  boxEdges(lo, hi, out);
}

// A part's outline in a cell: its boxes, or a slope's wedge - the plane as
// it's drawn, not the staircase it's baked as.
void partEdges(const Part& part, const std::array<int, 3>& cell, std::vector<Segment>& out) {
  const Vec3 base{(cell[0] - 0.5) * kBlockMetres, (cell[1] - 0.5) * kBlockMetres, (cell[2] - 0.5) * kBlockMetres};
  constexpr double kUnit = kBlockMetres / kTile36;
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

}  // namespace

Editor::Editor(GameHost& host, World& world, GameModels& models, const CameraRig& rig)
    : host_(host), world_(world), models_(models), rig_(rig) {
  part_.material = 0;  // the first material, as WebBXB's palette starts
  addCommands(host.console);
}

void Editor::set(bool on) {
  if (on && !on_) fly.lookFrom(rig_.eye(), rig_.pivot);  // from where the camera is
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
    const auto block = withPart(world_.block(cell[0], cell[1], cell[2]), part, occupancy().tileHas(cell[0], cell[1], cell[2]));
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
  const Model* model = models_.library().find(model_);
  if (!model) return std::nullopt;
  const auto [nx, ny, nz] = t.hit.normal;
  const auto [gx, gy, gz] = t.gat;
  Plan p;
  p.model = true;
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

std::array<int, 3> Editor::startCell(const Target& t) {
  if (kind_ == Kind::Block) {
    if (const auto p = blockPlan(t)) return p->cell;
  }
  return t.place;
}

std::array<int, 3> Editor::dragStart(const Drag& d) { return d.erase ? d.start->key() : startCell(*d.start); }

// A drag fills a rectangle in a plane through the tile it starts in: first
// the plane of the face it started on - a floor from the ground, a wall from
// a wall - and R turns it to the next of the three. The rectangle runs out
// to where the cursor's ray meets the plane; one cell wide, it's a row. A
// plane seen nearly edge-on gives no answer, and the last end stands.
void Editor::dragTo(Drag& d, double sx, double sy) {
  const auto start = dragStart(d);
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
  // On the face itself when it's the face's plane, so the rectangle stays
  // under the cursor - behind the tile placed in, in front of the one erased;
  // through the start tile's centre otherwise.
  const double plane = (start[c] + (c == na ? (d.erase ? 0.5 : -0.5) * normal[na] : 0)) * kBlockMetres;
  const double t = std::abs(v[c]) < kEdgeOn ? -1 : (plane - o[c]) / v[c];
  if (t <= 0) {
    if (!d.end) d.end = start;
    return;
  }
  std::array<int, 3> end = start;
  for (int a : d.axes) {
    const int n = toInt((o[a] + t * v[a]) / kBlockMetres) - start[a];
    end[a] = start[a] + std::clamp(n, -kMaxRowCells, kMaxRowCells);
  }
  d.end = end;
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

bool Editor::placeBlockAt(const std::array<int, 3>& c, const Part& part) {
  if (c[1] < kYMin || c[1] > kYMax) return false;
  const auto block = withPart(world_.block(c[0], c[1], c[2]), part, occupancy().tileHas(c[0], c[1], c[2]));
  return block && history_.set(world_, c[0], c[1], c[2], block);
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
  if (!world_.block(c[0], c[1], c[2])) return false;
  removeModelsOn(c);
  return history_.set(world_, c[0], c[1], c[2], std::nullopt);
}

// Only the part under the cursor goes; models on the tile go when its top drops.
bool Editor::removePart(const std::array<int, 3>& c, int i) {
  const Block* block = world_.block(c[0], c[1], c[2]);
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
  if (p->n != kModelCentre) {  // the Grid cell only when it isn't the middle (WebBXB serializeLevel)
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

std::vector<std::array<int, 3>> Editor::boxCells(const std::array<int, 3>& a, const std::array<int, 3>& b) {
  std::array<int, 3> lo, hi;
  size_t n = 1;
  for (int i = 0; i < 3; ++i) {
    lo[i] = std::min(a[i], b[i]);
    hi[i] = std::max(a[i], b[i]);
    n *= static_cast<size_t>(hi[i] - lo[i] + 1);
  }
  if (n > kMaxBoxCells) {
    status_ = std::format("a box of {} cells is over the {} limit", n, kMaxBoxCells);
    return {};
  }
  std::vector<std::array<int, 3>> out;
  for (int x = lo[0]; x <= hi[0]; ++x) {
    for (int y = lo[1]; y <= hi[1]; ++y) {
      for (int z = lo[2]; z <= hi[2]; ++z) out.push_back({x, y, z});
    }
  }
  return out;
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
  drag_ = d;
}

void Editor::moveTo(double sx, double sy, bool moved) {
  pointer_ = {sx, sy};
  if (!drag_) return;
  Drag& d = *drag_;
  d.moved = d.moved || moved;
  if (d.moved && d.button == SDL_BUTTON_LEFT && !d.shift && d.start &&
      (d.erase ? d.start->hit.model < 0 : kind_ == Kind::Block)) {
    dragTo(d, sx, sy);
  }
}

void Editor::release(int button, double sx, double sy) {
  pointer_ = {sx, sy};
  const auto taken = std::exchange(drag_, std::nullopt);
  if (!taken || taken->button != button) return;
  status_.clear();
  const Drag& d = *taken;
  const auto target = targetAt(sx, sy);
  const bool left = button == SDL_BUTTON_LEFT;
  // Rows and boxes take the part the first tile would: the same Grid cell in each.
  const auto startPlan = d.start && kind_ == Kind::Block && !d.erase ? blockPlan(*d.start) : std::nullopt;
  std::string what;
  size_t n = 0;
  if (d.end && d.erase) {
    beginEdit("clear");
    for (const auto& c : boxCells(d.start->key(), *d.end)) n += removeBlockAt(c);
    what = std::format("cleared {}", n);
  } else if (d.end) {
    beginEdit("place a row");
    if (startPlan) {
      for (const auto& c : boxCells(startPlan->cell, *d.end)) n += placeBlockAt(c, startPlan->part);
    }
    what = std::format("placed {}", n);
  } else if (d.shift && d.start && target) {
    if (left && !d.erase && startPlan) {
      beginEdit("fill");
      const auto endPlan = blockPlan(*target);
      for (const auto& c : boxCells(startPlan->cell, endPlan ? endPlan->cell : target->place)) {
        n += placeBlockAt(c, startPlan->part);
      }
      what = std::format("filled {} cells", n);
    } else if (!left || d.erase) {
      beginEdit("clear a box");
      for (const auto& c : boxCells(d.start->key(), target->key())) n += removeBlockAt(c);
      what = std::format("cleared {} cells", n);
    } else {
      return;
    }
  } else if (!d.moved && target) {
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
  } else if (const Block* b = world_.block(t->hit.block.x, t->hit.block.y, t->hit.block.z)) {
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
      if (k == SDL_SCANCODE_R && drag_ && drag_->end) {
        drag_->plane = (drag_->plane + 1) % 3;
        dragTo(*drag_, pointer_.first, pointer_.second);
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
  if (host_.windowed && !looking) {
    float mx = 0, my = 0;
    SDL_GetMouseState(&mx, &my);
    pointer_ = windowPoint(mx, my);
  }
  const bool overUi = host_.windowed && devui.wantsMouse();
  hover_ = looking || overUi ? std::nullopt : targetAt(pointer_.first, pointer_.second);
  // The camera may have moved under a held row.
  if (drag_ && drag_->moved && drag_->end) dragTo(*drag_, pointer_.first, pointer_.second);
}

void Editor::drawUi() {
  if (!on_ || !host_.windowed) return;
  DevUi& devui = host_.devui;
  devui.drawEditor(panel());

  // The cursor: the outline of what a click would do.
  std::vector<Segment> segs;
  uint32_t colour = kPlaceColour;
  std::string label;
  const Drag* d = drag_ ? &*drag_ : nullptr;
  if (d && d->end && d->start) {
    const auto a = dragStart(*d);
    cellBoxEdges(a, *d->end, segs);
    colour = d->erase ? kRemoveColour : kPlaceColour;
    label = sizeText(a, *d->end, {d->axes[0], d->axes[1]}) + "  " + kPlaneNames[d->plane] + (d->erase ? ", clear" : "");
  } else if (hover_) {
    const bool removing = d ? d->button == SDL_BUTTON_RIGHT || d->erase : erase_;
    colour = removing ? kRemoveColour : kPlaceColour;
    if (d && d->shift && d->start) {
      const auto a = removing ? d->start->key() : startCell(*d->start);
      const auto b = removing ? hover_->key() : hover_->place;
      cellBoxEdges(a, b, segs);
      label = sizeText(a, b, {0, 2, 1});
    } else if (removing) {
      if (hover_->hit.model >= 0) {
        cubeEdges(models_.placements().placed[hover_->hit.model].cubes, segs);
      } else if (const Block* b = world_.block(hover_->hit.block.x, hover_->hit.block.y, hover_->hit.block.z)) {
        partEdges(b->parts[std::clamp(hover_->hit.part, 0, b->count - 1)], hover_->key(), segs);
      }
    } else if (const auto p = plan(*hover_)) {
      if (p->model) {
        cubeEdges(p->placed.cubes, segs);
      } else {
        partEdges(p->part, p->cell, segs);
      }
    }
  }
  if (segs.empty()) return;
  int ww = 0, wh = 0;
  SDL_GetWindowSize(host_.window, &ww, &wh);
  const auto [w, h] = host_.targetSize();
  const Mat4 vp = fly.viewProjection(h ? static_cast<double>(w) / h : 1.0);
  constexpr float kNear = 0.05f;
  std::vector<std::array<float, 4>> lines;
  for (const auto& [p, q] : segs) {
    auto a = vp.apply(p.x, p.y, p.z), b = vp.apply(q.x, q.y, q.z);
    if (a[3] < kNear && b[3] < kNear) continue;  // behind the camera
    // Cut at the near plane.
    if (a[3] < kNear || b[3] < kNear) {
      const float t = (kNear - a[3]) / (b[3] - a[3]);
      std::array<float, 4> m{};
      for (int i = 0; i < 4; ++i) m[i] = a[i] + (b[i] - a[i]) * t;
      (a[3] < kNear ? a : b) = m;
    }
    lines.push_back({(a[0] / a[3] * 0.5f + 0.5f) * ww, (a[1] / a[3] * 0.5f + 0.5f) * wh, (b[0] / b[3] * 0.5f + 0.5f) * ww,
                     (b[1] / b[3] * 0.5f + 0.5f) * wh});
  }
  devui.drawOverlayLines(lines, colour);
  if (!label.empty()) {
    devui.drawOverlayText(static_cast<float>(pointer_.first * ww) + 18, static_cast<float>(pointer_.second * wh) + 18, label);
  }
}

// --- The stand-in panel (the user designs the real one) ---

std::string Editor::selectionText() const {
  if (kind_ == Kind::Model) return std::format("model {}, facing {}", model_.empty() ? "(none)" : model_, kFacingNames[facing_]);
  const Shape s = partShape(part_);
  const std::string state = stateCount(s) > 1 ? std::format(" {}", stateName(s, partState(part_))) : "";
  return std::format("block {}, {}{}{}", materialName(part_.material), shapeName(s), state,
                     hasFacing(s) ? std::format(", facing {}", kFacingNames[facing_]) : "");
}

std::vector<std::string> Editor::panel() const {
  std::vector<std::string> lines = {
      "Editor (F1 to play)",
      selectionText() + (erase_ ? "   [eraser]" : ""),
  };
  if (!status_.empty()) lines.push_back(status_);
  lines.push_back(std::format("undo {}, redo {}", history_.undoCount(), history_.redoCount()));
  lines.push_back("");
  lines.push_back(std::format("camera {:.1f} {:.1f} {:.1f}, {:.1f} m/s", fly.position.x, fly.position.y, fly.position.z,
                              fly.speed));
  lines.push_back("left place, right remove, drag a row (R turns it), Shift+drag a box");
  lines.push_back("middle click picks up, Q/E turn, F state (Shift+F a placed model's), X eraser");
  lines.push_back("right drag looks, WASD Space C fly, Ctrl+Z/Y undo/redo, Ctrl+S save");
  const auto& placements = models_.placements();
  lines.push_back(std::format("models: {} in assets, {} placed{}", models_.library().all().size(), placements.placed.size(),
                              placements.missing.empty() ? "" : std::format(", {} names without art", placements.missing.size())));
  return lines;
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
      "edit [select <material> [shape] [state] | select model <name> | turn <N|E|S|W> | state | erase [0|1] | "
      "at|place|remove|pick|cycle <px> <py> | row <px> <py> <px2> <py2> [turns] | box <px> <py> <px2> <py2> [clear] | "
      "undo | redo | save]",
      "the editor from the console (tests), by pixels of the picture: what's there, a left click (place), a right "
      "click (remove), a middle click (pick), Shift+F (cycle), a left drag (row, R turns), a Shift drag (box); alone, "
      "the selection",
      [this](const CommandArgs& a, CommandOutput& out) {
        const auto usage = [&] { out.fail("usage: see `help edit`"); };
        if (a.size() == 1) {
          for (const auto& l : panel()) {
            if (!l.empty()) out.print(l);
          }
          return;
        }
        const std::string& verb = a[1];
        if (verb == "select") {
          if (a.size() == 4 && a[2] == "model") {
            if (!models_.library().find(a[3])) return out.fail(std::format("no model {} (models lists them)", a[3]));
            kind_ = Kind::Model;
            model_ = a[3];
          } else if (a.size() >= 3 && a.size() <= 5) {
            const auto m = findMaterial(a[2]);
            if (!m) return out.fail(std::format("no material {}", a[2]));
            Part p;
            p.material = *m;
            if (a.size() >= 4) {
              const auto s = parseShape(a[3]);
              if (!s) return out.fail(std::format("no shape {} (full, slab, pane, slope, steps)", a[3]));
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
        if (verb == "turn" && a.size() == 3) {
          const auto f = parseFacing(a[2]);
          if (!f || *f == Facing::None) return out.fail("usage: edit turn <N|E|S|W>");
          facing_ = facingIndex(*f);
          return out.print(selectionText());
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
            const Block* b = world_.block(hit.block.x, hit.block.y, hit.block.z);
            const Part& p = b->parts[hit.part];
            out.print(std::format("block {} {} {}, part {} of {} ({} {}), face {} {} {}", hit.block.x, hit.block.y,
                                  hit.block.z, hit.part + 1, b->count, materialName(p.material), shapeName(partShape(p)),
                                  hit.normal[0], hit.normal[1], hit.normal[2]));
          }
          const auto p = plan(*t);
          if (!p) return out.print(std::format("  {} doesn't fit there", selectionText()));
          if (p->model) {
            return out.print(std::format("  places {} {} {} {}{}", model_, p->wall ? "hung in" : "on block", p->cell[0],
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
        if (verb == "row" && (a.size() == 6 || a.size() == 7)) {
          int turns = 0;
          if (a.size() == 7 && !parseInt(a[6], &turns)) return usage();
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
          const std::string size = sizeText(dragStart(*drag_), *drag_->end, {drag_->axes[0], drag_->axes[1]});
          const std::string plane = kPlaneNames[drag_->plane];
          release(SDL_BUTTON_LEFT, sx(2), sy(3));
          return out.print(std::format("{} ({}, {})", status_, size, plane));
        }
        if (verb == "box" && (a.size() == 6 || (a.size() == 7 && a[6] == "clear"))) {
          const int button = a.size() == 7 ? SDL_BUTTON_RIGHT : SDL_BUTTON_LEFT;
          press(button, sx(0), sy(1), true);
          moveTo(sx(2), sy(3), true);
          release(button, sx(2), sy(3));
          return out.print(status_.empty() ? "no box there" : status_);
        }
        usage();
      });
}

}  // namespace bxbe
