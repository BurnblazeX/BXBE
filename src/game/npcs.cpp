#include "game/npcs.h"

#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <utility>

#include "engine/common.h"
#include "engine/console.h"
#include "engine/cvar.h"
#include "engine/json.h"
#include "engine/log.h"
#include "engine/world/interact.h"
#include "engine/world/movement.h"
#include "engine/world/world.h"
#include "game/art.h"
#include "game/interactions.h"
#include "game/sheets.h"

namespace bxbe {
namespace {

constexpr std::string_view kFacings = "NESW";  // by WorldFacing
constexpr double kRestMin = 1, kRestMax = 4;   // seconds at each spot of a wander
constexpr double kReachOut = 0.5;              // seconds turned to a thing before using it, and after
constexpr int kStrollTries = 12;               // spots tried for a wander's next
constexpr const char* kUsage = "npc [<id> [go <x> <z> | face <N|E|S|W> | wait <seconds> | use <x> <y> <z>]]";

bool readNumber(const JsonValue* v, double most, double* out) {
  if (!v || !v->isNumber() || !(v->asNumber() > 0) || v->asNumber() > most) return false;
  *out = v->asNumber();
  return true;
}

bool readCell(const JsonValue* v, Cell* out) {
  if (!v || !v->isArray() || v->asArray().size() != 3) return false;
  int* const at[3] = {&out->x, &out->y, &out->z};
  for (int i = 0; i < 3; ++i) {
    const JsonValue& n = v->asArray()[i];
    if (!n.isInteger() || std::abs(n.asNumber()) > 1e6) return false;
    *at[i] = static_cast<int>(n.asNumber());
  }
  return true;
}

std::optional<int> facingNamed(std::string_view s) {
  const size_t f = s.size() == 1 ? kFacings.find(s[0]) : std::string_view::npos;
  return f == std::string_view::npos ? std::nullopt : std::optional<int>(static_cast<int>(f));
}

}  // namespace

struct Npcs::Row {
  std::string id, sheet, zone;
  uint32_t colour = 0;
  Cell at;
  int facing = kFaceS;
  std::vector<Step> routine;
};

bool Npcs::readRoutine(const JsonValue& v, std::vector<Step>& out) {
  if (!v.isArray()) return false;
  for (const JsonValue& s : v.asArray()) {
    if (!s.isObject()) return false;
    Step step;
    if (const JsonValue* wander = s.get("wander")) {
      step.kind = Step::Kind::Wander;
      if (!readNumber(wander, 100, &step.tiles)) return false;
      if (const JsonValue* t = s.get("seconds"); t && !readNumber(t, 1e6, &step.seconds)) return false;
    } else if (const JsonValue* use = s.get("use")) {
      step.kind = Step::Kind::Use;
      if (!readCell(use, &step.use.block)) return false;
      if (const JsonValue* only = s.get("while")) {
        if (!only->isString()) return false;
        step.use.only = only->asString();
      }
    } else if (!readNumber(s.get("wait"), 1e6, &step.seconds)) {
      return false;
    }
    out.push_back(std::move(step));
  }
  return true;
}

std::optional<Npcs::Row> Npcs::readRow(const JsonValue& v) {
  if (!v.isObject()) return std::nullopt;
  Row r;
  std::string colour, facing;
  const std::pair<const char*, std::string*> texts[] = {
      {"id", &r.id}, {"sheet", &r.sheet}, {"zone", &r.zone}, {"colour", &colour}, {"facing", &facing}};
  for (const auto& [key, out] : texts) {
    const JsonValue* t = v.get(key);
    if (!t || !t->isString() || t->asString().empty()) return std::nullopt;
    *out = t->asString();
  }
  const char* end = colour.data() + colour.size();
  if (colour.size() != 7 || colour[0] != '#') return std::nullopt;
  if (const auto parsed = std::from_chars(colour.data() + 1, end, r.colour, 16); parsed.ec != std::errc{} || parsed.ptr != end) {
    return std::nullopt;
  }
  const std::optional<int> f = facingNamed(facing);
  if (!f || !readCell(v.get("at"), &r.at)) return std::nullopt;
  r.facing = *f;
  if (const JsonValue* routine = v.get("routine"); routine && !readRoutine(*routine, r.routine)) return std::nullopt;
  return r;
}

Npcs::Npcs(const std::filesystem::path& assetsDir, World& world, const Sheets& sheets, const Body& body,
           Interactions& interactions, TickClock& ticks, CvarRegistry& cvars, Console& console)
    : file_(assetsDir / "npcs.json"),
      world_(world),
      sheets_(sheets),
      playerBody_(body),
      on_(cvars.addBool("npcs", true, "the zone's NPCs (assets/npcs.json)", CvarSession)),
      interactions_(interactions) {
  ticks.every(1, [this](double dt, int64_t) {
    for (const auto& n : npcs_) {
      n->smoothing.capture();
      if (acting_) tick(*n, dt);
    }
  });
  console.addCommand("npc", kUsage,
                     "the zone's NPCs, where they stand and what they're doing; one's character sheet; or an order for it, "
                     "before it goes on with its routine (go: to a column's ground; use: the thing on a block)",
                     [this](const CommandArgs& a, CommandOutput& out) { command({a.begin(), a.end()}, out); });
}

void Npcs::command(const std::vector<std::string>& a, CommandOutput& out) {
  if (a.size() == 1) {
    if (npcs_.empty()) out.print("no NPCs here");
    for (const auto& n : npcs_) {
      const Sheet* sheet = sheets_.character(n->sheet);
      const Cell& at = n->character.walker.at;
      out.print(std::format("{}: {}, on block {} {} {}, facing {}, {}", n->id,
                            sheet ? std::format("{}, level {}", sheet->name, sheet->level) : "no sheet", at.x, at.y, at.z,
                            kFacings[n->character.facing], doing(*n)));
    }
    return;
  }
  Npc* n = nullptr;
  for (const auto& each : npcs_) {
    if (each->id == a[1]) n = each.get();
  }
  if (!n) return out.fail(std::format("no NPC {} here", a[1]));
  if (a.size() == 2) {
    const Sheet* sheet = sheets_.character(n->sheet);
    if (!sheet) return out.fail(std::format("{}: no sheet {}", n->id, n->sheet));
    return sheets_.print(*sheet, out);
  }
  Order order;
  int v[3] = {};
  double seconds = 0;
  if (a.size() == 5 && a[2] == "go" && parseInt(a[3], &v[0]) && parseInt(a[4], &v[1])) {
    const auto y = columnTop(world_, v[0], v[1]);
    if (!y) return out.fail("no ground there");
    order = WalkOrder{spotOf({v[0], *y, v[1]})};
  } else if (a.size() == 4 && a[2] == "face" && facingNamed(a[3])) {
    static constexpr double kWay[4][2] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};
    const auto& w = kWay[*facingNamed(a[3])];
    order = Turn{n->character.walker.position + Vec3{w[0], 0, w[1]} * 1000};
  } else if (a.size() == 4 && a[2] == "wait" && parseNumber(a[3], &seconds) && seconds > 0) {
    order = Wait{seconds};
  } else if (a.size() == 6 && a[2] == "use" && parseInt(a[3], &v[0]) && parseInt(a[4], &v[1]) && parseInt(a[5], &v[2])) {
    order = Use{{v[0], v[1], v[2]}, {}};
  } else {
    return out.fail(std::string("usage: ") + kUsage);
  }
  if (!n->told) {
    n->orders.clear();
    n->character.path.clear();
    n->told = true;
  }
  n->orders.push_back(std::move(order));
  out.print(std::format("{}: {}", n->id, doing(*n)));
}

std::string Npcs::doing(const Npc& n) {
  if (n.orders.empty()) return n.routine.empty() ? "standing" : "thinking";
  const Order& o = n.orders.front();
  if (const auto* w = std::get_if<WalkOrder>(&o)) {
    const Cell t = spotTile(w->to);
    return std::format("{} {} {} {}", w->wait > 0 ? "held up on the way to" : "walking to", t.x, t.y, t.z);
  }
  if (const auto* u = std::get_if<Use>(&o)) return std::format("going to use {} {} {}", u->block.x, u->block.y, u->block.z);
  return std::holds_alternative<Turn>(o) ? "turning" : "waiting";
}

void Npcs::clear() {
  for (const auto& n : npcs_) vacate(world_, n->character.walker);
  npcs_.clear();
}

void Npcs::place() {
  clear();
  std::ifstream in(file_, std::ios::binary);
  if (!in) return;
  const auto json = parseJson(std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()});
  if (!json || !json->isArray()) return log::error("npcs.json: not a JSON array");
  const auto& rows = json->asArray();
  for (size_t i = 0; i < rows.size(); ++i) {
    std::optional<Row> r = readRow(rows[i]);
    if (!r) {
      log::error("npcs.json: entry {} doesn't read: game/npcs.h has what one needs", i + 1);
      continue;
    }
    if (r->zone != world_.name) continue;
    if (!world_.block(r->at.x, r->at.y, r->at.z)) {
      log::warn("npc {}: no block {} {} {} to stand on", r->id, r->at.x, r->at.y, r->at.z);
      continue;
    }
    if (!sheets_.character(r->sheet)) log::warn("npc {}: no sheet {}", r->id, r->sheet);
    Npc& n = *npcs_.emplace_back(std::make_unique<Npc>(playerBody_));
    n.id = std::move(r->id);
    n.sheet = std::move(r->sheet);
    n.colour = r->colour;
    n.home = r->at;
    n.routine = std::move(r->routine);
    n.rng = Rng::fromParts({"npc", std::string_view(n.id)});  // the same each load, so a run repeats
    spawnCharacter(world_, n.character, r->at, kFirstId + static_cast<EntityId>(i));
    n.character.facing = r->facing;
    n.character.reach = GridReach::flood(world_, n.character.walker.spot, kThroughAll);  // now, behind the load
    n.body.setHolding(false);
    n.body.reset(n.character);
    n.body.update(n.character, 0.7 * static_cast<double>(npcs_.size()), nullptr);  // not breathing in step with the player
  }
}

void Npcs::begin(bool acting) {
  if (loads_ != world_.loads() || placed_ != on_.getBool()) {
    loads_ = world_.loads();
    placed_ = on_.getBool();
    if (placed_) place();
    else clear();
  }
  acting_ = acting;
  for (const auto& n : npcs_) n->smoothing.restore();
}

void Npcs::end(double alpha, double dt, GameArt& art) {
  for (const auto& n : npcs_) {
    n->smoothing.show(alpha);
    n->body.update(n->character, dt, art.rig(n->colour));
  }
}

// A spot within so many tiles of home, not a long way round to.
std::optional<GridSpot> Npcs::strollSpot(Npc& n, double tiles) const {
  const GridSpot home = spotOf(n.home);
  const int r = static_cast<int>(std::ceil(tiles * kGrid));
  for (int i = 0; i < kStrollTries; ++i) {
    const int dx = static_cast<int>(n.rng.range(-r, r)), dz = static_cast<int>(n.rng.range(-r, r));
    if (dx * dx + dz * dz > r * r) continue;
    for (const int dy : {0, 1, -1, 2, -2}) {
      const GridSpot s{home.x + dx, home.z + dz, home.y + dy};
      if (!n.character.reach.has(s) || !spotStandable(world_, s, n.character.walker.id)) continue;
      // Outside the circle (back from an errand) the way home may be as long as it is.
      const GridSpot& from = n.character.walker.spot;
      if (std::hypot(from.x - home.x, from.z - home.z) > r + kGrid) return s;
      const std::vector<GridSpot> path = findGridPath(world_, from, s, n.character.walker.id);
      double length = 0;
      GridSpot at = from;
      for (const GridSpot& p : path) length += std::hypot(p.x - at.x, p.z - at.z), at = p;
      if (!path.empty() && length <= 3.0 * r) return s;
    }
  }
  return std::nullopt;
}

void Npcs::nextOrders(Npc& n) {
  n.told = false;
  if (n.routine.empty()) return;
  const auto next = [&n] { n.step = (n.step + 1) % n.routine.size(), n.inStep = 0; };
  const Step& s = n.routine[n.step];
  switch (s.kind) {
    case Step::Kind::Wander:
      if (s.seconds > 0 && n.inStep >= s.seconds) {
        next();
        n.orders.push_back(Wait{kTickSeconds});  // so a routine never turns over twice in a tick
        return;
      }
      if (const auto to = strollSpot(n, s.tiles)) n.orders.push_back(WalkOrder{*to});
      n.orders.push_back(Wait{kRestMin + (kRestMax - kRestMin) * n.rng.real()});
      return;
    case Step::Kind::Use:
      n.orders.push_back(s.use);
      n.orders.push_back(Wait{kReachOut});
      return next();
    case Step::Kind::Wait:
      n.orders.push_back(Wait{s.seconds});
      return next();
  }
}

OrderState Npcs::obey(Npc& n, Order& order, double dt) {
  Character& c = n.character;
  if (auto* walk = std::get_if<WalkOrder>(&order)) return stepWalk(world_, c, *walk, dt);
  if (const auto* turn = std::get_if<Turn>(&order)) {
    c.facing = facingToward(turn->toward.x - c.walker.position.x, turn->toward.z - c.walker.position.z, c.facing);
    return OrderState::Done;
  }
  if (auto* wait = std::get_if<Wait>(&order)) return (wait->seconds -= dt) > 0 ? OrderState::Working : OrderState::Done;
  auto& use = std::get<Use>(order);
  const Vec3 chest = c.walker.position + Vec3{0, kChestHeight, 0};
  const auto thing = interactions_.on(use.block, &chest);
  if (!thing || (!use.only.empty() && thing->name != use.only)) {
    log::info("npc {}: nothing to do on {} {} {}", n.id, use.block.x, use.block.y, use.block.z);
    return OrderState::Done;  // gone, or someone did it first
  }
  if (use.there) {
    if (thing->distance > kInteractReach || !interactions_.useAs(*thing)) return OrderState::Failed;
    log::info("npc {}: {}, {} is {} now", n.id, thing->prompt, thing->name, thing->becomes);
    return OrderState::Done;
  }
  // First up to it, and turned to it a moment: those orders, then this again.
  const auto spot = interactions_.spotFor(use.block, c);
  if (!spot) return OrderState::Failed;
  use.there = true;
  const Vec3 middle = thing->boxes.empty() ? standPosition(world_, use.block) : (thing->boxes[0][0] + thing->boxes[0][1]) * 0.5;
  n.orders.push_front(Wait{kReachOut});  // `order` isn't touched after these
  n.orders.push_front(Turn{middle});
  n.orders.push_front(WalkOrder{*spot});
  return OrderState::Working;
}

void Npcs::tick(Npc& n, double dt) {
  if (!n.told) n.inStep += dt;
  if (n.orders.empty()) nextOrders(n);
  if (!n.orders.empty()) {
    const size_t had = n.orders.size();
    const OrderState state = obey(n, n.orders.front(), dt);
    if (state == OrderState::Failed) {
      log::info("npc {}: gave up {}", n.id, doing(n));
      n.character.path.clear();
      n.orders.clear();  // what came after leant on it
      n.orders.push_back(Wait{kRestMin});
    } else if (state == OrderState::Done && n.orders.size() == had) {
      n.orders.pop_front();
    }
  }
  updateCharacter(world_, n.character, {}, 0, dt);
}

void Npcs::draw(GameArt& art, std::vector<RigDraw>& out) const {
  for (const auto& n : npcs_) {
    if (const Rig* rig = art.rig(n->colour)) out.push_back(n->body.draw(*rig));
  }
}

void Npcs::show(std::vector<const Character*>& out) const {
  for (const auto& n : npcs_) out.push_back(&n->character);
}

}  // namespace bxbe
