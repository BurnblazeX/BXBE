#pragma once

// --- NPCs: the characters that aren't the player ---
//
// assets/npcs.json lists them, read again with every zone load:
//   [{ "id", "sheet": its file in assets/rules/characters (without .json),
//      "colour": "#rrggbb", "zone", "at": [x, y, z] the block it stands on,
//      "facing": "N|E|S|W", "routine": [steps] (optional: else it stands) }]
// A routine's steps, in turn, round again after the last:
//   {"wander": tiles, "seconds": n}  strolls to spots that near its home (at),
//                                    a rest at each; no seconds: for good
//   {"use": [x, y, z], "while": model}  walks up to the thing on that block,
//                                    turns to it and uses it (interact.json), if it's
//                                    still that model: a torch someone put out isn't lit
//   {"wait": seconds}
// Each comes down to orders (walk there, turn, wait, use), which `npc <id>
// go|face|wait|use` gives too, ahead of the routine's. They run in the tick,
// not while the editor's on.
// Those of the loaded zone stand where they're put: a Character (so it takes
// its tile: nobody walks through it) with a Body of its own, the player's rig
// in one flat colour (GameArt::rig(colour)). WebBXB had none.
//
// `npc` lists them and what they're doing, `npc <id>` prints one's sheet; cvar `npcs` takes them all
// off (the picture check does). A frame draws 1024 rig faces, about five
// characters (render/rigs.h kMaxRigFaces).
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "engine/sim/clock.h"
#include "engine/sim/rng.h"
#include "engine/world/character.h"
#include "engine/world/orders.h"
#include "game/body.h"

namespace bxbe {

class Console;
class Cvar;
class CvarRegistry;
class GameArt;
class Interactions;
class Sheets;
class World;
struct JsonValue;
struct CommandOutput;

class Npcs {
 public:
  static constexpr EntityId kFirstId = 100;  // the player is 1

  // body: the player's, whose settings theirs share.
  Npcs(const std::filesystem::path& assetsDir, World& world, const Sheets& sheets, const Body& body, Interactions& interactions,
       TickClock& ticks, CvarRegistry& cvars, Console& console);
  Npcs(const Npcs&) = delete;
  Npcs& operator=(const Npcs&) = delete;

  // The frame round the ticks (as Player's): put in the zone when it loaded
  // (after the player) or `npcs` changed, and whether they act; then drawn
  // between ticks by the clock's alpha and posed. dt: game seconds.
  void begin(bool acting);
  void end(double alpha, double dt, GameArt& art);
  void draw(GameArt& art, std::vector<RigDraw>& out) const;
  // Adds each to the debug views' characters.
  void show(std::vector<const Character*>& out) const;

 private:
  struct Turn {
    Vec3 toward;
  };
  struct Wait {
    double seconds = 0;
  };
  struct Use {
    Cell block;
    std::string only;  // the model it has to be, or empty: whatever it is
    bool there = false;  // walked up to it and turned
  };
  using Order = std::variant<WalkOrder, Turn, Wait, Use>;
  struct Step {
    enum class Kind { Wander, Use, Wait } kind = Kind::Wait;
    double tiles = 0, seconds = 0;  // seconds 0: a wander for good
    Use use;
  };
  struct Npc {
    Npc(const Body& b) : body(b), smoothing({&character.walker.position}) {}
    std::string id, sheet;
    uint32_t colour = 0;  // 0xrrggbb
    Cell home;
    std::vector<Step> routine;
    size_t step = 0;
    double inStep = 0;  // seconds
    std::deque<Order> orders;  // the first is being done
    bool told = false;         // they're the console's: the routine's clock waits
    Rng rng = Rng::seeded(0);
    Character character;
    Body body;
    TickSmoothing smoothing;
  };
  struct Row;
  static std::optional<Row> readRow(const JsonValue& v);
  static bool readRoutine(const JsonValue& v, std::vector<Step>& out);
  void tick(Npc& n, double dt);
  void nextOrders(Npc& n);  // the routine's, once there are none
  OrderState obey(Npc& n, Order& order, double dt);
  std::optional<GridSpot> strollSpot(Npc& n, double tiles) const;
  static std::string doing(const Npc& n);
  void command(const std::vector<std::string>& a, CommandOutput& out);
  void place();
  void clear();

  std::filesystem::path file_;
  World& world_;
  const Sheets& sheets_;
  const Body& playerBody_;
  Cvar& on_;
  Interactions& interactions_;
  std::vector<std::unique_ptr<Npc>> npcs_;
  bool acting_ = false;
  uint64_t loads_ = 0;
  bool placed_ = false;
};

}  // namespace bxbe
