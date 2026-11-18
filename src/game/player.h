#pragma once

// --- The player: Bob, walked by the keys or clicks, in the tick ---
//
// The character (world/character.h) spawns on a zone's start once there are
// sprites for it. It steps in the 60 Hz tick, as WebBXB's did (walking,
// paths, the ground), with the keys the frame read, and is drawn between its
// last two tick positions: begin() before the ticks, end() after.
//
// Click to move (WebBXB game/input.js clickToMove): the left button walks
// the player to the Grid cell under the pointer (explore walks the Grid,
// gridwalk.h); held, it paths again whenever the pointer is over another; a
// double click sprints. A cell it found no way to from here isn't searched
// again until one of them changes.
//
// The hover border (WebBXB render/markers.js): blue round the tile under the
// pointer while clicks walk the player; yellow with a short pop (a quarter
// of a second) round one just clicked to walk to. `hover` points it for tests.
#include <optional>
#include <utility>

#include "engine/sim/clock.h"
#include "engine/world/character.h"
#include "engine/common.h"

namespace bxbe {

class Console;
class GameArt;

class Player {
 public:
  static constexpr EntityId kId = 1;

  Player(World& world, const GameArt& art, TickClock& ticks, Console& console, const TilePicker& pick);
  Player(const Player&) = delete;
  Player& operator=(const Player&) = delete;

  // On the cell, if there are sprites for it; else no player.
  void spawn(const Cell& at);
  // Off the world (a zone that loaded with no start).
  void remove() { present = false; }

  // A frame of the keys `hold` holds, counted down.
  WalkKeys heldKeys();
  // The frame round the ticks: the keys and the camera's heading the ticks
  // step it by (following: it isn't in free cam or the editor), then drawn
  // between ticks by the clock's alpha.
  void begin(const WalkKeys& keys, double heading, bool following);
  void end(double alpha);

  // A click at a point of the picture (0..1 from its top left); run, a
  // double click's, sprints there. The Grid cell, whether or not it walks.
  // held: the button kept down, re-pathing as the pointer moves - no pop.
  std::optional<GridSpot> clickAt(double sx, double sy, bool run, bool held = false);

  Character character;
  bool present = false;  // spawned on this zone
  bool freeCam = false;  // the camera flies (WASD) instead of following
  bool sprint = false;   // `sprint`; Shift held does it too
  bool mouseHeld = false;
  bool clickRun = false;  // the press is a double click: its paths are sprinted, held too
  std::optional<std::pair<double, double>> hoverPoint;  // `hover`'s, until the mouse moves
  double pop = 0;  // 1 on a click, down to 0 (not again while the button's held)
  GridSpot popSpot{};

 private:
  World& world_;
  const GameArt& art_;
  const TilePicker& pick_;
  WalkKeys heldKeys_;
  long long heldFrames_ = 0;
  WalkKeys tickKeys_;
  double tickHeading_ = 0;
  bool tickFollowing_ = false;
  TickSmoothing smoothing_;
  std::optional<GridSpot> clickedSpot_;
  std::optional<std::pair<GridSpot, GridSpot>> failedClick_;
};

}  // namespace bxbe
