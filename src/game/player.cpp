#include "game/player.h"

#include <chrono>
#include <format>
#include <string>

#include "engine/console.h"
#include "engine/world/orders.h"
#include "game/art.h"

namespace bxbe {

Player::Player(World& world, const GameArt& art, TickClock& ticks, Console& console, const TilePicker& pick)
    : world_(world), art_(art), pick_(pick), smoothing_({&character.walker.position}) {
  // capture() runs every tick, so a player that stops (free cam, the editor) settles where it is.
  ticks.every(1, [this](double dt, int64_t) {
    smoothing_.capture();
    if (tickFollowing_ && pathBlocked(world_, character)) {  // an NPC stepped into it: round them, else stop
      const GridSpot goal = character.path.back();
      if (!walkTo(world_, character, goal, character.pathRun)) character.path.clear();
    }
    if (tickFollowing_) updateCharacter(world_, character, tickKeys_, tickHeading_, dt);
  });

  // Keys held for a number of frames, for tests: hold d 30.
  console.addCommand("hold", "hold <wasd keys> <frames>", "holds the movement keys for that many frames (tests)",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       long long frames = 0;
                       if (a.size() != 3 || std::from_chars(a[2].data(), a[2].data() + a[2].size(), frames).ec != std::errc{} ||
                           a[1].find_first_not_of("wasd") != std::string::npos) {
                         return out.fail("usage: hold <wasd keys> <frames>");
                       }
                       heldKeys_ = {a[1].find('w') != std::string::npos, a[1].find('a') != std::string::npos,
                                    a[1].find('s') != std::string::npos, a[1].find('d') != std::string::npos};
                       heldFrames_ = frames;
                     });
  console.addCommand("freecam", "freecam [0|1]", "fly the camera (WASD) instead of walking the player",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: freecam [0|1]");
                       freeCam = a.size() == 2 ? a[1] != "0" : !freeCam;
                       out.print(freeCam ? "free cam" : "following the player");
                     });
  // Sprinting: toggled from the console or Shift held (a double click sprints a path, phones included).
  console.addCommand("sprint", "sprint [0|1]", "the player runs (kRunSpeed, the run animation) instead of walking",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: sprint [0|1]");
                       sprint = a.size() == 2 ? a[1] != "0" : !sprint;
                       out.print(sprint ? "sprinting" : "walking");
                     });
  static constexpr const char* kFacingNames[4] = {"N", "E", "S", "W"};
  console.addCommand("char", "char", "the player: where it stands, its facing and animation",
                     [this](const CommandArgs&, CommandOutput& out) {
                       const SpriteSet& sprites = art_.sprites();
                       if (!present) return out.fail(sprites.empty() && !art_.rig() ? "no sprites or rig for a player" : "no zone loaded");
                       const Walker& w = character.walker;
                       const char* doing = character.running ? "running" : character.moving ? "walking" : "standing";
                       out.print(std::format("{} at {:.2f} {:.2f} {:.2f} on cell {} {} {}, facing {}, {} ({:.2f} s), "
                                             "Grid cell {} {}, sprint {:.2f} ({:.1f} m/s)",
                                             sprites.name, w.position.x, w.position.y, w.position.z, w.at.x, w.at.y,
                                             w.at.z, kFacingNames[character.facing], doing, character.animTime, w.spot.x, w.spot.z,
                                             character.sprint, sprintSpeed(character.sprint)));
                       if (const SpriteAnim* anim = art_.anim(character)) {
                         const double fps = art_.fps(*anim);
                         out.print(std::format("  {}: frame {} of {}, {} fps", anim->name,
                                               animFrame(character.animTime, fps, anim->frames, anim->name == "walk"),
                                               anim->frames, fps));
                       }
                     });
  console.addCommand("click", "click <x> <y> [2]",
                     "a left click at that pixel of the picture: walks the player to the Grid cell there (2: a double click, sprinting)",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       const auto [w, h] = pick_.size();
                       double px = 0, py = 0;
                       if (a.size() < 3 || a.size() > 4 || (a.size() == 4 && a[3] != "1" && a[3] != "2") ||
                           !parseNumber(a[1], &px) || !parseNumber(a[2], &py) || w == 0 || h == 0) {
                         return out.fail("usage: click <x> <y> [2] (pixels of the picture; 2: a double click)");
                       }
                       const bool twice = a.size() == 4 && a[3] == "2";
                       const auto t0 = std::chrono::steady_clock::now();
                       const std::optional<GridSpot> spot = clickAt((px + 0.5) / w, (py + 0.5) / h, twice);
                       const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                       if (!spot) return out.fail("nothing to stand on there");
                       const Cell tile = spotTile(*spot);
                       const std::string where = std::format("Grid cell {} {} on tile {} {} {}", spot->x, spot->z, tile.x,
                                                             tile.y, tile.z);
                       if (!present || freeCam) return out.print(where + " (no player to walk)");
                       const std::string what = *spot == character.walker.spot ? std::string("where it stands")
                                                : character.path.empty() || character.path.back() != *spot
                                                    ? std::string("no way there")
                                                    : std::format("a path of {}{} (found in {:.2f} ms)", character.path.size(),
                                                                  character.pathRun ? ", sprinting" : "", ms);
                       out.print(std::format("{}: {}", where, what));
                     });
  console.addCommand("hover", "hover <x> <y> | hover off",
                     "points the hover border at that pixel of the picture, as the mouse would (tests); moving the mouse ends it",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       const auto [w, h] = pick_.size();
                       if (a.size() == 2 && a[1] == "off") {
                         hoverPoint.reset();
                         return;
                       }
                       double px = 0, py = 0;
                       if (a.size() != 3 || !parseNumber(a[1], &px) || !parseNumber(a[2], &py) || w == 0 || h == 0) {
                         return out.fail("usage: hover <x> <y> (pixels of the picture) | hover off");
                       }
                       hoverPoint = {(px + 0.5) / w, (py + 0.5) / h};
                       const std::optional<GridSpot> spot = pick_.spot(hoverPoint->first, hoverPoint->second);
                       out.print(spot ? std::format("Grid cell {} {} on tile level {}", spot->x, spot->z, spot->y)
                                      : "nothing to stand on there");
                     });
}

void Player::spawn(const Cell& at) {
  present = !art_.sprites().empty() || art_.rig();
  if (!present) return;
  spawnCharacter(world_, character, at, kId);
  // Where clicks can reach, flooded now behind the zone's load rather than on the first click.
  character.reach = GridReach::flood(world_, character.walker.spot, kThroughAll);
}

WalkKeys Player::heldKeys() {
  const WalkKeys keys = heldFrames_ > 0 ? heldKeys_ : WalkKeys{};
  if (heldFrames_ > 0) --heldFrames_;
  return keys;
}

void Player::begin(const WalkKeys& keys, double heading, bool following) {
  tickKeys_ = keys;
  tickHeading_ = heading;
  tickFollowing_ = following;
  smoothing_.restore();  // a teleport (a load, stand) since the last frame jumps, not slides
}

void Player::end(double alpha) { smoothing_.show(alpha); }

std::optional<GridSpot> Player::clickAt(double sx, double sy, bool run, bool held) {
  const std::optional<GridSpot> spot = pick_.spot(sx, sy);
  if (!spot || !present || freeCam) return spot;
  if (spot == clickedSpot_ && !character.path.empty()) {  // still walking there; a double click sprints on
    character.pathRun = run;
    return spot;
  }
  const std::pair<GridSpot, GridSpot> attempt{character.walker.spot, *spot};
  if (failedClick_ == attempt) return spot;
  // Held, the pointer moved on a little: the path on from its end, not searched again whole.
  if ((held && extendWalk(world_, character, *spot)) || walkTo(world_, character, *spot, run)) {
    if (held) character.pathRun = run;
    if (!held && (spot != clickedSpot_ || pop <= 0)) {
      pop = 1;
      popSpot = *spot;
    }
    clickedSpot_ = spot;
    failedClick_.reset();
  } else {
    failedClick_ = attempt;
  }
  return spot;
}

}  // namespace bxbe
