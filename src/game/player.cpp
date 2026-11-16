#include "game/player.h"

#include <format>
#include <string>

#include "engine/console.h"
#include "game/art.h"

namespace bxbe {

Player::Player(World& world, const GameArt& art, TickClock& ticks, Console& console, const TilePicker& pick)
    : world_(world), art_(art), pick_(pick), smoothing_({&character.walker.position}) {
  // capture() runs every tick, so a player that stops (free cam, the editor) settles where it is.
  ticks.every(1, [this](double dt, int64_t) {
    smoothing_.capture();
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
                       if (!present) return out.fail(sprites.empty() ? "no sprites for a player" : "no zone loaded");
                       const Walker& w = character.walker;
                       const char* doing = character.running ? "running" : character.moving ? "walking" : "standing";
                       out.print(std::format("{} at {:.2f} {:.2f} {:.2f} on cell {} {} {}, facing {}, {} ({:.2f} s), "
                                             "sprint {:.2f} ({:.1f} m/s)",
                                             sprites.name, w.position.x, w.position.y, w.position.z, w.at.x, w.at.y,
                                             w.at.z, kFacingNames[character.facing], doing, character.animTime,
                                             character.sprint, sprintSpeed(character.sprint)));
                       if (const SpriteAnim* anim = art_.anim(character)) {
                         const double fps = art_.fps(*anim);
                         out.print(std::format("  {}: frame {} of {}, {} fps", anim->name,
                                               animFrame(character.animTime, fps, anim->frames, anim->name == "walk"),
                                               anim->frames, fps));
                       }
                     });
  console.addCommand("click", "click <x> <y> [2]",
                     "a left click at that pixel of the picture: walks the player to the tile there (2: a double click, sprinting)",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       const auto [w, h] = pick_.size();
                       double px = 0, py = 0;
                       if (a.size() < 3 || a.size() > 4 || (a.size() == 4 && a[3] != "1" && a[3] != "2") ||
                           !parseNumber(a[1], &px) || !parseNumber(a[2], &py) || w == 0 || h == 0) {
                         return out.fail("usage: click <x> <y> [2] (pixels of the picture; 2: a double click)");
                       }
                       const bool twice = a.size() == 4 && a[3] == "2";
                       const std::optional<Cell> tile = clickAt((px + 0.5) / w, (py + 0.5) / h, twice);
                       if (!tile) return out.fail("nothing to stand on there");
                       if (!present || freeCam) {
                         return out.print(std::format("tile {} {} {} (no player to walk)", tile->x, tile->y, tile->z));
                       }
                       const std::string what = *tile == character.walker.at ? std::string("where it stands")
                                                : character.path.empty() || character.path.back() != *tile
                                                    ? std::string("no way there")
                                                    : std::format("a path of {}{}", character.path.size(),
                                                                  character.pathRun ? ", sprinting" : "");
                       out.print(std::format("tile {} {} {}: {}", tile->x, tile->y, tile->z, what));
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
                       const std::optional<Cell> tile = pick_.at(hoverPoint->first, hoverPoint->second);
                       out.print(tile ? std::format("tile {} {} {}", tile->x, tile->y, tile->z) : "nothing to stand on there");
                     });
}

void Player::spawn(const Cell& at) {
  present = !art_.sprites().empty();
  if (present) spawnCharacter(world_, character, at, kId);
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

std::optional<Cell> Player::clickAt(double sx, double sy, bool run) {
  const std::optional<Cell> tile = pick_.at(sx, sy);
  if (!tile || !present || freeCam) return tile;
  if (tile == clickedTile_ && !character.path.empty()) {  // still walking there; a double click sprints on
    character.pathRun = run;
    return tile;
  }
  const std::pair<Cell, Cell> attempt{character.walker.at, *tile};
  if (failedClick_ == attempt) return tile;
  if (walkTo(world_, character, *tile, run)) {
    if (tile != clickedTile_ || pop <= 0) {
      pop = 1;
      popTile = *tile;
    }
    clickedTile_ = tile;
    failedClick_.reset();
  } else {
    failedClick_ = attempt;
  }
  return tile;
}

}  // namespace bxbe
