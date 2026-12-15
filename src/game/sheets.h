#pragma once

// --- The player's sheet and the dice: the console and the window (game/rules.h) ---
//
// Loads assets/rules/rules.json, the player's sheet
// (assets/rules/characters/bob.json) and the others beside it (the NPCs',
// game/npcs.h). `sheet` prints and changes it (for this
// run: nothing is written back), `roll` rolls, `rules reload` reads the files
// again. A file that doesn't read leaves what was loaded before. C (or `sheet
// screen`) opens the character screen, character_screen.cpp; Shift+C (or
// `sheet window`) the window that rolls and changes the player's sheet,
// sheet_window.cpp.
#include <deque>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "engine/sim/rng.h"
#include "game/rules.h"

struct ImFont;

namespace bxbe {

class Console;
class DevUi;
struct CommandOutput;

class Sheets {
 public:
  Sheets(const std::filesystem::path& assetsDir, Console& console);
  Sheets(const Sheets&) = delete;
  Sheets& operator=(const Sheets&) = delete;

  bool window = false;  // open
  void draw();          // the window, when it's open (windowed)
  bool screen = false;  // the character screen, open
  void drawScreen(const DevUi& ui);

  // Anyone else's sheet, by its file's name in assets/rules/characters (an NPC's); null when there's none.
  const Sheet* character(std::string_view name) const;
  void print(const Sheet& sheet, CommandOutput& out) const;

 private:
  // The player's check (a skill's with one), or save: rolled, logged and told.
  std::string roll(const AbilityDef& ability, const SkillDef* skill, bool save, const D20Options& options);
  // New first scores, in place of the sheet's: rolled, in the abilities' order, or the build's start.
  void rollScores();
  void startBuild();
  void drawCreation();  // the rolls to place, or the build
  void drawAbility(const AbilityDef& ability);
  void drawSkill(const AbilityDef& ability, const SkillDef& skill);
  // A button of the window that rolls: it's then the one Enter rolls again.
  void rollButton(const std::string& label, float width, const AbilityDef& ability, const SkillDef* skill, bool save);
  std::string load();  // what's wrong, or empty
  const Sheet& shown() const;  // the character screen's
  void showNext();

  std::filesystem::path dir_;
  std::optional<Rules> rules_;
  Sheet player_;
  std::map<std::string, Sheet, std::less<>> others_;  // every other sheet there, by file name
  std::string shown_;  // whose the character screen is, as others_' names; empty for the player
  bool fontsTried_ = false;
  ImFont *regular_ = nullptr, *bold_ = nullptr;  // ImGui's; null without the files
  Rng dice_;
  std::deque<std::string> log_;  // the rolls, the newest first
  enum class Creating { No, Rolled, Built } creating_ = Creating::No;
  struct Placed {
    ScoreRoll roll;
    std::string ability;  // the id it's on
  };
  std::vector<Placed> rolled_;
  // The window's: what its buttons roll with, and the DC while it's off.
  D20Options options_;
  int dc_ = 15;
  // What Enter rolls, by id: the last button clicked, at first the first ability's check.
  struct Chosen {
    std::string ability, skill;  // skill: empty for the ability's own
    bool save = false;
    bool operator==(const Chosen&) const = default;
  } chosen_;
};

}  // namespace bxbe
