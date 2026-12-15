#pragma once

// --- The rules: abilities, proficiency, saves, skills and d20 rolls ---
//
// D&D 5e's, and BG3's where the two differ. Every number and list is data
// (assets/rules/rules.json): the abilities, each with the skills under it, the
// proficiency bonus a level (its length is the level cap), the skill points,
// the backgrounds, the saves' ranks, and whether a natural 1 or 20 settles a
// check, a save or an attack.
// Code here names no ability or skill, so one added to the file just works.
//
// Skills are the user's own rule, not 5e's: a skill is a bonus,
// its ability's modifier (Strength 13 is +1 Might) plus its background's boost
// plus so much a point put in it, and a roll adds that alone (never the
// ability's again). Points come with levels and go where the player likes. A
// passive skill (Perception) isn't rolled: passiveBase + its bonus meets a DC
// or it doesn't.
// Proficiency is for saves (and attacks).
//
// A character's first scores are rolled or built. Rolled (the user's home
// rule): each the median of three d20s, thrown again while it's outside
// keepFrom..keepTo, then placed on the abilities. Built: 5e's point buy. Either
// way an increase at each odd level from 3 goes on one ability.
//
// A sheet (assets/rules/characters/*.json) keeps only what was chosen: the
// level, background, scores, points and ranks, by id. Everything else is worked out when
// asked, so a changed rule reaches every sheet at once, and an id a sheet
// doesn't have is the default score, no points or no proficiency.
//
// Plain data and an Rng handed in: the host rolls (Gameplay §1), the same
// seed rolls the same dice, and nothing here knows the console or the world.
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/sim/rng.h"

namespace bxbe {

struct AbilityDef {
  std::string id, name, shortName;
  uint32_t colour = 0xe0e0e0, labelColour = 0xe0e0e0;  // 0xrrggbb, on the character screen: its skills' frame, its name
};
struct SkillDef {
  std::string id, name, ability;  // ability: the id of the one it's under
  bool passive = false;
  std::string shortName;
};
struct BackgroundDef {
  std::string id, name;
  std::map<std::string, int, std::less<>> skills;  // skill id -> what it adds to the bonus
};
// How much of the proficiency bonus counts: times it, rounded down.
struct RankDef {
  std::string id, name;
  double times = 0;
};

enum class RollKind { Check, Save, Attack };
// Whether the die alone settles a roll, whatever the total.
struct Naturals {
  bool oneFails = false, twentySucceeds = false;
};

struct Rules {
  std::vector<AbilityDef> abilities;
  std::vector<SkillDef> skills;  // every ability's, in the abilities' order
  std::vector<RankDef> ranks;
  std::vector<BackgroundDef> backgrounds;
  int passiveBase = 10;
  struct {
    int base = 10;
    std::string ability;  // the id of the one whose modifier it adds
  } armour;  // the armour class of someone wearing none
  int pointsAtLevelOne = 8, pointsPerLevel = 1, bonusPerPoint = 1;
  std::vector<int> mostPointsByLevel;  // in one skill; as long as proficiencyByLevel
  int scoreMin = 1, scoreMax = 30, scoreDefault = 10;
  int modifierZeroAt = 10, modifierPointsPer = 2;
  std::vector<int> proficiencyByLevel;  // [0] is level 1
  std::array<Naturals, 3> naturals{};   // by RollKind
  struct {
    int dice = 3, sides = 20, keepFrom = 3, keepTo = 18;  // an odd number of dice
    int rerollSetUnder = 0;   // a set adding up to less is rolled again (0: never)
    bool placeFreely = true;  // else each stays on the ability it was rolled for
  } roll;
  struct {
    int points = 27, start = 8;
    std::vector<int> costs;  // of start, start + 1...: its length sets the most
    int most() const { return start + static_cast<int>(costs.size()) - 1; }
  } build;
  struct {
    std::vector<int> atLevels;
    int amount = 1, upTo = 20;
  } increases;
  std::map<std::string, int, std::less<>> difficulties;

  int maxLevel() const { return static_cast<int>(proficiencyByLevel.size()); }
  int modifier(int score) const;     // rounded down: 9 is -1
  int proficiency(int level) const;  // the level held to 1..maxLevel
  int skillPoints(int level) const;  // all gained by that level
  int mostPoints(int level) const;   // in one skill
  // By id; null when there's none.
  const AbilityDef* ability(std::string_view id) const;
  const SkillDef* skill(std::string_view id) const;
  const RankDef* rank(std::string_view id) const;
  const BackgroundDef* background(std::string_view id) const;
};
// rules.json's text; nullopt with what's wrong in `error`.
std::optional<Rules> parseRules(std::string_view json, std::string& error);

struct Sheet {
  std::string name;
  int level = 1;
  std::string background;                                 // its id, or empty
  std::string race, className, subclass;                  // as shown, or empty: no rules for them yet
  std::map<std::string, int, std::less<>> scores;         // ability id -> score, before increases
  std::map<std::string, int, std::less<>> increases;      // ability id -> how many it was given
  std::map<std::string, std::string, std::less<>> saves;  // ability id -> rank id
  std::map<std::string, int, std::less<>> skills;         // skill id -> points put in it
};
// A sheet's text, checked against the rules.
std::optional<Sheet> parseSheet(std::string_view json, const Rules& rules, std::string& error);

int scoreOf(const Rules& rules, const Sheet& sheet, std::string_view ability);  // with its increases
int increasesIn(const Sheet& sheet, std::string_view ability);
int increasesLeft(const Rules& rules, const Sheet& sheet);  // below 0 if the level went down after
bool canIncrease(const Rules& rules, const Sheet& sheet, std::string_view ability);

// One rolled score.
struct ScoreRoll {
  std::vector<int> dice;
  int value = 0;      // their median
  int discarded = 0;  // medians thrown away before it
};
ScoreRoll rollScore(Rng& rng, const Rules& rules);
std::vector<ScoreRoll> rollScoreSet(Rng& rng, const Rules& rules);  // one an ability
// What a built score cost; nullopt for one that can't be built.
std::optional<int> buildCost(const Rules& rules, int score);
// Of the build's points, with the sheet's scores before increases; nullopt when one can't be built.
std::optional<int> buildPointsLeft(const Rules& rules, const Sheet& sheet);

int pointsIn(const Sheet& sheet, std::string_view skill);
int backgroundBoost(const Rules& rules, const Sheet& sheet, std::string_view skill);
int skillModifier(const Rules& rules, const Sheet& sheet, const SkillDef& skill);
int armourClass(const Rules& rules, const Sheet& sheet);
int passiveScore(const Rules& rules, const Sheet& sheet, const SkillDef& skill);
// Points gained and not spent; below 0 if the level went down after.
int pointsLeft(const Rules& rules, const Sheet& sheet);
bool canAddPoint(const Rules& rules, const Sheet& sheet, std::string_view skill);

// A bonus and where it comes from, so a roll can show its working.
struct RollPart {
  std::string name;
  int value = 0;
};
using RollParts = std::vector<RollPart>;
int sum(const RollParts& parts);
// What's added to the d20; a rank that gives nothing is left out.
RollParts abilityBonus(const Rules& rules, const Sheet& sheet, const AbilityDef& ability);
RollParts skillBonus(const Rules& rules, const Sheet& sheet, const SkillDef& skill);
RollParts saveBonus(const Rules& rules, const Sheet& sheet, const AbilityDef& ability);

struct D20Options {
  bool advantage = false, disadvantage = false;  // both cancel
  std::optional<int> dc;                         // the DC, or an attack's AC
};
struct D20Roll {
  std::vector<int> dice;  // one, or two with advantage or disadvantage
  int natural = 0;        // the one kept
  RollParts parts;
  int total = 0;
  std::optional<bool> success;  // with a DC
  bool settled = false;         // the natural 1 or 20 decided it
};
D20Roll rollD20(Rng& rng, const Rules& rules, RollKind kind, RollParts parts, const D20Options& options = {});

// "2d6+3", "d8", "1d4-1".
struct Dice {
  int count = 1, sides = 6, flat = 0;
};
std::optional<Dice> parseDice(std::string_view text);
struct DiceRoll {
  std::vector<int> dice;
  int total = 0;
};
DiceRoll rollDice(Rng& rng, const Dice& dice);

}  // namespace bxbe
