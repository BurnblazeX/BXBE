#include "game/sheets.h"

#include <format>
#include <fstream>
#include <iterator>
#include <utility>

#include "engine/common.h"
#include "engine/console.h"
#include "engine/log.h"

namespace bxbe {
namespace {

constexpr size_t kLogged = 50;  // rolls kept for the window
constexpr const char* kSheetUsage = "sheet [screen [0|1|<character>] | window [0|1] | level <n> | <ability> <score> | <ability> save <rank> | raise <ability> <times> | rollscores | background <id|none> | <skill> <points>]";
constexpr const char* kRollUsage =
    "roll <ability> [save] | <skill> [dc <n|difficulty>] [adv] [dis] | roll <2d6+3> | roll seed <n>";

std::optional<std::string> readFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::nullopt;
  return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string diceText(const std::vector<int>& dice) {
  std::string s;
  for (const int d : dice) s += std::format("{}{}", s.empty() ? "" : ", ", d);
  return s;
}

// "d20 14 + 3 Dexterity + 2 Proficient = 19 against 15: success"
std::string describe(const D20Roll& r, const D20Options& o) {
  std::string s = std::format("d20 {}", r.natural);
  if (r.dice.size() > 1) s += std::format(" ({} of {})", o.advantage ? "advantage" : "disadvantage", diceText(r.dice));
  for (const RollPart& p : r.parts) {
    s += std::format(" {} {} {}", p.value < 0 ? '-' : '+', p.value < 0 ? -p.value : p.value, p.name);
  }
  s += std::format(" = {}", r.total);
  if (r.success) {
    s += std::format(" against {}: {}", *o.dc, *r.success ? "success" : "failure");
    if (r.settled) s += std::format(" (natural {})", r.natural);
  }
  return s;
}

}  // namespace

Sheets::Sheets(const std::filesystem::path& assetsDir, Console& console)
    : dir_(assetsDir / "rules"), dice_(Rng::seeded(hashString(randomSeed()))) {
  if (const std::string error = load(); !error.empty()) log::error("rules: {}", error);

  console.addCommand("rules", "rules reload",
                     "reads rules.json and the character sheets again (changes made by `sheet` are lost)",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() != 2 || a[1] != "reload") return out.fail("usage: rules reload");
                       if (const std::string error = load(); !error.empty()) return out.fail(error);
                       out.print(std::format("{} abilities, {} skills, levels 1 to {}", rules_->abilities.size(),
                                             rules_->skills.size(), rules_->maxLevel()));
                     });

  console.addCommand(
      "sheet", kSheetUsage,
      "the player's abilities, saves and skills, or one changed for this run: sheet dex 16, sheet dex save proficient, "
      "sheet raise dex 2 (the levels' increases it was given), sheet rollscores (new first scores, the median of three "
      "d20s each), sheet background criminal, sheet stealth 2 (its points)",
      [this](const CommandArgs& a, CommandOutput& out) {
        if (!rules_) return out.fail("no rules loaded: see `rules reload`");
        if (a.size() == 1) return print(player_, out);
        if (a[1] == "screen" && a.size() <= 3) {
          if (a.size() == 3 && a[2] != "0" && a[2] != "1") {
            if (a[2] != "bob" && !character(a[2])) return out.fail("no such character: " + a[2]);
            shown_ = a[2] == "bob" ? "" : a[2];
            screen = true;
          } else {
            screen = a.size() == 3 ? a[2] == "1" : !screen;
          }
          return out.print(screen ? "the character screen is open: " + shown().name : "the character screen is closed");
        }
        if (a[1] == "window" && a.size() <= 3) {
          window = a.size() == 3 ? a[2] != "0" : !window;
          return out.print(window ? "the sheet is open" : "the sheet is closed");
        }
        int n = 0;
        if (a.size() == 3 && a[1] == "level") {
          if (!parseInt(a[2], &n) || n < 1 || n > rules_->maxLevel()) {
            return out.fail(std::format("a level is 1 to {}", rules_->maxLevel()));
          }
          player_.level = n;
        } else if (a.size() == 3 && rules_->ability(a[1])) {
          if (!parseInt(a[2], &n) || n < rules_->scoreMin || n > rules_->scoreMax) {
            return out.fail(std::format("a score is {} to {}", rules_->scoreMin, rules_->scoreMax));
          }
          player_.scores[a[1]] = n;
        } else if (a.size() == 2 && a[1] == "rollscores") {
          rollScores();
          for (const Placed& p : rolled_) {
            out.print(std::format("  {}: {} -> {}{}", p.ability, diceText(p.roll.dice), p.roll.value,
                                  p.roll.discarded ? std::format(" ({} thrown away)", p.roll.discarded) : ""));
          }
        } else if (a.size() == 4 && a[1] == "raise" && rules_->ability(a[2])) {
          if (!parseInt(a[3], &n) || n < 0) return out.fail(std::string("usage: ") + kSheetUsage);
          const int had = std::exchange(player_.increases[a[2]], 0);
          while (increasesIn(player_, a[2]) < n && canIncrease(*rules_, player_, a[2])) ++player_.increases[a[2]];
          if (increasesIn(player_, a[2]) < n) {
            player_.increases[a[2]] = had;
            return out.fail(std::format("not that many: {} left, and none past {}", increasesLeft(*rules_, player_), rules_->increases.upTo));
          }
        } else if (a.size() == 3 && a[1] == "background") {
          if (a[2] != "none" && !rules_->background(a[2])) {
            std::string all = "none";
            for (const BackgroundDef& b : rules_->backgrounds) all += ", " + b.id;
            return out.fail("a background is one of " + all);
          }
          player_.background = a[2] == "none" ? "" : a[2];
        } else if (a.size() == 3 && rules_->skill(a[1])) {
          const int had = pointsIn(player_, a[1]), most = rules_->mostPoints(player_.level);
          if (!parseInt(a[2], &n) || n < 0 || n > most) return out.fail(std::format("a skill takes 0 to {} points at level {}", most, player_.level));
          if (n > had && n - had > pointsLeft(*rules_, player_)) {
            return out.fail(std::format("{} points left to spend", pointsLeft(*rules_, player_)));
          }
          player_.skills[a[1]] = n;
        } else if (a.size() == 4 && a[2] == "save" && rules_->ability(a[1])) {
          if (!rules_->rank(a.back())) {
            std::string ranks;
            for (const RankDef& r : rules_->ranks) ranks += (ranks.empty() ? "" : ", ") + r.id;
            return out.fail("a rank is one of " + ranks);
          }
          player_.saves[a[1]] = a.back();
        } else {
          return out.fail(std::string("usage: ") + kSheetUsage);
        }
        print(player_, out);
      });

  console.addCommand(
      "roll", kRollUsage,
      "the player's ability check, save or skill check, with its working; or plain dice; seed makes the rolls after it "
      "repeat",
      [this](const CommandArgs& a, CommandOutput& out) {
        const std::string usage = std::string("usage: ") + kRollUsage;
        if (a.size() < 2) return out.fail(usage);
        int n = 0;
        if (a.size() == 3 && a[1] == "seed" && parseInt(a[2], &n)) {
          dice_ = Rng::seeded(static_cast<uint32_t>(n));
          return out.print(std::format("dice seeded with {}", n));
        }
        if (!rules_) return out.fail("no rules loaded: see `rules reload`");
        const AbilityDef* ability = rules_->ability(a[1]);
        const SkillDef* skill = rules_->skill(a[1]);
        if (!ability && !skill) {
          const auto dice = parseDice(a[1]);
          if (!dice || a.size() != 2) return out.fail(usage);
          const DiceRoll r = rollDice(dice_, *dice);
          return out.print(std::format("{}: {} = {}", a[1], diceText(r.dice), r.total));
        }
        size_t i = 2;
        const bool save = ability && i < a.size() && a[i] == "save";
        if (save) ++i;
        D20Options o;
        for (; i < a.size(); ++i) {
          if (a[i] == "adv") {
            o.advantage = true;
          } else if (a[i] == "dis") {
            o.disadvantage = true;
          } else if (a[i] == "dc" && i + 1 < a.size()) {
            const auto d = rules_->difficulties.find(a[++i]);
            if (d != rules_->difficulties.end()) n = d->second;
            else if (!parseInt(a[i], &n)) return out.fail(usage);
            o.dc = n;
          } else {
            return out.fail(usage);
          }
        }
        out.print(ability ? roll(*ability, nullptr, save, o) : roll(*rules_->ability(skill->ability), skill, false, o));
      });
}

std::string Sheets::roll(const AbilityDef& ability, const SkillDef* skill, bool save, const D20Options& options) {
  if (skill && skill->passive) {  // never rolled: it meets the DC or it doesn't
    const int passive = passiveScore(*rules_, player_, *skill);
    std::string text = std::format("{} is passive: {}", skill->name, passive);
    if (options.dc) text += std::format(" against {}: {}", *options.dc, passive >= *options.dc ? "noticed" : "not noticed");
    return text;
  }
  RollParts parts = skill  ? skillBonus(*rules_, player_, *skill)
                    : save ? saveBonus(*rules_, player_, ability)
                           : abilityBonus(*rules_, player_, ability);
  const D20Roll r = rollD20(dice_, *rules_, save ? RollKind::Save : RollKind::Check, std::move(parts), options);
  std::string text = std::format("{} {}: {}", skill ? skill->name : ability.name, save ? "save" : "check", describe(r, options));
  log_.push_front(text);
  if (log_.size() > kLogged) log_.pop_back();
  return text;
}

std::string Sheets::load() {
  std::string error;
  const auto rulesText = readFile(dir_ / "rules.json");
  if (!rulesText) return "can't read rules.json";
  auto rules = parseRules(*rulesText, error);
  if (!rules) return "rules.json: " + error;
  const auto sheetText = readFile(dir_ / "characters" / "bob.json");
  if (!sheetText) return "can't read characters/bob.json";
  auto sheet = parseSheet(*sheetText, *rules, error);
  if (!sheet) return "characters/bob.json: " + error;
  std::map<std::string, Sheet, std::less<>> others;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator(dir_ / "characters", ec)) {
    const std::string name = e.path().stem().string();
    if (e.path().extension() != ".json" || name == "bob") continue;
    const auto text = readFile(e.path());
    auto other = text ? parseSheet(*text, *rules, error) : std::nullopt;
    if (!other) return std::format("characters/{}.json: {}", name, text ? error : "can't read it");
    others.emplace(name, std::move(*other));
  }
  rules_ = std::move(*rules);
  others_ = std::move(others);
  player_ = std::move(*sheet);
  creating_ = Creating::No;  // its rolls were by the old rules
  rolled_.clear();
  return {};
}

void Sheets::rollScores() {
  creating_ = Creating::Rolled;
  rolled_.clear();
  player_.increases.clear();
  const std::vector<ScoreRoll> set = rollScoreSet(dice_, *rules_);
  for (size_t i = 0; i < set.size(); ++i) {
    const std::string& id = rules_->abilities[i].id;
    rolled_.push_back({set[i], id});
    player_.scores[id] = set[i].value;
  }
}

void Sheets::startBuild() {
  creating_ = Creating::Built;
  player_.increases.clear();
  for (const AbilityDef& a : rules_->abilities) player_.scores[a.id] = rules_->build.start;
}

const Sheet* Sheets::character(std::string_view name) const {
  const auto it = others_.find(name);
  return it == others_.end() ? nullptr : &it->second;
}

void Sheets::print(const Sheet& sheet, CommandOutput& out) const {
  if (!rules_) return out.fail("no rules loaded: see `rules reload`");
  out.print(std::format("{}, level {}, proficiency bonus {:+}", sheet.name, sheet.level,
                        rules_->proficiency(sheet.level)));
  for (const AbilityDef& a : rules_->abilities) {
    const int score = scoreOf(*rules_, sheet, a.id);
    out.print(std::format("  {:<14} {:>2} ({:+})  save {:+}", a.name, score, rules_->modifier(score),
                          sum(saveBonus(*rules_, sheet, a))));
  }
  const BackgroundDef* background = rules_->background(sheet.background);
  out.print(std::format("{} attribute increases left", increasesLeft(*rules_, sheet)));
  out.print(std::format("background {}, {} of {} skill points left", background ? background->name : "none",
                        pointsLeft(*rules_, sheet), rules_->skillPoints(sheet.level)));
  for (const SkillDef& s : rules_->skills) {
    out.print(std::format("  {:<18} {} {:+}  points {}{}", s.name, s.ability, skillModifier(*rules_, sheet, s),
                          pointsIn(sheet, s.id),
                          s.passive ? std::format("  passive {}", passiveScore(*rules_, sheet, s)) : ""));
  }
}

}  // namespace bxbe
