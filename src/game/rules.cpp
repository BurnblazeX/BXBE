#include "game/rules.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <utility>

#include "engine/common.h"
#include "engine/json.h"

namespace bxbe {
namespace {

using Ranks = std::map<std::string, std::string, std::less<>>;

template <typename T>
const T* byId(const std::vector<T>& list, std::string_view id) {
  const auto it = std::find_if(list.begin(), list.end(), [&](const T& t) { return t.id == id; });
  return it == list.end() ? nullptr : &*it;
}

// Whole, and small enough that nothing added up from it overflows.
bool readInt(const JsonValue* v, int* out) {
  if (!v || !v->isInteger() || std::abs(v->asNumber()) > 1e6) return false;
  *out = static_cast<int>(v->asNumber());
  return true;
}
bool readText(const JsonValue* v, std::string* out) {
  if (!v || !v->isString() || v->asString().empty()) return false;
  *out = v->asString();
  return true;
}
bool readBool(const JsonValue* v, bool* out) {
  if (!v || !v->isBool()) return false;
  *out = v->asBool();
  return true;
}

// Kept as it was when there's none.
bool readColour(const JsonValue* v, uint32_t* out) {  // "#rrggbb"
  if (!v) return true;
  if (!v->isString() || v->asString().size() != 7 || v->asString()[0] != '#') return false;
  const std::string& s = v->asString();
  const auto r = std::from_chars(s.data() + 1, s.data() + 7, *out, 16);
  return r.ec == std::errc{} && r.ptr == s.data() + 7;
}
// "short", or the name's first three letters.
bool readShort(const JsonValue& json, const std::string& name, std::string* out) {
  *out = name.substr(0, 3);
  return !json.get("short") || readText(json.get("short"), out);
}

// A list of {"id", "name", ...}, ids unique; `more` reads the rest of an entry.
template <typename T, typename Fn>
bool readList(const JsonValue& json, const char* key, std::vector<T>* out, std::string& error, Fn more) {
  const JsonValue* list = json.get(key);
  if (!list || !list->isArray() || list->asArray().empty()) {
    error = std::format("\"{}\" needs a list with something in it", key);
    return false;
  }
  for (const JsonValue& v : list->asArray()) {
    T t;
    if (!readText(v.get("id"), &t.id) || !readText(v.get("name"), &t.name)) {
      error = std::format("\"{}\": each needs an \"id\" and a \"name\"", key);
      return false;
    }
    if (byId(*out, t.id)) {
      error = std::format("\"{}\": {} is there twice", key, t.id);
      return false;
    }
    if (!more(v, t)) return false;
    out->push_back(std::move(t));
  }
  return true;
}

RollParts withRank(const Rules& rules, const Sheet& sheet, RollParts parts, const Ranks& ranks, std::string_view id) {
  const auto it = ranks.find(id);
  const RankDef* rank = it == ranks.end() ? nullptr : rules.rank(it->second);
  if (!rank) return parts;
  const int value = static_cast<int>(std::floor(rules.proficiency(sheet.level) * rank->times));
  if (value) parts.push_back({rank->name, value});
  return parts;
}

}  // namespace

int Rules::modifier(int score) const {
  return static_cast<int>(std::floor(static_cast<double>(score - modifierZeroAt) / modifierPointsPer));
}
int Rules::proficiency(int level) const {
  return proficiencyByLevel[static_cast<size_t>(std::clamp(level, 1, maxLevel()) - 1)];
}
const AbilityDef* Rules::ability(std::string_view id) const { return byId(abilities, id); }
const SkillDef* Rules::skill(std::string_view id) const { return byId(skills, id); }
const RankDef* Rules::rank(std::string_view id) const { return byId(ranks, id); }
const BackgroundDef* Rules::background(std::string_view id) const { return byId(backgrounds, id); }
int Rules::skillPoints(int level) const {
  return pointsAtLevelOne + pointsPerLevel * (std::clamp(level, 1, maxLevel()) - 1);
}
int Rules::mostPoints(int level) const {
  return mostPointsByLevel[static_cast<size_t>(std::clamp(level, 1, maxLevel()) - 1)];
}

std::optional<Rules> parseRules(std::string_view text, std::string& error) {
  const auto json = parseJson(text);
  if (!json || !json->isObject()) {
    error = "not a JSON object";
    return std::nullopt;
  }
  Rules r;
  if (!readList(*json, "abilities", &r.abilities, error, [&](const JsonValue& v, AbilityDef& a) {
        bool shown = readShort(v, a.name, &a.shortName) && readColour(v.get("colour"), &a.colour);
        a.labelColour = a.colour;
        shown = shown && readColour(v.get("labelColour"), &a.labelColour);
        if (!shown) {
          error = std::format("ability {}: \"short\" is text, \"colour\" and \"labelColour\" are like \"#ff3737\"", a.id);
          return false;
        }
        // Its skills, if it has any; ids unique over every ability's.
        return !v.get("skills") || readList(v, "skills", &r.skills, error, [&](const JsonValue& k, SkillDef& s) {
          s.ability = a.id;
          if (!readShort(k, s.name, &s.shortName)) {
            error = std::format("skill {}: \"short\" is text", s.id);
            return false;
          }
          if (!k.get("passive") || readBool(k.get("passive"), &s.passive)) return true;
          error = std::format("skill {}: \"passive\" is true or false", s.id);
          return false;
        });
      })) {
    return std::nullopt;
  }
  if (!readList(*json, "ranks", &r.ranks, error, [&](const JsonValue& v, RankDef& k) {
        const JsonValue* times = v.get("times");
        if (times && times->isNumber() && std::abs(times->asNumber()) <= 100) {
          k.times = times->asNumber();
          return true;
        }
        error = std::format("rank {} needs \"times\", what it multiplies the proficiency bonus by", k.id);
        return false;
      })) {
    return std::nullopt;
  }
  const JsonValue* score = json->get("score");
  if (!score || !readInt(score->get("min"), &r.scoreMin) || !readInt(score->get("max"), &r.scoreMax) ||
      !readInt(score->get("default"), &r.scoreDefault) || r.scoreMin > r.scoreDefault || r.scoreDefault > r.scoreMax) {
    error = "\"score\" needs a \"min\", \"default\" and \"max\", in that order of size";
    return std::nullopt;
  }
  const JsonValue* modifier = json->get("modifier");
  if (!modifier || !readInt(modifier->get("zeroAt"), &r.modifierZeroAt) ||
      !readInt(modifier->get("pointsPer"), &r.modifierPointsPer) || r.modifierPointsPer < 1) {
    error = "\"modifier\" needs \"zeroAt\" and a \"pointsPer\" of at least 1";
    return std::nullopt;
  }
  const JsonValue* levels = json->get("proficiencyByLevel");
  bool levelsOk = levels && levels->isArray() && !levels->asArray().empty();
  if (levelsOk) {
    for (const JsonValue& v : levels->asArray()) {
      int bonus = 0;
      levelsOk = levelsOk && readInt(&v, &bonus);
      r.proficiencyByLevel.push_back(bonus);
    }
  }
  if (!levelsOk) {
    error = "\"proficiencyByLevel\" needs a whole number for each level";
    return std::nullopt;
  }
  const auto readInts = [](const JsonValue* list, std::vector<int>* out) {
    if (!list || !list->isArray()) return false;
    for (const JsonValue& v : list->asArray()) {
      if (!readInt(&v, &out->emplace_back())) return false;
    }
    return true;
  };
  const JsonValue* roll = json->get("rollScores");
  if (!roll || !readInt(roll->get("dice"), &r.roll.dice) || !readInt(roll->get("sides"), &r.roll.sides) ||
      !readInt(roll->get("keepFrom"), &r.roll.keepFrom) || !readInt(roll->get("keepTo"), &r.roll.keepTo) ||
      !readBool(roll->get("placeFreely"), &r.roll.placeFreely) ||
      !readInt(roll->get("rerollSetUnder"), &r.roll.rerollSetUnder) || r.roll.dice < 1 || r.roll.dice > 9 ||
      r.roll.dice % 2 == 0 || r.roll.sides < 1 || r.roll.keepFrom < 1 || r.roll.keepFrom > r.roll.keepTo ||
      r.roll.keepTo > r.roll.sides || r.roll.keepFrom < r.scoreMin || r.roll.keepTo > r.scoreMax) {
    error = "\"rollScores\" needs an odd number of \"dice\" (to 9), \"sides\", \"keepFrom\" to \"keepTo\" within the dice and the scores, \"placeFreely\" and \"rerollSetUnder\"";
    return std::nullopt;
  }
  const JsonValue* build = json->get("buildScores");
  if (!build || !readInt(build->get("points"), &r.build.points) || !readInt(build->get("start"), &r.build.start) ||
      !readInts(build->get("costs"), &r.build.costs) || r.build.costs.empty() || r.build.start < r.scoreMin ||
      r.build.most() > r.scoreMax) {
    error = "\"buildScores\" needs \"points\", a \"start\" and the \"costs\" from it up, within the scores";
    return std::nullopt;
  }
  const JsonValue* increases = json->get("increases");
  if (!increases || !readInts(increases->get("atLevels"), &r.increases.atLevels) ||
      !readInt(increases->get("amount"), &r.increases.amount) || r.increases.amount < 1 ||
      !readInt(increases->get("upTo"), &r.increases.upTo) || r.increases.upTo > r.scoreMax) {
    error = "\"increases\" needs \"atLevels\", an \"amount\" of at least 1 and \"upTo\", within the scores";
    return std::nullopt;
  }
  if (!readInt(json->get("passiveBase"), &r.passiveBase)) {
    error = "\"passiveBase\" needs a whole number";
    return std::nullopt;
  }
  const JsonValue* armour = json->get("armour");
  if (!armour || !readInt(armour->get("base"), &r.armour.base) || !readText(armour->get("ability"), &r.armour.ability) ||
      !r.ability(r.armour.ability)) {
    error = "\"armour\" needs a \"base\" and an \"ability\" from the abilities";
    return std::nullopt;
  }
  const JsonValue* points = json->get("skillPoints");
  const JsonValue* most = points ? points->get("mostInOneByLevel") : nullptr;
  bool pointsOk = points && readInt(points->get("atLevelOne"), &r.pointsAtLevelOne) && r.pointsAtLevelOne >= 0 &&
                  readInt(points->get("perLevel"), &r.pointsPerLevel) && r.pointsPerLevel >= 0 &&
                  readInt(points->get("bonusPerPoint"), &r.bonusPerPoint) && most && most->isArray() &&
                  most->asArray().size() == r.proficiencyByLevel.size();
  if (pointsOk) {
    for (const JsonValue& v : most->asArray()) {
      int n = 0;
      pointsOk = pointsOk && readInt(&v, &n) && n >= 0 && n <= 100;
      r.mostPointsByLevel.push_back(n);
    }
  }
  if (!pointsOk) {
    error = "\"skillPoints\" needs \"atLevelOne\", \"perLevel\", \"bonusPerPoint\" and \"mostInOneByLevel\", as many as the levels";
    return std::nullopt;
  }
  if (!readList(*json, "backgrounds", &r.backgrounds, error, [&](const JsonValue& v, BackgroundDef& b) {
        const JsonValue* boosts = v.get("skills");
        bool ok = boosts && boosts->isObject();
        if (ok) {
          for (const auto& [id, boost] : boosts->asObject()) ok = ok && r.skill(id) && readInt(&boost, &b.skills[id]);
        }
        if (!ok) error = std::format("background {} needs \"skills\" from the skills, each with what it adds", b.id);
        return ok;
      })) {
    return std::nullopt;
  }
  const JsonValue* naturals = json->get("naturals");
  constexpr const char* kKinds[] = {"check", "save", "attack"};  // RollKind's order
  for (size_t i = 0; i < r.naturals.size(); ++i) {
    const JsonValue* n = naturals ? naturals->get(kKinds[i]) : nullptr;
    if (!n || !readBool(n->get("oneFails"), &r.naturals[i].oneFails) ||
        !readBool(n->get("twentySucceeds"), &r.naturals[i].twentySucceeds)) {
      error = std::format("\"naturals\": {} needs \"oneFails\" and \"twentySucceeds\", true or false", kKinds[i]);
      return std::nullopt;
    }
  }
  const JsonValue* difficulties = json->get("difficulties");
  if (!difficulties || !difficulties->isObject()) {
    error = "\"difficulties\" needs names with their DCs";
    return std::nullopt;
  }
  for (const auto& [name, v] : difficulties->asObject()) {
    if (!readInt(&v, &r.difficulties[name])) {
      error = std::format("difficulty {} needs a whole number", name);
      return std::nullopt;
    }
  }
  return r;
}

std::optional<Sheet> parseSheet(std::string_view text, const Rules& rules, std::string& error) {
  const auto json = parseJson(text);
  if (!json || !json->isObject()) {
    error = "not a JSON object";
    return std::nullopt;
  }
  Sheet s;
  if (!readText(json->get("name"), &s.name)) {
    error = "needs a \"name\"";
    return std::nullopt;
  }
  if (!readInt(json->get("level"), &s.level) || s.level < 1 || s.level > rules.maxLevel()) {
    error = std::format("\"level\" needs to be 1 to {}", rules.maxLevel());
    return std::nullopt;
  }
  for (const char* key : {"scores", "saves", "skills"}) {
    if (const JsonValue* v = json->get(key); v && !v->isObject()) {
      error = std::format("\"{}\" needs to be an object", key);
      return std::nullopt;
    }
  }
  if (const JsonValue* scores = json->get("scores")) {
    for (const auto& [id, v] : scores->asObject()) {
      int score = 0;
      if (!rules.ability(id) || !readInt(&v, &score) || score < rules.scoreMin || score > rules.scoreMax) {
        error = std::format("score {}: needs an ability of the rules and {} to {}", id, rules.scoreMin, rules.scoreMax);
        return std::nullopt;
      }
      s.scores[id] = score;
    }
  }
  if (const JsonValue* increases = json->get("increases")) {
    bool ok = increases->isObject();
    if (ok) {
      for (const auto& [id, v] : increases->asObject()) {
        ok = ok && rules.ability(id) && readInt(&v, &s.increases[id]) && s.increases[id] >= 0;
      }
    }
    if (!ok || increasesLeft(rules, s) < 0) {
      error = std::format("\"increases\" needs abilities of the rules and how many each was given, within level {}'s", s.level);
      return std::nullopt;
    }
  }
  if (const JsonValue* saves = json->get("saves")) {
    for (const auto& [id, v] : saves->asObject()) {
      if (!rules.ability(id) || !v.isString() || !rules.rank(v.asString())) {
        error = std::format("\"saves\": {} isn't in the rules, or its rank isn't", id);
        return std::nullopt;
      }
      s.saves[id] = v.asString();
    }
  }
  for (const auto& [key, out] : {std::pair{"race", &s.race}, {"class", &s.className}, {"subclass", &s.subclass}}) {
    const JsonValue* v = json->get(key);
    if (!v) continue;
    if (!v->isString()) {
      error = std::format("\"{}\" is text", key);
      return std::nullopt;
    }
    *out = v->asString();
  }
  if (const JsonValue* background = json->get("background")) {
    if (!background->isString() || (!background->asString().empty() && !rules.background(background->asString()))) {
      error = "\"background\" isn't in the rules";
      return std::nullopt;
    }
    s.background = background->asString();
  }
  if (const JsonValue* skills = json->get("skills")) {
    for (const auto& [id, v] : skills->asObject()) {
      int points = 0;
      if (!rules.skill(id) || !readInt(&v, &points) || points < 0 || points > rules.mostPoints(s.level)) {
        error = std::format("\"skills\": {} needs to be in the rules, with 0 to {} points", id, rules.mostPoints(s.level));
        return std::nullopt;
      }
      s.skills[id] = points;
    }
  }
  if (pointsLeft(rules, s) < 0) {
    error = std::format("\"skills\": more than the {} points of level {}", rules.skillPoints(s.level), s.level);
    return std::nullopt;
  }
  return s;
}

int scoreOf(const Rules& rules, const Sheet& sheet, std::string_view ability) {
  const auto it = sheet.scores.find(ability);
  const int base = it == sheet.scores.end() ? rules.scoreDefault : it->second;
  // Increases stop at upTo; a score already past it keeps what it has.
  return std::max(base, std::min(base + increasesIn(sheet, ability) * rules.increases.amount, rules.increases.upTo));
}
int increasesIn(const Sheet& sheet, std::string_view ability) {
  const auto it = sheet.increases.find(ability);
  return it == sheet.increases.end() ? 0 : it->second;
}
int increasesLeft(const Rules& rules, const Sheet& sheet) {
  int left = 0;
  for (const int level : rules.increases.atLevels) left += level <= sheet.level;
  for (const auto& [id, given] : sheet.increases) left -= given;
  return left;
}
bool canIncrease(const Rules& rules, const Sheet& sheet, std::string_view ability) {
  return increasesLeft(rules, sheet) > 0 && scoreOf(rules, sheet, ability) < rules.increases.upTo;
}

ScoreRoll rollScore(Rng& rng, const Rules& rules) {
  ScoreRoll r;
  const auto throwDice = [&] {
    r.dice.clear();
    for (int i = 0; i < rules.roll.dice; ++i) r.dice.push_back(static_cast<int>(rng.range(1, rules.roll.sides)));
    std::vector<int> sorted = r.dice;
    std::sort(sorted.begin(), sorted.end());
    r.value = sorted[sorted.size() / 2];
  };
  throwDice();
  // Rules that keep next to nothing mustn't hang: the last throw is then held to them.
  while ((r.value < rules.roll.keepFrom || r.value > rules.roll.keepTo) && r.discarded < 10000) {
    ++r.discarded;
    throwDice();
  }
  r.value = std::clamp(r.value, rules.roll.keepFrom, rules.roll.keepTo);
  return r;
}
std::vector<ScoreRoll> rollScoreSet(Rng& rng, const Rules& rules) {
  std::vector<ScoreRoll> set;
  for (int tries = 0; tries < 1000; ++tries) {  // a total no set reaches mustn't hang
    set.clear();
    int total = 0;
    for (size_t i = 0; i < rules.abilities.size(); ++i) total += set.emplace_back(rollScore(rng, rules)).value;
    if (total >= rules.roll.rerollSetUnder) break;
  }
  return set;
}
std::optional<int> buildCost(const Rules& rules, int score) {
  if (score < rules.build.start || score > rules.build.most()) return std::nullopt;
  return rules.build.costs[static_cast<size_t>(score - rules.build.start)];
}
std::optional<int> buildPointsLeft(const Rules& rules, const Sheet& sheet) {
  int left = rules.build.points;
  for (const AbilityDef& a : rules.abilities) {
    const auto it = sheet.scores.find(a.id);
    const auto cost = buildCost(rules, it == sheet.scores.end() ? rules.scoreDefault : it->second);
    if (!cost) return std::nullopt;
    left -= *cost;
  }
  return left;
}

int pointsIn(const Sheet& sheet, std::string_view skill) {
  const auto it = sheet.skills.find(skill);
  return it == sheet.skills.end() ? 0 : it->second;
}
int backgroundBoost(const Rules& rules, const Sheet& sheet, std::string_view skill) {
  const BackgroundDef* b = rules.background(sheet.background);
  if (!b) return 0;
  const auto it = b->skills.find(skill);
  return it == b->skills.end() ? 0 : it->second;
}
int skillModifier(const Rules& rules, const Sheet& sheet, const SkillDef& skill) {
  return rules.modifier(scoreOf(rules, sheet, skill.ability)) + backgroundBoost(rules, sheet, skill.id) +
         pointsIn(sheet, skill.id) * rules.bonusPerPoint;
}
int armourClass(const Rules& rules, const Sheet& sheet) {
  return rules.armour.base + rules.modifier(scoreOf(rules, sheet, rules.armour.ability));
}
int passiveScore(const Rules& rules, const Sheet& sheet, const SkillDef& skill) {
  return rules.passiveBase + skillModifier(rules, sheet, skill);
}
int pointsLeft(const Rules& rules, const Sheet& sheet) {
  int left = rules.skillPoints(sheet.level);
  for (const auto& [id, points] : sheet.skills) left -= points;
  return left;
}
bool canAddPoint(const Rules& rules, const Sheet& sheet, std::string_view skill) {
  return pointsLeft(rules, sheet) > 0 && pointsIn(sheet, skill) < rules.mostPoints(sheet.level);
}

int sum(const RollParts& parts) {
  int total = 0;
  for (const RollPart& p : parts) total += p.value;
  return total;
}

RollParts abilityBonus(const Rules& rules, const Sheet& sheet, const AbilityDef& ability) {
  return {{ability.name, rules.modifier(scoreOf(rules, sheet, ability.id))}};
}
RollParts skillBonus(const Rules& rules, const Sheet& sheet, const SkillDef& skill) {
  return {{skill.name, skillModifier(rules, sheet, skill)}};
}
RollParts saveBonus(const Rules& rules, const Sheet& sheet, const AbilityDef& ability) {
  return withRank(rules, sheet, abilityBonus(rules, sheet, ability), sheet.saves, ability.id);
}

D20Roll rollD20(Rng& rng, const Rules& rules, RollKind kind, RollParts parts, const D20Options& options) {
  D20Roll r;
  r.dice.push_back(static_cast<int>(rng.range(1, 20)));
  r.natural = r.dice[0];
  if (options.advantage != options.disadvantage) {
    r.dice.push_back(static_cast<int>(rng.range(1, 20)));
    r.natural = options.advantage ? std::max(r.dice[0], r.dice[1]) : std::min(r.dice[0], r.dice[1]);
  }
  r.parts = std::move(parts);
  r.total = r.natural + sum(r.parts);
  if (options.dc) {
    const Naturals& n = rules.naturals[static_cast<size_t>(kind)];
    r.settled = (r.natural == 1 && n.oneFails) || (r.natural == 20 && n.twentySucceeds);
    r.success = r.settled ? r.natural == 20 : r.total >= *options.dc;
  }
  return r;
}

std::optional<Dice> parseDice(std::string_view text) {
  const size_t d = text.find_first_of("dD");
  if (d == std::string_view::npos) return std::nullopt;
  Dice dice;
  if (d > 0 && !parseInt(text.substr(0, d), &dice.count)) return std::nullopt;
  std::string_view rest = text.substr(d + 1);
  if (const size_t sign = rest.find_first_of("+-"); sign != std::string_view::npos) {
    // from_chars takes a '-' but not a '+'.
    const bool plus = rest[sign] == '+';
    if (!parseInt(rest.substr(plus ? sign + 1 : sign), &dice.flat)) return std::nullopt;
    if (plus && dice.flat < 0) return std::nullopt;  // "+-2"
    rest = rest.substr(0, sign);
  }
  if (!parseInt(rest, &dice.sides)) return std::nullopt;
  if (dice.count < 1 || dice.count > 1000 || dice.sides < 1 || dice.sides > 1000) return std::nullopt;
  if (dice.flat < -100000 || dice.flat > 100000) return std::nullopt;
  return dice;
}

DiceRoll rollDice(Rng& rng, const Dice& dice) {
  DiceRoll r;
  r.total = dice.flat;
  for (int i = 0; i < dice.count; ++i) {
    r.dice.push_back(static_cast<int>(rng.range(1, dice.sides)));
    r.total += r.dice.back();
  }
  return r;
}

}  // namespace bxbe
