// --- The rules (game/rules.h), on the shipped rules.json ---
#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>

#include "game/rules.h"

using namespace bxbe;

namespace {

std::string fileText(const char* name) {
  std::ifstream in(std::filesystem::path(BXBE_SOURCE_DIR) / "assets/rules" / name, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
Rules shipped() {
  std::string error;
  auto r = parseRules(fileText("rules.json"), error);
  INFO(error);
  REQUIRE(r.has_value());
  return *r;
}
std::string replaced(std::string text, std::string_view from, std::string_view to) {
  const size_t at = text.find(from);
  REQUIRE(at != std::string::npos);
  return text.replace(at, from.size(), to);
}

}  // namespace

TEST_CASE("modifiers and the proficiency bonus are 5e's") {
  const Rules r = shipped();
  CHECK(r.abilities.size() == 6);
  CHECK(r.skills.size() == 19);
  CHECK(r.skill("stealth")->ability == "dex");
  CHECK(r.skill("persuasion")->ability == "cha");
  CHECK(r.skill("history_religion")->shortName == "HNR");
  CHECK(r.ability("str")->colour == 0xff3737);
  CHECK(r.ability("dex")->labelColour == 0xffe35e);
  CHECK(r.maxLevel() == 12);
  const int scores[][2] = {{1, -5}, {8, -1}, {9, -1}, {10, 0}, {11, 0}, {12, 1}, {15, 2}, {20, 5}, {30, 10}};
  for (const auto& s : scores) CHECK(r.modifier(s[0]) == s[1]);
  for (int level = 1; level <= 12; ++level) CHECK(r.proficiency(level) == 2 + (level - 1) / 4);
}

TEST_CASE("a save adds the ability and the rank's share of proficiency") {
  const Rules r = shipped();
  Sheet s;
  s.level = 5;  // +3
  s.scores = {{"dex", 16}, {"wis", 8}};
  s.saves = {{"dex", "proficient"}, {"wis", "half"}, {"cha", "none"}};
  CHECK(sum(saveBonus(r, s, *r.ability("dex"))) == 6);
  CHECK(sum(saveBonus(r, s, *r.ability("wis"))) == 0);  // -1, and half of 3 rounded down
  CHECK(saveBonus(r, s, *r.ability("cha")).size() == 1);
  CHECK(sum(saveBonus(r, s, *r.ability("str"))) == 0);  // not on the sheet: the default, 10
}

TEST_CASE("a skill is its ability's modifier, the background's boost and its points, and rolls that alone") {
  const Rules r = shipped();
  Sheet s;
  s.scores = {{"dex", 16}, {"cha", 8}, {"wis", 14}};
  const SkillDef& stealth = *r.skill("stealth");
  CHECK(skillModifier(r, s, stealth) == 3);
  s.scores["str"] = 13;
  CHECK(skillModifier(r, s, *r.skill("might")) == 1);  // 13 Strength is +1 Might
  s.skills["stealth"] = 2;
  CHECK(skillModifier(r, s, stealth) == 5);
  CHECK(sum(skillBonus(r, s, stealth)) == 5);  // not the ability's 3 on top
  CHECK(sum(skillBonus(r, s, *r.skill("acrobatics"))) == 3);
  CHECK(sum(skillBonus(r, s, *r.skill("persuasion"))) == -1);
  s.background = "criminal";
  CHECK(skillModifier(r, s, stealth) == 6);
  CHECK(sum(skillBonus(r, s, *r.skill("deception"))) == 0);  // -1 and 1

  CHECK(r.skill("perception")->passive);
  CHECK_FALSE(stealth.passive);
  CHECK(passiveScore(r, s, *r.skill("perception")) == 12);
  s.skills["perception"] = 3;
  CHECK(passiveScore(r, s, *r.skill("perception")) == 15);
}

TEST_CASE("armour class with none worn: 10 and Dexterity's modifier") {
  const Rules r = shipped();
  Sheet s;
  CHECK(armourClass(r, s) == 10);
  s.scores["dex"] = 15;
  CHECK(armourClass(r, s) == 12);
}

TEST_CASE("skill points: so many a level, so many in one skill") {
  const Rules r = shipped();
  CHECK(r.skillPoints(1) == 8);
  CHECK(r.skillPoints(12) == 19);
  Sheet s;
  CHECK(pointsLeft(r, s) == 8);
  s.skills = {{"stealth", 3}, {"arcana", 3}, {"might", 1}};
  CHECK(pointsLeft(r, s) == 1);
  CHECK_FALSE(canAddPoint(r, s, "stealth"));  // 3 is the most at level 1
  CHECK(canAddPoint(r, s, "might"));
  s.skills["might"] = 2;
  CHECK_FALSE(canAddPoint(r, s, "insight"));  // none left
  s.level = 5;
  CHECK(canAddPoint(r, s, "stealth"));
  CHECK(pointsLeft(r, s) == 4);
}

TEST_CASE("d20 rolls: advantage, the DC, and naturals by kind") {
  const Rules r = shipped();
  Rng rng = Rng::seeded(7);
  D20Options adv, dis, both, dc12, dc10, dc50;
  adv.advantage = both.advantage = true;
  dis.disadvantage = both.disadvantage = true;
  dc12.dc = 12;
  dc10.dc = 10;
  dc50.dc = 50;
  std::set<int> seen;
  bool one = false, twenty = false;
  for (int i = 0; i < 2000; ++i) {
    const D20Roll high = rollD20(rng, r, RollKind::Check, {}, adv);
    REQUIRE(high.dice.size() == 2);
    CHECK(high.natural == std::max(high.dice[0], high.dice[1]));
    const D20Roll low = rollD20(rng, r, RollKind::Check, {}, dis);
    REQUIRE(low.dice.size() == 2);
    CHECK(low.natural == std::min(low.dice[0], low.dice[1]));
    CHECK(rollD20(rng, r, RollKind::Check, {}, both).dice.size() == 1);

    const D20Roll save = rollD20(rng, r, RollKind::Save, {{"a", 3}, {"b", -1}}, dc12);
    seen.insert(save.natural);
    CHECK(save.total == save.natural + 2);
    CHECK(*save.success == (save.total >= 12));
    CHECK_FALSE(save.settled);
    // A save no total can fail: a 1 doesn't settle it, as it would a check.
    CHECK(*rollD20(rng, r, RollKind::Save, {{"a", 50}}, dc10).success);

    const D20Roll sure = rollD20(rng, r, RollKind::Check, {{"a", 50}}, dc10);
    CHECK(*sure.success == (sure.natural != 1));
    one = one || sure.natural == 1;
    const D20Roll hopeless = rollD20(rng, r, RollKind::Attack, {}, dc50);
    CHECK(*hopeless.success == (hopeless.natural == 20));
    twenty = twenty || hopeless.natural == 20;
  }
  CHECK(seen.size() == 20);
  CHECK(one);
  CHECK(twenty);
  CHECK_FALSE(rollD20(rng, r, RollKind::Check, {}).success.has_value());

  Rng a = Rng::seeded(3), b = Rng::seeded(3);
  for (int i = 0; i < 20; ++i) {
    CHECK(rollD20(a, r, RollKind::Check, {}).natural == rollD20(b, r, RollKind::Check, {}).natural);
  }
}

TEST_CASE("rolled scores: the median of three d20s, 3 to 18 kept") {
  const Rules r = shipped();
  Rng rng = Rng::seeded(11);
  std::set<int> seen;
  int discarded = 0;
  double total = 0;
  constexpr int kRolls = 20000;
  for (int i = 0; i < kRolls; ++i) {
    const ScoreRoll s = rollScore(rng, r);
    REQUIRE(s.dice.size() == 3);
    const int low = std::min({s.dice[0], s.dice[1], s.dice[2]}), high = std::max({s.dice[0], s.dice[1], s.dice[2]});
    CHECK(s.value == s.dice[0] + s.dice[1] + s.dice[2] - low - high);
    seen.insert(s.value);
    discarded += s.discarded;
    total += s.value;
  }
  CHECK(*seen.begin() == 3);  // 3 and 18 themselves are kept
  CHECK(*seen.rbegin() == 18);
  CHECK(discarded > 0);
  CHECK(total / kRolls == doctest::Approx(10.5).epsilon(0.02));

  Rules floor = r;  // off as shipped
  CHECK(r.roll.rerollSetUnder == 0);
  floor.roll.rerollSetUnder = 60;
  bool under = false;
  for (int i = 0; i < 200; ++i) {
    int plain = 0, kept = 0;
    for (const ScoreRoll& s : rollScoreSet(rng, r)) plain += s.value;
    const std::vector<ScoreRoll> set = rollScoreSet(rng, floor);
    CHECK(set.size() == 6);
    for (const ScoreRoll& s : set) kept += s.value;
    under = under || plain < 60;
    CHECK(kept >= 60);
  }
  CHECK(under);
}

TEST_CASE("built scores: 5e's 27 points, 8 to 15") {
  const Rules r = shipped();
  CHECK(r.build.most() == 15);
  CHECK(*buildCost(r, 13) == 5);
  CHECK(*buildCost(r, 15) == 9);
  CHECK_FALSE(buildCost(r, 16).has_value());
  CHECK_FALSE(buildCost(r, 7).has_value());
  Sheet s;
  s.scores = {{"str", 15}, {"dex", 14}, {"con", 13}, {"int", 12}, {"wis", 10}, {"cha", 8}};
  CHECK(*buildPointsLeft(r, s) == 0);
  s.scores["cha"] = 18;
  CHECK_FALSE(buildPointsLeft(r, s).has_value());
}

TEST_CASE("an attribute goes up at each odd level from 3, to 20") {
  const Rules r = shipped();
  Sheet s;
  s.scores = {{"dex", 15}, {"str", 19}};
  CHECK(increasesLeft(r, s) == 0);
  s.level = 2;
  CHECK_FALSE(canIncrease(r, s, "dex"));
  s.level = 3;
  CHECK(canIncrease(r, s, "dex"));
  s.increases["dex"] = 1;
  CHECK(scoreOf(r, s, "dex") == 16);
  CHECK(skillModifier(r, s, *r.skill("stealth")) == 3);  // and its skills with it
  CHECK_FALSE(canIncrease(r, s, "dex"));
  s.level = 12;
  CHECK(increasesLeft(r, s) == 4);
  s.increases["str"] = 1;
  CHECK(scoreOf(r, s, "str") == 20);
  CHECK_FALSE(canIncrease(r, s, "str"));

  std::string error;
  CHECK(parseSheet(R"({"name": "B", "level": 5, "increases": {"dex": 2}})", r, error).has_value());
  CHECK_FALSE(parseSheet(R"({"name": "B", "level": 4, "increases": {"dex": 2}})", r, error).has_value());
}

TEST_CASE("dice notation") {
  const auto d = parseDice("2d6+3");
  REQUIRE(d.has_value());
  CHECK(d->count == 2);
  CHECK(d->sides == 6);
  CHECK(d->flat == 3);
  CHECK(parseDice("d8")->count == 1);
  CHECK(parseDice("1D4-1")->flat == -1);
  for (const char* bad : {"", "6", "2d", "0d6", "2d0", "2d6+", "2d6+-1", "2d6x", "xd6", "-1d6"}) {
    CAPTURE(bad);
    CHECK_FALSE(parseDice(bad).has_value());
  }
  Rng rng = Rng::seeded(1);
  for (int i = 0; i < 200; ++i) {
    const DiceRoll r = rollDice(rng, *d);
    CHECK(r.dice.size() == 2);
    CHECK(r.total >= 5);
    CHECK(r.total <= 15);
  }
}

TEST_CASE("the rules are the file's: a new ability, skill and modifier need no code") {
  std::string error;
  std::string text = replaced(fileText("rules.json"), "\"abilities\": [", "\"abilities\": [{\"id\": \"luck\", \"name\": \"Luck\", "
                              "\"skills\": [{\"id\": \"gambling\", \"name\": \"Gambling\"}]},");
  text = replaced(text, "\"pointsPer\": 2", "\"pointsPer\": 1");
  const auto r = parseRules(text, error);
  REQUIRE(r.has_value());
  const auto s = parseSheet(
      R"({"name": "B", "level": 1, "scores": {"luck": 14}, "skills": {"gambling": 2}})", *r, error);
  REQUIRE(s.has_value());
  CHECK(sum(skillBonus(*r, *s, *r->skill("gambling"))) == 6);  // 4 (a point of modifier each past 10) and 2
}

TEST_CASE("mistakes in the rules and sheets are refused with a reason") {
  const std::string good = fileText("rules.json");
  const std::string badRules[] = {"{",
                                  "{}",
                                  replaced(good, "\"id\": \"stealth\"", "\"id\": \"arcana\""),
                                  replaced(good, "\"id\": \"dex\"", "\"id\": \"str\""),
                                  replaced(good, "\"pointsPer\": 2", "\"pointsPer\": 0"),
                                  replaced(good, "[2, 2,", "[2.5, 2,"),
                                  replaced(good, "[3, 3,", "[3,"),
                                  replaced(good, "#ff3737", "#ff37"),
                                  replaced(good, "\"base\": 10, \"ability\": \"dex\"", "\"base\": 10, \"ability\": \"dx\""),
                                  replaced(good, "\"dice\": 3", "\"dice\": 4"),
                                  replaced(good, "\"keepTo\": 18", "\"keepTo\": 21"),
                                  replaced(good, "{\"insight\": 1,", "{\"insigt\": 2,")};
  for (const std::string& bad : badRules) {
    std::string error;
    CHECK_FALSE(parseRules(bad, error).has_value());
    CHECK_FALSE(error.empty());
  }

  const Rules r = shipped();
  std::string error;
  CHECK(parseSheet(fileText("characters/bob.json"), r, error).has_value());
  CHECK(parseSheet(fileText("characters/blue.json"), r, error).has_value());
  for (const char* bad :
       {R"({"level": 1})", R"({"name": "B", "level": 13})", R"({"name": "B", "level": 1, "scores": {"dx": 10}})",
        R"({"name": "B", "level": 1, "scores": {"dex": 31}})",
        R"({"name": "B", "level": 1, "skills": {"stealth": 4}})", R"({"name": "B", "level": 1, "background": "king"})",
        R"({"name": "B", "level": 1, "skills": {"stealth": 3, "arcana": 3, "might": 3}})", R"({"name": "B", "level": 1, "saves": []})"}) {
    CAPTURE(bad);
    error.clear();
    CHECK_FALSE(parseSheet(bad, r, error).has_value());
    CHECK_FALSE(error.empty());
  }
}
