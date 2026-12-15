// The player's sheet as a window (Shift+C, or `sheet window`): the plain one
// that rolls and changes it, beside the character screen (character_screen.cpp). A row an ability,
// its skills as tiles beside it, as Bannerlord's: a button rolls, and Enter
// rolls the last one clicked (lit) again; + and - spend and take back points
// and the levels' attribute increases. Roll and Build make new first scores.
#include <imgui.h>

#include <algorithm>
#include <format>
#include <utility>

#include "game/sheets.h"

namespace bxbe {
namespace {

// The rank of a save, as a list to choose from.
void rankCombo(const Rules& rules, std::map<std::string, std::string, std::less<>>& ranks, const std::string& id, float width) {
  const auto it = ranks.find(id);
  const RankDef* now = it == ranks.end() ? nullptr : rules.rank(it->second);
  ImGui::SetNextItemWidth(width);
  if (ImGui::BeginCombo("##rank", now ? now->name.c_str() : "-", ImGuiComboFlags_NoArrowButton)) {
    for (const RankDef& r : rules.ranks) {
      if (ImGui::Selectable(r.name.c_str(), &r == now)) ranks[id] = r.id;
    }
    ImGui::EndCombo();
  }
}

std::string_view firstSkillOf(const Rules& rules, const AbilityDef& a) {
  for (const SkillDef& s : rules.skills) {
    if (s.ability == a.id) return s.id;
  }
  return {};
}

}  // namespace

void Sheets::rollButton(const std::string& label, float width, const AbilityDef& ability, const SkillDef* skill, bool save) {
  const Chosen mine{ability.id, skill ? skill->id : "", save};
  const bool lit = chosen_ == mine;
  if (lit) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
  if (ImGui::Button(label.c_str(), ImVec2(width, 0))) {
    chosen_ = mine;
    roll(ability, skill, save, options_);
  }
  if (lit) ImGui::PopStyleColor();
}

// A skill's tile: its name (press it to roll), a place for its icon, its
// bonus, and its points as pips.
void Sheets::drawSkill(const AbilityDef& a, const SkillDef& s) {
  const float em = ImGui::GetFontSize();
  ImGui::PushID(s.id.c_str());
  if (ImGui::BeginChild("##tile", ImVec2(em * 12.8f, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY)) {
    const float width = ImGui::GetContentRegionAvail().x;
    if (s.passive) {
      ImGui::AlignTextToFramePadding();
      ImGui::TextUnformatted(s.name.c_str());
    } else {
      rollButton(s.name + "###roll", width, a, &s, false);
    }
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImU32 line = ImGui::GetColorU32(ImGuiCol_TextDisabled), full = ImGui::GetColorU32(ImGuiCol_ButtonActive);
    const float icon = em * 3.2f;
    ImVec2 at = ImGui::GetCursorScreenPos();
    draw->AddRect(at, ImVec2(at.x + icon, at.y + icon), line);  // the icon's, once there's art
    ImGui::Dummy(ImVec2(icon, icon));
    ImGui::SameLine();
    ImGui::BeginGroup();
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.4f);
    ImGui::Text("%+d", skillModifier(*rules_, player_, s));
    ImGui::PopFont();
    if (s.passive) {
      ImGui::SameLine();
      ImGui::Text("passive %d", passiveScore(*rules_, player_, s));
    }
    const int points = pointsIn(player_, s.id), now = rules_->mostPoints(player_.level);
    const int pips = std::max(points, *std::max_element(rules_->mostPointsByLevel.begin(), rules_->mostPointsByLevel.end()));
    const float w = em * 0.5f, h = em, gap = em * 0.2f;
    at = ImGui::GetCursorScreenPos();
    for (int i = 0; i < pips; ++i) {  // those this level can't reach yet are faint
      const ImVec2 p0(at.x + static_cast<float>(i) * (w + gap), at.y), p1(p0.x + w, p0.y + h);
      if (i < points) draw->AddRectFilled(p0, p1, full);
      draw->AddRect(p0, p1, ImGui::GetColorU32(ImGuiCol_Text, i < now ? 1.0f : 0.25f));
    }
    ImGui::Dummy(ImVec2(static_cast<float>(pips) * (w + gap), h));
    ImGui::SameLine();
    ImGui::BeginDisabled(points <= 0);
    if (ImGui::SmallButton("-")) player_.skills[s.id] = points - 1;
    ImGui::EndDisabled();
    ImGui::SameLine(0, gap);
    ImGui::BeginDisabled(!canAddPoint(*rules_, player_, s.id));
    if (ImGui::SmallButton("+")) player_.skills[s.id] = points + 1;
    ImGui::EndDisabled();
    ImGui::EndGroup();
    if (ImGui::IsItemHovered()) {
      std::string from = std::format("{:+} {} {}", rules_->modifier(scoreOf(*rules_, player_, a.id)), a.name,
                                     scoreOf(*rules_, player_, a.id));
      if (const int boost = backgroundBoost(*rules_, player_, s.id)) {
        from += std::format("\n{:+} {}", boost, rules_->background(player_.background)->name);
      }
      if (points) from += std::format("\n{:+} from {} point{}", points * rules_->bonusPerPoint, points, points == 1 ? "" : "s");
      ImGui::SetTooltip("%s", from.c_str());
    }
  }
  ImGui::EndChild();
  ImGui::PopID();
}

void Sheets::drawCreation() {
  const float em = ImGui::GetFontSize();
  if (ImGui::Button("Roll new attributes")) rollScores();
  ImGui::SameLine();
  if (ImGui::Button("Build new attributes")) startBuild();
  if (creating_ == Creating::No) return;
  ImGui::SameLine();
  if (ImGui::Button("Done")) creating_ = Creating::No;
  ImGui::SameLine();

  if (creating_ == Creating::Rolled) {
    ImGui::Text("The middle of %d d%d, %d to %d kept.%s", rules_->roll.dice, rules_->roll.sides, rules_->roll.keepFrom,
                rules_->roll.keepTo, rules_->roll.placeFreely ? " Pick where each goes: the two swap." : "");
    for (size_t i = 0; i < rolled_.size(); ++i) {
      Placed& p = rolled_[i];
      ImGui::PushID(static_cast<int>(i));
      if (i) ImGui::SameLine(0, em);
      ImGui::BeginGroup();
      ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.4f);
      ImGui::Text("%d", p.roll.value);
      ImGui::PopFont();
      ImGui::SameLine();
      std::string dice;
      for (const int d : p.roll.dice) dice += std::format("{}{}", dice.empty() ? "" : " ", d);
      ImGui::TextDisabled("%s", dice.c_str());
      ImGui::BeginDisabled(!rules_->roll.placeFreely);
      ImGui::SetNextItemWidth(em * 10);
      const AbilityDef* on = rules_->ability(p.ability);
      if (ImGui::BeginCombo("##on", on ? on->name.c_str() : "")) {
        for (const AbilityDef& a : rules_->abilities) {
          if (!ImGui::Selectable(a.name.c_str(), &a == on) || &a == on) continue;
          for (Placed& other : rolled_) {
            if (other.ability != a.id) continue;
            std::swap(other.ability, p.ability);
            break;
          }
          for (const Placed& q : rolled_) player_.scores[q.ability] = q.roll.value;
        }
        ImGui::EndCombo();
      }
      ImGui::EndDisabled();
      ImGui::EndGroup();
      ImGui::PopID();
    }
    ImGui::Separator();
    return;
  }

  const std::optional<int> left = buildPointsLeft(*rules_, player_);
  if (!left) {  // a score set from the console to one that can't be built
    ImGui::TextUnformatted("These scores can't be built: press Build to start again.");
    return;
  }
  ImGui::Text("%d of %d points left.", *left, rules_->build.points);
  bool first = true;
  ImGui::PushID("build");  // its + and - apart from the rows' own
  for (const AbilityDef& a : rules_->abilities) {
    ImGui::PushID(a.id.c_str());
    if (!std::exchange(first, false)) ImGui::SameLine(0, em);
    int& score = player_.scores[a.id];
    const std::optional<int> now = buildCost(*rules_, score), up = buildCost(*rules_, score + 1);
    ImGui::BeginGroup();
    ImGui::Text("%-12s %2d", a.name.c_str(), score);
    ImGui::BeginDisabled(score <= rules_->build.start);
    const bool lower = ImGui::Button("-", ImVec2(em * 2, 0));
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!up || *up - *now > *left);
    const bool raise = ImGui::Button("+", ImVec2(em * 2, 0));
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (up) ImGui::TextDisabled("costs %d", *up - *now);
    else ImGui::TextDisabled("most");
    ImGui::EndGroup();
    score += raise - lower;
    ImGui::PopID();
  }
  ImGui::PopID();
  ImGui::Separator();
}

// An ability's row: its own cell, then its skills' tiles.
void Sheets::drawAbility(const AbilityDef& a) {
  const float em = ImGui::GetFontSize();
  ImGui::PushID(a.id.c_str());
  ImGui::BeginGroup();
  const int score = scoreOf(*rules_, player_, a.id), given = increasesIn(player_, a.id);
  ImGui::AlignTextToFramePadding();
  ImGui::Text("%s %d (%+d)", a.name.c_str(), score, rules_->modifier(score));
  ImGui::SameLine(em * 11.5f);  // the levels' increases
  ImGui::BeginDisabled(given <= 0);
  if (ImGui::SmallButton("-")) player_.increases[a.id] = given - 1;
  ImGui::EndDisabled();
  ImGui::SameLine(0, em * 0.2f);
  ImGui::BeginDisabled(!canIncrease(*rules_, player_, a.id));
  if (ImGui::SmallButton("+")) player_.increases[a.id] = given + 1;
  ImGui::EndDisabled();
  rollButton(std::format("Check {:+}###check", sum(abilityBonus(*rules_, player_, a))), em * 5.5f, a, nullptr, false);
  ImGui::SameLine();
  rollButton(std::format("Save {:+}###save", sum(saveBonus(*rules_, player_, a))), em * 5.5f, a, nullptr, true);
  rankCombo(*rules_, player_.saves, a.id, em * 11.5f);
  ImGui::EndGroup();
  for (const SkillDef& s : rules_->skills) {
    if (s.ability != a.id) continue;
    ImGui::SameLine(s.id == firstSkillOf(*rules_, a) ? em * 16.5f : 0);
    drawSkill(a, s);
  }
  ImGui::Separator();
  ImGui::PopID();
}

void Sheets::draw() {
  if (!window) return;
  const float em = ImGui::GetFontSize();
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowSize(ImVec2(std::min(em * 76, vp->WorkSize.x * 0.95f), std::min(em * 58, vp->WorkSize.y * 0.95f)),
                           ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f),
                          ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
  if (!ImGui::Begin("Character sheet (Shift+C)", &window) || !rules_) {
    if (!rules_) ImGui::TextUnformatted("No rules loaded: see `rules reload` in the console.");
    ImGui::End();
    return;
  }

  ImGui::AlignTextToFramePadding();
  ImGui::Text("%s   Level", player_.name.c_str());
  ImGui::SameLine();
  ImGui::SetNextItemWidth(em * 7);
  if (ImGui::InputInt("##level", &player_.level)) player_.level = std::clamp(player_.level, 1, rules_->maxLevel());
  ImGui::SameLine();
  ImGui::Text("Proficiency bonus %+d   Background", rules_->proficiency(player_.level));
  ImGui::SameLine();
  ImGui::SetNextItemWidth(em * 9);
  const BackgroundDef* background = rules_->background(player_.background);
  if (ImGui::BeginCombo("##background", background ? background->name.c_str() : "None")) {
    if (ImGui::Selectable("None", !background)) player_.background.clear();
    for (const BackgroundDef& b : rules_->backgrounds) {
      if (ImGui::Selectable(b.name.c_str(), &b == background)) player_.background = b.id;
    }
    ImGui::EndCombo();
  }
  ImGui::SameLine();
  ImGui::Text("Points left: %d skill, %d attribute", pointsLeft(*rules_, player_), increasesLeft(*rules_, player_));
  drawCreation();

  // What every roll below is made with.
  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted("Roll against");
  ImGui::SameLine();
  bool against = options_.dc.has_value();
  if (ImGui::Checkbox("DC", &against)) options_.dc = against ? std::optional<int>(dc_) : std::nullopt;
  ImGui::SameLine();
  ImGui::BeginDisabled(!against);
  ImGui::SetNextItemWidth(em * 7);
  if (ImGui::InputInt("##dc", &dc_)) {
    dc_ = std::clamp(dc_, 0, 99);
    options_.dc = dc_;
  }
  ImGui::EndDisabled();
  ImGui::SameLine(0, em * 2);
  ImGui::Checkbox("Advantage", &options_.advantage);
  ImGui::SameLine();
  ImGui::Checkbox("Disadvantage", &options_.disadvantage);

  // Enter rolls the chosen one; not while a number (or the console) is being typed.
  const AbilityDef* ability = rules_->ability(chosen_.ability);
  const SkillDef* skill = rules_->skill(chosen_.skill);
  if (!ability || (skill ? skill->ability != ability->id : !chosen_.skill.empty())) {  // none yet, or the rules changed
    ability = &rules_->abilities.front();
    skill = nullptr;
    chosen_ = {ability->id, "", false};
  }
  if (!ImGui::GetIO().WantTextInput &&
      (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false))) {
    roll(*ability, skill, chosen_.save, options_);
  }
  ImGui::Text("Enter rolls: %s %s. Click another below to roll it.", (skill ? skill->name : ability->name).c_str(),
              chosen_.save ? "save" : "check");

  // The last roll, large, where the eye is; its line kept while there's none.
  ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.3f);
  ImGui::TextUnformatted(log_.empty() ? "No rolls yet." : log_.front().c_str());
  ImGui::PopFont();

  for (const AbilityDef& a : rules_->abilities) drawAbility(a);

  ImGui::SeparatorText("Rolls");
  if (ImGui::BeginChild("##rolls", ImVec2(0, std::max(em * 8, ImGui::GetContentRegionAvail().y)))) {
    for (const std::string& line : log_) ImGui::TextWrapped("%s", line.c_str());  // the newest first
  }
  ImGui::EndChild();
  ImGui::End();
}

}  // namespace bxbe
