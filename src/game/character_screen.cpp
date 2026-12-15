// The character screen (C): the user's own design, drawn at its coordinates
// and in its colours, scaled to fit the window. Attributes and skills on the
// left, the character with its slots in the middle, the inventory on the
// right. Tab (or a click on the name) goes on to the next character, C or Esc
// closes it, and the mouse over a number says where it comes from.
//
// What the rules haven't got yet is drawn as designed: the slots and the
// inventory empty (no items), health full, experience empty, and a class or
// race the sheet doesn't name as the word itself.
//
// The type is ImGui's font unless assets/ui/fonts has regular.ttf and bold.ttf.
#include <imgui.h>

#include <algorithm>
#include <array>
#include <format>
#include <span>

#include "engine/devui.h"
#include "game/sheets.h"

namespace bxbe {
namespace {

constexpr uint32_t kPanel = 0x5c5c5c, kPage = 0xcad3db, kPale = 0xe0e0e0, kBlack = 0x000000;
constexpr uint32_t kFigure = 0x7fd6ff, kFigureLine = 0x62c8ff;
constexpr uint32_t kHealth = 0xff6060, kExperience = 0xffcb60, kMain = 0x9c1412, kOff = 0xd16b2d;
// The design's panels lie in this part of its picture.
constexpr float kLeft = 58, kTop = 15, kRight = 1840, kBottom = 1190;
constexpr float kMargin = 20;

// Draws in the design's pixels.
struct Canvas {
  const DevUi& ui;
  ImDrawList* draw;
  ImVec2 origin;
  float scale;
  ImFont *regular, *bold;  // bold: null to thicken the regular

  ImVec2 at(float x, float y) const { return {origin.x + x * scale, origin.y + y * scale}; }
  void rect(float x0, float y0, float x1, float y1, uint32_t rgb, float round = 0) const {
    draw->AddRectFilled(at(x0, y0), at(x1, y1), ui.plain(rgb), round * scale);
  }
  // Filled, with a border inside its edge.
  void box(float x0, float y0, float x1, float y1, uint32_t border, uint32_t fill, float width, float round = 0) const {
    rect(x0, y0, x1, y1, border, round);
    rect(x0 + width, y0 + width, x1 - width, y1 - width, fill, std::max(0.0f, round - width));
  }
  void polygon(std::span<const ImVec2> points, uint32_t rgb) const {
    std::array<ImVec2, 8> p;
    for (size_t i = 0; i < points.size(); ++i) p[i] = at(points[i].x, points[i].y);
    draw->AddConvexPolyFilled(p.data(), static_cast<int>(points.size()), ui.plain(rgb));
  }
  // Centred on a point; made smaller when it's wider than `most`.
  void text(float x, float y, float size, uint32_t rgb, const std::string& s, bool heavy = false, float most = 1e9f) const {
    ImFont* font = heavy && bold ? bold : regular;
    ImVec2 area = font->CalcTextSizeA(size * scale, FLT_MAX, 0, s.c_str());
    if (area.x > most * scale) {
      size *= most * scale / area.x;
      area = font->CalcTextSizeA(size * scale, FLT_MAX, 0, s.c_str());
    }
    const ImVec2 c = at(x, y), p(c.x - area.x * 0.5f, c.y - area.y * 0.5f);
    draw->AddText(font, size * scale, p, ui.plain(rgb), s.c_str());
    if (heavy && !bold) draw->AddText(font, size * scale, ImVec2(p.x + std::max(1.0f, size * scale * 0.04f), p.y), ui.plain(rgb), s.c_str());
  }
  bool over(float x0, float y0, float x1, float y1) const {
    return ImGui::IsWindowHovered() && ImGui::IsMouseHoveringRect(at(x0, y0), at(x1, y1));
  }
};

void slot(const Canvas& c, float x, float y, const char* name, uint32_t border = kPanel) {
  c.box(x, y, x + 108, y + 108, border, kPale, 10);
  c.text(x + 54, y + 55, 23, kBlack, name, false, 84);
}

void bar(const Canvas& c, float x0, float y0, float x1, float y1, uint32_t rgb, float full) {
  c.box(x0, y0, x1, y1, kBlack, kPanel, 4, (y1 - y0) * 0.5f);
  if (full > 0) c.rect(x0 + 4, y0 + 4, x0 + 4 + (x1 - x0 - 8) * std::min(full, 1.0f), y1 - 4, rgb, (y1 - y0) * 0.5f - 4);
}

void figure(const Canvas& c) {
  const auto part = [&](float x0, float y0, float x1, float y1) { c.box(x0, y0, x1, y1, kFigureLine, kFigure, 10); };
  // Each on its own side and mirrored about the middle, x 944.
  const auto both = [&](float x0, float y0, float x1, float y1) {
    part(x0, y0, x1, y1);
    part(1888 - x1, y0, 1888 - x0, y1);
  };
  c.rect(909, 436, 979, 458, kFigureLine);  // the neck
  both(667, 437, 764, 497);                 // forearms, under the hands and upper arms
  both(607, 432, 677, 502);
  both(753, 432, 873, 502);
  both(874, 724, 934, 845);  // shins, under the thighs and feet
  both(868, 835, 939, 875);
  both(868, 643, 939, 734);
  part(864, 563, 1024, 653);
  part(854, 452, 1034, 573);
  part(889, 331, 999, 441);
}

std::string orElse(const std::string& s, const char* none) { return s.empty() ? none : s; }

}  // namespace

const Sheet& Sheets::shown() const {
  const Sheet* other = character(shown_);
  return other ? *other : player_;
}

void Sheets::showNext() {
  const auto next = shown_.empty() ? others_.begin() : others_.upper_bound(shown_);
  shown_ = next == others_.end() ? "" : next->first;
}

void Sheets::drawScreen(const DevUi& ui) {
  if (!screen) return;
  if (!fontsTried_) {
    fontsTried_ = true;
    const auto font = [&](const char* name) -> ImFont* {
      const std::filesystem::path file = dir_.parent_path() / "ui" / "fonts" / name;
      std::error_code ec;
      return std::filesystem::exists(file, ec) ? ImGui::GetIO().Fonts->AddFontFromFileTTF(file.string().c_str()) : nullptr;
    };
    regular_ = font("regular.ttf");
    bold_ = font("bold.ttf");
  }
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(vp->WorkPos);
  ImGui::SetNextWindowSize(vp->WorkSize);
  // The whole window's, so a click on the screen isn't a walk; under the other windows.
  const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoMove |
                                 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoDocking |
                                 ImGuiWindowFlags_NoBringToFrontOnFocus;
  if (!ImGui::Begin("##character", nullptr, flags) || !rules_) {
    if (!rules_) ImGui::TextUnformatted("No rules loaded: see `rules reload` in the console.");
    ImGui::End();
    return;
  }
  if (!ImGui::GetIO().WantTextInput) {
    if (ImGui::IsKeyPressed(ImGuiKey_Tab, false)) showNext();
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) screen = false;
  }

  const float width = kRight - kLeft + 2 * kMargin, height = kBottom - kTop + 2 * kMargin;
  const float scale = std::min(vp->WorkSize.x / width, vp->WorkSize.y / height);
  const Canvas c{ui, ImGui::GetWindowDrawList(),
                 ImVec2(vp->WorkPos.x + (vp->WorkSize.x - (kLeft + kRight) * scale) * 0.5f,
                        vp->WorkPos.y + (vp->WorkSize.y - (kTop + kBottom) * scale) * 0.5f),
                 scale, regular_ ? regular_ : ImGui::GetFont(), bold_};
  const Rules& rules = *rules_;
  const Sheet& sheet = shown();
  std::string tip;  // what the mouse is over
  const float rows = static_cast<float>(rules.abilities.size());

  // --- Attributes ---
  c.rect(58, 48, 493, 587, kPanel);
  c.text(275, 118, 50, kPage, "Attributes", true);
  c.rect(201, 169, 206, 545, kBlack);
  const float step = 379 / rows;
  for (size_t i = 0; i < rules.abilities.size(); ++i) {
    const AbilityDef& a = rules.abilities[i];
    const float y = 169 + step * (static_cast<float>(i) + 0.5f);
    if (i) c.rect(115, y - step * 0.5f - 2, 436, y - step * 0.5f + 2, kBlack);
    const int score = scoreOf(rules, sheet, a.id);
    c.text(158, y, 25, a.labelColour, a.shortName);
    c.text(320, y, 25, kPale, std::format("{} ({:+})", score, rules.modifier(score)), true);
    if (c.over(115, y - step * 0.5f, 436, y + step * 0.5f)) {
      tip = std::format("{}: {}\nSave {:+}", a.name, score, sum(saveBonus(rules, sheet, a)));
    }
  }

  // --- Skills: a row an ability, framed in its colour ---
  c.rect(58, 631, 493, 1174, kPanel);
  c.text(275, 705, 50, kPage, "Skills", true);
  const float tall = 391 / rows;
  const SkillDef* passive = nullptr;
  const auto from = [&](const SkillDef& s) {
    const AbilityDef& a = *rules.ability(s.ability);
    std::string t = std::format("{} {:+}\n{:+} {}", s.name, skillModifier(rules, sheet, s),
                                rules.modifier(scoreOf(rules, sheet, a.id)), a.name);
    if (const int boost = backgroundBoost(rules, sheet, s.id)) t += std::format("\n{:+} {}", boost, rules.background(sheet.background)->name);
    if (const int points = pointsIn(sheet, s.id)) t += std::format("\n{:+} from {} point{}", points * rules.bonusPerPoint, points, points == 1 ? "" : "s");
    return t;
  };
  for (size_t i = 0; i < rules.abilities.size(); ++i) {
    c.rect(94, 751 + tall * static_cast<float>(i), 464, 751 + tall * static_cast<float>(i + 1), rules.abilities[i].colour);
  }
  c.rect(103, 760, 455, 1133, kPanel);
  for (size_t i = 0; i < rules.abilities.size(); ++i) {
    const float y0 = 751 + tall * static_cast<float>(i), y = std::clamp(y0 + tall * 0.5f, 760.0f, 1133.0f);
    if (i) c.rect(103, y0 - 2, 455, y0 + 2, kBlack);
    std::vector<const SkillDef*> row;
    for (const SkillDef& s : rules.skills) {
      if (s.ability != rules.abilities[i].id) continue;
      if (s.passive) passive = passive ? passive : &s;  // its own badge
      else row.push_back(&s);
    }
    const float wide = 352 / static_cast<float>(std::max<size_t>(row.size(), 1));
    for (size_t k = 0; k < row.size(); ++k) {
      const float x = 103 + wide * (static_cast<float>(k) + 0.5f);
      c.text(x, y, 24, kPage, std::format("{} ({:+})", row[k]->shortName, skillModifier(rules, sheet, *row[k])), false, wide - 22);
      if (c.over(x - wide * 0.5f, y0, x + wide * 0.5f, y0 + tall)) tip = from(*row[k]);
    }
  }

  // --- The character ---
  c.box(553, 15, 1336, 1190, kPanel, kPage, 43);
  c.text(944, 118, 50, kBlack, sheet.name, true, 640);
  if (c.over(736, 90, 1154, 145)) {
    tip = "Click, or Tab: the next character";
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) showNext();
  }
  bar(c, 736, 148, 1154, 174, kHealth, 1);
  if (c.over(736, 148, 1154, 174)) tip = "Health: not in the rules yet";
  c.text(944, 209, 36, kBlack,
         std::format("Level {} - {} - {}", sheet.level, orElse(sheet.className, "Class"), orElse(sheet.subclass, "Sub Class")), false, 660);
  const BackgroundDef* background = rules.background(sheet.background);
  c.text(944, 244, 24, kBlack, std::format("{} - {}", orElse(sheet.race, "Race"), background ? background->name : "Background"), false, 660);
  figure(c);
  slot(c, 1040, 268, "Head");
  slot(c, 651, 522, "Hands");
  slot(c, 1094, 563, "Body");
  slot(c, 737, 673, "Legs");
  slot(c, 1040, 733, "Feet");
  slot(c, 1054, 949, "Main", kMain);
  slot(c, 1162, 949, "Off", kOff);
  if (passive) {
    constexpr ImVec2 edge[] = {{618, 967}, {658, 921}, {751, 921}, {791, 967}, {751, 1014}, {658, 1014}};
    constexpr ImVec2 face[] = {{632, 967}, {663, 932}, {746, 932}, {777, 967}, {746, 1003}, {663, 1003}};
    c.polygon(edge, kBlack);
    c.polygon(face, kPanel);
    c.text(704.5f, 948, 22, kPage, passive->shortName);
    c.text(704.5f, 979, 40, kPale, std::format("{:+}", skillModifier(rules, sheet, *passive)));
    if (c.over(618, 921, 791, 1014)) {
      tip = std::format("{}\n\nPassive: notices up to DC {} ({} and the bonus)", from(*passive), passiveScore(rules, sheet, *passive),
                        rules.passiveBase);
    }
  }
  {
    constexpr ImVec2 edge[] = {{904, 903}, {985, 903}, {1009, 984}, {944, 1033}, {879, 984}};
    constexpr ImVec2 face[] = {{912, 912}, {977, 912}, {997, 980}, {944, 1020}, {890, 980}};
    c.polygon(edge, kBlack);
    c.polygon(face, kPanel);
    c.text(944, 932, 22, kPage, "AC");
    c.text(944, 968, 44, kPale, std::to_string(armourClass(rules, sheet)));
    if (c.over(879, 903, 1009, 1033)) {
      const AbilityDef& a = *rules.ability(rules.armour.ability);
      tip = std::format("Armour class, wearing none\n{}\n{:+} {}", rules.armour.base, rules.modifier(scoreOf(rules, sheet, a.id)), a.name);
    }
  }
  c.text(949, 1078, 36, kBlack, "XP", true);
  bar(c, 618, 1099, 1270, 1125, kExperience, 0);
  if (c.over(618, 1060, 1270, 1125)) tip = "Experience: not in the rules yet";

  // --- Inventory ---
  c.rect(1405, 38, 1840, 1174, kPanel);
  c.text(1623, 97, 50, kPage, "Inventory", true);
  c.rect(1427, 157, 1819, 1147, kPage);
  constexpr int kColumns = 5, kRows = 13;
  for (int i = 0; i <= kColumns; ++i) {
    const float x = 1447 + 351.0f * static_cast<float>(i) / kColumns;
    c.rect(x - 2, 178, x + 2, 1125, kBlack);
  }
  for (int i = 0; i <= kRows; ++i) {
    const float y = 180 + 943.0f * static_cast<float>(i) / kRows;
    c.rect(1445, y - 2, 1800, y + 2, kBlack);
  }

  if (!tip.empty()) ImGui::SetTooltip("%s", tip.c_str());
  ImGui::End();
}

}  // namespace bxbe
