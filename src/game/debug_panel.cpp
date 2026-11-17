// The game's sections of the side panel's Debug tab (engine/tools/panel.h):
// the state Game owns, as controls.
#include <imgui.h>

#include <cfloat>
#include <format>

#include "engine/console.h"
#include "engine/cvar.h"
#include "game/game.h"

namespace bxbe {

void Game::addDebugSections() {
  CvarRegistry& cvars = host_.cvars;
  panel_.addDebugSection("Light", [this, &cvars] {
    cvarControl(cvars, "interiors");
    cvarControl(cvars, "interior_dark", "outside, under a lifted roof");
    cvarControl(cvars, "torch_light", "torch light");
    ImGui::Checkbox("carry a torch (T)", &torches_.holding);
    if (ImGui::Button("take placed torches away")) host_.console.exec("torch clear");
  });

  panel_.addDebugSection("Time", [this, &cvars] {
    ImGui::TextUnformatted("hour");
    ImGui::SetNextItemWidth(-FLT_MIN);
    float hour = static_cast<float>(worldClock_.hour());
    const int minutes = static_cast<int>(hour * 60);
    if (ImGui::SliderFloat("##hour", &hour, 0, 24, std::format("{:02}:{:02}", minutes / 60, minutes % 60).c_str())) {
      worldClock_.setHour(hour);
    }
    cvarControl(cvars, "daycycle", "day cycle");
    cvarControl(cvars, "timescale");
  });

  panel_.addDebugSection(
      "Smoke",
      [this] {
        ImGui::TextUnformatted("F casts");
        ImGui::SetNextItemWidth(-FLT_MIN);
        if (ImGui::BeginCombo("##spell", std::string(smoke_.spell().name).c_str())) {
          for (const CloudSpell& spell : kCloudSpells) {
            if (ImGui::Selectable(std::string(spell.name).c_str(), &spell == &smoke_.spell())) smoke_.choose(spell);
          }
          ImGui::EndCombo();
        }
        ImGui::TextUnformatted("at level");
        ImGui::SetNextItemWidth(-FLT_MIN);
        int level = smoke_.level();
        if (ImGui::SliderInt("##level", &level, 1, kMaxCastLevel)) smoke_.setLevel(level);
        if (ImGui::Button("clear the smoke")) smoke_.clear();
      },
      false);
}

}  // namespace bxbe
