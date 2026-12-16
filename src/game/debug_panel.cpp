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
  panel_.addDebugSection("Views", [&cvars] { cvarControl(cvars, "sky_view", "sky seen / AO / lit ground (tier b)"); });

  panel_.addDebugSection("Light", [this, &cvars] {
    ImGui::SeparatorText("ambient (tier b)");
    cvarControl(cvars, "sky_occlusion", "sky occlusion and AO");
    ImGui::SeparatorText("lights");
    cvarControl(cvars, "torch_light_b", "torch light (tier b)", true);
    cvarControl(cvars, "torch_light", "torch light (tier c)", true);
    ImGui::Checkbox("carry a torch (T)", &torches_.holding);
    if (ImGui::Button("take placed torches away")) host_.console.exec("torch clear");
  });

  panel_.addDebugSection("Place lights", [this] { lightTool_.drawPanel(); });  // engine/tools/light_tool.h

  panel_.addDebugSection("Camera", [&cvars] {  // the explore camera's zoom (render/camera.h CameraClose)
    cvarControl(cvars, "cam_zoom_step", "wheel step", true);
    ImGui::SeparatorText("zoomed in");
    cvarControl(cvars, "cam_close_fov", "fov", true);
    cvarControl(cvars, "cam_close_distance", "distance (m)", true);
    cvarControl(cvars, "cam_close_pitch", "pitch", true);
    cvarControl(cvars, "cam_close_ahead", "look ahead (m)", true);
    cvarControl(cvars, "cam_close_up", "look up (m)", true);
  });

  panel_.addDebugSection("Walk", [&cvars] {  // the player's rig's gait (game/body.h, world/gait.h)
    cvarControl(cvars, "gait", "procedural walk");
    cvarControl(cvars, "gait_blend", "fade in / out (s)", true);
    static constexpr const char* kNames[] = {"cadence", "stance", "lift", "heel", "crouch", "bob",
                                             "lean", "arms", "elbows", "twist", "sway", "track",
                                             "reach", "kick", "level", "fold", "bounce"};
    for (const char* gait : {"walk", "sprint"}) {
      ImGui::SeparatorText(gait);
      for (const char* n : kNames) cvarControl(cvars, std::format("{}_{}", gait, n).c_str(), n, true);
    }
  });

  panel_.addDebugSection("Interiors", [&cvars] {
    cvarControl(cvars, "interiors", "lift roofs and walls");
    cvarControl(cvars, "interior_dark", "outside, under a lifted roof", true);
  });

  panel_.addDebugSection("Outline", [this, &cvars] {  // what's in reach to use (game/interactions.h)
    cvarControl(cvars, "outline_width", "width (m)", true);
    cvarControl(cvars, "outline_pulse", "pulse swell (m)", true);
    cvarControl(cvars, "outline_pulse_time", "pulse time (s)", true);
    if (ImGui::Button("replay the pulse")) host_.console.exec("interact pulse");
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
