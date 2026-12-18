#include "engine/tools/panel.h"

#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <format>
#include <string>

#include "engine/console.h"
#include "engine/cvar.h"
#include "engine/tools/editor.h"
#include "engine/host.h"

namespace bxbe {
namespace {

constexpr float kSwatch = 56;  // a material swatch's side near this, at a display scale of 1
constexpr int kSwatches = 3;   // across

}  // namespace

SidePanel::SidePanel(Host& host, Editor& editor, const Cvar& phone) : host_(host), editor_(editor), phone_(phone) {
  addCommands(host.console);
  CvarRegistry& cvars = host.cvars;
  addDebugSection("Views", [&cvars] {
    cvarControl(cvars, "debug_path", "path");
    cvarControl(cvars, "debug_hitboxes", "hitboxes");
    cvarControl(cvars, "debug_occupancy", "occupancy");
    cvarControl(cvars, "field_view", "field (tier b)");
    cvarControl(cvars, "gi_view", "GI (tier b)");
    cvarControl(cvars, "pbr_view", "PBR / mirror light (tier b)");
    cvarControl(cvars, "glass_view", "glass (tier b)");
    cvarControl(cvars, "trace_view", "traced texels / ray hits (tier b)");
    cvarControl(cvars, "bxss_view", "BXSS");
  });
  addDebugSection("View", [&cvars] {
    cvarControl(cvars, "tier");
    cvarControl(cvars, "texel_quality", "quality (tier b)");
    cvarControl(cvars, "bxss", "BXSS");
    cvarControl(cvars, "bxss_lite", "BXSS light (blocks alone)");
    cvarControl(cvars, "bxss_temporal", "BXSS-T (over the frames)");
    cvarControl(cvars, "bxss_edges", "BXSS texel edges");
    cvarControl(cvars, "bxss_smooth", "BXSS outlines smoothed");
    cvarControl(cvars, "render_scale", "render scale (BXSS off)", true);
    cvarControl(cvars, "vsync");
    cvarControl(cvars, "perf_graph", "perf panel");
    cvarControl(cvars, "overlay", "version label");
    cvarControl(cvars, "devui_theme", "panel theme");
  });
  // The engine's light; the game adds its own after (game/debug_panel.cpp).
  addDebugSection("Light", [&cvars] {
    ImGui::SeparatorText("tier b");
    cvarControl(cvars, "field", "field (what's marched)");
    cvarControl(cvars, "texelcache", "texel cache");
    cvarControl(cvars, "async_rays", "light beside the frames (tier b)");
    cvarControl(cvars, "async_rays_a", "light beside the frames (tier a)");
    cvarControl(cvars, "fieldsun", "sun through the field");
    cvarControl(cvars, "sun_shadow", "sun shadow");
    cvarControl(cvars, "sun_size", "sun size (rad)", true);
    cvarControl(cvars, "glass_sun_size", "sun through glass (rad)", true);
    cvarControl(cvars, "glass_caustics", "glass caustics", true);
    cvarControl(cvars, "glass_glare", "glare off glass");
    cvarControl(cvars, "glass_layers", "panes refracted", true);
    cvarControl(cvars, "glass_dispersion", "glass dispersion");
    cvarControl(cvars, "reflect_rough", "rough reflections");
    cvarControl(cvars, "sun_map", "far sun shadow");
    cvarControl(cvars, "sun_slices", "stale sun: a frame in", true);
    cvarControl(cvars, "sky_slices", "sky rays: a frame in", true);
    cvarControl(cvars, "gi", "GI (bounce)");
    cvarControl(cvars, "gi_strength", "GI strength", true);
    cvarControl(cvars, "gi_floor", "GI floor", true);
    cvarControl(cvars, "gi_slices", "GI entries: a frame in", true);
    ImGui::SeparatorText("tier c");
    cvarControl(cvars, "boxlight", "box light");
    cvarControl(cvars, "voxelao", "voxel AO");
    cvarControl(cvars, "flood", "GI (flood fill)");
    cvarControl(cvars, "flood_strength", "GI bounce", true);
    cvarControl(cvars, "flood_cells", "GI cells");
  });
  addDebugSection("Tone mapping", [&cvars] {
    cvarControl(cvars, "tonemap", "tone mapping (agx)");
    cvarControl(cvars, "agx_look", "AgX look");
    cvarControl(cvars, "agx_contrast", "AgX contrast", true);
    cvarControl(cvars, "agx_saturation", "AgX saturation", true);
    cvarControl(cvars, "autoexposure", "auto exposure");
    cvarControl(cvars, "exposure", "fixed exposure (EV)", true);
    cvarControl(cvars, "exposure_bias", "auto: bias (EV)", true);
    cvarControl(cvars, "exposure_min", "auto: darkest (EV)", true);
    cvarControl(cvars, "exposure_max", "auto: brightest (EV)", true);
    cvarControl(cvars, "exposure_dark", "auto: into the dark (s)", true);
    cvarControl(cvars, "exposure_light", "auto: into the light (s)", true);
    cvarControl(cvars, "exposure_low", "auto: dark share left out", true);
    cvarControl(cvars, "exposure_high", "auto: metered up to", true);
    cvarControl(cvars, "exposure_anchor", "auto: adapts in full to (EV)", true);
    cvarControl(cvars, "exposure_adapt", "auto: share past that", true);
  });
  addDebugSection("Sky", [&cvars] {  // render/skylight.h
    cvarControl(cvars, "sky_brightness", "brightness", true);
    cvarControl(cvars, "sky_rayleigh", "Rayleigh (blue)", true);
    cvarControl(cvars, "sky_mie", "Mie (haze, glow)", true);
    cvarControl(cvars, "sky_mie_g", "Mie's lobe", true);
    cvarControl(cvars, "sky_ozone", "ozone (twilight)", true);
    cvarControl(cvars, "sky_albedo", "ground albedo", true);
    cvarControl(cvars, "sky_ambient", "ambient gain", true);
    cvarControl(cvars, "aerial_density", "aerial density", true);
    cvarControl(cvars, "moon_light", "moon's light", true);
    cvarControl(cvars, "moon_blue", "moon's blue", true);
    cvarControl(cvars, "highlight_sun_size", "sun's size in highlights", true);
    cvarControl(cvars, "night_sky", "night sky floor", true);
  });
}

void SidePanel::addDebugSection(const std::string& name, std::function<void()> draw, bool open) {
  for (Section& s : sections_) {
    if (s.name == name) {
      s.parts.push_back(std::move(draw));
      return;
    }
  }
  sections_.push_back({name, open, {std::move(draw)}});
}

void SidePanel::drawDebug() {
  // Its own scrolling: the panel's window has no scrollbar.
  if (ImGui::BeginChild("##debug", ImVec2(0, 0))) {
    const auto header = [](const char* name, bool open) {
      return ImGui::CollapsingHeader(name, open ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_None);
    };
    for (const Section& s : sections_) {
      if (!header(s.name.c_str(), s.open)) continue;
      for (const auto& part : s.parts) part();
    }
    CvarRegistry& cvars = host_.cvars;
    Console& console = host_.console;
    const auto button = [&](const char* label, const char* line) {
      if (console.hasCommand(Console::tokenize(line).front()) && ImGui::Button(label)) console.exec(line);
    };
    if (header("Profiling", false)) {
      // terrain_skip's bits (shaders/terrain.slang).
      static constexpr std::pair<int, const char*> kSkips[] = {
          {1, "sprite shadows"}, {2, "glass tint"}, {4, "box light"}, {8, "textures"}, {16, "sprite shadows from lights"}, {32, "shadow edge smoothing"}};
      if (Cvar* skip = cvars.find("terrain_skip")) {
        ImGui::TextUnformatted("leave out of the terrain");
        const int64_t mask = skip->getInt();
        for (const auto& [bit, name] : kSkips) {
          bool on = (mask & bit) != 0;
          if (ImGui::Checkbox(name, &on)) skip->set(std::to_string(on ? (mask | bit) : (mask & ~int64_t{bit})));
        }
      }
      button("perf stats", "perf stats");
      ImGui::SetItemTooltip("the last 3 s, into the console");
    }
    if (header("Assets", false)) {
      cvarControl(cvars, "asset_watch", "reload art as files change");
      button("reload textures", "textures reload");
      ImGui::SameLine();
      button("reload models", "models reload");
    }
  }
  ImGui::EndChild();
}

void SidePanel::show(Tab tab) {
  if (phone_.getBool()) tab = Tab::Debug;
  open_ = true;
  tab_ = tab;
  selectTab_ = true;
  if (editor_.on() != (tab == Tab::Editor)) editor_.set(tab == Tab::Editor);
  editorWasOn_ = editor_.on();
}

void SidePanel::close() {
  open_ = false;
  if (editor_.on()) editor_.set(false);
  editorWasOn_ = false;
}

void SidePanel::follow() {
  if (editor_.on() == editorWasOn_) return;
  editorWasOn_ = editor_.on();
  if (editorWasOn_) {
    open_ = true;
    tab_ = Tab::Editor;
    selectTab_ = true;
  } else if (tab_ == Tab::Editor) {
    open_ = false;
  }
}

bool SidePanel::handleEvent(const SDL_Event& e) {
  if (e.type != SDL_EVENT_KEY_DOWN || e.key.repeat) return false;
  const SDL_Scancode k = e.key.scancode;
  if (k != SDL_SCANCODE_F1 && k != SDL_SCANCODE_F2) return false;
  follow();
  const Tab tab = k == SDL_SCANCODE_F1 ? Tab::Editor : Tab::Debug;
  if (open_ && tab_ == tab) {
    close();
  } else {
    show(tab);
  }
  return true;
}

bool SidePanel::covers(float x, float y) const {
  const auto in = [&](const float r[4]) { return x >= r[0] && x < r[2] && y >= r[1] && y < r[3]; };
  return in(rect_) || in(arrow_);
}

void SidePanel::draw(const std::function<void()>& editorTab) {
  std::fill(std::begin(rect_), std::end(rect_), 0.0f);
  std::fill(std::begin(arrow_), std::end(arrow_), 0.0f);
  follow();
  const bool phone = phone_.getBool();
  if (phone && open_ && tab_ == Tab::Editor) close();  // the editor isn't a phone's
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  const float scale = ImGui::GetStyle().FontScaleDpi;
  const float width = panelWidth();

  if (open_) {
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(ImVec2(width, vp->WorkSize.y));
    ImGui::SetNextWindowBgAlpha(0.92f);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                   ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoFocusOnAppearing |
                                   ImGuiWindowFlags_NoDocking;
    if (ImGui::Begin("##sidepanel", nullptr, flags)) {
      const std::function<void()> debugTab = [this] { drawDebug(); };
      if (phone) {
        debugTab();
      } else if (ImGui::BeginTabBar("##tabs")) {
        const auto item = [&](const char* label, Tab tab, const std::function<void()>& body) {
          const ImGuiTabItemFlags f = selectTab_ && tab_ == tab ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
          if (!ImGui::BeginTabItem(label, nullptr, f)) return;
          if (!selectTab_ && tab_ != tab) {  // the user chose it
            tab_ = tab;
            if (editor_.on() != (tab == Tab::Editor)) editor_.set(tab == Tab::Editor);
            editorWasOn_ = editor_.on();
          }
          body();
          ImGui::EndTabItem();
        };
        item("Editor", Tab::Editor, editorTab);
        item("Debug", Tab::Debug, debugTab);
        ImGui::EndTabBar();
      }
      selectTab_ = false;
      const ImVec2 p = ImGui::GetWindowPos(), s = ImGui::GetWindowSize();
      rect_[0] = p.x, rect_[1] = p.y, rect_[2] = p.x + s.x, rect_[3] = p.y + s.y;
    }
    ImGui::End();
  }

  if (phone) {  // the arrow out of the left edge (or the panel's)
    const ImVec2 size(std::round(28 * scale), std::round(72 * scale));
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + (open_ ? width : 0), vp->WorkPos.y + (vp->WorkSize.y - size.y) * 0.5f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                   ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_AlwaysAutoResize |
                                   ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoDocking;
    if (ImGui::Begin("##panelarrow", nullptr, flags)) {
      if (ImGui::Button(open_ ? "<" : ">", size)) {
        if (open_) {
          close();
        } else {
          show(Tab::Debug);
        }
      }
      const ImVec2 p = ImGui::GetWindowPos(), s = ImGui::GetWindowSize();
      arrow_[0] = p.x, arrow_[1] = p.y, arrow_[2] = p.x + s.x, arrow_[3] = p.y + s.y;
    }
    ImGui::End();
    ImGui::PopStyleVar();
  }
}

void SidePanel::addCommands(Console& console) {
  console.addCommand("panel", "panel [editor|debug|off]",
                     "the side panel: open on a tab (F1 the editor's, F2 debug's) or closed; alone, what it shows",
                     [this](const CommandArgs& a, CommandOutput& out) {
                       if (a.size() > 2) return out.fail("usage: panel [editor|debug|off]");
                       follow();
                       if (a.size() == 2) {
                         if (a[1] == "editor") {
                           show(Tab::Editor);
                         } else if (a[1] == "debug") {
                           show(Tab::Debug);
                         } else if (a[1] == "off" || a[1] == "0") {
                           close();
                         } else {
                           return out.fail("usage: panel [editor|debug|off]");
                         }
                       }
                       out.print(!open_ ? "closed" : tab_ == Tab::Editor ? "editor" : "debug");
                     });
}

float materialSwatch() {
  const float art = static_cast<float>(kModelUnits);  // the art's texels a block
  return art * std::max(1.0f, std::round(kSwatch * ImGui::GetStyle().FontScaleDpi / art));
}

float panelWidth() {
  // The window's padding, the grid's border and padding, the swatches and the gaps between, its scrollbar.
  const ImGuiStyle& st = ImGui::GetStyle();
  return std::ceil(kSwatches * materialSwatch() + (kSwatches - 1) * st.ItemSpacing.x + st.ScrollbarSize +
                   4 * st.WindowPadding.x + 2 * st.ChildBorderSize);
}

// --- Cvars as controls ---

bool cvarControl(CvarRegistry& cvars, const char* name, const char* label, bool onRelease) {
  Cvar* c = cvars.find(name);
  if (!c) return false;
  const char* text = label ? label : name;
  bool changed = false;
  ImGui::PushID(name);
  switch (c->type()) {
    case CvarType::Bool: {
      bool v = c->getBool();
      if (ImGui::Checkbox(text, &v)) changed = c->set(v ? "1" : "0");
      break;
    }
    case CvarType::Float: {
      ImGui::TextUnformatted(text);
      ImGui::SetNextItemWidth(-FLT_MIN);
      // Held while a release-only slider is dragged.
      static std::string dragged;
      static float draggedValue = 0;
      float v = dragged == name ? draggedValue : static_cast<float>(c->getFloat());
      const bool moved = ImGui::SliderFloat("##v", &v, static_cast<float>(c->min()), static_cast<float>(c->max()), "%.2f");
      if (!onRelease) {
        if (moved) changed = c->set(std::format("{}", v));
      } else if (ImGui::IsItemActive()) {
        dragged = name;
        draggedValue = v;
      } else if (dragged == name) {
        dragged.clear();
        if (ImGui::IsItemDeactivatedAfterEdit()) changed = c->set(std::format("{}", v));
      }
      break;
    }
    case CvarType::Int: {
      ImGui::TextUnformatted(text);
      ImGui::SetNextItemWidth(-FLT_MIN);
      int v = static_cast<int>(c->getInt());
      if (c->max() > c->min() && c->max() - c->min() <= 1000) {
        if (ImGui::SliderInt("##v", &v, static_cast<int>(c->min()), static_cast<int>(c->max()))) changed = c->set(std::to_string(v));
      } else if (ImGui::InputInt("##v", &v)) {
        changed = c->set(std::to_string(v));
      }
      break;
    }
    case CvarType::Enum: {
      ImGui::TextUnformatted(text);
      ImGui::SetNextItemWidth(-FLT_MIN);
      if (ImGui::BeginCombo("##v", c->getString().c_str())) {
        for (const std::string& choice : c->choices()) {
          if (ImGui::Selectable(choice.c_str(), choice == c->getString())) changed = c->set(choice);
        }
        ImGui::EndCombo();
      }
      break;
    }
    case CvarType::String:
      ImGui::Text("%s: %s", text, c->getString().c_str());
      break;
  }
  if (!c->help().empty()) ImGui::SetItemTooltip("%s", c->help().c_str());
  ImGui::PopID();
  return changed;
}

}  // namespace bxbe
