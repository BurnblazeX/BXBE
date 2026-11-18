// The side panel's Editor tab (engine/tools/panel.h): what the editor places, picked
// from pictures, and what it's doing.
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <string>
#include <vector>

#include "engine/devui.h"
#include "engine/render/textures.h"
#include "engine/world/materials.h"
#include "engine/tools/editor.h"
#include "engine/world/trees.h"
#include "engine/host.h"
#include "engine/models.h"
#include "engine/tools/panel.h"
#include "engine/tools/panel_icons.h"

namespace bxbe {
namespace {

// The icon in a square of side `slot` at p: art at whole multiples of its
// pixels (nearest) where one fits, else fitted (art nearest, drawn icons smooth).
void drawIcon(ImDrawList* dl, ImTextureData* sheet, const PanelIcons::Icon& icon, ImVec2 p, float slot, float alpha = 1) {
  if (!sheet || icon.width <= 0 || icon.height <= 0) return;
  const float longest = static_cast<float>(std::max(icon.width, icon.height));
  float k = slot / longest;
  if (icon.art && k >= 1) k = std::floor(k);
  const float w = std::round(icon.width * k), h = std::round(icon.height * k);
  const ImVec2 a(std::floor(p.x + (slot - w) * 0.5f), std::floor(p.y + (slot - h) * 0.5f));
  const ImDrawCallback nearest = ImGui::GetPlatformIO().DrawCallback_SetSamplerNearest;
  if (icon.art && nearest) dl->AddCallback(nearest, nullptr);
  dl->AddImage(sheet->GetTexRef(), a, ImVec2(a.x + w, a.y + h), ImVec2(icon.u0, icon.v0), ImVec2(icon.u1, icon.v1),
               IM_COL32(255, 255, 255, static_cast<int>(alpha * 255)));
  if (icon.art && nearest) dl->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
}

// A square button showing an icon; true when clicked.
bool iconButton(const char* id, ImTextureData* sheet, const PanelIcons::Icon* icon, float slot, bool selected, bool enabled = true) {
  const ImVec2 p = ImGui::GetCursorScreenPos();
  const bool clicked = ImGui::InvisibleButton(id, ImVec2(slot, slot)) && enabled;
  const bool hovered = ImGui::IsItemHovered();
  ImDrawList* dl = ImGui::GetWindowDrawList();
  const ImVec2 q(p.x + slot, p.y + slot);
  dl->AddRectFilled(p, q, ImGui::GetColorU32(hovered && enabled ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg));
  if (icon) drawIcon(dl, sheet, *icon, p, slot, enabled ? 1.0f : 0.3f);
  if (selected) dl->AddRect(p, q, ImGui::GetColorU32(ImGuiCol_CheckMark), 0, 0, std::max(2.0f, ImGui::GetStyle().FontScaleDpi * 2));
  return clicked;
}

// "stoneBricks slope (medium), facing W"
std::string partText(const Part& p, const char* facing) {
  const Shape s = partShape(p);
  const std::string state = stateCount(s) > 1 ? std::format(" ({})", stateName(s, partState(p))) : "";
  return std::format("{} {}{}{}", materialName(p.material), shapeName(s), state,
                     hasFacing(s) && facing ? std::format(", facing {}", facing) : "");
}

constexpr const char* kKeys =
    "Left click places, right click removes\n"
    "Drag: a row (R turns its plane); Shift + drag: a box\n"
    "X: the eraser; middle click picks up what's there\n"
    "Q / E turn the selection, F its next state\n"
    "Shift + F: the next state of the model under the cursor\n"
    "Right drag looks; W A S D, Space, C fly (Shift faster, the wheel the speed)\n"
    "Ctrl + Z / Ctrl + Y undo and redo, Ctrl + S saves";

}  // namespace

std::string Editor::hoverText() const {
  if (!hover_) return "nothing";
  const WorldHit& h = hover_->hit;
  if (h.model >= 0) {
    const auto& placed = models_.placements().placed;
    return h.model < static_cast<int>(placed.size()) ? placed[h.model].name : "a model";
  }
  const Block* b = world_.block(h.block.x, h.block.y, h.block.z);
  if (!b || b->count == 0) return "nothing";
  const Part& p = b->parts[std::clamp(h.part, 0, b->count - 1)];
  const std::string_view facing = facingName(partFacing(p));
  return std::format("{} at {} {} {}", partText(p, std::string(facing).c_str()), h.block.x, h.block.y, h.block.z);
}

void Editor::drawPanel(PanelIcons& icons, const TerrainArt& art, uint64_t artGeneration) {
  DevUi& devui = host_.devui;
  const ImGuiStyle& st = ImGui::GetStyle();
  const float scale = st.FontScaleDpi;
  const float avail = ImGui::GetContentRegionAvail().x;
  const float inner = avail - 2 * st.WindowPadding.x;  // inside a bordered child

  // Materials three across at whole multiples of the art (the panel is as wide as they need); four tiles across, the fifth scrolled to.
  const float materialSlot = materialSwatch();
  const float tileSlot = std::floor((inner - 3 * st.ItemSpacing.x) / 4);
  const float rowSlot = std::round(32 * scale);

  icons.update(devui, art, artGeneration, models_.library(), part_.material == kNoMaterial ? 0 : part_.material,
               static_cast<int>(tileSlot));
  ImTextureData* sheet = devui.iconSheet();
  const bool block = kind_ == Kind::Block;

  // The heights: the details and the tile row as they need, the rest shared.
  const float line = ImGui::GetTextLineHeightWithSpacing();
  const float detailsH = 6 * line + 2 * st.WindowPadding.y;
  const float tileH = tileSlot + st.ScrollbarSize + 2 * st.WindowPadding.y + st.ItemSpacing.y;
  const float rest = ImGui::GetContentRegionAvail().y - detailsH - tileH - 3 * line - ImGui::GetFrameHeightWithSpacing() -
                     4 * st.ItemSpacing.y;
  const float materialsH = std::max(materialSlot + 2 * st.WindowPadding.y, std::floor(rest * 0.6f));
  const float objectsH = std::max(rowSlot + 2 * st.WindowPadding.y, rest - materialsH);

  // --- Material ---
  ImGui::TextUnformatted("Material");
  if (ImGui::BeginChild("##materials", ImVec2(0, materialsH), ImGuiChildFlags_Borders,
                        ImGuiWindowFlags_AlwaysVerticalScrollbar)) {
    const float width = ImGui::GetContentRegionAvail().x;
    const int columns = std::max(1, static_cast<int>((width + st.ItemSpacing.x) / (materialSlot + st.ItemSpacing.x)));
    int n = 0;
    for (size_t i = 0; i < materialCount(); ++i) {
      const auto id = static_cast<MaterialId>(i);
      const PanelIcons::Icon* icon = icons.material(id);
      if (!icon) continue;
      if (n++ % columns) ImGui::SameLine();
      ImGui::PushID(static_cast<int>(i));
      if (iconButton("##m", sheet, icon, materialSlot, block && part_.material == id)) {
        kind_ = Kind::Block;
        part_.material = id;
        status_ = "selected " + selectionText();
      }
      ImGui::SetItemTooltip("%s", materialName(id).c_str());
      ImGui::PopID();
    }
  }
  ImGui::EndChild();

  // --- Tile: the shape (F its state) ---
  ImGui::TextUnformatted("Tile");
  if (ImGui::BeginChild("##tiles", ImVec2(0, tileH - st.ItemSpacing.y), ImGuiChildFlags_Borders,
                        ImGuiWindowFlags_HorizontalScrollbar)) {
    for (int s = 0; s < kShapeCount; ++s) {
      const Shape shape = static_cast<Shape>(s);
      Part probe = part_;
      probe.shape = shape;
      const bool fits = partShape(probe) == shape;  // glass takes only the one-box shapes
      if (s) ImGui::SameLine();
      ImGui::PushID(s);
      const bool chosen = block && partShape(part_) == shape;
      if (iconButton("##t", sheet, icons.shape(shape, chosen ? partState(part_) : 0), tileSlot, chosen, fits)) {
        kind_ = Kind::Block;
        if (partShape(part_) != shape) part_.state = 0;
        part_.shape = shape;
        status_ = "selected " + selectionText();
      }
      std::string tip(shapeName(shape));
      if (stateCount(shape) > 1) {
        tip += ": F for";
        for (int i = 0; i < stateCount(shape); ++i) tip += std::format("{} {}", i ? "," : "", stateName(shape, i));
      }
      if (!fits) tip += std::format(" (not in {})", materialName(part_.material));
      ImGui::SetItemTooltip("%s", tip.c_str());
      ImGui::PopID();
    }
  }
  ImGui::EndChild();

  // --- Objects, a tab a folder ---
  ImGui::TextUnformatted("Objects");
  std::map<std::string, std::vector<const Model*>> folders;
  for (const auto& [name, m] : models_.library().all()) {
    if (modelBase(name) != name && models_.library().find(modelBase(name))) continue;  // a state: under its base
    const size_t slash = m.path.rfind('/');
    folders[slash == std::string::npos ? "other" : m.path.substr(0, slash)].push_back(&m);
  }
  if (folders.empty()) {
    ImGui::BeginChild("##noobjects", ImVec2(0, objectsH + ImGui::GetFrameHeightWithSpacing()), ImGuiChildFlags_Borders);
    ImGui::TextDisabled("no models in assets/objects");
    ImGui::EndChild();
  } else if (ImGui::BeginTabBar("##folders", ImGuiTabBarFlags_FittingPolicyScroll)) {
    for (const auto& [folder, list] : folders) {
      if (!ImGui::BeginTabItem(folder.c_str())) continue;
      if (ImGui::BeginChild("##objects", ImVec2(0, objectsH), ImGuiChildFlags_Borders)) {
        for (const Model* m : list) {
          const bool selected = !block && modelBase(model_) == m->name;
          ImGui::PushID(m->name.c_str());
          if (ImGui::Selectable("##o", selected, ImGuiSelectableFlags_None, ImVec2(0, rowSlot))) {
            kind_ = Kind::Model;
            if (modelBase(model_) != m->name) model_ = m->name;
            status_ = "selected " + selectionText();
          }
          const ImVec2 p = ImGui::GetItemRectMin();
          ImDrawList* dl = ImGui::GetWindowDrawList();
          // The thumbnail of the state selected (cycled with F), else the model's own.
          const std::string shown = selected ? model_ : m->name;
          const PanelIcons::Icon* icon = icons.model(shown);
          if (!icon) icon = icons.model(m->name);
          if (icon) drawIcon(dl, sheet, *icon, p, rowSlot);
          const size_t slash = m->path.rfind('/');
          const std::string label = slash == std::string::npos ? m->path : m->path.substr(slash + 1);
          // Under the name: its states, cubes and light.
          int states = 1;
          for (std::string s = nextModelState(models_.library(), m->name); s != m->name && states < 64;
               s = nextModelState(models_.library(), s)) {
            ++states;
          }
          const Model* sm = models_.library().find(shown);
          if (!sm) sm = m;
          std::string details = std::format("{} cube{}", sm->cubes.size(), sm->cubes.size() == 1 ? "" : "s");
          if (states > 1) details = std::format("{} states ({}), ", states, shown.substr(shown.rfind('_') + 1)) + details;
          if (sm->lightTiles) details += std::format(", light {}", *sm->lightTiles);
          const float line = ImGui::GetTextLineHeight(), x = p.x + rowSlot + st.ItemSpacing.x;
          const float top = p.y + (rowSlot - 2 * line) * 0.5f;
          dl->AddText(ImVec2(x, top), ImGui::GetColorU32(ImGuiCol_Text), label.c_str());
          dl->AddText(ImVec2(x, top + line), ImGui::GetColorU32(ImGuiCol_TextDisabled), details.c_str());
          std::string tip = m->name;
          if (const std::string next = nextModelState(models_.library(), m->name); next != m->name) {
            tip += ": F for";
            std::string s = m->name;
            do {
              tip += " " + s;
              s = nextModelState(models_.library(), s);
            } while (s != m->name);
          }
          ImGui::SetItemTooltip("%s", tip.c_str());
          ImGui::PopID();
        }
      }
      ImGui::EndChild();
      ImGui::EndTabItem();
    }
    // Foliage: the generated trees (world/trees.h), placed as their names.
    if (ImGui::BeginTabItem("foliage")) {
      static int age = 160, seed = 1;
      if (ImGui::BeginChild("##foliage", ImVec2(0, objectsH), ImGuiChildFlags_Borders)) {
        ImGui::SliderInt("age", &age, 1, 500);
        ImGui::InputInt("seed", &seed);
        if (ImGui::Button("random seed")) seed = static_cast<int>(ImGui::GetTime() * 1000) % 1000000;
        for (const TreeSpecies& s : treeSpecies()) {
          const std::string name = treeName(s.name, seed, age);
          if (ImGui::Selectable(s.name.c_str(), !block && model_.starts_with("tree_" + s.name + "#"))) {
            kind_ = Kind::Model;
            model_ = name;
            status_ = "selected " + selectionText();
          }
        }
        if (!block && model_.starts_with("tree_")) {
          if (const auto n = parseTreeName(model_); n && (n->age != age || n->seed != seed)) model_ = treeName(n->species, seed, age);
        }
      }
      ImGui::EndChild();
      ImGui::EndTabItem();
    }
    ImGui::EndTabBar();
  }

  // --- Details ---
  if (ImGui::BeginChild("##details", ImVec2(0, 0), ImGuiChildFlags_Borders)) {
    ImGui::TextUnformatted("Details");
    ImGui::SameLine();
    ImGui::TextDisabled("(keys)");
    ImGui::SetItemTooltip("%s", kKeys);
    ImGui::TextWrapped("%s%s", selectionText().c_str(), erase_ ? " [eraser]" : "");
    ImGui::TextWrapped("under the cursor: %s", hoverText().c_str());
    if (!status_.empty()) ImGui::TextWrapped("%s", status_.c_str());
    ImGui::TextDisabled("undo %zu, redo %zu; flying %.0f m/s", history_.undoCount(), history_.redoCount(), fly.speed);
    const auto& placements = models_.placements();
    if (!placements.missing.empty()) ImGui::TextDisabled("%zu model names without art", placements.missing.size());
  }
  ImGui::EndChild();
}

}  // namespace bxbe
