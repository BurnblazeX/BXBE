// The side panel's Editor tab (engine/tools/panel.h): what the editor places, picked
// from pictures, and what it's doing.
#include <imgui.h>

#include <algorithm>
#include <climits>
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

// A tree's side view, looking north: its wood brown, its leaves green, the
// nearer lighter; standing on the square's floor, as big as fits.
void drawTreePreview(ImDrawList* dl, ImVec2 p, float size, const TreeBoxes& tree) {
  const ImVec2 q(p.x + size, p.y + size);
  dl->AddRectFilled(p, q, ImGui::GetColorU32(ImGuiCol_FrameBg));
  int x0 = INT_MAX, x1 = INT_MIN, y1 = INT_MIN, z0 = INT_MAX, z1 = INT_MIN;
  for (const auto* set : {&tree.wood, &tree.leaves}) {
    for (const TreeBox& b : *set) {
      x0 = std::min(x0, b[0]), x1 = std::max(x1, b[3]), y1 = std::max(y1, b[4]);
      z0 = std::min(z0, b[2]), z1 = std::max(z1, b[5]);
    }
  }
  if (x0 > x1) return;
  const float pad = 2, k = (size - 2 * pad) / static_cast<float>(std::max({x1 - x0, y1, 1}));
  const float cx = (p.x + q.x) * 0.5f - (x0 + x1) * 0.5f * k, floor = q.y - pad;
  const auto rect = [&](const TreeBox& b, ImU32 colour) {
    dl->AddRectFilled(ImVec2(cx + b[0] * k, floor - b[4] * k), ImVec2(cx + b[3] * k, floor - b[1] * k), colour);
  };
  dl->PushClipRect(p, q, true);
  for (const TreeBox& b : tree.wood) rect(b, IM_COL32(112, 78, 48, 255));
  std::vector<const TreeBox*> leaves;
  for (const TreeBox& b : tree.leaves) leaves.push_back(&b);
  std::sort(leaves.begin(), leaves.end(), [](const TreeBox* a, const TreeBox* b) { return (*a)[5] < (*b)[5]; });
  for (const TreeBox* b : leaves) {  // far (north, -z) to near
    const float t = z1 > z0 ? static_cast<float>((*b)[5] - z0) / static_cast<float>(z1 - z0) : 1;
    const auto c = [&](int a, int b) { return static_cast<int>(a + (b - a) * t); };
    rect(*b, IM_COL32(c(34, 96), c(78, 162), c(30, 62), 235));
  }
  dl->PopClipRect();
}

constexpr const char* kKeys =
    "Left click places, right click removes\n"
    "Drag: a row (R turns its plane); Shift + drag: a box\n"
    "X: the eraser; middle click picks up what's there\n"
    "Q / E turn the selection, R rotates it (a segment: x, z, upright), F its next state\n"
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
  const Block* b = world_.rawBlock(h.block.x, h.block.y, h.block.z);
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
  const bool block = kind_ == Kind::Block, model = kind_ == Kind::Model;

  // The heights: the details and the markers as they need, the rest shared.
  const float line = ImGui::GetTextLineHeightWithSpacing();
  const float frame = ImGui::GetFrameHeightWithSpacing();
  const float detailsH = 6 * line + 2 * st.WindowPadding.y;
  const float tileH = tileSlot + st.ScrollbarSize + st.ItemSpacing.y;
  const float markersH = 3 * frame + line + 2 * st.WindowPadding.y;
  const float rest = ImGui::GetContentRegionAvail().y - detailsH - markersH - 3 * line - frame - 5 * st.ItemSpacing.y;
  const float materialsH = std::max(tileH + materialSlot + 2 * st.WindowPadding.y + 2 * st.ItemSpacing.y, std::floor(rest * 0.6f));
  const float objectsH = std::max(rowSlot + 2 * st.WindowPadding.y, rest - materialsH);

  // --- Material: the tile's shape on top (F its state), the materials under it ---
  ImGui::TextUnformatted("Material");
  if (ImGui::BeginChild("##material", ImVec2(0, materialsH), ImGuiChildFlags_Borders)) {
    if (ImGui::BeginChild("##tiles", ImVec2(0, tileH), ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar)) {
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
    ImGui::Separator();
  }
  if (ImGui::BeginChild("##materials", ImVec2(0, 0), ImGuiChildFlags_None, ImGuiWindowFlags_AlwaysVerticalScrollbar)) {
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
          const bool selected = model && modelBase(model_) == m->name;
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
    static int age = 160, seed = 1;
    static std::string shown;  // the tree last set here: one picked up elsewhere brings its age and seed, and its tab
    bool adopted = false;
    if (model && model_ != shown) {
      if (const auto n = parseTreeName(model_)) age = n->age, seed = static_cast<int>(n->seed), adopted = true;
    }
    if (ImGui::BeginTabItem("foliage", nullptr, adopted ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None)) {
      if (ImGui::BeginChild("##foliage", ImVec2(0, objectsH), ImGuiChildFlags_Borders)) {
        // The preview: the selected tree, else the first species, at this age and seed.
        static std::string previewName;
        static TreeBoxes preview;
        const auto picked = model ? parseTreeName(model_) : std::nullopt;
        const std::string species = picked ? picked->species : treeSpecies().empty() ? "" : treeSpecies().front().name;
        if (const TreeSpecies* sp = findTreeSpecies(species)) {
          const std::string name = treeName(species, seed, age);
          if (name != previewName) preview = treeBoxes(growTree(*sp, seed, age)), previewName = name;
          const float size = std::floor(std::min(ImGui::GetContentRegionAvail().y, std::round(96 * scale)));
          drawTreePreview(ImGui::GetWindowDrawList(), ImGui::GetCursorScreenPos(), size, preview);
          ImGui::Dummy(ImVec2(size, size));
          ImGui::SetItemTooltip("%s", name.c_str());
          ImGui::SameLine();
        }
        ImGui::BeginGroup();
        ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize("age").x - st.ItemInnerSpacing.x);
        ImGui::SliderInt("age", &age, 1, 500);
        ImGui::InputInt("seed", &seed);
        ImGui::PopItemWidth();
        if (ImGui::Button("random seed")) seed = static_cast<int>(ImGui::GetTime() * 1000) % 1000000;
        for (const TreeSpecies& s : treeSpecies()) {
          const std::string name = treeName(s.name, seed, age);
          if (ImGui::Selectable(s.name.c_str(), model && model_.starts_with("tree_" + s.name + "#"))) {
            kind_ = Kind::Model;
            model_ = name;
            status_ = "selected " + selectionText();
          }
        }
        ImGui::EndGroup();
        if (model && model_.starts_with("tree_")) {
          if (const auto n = parseTreeName(model_); n && (n->age != age || n->seed != seed)) model_ = treeName(n->species, seed, age);
        }
      }
      ImGui::EndChild();
      ImGui::EndTabItem();
    }
    ImGui::EndTabBar();
    shown = model_;
  }

  // --- Markers: exits and spawns (world/exits.h), in the zone's header ---
  ImGui::TextUnformatted("Markers");
  if (ImGui::BeginChild("##markers", ImVec2(0, markersH), ImGuiChildFlags_Borders)) {
    const float half = (ImGui::GetContentRegionAvail().x - st.ItemSpacing.x) * 0.5f;
    if (ImGui::Selectable("Exit", kind_ == Kind::Exit, ImGuiSelectableFlags_None, ImVec2(half, 0))) {
      kind_ = Kind::Exit;
      status_ = "selected " + selectionText();
    }
    ImGui::SetItemTooltip("to another zone: click a top face, Shift + drag a box, right click removes");
    ImGui::SameLine();
    if (ImGui::Selectable("Spawn", kind_ == Kind::Spawn, ImGuiSelectableFlags_None, ImVec2(half, 0))) {
      kind_ = Kind::Spawn;
      status_ = "selected " + selectionText();
    }
    ImGui::SetItemTooltip("where arrivals stand: click a top face (moves it if it's elsewhere), right click removes");
    const float field = ImGui::GetContentRegionAvail().x * 0.6f;
    if (kind_ == Kind::Exit) {
      ImGui::SetNextItemWidth(field - ImGui::GetFrameHeight());
      ImGui::InputText("##zone", exitTarget_.data(), exitTarget_.size());
      ImGui::SameLine(0, 0);
      if (ImGui::BeginCombo("##zones", nullptr, ImGuiComboFlags_NoPreview | ImGuiComboFlags_PopupAlignLeft)) {
        for (const std::string& z : zoneNames()) {
          if (ImGui::Selectable(z.c_str(), z == exitTarget_.data())) {
            exitTarget_.fill('\0');
            z.copy(exitTarget_.data(), exitTarget_.size() - 1);
          }
        }
        ImGui::EndCombo();
      }
      ImGui::SameLine();
      ImGui::TextUnformatted("to zone");
      ImGui::SetNextItemWidth(field);
      ImGui::InputText("at spawn", exitSpawn_.data(), exitSpawn_.size());
    } else if (kind_ == Kind::Spawn) {
      ImGui::SetNextItemWidth(field - ImGui::GetFrameHeight());
      ImGui::InputText("##spawn", spawnName_.data(), spawnName_.size());
      ImGui::SameLine(0, 0);
      if (ImGui::BeginCombo("##spawns", nullptr, ImGuiComboFlags_NoPreview | ImGuiComboFlags_PopupAlignLeft)) {
        for (const Spawn& sp : world_.spawns) {
          if (ImGui::Selectable(sp.name.c_str(), sp.name == spawnName_.data())) {
            spawnName_.fill('\0');
            sp.name.copy(spawnName_.data(), spawnName_.size() - 1);
          }
        }
        ImGui::EndCombo();
      }
      ImGui::SameLine();
      ImGui::TextUnformatted("name");
      ImGui::NewLine();
    } else {
      ImGui::TextDisabled("pick one to place it");
      ImGui::NewLine();
    }
    const size_t ns = world_.spawns.size(), ne = world_.exits.size();
    ImGui::TextDisabled("%zu spawn%s, %zu exit%s", ns, ns == 1 ? "" : "s", ne, ne == 1 ? "" : "s");
    if (ImGui::BeginItemTooltip()) {
      for (const Spawn& sp : world_.spawns) ImGui::Text("spawn %s  %d %d %d", sp.name.c_str(), sp.at[0], sp.at[1], sp.at[2]);
      for (const Exit& e : world_.exits) {
        const auto& c = e.cells;
        ImGui::Text("exit  %d %d %d .. %d %d %d  to %s (%s)", c[0], c[1], c[2], c[3], c[4], c[5], e.target.c_str(),
                    e.spawn.c_str());
      }
      if (!ns && !ne) ImGui::TextUnformatted("no exits or spawns");
      ImGui::EndTooltip();
    }
  }
  ImGui::EndChild();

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
