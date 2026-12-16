#include "engine/tools/light_tool.h"

#include <SDL3/SDL.h>
#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <charconv>
#include <cmath>
#include <format>
#include <numbers>
#include <vector>

#include "engine/common.h"
#include "engine/console.h"
#include "engine/devui.h"
#include "engine/host.h"
#include "engine/models.h"
#include "engine/tools/overlay.h"
#include "engine/world/edit.h"
#include "engine/world/scale.h"

namespace bxbe {

namespace {

constexpr float kSizeLeast = 0.05f, kSizeMost = 2.0f;  // metres across
constexpr float kReachLeast = 5, kReachMost = 120;      // feet

double linearOf(double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }
double srgbOf(double c) { return c <= 0.0031308 ? c * 12.92 : 1.055 * std::pow(c, 1 / 2.4) - 0.055; }

int byteOf(double c) { return static_cast<int>(std::lround(std::clamp(c, 0.0, 1.0) * 255)); }

std::string hexOf(const Vec3& linear) {
  return std::format("#{:02X}{:02X}{:02X}", byteOf(srgbOf(linear.x)), byteOf(srgbOf(linear.y)), byteOf(srgbOf(linear.z)));
}

// #RRGGBB, the # or not.
std::optional<std::array<float, 3>> parseHex(std::string_view s) {
  if (s.starts_with('#')) s.remove_prefix(1);
  uint32_t v = 0;
  const auto r = std::from_chars(s.data(), s.data() + s.size(), v, 16);
  if (s.size() != 6 || r.ec != std::errc{} || r.ptr != s.data() + s.size()) return std::nullopt;
  return std::array<float, 3>{static_cast<float>(v >> 16 & 255) / 255, static_cast<float>(v >> 8 & 255) / 255,
                              static_cast<float>(v & 255) / 255};
}

// A world Grid cell's low corner along an axis, metres (tiles are centred on whole blocks).
double gridEdge(int g) { return (static_cast<double>(g) / kGrid - 0.5) * kBlockMetres; }
Vec3 cellLow(const LightTool::GridCell& c) { return {gridEdge(c[0]), gridEdge(c[1]), gridEdge(c[2])}; }
Vec3 cellHigh(const LightTool::GridCell& c) { return {gridEdge(c[0] + 1), gridEdge(c[1] + 1), gridEdge(c[2] + 1)}; }
int floorDiv(int a, int b) { return a >= 0 ? a / b : -((b - 1 - a) / b); }

// Where a ray goes into a box, metres along it.
std::optional<double> rayBox(const Vec3& o, const Vec3& d, const Vec3& lo, const Vec3& hi) {
  const double from[3] = {o.x, o.y, o.z}, dir[3] = {d.x, d.y, d.z}, l[3] = {lo.x, lo.y, lo.z}, h[3] = {hi.x, hi.y, hi.z};
  double in = 0, out = 1e30;
  for (int a = 0; a < 3; ++a) {
    if (std::abs(dir[a]) < 1e-12) {
      if (from[a] < l[a] || from[a] > h[a]) return std::nullopt;
      continue;
    }
    const double t0 = (l[a] - from[a]) / dir[a], t1 = (h[a] - from[a]) / dir[a];
    in = std::max(in, std::min(t0, t1));
    out = std::min(out, std::max(t0, t1));
  }
  return in <= out ? std::optional(in) : std::nullopt;
}

}  // namespace

LightTool::LightTool(Host& host, const World& world, const ModelSet& models, Lights& lights, Ray ray, Lifted lifted)
    : host_(host), world_(world), models_(models), lights_(lights), ray_(std::move(ray)), lifted_(std::move(lifted)) {
  addCommand(host.console);
}

std::optional<LightTool::Target> LightTool::targetAt(double sx, double sy) const {
  const auto [origin, dir] = ray_(sx, sy);
  // What an interior lifted is passed through, and smoke.
  const auto hit = raycastWorld(world_, &models_.placements(), origin, dir, 400,
                                [this](int x, int y, int z) { return lifted_(x, y, z) || !world_.block(x, y, z); });
  std::optional<Target> best;
  double nearest = hit ? hit->t : 400;
  for (const Light& l : lights_.all()) {
    if (!l.grid) continue;
    const auto t = rayBox(origin, dir, cellLow(*l.grid), cellHigh(*l.grid));
    if (t && *t < nearest) nearest = *t, best = Target{*l.grid, true};
  }
  if (best || !hit) return best;
  Target t;
  const double p[3] = {hit->point.x, hit->point.y, hit->point.z};
  for (int a = 0; a < 3; ++a) {
    // The Grid cell against the face: the point nudged off it.
    t.cell[a] = static_cast<int>(std::floor((p[a] / kBlockMetres + hit->normal[a] * 0.01 + 0.5) * kGrid));
  }
  t.light = lights_.in(t.cell) != nullptr;
  return t;
}

Light LightTool::lightIn(const GridCell& cell) const {
  Light l;
  l.kind = "light";
  l.grid = cell;
  l.at = (cellLow(cell) + cellHigh(cell)) * 0.5;
  l.tile = {floorDiv(cell[0], kGrid), floorDiv(cell[1], kGrid), floorDiv(cell[2], kGrid)};
  l.colour = {linearOf(srgb_[0]), linearOf(srgb_[1]), linearOf(srgb_[2])};
  l.radius = size_ / 2;
  l.brightFeet = brightFeet_;
  l.reachFeet = reachFeet_;
  return l;
}

std::string LightTool::put(const GridCell& cell) {
  const Light l = lightIn(cell);
  if (!lights_.put(l)) return std::format("no more lights: {} is the most", Lights::kMax);
  return std::format("light {} in Grid cell {} {} {}: {:.2f} m across, bright to {:.0f} ft, reaching {:.0f} ft", hexOf(l.colour),
                     cell[0], cell[1], cell[2], size_, l.brightFeet, l.reachFeet);
}

std::string LightTool::take(const GridCell& cell) {
  if (picked_ == cell) picked_.reset();
  return lights_.removeIn(cell) ? std::format("light taken out of Grid cell {} {} {}", cell[0], cell[1], cell[2])
                                : std::string("no light there");
}

void LightTool::pick(const GridCell& cell) {
  const Light* l = lights_.in(cell);
  if (!l) return;
  picked_ = cell;
  setColour({static_cast<float>(srgbOf(l->colour.x)), static_cast<float>(srgbOf(l->colour.y)), static_cast<float>(srgbOf(l->colour.z))});
  size_ = static_cast<float>(l->radius * 2);
  brightFeet_ = static_cast<float>(l->brightFeet);
  reachFeet_ = static_cast<float>(l->reachFeet);
}

void LightTool::changed() {
  brightFeet_ = std::min(brightFeet_, reachFeet_);
  if (picked_) lights_.put(lightIn(*picked_));
}

std::string LightTool::press(double sx, double sy) {
  const auto t = targetAt(sx, sy);
  if (!t) return "nothing there to put a light against";
  if (t->light) {
    if (picked_ == t->cell) {
      picked_.reset();  // again: let go
      return "no light picked";
    }
    pick(t->cell);
    return std::format("picked the light in Grid cell {} {} {}", t->cell[0], t->cell[1], t->cell[2]);
  }
  picked_.reset();  // the next one's settings, not the picked one's from here on
  return put(t->cell);
}

std::string LightTool::removeAt(double sx, double sy) {
  const auto t = targetAt(sx, sy);
  return t && t->light ? take(t->cell) : std::string("no light there");
}

void LightTool::zoneLoaded() {
  picked_.reset();
  lights_.clearGrid();
}

void LightTool::setColour(const std::array<float, 3>& srgb) {
  srgb_ = srgb;
  std::array<float, 3> hsv{};
  ImGui::ColorConvertRGBtoHSV(srgb[0], srgb[1], srgb[2], hsv[0], hsv[1], hsv[2]);
  if (hsv[1] <= 0 || hsv[2] <= 0) hsv[0] = hsv_[0];  // a grey has no hue, black no saturation either
  if (hsv[2] <= 0) hsv[1] = hsv_[1];
  hsv_ = hsv;
}

// A square of saturation and brightness, a bar of hues, the hex and the
// colour. ImGui's own picker draws its gradients as if the target weren't
// sRGB: every colour in it came out pale. These are drawn in cells, their
// corners the right colours (DevUi::drawColour).
bool LightTool::drawPicker() {
  bool moved = false;
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float bar = ImGui::GetFrameHeight(), gap = ImGui::GetStyle().ItemInnerSpacing.x;
  const float side = std::max(ImGui::GetContentRegionAvail().x - bar - gap, 2 * bar);
  const auto hsvColour = [&](float h, float s, float v) {
    float r = 0, g = 0, b = 0;
    ImGui::ColorConvertHSVtoRGB(h, s, v, r, g, b);
    return host_.devui.drawColour(r, g, b);
  };
  const ImU32 black = host_.devui.drawColour(0, 0, 0), white = host_.devui.drawColour(1, 1, 1);

  const ImVec2 at = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("##square", ImVec2(side, side));
  if (ImGui::IsItemActive()) {
    hsv_[1] = std::clamp((ImGui::GetIO().MousePos.x - at.x) / side, 0.0f, 1.0f);
    hsv_[2] = std::clamp(1 - (ImGui::GetIO().MousePos.y - at.y) / side, 0.0f, 1.0f);
    moved = true;
  }
  ImGui::SameLine(0, gap);
  const ImVec2 hueAt = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("##hue", ImVec2(bar, side));
  if (ImGui::IsItemActive()) {
    hsv_[0] = std::clamp((ImGui::GetIO().MousePos.y - hueAt.y) / side, 0.0f, 0.9999f);
    moved = true;
  }

  constexpr int kCells = 24, kHues = 48;
  for (int y = 0; y < kCells; ++y) {
    for (int x = 0; x < kCells; ++x) {
      const float s0 = static_cast<float>(x) / kCells, s1 = static_cast<float>(x + 1) / kCells;
      const float v0 = 1 - static_cast<float>(y) / kCells, v1 = 1 - static_cast<float>(y + 1) / kCells;
      list->AddRectFilledMultiColor(ImVec2(at.x + s0 * side, at.y + (1 - v0) * side), ImVec2(at.x + s1 * side, at.y + (1 - v1) * side),
                                    hsvColour(hsv_[0], s0, v0), hsvColour(hsv_[0], s1, v0), hsvColour(hsv_[0], s1, v1),
                                    hsvColour(hsv_[0], s0, v1));
    }
  }
  for (int i = 0; i < kHues; ++i) {
    const float h0 = static_cast<float>(i) / kHues, h1 = static_cast<float>(i + 1) / kHues;
    const ImU32 c0 = hsvColour(h0, 1, 1), c1 = hsvColour(h1, 1, 1);
    list->AddRectFilledMultiColor(ImVec2(hueAt.x, hueAt.y + h0 * side), ImVec2(hueAt.x + bar, hueAt.y + h1 * side), c0, c0, c1, c1);
  }
  const ImVec2 dot(at.x + hsv_[1] * side, at.y + (1 - hsv_[2]) * side);
  list->AddCircle(dot, bar * 0.3f, black, 0, 3);
  list->AddCircle(dot, bar * 0.3f, white, 0, 1.5f);
  const float mark = hueAt.y + hsv_[0] * side;
  list->AddRect(ImVec2(hueAt.x - 1, mark - 3), ImVec2(hueAt.x + bar + 1, mark + 3), black, 0.0f, ImDrawFlags_None, 3.0f);
  list->AddRect(ImVec2(hueAt.x - 1, mark - 3), ImVec2(hueAt.x + bar + 1, mark + 3), white, 0.0f, ImDrawFlags_None, 1.5f);
  if (moved) ImGui::ColorConvertHSVtoRGB(hsv_[0], hsv_[1], hsv_[2], srgb_[0], srgb_[1], srgb_[2]);

  // The hex, typed or pasted with its # or without; taken as soon as it's whole.
  if (!hexTyping_) {
    const std::string hex = std::format("#{:02X}{:02X}{:02X}", byteOf(srgb_[0]), byteOf(srgb_[1]), byteOf(srgb_[2]));
    hex_.fill(0);
    std::copy(hex.begin(), hex.end(), hex_.begin());
  }
  ImGui::SetNextItemWidth(side);
  if (ImGui::InputText("##hex", hex_.data(), hex_.size(), ImGuiInputTextFlags_CharsUppercase | ImGuiInputTextFlags_CharsNoBlank | ImGuiInputTextFlags_AutoSelectAll)) {
    if (const auto c = parseHex(hex_.data())) setColour(*c), moved = true;
  }
  hexTyping_ = ImGui::IsItemActive();
  ImGui::SameLine(0, gap);
  const ImVec2 swatch = ImGui::GetCursorScreenPos();
  ImGui::Dummy(ImVec2(bar, bar));
  list->AddRectFilled(swatch, ImVec2(swatch.x + bar, swatch.y + bar), host_.devui.drawColour(srgb_[0], srgb_[1], srgb_[2]));
  return moved;
}

void LightTool::drawPanel() {
  ImGui::Checkbox("place lights", &on);
  ImGui::SetItemTooltip("left click: a light in the Grid cell there, or pick the one there to change it\nright click: take it away");
  if (!on) picked_.reset();
  if (on) {
    ImGui::TextUnformatted(picked_ ? "changing the picked light" : "the next light");
    bool moved = false;
    moved |= drawPicker();
    const auto slider = [&](const char* label, const char* id, float* v, float lo, float hi, const char* format, const char* help) {
      ImGui::TextUnformatted(label);
      ImGui::SetNextItemWidth(-FLT_MIN);
      moved |= ImGui::SliderFloat(id, v, lo, hi, format, ImGuiSliderFlags_AlwaysClamp);
      ImGui::SetItemTooltip("%s", help);
    };
    slider("light source size", "##size", &size_, kSizeLeast, kSizeMost, "%.2f m",
           "across: a bigger one's shadows are softer (Tier B; Tier C's lights are points)");
    slider("reaches", "##reach", &reachFeet_, kReachLeast, kReachMost, "%.0f ft", "how far its light goes (5 ft a tile)");
    slider("bright to", "##bright", &brightFeet_, 0, kReachMost, "%.0f ft", "then dim to its reach (Tier C; Tier B falls off smoothly)");
    if (moved) changed();
    if (picked_) {
      if (ImGui::Button("done")) picked_.reset();
      ImGui::SameLine();
      if (ImGui::Button("remove it") && picked_) take(*picked_);
    }
  }
  const auto count = std::count_if(lights_.all().begin(), lights_.all().end(), [](const Light& l) { return l.grid.has_value(); });
  ImGui::BeginDisabled(count == 0);
  if (ImGui::Button(std::format("remove all {}###clearlights", count).c_str())) zoneLoaded();
  ImGui::EndDisabled();
}

void LightTool::drawUi(const Mat4& vp, const std::optional<std::pair<double, double>>& pointer) {
  int w = 0, h = 0;
  SDL_GetWindowSize(host_.window, &w, &h);
  const auto draw = [&](const std::vector<OverlayLine>& lines, uint32_t colour) {
    host_.devui.drawOverlayLines(projectLines(vp, lines, static_cast<float>(w), static_cast<float>(h)), colour, true);
  };
  const auto rgbOf = [this](const Vec3& c) {  // 0xRRGGBB, as the target takes it
    const uint32_t v = host_.devui.drawColour(static_cast<float>(srgbOf(c.x)), static_cast<float>(srgbOf(c.y)), static_cast<float>(srgbOf(c.z)));
    return (v >> IM_COL32_R_SHIFT & 255) << 16 | (v >> IM_COL32_G_SHIFT & 255) << 8 | (v >> IM_COL32_B_SHIFT & 255);
  };
  const auto rings = [](const Vec3& at, double r, std::vector<OverlayLine>& out) {
    constexpr int kSides = 24;
    const auto point = [&](int axis, int i) {
      const double a = 2 * std::numbers::pi * i / kSides, c = r * std::cos(a), s = r * std::sin(a);
      return at + (axis == 0 ? Vec3{0, c, s} : axis == 1 ? Vec3{c, 0, s} : Vec3{c, s, 0});
    };
    for (int axis = 0; axis < 3; ++axis) {
      for (int i = 0; i < kSides; ++i) out.push_back({point(axis, i), point(axis, i + 1)});
    }
  };
  for (const Light& l : lights_.all()) {
    if (!l.grid) continue;
    std::vector<OverlayLine> lines;
    rings(l.at, l.radius, lines);
    draw(lines, rgbOf(l.colour));
    if (picked_ == *l.grid) {
      std::vector<OverlayLine> box;
      boxLines(cellLow(*l.grid), cellHigh(*l.grid), box);
      draw(box, 0xFFFFFF);
    }
  }
  if (!pointer) return;
  if (const auto t = targetAt(pointer->first, pointer->second)) {
    std::vector<OverlayLine> box;
    boxLines(cellLow(t->cell), cellHigh(t->cell), box);
    const Light next = lightIn(t->cell);
    if (!t->light) rings(next.at, next.radius, box);
    draw(box, t->light ? 0xFFFF00 : rgbOf(next.colour));
  }
}

void LightTool::addCommand(Console& console) {
  console.addCommand(
      "light",
      "light [at <px> <py> | in <gx> <gy> <gz> | remove <px> <py> | colour <#RRGGBB> | size <m> | reach <ft> | bright <ft> | tool [0|1] | clear]",
      "coloured lights on the Grid, as the Debug tab's: a click at a pixel of the picture (places one, or picks the one there), "
      "one put in a world Grid cell, or the settings the next one (or the picked one) takes; alone, the lights",
      [this](const CommandArgs& a, CommandOutput& out) {
        static constexpr const char* kUsage =
            "usage: light [at <px> <py> | in <gx> <gy> <gz> | remove <px> <py> | colour <#RRGGBB> | size <m> | reach <ft> | bright <ft> | tool [0|1] | clear]";
        if (a.size() == 1) {
          size_t count = 0;
          for (const Light& l : lights_.all()) {
            if (!l.grid) continue;
            ++count;
            out.print(std::format("  {} in Grid cell {} {} {} at {:.2f} {:.2f} {:.2f}: {:.2f} m across, bright {:.0f} ft, reaching {:.0f} ft{}",
                                  hexOf(l.colour), (*l.grid)[0], (*l.grid)[1], (*l.grid)[2], l.at.x, l.at.y, l.at.z, l.radius * 2,
                                  l.brightFeet, l.reachFeet, picked_ == *l.grid ? " (picked)" : ""));
          }
          return out.print(std::format("{} light{} on the Grid", count, count == 1 ? "" : "s"));
        }
        const std::string what(a[1]);
        int g[3] = {};
        double v = 0;
        if ((what == "at" || what == "remove") && a.size() == 4 && parseInt(a[2], &g[0]) && parseInt(a[3], &g[1])) {
          const auto [w, h] = host_.targetSize();
          if (!w || !h) return out.fail("there's no picture yet");
          const double sx = (g[0] + 0.5) / w, sy = (g[1] + 0.5) / h;
          return out.print(what == "at" ? press(sx, sy) : removeAt(sx, sy));
        }
        if (what == "in" && a.size() == 5 && parseInt(a[2], &g[0]) && parseInt(a[3], &g[1]) && parseInt(a[4], &g[2])) {
          return out.print(put({g[0], g[1], g[2]}));
        }
        if (what == "tool" && a.size() <= 3) {
          on = a.size() == 3 ? a[2] != "0" : !on;
          return out.print(on ? "placing lights while the Debug tab is open" : "not placing lights");
        }
        if (what == "clear" && a.size() == 2) {
          zoneLoaded();
          return out.print("lights cleared");
        }
        if (what == "colour" && a.size() == 3) {
          const auto c = parseHex(a[2]);
          if (!c) return out.fail("a colour is six hex digits: #RRGGBB");
          setColour(*c);
          return changed();
        }
        if (a.size() == 3 && parseNumber(a[2], &v)) {
          const float f = static_cast<float>(v);
          if (what == "size") {
            size_ = std::clamp(f, kSizeLeast, kSizeMost);
            return changed();
          }
          if (what == "reach") {
            reachFeet_ = std::clamp(f, kReachLeast, kReachMost);
            return changed();
          }
          if (what == "bright") {
            brightFeet_ = std::clamp(f, 0.0f, kReachMost);
            return changed();
          }
        }
        out.fail(kUsage);
      });
}

}  // namespace bxbe
