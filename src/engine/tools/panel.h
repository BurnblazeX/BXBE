#pragma once

// --- The side panel: the Editor and Debug tabs, down the left edge ---
//
// F1 opens it on the Editor tab (the editor on), F2 on the Debug tab (the
// game's own controls); the key of the tab showing closes it. With it open,
// the tabs at its top switch, the editor on with its tab and off with the
// other; closing the panel turns it off. `panel [editor|debug|off]` does the same
// from the console.
//
// The Debug tab's sections: the engine's (view, light, profiling, assets)
// and those the game adds for its own state (addDebugSection).
//
// Phones (touch_buttons) have the Debug tab alone, opened and closed by an
// arrow sticking out of the screen's left edge.
#include <SDL3/SDL.h>

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

namespace bxbe {

class Console;
class Cvar;
class CvarRegistry;
class Editor;
struct Host;

class SidePanel {
 public:
  enum class Tab { Editor, Debug };

  SidePanel(Host& host, Editor& editor, const Cvar& phone);
  SidePanel(const SidePanel&) = delete;
  SidePanel& operator=(const SidePanel&) = delete;

  // F1 and F2; true when the event was one of them.
  bool handleEvent(const SDL_Event& e);
  // The panel (windowed): editorTab draws the Editor tab's contents.
  void draw(const std::function<void()>& editorTab);
  // A section of the Debug tab, under a header (sections of one name share
  // it, in the order added), between the engine's first and last ones.
  void addDebugSection(const std::string& name, std::function<void()> draw, bool open = true);
  // Whether a point (window coordinates) is on last frame's panel or arrow.
  bool covers(float x, float y) const;
  // Where last frame's panel and arrow end on the right (0 when closed).
  float right() const { return std::max(rect_[2], arrow_[2]); }

  void show(Tab tab);
  void close();
  bool open() const { return open_; }
  Tab tab() const { return tab_; }

 private:
  void follow();  // after the editor turned on or off by itself (`editor`)
  void addCommands(Console& console);
  void drawDebug();
  struct Section {
    std::string name;
    bool open = true;
    std::vector<std::function<void()>> parts;
  };

  Host& host_;
  Editor& editor_;
  const Cvar& phone_;
  bool open_ = false;
  Tab tab_ = Tab::Editor;
  bool selectTab_ = false;   // the tab bar shows tab_ next frame
  bool editorWasOn_ = false;
  float rect_[4] = {}, arrow_[4] = {};  // x0, y0, x1, y1; empty when not drawn
  std::vector<Section> sections_;
};

// A cvar as a control: a checkbox, a slider within its limits or a list of
// its choices, under its name; its help on hover. True when changed.
// onRelease: a slider sets it when let go, not while dragged (render_scale
// rebuilds the targets).
// The Editor tab's material swatch, a side: a whole multiple of the art's
// 24 texels (crisp), near 56 pixels a display scale.
float materialSwatch();
// The panel's width: three swatches across its bordered, scrolling grid, exactly.
float panelWidth();

bool cvarControl(CvarRegistry& cvars, const char* name, const char* label = nullptr, bool onRelease = false);

}  // namespace bxbe
