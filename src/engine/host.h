#pragma once

// --- What the program lends the game (main.cpp fills it in) ---
#include <SDL3/SDL.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <utility>

namespace bxbe {

class Console;
class CvarRegistry;
class DevUi;
class Renderer;
class Store;

// What the program lends the game. window and targetSize are filled in once
// the window exists; the game reads them only from its frame calls and commands.
struct Host {
  CvarRegistry& cvars;
  Console& console;
  Renderer& renderer;
  DevUi& devui;  // drawn and asked only windowed
  const Store& store;
  std::filesystem::path programDir;  // the shipped levels/ beside the program
  std::filesystem::path assetsDir;   // the art
  std::filesystem::path levelsDir;   // where zones save, and are looked for first
  bool windowed = false;
  SDL_Window* window = nullptr;                              // null headless
  std::function<std::pair<uint32_t, uint32_t>()> targetSize;  // the picture's pixels
  bool hidden = false;  // --hidden: a window for tests (loads don't put up the loading screen)
};

}  // namespace bxbe
