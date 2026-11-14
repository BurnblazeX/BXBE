#include "engine/store.h"

#include <SDL3/SDL.h>

#include <fstream>
#include <string>

namespace bxbe {
namespace fs = std::filesystem;

Store::Store(fs::path dir) : dir_(std::move(dir)) {
  std::error_code ec;
  fs::create_directories(dir_, ec);
}

std::optional<Tier> Store::loadTier() const {
  std::ifstream in(dir_ / "tier.txt");
  std::string word;
  if (!(in >> word)) return std::nullopt;
  // The tiers' names before 2026-11-14.
  if (word == "potato") return Tier::C;
  if (word == "software") return Tier::B;
  if (word == "hardware") return Tier::A;
  return parseTier(word);
}

void Store::saveTier(Tier tier) const {
  saveText("tier.txt", std::string(tierKey(tier)) + "\n");
}

bool Store::beginSession() const {
  const bool crashed = fs::exists(dir_ / "running.lock");
  saveText("running.lock", "BXBE is running; if this file is here at start, the last run didn't exit cleanly.\n");
  return crashed;
}

void Store::endSession() const {
  std::error_code ec;
  fs::remove(dir_ / "running.lock", ec);
}

void Store::saveText(std::string_view name, std::string_view text) const {
  std::ofstream out(dir_ / fs::path(name), std::ios::out | std::ios::trunc | std::ios::binary);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

fs::path defaultStoreDir(const char* org, const char* app) {
  char* pref = SDL_GetPrefPath(org, app);
  if (!pref) return fs::current_path();
  fs::path dir(std::u8string(reinterpret_cast<const char8_t*>(pref)));
  SDL_free(pref);
  return dir;
}

}  // namespace bxbe
