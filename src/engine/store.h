#pragma once

// --- The store: files the engine keeps between runs ---
//
// A directory (the user's pref path by default, --store for tests) holding:
//   tier.txt      the player's tier choice
//   running.lock  the crash guard: written at start, removed at a clean exit
//   device.json   the last capabilities record
//   bxbe.log      this run's log
#include <filesystem>
#include <optional>
#include <string_view>

#include "engine/tier.h"

namespace bxbe {

class Store {
 public:
  explicit Store(std::filesystem::path dir);

  const std::filesystem::path& dir() const { return dir_; }

  std::optional<Tier> loadTier() const;
  void saveTier(Tier tier) const;

  // Writes the lock; true if it was already there (the last run crashed).
  bool beginSession() const;
  void endSession() const;

  void saveText(std::string_view name, std::string_view text) const;

 private:
  std::filesystem::path dir_;
};

// SDL's per-user pref path for org/app, or the current directory if it has none.
std::filesystem::path defaultStoreDir(const char* org, const char* app);

}  // namespace bxbe
