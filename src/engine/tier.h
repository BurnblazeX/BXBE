#pragma once

// --- Tiers (plan §2) ---
//
// Tier A: hardware ray tracing supported. Tier B: software tracing (compute).
// Tier C: neither, the box light and voxel AO only.
// The device sets the ceiling (tierCeiling), never the platform. The first
// launch is Tier C; the player goes up from there and the choice is saved. A
// crash guard (Store::beginSession) puts it back to Tier C.
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/caps.h"

namespace bxbe {

enum class Tier : uint8_t { C, B, A };  // ordered: C < B < A

std::string_view tierName(Tier tier);  // "Tier A", for people
std::string_view tierKey(Tier tier);   // "a", for the console and the store
std::optional<Tier> parseTier(std::string_view name);  // "a" or "tier a", any case

// What the device lacks for `tier`, as words for the log and the greyed-out
// choice; empty when it can run it.
std::vector<std::string> missingFor(Tier tier, const DeviceCaps& caps);

// The highest tier the device can run; none if it can't run BXBE at all.
std::optional<Tier> tierCeiling(const DeviceCaps& caps);

struct TierInputs {
  Tier ceiling = Tier::C;
  std::optional<Tier> saved;     // the player's remembered choice
  bool lastRunCrashed = false;   // the crash guard's lock was still there
  std::optional<Tier> override;  // --tier: this run only, never saved
};

struct TierChoice {
  Tier tier = Tier::C;     // what this run uses
  Tier save = Tier::C;     // what the store should hold afterwards
  std::string why;
};

TierChoice chooseTier(const TierInputs& in);

}  // namespace bxbe
