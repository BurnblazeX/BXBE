#include "engine/tier.h"

#include <algorithm>
#include <cctype>
#include <format>

namespace bxbe {

std::string_view tierName(Tier tier) {
  switch (tier) {
    case Tier::A: return "Tier A";
    case Tier::B: return "Tier B";
    default: return "Tier C";
  }
}

std::string_view tierKey(Tier tier) {
  switch (tier) {
    case Tier::A: return "a";
    case Tier::B: return "b";
    default: return "c";
  }
}

std::optional<Tier> parseTier(std::string_view name) {
  std::string lower(name);
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  if (lower.starts_with("tier")) lower.erase(0, lower.find_first_not_of(' ', 4));
  for (Tier t : {Tier::C, Tier::B, Tier::A}) {
    if (lower == tierKey(t)) return t;
  }
  return std::nullopt;
}

std::vector<std::string> missingFor(Tier tier, const DeviceCaps& c) {
  std::vector<std::string> missing;
  // Tiers C and B share the floor for now; Tier B's own needs are added as
  // B4 builds it (bindless is decided then, plan §2.2).
  if (c.apiVersion < VK_API_VERSION_1_1) missing.emplace_back("Vulkan 1.1");
  if (c.queueFamily < 0) missing.emplace_back("a graphics and compute queue");
  if (tier == Tier::A) {
    if (c.apiVersion < VK_API_VERSION_1_3) missing.emplace_back("Vulkan 1.3");
    if (!c.accelerationStructure) missing.emplace_back("acceleration structures");
    if (!c.rayQuery) missing.emplace_back("ray queries");
    if (!c.bufferDeviceAddress) missing.emplace_back("buffer device addresses");
    if (!c.deferredHostOperations) missing.emplace_back("deferred host operations");
  }
  return missing;
}

std::optional<Tier> tierCeiling(const DeviceCaps& caps) {
  for (Tier t : {Tier::A, Tier::B, Tier::C}) {
    if (missingFor(t, caps).empty()) return t;
  }
  return std::nullopt;
}

TierChoice chooseTier(const TierInputs& in) {
  TierChoice out;
  // A crash forgets the choice: the player goes up again from Tier C, so a
  // tier that crashes can't crash every second launch. A choice above the
  // ceiling is kept (the GPU may come back) and only this run is held down.
  out.save = in.lastRunCrashed ? Tier::C : in.saved.value_or(Tier::C);

  Tier wanted = Tier::C;
  if (in.override) {
    wanted = *in.override;
    out.why = std::format("--tier {}", tierKey(wanted));
  } else if (in.lastRunCrashed) {
    out.why = "the last run didn't exit cleanly";
  } else if (in.saved) {
    wanted = *in.saved;
    out.why = "the saved choice";
  } else {
    out.why = "first launch";
  }
  out.tier = std::min(wanted, in.ceiling);
  if (out.tier != wanted) out.why += std::format(", held to the device's ceiling ({})", tierName(in.ceiling));
  return out;
}

}  // namespace bxbe
