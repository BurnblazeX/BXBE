#include "engine/module.h"

#include <cassert>
#include <format>

#include "engine/log.h"

namespace bxbe {

ModuleRegistry::~ModuleRegistry() { disableAll(); }

Module& ModuleRegistry::add(std::unique_ptr<Module> module) {
  for (const std::string& need : module->needs().modules) {
    assert(find(need) && "a module's needs must be added before it");
    (void)need;
  }
  Entry e;
  e.cvar = &cvars_.addBool(std::string(module->name()), module->onByDefault(),
                           std::format("{} (off: {})", module->help(), module->fallback()));
  e.module = std::move(module);
  e.cvar->onChange([this](Cvar&) {
    if (resolved_) apply();
  });
  entries_.push_back(std::move(e));
  return *entries_.back().module;
}

ModuleRegistry::Entry* ModuleRegistry::find(std::string_view name) {
  for (Entry& e : entries_) {
    if (e.module->name() == name) return &e;
  }
  return nullptr;
}

const ModuleRegistry::Entry* ModuleRegistry::find(std::string_view name) const {
  return const_cast<ModuleRegistry*>(this)->find(name);
}

void ModuleRegistry::resolve(Tier tier, const DeviceCaps& caps) {
  tier_ = tier;
  caps_ = caps;
  resolved_ = true;
  apply();
}

void ModuleRegistry::apply() {
  // Registration order puts needs first, so one pass settles everything.
  std::vector<bool> next(entries_.size());
  for (size_t i = 0; i < entries_.size(); ++i) {
    Entry& e = entries_[i];
    const ModuleNeeds needs = e.module->needs();
    std::string why;
    if (!e.cvar->getBool()) {
      why = std::format("{} 0", e.cvar->name());
    } else if (tier_ < needs.minTier) {
      why = std::format("needs {}", tierName(needs.minTier));
    } else if (tier_ > needs.maxTier) {
      why = std::format("{} only: replaced above it", tierName(needs.maxTier));
    } else {
      for (const auto& d : needs.device) {
        if (!d.check(caps_)) {
          why = std::format("the device has no {}", d.words);
          break;
        }
      }
      for (const std::string& m : needs.modules) {
        if (!why.empty()) break;
        for (size_t j = 0; j < i; ++j) {
          if (entries_[j].module->name() == m && !next[j]) why = std::format("needs {}", m);
        }
      }
    }
    next[i] = why.empty();
    e.why = why;
  }
  // Off first, dependents before what they need; then on, needs first.
  for (size_t i = entries_.size(); i-- > 0;) {
    Entry& e = entries_[i];
    if (e.active && !next[i]) {
      e.module->disable();
      e.active = false;
      log::info("module {} off: {}; {}", e.module->name(), e.why, e.module->fallback());
    }
  }
  for (size_t i = 0; i < entries_.size(); ++i) {
    Entry& e = entries_[i];
    if (!e.active && next[i]) {
      e.module->enable();
      e.active = true;
    }
  }
}

void ModuleRegistry::disableAll() {
  for (size_t i = entries_.size(); i-- > 0;) {
    if (entries_[i].active) {
      entries_[i].module->disable();
      entries_[i].active = false;
    }
  }
  resolved_ = false;
}

bool ModuleRegistry::active(std::string_view name) const {
  const Entry* e = find(name);
  return e && e->active;
}

std::vector<ModuleRegistry::Status> ModuleRegistry::status() const {
  std::vector<Status> out;
  for (const Entry& e : entries_) {
    out.push_back({std::string(e.module->name()), e.active, e.why, std::string(e.module->fallback())});
  }
  return out;
}

}  // namespace bxbe
