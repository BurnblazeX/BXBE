#pragma once

// --- Modules: features that can be turned off (plan §6) ---
//
// Every feature is a module. It declares what it needs (other modules, a
// tier, device capabilities) and its fallback when off, and gets a 0/1 cvar of
// its own name. A module runs when its cvar is on and everything it needs is
// there; otherwise it's off and its fallback stands in, so nothing breaks
// because a feature is missing. Leaving a module out of a build is just not
// adding it.
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "engine/caps.h"
#include "engine/cvar.h"
#include "engine/tier.h"

namespace bxbe {

struct ModuleNeeds {
  struct DeviceNeed {
    std::string words;  // "ray queries", for the log and the modules list
    std::function<bool(const DeviceCaps&)> check;
  };
  std::vector<std::string> modules;  // registered before this one
  Tier minTier = Tier::C;
  std::vector<DeviceNeed> device;
  // The highest tier it runs on: a feature a higher tier replaces (Tier C's box light).
  Tier maxTier = Tier::A;
};

class Module {
 public:
  virtual ~Module() = default;
  virtual std::string_view name() const = 0;      // also its cvar's name
  virtual std::string_view help() const = 0;
  virtual std::string_view fallback() const = 0;  // what stands in when it's off
  virtual ModuleNeeds needs() const { return {}; }
  virtual bool onByDefault() const { return true; }

  virtual void enable() {}
  virtual void disable() {}
};

class ModuleRegistry {
 public:
  explicit ModuleRegistry(CvarRegistry& cvars) : cvars_(cvars) {}
  ~ModuleRegistry();

  // Registers the module and its cvar. Needs must name modules already added.
  Module& add(std::unique_ptr<Module> module);

  // Works out what runs for this tier and device, then disables and enables
  // modules whose state changed. Cvar changes re-run it with the same inputs.
  void resolve(Tier tier, const DeviceCaps& caps);
  void disableAll();  // before the device goes away

  bool active(std::string_view name) const;

  struct Status {
    std::string name;
    bool active = false;
    std::string why;  // when off: the cvar, the tier, a missing need
    std::string fallback;
  };
  std::vector<Status> status() const;

 private:
  struct Entry {
    std::unique_ptr<Module> module;
    Cvar* cvar = nullptr;
    bool active = false;
    std::string why;
  };
  Entry* find(std::string_view name);
  const Entry* find(std::string_view name) const;
  void apply();

  CvarRegistry& cvars_;
  std::vector<Entry> entries_;  // registration order: needs come first
  bool resolved_ = false;
  Tier tier_ = Tier::C;
  DeviceCaps caps_;
};

}  // namespace bxbe
