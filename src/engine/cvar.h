#pragma once

// --- Console variables (plan §7.1) ---
//
// A cvar is a typed value with a name, help text, a default and limits. Every
// feature toggle is one (modules register theirs, §6). Saved cvars that
// differ from their default are written to config.cfg; session cvars never are.
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace bxbe {

enum class CvarType { Bool, Int, Float, String, Enum };

enum CvarFlags : uint32_t {
  CvarSaved = 0,
  CvarSession = 1u << 0,  // never written to the config
};

class Cvar {
 public:
  using Listener = std::function<void(Cvar&)>;
  // Checks a parsed value before it's taken; false (with a reason) refuses it.
  using Validator = std::function<bool(const Cvar& cvar, std::string_view text, std::string* error)>;

  const std::string& name() const { return name_; }
  const std::string& help() const { return help_; }
  CvarType type() const { return type_; }
  bool saved() const { return !(flags_ & CvarSession); }

  bool getBool() const;
  int64_t getInt() const;
  double getFloat() const;
  const std::string& getString() const;  // String and Enum

  std::string text() const;  // the value as typed: 1/0, 12, 0.5, low
  std::string defaultText() const;
  std::string describe() const;  // "name = value (default, limits): help"
  bool isDefault() const { return value_ == default_; }
  // Int and Float: the limits; Enum: its choices (the panel's sliders and lists).
  double min() const { return min_; }
  double max() const { return max_; }
  const std::vector<std::string>& choices() const { return choices_; }

  // Parses `text`, checks it against the type and limits, and takes it.
  // On failure the value is unchanged and `error` says why.
  bool set(std::string_view text, std::string* error = nullptr);
  void reset();

  void onChange(Listener listener) { listeners_.push_back(std::move(listener)); }
  void setValidator(Validator validator) { validator_ = std::move(validator); }

 private:
  friend class CvarRegistry;
  using Value = std::variant<bool, int64_t, double, std::string>;

  bool parse(std::string_view text, Value* out, std::string* error) const;
  void take(Value value);
  std::string format(const Value& value) const;

  std::string name_;
  std::string help_;
  CvarType type_ = CvarType::Bool;
  uint32_t flags_ = 0;
  Value value_;
  Value default_;
  double min_ = 0, max_ = 0;          // Int and Float
  std::vector<std::string> choices_;  // Enum
  std::vector<Listener> listeners_;
  Validator validator_;
  bool* dirty_ = nullptr;  // the registry's "config needs saving"
};

class CvarRegistry {
 public:
  Cvar& addBool(std::string name, bool value, std::string help, uint32_t flags = CvarSaved);
  Cvar& addInt(std::string name, int64_t value, int64_t min, int64_t max, std::string help,
               uint32_t flags = CvarSaved);
  Cvar& addFloat(std::string name, double value, double min, double max, std::string help,
                 uint32_t flags = CvarSaved);
  Cvar& addString(std::string name, std::string value, std::string help, uint32_t flags = CvarSaved);
  Cvar& addEnum(std::string name, std::string value, std::vector<std::string> choices, std::string help,
                uint32_t flags = CvarSaved);

  Cvar* find(std::string_view name);
  const Cvar* find(std::string_view name) const;
  std::vector<const Cvar*> all() const;  // by name

  // "set name value" for each saved cvar that isn't at its default.
  std::string configText() const;
  bool dirty() const { return dirty_; }
  void clearDirty() { dirty_ = false; }

 private:
  Cvar& add(std::string name, std::string help, CvarType type, uint32_t flags);

  std::map<std::string, std::unique_ptr<Cvar>, std::less<>> cvars_;
  bool dirty_ = false;
};

// Puts quotes round a value when the console would otherwise split it.
std::string quoteForConsole(std::string_view text);

}  // namespace bxbe
