#include "engine/cvar.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <charconv>
#include <format>

namespace bxbe {
namespace {

std::string lower(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return out;
}

[[maybe_unused]] bool validName(std::string_view name) {  // for the assert
  if (name.empty()) return false;
  return std::all_of(name.begin(), name.end(), [](char ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '.';
  });
}

}  // namespace

std::string quoteForConsole(std::string_view text) {
  const bool plain = !text.empty() && std::none_of(text.begin(), text.end(), [](char ch) {
    return std::isspace(static_cast<unsigned char>(ch)) || ch == ';' || ch == '"' || ch == '\\' || ch == '/';
  });
  if (plain) return std::string(text);
  std::string out = "\"";
  for (char ch : text) {
    if (ch == '"' || ch == '\\') out += '\\';
    out += ch;
  }
  return out + "\"";
}

// --- Cvar ---

bool Cvar::getBool() const { return std::get<bool>(value_); }
int64_t Cvar::getInt() const { return std::get<int64_t>(value_); }
double Cvar::getFloat() const { return std::get<double>(value_); }
const std::string& Cvar::getString() const { return std::get<std::string>(value_); }

std::string Cvar::format(const Value& v) const {
  switch (type_) {
    case CvarType::Bool: return std::get<bool>(v) ? "1" : "0";
    case CvarType::Int: return std::to_string(std::get<int64_t>(v));
    case CvarType::Float: return std::format("{}", std::get<double>(v));
    default: return std::get<std::string>(v);
  }
}

std::string Cvar::text() const { return format(value_); }
std::string Cvar::defaultText() const { return format(default_); }

std::string Cvar::describe() const {
  std::string limits;
  switch (type_) {
    case CvarType::Bool: limits = "0 or 1"; break;
    case CvarType::Int: limits = std::format("{}..{}", static_cast<int64_t>(min_), static_cast<int64_t>(max_)); break;
    case CvarType::Float: limits = std::format("{}..{}", min_, max_); break;
    case CvarType::Enum:
      for (size_t i = 0; i < choices_.size(); ++i) limits += (i ? "|" : "") + choices_[i];
      break;
    default: limits = "text"; break;
  }
  return std::format("{} = {} (default {}, {}{}): {}", name_, quoteForConsole(text()), quoteForConsole(defaultText()),
                     limits, saved() ? "" : ", this session only", help_);
}

bool Cvar::parse(std::string_view text, Value* out, std::string* error) const {
  auto fail = [&](std::string why) {
    if (error) *error = std::move(why);
    return false;
  };
  switch (type_) {
    case CvarType::Bool: {
      const std::string t = lower(text);
      if (t == "1" || t == "true" || t == "on" || t == "yes") {
        *out = true;
      } else if (t == "0" || t == "false" || t == "off" || t == "no") {
        *out = false;
      } else {
        return fail(std::format("{} takes 0 or 1, not \"{}\"", name_, text));
      }
      return true;
    }
    case CvarType::Int: {
      int64_t v = 0;
      auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
      if (ec != std::errc{} || end != text.data() + text.size()) {
        return fail(std::format("{} takes a whole number, not \"{}\"", name_, text));
      }
      if (v < static_cast<int64_t>(min_) || v > static_cast<int64_t>(max_)) {
        return fail(std::format("{} takes {}..{}, not {}", name_, static_cast<int64_t>(min_),
                                static_cast<int64_t>(max_), v));
      }
      *out = v;
      return true;
    }
    case CvarType::Float: {
      double v = 0;
      auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
      if (ec != std::errc{} || end != text.data() + text.size()) {
        return fail(std::format("{} takes a number, not \"{}\"", name_, text));
      }
      if (v < min_ || v > max_) return fail(std::format("{} takes {}..{}, not {}", name_, min_, max_, v));
      *out = v;
      return true;
    }
    case CvarType::Enum: {
      const std::string t = lower(text);
      for (const std::string& c : choices_) {
        if (c == t) {
          *out = c;
          return true;
        }
      }
      std::string list;
      for (size_t i = 0; i < choices_.size(); ++i) list += (i ? ", " : "") + choices_[i];
      return fail(std::format("{} takes {}, not \"{}\"", name_, list, text));
    }
    default:
      *out = std::string(text);
      return true;
  }
}

void Cvar::take(Value value) {
  if (value == value_) return;
  value_ = std::move(value);
  if (saved() && dirty_) *dirty_ = true;
  for (auto& listener : listeners_) listener(*this);
}

bool Cvar::set(std::string_view text, std::string* error) {
  Value v;
  if (!parse(text, &v, error)) return false;
  if (validator_ && !validator_(*this, format(v), error)) return false;
  take(std::move(v));
  return true;
}

void Cvar::reset() { take(default_); }

// --- CvarRegistry ---

Cvar& CvarRegistry::add(std::string name, std::string help, CvarType type, uint32_t flags) {
  assert(validName(name) && "cvar names are lower case: a-z, 0-9, _ and .");
  assert(!cvars_.contains(name) && "a cvar of that name already exists");
  auto cvar = std::make_unique<Cvar>();
  cvar->name_ = name;
  cvar->help_ = std::move(help);
  cvar->type_ = type;
  cvar->flags_ = flags;
  cvar->dirty_ = &dirty_;
  Cvar& ref = *cvar;
  cvars_.emplace(std::move(name), std::move(cvar));
  return ref;
}

Cvar& CvarRegistry::addBool(std::string name, bool value, std::string help, uint32_t flags) {
  Cvar& c = add(std::move(name), std::move(help), CvarType::Bool, flags);
  c.value_ = c.default_ = value;
  return c;
}

Cvar& CvarRegistry::addInt(std::string name, int64_t value, int64_t min, int64_t max, std::string help,
                           uint32_t flags) {
  Cvar& c = add(std::move(name), std::move(help), CvarType::Int, flags);
  c.value_ = c.default_ = value;
  c.min_ = static_cast<double>(min);
  c.max_ = static_cast<double>(max);
  return c;
}

Cvar& CvarRegistry::addFloat(std::string name, double value, double min, double max, std::string help,
                             uint32_t flags) {
  Cvar& c = add(std::move(name), std::move(help), CvarType::Float, flags);
  c.value_ = c.default_ = value;
  c.min_ = min;
  c.max_ = max;
  return c;
}

Cvar& CvarRegistry::addString(std::string name, std::string value, std::string help, uint32_t flags) {
  Cvar& c = add(std::move(name), std::move(help), CvarType::String, flags);
  c.value_ = c.default_ = std::move(value);
  return c;
}

Cvar& CvarRegistry::addEnum(std::string name, std::string value, std::vector<std::string> choices, std::string help,
                            uint32_t flags) {
  Cvar& c = add(std::move(name), std::move(help), CvarType::Enum, flags);
  assert(std::find(choices.begin(), choices.end(), value) != choices.end());
  c.value_ = c.default_ = std::move(value);
  c.choices_ = std::move(choices);
  return c;
}

Cvar* CvarRegistry::find(std::string_view name) {
  auto it = cvars_.find(lower(name));
  return it == cvars_.end() ? nullptr : it->second.get();
}

const Cvar* CvarRegistry::find(std::string_view name) const {
  auto it = cvars_.find(lower(name));
  return it == cvars_.end() ? nullptr : it->second.get();
}

std::vector<const Cvar*> CvarRegistry::all() const {
  std::vector<const Cvar*> out;
  for (const auto& [name, cvar] : cvars_) out.push_back(cvar.get());
  return out;
}

std::string CvarRegistry::configText() const {
  std::string out = "// BXBE config: saved cvars that differ from their defaults. Rewritten as they change.\n";
  for (const auto& [name, cvar] : cvars_) {
    if (cvar->saved() && !cvar->isDefault()) out += std::format("set {} {}\n", name, quoteForConsole(cvar->text()));
  }
  return out;
}

}  // namespace bxbe
