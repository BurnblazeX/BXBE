#pragma once

// --- A little JSON: enough for the control channel and saved records ---
//
// jsonString() quotes text; parseJson() reads a whole value. Numbers are read
// as doubles. The heavy JSON (.bbmodel) goes through simdjson in B1 (plan §9).
#include <cstdint>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace bxbe {

inline std::string jsonString(std::string_view s) {
  std::string out = "\"";
  for (char ch : s) {
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(ch) < 0x20) {
          out += std::format("\\u{:04x}", static_cast<unsigned>(static_cast<unsigned char>(ch)));
        } else {
          out += ch;
        }
    }
  }
  return out + "\"";
}

struct JsonValue {
  using Array = std::vector<JsonValue>;
  using Object = std::map<std::string, JsonValue, std::less<>>;
  std::variant<std::nullptr_t, bool, double, std::string, std::shared_ptr<Array>, std::shared_ptr<Object>> v;

  bool isBool() const { return std::holds_alternative<bool>(v); }
  bool isString() const { return std::holds_alternative<std::string>(v); }
  bool isArray() const { return std::holds_alternative<std::shared_ptr<Array>>(v); }
  bool isObject() const { return std::holds_alternative<std::shared_ptr<Object>>(v); }
  bool asBool() const { return std::get<bool>(v); }
  const std::string& asString() const { return std::get<std::string>(v); }
  const Array& asArray() const { return *std::get<std::shared_ptr<Array>>(v); }
  const Object& asObject() const { return *std::get<std::shared_ptr<Object>>(v); }
  // The member, or nullptr when this isn't an object or has no such key.
  const JsonValue* get(std::string_view key) const {
    if (!isObject()) return nullptr;
    auto it = asObject().find(key);
    return it == asObject().end() ? nullptr : &it->second;
  }
};

namespace detail {

class JsonReader {
 public:
  explicit JsonReader(std::string_view s) : s_(s) {}

  std::optional<JsonValue> document() {
    auto v = value(0);
    skip();
    if (!v || i_ != s_.size()) return std::nullopt;
    return v;
  }

 private:
  void skip() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
  }
  bool eat(char c) {
    skip();
    if (i_ < s_.size() && s_[i_] == c) {
      ++i_;
      return true;
    }
    return false;
  }
  bool word(std::string_view w) {
    if (s_.substr(i_, w.size()) != w) return false;
    i_ += w.size();
    return true;
  }
  static void utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
      out += static_cast<char>(cp);
    } else if (cp < 0x800) {
      out += static_cast<char>(0xC0 | (cp >> 6));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      out += static_cast<char>(0xE0 | (cp >> 12));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    }
  }
  std::optional<std::string> string() {
    if (!eat('"')) return std::nullopt;
    std::string out;
    while (i_ < s_.size()) {
      const char c = s_[i_++];
      if (c == '"') return out;
      if (c != '\\') {
        out += c;
        continue;
      }
      if (i_ >= s_.size()) return std::nullopt;
      const char e = s_[i_++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          if (i_ + 4 > s_.size()) return std::nullopt;
          uint32_t cp = 0;
          for (int k = 0; k < 4; ++k) {
            const char h = s_[i_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
            else return std::nullopt;
          }
          utf8(out, cp);
          break;
        }
        default: return std::nullopt;
      }
    }
    return std::nullopt;
  }
  std::optional<JsonValue> value(int depth) {
    if (depth > 64) return std::nullopt;
    skip();
    if (i_ >= s_.size()) return std::nullopt;
    const char c = s_[i_];
    if (c == '"') {
      auto s = string();
      if (!s) return std::nullopt;
      return JsonValue{std::move(*s)};
    }
    if (c == '{') {
      ++i_;
      auto obj = std::make_shared<JsonValue::Object>();
      if (eat('}')) return JsonValue{obj};
      do {
        skip();
        auto key = string();
        if (!key || !eat(':')) return std::nullopt;
        auto v = value(depth + 1);
        if (!v) return std::nullopt;
        (*obj)[std::move(*key)] = std::move(*v);
      } while (eat(','));
      if (!eat('}')) return std::nullopt;
      return JsonValue{obj};
    }
    if (c == '[') {
      ++i_;
      auto arr = std::make_shared<JsonValue::Array>();
      if (eat(']')) return JsonValue{arr};
      do {
        auto v = value(depth + 1);
        if (!v) return std::nullopt;
        arr->push_back(std::move(*v));
      } while (eat(','));
      if (!eat(']')) return std::nullopt;
      return JsonValue{arr};
    }
    if (word("true")) return JsonValue{true};
    if (word("false")) return JsonValue{false};
    if (word("null")) return JsonValue{nullptr};
    const size_t start = i_;
    while (i_ < s_.size() && (s_[i_] == '-' || s_[i_] == '+' || s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E' ||
                              (s_[i_] >= '0' && s_[i_] <= '9'))) {
      ++i_;
    }
    if (start == i_) return std::nullopt;
    try {
      return JsonValue{std::stod(std::string(s_.substr(start, i_ - start)))};
    } catch (...) {
      return std::nullopt;
    }
  }

  std::string_view s_;
  size_t i_ = 0;
};

}  // namespace detail

inline std::optional<JsonValue> parseJson(std::string_view text) { return detail::JsonReader(text).document(); }

}  // namespace bxbe
