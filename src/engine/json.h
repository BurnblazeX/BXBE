#pragma once

// --- A little JSON: the control channel, saved records and zone headers ---
//
// jsonString() quotes text; parseJson() reads a whole value; writeJson()
// writes one exactly as JavaScript's JSON.stringify does - objects keep their
// keys' order, numbers print as JS prints them - because a .bxz's header is
// JSON and a zone saves back byte for byte (world/zone.h). Numbers are
// doubles. The heavy JSON (.bbmodel) goes through simdjson (plan §9).
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace bxbe {

// Quoted as JSON.stringify quotes it.
inline std::string jsonString(std::string_view s) {
  std::string out = "\"";
  for (char ch : s) {
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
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

// A number as JavaScript's Number.prototype.toString prints it: the shortest
// digits that read back the same, plain from 1e-6 up to 1e21, exponential
// outside ("1e+21", "1.5e-7"). NaN and the infinities are JSON's null.
inline std::string jsNumber(double x) {
  if (!std::isfinite(x)) return "null";
  if (x == 0) return "0";
  if (x < 0) return "-" + jsNumber(-x);
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific);
  const std::string_view sci(buf, static_cast<size_t>(r.ptr - buf));  // d.ddde+XX
  const size_t e = sci.find('e');
  std::string digits(1, sci[0]);
  if (e > 1) digits += sci.substr(2, e - 2);
  int exp = 0;
  std::from_chars(sci.data() + e + (sci[e + 1] == '+' ? 2 : 1), sci.data() + sci.size(), exp);
  const int k = static_cast<int>(digits.size()), n = exp + 1;
  if (k <= n && n <= 21) return digits + std::string(static_cast<size_t>(n - k), '0');
  if (0 < n && n <= 21) return digits.substr(0, static_cast<size_t>(n)) + "." + digits.substr(static_cast<size_t>(n));
  if (-6 < n && n <= 0) return "0." + std::string(static_cast<size_t>(-n), '0') + digits;
  const std::string tail = std::format("e{}{}", n - 1 >= 0 ? "+" : "-", std::abs(n - 1));
  return k == 1 ? digits + tail : digits.substr(0, 1) + "." + digits.substr(1) + tail;
}

struct JsonValue {
  using Array = std::vector<JsonValue>;
  // In the order the keys came: JSON.stringify writes them back in that order.
  using Object = std::vector<std::pair<std::string, JsonValue>>;
  std::variant<std::nullptr_t, bool, double, std::string, std::shared_ptr<Array>, std::shared_ptr<Object>> v;

  JsonValue() = default;
  JsonValue(std::nullptr_t) {}
  JsonValue(bool b) : v(b) {}
  JsonValue(double d) : v(d) {}
  JsonValue(int i) : v(static_cast<double>(i)) {}
  JsonValue(std::string s) : v(std::move(s)) {}
  JsonValue(std::string_view s) : v(std::string(s)) {}
  JsonValue(const char* s) : v(std::string(s)) {}
  JsonValue(std::shared_ptr<Array> a) : v(std::move(a)) {}
  JsonValue(std::shared_ptr<Object> o) : v(std::move(o)) {}
  static JsonValue array(Array items = {}) { return JsonValue(std::make_shared<Array>(std::move(items))); }
  static JsonValue object() { return JsonValue(std::make_shared<Object>()); }

  bool isNull() const { return std::holds_alternative<std::nullptr_t>(v); }
  bool isBool() const { return std::holds_alternative<bool>(v); }
  bool isNumber() const { return std::holds_alternative<double>(v); }
  bool isString() const { return std::holds_alternative<std::string>(v); }
  bool isArray() const { return std::holds_alternative<std::shared_ptr<Array>>(v); }
  bool isObject() const { return std::holds_alternative<std::shared_ptr<Object>>(v); }
  // A number with no fraction (Number.isInteger).
  bool isInteger() const { return isNumber() && std::isfinite(asNumber()) && std::trunc(asNumber()) == asNumber(); }
  bool asBool() const { return std::get<bool>(v); }
  double asNumber() const { return std::get<double>(v); }
  const std::string& asString() const { return std::get<std::string>(v); }
  const Array& asArray() const { return *std::get<std::shared_ptr<Array>>(v); }
  const Object& asObject() const { return *std::get<std::shared_ptr<Object>>(v); }
  Array& asArray() { return *std::get<std::shared_ptr<Array>>(v); }
  Object& asObject() { return *std::get<std::shared_ptr<Object>>(v); }
  // JavaScript's falsy: null, false, 0, NaN and "" (and undefined, which JSON lacks).
  bool falsy() const {
    if (isNull()) return true;
    if (isBool()) return !asBool();
    if (isNumber()) return asNumber() == 0 || std::isnan(asNumber());
    if (isString()) return asString().empty();
    return false;
  }
  // The member, or nullptr when this isn't an object or has no such key.
  const JsonValue* get(std::string_view key) const {
    if (!isObject()) return nullptr;
    for (const auto& [k, val] : asObject()) {
      if (k == key) return &val;
    }
    return nullptr;
  }
  // Sets a member: in its place if it's there, else last. This must be an object.
  void set(std::string key, JsonValue val) {
    for (auto& [k, old] : asObject()) {
      if (k == key) {
        old = std::move(val);
        return;
      }
    }
    asObject().emplace_back(std::move(key), std::move(val));
  }
  void push(JsonValue val) { asArray().push_back(std::move(val)); }
};

// As JSON.stringify(value) writes it: no spaces.
inline void writeJson(const JsonValue& value, std::string& out) {
  if (value.isNull()) {
    out += "null";
  } else if (value.isBool()) {
    out += value.asBool() ? "true" : "false";
  } else if (value.isNumber()) {
    out += jsNumber(value.asNumber());
  } else if (value.isString()) {
    out += jsonString(value.asString());
  } else if (value.isArray()) {
    out += '[';
    bool first = true;
    for (const JsonValue& item : value.asArray()) {
      if (!first) out += ',';
      first = false;
      writeJson(item, out);
    }
    out += ']';
  } else {
    out += '{';
    bool first = true;
    for (const auto& [k, item] : value.asObject()) {
      if (!first) out += ',';
      first = false;
      out += jsonString(k);
      out += ':';
      writeJson(item, out);
    }
    out += '}';
  }
}
inline std::string writeJson(const JsonValue& value) {
  std::string out;
  writeJson(value, out);
  return out;
}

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
    } else if (cp < 0x10000) {
      out += static_cast<char>(0xE0 | (cp >> 12));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (cp >> 18));
      out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    }
  }
  bool hex4(uint32_t* cp) {
    if (i_ + 4 > s_.size()) return false;
    *cp = 0;
    for (int k = 0; k < 4; ++k) {
      const char h = s_[i_++];
      *cp <<= 4;
      if (h >= '0' && h <= '9') *cp |= static_cast<uint32_t>(h - '0');
      else if (h >= 'a' && h <= 'f') *cp |= static_cast<uint32_t>(h - 'a' + 10);
      else if (h >= 'A' && h <= 'F') *cp |= static_cast<uint32_t>(h - 'A' + 10);
      else return false;
    }
    return true;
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
          uint32_t cp = 0;
          if (!hex4(&cp)) return std::nullopt;
          // A surrogate pair is one code point.
          if (cp >= 0xD800 && cp < 0xDC00 && s_.substr(i_, 2) == "\\u") {
            const size_t at = i_;
            i_ += 2;
            uint32_t lo = 0;
            if (hex4(&lo) && lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            else i_ = at;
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
      return JsonValue(std::move(*s));
    }
    if (c == '{') {
      ++i_;
      JsonValue obj = JsonValue::object();
      if (eat('}')) return obj;
      do {
        skip();
        auto key = string();
        if (!key || !eat(':')) return std::nullopt;
        auto v = value(depth + 1);
        if (!v) return std::nullopt;
        obj.set(std::move(*key), std::move(*v));  // a repeated key keeps its place and takes the last value, as in JS
      } while (eat(','));
      if (!eat('}')) return std::nullopt;
      return obj;
    }
    if (c == '[') {
      ++i_;
      JsonValue arr = JsonValue::array();
      if (eat(']')) return arr;
      do {
        auto v = value(depth + 1);
        if (!v) return std::nullopt;
        arr.push(std::move(*v));
      } while (eat(','));
      if (!eat(']')) return std::nullopt;
      return arr;
    }
    if (word("true")) return JsonValue(true);
    if (word("false")) return JsonValue(false);
    if (word("null")) return JsonValue(nullptr);
    const size_t start = i_;
    while (i_ < s_.size() && (s_[i_] == '-' || s_[i_] == '+' || s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E' ||
                              (s_[i_] >= '0' && s_[i_] <= '9'))) {
      ++i_;
    }
    if (start == i_) return std::nullopt;
    double d = 0;
    const auto r = std::from_chars(s_.data() + start, s_.data() + i_, d);
    if (r.ec != std::errc() || r.ptr != s_.data() + i_) return std::nullopt;
    return JsonValue(d);
  }

  std::string_view s_;
  size_t i_ = 0;
};

}  // namespace detail

inline std::optional<JsonValue> parseJson(std::string_view text) { return detail::JsonReader(text).document(); }

}  // namespace bxbe
