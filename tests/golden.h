#pragma once

// --- Golden data: what WebBXB's own code gives (tools/golden/make_golden.mjs) ---
#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "engine/json.h"

namespace golden {

inline std::filesystem::path dir() { return std::filesystem::path(BXBE_SOURCE_DIR) / "tests" / "golden"; }
// WebBXB's zones as it saved them (make_golden copies them): the shipped
// levels/ are BXBE's own and get edited.
inline std::filesystem::path levels() { return dir() / "levels"; }

inline std::vector<uint8_t> bytes(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  REQUIRE_MESSAGE(in, "missing " << file.string() << ": run tools/golden/make_golden.mjs");
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

inline bxbe::JsonValue json(const std::string& name) {
  const auto b = bytes(dir() / name);
  auto v = bxbe::parseJson(std::string_view(reinterpret_cast<const char*>(b.data()), b.size()));
  REQUIRE_MESSAGE(v, name << " isn't JSON");
  return *v;
}

inline bool exists(const std::string& name) { return std::filesystem::exists(dir() / name); }

}  // namespace golden
