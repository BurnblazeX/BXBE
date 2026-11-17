#pragma once

// --- What the game's pieces share: picking tiles off the picture, and reading numbers ---
#include <charconv>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <utility>

#include "engine/world/path.h"

namespace bxbe {

// A whole command argument as a number: "12" yes, "12x" or "" no.
inline bool parseInt(std::string_view s, int* v) {
  const auto r = std::from_chars(s.data(), s.data() + s.size(), *v);
  return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}
inline bool parseNumber(std::string_view s, double* v) {
  const auto r = std::from_chars(s.data(), s.data() + s.size(), *v);
  return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

// The tile under a point of the picture, as the camera (or the editor's fly
// cam) sees it, passing through what an interior has lifted.
struct TilePicker {
  std::function<std::optional<Cell>(double sx, double sy)> at;  // 0..1 from the picture's top left
  std::function<std::pair<uint32_t, uint32_t>()> size;           // the picture's pixels
  std::function<std::optional<GridSpot>(double sx, double sy)> spot;  // the Grid cell there (explore's walking)

  // The tile at a pixel's centre; none while the picture has no size.
  std::optional<Cell> atPixel(double px, double py) const {
    const auto [w, h] = size();
    if (!w || !h) return std::nullopt;
    return at((px + 0.5) / w, (py + 0.5) / h);
  }
};

}  // namespace bxbe
