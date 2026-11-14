#pragma once

// --- Exits: where a zone leads to another (WebBXB core/exits.js) ---
//
// An exit is a box of the cells the party stands on - x0, y0, z0, x1, y1, z1,
// inclusive, the ground blocks' own cells - and where it goes: a zone name
// and a spawn name in it. They ride in the zone's header beside the spawns.
//
// Standing on an exit offers the way on; nothing is forced. Arriving ON an
// exit - a spawn placed in one, or the far side's door - doesn't offer it
// back at once: the tracker arms only once the party has stood off every exit.
#include <array>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine/json.h"

namespace bxbe {

struct Exit {
  std::array<int, 6> cells{};  // x0, y0, z0, x1, y1, z1
  std::string target;
  std::string spawn = "start";
  bool operator==(const Exit&) const = default;
};

// The box two corner cells span, either order.
std::array<int, 6> exitBox(std::array<int, 3> a, std::array<int, 3> b);
bool inExit(const Exit& e, int x, int y, int z);
// The exit at a cell, or nullptr: the first, where boxes overlap.
const Exit* exitAt(std::span<const Exit> exits, int x, int y, int z);
// The exits that don't touch box b (x0, y0, z0, x1, y1, z1): how the editor removes one.
std::vector<Exit> exitsWithout(std::span<const Exit> exits, const std::array<int, 6>& b);

// An exit read from a file, checked: nullopt when it can't work (no target,
// a broken box). A missing spawn is "start".
std::optional<Exit> validExit(const JsonValue& e);
// As the file holds it: { cells, target, spawn }.
JsonValue exitJson(const Exit& e);

// Which exit to offer, frame by frame.
class ExitTracker {
 public:
  // The exit the party stands on once armed, else nullptr.
  const Exit* update(std::span<const Exit> exits, int x, int y, int z);
  // On arrival.
  void disarm() { armed_ = false; }
  bool armed() const { return armed_; }

 private:
  bool armed_ = true;
};

}  // namespace bxbe
