#include "game/interior_lift.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>

namespace bxbe {

InteriorLift::InteriorLift()
    : mask_(static_cast<size_t>(kInteriorDims[0]) * kInteriorDims[1] * kInteriorDims[2] +
            static_cast<size_t>(kInteriorDims[0]) * kInteriorDims[2]) {}

bool InteriorLift::liftedAt(int x, int y, int z) const {
  const int i = maskIndex(maskAt_, x, y, z);
  const auto it = i >= 0 ? lifting_.find(i) : lifting_.end();
  return it != lifting_.end() && it->second > 0.5;
}

std::string InteriorLift::describe() const {
  if (!interior_) return at_ ? "interior: in the open" : "interior: none (interiors off, or no player)";
  return std::format(
      "interior: from cell {} {} {}, Grid column {} {}: roof at y {} ({} cells), {} wall cells, {} inside columns, {} lifting; "
      "{} in {:.2f} ms",
      at_->x, at_->y, at_->z, spot_[0], spot_[1], interior_->roofY, interior_->roof.size(), interior_->walls.size(),
      interior_->inside.size(), lifting_.size(), moved_ ? "moved" : "found", buildMs_);
}

InteriorFrame InteriorLift::update(const World& world, const std::optional<Cell>& cell, const std::array<int, 2>& spot,
                                   double heading, double dark, double dt) {
  // The mask's bytes are relative to its origin: written again whenever it or the room moves.
  bool rewrite = false;
  const bool sameWorld = world.blocks().revision() == worldRevision_;
  // A step to another Grid column of the tile that would find this same room: nothing to find again.
  if (cell && cell == at_ && sameWorld && spot != spot_ && interior_ &&
      std::find(interior_->same.begin(), interior_->same.end(), spot) != interior_->same.end()) {
    spot_ = spot;
  }
  // A step into another tile of the same room: what was found, its mask where it was; nothing else changes.
  if (cell && cell != at_ && sameWorld && interior_) {
    const auto t0 = std::chrono::steady_clock::now();
    if (std::optional<Interior> moved = movedInterior(world, *interior_, *cell, spot)) {
      interior_ = std::move(moved);
      at_ = cell;
      spot_ = spot;
      moved_ = true;
      buildMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
  }
  if (cell != at_ || (cell && spot != spot_) || !sameWorld) {
    rewrite = true;
    at_ = cell;
    spot_ = spot;
    worldRevision_ = world.blocks().revision();
    const auto t0 = std::chrono::steady_clock::now();
    moved_ = false;
    interior_ = cell ? buildInterior(world, *cell, spot) : std::nullopt;
    buildMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (cell && maskOrigin(*cell) != maskAt_) {
      const Cell next = maskOrigin(*cell);
      lifting_ = rekeyCells(lifting_, maskAt_, next);
      maskAt_ = next;
      ++liftRevision_;
    }
    std::vector<std::array<int, 3>> cells;
    if (interior_) {
      const auto [W, H, D] = kInteriorDims;
      const auto add = [&](int i) { cells.push_back({maskAt_.x + i % W, maskAt_.y + (i / W) % H, maskAt_.z + i / (W * H)}); };
      for (int i : interior_->roof) add(i);
      for (const auto& wall : interior_->walls) add(wall.i);
      std::sort(cells.begin(), cells.end());
      insideCols_ = interior_->inside;
    }
    interiorCells_ = std::move(cells);
  }
  underRoof_ = interior_ ? underRoof_ + dt : 0;
  const bool lifted = interior_ && underRoof_ >= kRoofDelay;
  // The targets again only when the room, the side the camera faces or the lift changes;
  // the cells eased only until they've settled.
  const double aheadX = -std::sin(heading), aheadZ = -std::cos(heading);
  int facing = 0;
  for (int bit = 0; bit < 4; ++bit) {
    if (-(kSideDirs[bit][0] * aheadX + kSideDirs[bit][1] * aheadZ) > kFacingCos) facing |= 1 << bit;
  }
  if (rewrite || facing != targetsFacing_ || lifted != targetsLifted_) {
    targets_ = lifted ? interiorTargets(&*interior_, aheadX, aheadZ) : std::unordered_map<int, double>{};
    targetsFacing_ = facing;
    targetsLifted_ = lifted;
    settled_ = false;
  }
  bool changed = rewrite;
  if (!settled_) {
    if (easeCells(lifting_, targets_, dt)) {
      changed = true;
    } else {
      settled_ = true;
    }
  }
  // The faces lifted blocks hide: this room's cells, and the last room's
  // too until every cell has grown back (else they'd go before the blocks
  // are whole, and the room shows through). Again when the room changes
  // or the last cell has grown back.
  if (rewrite || lifting_.empty() != liftingWasEmpty_) {
    liftingWasEmpty_ = lifting_.empty();
    std::vector<std::array<int, 3>> want = interiorCells_;
    if (!lifting_.empty()) {
      want.insert(want.end(), liftable_.begin(), liftable_.end());
      std::sort(want.begin(), want.end());
      want.erase(std::unique(want.begin(), want.end()), want.end());
    }
    if (want != liftable_) liftable_ = std::move(want), ++liftableRevision_;
  }
  const double wantDark = lifted ? 1.0 : 0.0;
  if (outside_ != wantDark) {
    outside_ = wantDark > outside_ ? std::min(1.0, outside_ + dt / kCellEase) : std::max(0.0, outside_ - dt / kCellEase);
    changed = true;
  }
  if (changed) {
    std::fill(mask_.begin(), mask_.end(), 0);
    for (const auto& [i, v] : lifting_) mask_[i] = static_cast<uint8_t>(std::lround(std::clamp(v, 0.0, 1.0) * 255));
    const size_t cols = static_cast<size_t>(kInteriorDims[0]) * kInteriorDims[1] * kInteriorDims[2];
    for (const auto& [x, z] : insideCols_) {
      const int i = x - maskAt_.x, k = z - maskAt_.z;
      if (i >= 0 && k >= 0 && i < kInteriorDims[0] && k < kInteriorDims[2]) mask_[cols + i + kInteriorDims[0] * k] = 255;
    }
    ++liftRevision_;
  }
  InteriorFrame f;
  f.origin = {maskAt_.x, maskAt_.y, maskAt_.z};
  f.dark = dark * outside_;
  f.mask = &mask_;
  f.maskRevision = liftRevision_;
  f.liftable = &liftable_;
  f.liftableRevision = liftableRevision_;
  f.active = interior_.has_value() || outside_ > 0;
  if (interior_) f.floorY = at_->y, f.roofY = interior_->roofY;
  f.dt = dt;
  return f;
}

}  // namespace bxbe
