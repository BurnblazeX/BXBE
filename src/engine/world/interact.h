#pragma once

// --- Using things: the placed model in reach that can be used, and using it ---
//
// A model can be used when interact.json gives it a use (model.h ModelUse):
// using it makes its zone row the model it becomes (decor_torch to
// decor_torch_lit), so it saves with the zone, and the models are placed
// again. In reach is its nearest cube within kInteractReach of the user's
// chest; the nearest of those is the one used (F, or the phone's button).
// It's outlined (render/terrain.h ObjectOutline), not labelled.
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "engine/vec.h"
#include "engine/world/character.h"
#include "engine/world/grid.h"
#include "engine/world/model.h"

namespace bxbe {

class World;

inline constexpr double kInteractReach = 1.5;  // metres: a tile
inline constexpr double kChestHeight = 0.9;    // over the feet

struct InteractTarget {
  size_t row = 0;  // its zone row (World::models)
  Cell block{};    // the block it stands on or hangs from
  std::string name, becomes, prompt;
  std::vector<std::array<Vec3, 2>> boxes;  // its cubes, low and high corners (metres): its outline
  double distance = 0;  // from the chest to its nearest cube (metres)
};

// The usable model nearest the chest (metres), if one is in reach.
std::optional<InteractTarget> usableNear(const ModelPlacements& placements, const ModelLibrary& library, const Vec3& chest,
                                         double reach = kInteractReach);
// The usable model on a block (its zone row's), if there's one; its distance only with a chest.
std::optional<InteractTarget> usableOn(const ModelPlacements& placements, const ModelLibrary& library, const Cell& block,
                                       const Vec3* chest = nullptr);
// Where to stand to use it: the spot whose chest is nearest it, in reach, free and one the
// character can get to (character.h reach); the nearest to the character of those alike.
std::optional<GridSpot> spotToUse(const World& world, const ModelPlacements& placements, const ModelLibrary& library,
                                  const Cell& block, const Character& c);
// Makes its row the model it becomes; false when the row isn't that model
// any more. Place the models again after.
bool useModel(World& world, const InteractTarget& target);

}  // namespace bxbe
