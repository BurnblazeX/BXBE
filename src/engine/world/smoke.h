#pragma once

// --- Cloud spells: a spell's volume of smoke (WebBXB core/smoke.js) ---
//
// A cloud is cubes on the BoxGrid (grid.h: three a block, half a metre each)
// round its emitter, the middle of the top face of the block it was cast on.
//
// Its SHAPE is a sphere of cubes, Red Blob Games' circle fill in 3D: a cube
// is in when its centre is within the radius, and the sphere looks round when
// its edge falls between cells. The emitter is a cube centre across but a
// cube corner up and down, so the measure is an ellipsoid: across the
// spell's radius rh (n + 0.5 cubes), up and down rh + 0.5.
//
// Its VOLUME is the sphere's cubes less what's meant to be underground:
// below the emitter's plane a cube counts only where the column down to it
// is open air (off a ledge).
//
// It SPREADS as CS2's smoke does: by how far the smoke must travel through
// air, not by straight-line distance. Cubes are taken least travel first
// until the cloud holds its volume, so it bends round corners, pours through
// doors and runs down corridors past its radius, and never crosses solid.
// Travel is any-angle (Theta*: a cube seen in a straight line through air
// from its parent's anchor is reached straight from it), in the ellipsoid's
// measure, so in the open the cloud is exactly the sphere. It rolls out by
// the same travel.
//
// Sizes follow Baldur's Gate 3. Only Fog Cloud grows when upcast.
//
// Smoke takes up space, and so does everything else:
//   - clouds are exclusive: one is cast round the others' cells;
//   - bodies displace a spell's cloud (placed smoke stays put, walked through):
//     the cells a character covers hold no smoke, and
//     what they push out goes to the rim, so the cloud keeps its volume.
//     The cast fills on past its volume into spare cells, in the same
//     travel order; the cloud is always the first `volume` of them that
//     nothing occupies (reshapeSmokeCloud). The travel stays the cast's.
// Placed models will block it as blocks do once they're placed (B3).
//
// Drawn (render/smoke.h): the cubes with a face open to air (or glass, a
// model, a body, other smoke); the rest are inside, and only shade.
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "engine/vec.h"
#include "engine/world/world.h"

namespace bxbe {

// A cloud spell: its name, its own level, radius in cubes (n + 0.5) at its
// own level and, for one that grows, at each level up to 9th; colour
// (linear) and density (extinction per metre through a full cube).
struct CloudSpell {
  std::string_view key, name;
  int level = 1;
  std::array<double, 9> radii{};  // from its own level; 0 past the last it grows to
  Vec3 colour;
  double density = 1;
};

inline constexpr int kMaxCastLevel = 9;
inline constexpr double kSmokeRadius = 8.5;  // Fog Cloud at 1st: 4.25 m (BG3 4.5 m)
inline constexpr std::array<CloudSpell, 5> kCloudSpells = {{
    {"fogCloud", "Fog Cloud", 1, {kSmokeRadius, 11.5, 15.5, 19.5, 20.5, 23.5, 24.5, 25.5, 26.5}, {0.82, 0.82, 0.84}, 1.6},
    {"darkness", "Darkness", 2, {6.5}, {0.04, 0.04, 0.05}, 6},
    {"stinkingCloud", "Stinking Cloud", 3, {kSmokeRadius}, {0.58, 0.66, 0.26}, 1.4},
    {"cloudkill", "Cloudkill", 5, {kSmokeRadius}, {0.62, 0.72, 0.42}, 1.8},
    {"incendiaryCloud", "Incendiary Cloud", 8, {kSmokeRadius}, {0.32, 0.28, 0.26}, 2.4},
}};
const CloudSpell* cloudSpell(std::string_view key);
// The smoke placed as blocks (materials.h kSmokeMaterial): Fog Cloud's look, never cast.
inline constexpr CloudSpell kPlacedSmoke{"smoke", "Smoke", 1, {}, {0.82, 0.82, 0.84}, 1.6};
// Its radius in cubes cast at `level` (its own if lower, 9th at most).
double smokeRadius(const CloudSpell& spell, int level);

// A cloud's box on the BoxGrid, cubes a side, and its min corner from the
// box over the emitter: the most a cloud can fill.
inline constexpr int kSmokeBox = 64;
inline constexpr int kSmokeBoxFrom = -32;
// Seconds for Fog Cloud at 1st to roll out to its edge (a bigger cloud takes
// longer by its radius), and for one cube to grow in or shrink out.
inline constexpr double kSmokeGrowSeconds = 1.5;
inline constexpr double kSmokeGrowIn = 0.3;
// Half-metre cubes of smoke along a ray that block the sun whole.
inline constexpr double kSmokeSunBoxes = 8;
// A cube's birth for one the cast made (it grows by the roll-out).
inline constexpr double kSmokeCastBorn = -1e4;
inline constexpr double kNever = std::numeric_limits<double>::infinity();

// A BoxGrid cell as one number, for the sets of occupied cells.
inline int64_t smokeKey(int bx, int by, int bz) {
  return (static_cast<int64_t>(bx + (1 << 20)) << 42) | (static_cast<int64_t>(bz + (1 << 20)) << 21) |
         static_cast<int64_t>(by + (1 << 20));
}
inline std::array<int, 3> smokeKeyCell(int64_t k) {
  return {static_cast<int>(k >> 42) - (1 << 20), static_cast<int>(k & ((1 << 21) - 1)) - (1 << 20),
          static_cast<int>((k >> 21) & ((1 << 21) - 1)) - (1 << 20)};
}
using SmokeCells = std::unordered_set<int64_t>;

// --- What bodies occupy ---
// The cells whose centres lie inside a box (metres): min xyz, max xyz.
void bodyCells(const std::array<double, 6>& box, SmokeCells& out);
// A sprite as a body: each row of its picture's reach from the upright axis
// through its middle, turned about that axis (a billboard turns to face the
// camera, so it holds a solid of revolution). rowH: metres a row; radii:
// each row's reach in metres, bottom row first (0: nothing opaque).
struct SpriteProfile {
  double rowH = 0;
  std::vector<double> radii;
};
// rgba: w x h pixels, top row first; its quad planeW x planeH metres.
SpriteProfile silhouetteRadii(const uint8_t* rgba, int w, int h, int stride, double planeW, double planeH,
                              int alphaMin = 128);
// The cells a profile holds standing with its feet at `feet`: in each layer,
// those a disc of that layer's widest reach touches.
void profileCells(const SpriteProfile& profile, const Vec3& feet, SmokeCells& out);

// --- A cloud ---
// The sphere's measure at cube offset (i, j, k) from the emitter; in at <= 1.
double sphereMeasure(int i, int j, int k, double rh, double rv);
std::vector<std::array<int, 3>> sphereCubes(double radius);

struct SmokeCube {
  Vec3 centre;              // world metres
  int bx = 0, by = 0, bz = 0;  // its BoxGrid cell
  double travel = 0;        // how far the smoke went to get here (gMax at most)
  bool air = false;         // a face open to air (or glass, other smoke, a body): always seen
  uint8_t against = 0;      // otherwise, the faces it presses on a block's solid with (bit f of kSmokeFaces)
  double enclosed = kNever; // the travel at which its last smoke neighbour rolls in (never, open to air)
  int m = 0;                // its index in the cloud's box
  double born = kSmokeCastBorn;  // on the smoke's clock
  double coveredUntil = 0;  // seen while a newcomer covers it, until then
};

struct SmokeCloud {
  Cell tile;
  const CloudSpell* spell = nullptr;
  int level = 1;
  double radius = 0;   // cubes
  Vec3 centre;         // the emitter, world metres
  std::array<int, 3> box{};  // the BoxGrid index of its box's min corner
  int volume = 0;      // cubes it holds
  int candidates = 0;  // cells it may hold: its volume and the spare past it
  double gMax = 0;     // the farthest travel of its cast shape
  double growSeconds = 0;
  std::vector<SmokeCube> cubes;
  struct Fading {
    SmokeCube cube;
    double died = 0;
  };
  std::vector<Fading> fading;  // cubes that left, shrinking out

  // How much of block (x, y, z) is smoke, 0..1: for a line of sight.
  double at(int x, int y, int z) const;
  // The cells it holds (smokeKey).
  const SmokeCells& cells() const { return set_; }
  // The second after the cast a cube that travelled `travel` appears.
  double appear(double travel) const { return travel / std::max(gMax, 1e-6) * growSeconds; }

  // The shape (what reshaping needs): cells in travel order and the walls.
  struct Order {
    int i, j, k;
    float travel;
  };
  std::vector<Order> order_;
  std::vector<int> idx_;            // order entry -> box index
  std::vector<int> ord_;            // box index -> order entry, -1
  std::vector<int8_t> wall_;        // 0 air, 1 a block's solid, 2 other smoke or a model, 3 glass
  std::vector<float> g_;            // travel to each cell
  std::vector<uint8_t> mark_, next_, cells_;
  std::vector<int> cubeAt_;         // box index -> its cube, -1
  std::vector<int> list_;           // the box indices it holds, in travel order
  int castEnd_ = 0;                 // its shape with nothing in it: the first this many
  std::unordered_set<int> covered_; // cubes kept drawn while covered
  SmokeCells set_;
  std::unordered_map<int64_t, int> blocks_;  // block key -> its cubes
};

// The spell cast on block `tile`, round the cells other clouds take and the
// cells bodies occupy. A cloud with no cubes had no air round it.
SmokeCloud createSmokeCloud(const World& world, const Cell& tile, const CloudSpell& spell, int level,
                            const std::vector<const SmokeCells*>& taken = {}, const SmokeCells* blocked = nullptr);

// A cloud of exactly these BoxGrid cells (smokeKeyCell), all inside one
// kSmokeBox box from the least: smoke placed as blocks, there in full from
// the start (no travel, no roll-out), giving way to bodies as a cast's does
// but with no spare to go to.
SmokeCloud placedSmokeCloud(const World& world, const std::vector<std::array<int, 3>>& cells, const CloudSpell& spell);

// Its cells again, round the bodies (blocked) and other clouds (taken): the
// first `volume` of its cells in travel order that none holds (settle), or
// while bodies move, only the cells they take given up and its cast shape's
// free cells filled. now: the smoke's clock for cubes that come (born now)
// and go (into fading); nullopt at the cast. Returns whether a cell changed.
bool reshapeSmokeCloud(SmokeCloud& cloud, const SmokeCells* blocked, const std::vector<const SmokeCells*>& taken,
                       std::optional<double> now, bool settle);
// Covered cubes past their time lose it; returns whether any did.
bool expireCovered(SmokeCloud& cloud, double now);
// Drops the cubes done shrinking out; returns whether any went.
bool pruneFading(SmokeCloud& cloud, double now);

// --- The clouds in the world (WebBXB render/features/smoke.js) ---
//
// Up to kSlots at once; a cast past that replaces the oldest. Clouds are
// exclusive: each is cast round the others, and smoke a body pushes out never
// goes into another cloud. Bodies move smoke at two speeds, so one walking
// through doesn't churn it: while the cells they hold change, a cloud only
// gives up the cells they take and fills back its own shape's (after
// kSmokeRelease, so the smoke closes behind a walker rather than flickering
// at its heels); once they've held still for kSmokeSettle, one settled
// reshape puts the volume right at the rim. Reshapes come at most every
// kSmokeReshape seconds.
inline constexpr double kSmokeReshape = 0.1, kSmokeRelease = 0.15, kSmokeSettle = 0.15;
// A cube stays seen this long after it's enclosed while its cloud rolls out.
inline constexpr double kSmokeEnclosedDelay = 0.25;

class SmokeClouds {
 public:
  // The first kCastSlots are the spells', the rest the smoke placed as
  // blocks (placeFrom), a slot a kSmokeBox box of it. shaders/smokecommon.slang kSmokeSlots.
  static constexpr int kSlots = 16;
  static constexpr int kCastSlots = 8;
  struct Slot {
    std::optional<SmokeCloud> cloud;
    double castAt = 0;
    bool compact = false;    // rolled out: its inside and pressed cubes no longer drawn
    uint64_t revision = 0;   // its cells changed
  };

  // The spell on block `tile` at `level`, round the other clouds and the
  // bodies' cells (update's last). Returns what was cast, or why not.
  std::string cast(const World& world, const Cell& tile, const CloudSpell& spell, int level, double now);
  // Clears the spells' clouds (the placed smoke stays).
  void clear();
  // The placed smoke made again when the world's blocks have changed and
  // their smoke with them. Returns how many cells there were past what the
  // placed slots hold (0: all of it).
  int placeFrom(const World& world);
  // The placed smoke's cells, and how many slots it takes.
  size_t placedCells() const { return placed_.size(); }
  int placedSlots() const;
  // Each frame: the cells bodies hold, and the smoke's clock.
  void update(const SmokeCells& bodies, double now);

  const std::array<Slot, kSlots>& slots() const { return slots_; }
  bool any() const;
  // Bumped whenever a cloud's cells or its drawn cubes change.
  uint64_t revision() const { return revision_; }
  // Whether one is still rolling out (its shadow growing).
  bool growing(double now) const;
  // How much of block (x, y, z) is smoke, 0..1: for a line of sight.
  double at(int x, int y, int z) const;

 private:
  std::vector<const SmokeCells*> othersThan(int skip) const;
  void reshapeEvery(double now, bool settle);
  SmokeCells heldNow(const SmokeCells& bodies, double now);

  std::array<Slot, kSlots> slots_;
  int next_ = 0;
  // What placeFrom last saw: the world, its loads and blocks' revision, and the cells.
  const World* placedWorld_ = nullptr;
  uint64_t placedLoads_ = UINT64_MAX, placedRevision_ = UINT64_MAX;
  std::vector<int64_t> placed_;
  int placedLeft_ = 0;
  uint64_t revision_ = 1;
  // The cells the bodies hold, and the last second each was held.
  std::unordered_map<int64_t, double> heldAt_;
  SmokeCells blocked_;
  double reshapedAt_ = -kNever, changedAt_ = -kNever;
  bool settled_ = true;
};

}  // namespace bxbe
