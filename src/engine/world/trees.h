#pragma once

// --- Generated trees (WebBXB core/treegen.js; Research/Procedural_Trees.md, Research/Oak_Growth.md) ---
//
// Branch nodes on the BoxGrid (half-metre cells), each hanging from a face
// neighbour, grown by a species' kit. The oak's: a bare trunk to the fork;
// two to four scaffold limbs leaving it round the compass, each in straight
// out runs and up runs in turn - steep at the trunk, flattening outward, as
// an oak's limbs do; off their joints shorter branches, and off theirs
// shorter again (orders), each turned toward the most room left in the crown,
// so the tips spread over the dome. No branch touches another's cells. A tip
// ends in a cluster of buds - short twigs, where the leaves clump. Everything
// stays inside the crown envelope (a dome, flatter underneath, with a skirt
// that hangs over the low limbs). Age sizes the tree: full at the species'
// fullAge, a little more past it.
//
// Thickness from the tips down, the pipe rule (Leonardo's): r =
// clamp(sqrt(r_child^2 + sum r_side^2) + taper, r, maxRadius), in texels at
// 12 a block (WebBXB's; treeModel scales to the art's 24); a tip is
// twigRadius.
//
// Leaves: a hydration automaton on the cells round the twigs (an idea from
// the Dynamic Trees mod, MIT, after DynamicTreesTeam; our rules and code -
// THIRD_PARTY.md). Twig cells hold 5; an air cell takes the first rule (H, C,
// R) where at least C of its six neighbours hold H, until it settles. Then cut
// to the crown envelope, its edge ragged by chance; the crown's outer part
// filled near the branches, and its upper half's outer band (the canopy)
// everywhere - a closed top; and every cell not joined through leaves to the
// wood dropped - no leaf floats.
//
// Then as boxes: each branch cell a cube of its width, joined to its parent by
// a box of its own width, straight runs of one width merged; on an old tree a
// wider block at the trunk's foot; the leaf cells merged into as few boxes as
// cover them, and the crown's shell (the cells drawn) listed with the faces
// that show.
//
// Pure and seeded, in exact arithmetic (sim/rng.h: + - * / floor sqrt only):
// the same species, seed and age give the same tree on every machine, and
// the same as WebBXB's but for the leaf rules (tests/golden trees.json).
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace bxbe {

inline constexpr int kTreeCell = 4;  // texels a BoxGrid cell at WebBXB's 12 a block: treeBoxes' units

struct TreeSpecies {
  std::string name;
  int fullAge = 160;  // the age at full size (WebBXB's "pulses")
  std::array<double, 2> height{18, 24}, fork{4, 7};
  std::array<int, 2> scaffolds{2, 4};
  std::array<double, 2> crown{0.5, 0.62};  // the dome's radius, a share of the height
  double sag = 0.35;     // how far below the fork the crown's underside hangs at its lowest
  int clearance = 4;     // cells over the ground no leaf or branch comes below (the trunk aside)
  int clearanceAge = 100;  // younger: no clearance, no skirt, no low limbs
  int skirtRoom = 2;     // cells over the clearance a full-size tree's fork stands at least
  std::array<int, 2> lowLimbs{1, 2};
  std::array<double, 2> lowRise{0.05, -0.55};
  int lowOrder = 0;
  double lowReach = 1.5;
  // A limb's share of steps up, at the trunk and out at 0.75 of the crown's radius.
  std::array<double, 2> limbRise{0.7, 0.12}, leaderRise{0.85, 0.35}, branchRise{0.4, 0.05};
  std::array<int, 2> run{2, 3};  // cells an out run takes
  int orders = 3;                // orders of branch off the scaffolds
  std::array<double, 3> side{0.75, 0.6, 0.4};  // the chance of a branch off a joint, by order
  double childScale = 0.65;  // a branch's length: its parent's steps left, times this
  double shell = 0.85;       // branches end where the envelope's measure passes this
  double buds = 0.8;         // the chance of each of a tip's four bud twigs
  std::optional<double> hollow = 0.6;   // the crown filled out from this envelope measure to its shell
  std::optional<double> canopy = 0.74;  // ... and its upper part from this one, branch or none
  double canopyDown = 0.8;  // ... the upper part reaching this share of the way down below the middle
  double taper = 0.12, twigRadius = 0.5, maxRadius = 3.5;
  int flareAge = 200, flareHeight = 7;  // from this age a block at the trunk's foot, a texel a side wider
  // The leaf automaton's rules, (H, C, R) each, the first that holds wins.
  std::vector<std::array<int, 3>> leafRules;
  // The leaves' colours, dark to light, sRGB (the noise's four levels map onto them).
  std::vector<std::array<uint8_t, 3>> ramp;
  std::string bark;  // the bark's texture, under textures/terrain
};

// The species, in the order the leaves' ramp table holds them.
std::span<const TreeSpecies> treeSpecies();
const TreeSpecies* findTreeSpecies(std::string_view name);

// The crown envelope: a dome about height cy, radius R across, reaching `up`
// above and `down` below its middle; with sag its underside hangs lower away
// from the middle. measure() <= 1 inside (below cy the vertical term times k).
struct TreeEnvelope {
  double R = 0, cy = 0, up = 0, down = 0, extra = 0, bottom = 0;
  double measure(double x, double y, double z, double k = 1) const;
};
TreeEnvelope treeEnvelope(double R, double cy, double up, double down, double sag = 0);

using TreeCell = std::array<int, 3>;
struct TreeNode {
  TreeCell at{};
  double r = 0;    // texels at 12 a block
  int parent = -1;  // its index, -1 for the root
};
struct GrownTree {
  std::vector<TreeNode> nodes;                 // parents before children
  std::vector<std::pair<TreeCell, int>> leaves;  // cell, hydration
  int fork = 0, clearance = 0, flare = 0;
  TreeEnvelope envelope;
};
// Whether a cell (from the root cell, (0, 0, 0) the first over the ground) is
// taken where the tree stands. The tree grows round it: the trunk stops under
// it, a limb or bud never steps into it, no leaf is in it.
using TreeBlocked = std::function<bool(int, int, int)>;
GrownTree growTree(const TreeSpecies& species, int64_t seed, int age, const TreeBlocked& blocked = {});

// A box [x0, y0, z0, x1, y1, z1] in texels at 12 a block from the root cell's
// floor centre (the model's origin).
using TreeBox = std::array<int, 6>;
struct ShownLeaf {
  TreeCell at{};
  double height = 0;  // in the crown, 0 at its lowest leaf cell, 1 at its highest
  int faces = 0;      // a bit each, +x -x +y -y +z -z
};
struct TreeBoxes {
  std::vector<TreeBox> wood, leaves;
  std::vector<ShownLeaf> shown;  // the crown's shell: the cells drawn
  std::vector<TreeCell> all;     // every leaf cell clear of the wood: what shades
};
inline constexpr int kLeafShell = 3;  // cells deep the drawn shell goes
TreeBoxes treeBoxes(const GrownTree& tree);
// The leaf cells drawn of a clump of leaf cells (treeBoxes' shell, faces
// and heights): inWood says which cells hide a face (the wood, a block's solid).
std::vector<ShownLeaf> leafShell(const std::vector<TreeCell>& cells, const std::function<bool(const TreeCell&)>& inWood);

// The drawn leaf faces merged: neighbouring faces on one plane, looking the
// same way, as one quad, up to maxSpan cells a side - a crown's faces were
// ~13k quads for two oaks, and their vertices alone cost the phone ~1.2 ms.
// The leaves' noise and light are in world space, so a merged quad looks the
// same; its light is read at its corners (coarser past a cell a side).
// Cells as lattice coordinates (a cube's centre on whole numbers); a quad's
// centre the same way, its half sizes in cells along the face's two
// tangents (shaders/windcommon.slang leafCorner's t1, t2), its height in the
// crown at its bottom edge and its top.
struct LeafQuad {
  int face = 0;
  std::array<double, 3> centre{};
  double half1 = 0.5, half2 = 0.5, hLo = 0, hHi = 0;
};
std::vector<LeafQuad> mergeLeafFaces(const std::vector<ShownLeaf>& cells, int maxSpan);

// The tree as a model (world/model.h): its wood as cubes at the art's 24 a
// block (treeBoxes' 12 doubled), all bark - the grain (the texture's v, down
// its image) along each box's longest axis, so it follows the branch; a box's
// ends take it as they come. Tiled every barkSize pixels. The trunk's root box
// first, and its bounds (what bodies collide with). Its leaves, the shown
// cells and all, in units. Drawn with the species' texture, tree_<species>.
struct Model;
Model treeModel(const TreeSpecies& species, const std::string& name, const GrownTree& tree, int barkSize);

// tree_<species>#<seed>@<age>
struct TreeName {
  std::string species;
  int64_t seed = 0;
  int age = 0;
};
std::optional<TreeName> parseTreeName(std::string_view name);
std::string treeName(std::string_view species, int64_t seed, int age);

}  // namespace bxbe
