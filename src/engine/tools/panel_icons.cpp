#include "engine/tools/panel_icons.h"

#include <algorithm>
#include <cmath>

#include "engine/devui.h"
#include "engine/log.h"
#include "engine/render/icons.h"
#include "engine/render/textures.h"
#include "engine/world/edit.h"
#include "engine/world/materials.h"
#include "engine/world/model.h"
#include "engine/world/smoke.h"
#include "engine/world/trees.h"

namespace bxbe {
namespace {

constexpr int kSheetColumns = 16;
constexpr int kLargestArt = 128;  // a bigger PNG is scaled down to this

// The user's PNG at its own size (no bigger than kLargestArt); empty if there's none.
IconImage userIcon(const std::filesystem::path& file) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(file, ec)) return {};
  IconImage image;
  if (!readPng(file, &image.rgba, &image.width, &image.height)) {
    log::warn("icons: {} can't be read", file.string());
    return {};
  }
  if (std::max(image.width, image.height) > kLargestArt) image = fitIcon(image, kLargestArt);
  return image;
}

// A material with no art of its own (leaves, smoke): its look drawn from what
// the game draws it with - the oak's leaf ramp in cells of noise, the placed
// smoke's colour thinning in and out. Empty for any other.
IconImage lookIcon(MaterialId id) {
  const bool leaves = isLeavesMaterial(id), smoke = isSmokeMaterial(id);
  if (!leaves && !smoke) return {};
  constexpr int kSize = 24, kCell = 3;
  IconImage image{kSize, kSize, std::vector<uint8_t>(static_cast<size_t>(kSize) * kSize * 4, 0)};
  const auto hash = [](int x, int y) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return (h ^ (h >> 16)) & 255u;
  };
  const auto& ramp = treeSpecies()[kBlockLeafSpecies].ramp;
  for (int y = 0; y < kSize; ++y) {
    for (int x = 0; x < kSize; ++x) {
      uint8_t* px = &image.rgba[(static_cast<size_t>(y) * kSize + x) * 4];
      const uint32_t n = hash(x / kCell, y / kCell);
      if (leaves && !ramp.empty()) {
        const auto& c = ramp[std::min<size_t>(ramp.size() - 1, n * ramp.size() / 256)];
        px[0] = c[0], px[1] = c[1], px[2] = c[2], px[3] = n < 24 ? 0 : 255;  // a few cut out, as the leaves' noise
      } else if (smoke) {
        const Vec3& c = kPlacedSmoke.colour;
        const auto srgb = [](double v) {
          return static_cast<uint8_t>(std::lround(255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055)));
        };
        px[0] = srgb(c.x), px[1] = srgb(c.y), px[2] = srgb(c.z);
        px[3] = static_cast<uint8_t>(110 + (n + hash(x / (2 * kCell) + 7, y / (2 * kCell))) / 4);
      }
    }
  }
  return image;
}

}  // namespace

void PanelIcons::checkFiles() {
  if (folderStamp(dir_) != stamp_) filesChanged_ = true;
}

std::string PanelIcons::tileName(Shape s, int state) {
  static constexpr const char* kSlopes[] = {"slope_low", "slope_med", "slope_full"};
  static constexpr const char* kSteps[] = {"steps_3", "steps_2", "steps_flipped"};
  if (s == Shape::Slope && state >= 0 && state < 3) return kSlopes[state];
  if (s == Shape::Steps && state >= 0 && state < 3) return kSteps[state];
  return std::string(shapeName(s));
}

const PanelIcons::Icon* PanelIcons::model(const std::string& name) const { return find(models_, name); }

void PanelIcons::update(DevUi& devui, const TerrainArt& art, uint64_t artGeneration, const ModelLibrary& models,
                        MaterialId shapeMaterial, int size) {
  if (!filesChanged_ && artGeneration == artGeneration_ && models.generation() == modelsGeneration_ &&
      shapeMaterial == shapeMaterial_ && size == size_ && devui.iconSheet()) {
    return;
  }
  filesChanged_ = false;
  stamp_ = folderStamp(dir_);
  artGeneration_ = artGeneration;
  modelsGeneration_ = models.generation();
  shapeMaterial_ = shapeMaterial;
  size_ = size;

  // Everything that goes on the sheet, then where.
  struct Entry {
    IconImage image;
    bool art = false;
    Icon* icon = nullptr;
  };
  std::vector<Entry> entries;
  materials_.clear();
  shapes_.clear();
  models_.clear();

  for (size_t i = 0; i < materialCount(); ++i) {
    const auto id = static_cast<MaterialId>(i);
    const std::string& name = materialName(id);
    if (name.empty()) continue;
    Entry e{userIcon(dir_ / "materials" / (name + ".png")), true, &materials_[id]};
    if (e.image.empty()) e.image = lookIcon(id);
    if (e.image.empty()) {  // its side art
      const int layer = art.of(id).side;
      if (layer >= art.layers) {
        materials_.erase(id);
        continue;
      }
      const size_t kBytes = static_cast<size_t>(kTextureTexels) * kTextureTexels * 4;
      const auto first = art.rgba.begin() + static_cast<std::ptrdiff_t>(layer * kBytes);
      e.image = {kTextureTexels, kTextureTexels, std::vector<uint8_t>(first, first + static_cast<std::ptrdiff_t>(kBytes))};
    }
    entries.push_back(std::move(e));
  }

  for (int s = 0; s < kShapeCount; ++s) {
    const Shape shape = static_cast<Shape>(s);
    for (int state = 0; state < stateCount(shape); ++state) {
      Entry e{userIcon(dir_ / "tiles" / (tileName(shape, state) + ".png")), true, &shapes_[s * 4 + state]};
      if (e.image.empty()) {
        // Turned so the camera sees a slope or steps climb away from it, a pane's face.
        Part part;
        // Leaves and smoke aren't drawn as blocks: the shapes shown in marble meanwhile.
        part.material = isLeavesMaterial(shapeMaterial) || isSmokeMaterial(shapeMaterial) ? materialId("marble") : shapeMaterial;
        part.shape = shape;
        part.state = static_cast<uint8_t>(state);
        part.facing = shape == Shape::Pane || shape == Shape::Segment ? Facing::S : Facing::W;
        e.image = renderPartIcon(part, art, size);
        e.art = false;
      }
      entries.push_back(std::move(e));
    }
  }

  for (const auto& [name, m] : models.all()) {
    if (modelBase(name) != name && models.find(modelBase(name))) continue;  // a state of another: shown as it
    Entry e{userIcon(dir_ / "objects" / (m.path + ".png")), true, &models_[name]};
    if (e.image.empty()) {
      e.image = renderModelIcon(m, size);
      e.art = false;
    }
    if (e.image.empty()) e.image = {1, 1, {0, 0, 0, 0}};  // no cubes: a clear square
    entries.push_back(std::move(e));
  }

  // A grid of cells as big as the biggest.
  int cell = 1;
  for (const Entry& e : entries) cell = std::max({cell, e.image.width, e.image.height});
  const int columns = kSheetColumns;
  const int rows = std::max<int>(1, static_cast<int>((entries.size() + columns - 1) / columns));
  const int width = columns * cell, height = rows * cell;
  std::vector<uint8_t> sheet(static_cast<size_t>(width) * height * 4, 0);
  for (size_t i = 0; i < entries.size(); ++i) {
    const Entry& e = entries[i];
    const int x0 = static_cast<int>(i % columns) * cell, y0 = static_cast<int>(i / columns) * cell;
    for (int y = 0; y < e.image.height; ++y) {
      const uint8_t* from = &e.image.rgba[static_cast<size_t>(y) * e.image.width * 4];
      std::copy(from, from + e.image.width * 4, &sheet[(static_cast<size_t>(y0 + y) * width + x0) * 4]);
    }
    *e.icon = {static_cast<float>(x0) / width, static_cast<float>(y0) / height,
               static_cast<float>(x0 + e.image.width) / width, static_cast<float>(y0 + e.image.height) / height,
               e.image.width, e.image.height, e.art};
  }
  devui.setIconSheet(std::move(sheet), width, height);
}

}  // namespace bxbe
