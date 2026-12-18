#include "engine/render/textures.h"

#include <stb_image.h>
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <map>

namespace bxbe {
namespace {

size_t layerBytes() { return static_cast<size_t>(kTextureTexels) * kTextureTexels * 4; }

// A layer of one texel repeated.
void appendLayer(std::vector<uint8_t>& to, const uint8_t (&texel)[4]) {
  for (size_t i = 0; i < layerBytes(); i += 4) to.insert(to.end(), texel, texel + 4);
}

std::string utf8(const std::filesystem::path& p) {
  const std::u8string s = p.u8string();
  return std::string(s.begin(), s.end());
}

}  // namespace

bool readPng(const std::filesystem::path& file, std::vector<uint8_t>* rgba, int* width, int* height) {
  std::ifstream in(file, std::ios::binary);
  if (!in) return false;
  const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  return decodePng(bytes.data(), bytes.size(), rgba, width, height);
}

bool decodePng(const uint8_t* bytes, size_t size, std::vector<uint8_t>* rgba, int* width, int* height) {
  if (!size) return false;
  int w = 0, h = 0, channels = 0;
  stbi_uc* pixels = stbi_load_from_memory(bytes, static_cast<int>(size), &w, &h, &channels, 4);
  if (!pixels) return false;
  rgba->assign(pixels, pixels + static_cast<size_t>(w) * h * 4);
  stbi_image_free(pixels);
  *width = w;
  *height = h;
  return true;
}

bool writePng(const std::filesystem::path& file, const uint8_t* rgba, int width, int height) {
  std::vector<uint8_t> bytes;
  const auto put = [](void* to, void* data, int size) {
    auto* v = static_cast<std::vector<uint8_t>*>(to);
    v->insert(v->end(), static_cast<uint8_t*>(data), static_cast<uint8_t*>(data) + size);
  };
  if (!stbi_write_png_to_func(put, &bytes, width, height, 4, rgba, width * 4)) return false;
  std::ofstream out(file, std::ios::binary);
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  return static_cast<bool>(out);
}

Look classifyAlpha(const uint8_t* rgba, size_t texels) {
  bool clear = false;
  for (size_t i = 0; i < texels; ++i) {
    const uint8_t a = rgba[i * 4 + 3];
    if (a >= kSolidAlpha) continue;
    if (a >= 16) return Look::Translucent;
    clear = true;
  }
  return clear ? Look::Cutout : Look::Opaque;
}

const MaterialArt& TerrainArt::of(MaterialId id) const {
  static const MaterialArt white;
  return id < materials.size() ? materials[id] : white;
}

bool TerrainArt::hasSolidTexels(uint16_t layer) const {
  const size_t n = static_cast<size_t>(kTextureTexels) * kTextureTexels, at = layer * n * 4;
  if (at + n * 4 > rgba.size()) return false;
  for (size_t i = 0; i < n; ++i) {
    if (rgba[at + i * 4 + 3] >= kSolidAlpha) return true;
  }
  return false;
}

uint16_t TerrainArt::layerFor(MaterialId id, int d) const {
  const MaterialArt& m = of(id);
  return d == 2 ? m.top : d == 3 ? m.bottom : m.side;
}

TerrainArt loadTerrainArt(const std::filesystem::path& dir) {
  TerrainArt art;
  art.rgba.assign(layerBytes(), 255);  // layer 0: white
  appendLayer(art.normals, kFlatNormal);
  appendLayer(art.specular, kRoughSpecular);
  const auto finish = [&] {  // the shaded art: rgba where no _a came over it
    if (art.shaded.size() < art.rgba.size()) art.shaded.insert(art.shaded.end(), art.rgba.begin() + art.shaded.size(), art.rgba.end());
  };
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    finish();
    return art;
  }
  // By material, its files by face: "" the sides, "_top", "_bottom"; and each
  // face's companions by map ('n', 's', 'a'). Sorted, so the layers come out
  // the same every time.
  std::map<std::string, std::map<std::string, std::filesystem::path>> found;
  std::map<std::string, std::map<std::string, std::map<char, std::filesystem::path>>> maps;
  for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
    if (!e.is_regular_file() || e.path().extension() != ".png") continue;
    std::string stem = utf8(e.path().stem());
    char map = 0;
    for (const char* suffix : {"_n", "_s", "_a"}) {
      if (stem.size() > 2 && stem.ends_with(suffix)) {
        map = suffix[1];
        stem.resize(stem.size() - 2);
      }
    }
    std::string face;
    for (const char* suffix : {"_top", "_bottom"}) {
      if (stem.size() > std::strlen(suffix) && stem.ends_with(suffix)) {
        face = suffix;
        stem.resize(stem.size() - face.size());
      }
    }
    // Other suffixes (slope planes, _e) aren't read yet.
    if (stem.find('_') != std::string::npos) continue;
    if (map) {
      maps[stem][face][map] = e.path();
    } else {
      found[stem][face] = e.path();
    }
  }
  // A file's texels, or empty (with the problem noted) when it can't be used.
  auto texels = [&](const std::filesystem::path& file) -> std::vector<uint8_t> {
    std::vector<uint8_t> px;
    int w = 0, h = 0;
    if (!readPng(file, &px, &w, &h)) {
      art.problems.push_back(std::format("{}: not a PNG it can read", utf8(file.filename())));
      return {};
    }
    if (w != kTextureTexels || h != kTextureTexels) {
      art.problems.push_back(std::format("{}: {} x {}, not {} x {}", utf8(file.filename()), w, h, kTextureTexels,
                                         kTextureTexels));
      return {};
    }
    return px;
  };
  // Layer 0: the missing texture, kept opaque (its look isn't any material's).
  if (const auto missing = found.find(kMissingTexture); missing != found.end()) {
    if (const auto face = missing->second.find(""); face != missing->second.end()) {
      std::vector<uint8_t> px = texels(face->second);
      if (!px.empty()) {
        for (size_t i = 3; i < px.size(); i += 4) px[i] = 255;
        std::copy(px.begin(), px.end(), art.rgba.begin());
        art.missingArt = true;
      }
    }
    found.erase(missing);
  }
  // A face's layer, or 0 (the missing texture) when its file can't be used;
  // its companions into the same layer of theirs.
  auto layerOf = [&](const std::string& name, const std::string& face, const std::filesystem::path& file,
                     Look* look) -> uint16_t {
    const std::vector<uint8_t> px = texels(file);
    if (px.empty()) return 0;
    *look = std::max(*look, classifyAlpha(px.data(), px.size() / 4));
    const size_t at = art.rgba.size();
    art.rgba.insert(art.rgba.end(), px.begin(), px.end());
    appendLayer(art.normals, kFlatNormal);
    appendLayer(art.specular, kRoughSpecular);
    const auto own = maps.find(name);
    const std::map<char, std::filesystem::path>* files = nullptr;
    if (own != maps.end()) {
      if (const auto f = own->second.find(face); f != own->second.end()) files = &f->second;
    }
    std::vector<uint8_t> shaded;
    if (files) {
      for (const auto& [map, path] : *files) {
        std::vector<uint8_t> m = texels(path);
        if (m.empty()) continue;
        ++art.pbrFiles;
        if (map == 'n') std::copy(m.begin(), m.end(), art.normals.begin() + at);
        if (map == 's') std::copy(m.begin(), m.end(), art.specular.begin() + at);
        if (map == 'a') shaded = std::move(m);
      }
    }
    // The shaded art: _a's texels (a metal's too: its F0 or its tint), with the main art's alpha.
    finish();
    if (!shaded.empty()) {
      for (size_t i = 0; i < px.size(); i += 4) shaded[i + 3] = px[i + 3];
      std::copy(shaded.begin(), shaded.end(), art.shaded.begin() + at);
    }
    return static_cast<uint16_t>(art.layers++);
  };
  for (const auto& [name, faces] : found) {
    MaterialArt m;
    Look look = Look::Opaque;
    const auto side = faces.find("");
    if (side == faces.end()) art.problems.push_back(std::format("{}_top/_bottom without {}.png", name, name));
    m.side = m.top = m.bottom = side != faces.end() ? layerOf(name, "", side->second, &look) : 0;
    for (const auto& [face, file] : faces) {
      if (face.empty()) continue;
      (face == "_top" ? m.top : m.bottom) = layerOf(name, face, file, &look);
    }
    m.look = look;
    const MaterialId id = materialId(name);
    if (art.materials.size() <= id) art.materials.resize(id + 1);
    art.materials[id] = m;
  }
  for (const auto& [name, faces] : maps) {
    if (name == kMissingTexture) continue;
    for (const auto& [face, files] : faces) {
      const auto f = found.find(name);
      if (f == found.end() || !f->second.contains(face)) {
        art.problems.push_back(std::format("{}{}'s maps without {}{}.png", name, face, name, face));
      }
    }
  }
  finish();
  return art;
}

void applyLooks(const TerrainArt& art) {
  clearMaterialLooks();
  static const std::array<double, 256> linear = [] {
    std::array<double, 256> l{};
    for (size_t i = 0; i < 256; ++i) {
      const double c = static_cast<double>(i) / 255.0;
      l[i] = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    }
    return l;
  }();
  const size_t texels = static_cast<size_t>(kTextureTexels) * kTextureTexels;
  // A layer's (or several's) solid texels' mean, linear RGB8 (red the low byte); nullopt with none.
  const auto mean = [&](std::initializer_list<uint16_t> layers) -> std::optional<uint32_t> {
    double sum[3] = {};
    size_t n = 0;
    for (const uint16_t layer : layers) {
      const size_t at = layer * texels * 4;
      if (at + texels * 4 > art.rgba.size()) continue;
      for (size_t i = 0; i < texels; ++i) {
        const uint8_t* t = &art.rgba[at + 4 * i];
        if (t[3] < kSolidAlpha) continue;
        for (int c = 0; c < 3; ++c) sum[c] += linear[t[c]];
        ++n;
      }
    }
    if (!n) return std::nullopt;
    uint32_t out = 0;
    for (int c = 0; c < 3; ++c) out |= static_cast<uint32_t>(std::lround(std::clamp(sum[c] / n, 0.0, 1.0) * 255)) << (8 * c);
    return out;
  };
  for (size_t id = 0; id < art.materials.size(); ++id) {
    const MaterialArt& m = art.materials[id];
    const Look l = m.look;
    if (l != Look::Opaque) setMaterialSeeThrough(static_cast<MaterialId>(id), true, l == Look::Translucent);
    if (!m.side) continue;  // no art: the default grey
    const std::optional<uint32_t> side = mean({m.side}), top = mean({m.top});
    if (side || top) setMaterialColours(static_cast<MaterialId>(id), top.value_or(*side), side.value_or(*top));
  }
}

std::string folderStamp(const std::filesystem::path& dir) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return {};
  std::vector<std::string> lines;
  for (auto it = std::filesystem::recursive_directory_iterator(dir, ec); !ec && it != std::filesystem::end(it);
       it.increment(ec)) {
    if (!it->is_regular_file(ec)) continue;
    const auto size = it->file_size(ec);
    const auto time = it->last_write_time(ec).time_since_epoch().count();
    lines.push_back(std::format("{}|{}|{}", utf8(it->path()), size, time));
  }
  std::sort(lines.begin(), lines.end());
  std::string out;
  for (const std::string& l : lines) out += l + "\n";
  return out;
}

}  // namespace bxbe
