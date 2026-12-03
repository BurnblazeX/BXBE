#include "engine/render/sprites.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <map>

#include "engine/json.h"
#include "engine/render/textures.h"

namespace bxbe {
namespace {

struct Sheet {
  std::string name;
  std::vector<uint8_t> rgba;
  int w = 0, h = 0;
};

bool solid(const Sheet& s, int x, int y) { return s.rgba[(static_cast<size_t>(y) * s.w + x) * 4 + 3] >= 128; }

// How many frame columns hold anything.
int framesIn(const Sheet& s) {
  int last = -1;
  for (int c = 0; c * kSpriteFrame < s.w; ++c) {
    for (int y = 0; y < s.h && last < c; ++y) {
      for (int x = c * kSpriteFrame; x < std::min(s.w, (c + 1) * kSpriteFrame); ++x) {
        if (solid(s, x, y)) {
          last = c;
          break;
        }
      }
    }
  }
  return last + 1;
}

// Half the width of the solid pixels in the S row's (or a one-row sheet's)
// first frame, in pixels: the body the contact disc goes under.
float halfWidthOf(const Sheet& s) {
  const int row = s.h >= 4 * kSpriteFrame ? 2 : 0;
  int lo = kSpriteFrame, hi = -1;
  for (int y = 0; y < kSpriteFrame && row * kSpriteFrame + y < s.h; ++y) {
    for (int x = 0; x < std::min(s.w, kSpriteFrame); ++x) {
      if (solid(s, x, row * kSpriteFrame + y)) {
        lo = std::min(lo, x);
        hi = std::max(hi, x);
      }
    }
  }
  return hi < lo ? kSpriteFrame / 2.0f : (hi - lo + 1) / 2.0f;
}

// The rows from a frame's top to under the lowest solid pixel of the S row
// (the third), or the only row of a one-row sheet.
int feetOf(const Sheet& s) {
  const int row = s.h >= 4 * kSpriteFrame ? 2 : 0;
  for (int y = kSpriteFrame - 1; y >= 0; --y) {
    for (int x = 0; x < s.w; ++x) {
      if (solid(s, x, row * kSpriteFrame + y)) return y + 1;
    }
  }
  return kSpriteFrame;
}

// animations.json's rates into `fps`, a later file overriding an earlier.
void readRates(const std::filesystem::path& file, std::map<std::string, double>* fps, std::vector<std::string>* problems) {
  std::error_code ec;
  if (!std::filesystem::exists(file, ec)) return;
  std::ifstream in(file, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  const auto json = parseJson(text);
  if (!json || !json->isObject()) {
    problems->push_back("animations.json: not a JSON object of rates, like {\"idle\": 2}");
    return;
  }
  for (const auto& [name, value] : json->asObject()) {
    if (!value.isNumber() || value.asNumber() <= 0) {
      problems->push_back(std::format("animations.json: {} isn't a rate over 0", name));
      continue;
    }
    (*fps)[name] = value.asNumber();
  }
}

}  // namespace

std::string spriteStamp(const std::filesystem::path& characterDir) {
  std::string out = folderStamp(characterDir);
  std::error_code ec;
  const auto shared = characterDir.parent_path() / "animations.json";
  if (std::filesystem::exists(shared, ec)) {
    out += std::format("{}|{}", std::filesystem::file_size(shared, ec),
                       std::filesystem::last_write_time(shared, ec).time_since_epoch().count());
  }
  return out;
}

const SpriteAnim* SpriteSet::anim(std::string_view n) const {
  for (const SpriteAnim& a : anims) {
    if (a.name == n) return &a;
  }
  return nullptr;
}

// A frame's 1D squared distance transform (Felzenszwalb and Huttenlocher):
// f in, d out, n long; doubles, so the "none" sentinel keeps its q squared.
static void distance1d(const double* f, double* d, int n, int* v, double* z) {
  int k = 0;
  v[0] = 0;
  z[0] = -1e300, z[1] = 1e300;
  for (int q = 1; q < n; ++q) {
    double s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k]);
    while (s <= z[k]) {
      --k;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k]);
    }
    ++k;
    v[k] = q, z[k] = s, z[k + 1] = 1e300;
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < q) ++k;
    d[q] = static_cast<double>(q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

// SpriteSet::dist: each frame on its own, exact Euclidean (two 1D passes).
static void silhouetteDistances(SpriteSet& set) {
  constexpr int F = kSpriteFrame;
  constexpr double kNone = 1e12;
  set.dist.assign(static_cast<size_t>(set.width) * set.height * set.layers, 255);
  double g[F * F], col[F], out[F], z[F + 1];
  int v[F];
  for (int l = 0; l < set.layers; ++l) {
    const uint8_t* rgba = &set.rgba[static_cast<size_t>(l) * set.width * set.height * 4];
    uint8_t* dist = &set.dist[static_cast<size_t>(l) * set.width * set.height];
    for (int fy = 0; fy + F <= set.height; fy += F) {
      for (int fx = 0; fx + F <= set.width; fx += F) {
        bool any = false;
        for (int y = 0; y < F; ++y) {
          for (int x = 0; x < F; ++x) {
            const bool solid = rgba[(static_cast<size_t>(fy + y) * set.width + fx + x) * 4 + 3] >= 128;
            g[y * F + x] = solid ? 0.0 : kNone;
            any = any || solid;
          }
        }
        if (!any) continue;  // left at 255
        for (int x = 0; x < F; ++x) {  // down the columns, then along the rows
          for (int y = 0; y < F; ++y) col[y] = g[y * F + x];
          distance1d(col, out, F, v, z);
          for (int y = 0; y < F; ++y) g[y * F + x] = out[y];
        }
        for (int y = 0; y < F; ++y) {
          distance1d(&g[y * F], out, F, v, z);
          for (int x = 0; x < F; ++x) {
            dist[static_cast<size_t>(fy + y) * set.width + fx + x] =
                static_cast<uint8_t>(std::min(255.0, std::round(std::sqrt(out[x]) * 4.0)));
          }
        }
      }
    }
  }
}

SpriteSet loadSpriteSet(const std::filesystem::path& characterDir) {
  SpriteSet set;
  const std::u8string name = characterDir.filename().u8string();
  set.name.assign(name.begin(), name.end());
  const std::filesystem::path dir = characterDir / "standard";
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return set;
  std::map<std::string, Sheet> sheets;  // sorted: the layers come out the same every time
  for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
    if (!e.is_regular_file() || e.path().extension() != ".png") continue;
    const std::u8string stem = e.path().stem().u8string();
    Sheet s;
    s.name.assign(stem.begin(), stem.end());
    if (!readPng(e.path(), &s.rgba, &s.w, &s.h)) {
      set.problems.push_back(std::format("{}.png: not a PNG it can read", s.name));
      continue;
    }
    if (s.w % kSpriteFrame || s.h % kSpriteFrame) {
      set.problems.push_back(std::format("{}.png: {} x {}, not whole {}-pixel frames", s.name, s.w, s.h, kSpriteFrame));
      continue;
    }
    set.width = std::max(set.width, s.w);
    set.height = std::max(set.height, s.h);
    sheets.emplace(s.name, std::move(s));
  }
  set.rgba.assign(static_cast<size_t>(set.width) * set.height * 4 * sheets.size(), 0);
  for (const auto& [n, s] : sheets) {
    SpriteAnim a;
    a.name = n;
    a.layer = set.layers++;
    a.rows = s.h / kSpriteFrame;
    a.frames = framesIn(s);
    uint8_t* layer = &set.rgba[static_cast<size_t>(a.layer) * set.width * set.height * 4];
    for (int y = 0; y < s.h; ++y) {
      std::copy_n(&s.rgba[static_cast<size_t>(y) * s.w * 4], s.w * 4, layer + static_cast<size_t>(y) * set.width * 4);
    }
    set.anims.push_back(a);
  }
  silhouetteDistances(set);
  std::map<std::string, double> rates;
  for (const AnimFps& d : kDefaultAnimFps) rates[d.name] = d.fps;
  readRates(characterDir.parent_path() / "animations.json", &rates, &set.problems);
  readRates(characterDir / "animations.json", &rates, &set.problems);
  for (SpriteAnim& a : set.anims) {
    if (const auto it = rates.find(a.name); it != rates.end()) a.fps = it->second;
  }
  for (const char* feetFrom : {"idle", "walk"}) {
    if (const auto it = sheets.find(feetFrom); it != sheets.end()) {
      set.feetRow = feetOf(it->second);
      set.halfWidth = halfWidthOf(it->second);
      break;
    }
  }
  return set;
}

int lpcRow(int facing, int turn) {
  // The facing as seen on screen (0 up, 1 right, 2 down, 3 left), then LPC's row for it.
  static constexpr int kRowFor[4] = {0, 3, 2, 1};
  const int screen = (((facing + turn) % 4) + 4) % 4;
  return kRowFor[screen];
}

}  // namespace bxbe
