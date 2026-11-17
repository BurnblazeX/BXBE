#include "engine/render/icons.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

#include "engine/render/terrain_mesh.h"
#include "engine/render/textures.h"
#include "engine/world/model.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

constexpr int kSamples = 2;        // a side, a pixel
constexpr double kMargin = 0.06;   // of the icon, each side
constexpr double kPitch = 0.5236;  // 30 degrees down

using P3 = std::array<double, 3>;
using Rgba = std::array<uint8_t, 4>;

// The view: from the south east (+x, +z) and above, looking north west.
struct View {
  P3 right, up, toward;  // toward the camera
  View() {
    const double s = std::sin(kPitch), a = std::cos(kPitch) / std::sqrt(2.0), h = 1 / std::sqrt(2.0);
    right = {h, 0, -h};
    up = {-s * h, 2 * a * h, -s * h};
    toward = {a, s, a};
  }
  static double dot(const P3& a, const P3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
};

// A triangle to draw: corners, two attributes a corner, what colours it and
// its light.
struct Tri {
  std::array<P3, 3> p;
  std::array<std::array<double, 2>, 3> st;
  int source = 0;
  double shade = 1;
};

// By face (+x, -x, +y, -y, +z, -z): tops brightest, the south side, then east.
constexpr std::array<double, 6> kFaceShade = {0.72, 0.6, 1.0, 0.5, 0.86, 0.6};

// Draws the triangles fitted to `fit` (points) in a size x size icon;
// colour(source, s, t) gives a texel, its alpha under 16 clear.
template <typename Colour>
IconImage rasterise(std::span<const Tri> tris, std::span<const P3> fit, int size, Colour colour) {
  IconImage out;
  if (tris.empty() || fit.empty() || size <= 0) return out;
  const View view;
  double x0 = 1e30, x1 = -1e30, y0 = 1e30, y1 = -1e30;
  for (const P3& p : fit) {
    const double x = View::dot(p, view.right), y = -View::dot(p, view.up);
    x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
  }
  const int big = size * kSamples;
  const double extent = std::max({x1 - x0, y1 - y0, 1e-9});
  const double scale = big * (1 - 2 * kMargin) / extent;
  const double ox = big * 0.5 - (x0 + x1) * 0.5 * scale, oy = big * 0.5 - (y0 + y1) * 0.5 * scale;

  std::vector<double> depth(static_cast<size_t>(big) * big, -1e30);
  std::vector<Rgba> px(static_cast<size_t>(big) * big, Rgba{0, 0, 0, 0});
  for (const Tri& t : tris) {
    std::array<double, 3> sx{}, sy{}, sz{};
    for (int i = 0; i < 3; ++i) {
      sx[i] = View::dot(t.p[i], view.right) * scale + ox;
      sy[i] = -View::dot(t.p[i], view.up) * scale + oy;
      sz[i] = View::dot(t.p[i], view.toward);
    }
    const double area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0]);
    if (std::abs(area) < 1e-12) continue;
    const int bx0 = std::max(0, static_cast<int>(std::floor(std::min({sx[0], sx[1], sx[2]}))));
    const int bx1 = std::min(big - 1, static_cast<int>(std::ceil(std::max({sx[0], sx[1], sx[2]}))));
    const int by0 = std::max(0, static_cast<int>(std::floor(std::min({sy[0], sy[1], sy[2]}))));
    const int by1 = std::min(big - 1, static_cast<int>(std::ceil(std::max({sy[0], sy[1], sy[2]}))));
    for (int y = by0; y <= by1; ++y) {
      for (int x = bx0; x <= bx1; ++x) {
        const double cx = x + 0.5, cy = y + 0.5;
        const double w0 = ((sx[1] - cx) * (sy[2] - cy) - (sx[2] - cx) * (sy[1] - cy)) / area;
        const double w1 = ((sx[2] - cx) * (sy[0] - cy) - (sx[0] - cx) * (sy[2] - cy)) / area;
        const double w2 = 1 - w0 - w1;
        if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        const double z = w0 * sz[0] + w1 * sz[1] + w2 * sz[2];
        const size_t i = static_cast<size_t>(y) * big + x;
        if (z <= depth[i]) continue;
        const double s = w0 * t.st[0][0] + w1 * t.st[1][0] + w2 * t.st[2][0];
        const double u = w0 * t.st[0][1] + w1 * t.st[1][1] + w2 * t.st[2][1];
        const Rgba c = colour(t.source, s, u);
        if (c[3] < 16) continue;
        depth[i] = z;
        px[i] = {static_cast<uint8_t>(std::min(255.0, c[0] * t.shade + 0.5)),
                 static_cast<uint8_t>(std::min(255.0, c[1] * t.shade + 0.5)),
                 static_cast<uint8_t>(std::min(255.0, c[2] * t.shade + 0.5)), c[3]};
      }
    }
  }

  // Down to size: the samples averaged, colour weighted by alpha.
  out.width = out.height = size;
  out.rgba.assign(static_cast<size_t>(size) * size * 4, 0);
  for (int y = 0; y < size; ++y) {
    for (int x = 0; x < size; ++x) {
      double r = 0, g = 0, b = 0, a = 0;
      for (int j = 0; j < kSamples; ++j) {
        for (int i = 0; i < kSamples; ++i) {
          const Rgba& c = px[static_cast<size_t>(y * kSamples + j) * big + x * kSamples + i];
          r += c[0] * c[3], g += c[1] * c[3], b += c[2] * c[3], a += c[3];
        }
      }
      uint8_t* o = &out.rgba[(static_cast<size_t>(y) * size + x) * 4];
      if (a <= 0) continue;
      o[0] = static_cast<uint8_t>(r / a + 0.5), o[1] = static_cast<uint8_t>(g / a + 0.5), o[2] = static_cast<uint8_t>(b / a + 0.5);
      o[3] = static_cast<uint8_t>(a / (kSamples * kSamples) + 0.5);
    }
  }
  return out;
}

// The art's pixel for texel t of face d (shaders/terrain.slang artPixel).
std::array<int, 2> artPixel(int tx, int ty, int d) {
  constexpr int last = kTextureTexels - 1;
  switch (d) {
    case 0: return {last - ty, last - tx};
    case 1: return {ty, last - tx};
    case 2: return {tx, ty};
    case 3: return {tx, last - ty};
    case 4: return {tx, last - ty};
    default: return {last - tx, last - ty};
  }
}

}  // namespace

IconImage renderPartIcon(const Part& part, const TerrainArt& art, int size) {
  World world;
  if (!world.setBlock(0, 0, 0, Block(part))) return {};
  const TerrainMesh mesh = meshWorld(world, &art);
  std::vector<Tri> tris;
  std::vector<uint32_t> looks;  // a triangle's source: its look
  for (const std::vector<uint32_t>* list : {&mesh.indices, &mesh.cutIndices, &mesh.blendIndices}) {
    for (size_t i = 0; i + 2 < list->size(); i += 3) {
      Tri t;
      for (int k = 0; k < 3; ++k) {
        const TerrainVertex& v = mesh.vertices[(*list)[i + k]];
        t.p[k] = {v.pos[0], v.pos[1], v.pos[2]};
        t.st[k] = {v.ab[0], v.ab[1]};
      }
      const uint32_t look = mesh.vertices[(*list)[i]].look;
      t.source = static_cast<int>(looks.size());
      t.shade = kFaceShade[std::min<uint32_t>((look >> 12) & 7u, 5)];
      looks.push_back(look);
      tris.push_back(t);
    }
  }
  // The whole tile, whatever the shape takes of it.
  constexpr double h = kBlockMetres / 2;
  std::vector<P3> fit;
  for (int c = 0; c < 8; ++c) fit.push_back({c & 1 ? h : -h, c & 2 ? h : -h, c & 4 ? h : -h});
  return rasterise(tris, fit, size, [&](int source, double s, double t) -> Rgba {
    const uint32_t look = looks[source];
    const int layer = static_cast<int>(look & 0xFFFu), d = static_cast<int>((look >> 12) & 7u);
    if (layer >= art.layers) return {255, 255, 255, 255};
    const int tx = static_cast<int>(std::floor(std::clamp(s, 0.0, 0.99999) * kTextureTexels));
    const int ty = static_cast<int>(std::floor(std::clamp(t, 0.0, 0.99999) * kTextureTexels));
    const auto [col, row] = artPixel(tx, ty, d);
    const uint8_t* p = &art.rgba[((static_cast<size_t>(layer) * kTextureTexels + row) * kTextureTexels + col) * 4];
    return {p[0], p[1], p[2], p[3]};
  });
}

IconImage renderModelIcon(const Model& model, int size) {
  struct Face {
    const ModelCube* cube;
    ModelFace face;
  };
  std::vector<Face> faces;
  std::vector<Tri> tris;
  std::vector<P3> fit;
  for (const ModelCube& cube : model.cubes) {
    for (int f = 0; f < 6; ++f) {
      if (!cube.faces[f]) continue;
      const int axis = f / 2;
      const int b = (axis + 1) % 3, c = (axis + 2) % 3;
      const double fixed = (f % 2 == 0) ? cube.max[axis] : cube.min[axis];
      std::array<P3, 4> q;
      for (int k = 0; k < 4; ++k) {
        P3& p = q[k];
        p[axis] = fixed;
        p[b] = (k == 1 || k == 2) ? cube.max[b] : cube.min[b];
        p[c] = (k >= 2) ? cube.max[c] : cube.min[c];
        fit.push_back(p);
      }
      const ModelFace& mf = *cube.faces[f];
      const int source = static_cast<int>(faces.size());
      faces.push_back({&cube, mf});
      for (const std::array<int, 3>& idx : {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 3}}) {
        Tri t;
        for (int k = 0; k < 3; ++k) {
          t.p[k] = q[idx[k]];
          t.st[k] = {q[idx[k]][mf.u.axis], q[idx[k]][mf.v.axis]};
        }
        t.source = source;
        t.shade = cube.light ? 1.0 : kFaceShade[f];
        tris.push_back(t);
      }
    }
  }
  return rasterise(tris, fit, size, [&](int source, double s, double t) -> Rgba {
    const Face& fc = faces[source];
    const auto texel = [&](const AxisMap& m, double v) {
      const int lo = fc.cube->min[m.axis], hi = std::max(lo, fc.cube->max[m.axis] - 1);
      return m.o + m.d * std::clamp(static_cast<int>(std::floor(v)), lo, hi);
    };
    const int x = texel(fc.face.u, s), y = texel(fc.face.v, t);
    if (x < 0 || y < 0 || x >= model.width || y >= model.height) return {0, 0, 0, 0};
    const uint8_t* p = &model.rgba[(static_cast<size_t>(y) * model.width + x) * 4];
    return {p[0], p[1], p[2], p[3]};
  });
}

IconImage fitIcon(const IconImage& image, int size) {
  IconImage out;
  if (image.empty() || image.width <= 0 || image.height <= 0 || size <= 0) return out;
  out.width = out.height = size;
  out.rgba.assign(static_cast<size_t>(size) * size * 4, 0);
  const int longest = std::max(image.width, image.height);
  // Whole pixels up when it fits at least once; else down, nearest.
  const double scale = longest <= size ? std::floor(static_cast<double>(size) / longest) : static_cast<double>(size) / longest;
  const int w = std::max(1, static_cast<int>(image.width * scale)), h = std::max(1, static_cast<int>(image.height * scale));
  const int x0 = (size - w) / 2, y0 = (size - h) / 2;
  for (int y = 0; y < h; ++y) {
    const int sy = std::min(image.height - 1, static_cast<int>(y / scale));
    for (int x = 0; x < w; ++x) {
      const int sx = std::min(image.width - 1, static_cast<int>(x / scale));
      const uint8_t* s = &image.rgba[(static_cast<size_t>(sy) * image.width + sx) * 4];
      std::copy(s, s + 4, &out.rgba[(static_cast<size_t>(y0 + y) * size + x0 + x) * 4]);
    }
  }
  return out;
}

IconImage loadIcon(const std::filesystem::path& file, int size) {
  IconImage image;
  if (!readPng(file, &image.rgba, &image.width, &image.height)) return {};
  return fitIcon(image, size);
}

}  // namespace bxbe
