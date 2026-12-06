// Fluvial erosion for the terrain master upscale (tools/map/upscale_master.py).
//
//   erode <in.bin> <out.bin> [iters K m diffusion restore radius]
//
// in.bin:  i32 w, i32 h, f32 dx (metres a cell), f32 height[w*h] (metres),
//          u8 fixed[w*h] (1: water, an outlet held at its height),
//          f32 erodibility[w*h] (K's multiplier: low in sand)
// out.bin: i32 w, i32 h, f32 height[w*h], f32 drainage area[w*h] (m^2),
//          f32 hollow depth[w*h] (m: how far under its spill level; a lake if deep)
//
// Each iteration (Braun & Willett 2013, with Barnes' priority-flood for the order):
//   1. flood from the outlets (water cells and the border), epsilon-filling pits,
//      which gives every cell a way down;
//   2. drainage area, multiple flow direction (slope^1.1 weighted), highest first;
//   3. stream power, implicit, along the steepest receiver: h = (h + F h_r)/(1 + F),
//      F = K A^m / d; hollows are left alone, so their rims are cut into gorges;
//   4. hillslope diffusion, one explicit step;
//   5. the large scale pulled back to the input: h += restore * blur(h0 - h, radius),
//      so the painted relief stays and only the detail below a chunk or so is carved.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <queue>
#include <vector>

static void boxBlur(std::vector<float>& a, int w, int h, int r) {
    std::vector<float> tmp(a.size());
    for (int y = 0; y < h; ++y) {  // rows
        const float* src = &a[size_t(y) * w];
        float* dst = &tmp[size_t(y) * w];
        double s = 0;
        for (int x = -r; x <= r; ++x) s += src[std::clamp(x, 0, w - 1)];
        for (int x = 0; x < w; ++x) {
            dst[x] = float(s / (2 * r + 1));
            s += src[std::min(x + r + 1, w - 1)] - src[std::max(x - r, 0)];
        }
    }
    std::vector<double> col(w);
    for (int x = 0; x < w; ++x) {  // columns
        double s = 0;
        for (int y = -r; y <= r; ++y) s += tmp[size_t(std::clamp(y, 0, h - 1)) * w + x];
        for (int y = 0; y < h; ++y) {
            a[size_t(y) * w + x] = float(s / (2 * r + 1));
            s += tmp[size_t(std::min(y + r + 1, h - 1)) * w + x] - tmp[size_t(std::max(y - r, 0)) * w + x];
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "erode <in.bin> <out.bin> [iters K m diffusion restore radius]\n");
        return 2;
    }
    int iters = argc > 3 ? std::atoi(argv[3]) : 40;
    double K = argc > 4 ? std::atof(argv[4]) : 0.002;
    double m = argc > 5 ? std::atof(argv[5]) : 0.45;
    double diff = argc > 6 ? std::atof(argv[6]) : 0.08;
    double restore = argc > 7 ? std::atof(argv[7]) : 0.5;
    int radius = argc > 8 ? std::atoi(argv[8]) : 4;

    FILE* f = std::fopen(argv[1], "rb");
    if (!f) { std::perror(argv[1]); return 1; }
    int32_t w, h; float dx;
    std::fread(&w, 4, 1, f); std::fread(&h, 4, 1, f); std::fread(&dx, 4, 1, f);
    const size_t N = size_t(w) * h;
    std::vector<float> z(N), z0(N);
    std::vector<uint8_t> fixed(N);
    std::vector<float> kmul(N);
    std::fread(z.data(), 4, N, f); std::fread(fixed.data(), 1, N, f); std::fread(kmul.data(), 4, N, f);
    std::fclose(f);
    z0 = z;

    const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1}, DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const float DIST[8] = {1, 1, 1, 1, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f};
    std::vector<float> zf(N), area(N), blur(N);
    std::vector<int32_t> order; order.reserve(N);
    std::vector<int32_t> recv(N);
    std::vector<uint8_t> closed(N);
    const float eps = 1e-4f * dx;
    using Item = std::pair<float, int32_t>;

    for (int it = 0; it < iters; ++it) {
        // 1. priority flood
        std::fill(closed.begin(), closed.end(), 0);
        order.clear();
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
        std::queue<int32_t> pit;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                size_t i = size_t(y) * w + x;
                if (fixed[i] || x == 0 || y == 0 || x == w - 1 || y == h - 1) {
                    closed[i] = 1; zf[i] = z[i]; recv[i] = -1; pq.push({z[i], int32_t(i)});
                }
            }
        while (!pit.empty() || !pq.empty()) {
            int32_t c;
            if (!pit.empty()) { c = pit.front(); pit.pop(); }
            else { c = pq.top().second; pq.pop(); }
            order.push_back(c);
            int cx = c % w, cy = c / w;
            for (int k = 0; k < 8; ++k) {
                int nx = cx + DX[k], ny = cy + DY[k];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                size_t n = size_t(ny) * w + nx;
                if (closed[n]) continue;
                closed[n] = 1;
                float e = zf[c] + eps * DIST[k];
                if (z[n] <= e) { zf[n] = e; pit.push(int32_t(n)); }
                else { zf[n] = z[n]; pq.push({z[n], int32_t(n)}); }
            }
        }
        // steepest receiver on the filled surface
        for (size_t i = 0; i < N; ++i) {
            if (fixed[i]) { recv[i] = -1; continue; }
            int x = int(i % w), y = int(i / w);
            float best = 0; int32_t r = -1;
            for (int k = 0; k < 8; ++k) {
                int nx = x + DX[k], ny = y + DY[k];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                size_t n = size_t(ny) * w + nx;
                float s = (zf[i] - zf[n]) / DIST[k];
                if (s > best) { best = s; r = int32_t(n); }
            }
            recv[i] = r;
        }
        // 2. drainage area, MFD, in falling order of the filled surface
        std::vector<int32_t>& ord = order;
        std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) { return zf[a] < zf[b]; });
        std::fill(area.begin(), area.end(), dx * dx);
        for (size_t k = N; k-- > 0;) {
            int32_t i = ord[k];
            if (fixed[i]) continue;
            int x = i % w, y = i / w;
            float wsum = 0, wt[8];
            for (int d = 0; d < 8; ++d) {
                wt[d] = 0;
                int nx = x + DX[d], ny = y + DY[d];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                size_t n = size_t(ny) * w + nx;
                float s = (zf[i] - zf[n]) / (DIST[d] * dx);
                if (s > 0) { wt[d] = std::pow(s, 1.1f) * (d < 4 ? 1.0f : 0.70710678f); wsum += wt[d]; }
            }
            if (wsum <= 0) {
                if (recv[i] >= 0) area[recv[i]] += area[i];
                continue;
            }
            for (int d = 0; d < 8; ++d)
                if (wt[d] > 0) area[size_t(y + DY[d]) * w + (x + DX[d])] += area[i] * wt[d] / wsum;
        }
        // 3. stream power along the steepest receiver, receivers first
        for (size_t k = 0; k < N; ++k) {
            int32_t i = ord[k];
            if (fixed[i]) continue;
            if (z[i] < zf[i]) continue;  // in a hollow: left for its rim to be cut, or a lake
            int32_t r = recv[i];
            if (r < 0) continue;
            float d = dx * ((std::abs(int(r % w) - int(i % w)) + std::abs(int(r / w) - int(i / w))) == 2 ? 1.41421356f : 1.0f);
            double F = K * kmul[i] * std::pow(double(area[i]), m) / d;
            double zr = z[r];
            if (z[i] > zr) z[i] = float((z[i] + F * zr) / (1 + F));
        }
        // 4. hillslope diffusion
        if (diff > 0) {
            blur = z;
            for (int y = 1; y < h - 1; ++y)
                for (int x = 1; x < w - 1; ++x) {
                    size_t i = size_t(y) * w + x;
                    if (fixed[i]) continue;
                    float lap = blur[i - 1] + blur[i + 1] + blur[i - w] + blur[i + w] - 4 * blur[i];
                    z[i] += float(diff) * lap;
                }
        }
        // 5. keep the painted large scale
        if (restore > 0) {
            for (size_t i = 0; i < N; ++i) blur[i] = z0[i] - z[i];
            for (int p = 0; p < 3; ++p) boxBlur(blur, w, h, radius);
            for (size_t i = 0; i < N; ++i)
                if (!fixed[i]) z[i] += float(restore) * blur[i];
        }
        if (it % 5 == 0 || it == iters - 1) {
            double amax = *std::max_element(area.begin(), area.end());
            std::printf("iter %d  max area %.3g km^2\n", it, amax / 1e6);
            std::fflush(stdout);
        }
    }
    FILE* o = std::fopen(argv[2], "wb");
    if (!o) { std::perror(argv[2]); return 1; }
    std::fwrite(&w, 4, 1, o); std::fwrite(&h, 4, 1, o);
    std::fwrite(z.data(), 4, N, o); std::fwrite(area.data(), 4, N, o);
    for (size_t i = 0; i < N; ++i) blur[i] = std::max(0.0f, zf[i] - z[i] - eps * 4);
    std::fwrite(blur.data(), 4, N, o);
    std::fclose(o);
    return 0;
}
