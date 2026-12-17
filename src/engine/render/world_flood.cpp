// --- Tier C's GI on the GPU (world_flood.h has the why; shaders/flood.slang its kernels) ---
#include "engine/render/world_flood.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/hitch.h"
#include "engine/jobs.h"
#include "engine/log.h"
#include "engine/render/light_volume.h"
#include "engine/render/textures.h"
#include "engine/render/world_frame.h"
#include "engine/render/world_sets.h"
#include "engine/world/world.h"

namespace bxbe {
namespace {

// shaders/flood.slang's Params.
struct FloodPush {
  int32_t dims[4];
  int32_t shift[4];
  float origin[4];
  float sun[4];
  float set[4];
  float open0[4];
  float open1[4];
};
static_assert(sizeof(FloodPush) <= 128);

constexpr uint32_t kHeader = 16;  // shaders/floodcells.slang kFloodHeader
// An update goes in pieces spread over the frames it's due in, so no frame
// pays for a whole one (3 ms on a Mali-G615): a half's cells in slabs along z,
// red's then black's, each with a slice of what's put in.
constexpr int kSlabs = 4;
constexpr int kPieces = 2 * kSlabs;
constexpr int kInjectSlices = 2 * kPieces;  // all of it in two updates
constexpr int kMove = 8;          // cells the player goes from the middle before the grid follows
constexpr int kSettle = 60;       // updates a new grid (a zone loaded) starts with
constexpr int kMostUpdates = 2;   // a frame
constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkPipelineStageFlags kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags kReaders =
    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

int floorDiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

uint32_t bits(double v) {
  const float f = static_cast<float>(v);
  uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  return u;
}

float halfToFloat(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(m + 1024), e - 25);
  return h & 0x8000 ? -v : v;
}

// Each material's mean colour over its six faces' solid texels, linear.
std::vector<Vec3> meanColours(const TerrainArt& art) {
  std::array<double, 256> linear{};
  for (size_t i = 0; i < 256; ++i) {
    const double c = static_cast<double>(i) / 255.0;
    linear[i] = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
  }
  std::vector<Vec3> out(art.materials.size(), Vec3{0.5, 0.5, 0.5});
  const size_t texels = static_cast<size_t>(kTextureTexels) * kTextureTexels;
  for (size_t m = 0; m < out.size(); ++m) {
    Vec3 sum;
    size_t n = 0;
    for (int face = 0; face < 6; ++face) {
      const size_t at = art.layerFor(static_cast<MaterialId>(m), face) * texels * 4;
      if (at + texels * 4 > art.rgba.size()) continue;
      for (size_t i = 0; i < texels; ++i) {
        const uint8_t* t = &art.rgba[at + 4 * i];
        if (t[3] < 128) continue;
        sum += Vec3{linear[t[0]], linear[t[1]], linear[t[2]]};
        ++n;
      }
    }
    if (n) out[m] = sum * (1.0 / static_cast<double>(n));
  }
  return out;
}

// The open sky's settled light for cells of so many Grid cells, worked out once.
const FloodLight& openSky(int grids) {
  static const FloodLight one = floodOpenSky(floodSettings(1)), two = floodOpenSky(floodSettings(2));
  return grids > 1 ? two : one;
}

void barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags src, VkPipelineStageFlags to, VkAccessFlags dst) {
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  b.srcAccessMask = src;
  b.dstAccessMask = dst;
  vkCmdPipelineBarrier(cmd, from, to, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void toGeneral(VkCommandBuffer cmd, VkImage image) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = image;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, kReaders, 0, 0, nullptr, 0, nullptr, 1, &b);
}

}  // namespace

WorldFlood::~WorldFlood() {
  if (job_.valid()) job_.wait();
}

bool WorldFlood::create(Gpu& gpu, WorldSets& sets, VkDescriptorSetLayout drawLayout) {
  gpu_ = &gpu;
  sets_ = &sets;
  VkDevice dev = gpu.device;
  const VkDescriptorSetLayoutBinding bindings[4] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},  // the grid
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},   // its light
      {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},   // the last grid's
      {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};  // what's put in each step
  VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  sl.bindingCount = 4;
  sl.pBindings = bindings;
  if (vkCreateDescriptorSetLayout(dev, &sl, nullptr, &setLayout_) != VK_SUCCESS) return false;
  constexpr uint32_t kAll = 1 + DescriptorCopies::kCopies;
  const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * kAll}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kAll}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = kAll;
  dp.poolSizeCount = 2;
  dp.pPoolSizes = sizes;
  if (vkCreateDescriptorPool(dev, &dp, nullptr, &pool_) != VK_SUCCESS) return false;
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = pool_;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &setLayout_;
  if (vkAllocateDescriptorSets(dev, &da, &set_) != VK_SUCCESS) return false;
  if (!sets_->copies.add(dev, pool_, setLayout_, set_, bindings, 4)) return false;
  const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(FloodPush)};
  const VkDescriptorSetLayout layouts[2] = {drawLayout, setLayout_};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 2;
  pl.pSetLayouts = layouts;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &push;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &layout_) != VK_SUCCESS) return false;
  const uint32_t zeros[kHeader] = {};
  if (!makeBuffer(gpu.allocator, sizeof zeros, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, zeros, &none_, &noneMemory_)) return false;
  if (!makeImage(empty_, {1, 1, 1})) return false;
  writeSets();
  return true;
}

bool WorldFlood::makeImage(GpuImage& out, const std::array<int, 3>& dims) {
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_3D;
  ci.format = kFormat;
  ci.extent = {static_cast<uint32_t>(dims[0]), static_cast<uint32_t>(dims[1]), static_cast<uint32_t>(3 * dims[2])};
  ci.mipLevels = ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  if (vmaCreateImage(gpu_->allocator, &ci, &ai, &out.image, &out.memory, nullptr) != VK_SUCCESS) {
    out = {};
    return false;
  }
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = out.image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_3D;
  vi.format = kFormat;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(gpu_->device, &vi, nullptr, &out.view) != VK_SUCCESS) {
    vmaDestroyImage(gpu_->allocator, out.image, out.memory);
    out = {};
    return false;
  }
  return true;
}

// The draws' two bindings, and the kernels' set: the grid, or what stands for none.
void WorldFlood::writeSets() {
  const bool have = cells_ != VK_NULL_HANDLE;
  const VkDescriptorImageInfo sampled{sets_->linear, have ? light_.view : empty_.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorBufferInfo cells{have ? cells_ : none_, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w[6] = {};
  for (auto& x : w) {
    x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    x.descriptorCount = 1;
  }
  w[0].dstSet = w[1].dstSet = sets_->draw;
  w[0].dstBinding = 32, w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, w[0].pImageInfo = &sampled;
  w[1].dstBinding = 33, w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, w[1].pBufferInfo = &cells;
  if (!have) {
    vkUpdateDescriptorSets(gpu_->device, 2, w, 0, nullptr);
    return;
  }
  const VkDescriptorImageInfo images[2] = {{VK_NULL_HANDLE, light_.view, VK_IMAGE_LAYOUT_GENERAL},
                                           {VK_NULL_HANDLE, old_.view ? old_.view : light_.view, VK_IMAGE_LAYOUT_GENERAL}};
  const VkDescriptorBufferInfo inject{inject_, 0, VK_WHOLE_SIZE};
  for (uint32_t i = 0; i < 4; ++i) w[2 + i].dstSet = set_, w[2 + i].dstBinding = i;
  w[2].descriptorType = w[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  w[3].descriptorType = w[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  w[2].pBufferInfo = &cells, w[5].pBufferInfo = &inject;
  w[3].pImageInfo = &images[0], w[4].pImageInfo = &images[1];
  vkUpdateDescriptorSets(gpu_->device, 6, w, 0, nullptr);
}

void WorldFlood::free() {
  retireBuffer(*gpu_, cells_, cellsMemory_);
  retireBuffer(*gpu_, inject_, injectMemory_);
  retireBuffer(*gpu_, readback_, readbackMemory_);
  retireImage(*gpu_, light_.image, light_.memory, light_.view);
  retireImage(*gpu_, old_.image, old_.memory, old_.view);
  cells_ = inject_ = readback_ = VK_NULL_HANDLE;
  light_ = old_ = {};
  grid_.reset();
  shift_ = fresh_ = checkCopied_ = false;
  check_ = 0;
  header_ = {};
}

void WorldFlood::destroy() {
  if (!gpu_) return;
  if (job_.valid()) job_.get();
  free();
  if (none_) vmaDestroyBuffer(gpu_->allocator, none_, noneMemory_);
  if (empty_.view) vkDestroyImageView(gpu_->device, empty_.view, nullptr);
  if (empty_.image) vmaDestroyImage(gpu_->allocator, empty_.image, empty_.memory);
  for (VkPipeline* p : {&shiftPipeline, &injectPipeline, &stepPipeline}) {
    if (*p) vkDestroyPipeline(gpu_->device, *p, nullptr);
    *p = VK_NULL_HANDLE;
  }
  if (layout_) vkDestroyPipelineLayout(gpu_->device, layout_, nullptr);
  if (pool_) vkDestroyDescriptorPool(gpu_->device, pool_, nullptr);
  if (setLayout_) vkDestroyDescriptorSetLayout(gpu_->device, setLayout_, nullptr);
  none_ = VK_NULL_HANDLE, empty_ = {}, emptyReady_ = false;
  layout_ = VK_NULL_HANDLE, pool_ = VK_NULL_HANDLE, setLayout_ = VK_NULL_HANDLE, set_ = VK_NULL_HANDLE;
  gpu_ = nullptr;
}

std::array<uint32_t, 16> WorldFlood::header() const {
  std::array<uint32_t, 16> h{};
  h[0] = 1;
  for (size_t a = 0; a < 3; ++a) {
    h[1 + a] = static_cast<uint32_t>(grid_->dims[a]);
    h[4 + a] = bits(grid_->lo[a] * kGridMetres - kBlockMetres / 2);  // block 0 is centred on 0
  }
  h[7] = bits(1 / (kGridMetres * grid_->grids));
  const FloodLight& open = openSky(grid_->grids);
  for (size_t d = 0; d < 6; ++d) h[8 + d] = bits(1 / std::max(open.sky[d], 1e-3f));
  h[14] = bits(strength_);
  return h;
}

void WorldFlood::update(bool on, const World* world, const TerrainArt* art, uint64_t artGeneration, const LightVolume& box,
                        const TerrainFrame& frame) {
  if (!on || !world || !box.made() || box.stub() || !box.built() || !shiftPipeline || !injectPipeline || !stepPipeline) {
    if (cells_) {
      free();
      writeSets();
    }
    on_ = false;
    if (job_.valid() && job_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) job_.get();
    return;
  }
  on_ = true;
  const int grids = halfCells_ || kGrid < 2 ? 1 : 2;
  const std::array<int, 3> dims{kWide, kHigh, kWide};
  // Where it should be: the player in the middle, on whole cells so a move is of whole ones.
  const Vec3 middle = frame.focus ? *frame.focus : frame.eye;
  const double at[3] = {middle.x, middle.y, middle.z};
  std::array<int, 3> want{};
  for (size_t a = 0; a < 3; ++a) {
    const int g = static_cast<int>(std::floor((at[a] + kBlockMetres / 2) / kGridMetres));
    want[a] = (floorDiv(g, grids) - dims[a] / 2) * grids;
  }
  const auto current = [&](const Built& b) {
    if (b.grids != grids || b.of != box.builds() || b.art != artGeneration) return false;
    for (size_t a = 0; a < 3; ++a) {
      if (std::abs(b.lo[a] - want[a]) > kMove * grids) return false;
    }
    return true;
  };
  const auto land = [&] {
    Built b = job_.get();
    HITCH_SCOPE("flood: install");
    if (b.grids == grids && !install(std::move(b))) log::error("flood: can't allocate its grid");
  };
  if (job_.valid() && job_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) land();
  if (job_.valid() || (grid_ && current(*grid_))) return;
  if (albedosOf_ != artGeneration) {
    albedos_ = art ? meanColours(*art) : std::vector<Vec3>{};
    albedosOf_ = artGeneration;
  }
  {
    // The job reads the box light's build (shared: an edit meanwhile works on
    // a copy of its own) and a copy of the blocks round the grid.
    HITCH_SCOPE("flood: start");
    auto blocks = std::make_shared<World>();
    const int x0 = floorDiv(want[0], kGrid) - 1, x1 = floorDiv(want[0] + dims[0] * grids, kGrid) + 1;
    const int z0 = floorDiv(want[2], kGrid) - 1, z1 = floorDiv(want[2] + dims[2] * grids, kGrid) + 1;
    if (!blocks->blocks().copyChunks(world->blocks(), x0, x1, z0, z1)) return;
    job_ = jobs::async([blocks, build = box.built(), albedos = albedos_, want, dims, grids, of = box.builds(), artGeneration,
                       last = grid_ && grid_->art == artGeneration ? grid_->flood : nullptr] {
      const auto t0 = std::chrono::steady_clock::now();
      Built b;
      b.lo = want, b.dims = dims, b.grids = grids, b.of = of, b.art = artGeneration;
      std::array<int, 3> lo{};
      for (size_t a = 0; a < 3; ++a) lo[a] = want[a] - build->region.lo[a] * kGrid;
      const FloodAlbedo colour = [&](MaterialId m) { return m < albedos.size() ? albedos[m] : Vec3{0.5, 0.5, 0.5}; };
      b.flood = std::make_shared<Flood>(buildFlood(*build, *blocks, lo, dims, colour, floodSettings(grids), grids, last.get(), last != nullptr));
      const std::vector<uint32_t> cells = packFlood(*b.flood);
      b.words.assign(kHeader, 0);
      b.words.insert(b.words.end(), cells.begin(), cells.end());
      b.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return b;
    });
  }
  // The first is waited for (a zone's load), and one for a jump half the grid
  // or more away (a zone's door, a test's camera): there's nothing of it to show meanwhile.
  bool jumped = !grid_;
  for (size_t a = 0; a < 3 && !jumped; ++a) jumped = std::abs(grid_->lo[a] - want[a]) > dims[a] / 2 * grids;
  if (jumped) land();
}

bool WorldFlood::install(Built b) {
  VkBuffer cells = VK_NULL_HANDLE;
  VmaAllocation cellsMemory = VK_NULL_HANDLE;
  if (!makeBuffer(gpu_->allocator, b.words.size() * sizeof(uint32_t),
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, b.words.data(), &cells, &cellsMemory)) {
    return false;
  }
  GpuImage next;
  if (!makeImage(next, b.dims)) {
    vmaDestroyBuffer(gpu_->allocator, cells, cellsMemory);
    return false;
  }
  if (cells_ && grid_ && !fresh_ && grid_->grids == b.grids && grid_->dims == b.dims) {
    // The light it has goes across into the new texture, each cell's to where it is in the world.
    if (shift_) {  // light_ never filled: still from the one before
      retireImage(*gpu_, light_.image, light_.memory, light_.view);
    } else {
      retireImage(*gpu_, old_.image, old_.memory, old_.view);
      old_ = light_;
      moved_ = {};
    }
    for (size_t a = 0; a < 3; ++a) moved_[a] += (b.lo[a] - grid_->lo[a]) / b.grids;
    shift_ = true;
    retireBuffer(*gpu_, cells_, cellsMemory_);
  } else {
    const int asked = check_;
    free();
    check_ = asked;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = b.flood->solid.size() * sizeof(uint32_t);
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &inject_, &injectMemory_, nullptr) != VK_SUCCESS) {
      inject_ = VK_NULL_HANDLE;
      vmaDestroyBuffer(gpu_->allocator, cells, cellsMemory);
      retireImage(*gpu_, next.image, next.memory, next.view);
      writeSets();
      return false;
    }
    fresh_ = true;
  }
  light_ = next;
  cells_ = cells, cellsMemory_ = cellsMemory;
  b.words = {};
  if (grid_) jobs::post([old = std::move(grid_->flood)]() mutable { old.reset(); });  // megabytes: freed off the main thread
  grid_ = std::move(b);
  header_ = {};
  ++builds_;
  writeSets();
  return true;
}

void WorldFlood::record(VkCommandBuffer cmd, const TerrainFrame& frame) {
  if (!emptyReady_ && empty_.image) {
    toGeneral(cmd, empty_.image);
    emptyReady_ = true;
  }
  if (!ready()) return;
  if (checkCopied_ && --check_ <= 0) answer();
  const double every = 1 / (std::clamp(hz_, 1.0, 1000.0) * kPieces);  // a piece
  due_ = std::min(due_ + std::max(frame.dt, 0.0), (kMostUpdates * kPieces + 0.5) * every);
  int pieces = std::min(static_cast<int>(due_ / every + 1e-6), kMostUpdates * kPieces);
  due_ = std::max(due_ - pieces * every, 0.0);
  if (fresh_) pieces = kSettle * kPieces;
  const std::array<uint32_t, 16> h = header();
  const bool asked = check_ == kCheckFrames && !checkCopied_;
  if (!pieces && !shift_ && h == header_ && !asked) return;

  GPU_ZONE("flood");
  // After the walks it reads, and the last frame's reads of it.
  barrier(cmd, kReaders, VK_ACCESS_SHADER_WRITE_BIT, kCompute | VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  if (h != header_) {
    header_ = h;
    vkCmdUpdateBuffer(cmd, cells_, 0, sizeof h, h.data());
    barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, kReaders, VK_ACCESS_SHADER_READ_BIT);
  }
  const Built& g = *grid_;
  const std::array<int, 3> d = g.dims;
  const FloodSettings s = floodSettings(g.grids);
  const FloodLight& open = openSky(g.grids);
  FloodPush push{};
  for (size_t a = 0; a < 3; ++a) {
    push.dims[a] = d[a];
    push.shift[a] = fresh_ ? 1 << 20 : moved_[a];  // fresh: nothing to bring over
    push.origin[a] = static_cast<float>(g.lo[a] * kGridMetres - kBlockMetres / 2);
  }
  push.shift[3] = kInjectSlices;
  push.origin[3] = static_cast<float>(kGridMetres * g.grids);
  push.sun[0] = static_cast<float>(frame.sunDir.x);
  push.sun[1] = static_cast<float>(frame.sunDir.y);
  push.sun[2] = static_cast<float>(frame.sunDir.z);
  push.sun[3] = static_cast<float>(frame.sun);
  push.set[0] = s.retention, push.set[1] = s.spread, push.set[2] = s.backScatter, push.set[3] = s.bounceKeep;
  for (size_t k = 0; k < 3; ++k) push.open0[k] = open.sky[k], push.open1[k] = open.sky[3 + k];
  push.open0[3] = static_cast<float>(g.flood->per);
  push.open1[3] = 1;
  const VkDescriptorSet sets[2] = {sets_->bound(sets_->draw), sets_->bound(set_)};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 2, sets, 0, nullptr);
  const auto run = [&](VkPipeline pipeline, int part, int x, int y, int z) {
    push.dims[3] = part;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
    const auto groups = [](int n) { return static_cast<uint32_t>((n + 3) / 4); };
    vkCmdDispatch(cmd, groups(x), groups(y), groups(z));
    barrier(cmd, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kCompute, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  };
  const auto inject = [&] {
    run(injectPipeline, static_cast<int>(slice_), d[0], d[1], (d[2] + kInjectSlices - 1) / kInjectSlices);
    slice_ = (slice_ + 1) % kInjectSlices;
  };
  if (shift_ || fresh_) {
    toGeneral(cmd, light_.image);
    run(shiftPipeline, 0, d[0], d[1], d[2]);
    for (int i = 0; i < kInjectSlices; ++i) inject();  // all of it at once: what it had was for the cells before
  }
  const int deep = (d[2] + kSlabs - 1) / kSlabs;
  for (int left = pieces; left > 0;) {
    if (fresh_ && piece_ % kSlabs == 0) {  // a new grid's: half at a time
      push.shift[2] = 0;
      run(stepPipeline, piece_ / kSlabs, (d[0] + 1) / 2, d[1], d[2]);
      piece_ += kSlabs, left -= kSlabs;
    } else {
      if (!fresh_) inject();
      push.shift[2] = piece_ % kSlabs * deep;
      run(stepPipeline, piece_ / kSlabs, (d[0] + 1) / 2, d[1], deep);
      ++piece_, --left;
    }
    if (piece_ == kPieces) piece_ = 0, ++updates_;
  }
  shift_ = fresh_ = false;
  if (asked) copyForCheck(cmd);
  barrier(cmd, kCompute, VK_ACCESS_SHADER_WRITE_BIT, kReaders, VK_ACCESS_SHADER_READ_BIT);
}

void WorldFlood::copyForCheck(VkCommandBuffer cmd) {
  const auto& d = grid_->dims;
  if (!readback_) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = grid_->flood->solid.size() * 3 * 8;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &readback_, &readbackMemory_, nullptr) != VK_SUCCESS) {
      readback_ = VK_NULL_HANDLE;
      check_ = 0;
      return;
    }
  }
  barrier(cmd, kCompute, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferImageCopy c{};
  c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  c.imageExtent = {static_cast<uint32_t>(d[0]), static_cast<uint32_t>(d[1]), static_cast<uint32_t>(3 * d[2])};
  vkCmdCopyImageToBuffer(cmd, light_.image, VK_IMAGE_LAYOUT_GENERAL, readback_, 1, &c);
  barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
  checkCopied_ = true;
}

// The sky the GPU had against the CPU's, settled on the same grid.
void WorldFlood::answer() {
  checkCopied_ = false;
  check_ = 0;
  void* mapped = nullptr;
  if (!grid_ || !readback_ || vmaMapMemory(gpu_->allocator, readbackMemory_, &mapped) != VK_SUCCESS) return;
  vmaInvalidateAllocation(gpu_->allocator, readbackMemory_, 0, VK_WHOLE_SIZE);
  const auto* half = static_cast<const uint16_t*>(mapped);
  Flood f = *grid_->flood;
  const int took = f.settle(1e-4f, 400);
  const size_t layer = f.solid.size();
  double worst = 0, sum = 0, bounce = 0;
  size_t n = 0, wrongWalls = 0, bad = 0;
  for (size_t i = 0; i < layer; ++i) {
    const auto v = [&](size_t k, size_t c) { return halfToFloat(half[(k * layer + i) * 4 + c]); };
    wrongWalls += (v(0, 3) < 0.5f) != (f.solid[i] != 0);
    if (f.solid[i]) continue;
    for (size_t d = 0; d < 6; ++d) {
      const double e = std::abs(v(d / 3, d % 3) - f.light[i].sky[d]);
      bad += !std::isfinite(e);
      worst = std::max(worst, e);
      sum += e * e;
    }
    for (size_t c = 0; c < 3; ++c) {
      bad += !std::isfinite(v(2, c));
      bounce = std::max<double>(bounce, v(2, c));
    }
    ++n;
  }
  vmaUnmapMemory(gpu_->allocator, readbackMemory_);
  log::info(
      "flood check: {} cells of air, the CPU's settled in {}: the sky off it by {:.4f} at most, {:.5f} rms; {} walls wrong, {} not "
      "numbers; the brightest bounce {:.3f}",
      n, took, worst, std::sqrt(sum / std::max(6.0 * static_cast<double>(n), 1.0)), wrongWalls, bad, bounce);
}

std::string WorldFlood::stats() const {
  if (!ready()) return "flood: off (Tier C's GI: `flood 1`)";
  const double count = static_cast<double>(grid_->flood->solid.size());
  return std::format("flood: {} x {} x {} cells of {:g} m ({:.1f} MB), {:g} updates a second ({} so far); {} builds, the last {:.0f} ms off "
                     "the main thread ({:.0f}% kept)",
                     grid_->dims[0], grid_->dims[1], grid_->dims[2], kGridMetres * grid_->grids, count * (kFloodWords * 4 + 4 + 24) / 1e6,
                     hz_, updates_, builds_, grid_->ms, 100 * static_cast<double>(grid_->flood->kept) / count);
}

}  // namespace bxbe
