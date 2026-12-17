#include "engine/renderer.h"
#include "engine/render/scale_spec.h"

#include "engine/hitch.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cmath>

#include <chrono>
#include <format>

#include "engine/gpu.h"
#include "engine/gpu_zone.h"
#include "engine/log.h"
#include "engine/module.h"
#include "engine/rendertarget.h"

namespace bxbe {
namespace {

constexpr VkClearColorValue kClear{{0.06f, 0.07f, 0.09f, 1.0f}};
// Auto exposure's histogram (shaders/exposure.slang): its bins over log2 luminance.
constexpr int kMeterBins = 128;
constexpr double kMeterLogMin = -16.0, kMeterLogMax = 8.0;

class TestPatternModule : public Module {
 public:
  std::string_view name() const override { return "testpattern"; }
  std::string_view help() const override { return "the test pattern, a compute pass filling the scene"; }
  std::string_view fallback() const override { return "the plain clear colour"; }
  bool onByDefault() const override { return false; }
};

class TerrainModule : public Module {
 public:
  std::string_view name() const override { return "terrain"; }
  std::string_view help() const override { return "the world's blocks, drawn (Tier C; white until the art is in)"; }
  std::string_view fallback() const override { return "no blocks drawn"; }
};

class BoxLightModule : public Module {
 public:
  std::string_view name() const override { return "boxlight"; }
  std::string_view help() const override {
    return "the terrain's sun shadows and sky, worked out per BoxGrid box (0.5 m)";
  }
  std::string_view fallback() const override { return "the sun unshadowed, the sky open"; }
  ModuleNeeds needs() const override { return {{"terrain"}, Tier::C, {}, Tier::C}; }  // Tier B's field replaces it
};

class FloodModule : public Module {
 public:
  std::string_view name() const override { return "flood"; }
  std::string_view help() const override {
    return "Tier C's GI: light passed cell to cell round the player, through openings and off coloured walls (VFFGI's idea)";
  }
  std::string_view fallback() const override { return "no bounce (the sky's floor stands in)"; }
  bool onByDefault() const override { return false; }
  ModuleNeeds needs() const override { return {{"boxlight"}, Tier::C, {}, Tier::C}; }  // Tier B has its own
};

class VoxelAOModule : public Module {
 public:
  std::string_view name() const override { return "voxelao"; }
  std::string_view help() const override { return "the terrain's corners darkened by the Grid cells round them (Tier C)"; }
  std::string_view fallback() const override { return "no ambient occlusion"; }
  ModuleNeeds needs() const override { return {{"terrain"}, Tier::C, {}, Tier::C}; }  // Tier B's GI replaces it
};

class ToneMapModule : public Module {
 public:
  std::string_view name() const override { return "tonemap"; }
  std::string_view help() const override { return "AgX tone mapping and the exposure (WebBXB's, Punchy by default)"; }
  std::string_view fallback() const override { return "the scene as it is"; }
  ModuleNeeds needs() const override { return {{}, Tier::B, {}}; }
};

class AutoExposureModule : public Module {
 public:
  std::string_view name() const override { return "autoexposure"; }
  std::string_view help() const override {
    return "auto exposure: a histogram of the scene's log luminance (the middle counting most), its mean between "
           "two percentiles eased toward middle grey";
  }
  std::string_view fallback() const override { return "the fixed exposure (cvar exposure)"; }
  ModuleNeeds needs() const override { return {{"tonemap"}, Tier::B, {}}; }
};

class FieldModule : public Module {
 public:
  std::string_view name() const override { return "field"; }
  std::string_view help() const override {
    return "Tier B's field: the world as voxels (occupancy in bricks) round the player, what the rays will march";
  }
  std::string_view fallback() const override { return "no field (nothing marches it yet)"; }
  ModuleNeeds needs() const override { return {{"terrain"}, Tier::B, {}}; }
};

class TexelCacheModule : public Module {
 public:
  std::string_view name() const override { return "texelcache"; }
  std::string_view help() const override { return "Tier B's visible-texel table: shade visible texels once per frame"; }
  std::string_view fallback() const override { return "every pixel shaded"; }
  ModuleNeeds needs() const override {
    return {{"terrain"}, Tier::B, {{"fragment storage writes", [](const DeviceCaps& c) { return c.fragmentStoresAndAtomics; }}}};
  }
};

class GIModule : public Module {
 public:
  std::string_view name() const override { return "gi"; }
  std::string_view help() const override {
    return "Tier B's bounce: a surface cache of Grid faces lit through the field, its rays reading the texel cache";
  }
  std::string_view fallback() const override { return "no bounce (the sky's floor stands in)"; }
  ModuleNeeds needs() const override { return {{"texelcache", "fieldsun"}, Tier::B, {}}; }
};

class FieldSunModule : public Module {
 public:
  std::string_view name() const override { return "fieldsun"; }
  std::string_view help() const override {
    return "Tier B's sun shadows: marched through the field at each texel, soft over the sun's disc";
  }
  std::string_view fallback() const override { return "the box light's sun"; }
  ModuleNeeds needs() const override { return {{"field"}, Tier::B, {}}; }
};

class RtModule : public Module {
 public:
  std::string_view name() const override { return "rt"; }
  std::string_view help() const override {
    return "Tier A: the field's hard rays as ray queries on the RT cores (the field's faces as triangles, a BLAS a tile group)";
  }
  std::string_view fallback() const override { return "the field's march (Tier B's)"; }
  ModuleNeeds needs() const override {
    return {{"field"}, Tier::A, {{"ray queries", [](const DeviceCaps& c) { return c.rayQuery && c.accelerationStructure; }}}};
  }
};

class PbrModule : public Module {
 public:
  std::string_view name() const override { return "pbr"; }
  std::string_view help() const override {
    return "Tier B's PBR (WebBXB's LabPBR): the art's normal maps, GGX highlights, metals and reflections through the field";
  }
  std::string_view fallback() const override { return "flat faces in the unlit art, no highlights"; }
  ModuleNeeds needs() const override { return {{"fieldsun"}, Tier::B, {}}; }
};

struct PushConstants {
  float time;
  uint32_t width;
  uint32_t height;
};

}  // namespace

// The Vulkan objects behind the two passes.
struct Renderer::Passes {
  VkDescriptorPool pool = VK_NULL_HANDLE;

  VkDescriptorSetLayout patternSetLayout = VK_NULL_HANDLE;
  VkPipelineLayout patternLayout = VK_NULL_HANDLE;
  VkPipeline pattern = VK_NULL_HANDLE;
  VkDescriptorSet patternSet = VK_NULL_HANDLE;

  VkDescriptorSetLayout outputSetLayout = VK_NULL_HANDLE;
  VkPipelineLayout outputLayout = VK_NULL_HANDLE;
  VkPipeline output = VK_NULL_HANDLE;
  VkDescriptorSet outputSet = VK_NULL_HANDLE;
  VkSampler nearest = VK_NULL_HANDLE;

  // Auto exposure's meter: the scene (storage image) and a host-visible sum per frame slot.
  VkDescriptorSetLayout meterSetLayout = VK_NULL_HANDLE;
  VkPipelineLayout meterLayout = VK_NULL_HANDLE;
  VkPipeline meter = VK_NULL_HANDLE;
  VkDescriptorPool meterPool = VK_NULL_HANDLE;
  VkDescriptorSet meterSet = VK_NULL_HANDLE;
  VkBuffer meterBuffer = VK_NULL_HANDLE;
  VmaAllocation meterMemory = VK_NULL_HANDLE;
  uint32_t* meterWords = nullptr;
};

Renderer::Renderer(ModuleRegistry& modules, RecordFn uiPass)
    : modules_(modules), p_(std::make_unique<Passes>()), uiPass_(uiPass) {
  modules_.add(std::make_unique<TestPatternModule>());
  modules_.add(std::make_unique<TerrainModule>());
  modules_.add(std::make_unique<BoxLightModule>());
  modules_.add(std::make_unique<FloodModule>());
  modules_.add(std::make_unique<VoxelAOModule>());
  modules_.add(std::make_unique<FieldModule>());
  modules_.add(std::make_unique<FieldSunModule>());
  modules_.add(std::make_unique<RtModule>());
  modules_.add(std::make_unique<TexelCacheModule>());
  modules_.add(std::make_unique<GIModule>());
  modules_.add(std::make_unique<PbrModule>());
  modules_.add(std::make_unique<ToneMapModule>());
  modules_.add(std::make_unique<AutoExposureModule>());

  scene_ = graph_.addImage("scene", VK_FORMAT_R16G16B16A16_SFLOAT,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);

  PassDesc pattern;
  pattern.name = "testpattern";
  pattern.module = "testpattern";
  pattern.stage = Stage::Offscreen;
  pattern.uses = {{scene_, Access::ComputeWrite}};
  pattern.record = [this](VkCommandBuffer cmd, const PassContext& ctx) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_->pattern);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_->patternLayout, 0, 1, &p_->patternSet, 0, nullptr);
    const PushConstants pc{static_cast<float>(ctx.time), ctx.extent.width, ctx.extent.height};
    vkCmdPushConstants(cmd, p_->patternLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (ctx.extent.width + 7) / 8, (ctx.extent.height + 7) / 8, 1);
  };
  pattern.fallbackUses = {{scene_, Access::TransferWrite}};
  pattern.fallback = [this](VkCommandBuffer cmd, const PassContext&) {
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, graph_.image(scene_), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &kClear, 1, &range);
  };
  // Only when nothing else fills the scene: the terrain clears it itself (it
  // cost 2 ms a frame on a phone).
  pattern.fallbackWhen = [this] { return !modules_.active("terrain"); };
  graph_.addPass(std::move(pattern));

  // The world (TerrainPass), as passes in this order. The graph syncs the
  // texel cache's buffers (its table, pixel slots and lists, one resource)
  // and the rigs' light between them; each pass's own barriers stay inside it.
  // Off, nothing is drawn and the pattern's pass (or its clear) is what's seen.
  const ResourceHandle cache = graph_.addResource("texel cache");
  const ResourceHandle rigLight = graph_.addResource("rig light");
  auto world = [&](const char* name, std::function<void(VkCommandBuffer, const PassContext&)> record,
                   std::function<bool()> when = {}, Syncs syncs = {}, bool beside = false) {
    PassDesc p;
    p.name = name;
    p.module = "terrain";
    p.stage = Stage::Offscreen;
    p.record = std::move(record);
    p.when = std::move(when);
    p.syncs = std::move(syncs);
    p.beside = beside;
    graph_.addPass(std::move(p));
  };
  world("rt build", [this](VkCommandBuffer cmd, const PassContext&) {  // Tier A: the scene's builds, before anything reads it
    terrain_.recordBegin(cmd);  // the world's frame begins here (its sets' copies, step timers)
    if (gpu_ && gpu_->rayQuery) rt_.record(cmd);
  });
  world("sun map", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.recordSunMap(cmd); });
  world("art uploads", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.recordArtUploads(cmd); });
  world("world light", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.recordLight(cmd); });
  world("leaves and smoke", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.recordLeavesSmoke(cmd); });
  world("room", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.recordRoomPass(cmd); });
  world("cards", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.recordCards(cmd); });
  world("frame", [this](VkCommandBuffer cmd, const PassContext& ctx) { terrain_.recordFrame(cmd, ctx.extent); });
  world("rig light", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.recordRigLightPass(cmd); },
        [this] { return terrain_.drawing() && !raysAside(); }, {{rigLight, sync::computeWrite}});
  const auto cached = [this] { return terrain_.texels().runs(); };
  const auto field = [this] { return terrain_.texels().fieldRuns(); };
  // The rays: here only without a compute queue (recordOffscreen records them as its job).
  const auto inFrame = [this] { return terrain_.texels().fieldRuns() && !raysAside(); };
  world("texel keys", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordKeys(cmd); }, cached);
  world("texel insert", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordInsert(cmd); }, cached,
        {{cache, sync::computeWrite}});
  world("texel shade", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordShade(cmd); }, cached,
        {{cache, sync::fragmentWrite}});
  world("texel lists", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordLists(cmd); }, field,
        {{cache, sync::computeWrite}});
  // The rays: each its own words of a slot, beside each other (shared); the
  // reflections and glass's trace read what they hit where it was last frame.
  const Syncs rays{{cache, sync::computeIndirect}};
  // The rig light's wait where it's read, though it splits the run: in the
  // run's first barrier instead it was 0.2-1 ms slower (Tier B, 1440p).
  const Syncs raysRig{{cache, sync::computeIndirect}, {rigLight, sync::computeRead}};
  world("texel sun", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordSun(cmd); }, inFrame, rays);
  world("texel sky", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordSky(cmd); }, inFrame, rays);
  world("texel lamps", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordLamps(cmd); }, inFrame, rays);
  world("texel glass lamps", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordGlassLamps(cmd); }, inFrame,
        rays);
  world("texel reflections", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordReflect(cmd); }, inFrame,
        raysRig);
  world("texel glass", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordGlass(cmd); }, inFrame, raysRig);
  world("texel blend", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordBlend(cmd); }, field,
        {{cache, sync::computeIndirectWrite}});
  // GI beside the main pass: the graph puts the main pass's barriers in before it.
  world("gi", [this](VkCommandBuffer cmd, const PassContext&) { terrain_.texels().recordGi(cmd); }, inFrame,
        {{cache, sync::computeRead}, {rigLight, sync::computeRead}}, true);
  PassDesc terrain;
  terrain.name = "terrain";
  terrain.module = "terrain";
  terrain.stage = Stage::Offscreen;
  terrain.uses = {{scene_, Access::ColourWrite}};
  terrain.syncs = {{cache, sync::drawRead}, {rigLight, sync::drawRead}};
  terrain.record = [this](VkCommandBuffer cmd, const PassContext& ctx) { terrain_.recordDraw(cmd, ctx.extent); };
  graph_.addPass(std::move(terrain));

  // The field's debug view, over the terrain, only while it's on.
  PassDesc fieldView;
  fieldView.name = "field view";
  fieldView.module = "field";
  fieldView.stage = Stage::Offscreen;
  fieldView.uses = {{scene_, Access::ComputeReadWrite}};
  fieldView.record = [this](VkCommandBuffer cmd, const PassContext& ctx) { field_.record(cmd, ctx.extent); };
  fieldView.when = [this] { return field_.viewing(); };
  graph_.addPass(std::move(fieldView));

  // Auto exposure's meter (shaders/exposure.slang): this frame slot's histogram, read when it comes round.
  PassDesc meter;
  meter.name = "exposure meter";
  meter.module = "autoexposure";
  meter.stage = Stage::Offscreen;
  meter.uses = {{scene_, Access::ComputeRead}};
  meter.record = [this](VkCommandBuffer cmd, const PassContext& ctx) {
    if (!p_->meter || !p_->meterBuffer) return;
    vkCmdFillBuffer(cmd, p_->meterBuffer, ctx.frame * kMeterBins * 4ull, kMeterBins * 4ull, 0u);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                         nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_->meter);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_->meterLayout, 0, 1, &p_->meterSet, 0, nullptr);
    const uint32_t push[4] = {ctx.extent.width, ctx.extent.height, ctx.frame, 0};
    vkCmdPushConstants(cmd, p_->meterLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, push);
    vkCmdDispatch(cmd, (ctx.extent.width / 4 + 15) / 16, (ctx.extent.height / 4 + 15) / 16, 1);  // a pixel a 4 x 4 block
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                         nullptr);
    meterPending_[ctx.frame] = true;
  };
  graph_.addPass(std::move(meter));

  PassDesc output;
  output.name = "output";
  output.stage = Stage::Swapchain;
  output.uses = {{scene_, Access::FragmentSample}};
  output.record = [this](VkCommandBuffer cmd, const PassContext& ctx) {
    // Into the image, the panel's way up on a phone (the picture turned: output.slang).
    const VkExtent2D image = quarterTurns_ % 2 ? VkExtent2D{ctx.extent.height, ctx.extent.width} : ctx.extent;
    const VkViewport viewport{0, 0, static_cast<float>(image.width), static_cast<float>(image.height), 0, 1};
    const VkRect2D scissor{{0, 0}, image};
    // The tone map (shaders/output.slang): Tier B and up; Tier C as it is.
    struct {
      int32_t turns, mode;
      float exposure, power, saturation;
    } push{quarterTurns_, modules_.active("tonemap") ? 1 : 0, static_cast<float>(std::exp2(exposureEV_)),
           static_cast<float>(agxPower_), static_cast<float>(agxSaturation_)};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_->output);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_->outputLayout, 0, 1, &p_->outputSet, 0, nullptr);
    vkCmdPushConstants(cmd, p_->outputLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof push, &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);
  };
  graph_.addPass(std::move(output));

  PassDesc ui;
  ui.name = "devui";
  ui.stage = Stage::Swapchain;
  ui.record = [ui = std::move(uiPass)](VkCommandBuffer cmd, const PassContext& ctx) { ui(cmd, ctx); };
  graph_.addPass(std::move(ui));
}

Renderer::~Renderer() = default;

bool Renderer::create(Gpu& gpu, const RenderTarget& swapchain, const ShaderLibrary::Paths& shaderPaths,
                      const std::filesystem::path& storeDir) {
  gpu_ = &gpu;
  VkDevice dev = gpu.device;
  startNs_ = startNs_ ? startNs_ : SDL_GetTicksNS();

  std::string listError;
  std::vector<ShaderEntry> list = readShaderList(shaderPaths.spirvDir / "shaders.list", &listError);
  if (list.empty()) {
    log::error("shaders: {}", listError.empty() ? "the list is empty" : listError);
    return false;
  }
  if (!shaders_.init(dev, shaderPaths, std::move(list), gpu.rayQuery)) return false;
  shaders_.setTwins(modules_.active("rt"));
  cache_.create(dev, gpu.caps, pipelineCacheFile(storeDir, gpu.caps));
  if (!graph_.createGpu(gpu, RenderTarget::kFramesInFlight)) return false;
  if (!terrain_.create(gpu)) return false;
  if (!field_.create(gpu)) return false;
  if (gpu.rayQuery) {
    if (!rt_.create(gpu)) return false;
    rtTlasGeneration_ = rt_.tlasGeneration();
    terrain_.setScene(rt_.tlas());
    field_.setScene(rt_.tlas());
  }

  // Layouts, the sampler and the descriptor sets; pipelines come after.
  VkDescriptorSetLayoutBinding storage{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dsl.bindingCount = 1;
  dsl.pBindings = &storage;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &p_->patternSetLayout) != VK_SUCCESS) return false;
  VkDescriptorSetLayoutBinding sampled{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                                       nullptr};
  dsl.pBindings = &sampled;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &p_->outputSetLayout) != VK_SUCCESS) return false;

  const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &p_->patternSetLayout;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &push;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &p_->patternLayout) != VK_SUCCESS) return false;
  pl.pSetLayouts = &p_->outputSetLayout;
  const VkPushConstantRange turnPush{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 5 * sizeof(int32_t)};
  pl.pPushConstantRanges = &turnPush;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &p_->outputLayout) != VK_SUCCESS) return false;

  VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  si.magFilter = VK_FILTER_NEAREST;
  si.minFilter = VK_FILTER_NEAREST;
  si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (vkCreateSampler(dev, &si, nullptr, &p_->nearest) != VK_SUCCESS) return false;

  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
                                        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = 2;
  dp.poolSizeCount = 2;
  dp.pPoolSizes = sizes;
  if (vkCreateDescriptorPool(dev, &dp, nullptr, &p_->pool) != VK_SUCCESS) return false;
  const VkDescriptorSetLayout layouts[] = {p_->patternSetLayout, p_->outputSetLayout};
  VkDescriptorSet sets[2];
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = p_->pool;
  da.descriptorSetCount = 2;
  da.pSetLayouts = layouts;
  if (vkAllocateDescriptorSets(dev, &da, sets) != VK_SUCCESS) return false;
  p_->patternSet = sets[0];
  p_->outputSet = sets[1];

  if (!createMeter()) return false;
  renderPass_ = swapchain.renderPass();
  targetExtent_ = swapchain.extent();
  quarterTurns_ = swapchain.quarterTurns();
  if (!graph_.resize(scaled(targetExtent_), targetExtent_)) return false;
  writeDescriptors();
  shaderGeneration_ = shaders_.generation();
  jobs_ = {[this] { return buildPattern(); }, [this] { return buildOutput(); }, [this] { return buildMeter(); },
           [this] { return buildTerrain(); },
           [this] { return buildField(); }};
  warmed_ = 0;
  if (!cache_.warm()) {
    log::info("pipelines: building {} for this GPU (first launch or a new driver)", jobs_.size());
    return true;
  }
  while (!ready()) {
    if (!warmupStep()) return false;
  }
  return true;
}

bool Renderer::buildPipelines() {
  const bool pattern = buildPattern();
  const bool output = buildOutput() && buildMeter();
  const bool terrain = buildTerrain();
  const bool field = buildField();
  return pattern && output && terrain && field;
}

bool Renderer::buildTerrain() { return terrain_.buildPipeline(shaders_, cache_); }
bool Renderer::buildField() { return field_.buildPipeline(shaders_, cache_); }

std::string Renderer::rtSummary() const {
  if (!gpu_ || !gpu_->rayQuery) return "rt: Tier A only (this device or tier has no ray queries)";
  return std::format("{}; {}", rt_.summary(), modules_.active("rt") ? "on" : "off (the field's march)");
}

// Each pipeline is built beside the old one; one that fails to build (a bad
// hot-reloaded shader) leaves the old one running.
bool Renderer::buildPattern() {
  VkDevice dev = gpu_->device;
  VkPipeline pattern = VK_NULL_HANDLE;
  VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cp.stage.module = shaders_.module("testpattern");
  cp.stage.pName = "main";
  cp.layout = p_->patternLayout;
  if (vkCreateComputePipelines(dev, cache_.handle(), 1, &cp, nullptr, &pattern) != VK_SUCCESS) {
    log::error("the test pattern's pipeline didn't build");
    return p_->pattern != VK_NULL_HANDLE;
  }
  if (p_->pattern) vkDestroyPipeline(dev, p_->pattern, nullptr);
  p_->pattern = pattern;
  return true;
}

bool Renderer::buildOutput() {
  VkDevice dev = gpu_->device;
  VkPipeline output = VK_NULL_HANDLE;
  VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                               {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = shaders_.module("output.vert");
  stages[0].pName = "main";
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = shaders_.module("output.frag");
  stages[1].pName = "main";
  VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport.viewportCount = 1;
  viewport.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.cullMode = VK_CULL_MODE_NONE;
  raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  raster.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState attachment{};
  attachment.colorWriteMask =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  blend.attachmentCount = 1;
  blend.pAttachments = &attachment;
  const VkDynamicState dynamics[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = 2;
  dynamic.pDynamicStates = dynamics;

  VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  gp.stageCount = 2;
  gp.pStages = stages;
  gp.pVertexInputState = &vertexInput;
  gp.pInputAssemblyState = &assembly;
  gp.pViewportState = &viewport;
  gp.pRasterizationState = &raster;
  gp.pMultisampleState = &multisample;
  gp.pColorBlendState = &blend;
  gp.pDynamicState = &dynamic;
  gp.layout = p_->outputLayout;
  gp.renderPass = renderPass_;
  gp.subpass = 0;
  if (vkCreateGraphicsPipelines(dev, cache_.handle(), 1, &gp, nullptr, &output) != VK_SUCCESS) {
    log::error("the output pass's pipeline didn't build");
    return p_->output != VK_NULL_HANDLE;
  }
  if (p_->output) vkDestroyPipeline(dev, p_->output, nullptr);
  p_->output = output;
  return true;
}

// --- Warm-up: building the pipelines (plan 2.0) ---
//
// With a usable cache the driver has done this before and it's quick: all of
// them are built in create(). Without one (the first launch, a new driver)
// they're built one a frame, behind the progress screen, and the cache is
// saved the moment they're done.
bool Renderer::warmupStep() {
  if (ready()) return true;
  // A rebuild (`warmup`) replaces pipelines the last frames may still be
  // using; frames during the warm-up use none, so one wait at the start does.
  if (warmed_ == 0) vkDeviceWaitIdle(gpu_->device);
  const bool ok = jobs_[warmed_]();
  if (warmupDelayMs_ > 0) SDL_Delay(static_cast<uint32_t>(warmupDelayMs_));
  ++warmed_;
  if (ready()) {
    cache_.save();
    log::info("pipelines: {} built, cache saved", jobs_.size());
  }
  return ok;
}

void Renderer::restartWarmup() {
  warmed_ = 0;
  log::info("pipelines: rebuilding {} behind the progress screen", jobs_.size());
}

void Renderer::writeDescriptors() {
  VkDescriptorImageInfo storage{VK_NULL_HANDLE, graph_.view(scene_), VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorImageInfo sampled{p_->nearest, graph_.view(scene_), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  writes[0].dstSet = p_->patternSet;
  writes[0].descriptorCount = 1;
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  writes[0].pImageInfo = &storage;
  writes[1].dstSet = p_->outputSet;
  writes[1].descriptorCount = 1;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[1].pImageInfo = &sampled;
  vkUpdateDescriptorSets(gpu_->device, 2, writes, 0, nullptr);
  terrain_.resize(graph_.extent(), graph_.view(scene_));
  field_.resize(graph_.view(scene_));
  if (p_->meterSet) {
    const VkDescriptorImageInfo image{VK_NULL_HANDLE, graph_.view(scene_), VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = p_->meterSet;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w.pImageInfo = &image;
    vkUpdateDescriptorSets(gpu_->device, 1, &w, 0, nullptr);
  }
  imageGeneration_ = graph_.imageGeneration();
}

void Renderer::destroy() {
  if (!gpu_) return;
  VkDevice dev = gpu_->device;
  vkDeviceWaitIdle(dev);
  cache_.save();
  if (p_->pattern) vkDestroyPipeline(dev, p_->pattern, nullptr);
  if (p_->output) vkDestroyPipeline(dev, p_->output, nullptr);
  if (p_->patternLayout) vkDestroyPipelineLayout(dev, p_->patternLayout, nullptr);
  if (p_->outputLayout) vkDestroyPipelineLayout(dev, p_->outputLayout, nullptr);
  if (p_->patternSetLayout) vkDestroyDescriptorSetLayout(dev, p_->patternSetLayout, nullptr);
  if (p_->outputSetLayout) vkDestroyDescriptorSetLayout(dev, p_->outputSetLayout, nullptr);
  if (p_->pool) vkDestroyDescriptorPool(dev, p_->pool, nullptr);
  if (p_->nearest) vkDestroySampler(dev, p_->nearest, nullptr);
  if (p_->meter) vkDestroyPipeline(dev, p_->meter, nullptr);
  if (p_->meterLayout) vkDestroyPipelineLayout(dev, p_->meterLayout, nullptr);
  if (p_->meterSetLayout) vkDestroyDescriptorSetLayout(dev, p_->meterSetLayout, nullptr);
  if (p_->meterPool) vkDestroyDescriptorPool(dev, p_->meterPool, nullptr);
  if (p_->meterBuffer) vmaDestroyBuffer(gpu_->allocator, p_->meterBuffer, p_->meterMemory);
  *p_ = Passes{};
  terrain_.destroy();
  field_.destroy();
  rt_.destroy();
  graph_.destroyGpu();
  cache_.destroy();
  shaders_.destroy();
  gpu_ = nullptr;
}

VkExtent2D Renderer::scaled(VkExtent2D target) const {
  auto side = [&](uint32_t v) { return std::max(1u, static_cast<uint32_t>(std::lround(v * renderScale_))); };
  return {side(target.width), side(target.height)};
}

void Renderer::setRenderScale(double scale) {
  renderScale_ = std::clamp(scale, 0.25, 1.0);
  if (!gpu_ || !targetExtent_.width) return;
  vkDeviceWaitIdle(gpu_->device);  // the old scene image may be in a frame in flight
  graph_.resize(scaled(targetExtent_), targetExtent_);
  if (graph_.imageGeneration() != imageGeneration_) writeDescriptors();
}

void Renderer::swapchainChanged(const RenderTarget& swapchain) {
  if (!gpu_) return;
  targetExtent_ = swapchain.extent();
  quarterTurns_ = swapchain.quarterTurns();
  graph_.resize(scaled(targetExtent_), targetExtent_);
  if (graph_.imageGeneration() != imageGeneration_) writeDescriptors();
  if (swapchain.renderPass() != renderPass_) {
    vkDeviceWaitIdle(gpu_->device);
    renderPass_ = swapchain.renderPass();
    buildPipelines();
  }
}

void Renderer::noteFrameMs(double ms) {
  if (!(ms > 0) || ms > 1000) return;
  frameMsLast_ = ms;
  frameMsEased_ = frameMsEased_ <= 0 ? ms : frameMsEased_ + (ms - frameMsEased_) * 0.02;
  int s = giSlices_;
  const double every = raysAside() && lightMsEased_ > 0 ? lightMsEased_ : frameMsEased_;  // how often the rays run
  const double hz = giHz_ >= 0 ? giHz_ : raysHardware() ? kGiHzHardware : kGiHzSoftware;
  if (hz > 0 && every > 0) {
    // The slices that keep an entry's updates near giHz_ a second, with a
    // quarter slice of hysteresis so a frame rate near a step doesn't flip it.
    const double ideal = 1000.0 / (every * hz);
    s = giSlicesNow_;
    if (ideal >= s + 1.0 || ideal < s - 0.25) s = static_cast<int>(ideal);
    s = std::clamp(s, giSlices_, std::max(giSlices_, kGiMaxSlices));
  }
  giSlicesNow_ = s;
}

void Renderer::setScene(const World* world, const TerrainFrame& frame) {
  terrain_.setWorld(world);
  TerrainFrame f = frame;
  f.boxLight = f.boxLight && modules_.active("boxlight");
  f.voxelAO = modules_.active("voxelao");
  f.gi = modules_.active("gi");
  f.dt = exposure_.step > 0 ? exposure_.step : std::clamp(frameMsLast_ / 1000, 0.0, 0.25);
  f.giStrength = giStrength_, f.giFloor = giFloor_, f.giSlices = giSlicesNow_, f.giView = giView_, f.giLevelPx = giLevelPx_, f.giCascades = giCascades_;
  f.pbr = modules_.active("pbr");
  f.pbrView = pbrView_;
  f.glassView = glassDebugView_;
  terrain_.setFrame(f);
  field_.setWorld(world);
  field_.setFrame(f.viewProjection, f.focus);
}

void Renderer::update(bool watchShaders) {
  if (!gpu_) return;
  terrain_.setTexelCache(modules_.active("texelcache"));
  terrain_.setNoBoxLight(modules_.active("fieldsun"));
  terrain_.setFlood(modules_.active("flood"));
  {
    HITCH_SCOPE("terrain: update");
    terrain_.update();
  }
  // Tier A's shaders hold no march (fieldcommon.slang): with `rt 0` the plain ones are loaded.
  field_.setRt(gpu_->rayQuery && modules_.active("rt"));
  shaders_.setTwins(modules_.active("rt"));
  if (modules_.active("field")) {
    HITCH_SCOPE("field: update");
    field_.update();
  } else {
    field_.release();
  }
  if (gpu_->rayQuery) {  // Tier A: the scene follows the field; a new TLAS goes into the sets now
    if (RtChange c = field_.takeRt(); !c.empty()) rt_.apply(std::move(c));
    if (rt_.tlasGeneration() != rtTlasGeneration_) {
      rtTlasGeneration_ = rt_.tlasGeneration();
      terrain_.setScene(rt_.tlas());
      field_.setScene(rt_.tlas());
    }
  }
  const bool fieldSun = modules_.active("fieldsun") && field_.tilesBuffer();
  terrain_.setField(fieldSun ? field_.tilesBuffer() : VK_NULL_HANDLE, fieldSun ? field_.bricksBuffer() : VK_NULL_HANDLE);
  terrain_.setFieldChanges(field_.changes());
  if (fieldSun) {
    if (const auto box = field_.box()) terrain_.setFieldBox(*box);  // never waits for an edit's thread
  }
  const FieldPass::Edits edits = field_.takeEdits();
  terrain_.texels().addFieldEdits(edits.whole, edits.boxes);
  if (watchShaders) shaders_.poll();
  if (shaders_.generation() != shaderGeneration_) {
    vkDeviceWaitIdle(gpu_->device);
    shaderGeneration_ = shaders_.generation();
    buildPipelines();
  }
}

void Renderer::setTexelQuality(int block) {
  if (texelBlockSetting() == block) return;
  texelBlockSetting() = block;
  shaders_.touch();
}

bool Renderer::reloadShaders() {
  const bool ok = shaders_.reloadAll();
  update(false);
  return ok;
}

// The mean log2 luminance of a histogram (shaders/exposure.slang's bins)
// between two percentiles of its weight: the darkest low and brightest
// 1 - high left out. NaN when it's empty.
static double meterMean(const uint32_t* bins, double low, double high) {
  double total = 0;
  for (int b = 0; b < kMeterBins; ++b) total += bins[b];
  if (total <= 0) return std::nan("");
  const double from = total * std::clamp(low, 0.0, 1.0), to = total * std::clamp(std::max(high, low + 0.01), 0.0, 1.0);
  double at = 0, sum = 0, weight = 0;
  for (int b = 0; b < kMeterBins; ++b) {
    const double take = std::max(0.0, std::min(at + bins[b], to) - std::max(at, from));
    sum += take * (kMeterLogMin + (b + 0.5) * (kMeterLogMax - kMeterLogMin) / kMeterBins);
    weight += take;
    at += bins[b];
  }
  return weight > 0 ? sum / weight : std::nan("");
}

// Auto exposure (WebBXB core/exposure.js, metered by a histogram): this
// slot's meter from its last use (its fence has passed), the target EV, and
// the ease toward it (headless: a fixed step a frame, so a run is the same each time).
void Renderer::updateExposure(uint32_t frame) {
  const uint64_t now = SDL_GetTicksNS();
  const double dt = exposure_.step > 0 ? exposure_.step : exposureAt_ ? static_cast<double>(now - exposureAt_) / 1e9 : 0.0;
  exposureAt_ = now;
  if (!modules_.active("autoexposure") || !p_->meterWords) {
    exposureEV_ = exposure_.fixed;
    return;
  }
  if (frame < meterPending_.size() && meterPending_[frame]) {
    meterPending_[frame] = false;
    vmaInvalidateAllocation(gpu_->allocator, p_->meterMemory, 0, VK_WHOLE_SIZE);
    const double meanLog2 = meterMean(p_->meterWords + static_cast<size_t>(frame) * kMeterBins, exposure_.low, exposure_.high);
    if (!std::isnan(meanLog2)) {
      meteredLog2_ = meanLog2;
      double ev = std::log2(0.18) - meanLog2 + exposure_.bias;
      if (ev > exposure_.anchor) ev = exposure_.anchor + (ev - exposure_.anchor) * exposure_.adapt;
      exposureTarget_ = std::clamp(ev, exposure_.minEV, exposure_.maxEV);
      metered_ = true;
    }
  }
  if (!metered_) {
    exposureEV_ = exposure_.fixed;
    return;
  }
  const double tau = exposureTarget_ > exposureEV_ ? exposure_.brighten : exposure_.darken;
  exposureEV_ = tau > 0 ? exposureEV_ + (exposureTarget_ - exposureEV_) * (1 - std::exp(-std::max(0.0, dt) / tau))
                        : exposureTarget_;
}

std::string Renderer::exposureSummary() const {
  if (!modules_.active("autoexposure")) return std::format("auto exposure: off (`autoexposure 1`); the exposure {:+.2f} EV", exposureEV_);
  if (!metered_) return std::format("auto exposure: metering (the exposure {:+.2f} EV till then)", exposureEV_);
  const double full = std::log2(0.18) - meteredLog2_ + exposure_.bias;
  return std::format("auto exposure: {:+.2f} EV, easing to {:+.2f} (in full {:+.2f}: past {:+.1f} it takes {:.0f}% of the rest; the "
                     "scene's mean log2 luminance {:.2f} between its {:.0f}% and {:.0f}%, bias {:+.2f}, {:+.1f} to {:+.1f})",
                     exposureEV_, exposureTarget_, full, exposure_.anchor, exposure_.adapt * 100, meteredLog2_, exposure_.low * 100,
                     exposure_.high * 100, exposure_.bias, exposure_.minEV, exposure_.maxEV);
}

bool Renderer::createMeter() {
  VkDevice dev = gpu_->device;
  const VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                             {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
  VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dsl.bindingCount = 2;
  dsl.pBindings = b;
  if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &p_->meterSetLayout) != VK_SUCCESS) return false;
  const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &p_->meterSetLayout;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &push;
  if (vkCreatePipelineLayout(dev, &pl, nullptr, &p_->meterLayout) != VK_SUCCESS) return false;
  const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = 1;
  dp.poolSizeCount = 2;
  dp.pPoolSizes = sizes;
  if (vkCreateDescriptorPool(dev, &dp, nullptr, &p_->meterPool) != VK_SUCCESS) return false;
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  da.descriptorPool = p_->meterPool;
  da.descriptorSetCount = 1;
  da.pSetLayouts = &p_->meterSetLayout;
  if (vkAllocateDescriptorSets(dev, &da, &p_->meterSet) != VK_SUCCESS) return false;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = kMeterBins * 4ull * RenderTarget::kFramesInFlight;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_AUTO;
  ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo info{};
  if (vmaCreateBuffer(gpu_->allocator, &bi, &ai, &p_->meterBuffer, &p_->meterMemory, &info) != VK_SUCCESS) return false;
  p_->meterWords = static_cast<uint32_t*>(info.pMappedData);
  meterPending_.assign(RenderTarget::kFramesInFlight, false);
  const VkDescriptorBufferInfo buffer{p_->meterBuffer, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  w.dstSet = p_->meterSet;
  w.dstBinding = 1;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  w.pBufferInfo = &buffer;
  vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
  return true;
}

bool Renderer::buildMeter() {
  VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cp.stage.module = shaders_.module("exposure.meter");
  cp.stage.pName = "main";
  cp.layout = p_->meterLayout;
  VkPipeline built = VK_NULL_HANDLE;
  if (!cp.stage.module || vkCreateComputePipelines(gpu_->device, cache_.handle(), 1, &cp, nullptr, &built) != VK_SUCCESS) {
    log::error("the exposure meter's pipeline didn't build");
    return p_->meter != VK_NULL_HANDLE;
  }
  if (p_->meter) vkDestroyPipeline(gpu_->device, p_->meter, nullptr);
  p_->meter = built;
  return true;
}

// Tier B and A: whether the rays run on the GPU's compute queue, beside the frames.
bool Renderer::raysHardware() const { return gpu_ && gpu_->rayQuery && modules_.active("rt"); }

// Tier A's rays are short enough for the frame: a job of them waits behind the drawing (5-12 ms for
// 1-2 ms of rays), and what they show (a reflection above all) slid behind whatever moved.
bool Renderer::raysAside() const { return gpu_ && gpu_->async.ready() && (raysHardware() ? asyncRaysHardware_ : asyncRays_); }

void Renderer::recordOffscreen(VkCommandBuffer cmd, uint32_t frame) {
  if (gpu_) gpu_->retire.tick();  // a frame begun: what's retired long enough freed
  if (!ready()) return;  // warming up: the progress screen only
  updateExposure(frame);
  const double time = static_cast<double>(SDL_GetTicksNS() - startNs_) / 1e9;
  // The rays: a job beside the frames, a new one once the last has ended.
  const bool aside = raysAside();
  if (gpu_) aside ? gpu_->async.frame() : gpu_->async.wait();
  bool lighting = !aside || gpu_->async.idle();
  const double hz = lightHz_ >= 0 ? lightHz_ : texelBlockSetting() == 1 ? 0.0 : texelBlockSetting() == 2 ? 120.0 : 90.0;
  if (aside && lighting) {
    const double since = (time - lightAt_) * 1000;
    lighting = hz <= 0 || since >= 1000 / hz || since < 0;
    if (lighting) {
      if (since > 0 && since < 1000) lightMsEased_ = lightMsEased_ <= 0 ? since : lightMsEased_ + (since - lightMsEased_) * 0.04;
      lightAt_ = time;
    }
  }
  terrain_.setRays(aside, lighting, hz > 0 && texelBlockSetting() > 1);
  graph_.recordOffscreen(cmd, frame, time, modules_);
  if (aside && lighting && modules_.active("terrain") && terrain_.texels().fieldRuns()) {
    if (VkCommandBuffer job = gpu_->async.begin()) {
      GpuZonesOff off;
      terrain_.recordRays(cmd, job);
    }
  }
}

void Renderer::recordInPass(VkCommandBuffer cmd, uint32_t frame) {
  if (!ready()) {
    uiPass_(cmd, PassContext{graph_.targetExtent(), 0.0, frame});
    return;
  }
  const double time = static_cast<double>(SDL_GetTicksNS() - startNs_) / 1e9;
  graph_.recordSwapchain(cmd, frame, time);
}

void Renderer::recordAfterPass(VkCommandBuffer cmd, uint32_t frame) { graph_.recordAfterSwapchain(cmd, frame); }

}  // namespace bxbe
