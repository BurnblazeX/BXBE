#include "engine/renderer.h"

#include <SDL3/SDL.h>

#include "engine/gpu.h"
#include "engine/log.h"
#include "engine/module.h"
#include "engine/rendertarget.h"

namespace bxbe {
namespace {

constexpr VkClearColorValue kClear{{0.06f, 0.07f, 0.09f, 1.0f}};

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
  ModuleNeeds needs() const override { return {{"terrain"}}; }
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
};

Renderer::Renderer(ModuleRegistry& modules, RecordFn uiPass)
    : modules_(modules), p_(std::make_unique<Passes>()), uiPass_(uiPass) {
  modules_.add(std::make_unique<TestPatternModule>());
  modules_.add(std::make_unique<TerrainModule>());
  modules_.add(std::make_unique<BoxLightModule>());
  modules_.add(std::make_unique<FieldModule>());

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

  // Over whatever came before: it clears to the sky. Off, nothing is drawn
  // and the pattern's pass (or its clear) is what's seen.
  PassDesc terrain;
  terrain.name = "terrain";
  terrain.module = "terrain";
  terrain.stage = Stage::Offscreen;
  terrain.uses = {{scene_, Access::ColourWrite}};
  terrain.record = [this](VkCommandBuffer cmd, const PassContext& ctx) { terrain_.record(cmd, ctx.extent); };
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

  PassDesc output;
  output.name = "output";
  output.stage = Stage::Swapchain;
  output.uses = {{scene_, Access::FragmentSample}};
  output.record = [this](VkCommandBuffer cmd, const PassContext& ctx) {
    // Into the image, the panel's way up on a phone (the picture turned: output.slang).
    const VkExtent2D image = quarterTurns_ % 2 ? VkExtent2D{ctx.extent.height, ctx.extent.width} : ctx.extent;
    const VkViewport viewport{0, 0, static_cast<float>(image.width), static_cast<float>(image.height), 0, 1};
    const VkRect2D scissor{{0, 0}, image};
    const int32_t turns = quarterTurns_;
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_->output);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_->outputLayout, 0, 1, &p_->outputSet, 0, nullptr);
    vkCmdPushConstants(cmd, p_->outputLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(turns), &turns);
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
  if (!shaders_.init(dev, shaderPaths, std::move(list))) return false;
  cache_.create(dev, gpu.caps, pipelineCacheFile(storeDir, gpu.caps));
  if (!graph_.createGpu(gpu, RenderTarget::kFramesInFlight)) return false;
  if (!terrain_.create(gpu)) return false;
  if (!field_.create(gpu)) return false;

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
  const VkPushConstantRange turnPush{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(int32_t)};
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

  renderPass_ = swapchain.renderPass();
  targetExtent_ = swapchain.extent();
  quarterTurns_ = swapchain.quarterTurns();
  if (!graph_.resize(scaled(targetExtent_), targetExtent_)) return false;
  writeDescriptors();
  shaderGeneration_ = shaders_.generation();
  jobs_ = {[this] { return buildPattern(); }, [this] { return buildOutput(); }, [this] { return buildTerrain(); },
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
  const bool output = buildOutput();
  const bool terrain = buildTerrain();
  const bool field = buildField();
  return pattern && output && terrain && field;
}

bool Renderer::buildTerrain() { return terrain_.buildPipeline(shaders_, cache_); }
bool Renderer::buildField() { return field_.buildPipeline(shaders_, cache_); }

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
  *p_ = Passes{};
  terrain_.destroy();
  field_.destroy();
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

void Renderer::setScene(const World* world, const TerrainFrame& frame) {
  terrain_.setWorld(world);
  TerrainFrame f = frame;
  f.boxLight = f.boxLight && modules_.active("boxlight");
  terrain_.setFrame(f);
  field_.setWorld(world);
  field_.setFrame(f.viewProjection, f.focus);
}

void Renderer::update(bool watchShaders) {
  if (!gpu_) return;
  terrain_.update();
  if (modules_.active("field")) {
    field_.update();
  } else {
    field_.release();
  }
  if (watchShaders) shaders_.poll();
  if (shaders_.generation() != shaderGeneration_) {
    vkDeviceWaitIdle(gpu_->device);
    shaderGeneration_ = shaders_.generation();
    buildPipelines();
  }
}

bool Renderer::reloadShaders() {
  const bool ok = shaders_.reloadAll();
  update(false);
  return ok;
}

void Renderer::recordOffscreen(VkCommandBuffer cmd, uint32_t frame) {
  if (!ready()) return;  // warming up: the progress screen only
  const double time = static_cast<double>(SDL_GetTicksNS() - startNs_) / 1e9;
  graph_.recordOffscreen(cmd, frame, time, modules_);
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
