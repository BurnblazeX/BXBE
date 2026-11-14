#pragma once

// --- The renderer: the frame graph, its passes, shaders and the cache ---
//
// A00//03's frame: the test pattern (a compute pass, the `testpattern`
// module) fills the scene image, the output pass copies it to the screen, and
// the dev UI draws on top. With the module off, the scene is cleared instead.
// Everything GPU-side is made in create() and freed in destroy(), so a tier
// change rebuilds it with the device.
#include <volk.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "engine/framegraph.h"
#include "engine/pipecache.h"
#include "engine/shaders.h"

namespace bxbe {

class Gpu;
class ModuleRegistry;
class RenderTarget;

class Renderer {
 public:
  // Registers the passes, and the modules that own them. `uiPass` records the
  // dev UI, last inside the render pass.
  Renderer(ModuleRegistry& modules, RecordFn uiPass);
  ~Renderer();

  bool create(Gpu& gpu, const RenderTarget& swapchain, const ShaderLibrary::Paths& shaderPaths,
              const std::filesystem::path& storeDir);
  void destroy();

  void swapchainChanged(const RenderTarget& swapchain);  // a resize or a new surface format
  // Once a frame, before recording: shader watching and pipeline rebuilds.
  void update(bool watchShaders);
  bool reloadShaders();

  void recordOffscreen(VkCommandBuffer cmd, uint32_t frame);
  void recordInPass(VkCommandBuffer cmd, uint32_t frame);

  const std::vector<FrameGraph::Timing>& timings() const { return graph_.timings(); }
  bool canReloadShaders() const { return shaders_.canRecompile(); }

 private:
  struct Passes;
  bool buildPipelines();
  void writeDescriptors();

  ModuleRegistry& modules_;
  FrameGraph graph_;
  ImageHandle scene_;
  ShaderLibrary shaders_;
  PipelineCache cache_;
  std::unique_ptr<Passes> p_;
  Gpu* gpu_ = nullptr;
  VkRenderPass renderPass_ = VK_NULL_HANDLE;
  uint64_t shaderGeneration_ = 0;
  uint64_t imageGeneration_ = 0;
  uint64_t startNs_ = 0;
};

}  // namespace bxbe
