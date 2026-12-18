#pragma once

// --- The renderer: the frame graph, its passes, shaders and the cache ---
//
// The frame: the terrain (the `terrain` module, render/terrain.h) draws the
// world into the scene image, the field's debug view (the `field` module,
// Tier B, render/field_pass.h) marches over it when it's on, the output pass
// copies it to the screen, and the dev UI draws on top. The test pattern (a compute pass, the
// `testpattern` module, off by default) can fill the scene instead; with
// both off, the scene is cleared.
// Everything GPU-side is made in create() and freed in destroy(), so a tier
// change rebuilds it with the device.
#include <volk.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "engine/framegraph.h"
#include "engine/mat.h"
#include "engine/render/field_pass.h"
#include "engine/render/rt_pass.h"
#include "engine/render/terrain.h"
#include "engine/pipecache.h"
#include "engine/shaders.h"

namespace bxbe {

class Gpu;
class ModuleRegistry;
class RenderTarget;
class SmokeClouds;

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
  // The scene drawn at this fraction of the picture's size a side (0.25-1),
  // shown with nearest sampling: 0.5 is a scene pixel to 2 x 2 screen pixels.
  void setRenderScale(double scale);
  VkExtent2D sceneExtent() const { return graph_.extent(); }
  // BXSS (shaders/bxss.slang): the scene drawn at `scale` (in place of the render scale) and rebuilt at the
  // picture's size from the block faces its pixels saw. Tier C so far; Tiers B and A take the scale alone.
  void setBxss(bool on, double scale);
  void setBxssView(int view) { bxssView_ = view; }  // 1: each pixel coloured by how it was rebuilt
  // Its smoothing: the texels' edges in pixels (0, 0.5, 1), and the faces' ends; BXSS-T (the jitter, the history).
  void setBxssLook(double edges, bool smooth) { bxssEdges_ = edges, bxssSmooth_ = smooth; }
  void setBxssTemporal(bool on) { bxssTemporal_ = on; }
  void setBxssLite(bool on);  // shaders/bxsslite.slang in its place: the blocks' faces alone
  double sceneScale() const { return bxss_ && bxssScale_ > 0 ? bxssScale_ : renderScale_; }
  // Parts of the terrain's shading left out, for profiling (terrain.slang's kSkip*).
  void setTerrainSkip(uint32_t mask) { terrain_.setSkip(mask); }
  void setGlassGlare(int glare) { terrain_.setGlassGlare(glare); }
  void setGlassView(int layers, bool dispersion) { terrain_.texels().setGlassView(layers, dispersion); }
  void setReflectRough(bool on) { terrain_.texels().setReflectRough(on); }
  // Once a frame, before recording: shader watching and pipeline rebuilds.
  void update(bool watchShaders);
  bool reloadShaders();
  // What the terrain draws this frame: the world (nullptr for none) and the view.
  void setScene(const World* world, const TerrainFrame& frame);
  // The terrain art and the sprite sheets, with a count that changes on a reload.
  void setArt(const TerrainArt* art, uint64_t generation) {
    terrain_.setArt(art, generation);
    field_.setArt(art, generation);
  }
  void setSprites(const SpriteSet* set, uint64_t generation) { terrain_.setSprites(set, generation); }
  void setRigSkins(std::vector<const Rig*> rigs, uint64_t generation) { terrain_.setRigSkins(std::move(rigs), generation); }
  void setSmoke(const SmokeClouds* smoke, double now) { terrain_.setSmoke(smoke, now); }
  void setParticles(ParticleSystem* system, uint32_t poolSize, bool enabled, int view, int materialView) {
    terrain_.setParticles(system, poolSize, enabled, view, materialView);
  }
  std::string particleStats() const { return terrain_.particleStats(); }
  void askParticleStats() { terrain_.askParticleStats(); }
  void setLights(const Lights* lights) { terrain_.setLights(lights); }
  void setModels(const ModelPlacements* placed, const ModelLibrary* library) {
    terrain_.setModels(placed, library);
    field_.setModels(placed);
  }
  // Tier B's field (the `field` module, render/field_pass.h): its debug view, and what it holds.
  void setFieldView(FieldView view) { field_.setView(view); }
  void setSun(SunShadow mode, double angular, double glassAngular) { field_.setSun(mode, angular, glassAngular); }
  void setGlassCaustics(double strength) { field_.setCaustics(strength); }
  std::string texelCacheSummary() const { return terrain_.texels().summary(); }
  // Tier B's far sun shadow (render/sun_map.cpp): side -1 off, 0 hard, else 4, 6, 8.
  void setSunMap(int side) { terrain_.setSunMap(side); }
  void setTexelSlices(int sun, int sky) { terrain_.texels().setSlices(sun, sky); }
  // Tier B's GI (the `gi` module): a gain a bounce, its entries lit a frame in
  // so many, the debug view (0 off, 1 the bounce, 2 the entries' light).
  // hz > 0: an entry is lit about that many times a second, so a fast frame
  // rate spreads the work over more frames (slices at least `slices`, at most
  // kGiMaxSlices); 0 keeps `slices`.
  void setGI(double strength, double floor, int slices, int view, double hz) {
    giStrength_ = strength, giFloor_ = floor, giSlices_ = slices, giView_ = view, giHz_ = hz;
  }
  // GI's ray budget (cvar gi_budget): the rays its entries' updates may fire a frame, in thousands (0: no
  // budget, -1 the tier's own); a view with more entries than that spreads them over more frames, as long as
  // each is still lit at least `leastHz` times a second (cvar gi_budget_hz).
  void setGIBudget(double kRays, double leastHz) { giBudget_ = kRays, giBudgetHz_ = leastHz; }
  std::string giBudgetSummary() const;
  // GI's distance levels (gicommon.slang giLevelAt): an entry kept to about this many pixels high on
  // screen, coarser farther off; 0 keeps every entry a Grid face.
  void setGILevelPixels(double px) { giLevelPx_ = px; }
  // GI's cascades (texelgi.slang): each level's rays its own interval, the next level's light past it.
  void setGICascades(bool on) { giCascades_ = on; }
  // Tier B's texel quality (cvar `texel_quality`): the texel cache's least
  // block side, 1 high, 2 medium, 3 low (render/scale_spec.h); the pipelines rebuild.
  void setTexelQuality(int block);
  // The last frame's length (the frame loop's), for the work spread by rate (GI's slices).
  void noteFrameMs(double ms);
  int giSlicesNow() const { return giSlicesNow_; }
  std::string giSummary() const { return terrain_.texels().giSummary() + "\n" + giBudgetSummary(); }
  // Tier B's PBR (the `pbr` module): its debug view (0 off, 1 the normals, 2 the specular, 3 what it adds alone).
  void setPbrView(int view) { pbrView_ = view; }
  void setGlassDebugView(int view) { glassDebugView_ = view; }
  void setTraceView(int view) { traceView_ = view; }
  std::string sunMapSummary() const { return terrain_.sunMapSummary(); }
  // Tone mapping (Tier B and up, the `tonemap` module): AgX's look; the
  // exposure, fixed or (the `autoexposure` module) metered and eased.
  struct Exposure {
    double fixed = 0;                 // EV, when auto exposure is off
    double bias = -0.5, minEV = -2, maxEV = 5;
    double brighten = 1.5, darken = 0.5;  // seconds into the dark, into the light
    double low = 0.1, high = 0.9;         // the histogram's share metered: the darkest and brightest tails left out
    // Partial adaptation: past anchor (EV, about daylight's), a darker scene
    // gets only adapt of the rest, so a dark room stays dark and its sunlit
    // patch keeps its colour. A brighter one adapts all the way.
    double anchor = 1.0, adapt = 0.4;
    double step = 0;                      // seconds a frame for the ease (headless: a tick), 0 the wall clock
  };
  void setAgX(double power, double saturation) { agxPower_ = power, agxSaturation_ = saturation; }
  void setExposure(const Exposure& e) { exposure_ = e; }
  double exposureEV() const { return exposureEV_; }
  // `ae`: whether it's metering, the exposure now, its target and the metered mean (log2).
  std::string exposureSummary() const;
  std::string fieldSummary() const { return field_.summary(); }
  // Tier A's acceleration structures (the `rt` module, render/rt_pass.h).
  std::string rtSummary() const;
  std::string fieldProbe(double px, double py) const { return field_.probe(px, py, graph_.extent()); }
  const Field* field() const { return field_.field(); }
  uint32_t modelFaces() const { return terrain_.modelFaces(); }
  void setInterior(const InteriorFrame& interior) { terrain_.setInterior(interior); }
  uint32_t smokeCubes() const { return terrain_.smokeCubes(); }
  std::string boxLightStats() const { return terrain_.boxLightStats(); }
  // Tier C's GI (the `flood` module, render/world_flood.h).
  WorldFlood& flood() { return terrain_.flood(); }
  std::string mirrorStats() const { return terrain_.mirrorStats(); }
  void boxLightWalkEveryFrame(int which) { terrain_.setWalkEveryFrame(which); }

  void recordOffscreen(VkCommandBuffer cmd, uint32_t frame);
  void recordInPass(VkCommandBuffer cmd, uint32_t frame);
  void recordAfterPass(VkCommandBuffer cmd, uint32_t frame);

  // Warm-up: false until every pipeline is built. Without a usable cache
  // they're built one per warmupStep(), behind the progress screen.
  bool ready() const { return warmed_ >= jobs_.size(); }
  size_t pipelinesBuilt() const { return warmed_; }
  // A zone's lighting built (the field landed, the box light walked): a loading screen comes off.
  bool zoneSettled() const { return !field_.loading() && terrain_.lightReady(); }
  // With a loading screen up, a zone's field builds while it shows (else the load waits for it).
  void setAsyncZoneLoads(bool on) { field_.asyncLoad = on; }
  size_t pipelineCount() const { return jobs_.size(); }
  bool warmupStep();      // builds the next one; false if it failed
  void restartWarmup();   // `warmup`: through the progress screen again
  void setWarmupDelay(int ms) { warmupDelayMs_ = ms; }  // to see the screen on a fast GPU

  const std::vector<FrameGraph::Timing>& timings() const { return graph_.timings(); }
  double lastGpuMs() const { return graph_.lastGpuMs(); }
  void setAsyncRays(bool software, bool hardware) { asyncRays_ = software, asyncRaysHardware_ = hardware; }
  bool raysHardware() const;  // Tier A's: the rays on the RT cores
  bool raysAside() const;
  double lightJobMs() const { return raysAside() ? lightMsEased_ : 0; }  // how far apart the jobs begin, eased
  // light_hz: the most jobs of them a second (0 one after another; below 0 the texel quality's own: high 0, medium 120, low 90).
  void setLightHz(double hz) { lightHz_ = hz; }
  uint64_t gpuFramesRead() const { return graph_.gpuFramesRead(); }
  size_t terrainTriangles() const { return terrain_.triangles(); }
  bool canReloadShaders() const { return shaders_.canRecompile(); }

 private:
  struct Passes;
  bool buildPipelines();
  bool buildPattern();
  bool buildOutput();
  bool wantsCodes() const;  // BXSS's resolve runs (its faces' codes are drawn)
  void resizeScene();
  bool prepareBxss(VkCommandBuffer cmd, uint32_t frame);  // its numbers, its set, its tiles sorted (offscreen)
  bool makeTiles();
  bool wantsHistory() const { return wantsCodes() && bxssTemporal_ && !bxssLite_; }  // (at the full size: BXAA-T, bxss.slang bxaaT)
  bool makeHistory();  // BXSS-T's two images at the picture's size (a pixel's without it)
  void freeHistory();
  bool buildTerrain();
  bool buildField();
  bool createMeter();
  bool buildMeter();
  void updateExposure(uint32_t frame);
  void writeDescriptors();

  ModuleRegistry& modules_;
  FrameGraph graph_;
  ImageHandle scene_;
  TerrainPass terrain_;
  FieldPass field_;
  RtPass rt_;  // Tier A only
  uint64_t rtTlasGeneration_ = 0;  // the TLAS the sets were last given
  double agxPower_ = 1.1, agxSaturation_ = 1.05;
  double giStrength_ = 1;
  double frameMsLast_ = 16;  // noteFrameMs
  double giFloor_ = 0.05;
  int giSlices_ = 2, giView_ = 0, giSlicesNow_ = 2;
  double giHz_ = 0, frameMsEased_ = 0, giLevelPx_ = 16;
  bool giCascades_ = false;
  static constexpr int kGiMaxSlices = 8;
  // The budget (noteFrameMs): the slices it asks for, its rays a round of every entry (eased), frames until it
  // may change again (the counters come back a few frames late).
  double giBudget_ = -1, giBudgetHz_ = 20, giRoundRays_ = 0;
  int giBudgetSlices_ = 1, giBudgetHold_ = 0;
  static constexpr int kGiBudgetMaxSlices = 16, kGiBudgetHold = 12;
  static constexpr double kGiBudgetHardware = 512, kGiBudgetSoftware = 0;  // gi_budget -1: the tier's own (thousands of rays)
  static constexpr double kGiHzSoftware = 30, kGiHzHardware = 120;  // gi_hz -1: the tier's own
  int pbrView_ = 0;
  int traceView_ = 0;
  int glassDebugView_ = 0;
  Exposure exposure_;
  double exposureEV_ = 0, exposureTarget_ = 0, meteredLog2_ = 0;
  bool metered_ = false;
  uint64_t exposureAt_ = 0;
  std::vector<bool> meterPending_;
  ShaderLibrary shaders_;
  PipelineCache cache_;
  std::unique_ptr<Passes> p_;
  Gpu* gpu_ = nullptr;
  VkRenderPass renderPass_ = VK_NULL_HANDLE;
  uint64_t shaderGeneration_ = 0;
  uint64_t imageGeneration_ = 0;
  bool asyncRays_ = true, asyncRaysHardware_ = false;  // cvars async_rays, async_rays_a
  double lightHz_ = -1, lightAt_ = -1, lightMsEased_ = 0;  // light_hz; when the last job began, and how far apart they are
  uint64_t startNs_ = 0;
  RecordFn uiPass_;
  std::vector<std::function<bool()>> jobs_;
  size_t warmed_ = 0;
  int warmupDelayMs_ = 0;
  double renderScale_ = 1;
  bool bxss_ = false;
  double bxssScale_ = 0;  // 0: the render scale
  int bxssView_ = 0;
  double bxssEdges_ = 0;
  bool bxssSmooth_ = true, bxssTemporal_ = false;
  bool bxssLite_ = false;
  bool bxssReady_ = false;            // prepareBxss ran this frame
  bool bxssHistory_ = false;          // BXSS-T is on (the pipeline's, the images')
  uint32_t bxssFrame_ = 0;            // frames drawn with it: the jitter's place, which image is this one's
  std::array<double, 2> bxssShift_{};  // this frame's jitter, in small pixels
  bool bxssHasLast_ = false, bxssFresh_ = true;  // last frame's picture is there; the images' layouts aren't set yet
  Mat4 bxssLast_;                     // last frame's view-projection
  double bxssLastTime_ = 0;
  Mat4 viewProjection_;  // the frame's (setScene)
  VkExtent2D targetExtent_{};
  int quarterTurns_ = 0;  // the swapchain's pre-rotation (RenderTarget::quarterTurns)
  VkExtent2D scaled(VkExtent2D target) const;
};

}  // namespace bxbe
