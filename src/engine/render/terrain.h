#pragma once

// --- The terrain pass: the world's blocks, drawn (Tier C) ---
//
// The terrain mesh (terrain_mesh.h) in one vertex and index buffer, rebuilt
// when the world or its art changes, drawn into the scene image with a depth
// buffer of its own (reversed Z). Each face shows its material's art
// (render/textures.h) at the texel, white where there's none. Its light is
// WebBXB's basic material: the ambient darkened by the voxel AO and the box
// light's sky, the sun by N.L and the box light's shadow, both irradiance /
// pi as three.js counts it.
//
// Four draws in one render pass: the solid and cut-out faces; the sprites
// (camera-facing cards, render/sprites.h), cut out, lit by the box light at
// their feet; the hover border (TileMarker), blended over the ground; then
// the translucent faces, blended, farthest first along the camera's settled
// view (re-sorted when it turns), so glass tints the border behind it.
//
// Sprites cast sun shadows through cards (WebBXB gpu/cards.js): each stands
// upright at the sprite's feet turned to face the sun, showing the frame the
// sun sees (shadowRow), and a face's sun is tested against every card at its
// texel. A hard silhouette in whole texels, moving with the sprite every
// frame; the cards go up with an inline buffer update before the pass.
//
// The cloud spells' smoke (world/smoke.h; world_smoke.cpp): each cloud's
// cells go up to an atlas slot when they change, the cubes that can be seen to
// a list. The sun's walks march the smoke (rerun while a cloud rolls out), so
// the ground and sprites under it are in its shadow; a kernel lights each cube
// from the box light's walks (Tier B: through the field, smokefield.slang); the cubes are drawn after the
// sprites (shaders/smoke.slang, smokecommon.slang).
//
// Interiors (world/interior.h; lift_mask.cpp): a mask round the player
// says how far each cell is lifted (the terrain's vertices shrink lifted
// blocks into their centres) and which columns are inside the building
// (outside darkens). The faces a lifted block hid are a small mesh of their
// own, rebuilt when the cells that can lift change.
//
// The box light (render/boxlight.h): rebuilt with the mesh, its masks and
// surface cells go up to the GPU, where two kernels walk them - the sky's
// when the world changes, the sun's when it has turned a hundredth of a
// radian - into the bricks of one 3D texture the fragment reads filtered.
// Only the blocks with surface cells have a brick: their n x n x n cells
// with a cell of their neighbours' all round, so the filter never needs
// another brick. A buffer holds each block's brick.
//
// The lights (world/lights.h): a third kernel walks every surface cell to
// the lights in reach when they or the world change, into a texture laid out
// as the box light's (made full size once there's a light; a texel until
// then), read with it.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <array>
#include <map>
#include <memory>
#include <cstdint>
#include <functional>
#include <future>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/mat.h"
#include "engine/retire.h"
#include "engine/render/boxlight.h"
#include "engine/render/terrain_mesh.h"
#include "engine/render/field_lights.h"
#include "engine/render/gpu_buffers.h"
#include "engine/render/image_array.h"
#include "engine/render/lift_mask.h"
#include "engine/render/light_volume.h"
#include "engine/render/mirror_light.h"
#include "engine/render/rigs.h"
#include "engine/render/room_meter.h"
#include "engine/render/skylight.h"
#include "engine/render/sun_map.h"
#include "engine/render/texel_cache.h"
#include "engine/render/world_flood.h"
#include "engine/render/world_frame.h"
#include "engine/render/world_leaves.h"
#include "engine/render/world_mesh.h"
#include "engine/render/world_models.h"
#include "engine/render/world_rigs.h"
#include "engine/render/world_sets.h"
#include "engine/render/world_sky.h"
#include "engine/render/world_smoke.h"
#include "engine/render/world_particles.h"
#include "engine/vec.h"
#include "engine/world/lights.h"

namespace bxbe {

class Gpu;
class PipelineCache;
class ShaderLibrary;
class World;
class SmokeClouds;
class Lights;
class ModelLibrary;
struct ModelPlacements;
struct TerrainArt;
struct SpriteSet;

class TerrainPass {
 public:
  bool create(Gpu& gpu);
  void destroy();
  // Built beside the old one: a shader that fails keeps the last good pipeline.
  bool buildPipeline(const ShaderLibrary& shaders, const PipelineCache& cache);
  // BXSS (shaders/bxss.slang): the draws leave a word a pixel beside the colour (the face it shows; the texel
  // cache's key pass writes its faces') and the depth to read. Resize and build the pipelines after a change.
  void setCodes(bool on) {
    codesOn_ = on;
    texels_.setCodes(on);
  }
  bool codes() const { return codesOn_; }
  void setOverlaysAside(bool on) { overlaysAside_ = on; }  // the borders, path and outline drawn by BXSS's resolve
  VkImageView codesView() const { return codesView_; }
  VkImageView depthView() const { return depthView_; }
  // The draws' set this frame and its layout: the resolve reads the faces and their art from it.
  VkDescriptorSetLayout drawSetLayout() const { return drawSetLayout_; }
  VkDescriptorSet drawSet() { return sets_.bound(sets_.draw); }
  const TerrainFrame& frame() const { return frame_; }
  // BXSS: the picture's pixels a drawn one, which the texel keys' far blocks go by.
  void setPictureShare(double share, bool art) { pictureShare_ = share, pictureArt_ = art; }  // art: filtered far off for the picture's pixels too
  int spriteFeetRow() const { return spriteFeetRow_; }
  double drawTime() const { return framePush_.misc[0]; }  // the models' and the sway's
  std::array<double, 3> liftOrigin() const { return {framePush_.debug[1], framePush_.debug[2], framePush_.debug[3]}; }  // the lift mask's
  WorldRigs& rigs() { return rigs_; }
  // The scene image to draw into, at its size.
  bool resize(VkExtent2D extent, VkImageView scene);

  void setWorld(const World* world) { world_ = world; }
  void setFrame(const TerrainFrame& frame) { frame_ = frame; }
  // The art, and a count that changes when it does (a reload); null for none.
  void setArt(const TerrainArt* art, uint64_t generation) { art_ = art, artGeneration_ = generation; }
  void setSprites(const SpriteSet* set, uint64_t generation) { sprites_ = set, spriteGeneration_ = generation; }
  // The rigs whose textures the frame's rigs draw from, a layer each (a rig not
  // in it isn't drawn), and a count that changes when they do.
  void setRigSkins(std::vector<const Rig*> rigs, uint64_t generation) { rigs_.setSkins(std::move(rigs), generation); }
  // The clouds, and the smoke's clock now (seconds); null for none.
  void setSmoke(const SmokeClouds* smoke, double now) { smoke_.set(smoke, now); }
  // The particles (world/particles.h; render/world_particles.h): the system, the pool, on, views.
  void setParticles(ParticleSystem* system, uint32_t poolSize, bool enabled, int view, int materialView) {
    particles_.set(system, poolSize, enabled, view, materialView);
  }
  std::string particleStats() const { return particles_.stats(); }
  void askParticleStats() { particles_.askStats(); }
  void setInterior(const InteriorFrame& interior) { interior_ = interior; }
  void setLights(const Lights* lights) { lights_ = lights; }
  // The placed models and the library they come from (world/model.h); null for none.
  void setModels(const ModelPlacements* placed, const ModelLibrary* library) { models_.set(placed, library); }
  uint32_t modelFaces() const { return models_.quadCount(); }
  // For measuring: walks again every frame, 1 the sun's, 2 the sky's too (gpuprofile's terrain then includes them).
  void setWalkEveryFrame(int which) { box_.setWalkEveryFrame(which); }
  // For profiling: parts of the shading left out (shaders/terrain.slang kSkip*).
  void setSkip(uint32_t mask) { skip_ = mask; }
  // glass_glare (WebBXB's): 0 glass throws no mirror light, 1 off its front face, 2 off its back face too.
  void setGlassGlare(int glare) { mirrors_.setGlare(glare, mesh_, art_, artGeneration_); }
  // Tier B's field (render/field_pass.h): its two buffers, the sun marched
  // through them; null for the box light's sun. The pipelines are built again
  // when it turns on or off.
  void setField(VkBuffer tiles, VkBuffer bricks);
  // Tier A: the field's scene (render/rt_pass.h), binding 39 of the draws' and kernels' sets.
  void setScene(VkAccelerationStructureKHR tlas);
  // Tier B (the fieldsun module on): no box light, a stand-in (stubBoxLight); set before update().
  void setNoBoxLight(bool on) { box_.setOff(on); }
  // FieldPass::changes: the lights' shadows cached in the texel cache marched again when it moves.
  void setFieldChanges(uint64_t changes) { fieldChanges_ = changes; }
  // The field's window, metres (min xyz, max xyz): the mirrors packed are those in it.
  void setFieldBox(const std::array<double, 6>& box) { fieldBox_ = box; }
  std::string mirrorStats() const { return mirrors_.stats(); }  // the mirror light: rectangles, packed, texels
  // The texel cache (Tier B's `texelcache`): on or off; its steps are passes of their own (renderer.cpp).
  void setTexelCache(bool on);
  TexelCache& texels() { return texels_; }
  const TexelCache& texels() const { return texels_; }
  // Tier B's far sun shadow (sun_map.cpp): side -1 off, 0 one hard
  // tap, else the softening grid's widest (4, 6, 8).
  void setSunMap(int side) { sunMap_.setSide(side); }
  std::string sunMapSummary() const { return sunMap_.summary(fieldSun_); }
  // Before recording: remeshes and uploads if the world changed.
  void update();
  // The frame, as the frame graph's passes (renderer.cpp, in this order): the
  // first begins the frame (its sets' copies, the cache's step timers); each
  // later one does nothing when what it needs isn't there this frame.
  void recordBegin(VkCommandBuffer cmd);
  void recordSunMap(VkCommandBuffer cmd);
  void recordArtUploads(VkCommandBuffer cmd);
  // The smoke's uploads, Tier C's walks, the lights' lists; then the leaves' and the smoke's light; the
  // room meter; the wind, rig faces and shadow cards; then the frame's push constants, sky and mirrors.
  void recordLight(VkCommandBuffer cmd);
  void recordLeavesSmoke(VkCommandBuffer cmd);
  void recordRoomPass(VkCommandBuffer cmd);
  void recordCards(VkCommandBuffer cmd);
  void recordFrame(VkCommandBuffer cmd, VkExtent2D extent);
  void recordParticles(VkCommandBuffer cmd);  // emit, simulate, size the draw (after the frame's push constants)
  // The rays (and the rigs' light) as a job on the compute queue, and whether this frame starts one.
  // sparse: the texels' light put together only in those frames.
  void setRays(bool aside, bool lighting, bool sparse) { aside_ = aside, lighting_ = lighting, sparse_ = sparse; }
  void recordRays(VkCommandBuffer frame, VkCommandBuffer job);
  void recordRigLightPass(VkCommandBuffer cmd, bool aside = false);  // Tier B's rigs' light, beside the cache (the graph's barrier before the draw)
  void recordDraw(VkCommandBuffer cmd, VkExtent2D extent);  // the main pass
  bool drawing() const { return drawing_; }

  size_t triangles() const { return mesh_.indexCount() / 3; }
  bool lightReady() const { return box_.ready() || !box_.made(); }
  // Smoke cubes listed to draw.
  uint32_t smokeCubes() const { return smoke_.count(); }
  std::string boxLightStats() const;
  // Tier C's GI (the `flood` module).
  void setFlood(bool on) { floodOn_ = on; }
  WorldFlood& flood() { return flood_; }

 private:
  void freeTarget();
  void writeField();
  void writeLampSet();  // the texel cache's lamp kernel: the lights, cards, sheets' distances
  void fitCache();  // the texel cache sized for the picture, and its kernels' set written
  WorldPush framePush_{};  // the frame's draws', worked out in recordFrame
  bool drawing_ = false;
  void freeMesh();
  void uploadArt();
  bool createFlatMaps(Gpu& gpu);
  void uploadSprites();
  void writeImages();
  LightVolume::Scene boxScene() const;

  Gpu* gpu_ = nullptr;
  const World* world_ = nullptr;
  TerrainFrame frame_;
  VkFormat depthFormat_ = VK_FORMAT_UNDEFINED;
  VkRenderPass renderPass_ = VK_NULL_HANDLE, codesPass_ = VK_NULL_HANDLE, codesLoadPass_ = VK_NULL_HANDLE;  // BXSS's; after the key pass
  VkPipeline opaquePipeline_ = VK_NULL_HANDLE;  // the opaque faces: terrain.slang fsOpaque, no discard
  VkPipeline pipeline_ = VK_NULL_HANDLE, blendPipeline_ = VK_NULL_HANDLE, spritePipeline_ = VK_NULL_HANDLE;
  VkPipeline glassDrawPipeline_ = VK_NULL_HANDLE;  // the translucent faces, writing depth (glassTraced_)
  VkPipeline glassTracedPipeline_ = VK_NULL_HANDLE;  // ... with no more than the traced glass needs (terrain.slang fsBlendTraced)
  VkPipeline markerPipeline_ = VK_NULL_HANDLE, outlinePipeline_ = VK_NULL_HANDLE,
             pathPipeline_ = VK_NULL_HANDLE;
  // The art and the sprite sheets: what's drawn from, and what's uploaded.
  const TerrainArt* art_ = nullptr;
  const SpriteSet* sprites_ = nullptr;
  uint64_t artGeneration_ = 0, spriteGeneration_ = 0;
  uint64_t atlasWritten_ = UINT64_MAX;  // the library generation of the model atlas in the sets
  uint64_t uploadedArt_ = UINT64_MAX, uploadedSprites_ = UINT64_MAX;
  ImageArray albedo_, sheets_;  // the art with its mips (binding 3, Load; 26 with artSampler_)
  ImageArray pbrMaps_;          // the art's normals and specular (28)
  bool pbrArt_ = false;            // the albedo uploaded is the shaded one (PBR's)
  VkSampler artSampler_ = VK_NULL_HANDLE;  // trilinear, anisotropic, repeating: the art far off
  ImageArray sheetDist_;  // the sheets' silhouette distances (SpriteSet::dist), binding 23
  WorldRigs rigs_;  // the posed characters: skins, faces, their light
  double pictureShare_ = 1;
  bool pictureArt_ = false;
  bool overlaysAside_ = false;
  int spriteFeetRow_ = 32;
  float spriteHalfWidth_ = 16;  // pixels
  VkDescriptorSetLayout drawSetLayout_ = VK_NULL_HANDLE, walkSetLayout_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout smokeSetLayout_ = VK_NULL_HANDLE;
  WorldSets sets_;  // the sets every piece below binds, and their frames' copies
  // The pieces: each owns its buffers and what it keeps between frames.
  WorldModels models_;
  WorldLeaves leaves_;
  WorldSmoke smoke_;
  WorldParticles particles_;
  LightVolume box_;  // Tier C's box light
  WorldFlood flood_;  // ... and its GI
  bool floodOn_ = false;
  RoomMeter room_;
  LightVolume::Walked walked_;  // recordLight's, for the leaves and smoke
  bool newList_ = false;        // ... and whether the smoke's list changed
  const Lights* lights_ = nullptr;
  VkBuffer cardBuffer_ = VK_NULL_HANDLE;  // the sprites' shadow cards and the rigs' boxes, updated every frame
  VmaAllocation cardMemory_ = VK_NULL_HANDLE;
  VkDeviceSize cardBytes_ = 0;
  // The rays' job's copies of what the frames write over: the cards, the lights, the mirrors (recordRays).
  static constexpr int kRayInputs = 3;
  VkBuffer rayInputs_[kRayInputs] = {};
  VmaAllocation rayInputMemory_[kRayInputs] = {};
  bool aside_ = false, lighting_ = true, sparse_ = false;
  double roomDt_ = 0;  // since the room meter last ran
  uint64_t recordCount_ = 0;  // frames recorded
  uint32_t skip_ = 0;
  // The field's buffers (or a dummy), and the pipelines' variant.
  VkBuffer fieldTiles_ = VK_NULL_HANDLE, fieldBricks_ = VK_NULL_HANDLE;
  VkBuffer fieldDummy_ = VK_NULL_HANDLE;
  VmaAllocation fieldDummyMemory_ = VK_NULL_HANDLE;
  bool fieldSun_ = false, builtFieldSun_ = false;
  uint64_t fieldChanges_ = 0;
  FieldLights fieldLights_;  // Tier B's lights' list (binding 24)
  const ShaderLibrary* shaders_ = nullptr;
  const PipelineCache* cache_ = nullptr;
  TexelCache texels_;   // Tier B's visible-texel table and GI
  Mirrors mirrors_;     // mirror light: the reflective faces' rectangles, the frame's list, its texels' cache
  std::array<double, 6> fieldBox_{};
  VkExtent2D sceneExtent_{};
  // Interiors: the lift mask (set 0, binding 7) and the faces lifted blocks hide.
  InteriorFrame interior_;
  LiftMask lift_;
  void writeReflectSet();  // the texel cache's kernel set: the art, the model faces and their index
  VkImage depth_ = VK_NULL_HANDLE;
  VmaAllocation depthMemory_ = VK_NULL_HANDLE;
  VkImageView depthView_ = VK_NULL_HANDLE;
  VkFramebuffer framebuffer_ = VK_NULL_HANDLE;
  bool codesOn_ = false;
  VkImage codes_ = VK_NULL_HANDLE;
  VmaAllocation codesMemory_ = VK_NULL_HANDLE;
  VkImageView codesView_ = VK_NULL_HANDLE;
  WorldMesh mesh_;  // the terrain's mesh: groups, translucent faces
  SunMap sunMap_;   // Tier B's far sun shadow
  WorldSky sky_;    // its parameters, view and draw
};

}  // namespace bxbe
