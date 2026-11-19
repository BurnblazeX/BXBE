#pragma once

// --- The field on the GPU, and its debug view (the `field` module, Tier B) ---
//
// Keeps the world's field (render/field.h) up to date: built whole when the
// zone loads, the window moves (round the player, as the box light's) or
// edits have left too many bricks behind; an edit rebuilds its tiles' bricks
// only (the blocks changed, the tiles model cubes come into or leave). The
// tile entries and the bricks go up as two storage buffers, host-visible,
// copied again whole when they change.
//
// The view (cvar field_view, shaders/field.slang) marches a ray a pixel
// through it over the scene: voxels, overlay, bricks or steps. Off, the pass
// doesn't run.
#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "engine/mat.h"
#include "engine/render/field.h"

namespace bxbe {

class Gpu;
class PipelineCache;
class ShaderLibrary;
class World;
struct ModelPlacements;

enum class FieldView : int { Off, Voxels, Overlay, Bricks, Steps };

class FieldPass {
 public:
  bool create(Gpu& gpu);
  void destroy();
  bool buildPipeline(const ShaderLibrary& shaders, const PipelineCache& cache);
  void resize(VkImageView scene);

  void setWorld(const World* world) { world_ = world; }
  void setModels(const ModelPlacements* placed) { models_ = placed; }
  void setFrame(const Mat4& viewProjection, const std::optional<Vec3>& focus) { viewProjection_ = viewProjection, focus_ = focus; }
  void setView(FieldView view) { view_ = view; }
  bool viewing() const { return view_ != FieldView::Off && built_ && pipeline_; }

  // Once a frame while the module runs: the field brought up to date and uploaded.
  void update();
  // The module off: the field and its buffers freed.
  void release();
  void record(VkCommandBuffer cmd, VkExtent2D extent);

  std::string summary() const;
  const Field* field() const { return built_ ? &field_ : nullptr; }

 private:
  void rebuild(const std::array<int, 2>* centre);
  bool upload();
  void freeBuffers();
  void writeBuffers();

  Gpu* gpu_ = nullptr;
  const World* world_ = nullptr;
  const ModelPlacements* models_ = nullptr;
  Mat4 viewProjection_;
  std::optional<Vec3> focus_;
  FieldView view_ = FieldView::Off;

  Field field_;
  bool built_ = false, dirty_ = false;
  const World* builtWorld_ = nullptr;
  uint64_t loads_ = UINT64_MAX, revision_ = 0, modelRevision_ = UINT64_MAX;
  std::vector<ModelBox> boxes_;
  uint32_t edits_ = 0, rebuilds_ = 0;

  VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet set_ = VK_NULL_HANDLE;
  VkImageView scene_ = VK_NULL_HANDLE;
  struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
  };
  Buffer tiles_, bricks_;
};

}  // namespace bxbe
