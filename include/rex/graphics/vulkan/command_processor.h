#pragma once
/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <chrono>
#include <optional>
#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cstring>
#include <climits>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rex/thread.h>
#include <rex/assert.h>
#include <rex/graphics/command_processor.h>
#include <rex/graphics/pipeline/shader/spirv_translator.h>
#include <rex/graphics/registers.h>
#include <rex/graphics/util/draw.h>
#include <rex/graphics/vulkan/deferred_command_buffer.h>
#include <rex/graphics/vulkan/graphics_system.h>
#include <rex/graphics/vulkan/pipeline_cache.h>
#include <rex/graphics/vulkan/primitive_processor.h>
#include <rex/graphics/vulkan/render_target_cache.h>
#include <rex/graphics/vulkan/shader.h>
#include <rex/graphics/vulkan/shared_memory.h>
#include <rex/graphics/vulkan/texture_cache.h>
#include <rex/graphics/xenos.h>
#include <rex/hash.h>
#include <rex/system/kernel_state.h>
#include <rex/ui/vulkan/linked_type_descriptor_set_allocator.h>
#include <rex/ui/vulkan/presenter.h>
#include <rex/ui/vulkan/provider.h>
#include <rex/ui/vulkan/upload_buffer_pool.h>

namespace rex::graphics::vulkan {

class VulkanCommandProcessor : public CommandProcessor {
 public:
  // Single-descriptor layouts for use within a single frame.
  enum class SingleTransientDescriptorLayout {
    kStorageBufferCompute,
    kStorageBufferPairCompute,
    kCount,
  };

  class ScratchBufferAcquisition {
   public:
    explicit ScratchBufferAcquisition() = default;
    explicit ScratchBufferAcquisition(VulkanCommandProcessor& command_processor, VkBuffer buffer,
                                      VkPipelineStageFlags stage_mask, VkAccessFlags access_mask)
        : command_processor_(&command_processor),
          buffer_(buffer),
          stage_mask_(stage_mask),
          access_mask_(access_mask) {}

    ScratchBufferAcquisition(const ScratchBufferAcquisition& acquisition) = delete;
    ScratchBufferAcquisition& operator=(const ScratchBufferAcquisition& acquisition) = delete;

    ScratchBufferAcquisition(ScratchBufferAcquisition&& acquisition) {
      command_processor_ = acquisition.command_processor_;
      buffer_ = acquisition.buffer_;
      stage_mask_ = acquisition.stage_mask_;
      access_mask_ = acquisition.access_mask_;
      acquisition.command_processor_ = nullptr;
      acquisition.buffer_ = VK_NULL_HANDLE;
      acquisition.stage_mask_ = 0;
      acquisition.access_mask_ = 0;
    }
    ScratchBufferAcquisition& operator=(ScratchBufferAcquisition&& acquisition) {
      if (this == &acquisition) {
        return *this;
      }
      command_processor_ = acquisition.command_processor_;
      buffer_ = acquisition.buffer_;
      stage_mask_ = acquisition.stage_mask_;
      access_mask_ = acquisition.access_mask_;
      acquisition.command_processor_ = nullptr;
      acquisition.buffer_ = VK_NULL_HANDLE;
      acquisition.stage_mask_ = 0;
      acquisition.access_mask_ = 0;
      return *this;
    }

    ~ScratchBufferAcquisition() {
      if (buffer_ != VK_NULL_HANDLE) {
        assert_true(command_processor_->scratch_buffer_used_);
        assert_true(command_processor_->scratch_buffer_ == buffer_);
        command_processor_->scratch_buffer_last_stage_mask_ = stage_mask_;
        command_processor_->scratch_buffer_last_access_mask_ = access_mask_;
        command_processor_->scratch_buffer_last_usage_submission_ =
            command_processor_->GetCurrentSubmission();
        command_processor_->scratch_buffer_used_ = false;
      }
    }

    // VK_NULL_HANDLE if failed to acquire or if moved.
    VkBuffer buffer() const { return buffer_; }

    VkPipelineStageFlags GetStageMask() const { return stage_mask_; }
    VkPipelineStageFlags SetStageMask(VkPipelineStageFlags new_stage_mask) {
      VkPipelineStageFlags old_stage_mask = stage_mask_;
      stage_mask_ = new_stage_mask;
      return old_stage_mask;
    }
    VkAccessFlags GetAccessMask() const { return access_mask_; }
    VkAccessFlags SetAccessMask(VkAccessFlags new_access_mask) {
      VkAccessFlags old_access_mask = access_mask_;
      access_mask_ = new_access_mask;
      return old_access_mask;
    }

   private:
    VulkanCommandProcessor* command_processor_ = nullptr;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkPipelineStageFlags stage_mask_ = 0;
    VkAccessFlags access_mask_ = 0;
  };

  VulkanCommandProcessor(VulkanGraphicsSystem* graphics_system, system::KernelState* kernel_state);
  ~VulkanCommandProcessor();

  void ClearCaches() override;
  void InvalidateGpuMemory() override;
  void InitializeShaderStorage(const std::filesystem::path& cache_root, uint32_t title_id,
                               bool blocking) override;

  ui::vulkan::VulkanDevice* GetVulkanDevice() const {
    return static_cast<const ui::vulkan::VulkanProvider*>(graphics_system_->provider())
        ->vulkan_device();
  }

  bool CompileGlslToSpirv(VkShaderStageFlagBits stage, std::string_view source,
                          std::vector<uint32_t>& spirv_out, std::string& error_out) const;

  // Returns the deferred drawing command list for the currently open
  // submission.
  DeferredCommandBuffer& deferred_command_buffer() {
    assert_true(submission_open_);
    return *CurrentRecording()->stream;
  }
  // Whether commands are currently recorded into the draw preparation chunk
  // (see BeginPrepRecording) rather than the main deferred command buffer.
  // Per thread: the draw preparation thread records preparation chunks while
  // the encoding (possibly on another thread) records the main command buffer.
  bool IsPrepRecording() const;
  // Draw preparation (texture loads, index conversion, uploads in the main
  // stream) is recorded into a separate chunk with its own barrier queue, then
  // appended to the main deferred command buffer right before the draw it is
  // for, so the GPU command order is unchanged. This separates the commands
  // that depend only on guest memory and texture state from the render target
  // / pipeline / binding work, so the two can later run on different threads.
  void BeginPrepRecording();
  // Flushes the preparation chunk's barriers, appends the chunk to the main
  // deferred command buffer (ending the render pass first if it's not empty)
  // and switches back to main recording.
  void EndPrepRecording();
  // Same, but moves the chunk's commands to commands_out instead of appending
  // them (for draws prepared ahead of their encoding).
  void EndPrepRecording(CommandStream* commands_out);
  // Executed before deferred_command_buffer() in the same submission.
  DeferredCommandBuffer& upload_command_buffer() {
    assert_true(submission_open_);
    return upload_command_buffer_;
  }

  bool submission_open() const { return submission_open_; }
  uint64_t GetCurrentSubmission() const {
    // Kept explicitly (advanced only by EndSubmission) rather than computed
    // from the completed and in-flight counts, which the preparation thread
    // may update while the encoding thread reads this.
    return submission_current_;
  }
  uint64_t GetCompletedSubmission() const { return submission_completed_; }

  // Sparse binds are:
  // - In a single submission, all submitted in one vkQueueBindSparse.
  // - Sent to the queue without waiting for a semaphore.
  // Thus, multiple sparse binds between the completed and the current
  // submission, and within one submission, must not touch any overlapping
  // memory regions.
  void SparseBindBuffer(VkBuffer buffer, uint32_t bind_count, const VkSparseMemoryBind* binds,
                        VkPipelineStageFlags wait_stage_mask);

  uint64_t GetCurrentFrame() const { return frame_current_; }
  uint64_t GetCompletedFrame() const { return frame_completed_; }

  // Submission must be open to insert barriers. If no pipeline stages access
  // the resource in a synchronization scope, the stage masks should be 0 (top /
  // bottom of pipe should be specified only if explicitly needed). Returning
  // true if the barrier has actually been inserted and not dropped.
  bool PushBufferMemoryBarrier(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                               VkPipelineStageFlags src_stage_mask,
                               VkPipelineStageFlags dst_stage_mask, VkAccessFlags src_access_mask,
                               VkAccessFlags dst_access_mask,
                               uint32_t src_queue_family_index = VK_QUEUE_FAMILY_IGNORED,
                               uint32_t dst_queue_family_index = VK_QUEUE_FAMILY_IGNORED,
                               bool skip_if_equal = true);
  bool PushImageMemoryBarrier(VkImage image, const VkImageSubresourceRange& subresource_range,
                              VkPipelineStageFlags src_stage_mask,
                              VkPipelineStageFlags dst_stage_mask, VkAccessFlags src_access_mask,
                              VkAccessFlags dst_access_mask, VkImageLayout old_layout,
                              VkImageLayout new_layout,
                              uint32_t src_queue_family_index = VK_QUEUE_FAMILY_IGNORED,
                              uint32_t dst_queue_family_index = VK_QUEUE_FAMILY_IGNORED,
                              bool skip_if_equal = true);
  // Returns whether any barriers have been submitted - if true is returned, the
  // render pass will also be closed.
  bool SubmitBarriers(bool force_end_render_pass);

  // If not started yet, begins a render pass from the render target cache.
  // Submission must be open.
  void SubmitBarriersAndEnterRenderTargetCacheRenderPass(
      VkRenderPass render_pass, const VulkanRenderTargetCache::Framebuffer* framebuffer);
  // Overload for transfer operations with dynamic rendering.
  void SubmitBarriersAndEnterRenderTargetCacheRenderPass(
      VkRenderPass render_pass, const VulkanRenderTargetCache::Framebuffer* framebuffer,
      VkImageView transfer_dest_view, bool transfer_dest_is_depth);
  // Must be called before doing anything outside the render pass scope,
  // including adding pipeline barriers that are not a part of the render pass
  // scope. Submission must be open.
  void EndRenderPass();

  VkDescriptorSetLayout GetSingleTransientDescriptorLayout(
      SingleTransientDescriptorLayout transient_descriptor_layout) const {
    return descriptor_set_layouts_single_transient_[size_t(transient_descriptor_layout)];
  }
  // A frame must be open.
  VkDescriptorSet AllocateSingleTransientDescriptor(
      SingleTransientDescriptorLayout transient_descriptor_layout);

  // The returned reference is valid until a cache clear.
  VkDescriptorSetLayout GetTextureDescriptorSetLayout(bool is_vertex, size_t texture_count,
                                                      size_t sampler_count);
  // The returned reference is valid until a cache clear.
  const VulkanPipelineCache::PipelineLayoutProvider* GetPipelineLayout(size_t texture_count_pixel,
                                                                       size_t sampler_count_pixel,
                                                                       size_t texture_count_vertex,
                                                                       size_t sampler_count_vertex);

  // Returns a single temporary GPU-side buffer within a submission for tasks
  // like texture untiling and resolving. May push a buffer memory barrier into
  // the initial usage. Submission must be open.
  ScratchBufferAcquisition AcquireScratchGpuBuffer(VkDeviceSize size,
                                                   VkPipelineStageFlags initial_stage_mask,
                                                   VkAccessFlags initial_access_mask);

  // Binds a graphics pipeline for host-specific purposes, invalidating the
  // affected state. keep_dynamic_* must be false (to invalidate the dynamic
  // state after binding the pipeline with the same state being static, or if
  // the caller changes the dynamic state bypassing the VulkanCommandProcessor)
  // unless the caller has these state variables as dynamic and uses the
  // tracking in VulkanCommandProcessor to modify them.
  void BindExternalGraphicsPipeline(VkPipeline pipeline, bool keep_dynamic_depth_bias = false,
                                    bool keep_dynamic_blend_constants = false,
                                    bool keep_dynamic_stencil_mask_ref = false);
  void BindExternalComputePipeline(VkPipeline pipeline);
  void SetViewport(const VkViewport& viewport);
  void SetScissor(const VkRect2D& scissor);

  // Returns the text to display in the GPU backend name in the window title.
  std::string GetWindowTitleText() const;

 protected:
  bool SetupContext() override;
  void ShutdownContext() override;

  void WriteRegister(uint32_t index, uint32_t value) override;
  void WriteRegistersFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers) override;
  bool ExecutePacketType3_EVENT_WRITE_ZPD(memory::RingBuffer* reader, uint32_t packet,
                                          uint32_t count) override;

  void OnGammaRamp256EntryTableValueWritten() override;
  void OnGammaRampPWLValueWritten() override;
  void OnPrimaryBufferEnd() override;
  void PrepareForWait() override;
  void OnGuestSyncPoint(GuestSyncPoint kind) override;

  void IssueSwap(uint32_t frontbuffer_ptr, uint32_t frontbuffer_width,
                 uint32_t frontbuffer_height) override;

  Shader* LoadShader(xenos::ShaderType shader_type, uint32_t guest_address,
                     const uint32_t* host_address, uint32_t dword_count) override;

  bool IssueDraw(xenos::PrimitiveType prim_type, uint32_t index_count,
                 IndexBufferInfo* index_buffer_info, bool major_mode_explicit) override;
  bool IssueCopy() override;

 private:
  struct CommandBuffer {
    VkCommandPool pool;
    VkCommandBuffer buffer;
  };

  struct SparseBufferBind {
    VkBuffer buffer;
    size_t bind_offset;
    uint32_t bind_count;
  };

  union TextureDescriptorSetLayoutKey {
    uint32_t key;
    struct {
      // If texture and sampler counts are both 0, use
      // descriptor_set_layout_empty_ instead as these are owning references.
      uint32_t texture_count : 16;
      uint32_t sampler_count : 15;
      uint32_t is_vertex : 1;
    };

    TextureDescriptorSetLayoutKey() : key(0) { static_assert_size(*this, sizeof(key)); }

    struct Hasher {
      size_t operator()(const TextureDescriptorSetLayoutKey& key) const {
        return std::hash<decltype(key.key)>{}(key.key);
      }
    };
    bool operator==(const TextureDescriptorSetLayoutKey& other_key) const {
      return key == other_key.key;
    }
    bool operator!=(const TextureDescriptorSetLayoutKey& other_key) const {
      return !(*this == other_key);
    }
  };

  union PipelineLayoutKey {
    uint64_t key;
    struct {
      // Pixel textures in the low bits since those are varied much more
      // commonly.
      uint16_t texture_count_pixel;
      uint16_t sampler_count_pixel;
      uint16_t texture_count_vertex;
      uint16_t sampler_count_vertex;
    };

    PipelineLayoutKey() : key(0) { static_assert_size(*this, sizeof(key)); }

    struct Hasher {
      size_t operator()(const PipelineLayoutKey& key) const {
        return std::hash<decltype(key.key)>{}(key.key);
      }
    };
    bool operator==(const PipelineLayoutKey& other_key) const { return key == other_key.key; }
    bool operator!=(const PipelineLayoutKey& other_key) const { return !(*this == other_key); }
  };

  class PipelineLayout : public VulkanPipelineCache::PipelineLayoutProvider {
   public:
    explicit PipelineLayout(VkPipelineLayout pipeline_layout,
                            VkDescriptorSetLayout descriptor_set_layout_textures_vertex_ref,
                            VkDescriptorSetLayout descriptor_set_layout_textures_pixel_ref)
        : pipeline_layout_(pipeline_layout),
          descriptor_set_layout_textures_vertex_ref_(descriptor_set_layout_textures_vertex_ref),
          descriptor_set_layout_textures_pixel_ref_(descriptor_set_layout_textures_pixel_ref) {}
    VkPipelineLayout GetPipelineLayout() const override { return pipeline_layout_; }
    VkDescriptorSetLayout descriptor_set_layout_textures_vertex_ref() const {
      return descriptor_set_layout_textures_vertex_ref_;
    }
    VkDescriptorSetLayout descriptor_set_layout_textures_pixel_ref() const {
      return descriptor_set_layout_textures_pixel_ref_;
    }

   private:
    VkPipelineLayout pipeline_layout_;
    VkDescriptorSetLayout descriptor_set_layout_textures_vertex_ref_;
    VkDescriptorSetLayout descriptor_set_layout_textures_pixel_ref_;
  };

  struct UsedSingleTransientDescriptor {
    uint64_t frame;
    SingleTransientDescriptorLayout layout;
    VkDescriptorSet set;
  };

  struct UsedTextureTransientDescriptorSet {
    uint64_t frame;
    TextureDescriptorSetLayoutKey layout;
    VkDescriptorSet set;
  };

  enum SwapApplyGammaDescriptorSet : uint32_t {
    kSwapApplyGammaDescriptorSetRamp,
    kSwapApplyGammaDescriptorSetSource,

    kSwapApplyGammaDescriptorSetCount,
  };
  enum SwapApplyGammaComputeDescriptorSet : uint32_t {
    kSwapApplyGammaComputeDescriptorSetRamp,
    kSwapApplyGammaComputeDescriptorSetSource,
    kSwapApplyGammaComputeDescriptorSetDestination,

    kSwapApplyGammaComputeDescriptorSetCount,
  };
  struct SwapApplyGammaConstants {
    uint32_t size[2];
  };
  enum SwapFxaaDescriptorSet : uint32_t {
    kSwapFxaaDescriptorSetSource,
    kSwapFxaaDescriptorSetDestination,

    kSwapFxaaDescriptorSetCount,
  };
  struct SwapFxaaConstants {
    uint32_t size[2];
    float size_inv[2];
  };

  // Framebuffer for the current presenter's guest output image revision, and
  // its usage tracking.
  struct SwapFramebuffer {
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    uint64_t version = UINT64_MAX;
    uint64_t last_submission = 0;
  };

  // BeginSubmission and EndSubmission may be called at any time. If there's an
  // open non-frame submission, BeginSubmission(true) will promote it to a
  // frame. EndSubmission(true) will close the frame no matter whether the
  // submission has already been closed.
  // Unlike on Direct3D 12, submission boundaries do not imply any memory
  // barriers aside from an incoming host write (but not outgoing host read)
  // dependency.

  // Rechecks submission number and reclaims per-submission resources. Pass 0 as
  // the submission to await to simply check status, or pass
  // GetCurrentSubmission() to wait for all queue operations to be completed.
  // Why a blocking fence wait happens (counted in profile.txt on the PS5).
  enum class FenceWaitReason : uint32_t {
    kOther,
    kFrameLimit,  // opening a frame: kMaxFramesInFlight frames already queued
    kMemexport,
    kResolveReadback,
    kOcclusionQuery,
    kCount,
  };
  void CheckSubmissionFenceAndDeviceLoss(uint64_t await_submission,
                                         FenceWaitReason reason = FenceWaitReason::kOther);
  // If is_guest_command is true, a new full frame - with full cleanup of
  // resources and, if needed, starting capturing - is opened if pending (as
  // opposed to simply resuming after mid-frame synchronization). Returns
  // whether a submission is open currently and the device is not lost.
  bool BeginSubmission(bool is_guest_command);
  // If is_swap is true, a full frame is closed - with, if needed, cache
  // clearing and stopping capturing. Returns whether the submission was done
  // successfully, if it has failed, leaves it open.
  bool EndSubmission(bool is_swap);
  bool AwaitAllQueueOperationsCompletion(FenceWaitReason reason = FenceWaitReason::kOther) {
    CheckSubmissionFenceAndDeviceLoss(GetCurrentSubmission(), reason);
    return !submission_open_ && submissions_in_flight_fences_.empty();
  }
  // Keep primary-buffer-end submit behavior aligned with D3D12: only submit
  // when immediate submission is safe.
  bool CanEndSubmissionImmediately() const;

  void ClearTransientDescriptorPools();
  bool IssueCopy_ReadbackResolvePath();
  bool IssueDraw_MemexportReadbackFullPath(uint32_t total_size);
  bool IssueDraw_MemexportReadbackFastPath(uint32_t total_size);

  void SplitPendingBarrier();

  void DestroyScratchBuffer();
  bool InitializeOcclusionQueryResources();
  void ShutdownOcclusionQueryResources();
  bool AcquireOcclusionQueryIndex(uint32_t& host_index_out, bool may_reset);
  // Guest occlusion queries are measured inside render passes: these keep a
  // query across the render pass boundaries.
  void OcclusionQueryRenderPassBegun();
  void OcclusionQueryRenderPassEnding();
  // Writes the results of queries whose submission has completed to the guest.
  void DeliverCompletedOcclusionQueries();
  void ProcessOcclusionEvent(bool is_end, uint32_t sample_count_addr);
  void OnWaitTick() override;
  VkQueryControlFlags OcclusionQueryControlFlags() const;
  void LogOcclusionQueryStats();
  void DisableHostOcclusionQueries();
  uint64_t NormalizeOcclusionSamples(uint64_t samples) const;
  void WriteGuestOcclusionResult(uint32_t sample_count_address, uint64_t samples);
  void InvalidateAllVertexBufferResidency();
  void InvalidateVertexBufferResidency(uint32_t vfetch_index);
  void InvalidateVertexBufferResidencyRange(uint32_t first_vfetch, uint32_t last_vfetch);
  // Resolve readback uses slots 0 and 1; memexport readback uses up to all
  // three (readback_memexport_fast_latency).
  static constexpr uint32_t kReadbackSlots = 3;
  struct ReadbackBuffer {
    VkBuffer buffers[kReadbackSlots] = {};
    VkDeviceMemory memories[kReadbackSlots] = {};
    void* mapped_data[kReadbackSlots] = {};
    uint32_t sizes[kReadbackSlots] = {};
    uint64_t submission_written[kReadbackSlots] = {};
    uint32_t written_size[kReadbackSlots] = {};
    uint32_t current_index = 0;
    uint64_t last_used_frame = 0;
    // The fast memexport readback had to wait for the GPU with this buffer -
    // end the submission right after its copies from then on.
    bool submit_after_copy = false;
    // Memexport readback partial submission number of each slot's copy (0 if
    // none) - waited for when the copy is still in the open submission.
    uint64_t partial_seq[kReadbackSlots] = {};
  };
  void EvictOldReadbackBuffers(std::unordered_map<uint64_t, ReadbackBuffer>& buffer_map);
  static constexpr uint32_t kReadbackBufferSizeIncrement = 16 * 1024 * 1024;
  static constexpr size_t kMaxReadbackBuffers = 256;
  static constexpr uint64_t kReadbackBufferEvictionAgeFrames = 60;
  static inline uint32_t AlignReadbackBufferSize(uint32_t size) {
    if (size < 1 * 1024 * 1024) {
      return rex::align(size, 256u * 1024u);
    }
    if (size < 4 * 1024 * 1024) {
      return rex::align(size, 1u * 1024u * 1024u);
    }
    return rex::align(size, kReadbackBufferSizeIncrement);
  }
  static inline uint64_t MakeReadbackResolveKey(uint32_t address, uint32_t length) {
    return (uint64_t(address) << 32) | uint64_t(length);
  }
  static inline uint64_t MakeMemexportReadbackKey(uint32_t first_base_address_dwords,
                                                  uint32_t total_size) {
    return (uint64_t(first_base_address_dwords) << 32) | uint64_t(total_size);
  }
  struct ResolveDownscaleConstants {
    uint32_t scale_x;
    uint32_t scale_y;
    uint32_t pixel_size_log2;
    uint32_t tile_count;
    uint32_t source_offset_bytes;
    uint32_t half_pixel_offset;
  };
  bool EnsureSwapFxaaSourceImage(uint32_t width, uint32_t height);
  void DestroySwapFxaaSourceImage();

  void UpdateDynamicState(const draw_util::ViewportInfo& viewport_info, bool primitive_polygonal,
                          reg::RB_DEPTHCONTROL normalized_depth_control);
  struct EncodeDrawPacket;
  void UpdateSystemConstantValues(
      const EncodeDrawPacket& packet, bool primitive_polygonal,
      const PrimitiveProcessor::ProcessingResult& primitive_processing_result,
      bool shader_32bit_index_dma, uint32_t compute_memexport_vertex_count,
      const draw_util::ViewportInfo& viewport_info, uint32_t used_texture_mask,
      reg::RB_DEPTHCONTROL normalized_depth_control, uint32_t normalized_color_mask);
  bool UpdateBindings(const EncodeDrawPacket& packet, const VulkanShader* vertex_shader,
                      const VulkanShader* pixel_shader);
  // Allocates a descriptor set and fills one or two VkWriteDescriptorSet
  // structure instances (for images and samplers).
  // The descriptor set layout must be the one for the given is_vertex,
  // texture_count, sampler_count (from GetTextureDescriptorSetLayout - may be
  // already available at the moment of the call, no need to locate it again).
  // Returns how many VkWriteDescriptorSet structure instances have been
  // written, or 0 if there was a failure to allocate the descriptor set or no
  // bindings were requested.
  uint32_t WriteTransientTextureBindings(bool is_vertex, uint32_t texture_count,
                                         uint32_t sampler_count,
                                         VkDescriptorSetLayout descriptor_set_layout,
                                         const VkDescriptorImageInfo* texture_image_info,
                                         const VkDescriptorImageInfo* sampler_image_info,
                                         VkWriteDescriptorSet* descriptor_set_writes_out);

  bool device_lost_ = false;

  bool cache_clear_requested_ = false;

  // Host shader types that guest shaders can be translated into - they can
  // access the shared memory (via vertex fetch, memory export, or manual index
  // buffer reading) and textures.
  VkPipelineStageFlags guest_shader_pipeline_stages_ = 0;
  VkShaderStageFlags guest_shader_vertex_stages_ = 0;

  std::vector<VkFence> fences_free_;
  std::vector<VkSemaphore> semaphores_free_;

  bool submission_open_ = false;
  uint64_t submission_completed_ = 0;
  uint64_t submission_current_ = 1;
  // Completion processing for the encoding side (render target cache, async
  // memexport delivery) postponed because the encoding thread was busy.
  bool encode_side_completion_pending_ = false;
  // Fast memexport readback done by the preparation thread (see IssueDraw);
  // false if it must be done synchronously.
  bool TryPrepareMemexportReadbackFast(uint32_t total_size);
  // In case vkQueueSubmit fails after something like a successful
  // vkQueueBindSparse, to wait correctly on the next attempt.
  std::vector<VkSemaphore> current_submission_wait_semaphores_;
  std::vector<VkPipelineStageFlags> current_submission_wait_stage_masks_;
  std::vector<VkFence> submissions_in_flight_fences_;
  std::deque<std::pair<uint64_t, VkSemaphore>> submissions_in_flight_semaphores_;

  static constexpr uint32_t kMaxFramesInFlight = 3;
  bool frame_open_ = false;
  // Tracks whether any draw in the current frame used an async placeholder
  // graphics pipeline and may have produced incomplete output.
  bool frame_used_async_placeholder_pipeline_ = false;
  // Guest frame index, since some transient resources can be reused across
  // submissions. Values updated in the beginning of a frame.
  uint64_t frame_current_ = 1;
  uint64_t frame_completed_ = 0;
  // Submission indices of frames that have already been submitted.
  uint64_t closed_frame_submissions_[kMaxFramesInFlight] = {};

  // <Submission where last used, resource>, sorted by the submission number.
  std::deque<std::pair<uint64_t, VkDeviceMemory>> destroy_memory_;
  std::deque<std::pair<uint64_t, VkBuffer>> destroy_buffers_;
  std::deque<std::pair<uint64_t, VkImageView>> destroy_image_views_;
  std::deque<std::pair<uint64_t, VkImage>> destroy_images_;
  std::deque<std::pair<uint64_t, VkFramebuffer>> destroy_framebuffers_;

  std::vector<CommandBuffer> command_buffers_writable_;
  std::deque<std::pair<uint64_t, CommandBuffer>> command_buffers_submitted_;

  // vulkan_submit_thread: recording the deferred command streams into a
  // Vulkan command buffer and vkQueueSubmit happen on a separate thread, so the
  // GPU command thread moves on to the next packets right away. Submissions
  // are still made in order; anything that needs them on the queue (blocking
  // fence waits, swaps - the presenter submits right after - and sparse binds)
  // drains the thread first. Fences are only polled once actually submitted.
  struct SubmitJob {
    CommandStream upload_stream;
    CommandStream deferred_stream;
    CommandBuffer command_buffer = {};
    VkFence fence = VK_NULL_HANDLE;
    std::vector<VkSemaphore> wait_semaphores;
    std::vector<VkPipelineStageFlags> wait_stage_masks;
    uint64_t submission = 0;
    std::chrono::steady_clock::time_point queued_time;
    // A partial submission (FlushPartialSubmission): part of the still open
    // submission, so submissions_queued_ isn't advanced for it.
    bool partial = false;
  };
  bool submit_thread_enabled_ = false;
  // Waits until the submit thread has put submission (and everything before)
  // on the queue - not the jobs after it, unlike DrainSubmitThread.
  void WaitForSubmitThreadQueued(uint64_t submission);
  // GPU end timestamp of the previous timed submission (gpu_gap_ns).
  uint64_t gpu_timestamp_previous_end_ = 0;
  std::thread submit_thread_;
  std::mutex submit_mutex_;
  std::condition_variable submit_cv_;
  std::condition_variable submit_done_cv_;
  std::deque<SubmitJob> submit_jobs_;
  bool submit_thread_busy_ = false;
  bool submit_thread_exit_ = false;
  // Highest submission index handed to vkQueueSubmit (by either thread).
  std::atomic<uint64_t> submissions_queued_{0};
  std::atomic<bool> submit_thread_device_lost_{false};
  // Recycled stream storage, kept apart so the (large) deferred stream gets
  // back a large one instead of growing again from a small upload stream's.
  std::vector<CommandStream> submit_streams_free_;
  std::vector<CommandStream> submit_upload_streams_free_;
  void SubmitThreadMain();
  void DrainSubmitThread();

  // Partial submissions (vulkan_partial_submissions): the encoding thread
  // submits what it has encoded of the open submission so far, in its own
  // command buffer with its own fence, without the preparation thread
  // draining the queue - after a memexport readback copy (so the readback can
  // be waited for without ending the submission) and every
  // vulkan_submit_every_draws draws. Resources stay tracked with the open
  // submission (its fence still signals after all of its parts).
  struct PartialSubmission {
    // The highest memexport readback partial submission number encoded before
    // this part (whose copy is done once this part is).
    uint64_t seq;
    VkFence fence;
    CommandBuffer command_buffer;
    // Preparation thread waits on the fence in progress (not reclaimed then).
    uint32_t waiters;
  };
  bool partial_submissions_supported_ = false;
  // Guards partial_in_flight_, partial_seq_processed_, partial_seq_reclaimed_.
  std::mutex partial_mutex_;
  std::condition_variable partial_cv_;
  std::deque<PartialSubmission> partial_in_flight_;
  // Highest memexport partial submission number the encoding has processed
  // (submitted or skipped).
  uint64_t partial_seq_processed_ = 0;
  // Highest PartialSubmission::seq reclaimed (completed).
  uint64_t partial_seq_reclaimed_ = 0;
  // Encoding thread only.
  std::vector<VkFence> partial_fences_free_;
  std::vector<CommandBuffer> partial_command_buffers_free_;
  bool partial_flush_every_requested_ = false;
  // Preparation thread only.
  uint64_t partial_seq_next_ = 0;
  // Sparse binds are queued for the end of the open submission (whose parts
  // may depend on them) - no partial submissions until then.
  std::atomic<bool> sparse_binds_pending_{false};
  // On the encoding thread, after a packet. seq is the memexport readback
  // partial submission number (0 if none). Returns whether submitted.
  bool FlushPartialSubmission(uint64_t seq);
  void ReclaimPartialSubmissions(bool all);
  void DestroyPartialSubmissions();
  // Preparation thread: waits for the memexport readback partial submission
  // seq to be completed by the GPU. False if it wasn't submitted (or the
  // device was lost) - then the readback has to end the submission.
  bool AwaitPartialSubmission(uint64_t seq);
  void StartSubmitThread();
  void StopSubmitThread();
  // Resets the pool, records both streams and submits. Returns the result of
  // the failing call (VK_SUCCESS if all succeeded).
  VkResult RecordAndSubmit(const CommandBuffer& command_buffer,
                           const CommandStream& upload_stream,
                           const CommandStream& deferred_stream, VkFence fence,
                           const std::vector<VkSemaphore>& wait_semaphores,
                           const std::vector<VkPipelineStageFlags>& wait_stage_masks);
  // GPU execution time measurement (PS5 profiler): a pair of timestamps
  // around each command buffer, in a ring of slots read back when reused
  // (long after the submission has completed). Only RecordAndSubmit touches
  // these, and it never runs on two threads at once.
  static constexpr uint32_t kGpuTimestampSlots = 256;
  VkQueryPool gpu_timestamp_pool_ = VK_NULL_HANDLE;
  bool gpu_timestamp_pool_failed_ = false;
  uint32_t gpu_timestamp_slot_ = 0;
  bool gpu_timestamp_slot_used_[kGpuTimestampSlots] = {};
  void ReadGpuTimestampSlot(uint32_t slot);
  DeferredCommandBuffer deferred_command_buffer_;
  DeferredCommandBuffer upload_command_buffer_;

  std::vector<VkSparseMemoryBind> sparse_memory_binds_;
  std::vector<SparseBufferBind> sparse_buffer_binds_;
  // SparseBufferBind converted to VkSparseBufferMemoryBindInfo to this buffer
  // on submission (because pBinds should point to a place in std::vector, but
  // it may be reallocated).
  std::vector<VkSparseBufferMemoryBindInfo> sparse_buffer_bind_infos_temp_;
  VkPipelineStageFlags sparse_bind_wait_stage_mask_ = 0;

  // Temporary storage with reusable memory for creating descriptor set layouts.
  std::vector<VkDescriptorSetLayoutBinding> descriptor_set_layout_bindings_;
  // Temporary storage with reusable memory for writing image and sampler
  // descriptors.
  std::vector<VkDescriptorImageInfo> descriptor_write_image_info_;
  // The last texture/sampler descriptor set written for each stage (0 vertex,
  // 1 pixel), reused by later draws of the same frame whose bindings are
  // identical (transient sets are recycled only after their frame completes).
  struct LastTextureDescriptorSet {
    uint64_t frame = 0;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    uint32_t texture_count = 0;
    uint32_t sampler_count = 0;
    std::vector<VkDescriptorImageInfo> image_info;
    VkDescriptorSet set = VK_NULL_HANDLE;
  };
  LastTextureDescriptorSet last_texture_descriptor_sets_[2];

  std::unique_ptr<ui::vulkan::VulkanUploadBufferPool> uniform_buffer_pool_;

  // Descriptor set layouts used by different shaders.
  VkDescriptorSetLayout descriptor_set_layout_empty_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout descriptor_set_layout_constants_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSetLayout, size_t(SingleTransientDescriptorLayout::kCount)>
      descriptor_set_layouts_single_transient_{};
  VkDescriptorSetLayout descriptor_set_layout_shared_memory_and_edram_ = VK_NULL_HANDLE;

  // Descriptor set layouts are referenced by pipeline_layouts_.
  std::unordered_map<TextureDescriptorSetLayoutKey, VkDescriptorSetLayout,
                     TextureDescriptorSetLayoutKey::Hasher>
      descriptor_set_layouts_textures_;
  // Pipeline layouts are referenced by VulkanPipelineCache.
  std::unordered_map<PipelineLayoutKey, PipelineLayout, PipelineLayoutKey::Hasher>
      pipeline_layouts_;

  // No specific reason for 32768, just the "too much" descriptor count from
  // Direct3D 12 PIX warnings.
  static constexpr uint32_t kLinkedTypeDescriptorPoolSetCount = 32768;
  static const VkDescriptorPoolSize kDescriptorPoolSizeUniformBuffer;
  static const VkDescriptorPoolSize kDescriptorPoolSizeStorageBuffer;
  static const VkDescriptorPoolSize kDescriptorPoolSizeTextures[2];
  ui::vulkan::LinkedTypeDescriptorSetAllocator transient_descriptor_allocator_uniform_buffer_;
  ui::vulkan::LinkedTypeDescriptorSetAllocator transient_descriptor_allocator_storage_buffer_;
  std::deque<UsedSingleTransientDescriptor> single_transient_descriptors_used_;
  std::array<std::vector<VkDescriptorSet>, size_t(SingleTransientDescriptorLayout::kCount)>
      single_transient_descriptors_free_;
  // <Usage frame, set>.
  std::deque<std::pair<uint64_t, VkDescriptorSet>> constants_transient_descriptors_used_;
  std::vector<VkDescriptorSet> constants_transient_descriptors_free_;

  // vulkan_dynamic_constant_buffers: the constants set uses dynamic uniform
  // buffers with a fixed range per binding, so one set per combination of
  // upload pool pages (which live until ClearCache) is written once and reused,
  // and each draw only passes the offsets when binding it.
  bool constants_dynamic_ = false;
  // vulkan_submit_every_draws bookkeeping.
  uint64_t draws_submission_ = 0;
  uint32_t draws_in_submission_ = 0;
  // 256 float4 constants per stage: the fixed range of the float constant
  // bindings in dynamic mode.
  static constexpr size_t kFloatConstantsMaxSize = sizeof(float) * 4 * 256;
  struct ConstantsDynamicSetKey {
    VkBuffer buffers[SpirvShaderTranslator::kConstantBufferCount];
    bool operator==(const ConstantsDynamicSetKey& other) const {
      return std::memcmp(buffers, other.buffers, sizeof(buffers)) == 0;
    }
    struct Hasher {
      size_t operator()(const ConstantsDynamicSetKey& key) const {
        size_t hash = 0;
        for (VkBuffer buffer : key.buffers) {
          hash = hash * 0x100000001B3ull ^ std::hash<uint64_t>()(uint64_t(buffer));
        }
        return hash;
      }
    };
  };
  std::unordered_map<ConstantsDynamicSetKey, VkDescriptorSet, ConstantsDynamicSetKey::Hasher>
      constants_dynamic_sets_;
  ConstantsDynamicSetKey constants_dynamic_last_key_ = {};
  VkDescriptorSet constants_dynamic_last_set_ = VK_NULL_HANDLE;
  std::vector<VkDescriptorPool> constants_dynamic_pools_;
  // Sets the last pool still has room for.
  uint32_t constants_dynamic_pool_sets_left_ = 0;
  uint32_t current_constant_buffer_dynamic_offsets_[SpirvShaderTranslator::kConstantBufferCount] =
      {};
  // The descriptor set for the buffers in current_constant_buffer_infos_
  // (dynamic mode), allocated and written on first use.
  VkDescriptorSet GetConstantsDynamicDescriptorSet();

  ui::vulkan::LinkedTypeDescriptorSetAllocator transient_descriptor_allocator_textures_;
  std::deque<UsedTextureTransientDescriptorSet> texture_transient_descriptor_sets_used_;
  std::unordered_map<TextureDescriptorSetLayoutKey, std::vector<VkDescriptorSet>,
                     TextureDescriptorSetLayoutKey::Hasher>
      texture_transient_descriptor_sets_free_;

  std::unique_ptr<VulkanSharedMemory> shared_memory_;

  std::unique_ptr<VulkanPrimitiveProcessor> primitive_processor_;

  std::unique_ptr<VulkanRenderTargetCache> render_target_cache_;

  std::unique_ptr<VulkanPipelineCache> pipeline_cache_;

  std::unique_ptr<VulkanTextureCache> texture_cache_;

  VkDescriptorPool shared_memory_and_edram_descriptor_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet shared_memory_and_edram_descriptor_set_;

  // Bytes 0x0...0x3FF - 256-entry gamma ramp table with B10G10R10X2 data (read
  // as R10G10B10X2 with swizzle).
  // Bytes 0x400...0x9FF - 128-entry PWL R16G16 gamma ramp (R - base, G - delta,
  // low 6 bits of each are zero, 3 elements per entry).
  // kMaxFramesInFlight pairs of gamma ramps if in host-visible memory and
  // uploaded directly, one otherwise.
  VkDeviceMemory gamma_ramp_buffer_memory_ = VK_NULL_HANDLE;
  VkBuffer gamma_ramp_buffer_ = VK_NULL_HANDLE;
  // kMaxFramesInFlight pairs, only when the gamma ramp buffer is not
  // host-visible.
  VkDeviceMemory gamma_ramp_upload_buffer_memory_ = VK_NULL_HANDLE;
  VkBuffer gamma_ramp_upload_buffer_ = VK_NULL_HANDLE;
  VkDeviceSize gamma_ramp_upload_memory_size_;
  uint32_t gamma_ramp_upload_memory_type_;
  // Mapping of either gamma_ramp_buffer_memory_ (if it's host-visible) or
  // gamma_ramp_upload_buffer_memory_ (otherwise).
  void* gamma_ramp_upload_mapping_;
  std::array<VkBufferView, 2 * kMaxFramesInFlight> gamma_ramp_buffer_views_{};
  // UINT32_MAX if outdated.
  uint32_t gamma_ramp_256_entry_table_current_frame_ = UINT32_MAX;
  uint32_t gamma_ramp_pwl_current_frame_ = UINT32_MAX;

  VkDescriptorSetLayout swap_descriptor_set_layout_sampled_image_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout swap_descriptor_set_layout_combined_image_sampler_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout swap_descriptor_set_layout_storage_image_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout swap_descriptor_set_layout_uniform_texel_buffer_ = VK_NULL_HANDLE;

  // Descriptor pool for allocating descriptors needed for presentation, such as
  // the destination images and the gamma ramps.
  VkDescriptorPool swap_descriptor_pool_ = VK_NULL_HANDLE;
  // Interleaved 256-entry table and PWL texel buffer descriptors.
  // kMaxFramesInFlight pairs of gamma ramps if in host-visible memory and
  // uploaded directly, one otherwise.
  std::array<VkDescriptorSet, 2 * kMaxFramesInFlight> swap_descriptors_gamma_ramp_;
  // Sampled images.
  std::array<VkDescriptorSet, kMaxFramesInFlight> swap_descriptors_source_;
  // Combined image sampler descriptors for FXAA.
  std::array<VkDescriptorSet, kMaxFramesInFlight> swap_descriptors_fxaa_source_;
  // Storage image descriptors for the apply-gamma compute pass destination.
  std::array<VkDescriptorSet, kMaxFramesInFlight> swap_descriptors_destination_storage_;
  // Separate storage image descriptors for the FXAA compute destination.
  std::array<VkDescriptorSet, kMaxFramesInFlight> swap_descriptors_fxaa_destination_storage_;

  VkSampler swap_sampler_linear_clamp_ = VK_NULL_HANDLE;

  VkPipelineLayout swap_apply_gamma_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout swap_apply_gamma_compute_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout swap_fxaa_pipeline_layout_ = VK_NULL_HANDLE;
  // Has no dependencies on specific pipeline stages on both ends to simplify
  // use in different scenarios with different pipelines - use explicit barriers
  // for synchronization.
  VkRenderPass swap_apply_gamma_render_pass_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_256_entry_table_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_pwl_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_256_entry_table_rb_swap_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_pwl_rb_swap_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_256_entry_table_fxaa_luma_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_pwl_fxaa_luma_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_compute_256_entry_table_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_compute_pwl_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_compute_256_entry_table_rb_swap_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_compute_pwl_rb_swap_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_compute_256_entry_table_fxaa_luma_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_compute_pwl_fxaa_luma_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_compute_256_entry_table_fxaa_luma_rb_swap_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_apply_gamma_compute_pwl_fxaa_luma_rb_swap_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_fxaa_pipeline_ = VK_NULL_HANDLE;
  VkPipeline swap_fxaa_extreme_pipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout resolve_downscale_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline resolve_downscale_pipeline_ = VK_NULL_HANDLE;
  VkBuffer resolve_downscale_buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory resolve_downscale_buffer_memory_ = VK_NULL_HANDLE;
  uint32_t resolve_downscale_buffer_size_ = 0;

  VkImage swap_fxaa_source_image_ = VK_NULL_HANDLE;
  VkDeviceMemory swap_fxaa_source_image_memory_ = VK_NULL_HANDLE;
  VkImageView swap_fxaa_source_image_view_ = VK_NULL_HANDLE;
  uint32_t swap_fxaa_source_image_width_ = 0;
  uint32_t swap_fxaa_source_image_height_ = 0;
  uint64_t swap_fxaa_source_image_submission_ = 0;
  VkPipelineStageFlags swap_fxaa_source_stage_mask_ = 0;
  VkAccessFlags swap_fxaa_source_access_mask_ = 0;
  VkImageLayout swap_fxaa_source_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;

  std::array<SwapFramebuffer, ui::vulkan::VulkanPresenter::kMaxActiveGuestOutputImageVersions>
      swap_framebuffers_;

  // Pending pipeline barriers, per recording context.
  struct PendingBarrier {
    VkPipelineStageFlags src_stage_mask = 0;
    VkPipelineStageFlags dst_stage_mask = 0;
    size_t buffer_memory_barriers_offset = 0;
    size_t image_memory_barriers_offset = 0;
  };
  struct RecordingContext {
    DeferredCommandBuffer* stream = nullptr;
    // Last pipeline bound with BindExternalComputePipeline in this stream.
    VkPipeline compute_pipeline = VK_NULL_HANDLE;
    std::vector<VkBufferMemoryBarrier> buffer_memory_barriers;
    std::vector<VkImageMemoryBarrier> image_memory_barriers;
    std::vector<PendingBarrier> pending_barriers;
    PendingBarrier current_pending_barrier;
  };
  // Register file copy read by the draw encoding work (render targets,
  // pipeline state, dynamic state, system constants, constant uploads), synced
  // from the main register file by dirty 16-register blocks at each draw. This
  // lets the encoding later run behind the PM4 thread, which keeps writing the
  // main register file. Registers written by guest CPU MMIO
  // (GraphicsSystem::WriteRegister) aren't tracked - the encoding doesn't read
  // them.
  static constexpr uint32_t kEncodeRegisterBlockShift = 4;
  static constexpr size_t kEncodeRegisterBlockCount =
      (RegisterFile::kRegisterCount + (size_t(1) << kEncodeRegisterBlockShift) - 1) >>
      kEncodeRegisterBlockShift;
  RegisterFile encode_register_file_;
  // (Not on a line with the end of encode_register_file_, which the encoding
  // writes.)
  alignas(64) uint64_t encode_register_dirty_[(kEncodeRegisterBlockCount + 63) / 64] = {};
  uint32_t encode_register_check_countdown_ = 0;
  uint32_t encode_register_mismatches_logged_ = 0;
  void MarkEncodeRegistersDirty(uint32_t start_index, uint32_t count) {
    if (!count) {
      return;
    }
    uint32_t block_last = std::min(start_index + count - 1,
                                   uint32_t(RegisterFile::kRegisterCount - 1)) >>
                          kEncodeRegisterBlockShift;
    for (uint32_t block = start_index >> kEncodeRegisterBlockShift; block <= block_last;
         ++block) {
      encode_register_dirty_[block >> 6] |= uint64_t(1) << (block & 63);
    }
  }
  // Copies the dirty blocks to encode_register_file_ (and optionally checks the
  // whole copy against the main register file).
  void SyncEncodeRegisters();
  // Periodically (vulkan_encode_register_check) compares encode_register_file_
  // with the main register file, which it must equal when nothing is pending.
  void CheckEncodeRegisters();

  // A draw prepared by IssueDraw for EncodeDraw: everything the encoding needs
  // that it can't take from encode_register_file_ or its own state.
  struct EncodeDrawPacket {
    // Vertex and index buffer shared memory requests, made by the encoding
    // (vulkan_encode_buffer_requests) right before the draw.
    std::vector<SharedMemory::DeferredRequest> deferred_requests;
    // A resolve (vulkan_encode_resolves) - executed after the preparation
    // commands (the destination request's upload), instead of a draw.
    bool has_resolve = false;
    VulkanRenderTargetCache::PreparedResolve resolve;
    // Register changes since the previous packet, as (first register, count)
    // runs with their values, applied to encode_register_file_.
    // Only the first register_run_count / register_value_count elements are
    // used (the vectors only grow, so filling them doesn't reallocate or
    // zero-initialize).
    std::vector<std::pair<uint32_t, uint32_t>> register_runs;
    std::vector<uint32_t> register_values;
    size_t register_run_count = 0;
    size_t register_value_count = 0;
    // Float constants written since the previous packet (vertex, pixel), and
    // the other constant buffers (bits) written - invalidate the uploaded
    // constants if the encoded shaders use them.
    uint64_t float_constants_written[2][4] = {};
    uint32_t constant_buffers_written = 0;
    // Preparation commands (texture loads, uploads, index conversion), appended
    // to the main command buffer before the draw.
    CommandStream prep_commands;
    // False if only the preparation commands are queued (dropped draw).
    bool has_draw = false;
    // A guest occlusion query begin (1) or end (2) at this point of the
    // commands, for the sample counts at occlusion_address.
    uint8_t occlusion_event = 0;
    uint32_t occlusion_address = 0;
    // Non-zero: submit the encoded part of the submission right after this
    // packet (memexport readback copy) - FlushPartialSubmission.
    uint64_t partial_flush_seq = 0;
    // Submit the encoded part right after this packet (primary buffer end).
    bool partial_flush = false;
    bool memexport = false;
    // Memexport draw encoded right away with the preparation waiting (it reads
    // back the exported data or snapshots guest DMA indices).
    bool memexport_sync = false;
    // The CPU computed the memexport output (terrain / skinning): no readback.
    bool memexport_readback_skipped = false;
    // A depth clear rectangle (skip_depth_clear_transfers): no old depth transfer.
    bool depth_overwritten = false;
    VulkanShader* vertex_shader = nullptr;
    VulkanShader* pixel_shader = nullptr;
    VulkanShader::VulkanTranslation* vertex_shader_translation = nullptr;
    VulkanShader::VulkanTranslation* pixel_shader_translation = nullptr;
    PrimitiveProcessor::ProcessingResult primitive_processing_result;
    // Host index buffer (converted / built-in), resolved when preparing.
    std::pair<VkBuffer, VkDeviceSize> host_index_buffer = {VK_NULL_HANDLE, 0};
    reg::RB_DEPTHCONTROL normalized_depth_control;
    bool primitive_polygonal = false;
    bool is_rasterization_done = false;
    uint32_t used_texture_mask = 0;
    uint32_t memexport_extent_start = UINT32_MAX;
    uint32_t memexport_extent_end = 0;
    // Active texture state for the used textures.
    uint8_t texture_swizzled_signs[32] = {};
    uint32_t textures_resolution_scaled = 0;
    uint32_t texture_host_swizzles[32] = {};
    // Vertex texture image views, vertex samplers, pixel texture image views,
    // pixel samplers.
    std::vector<VkDescriptorImageInfo> image_infos;
    size_t image_info_texture_offsets[2] = {};
    size_t image_info_sampler_offsets[2] = {};
  };
  // 128: 256 measured no better at Bowerstone (41.3 vs 41.8 fps), and 512
  // measured worse (47 vs ~54 fps): full-ring waits dropped from ~60,000/s to
  // ~7,500/s, but each drain (occlusion results, swap) then waited for ~230
  // queued draws instead of ~40, 137 ms/s instead of 8. A packet is 624 bytes.
  // Prepared draws waiting for encoding: a single-producer (preparation),
  // single-consumer (encoding) ring of reused packets. Slots
  // [encode_ring_tail_, encode_ring_head_) are prepared and waiting; the
  // encoding advances the tail after finishing a packet, so tail == head means
  // the encoding is idle.
  static constexpr uint64_t kEncodeRingSize = 128;
  std::unique_ptr<EncodeDrawPacket[]> encode_ring_;
  // Head (written by the preparation) and tail (written by the encoding) on
  // cache lines of their own, away from the fields either thread writes for
  // every draw, so each publish moves one line instead of several.
  alignas(64) std::atomic<uint64_t> encode_ring_head_{0};
  alignas(64) std::atomic<uint64_t> encode_ring_tail_{0};
  // The slot IssueDraw is preparing (from AcquireEncodeDrawPacket), or null.
  alignas(64) EncodeDrawPacket* encode_packet_preparing_ = nullptr;
  // The preparation's last seen tail (never ahead of the real one): checking
  // for a free slot against it doesn't pull the tail's cache line from the
  // encoding thread for every draw.
  uint64_t encode_ring_tail_cached_ = 0;
  // Packets prepared (the preparation's view of the head). encode_ring_head_
  // is published in batches of kEncodePublishBatch - each publish is a full
  // barrier taking the head's cache line from the spinning encoding thread -
  // and before the preparation waits for anything (PublishEncodeRing).
  uint64_t encode_ring_head_prepared_ = 0;
  static constexpr uint64_t kEncodePublishBatch = 4;
  void PublishEncodeRing();
  // Deferred shared memory requests queued and possibly not made yet: packet
  // number (encode_ring_head_prepared_ after queueing) and byte range.
  struct DeferredRequestPending {
    uint64_t packet;
    uint32_t start;
    uint32_t end;
  };
  std::vector<DeferredRequestPending> deferred_requests_pending_;
  size_t deferred_requests_pending_first_ = 0;

 public:
  // From VulkanSharedMemory::BeforeNonDeferredAccess: if a deferred request
  // still waiting overlaps the range, waits for the encoding to make it.
  void SyncDeferredSharedMemoryRequests(uint32_t start, uint32_t length);

 private:
  bool IsEncodeRingEmpty() const {
    return encode_ring_tail_.load(std::memory_order_acquire) == encode_ring_head_prepared_;
  }
  // Written by the encoding thread for every packet: a cache line of its own,
  // not shared with the preparation's per-draw fields around it.
  alignas(64) bool encoding_ = false;
  // vulkan_draw_encode_thread: packets are encoded on encode_thread_, which
  // spins briefly, then sleeps on encode_work_cv_ when the ring is empty; the
  // preparation sleeps on encode_done_cv_ when it's full or draining. The
  // sleeping flags let the other side signal only when needed.
  alignas(64) bool encode_thread_enabled_ = false;
  // Read by the preparation for every packet, set rarely by the encoding.
  std::atomic<bool> encode_end_submission_requested_{false};
  std::unique_ptr<rex::thread::Thread> encode_thread_;
  std::thread::id encode_thread_id_;
  // The encoding thread's stack range [low, high) for IsEncodeThread, or
  // empty to compare encode_thread_id_.
  static constexpr size_t kEncodeThreadStackSize = size_t(4) << 20;
  uintptr_t encode_thread_stack_low_ = 0;
  uintptr_t encode_thread_stack_high_ = 0;
  std::atomic<bool> encode_thread_id_ready_{false};
  std::mutex encode_mutex_;
  std::condition_variable encode_work_cv_;
  std::condition_variable encode_done_cv_;
  // Each side reads the other's flag for every packet: a line of their own,
  // away from fields either writes per draw.
  alignas(64) std::atomic<bool> encode_thread_sleeping_{false};
  std::atomic<bool> encode_producer_sleeping_{false};
  std::atomic<bool> encode_thread_exit_{false};
  // Waits (spinning, then sleeping) until the ring has fewer than
  // max_waiting packets prepared and not encoded yet.
  void WaitForEncodeRing(uint64_t max_waiting);
  // Whether the preparation thread is recording a preparation chunk (only it
  // ever does - the encoding thread never records one).
  alignas(64) std::atomic<bool> prep_recording_active_{false};
  // transient_descriptor_allocator_uniform_buffer_ / _storage_buffer_ and the
  // single transient descriptor lists are used by both draw preparation and
  // encoding.
  std::mutex transient_descriptor_allocator_mutex_;
  void StartEncodeThread();
  void StopEncodeThread();
  void EncodeThreadMain();
  bool IsEncodeThread() const;
  uint64_t encode_queue_unexpected_submission_ends_ = 0;
  // Constants written since the last packet (see EncodeDrawPacket).
  uint64_t pending_float_constants_written_[2][4] = {};
  // Register write profile counts (fetch, float constant, state dwords
  // written / changed), accumulated on the GPU command thread without atomics
  // and added to the PS5 profile counters at each swap.
  uint64_t register_write_counts_[6] = {};
  // Encoding queue profile counts on the preparation thread (flushed at
  // swaps): drains, packets waiting when draining, drain wait ns, drains that
  // slept, full-ring waits, full-ring wait ns, encoding thread wake-ups.
  uint64_t encode_wait_counts_[7] = {};
  std::atomic<uint64_t> encode_thread_sleeps_{0};
  uint32_t pending_constant_buffers_written_ = 0;
  void MarkFloatConstantsWritten(uint32_t first_float_constant, uint32_t last_float_constant);
  EncodeDrawPacket& AcquireEncodeDrawPacket();
  void ReleaseEncodeDrawPacket();
  // Captures the register / constant changes into the packet being prepared,
  // queues it, and encodes what is more than vulkan_draw_encode_lag draws
  // behind.
  void QueueEncodeDrawPacket();
  // Encodes all prepared draws.
  enum class DrainSource : uint32_t {
    kOcclusionQuery,
    kSwap,
    kSubmitEvery,
    kPrimaryBufferEnd,
    kMemexport,
    kCopy,
    kEndSubmission,
    kOther,
    kCount,
  };
  // Calls and calls that had something to wait for, per source (profile).
  uint64_t drain_source_counts_[size_t(DrainSource::kCount)][2] = {};
  void DrainEncodeQueue(DrainSource source);
  void EncodeQueuedPacket(EncodeDrawPacket& packet);
  bool EncodeDraw(const EncodeDrawPacket& packet);
  // Applies the pending constant write records to the encoding state.
  void ApplyConstantsWritten(const uint64_t (&float_constants_written)[2][4],
                             uint32_t constant_buffers_written);
  void AppendPrepCommandsToMain(const CommandStream& commands);

  // Commands for the draw preparation chunk (see BeginPrepRecording).
  DeferredCommandBuffer prep_command_buffer_{*this, 64 * 1024};
  RecordingContext main_recording_{&deferred_command_buffer_};
  RecordingContext prep_recording_{&prep_command_buffer_};
  RecordingContext* CurrentRecording();

  // GPU-local scratch buffer.
  static constexpr VkDeviceSize kScratchBufferSizeIncrement = 16 * 1024 * 1024;
  VkDeviceMemory scratch_buffer_memory_ = VK_NULL_HANDLE;
  VkBuffer scratch_buffer_ = VK_NULL_HANDLE;
  VkDeviceSize scratch_buffer_size_ = 0;
  VkPipelineStageFlags scratch_buffer_last_stage_mask_ = 0;
  VkAccessFlags scratch_buffer_last_access_mask_ = 0;
  uint64_t scratch_buffer_last_usage_submission_ = 0;
  bool scratch_buffer_used_ = false;

  // Queries come from 8 blocks of 2048, one block per submission (from
  // upstream: a block is reset with a command outside a render pass).
  static constexpr uint32_t kOcclusionQueryBlockSize = 2048;
  static constexpr uint32_t kOcclusionQueryBlocks = 8;
  static constexpr uint32_t kMaxOcclusionQueries = kOcclusionQueryBlockSize * kOcclusionQueryBlocks;
  VkQueryPool occlusion_query_pool_ = VK_NULL_HANDLE;
  VkBuffer occlusion_query_readback_buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory occlusion_query_readback_memory_ = VK_NULL_HANDLE;
  uint32_t occlusion_query_readback_memory_type_ = UINT32_MAX;
  VkDeviceSize occlusion_query_readback_memory_size_ = 0;
  uint8_t* occlusion_query_readback_mapping_ = nullptr;
  bool occlusion_query_resources_available_ = false;
  enum class OcclusionQueryState : uint8_t {
    // Begun by the guest outside a render pass: the host query begins with the
    // next render pass.
    kWaitingForRenderPass,
    kInRenderPass,
    // Can't be measured (a render pass ended after drawing, no free query):
    // reported as visible.
    kUnmeasurable,
  };
  // Touched by the command thread at the guest's begin/end (after draining
  // the encode queue) and by whichever thread records render passes between
  // them (the encode thread); never by the preparation thread.
  struct ActiveOcclusionQuery {
    uint32_t host_index = UINT32_MAX;
    uint64_t draws_at_begin = 0;
    OcclusionQueryState state = OcclusionQueryState::kUnmeasurable;
    bool valid = false;
  } active_occlusion_query_;
  struct PendingOcclusionQuery {
    uint32_t end_address;
    uint32_t host_index;
    uint64_t submission;
  };
  std::deque<PendingOcclusionQuery> occlusion_queries_pending_;
  uint32_t occlusion_query_block_ = UINT32_MAX;
  uint64_t occlusion_query_block_submission_ = 0;
  uint32_t occlusion_query_block_used_ = 0;
  uint32_t occlusion_query_block_next_ = 0;
  uint64_t occlusion_query_block_last_submission_[kOcclusionQueryBlocks] = {};
  // Guest draws recorded into the main command buffer, to tell whether a
  // render pass that ends mid-query had drawn anything.
  uint64_t occlusion_draws_recorded_ = 0;
  // Queries are reset on the host and read as soon as they've run.
  bool occlusion_query_host_reset_ = false;
  // How many results are pending, for the command thread to see without
  // draining the encoding (written by whichever thread owns the queries).
  std::atomic<uint32_t> occlusion_pending_hint_{0};
  struct OcclusionStats {
    std::chrono::steady_clock::time_point since{};
    uint64_t begun = 0;
    uint64_t measured = 0;
    uint64_t zero = 0;
    uint64_t reported_visible = 0;
    uint64_t failed = 0;
    uint64_t min_nonzero = UINT64_MAX;
    uint64_t max = 0;
    uint64_t calls = 0;
  } occlusion_stats_;
  struct VertexBufferState {
    uint32_t address = UINT32_MAX;
    uint32_t size = UINT32_MAX;
  };
  // (Cache line alignment here and below: preparation-thread and
  // encoding-thread fields don't share lines.)
  alignas(64) std::array<VertexBufferState, 96> vertex_buffer_states_{};
  uint64_t vertex_buffers_in_sync_[2] = {};
  std::unordered_map<uint64_t, ReadbackBuffer> readback_buffers_;
  std::unordered_map<uint64_t, ReadbackBuffer> memexport_readback_buffers_;

  // readback_memexport_async: memexport copies are recorded without waiting
  // and written to guest memory once their submission has completed.
  struct MemexportAsyncBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapping = nullptr;
    uint32_t capacity = 0;
    VkDeviceSize memory_size = 0;
    bool coherent = false;
  };
  // One batch per submission (or per buffer, when one fills up): every
  // memexport copy recorded in it, delivered together once it completes.
  struct MemexportAsyncPending {
    MemexportAsyncBuffer buffer;
    uint64_t submission = 0;
    uint32_t used = 0;
    // Guest ranges in buffer order (their bytes are packed back to back).
    std::vector<draw_util::MemExportRange> ranges;
  };
  std::vector<MemexportAsyncBuffer> memexport_async_free_;
  std::deque<MemexportAsyncPending> memexport_async_pending_;
  bool IssueDraw_MemexportReadbackAsync(uint32_t total_size);
  void DeliverCompletedMemexportReadbacks();
  void DestroyMemexportAsyncBuffers();

  // The current dynamic state of the graphics pipeline bind point. Note that
  // binding any pipeline to the bind point with static state (even if it's
  // unused, like depth bias being disabled, but the values themselves still not
  // declared as dynamic in the pipeline) invalidates such dynamic state.
  alignas(64) VkViewport dynamic_viewport_;
  VkRect2D dynamic_scissor_;
  // Dynamic fixed-function depth bias, blend constants, stencil state are
  // applicable only to the render target implementations where they are
  // actually involved.
  float dynamic_depth_bias_constant_factor_;
  float dynamic_depth_bias_slope_factor_;
  float dynamic_blend_constants_[4];
  // The stencil values are pre-initialized (to D3D11_DEFAULT_STENCIL_*, and the
  // initial values for front and back are the same for portability subset
  // safety) because they're updated conditionally to avoid changing the back
  // face values when stencil is disabled and the primitive type is changed
  // between polygonal and non-polygonal.
  uint32_t dynamic_stencil_compare_mask_front_ = UINT8_MAX;
  uint32_t dynamic_stencil_compare_mask_back_ = UINT8_MAX;
  uint32_t dynamic_stencil_write_mask_front_ = UINT8_MAX;
  uint32_t dynamic_stencil_write_mask_back_ = UINT8_MAX;
  uint32_t dynamic_stencil_reference_front_ = 0;
  uint32_t dynamic_stencil_reference_back_ = 0;
  bool dynamic_viewport_update_needed_;
  bool dynamic_scissor_update_needed_;
  bool dynamic_depth_bias_update_needed_;
  bool dynamic_blend_constants_update_needed_;
  bool dynamic_stencil_compare_mask_front_update_needed_;
  bool dynamic_stencil_compare_mask_back_update_needed_;
  bool dynamic_stencil_write_mask_front_update_needed_;
  bool dynamic_stencil_write_mask_back_update_needed_;
  bool dynamic_stencil_reference_front_update_needed_;
  bool dynamic_stencil_reference_back_update_needed_;

  // Currently used samplers.
  // Preparation fields from here (the dynamic state flags before are the
  // encoding's, written for every draw).
  alignas(64) std::vector<std::pair<VulkanTextureCache::SamplerParameters, VkSampler>>
      current_samplers_vertex_;
  // Per stage (vertex, pixel): the samplers in current_samplers_* are reused
  // for the next draw if the shader and submission are the same and none of
  // the texture fetch constants they were built from changed since.
  const VulkanShader* sampler_memo_shader_[2] = {};
  uint64_t sampler_memo_submission_[2] = {};
  uint32_t sampler_memo_fetch_mask_[2] = {};
  bool sampler_memo_valid_[2] = {};
  // Texture fetch constant slots changed since each stage's samplers were built.
  uint32_t sampler_fetch_dirty_[2] = {UINT32_MAX, UINT32_MAX};
  std::vector<std::pair<VulkanTextureCache::SamplerParameters, VkSampler>> current_samplers_pixel_;
  // The texture state given to the previous draw's packet (signs, resolution
  // scaling, host swizzles, image views per stage), reused while the shaders
  // and the texture cache's bindings (texture_bindings_generation) are the
  // same - instead of asking the texture cache texture by texture.
  struct TextureMemo {
    bool valid = false;
    const VulkanShader* shaders[2] = {};
    uint64_t bindings_generation = 0;
    uint32_t used_texture_mask = 0;
    uint32_t textures_resolution_scaled = 0;
    uint8_t texture_swizzled_signs[32] = {};
    uint32_t texture_host_swizzles[32] = {};
    std::vector<VkDescriptorImageInfo> image_infos[2];
  };
  TextureMemo texture_memo_;
  alignas(64) uint32_t encode_cpu_sample_counter_ = 0;  // encoding thread profiling

  // Cache render pass currently started in the command buffer with the
  // framebuffer. For dynamic rendering, current_render_pass_ is VK_NULL_HANDLE
  // but in_render_pass_ is true.
  alignas(64) VkRenderPass current_render_pass_;
  const VulkanRenderTargetCache::Framebuffer* current_framebuffer_;
  bool in_render_pass_ = false;

  // Currently bound graphics pipeline, either from the pipeline cache (with
  // potentially deferred creation - current_external_graphics_pipeline_ is
  // VK_NULL_HANDLE in this case) or a non-Xenos one
  // (current_guest_graphics_pipeline_ is VK_NULL_HANDLE in this case).
  // TODO(Triang3l): Change to a deferred compilation handle.
  VkPipeline current_guest_graphics_pipeline_;
  VkPipeline current_external_graphics_pipeline_;

  // Pipeline layout of the current guest graphics pipeline.
  const PipelineLayout* current_guest_graphics_pipeline_layout_;
  VkDescriptorBufferInfo
      current_constant_buffer_infos_[SpirvShaderTranslator::kConstantBufferCount];
  // Whether up-to-date data has been written to constant (uniform) buffers, and
  // the buffer infos in current_constant_buffer_infos_ point to them.
  uint32_t current_constant_buffers_up_to_date_;
  VkDescriptorSet current_graphics_descriptor_sets_[SpirvShaderTranslator::kDescriptorSetCount];
  // Whether descriptor sets in current_graphics_descriptor_sets_ point to
  // up-to-date data.
  uint32_t current_graphics_descriptor_set_values_up_to_date_;
  // Whether the descriptor sets currently bound to the command buffer - only
  // low bits for the descriptor set layouts that remained the same are kept
  // when changing the pipeline layout. May be out of sync with
  // current_graphics_descriptor_set_values_up_to_date_, but should be ensured
  // to be a subset of it at some point when it becomes important; bits for
  // non-existent descriptor set layouts may also be set, but need to be ignored
  // when they start to matter.
  uint32_t current_graphics_descriptor_sets_bound_up_to_date_;
  static_assert(SpirvShaderTranslator::kDescriptorSetCount <=
                    sizeof(current_graphics_descriptor_set_values_up_to_date_) * CHAR_BIT,
                "Bit fields storing descriptor set validity must be large enough");
  static_assert(SpirvShaderTranslator::kDescriptorSetCount <=
                    sizeof(current_graphics_descriptor_sets_bound_up_to_date_) * CHAR_BIT,
                "Bit fields storing descriptor set validity must be large enough");

  // Float constant usage masks of the last draw call.
  uint64_t current_float_constant_map_vertex_[4];
  uint64_t current_float_constant_map_pixel_[4];

  // System shader constants.
  SpirvShaderTranslator::SystemConstants system_constants_;

  // Temporary storage for memexport stream constants used in the draw.
  alignas(64) std::vector<draw_util::MemExportRange> memexport_ranges_;
};

}  // namespace rex::graphics::vulkan
