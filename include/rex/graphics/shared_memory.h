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

#include <cstdint>
#include <mutex>
#include <utility>
#include <atomic>
#include <memory>
#include <unordered_map>
#include <vector>

#include <rex/graphics/guest_sync.h>
#include <rex/memory.h>
#include <rex/thread/mutex.h>

namespace rex::graphics {

// Manages memory for unconverted textures, resolve targets, vertex and index
// buffers that can be accessed from shaders with Xenon physical addresses, with
// system page size granularity.
class SharedMemory {
 public:
  // What the current requests are for (profiling only, set by the requester).
  enum class RequestSource : uint8_t { kOther, kVertex, kIndex, kTexture, kMemexport, kResolve };
  RequestSource request_source() const { return request_source_; }
  void set_request_source(RequestSource source) { request_source_ = source; }
  class ScopedRequestSource {
   public:
    ScopedRequestSource(SharedMemory& shared_memory, RequestSource source)
        : shared_memory_(shared_memory), previous_(shared_memory.prep_request_source_) {
      shared_memory.prep_request_source_ = source;
    }
    ~ScopedRequestSource() { shared_memory_.prep_request_source_ = previous_; }

   private:
    SharedMemory& shared_memory_;
    RequestSource previous_;
  };
  static constexpr uint32_t kBufferSizeLog2 = 29;
  static constexpr uint32_t kBufferSize = 1 << kBufferSizeLog2;

  virtual ~SharedMemory();
  // Call in the implementation-specific ClearCache.
  virtual void ClearCache();
  void SetSystemPageBlocksValidWithGpuDataWritten();
  void InvalidateAllPages();
  // Once per presented frame: periodically forgets which pages are "hot"
  // (see shared_memory_hot_pages).
  void OnFrameSwapped();
  // Called by the command processor (on the GPU thread) at guest CPU/GPU
  // synchronization points. Hot-page bytes already compared since the last
  // epoch are not compared again until the next one (see
  // shared_memory_hot_page_check_epochs). GPU signals (fences, memory
  // writes) only start an epoch with shared_memory_hot_page_epoch_on_gpu_signals:
  // commands the CPU writes in response arrive in a later batch, which does.
  void AdvanceHotCheckEpoch(GuestSyncPoint kind);

  typedef void (*GlobalWatchCallback)(const std::unique_lock<std::recursive_mutex>& global_lock,
                                      void* context, uint32_t address_first, uint32_t address_last,
                                      bool invalidated_by_gpu);
  typedef void* GlobalWatchHandle;
  // Registers a callback invoked when something is invalidated in the GPU
  // memory copy by the CPU or (if triggered explicitly - such as by a resolve)
  // by the GPU. It will be fired for writes to pages previously requested, but
  // may also be fired regardless of whether it was used by GPU emulation - for
  // example, if the game changes protection level of a memory range containing
  // the watched range.
  //
  // The callback is called within the global critical region.
  GlobalWatchHandle RegisterGlobalWatch(GlobalWatchCallback callback, void* callback_context);
  void UnregisterGlobalWatch(GlobalWatchHandle handle);
  typedef void (*WatchCallback)(const std::unique_lock<std::recursive_mutex>& global_lock,
                                void* context, void* data, uint64_t argument,
                                bool invalidated_by_gpu);
  typedef void* WatchHandle;
  // Registers a callback invoked when the specified memory range is invalidated
  // in the GPU memory copy by the CPU or (if triggered explicitly - such as by
  // a resolve) by the GPU. It will be fired for writes to pages previously
  // requested, but may also be fired regardless of whether it was used by GPU
  // emulation - for example, if the game changes protection level of a memory
  // range containing the watched range.
  //
  // Generally the context is the subsystem pointer (for example, the texture
  // cache), the data is the object (such as a texture), and the argument is
  // additional subsystem/object-specific data (such as whether the range
  // belongs to the base mip level or to the rest of the mips).
  //
  // Called with the global critical region locked. Do NOT watch or unwatch
  // ranges from within it! The watch for the callback is cancelled after the
  // callback - the handle becomes invalid.
  WatchHandle WatchMemoryRange(uint32_t start, uint32_t length, WatchCallback callback,
                               void* callback_context, void* callback_data,
                               uint64_t callback_argument);
  // Unregisters previously registered watched memory range.
  void UnwatchMemoryRange(WatchHandle handle);

  // Checks if the range has been updated, uploads new data if needed and
  // ensures the host GPU memory backing the range are resident. Returns true if
  // the range has been fully updated and is usable.
  bool RequestRanges(const std::pair<uint32_t, uint32_t>* ranges, size_t count);
  bool RequestRange(uint32_t start, uint32_t length);

  // Deferred requests: while a list is set (by the draw preparation thread,
  // only around its vertex and index buffer requests), RequestRange only
  // appends the range to it; the encoding thread makes the requests later,
  // in draw order, with RequestRangeImmediate.
  struct DeferredRequest {
    uint32_t start;
    uint32_t length;
    RequestSource source;
  };
  void set_deferred_requests(std::vector<DeferredRequest>* deferred_requests) {
    deferred_requests_ = deferred_requests;
  }
  bool RequestRangeImmediate(uint32_t start, uint32_t length);
  // All of a draw's deferred requests under one request lock. Returns the
  // index of the first that failed, or count if all succeeded.
  size_t RequestDeferredRanges(const DeferredRequest* requests, size_t count);
  // For callers that need the global critical region around a GPU write
  // marking (RangeWrittenByGpu): take this first - the lock order is this,
  // then the global critical region.
  std::unique_lock<std::recursive_mutex> LockRequests() {
    return std::unique_lock<std::recursive_mutex>(request_mutex_);
  }

  // Marks the range and, if not exact_range, potentially its surroundings
  // (to up to the first GPU-written page, as an access violation exception
  // count optimization) as modified by the CPU, also invalidating GPU-written
  // pages directly in the range.
  std::pair<uint32_t, uint32_t> MemoryInvalidationCallback(uint32_t physical_address_start,
                                                           uint32_t length, bool exact_range);

  // Marks the range as containing GPU-generated data (such as resolves),
  // triggering modification callbacks, making it valid (so pages are not
  // copied from the main memory until they're modified by the CPU) and
  // protecting it. Before writing anything from the GPU side, RequestRange must
  // be called, to make sure, if the GPU writes don't overwrite *everything* in
  // the pages they touch, the CPU data is properly loaded to the unmodified
  // regions in those pages.
  void RangeWrittenByGpu(uint32_t start, uint32_t length);
  // True if every page of the range holds data the GPU wrote and the CPU has
  // not written since (still valid and GPU-written).
  bool IsRangeGpuWritten(uint32_t start, uint32_t length);

 protected:
  RequestSource request_source_ = RequestSource::kOther;
  // Set by ScopedRequestSource on the preparation thread and captured into the
  // deferred requests: its own cache line, because the encoding thread writes
  // request_source_ (and holds the request lock) the whole time - sharing one
  // cost the preparation thread ~3% at Bowerstone square.
  alignas(64) RequestSource prep_request_source_ = RequestSource::kOther;
  uint8_t prep_request_source_padding_[63] = {};
  SharedMemory(memory::Memory& memory);
  // Call in implementation-specific initialization.
  void InitializeCommon();
  void InitializeSparseHostGpuMemory(uint32_t granularity_log2);
  // Call last in implementation-specific shutdown, also callable from the
  // destructor.
  void ShutdownCommon();

  // Sparse allocations are 4 MB, so not too many of them are allocated, but
  // also not to waste too much memory for padding (with 16 MB there's too
  // much).
  static constexpr uint32_t kHostGpuMemoryOptimalSparseAllocationLog2 = 22;
  static_assert(kHostGpuMemoryOptimalSparseAllocationLog2 <= kBufferSizeLog2);

  memory::Memory& memory() const { return memory_; }

  uint32_t page_size_log2() const { return page_size_log2_; }

  uint32_t host_gpu_memory_sparse_granularity_log2() const {
    return host_gpu_memory_sparse_granularity_log2_;
  }

  // Allocations in the host buffer are aligned the same way as in the guest
  // physical memory (for instance, if an allocation is 64 KB, it can represent
  // 0-64 KB, 64-128 KB, 128-192 KB in the guest memory, and so on, but not
  // something like 16-80 KB. This is assumed by the rules for texture data
  // access in the texture cache.
  virtual bool AllocateSparseHostGpuMemoryRange(uint32_t offset_allocations,
                                                uint32_t length_allocations);

  // Mark the memory range as updated and protect it.
  void MakeRangeValid(uint32_t start, uint32_t length, bool written_by_gpu);

  // Uploads a range of host pages - only called if host GPU sparse memory
  // allocation succeeded if needed. While uploading, MakeRangeValid must be
  // called for each successfully uploaded range as early as possible, before
  // the memcpy, to make sure invalidation that happened during the CPU -> GPU
  // memcpy isn't missed (upload_page_ranges is in pages because of this -
  // MakeRangeValid has page granularity). upload_page_ranges are sorted in
  // ascending address order, so front and back can be used to determine the
  // overall bounds of pages to be uploaded.
  virtual bool UploadRanges(
      const std::vector<std::pair<uint32_t, uint32_t>>& upload_page_ranges) = 0;

  // Called after a range has been requested for GPU access (and uploaded if
  // needed) or written by the GPU.
  virtual void RangeAccessedByGpu(uint32_t start, uint32_t length) {}
  // Before a request or a GPU write marking that is not a deferred one: the
  // backend makes sure no deferred request still waiting covers the range
  // (otherwise that earlier draw would see the pages already valid).
  virtual void BeforeNonDeferredAccess(uint32_t start, uint32_t length) {}

 private:
  memory::Memory& memory_;

  // Log2 of invalidation granularity (the system page size, but the dependency
  // on it is not hard - the access callback takes a range as an argument, and
  // touched pages of the buffer of this size will be invalidated).
  uint32_t page_size_log2_;

  bool EnsureHostGpuMemoryAllocated(uint32_t start, uint32_t length);
  uint32_t host_gpu_memory_sparse_granularity_log2_ = UINT32_MAX;
  std::vector<uint64_t> host_gpu_memory_sparse_allocated_;
  uint32_t host_gpu_memory_sparse_allocations_ = 0;
  uint32_t host_gpu_memory_sparse_used_bytes_ = 0;

  void* memory_invalidation_callback_handle_ = nullptr;
  void* memory_data_provider_handle_ = nullptr;

  // Ranges that need to be uploaded, generated by GetRangesToUpload (a
  // persistently allocated vector).
  std::vector<std::pair<uint32_t, uint32_t>> upload_ranges_;

  // Mutex between the guest memory subsystem and the command processor, to be
  // locked when checking or updating validity of pages/ranges and when firing
  // watches.
  rex::thread::global_critical_region global_critical_region_;

  // ***************************************************************************
  // Things below should be fully protected by global_critical_region.
  // ***************************************************************************

  // Pages whose contents in the buffer are in sync with guest memory.
  std::vector<uint64_t> system_page_flags_valid_;
  // Subset of valid pages containing data written by the GPU.
  std::vector<uint64_t> system_page_flags_valid_and_gpu_written_;
  uint32_t num_system_page_flags_ = 0;

  // shared_memory_hot_pages: pages the CPU keeps rewriting after the GPU read
  // them. They are re-uploaded on every request instead of being write-watched,
  // because a write fault plus re-protection costs far more than copying a page.
  std::vector<uint64_t> hot_pages_;
  // Write invalidations per 64-page block since the last reset.
  std::vector<uint8_t> hot_block_invalidations_;
  uint32_t hot_frames_ = 0;
  bool PageHasRangeWatch(uint32_t page) const;
  // Contents of each hot page as of its last upload, so unchanged hot pages
  // are not uploaded again (an upload in the middle of a submission ends the
  // render pass).
  struct HotPageShadow {
    std::unique_ptr<uint8_t[]> data;
    // The 1/64 parts of the page (bit i = bytes [i, i + 1) * page size / 64)
    // found equal to guest memory (or snapshotted) during check epoch
    // verified_epoch, so requests in the same epoch skip comparing them again
    // - however scattered the requested bytes of the page are.
    uint32_t verified_epoch = 0;
    uint64_t verified_lines = 0;
  };
  std::unordered_map<uint32_t, HotPageShadow> hot_page_shadows_;
  // Per-request scratch buffers (request_mutex_ held).
  std::vector<std::pair<uint32_t, uint32_t>> merged_ranges_scratch_;
  bool merged_ranges_scratch_in_use_ = false;
  std::vector<std::pair<uint32_t, uint32_t>> hot_filter_kept_scratch_;
  // Advanced at every point where the guest CPU may legitimately have changed
  // memory the GPU already read (see AdvanceHotCheckEpoch). 0 = never.
  std::atomic<uint32_t> hot_check_epoch_{1};
  // Requests from the draw preparation and the encoding threads: the upload
  // state (upload_ranges_, the backend's upload buffers and upload command
  // buffer, submission access tracking) and the request cache.
  std::recursive_mutex request_mutex_;
  // Hot pages whose shadow must not be used (a watch was put on them); cleared
  // by the next snapshot.
  std::vector<uint64_t> hot_shadow_stale_;
  std::vector<DeferredRequest>* deferred_requests_ = nullptr;
  bool RequestRangesLocked(const std::pair<uint32_t, uint32_t>* ranges, size_t count);
  bool RequestRangeCachedLocked(uint32_t start, uint32_t length);

  // RequestRange results: a range requested successfully needs nothing more
  // while no page has become invalid, no hot page has changed state and - if
  // it covers hot pages - the hot check epoch is the same. Most draws request
  // vertex and index ranges that are already resident, and the full request
  // (allocation check, lock, page scan, hot page filter) cost more than the
  // rest of the draw preparation of their buffers.
  // validity_generation_ is advanced (under the global lock, from any thread)
  // whenever a page becomes invalid or the hot set or a hot page shadow
  // changes.
  std::atomic<uint64_t> validity_generation_{1};
  void AdvanceValidityGeneration() {
    validity_generation_.fetch_add(1, std::memory_order_acq_rel);
  }
  struct RequestCacheEntry {
    uint32_t start = 0;
    uint32_t length = 0;
    uint64_t generation = 0;
    uint32_t epoch = 0;
    bool covers_hot = false;
  };
  static constexpr uint32_t kRequestCacheSizeLog2 = 12;
  std::unique_ptr<RequestCacheEntry[]> request_cache_;
  bool RangeCoversHotPages(uint32_t start, uint32_t length) const;
  void FilterUnchangedHotPages(const std::vector<std::pair<uint32_t, uint32_t>>& byte_ranges);

  static std::pair<uint32_t, uint32_t> MemoryInvalidationCallbackThunk(
      void* context_ptr, uint32_t physical_address_start, uint32_t length, bool exact_range);

  struct GlobalWatch {
    GlobalWatchCallback callback;
    void* callback_context;
  };
  std::vector<GlobalWatch*> global_watches_;
  struct WatchNode;
  // Watched range placed by other GPU subsystems.
  struct WatchRange {
    union {
      struct {
        WatchCallback callback;
        void* callback_context;
        void* callback_data;
        uint64_t callback_argument;
        WatchNode* node_first;
        uint32_t page_first;
        uint32_t page_last;
      };
      WatchRange* next_free;
    };
  };
  // Node for faster checking of watches when pages have been written to - all
  // 512 MB are split into smaller equally sized buckets, and then ranges are
  // linearly checked.
  struct WatchNode {
    union {
      struct {
        WatchRange* range;
        // Link to another node of this watched range in the next bucket.
        WatchNode* range_node_next;
        // Links to nodes belonging to other watched ranges in the bucket.
        WatchNode* bucket_node_previous;
        WatchNode* bucket_node_next;
      };
      WatchNode* next_free;
    };
  };
  static constexpr uint32_t kWatchBucketSizeLog2 = 22;
  static constexpr uint32_t kWatchBucketCount = 1 << (kBufferSizeLog2 - kWatchBucketSizeLog2);
  WatchNode* watch_buckets_[kWatchBucketCount] = {};
  // Allocation from pools - taking new WatchRanges and WatchNodes from the free
  // list, and if there are none, creating a pool if the current one is fully
  // used, and linearly allocating from the current pool.
  static constexpr uint32_t kWatchRangePoolSize = 8192;
  static constexpr uint32_t kWatchNodePoolSize = 8192;
  std::vector<WatchRange*> watch_range_pools_;
  std::vector<WatchNode*> watch_node_pools_;
  uint32_t watch_range_current_pool_allocated_ = 0;
  uint32_t watch_node_current_pool_allocated_ = 0;
  WatchRange* watch_range_first_free_ = nullptr;
  WatchNode* watch_node_first_free_ = nullptr;
  // Triggers the watches (global and per-range), removing triggered range
  // watches.
  void FireWatches(uint32_t page_first, uint32_t page_last, bool invalidated_by_gpu);
  // Unlinks and frees the range and its nodes. Call this in the global critical
  // region.
  void UnlinkWatchRange(WatchRange* range);
};

}  // namespace rex::graphics
