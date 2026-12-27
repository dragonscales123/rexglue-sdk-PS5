#pragma once

// PS5 sampling profiler, enabled with REX_PROFILE=1 (see ps5_profiler.cpp).

#if defined(__PROSPERO__)
#include <atomic>
#include <cstdint>

#include <pthread.h>

namespace rex::ps5prof {
// Event counters, written to profile.txt (as per-second rates) each interval.
struct Counters {
  // Last presented frame: the guest's output size and the draw resolution
  // scale it's rendered at (debug overlay).
  std::atomic<uint32_t> guest_output_width{0};
  std::atomic<uint32_t> guest_output_height{0};
  std::atomic<uint32_t> draw_scale_x{1};
  std::atomic<uint32_t> draw_scale_y{1};
  std::atomic<uint64_t> mprotect_calls{0};
  std::atomic<uint64_t> mprotect_bytes{0};
  std::atomic<uint64_t> invalidations{0};    // shared-memory invalidations (mostly write faults)
  std::atomic<uint64_t> invalidated_bytes_fault{0};  // widened ranges from write faults
  std::atomic<uint64_t> invalidated_bytes_exact{0};  // exact ranges (heap protect/free, etc.)
  std::atomic<uint64_t> gpu_written_bytes{0};        // resolves/memexport marking pages GPU-written
  std::atomic<uint64_t> upload_calls{0};     // shared-memory upload batches
  std::atomic<uint64_t> upload_bytes{0};
  std::atomic<uint64_t> hot_page_bytes{0};   // uploaded bytes left unwatched (hot pages)
  std::atomic<uint64_t> hot_compared_bytes{0};  // hot-page bytes compared with the last upload
  std::atomic<uint64_t> hot_skipped_bytes{0};   // ...skipped (already compared this epoch)
  std::atomic<uint64_t> hot_check_epochs{0};    // hot-page check epochs started
  // Guest CPU/GPU sync points by kind (graphics::GuestSyncPoint): batch,
  // wait, interrupt, swap, GPU signal.
  std::atomic<uint64_t> sync_points[5] = {};
  std::atomic<uint64_t> watch_fires{0};  // range (texture) watches fired by CPU writes
  // Blocking GPU fence waits on the GPU thread by reason (VulkanCommandProcessor::
  // FenceWaitReason: other, frame limit, memexport, resolve readback, occlusion).
  std::atomic<uint64_t> fence_waits[5] = {};
  std::atomic<uint64_t> fence_wait_ns[5] = {};
  std::atomic<uint64_t> queue_submits{0};
  std::atomic<uint64_t> draws{0};  // guest draws issued on the GPU thread
  std::atomic<uint64_t> fetch_dwords_written{0};  // texture/vertex fetch constant dwords written
  std::atomic<uint64_t> fetch_dwords_changed{0};  // ...whose value actually changed
  // Float constant and plain state register dwords written in bulk
  // (WriteRegistersFromMem) and how many of them changed.
  std::atomic<uint64_t> float_dwords_written{0};
  std::atomic<uint64_t> float_dwords_changed{0};
  std::atomic<uint64_t> state_dwords_written{0};
  std::atomic<uint64_t> state_dwords_changed{0};
  // Draw encoding queue (see VulkanCommandProcessor::encode_wait_counts_):
  // drains, packets waiting at drains, drain wait ns, sleeping drains, full
  // waits, full wait ns, encoding thread wake-ups; encoding thread sleeps.
  std::atomic<uint64_t> encode_wait[7] = {};
  std::atomic<uint64_t> encode_thread_sleeps{0};
  // Draw encoding queue drains by source (occlusion query, swap, submit every
  // N draws, primary buffer end, memexport, copy, end submission, other):
  // calls, and calls with packets still waiting.
  std::atomic<uint64_t> drain_calls[8] = {};
  std::atomic<uint64_t> drain_waits[8] = {};
  std::atomic<uint64_t> memexport_delivered{0};  // async memexport ranges written to guest memory
  std::atomic<uint64_t> memexport_skipped{0};    // ...skipped (the CPU wrote that memory since)
  // GPU execution time of queue submissions (timestamps at the start and end
  // of each command buffer), and submissions measured / not measured.
  std::atomic<uint64_t> gpu_busy_ns{0};
  std::atomic<uint64_t> gpu_timed_submits{0};
  std::atomic<uint64_t> gpu_untimed_submits{0};
  std::atomic<uint64_t> gpu_longest_submit_ns{0};
  // GPU idle time between consecutive timed submissions (end of one to the
  // start of the next on the GPU timestamp clock).
  std::atomic<uint64_t> gpu_gap_ns{0};
  // Submit thread: jobs, time each waited in the queue before being picked up,
  // time recording + vkQueueSubmit took.
  std::atomic<uint64_t> submit_jobs{0};
  std::atomic<uint64_t> submit_queue_ns{0};
  std::atomic<uint64_t> submit_record_ns{0};
  // Waits of the GPU command thread for the submit thread to put a submission
  // on the queue before awaiting its fence: count, time, jobs queued at start.
  std::atomic<uint64_t> submit_waits{0};
  std::atomic<uint64_t> submit_wait_ns{0};
  std::atomic<uint64_t> submit_wait_jobs{0};
  // Partial submissions by the encoding thread: [0] submit-every, [1] after a
  // memexport readback copy; preparation thread waits for them (count, time).
  std::atomic<uint64_t> partial_submits[2] = {};
  std::atomic<uint64_t> partial_waits{0};
  // PM4 parse thread: synchronous packets (waits for the command processor
  // thread, count and time) and time the command processor thread found
  // nothing parsed.
  std::atomic<uint64_t> parse_sync_waits{0};
  std::atomic<uint64_t> parse_sync_wait_ns{0};
  std::atomic<uint64_t> parse_consumer_idle_ns{0};
  // GPU command thread asleep in hinted WAIT_REG_MEMs (waiting for the guest).
  std::atomic<uint64_t> wait_reg_mem_ns{0};
  std::atomic<uint64_t> partial_wait_ns{0};
  // Shared memory requests by source (SharedMemory::RequestSource): calls,
  // requested bytes, hot-page bytes compared, bytes uploaded.
  std::atomic<uint64_t> request_calls[6] = {};
  std::atomic<uint64_t> request_bytes[6] = {};
  std::atomic<uint64_t> request_hot_compared[6] = {};
  std::atomic<uint64_t> request_uploaded[6] = {};
  std::atomic<uint64_t> request_tsc[6] = {};
  std::atomic<uint64_t> request_cache_hits[6] = {};
  // Encoding thread, TSC ticks: deferred requests, EncodeDraw, waits for the
  // shared memory request lock (and their count).
  std::atomic<uint64_t> encode_requests_tsc{0};
  std::atomic<uint64_t> encode_draw_tsc{0};
  std::atomic<uint64_t> encode_lock_wait_tsc{0};
  std::atomic<uint64_t> encode_lock_waits{0};
  // EncodeDraw sections, TSC ticks: render targets, pipeline, (pipeline bind
  // to) dynamic state, system constants, bindings, (bindings to) barrier
  // submission and render pass, draw and the rest.
  std::atomic<uint64_t> encode_section_tsc[8] = {};
  std::atomic<uint64_t> encode_append_tsc{0};  // AppendPrepCommandsToMain
  // Every 16th draw: thread CPU time and TSC ticks per EncodeDraw section.
  std::atomic<uint64_t> encode_section_sample_cpu_ns[8] = {};
  std::atomic<uint64_t> encode_section_sample_tsc[8] = {};  // RequestRange calls skipped (cached)  // time in RequestRanges, TSC ticks
  // Registers found different in the draw encoding register file copy check.
  std::atomic<uint64_t> encode_register_mismatches{0};  // since the last profile interval
};
Counters& counters();

// The thread registry runs always (cheap); sampling only with REX_PROFILE=1.
void RegisterCurrentThread(const char* name);
// CPU time consumed by the first registered thread whose name starts with
// name_prefix. False if there is none. The console cannot read another
// thread's CPU clock (pthread_getcpuclockid gives the caller's), so the thread
// is signalled and reads its own clock in the handler (costs nothing between
// queries).
bool ThreadCpuTimeNs(const char* name_prefix, uint64_t* cpu_ns);

void SetThreadName(pthread_t thread, const char* name);
void UnregisterCurrentThread();
}  // namespace rex::ps5prof
#endif
