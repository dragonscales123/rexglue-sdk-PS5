/**
 * PS5 sampling profiler (REX_PROFILE=1 in ps5-env.txt).
 *
 * Every thread started through rex::thread registers itself here. A sampler
 * thread interrupts each registered thread in turn with SIGPROF; the handler
 * records the interrupted instruction pointer. Every REX_PROFILE_INTERVAL
 * seconds (default 10) the hottest addresses of each busy thread are appended
 * to /app0/profile.txt as ELF offsets (rip - 0x400000), for symbolizing
 * against the unstripped link output (llvm-pie.elf).
 *
 * Samples outside the title's code (libc, kernel waits) are counted as
 * "outside", which for most threads means blocked.
 */

#include <x86intrin.h>
#include "ps5_profiler.h"

#if defined(__PROSPERO__)

#include <algorithm>
#include <array>
#include <map>
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <pthread_np.h>
#include <sys/cpuset.h>
#include <signal.h>
#include <sys/ucontext.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>

extern "C" char __eh_frame_hdr_start[] __attribute__((weak));

namespace rex::ps5prof {

Counters& counters() {
  static Counters c;
  return c;
}

namespace {

constexpr size_t kMaxThreads = 512;
constexpr uint64_t kLoadBase = 0x400000;

struct Slot {
  bool used = false;
  pthread_t thread{};
  uint64_t stack_hi = 0;  // one past the highest stack byte, 0 if unknown
  char name[32] = {};
  uint64_t total = 0;
  uint64_t outside = 0;
  std::unordered_map<uint64_t, uint32_t> hits;
  std::unordered_map<uint64_t, uint32_t> outside_hits;  // raw rips (libc, kernel)
  std::unordered_map<uint64_t, uint32_t> outside_callers;  // first title address on the stack
  std::map<std::array<uint64_t, 6>, uint32_t> outside_chains;  // first 6 title addresses
};

std::mutex g_lock;
Slot* g_slots = nullptr;  // kMaxThreads, allocated on first use
std::atomic<bool> g_enabled{false};
std::atomic<bool> g_started{false};

// Handshake with the signal handler (one sample in flight at a time).
// The handler tags its sample with the request number, so a late delivery
// (a thread that had SIGPROF blocked) is never counted for the wrong thread.
std::atomic<uint64_t> g_request_seq{0};
std::atomic<uint64_t> g_sample_rip{0};
std::atomic<uint64_t> g_sample_seq{0};
std::atomic<uint64_t> g_sample_caller{0};
std::atomic<uint64_t> g_sample_cpu_ns{0};  // the signalled thread's own CPU time
uint64_t g_sample_chain[6];  // written by the handler before g_sample_seq is published
uint64_t g_text_end = UINT64_MAX;  // set before the handler is installed
std::atomic<uint64_t> g_target_stack_hi{0};  // stack top of the thread being sampled
pthread_t g_target_thread{};  // so a late signal never uses another thread's stack top

uint64_t TextEnd() {
  return __eh_frame_hdr_start ? reinterpret_cast<uint64_t>(__eh_frame_hdr_start)
                              : UINT64_MAX;
}

void SigprofHandler(int, siginfo_t*, void* context) {
  // The interrupted code may be about to read errno; clock_gettime can set it.
  const int saved_errno = errno;
  auto* uc = static_cast<ucontext_t*>(context);
  const uint64_t seq = g_request_seq.load(std::memory_order_acquire);
  const uint64_t rip = uint64_t(uc->uc_mcontext.mc_rip);
  uint64_t caller = 0;
  for (auto& v : g_sample_chain) v = 0;
  if (rip < kLoadBase || rip >= g_text_end) {
    // In a library or a system call: the title return addresses on the stack
    // name who made the call (heuristic, no frame pointers; 160 words above rsp).
    const uint64_t* sp = reinterpret_cast<const uint64_t*>(uc->uc_mcontext.mc_rsp);
    // Never read past the thread's stack top; without one, stay in rsp's page.
    uint64_t limit = g_target_stack_hi.load(std::memory_order_acquire);
    if (!pthread_equal(pthread_self(), g_target_thread)) limit = 0;
    const uint64_t rsp = uint64_t(uc->uc_mcontext.mc_rsp);
    if (limit <= rsp) limit = (rsp | 0x3FFFull) + 1;
    const int words = int(std::min<uint64_t>(160, (limit - rsp) / 8));
    int found = 0;
    for (int i = 0; i < words && found < 6; ++i) {
      const uint64_t v = sp[i];
      if (v >= kLoadBase && v < g_text_end) {
        if (!found) caller = v;
        g_sample_chain[found++] = v;
      }
    }
  }
  g_sample_caller.store(caller, std::memory_order_relaxed);
  g_sample_rip.store(rip, std::memory_order_relaxed);
  timespec cpu_ts;
  g_sample_cpu_ns.store(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_ts) == 0
                            ? uint64_t(cpu_ts.tv_sec) * 1000000000ull + uint64_t(cpu_ts.tv_nsec)
                            : 0,
                        std::memory_order_relaxed);
  g_sample_seq.store(seq, std::memory_order_release);
  errno = saved_errno;
}

uint64_t NowNs() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

void SleepNs(uint64_t ns) {
  timespec ts{time_t(ns / 1000000000ull), long(ns % 1000000000ull)};
  nanosleep(&ts, nullptr);
}

void Dump(int fd, double seconds) {
  const uint64_t text_end = TextEnd();
  std::vector<std::pair<uint64_t, size_t>> busy;  // (in-title samples, slot)
  for (size_t i = 0; i < kMaxThreads; ++i) {
    Slot& s = g_slots[i];
    if (s.total) busy.emplace_back(s.total - s.outside, i);
  }
  std::sort(busy.begin(), busy.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

  time_t wall = time(nullptr);
  struct tm tmv;
  localtime_r(&wall, &tmv);
  char header[256];
  int n = snprintf(header, sizeof(header), "=== %02d:%02d:%02d interval %.1fs\n", tmv.tm_hour,
                   tmv.tm_min, tmv.tm_sec, seconds);
  write(fd, header, size_t(n));
  {
    // The counters are cumulative (the performance overlay reads them too).
    struct Snapshot {
      uint64_t v[9];
    };
    static Snapshot previous{};
    Counters& counters_now = counters();
    Snapshot now{{counters_now.mprotect_calls.load(), counters_now.mprotect_bytes.load(),
                  counters_now.invalidations.load(), counters_now.invalidated_bytes_fault.load(),
                  counters_now.invalidated_bytes_exact.load(), counters_now.gpu_written_bytes.load(),
                  counters_now.upload_calls.load(), counters_now.upload_bytes.load(),
                  counters_now.hot_page_bytes.load()}};
    struct Delta {
      std::atomic<uint64_t> mprotect_calls, mprotect_bytes, invalidations, invalidated_bytes_fault,
          invalidated_bytes_exact, gpu_written_bytes, upload_calls, upload_bytes, hot_page_bytes;
    } c;
    std::atomic<uint64_t>* fields[9] = {&c.mprotect_calls,         &c.mprotect_bytes,
                                        &c.invalidations,          &c.invalidated_bytes_fault,
                                        &c.invalidated_bytes_exact, &c.gpu_written_bytes,
                                        &c.upload_calls,           &c.upload_bytes,
                                        &c.hot_page_bytes};
    for (int k = 0; k < 9; ++k) fields[k]->store(now.v[k] - previous.v[k]);
    previous = now;
    const double inv = seconds > 0 ? 1.0 / seconds : 0.0;
    n = snprintf(header, sizeof(header),
                 "counters/s: mprotect %.0f (%.1f MB) invalidations %.0f (fault %.1f MB, "
                 "exact %.1f MB, gpu-written %.1f MB) uploads %.0f (%.1f MB, hot %.1f MB)\n",
                 double(c.mprotect_calls.exchange(0)) * inv,
                 double(c.mprotect_bytes.exchange(0)) * inv / 1048576.0,
                 double(c.invalidations.exchange(0)) * inv,
                 double(c.invalidated_bytes_fault.exchange(0)) * inv / 1048576.0,
                 double(c.invalidated_bytes_exact.exchange(0)) * inv / 1048576.0,
                 double(c.gpu_written_bytes.exchange(0)) * inv / 1048576.0,
                 double(c.upload_calls.exchange(0)) * inv,
                 double(c.upload_bytes.exchange(0)) * inv / 1048576.0,
                 double(c.hot_page_bytes.exchange(0)) * inv / 1048576.0);
    write(fd, header, size_t(n));
    // Hot-page check volume (cumulative counters only read here).
    static uint64_t previous_hot[9] = {};
    const uint64_t hot_now[9] = {counters_now.hot_compared_bytes.load(),
                                 counters_now.hot_skipped_bytes.load(),
                                 counters_now.hot_check_epochs.load(),
                                 counters_now.sync_points[0].load(),
                                 counters_now.sync_points[1].load(),
                                 counters_now.sync_points[2].load(),
                                 counters_now.sync_points[3].load(),
                                 counters_now.sync_points[4].load(),
                                 counters_now.watch_fires.load()};
    double d[9];
    for (int k = 0; k < 9; ++k) {
      d[k] = double(hot_now[k] - previous_hot[k]) * inv;
      previous_hot[k] = hot_now[k];
    }
    n = snprintf(header, sizeof(header),
                 "hot-check/s: compared %.1f MB, skipped %.1f MB, epochs %.0f | sync points: "
                 "batch %.0f, wait %.0f, interrupt %.0f, swap %.0f, gpu-signal %.0f | "
                 "watches fired %.0f\n",
                 d[0] / 1048576.0, d[1] / 1048576.0, d[2], d[3], d[4], d[5], d[6], d[7], d[8]);
    write(fd, header, size_t(n));
    // GPU fence waits: count/s and ms/s by reason, and queue submissions/s.
    static uint64_t previous_fence[14] = {};
    uint64_t fence_now[14];
    for (int k = 0; k < 5; ++k) {
      fence_now[k] = counters_now.fence_waits[k].load();
      fence_now[5 + k] = counters_now.fence_wait_ns[k].load();
    }
    fence_now[10] = counters_now.queue_submits.load();
    fence_now[11] = counters_now.memexport_delivered.load();
    fence_now[12] = counters_now.memexport_skipped.load();
    fence_now[13] = counters_now.draws.load();
    double f[14];
    for (int k = 0; k < 14; ++k) {
      f[k] = double(fence_now[k] - previous_fence[k]) * inv;
      previous_fence[k] = fence_now[k];
    }
    n = snprintf(header, sizeof(header),
                 "fence-wait/s (count, ms): frame-limit %.0f %.1f, memexport %.0f %.1f, "
                 "resolve %.0f %.1f, occlusion %.0f %.1f, other %.0f %.1f | submits %.0f, "
                 "draws %.0f | memexport async delivered %.0f skipped %.0f\n",
                 f[1], f[6] / 1e6, f[2], f[7] / 1e6, f[3], f[8] / 1e6, f[4], f[9] / 1e6, f[0],
                 f[5] / 1e6, f[10], f[13], f[11], f[12]);
    write(fd, header, size_t(n));
    static uint64_t previous_fetch[2] = {};
    const uint64_t fetch_now[2] = {counters_now.fetch_dwords_written.load(),
                                   counters_now.fetch_dwords_changed.load()};
    static uint64_t previous_bulk[4] = {};
    const uint64_t bulk_now[4] = {
        counters_now.float_dwords_written.load(), counters_now.float_dwords_changed.load(),
        counters_now.state_dwords_written.load(), counters_now.state_dwords_changed.load()};
    n = snprintf(header, sizeof(header),
                 "fetch-constants/s: dwords written %.0f, changed %.0f | float constants written "
                 "%.0f, changed %.0f | state written %.0f, changed %.0f\n",
                 double(fetch_now[0] - previous_fetch[0]) * inv,
                 double(fetch_now[1] - previous_fetch[1]) * inv,
                 double(bulk_now[0] - previous_bulk[0]) * inv,
                 double(bulk_now[1] - previous_bulk[1]) * inv,
                 double(bulk_now[2] - previous_bulk[2]) * inv,
                 double(bulk_now[3] - previous_bulk[3]) * inv);
    for (int k = 0; k < 4; ++k) {
      previous_bulk[k] = bulk_now[k];
    }
    previous_fetch[0] = fetch_now[0];
    previous_fetch[1] = fetch_now[1];
    write(fd, header, size_t(n));
    static uint64_t previous_encode[8] = {};
    uint64_t encode_now[8];
    for (int k = 0; k < 7; ++k) {
      encode_now[k] = counters_now.encode_wait[k].load();
    }
    encode_now[7] = counters_now.encode_thread_sleeps.load();
    double e[8];
    for (int k = 0; k < 8; ++k) {
      e[k] = double(encode_now[k] - previous_encode[k]) * inv;
      previous_encode[k] = encode_now[k];
    }
    n = snprintf(header, sizeof(header),
                 "encode-queue/s: drains %.0f (avg %.1f waiting) %.1f ms, slept %.0f | full "
                 "waits %.0f %.1f ms | encoder sleeps %.0f, wakes %.0f\n",
                 e[0], e[0] > 0 ? e[1] / e[0] : 0.0, e[2] / 1e6, e[3], e[4], e[5] / 1e6, e[7],
                 e[6]);
    write(fd, header, size_t(n));
    static uint64_t previous_drain[16] = {};
    double dr[16];
    for (int k = 0; k < 8; ++k) {
      uint64_t calls = counters_now.drain_calls[k].load();
      uint64_t waits = counters_now.drain_waits[k].load();
      dr[k] = double(calls - previous_drain[k]) * inv;
      dr[8 + k] = double(waits - previous_drain[8 + k]) * inv;
      previous_drain[k] = calls;
      previous_drain[8 + k] = waits;
    }
    n = snprintf(header, sizeof(header),
                 "drains/s (calls/waited): occlusion %.0f/%.0f, swap %.0f/%.0f, submit-every "
                 "%.0f/%.0f, primary-end %.0f/%.0f, memexport %.0f/%.0f, copy %.0f/%.0f, "
                 "end-submission %.0f/%.0f, other %.0f/%.0f\n",
                 dr[0], dr[8], dr[1], dr[9], dr[2], dr[10], dr[3], dr[11], dr[4], dr[12], dr[5],
                 dr[13], dr[6], dr[14], dr[7], dr[15]);
    write(fd, header, size_t(n));
    static uint64_t previous_gpu[3] = {};
    const uint64_t gpu_now[3] = {counters_now.gpu_busy_ns.load(),
                                 counters_now.gpu_timed_submits.load(),
                                 counters_now.gpu_untimed_submits.load()};
    const uint64_t gpu_longest_ns = counters_now.gpu_longest_submit_ns.exchange(0);
    const uint64_t encode_register_mismatches =
        counters_now.encode_register_mismatches.exchange(0);
    const double gpu_busy_ms = double(gpu_now[0] - previous_gpu[0]) * inv / 1e6;
    n = snprintf(header, sizeof(header),
                 "gpu-time/s: busy %.1f ms (%.0f%%), longest submission %.2f ms | timed %.0f, "
                 "untimed %.0f | encode register mismatches %llu\n",
                 gpu_busy_ms, gpu_busy_ms / 10.0, double(gpu_longest_ns) / 1e6,
                 double(gpu_now[1] - previous_gpu[1]) * inv,
                 double(gpu_now[2] - previous_gpu[2]) * inv,
                 (unsigned long long)encode_register_mismatches);
    for (int k = 0; k < 3; ++k) {
      previous_gpu[k] = gpu_now[k];
    }
    write(fd, header, size_t(n));
    static uint64_t previous_submit[7] = {};
    const uint64_t submit_now[7] = {
        counters_now.gpu_gap_ns.load(),      counters_now.submit_jobs.load(),
        counters_now.submit_queue_ns.load(), counters_now.submit_record_ns.load(),
        counters_now.submit_waits.load(),    counters_now.submit_wait_ns.load(),
        counters_now.submit_wait_jobs.load()};
    double sd[7];
    for (int k = 0; k < 7; ++k) {
      sd[k] = double(submit_now[k] - previous_submit[k]) * inv;
      previous_submit[k] = submit_now[k];
    }
    n = snprintf(header, sizeof(header),
                 "submit-thread/s: gpu idle between submissions %.1f ms | jobs %.0f, queued "
                 "avg %.3f ms, record+submit avg %.3f ms (busy %.1f ms) | waits for it %.0f, "
                 "%.1f ms, jobs ahead avg %.1f\n",
                 sd[0] / 1e6, sd[1], sd[1] ? sd[2] / sd[1] / 1e6 : 0.0,
                 sd[1] ? sd[3] / sd[1] / 1e6 : 0.0, sd[3] / 1e6, sd[4], sd[5] / 1e6,
                 sd[4] ? sd[6] / sd[4] : 0.0);
    write(fd, header, size_t(n));
    {
      static uint64_t previous_partial[4] = {};
      const uint64_t partial_now[4] = {
          counters_now.partial_submits[0].load(), counters_now.partial_submits[1].load(),
          counters_now.partial_waits.load(), counters_now.partial_wait_ns.load()};
      double pd[4];
      for (int k = 0; k < 4; ++k) {
        pd[k] = double(partial_now[k] - previous_partial[k]) * inv;
        previous_partial[k] = partial_now[k];
      }
      n = snprintf(header, sizeof(header),
                   "partial-submits/s: every %.0f, memexport %.0f | memexport waits %.0f, "
                   "%.1f ms\n",
                   pd[0], pd[1], pd[2], pd[3] / 1e6);
      write(fd, header, size_t(n));
      static uint64_t previous_parse[3] = {};
      const uint64_t parse_now[3] = {counters_now.parse_sync_waits.load(),
                                     counters_now.parse_sync_wait_ns.load(),
                                     counters_now.parse_consumer_idle_ns.load()};
      double qd[3];
      for (int k = 0; k < 3; ++k) {
        qd[k] = double(parse_now[k] - previous_parse[k]) * inv;
        previous_parse[k] = parse_now[k];
      }
      n = snprintf(header, sizeof(header),
                   "parse/s: sync waits %.0f, %.1f ms | command processor idle %.1f ms\n",
                   qd[0], qd[1] / 1e6, qd[2] / 1e6);
      write(fd, header, size_t(n));
    }
    static uint64_t previous_request[36] = {};
    double rq[36];
    for (int k = 0; k < 6; ++k) {
      const uint64_t now6[6] = {counters_now.request_calls[k].load(),
                                counters_now.request_bytes[k].load(),
                                counters_now.request_hot_compared[k].load(),
                                counters_now.request_uploaded[k].load(),
                                counters_now.request_tsc[k].load(),
                                counters_now.request_cache_hits[k].load()};
      for (int m = 0; m < 6; ++m) {
        rq[k * 6 + m] = double(now6[m] - previous_request[k * 6 + m]) * inv;
        previous_request[k * 6 + m] = now6[m];
      }
    }
    static const char* const kSourceNames[6] = {"other",   "vertex",    "index",
                                                "texture", "memexport", "resolve"};
    char request_line[640];
    static uint64_t previous_tsc = 0;
    const uint64_t tsc_now = __rdtsc();
    const double tsc_mhz = previous_tsc ? double(tsc_now - previous_tsc) * inv / 1e6 : 0.0;
    previous_tsc = tsc_now;
    int w = snprintf(request_line, sizeof(request_line),
                     "requests/s (tsc %.0f MHz; calls+cached, MB requested/compared/uploaded, Mtsc):",
                     tsc_mhz);
    for (int k = 0; k < 6 && w > 0 && size_t(w) < sizeof(request_line); ++k) {
      w += snprintf(request_line + w, sizeof(request_line) - size_t(w), " %s %.0f+%.0f %.1f/%.1f/%.1f %.1f%s",
                    kSourceNames[k], rq[k * 6], rq[k * 6 + 5], rq[k * 6 + 1] / 1048576.0,
                    rq[k * 6 + 2] / 1048576.0, rq[k * 6 + 3] / 1048576.0, rq[k * 6 + 4] / 1e6,
                    k < 5 ? "," : "\n");
    }
    if (w > 0) {
      write(fd, request_line, std::min(size_t(w), sizeof(request_line) - 1));
    }
    static uint64_t previous_encode_thread[4] = {};
    const uint64_t encode_thread_now[4] = {
        counters_now.encode_requests_tsc.load(), counters_now.encode_draw_tsc.load(),
        counters_now.encode_lock_wait_tsc.load(), counters_now.encode_lock_waits.load()};
    double etd[4];
    for (int k = 0; k < 4; ++k) {
      etd[k] = double(encode_thread_now[k] - previous_encode_thread[k]) * inv;
      previous_encode_thread[k] = encode_thread_now[k];
    }
    const double tsc_per_ms = tsc_mhz > 0.0 ? tsc_mhz * 1000.0 : 1.6e6;
    n = snprintf(header, sizeof(header),
                 "encode-thread/s: deferred requests %.1f ms, EncodeDraw %.1f ms, request lock "
                 "waits %.0f (%.1f ms)\n",
                 etd[0] / tsc_per_ms, etd[1] / tsc_per_ms, etd[3], etd[2] / tsc_per_ms);
    write(fd, header, size_t(n));
    static uint64_t previous_append = 0;
    const uint64_t append_now = counters_now.encode_append_tsc.load();
    const double append_ms = double(append_now - previous_append) * inv / tsc_per_ms;
    previous_append = append_now;
    static uint64_t previous_sections[8] = {};
    double sec[8];
    for (int k = 0; k < 8; ++k) {
      const uint64_t now_k = counters_now.encode_section_tsc[k].load();
      sec[k] = double(now_k - previous_sections[k]) * inv / tsc_per_ms;
      previous_sections[k] = now_k;
    }
    n = snprintf(header, sizeof(header),
                 "encode-draw/s ms: prep append %.1f | rt %.1f, pipeline %.1f, dynamic %.1f, sysconst %.1f, "
                 "bindings %.1f, mid %.1f, barriers+pass %.1f, draw+rest %.1f\n",
                 append_ms, sec[0], sec[1], sec[2], sec[3], sec[4], sec[5], sec[6], sec[7]);
    write(fd, header, size_t(n));
    // Share of each section's wall time spent running (sampled draws).
    static uint64_t previous_sample_cpu[8] = {}, previous_sample_tsc[8] = {};
    double busy[8];
    for (int k = 0; k < 8; ++k) {
      const uint64_t cpu_k = counters_now.encode_section_sample_cpu_ns[k].load();
      const uint64_t tsc_k = counters_now.encode_section_sample_tsc[k].load();
      const double wall_ns = double(tsc_k - previous_sample_tsc[k]) / (tsc_per_ms / 1e6);
      busy[k] = wall_ns > 0.0 ? 100.0 * double(cpu_k - previous_sample_cpu[k]) / wall_ns : 0.0;
      previous_sample_cpu[k] = cpu_k;
      previous_sample_tsc[k] = tsc_k;
    }
    n = snprintf(header, sizeof(header),
                 "encode-draw running %%: rt %.0f, pipeline %.0f, dynamic %.0f, sysconst %.0f, "
                 "bindings %.0f, mid %.0f, barriers+pass %.0f, draw+rest %.0f\n",
                 busy[0], busy[1], busy[2], busy[3], busy[4], busy[5], busy[6], busy[7]);
    write(fd, header, size_t(n));
  }

  size_t shown = 0;
  for (auto& [in_title, index] : busy) {
    Slot& s = g_slots[index];
    if (shown < 12 && in_title) {
      ++shown;
      std::vector<std::pair<uint32_t, uint64_t>> top;
      top.reserve(s.hits.size());
      for (auto& [rip, count] : s.hits) top.emplace_back(count, rip);
      std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      std::string out;
      char line[256];
      snprintf(line, sizeof(line), "thread \"%s\" samples=%llu in-title=%llu outside=%llu\n",
               s.name, (unsigned long long)s.total, (unsigned long long)in_title,
               (unsigned long long)s.outside);
      out += line;
      size_t limit = std::min<size_t>(top.size(), 300);
      for (size_t k = 0; k < limit; ++k) {
        if (top[k].first < 2 && k >= 40) break;
        snprintf(line, sizeof(line), "  %u 0x%llx\n", top[k].first,
                 (unsigned long long)(top[k].second - kLoadBase));
        out += line;
      }
      // Outside the title: raw addresses (module code such as libc, or a
      // kernel wait), so busy library time can be told from blocking.
      std::vector<std::pair<uint32_t, uint64_t>> outside;
      for (auto& [rip, count] : s.outside_hits) outside.emplace_back(count, rip);
      std::sort(outside.begin(), outside.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      for (size_t k = 0; k < std::min<size_t>(outside.size(), 25); ++k) {
        snprintf(line, sizeof(line), "  o %u 0x%llx\n", outside[k].first,
                 (unsigned long long)outside[k].second);
        out += line;
      }
      std::vector<std::pair<uint32_t, uint64_t>> callers;
      for (auto& [caller, count] : s.outside_callers) callers.emplace_back(count, caller);
      std::sort(callers.begin(), callers.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      for (size_t k = 0; k < std::min<size_t>(callers.size(), 40); ++k) {
        snprintf(line, sizeof(line), "  c %u 0x%llx\n", callers[k].first,
                 (unsigned long long)(callers[k].second ? callers[k].second - kLoadBase : 0));
        out += line;
      }
      std::vector<std::pair<uint32_t, const std::array<uint64_t, 6>*>> chains;
      for (auto& [chain, count] : s.outside_chains) chains.emplace_back(count, &chain);
      std::sort(chains.begin(), chains.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      for (size_t k = 0; k < std::min<size_t>(chains.size(), 30); ++k) {
        int m = snprintf(line, sizeof(line), "  k %u", chains[k].first);
        for (uint64_t v : *chains[k].second) {
          m += snprintf(line + m, sizeof(line) - size_t(m), " 0x%llx",
                        (unsigned long long)(v ? v - kLoadBase : 0));
        }
        snprintf(line + m, sizeof(line) - size_t(m), "\n");
        out += line;
      }
      write(fd, out.data(), out.size());
    }
    s.total = 0;
    s.outside = 0;
    s.hits.clear();
    s.outside_hits.clear();
    s.outside_callers.clear();
    s.outside_chains.clear();
  }
  (void)text_end;
}

void SamplerMain() {
  const char* hz_env = getenv("REX_PROFILE_HZ");
  const char* interval_env = getenv("REX_PROFILE_INTERVAL");
  uint64_t hz = hz_env ? strtoull(hz_env, nullptr, 10) : 250;
  if (!hz) hz = 250;
  double interval_s = interval_env ? atof(interval_env) : 10.0;
  if (interval_s < 1.0) interval_s = 1.0;
  const uint64_t round_ns = 1000000000ull / hz;
  const uint64_t text_end = TextEnd();

  int fd = open("/app0/profile.txt", O_WRONLY | O_CREAT | O_TRUNC | O_APPEND, 0666);
  if (fd < 0) return;
  char hello[160];
  int n = snprintf(hello, sizeof(hello),
                   "profile: %llu Hz per thread, %.1fs intervals, offsets are rip-0x400000, "
                   "text end 0x%llx\n",
                   (unsigned long long)hz, interval_s,
                   (unsigned long long)(text_end == UINT64_MAX ? 0 : text_end - kLoadBase));
  write(fd, hello, size_t(n));

  const pthread_t self = pthread_self();
  uint64_t interval_start = NowNs();
  while (true) {
    const uint64_t round_start = NowNs();
    {
      std::lock_guard<std::mutex> lock(g_lock);
      for (size_t i = 0; i < kMaxThreads; ++i) {
        Slot& s = g_slots[i];
        if (!s.used || pthread_equal(s.thread, self)) continue;
        g_target_thread = s.thread;
        g_target_stack_hi.store(s.stack_hi, std::memory_order_release);
        const uint64_t seq = g_request_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (pthread_kill(s.thread, SIGPROF) != 0) continue;
        // The thread may be off-core; give it up to 2 ms to take the signal.
        const uint64_t wait_start = NowNs();
        bool got = false;
        while (!(got = g_sample_seq.load(std::memory_order_acquire) == seq)) {
          if (NowNs() - wait_start > 2000000ull) break;
          sched_yield();
        }
        if (!got) continue;
        const uint64_t rip = g_sample_rip.load(std::memory_order_relaxed);
        ++s.total;
        if (rip < kLoadBase || rip >= text_end) {
          ++s.outside;
          ++s.outside_hits[rip];
          ++s.outside_callers[g_sample_caller.load(std::memory_order_relaxed)];
          std::array<uint64_t, 6> chain;
          for (int k = 0; k < 6; ++k) chain[k] = g_sample_chain[k];
          ++s.outside_chains[chain];
        } else {
          ++s.hits[rip];
        }
      }
      const uint64_t now = NowNs();
      if (now - interval_start >= uint64_t(interval_s * 1e9)) {
        Dump(fd, double(now - interval_start) / 1e9);
        interval_start = now;
      }
    }
    const uint64_t spent = NowNs() - round_start;
    if (spent < round_ns) SleepNs(round_ns - spent);
  }
}

void* SamplerThread(void*) {
  pthread_set_name_np(pthread_self(), "rex profiler");
  SamplerMain();
  return nullptr;
}

std::atomic<bool> g_registry_ready{false};

void StartIfEnabled() {
  bool expected = false;
  if (!g_started.compare_exchange_strong(expected, true)) {
    // Another thread is setting up; registration needs the slots.
    while (!g_registry_ready.load(std::memory_order_acquire)) sched_yield();
    return;
  }
  g_slots = new Slot[kMaxThreads];
  g_text_end = TextEnd();
  // SIGPROF serves both the sampler and per-thread CPU time queries.
  struct sigaction action{};
  action.sa_flags = SA_SIGINFO | SA_RESTART;
  action.sa_sigaction = SigprofHandler;
  sigemptyset(&action.sa_mask);
  const bool handler_installed = sigaction(SIGPROF, &action, nullptr) == 0;
  g_registry_ready.store(true, std::memory_order_release);
  const char* env = getenv("REX_PROFILE");
  if (!env || !*env || *env == '0' || !handler_installed) return;
  g_enabled.store(true, std::memory_order_release);
  pthread_t thread;
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setstacksize(&attr, 512 * 1024);
  pthread_create(&thread, &attr, SamplerThread, nullptr);
  pthread_attr_destroy(&attr);
}

Slot* FindLocked(pthread_t thread) {
  for (size_t i = 0; i < kMaxThreads; ++i) {
    if (g_slots[i].used && pthread_equal(g_slots[i].thread, thread)) return &g_slots[i];
  }
  return nullptr;
}

}  // namespace

namespace {
// PS5_PIN_THREADS (ps5-env.txt), e.g. "GPU Commands:6;GPU Encode:8;GPU Parse:10+11":
// a thread whose name starts with a listed prefix is pinned to those logical
// CPUs. Results (and the CPUs the process may use) go to /app0/pin.txt.
void PinLog(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void PinLog(const char* fmt, ...) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  static FILE* file = fopen("/app0/pin.txt", "w");
  if (!file) return;
  va_list args;
  va_start(args, fmt);
  vfprintf(file, fmt, args);
  va_end(args);
  fflush(file);
}
// The kernel's CPU set size is not necessarily the userland cpuset_t's (an
// earlier attempt got ERANGE): try the sizes in turn, remember the first that
// works.
int g_cpuset_bytes = 0;
int GetAffinity(pthread_t thread, uint64_t* mask) {
  uint64_t buffer[16] = {};
  const int sizes[] = {g_cpuset_bytes, 8, 16, 32, 64, 128};
  int result = EINVAL;
  for (int size : sizes) {
    if (size <= 0) continue;
    result = pthread_getaffinity_np(thread, size_t(size), reinterpret_cast<cpuset_t*>(buffer));
    if (result == 0) {
      g_cpuset_bytes = size;
      *mask = buffer[0];
      return 0;
    }
  }
  return result;
}
int SetAffinity(pthread_t thread, uint64_t mask) {
  uint64_t buffer[16] = {};
  buffer[0] = mask;
  const int sizes[] = {g_cpuset_bytes, 8, 16, 32, 64, 128};
  int result = EINVAL;
  for (int size : sizes) {
    if (size <= 0) continue;
    result = pthread_setaffinity_np(thread, size_t(size), reinterpret_cast<cpuset_t*>(buffer));
    if (result == 0) {
      g_cpuset_bytes = size;
      return 0;
    }
  }
  return result;
}
void MaybePinThread(pthread_t thread, const char* name) {
  static std::once_flag report_once;
  std::call_once(report_once, [thread]() {
    uint64_t mask = 0;
    const int result = GetAffinity(thread, &mask);
    PinLog("process CPUs (first registered thread): mask 0x%016llx (%s, set size %d bytes)\n",
           (unsigned long long)mask, result == 0 ? "ok" : strerror(result), g_cpuset_bytes);
  });
  const char* spec = getenv("PS5_PIN_THREADS");
  if (!spec || !name || !*name) {
    return;
  }
  for (const char* entry = spec; entry && *entry;) {
    const char* end = strchr(entry, ';');
    const char* colon = static_cast<const char*>(
        memchr(entry, ':', end ? size_t(end - entry) : strlen(entry)));
    if (colon) {
      const size_t prefix_len = size_t(colon - entry);
      if (prefix_len && strncmp(name, entry, prefix_len) == 0) {
        uint64_t mask = 0;
        const char* p = colon + 1;
        while (p && *p && p != end) {
          char* next = nullptr;
          long cpu = strtol(p, &next, 10);
          if (next == p) break;
          if (cpu >= 0 && cpu < 64) mask |= uint64_t(1) << cpu;
          p = (*next == '+') ? next + 1 : nullptr;
        }
        const int result = SetAffinity(thread, mask);
        uint64_t now = 0;
        GetAffinity(thread, &now);
        PinLog("%s -> mask 0x%llx: %s (now 0x%llx)\n", name, (unsigned long long)mask,
               result == 0 ? "ok" : strerror(result), (unsigned long long)now);
        return;
      }
    }
    entry = end ? end + 1 : nullptr;
  }
}
}  // namespace

void RegisterCurrentThread(const char* name) {
  MaybePinThread(pthread_self(), name);
  StartIfEnabled();
  if (!g_registry_ready.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lock(g_lock);
  pthread_t self = pthread_self();
  Slot* slot = FindLocked(self);
  if (!slot) {
    for (size_t i = 0; i < kMaxThreads; ++i) {
      if (!g_slots[i].used) {
        slot = &g_slots[i];
        slot->used = true;
        slot->thread = self;
        slot->name[0] = '\0';
        slot->stack_hi = 0;
        pthread_attr_t attr;
        if (pthread_attr_init(&attr) == 0) {
          void* stack_addr = nullptr;
          size_t stack_size = 0;
          if (pthread_attr_get_np(self, &attr) == 0 &&
              pthread_attr_getstack(&attr, &stack_addr, &stack_size) == 0 && stack_addr) {
            slot->stack_hi = reinterpret_cast<uint64_t>(stack_addr) + stack_size;
          }
          pthread_attr_destroy(&attr);
        }
        break;
      }
    }
  }
  if (slot && name && *name) {
    strncpy(slot->name, name, sizeof(slot->name) - 1);
    slot->name[sizeof(slot->name) - 1] = '\0';
  }
}

void SetThreadName(pthread_t thread, const char* name) {
  MaybePinThread(thread, name);
  if (!g_registry_ready.load(std::memory_order_acquire) || !name) return;
  std::lock_guard<std::mutex> lock(g_lock);
  if (Slot* slot = FindLocked(thread)) {
    strncpy(slot->name, name, sizeof(slot->name) - 1);
    slot->name[sizeof(slot->name) - 1] = '\0';
  }
}

void UnregisterCurrentThread() {
  if (!g_registry_ready.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lock(g_lock);
  if (Slot* slot = FindLocked(pthread_self())) {
    slot->used = false;
    slot->total = slot->outside = 0;
    slot->hits.clear();
    slot->outside_hits.clear();
    slot->outside_callers.clear();
    slot->outside_chains.clear();
  }
}

bool ThreadCpuTimeNs(const char* name_prefix, uint64_t* cpu_ns) {
  if (!g_registry_ready.load(std::memory_order_acquire) || !name_prefix) return false;
  std::lock_guard<std::mutex> lock(g_lock);
  const size_t prefix_length = strlen(name_prefix);
  for (size_t i = 0; i < kMaxThreads; ++i) {
    Slot& s = g_slots[i];
    if (!s.used || strncmp(s.name, name_prefix, prefix_length) != 0) continue;
    if (pthread_equal(s.thread, pthread_self())) {
      timespec ts;
      if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return false;
      *cpu_ns = uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
      return true;
    }
    g_target_thread = s.thread;
    g_target_stack_hi.store(s.stack_hi, std::memory_order_release);
    const uint64_t seq = g_request_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (pthread_kill(s.thread, SIGPROF) != 0) return false;
    const uint64_t wait_start = NowNs();
    while (g_sample_seq.load(std::memory_order_acquire) != seq) {
      if (NowNs() - wait_start > 5000000ull) return false;
      sched_yield();
    }
    const uint64_t ns = g_sample_cpu_ns.load(std::memory_order_relaxed);
    if (!ns) return false;
    *cpu_ns = ns;
    return true;
  }
  return false;
}

}  // namespace rex::ps5prof

#endif  // __PROSPERO__
