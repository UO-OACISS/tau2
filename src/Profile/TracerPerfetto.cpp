/****************************************************************************
**                      TAU Portable Profiling Package                     **
**                      http://www.cs.uoregon.edu/research/tau             **
*****************************************************************************
**    Copyright 2025                                                       **
**    Department of Computer and Information Science, University of Oregon **
**    Advanced Computing Laboratory, Los Alamos National Laboratory        **
**    Forschungszentrum Juelich                                            **
****************************************************************************/
/****************************************************************************
**      File            : TracerPerfetto.cpp                                **
**      Description     : TAU Perfetto Trace Writer                         **
**      Contact         : tau-bugs@cs.uoregon.edu                           **
**      Documentation   : See http://www.cs.uoregon.edu/research/tau        **
****************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <errno.h>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>
#include <atomic>
#include <algorithm>
#include <functional>
#include <dirent.h>
#include <time.h>
#include <zlib.h>
#include <sched.h>

#ifdef TAU_MPI
#include <mpi.h>
extern "C" int Tau_get_usesMPI(void);
#endif

extern "C" int Tau_get_node_confirmed(void);

#include <tau_internal.h>
#include <Profile/Profiler.h>
#include <Profile/TauEnv.h>
#include <Profile/TauTrace.h>
#include <Profile/TauTracePerfetto.h>
#include <Profile/TauMetrics.h>
#include <Profile/UserEvent.h>
#include <Profile/TauMetaData.h>

#ifdef TAU_PERFETTO
#ifndef PERFETTO_ENABLE_LEGACY_TRACE_EVENTS
#define PERFETTO_ENABLE_LEGACY_TRACE_EVENTS 1
#endif
#include <perfetto.h>
#endif

extern "C" x_uint64 TauTraceGetTimeStamp(int tid);
extern "C" int Tau_is_thread_fake(int t);

using namespace tau;

#ifdef TAU_PERFETTO

#if defined(__GNUC__) || defined(__clang__)
#define TAU_PERFETTO_LIKELY(x)   __builtin_expect(!!(x), 1)
#define TAU_PERFETTO_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define TAU_PERFETTO_NOINLINE    __attribute__((noinline))
#else
#define TAU_PERFETTO_LIKELY(x)   (x)
#define TAU_PERFETTO_UNLIKELY(x) (x)
#define TAU_PERFETTO_NOINLINE
#endif

// Default buffer size (KB) and flush period (ms) — overridden by
// TAU_PERFETTO_BUFFER_SIZE and TAU_PERFETTO_FLUSH_PERIOD env vars.

// Rank 0 is defined as node 0 or node -1 (for serial execution with MPI configured)
static inline bool is_rank0() {
  int n = RtsLayer::myNode();
  return (n == 0 || n == -1);
}

/* ------------------------------------------------------------------------- *
 * Perfetto categories
 * ------------------------------------------------------------------------- */
PERFETTO_DEFINE_CATEGORIES(
  perfetto::Category("tau"),
  perfetto::Category("tau_meta"),
  perfetto::Category("tau_counter"),
  perfetto::Category("tau_mpi")
);
PERFETTO_TRACK_EVENT_STATIC_STORAGE();

/* ------------------------------------------------------------------------- *
 * Platform thread id
 * ------------------------------------------------------------------------- */
#if defined(__linux__)
#include <sys/syscall.h>
static inline int64_t get_os_tid_now() { return (int64_t)syscall(SYS_gettid); }
#else
#include <thread>
static inline int64_t get_os_tid_now() {
  auto id = std::this_thread::get_id();
  int64_t out = 0;
  memcpy(&out, &id, std::min(sizeof(out), sizeof(id)));
  return out;
}
#endif

/* ------------------------------------------------------------------------- *
 * Temporary buffered event prior to init
 * ------------------------------------------------------------------------- */
struct temp_buffer_entry {
    long int ev;
    x_uint64 ts_us;
    x_int64 par;
    int kind;
    temp_buffer_entry(long int e, x_uint64 t, x_int64 p, int k)
      : ev(e), ts_us(t), par(p), kind(k) {}
};

/* ------------------------------------------------------------------------- *
 * User Event (Counter) & Function metadata
 * ------------------------------------------------------------------------- */
struct PerfettoCounterInfo {
    bool monotonic = false;
    bool defined = false;
    bool skip = false;  // true for events redundant with Perfetto flow events
    std::string name;
    // Stable pointer into name (assigned after node insertion into counter_map)
    // so Perfetto can intern by pointer address via StaticString.
    const char* name_cstr = nullptr;
};

struct CachedFuncInfo {
    std::string name;
    std::string type;
    // Combined "name type" (or "name" when type is empty), matching TAU's
    // canonical function display name while avoiding a per-event "type"
    // DebugAnnotation submessage on every slice entry.
    std::string full_name;
    // Stable pointer into full_name (assigned after node insertion into
    // function_cache) so Perfetto's InternedEventName can intern by address.
    const char* full_name_cstr = nullptr;
    bool is_tau_internal = false;
};

/* ------------------------------------------------------------------------- *
 * Thread data
 * ------------------------------------------------------------------------- */
// Direct-index cache bounds for fast O(1) lookup by sequential TAU IDs;
// IDs outside [0, limit) fall back to the per-thread overflow map.
static constexpr size_t kDirectFuncCacheLimit = 65536;
static constexpr size_t kDirectCounterCacheLimit = 16384;

struct PerfettoThreadData {
    // Hot per-event fields grouped together in the leading cache line.
    // local_gen matches g_perfetto.session_gen once this thread has reset its
    // per-session flags, registered its track descriptor, and replayed any
    // pre-init temp_buffers for the current session.
    uint32_t local_gen = 0;
    uint32_t synced_gen = 0;
    bool track_defined = false;
    bool buffers_written = false;
    bool thread_closed = false;
    bool is_fake = false;
    int64_t os_tid = 0;
    uint64_t last_ts_ns = 0;
    // Per-thread event counter avoids global atomic RMW cache-line bouncing;
    // summed across thread_data at finalization.
    std::atomic<uint64_t> events_emitted{0};
    const CachedFuncInfo** func_cache_data = nullptr;
    size_t func_cache_size = 0;

    // Thread-confined lookup caches (mutated only when the owning OS thread
    // matches td->os_tid and !td->is_fake).
    std::vector<const CachedFuncInfo*> func_cache_direct;
    std::unordered_map<long, const CachedFuncInfo*> func_cache_overflow;
    std::vector<const PerfettoCounterInfo*> counter_cache_direct;
    std::unordered_map<uint64_t, const PerfettoCounterInfo*> counter_cache_overflow;

    // Cold-path synchronization for pre-init temp_buffers (never touched on
    // steady-state hot paths once local_gen == g_perfetto.session_gen).
    std::mutex temp_buf_mutex;
    uint32_t replayed_gen = 0;
    std::vector<temp_buffer_entry>* temp_buffers = nullptr;

    // Explicit 128-byte trailing padding prevents false sharing between
    // adjacent heap-allocated thread structs across 64B and 128B cache lines.
    char cache_pad[128];
};

/* ------------------------------------------------------------------------- *
 * MPI point-to-point flow key
 * ------------------------------------------------------------------------- */
struct MpiFlowKey {
    int src;
    int dst;
    int tag;
    bool operator==(const MpiFlowKey& o) const {
        return src == o.src && dst == o.dst && tag == o.tag;
    }
};

struct MpiFlowKeyHash {
    size_t operator()(const MpiFlowKey& k) const {
        uint64_t h = ((uint64_t)(uint32_t)k.src << 32) ^ (uint64_t)(uint32_t)k.dst;
        h ^= (uint64_t)(uint32_t)k.tag * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return (size_t)h;
    }
};

/* ------------------------------------------------------------------------- *
 * Global Perfetto state
 * ------------------------------------------------------------------------- */
struct PerfettoGlobal {
    // Read-mostly hot-path flags isolated from mutable locks/state below.
    std::atomic<bool> initialized{false};
    std::atomic<bool> finished{false};
    std::atomic<bool> disabled{false};
    // Monotonically incremented on TauTracePerfettoReinitialize() so worker
    // threads lazily reset their own per-session flags without cross-thread races.
    std::atomic<uint32_t> session_gen{1};
    bool debug_enabled = false;
    char read_mostly_pad[128];

    std::atomic<bool> initializing{false};
    std::atomic<bool> backend_initialized{false};

    int file_fd = -1;
    int init_rank = -2;   // Rank used when perfetto_do_init was called
    bool per_rank_path_is_pid_scoped = false;
    std::string per_rank_path;
    std::unique_ptr<perfetto::TracingSession> session;

    std::mutex global_state_mutex;
    std::shared_mutex function_cache_mutex;  // shared_mutex: concurrent reads, exclusive writes
    std::shared_mutex counter_map_mutex;     // shared_mutex: concurrent reads, exclusive writes
    std::mutex mpi_flow_mutex;
    std::vector<PerfettoThreadData*> thread_data;
    std::unordered_map<uint64_t, PerfettoCounterInfo> counter_map;
    std::unordered_map<long, CachedFuncInfo> function_cache;
    // Per-(src, dst, tag) FIFO counters kept separate for sends and receives so
    // repeated messages (including self-sends) receive distinct Perfetto flow IDs.
    std::unordered_map<MpiFlowKey, uint64_t, MpiFlowKeyHash> send_flow_seq;
    std::unordered_map<MpiFlowKey, uint64_t, MpiFlowKeyHash> recv_flow_seq;

    // Aggregated metadata
    std::vector<std::pair<std::string, std::string>> metadata_kv;
};

static PerfettoGlobal g_perfetto;
static std::atomic<uint64_t> g_fake_os_tid_counter{10000000};

/* ---- Diagnostic helper: print Perfetto SDK TraceStats to stderr ---- */
static void dump_perfetto_trace_stats(int rank) {
    if (!g_perfetto.session) return;
    auto cb_args = g_perfetto.session->GetTraceStatsBlocking();
    if (cb_args.success) {
        perfetto::protos::gen::TraceStats stats;
        if (stats.ParseFromArray(cb_args.trace_stats_data.data(),
                                 cb_args.trace_stats_data.size())) {
            fprintf(stderr,
                "TAU_PERFETTO_DIAG[rank=%d]: SDK TraceStats:\n"
                "  producers_connected=%u producers_seen=%lu\n"
                "  data_sources_registered=%u data_sources_seen=%lu\n"
                "  tracing_sessions=%u total_buffers=%u\n"
                "  chunks_discarded=%lu patches_discarded=%lu\n"
                "  invalid_packets=%lu\n"
                "  flushes_requested=%lu flushes_succeeded=%lu flushes_failed=%lu\n"
                "  final_flush_outcome=%d\n",
                rank,
                stats.producers_connected(), (unsigned long)stats.producers_seen(),
                stats.data_sources_registered(), (unsigned long)stats.data_sources_seen(),
                stats.tracing_sessions(), stats.total_buffers(),
                (unsigned long)stats.chunks_discarded(), (unsigned long)stats.patches_discarded(),
                (unsigned long)stats.invalid_packets(),
                (unsigned long)stats.flushes_requested(), (unsigned long)stats.flushes_succeeded(),
                (unsigned long)stats.flushes_failed(),
                (int)stats.final_flush_outcome());
            for (int i = 0; i < stats.buffer_stats_size(); ++i) {
                const auto& bs = stats.buffer_stats()[i];
                fprintf(stderr,
                    "  buffer[%d]: size=%luKB bytes_written=%lu bytes_overwritten=%lu\n"
                    "    chunks_written=%lu chunks_overwritten=%lu chunks_discarded=%lu\n"
                    "    write_wrap_count=%lu patches_succeeded=%lu patches_failed=%lu\n"
                    "    abi_violations=%lu trace_writer_packet_loss=%lu\n",
                    i, (unsigned long)(bs.buffer_size()/1024),
                    (unsigned long)bs.bytes_written(), (unsigned long)bs.bytes_overwritten(),
                    (unsigned long)bs.chunks_written(), (unsigned long)bs.chunks_overwritten(),
                    (unsigned long)bs.chunks_discarded(),
                    (unsigned long)bs.write_wrap_count(),
                    (unsigned long)bs.patches_succeeded(), (unsigned long)bs.patches_failed(),
                    (unsigned long)bs.abi_violations(),
                    (unsigned long)bs.trace_writer_packet_loss());
            }
            fflush(stderr);
        }
    }
}

/* ------------------------------------------------------------------------- *
 * Helpers
 * ------------------------------------------------------------------------- */
// Returns the rank, treating -1 as 0 for serial execution with MPI configured
static inline uint64_t get_rank() {
    int r = RtsLayer::myNode();
    if (r < 0) r = 0;
    return (uint64_t)r;
}

// Thread-local cache for PerfettoThreadData* and Perfetto's OS thread ID.
// Trivially initialized so there is no dynamic TLS init/teardown overhead.
// First call for a given tid takes the lock to expand thread_data and caches
// the pointer; PerfettoThreadData* entries are never freed or moved.
struct PerfettoThreadCache {
    PerfettoThreadData* td;
    int tid;
    int64_t os_tid;
};
static thread_local PerfettoThreadCache tl_cache = {nullptr, -1, 0};

static inline int64_t get_current_os_tid_cached() {
    if (TAU_PERFETTO_LIKELY(tl_cache.os_tid != 0)) {
        return tl_cache.os_tid;
    }
    // Query Perfetto's ThreadTrack::Current().tid once per OS thread so
    // td->os_tid matches Perfetto's default thread track identity on all OSes.
    int64_t tid_now = (int64_t)perfetto::ThreadTrack::Current().tid;
    if (tid_now == 0) {
        tid_now = get_os_tid_now();
    }
    tl_cache.os_tid = tid_now;
    return tid_now;
}

static TAU_PERFETTO_NOINLINE PerfettoThreadData* get_thread_data_slow(int tid) {
    if (tid < 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_perfetto.global_state_mutex);
    while ((int)g_perfetto.thread_data.size() <= tid)
        g_perfetto.thread_data.push_back(new PerfettoThreadData());
    PerfettoThreadData* td = g_perfetto.thread_data[tid];
    tl_cache.tid = tid;
    tl_cache.td = td;
    return td;
}

static inline PerfettoThreadData* get_thread_data(int tid) {
    if (TAU_PERFETTO_LIKELY(tl_cache.tid == tid && tl_cache.td != nullptr))
        return tl_cache.td;
    return get_thread_data_slow(tid);
}

static inline uint64_t us_to_ns(x_uint64 us) { return (uint64_t)us * 1000ULL; }

static inline uint64_t current_ts_ns_for_thread(int tid) {
    return us_to_ns(TauTraceGetTimeStamp(tid));
}

// Enforce strictly increasing per-thread timestamps so back-to-back events
// recorded within the same microsecond preserve emission order in Perfetto.
static inline uint64_t advance_monotonic_ts_ns(PerfettoThreadData* td, uint64_t ts_ns) {
    if (TAU_PERFETTO_UNLIKELY(ts_ns <= td->last_ts_ns)) {
        ts_ns = td->last_ts_ns + 1;
    }
    td->last_ts_ns = ts_ns;
    return ts_ns;
}

static const PerfettoCounterInfo* get_cached_counter_info(uint64_t event_id) {
    // Fast path: shared (read) lock — multiple threads proceed concurrently.
    {
        std::shared_lock<std::shared_mutex> rl(g_perfetto.counter_map_mutex);
        auto it = g_perfetto.counter_map.find(event_id);
        if (it != g_perfetto.counter_map.end()) {
            return &it->second;  // pointer into unordered_map node — stable
        }
    }

    // Slow path: scan TheEventDB() once under RtsLayer::LockDB() WITHOUT holding
    // any Perfetto lock to avoid iterator invalidation on concurrent push_back()
    // and to prevent AB-BA lock inversion with DB-lock holders.
    PerfettoCounterInfo ci;
    ci.name = "UserEvent";
    ci.monotonic = false;
    ci.defined = true;
    {
        TauInternalFunctionGuard guard;
        RtsLayer::LockDB();
        for (auto uit = TheEventDB().begin(); uit != TheEventDB().end(); ++uit) {
            if ((*uit)->GetId() == event_id) {
                ci.monotonic = (*uit)->IsMonotonicallyIncreasing();
                ci.name = (*uit)->GetName();
                break;
            }
        }
        RtsLayer::UnLockDB();
    }
    while (!ci.name.empty() &&
           (ci.name.back() == ' ' || ci.name.back() == '\t' ||
            ci.name.back() == '\r' || ci.name.back() == '\n')) {
        ci.name.pop_back();
    }
    // Skip point-to-point message-size user events (redundant with MPI flow
    // events emitted by emit_mpi_message) and internal clock-offset markers.
    ci.skip = (ci.name == "Message size sent to all nodes" ||
               ci.name == "Message size received from all nodes" ||
               ci.name.find("TauTraceClockOffset") != std::string::npos);

    std::unique_lock<std::shared_mutex> wl(g_perfetto.counter_map_mutex);
    auto it = g_perfetto.counter_map.find(event_id);
    if (it != g_perfetto.counter_map.end()) {
        return &it->second;
    }
    auto result = g_perfetto.counter_map.emplace(event_id, std::move(ci));
    // Assign c_str pointer on the final map node so SSO buffers never move.
    result.first->second.name_cstr = result.first->second.name.c_str();
    return &result.first->second;
}

static TAU_PERFETTO_NOINLINE const PerfettoCounterInfo*
get_thread_counter_info_slow(PerfettoThreadData* td, uint64_t event_id) {
    if (event_id >= kDirectCounterCacheLimit) {
        auto it = td->counter_cache_overflow.find(event_id);
        if (it != td->counter_cache_overflow.end()) {
            return it->second;
        }
        const PerfettoCounterInfo* ci = get_cached_counter_info(event_id);
        td->counter_cache_overflow.emplace(event_id, ci);
        return ci;
    }
    const PerfettoCounterInfo* ci = get_cached_counter_info(event_id);
    if (event_id >= td->counter_cache_direct.size()) {
        size_t new_size = std::max<size_t>(event_id + 1, 64);
        if (new_size < td->counter_cache_direct.size() * 2) {
            new_size = td->counter_cache_direct.size() * 2;
        }
        if (new_size > kDirectCounterCacheLimit) {
            new_size = kDirectCounterCacheLimit;
        }
        td->counter_cache_direct.resize(new_size, nullptr);
    }
    td->counter_cache_direct[event_id] = ci;
    return ci;
}

static inline const PerfettoCounterInfo*
get_thread_counter_info(PerfettoThreadData* td, uint64_t event_id) {
    if (TAU_PERFETTO_LIKELY(event_id < td->counter_cache_direct.size())) {
        const PerfettoCounterInfo* ci = td->counter_cache_direct[event_id];
        if (TAU_PERFETTO_LIKELY(ci != nullptr)) {
            return ci;
        }
    }
    return get_thread_counter_info_slow(td, event_id);
}

// Mix (src, dst, tag, seq) into a non-zero 64-bit Perfetto global flow ID.
// Both sender and receiver compute the same ID independently from MPI's
// per-(src, dst, tag) FIFO sequence number.
static uint64_t compute_flow_id(int src, int dst, int tag, uint64_t seq) {
    auto mix64 = [](uint64_t x) -> uint64_t {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    uint64_t h = mix64(((uint64_t)(uint32_t)src << 32) | (uint64_t)(uint32_t)dst);
    h = mix64(h ^ (uint64_t)(uint32_t)tag);
    h = mix64(h ^ seq);
    return h != 0 ? h : 1ULL;
}

static uint64_t next_mpi_flow_id(bool is_send, int src, int dst, int tag) {
    MpiFlowKey key{src, dst, tag};
    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lk(g_perfetto.mpi_flow_mutex);
        auto& table = is_send ? g_perfetto.send_flow_seq : g_perfetto.recv_flow_seq;
        seq = table[key]++;
    }
    return compute_flow_id(src, dst, tag, seq);
}

// Returns a stable pointer into the function cache.
// Pointers are stable because unordered_map nodes are not moved after
// insertion, and we never erase entries.  The returned pointer is valid
// for the lifetime of g_perfetto.
static const CachedFuncInfo* get_cached_function_info(long func_id) {
    // Fast path: shared (read) lock — multiple threads proceed concurrently.
    {
        std::shared_lock<std::shared_mutex> rl(g_perfetto.function_cache_mutex);
        auto it = g_perfetto.function_cache.find(func_id);
        if (it != g_perfetto.function_cache.end()) {
            return &it->second;  // pointer into map node — stable
        }
    }

    // Slow path: build the entry without holding any Perfetto cache lock
    // (TheFunctionDB scan can be slow; don't block Perfetto cache readers).
    // TheFunctionDB() writes (push_back) are protected by RtsLayer::LockDB();
    // hold the same lock while reading to prevent iterator invalidation from
    // a concurrent push_back() / vector reallocation on another thread.
    CachedFuncInfo new_info;
    {
        TauInternalFunctionGuard guard;
        FunctionInfo* fi = nullptr;
        RtsLayer::LockDB();
        for (auto fit = TheFunctionDB().begin(); fit != TheFunctionDB().end(); ++fit) {
            if ((*fit)->GetFunctionId() == func_id) {
                fi = *fit;
                break;
            }
        }
        RtsLayer::UnLockDB();
        if (fi) {
            new_info.name = fi->GetName() ? fi->GetName() : "";
            new_info.type = fi->GetType() ? fi->GetType() : "";
            size_t type_first = new_info.type.find_first_not_of(" \t\r\n");
            if (type_first != std::string::npos) {
                size_t type_last = new_info.type.find_last_not_of(" \t\r\n");
                size_t type_len = type_last - type_first + 1;
                new_info.full_name.reserve(new_info.name.size() + 1 + type_len);
                new_info.full_name.append(new_info.name);
                new_info.full_name.push_back(' ');
                new_info.full_name.append(new_info.type, type_first, type_len);
            } else {
                new_info.full_name = new_info.name;
            }
            while (!new_info.full_name.empty() &&
                   (new_info.full_name.back() == ' ' || new_info.full_name.back() == '\t' ||
                    new_info.full_name.back() == '\r' || new_info.full_name.back() == '\n')) {
                new_info.full_name.pop_back();
            }
            new_info.is_tau_internal =
                (new_info.name.find("TauTraceClockOffset") != std::string::npos);
        } else {
            char fallback_buf[256];
            snprintf(fallback_buf, sizeof(fallback_buf), "Function_%ld", func_id);
            new_info.name = fallback_buf;
            new_info.full_name = new_info.name;
        }
    }

    // Exclusive (write) lock to insert; double-check first.
    std::unique_lock<std::shared_mutex> wl(g_perfetto.function_cache_mutex);
    auto it = g_perfetto.function_cache.find(func_id);
    if (it != g_perfetto.function_cache.end()) {
        return &it->second;  // another thread inserted while we were in slow path
    }
    auto result = g_perfetto.function_cache.emplace(func_id, std::move(new_info));
    // Assign c_str pointer on the final map node so SSO buffers never move.
    result.first->second.full_name_cstr = result.first->second.full_name.c_str();
    return &result.first->second;
}

static TAU_PERFETTO_NOINLINE const CachedFuncInfo*
get_thread_func_info_slow(PerfettoThreadData* td, long func_id) {
    if (func_id < 0 || (size_t)func_id >= kDirectFuncCacheLimit) {
        auto it = td->func_cache_overflow.find(func_id);
        if (it != td->func_cache_overflow.end()) {
            return it->second;
        }
        const CachedFuncInfo* info = get_cached_function_info(func_id);
        td->func_cache_overflow.emplace(func_id, info);
        return info;
    }
    const CachedFuncInfo* info = get_cached_function_info(func_id);
    size_t idx = (size_t)func_id;
    if (idx >= td->func_cache_direct.size()) {
        size_t new_size = std::max<size_t>(idx + 1, 128);
        if (new_size < td->func_cache_direct.size() * 2) {
            new_size = td->func_cache_direct.size() * 2;
        }
        if (new_size > kDirectFuncCacheLimit) {
            new_size = kDirectFuncCacheLimit;
        }
        td->func_cache_direct.resize(new_size, nullptr);
        td->func_cache_data = td->func_cache_direct.data();
        td->func_cache_size = td->func_cache_direct.size();
    }
    td->func_cache_data[idx] = info;
    return info;
}

static inline const CachedFuncInfo*
get_thread_func_info(PerfettoThreadData* td, long func_id) {
    if (TAU_PERFETTO_LIKELY((unsigned long)func_id < td->func_cache_size)) {
        const CachedFuncInfo* info = td->func_cache_data[func_id];
        if (TAU_PERFETTO_LIKELY(info != nullptr)) {
            return info;
        }
    }
    return get_thread_func_info_slow(td, func_id);
}

/* ------------------------------------------------------------------------- *
 * Initialization
 * ------------------------------------------------------------------------- */
static void emit_process_descriptor(int rank) {
    auto track = perfetto::ProcessTrack::Current();
    auto desc = track.Serialize();
    std::string pname = std::string("Rank ") + std::to_string(rank);
    desc.set_name(pname);
    // Use the real System PID so "Process X" matches "Rank N X".
    int sys_pid = (int)getpid();
    desc.mutable_process()->set_pid(sys_pid);
    desc.mutable_process()->set_process_name(pname);
    perfetto::TrackEvent::SetTrackDescriptor(track, desc);
    if (is_rank0()) {
        TAU_VERBOSE("TAU: Perfetto: process descriptor set: name='%s', rank=%d, pid=%d\n",
                    pname.c_str(), rank, sys_pid);
    }
}

// Generate thread name with GPU context detection for CUDA, OpenCL, ROCm
static std::string get_thread_name(int rank, int tid) {
    TauInternalFunctionGuard guard;
    
    // Check if this is a fake thread (GPU context)
    if (Tau_is_thread_fake(tid)) {
        // CUDA thread detection
        const char* cuda_dev = Tau_metadata_get("CUDA Device", tid);
        if (cuda_dev && strcmp(cuda_dev, "") != 0) {
            const char* cuda_ctx = Tau_metadata_get("CUDA Context", tid);
            const char* cuda_stream = Tau_metadata_get("CUDA Stream", tid);
            char buf[256];
            if (cuda_stream && strcmp(cuda_stream, "0") == 0) {
                snprintf(buf, sizeof(buf), "CUDA [%s:%s:0]", cuda_dev, cuda_ctx);
            } else {
                snprintf(buf, sizeof(buf), "CUDA [%s:%s:%s]", cuda_dev, cuda_ctx, 
                         cuda_stream ? cuda_stream : "?");
            }
            return std::string(buf);
        }
        
        // OpenCL thread detection
        const char* opencl_dev = Tau_metadata_get("OpenCL Device", tid);
        if (opencl_dev && strcmp(opencl_dev, "") != 0) {
            const char* opencl_queue = Tau_metadata_get("OpenCL Command Queue", tid);
            char buf[256];
            snprintf(buf, sizeof(buf), "GPU dev%s:que%s", opencl_dev, 
                     opencl_queue ? opencl_queue : "?");
            return std::string(buf);
        }
        
        // ROCm thread detection
        const char* rocm_gpu = Tau_metadata_get("ROCM_GPU_ID", tid);
        if (rocm_gpu && strcmp(rocm_gpu, "") != 0) {
            const char* rocm_stream = Tau_metadata_get("ROCM_STREAM_ID", tid);
            const char* rocm_cu = Tau_metadata_get("ROCM_CU_ID", tid);
            char buf[256];
            if(rocm_stream != NULL)
                snprintf(buf, sizeof(buf), "GPU%s Stream%s", rocm_gpu, rocm_stream );
            else if(rocm_cu != NULL)
                snprintf(buf, sizeof(buf), "GPU%s CU%s", rocm_gpu, rocm_cu );
            else
                snprintf(buf, sizeof(buf), "GPU%s ?", rocm_gpu );

            return std::string(buf);
        }

        // L0 thread detection
        const char* l0_gpu = Tau_metadata_get("L0_GPU_ID", tid);
        if (l0_gpu && strcmp(l0_gpu, "") != 0) {
            const char* l0_queue = Tau_metadata_get("L0_QUEUE_ID", tid);
            const char* l0_vqueue = Tau_metadata_get("L0_VQUEUE_ID", tid);
            char buf[256];
            snprintf(buf, sizeof(buf), "GPU dev%s:que%s:%s", l0_gpu, 
                     l0_queue ? l0_queue : "?", l0_vqueue ? l0_vqueue : "?");
            return std::string(buf);
        }

        // NCCL thread detection
        const char* nccl_rank = Tau_metadata_get("NCCL_RANK_ID", tid);
        if (nccl_rank && strcmp(nccl_rank, "") != 0) {
            const char* nccl_stream = Tau_metadata_get("NCCL_STREAM_ID", tid);
            char buf[256];
            snprintf(buf, sizeof(buf), "NCCL rank %s stream %s", nccl_rank, 
                     nccl_stream ? nccl_stream : "?");
            return std::string(buf);
        }
        
        // Generic GPU thread fallback
        return std::string("GPU thread ") + std::to_string(tid);
    }
    
    // Regular CPU thread — include rank for clarity in merged multi-rank view.
    // The Perfetto UI appends the tid (OS TID) giving:
    // "Rank N, CPU Thread T {os_tid}"
    char buf[128];
    snprintf(buf, sizeof(buf), "Rank %d, CPU Thread %d", rank, tid);
    return std::string(buf);
}

static void emit_thread_descriptor(PerfettoThreadData* td, int tid) {
    auto track = perfetto::ThreadTrack::ForThread((uint64_t)td->os_tid);
    auto desc = track.Serialize();
    std::string tname = get_thread_name((int)get_rank(), tid);
    desc.mutable_thread()->set_thread_name(tname.c_str());
    perfetto::TrackEvent::SetTrackDescriptor(track, desc);
    if (is_rank0()) {
        TAU_VERBOSE("TAU: Perfetto: thread descriptor set: name='%s', tau_tid=%d, os_tid=%" PRId64 "\n",
                    tname.c_str(), tid, td->os_tid);
    }
}

static void ensure_thread_metadata(int rank, int tid, PerfettoThreadData* td = nullptr);

static void perfetto_do_init(int init_tid) {
    if (g_perfetto.initialized) return;

    // Initialize the Perfetto backend only once; safe across reinit cycles.
    if (!g_perfetto.backend_initialized.load()) {
        perfetto::TracingInitArgs args;
        args.backends = perfetto::kInProcessBackend;
        // Size the shared memory buffer to 16 MB with 16 KB pages (1024 pages,
        // ~650 compact packets/chunk — well under Perfetto's 1023 packets/chunk
        // cap).  Larger chunks cut SharedMemoryArbiter lock contention and IPC
        // commit rate by ~4x vs 4 KB pages while providing enough SMB headroom
        // to absorb high-rate multithreaded bursts without dropping packets
        // while the in-process service flushes to disk.
        args.shmem_size_hint_kb = 16 * 1024;
        args.shmem_page_size_hint_kb = 16;
        perfetto::Tracing::Initialize(args);
        perfetto::TrackEvent::Register();
        g_perfetto.backend_initialized.store(true);
    }

    // Per-rank file: ${TRACEDIR}/tau.rank_<rank>.perfetto.
    // Under MPI, if Perfetto initializes before MPI rank confirmation (e.g.
    // mpirun_rsh or pre-MPI_Init TAU_PROFILE_SET_NODE(0)), open a PID-scoped
    // provisional file so ranks that later reinitialize to rank != 0 cannot
    // truncate or unlink rank 0's live trace file on a shared filesystem.
    int rank = (int)get_rank();
    const char* tracedir = TauEnv_get_tracedir() ? TauEnv_get_tracedir() : ".";
    char path_buf[1024];
    bool pid_scoped = false;
#if defined(TAU_MPI)
    {
        int mpi_initialized = 0;
        MPI_Initialized(&mpi_initialized);
        if (!mpi_initialized || !Tau_get_node_confirmed()) {
            snprintf(path_buf, sizeof(path_buf), "%s/tau.tmp_pid_%ld.perfetto",
                     tracedir, (long)getpid());
            pid_scoped = true;
        }
    }
#endif
    if (!pid_scoped) {
        snprintf(path_buf, sizeof(path_buf), "%s/tau.rank_%d.perfetto",
                 tracedir, rank);
    }

    int fd = open(path_buf, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        TAU_VERBOSE("TAU: Perfetto: Failed to open %s\n", path_buf);
        g_perfetto.disabled.store(true, std::memory_order_release);
        g_perfetto.finished.store(true, std::memory_order_release);
        g_perfetto.initialized.store(true, std::memory_order_release);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(g_perfetto.global_state_mutex);
        g_perfetto.per_rank_path = path_buf;
        g_perfetto.per_rank_path_is_pid_scoped = pid_scoped;
        g_perfetto.file_fd = fd;
    }

    uint32_t buffer_kb = (uint32_t)TauEnv_get_perfetto_buffer_size();
    uint32_t flush_ms = (uint32_t)TauEnv_get_perfetto_flush_period();

    perfetto::TraceConfig cfg;
    auto* buf = cfg.add_buffers();
    buf->set_size_kb(buffer_kb);
    // Setup(cfg, fd) enables write_into_file automatically.  Use
    // WRITE_FLUSH_ENABLED so the service flushes producers immediately before
    // each file_write_period_ms drain (default 100ms, avoiding both the 5000ms
    // AUTO fallback and the flush_period_ms warning).
    cfg.set_write_flush_mode(perfetto::TraceConfig::WRITE_FLUSH_ENABLED);
    cfg.set_file_write_period_ms(flush_ms);
    // Re-emit interned data periodically. Without this, previous_packet_dropped
    // invalidates the sequence's incremental state permanently.
    // With a periodic CLEARED marker the loss is bounded to one period.
    cfg.mutable_incremental_state_config()->set_clear_period_ms(
        flush_ms > 0 ? flush_ms * 5 : 500);
    g_perfetto.debug_enabled = (TauEnv_get_perfetto_debug() != 0);

    // The SDK emits clock snapshots for clock-domain calibration.
    // These are stripped during merge (rewrite_packet) to avoid
    // cross-rank conflicts, but left enabled for per-rank files.
    // cfg.mutable_builtin_data_sources()->set_disable_clock_snapshotting(true);

    auto* ds = cfg.add_data_sources();
    ds->mutable_config()->set_name("track_event");

    {
        protozero::HeapBuffered<perfetto::protos::pbzero::TrackEventConfig> te_cfg;
        auto* m = te_cfg.get();
        m->add_enabled_categories("tau");
        m->add_enabled_categories("tau_meta");
        m->add_enabled_categories("tau_counter");
        m->add_enabled_categories("tau_mpi");
        // Use explicit timestamps rather than incremental encoding
        m->set_disable_incremental_timestamps(true);
        ds->mutable_config()->set_track_event_config_raw(te_cfg.SerializeAsString());
    }

    // Register process and initializing thread descriptors in TrackRegistry
    // BEFORE StartBlocking() so Perfetto's initial ResetIncrementalState emits
    // TAU's rank/thread labels instead of the SDK's default /proc/self/comm.
    uint32_t cur_gen = g_perfetto.session_gen.load(std::memory_order_acquire);
    emit_process_descriptor(rank);
    if (init_tid >= 0 && !Tau_is_thread_fake(init_tid)) {
        PerfettoThreadData* init_td = get_thread_data(init_tid);
        if (init_td) {
            // Reset this thread's own per-session flags for cur_gen while
            // leaving local_gen != cur_gen so pre-init temp_buffers still
            // replay on its first post-init event.
            init_td->track_defined = false;
            init_td->buffers_written = false;
            init_td->thread_closed = false;
            init_td->last_ts_ns = 0;
            init_td->events_emitted.store(0, std::memory_order_relaxed);
            init_td->synced_gen = cur_gen;
            ensure_thread_metadata(rank, init_tid, init_td);
        }
    }

    auto new_session = perfetto::Tracing::NewTrace();
    new_session->Setup(cfg, fd);
    new_session->StartBlocking();
    {
        std::lock_guard<std::mutex> lk(g_perfetto.global_state_mutex);
        g_perfetto.session = std::move(new_session);
        g_perfetto.init_rank = rank;
    }

    // Always print init diagnostic to stderr for every rank
    fprintf(stderr,
        "TAU_PERFETTO_DIAG[rank=%d]: initialized: pid=%d file=%s buffer=%uKB flush=%ums file_write_period=%ums\n",
        rank, (int)getpid(), path_buf, buffer_kb, flush_ms, flush_ms);
    fflush(stderr);

    if (is_rank0()) {
        TAU_VERBOSE("TAU: Perfetto started (rank=%d, buffer=%uKB, flush=%ums, file=%s, pid=%d)\n",
                    rank, buffer_kb, flush_ms, path_buf, (int)getpid());
    }

    g_perfetto.finished.store(false, std::memory_order_relaxed);
    g_perfetto.disabled.store(false, std::memory_order_relaxed);
    g_perfetto.initialized.store(true, std::memory_order_release);
}

static void perfetto_finalize_locked() {
    if (!g_perfetto.initialized || g_perfetto.finished) return;
    // Mark finished before stopping/resetting the session so concurrent
    // worker threads cannot start new events or flushes during teardown.
    g_perfetto.finished.store(true, std::memory_order_release);

    int rank = (int)get_rank();
    int debug = TauEnv_get_perfetto_debug();

    // Always dump SDK stats before stopping the session (when debug is on, 
    // or unconditionally print a summary line)
    if (debug) {
        dump_perfetto_trace_stats(rank);
    }

    if (g_perfetto.session) {
        for (int i = 0; i < 2; ++i) {
            g_perfetto.session->FlushBlocking();
            usleep(20000);
        }
        g_perfetto.session->StopBlocking();
        g_perfetto.session.reset();
    }
    if (g_perfetto.file_fd >= 0) {
        fsync(g_perfetto.file_fd);
        close(g_perfetto.file_fd);
        g_perfetto.file_fd = -1;
    }

    // If this process opened a PID-scoped provisional file before MPI rank
    // confirmation (e.g., rank 0 never reinitialized or a serial -mpi run),
    // promote it to the canonical per-rank path before emitting the .done
    // completion marker.
    if (g_perfetto.per_rank_path_is_pid_scoped && !g_perfetto.per_rank_path.empty()) {
        const char* tracedir = TauEnv_get_tracedir() ? TauEnv_get_tracedir() : ".";
        char final_path[1024];
        snprintf(final_path, sizeof(final_path), "%s/tau.rank_%d.perfetto", tracedir, rank);
        if (rename(g_perfetto.per_rank_path.c_str(), final_path) == 0) {
            g_perfetto.per_rank_path = final_path;
            g_perfetto.per_rank_path_is_pid_scoped = false;
        }
    }

	char done_path[1024];
    snprintf(done_path, sizeof(done_path), "%s.done", g_perfetto.per_rank_path.c_str());
    int fd = open(done_path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd >= 0) {
        if (write(fd, "done\n", 5) < 0) {
            /* Best-effort completion marker */
        }
        close(fd);
    }
	
    // Check for possible data loss: sum per-thread counters and warn if
    // the output file is unexpectedly small relative to emitted events.
    uint64_t total_events = 0;
    for (const auto* td_iter : g_perfetto.thread_data) {
        if (td_iter) {
            total_events += td_iter->events_emitted.load(std::memory_order_relaxed);
        }
    }
    struct stat st;
    off_t file_bytes = 0;
    if (!g_perfetto.per_rank_path.empty() &&
        stat(g_perfetto.per_rank_path.c_str(), &st) == 0) {
        file_bytes = st.st_size;
    }
    // Heuristic: each trace event typically produces >=10 bytes on disk.
    // If we emitted events but the file is nearly empty, data was lost.
    if (total_events > 100 && file_bytes < (off_t)(total_events * 2)) {
        fprintf(stderr, "TAU: Perfetto WARNING (rank %d): possible data loss detected.\n"
                        "     Events emitted: %lu, output file size: %ld bytes.\n"
                        "     Try increasing TAU_PERFETTO_BUFFER_SIZE (current: %dKB)\n"
                        "     or decreasing TAU_PERFETTO_FLUSH_PERIOD (current: %dms).\n",
                rank, (unsigned long)total_events, (long)file_bytes,
                TauEnv_get_perfetto_buffer_size(), TauEnv_get_perfetto_flush_period());
    }

    fprintf(stderr,
        "TAU_PERFETTO_DIAG[rank=%d]: finalize: pid=%d init_rank=%d events=%lu "
        "file_bytes=%ld file=%s buffer=%dKB flush=%dms\n",
        rank, (int)getpid(), g_perfetto.init_rank,
        (unsigned long)total_events, (long)file_bytes,
        g_perfetto.per_rank_path.c_str(),
        TauEnv_get_perfetto_buffer_size(), TauEnv_get_perfetto_flush_period());
    fflush(stderr);

    g_perfetto.finished = true;
    TAU_VERBOSE("TAU: Perfetto finalized (rank=%d, events=%lu, file_bytes=%ld)\n",
                rank, (unsigned long)total_events, (long)file_bytes);
}

/* ------------------------------------------------------------------------- *
 * Thread metadata
 * ------------------------------------------------------------------------- */
static TAU_PERFETTO_NOINLINE void ensure_thread_metadata(int rank, int tid, PerfettoThreadData* td) {
    TauInternalFunctionGuard guard;
    (void)rank;
    if (!td) td = get_thread_data(tid);
    if (!td || td->track_defined) return;

    if (Tau_is_thread_fake(tid)) {
        // This is a GPU stream or other logical thread. It doesn't have a real
        // OS TID. Assign a unique ID from our counter to guarantee a unique
        // Perfetto track.
        td->is_fake = true;
        if (td->os_tid == 0) {
            td->os_tid = g_fake_os_tid_counter++;
        }
    } else {
        // Real CPU thread. Preserve an OS TID captured earlier during
        // pre-init buffering; otherwise query Perfetto's current thread ID.
        td->is_fake = false;
        if (td->os_tid == 0) {
            td->os_tid = get_current_os_tid_cached();
        }
    }

    emit_thread_descriptor(td, tid);
    td->track_defined = true;
}

/* ------------------------------------------------------------------------- *
 * Replay buffered events & per-session thread sync
 * ------------------------------------------------------------------------- */
static void write_temp_buffer(PerfettoThreadData* td, int tid, int node_id, uint32_t cur_gen) {
    if (!td) return;
    std::vector<temp_buffer_entry> snapshot;
    {
        std::lock_guard<std::mutex> tlk(td->temp_buf_mutex);
        if (td->replayed_gen == cur_gen) {
            td->buffers_written = true;
            return;
        }
        td->replayed_gen = cur_gen;
        td->buffers_written = true;
        if (td->temp_buffers && !td->temp_buffers->empty()) {
            // Snapshot under lock so temp_buffers stays intact for potential
            // rank-reinitialize replay without holding temp_buf_mutex across
            // recursive event emission.
            snapshot = *td->temp_buffers;
        }
    }
    if (snapshot.empty()) return;

    if (is_rank0()) {
        TAU_VERBOSE("TAU: Perfetto: replaying %zu buffered events on tid=%d (rank=%d)\n",
                    snapshot.size(), tid, node_id);
    }
    for (const auto& e : snapshot) {
        TauTracePerfettoEventWithNodeId(e.ev, e.par, tid, e.ts_us, 1, node_id, e.kind);
    }
}

// Cold-path per-session synchronization called on the owning thread whenever
// td->local_gen != g_perfetto.session_gen (startup or post-reinitialize).
static TAU_PERFETTO_NOINLINE void
sync_thread_for_session_slow(PerfettoThreadData* td, int tid, int node_id, uint32_t cur_gen) {
    if (!td) return;
    if (td->synced_gen != cur_gen) {
        td->track_defined = false;
        td->buffers_written = false;
        td->thread_closed = false;
        td->last_ts_ns = 0;
        td->events_emitted.store(0, std::memory_order_relaxed);
        td->synced_gen = cur_gen;
    }
    if (!td->track_defined) {
        ensure_thread_metadata(node_id, tid, td);
    }
    // Publish local_gen before replaying temp_buffers so recursive calls into
    // TauTracePerfettoEventWithNodeId() take the fast path immediately.
    if (td->track_defined) {
        td->local_gen = cur_gen;
    }
    if (!td->buffers_written) {
        write_temp_buffer(td, tid, node_id, cur_gen);
    }
}

/* ------------------------------------------------------------------------- *
 * Aggregated metadata emission on main thread at end-of-run
 * ------------------------------------------------------------------------- */
static void emit_aggregated_metadata_on_main_thread() {
    std::vector<std::pair<std::string, std::string>> local_kv;
    {
        std::lock_guard<std::mutex> lk(g_perfetto.global_state_mutex);
        if (g_perfetto.metadata_kv.empty()) return;
        local_kv.swap(g_perfetto.metadata_kv);
    }
    // Build a single string: key=value per line
    std::string joined;
    size_t total = 0;
    for (const auto& kv : local_kv) {
        total += kv.first.size() + kv.second.size() + 2;
    }
    joined.reserve(total + local_kv.size());
    for (size_t i = 0; i < local_kv.size(); ++i) {
        joined.append(local_kv[i].first);
        joined.push_back('=');
        joined.append(local_kv[i].second);
        if (i + 1 < local_kv.size()) joined.push_back('\n');
    }

    // Ensure main thread track exists
    int tid = 0;
    ensure_thread_metadata((int)get_rank(), tid);
    PerfettoThreadData* td = get_thread_data(tid);
    if (!td || !td->track_defined || td->os_tid == 0) return;

    // Emit at end-of-run (current timestamp) for easy discovery at timeline end
    uint64_t ts_ns = advance_monotonic_ts_ns(td, current_ts_ns_for_thread(tid));
    const bool on_default_track = (!td->is_fake && td->os_tid == get_current_os_tid_cached());
    if (on_default_track) {
        TRACE_EVENT_INSTANT("tau_meta", "TAU Metadata", ts_ns,
                            "data", joined.c_str());
    } else {
        auto track = perfetto::ThreadTrack::ForThread((uint64_t)td->os_tid);
        TRACE_EVENT_INSTANT("tau_meta", "TAU Metadata", track, ts_ns,
                            "data", joined.c_str());
    }

    if (is_rank0()) {
        TAU_VERBOSE("TAU: Perfetto: emitted metadata event 'TAU Metadata' at ts_ns=%" PRIu64 " (rank=%d, pairs=%zu)\n",
                    ts_ns, (int)get_rank(), local_kv.size());
    }
}

/* ------------------------------------------------------------------------- *
 * Public init
 * ------------------------------------------------------------------------- */
int TauTracePerfettoInit(int tid) {
    TauInternalFunctionGuard guard;
    return TauTracePerfettoInitTS(tid, TauTraceGetTimeStamp(tid));
}

int TauTracePerfettoInitTS(int tid, x_uint64 /*ts*/) {
    TauInternalFunctionGuard guard;
    if (g_perfetto.initialized.load() || g_perfetto.finished.load()) {
        return 0;
    }

#if defined(TAU_MPI)
    // Do not start Perfetto before the rank is reliably known.
    // Tau_get_node_confirmed() is set by setMyNode(), which is called
    // from the MPI_Init wrapper after PMPI_Comm_rank returns the real
    // rank.  Env-var detection (e.g. PMI_RANK) can give a wrong rank
    // (all ranks appear as 0 with mpirun_rsh), so we do NOT rely on
    // Tau_get_usesMPI() here — that flag may be set too early.
    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);
    if ((!mpi_initialized || !Tau_get_node_confirmed()) && TauEnv_get_set_node() <= -1
        && Tau_get_usesMPI() && RtsLayer::myNode() < 0) {
        if (TauEnv_get_perfetto_debug()) {
            static thread_local int defer_log_count = 0;
            if (defer_log_count++ < 3) {
                fprintf(stderr,
                    "TAU_PERFETTO_DIAG[pid=%d]: init deferred: mpi_initialized=%d node_confirmed=%d node=%d\n",
                    (int)getpid(), mpi_initialized, Tau_get_node_confirmed(), RtsLayer::myNode());
                fflush(stderr);
            }
        }
        return 1; // Defer init; caller will buffer the event.
    }
#endif

    // Use compare_exchange to safely elect one thread as the initializer.
    bool expected = false;
    if (g_perfetto.initializing.compare_exchange_strong(expected, true)) {
        // This thread is the initializer.
        perfetto_do_init(tid); // This call no longer happens under a lock.

        // After init is attempted, mark initialization as complete.
        // Other threads can now proceed.
        if (!g_perfetto.disabled.load()) {
            g_perfetto.initialized.store(true);
        }
        g_perfetto.initializing.store(false);

    } else {
        // Another thread is already initializing. Wait for it to finish.
        int spins = 0;
        while (g_perfetto.initializing.load()) {
            if ((++spins & 0xFF) == 0) sched_yield();
            if ((spins & 0xFFF) == 0) usleep(100); // Small backoff
        }
    }

    return g_perfetto.initialized.load() ? 0 : 1;
}

void TauTracePerfettoUnInitialize(int tid){(void)tid;}

/* Handle a rank change after Perfetto was already initialized.
 * This is called from TauTraceReinitialize (via setMyNode) when the
 * TAU node id changes, e.g. mpirun_rsh initially reports all ranks as 0
 * and later corrects them.  We close the current session/file (which
 * is tagged with the wrong rank) and reset state so that the
 * immediately-following TauTraceInit → perfetto_do_init() re-opens
 * with the correct rank.  Temp-buffers are preserved so the early
 * events can be replayed into the new session.
 */
void TauTracePerfettoReinitialize(int oldid, int newid, int tid) {
    (void)tid;
    if (!g_perfetto.initialized.load()) {
        // Log that reinitialize was called but skipped (init was deferred)
        fprintf(stderr,
            "TAU_PERFETTO_DIAG[pid=%d]: reinitialize skipped (not initialized): old=%d new=%d\n",
            (int)getpid(), oldid, newid);
        fflush(stderr);
        return;
    }

    TauInternalFunctionGuard guard;

    // Serialize against any concurrent TauTracePerfettoInitTS() by claiming
    // the initializing flag before stopping the session.
    int spins = 0;
    bool expected = false;
    while (!g_perfetto.initializing.compare_exchange_weak(
               expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
        expected = false;
        if ((++spins & 0xFF) == 0) sched_yield();
        if ((spins & 0xFFF) == 0) usleep(100);
    }

    if (!g_perfetto.initialized.load(std::memory_order_acquire)) {
        g_perfetto.initializing.store(false, std::memory_order_release);
        return;
    }

    // Suppress new event emission immediately so concurrent threads buffer
    // into temp_buffers while the old session is torn down.
    g_perfetto.initialized.store(false, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(g_perfetto.global_state_mutex);

        fprintf(stderr,
            "TAU_PERFETTO_DIAG[pid=%d]: reinitialize: rank %d -> %d (init_rank was %d)\n",
            (int)getpid(), oldid, newid, g_perfetto.init_rank);
        fflush(stderr);

        TAU_VERBOSE("TAU: Perfetto: Reinitializing: rank %d -> %d\n", oldid, newid);

        // 1. Stop the current tracing session (data in old file is discarded)
        if (g_perfetto.session) {
            g_perfetto.session->StopBlocking();
            g_perfetto.session.reset();
        }

        // 2. Close the old file descriptor and unlink ONLY if it was a
        //    PID-scoped provisional file owned exclusively by this process.
        //    Never unlink tau.rank_<oldid>.perfetto since rank oldid may still
        //    be writing to it on a shared filesystem.
        if (g_perfetto.file_fd >= 0) {
            close(g_perfetto.file_fd);
            g_perfetto.file_fd = -1;
        }
        if (!g_perfetto.per_rank_path.empty()) {
            if (g_perfetto.per_rank_path_is_pid_scoped) {
                unlink(g_perfetto.per_rank_path.c_str());
                std::string done = g_perfetto.per_rank_path + ".done";
                unlink(done.c_str());
            }
            g_perfetto.per_rank_path.clear();
            g_perfetto.per_rank_path_is_pid_scoped = false;
        }

        g_perfetto.init_rank = -2;
    }

    {
        std::lock_guard<std::mutex> flk(g_perfetto.mpi_flow_mutex);
        g_perfetto.send_flow_seq.clear();
        g_perfetto.recv_flow_seq.clear();
    }

    // 3. Bump session_gen rather than mutating other threads' PerfettoThreadData
    //    fields cross-thread; each thread lazily resets its own per-session
    //    state and replays temp_buffers on its first event in the new session.
    g_perfetto.session_gen.fetch_add(1, std::memory_order_release);
    g_perfetto.finished.store(false, std::memory_order_release);
    g_perfetto.disabled.store(false, std::memory_order_release);
    g_perfetto.initializing.store(false, std::memory_order_release);
}

/* ------------------------------------------------------------------------- *
 * Kind classification
 * ------------------------------------------------------------------------- */
static inline bool is_func(int k){
    return (k==TAU_TRACE_EVENT_KIND_FUNC||
            k==TAU_TRACE_EVENT_KIND_CALLSITE||
            k==TAU_TRACE_EVENT_KIND_TEMP_FUNC);
}
static inline bool is_user(int k){
    return (k==TAU_TRACE_EVENT_KIND_USEREVENT||
            k==TAU_TRACE_EVENT_KIND_TEMP_USEREVENT);
}

/* ------------------------------------------------------------------------- *
 * Metadata capture (aggregate)
 * ------------------------------------------------------------------------- */
void TauTracePerfettoMetadata(const char* name, const char* value, int tid) {
    if (g_perfetto.finished || g_perfetto.disabled) return;

    TauInternalFunctionGuard guard;

    if (!g_perfetto.initialized) {
        TauTracePerfettoInit(tid);
        if (!g_perfetto.initialized) return;
    }

    std::lock_guard<std::mutex> lk(g_perfetto.global_state_mutex);
    g_perfetto.metadata_kv.emplace_back(
        std::string(name ? name : ""),
        std::string(value ? value : ""));
}

/* ------------------------------------------------------------------------- *
 * Function slice emission
 * ------------------------------------------------------------------------- */
static inline void emit_function(PerfettoThreadData* td, bool on_default_track,
                                 long func_id, bool is_enter, uint64_t ts_ns) {
    const CachedFuncInfo* info = on_default_track
        ? get_thread_func_info(td, func_id)
        : get_cached_function_info(func_id);
    if (TAU_PERFETTO_UNLIKELY(info->is_tau_internal)) {
        return;
    }
    if (TAU_PERFETTO_LIKELY(on_default_track)) {
        // Omitting the track argument routes through TrackEventInternal::kDefaultTrack,
        // skipping seen_tracks lookups and omitting per-packet track_uuid encoding
        // (resolved via sequence TrackEventDefaults). StaticString interns the
        // permanently stable full_name_cstr by pointer address.
        if (is_enter) {
            TRACE_EVENT_BEGIN("tau", perfetto::StaticString{info->full_name_cstr}, ts_ns);
        } else {
            TRACE_EVENT_END("tau", ts_ns);
        }
    } else {
        auto track = perfetto::ThreadTrack::ForThread((uint64_t)td->os_tid);
        if (is_enter) {
            TRACE_EVENT_BEGIN("tau", perfetto::StaticString{info->full_name_cstr}, track, ts_ns);
        } else {
            TRACE_EVENT_END("tau", track, ts_ns);
        }
    }
}

/* ------------------------------------------------------------------------- *
 * User events (counters)
 * ------------------------------------------------------------------------- */
static void emit_user_event(PerfettoThreadData* td, bool on_default_track,
                            uint64_t event_id, x_int64 raw_value,
                            uint64_t ts_ns) {
    const PerfettoCounterInfo* ci = on_default_track
        ? get_thread_counter_info(td, event_id)
        : get_cached_counter_info(event_id);
    if (ci->skip) return;

    // Emit monotonic counters as global tracks, others as instant events
    if (ci->monotonic) {
        TRACE_COUNTER("tau_counter", perfetto::StaticString{ci->name_cstr}, ts_ns, (int64_t)raw_value);
    } else if (TAU_PERFETTO_LIKELY(on_default_track)) {
        TRACE_EVENT_INSTANT("tau", perfetto::StaticString{ci->name_cstr}, ts_ns,
                            "value", (int64_t)raw_value);
    } else {
        auto track = perfetto::ThreadTrack::ForThread((uint64_t)td->os_tid);
        TRACE_EVENT_INSTANT("tau", perfetto::StaticString{ci->name_cstr}, track, ts_ns,
                            "value", (int64_t)raw_value);
    }
}

/* ------------------------------------------------------------------------- *
 * MPI messages (flows)
 * ------------------------------------------------------------------------- */
static void emit_mpi_message(PerfettoThreadData* td, bool on_default_track,
                             bool is_send, uint64_t flow_id,
                             int src_rank, int dst_rank,
                             int tag, int length,
                             uint64_t ts_ns) {
    if (TAU_PERFETTO_LIKELY(on_default_track)) {
        if (is_send) {
            TRACE_EVENT_INSTANT("tau_mpi", "MPI_Send", ts_ns,
                                perfetto::Flow::Global(flow_id),
                                "dst", dst_rank,
                                "tag", tag,
                                "bytes", length);
        } else {
            TRACE_EVENT_INSTANT("tau_mpi", "MPI_Recv", ts_ns,
                                perfetto::TerminatingFlow::Global(flow_id),
                                "src", src_rank,
                                "tag", tag,
                                "bytes", length);
        }
    } else {
        auto track = perfetto::ThreadTrack::ForThread((uint64_t)td->os_tid);
        if (is_send) {
            TRACE_EVENT_INSTANT("tau_mpi", "MPI_Send", track, ts_ns,
                                perfetto::Flow::Global(flow_id),
                                "dst", dst_rank,
                                "tag", tag,
                                "bytes", length);
        } else {
            TRACE_EVENT_INSTANT("tau_mpi", "MPI_Recv", track, ts_ns,
                                perfetto::TerminatingFlow::Global(flow_id),
                                "src", src_rank,
                                "tag", tag,
                                "bytes", length);
        }
    }
}

/* ------------------------------------------------------------------------- *
 * Main event dispatcher
 * ------------------------------------------------------------------------- */
static void append_temp_buffer(int tid, long int ev, x_int64 par,
                               x_uint64 ts_us, int use_ts, int kind) {
    PerfettoThreadData* td = get_thread_data(tid);
    if (!td) return;
    if (td->os_tid == 0 && !Tau_is_thread_fake(tid)) {
        td->os_tid = get_current_os_tid_cached();
    }
    x_uint64 t_us = use_ts ? ts_us : TauTraceGetTimeStamp(tid);
    std::lock_guard<std::mutex> tlk(td->temp_buf_mutex);
    if (g_perfetto.finished.load(std::memory_order_acquire)) return;
    if (!td->temp_buffers) td->temp_buffers = new std::vector<temp_buffer_entry>();
    td->temp_buffers->emplace_back(ev, t_us, par, kind);
}

static TAU_PERFETTO_NOINLINE bool
buffer_or_init_before_emit(long int ev, x_int64 par, int tid,
                           x_uint64 ts_us, int use_ts, int kind) {
    if (RtsLayer::myNode() <= -1 || !g_perfetto.initialized.load(std::memory_order_acquire)) {
        // If another thread is already initializing, buffer this event and
        // return immediately. This avoids blocking and preserves the event.
        if (RtsLayer::myNode() <= -1 || g_perfetto.initializing.load(std::memory_order_acquire)) {
            append_temp_buffer(tid, ev, par, ts_us, use_ts, kind);
            return false;
        }

        // Otherwise, this thread is responsible for kicking off initialization.
        if (use_ts) {
            TauTracePerfettoInitTS(tid, ts_us);
        } else {
            TauTracePerfettoInit(tid);
        }

        // If initialization is still pending (e.g., MPI not yet initialized),
        // buffer the event instead of dropping it.
        if (!g_perfetto.initialized.load(std::memory_order_acquire)) {
            append_temp_buffer(tid, ev, par, ts_us, use_ts, kind);
            return false;
        }
    }
    return true;
}

void TauTracePerfettoEventWithNodeId(long int ev, x_int64 par, int tid,
                                     x_uint64 ts_us, int use_ts, int node_id, int kind) {
    if (TAU_PERFETTO_UNLIKELY(g_perfetto.finished.load(std::memory_order_acquire) ||
                              g_perfetto.disabled.load(std::memory_order_relaxed))) {
        return;
    }

    TauInternalFunctionGuard guard;

    if (TAU_PERFETTO_UNLIKELY(kind == TAU_TRACE_EVENT_KIND_TEMP_FUNC)) {
        kind = TAU_TRACE_EVENT_KIND_FUNC;
    } else if (TAU_PERFETTO_UNLIKELY(kind == TAU_TRACE_EVENT_KIND_TEMP_USEREVENT)) {
        kind = TAU_TRACE_EVENT_KIND_USEREVENT;
    }

    uint32_t cur_gen = g_perfetto.session_gen.load(std::memory_order_acquire);
    if (TAU_PERFETTO_UNLIKELY(!g_perfetto.initialized.load(std::memory_order_acquire) ||
                              node_id <= -1)) {
        if (!buffer_or_init_before_emit(ev, par, tid, ts_us, use_ts, kind)) {
            return;
        }
        cur_gen = g_perfetto.session_gen.load(std::memory_order_acquire);
    }

    // ---- Buffer Replay & Thread Metadata ----
    PerfettoThreadData* td = get_thread_data(tid);
    if (TAU_PERFETTO_UNLIKELY(!td)) return;
    if (TAU_PERFETTO_UNLIKELY(td->local_gen != cur_gen)) {
        sync_thread_for_session_slow(td, tid, node_id, cur_gen);
    }

    // ---- Normal Event Emission Logic ----
    uint64_t actual_ts_us = use_ts ? ts_us : TauTraceGetTimeStamp(tid);
    uint64_t ts_ns = us_to_ns(actual_ts_us);

    if (TAU_PERFETTO_UNLIKELY(ts_ns <= td->last_ts_ns)) {
        ts_ns = td->last_ts_ns + 1;
    }

    const bool on_default_track = (!td->is_fake && td->os_tid == get_current_os_tid_cached());

    if (TAU_PERFETTO_LIKELY(is_func(kind))) {
        bool is_enter = (par == 1);
        emit_function(td, on_default_track, ev, is_enter, ts_ns);
    } else if (is_user(kind)) {
        emit_user_event(td, on_default_track, (uint64_t)ev, par, ts_ns);
    }

    uint64_t local_count;
    if (TAU_PERFETTO_LIKELY(on_default_track)) {
        // Single-writer thread-local counter: plain load+store avoids RMW.
        local_count = td->events_emitted.load(std::memory_order_relaxed) + 1;
        td->events_emitted.store(local_count, std::memory_order_relaxed);
    } else {
        local_count = td->events_emitted.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    if (TAU_PERFETTO_UNLIKELY(g_perfetto.debug_enabled && (local_count % 100000) == 0)) {
        fprintf(stderr, "TAU_PERFETTO_DIAG[rank=%d]: progress: %lu events emitted on tid=%d (pid=%d)\n",
                node_id, (unsigned long)local_count, tid, (int)getpid());
        fflush(stderr);
    }
    td->last_ts_ns = ts_ns;
}

void TauTracePerfettoEvent(long int ev, x_int64 par, int tid,
                           x_uint64 ts, int use_ts, int kind) {
    TauTracePerfettoEventWithNodeId(ev, par, tid, ts, use_ts, RtsLayer::myNode(), kind);
}

/* ------------------------------------------------------------------------- *
 * Direct MPI message
 * ------------------------------------------------------------------------- */
void TauTracePerfettoMsg(int send_or_recv, int type, int other_id, int length,
                         x_uint64 ts_us, int use_ts, int node_id) {
    if (TAU_PERFETTO_UNLIKELY(g_perfetto.finished.load(std::memory_order_acquire) ||
                              g_perfetto.disabled.load(std::memory_order_relaxed))) {
        return;
    }

    TauInternalFunctionGuard guard;
    int t = RtsLayer::myThread();

    if (TAU_PERFETTO_UNLIKELY(!g_perfetto.initialized.load(std::memory_order_acquire))) {
        if (use_ts) {
            TauTracePerfettoInitTS(t, ts_us);
        } else {
            TauTracePerfettoInit(t);
        }
        if (!g_perfetto.initialized.load(std::memory_order_acquire)) return;
    }

    int my_rank = (int)get_rank();
    uint32_t cur_gen = g_perfetto.session_gen.load(std::memory_order_acquire);
    PerfettoThreadData* td = get_thread_data(t);
    if (TAU_PERFETTO_UNLIKELY(!td)) return;
    if (TAU_PERFETTO_UNLIKELY(td->local_gen != cur_gen)) {
        sync_thread_for_session_slow(td, t, my_rank, cur_gen);
    }

    bool is_send = (send_or_recv == TAU_MESSAGE_SEND);
    int src_rank = is_send ? my_rank : other_id;
    int dst_rank = is_send ? other_id : my_rank;

    uint64_t flow_id = next_mpi_flow_id(is_send, src_rank, dst_rank, type);
    uint64_t actual_ts_us = use_ts ? ts_us : TauTraceGetTimeStamp(t);
    uint64_t ts_ns = advance_monotonic_ts_ns(td, us_to_ns(actual_ts_us));
    const bool on_default_track = (!td->is_fake && td->os_tid == get_current_os_tid_cached());

    emit_mpi_message(td, on_default_track, is_send, flow_id,
                     src_rank, dst_rank, type, length, ts_ns);
    if (TAU_PERFETTO_LIKELY(on_default_track)) {
        td->events_emitted.store(
            td->events_emitted.load(std::memory_order_relaxed) + 1,
            std::memory_order_relaxed);
    } else {
        td->events_emitted.fetch_add(1, std::memory_order_relaxed);
    }
    (void)node_id;
}

/* ------------------------------------------------------------------------- *
 * Collectives
 * ------------------------------------------------------------------------- */
void TauTracePerfettoBarrierAllStart(int tag) {
    if (g_perfetto.finished.load(std::memory_order_acquire) ||
        g_perfetto.disabled.load(std::memory_order_relaxed)) return;
    TauInternalFunctionGuard guard;
    if (!g_perfetto.initialized.load(std::memory_order_acquire)) return;

    int tid = RtsLayer::myThread();
    PerfettoThreadData* td = get_thread_data(tid);
    if (!td) return;
    if (!td->track_defined) ensure_thread_metadata((int)get_rank(), tid, td);
    if (!td->track_defined || td->os_tid == 0) return;

    uint64_t ts_ns = advance_monotonic_ts_ns(td, current_ts_ns_for_thread(tid));
    const bool on_default_track = (!td->is_fake && td->os_tid == get_current_os_tid_cached());
    if (on_default_track) {
        TRACE_EVENT_BEGIN("tau_mpi", "MPI_Barrier", ts_ns, "tag", tag);
    } else {
        auto track = perfetto::ThreadTrack::ForThread((uint64_t)td->os_tid);
        TRACE_EVENT_BEGIN("tau_mpi", "MPI_Barrier", track, ts_ns, "tag", tag);
    }
    td->events_emitted.fetch_add(1, std::memory_order_relaxed);
}

void TauTracePerfettoBarrierAllEnd(int tag) {
    if (g_perfetto.finished.load(std::memory_order_acquire) ||
        g_perfetto.disabled.load(std::memory_order_relaxed)) return;
    TauInternalFunctionGuard guard;
    if (!g_perfetto.initialized.load(std::memory_order_acquire)) return;

    int tid = RtsLayer::myThread();
    PerfettoThreadData* td = get_thread_data(tid);
    if (!td) return;
    if (!td->track_defined) ensure_thread_metadata((int)get_rank(), tid, td);
    if (!td->track_defined || td->os_tid == 0) return;

    uint64_t ts_ns = advance_monotonic_ts_ns(td, current_ts_ns_for_thread(tid));
    const bool on_default_track = (!td->is_fake && td->os_tid == get_current_os_tid_cached());
    if (on_default_track) {
        TRACE_EVENT_END("tau_mpi", ts_ns);
    } else {
        auto track = perfetto::ThreadTrack::ForThread((uint64_t)td->os_tid);
        TRACE_EVENT_END("tau_mpi", track, ts_ns);
    }
    td->events_emitted.fetch_add(1, std::memory_order_relaxed);
    (void)tag;
}

static const char* rma_collective_name(int type) {
    switch(type) {
        case TAU_TRACE_COLLECTIVE_TYPE_BARRIER:   return "RMA_Barrier";
        case TAU_TRACE_COLLECTIVE_TYPE_BROADCAST: return "RMA_Broadcast";
        case TAU_TRACE_COLLECTIVE_TYPE_ALLGATHER: return "RMA_Allgather";
        case TAU_TRACE_COLLECTIVE_TYPE_ALLREDUCE: return "RMA_Allreduce";
        default: return "RMA_Collective";
    }
}

void TauTracePerfettoRMACollectiveBegin(int tag, int type, int start, int stride,
                                        int size, int data_in, int data_out, int root) {
    if (g_perfetto.finished.load(std::memory_order_acquire) ||
        g_perfetto.disabled.load(std::memory_order_relaxed)) return;
    TauInternalFunctionGuard guard;
    if (!g_perfetto.initialized.load(std::memory_order_acquire)) return;

    int tid = RtsLayer::myThread();
    PerfettoThreadData* td = get_thread_data(tid);
    if (!td) return;
    if (!td->track_defined) ensure_thread_metadata((int)get_rank(), tid, td);
    if (!td->track_defined || td->os_tid == 0) return;

    uint64_t ts_ns = advance_monotonic_ts_ns(td, current_ts_ns_for_thread(tid));
    const char* op = rma_collective_name(type);
    const bool on_default_track = (!td->is_fake && td->os_tid == get_current_os_tid_cached());
    if (on_default_track) {
        TRACE_EVENT_BEGIN("tau_mpi", perfetto::StaticString{op}, ts_ns, "size", size);
    } else {
        auto track = perfetto::ThreadTrack::ForThread((uint64_t)td->os_tid);
        TRACE_EVENT_BEGIN("tau_mpi", perfetto::StaticString{op}, track, ts_ns, "size", size);
    }
    td->events_emitted.fetch_add(1, std::memory_order_relaxed);
    (void)tag;(void)start;(void)stride;(void)data_in;(void)data_out;(void)root;
}

void TauTracePerfettoRMACollectiveEnd(int tag, int type, int start, int stride,
                                      int size, int data_in, int data_out, int root) {
    if (g_perfetto.finished.load(std::memory_order_acquire) ||
        g_perfetto.disabled.load(std::memory_order_relaxed)) return;
    TauInternalFunctionGuard guard;
    if (!g_perfetto.initialized.load(std::memory_order_acquire)) return;

    int tid = RtsLayer::myThread();
    PerfettoThreadData* td = get_thread_data(tid);
    if (!td) return;
    if (!td->track_defined) ensure_thread_metadata((int)get_rank(), tid, td);
    if (!td->track_defined || td->os_tid == 0) return;

    uint64_t ts_ns = advance_monotonic_ts_ns(td, current_ts_ns_for_thread(tid));
    const bool on_default_track = (!td->is_fake && td->os_tid == get_current_os_tid_cached());
    if (on_default_track) {
        TRACE_EVENT_END("tau_mpi", ts_ns);
    } else {
        auto track = perfetto::ThreadTrack::ForThread((uint64_t)td->os_tid);
        TRACE_EVENT_END("tau_mpi", track, ts_ns);
    }
    td->events_emitted.fetch_add(1, std::memory_order_relaxed);
    (void)tag;(void)type;(void)start;(void)stride;(void)size;(void)data_in;(void)data_out;(void)root;
}

/* ------------------------------------------------------------------------- *
 * Flush
 * ------------------------------------------------------------------------- */
void TauTracePerfettoFlushBuffer(int tid){
    TauInternalFunctionGuard guard;
    std::lock_guard<std::mutex> lk(g_perfetto.global_state_mutex);
    if (g_perfetto.session && g_perfetto.initialized && !g_perfetto.finished) {
        g_perfetto.session->FlushBlocking();
    }
    (void)tid;
}

/* ------------------------------------------------------------------------- *
 * Shutdown
 * ------------------------------------------------------------------------- */
void TauTracePerfettoShutdownComms(int tid){
    TauInternalFunctionGuard guard;
    if (!g_perfetto.initialized.load(std::memory_order_acquire) ||
        g_perfetto.finished.load(std::memory_order_acquire)) {
        return;
    }

    uint32_t cur_gen = g_perfetto.session_gen.load(std::memory_order_acquire);
    int my_rank = (int)get_rank();
    std::vector<PerfettoThreadData*> threads;
    {
        std::lock_guard<std::mutex> lk(g_perfetto.global_state_mutex);
        threads = g_perfetto.thread_data;
    }
    for (int t = 0; t < (int)threads.size(); t++) {
        PerfettoThreadData* tdp = threads[t];
        if (!tdp) continue;
        // Replay our own thread unconditionally; for other threads, only flush
        // un-replayed pre-init buffers of threads that never entered normal
        // post-init emission (e.g. fake/GPU or pre-init helper threads) to avoid
        // racing with active worker threads.
        if (t == tid) {
            if (tdp->local_gen != cur_gen) {
                sync_thread_for_session_slow(tdp, t, my_rank, cur_gen);
            }
        } else if (tdp->is_fake || tdp->thread_closed || tdp->local_gen == 0) {
            bool needs_replay = false;
            {
                std::lock_guard<std::mutex> tlk(tdp->temp_buf_mutex);
                needs_replay = (tdp->replayed_gen != cur_gen &&
                                tdp->temp_buffers != nullptr &&
                                !tdp->temp_buffers->empty());
            }
            if (needs_replay) {
                if (!tdp->track_defined) {
                    ensure_thread_metadata(my_rank, t, tdp);
                }
                write_temp_buffer(tdp, t, my_rank, cur_gen);
            }
        }
    }
    TauTracePerfettoFlushBuffer(tid);
}


/* ------------------------------------------------------------------------- *
 * Perfetto merge
 * ------------------------------------------------------------------------- */

static inline bool file_exists(const std::string& name) {
    struct stat buffer;
    return (stat(name.c_str(), &buffer) == 0);
}

/* Scan the trace directory for tau.rank_*.perfetto files and return the
 * count.  Used as a fallback when tau_totalnodes() is unreliable (e.g.
 * MPI_Init wrapper was bypassed because MPI was already initialized). */
static int TauPerfettoCountRankFiles(const char* dir) {
    int count = 0;
    DIR* d = opendir(dir);
    if (!d) return 0;
    struct dirent* entry;
    while ((entry = readdir(d)) != nullptr) {
        const char* name = entry->d_name;
        // Match pattern: tau.rank_<N>.perfetto  (not .done)
        if (strncmp(name, "tau.rank_", 9) == 0) {
            const char* dot = strrchr(name, '.');
            if (dot && strcmp(dot, ".perfetto") == 0) {
                count++;
            }
        }
    }
    closedir(d);
    return count;
}

/* ---- Protobuf varint helpers for merge-time sequence ID rewriting ---- */

// Encode a uint64 as a protobuf varint into buf. Returns bytes written.
static int encode_varint(uint64_t value, uint8_t* buf) {
    int n = 0;
    while (value > 0x7F) {
        buf[n++] = (uint8_t)((value & 0x7F) | 0x80);
        value >>= 7;
    }
    buf[n++] = (uint8_t)value;
    return n;
}

// Decode a protobuf varint from data at *pos. Returns value, advances *pos.
static uint64_t decode_varint(const uint8_t* data, size_t len, size_t* pos) {
    uint64_t result = 0;
    int shift = 0;
    while (*pos < len) {
        uint8_t b = data[*pos];
        (*pos)++;
        result |= (uint64_t)(b & 0x7F) << shift;
        if (!(b & 0x80)) return result;
        shift += 7;
        if (shift >= 64) break;
    }
    return result; // truncated
}

// Skip a protobuf field value based on wire type. Returns false if unparseable.
static bool skip_field(const uint8_t* data, size_t len, size_t* pos, int wire_type) {
    switch (wire_type) {
        case 0: // varint
            while (*pos < len && (data[*pos] & 0x80)) (*pos)++;
            if (*pos < len) (*pos)++;
            return true;
        case 1: // 64-bit
            *pos += 8;
            return *pos <= len;
        case 2: { // length-delimited
            uint64_t slen = decode_varint(data, len, pos);
            *pos += slen;
            return *pos <= len;
        }
        case 5: // 32-bit
            *pos += 4;
            return *pos <= len;
        default:
            return false;
    }
}

static std::string extract_thread_name(const uint8_t* data, size_t len) {
    size_t pos = 0;
    while (pos < len) {
        uint64_t tag = decode_varint(data, len, &pos);
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);
        if (fn == 5 && wt == 2) {
            uint64_t slen = decode_varint(data, len, &pos);
            if (pos + slen <= len) {
                return std::string((const char*)(data + pos), slen);
            }
            break;
        } else {
            if (!skip_field(data, len, &pos, wt)) break;
        }
    }
    return "";
}

/* Rewrite fields inside a ProcessDescriptor or ThreadDescriptor
 * submessage for merge-time naming.
 * When new_process_name is non-null, replaces field 6 (process_name)
 * with the given string.  The Perfetto UI displays process groups as
 * "{process_name} {pid}", so setting process_name="Rank" with
 * pid=rank gives clean "Rank 0" through "Rank N" labels.
 * When new_thread_name is non-null, replaces field 5 (thread_name)
 * in ThreadDescriptor.  The Perfetto UI displays thread tracks as
 * "{thread_name} {tid}".
 * Numeric PIDs/TIDs are preserved as-is (real OS values, not rewritten).
 * Returns a new submessage with modifications applied. */
static std::vector<uint8_t> rewrite_pid_in_submessage(
        const uint8_t* data, size_t len,
        const char* new_process_name = nullptr,
        const char* new_thread_name = nullptr) {
    std::vector<uint8_t> out;
    out.reserve(len + 40);
    bool found_process_name = false;
    bool found_thread_name = false;
    size_t pos = 0;
    while (pos < len) {
        size_t field_start = pos;
        uint64_t tag = decode_varint(data, len, &pos);
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);
        if (fn == 6) {
            // ProcessDescriptor.process_name (field 6).
            // If new_process_name is provided, replace it; otherwise strip it
            // so UI naming is driven by TrackDescriptor.name.
            size_t field_end = pos;
            if (!skip_field(data, len, &field_end, wt)) break;
            if (new_process_name) {
                pos = field_end;
                size_t name_len = strlen(new_process_name);
                uint8_t tag_buf[10];
                int tag_len = encode_varint((6 << 3) | 2, tag_buf);
                out.insert(out.end(), tag_buf, tag_buf + tag_len);
                uint8_t len_buf[10];
                int len_n = encode_varint(name_len, len_buf);
                out.insert(out.end(), len_buf, len_buf + len_n);
                out.insert(out.end(),
                           (const uint8_t*)new_process_name,
                           (const uint8_t*)new_process_name + name_len);
                found_process_name = true;
            } else {
                pos = field_end; // strip
            }
        } else if (fn == 5 && wt == 2 && new_thread_name) {
            // Replace thread_name (field 5) with the given label.
            // The Perfetto UI displays "{thread_name} {tid}".
            size_t field_end = pos;
            if (!skip_field(data, len, &field_end, wt)) break;
            pos = field_end;
            // Emit replacement field 5
            size_t name_len = strlen(new_thread_name);
            uint8_t tag_buf[10];
            int tag_len = encode_varint((5 << 3) | 2, tag_buf);
            out.insert(out.end(), tag_buf, tag_buf + tag_len);
            uint8_t len_buf[10];
            int len_n = encode_varint(name_len, len_buf);
            out.insert(out.end(), len_buf, len_buf + len_n);
            out.insert(out.end(),
                       (const uint8_t*)new_thread_name,
                       (const uint8_t*)new_thread_name + name_len);
            found_thread_name = true;
        } else {
            size_t field_end = pos;
            if (!skip_field(data, len, &field_end, wt)) break;
            out.insert(out.end(), data + field_start, data + field_end);
            pos = field_end;
        }
    }
    // If original had no process_name and we need to set one, inject it
    if (new_process_name && !found_process_name) {
        size_t name_len = strlen(new_process_name);
        uint8_t tag_buf[10];
        int tag_len = encode_varint((6 << 3) | 2, tag_buf);
        out.insert(out.end(), tag_buf, tag_buf + tag_len);
        uint8_t len_buf[10];
        int len_n = encode_varint(name_len, len_buf);
        out.insert(out.end(), len_buf, len_buf + len_n);
        out.insert(out.end(),
                   (const uint8_t*)new_process_name,
                   (const uint8_t*)new_process_name + name_len);
    }
    // If original had no thread_name and we need to set one, inject it
    if (new_thread_name && !found_thread_name) {
        size_t name_len = strlen(new_thread_name);
        uint8_t tag_buf[10];
        int tag_len = encode_varint((5 << 3) | 2, tag_buf);
        out.insert(out.end(), tag_buf, tag_buf + tag_len);
        uint8_t len_buf[10];
        int len_n = encode_varint(name_len, len_buf);
        out.insert(out.end(), len_buf, len_buf + len_n);
        out.insert(out.end(),
                   (const uint8_t*)new_thread_name,
                   (const uint8_t*)new_thread_name + name_len);
    }
    return out;
}

/* Rewrite a TrackDescriptor submessage for merge:
 *  - Rewrite PIDs in ProcessDescriptor (field 3) and ThreadDescriptor
 *    (field 4) to use rank_index as the PID.
 *  - Set ProcessDescriptor.process_name to "Rank" so the Perfetto UI
 *    displays each process group as "Rank {pid}" = "Rank 0", "Rank 1",
 *    etc., matching TAU's 0-indexed rank IDs.
 *  - Set ThreadDescriptor.thread_name to "Rank N, CPU Thread T" where
 *    T is a per-rank thread counter (0 for main thread).  The UI
 *    appends the tid (OS TID) giving "Rank N, CPU Thread T {os_tid}".
 *  - Set TrackDescriptor.name (field 2) to "Rank N" for consistency.
 *  - thread_counter tracks the next thread index per rank. */
static std::vector<uint8_t> rewrite_track_descriptor(
        const uint8_t* data, size_t len,
        int rank_index,
        std::unordered_map<int,int>& thread_counter,
        uint64_t* out_uuid = nullptr,
        bool* out_has_process_desc = nullptr) {
    char name_buf[64];
    snprintf(name_buf, sizeof(name_buf), "Rank %d", rank_index);
    size_t name_slen = strlen(name_buf);

    std::vector<uint8_t> out;
    out.reserve(len + 80);
    bool has_process_desc = false;
    bool has_thread_desc = false;
    // Quick scan: detect process/thread descriptors and extract uuid
    { size_t s = 0;
      while (s < len) {
        uint64_t t = decode_varint(data, len, &s);
        uint32_t f = (uint32_t)(t >> 3); int w = (int)(t & 0x07);
        if (f == 1 && w == 0) {
            uint64_t uuid = decode_varint(data, len, &s);
            if (out_uuid) *out_uuid = uuid;
            continue; // varint already consumed
        }
        if (f == 3 && w == 2) { has_process_desc = true; }
        if (f == 4 && w == 2) { has_thread_desc = true; }
        if (!skip_field(data, len, &s, w)) break;
      }
    }
    if (out_has_process_desc) *out_has_process_desc = has_process_desc;
    size_t pos = 0;
    while (pos < len) {
        size_t field_start = pos;
        uint64_t tag = decode_varint(data, len, &pos);
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);
        if (fn == 2 && wt == 2 && has_process_desc) {
            // Field 2: name — strip old on process tracks,
            // will inject new "Rank N" name at end
            uint64_t slen = decode_varint(data, len, &pos);
            pos += slen;
        } else if (fn == 3 && wt == 2) {
            // ProcessDescriptor — rewrite pid and set process_name="Rank N".
            uint64_t sub_len = decode_varint(data, len, &pos);
            size_t sub_end = pos + sub_len;
            if (sub_end > len) break;
            std::vector<uint8_t> rewritten =
                rewrite_pid_in_submessage(data + pos, (size_t)sub_len,
                                          /*new_process_name=*/name_buf);
            uint8_t tag_buf[10];
            int tag_len = encode_varint((3 << 3) | 2, tag_buf);
            out.insert(out.end(), tag_buf, tag_buf + tag_len);
            uint8_t len_buf[10];
            int len_n = encode_varint(rewritten.size(), len_buf);
            out.insert(out.end(), len_buf, len_buf + len_n);
            out.insert(out.end(), rewritten.begin(), rewritten.end());
            pos = sub_end;
        } else if (fn == 4 && wt == 2) {
            // ThreadDescriptor — rewrite pid and thread_name.
            // Assign a per-rank thread index (0 = main, 1+, etc.)
            uint64_t sub_len = decode_varint(data, len, &pos);
            size_t sub_end = pos + sub_len;
            if (sub_end > len) break;
            
            std::string old_tname = extract_thread_name(data + pos, (size_t)sub_len);
            char tname_buf[256];
            if (old_tname.empty() || old_tname.find("Rank ") == 0) {
                int tidx = thread_counter[rank_index]++;
                snprintf(tname_buf, sizeof(tname_buf),
                         "Rank %d, CPU Thread %d", rank_index, tidx);
            } else {
                // Preserve GPU thread names
                snprintf(tname_buf, sizeof(tname_buf), "%s", old_tname.c_str());
            }
            
            std::vector<uint8_t> rewritten =
                rewrite_pid_in_submessage(data + pos, (size_t)sub_len,
                                          /*new_process_name=*/nullptr,
                                          /*new_thread_name=*/tname_buf);
            uint8_t tag_buf[10];
            int tag_len = encode_varint((4 << 3) | 2, tag_buf);
            out.insert(out.end(), tag_buf, tag_buf + tag_len);
            uint8_t len_buf[10];
            int len_n = encode_varint(rewritten.size(), len_buf);
            out.insert(out.end(), len_buf, len_buf + len_n);
            out.insert(out.end(), rewritten.begin(), rewritten.end());
            pos = sub_end;
        } else {
            size_t field_end = pos;
            if (!skip_field(data, len, &field_end, wt)) break;
            out.insert(out.end(), data + field_start, data + field_end);
            pos = field_end;
        }
    }
    // Inject "Rank N" as field 2 (TrackDescriptor.name) for process tracks.
    // This is consistent with the API-level name but the Perfetto UI
    // primarily uses ProcessDescriptor.process_name + pid for the label.
    if (has_process_desc) {
        uint8_t name_tag_buf[10];
        int name_tag_len = encode_varint((2 << 3) | 2, name_tag_buf);
        out.insert(out.end(), name_tag_buf, name_tag_buf + name_tag_len);
        uint8_t name_len_buf[10];
        int name_len_n = encode_varint(name_slen, name_len_buf);
        out.insert(out.end(), name_len_buf, name_len_buf + name_len_n);
        out.insert(out.end(), (uint8_t*)name_buf, (uint8_t*)name_buf + name_slen);
    }
    return out;
}

/* Metadata extracted by rewrite_packet in a single pass. */
struct PacketRewriteInfo {
    std::vector<uint8_t> data;  // empty = drop packet
    uint64_t timestamp;         // final timestamp (rank+1 for descriptors, original for events)
    bool is_descriptor;
    bool is_process_desc;
    uint64_t descriptor_uuid;   // TrackDescriptor.uuid, 0 if not a descriptor
};

/* Rewrite a TracePacket during merge, extracting all metadata needed
 * by later phases in a single pair of passes.  Performs:
 *
 *   1. Rewrite trusted_packet_sequence_id (field 10): offset by
 *      (rank_index + 1) * SEQ_ID_STRIDE.
 *   2. Strip sequence_flags (field 13) from descriptor packets.
 *   3. Drop clock_snapshot packets (field 6).
 *   4. Rewrite TrackDescriptor (field 60) names/PIDs.
 *   5. Set descriptor timestamps to rank_index+1 for deterministic
 *      ordering (eliminates separate packet_rewrite_timestamp call).
 *   6. Extract TrackDescriptor uuid and ProcessDescriptor presence.
 *
 * Returns PacketRewriteInfo with the rewritten packet and all metadata.
 * An empty data vector signals the packet should be dropped.
 */
static const uint32_t SEQ_ID_STRIDE = 10000;

static PacketRewriteInfo rewrite_packet(
        const uint8_t* packet_data, size_t packet_len,
        int rank_index,
        std::unordered_map<int,int>& thread_counter) {

    PacketRewriteInfo result = {};

    // ---- First pass: scan for key fields and extract timestamp ----
    bool has_clock_snapshot = false;
    bool has_track_descriptor = false;
    bool has_meta_field = false;
    uint64_t original_timestamp = 0;

    size_t pos = 0;
    while (pos < packet_len) {
        uint64_t tag = decode_varint(packet_data, packet_len, &pos);
        uint32_t field_number = (uint32_t)(tag >> 3);
        int wire_type = (int)(tag & 0x07);

        if (field_number == 6 && wire_type == 2) {
            has_clock_snapshot = true;
        } else if (field_number == 60) {
            has_track_descriptor = true;
        } else if (field_number == 33 || field_number == 36 || field_number == 45) {
            has_meta_field = true;
        } else if (field_number == 8 && wire_type == 0) {
            original_timestamp = decode_varint(packet_data, packet_len, &pos);
            continue; // varint already consumed
        }
        if (!skip_field(packet_data, packet_len, &pos, wire_type)) break;
    }

    // Drop clock_snapshot packets.
    if (has_clock_snapshot) {
        return result;
    }

    // Determine descriptor status and output timestamp
    result.is_descriptor = has_track_descriptor || has_meta_field
                           || (original_timestamp == 0);
    uint64_t output_timestamp = result.is_descriptor
        ? (uint64_t)(rank_index + 1) : original_timestamp;
    result.timestamp = output_timestamp;

    // ---- Second pass: rebuild payload, extract event metadata ----
    std::vector<uint8_t> new_payload;
    new_payload.reserve(packet_len + 30);

    bool seq_written = false;
    bool ts_written = false;

    pos = 0;
    while (pos < packet_len) {
        size_t field_start = pos;
        uint64_t tag = decode_varint(packet_data, packet_len, &pos);
        uint32_t field_number = (uint32_t)(tag >> 3);
        int wire_type = (int)(tag & 0x07);

        if (field_number == 8 && wire_type == 0) {
            // Timestamp — write the (possibly rewritten) output timestamp
            (void)decode_varint(packet_data, packet_len, &pos);
            uint8_t tag_buf[10];
            int tag_len = encode_varint((8 << 3) | 0, tag_buf);
            new_payload.insert(new_payload.end(), tag_buf, tag_buf + tag_len);
            uint8_t ts_buf[10];
            int ts_len = encode_varint(output_timestamp, ts_buf);
            new_payload.insert(new_payload.end(), ts_buf, ts_buf + ts_len);
            ts_written = true;
        } else if (field_number == 10 && wire_type == 0) {
            // trusted_packet_sequence_id — rewrite
            uint64_t old_seq = decode_varint(packet_data, packet_len, &pos);
            uint64_t new_seq = old_seq + (uint64_t)(rank_index + 1) * SEQ_ID_STRIDE;
            new_payload.push_back(0x50); // tag: field 10, wire type 0
            uint8_t vbuf[10];
            int vlen = encode_varint(new_seq, vbuf);
            new_payload.insert(new_payload.end(), vbuf, vbuf + vlen);
            seq_written = true;
        } else if (field_number == 11 && wire_type == 2) {
            // TrackEvent — copy verbatim (no per-event metadata needed)
            uint64_t te_len = decode_varint(packet_data, packet_len, &pos);
            size_t te_end = pos + (size_t)te_len;
            if (te_end > packet_len) break;
            new_payload.insert(new_payload.end(),
                               packet_data + field_start,
                               packet_data + te_end);
            pos = te_end;
        } else if (field_number == 13 && result.is_descriptor) {
            // sequence_flags — strip from descriptor packets.
            // Descriptors are re-sorted to appear first in the merged
            // output.  Keeping SEQ_INCREMENTAL_STATE_CLEARED on them
            // causes the trace processor to reset incremental state at
            // the descriptor's synthetic timestamp, breaking track
            // association for subsequent events before the next SDK
            // flush re-establishes it.  Event packets keep their flags.
            if (!skip_field(packet_data, packet_len, &pos, wire_type)) break;
        } else if (field_number == 60 && wire_type == 2) {
            // TrackDescriptor — rewrite names/PIDs, extract uuid
            uint64_t td_len = decode_varint(packet_data, packet_len, &pos);
            size_t td_end = pos + td_len;
            if (td_end > packet_len) break;

            uint64_t td_uuid = 0;
            bool td_has_process = false;
            std::vector<uint8_t> rewritten_td =
                rewrite_track_descriptor(
                    packet_data + pos, (size_t)td_len,
                    rank_index, thread_counter,
                    &td_uuid, &td_has_process);
            result.descriptor_uuid = td_uuid;
            result.is_process_desc = td_has_process;

            uint8_t tag_buf[10];
            int tag_len = encode_varint((60 << 3) | 2, tag_buf);
            new_payload.insert(new_payload.end(), tag_buf, tag_buf + tag_len);
            uint8_t len_buf[10];
            int len_n = encode_varint(rewritten_td.size(), len_buf);
            new_payload.insert(new_payload.end(), len_buf, len_buf + len_n);
            new_payload.insert(new_payload.end(),
                               rewritten_td.begin(), rewritten_td.end());
            pos = td_end;
        } else {
            // Copy field as-is
            size_t field_end = pos;
            if (!skip_field(packet_data, packet_len, &field_end, wire_type)) break;
            new_payload.insert(new_payload.end(),
                               packet_data + field_start,
                               packet_data + field_end);
            pos = field_end;
        }
    }

    // Inject seq_id if not present in original packet
    if (!seq_written) {
        uint64_t injected_seq = (uint64_t)(rank_index + 1) * SEQ_ID_STRIDE;
        new_payload.push_back(0x50);
        uint8_t vbuf[10];
        int vlen = encode_varint(injected_seq, vbuf);
        new_payload.insert(new_payload.end(), vbuf, vbuf + vlen);
    }

    // Inject timestamp for descriptor packets that had no field 8
    if (!ts_written && result.is_descriptor) {
        uint8_t tag_buf[10];
        int tag_len = encode_varint((8 << 3) | 0, tag_buf);
        new_payload.insert(new_payload.end(), tag_buf, tag_buf + tag_len);
        uint8_t ts_buf[10];
        int ts_len = encode_varint(output_timestamp, ts_buf);
        new_payload.insert(new_payload.end(), ts_buf, ts_buf + ts_len);
    }

    // ---- Wrap in outer field-1 tag + length ----
    uint8_t outer_tag = (1 << 3) | 2; // 0x0A
    uint8_t outer_len_buf[10];
    int outer_len_n = encode_varint(new_payload.size(), outer_len_buf);

    result.data.reserve(1 + outer_len_n + new_payload.size());
    result.data.push_back(outer_tag);
    result.data.insert(result.data.end(), outer_len_buf, outer_len_buf + outer_len_n);
    result.data.insert(result.data.end(), new_payload.begin(), new_payload.end());
    return result;
}

/* A parsed packet ready for sorted output. */
struct MergePacket {
    std::vector<uint8_t> data;  // Serialized outer wrapper (field 1 + payload)
    uint64_t timestamp;
    int rank;
    bool is_descriptor;    // Track/process descriptors go first
    bool is_process_desc;  // Process descs must come before thread descs
    uint64_t descriptor_uuid; // TrackDescriptor.uuid, 0 if not a descriptor
};

/* Read a rank file, parse all packets, rewrite them for merge
 * (seq IDs, sequence_flags on descriptors), and append to the
 * output vector.  thread_counter tracks per-rank thread indices
 * for naming thread descriptors. */
static bool parse_rank_file_for_merge(
        const char* rank_path, int rank_index,
        std::vector<MergePacket>& out_packets,
    std::unordered_map<int,int>& thread_counter,
    std::unordered_map<int, std::unordered_set<uint64_t> >& seen_desc_uuids) {

    int fd = open(rank_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "TAU: Perfetto: WARNING: Could not open trace for rank %d at %s. Skipping.\n",
                rank_index, rank_path);
        return true;
    }
    struct stat st;
    fstat(fd, &st);
    size_t file_size = (size_t)st.st_size;
    if (file_size == 0) {
        close(fd);
        fprintf(stderr, "TAU: Perfetto: WARNING: Empty trace for rank %d at %s. Skipping.\n",
                rank_index, rank_path);
        return true;
    }

    uint8_t* file_data = (uint8_t*)malloc(file_size);
    if (!file_data) {
        close(fd);
        fprintf(stderr, "TAU: Perfetto: ERROR: Could not allocate %zu bytes for rank %d.\n",
                file_size, rank_index);
        return false;
    }

    size_t total_read = 0;
    while (total_read < file_size) {
        ssize_t n = read(fd, file_data + total_read, file_size - total_read);
        if (n <= 0) break;
        total_read += n;
    }
    close(fd);

    size_t pos = 0;
    int packets = 0;
    while (pos < total_read) {
        size_t pkt_start = pos;
        uint64_t tag = decode_varint(file_data, total_read, &pos);
        uint32_t field_number = (uint32_t)(tag >> 3);
        int wire_type = (int)(tag & 0x07);

        if (wire_type != 2) {
            if (!skip_field(file_data, total_read, &pos, wire_type)) break;
            // Non-length-delimited top-level data — include as-is
            MergePacket mp;
            mp.data.assign(file_data + pkt_start, file_data + pos);
            mp.timestamp = 0;
            mp.rank = rank_index;
            mp.is_descriptor = true;
            mp.is_process_desc = false;
            mp.descriptor_uuid = 0;
            out_packets.push_back(std::move(mp));
            continue;
        }

        uint64_t pkt_len = decode_varint(file_data, total_read, &pos);
        if (pos + pkt_len > total_read) break;

        if (field_number == 1) {
            // TracePacket — rewrite and extract all metadata in one call
            PacketRewriteInfo info = rewrite_packet(
                    file_data + pos, (size_t)pkt_len, rank_index,
                    thread_counter);
            if (!info.data.empty()) {
                // Deduplicate TrackDescriptors (same uuid) per rank
                if (info.is_descriptor && info.descriptor_uuid != 0) {
                    if (seen_desc_uuids[rank_index].count(info.descriptor_uuid) != 0) {
                        pos += pkt_len;
                        continue;
                    }
                    seen_desc_uuids[rank_index].insert(info.descriptor_uuid);
                }

                MergePacket mp;
                mp.data = std::move(info.data);
                mp.timestamp = info.timestamp;
                mp.rank = rank_index;
                mp.is_descriptor = info.is_descriptor;
                mp.is_process_desc = info.is_process_desc;
                mp.descriptor_uuid = info.descriptor_uuid;

                out_packets.push_back(std::move(mp));
                packets++;
            }
        } else {
            // Non-packet top-level field — include as-is
            MergePacket mp;
            mp.data.assign(file_data + pkt_start, file_data + pos + pkt_len);
            mp.timestamp = 0;
            mp.rank = rank_index;
            mp.is_descriptor = true;
            mp.is_process_desc = false;
            mp.descriptor_uuid = 0;
            out_packets.push_back(std::move(mp));
        }
        pos += pkt_len;
    }

    free(file_data);
    TAU_VERBOSE("TAU: Perfetto: rank %d: parsed %d packets for sorted merge\n",
                rank_index, packets);
    return true;
}

static void TauPerfettoMergeAllRanks(const char* dir, int num_ranks) {

    if (num_ranks <= 0) {
        printf("TAU: Perfetto merge skipped: number of ranks provided was %d.\n", num_ranks);
        return;
    }    

    bool do_gzip = TauEnv_get_perfetto_compress();
    std::string stem = std::string(dir) + "/tau.perfetto";
    std::string ext = do_gzip ? ".gz" : "";
    std::string out_path = stem + ext;

    int version = 1;
    while (file_exists(out_path)) {
        out_path = stem + "." + std::to_string(version++) + ext;
    }

    if (out_path != stem + ext) {
        printf("TAU: Perfetto: WARNING: Output file %s%s already exists. Saving to %s instead.\n",
               stem.c_str(), ext.c_str(), out_path.c_str());
    }

    printf("TAU: Perfetto: Starting trace merge for %d ranks into %s ...\n",
           num_ranks, out_path.c_str());
    fflush(stdout);

    struct timespec merge_ts_start;
    clock_gettime(CLOCK_MONOTONIC, &merge_ts_start);

    // ---- Phase 1: Read and parse all per-rank files ----
    std::vector<MergePacket> all_packets;
    all_packets.reserve(2000000 * num_ranks);  // rough estimate
    std::unordered_map<int,int> thread_counter;  // per-rank thread index
    std::unordered_map<int, std::unordered_set<uint64_t> > seen_desc_uuids;

    bool success = true;
    int files_merged_count = 0;

    for (int i = 0; i < num_ranks; ++i) {
        char rank_path[1024];
        snprintf(rank_path, sizeof(rank_path), "%s/tau.rank_%d.perfetto", dir, i);
        struct stat st;
        if (stat(rank_path, &st) == 0) {
            TAU_VERBOSE("TAU: Perfetto: rank %d: %s (%ld bytes)\n", i, rank_path, (long)st.st_size);
        } else {
            fprintf(stderr, "TAU: Perfetto: rank %d: %s (MISSING)\n", i, rank_path);
            continue;
        }
        if (!parse_rank_file_for_merge(rank_path, i, all_packets,
                                       thread_counter, seen_desc_uuids)) {
            success = false;
            break;
        }
        files_merged_count++;
    }

    if (!success) {
        fprintf(stderr, "TAU: Perfetto merge failed during file parsing.\n");
        fflush(stdout);
        return;
    }

    printf("TAU: Perfetto: Parsed %zu total packets from %d ranks. Sorting by timestamp...\n",
           all_packets.size(), files_merged_count);
    fflush(stdout);

    // Count event packets (non-descriptor, non-empty) per rank for
    // adaptive padding in Phase 2.
    std::vector<int> rank_event_counts(num_ranks, 0);
    for (size_t i = 0; i < all_packets.size(); ++i) {
        const MergePacket& mp = all_packets[i];
        if (!mp.is_descriptor && !mp.data.empty() &&
            mp.rank >= 0 && mp.rank < num_ranks)
            rank_event_counts[mp.rank]++;
    }

    // ---- Phase 2: Padding for deterministic process ordering ----
    // The Perfetto UI sorts processes primarily by sliceCount DESC.
    // Without padding, ranks with naturally different event counts
    // appear in wrong order.  We compute per-rank padding adaptively:
    //   pad_count[r] = (max_events - events[r])       // equalise
    //                + (num_ranks - 1 - r) * TIEBREAK  // rank order
    // This guarantees rank 0 has the most total slices even when
    // event counts vary widely across ranks.
    {
        // Small per-rank tiebreaker: just enough to order equal-count ranks
        static const int TIEBREAK_STEP = 200;

        int max_events = *std::max_element(rank_event_counts.begin(),
                                           rank_event_counts.end());

        // Find global max timestamp and first thread track UUID per rank
        uint64_t global_max_ts = 0;
        std::unordered_map<int, uint64_t> rank_thread_uuids;

        for (const auto& mp : all_packets) {
            if (!mp.is_descriptor && mp.timestamp > global_max_ts)
                global_max_ts = mp.timestamp;
            // Collect first non-process descriptor UUID per rank
            if (mp.is_descriptor && !mp.is_process_desc && mp.descriptor_uuid != 0) {
                if (rank_thread_uuids.find(mp.rank) == rank_thread_uuids.end()) {
                    rank_thread_uuids[mp.rank] = mp.descriptor_uuid;
                }
            }
        }

        uint64_t pad_base_ts = global_max_ts + 1000000ULL;  // 1ms after last event

        for (int r = 0; r < num_ranks; ++r) {
            // Equalise + tiebreak: rank 0 gets the most total slices
            int equalize = max_events - rank_event_counts[r];
            int tiebreak = (num_ranks - 1 - r) * TIEBREAK_STEP;
            int pad_count = equalize + tiebreak;
            if (pad_count <= 0) continue;

            auto uuid_it = rank_thread_uuids.find(r);
            if (uuid_it == rank_thread_uuids.end()) continue;
            uint64_t track_uuid = uuid_it->second;

            // Rank-unique seq_id for padding; BEGIN packets include
            // SEQ_INCREMENTAL_STATE_CLEARED so any valid id works.
            uint64_t pad_seq_id = (uint64_t)(r + 1) * SEQ_ID_STRIDE;

            for (int p = 0; p < pad_count; ++p) {
                // Use stride of 2 so BEGIN (even) sorts before END (odd)
                // at distinct timestamps.  Same-timestamp BEGIN/END pairs
                // are not guaranteed to survive std::sort ordering.
                uint64_t ts_begin = pad_base_ts + (uint64_t)p * 2;
                uint64_t ts_end   = ts_begin + 1;

                // Build BEGIN packet
                {
                    uint64_t ts = ts_begin;
                    // TrackEvent: type=1 (BEGIN), track_uuid, name=".pad"
                    std::vector<uint8_t> te;
                    uint8_t buf[10]; int n;
                    n = encode_varint((9 << 3) | 0, buf);
                    te.insert(te.end(), buf, buf + n);
                    n = encode_varint(1, buf);  // TYPE_SLICE_BEGIN
                    te.insert(te.end(), buf, buf + n);
                    n = encode_varint((11 << 3) | 0, buf);
                    te.insert(te.end(), buf, buf + n);
                    n = encode_varint(track_uuid, buf);
                    te.insert(te.end(), buf, buf + n);
                    // name = ".pad"
                    const char* pad_name = ".pad";
                    size_t nm_len = 4;
                    n = encode_varint((23 << 3) | 2, buf);
                    te.insert(te.end(), buf, buf + n);
                    n = encode_varint(nm_len, buf);
                    te.insert(te.end(), buf, buf + n);
                    te.insert(te.end(), (const uint8_t*)pad_name,
                              (const uint8_t*)pad_name + nm_len);

                    // TracePacket payload
                    std::vector<uint8_t> payload;
                    n = encode_varint((8 << 3) | 0, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint(ts, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint((10 << 3) | 0, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint(pad_seq_id, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint((11 << 3) | 2, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint(te.size(), buf);
                    payload.insert(payload.end(), buf, buf + n);
                    payload.insert(payload.end(), te.begin(), te.end());
                    n = encode_varint((13 << 3) | 0, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint(1, buf);  // SEQ_INCREMENTAL_STATE_CLEARED
                    payload.insert(payload.end(), buf, buf + n);

                    // Outer wrapper
                    std::vector<uint8_t> pkt;
                    pkt.push_back(0x0A);  // field 1, wire type 2
                    n = encode_varint(payload.size(), buf);
                    pkt.insert(pkt.end(), buf, buf + n);
                    pkt.insert(pkt.end(), payload.begin(), payload.end());

                    MergePacket mp;
                    mp.data = std::move(pkt);
                    mp.timestamp = ts_begin;
                    mp.rank = r;
                    mp.is_descriptor = false;
                    mp.is_process_desc = false;
                    mp.descriptor_uuid = 0;
                    all_packets.push_back(std::move(mp));
                }

                // Build END packet (ts_end = ts_begin + 1 → ~zero duration)
                {
                    std::vector<uint8_t> te;
                    uint8_t buf[10]; int n;
                    n = encode_varint((9 << 3) | 0, buf);
                    te.insert(te.end(), buf, buf + n);
                    n = encode_varint(2, buf);  // TYPE_SLICE_END
                    te.insert(te.end(), buf, buf + n);
                    n = encode_varint((11 << 3) | 0, buf);
                    te.insert(te.end(), buf, buf + n);
                    n = encode_varint(track_uuid, buf);
                    te.insert(te.end(), buf, buf + n);

                    std::vector<uint8_t> payload;
                    n = encode_varint((8 << 3) | 0, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint(ts_end, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint((10 << 3) | 0, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint(pad_seq_id, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint((11 << 3) | 2, buf);
                    payload.insert(payload.end(), buf, buf + n);
                    n = encode_varint(te.size(), buf);
                    payload.insert(payload.end(), buf, buf + n);
                    payload.insert(payload.end(), te.begin(), te.end());

                    std::vector<uint8_t> pkt;
                    pkt.push_back(0x0A);
                    n = encode_varint(payload.size(), buf);
                    pkt.insert(pkt.end(), buf, buf + n);
                    pkt.insert(pkt.end(), payload.begin(), payload.end());

                    MergePacket mp;
                    mp.data = std::move(pkt);
                    mp.timestamp = ts_end;
                    mp.rank = r;
                    mp.is_descriptor = false;
                    mp.is_process_desc = false;
                    mp.descriptor_uuid = 0;
                    all_packets.push_back(std::move(mp));
                }
            }
        }

        if (num_ranks > 1) {
            printf("TAU: Perfetto: Added adaptive ordering padding "
                   "(tiebreak=%d/step, max_events=%d, %d ranks)\n",
                   TIEBREAK_STEP, max_events, num_ranks);
        }
    }

    // ---- Phase 3: Sort — descriptors then events ----
    // Two-tier sort:
    //   Tier 1: Descriptors (is_descriptor=true) — sorted by rank, then
    //           process descriptors before thread descriptors within rank
    //   Tier 2: Events — sorted by timestamp, then rank
    //
    // Process descriptors MUST appear before thread descriptors for the
    // same rank so the trace processor creates the process entry first.
    //
    // Remove any packets with empty data (safety — none expected).
    all_packets.erase(
        std::remove_if(all_packets.begin(), all_packets.end(),
                       [](const MergePacket& mp) { return mp.data.empty(); }),
        all_packets.end());

    // Preserve intra-rank packet ordering on equal timestamps so
    // SEQ_INCREMENTAL_STATE_CLEARED / TracePacketDefaults packets always
    // precede TrackEvent and InternedData packets emitted at the same ts.
    std::stable_sort(all_packets.begin(), all_packets.end(),
        [](const MergePacket& a, const MergePacket& b) {
            if (a.is_descriptor != b.is_descriptor)
                return a.is_descriptor;  // descriptors first
            if (a.is_descriptor) {
                // Within descriptors: first by rank
                if (a.rank != b.rank)
                    return a.rank < b.rank;
                // Within same rank: process desc before thread desc
                if (a.is_process_desc != b.is_process_desc)
                    return a.is_process_desc;
                return false; // stable
            }
            // Events: order by timestamp, then rank
            if (a.timestamp != b.timestamp)
                return a.timestamp < b.timestamp;
            return a.rank < b.rank;
        });

    printf("TAU: Perfetto: Sort complete. Writing merged output...\n");
    fflush(stdout);

    // ---- Phase 3: Write sorted packets ----

    if (do_gzip) {
        gzFile out = gzopen(out_path.c_str(), "wb6");
        if (!out) {
            fprintf(stderr, "TAU: Perfetto: failed to open %s for gzip output\n", out_path.c_str());
            success = false;
        } else {
            for (size_t i = 0; i < all_packets.size() && success; ++i) {
                const auto& pkt = all_packets[i];
                size_t written = 0;
                while (written < pkt.data.size()) {
                    unsigned chunk = (unsigned)std::min(
                        pkt.data.size() - written, (size_t)(1 << 20));
                    int n = gzwrite(out, pkt.data.data() + written, chunk);
                    if (n <= 0) {
                        int errnum = 0;
                        const char* zerr_msg = gzerror(out, &errnum);
                        fprintf(stderr, "TAU: Perfetto: gzwrite error: %s\n", zerr_msg);
                        success = false;
                        break;
                    }
                    written += n;
                }
            }
            gzclose(out);
        }
    } else {
        int out_fd = open(out_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (out_fd < 0) {
            fprintf(stderr, "TAU: Perfetto: failed to open %s for output\n", out_path.c_str());
            success = false;
        } else {
            for (size_t i = 0; i < all_packets.size() && success; ++i) {
                const auto& pkt = all_packets[i];
                size_t written = 0;
                while (written < pkt.data.size()) {
                    ssize_t n = write(out_fd, pkt.data.data() + written,
                                      pkt.data.size() - written);
                    if (n <= 0) {
                        perror("TAU: Perfetto: write error");
                        success = false;
                        break;
                    }
                    written += n;
                }
            }
            fsync(out_fd);
            close(out_fd);
        }
    }

	if (success) {
        struct timespec merge_ts_end;
        clock_gettime(CLOCK_MONOTONIC, &merge_ts_end);
        double merge_elapsed = (merge_ts_end.tv_sec - merge_ts_start.tv_sec)
            + (merge_ts_end.tv_nsec - merge_ts_start.tv_nsec) / 1.0e9;
        printf("TAU: Perfetto merge complete (%d of %d expected files merged) in %.2f seconds.\n",
               files_merged_count, num_ranks, merge_elapsed);
        if (TauEnv_get_perfetto_keep_files()) {
            printf("TAU: Perfetto: Keeping per-rank trace files (TAU_PERFETTO_KEEP_FILES=1).\n");
        } else {
            printf("TAU: Perfetto: Cleaning up per-rank trace files.\n");
            for (int i = 0; i < num_ranks; ++i) {
                char rank_path[1024];
                snprintf(rank_path, sizeof(rank_path), "%s/tau.rank_%d.perfetto", dir, i);
                unlink(rank_path);
	    		char done_path[1024];
                snprintf(done_path, sizeof(done_path), "%s/tau.rank_%d.perfetto.done", dir, i);
                unlink(done_path);
            }
        }
    } else {
        struct timespec merge_ts_end;
        clock_gettime(CLOCK_MONOTONIC, &merge_ts_end);
        double merge_elapsed = (merge_ts_end.tv_sec - merge_ts_start.tv_sec)
            + (merge_ts_end.tv_nsec - merge_ts_start.tv_nsec) / 1.0e9;
        fprintf(stderr, "TAU: Perfetto merge failed after %.2f seconds.\n", merge_elapsed);
        fprintf(stderr, "TAU: Perfetto: Deleting incomplete output file %s.\n", out_path.c_str());
        unlink(out_path.c_str());
    }
    fflush(stdout);
}

static bool TauPerfettoWaitForSentinels(const char* dir, int total_ranks) {
    const int max_wait_sec = 120;
    const int check_interval_ms = 250;
	
	if(total_ranks <= 1) {
        return true;
    }

    printf("TAU: Perfetto: Rank 0 waiting for %d ranks to complete (timeout: %d seconds)...\n",
           total_ranks, max_wait_sec);
    fflush(stdout);

    auto start_time = time(nullptr);

    while (true) {
        std::vector<int> missing_ranks;
        for (int i = 0; i < total_ranks; ++i) {
            char sentinel_path[1024];
            snprintf(sentinel_path, sizeof(sentinel_path), "%s/tau.rank_%d.perfetto.done", dir, i);
            
            if (!file_exists(sentinel_path)) {
                missing_ranks.push_back(i);
            }
        }

        if (missing_ranks.empty()) {
            printf("TAU: Perfetto: All %d ranks complete.\n", total_ranks);
            fflush(stdout);
            return true;
        }

        if (difftime(time(nullptr), start_time) > max_wait_sec) {
            fprintf(stderr, "TAU: Perfetto: ERROR: Timed out after %d seconds waiting for sentinel files.\n", max_wait_sec);
            
            std::string missing_list_str;
            for(size_t i = 0; i < missing_ranks.size(); ++i) {
                if (i >= 5) { // Don't print a huge list
                    missing_list_str += "and " + std::to_string(missing_ranks.size() - i) + " more...";
                    break;
                }
                missing_list_str += std::to_string(missing_ranks[i]) + (i < missing_ranks.size() - 1 ? ", " : "");
            }
            fprintf(stderr, "TAU: Perfetto: Missing sentinel files from the following ranks: %s\n", missing_list_str.c_str());
            fprintf(stderr, "TAU: Perfetto: Aborting merge.\n");
            fflush(stderr);
            return false;
        }

        usleep(check_interval_ms * 1000);
    }
}

/* ------------------------------------------------------------------------- *
 * Close
 * ------------------------------------------------------------------------- */
void TauTracePerfettoClose(int tid){
    TauInternalFunctionGuard guard;
    if (!g_perfetto.initialized || g_perfetto.finished) return;

    PerfettoThreadData* td = get_thread_data(tid);

    int64_t current_os_tid = get_current_os_tid_cached();
    if (td && td->os_tid != 0 && current_os_tid == td->os_tid && !td->thread_closed) {
        uint64_t ts_ns = advance_monotonic_ts_ns(td, us_to_ns(TauTraceGetTimeStamp(tid)));
        TRACE_EVENT_INSTANT("tau_meta", "ThreadExit", ts_ns,
                            "tau_tid", tid,
                            "os_tid", td->os_tid);
        td->thread_closed = true;
        TauTracePerfettoFlushBuffer(tid);
    }

    if (tid == 0) {
        // Emit aggregated metadata once on main thread
        emit_aggregated_metadata_on_main_thread();

        {
            std::lock_guard<std::mutex> lk(g_perfetto.global_state_mutex);
            // Publish finished and stop/flush the session BEFORE tearing down
            // per-thread temp_buffers so late worker threads cannot race with
            // buffer deletion.
            perfetto_finalize_locked();
            for (auto* td_iter : g_perfetto.thread_data) {
                if (td_iter) {
                    std::lock_guard<std::mutex> tlk(td_iter->temp_buf_mutex);
                    delete td_iter->temp_buffers;
                    td_iter->temp_buffers = nullptr;
                }
            }
        }

        // Rank-0: print user-facing info about per-rank files
        if (is_rank0()) {
			 if (TauEnv_get_perfetto_merge()) { 
				const char* outdir = TauEnv_get_tracedir();
				if (!outdir || !*outdir) outdir = ".";
				int nodes=tau_totalnodes(0,0);
				/* Fallback: if tau_totalnodes was never set (e.g. MPI_Init
				 * guard skipped the block because MPI was already initialized),
				 * scan the trace directory for per-rank files. */
				if (nodes <= 1) {
					int scanned = TauPerfettoCountRankFiles(outdir);
					if (scanned > nodes) {
						TAU_VERBOSE("TAU: Perfetto: tau_totalnodes=%d but found %d rank files; using scanned count.\n",
									nodes, scanned);
						nodes = scanned;
					}
				}
				TauPerfettoWaitForSentinels(outdir, nodes);
                TauPerfettoMergeAllRanks(outdir, nodes);
            } else {
            const char* outdir = TauEnv_get_tracedir();
            if (!outdir || !*outdir) outdir = ".";
            printf("TAU: Perfetto trace files written to %s\n", outdir);
            printf("TAU: To merge per-rank traces:\n");
            printf("TAU:   cat tau.rank_*.perfetto > tau.perfetto\n");
            printf("TAU: To compress the trace:\n");
            printf("TAU:   gzip -c tau.perfetto > tau.perfetto.gz\n");
            fflush(stdout);
			}
        }
    }
}

/* ------------------------------------------------------------------------- *
 * Stubs if TAU_PERFETTO disabled
 * ------------------------------------------------------------------------- */

#else /* !TAU_PERFETTO */
int  TauTracePerfettoInit(int){return 0;}
int  TauTracePerfettoInitTS(int,x_uint64){return 0;}
void TauTracePerfettoUnInitialize(int){}
void TauTracePerfettoReinitialize(int,int,int){}
void TauTracePerfettoEvent(long int,x_int64,int,x_uint64,int,int){}
void TauTracePerfettoEventWithNodeId(long int,x_int64,int,x_uint64,int,int,int){}
void TauTracePerfettoMsg(int,int,int,int,x_uint64,int,int){}
void TauTracePerfettoBarrierAllStart(int){}
void TauTracePerfettoBarrierAllEnd(int){}
void TauTracePerfettoRMACollectiveBegin(int,int,int,int,int,int,int,int){}
void TauTracePerfettoRMACollectiveEnd(int,int,int,int,int,int,int,int){}
void TauTracePerfettoFlushBuffer(int){}
void TauTracePerfettoShutdownComms(int){}
void TauTracePerfettoClose(int){}
void TauTracePerfettoMetadata(const char*, const char*, int){}
#endif /* TAU_PERFETTO */
