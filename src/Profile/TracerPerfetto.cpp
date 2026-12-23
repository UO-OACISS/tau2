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
#include <queue>
#include <string>
#include <atomic>
#include <algorithm>
#include <functional>
#include <dirent.h>
#include <time.h>
#include <sys/resource.h>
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
    int mpi_world_size = 0; // Captured in ShutdownComms before PMPI_Finalize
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
        // Clear any stale completion sentinel from a prior run before truncating
        // this rank's trace file.
        char stale_done[1088];
        snprintf(stale_done, sizeof(stale_done), "%s.done", path_buf);
        unlink(stale_done);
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

    struct stat st;
    off_t file_bytes = 0;
    if (!g_perfetto.per_rank_path.empty() &&
        stat(g_perfetto.per_rank_path.c_str(), &st) == 0) {
        file_bytes = st.st_size;
    }

    // Publish completion marker atomically (write size -> fsync -> rename)
    // only when rank-0 merging is enabled. Including the final byte count lets
    // rank 0 verify close-to-open metadata visibility on shared filesystems.
    if (TauEnv_get_perfetto_merge() && !g_perfetto.per_rank_path.empty()) {
        char tmp_done[1152];
        char done_path[1088];
        snprintf(tmp_done, sizeof(tmp_done), "%s.done.tmp.%ld",
                 g_perfetto.per_rank_path.c_str(), (long)getpid());
        snprintf(done_path, sizeof(done_path), "%s.done",
                 g_perfetto.per_rank_path.c_str());
        int fd = open(tmp_done, O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (fd >= 0) {
            char size_buf[64];
            int slen = snprintf(size_buf, sizeof(size_buf), "%lld\n", (long long)file_bytes);
            if (slen > 0) {
                size_t written = 0;
                while (written < (size_t)slen) {
                    ssize_t n = write(fd, size_buf + written, (size_t)slen - written);
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    if (n == 0) break;
                    written += (size_t)n;
                }
            }
            fsync(fd);
            close(fd);
            if (rename(tmp_done, done_path) != 0) {
                unlink(tmp_done);
            }
        }
    }

    // Check for possible data loss: sum per-thread counters and warn if
    // the output file is unexpectedly small relative to emitted events.
    uint64_t total_events = 0;
    for (const auto* td_iter : g_perfetto.thread_data) {
        if (td_iter) {
            total_events += td_iter->events_emitted.load(std::memory_order_relaxed);
        }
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
    // Flush bulk trace data to disk before PMPI_Finalize so post-MPI close only
    // writes final timer stops (MPI_Finalize, main, .TAU application) and
    // TAU Metadata.
    TauTracePerfettoFlushBuffer(tid);

#ifdef TAU_MPI
    {
        int mpi_init = 0, mpi_fin = 0;
        PMPI_Initialized(&mpi_init);
        PMPI_Finalized(&mpi_fin);
        if (mpi_init && !mpi_fin) {
            int comm_size = 1;
            if (PMPI_Comm_size(MPI_COMM_WORLD, &comm_size) == MPI_SUCCESS && comm_size > 0) {
                g_perfetto.mpi_world_size = comm_size;
            }
            // Remove any stale .done sentinel for this rank before entering the
            // pre-finalize barrier so rank 0 cannot observe an old sentinel from
            // a prior run while waiting post-PMPI_Finalize.
            const char* tracedir = TauEnv_get_tracedir() ? TauEnv_get_tracedir() : ".";
            char stale_done[1088];
            snprintf(stale_done, sizeof(stale_done), "%s/tau.rank_%d.perfetto.done",
                     tracedir, my_rank);
            unlink(stale_done);

            if (comm_size > 1 && TauEnv_get_set_node() == -1) {
                PMPI_Barrier(MPI_COMM_WORLD);
            }
        }
    }
#endif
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

/* ---- Protobuf wire helpers for streaming merge ---- */

// Encode a uint64 as a protobuf varint into buf. Returns bytes written (1..10).
static inline int encode_varint(uint64_t value, uint8_t* buf) {
    int n = 0;
    while (value > 0x7F) {
        buf[n++] = (uint8_t)((value & 0x7F) | 0x80);
        value >>= 7;
    }
    buf[n++] = (uint8_t)value;
    return n;
}

static inline void append_varint(std::vector<uint8_t>& out, uint64_t value) {
    uint8_t buf[10];
    int n = encode_varint(value, buf);
    out.insert(out.end(), buf, buf + n);
}

static inline void append_varint_field(std::vector<uint8_t>& out,
                                       uint32_t field_number, uint64_t value) {
    append_varint(out, ((uint64_t)field_number << 3) | 0ULL);
    append_varint(out, value);
}

static inline void append_bytes_field(std::vector<uint8_t>& out,
                                      uint32_t field_number,
                                      const uint8_t* data, size_t len) {
    append_varint(out, ((uint64_t)field_number << 3) | 2ULL);
    append_varint(out, (uint64_t)len);
    if (len > 0) {
        out.insert(out.end(), data, data + len);
    }
}

// Decode a protobuf varint from data at *pos. Returns false if truncated or
// malformed (>64-bit / >10 bytes).
static inline bool decode_varint_checked(const uint8_t* data, size_t len,
                                         size_t* pos, uint64_t* out) {
    uint64_t result = 0;
    int shift = 0;
    while (*pos < len) {
        uint8_t b = data[*pos];
        (*pos)++;
        if (shift >= 64 || (shift == 63 && (b & 0x7F) > 1)) {
            return false;
        }
        result |= (uint64_t)(b & 0x7F) << shift;
        if (!(b & 0x80)) {
            *out = result;
            return true;
        }
        shift += 7;
    }
    return false;
}

// Skip a protobuf field value using overflow-safe bounds checks.
static bool skip_field(const uint8_t* data, size_t len, size_t* pos, int wire_type) {
    if (*pos > len) return false;
    switch (wire_type) {
        case 0: { // varint
            uint64_t dummy = 0;
            return decode_varint_checked(data, len, pos, &dummy);
        }
        case 1: // 64-bit
            if (len - *pos < 8) return false;
            *pos += 8;
            return true;
        case 2: { // length-delimited
            uint64_t slen = 0;
            if (!decode_varint_checked(data, len, pos, &slen)) return false;
            if (slen > (uint64_t)(len - *pos)) return false;
            *pos += (size_t)slen;
            return true;
        }
        case 5: // 32-bit
            if (len - *pos < 4) return false;
            *pos += 4;
            return true;
        default:
            return false;
    }
}

// Per-rank 64-bit non-zero UUID salt. Perfetto's ComputeProcessUuid() hashes
// (process_start_time, pid), which can collide across identical HPC nodes;
// XORing a rank-unique salt into non-zero track UUIDs guarantees isolation.
static inline uint64_t rank_uuid_salt(int rank_index) {
    uint64_t x = (uint64_t)(rank_index + 1) * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    return x != 0 ? x : 1ULL;
}

static inline uint64_t salt_uuid(uint64_t uuid, uint64_t salt) {
    if (uuid == 0) return 0; // Root track (uuid=0) stays global root
    uint64_t out = uuid ^ salt;
    return out != 0 ? out : salt;
}

static inline uint64_t map_rank_seq_id(
        uint64_t old_seq,
        std::unordered_map<uint64_t, uint64_t>& seq_map,
        uint64_t& next_global_seq) {
    auto it = seq_map.find(old_seq);
    if (it != seq_map.end()) return it->second;
    uint64_t assigned = next_global_seq++;
    seq_map.emplace(old_seq, assigned);
    return assigned;
}

static bool extract_pid_from_submessage(const uint8_t* data, size_t len, uint64_t* out_pid) {
    size_t pos = 0;
    while (pos < len) {
        uint64_t tag = 0;
        if (!decode_varint_checked(data, len, &pos, &tag)) return false;
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);
        if (fn == 1 && wt == 0) {
            return decode_varint_checked(data, len, &pos, out_pid);
        }
        if (!skip_field(data, len, &pos, wt)) return false;
    }
    return false;
}

static void extract_thread_desc_fields(const uint8_t* data, size_t len,
                                       uint64_t* out_pid, bool* has_pid,
                                       uint64_t* out_tid, bool* has_tid,
                                       std::string* out_name) {
    *has_pid = false;
    *has_tid = false;
    out_name->clear();
    size_t pos = 0;
    while (pos < len) {
        uint64_t tag = 0;
        if (!decode_varint_checked(data, len, &pos, &tag)) break;
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);
        if (fn == 1 && wt == 0) {
            if (!decode_varint_checked(data, len, &pos, out_pid)) break;
            *has_pid = true;
        } else if (fn == 2 && wt == 0) {
            if (!decode_varint_checked(data, len, &pos, out_tid)) break;
            *has_tid = true;
        } else if (fn == 5 && wt == 2) {
            uint64_t slen = 0;
            if (!decode_varint_checked(data, len, &pos, &slen)) break;
            if (slen > (uint64_t)(len - pos)) break;
            out_name->assign((const char*)(data + pos), (size_t)slen);
            pos += (size_t)slen;
        } else {
            if (!skip_field(data, len, &pos, wt)) break;
        }
    }
}

static bool is_gpu_thread_name(const std::string& name) {
    return (name.compare(0, 5, "CUDA ") == 0 ||
            name.compare(0, 3, "GPU") == 0 ||
            name.compare(0, 5, "NCCL ") == 0);
}

// Higher priority wins when deduplicating multiple ThreadDescriptors for the
// same UUID: explicit TAU rank/GPU names override SDK-default /proc/self/comm.
static int thread_name_priority(const std::string& name) {
    if (name.empty()) return 0;
    if (name.compare(0, 5, "Rank ") == 0 || is_gpu_thread_name(name)) return 2;
    return 1;
}

// Parse T from "Rank N, CPU Thread T"; returns -1 if not a TAU CPU thread label.
static int parse_tau_cpu_thread_index(const std::string& name) {
    const char* marker = ", CPU Thread ";
    size_t p = name.find(marker);
    if (p == std::string::npos) return -1;
    p += strlen(marker);
    if (p >= name.size() || name[p] < '0' || name[p] > '9') return -1;
    char* endp = nullptr;
    long val = strtol(name.c_str() + p, &endp, 10);
    if (endp == name.c_str() + p || val < 0 || val > 1000000) return -1;
    return (int)val;
}

/* Rewrite ProcessDescriptor (field 3) or ThreadDescriptor (field 4) submessage:
 *  - Sets pid (field 1) to new_pid (preserving the real OS PID when unique and
 *    > 2, or using a synthetic PID >= 20000000 on cross-node PID collisions or
 *    reserved Linux PIDs 0=swapper, 1=init, 2=kthreadd/"Kernel threads").
 *  - Optionally rewrites ThreadDescriptor.tid (field 2) so each rank's main
 *    thread has tid == new_pid (preventing phantom unnamed main threads).
 *  - Replaces/injects process_name (field 6) or thread_name (field 5). */
static void rewrite_pid_in_submessage(
        const uint8_t* data, size_t len,
        uint64_t new_pid,
        bool rewrite_tid, uint64_t new_tid,
        const char* new_process_name,
        const char* new_thread_name,
        std::vector<uint8_t>& out) {
    out.clear();
    out.reserve(len + 48);
    bool wrote_pid = false;
    bool wrote_tid = false;
    bool wrote_process_name = false;
    bool wrote_thread_name = false;

    size_t pos = 0;
    while (pos < len) {
        size_t field_start = pos;
        uint64_t tag = 0;
        if (!decode_varint_checked(data, len, &pos, &tag)) break;
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);

        if (fn == 1 && wt == 0) {
            uint64_t old_pid = 0;
            if (!decode_varint_checked(data, len, &pos, &old_pid)) break;
            append_varint_field(out, 1, new_pid);
            wrote_pid = true;
        } else if (fn == 2 && wt == 0 && rewrite_tid) {
            uint64_t old_tid = 0;
            if (!decode_varint_checked(data, len, &pos, &old_tid)) break;
            append_varint_field(out, 2, new_tid);
            wrote_tid = true;
        } else if (fn == 6 && new_process_name) {
            size_t field_end = pos;
            if (!skip_field(data, len, &field_end, wt)) break;
            pos = field_end;
            append_bytes_field(out, 6, (const uint8_t*)new_process_name,
                               strlen(new_process_name));
            wrote_process_name = true;
        } else if (fn == 5 && wt == 2 && new_thread_name) {
            size_t field_end = pos;
            if (!skip_field(data, len, &field_end, wt)) break;
            pos = field_end;
            append_bytes_field(out, 5, (const uint8_t*)new_thread_name,
                               strlen(new_thread_name));
            wrote_thread_name = true;
        } else {
            size_t field_end = pos;
            if (!skip_field(data, len, &field_end, wt)) break;
            out.insert(out.end(), data + field_start, data + field_end);
            pos = field_end;
        }
    }

    if (!wrote_pid) {
        append_varint_field(out, 1, new_pid);
    }
    if (rewrite_tid && !wrote_tid) {
        append_varint_field(out, 2, new_tid);
    }
    if (new_process_name && !wrote_process_name) {
        append_bytes_field(out, 6, (const uint8_t*)new_process_name,
                           strlen(new_process_name));
    }
    if (new_thread_name && !wrote_thread_name) {
        append_bytes_field(out, 5, (const uint8_t*)new_thread_name,
                           strlen(new_thread_name));
    }
}

/* Rewrite a TrackDescriptor submessage (field 60 of TracePacket):
 *  - Salts non-zero uuid (field 1) and parent_uuid (field 5) with uuid_salt.
 *  - Rewrites ProcessDescriptor / ThreadDescriptor PIDs, main-thread TID,
 *    and names.
 *  - Sets sibling_order_rank (field 12) when set_sibling_rank is true. */
static void rewrite_track_descriptor(
        const uint8_t* data, size_t len,
        uint64_t uuid_salt,
        uint64_t new_pid,
        bool is_process_desc,
        const char* process_name,
        bool is_thread_desc,
        bool rewrite_tid, uint64_t new_tid,
        const char* thread_name,
        bool set_sibling_rank, int32_t sibling_rank,
        std::vector<uint8_t>& out,
        std::vector<uint8_t>& sub_scratch) {
    out.clear();
    out.reserve(len + 80);

    size_t pos = 0;
    while (pos < len) {
        size_t field_start = pos;
        uint64_t tag = 0;
        if (!decode_varint_checked(data, len, &pos, &tag)) break;
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);

        if (fn == 1 && wt == 0) {
            uint64_t uuid = 0;
            if (!decode_varint_checked(data, len, &pos, &uuid)) break;
            append_varint_field(out, 1, salt_uuid(uuid, uuid_salt));
        } else if (fn == 5 && wt == 0) {
            uint64_t puuid = 0;
            if (!decode_varint_checked(data, len, &pos, &puuid)) break;
            append_varint_field(out, 5, salt_uuid(puuid, uuid_salt));
        } else if (fn == 2 && wt == 2 && is_process_desc && process_name) {
            // Replaced with canonical "Rank N" at end.
            if (!skip_field(data, len, &pos, wt)) break;
        } else if (fn == 12 && set_sibling_rank) {
            // Replaced with canonical sibling_order_rank at end.
            if (!skip_field(data, len, &pos, wt)) break;
        } else if (fn == 3 && wt == 2 && is_process_desc) {
            uint64_t sub_len = 0;
            if (!decode_varint_checked(data, len, &pos, &sub_len)) break;
            if (sub_len > (uint64_t)(len - pos)) break;
            rewrite_pid_in_submessage(data + pos, (size_t)sub_len,
                                      new_pid, /*rewrite_tid=*/false, 0,
                                      process_name, /*new_thread_name=*/nullptr,
                                      sub_scratch);
            append_bytes_field(out, 3, sub_scratch.data(), sub_scratch.size());
            pos += (size_t)sub_len;
        } else if (fn == 4 && wt == 2 && is_thread_desc) {
            uint64_t sub_len = 0;
            if (!decode_varint_checked(data, len, &pos, &sub_len)) break;
            if (sub_len > (uint64_t)(len - pos)) break;
            rewrite_pid_in_submessage(data + pos, (size_t)sub_len,
                                      new_pid, rewrite_tid, new_tid,
                                      /*new_process_name=*/nullptr, thread_name,
                                      sub_scratch);
            append_bytes_field(out, 4, sub_scratch.data(), sub_scratch.size());
            pos += (size_t)sub_len;
        } else {
            size_t field_end = pos;
            if (!skip_field(data, len, &field_end, wt)) break;
            out.insert(out.end(), data + field_start, data + field_end);
            pos = field_end;
        }
    }

    if (is_process_desc && process_name) {
        append_bytes_field(out, 2, (const uint8_t*)process_name, strlen(process_name));
    }
    if (set_sibling_rank) {
        append_varint_field(out, 12, (uint64_t)(int64_t)sibling_rank);
    }
}

// Rewrite TrackEvent.track_uuid (field 11) if present; returns false when
// TrackEvent omits track_uuid (the kDefaultTrack fast path), allowing callers
// to copy the TrackEvent bytes verbatim.
static bool rewrite_track_event_uuids(
        const uint8_t* data, size_t len, uint64_t uuid_salt,
        std::vector<uint8_t>& out) {
    bool has_track_uuid = false;
    size_t pos = 0;
    while (pos < len) {
        uint64_t tag = 0;
        if (!decode_varint_checked(data, len, &pos, &tag)) return false;
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);
        if (fn == 11 && wt == 0) {
            has_track_uuid = true;
            break;
        }
        if (!skip_field(data, len, &pos, wt)) return false;
    }
    if (!has_track_uuid) return false;

    out.clear();
    out.reserve(len + 12);
    pos = 0;
    while (pos < len) {
        size_t field_start = pos;
        uint64_t tag = 0;
        if (!decode_varint_checked(data, len, &pos, &tag)) break;
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);
        if (fn == 11 && wt == 0) {
            uint64_t tuuid = 0;
            if (!decode_varint_checked(data, len, &pos, &tuuid)) break;
            append_varint_field(out, 11, salt_uuid(tuuid, uuid_salt));
        } else {
            size_t field_end = pos;
            if (!skip_field(data, len, &field_end, wt)) break;
            out.insert(out.end(), data + field_start, data + field_end);
            pos = field_end;
        }
    }
    return true;
}

// Rewrite TracePacketDefaults.track_event_defaults.track_uuid (59 -> 11 -> 11).
static void rewrite_packet_defaults_uuids(
        const uint8_t* data, size_t len, uint64_t uuid_salt,
        std::vector<uint8_t>& out, std::vector<uint8_t>& te_def_scratch) {
    out.clear();
    out.reserve(len + 16);
    size_t pos = 0;
    while (pos < len) {
        size_t field_start = pos;
        uint64_t tag = 0;
        if (!decode_varint_checked(data, len, &pos, &tag)) break;
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);
        if (fn == 11 && wt == 2) {
            uint64_t sub_len = 0;
            if (!decode_varint_checked(data, len, &pos, &sub_len)) break;
            if (sub_len > (uint64_t)(len - pos)) break;
            const uint8_t* sd = data + pos;
            size_t sl = (size_t)sub_len;
            te_def_scratch.clear();
            te_def_scratch.reserve(sl + 12);
            size_t sp = 0;
            while (sp < sl) {
                size_t sstart = sp;
                uint64_t stag = 0;
                if (!decode_varint_checked(sd, sl, &sp, &stag)) break;
                uint32_t sfn = (uint32_t)(stag >> 3);
                int swt = (int)(stag & 0x07);
                if (sfn == 11 && swt == 0) {
                    uint64_t tuuid = 0;
                    if (!decode_varint_checked(sd, sl, &sp, &tuuid)) break;
                    append_varint_field(te_def_scratch, 11, salt_uuid(tuuid, uuid_salt));
                } else {
                    size_t send = sp;
                    if (!skip_field(sd, sl, &send, swt)) break;
                    te_def_scratch.insert(te_def_scratch.end(), sd + sstart, sd + send);
                    sp = send;
                }
            }
            append_bytes_field(out, 11, te_def_scratch.data(), te_def_scratch.size());
            pos += sl;
        } else {
            size_t field_end = pos;
            if (!skip_field(data, len, &field_end, wt)) break;
            out.insert(out.end(), data + field_start, data + field_end);
            pos = field_end;
        }
    }
}

/* Buffered streaming writer supporting both gzip (.gz) and raw file output
 * with EINTR retry and constant 1 MB buffer footprint. */
class MergedOutputWriter {
public:
    static constexpr size_t kBufSize = 1024 * 1024;

    MergedOutputWriter() { buf_.reserve(kBufSize); }
    ~MergedOutputWriter() { abort_close(); }

    bool open_file(const std::string& path, bool do_gzip) {
        do_gzip_ = do_gzip;
        if (do_gzip_) {
            gz_ = gzopen(path.c_str(), "wb6");
            if (!gz_) {
                fprintf(stderr, "TAU: Perfetto: failed to open %s for gzip output\n", path.c_str());
                return false;
            }
        } else {
            fd_ = open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
            if (fd_ < 0) {
                fprintf(stderr, "TAU: Perfetto: failed to open %s for output\n", path.c_str());
                return false;
            }
        }
        return true;
    }

    bool write_bytes(const uint8_t* data, size_t len) {
        if (len == 0) return true;
        if (buf_.size() + len <= kBufSize) {
            buf_.insert(buf_.end(), data, data + len);
            return true;
        }
        if (!flush_buf()) return false;
        if (len >= kBufSize) {
            return write_raw(data, len);
        }
        buf_.insert(buf_.end(), data, data + len);
        return true;
    }

    bool write_wrapped_packet(const std::vector<uint8_t>& payload) {
        uint8_t hdr[11];
        hdr[0] = (1 << 3) | 2; // Trace.packet (field 1, wire type 2)
        int n = encode_varint((uint64_t)payload.size(), hdr + 1);
        if (!write_bytes(hdr, (size_t)(1 + n))) return false;
        return write_bytes(payload.data(), payload.size());
    }

    bool finish() {
        bool ok = flush_buf();
        if (do_gzip_) {
            if (gz_) {
                if (gzclose(gz_) != Z_OK) ok = false;
                gz_ = nullptr;
            }
        } else {
            if (fd_ >= 0) {
                if (ok && fsync(fd_) != 0 && errno != EINVAL) {
                    perror("TAU: Perfetto: fsync error");
                    ok = false;
                }
                if (close(fd_) != 0) ok = false;
                fd_ = -1;
            }
        }
        return ok;
    }

    void abort_close() {
        buf_.clear();
        if (gz_) { gzclose(gz_); gz_ = nullptr; }
        if (fd_ >= 0) { close(fd_); fd_ = -1; }
    }

private:
    bool write_raw(const uint8_t* data, size_t len) {
        size_t written = 0;
        while (written < len) {
            if (do_gzip_) {
                unsigned chunk = (unsigned)std::min(len - written, (size_t)(1 << 20));
                int n = gzwrite(gz_, data + written, chunk);
                if (n <= 0) {
                    int errnum = 0;
                    const char* zerr_msg = gzerror(gz_, &errnum);
                    fprintf(stderr, "TAU: Perfetto: gzwrite error: %s\n", zerr_msg);
                    return false;
                }
                written += (size_t)n;
            } else {
                ssize_t n = write(fd_, data + written, len - written);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    perror("TAU: Perfetto: write error");
                    return false;
                }
                if (n == 0) {
                    fprintf(stderr, "TAU: Perfetto: short write (0 bytes)\n");
                    return false;
                }
                written += (size_t)n;
            }
        }
        return true;
    }

    bool flush_buf() {
        if (buf_.empty()) return true;
        bool ok = write_raw(buf_.data(), buf_.size());
        buf_.clear();
        return ok;
    }

    bool do_gzip_ = false;
    gzFile gz_ = nullptr;
    int fd_ = -1;
    std::vector<uint8_t> buf_;
};

/* Streaming chunked reader for per-rank Perfetto trace files.
 * Reads in configurable fixed-size chunks with EINTR retry and bounds-checked
 * protobuf framing so merge-time memory stays bounded regardless of trace size. */
class StreamingRankReader {
public:
    static constexpr size_t kDefaultChunkBytes = 2 * 1024 * 1024;

    explicit StreamingRankReader(size_t chunk_bytes = kDefaultChunkBytes)
        : chunk_bytes_(chunk_bytes > 4096 ? chunk_bytes : 4096),
          buf_(chunk_bytes_) {}
    ~StreamingRankReader() { close_file(); }

    StreamingRankReader(const StreamingRankReader&) = delete;
    StreamingRankReader& operator=(const StreamingRankReader&) = delete;
    StreamingRankReader(StreamingRankReader&& other) noexcept
        : chunk_bytes_(other.chunk_bytes_),
          fd_(other.fd_),
          file_size_(other.file_size_),
          bytes_read_from_fd_(other.bytes_read_from_fd_),
          pos_(other.pos_),
          avail_(other.avail_),
          buf_(std::move(other.buf_)),
          overflow_buf_(std::move(other.overflow_buf_)) {
        other.fd_ = -1;
        other.pos_ = 0;
        other.avail_ = 0;
        other.file_size_ = 0;
        other.bytes_read_from_fd_ = 0;
    }

    enum class Status { Ok, Eof, Corrupt };

    bool open_file(const char* path, uint64_t* out_size = nullptr) {
        close_file();
        fd_ = open(path, O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st;
        if (fstat(fd_, &st) != 0 || st.st_size <= 0) {
            close_file();
            return false;
        }
        file_size_ = (uint64_t)st.st_size;
        bytes_read_from_fd_ = 0;
        pos_ = 0;
        avail_ = 0;
        if (out_size) *out_size = file_size_;
        return true;
    }

    void close_file() {
        if (fd_ >= 0) {
            close(fd_);
            fd_ = -1;
        }
        pos_ = 0;
        avail_ = 0;
        file_size_ = 0;
        bytes_read_from_fd_ = 0;
    }

    // Read the next top-level field from Trace. For field 1 / wire type 2
    // (TracePacket), *out_payload points to the TracePacket payload bytes.
    Status next_field(uint32_t* out_field_num, int* out_wire_type,
                      const uint8_t** out_payload, size_t* out_payload_len) {
        if (!ensure_bytes(1)) return Status::Eof;

        // Tag + length varints take at most 20 bytes combined.
        ensure_bytes(20);
        size_t hdr_pos = pos_;
        uint64_t tag = 0;
        if (!decode_varint_checked(buf_.data(), avail_, &hdr_pos, &tag)) {
            return Status::Corrupt;
        }
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);
        if (fn == 0) return Status::Corrupt;

        if (wt == 2) {
            uint64_t plen = 0;
            if (!decode_varint_checked(buf_.data(), avail_, &hdr_pos, &plen)) {
                return Status::Corrupt;
            }
            pos_ = hdr_pos;
            uint64_t remaining_in_file =
                (uint64_t)(avail_ - pos_) + (file_size_ - bytes_read_from_fd_);
            if (plen > remaining_in_file) {
                return Status::Corrupt;
            }
            *out_field_num = fn;
            *out_wire_type = wt;
            *out_payload_len = (size_t)plen;
            if (plen <= chunk_bytes_) {
                if (!ensure_bytes((size_t)plen)) return Status::Corrupt;
                *out_payload = buf_.data() + pos_;
                pos_ += (size_t)plen;
                return Status::Ok;
            }
            // Oversized single packet (>chunk_bytes_): read into overflow_buf_.
            overflow_buf_.resize((size_t)plen);
            size_t copied = std::min((size_t)plen, avail_ - pos_);
            if (copied > 0) {
                memcpy(overflow_buf_.data(), buf_.data() + pos_, copied);
                pos_ += copied;
            }
            while (copied < (size_t)plen) {
                ssize_t n = read(fd_, overflow_buf_.data() + copied,
                                 (size_t)plen - copied);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return Status::Corrupt;
                }
                if (n == 0) return Status::Corrupt;
                copied += (size_t)n;
                bytes_read_from_fd_ += (uint64_t)n;
            }
            *out_payload = overflow_buf_.data();
            return Status::Ok;
        }

        // Non-length-delimited top-level field (rare): advance past it safely.
        size_t skip_pos = hdr_pos;
        if (!skip_field(buf_.data(), avail_, &skip_pos, wt)) {
            return Status::Corrupt;
        }
        *out_field_num = fn;
        *out_wire_type = wt;
        *out_payload = buf_.data() + pos_;
        *out_payload_len = skip_pos - pos_;
        pos_ = skip_pos;
        return Status::Ok;
    }

private:
    bool ensure_bytes(size_t needed) {
        if (avail_ - pos_ >= needed) return true;
        if (pos_ > 0) {
            size_t rem = avail_ - pos_;
            if (rem > 0) memmove(buf_.data(), buf_.data() + pos_, rem);
            avail_ = rem;
            pos_ = 0;
        }
        while (avail_ < needed && avail_ < buf_.size()) {
            ssize_t n = read(fd_, buf_.data() + avail_, buf_.size() - avail_);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            avail_ += (size_t)n;
            bytes_read_from_fd_ += (uint64_t)n;
        }
        return (avail_ - pos_) >= needed;
    }

    size_t chunk_bytes_ = kDefaultChunkBytes;
    int fd_ = -1;
    uint64_t file_size_ = 0;
    uint64_t bytes_read_from_fd_ = 0;
    size_t pos_ = 0;
    size_t avail_ = 0;
    std::vector<uint8_t> buf_;
    std::vector<uint8_t> overflow_buf_;
};

struct PacketScanResult {
    bool drop_packet = false;
    bool has_track_descriptor = false;
    bool has_system_info = false;
    bool has_track_event = false;
    bool has_interned_data = false;
    bool has_trace_packet_defaults = false;
    bool has_seq_id = false;
    uint64_t seq_id = 0;
    uint64_t timestamp = 0;
    // TrackDescriptor sub-slice inside the packet (valid when has_track_descriptor)
    size_t td_offset = 0;
    size_t td_len = 0;
    bool td_is_process = false;
    bool td_is_thread = false;
    uint64_t td_uuid = 0;
    uint64_t td_orig_pid = 0;
    bool td_has_orig_pid = false;
    uint64_t td_orig_tid = 0;
    bool td_has_orig_tid = false;
    std::string td_thread_name;
};

static bool scan_trace_packet(const uint8_t* data, size_t len, PacketScanResult& out) {
    out = PacketScanResult{};
    size_t pos = 0;
    while (pos < len) {
        uint64_t tag = 0;
        if (!decode_varint_checked(data, len, &pos, &tag)) return false;
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);

        if ((fn == 6 || fn == 33 || fn == 35 || fn == 36 || fn == 69) && wt == 2) {
            // Drop per-rank clock_snapshot (6), trace_config (33),
            // trace_stats (35), synchronization_marker (36), and service_event
            // (69) packets. Retaining per-rank flush service_events or
            // TraceConfig flush periods causes TraceSorter to apply per-rank
            // flush watermarks prematurely across merged ranks.
            out.drop_packet = true;
            if (!skip_field(data, len, &pos, wt)) return false;
        } else if (fn == 8 && wt == 0) {
            if (!decode_varint_checked(data, len, &pos, &out.timestamp)) return false;
        } else if (fn == 10 && wt == 0) {
            if (!decode_varint_checked(data, len, &pos, &out.seq_id)) return false;
            out.has_seq_id = true;
        } else if (fn == 11 && wt == 2) {
            out.has_track_event = true;
            if (!skip_field(data, len, &pos, wt)) return false;
        } else if (fn == 12 && wt == 2) {
            out.has_interned_data = true;
            if (!skip_field(data, len, &pos, wt)) return false;
        } else if (fn == 59 && wt == 2) {
            out.has_trace_packet_defaults = true;
            if (!skip_field(data, len, &pos, wt)) return false;
        } else if (fn == 45 && wt == 2) {
            out.has_system_info = true;
            if (!skip_field(data, len, &pos, wt)) return false;
        } else if (fn == 60 && wt == 2) {
            uint64_t td_len = 0;
            if (!decode_varint_checked(data, len, &pos, &td_len)) return false;
            if (td_len > (uint64_t)(len - pos)) return false;
            out.has_track_descriptor = true;
            out.td_offset = pos;
            out.td_len = (size_t)td_len;

            // Inspect TrackDescriptor fields (uuid, process, thread)
            const uint8_t* td = data + pos;
            size_t tdl = (size_t)td_len;
            size_t tp = 0;
            while (tp < tdl) {
                uint64_t ttag = 0;
                if (!decode_varint_checked(td, tdl, &tp, &ttag)) break;
                uint32_t tfn = (uint32_t)(ttag >> 3);
                int twt = (int)(ttag & 0x07);
                if (tfn == 1 && twt == 0) {
                    if (!decode_varint_checked(td, tdl, &tp, &out.td_uuid)) break;
                } else if (tfn == 3 && twt == 2) {
                    uint64_t slen = 0;
                    if (!decode_varint_checked(td, tdl, &tp, &slen)) break;
                    if (slen > (uint64_t)(tdl - tp)) break;
                    out.td_is_process = true;
                    out.td_has_orig_pid = extract_pid_from_submessage(
                        td + tp, (size_t)slen, &out.td_orig_pid);
                    tp += (size_t)slen;
                } else if (tfn == 4 && twt == 2) {
                    uint64_t slen = 0;
                    if (!decode_varint_checked(td, tdl, &tp, &slen)) break;
                    if (slen > (uint64_t)(tdl - tp)) break;
                    out.td_is_thread = true;
                    extract_thread_desc_fields(
                        td + tp, (size_t)slen,
                        &out.td_orig_pid, &out.td_has_orig_pid,
                        &out.td_orig_tid, &out.td_has_orig_tid,
                        &out.td_thread_name);
                    tp += (size_t)slen;
                } else {
                    if (!skip_field(td, tdl, &tp, twt)) break;
                }
            }
            pos += (size_t)td_len;
        } else {
            if (!skip_field(data, len, &pos, wt)) return false;
        }
    }
    return true;
}

static inline bool is_descriptor_packet(const PacketScanResult& s) {
    if (s.has_track_event || s.has_interned_data || s.has_trace_packet_defaults) {
        return false;
    }
    return s.has_track_descriptor || s.has_system_info || (s.timestamp == 0);
}

// Rebuild a descriptor TracePacket (stripping sequence_flags, setting synthetic
// descriptor timestamp, mapping seq_id, and rewriting TrackDescriptor if present).
static void build_descriptor_packet(
        const uint8_t* pkt_data, size_t pkt_len,
        int rank_index, uint64_t uuid_salt, uint64_t new_pid,
        bool is_process_desc, const char* process_name,
        bool is_thread_desc, bool rewrite_tid, uint64_t new_tid,
        const char* thread_name,
        bool set_sibling_rank, int32_t sibling_rank,
        std::unordered_map<uint64_t, uint64_t>& seq_map,
        uint64_t& next_global_seq,
        std::vector<uint8_t>& out_payload,
        std::vector<uint8_t>& td_scratch,
        std::vector<uint8_t>& sub_scratch) {
    out_payload.clear();
    out_payload.reserve(pkt_len + 64);
    uint64_t desc_ts = (uint64_t)(rank_index + 2);
    bool seq_written = false;
    bool ts_written = false;

    size_t pos = 0;
    while (pos < pkt_len) {
        size_t field_start = pos;
        uint64_t tag = 0;
        if (!decode_varint_checked(pkt_data, pkt_len, &pos, &tag)) break;
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);

        if (fn == 8 && wt == 0) {
            uint64_t dummy = 0;
            if (!decode_varint_checked(pkt_data, pkt_len, &pos, &dummy)) break;
            append_varint_field(out_payload, 8, desc_ts);
            ts_written = true;
        } else if (fn == 10 && wt == 0) {
            uint64_t old_seq = 0;
            if (!decode_varint_checked(pkt_data, pkt_len, &pos, &old_seq)) break;
            append_varint_field(out_payload, 10,
                                map_rank_seq_id(old_seq, seq_map, next_global_seq));
            seq_written = true;
        } else if (fn == 13) {
            // Strip sequence_flags from descriptors placed ahead of events so
            // incremental state is cleared only at the sequence's real events.
            if (!skip_field(pkt_data, pkt_len, &pos, wt)) break;
        } else if (fn == 60 && wt == 2) {
            uint64_t td_len = 0;
            if (!decode_varint_checked(pkt_data, pkt_len, &pos, &td_len)) break;
            if (td_len > (uint64_t)(pkt_len - pos)) break;
            rewrite_track_descriptor(
                pkt_data + pos, (size_t)td_len,
                uuid_salt, new_pid,
                is_process_desc, process_name,
                is_thread_desc, rewrite_tid, new_tid, thread_name,
                set_sibling_rank, sibling_rank,
                td_scratch, sub_scratch);
            append_bytes_field(out_payload, 60, td_scratch.data(), td_scratch.size());
            pos += (size_t)td_len;
        } else {
            size_t field_end = pos;
            if (!skip_field(pkt_data, pkt_len, &field_end, wt)) break;
            out_payload.insert(out_payload.end(),
                               pkt_data + field_start, pkt_data + field_end);
            pos = field_end;
        }
    }

    if (!seq_written) {
        append_varint_field(out_payload, 10,
                            map_rank_seq_id(0, seq_map, next_global_seq));
    }
    if (!ts_written) {
        append_varint_field(out_payload, 8, desc_ts);
    }
}

// Rebuild a non-descriptor event/state TracePacket in-place into reusable
// buffers, mapping seq_id densely and salting track_uuid references.
static void build_event_packet(
        const uint8_t* pkt_data, size_t pkt_len,
        uint64_t uuid_salt,
        std::unordered_map<uint64_t, uint64_t>& seq_map,
        uint64_t& next_global_seq,
        std::vector<uint8_t>& out_payload,
        std::vector<uint8_t>& sub_scratch,
        std::vector<uint8_t>& sub_scratch2) {
    out_payload.clear();
    out_payload.reserve(pkt_len + 24);
    bool seq_written = false;

    size_t pos = 0;
    while (pos < pkt_len) {
        size_t field_start = pos;
        uint64_t tag = 0;
        if (!decode_varint_checked(pkt_data, pkt_len, &pos, &tag)) break;
        uint32_t fn = (uint32_t)(tag >> 3);
        int wt = (int)(tag & 0x07);

        if (fn == 10 && wt == 0) {
            uint64_t old_seq = 0;
            if (!decode_varint_checked(pkt_data, pkt_len, &pos, &old_seq)) break;
            append_varint_field(out_payload, 10,
                                map_rank_seq_id(old_seq, seq_map, next_global_seq));
            seq_written = true;
        } else if (fn == 11 && wt == 2) {
            uint64_t te_len = 0;
            if (!decode_varint_checked(pkt_data, pkt_len, &pos, &te_len)) break;
            if (te_len > (uint64_t)(pkt_len - pos)) break;
            if (rewrite_track_event_uuids(pkt_data + pos, (size_t)te_len,
                                          uuid_salt, sub_scratch)) {
                append_bytes_field(out_payload, 11, sub_scratch.data(), sub_scratch.size());
            } else {
                out_payload.insert(out_payload.end(),
                                   pkt_data + field_start,
                                   pkt_data + pos + (size_t)te_len);
            }
            pos += (size_t)te_len;
        } else if (fn == 59 && wt == 2) {
            uint64_t def_len = 0;
            if (!decode_varint_checked(pkt_data, pkt_len, &pos, &def_len)) break;
            if (def_len > (uint64_t)(pkt_len - pos)) break;
            rewrite_packet_defaults_uuids(pkt_data + pos, (size_t)def_len,
                                          uuid_salt, sub_scratch, sub_scratch2);
            append_bytes_field(out_payload, 59, sub_scratch.data(), sub_scratch.size());
            pos += (size_t)def_len;
        } else {
            size_t field_end = pos;
            if (!skip_field(pkt_data, pkt_len, &field_end, wt)) break;
            out_payload.insert(out_payload.end(),
                               pkt_data + field_start, pkt_data + field_end);
            pos = field_end;
        }
    }

    if (!seq_written) {
        append_varint_field(out_payload, 10,
                            map_rank_seq_id(0, seq_map, next_global_seq));
    }
}

/* Two-pass streaming multi-rank Perfetto merge.
 *
 * Pass 1 emits the root TrackDescriptor (uuid=0) with explicit process and
 * thread ordering, then streams each rank file to collect, deduplicate, and
 * write its descriptors (process descriptor first, then threads ordered with
 * contiguous CPU Thread indices and sibling_order_rank, then counter/metadata
 * descriptors).
 *
 * Pass 2 runs a streaming k-way min-heap merge of non-descriptor event and
 * incremental-state packets ordered by (timestamp, rank) — falling back to
 * RLIMIT_NOFILE-bounded multi-level batches at high rank counts — while
 * mapping sequence IDs densely and salting track UUIDs.  Rank 0 keeps memory
 * bounded to O(num_ranks) rather than buffering the entire trace in RAM. */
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

    printf("TAU: Perfetto: Starting streaming trace merge for %d ranks into %s ...\n",
           num_ranks, out_path.c_str());
    fflush(stdout);

    struct timespec merge_ts_start;
    clock_gettime(CLOCK_MONOTONIC, &merge_ts_start);

    MergedOutputWriter writer;
    if (!writer.open_file(out_path, do_gzip)) {
        return;
    }

    // Emit root TrackDescriptor (uuid=0) enabling explicit process and thread
    // ordering via sibling_order_rank (TrackDescriptor fields 19 and 20).
    bool success = true;
    {
        std::vector<uint8_t> root_td;
        append_varint_field(root_td, 1, 0);   // uuid = 0 (root)
        append_varint_field(root_td, 19, 1);  // process_ordering = PROCESS_ORDERING_EXPLICIT
        append_varint_field(root_td, 20, 1);  // thread_ordering  = THREAD_ORDERING_EXPLICIT

        std::vector<uint8_t> root_pkt;
        append_varint_field(root_pkt, 8, 1);  // timestamp = 1
        append_varint_field(root_pkt, 10, 1); // trusted_packet_sequence_id = 1
        append_bytes_field(root_pkt, 60, root_td.data(), root_td.size());
        if (!writer.write_wrapped_packet(root_pkt)) {
            success = false;
        }
    }

    StreamingRankReader reader;
    std::vector<std::unordered_map<uint64_t, uint64_t>> rank_seq_maps((size_t)num_ranks);
    std::vector<int> valid_ranks;
    valid_ranks.reserve((size_t)num_ranks);
    uint64_t next_global_seq = 2;
    uint64_t total_descriptors_written = 1; // root TrackDescriptor
    uint64_t total_events_written = 0;
    int files_merged_count = 0;
    bool wrote_system_info = false;

    // Reserve Linux special PIDs (0=swapper, 1=init, 2=kthreadd) because
    // Perfetto UI groups pid=2 under "Kernel threads" above all user ranks.
    // Preserve each rank's genuine OS PID (and main-thread OS TID) when unique
    // and > 2; fall back to a synthetic int32-safe PID (starting at 20000000,
    // disjoint from Linux PIDs <= 4M and fake GPU TIDs starting at 10000000)
    // only on cross-node PID collisions or containerized PID <= 2.
    std::unordered_set<uint64_t> used_pids = {0, 1, 2};
    uint64_t next_synthetic_pid = 20000000ULL;

    std::vector<uint8_t> pkt_out;
    std::vector<uint8_t> scratch1;
    std::vector<uint8_t> scratch2;

    struct RawThreadDesc {
        uint64_t uuid = 0;
        uint64_t orig_pid = 0;
        bool has_orig_pid = false;
        uint64_t orig_tid = 0;
        bool has_orig_tid = false;
        std::string name;
        int name_priority = -1;
        size_t first_seen_order = 0;
        std::vector<uint8_t> packet_bytes;
    };

    // ---- Pass 1: Stream descriptors per rank, deduplicate, and write first ----
    for (int r = 0; r < num_ranks && success; ++r) {
        char rank_path[1024];
        snprintf(rank_path, sizeof(rank_path), "%s/tau.rank_%d.perfetto", dir, r);
        uint64_t file_size = 0;
        if (!reader.open_file(rank_path, &file_size)) {
            struct stat st;
            if (stat(rank_path, &st) != 0) {
                fprintf(stderr, "TAU: Perfetto: rank %d: %s (MISSING)\n", r, rank_path);
            } else {
                fprintf(stderr, "TAU: Perfetto: WARNING: Empty or unreadable trace for rank %d at %s. Skipping.\n",
                        r, rank_path);
            }
            continue;
        }
        TAU_VERBOSE("TAU: Perfetto: rank %d: %s (%" PRIu64 " bytes)\n", r, rank_path, file_size);
        valid_ranks.push_back(r);
        files_merged_count++;

        bool has_process_desc = false;
        uint64_t orig_process_pid = 0;
        std::vector<uint8_t> process_desc_pkt;

        std::unordered_map<uint64_t, RawThreadDesc> thread_descs;
        std::unordered_set<uint64_t> seen_other_uuids;
        std::vector<std::vector<uint8_t>> other_desc_pkts;
        std::vector<std::vector<uint8_t>> raw_toplevel_fields;
        size_t thread_order_seq = 0;

        uint32_t fn = 0;
        int wt = 0;
        const uint8_t* payload = nullptr;
        size_t plen = 0;
        PacketScanResult scan;

        while (true) {
            auto st = reader.next_field(&fn, &wt, &payload, &plen);
            if (st == StreamingRankReader::Status::Eof) break;
            if (st == StreamingRankReader::Status::Corrupt) {
                fprintf(stderr, "TAU: Perfetto: WARNING: Truncated/malformed record in rank %d trace; stopping pass 1.\n", r);
                break;
            }
            if (wt != 2 || fn != 1) {
                // Preserve non-TracePacket top-level fields verbatim in pass 1.
                if (wt == 2) {
                    std::vector<uint8_t> raw;
                    append_bytes_field(raw, fn, payload, plen);
                    raw_toplevel_fields.push_back(std::move(raw));
                } else {
                    raw_toplevel_fields.emplace_back(payload, payload + plen);
                }
                continue;
            }
            if (!scan_trace_packet(payload, plen, scan)) continue;
            if (scan.drop_packet || !is_descriptor_packet(scan)) continue;

            if (scan.has_track_descriptor && scan.td_is_process) {
                // Keep first (or PID-carrying) ProcessDescriptor for this rank.
                if (!has_process_desc || (orig_process_pid == 0 && scan.td_has_orig_pid)) {
                    has_process_desc = true;
                    if (scan.td_has_orig_pid) orig_process_pid = scan.td_orig_pid;
                    process_desc_pkt.assign(payload, payload + plen);
                }
            } else if (scan.has_track_descriptor && scan.td_is_thread && scan.td_uuid != 0) {
                int prio = thread_name_priority(scan.td_thread_name);
                auto it = thread_descs.find(scan.td_uuid);
                if (it == thread_descs.end()) {
                    RawThreadDesc entry;
                    entry.uuid = scan.td_uuid;
                    entry.orig_pid = scan.td_orig_pid;
                    entry.has_orig_pid = scan.td_has_orig_pid;
                    entry.orig_tid = scan.td_orig_tid;
                    entry.has_orig_tid = scan.td_has_orig_tid;
                    entry.name = std::move(scan.td_thread_name);
                    entry.name_priority = prio;
                    entry.first_seen_order = thread_order_seq++;
                    entry.packet_bytes.assign(payload, payload + plen);
                    thread_descs.emplace(scan.td_uuid, std::move(entry));
                } else if (prio > it->second.name_priority) {
                    // Upgrade SDK-default /proc/self/comm descriptor to TAU label.
                    it->second.orig_pid = scan.td_orig_pid;
                    it->second.has_orig_pid = scan.td_has_orig_pid;
                    it->second.orig_tid = scan.td_orig_tid;
                    it->second.has_orig_tid = scan.td_has_orig_tid;
                    it->second.name = std::move(scan.td_thread_name);
                    it->second.name_priority = prio;
                    it->second.packet_bytes.assign(payload, payload + plen);
                }
            } else {
                if (scan.has_system_info) {
                    if (wrote_system_info) continue;
                    wrote_system_info = true;
                }
                if (scan.has_track_descriptor && scan.td_uuid != 0) {
                    if (!seen_other_uuids.insert(scan.td_uuid).second) continue;
                }
                other_desc_pkts.emplace_back(payload, payload + plen);
            }
        }
        reader.close_file();

        uint64_t uuid_salt = rank_uuid_salt(r);
        uint64_t rank_orig_pid = orig_process_pid;
        if (rank_orig_pid == 0) {
            for (const auto& kv : thread_descs) {
                if (kv.second.has_orig_pid && kv.second.orig_pid != 0) {
                    rank_orig_pid = kv.second.orig_pid;
                    break;
                }
            }
        }
        uint64_t new_pid = 0;
        if (rank_orig_pid > 2 && used_pids.insert(rank_orig_pid).second) {
            new_pid = rank_orig_pid;
        } else {
            while (!used_pids.insert(next_synthetic_pid).second) {
                next_synthetic_pid++;
            }
            new_pid = next_synthetic_pid++;
        }
        char pname_buf[64];
        snprintf(pname_buf, sizeof(pname_buf), "Rank %d", r);

        // Emit ProcessDescriptor first for this rank.
        if (has_process_desc) {
            build_descriptor_packet(
                process_desc_pkt.data(), process_desc_pkt.size(),
                r, uuid_salt, new_pid,
                /*is_process_desc=*/true, pname_buf,
                /*is_thread_desc=*/false, false, 0, nullptr,
                /*set_sibling_rank=*/true, (int32_t)r,
                rank_seq_maps[(size_t)r], next_global_seq,
                pkt_out, scratch1, scratch2);
            if (!writer.write_wrapped_packet(pkt_out)) { success = false; break; }
            total_descriptors_written++;
        }

        // Order unique threads deterministically: main thread / CPU Thread 0
        // first, then CPU threads by TAU index, then GPU threads.
        std::vector<const RawThreadDesc*> ordered_threads;
        ordered_threads.reserve(thread_descs.size());
        for (const auto& kv : thread_descs) {
            ordered_threads.push_back(&kv.second);
        }
        auto is_main_thread = [&](const RawThreadDesc* t) -> bool {
            uint64_t ref_pid = orig_process_pid != 0 ? orig_process_pid
                                                     : (t->has_orig_pid ? t->orig_pid : 0);
            if (ref_pid != 0 && t->has_orig_tid && t->orig_tid == ref_pid) return true;
            return parse_tau_cpu_thread_index(t->name) == 0;
        };
        std::sort(ordered_threads.begin(), ordered_threads.end(),
            [&](const RawThreadDesc* a, const RawThreadDesc* b) {
                bool am = is_main_thread(a), bm = is_main_thread(b);
                if (am != bm) return am;
                bool ag = is_gpu_thread_name(a->name), bg = is_gpu_thread_name(b->name);
                if (ag != bg) return !ag; // CPU threads before GPU threads
                int ai = parse_tau_cpu_thread_index(a->name);
                int bi = parse_tau_cpu_thread_index(b->name);
                if ((ai >= 0) != (bi >= 0)) return ai >= 0;
                if (ai != bi) return ai < bi;
                return a->first_seen_order < b->first_seen_order;
            });

        int cpu_tidx = 0;
        int32_t sibling_rank = 0;
        for (const RawThreadDesc* t : ordered_threads) {
            char tname_buf[256];
            if (is_gpu_thread_name(t->name)) {
                snprintf(tname_buf, sizeof(tname_buf), "%s", t->name.c_str());
            } else {
                snprintf(tname_buf, sizeof(tname_buf),
                         "Rank %d, CPU Thread %d", r, cpu_tidx++);
            }

            uint64_t ref_pid = orig_process_pid != 0 ? orig_process_pid
                                                     : (t->has_orig_pid ? t->orig_pid : 0);
            bool rewrite_tid = false;
            uint64_t new_tid = 0;
            if (ref_pid != 0 && t->has_orig_tid && t->orig_tid == ref_pid) {
                rewrite_tid = true;
                new_tid = new_pid;
            } else if (t->has_orig_tid && t->orig_tid == new_pid) {
                rewrite_tid = true;
                new_tid = 100000000ULL + (uint64_t)sibling_rank;
            }

            build_descriptor_packet(
                t->packet_bytes.data(), t->packet_bytes.size(),
                r, uuid_salt, new_pid,
                /*is_process_desc=*/false, nullptr,
                /*is_thread_desc=*/true, rewrite_tid, new_tid, tname_buf,
                /*set_sibling_rank=*/true, sibling_rank++,
                rank_seq_maps[(size_t)r], next_global_seq,
                pkt_out, scratch1, scratch2);
            if (!writer.write_wrapped_packet(pkt_out)) { success = false; break; }
            total_descriptors_written++;
        }

        // Emit counter/custom/metadata descriptors for this rank.
        for (const auto& opkt : other_desc_pkts) {
            if (!success) break;
            build_descriptor_packet(
                opkt.data(), opkt.size(),
                r, uuid_salt, new_pid,
                /*is_process_desc=*/false, nullptr,
                /*is_thread_desc=*/false, false, 0, nullptr,
                /*set_sibling_rank=*/false, 0,
                rank_seq_maps[(size_t)r], next_global_seq,
                pkt_out, scratch1, scratch2);
            if (!writer.write_wrapped_packet(pkt_out)) { success = false; break; }
            total_descriptors_written++;
        }

        for (const auto& raw : raw_toplevel_fields) {
            if (!success) break;
            if (!writer.write_bytes(raw.data(), raw.size())) { success = false; break; }
        }
    }

    // ---- Pass 2: Streaming k-way min-heap merge of non-descriptor events ----
    // Interleaving event packets across ranks by timestamp avoids exceeding
    // TraceSorter's out-of-order window while keeping only one active packet
    // and one 64 KB read buffer per open rank stream (preserving exact
    // intra-rank packet order on equal timestamps). When valid_ranks exceeds
    // the safe open-FD cap, merge in RLIMIT_NOFILE-bounded batches via
    // temporary pre-rewritten stream files.
    if (success && !valid_ranks.empty()) {
        size_t max_open = 256;
        struct rlimit rl;
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
            size_t half = (size_t)(rl.rlim_cur / 2);
            if (half < max_open) max_open = std::max<size_t>(16, half);
        }

        struct StreamState {
            int stream_id = 0;        // rank index (raw mode) or batch index (pre-rewritten)
            bool pre_rewritten = false;
            StreamingRankReader reader;
            uint64_t cur_ts = 0;
            std::vector<uint8_t> cur_payload;
            bool has_packet = false;
            explicit StreamState(size_t chunk_sz) : reader(chunk_sz) {}
        };

        auto advance_stream = [&](StreamState& st) -> bool {
            uint32_t fn = 0;
            int wt = 0;
            const uint8_t* payload = nullptr;
            size_t plen = 0;
            PacketScanResult scan;

            while (true) {
                auto rstat = st.reader.next_field(&fn, &wt, &payload, &plen);
                if (rstat == StreamingRankReader::Status::Eof) {
                    st.has_packet = false;
                    return true;
                }
                if (rstat == StreamingRankReader::Status::Corrupt) {
                    fprintf(stderr, "TAU: Perfetto: WARNING: Truncated/malformed record in stream %d; stopping.\n",
                            st.stream_id);
                    st.has_packet = false;
                    return true;
                }
                if (wt != 2 || fn != 1) continue;
                if (!scan_trace_packet(payload, plen, scan)) continue;

                if (st.pre_rewritten) {
                    st.cur_ts = scan.timestamp;
                    st.cur_payload.assign(payload, payload + plen);
                    st.has_packet = true;
                    return true;
                }

                if (scan.drop_packet || is_descriptor_packet(scan)) continue;
                uint64_t uuid_salt = rank_uuid_salt(st.stream_id);
                build_event_packet(
                    payload, plen, uuid_salt,
                    rank_seq_maps[(size_t)st.stream_id], next_global_seq,
                    st.cur_payload, scratch1, scratch2);
                st.cur_ts = scan.timestamp;
                st.has_packet = true;
                return true;
            }
        };

        struct HeapItem {
            uint64_t ts;
            int order_key;
            size_t idx;
            bool operator>(const HeapItem& o) const {
                if (ts != o.ts) return ts > o.ts;
                return order_key > o.order_key;
            }
        };

        auto kway_merge_into = [&](std::vector<StreamState>& streams,
                                   MergedOutputWriter& target,
                                   uint64_t* out_count) -> bool {
            std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;
            for (size_t i = 0; i < streams.size(); ++i) {
                advance_stream(streams[i]);
                if (streams[i].has_packet) {
                    heap.push(HeapItem{streams[i].cur_ts, streams[i].stream_id, i});
                }
            }
            while (!heap.empty()) {
                HeapItem top = heap.top();
                heap.pop();
                StreamState& st = streams[top.idx];
                if (!target.write_wrapped_packet(st.cur_payload)) {
                    return false;
                }
                if (out_count) (*out_count)++;
                advance_stream(st);
                if (st.has_packet) {
                    heap.push(HeapItem{st.cur_ts, st.stream_id, top.idx});
                }
            }
            return true;
        };

        const size_t stream_chunk_bytes =
            (valid_ranks.size() <= 16) ? (256 * 1024) : (64 * 1024);

        if (valid_ranks.size() <= max_open) {
            std::vector<StreamState> streams;
            streams.reserve(valid_ranks.size());
            for (int r : valid_ranks) {
                char rank_path[1024];
                snprintf(rank_path, sizeof(rank_path), "%s/tau.rank_%d.perfetto", dir, r);
                StreamState st(stream_chunk_bytes);
                st.stream_id = r;
                st.pre_rewritten = false;
                if (!st.reader.open_file(rank_path)) {
                    fprintf(stderr, "TAU: Perfetto: ERROR: Failed to reopen rank %d trace for pass 2.\n", r);
                    success = false;
                    break;
                }
                streams.push_back(std::move(st));
            }
            if (success) {
                success = kway_merge_into(streams, writer, &total_events_written);
            }
        } else {
            // Multi-level external k-way merge when rank count exceeds open-FD cap.
            std::vector<std::string> current_files;
            std::vector<std::string> all_tmp_files;
            int batch_seq = 0;
            bool inputs_are_raw = true;

            size_t total_inputs = valid_ranks.size();
            while (success) {
                std::vector<std::string> next_files;
                size_t num_batches = (total_inputs + max_open - 1) / max_open;
                bool final_level = (num_batches == 1);

                for (size_t b = 0; b < num_batches && success; ++b) {
                    size_t start = b * max_open;
                    size_t end = std::min(start + max_open, total_inputs);
                    std::vector<StreamState> streams;
                    streams.reserve(end - start);

                    for (size_t k = start; k < end; ++k) {
                        StreamState st(64 * 1024);
                        if (inputs_are_raw) {
                            int r = valid_ranks[k];
                            char rank_path[1024];
                            snprintf(rank_path, sizeof(rank_path), "%s/tau.rank_%d.perfetto", dir, r);
                            st.stream_id = r;
                            st.pre_rewritten = false;
                            if (!st.reader.open_file(rank_path)) {
                                fprintf(stderr, "TAU: Perfetto: ERROR: Failed to reopen rank %d trace.\n", r);
                                success = false;
                                break;
                            }
                        } else {
                            st.stream_id = (int)k;
                            st.pre_rewritten = true;
                            if (!st.reader.open_file(current_files[k].c_str())) {
                                fprintf(stderr, "TAU: Perfetto: ERROR: Failed to open merge batch %s.\n",
                                        current_files[k].c_str());
                                success = false;
                                break;
                            }
                        }
                        streams.push_back(std::move(st));
                    }
                    if (!success) break;

                    if (final_level) {
                        success = kway_merge_into(streams, writer, &total_events_written);
                    } else {
                        char tmp_path[1024];
                        snprintf(tmp_path, sizeof(tmp_path), "%s/tau.merge_tmp_%ld_%d.perfetto",
                                 dir, (long)getpid(), batch_seq++);
                        MergedOutputWriter batch_writer;
                        if (!batch_writer.open_file(tmp_path, /*do_gzip=*/false)) {
                            success = false;
                            break;
                        }
                        all_tmp_files.emplace_back(tmp_path);
                        if (!kway_merge_into(streams, batch_writer, nullptr) ||
                            !batch_writer.finish()) {
                            success = false;
                            break;
                        }
                        next_files.emplace_back(tmp_path);
                    }
                }

                // Remove previous level's temporary batch files immediately.
                if (!inputs_are_raw) {
                    for (const auto& f : current_files) unlink(f.c_str());
                }
                if (final_level) break;
                current_files = std::move(next_files);
                total_inputs = current_files.size();
                inputs_are_raw = false;
            }
            for (const auto& f : all_tmp_files) unlink(f.c_str());
        }
    }

    if (success && !writer.finish()) {
        success = false;
    } else if (!success) {
        writer.abort_close();
    }

    if (success) {
        struct timespec merge_ts_end;
        clock_gettime(CLOCK_MONOTONIC, &merge_ts_end);
        double merge_elapsed = (merge_ts_end.tv_sec - merge_ts_start.tv_sec)
            + (merge_ts_end.tv_nsec - merge_ts_start.tv_nsec) / 1.0e9;
        printf("TAU: Perfetto: Parsed %" PRIu64 " total packets (%" PRIu64 " descriptors, %" PRIu64 " events) from %d ranks.\n",
               total_descriptors_written + total_events_written,
               total_descriptors_written, total_events_written,
               files_merged_count);
        printf("TAU: Perfetto merge complete (%d of %d expected files merged) in %.2f seconds.\n",
               files_merged_count, num_ranks, merge_elapsed);
        // Always remove transient .done coordination markers; only remove
        // per-rank .perfetto trace files when TAU_PERFETTO_KEEP_FILES is 0.
        for (int i = 0; i < num_ranks; ++i) {
            char done_path[1088];
            snprintf(done_path, sizeof(done_path), "%s/tau.rank_%d.perfetto.done", dir, i);
            unlink(done_path);
        }
        if (TauEnv_get_perfetto_keep_files()) {
            printf("TAU: Perfetto: Keeping per-rank trace files (TAU_PERFETTO_KEEP_FILES=1).\n");
        } else {
            printf("TAU: Perfetto: Cleaning up per-rank trace files.\n");
            for (int i = 0; i < num_ranks; ++i) {
                char rank_path[1024];
                snprintf(rank_path, sizeof(rank_path), "%s/tau.rank_%d.perfetto", dir, i);
                unlink(rank_path);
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

// Read expected byte size from an atomically published .done sentinel.
// Returns true if the sentinel exists and is readable (setting *out_expected
// to >= 0 if a numeric byte count is present, or -1 for legacy "done\n").
static bool read_sentinel_expected_size(const char* sentinel_path, off_t* out_expected) {
    int fd = open(sentinel_path, O_RDONLY);
    if (fd < 0) return false;
    char buf[64];
    ssize_t n = 0;
    do {
        n = read(fd, buf, sizeof(buf) - 1);
    } while (n < 0 && errno == EINTR);
    close(fd);
    if (n <= 0) return false;
    buf[n] = '\0';
    char* endp = nullptr;
    long long val = strtoll(buf, &endp, 10);
    if (endp != buf && val >= 0) {
        *out_expected = (off_t)val;
    } else {
        *out_expected = -1;
    }
    return true;
}

/* Wait for all per-rank .done sentinels and verify close-to-open size
 * visibility of each rank's trace file.  Tracks only still-pending ranks so
 * shared-filesystem metadata ops scale as O(N) instead of O(N * polls), with
 * adaptive backoff (10 ms .. 1000 ms) to avoid hammering Lustre/GPFS/NFS. */
static bool TauPerfettoWaitForSentinels(const char* dir, int total_ranks) {
    const int max_wait_sec = 120;
    if (total_ranks <= 1) {
        return true;
    }

    printf("TAU: Perfetto: Rank 0 waiting for %d ranks to complete (timeout: %d seconds)...\n",
           total_ranks, max_wait_sec);
    fflush(stdout);

    std::vector<int> pending;
    pending.reserve((size_t)total_ranks);
    for (int i = 0; i < total_ranks; ++i) {
        pending.push_back(i);
    }

    struct timespec start_ts;
    clock_gettime(CLOCK_MONOTONIC, &start_ts);
    int backoff_ms = 10;

    while (!pending.empty()) {
        size_t before = pending.size();
        size_t keep = 0;
        for (size_t idx = 0; idx < pending.size(); ++idx) {
            int r = pending[idx];
            char sentinel_path[1088];
            snprintf(sentinel_path, sizeof(sentinel_path),
                     "%s/tau.rank_%d.perfetto.done", dir, r);
            off_t expected_bytes = -1;
            bool ready = false;
            if (read_sentinel_expected_size(sentinel_path, &expected_bytes)) {
                char rank_path[1024];
                snprintf(rank_path, sizeof(rank_path),
                         "%s/tau.rank_%d.perfetto", dir, r);
                struct stat st;
                if (stat(rank_path, &st) == 0 &&
                    (expected_bytes < 0 || st.st_size >= expected_bytes)) {
                    ready = true;
                }
            }
            if (!ready) {
                pending[keep++] = r;
            }
        }
        pending.resize(keep);

        if (pending.empty()) {
            printf("TAU: Perfetto: All %d ranks complete.\n", total_ranks);
            fflush(stdout);
            return true;
        }

        struct timespec now_ts;
        clock_gettime(CLOCK_MONOTONIC, &now_ts);
        double elapsed = (now_ts.tv_sec - start_ts.tv_sec)
            + (now_ts.tv_nsec - start_ts.tv_nsec) / 1.0e9;
        if (elapsed > (double)max_wait_sec) {
            fprintf(stderr, "TAU: Perfetto: ERROR: Timed out after %d seconds waiting for sentinel files.\n",
                    max_wait_sec);
            std::string missing_list_str;
            for (size_t i = 0; i < pending.size(); ++i) {
                if (i >= 5) {
                    missing_list_str += "and " + std::to_string(pending.size() - i) + " more...";
                    break;
                }
                missing_list_str += std::to_string(pending[i])
                    + (i + 1 < pending.size() ? ", " : "");
            }
            fprintf(stderr, "TAU: Perfetto: Missing sentinel files from the following ranks: %s\n",
                    missing_list_str.c_str());
            fprintf(stderr, "TAU: Perfetto: Aborting merge.\n");
            fflush(stderr);
            return false;
        }

        if (pending.size() < before) {
            backoff_ms = 10; // Progress made; poll responsively
        } else {
            backoff_ms = std::min(backoff_ms * 2, 1000);
        }
        usleep((useconds_t)backoff_ms * 1000U);
    }
    return true;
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

        // Rank-0: merge per-rank traces or report per-rank output location
        if (is_rank0()) {
            const char* outdir = TauEnv_get_tracedir();
            if (!outdir || !*outdir) outdir = ".";
            if (TauEnv_get_perfetto_merge()) {
                int nodes = g_perfetto.mpi_world_size;
                if (nodes <= 1) {
                    nodes = tau_totalnodes(0, 0);
                }
                /* Fallback: if neither MPI_Finalize nor tau_totalnodes set the
                 * rank count, scan the trace directory for per-rank files. */
                if (nodes <= 1) {
                    int scanned = TauPerfettoCountRankFiles(outdir);
                    if (scanned > nodes) {
                        TAU_VERBOSE("TAU: Perfetto: tau_totalnodes=%d but found %d rank files; using scanned count.\n",
                                    nodes, scanned);
                        nodes = scanned;
                    }
                }
                if (TauPerfettoWaitForSentinels(outdir, nodes)) {
                    TauPerfettoMergeAllRanks(outdir, nodes);
                }
            } else {
                printf("TAU: Perfetto per-rank trace files written to %s/tau.rank_*.perfetto (TAU_PERFETTO_MERGE=0).\n",
                       outdir);
                printf("TAU: Open individual rank files directly in Perfetto UI, or re-run with TAU_PERFETTO_MERGE=1 to produce a merged trace.\n");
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
