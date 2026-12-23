# Core runtime (`src/Profile/`, `include/Profile/`)

## Main profiling path

- Public timer macros (`include/TAU.h`, `include/Profile/Profiler.h`, `TauAPI.h`, `TauCppAPI.h`, `TauFAPI.h`) route into `tau::Profiler::Start`, `Resume`, and `Stop` in `src/Profile/Profiler.cpp`.
- `Start`/`Resume` share `Profiler::Start_impl`: capture timestamps/metrics, optionally handle callsite/callpath/tracing, update per-function and parent counters, and conditionally fire `function_entry` plugin callbacks.
- `Stop` reads metrics, updates profile/callpath/callsite state, and conditionally triggers tracing, sampling, compensation, and `function_exit` plugin callbacks.
- `FunctionInfo` (`FunctionInfo.cpp`) owns event metadata and per-thread metric/call counters; `RtsLayer` (`RtsLayer.cpp`) supplies thread, rank, timing, and locking primitives.

## Subsystem map inside `src/Profile/`

| Area | Key files |
|---|---|
| Init, env, config | `TauInit.cpp`, `TauEnv.cpp` (reads env vars and `tau.conf` via `getconf()`) |
| Language entry points | `TauCAPI.cpp`, `TauFAPI.cpp`, `TauJAPI.cpp`, `Py*.cpp` |
| MPI & threading | `TauMpi.c`, `TauFMpi.c`, `TauMpiExtensions.c`, `TauMpi3Extensions.c`, `TauMpi4Extensions.c`, `PthreadLayer.cpp`, `OpenMPLayer.cpp`, `TauOMPT.cpp`, `RtsThread.cpp` |
| Metrics & hardware counters | `TauMetrics.cpp`, `PapiLayer.cpp`, `PapiThreadLayer.cpp`, `TauReadMetrics.cpp`, `LikwidLayer.cpp` |
| Tracing & profile output | `Tracer.cpp`, `TracerOTF2.cpp`, `TracerPerfetto.cpp`, `TauSnapshot.cpp`, `TauCollate.cpp`, `TauProfileMerge.cpp`, `TauMetaData.cpp` |
| Sampling & unwinding | `TauSampling.cpp`, `TauSampling_{backtrace,libunwind,stackwalker,hpctoolkit}.cpp`, `TauBfd.cpp` |
| Accelerators / GPU | CUDA/CUPTI (`CuptiActivity.cpp`, `CuptiLayer.cpp`, `TauGpuAdapterCupti.cpp`), ROCm (`TauRocProfilerSDK*.cpp` vs. legacy `TauRocProfiler.cpp`/`TauRocTracer.cpp`), Level Zero (`TauLevelZero.cpp` vs. `TauLevelZero_new.cpp`), OpenACC (`TauOpenACC.cpp`, `TauClaccOpenACC.cpp`), Kokkos (`TauKokkos.cpp`), OpenCL (`TauGpuAdapterOpenCL.cpp`) |
| Plugins & utilities | `TauUtil.cpp` (plugin loader/registry), `TauHandler.cpp`, `TauMemory.cpp` |

## Hot-path invariants

Per-call overhead multiplies across timer entry/exit, user-event triggers, trace writes, and runtime wrappers (memory, MPI, OMPT, GPU, I/O, and C/Fortran/Python entry points):

- No heap allocation, string formatting, I/O, logging, or repeated env/config parsing in timer entry/exit or per-event counter updates.
- Reuse `TauEnv_get_*` accessors and cached flags to gate rare/debug checks so the common path stays fast; check callers before adding work to shared helpers.
- Avoid global locks on per-thread counters. `Profiler.cpp` uses a `thread_local` `ProfilerData` cache and only acquires `ProfilerVectorMutex` on lookup/growth.
- `tau_instrumentation_enabled` (in `RtsLayer.cpp`) is a direct-access C symbol for the `IsThrottled()` hot path—keep it cheap and C-ABI compatible.
- Gate all plugin dispatch behind `Tau_plugins_enabled.<event>` so disabled/unregistered callbacks stay near-zero cost.

## Locking traps

- Prefer thread-local/subsystem-local state or atomics over adding or widening shared locks where practical.
- `RtsLayer::LockDB` / `UnLockDB` (`PthreadLayer::tauDBMutex`, `OpenMPLayer::tauDBmutex`) is **non-recursive**. Lazy-init singletons (`TheFunctionDB()`, `TheEventDB()`, `Tau_init_initializeTAU()`, `TauMetrics_init()`) can acquire `LockDB()` on first call—resolve them *before* locking, as shared/OMPT builds can mask first-call self-deadlocks that break static or non-OMPT builds.
- Preserve `LockDB` / `UnLockDB` pairing across all exits (prefer RAII), keep scopes narrow, and avoid callbacks or blocking calls under a DB lock.
- Keep `TauInternalFunctionGuard` active if allocation can happen under a lock (to avoid re-entering TAU's memory wrapper).
- **Memory-wrapper lifecycle vs. nested suppression**: `src/wrappers/memory/memory_wrapper.c` separates per-thread lifecycle arming (`disabled`: armed via `Tau_memory_wrapper_enable()` during `Tau_init_initializeTAU()` / `RtsLayer::RegisterThread()`, permanently disarmed via `Tau_memory_wrapper_disable()` at shutdown/teardown) from paired temporary suppression (`suppress_depth`: incremented/decremented via async-signal-safe, allocation-free `Tau_memory_wrapper_push_suppress()` / `Tau_memory_wrapper_pop_suppress()` in `Tau_global_{incr,decr}_insideTAU()`, `TauMemoryWrapperLocalDisable`, and wrapper entry points). Never use lifecycle `enable`/`disable` for temporary scoping—nested TAU guards, I/O wrappers, and async signal handlers rely on `suppress_depth` nesting so exiting an inner scope cannot prematurely re-enable a suppressed, unarmed, or shutting-down thread.
- Watch lock ordering against other TAU and runtime locks (`TauAllocation::mtx`, `ProfilerVectorMutex`, `PapiLayer`'s `papiWriterMutex`, `papiVectorMutex`, `TMMVectorMutex`, Python GIL, MPI/OMPT/GPU locks). In `PapiLayer.cpp`, `getAllCounters()` uses a distributed per-thread reader-writer lock (`PapiThreadValue::readerActive` + read-mostly `papiReadMostly.writerPending`) so readers avoid shared cache-line bouncing; lock order is `papiWriterMutex -> LockDB() -> papiVectorMutex`, and signal handlers never block on `papiWriterMutex`.
- **Per-thread growable vectors (`std::vector<bool>` hazard)**: Never use `std::vector<bool>` for shared per-thread state (64-bit word packing turns concurrent writes to distinct `tid`s into data races and causes use-after-free glibc `tcache` corruption across the 64-thread reallocation boundary), and never read/write a shared `std::vector` outside the mutex that grows it. Use byte-addressed storage (`std::vector<uint8_t>`) under a single consistent mutex paired with a lock-free `thread_local` fast-path cache.
- **Thread-ID queries under locks / foreign threads (`OpenMPLayer` vs. `PthreadLayer` trap)**: Under `PTHREADS`, `RtsLayer::unsafeThreadId()` (`PthreadLayer::GetThreadId()`) is a read-only `pthread_getspecific()` lookup. Under `TAU_OPENMP` *without* `PTHREADS` (e.g., `-openmp -opari` builds), `RtsLayer::unsafeThreadId()` / `unsafeLocalThreadId()` dispatches to `OpenMPLayer::GetTauThreadId()` / `GetThreadId()`, which **lazily calls `RtsLayer::RegisterThread()`** when `_tau_thread_id == -1`—acquiring `tauRegistermutex`, creating a thread ID, and calling `Tau_create_top_level_timer_if_necessary_task()`, which re-enters `TauCAPI` (`CAPIVectorMutex`, `mtx`) and `LockDB()`. Calling `unsafeThreadId()` or `myThread()` while holding a mutex (or inside a helper reachable from an unregistered foreign runtime/GPU callback thread such as CUPTI's activity delivery thread, or inside an async signal handler / `TAU_ASSERT`) will self-deadlock on OpenMP-only builds even though `-pthread` builds pass. Always use the side-effect-free `RtsLayer::tryThreadId()` / `RtsLayer::isCurrentThread(tid)` (backed by `OpenMPLayer::TryGetTauThreadId()`) for TLS-cache ownership checks (`TauCAPI`, `TauSampling`, `PapiLayer`, `TauMmapMemMgr`, `Tracer`, `FunctionInfo`, `Profiler`), signal-safe lookups, and assertion diagnostics; never hold `Tau_create_top_level_timer_if_necessary_task`'s mutex across `Tau_pure_start_task_string()`, and release internal vector mutexes before populating TLS caches.
- **Pthread wrapping during MPI initialization (`_dl_load_lock` hazard)**: Every MPI initialization wrapper (`MPI_Init`, `MPI_Init_thread`, `MPI_Session_init` in `TauMpi.c`, `TauMpiExtensions.c`, `TauMpi4Extensions.c`) must bracket the underlying `PMPI_*` call with `Tau_disable_pthread_tracking()` / `Tau_enable_pthread_tracking()`. Do not rely on `PthreadLayer.cpp`'s `(!Tau_get_usesMPI() && RtsLayer::myNode() < 0)` fallback: under OpenMPI (`OMPI_COMM_WORLD_RANK`/`PMIX_RANK`), `RtsLayer::myNode()` is already `>= 0` before `PMPI_Init_thread()` runs, so omitting the explicit toggle wraps OpenMPI/PMIx/UCX progress threads mid-`dlopen`—causing `_dl_load_lock` vs. TAU-lock/TLS deadlocks under `-io -memory` and leaving unjoined daemon threads racing with profile dump at teardown.

## Sampling and asynchronous contexts

- `Tau_sampling_handler` (`src/Profile/TauSampling.cpp`) handles timer signals, extracts the PC, and calls `Tau_sampling_handle_sample`; PAPI overflow uses a parallel handler path.
- Treat all handler-reachable code as asynchronous and reentrant: no mutex waits, `malloc`/`new`, `stdio`, env parsing, non-reentrant symbol resolution, or arbitrary callbacks. Defer heavy work to a safe context.
- Query `Tau_sampling_in_handler()` (`include/Profile/TauSampling.h`, stubbed in `TauPinHelper.cpp`) in shared helpers reachable from both normal instrumentation and sample handlers. Blocking on any lock whose holder can call `malloc`/`new`/`realloc` (including `std::vector` growth or `PAPI_create_eventset()`) can AB-BA deadlock with glibc's malloc arena lock when `SIGPROF` interrupts an allocator call.
- Handler-reachable per-thread tables (`PapiLayer`, `TauMmapMemMgr`, `TauSampling` flags, `TauCAPI` `TheCAPIThreadList`) use a `thread_local` cache keyed by a mutable cached `tid` updated after thread registration (never a frozen `static thread_local int local_tid = RtsLayer::myThread()` that permanently sticks at `0` if touched before `RegisterThread()`)—plus an atomic generation counter when `fork()` can invalidate entries—and non-blocking `try_lock`/`tryrdlock` or drop-sample fallbacks when `Tau_sampling_in_handler()` is set, never performing lazy initialization in signal context. On normal hot paths (such as `TauInternal_CurrentProfiler` and `Tau_is_thread_fake`), check the trivial TLS fast path *before* calling `Tau_sampling_in_handler()` so non-signal calls avoid a cross-TU call. In `Tau_sampling_init()` and `Tau_sampling_defer_init()`, materialize handler TLS slots and the per-thread teardown guard (`tau_sampling_thread_exiting` / `TauSamplingThreadTeardownGuard`) before arming timers so late `SIGPROF` delivery during `pthread_exit` / `tcache` shutdown returns immediately.
- Changes to handler init, chaining with application signal handlers, or enable/suspend flags must be tested for nested/repeated samples and chained app handlers.
- `DEBUG_PROF` paths inside sample handlers read metrics and log for diagnostics—never copy that pattern into production signal paths.

## Compile-time vs. runtime gates and version coexistence

- Configure options control compiled sources, `PROFILEOPTS`, and platform defines in `include/Makefile.skel` and `src/Profile/Makefile.skel`. Runtime switches are parsed/normalized in `TauEnv.cpp` (`TauEnv_get_*`). A runtime flag cannot safely enable a backend omitted at configure time.
- Keep version/API checks local to the feature that needs them so newer compilers, libraries, or GPU SDKs do not become global minimums.
- Preserve parallel implementations where vendor APIs diverge (e.g., `TauLevelZero.cpp` vs. `TauLevelZero_new.cpp`; ROCm `LEGACY` `rocprofiler`/`roctracer` alongside `TauRocProfilerSDK*.cpp`). Use configure probes and narrow `#if` guards rather than removing existing implementations.
