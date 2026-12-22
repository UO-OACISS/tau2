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
- Watch lock ordering against other TAU and runtime locks (`TauAllocation::mtx`, `ProfilerVectorMutex`, `papiRWLock`, `papiVectorMutex`, `TMMVectorMutex`, Python GIL, MPI/OMPT/GPU locks).

## Sampling and asynchronous contexts

- `Tau_sampling_handler` (`src/Profile/TauSampling.cpp`) handles timer signals, extracts the PC, and calls `Tau_sampling_handle_sample`; PAPI overflow uses a parallel handler path.
- Treat all handler-reachable code as asynchronous and reentrant: no mutex waits, `malloc`/`new`, `stdio`, env parsing, non-reentrant symbol resolution, or arbitrary callbacks. Defer heavy work to a safe context.
- Query `Tau_sampling_in_handler()` (`include/Profile/TauSampling.h`, stubbed in `TauPinHelper.cpp`) in shared helpers reachable from both normal instrumentation and sample handlers. Blocking on any lock whose holder can call `malloc`/`new`/`realloc` (including `std::vector` growth or `PAPI_create_eventset()`) can AB-BA deadlock with glibc's malloc arena lock when `SIGPROF` interrupts an allocator call.
- Handler-reachable per-thread tables (`PapiLayer`, `TauMmapMemMgr`) use a `thread_local` cache (with an atomic generation counter when `fork()` can invalidate entries) plus non-blocking `try_lock`/`tryrdlock` fallbacks when `Tau_sampling_in_handler()` is set, and never perform lazy initialization in signal context. In `Tau_sampling_init()`, initialize per-thread metrics and materialize handler TLS slots before arming the OS timer.
- Changes to handler init, chaining with application signal handlers, or enable/suspend flags must be tested for nested/repeated samples and chained app handlers.
- `DEBUG_PROF` paths inside sample handlers read metrics and log for diagnostics—never copy that pattern into production signal paths.

## Compile-time vs. runtime gates and version coexistence

- Configure options control compiled sources, `PROFILEOPTS`, and platform defines in `include/Makefile.skel` and `src/Profile/Makefile.skel`. Runtime switches are parsed/normalized in `TauEnv.cpp` (`TauEnv_get_*`). A runtime flag cannot safely enable a backend omitted at configure time.
- Keep version/API checks local to the feature that needs them so newer compilers, libraries, or GPU SDKs do not become global minimums.
- Preserve parallel implementations where vendor APIs diverge (e.g., `TauLevelZero.cpp` vs. `TauLevelZero_new.cpp`; ROCm `LEGACY` `rocprofiler`/`roctracer` alongside `TauRocProfilerSDK*.cpp`). Use configure probes and narrow `#if` guards rather than removing existing implementations.
