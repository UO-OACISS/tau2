# TAU source map

Use this map to locate the authoritative owner of a subsystem and distinguish checked-in source from submodules, vendored trees, and generated state.

## Ownership map

| Area | Owns | Start here |
|---|---|---|
| Configuration/build | Platform/compiler probes, `FixMakefile` rules, skeleton templates | `configure`, `Makefile.skel`, `include/Makefile.skel`, `utils/FixMakefile` |
| Core runtime | Timers, threads/ranks, metrics, profiles/traces, sampling, MPI/OMPT/GPU adapters | `src/Profile/`, `include/Profile/`, `include/tau_internal.h` |
| Public instrumentation API | C/C++/Fortran/Java API macros and runtime declarations | `include/TAU.h.default`, `include/Profile/TauAPI.h`, `TauCppAPI.h`, `TauFAPI.h` |
| Compiler front ends | Wrapper dispatch, instrumentation recipe, source rewriting, selective filtering | `tools/src/tau_compiler_wrapper.sh`, `tools/src/tau_compiler.sh`, `utils/tau_instrumentor.cpp`, `utils/tau_selectfile.cpp` |
| Runtime interception | Link/preload wrappers, `tau_exec`, config metadata | `src/wrappers/`, `tools/src/tau_exec`, `tools/src/tau-config.in` |
| Language & trace APIs | Python runtime bindings, trace-reading callback library | `src/python/`, `src/Profile/Py*.cpp`, `src/TraceInput/` |
| Native utilities | Config helpers, instrumentors, wrapper generator, profile/trace converters | `utils/` |
| Analysis & DB products | ParaProf, Vis, PerfDMF, PerfExplorer, `taudb_c_api`, launchers | `tools/src/` |
| Runtime plugins | Plugin ABI, loader, callbacks, example/test plugins, LLVM pass plugin | `include/Profile/TauPlugin*.h`, `src/Profile/TauUtil.cpp`, `plugins/` |
| Examples & validation | Feature demonstrations, buildbot regressions, stub validator | `examples/`, `tests/`, `tau_validate` |
| Docs & support | User docs, man pages, schemas, helper scripts | `README*`, `INSTALL`, `Changes`, `man/`, `html/`, `etc/`, `scripts/` |

## Key subsystem boundaries

- **`src/Profile/` vs. `include/Profile/`**: `Profiler.cpp` (timer entry/exit/aggregation/output), `FunctionInfo.cpp` (event identity/counters), and `RtsLayer.cpp` (thread/rank/time/locks) are the core; the remaining files are feature adapters (MPI, OMPT, PAPI, sampling, GPU, tracing, memory, Python, etc.). Many `include/Profile/` headers are shared by examples and external plugins—check callers on API edits.
- **`src/wrappers/`**: Supports multiple interception models—dual link-time `--wrap` (`link_options.tau`) + preload DSOs (`posixio/`, `pthread/`, `memory/`), linker `--wrap` (`armci/`, `dmapp/`, `gpi/`, `gomp/`, `mpc_mpi/`, `mpcthread/`), preload/audit/ptrace DSOs (`taupreload/`, `syscall/`), runtime/compiler adapters (`shmem/`, `upc/`), and accelerator/language wrappers (`cuda/`, `opencl/`, `zeinit/`, `julia*`). Root `Makefile.skel` conditionally includes them.
- **`src/python/` + `src/Profile/Py*.cpp` vs. `tools/src/pycoolr/`**: The former is the Python profiling runtime binding; `pycoolr/` is a separate visualization UI.
- **`utils/tau_instrumentor.cpp` vs. `utils/tau_wrap.cpp`**: Source instrumentor vs. wrapper generator; neither is the compiler wrapper dispatcher (`tools/src/tau_compiler_wrapper.sh`).
- **`src/TraceInput/` vs. `src/Profile/Tracer*.cpp`**: `src/TraceInput/` is the standalone trace-reading callback API (consumers: `examples/traceinput/`, `utils/trace2profile/`), separate from runtime trace writing.
- **`tools/src/` vs. `utils/`**: `tools/src/` holds Java analysis products (`common`, `vis`, `perfdmf`, `paraprof`, `perfexplorer`), `taudb_c_api`, and shell/Python launchers; `utils/` holds native C/C++ utilities. See `analysis-tools.md` and `native-utilities.md`.

## Submodules, vendored trees, and generated state

- **Git submodules** (`.gitmodules`): `apex/`, `perfstubs/`, and `zerosum/` are upstream submodules conditionally built from the root Makefile. Do not treat them as ordinary local TAU source.
- **Vendored / third-party trees**: `tools/src/contrib/` (Java JARs/archives) and `utils/opari2/` (external OpenMP rewriter; `utils/opari2/_build/` is generated). Prefer changing TAU's integration point rather than vendored code.
- **Downloaded build trees**: `configure` options such as `-bfd=download`, `-unwind=download`, `-otf=download`, and `-ompt=download-tr7` unpack and build third-party tarballs in the repository root (e.g., `otf2-*`, `LLVM-openmp-*`). Treat these as build artifacts.
- **Generated files**: Configured `Makefile`s, `include/TAU.h`, `include/tauarch.h`, `include/tau_config.h`, `include/tauroot.h`, `utils/FixMakefile.{sed,info}`, `.active_stub*`, `.all_configs`, `.last_config`, `<arch>/{bin,lib}`, and Java `classes/`/`*.jar` are outputs. See `build-configurations.md` for the full input→output table.
