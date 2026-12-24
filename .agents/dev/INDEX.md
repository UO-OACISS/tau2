# TAU developer agent deck

Routing index for developing and maintaining TAU. Paths are repository-relative; this deck is a navigation aid, not a replacement for the source or configured build state.

## Route by task

| Task | Guide |
|---|---|
| Locate code ownership, submodules, or vendored trees | [source-map.md](source-map.md) |
| `configure`, `FixMakefile`, `*.skel`, stubs, or multi-config builds | [build-configurations.md](build-configurations.md) |
| Profiler hot paths, locks, sampling, metrics, GPU/MPI/OMPT runtime | [core-runtime.md](core-runtime.md) |
| Compiler wrappers, LLVM/compinst, `tau_exec`, `src/wrappers/`, Python, trace input | [instrumentation-and-runtime-hooks.md](instrumentation-and-runtime-hooks.md) |
| Java/GUI/database tools under `tools/src/` (`paraprof`, `vis`, `perfdmf`, `perfexplorer`, `taudb_c_api`) | [analysis-tools.md](analysis-tools.md) |
| Native CLI utilities, converters, `tau_instrumentor`, `tau_wrap`, `opari2` under `utils/` | [native-utilities.md](native-utilities.md) |
| Runtime plugin ABI, callbacks, examples, `plugins/testplugins/`, `plugins/llvm/` | [plugin-development.md](plugin-development.md) |
| Examples, `tests/programs/`, `buildbot.sh`, and `tau_validate` | [examples-and-tests.md](examples-and-tests.md) |
| Targeted rebuilds, debug flags, destructive targets, and verification checklist | [development-debugging.md](development-debugging.md) |

## Quick orientation

- Inspect active checkout state before editing or building: `git status --short`, `cat .last_config`, `cat .active_stub`.
- Authoritative inputs are `configure`, `utils/FixMakefile`, `*.skel`, `*.default`, and checked-in source. Generated `Makefile`s, `include/TAU.h`, `include/tau*.h`, `utils/FixMakefile.{sed,info}`, and `<arch>/` are build outputs—never patch outputs instead of their inputs.
- Prefer targeted rebuilds (`make -C src/Profile install`, `make -C utils install`, `make -C tools/src <target>`) over root `make install` when already configured. See [development-debugging.md](development-debugging.md).

## Invariants to preserve

- **Measurement accuracy**: Accurate attribution of application timing, hardware counters, callpaths, I/O, memory, and traces is a primary priority. Never drop, silence, or distort real application measurements to work around bugs or reduce overhead. Keep TAU bookkeeping out of measured regions (e.g., perform post-stop memory/headroom work after `Profiler::Stop()`), and only suppress/exclude strictly non-application runtime or libc bookkeeping (such as glibc's internal `exit_function_list`, `dtor_list`, or stdio buffers) when verified not to omit user work.
- **Hot paths**: `Profiler::Start_impl` / `Profiler::Stop` and callees must stay allocation-, I/O-, env-parse-, and unnecessary-lock-free. Reuse `TauEnv_get_*` and cached/guarded state.
- **Signal/sampling safety**: Code reachable from `Tau_sampling_handler` or PAPI overflow handlers is asynchronous and reentrant. Do not allocate, lock, log, or call non-async-safe routines there.
- **Additive compatibility**: Preserve compile-time feature guards, configure probes, and established platform, compiler, and GPU paths. New support must not raise global minimum versions or regress existing supported stacks.
- **Configuration coherence**: `TAU_CONFIG`, configure options, architecture, compiler, wrapper libraries, and `Makefile.tau<options>` stubs travel together.
- **Plugin ABI**: Runtime plugins are optional. Keep disabled/unregistered callback checks cheap (`Tau_plugins_enabled.*`) and preserve callback struct/signature ABI compatibility.
- **Workspace hygiene**: Preserve unrelated dirty files and coexisting `<arch>/lib` configurations. Run destructive or broad targets (`make cleangood`, `tests/bin/doall.sh`, `configure default`) only when explicitly required.
- **Cross-platform preservation**: TAU maintains long-term compatibility across diverse HPC architectures, compilers, and runtimes. Prefer targeted, verified changes over purely stylistic refactors in platform-specific or compatibility-guarded code.

## Working rules

- Read the relevant topic guide and inspect the exact symbol/guards in source before editing.
- Keep edits in the owning subsystem. Treat `apex/`, `perfstubs/`, `zerosum/` (git submodules in `.gitmodules`), `tools/src/contrib/`, and `utils/opari2/_build/` as external/generated unless the task explicitly targets them.
- Before altering platform-specific or non-obvious compatibility code, inspect `git log` / `git blame` and trace call chains to establish its purpose and side effects. If full target coverage cannot be verified, skip stylistic changes; when fixing a bug in a platform-specific path, tighten the platform guard rather than removing the implementation.
- Write brief, timeless comments to orient unfamiliar readers and document non-obvious constraints: summarize the high-level role or contract of new or complex functions, types, and subsystem entry points, and explain *why* subtle invariants exist (e.g., async-signal safety, lock ordering, ABI/platform quirks, or edge cases). Avoid restating obvious syntax or narrating the edit itself (e.g., "Fixed bug where...", "Changed X to Y", or references to temporary task/triage notes)—change history belongs in commit messages, not source files.
