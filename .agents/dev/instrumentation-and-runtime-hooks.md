# Instrumentation and runtime hooks

## Compiler wrapper to instrumentor

1. `tools/src/tau_cc.sh`, `tau_cxx.sh`, `tau_f90.sh`, `tau_f77.sh` (and compatibility aliases) are symlinks to `tools/src/tau_compiler_wrapper.sh`, installed by `configure` alongside `tools/src/tau_compiler.sh` into `<arch>/bin/`. The invoked basename selects C, C++, F90, or F77 mode.
2. Stub resolution order in `tau_compiler_wrapper.sh`: explicit `-tau_makefile=...` → deprecated `tau-config` binding selection → `TAU_MAKEFILE` → compiled-in fallback. Missing/unreadable stubs fail.
3. The wrapper splits TAU options (`-opt*` / `TAU_OPTIONS`) from compiler arguments and invokes `TAU_COMPILER` from the selected stub via a temporary makefile. Query/bypass flags invoke the underlying compiler directly; dependency-generation modes may run both paths.
4. `tau_compiler.sh` reads the stub configuration and drives preprocessing, parser/instrumentor selection (PDT, OPARI2, compiler-based, LLVM pass plugin), source rewriting, compilation/linking, and fallback/revert behavior. Keep `tau_compiler_wrapper.sh`, `tau_compiler.sh`, and `include/Makefile.skel` variables in sync.
5. Diagnostic flags `-tau:show`, `-tau:showcompiler`, `-tau:showlibs`, and `-tau:showsharedlibs` are wrapper options, not standalone executables.

### Compiler-instrumentation caveats

- **LLVM pass plugin**: Installed under `<arch>/lib/shared<config>/plugins/lib/TAU_Profiling*.so` (not `<arch>/lib/`). When active, `tau_compiler.sh` strips `-finstrument-functions*` flags. In mixed suites (e.g., `clang` + `gfortran`), `tau_compiler.sh` must skip the LLVM plugin for non-LLVM Fortran compilers and use `TAU_FORTRAN_COMPINST_OPTION`.
- **Inlining & exclude lists**: Supported Clang/LLVM compilers and Intel `ifx` use `-finstrument-functions-after-inlining`. Clang/LLVM-based compilers (`clang`, `icx`/`icpx`, `amdclang`, `hipcc`, Cray Clang) reject GCC's `-finstrument-functions-exclude-{file,function}-list=...`; compile-time exclude lists apply only to GCC or TAU's LLVM pass plugin.
- **Silent flag ignoring**: Classic `ifort` and Cray Clang (without `-Xclang`) exit `0` while silently ignoring unknown `-finstrument-functions*` flags. Any configure probe for compiler-instrumentation flags must verify `cyg_profile_func_enter` in the produced object file, not just compiler exit status.
- **Non-interactive runs**: Pass `-optNoRevert` (or `-optRevert`) in `TAU_OPTIONS` in scripts/CI; otherwise a failed instrumentation/compile step blocks waiting for `Press Enter to continue`.

## `tau_exec` and interposition

- `tools/src/tau_exec` queries `tau-config` for the chosen configuration/binding tags, builds environment and library search paths, and prepends TAU plus selected wrapper libraries (MPI, threads, GPU, I/O, memory, syscall, etc.) to `LD_PRELOAD` (or platform equivalent), preserving existing preload entries. `-disable_ld_preload` intentionally disables preloading.
- Wrapper library selection depends on configured components, binding tags, flags, platform, and installed shared libraries. When adding or renaming a wrapper, update `configure`, `Makefile.skel` / `src/wrappers/Makefile.skel`, `tools/src/tau-config.in`, and `tools/src/tau_exec` together.
- `src/wrappers/` mixes interception models: linker `--wrap` + `link_options.tau`, preload DSOs, runtime/compiler hooks, and language/accelerator adapters. Identify which model a wrapper uses before modifying it.
- `tools/src/tau-config.in` exposes installed layout and config metadata for `tau_exec`, wrappers, and external build systems; keep it aligned with stub/library paths.

## Language and trace APIs

- **Python**: Runtime bindings live in `src/python/`, `src/Profile/Py*.cpp`, and `include/Profile/Py*.h` (plus `tau_exec` Python/Jupyter launch paths). Guard C extensions against Python ABI/interpreter-version mismatches.
- **Trace input**: `src/TraceInput/` is the callback-based trace reader (separate from runtime trace writing in `src/Profile/Tracer*.cpp`). Consumers include `examples/traceinput/` and `utils/trace2profile/`.
- **Compatibility fixtures**: Language and wrapper examples (`examples/{python,julia,java,fortran,taucompiler,tau_wrap,iowrappers}/`) should be updated when public CLI or API behavior intentionally changes.
