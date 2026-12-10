# Native utility toolchain (`utils/`)

`utils/Makefile` builds a configure-selected subset of native CLI tools using `../include/Makefile` and `utils/include/Makefile` (generated from `utils/include/Makefile.skel`). A source file existing under `utils/` does not imply every TAU configuration builds it.

## Categories

| Category | Key files/directories | Role & dependency notes |
|---|---|---|
| Configure/platform helpers | `ConfigQuery`, `archfind`, `archfind.c`, `FixMakefile`, `FixMakefile.{sed,info}.default` | Architecture detection and `FixMakefile` sed generation. `FixMakefile.{sed,info}` are generated state. |
| Source & binary instrumentation | `tau_instrumentor.cpp`, `tau_instrument.cpp`, `tau_selective.cpp`, `tau_selectfile.cpp`, `tau_header_list.cpp`, `tau_ompcheck.cpp`, `tau_run.cpp` | PDT source instrumentation, selective instrumentation, OpenMP/header helpers, and Dyninst runtime instrumentation (`*.dyn.cpp`). |
| Wrapper generation | `tau_wrap.cpp`, `README.tau_wrap`, `test_instrumentor.pl` | Generates link/preload wrappers consumed by `tau_compiler.sh` (distinct from compiler-wrapper dispatch). |
| Profile analysis & conversion | `pprof.cpp` (`function_data.cpp`, `user_event_data.cpp`), `tau_reduce.cpp` (`pprof_elem.cpp`), `perf2tau.c` | Read, summarize, reduce, and convert TAU profile data. Preserve profile-format compatibility. |
| Trace merging, correction & conversion | `tau_merge.c` (`tau_events.cpp`), `tau_convert.c`, `tau_timecorrect.cpp`, `tau_trace2json.cpp`, `tau2otf*.cpp`, `tau2vtf.cpp`, `trace2profile/`, `otf2profile/`, `vtfconverter/`, `elgconverter/`, `ebs2otf/` | Merge, timestamp-correct, and convert TAU traces (uses `src/TraceInput/`; optional external format deps). Note: `tau_merge` builds from `tau_merge.c`, not `tau_merge.cpp`; standalone sources `tau_drift.cpp`, `tau_autodrift.cpp`, and `tau2profile.cpp` are not built by default in `utils/Makefile`. |
| OpenMP rewriting | `opari/`, `opari2/` | Directive rewriters with independent build systems. `opari2/_build/` is generated—never edit it as source. |
| Platform/accelerator probes | `tau_env/`, `taupin/`, `tau_cupti_avail/`, `tau_l0_avail/`, `tau_rocm_avail/`, `pti_elf_parser/`, `perfetto/` | Optional environment helpers, GPU/sampling availability probes, ELF parsing, and Perfetto support. |

## Build and change checklist

- **Fast rebuild**: When already configured, `make -C utils install` (or building a specific executable target in `utils/`) avoids a full recursive root build.
- **Conditional builds**: PDT, Dyninst, OTF/OTF2, Vampir, CUPTI, Level Zero, and ROCm utilities are conditionally enabled. A missing binary usually reflects configure options, not a broken target—check `utils/include/Makefile` and `utils/Makefile` (`EXECUTABLES`/install vars).
- **New instrumentor option**: Trace `configure` → `fixmakeargs` → `utils/FixMakefile` → `utils/include/Makefile.skel` → `tools/src/tau_compiler.sh` / instrumentor.
- **New converter/utility**: Update `utils/Makefile` (`EXECUTABLES`/install rules), any sub-Makefile, and configure probes together.
- **Changes to `tau_wrap`**: Check consumers in `examples/tau_wrap/`, `examples/iowrappers/`, and `src/wrappers/` `link_options.tau` files.
- Never patch generated outputs (`utils/FixMakefile.sed`, `utils/include/Makefile`, `_build/`); update the template/generator/source. See `build-configurations.md`.
